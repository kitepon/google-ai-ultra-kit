import contextlib, io, json, os, re, shutil, stat, subprocess, sys, tempfile, unittest, urllib.error
from pathlib import Path
from unittest import mock
import helpers  # noqa: F401
import colab_runner as runner
import consent, drive_cache, remote_infer
from PIL import Image

HAS_ZSTD = bool(drive_cache.zstandard_module() or shutil.which("zstd"))
SHA = "ab" * 32


class FakeColab:
    """The runtimes and operations of the public API, in memory."""

    def __init__(self, win="A100-80GB", refuse=("H100",), slow=("G4",)):
        self.win, self.refuse, self.slow = win, refuse, slow
        self.runtimes, self.operations, self.polls = {}, {}, {}

    def authenticate(self):
        pass

    def create(self, intent):
        if intent["sku"] in self.refuse:
            raise runner.ApiError(429)
        name = "operations/" + intent["sku"]
        self.operations[name] = intent
        return {"name": name}

    def get(self, name):
        if name.startswith("operations/"):
            intent = self.operations[name]
            self.polls[name] = self.polls.get(name, 0) + 1
            if intent["sku"] in self.slow and self.polls[name] < 3:
                return {"done": False}
            self.runtimes.setdefault(intent["runtime"], intent["sku"])
            return {"done": True}
        return {"name": name} if name in self.runtimes else None

    def delete(self, name):
        self.runtimes.pop(name, None)
        return True


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {"STATE_DIR": str(self.dir / "state")}, clear=False)
        self.env.start()
        for name in ("COLAB_TOKEN_PATH", "GOOGLE_CLOUD_QUOTA_PROJECT", "LOCAL_VLM_BASE_URL", "DRIVE_TOKEN_PATH"):
            os.environ.pop(name, None)
        self.state = runner.state_dir()
        mock.patch.object(runner, "POLL", 0).start()

    def tearDown(self):
        mock.patch.stopall()
        self.tmp.cleanup()

    def intents(self):
        return list((self.state / "intents").glob("*.json"))


class Race(Base):
    def test_one_winner_and_losers_deleted(self):
        colab = FakeColab()
        race = runner.Race(colab, self.state)
        intent, session = race.winner(30, lambda i: "session")
        self.assertEqual((intent["sku"], session), ("A100-80GB", "session"))
        self.assertTrue(race.finish(intent["id"]))
        self.assertEqual(list(colab.runtimes.values()), ["A100-80GB"])
        self.assertEqual([p.stem for p in self.intents()], [intent["id"]])

    def test_rejected_shape_is_deleted(self):
        colab = FakeColab(slow=())
        race = runner.Race(colab, self.state)

        def verify(intent):
            raise runner.JobError("gpu_shape")
        self.assertIsNone(race.winner(30, verify))
        self.assertTrue(race.finish())
        self.assertEqual((colab.runtimes, self.intents()), ({}, []))

    def test_sweep_keeps_flying_and_warm(self):
        colab = FakeColab(slow=("G4",), refuse=("H100",))
        race = runner.Race(colab, self.state)
        race.submit()
        warm = race.flying["A100-80GB"]["intent"]
        runner.save_json(runner.lease_path(self.state), {"intent": warm, "expires": 1e12, "created_at": 1e12})
        out = runner.sweep_intents(lambda: colab, self.state)
        self.assertEqual((out["still_in_flight"], out["confirmed_404"]), (1, 0))
        colab.polls["operations/G4"] = 9
        out = runner.sweep_intents(lambda: colab, self.state)
        self.assertEqual(out["confirmed_404"], 1)
        self.assertEqual([p.stem for p in self.intents()], [warm["id"]])


class Queue(Base):
    def test_waiter_and_dead_ticket(self):
        fd, path = runner.take_ticket(self.state)
        self.assertEqual(runner.probe_queue(self.state), (1, 0))
        os.close(fd)
        self.assertEqual(runner.probe_queue(self.state), (0, 1))
        self.assertFalse(path.exists())

    def test_sweep_leaves_an_active_runner_alone(self):
        out = io.StringIO()
        with runner.runner_lock(self.state), contextlib.redirect_stdout(out):
            self.assertEqual(runner.command_sweep(), 0)
        self.assertTrue(json.loads(out.getvalue())["runner_active"])


class Api(Base):
    def test_quota_header_only_on_colab_and_delete_confirms(self):
        seen, alive = [], [True]

        def send(method, url, headers=None, data=None, timeout=60):
            seen.append((method, url, headers))
            if "oauth2" in url:
                return {}, b'{"access_token": "t"}'
            if method == "DELETE":
                alive[0] = False
            elif not alive[0]:
                raise urllib.error.HTTPError(url, 404, "gone", {}, None)
            return {}, b"{}"
        token = self.dir / "token.json"
        token.write_text(json.dumps({"refresh_token": "r", "client_id": "c", "client_secret": "s"}))
        self.assertTrue(runner.Colab(str(token), "my-project", send).delete("runtimes/x"))
        for _, url, headers in seen:
            self.assertEqual("x-goog-user-project" in headers, url.startswith("https://colaboratory.googleapis.com/"))


class Intake(Base):
    def test_filters_and_parity(self):
        source = self.dir / "in"
        for name in ("home/ios-phone/base.png", "home/android-phone/base.png", "my-secret/a.png"):
            (source / name).parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGBA", (20, 20)).save(source / name)
        (source / "broken.png").write_text("not an image")
        os.symlink("/etc/hostname", source / "link.png")
        work = self.dir / "work"
        os.environ["LOCAL_VLM_BASE_URL"] = "http://localhost:9/v1"  # no Colab settings needed
        names, rejected = runner.intake(source, work)
        self.assertEqual(names, ["home/android-phone/base.png", "home/ios-phone/base.png"])
        self.assertEqual({r["file"] for r in rejected}, {"my-secret/a.png", "broken.png", "link.png"})
        groups, parity, screens = runner.layout(names)
        self.assertEqual((groups, parity, screens), ([0, 1], [[0, 0, 1, 0], [0, 0, 0, 0]], ["home"]))

    def test_empty_input_needs_no_cloud(self):
        (self.dir / "empty").mkdir()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.command_run(self.dir / "empty", self.dir / "out", 60), 0)
        report = json.loads((self.dir / "out" / "report.json").read_text())
        self.assertEqual((report["status"], report["runtime_cleanup"]), ("complete", "not_started"))
        self.assertNotIn("runtime", report)

    def test_local_fallback_end_to_end(self):
        source = self.dir / "in"
        source.mkdir()
        Image.new("RGB", (200, 100), "white").save(source / "a.png")
        os.environ["LOCAL_VLM_BASE_URL"] = "http://localhost:9/v1"
        finding = {"category": "overlap", "severity": "high", "where": "top", "detail": "d"}

        def client(base, model):
            return lambda builders, mode: [json.dumps({"findings": [finding]}) for build in builders if build()]
        with mock.patch.object(remote_infer, "chat_client", client), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.command_run(source, self.dir / "out", 60), 0)
        report = json.loads((self.dir / "out" / "report.json").read_text())
        self.assertEqual((report["status"], report["accelerator"], report["flagged"]),
                         ("complete", "local-openai-compat", ["a.png"]))
        self.assertEqual(report["images"][0]["pass2"], "thinking")
        self.assertIn("report.json", (self.dir / "out" / "SHA256SUMS").read_text())
        self.assertEqual(list((self.state / "queue").iterdir()), [])

    def test_no_runtime_and_no_fallback_fails(self):
        source = self.dir / "in"
        source.mkdir()
        Image.new("RGB", (50, 50), "white").save(source / "a.png")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(runner.command_run(source, self.dir / "out", 60), 1)
        self.assertEqual(json.loads((self.dir / "out" / "report.json").read_text())["status"], "failed")


class MissingDependencies(Base):
    def cli(self, missing, *args):
        shim = self.dir / "shim"
        shim.mkdir(exist_ok=True)
        for name in missing:
            (shim / (name + ".py")).write_text("raise ModuleNotFoundError(\"No module named '%s'\")\n" % name)
        return subprocess.run([sys.executable, runner.__file__, *args], capture_output=True, text=True, timeout=60,
                              env={**os.environ, "PYTHONPATH": str(shim), "PYTHONDONTWRITEBYTECODE": "1"})

    def test_help_and_sweep_need_only_the_stdlib(self):
        for args in (("--help",), ("sweep",)):
            done = self.cli(("numpy", "PIL", "websocket"), *args)
            self.assertEqual(done.returncode, 0, done.stderr)

    def test_run_says_how_to_install(self):
        (self.dir / "in").mkdir()
        Image.new("RGB", (20, 20)).save(self.dir / "in" / "a.png")
        os.environ["LOCAL_VLM_BASE_URL"] = "http://localhost:9/v1"  # else the missing settings are reported first
        for name in ("numpy", "PIL"):
            done = self.cli((name,), "run", str(self.dir / "in"), "--out", str(self.dir / name))
            self.assertEqual(done.returncode, 1)
            self.assertIn("pip install -r requirements.txt", done.stderr)
            self.assertNotIn("Traceback", done.stderr)


class Parity(unittest.TestCase):
    def test_plan(self):
        one, two = remote_infer.plan([[0, 0, 0, 0], [0, 0, 1, 0], [0, 2, 2, 0]])
        self.assertEqual((len(one), len(two)), (1, 2))


class Consent(Base):
    def test_state_scope_and_mode(self):
        with self.assertRaises(ValueError):
            consent.check_callback("state=other&code=x", "mine")
        self.assertEqual(consent.check_callback("state=mine&code=x", "mine"), "x")
        with self.assertRaises(ValueError):
            consent.check_token({"scope": "a b", "refresh_token": "r"}, "a")
        url = consent.authorization_url({"client_id": "c"}, "s", "http://127.0.0.1:1/", "st", "v")
        self.assertNotIn("include_granted_scopes", url)
        self.assertIn("code_challenge_method=S256", url)
        consent.write_token(self.dir / "t.json", {"a": 1})
        self.assertEqual(stat.S_IMODE((self.dir / "t.json").stat().st_mode), 0o600)


class ConsentInput(Base):
    def run_main(self, client, out="t.json"):
        (self.dir / "c.json").write_text(json.dumps(client))
        err = io.StringIO()
        with mock.patch.object(consent, "wait_for_redirect") as browser, contextlib.redirect_stderr(err):
            browser.side_effect = KeyboardInterrupt
            code = consent.main(["--scope", "colab", "--client-secret", str(self.dir / "c.json"), "--out", str(self.dir / out)])
        return code, err.getvalue(), browser.called

    def test_checked_before_the_browser(self):
        good = {"installed": {"client_id": "i", "client_secret": "s"}}
        for client, out, words in (({"web": {}}, "t.json", "Desktop app"),
                                   ({"installed": {"client_id": "i"}}, "t.json", "client_secret"),
                                   (good, "", "is a directory")):
            code, err, called = self.run_main(client, out)
            self.assertEqual((code, called), (1, False))
            self.assertIn(words, err)
        self.assertEqual(self.run_main(good), (130, "sign-in cancelled\n", True))


class DriveCache(Base):
    def test_broken_drive_falls_back_and_purges(self):
        calls = []

        def send(*args, **kw):
            raise OSError("down")
        token = self.dir / "drive.json"
        token.write_text(json.dumps({"refresh_token": "r", "client_id": "c", "client_secret": "s"}))
        cache = drive_cache.Cache(str(token), self.state, "G4", "k", calls.append, None, None,
                                  lambda: calls.append("purge"), send)
        cache.save({"G4": {"id": "f", "key": "k", "sha256": "x", "size": 1}})
        cache.restore()
        self.assertEqual((cache.status, cache.note), ("fallback_cold", "restore: OSError"))
        cache.push()
        self.assertEqual((cache.status, cache.note), ("fallback_cold", "restore: OSError"))

    def test_prefix_below_a_symlink(self):
        (self.dir / "real" / "in").mkdir(parents=True)
        (self.dir / "outside").mkdir()
        os.symlink(self.dir / "real", self.dir / "link")
        os.symlink(self.dir / "outside", self.dir / "real" / "in" / "escape")
        prefix = self.dir / "link" / "in"
        check = drive_cache.path_checker([str(prefix)])
        self.assertEqual(check(str(prefix / "f")), str(prefix / "f"))
        for bad in (prefix / "escape" / "f", self.dir / "link" / "f", str(prefix) + "/../f"):
            with self.assertRaises(ValueError):
                check(str(bad))

    @unittest.skipUnless(HAS_ZSTD, "needs the zstandard module or the zstd binary")
    def test_unpack_refuses_outside_paths(self):
        inside = self.dir / "in"
        inside.mkdir()
        (inside / "f").write_text("x")
        (inside / "old").write_text("x")
        drive_cache.pack([str(inside / "f")], self.dir / "a.zst", [str(inside / "old")])
        with self.assertRaises(ValueError):
            drive_cache.unpack(self.dir / "a.zst", [str(self.dir / "other")])
        drive_cache.unpack(self.dir / "a.zst", [str(inside)])
        self.assertEqual([p.name for p in inside.iterdir()], ["f"])


class CacheSteps(Base):
    @unittest.skipUnless(HAS_ZSTD, "needs the zstandard module or the zstd binary")
    def test_snapshot_pack_pull(self):
        tree, base = self.dir / "tree", self.dir / "ukit"
        tree.mkdir()
        base.mkdir()
        (tree / "old").write_text("old")
        info = tree / "old-1.dist-info"

        def old_package():
            (info / "licenses").mkdir(parents=True)
            (info / "METADATA").write_text("x")
            (info / "licenses" / "LICENSE").write_text("x")
        old_package()
        archive = Path(str(base) + "-cache.tar.zst")

        def step(name):
            drive_cache.vm_step(name, base)
            return json.loads((base / ("cache-%s.json" % name)).read_text()) if name != "snapshot" else None

        with mock.patch.object(drive_cache, "roots", lambda b: [str(tree)]):
            step("snapshot")
            (tree / "old").unlink()
            shutil.rmtree(info)
            (tree / "new").write_text("new")
            packed = step("pack")
            self.assertEqual((packed["sha256"], packed["size"]), (drive_cache.digest(archive), archive.stat().st_size))
            data = archive.read_bytes()
            (tree / "old").write_text("old")
            (tree / "new").unlink()
            old_package()
            (base / "auth").mkdir()
            for sha, ok in (("0" * 64, False), (packed["sha256"], True)):
                (base / "auth" / "pull.json").write_text(json.dumps({"token": "t", "id": "f", "sha256": sha}))
                with mock.patch.object(drive_cache.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(data)):
                    outcome = step("pull")
                self.assertEqual(outcome["ok"], ok)
                self.assertFalse((base / "auth" / "pull.json").exists())
        self.assertEqual(sorted(p.name for p in tree.iterdir()), ["new"])

    def test_failure_reason_carries_no_secret(self):
        base = self.dir / "ukit"
        (base / "auth").mkdir(parents=True)
        Path(str(base) + "-cache.tar.zst").write_bytes(b"x")
        url = "https://www.googleapis.com/upload/drive/v3/files?upload_id=secret-session"
        (base / "auth" / "put.json").write_text(json.dumps({"url": url}))

        def fail(request, timeout):
            raise urllib.error.HTTPError(url, 503, url, {}, None)
        with mock.patch.object(drive_cache.urllib.request, "urlopen", fail):
            drive_cache.vm_step("put", base)
        self.assertEqual(json.loads((base / "cache-put.json").read_text()), {"ok": False, "reason": "HTTP 503"})


def token_file(path):
    path.write_text(json.dumps({"refresh_token": "r", "client_id": "c", "client_secret": "s"}))
    return str(path)


class SignIn(Base):
    def setUp(self):
        super().setUp()
        (self.dir / "in").mkdir()
        Image.new("RGB", (50, 50), "white").save(self.dir / "in" / "a.png")
        os.environ["GOOGLE_CLOUD_QUOTA_PROJECT"] = "my-project"
        runner.save_json(runner.lease_path(self.state), {"intent": {"id": "warm"}, "expires": 1e12, "created_at": 1e12})

    def run_job(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = runner.command_run(self.dir / "in", self.dir / "out", 60)
        return code, json.loads((self.dir / "out" / "report.json").read_text())

    def test_missing_or_revoked_token_rents_nothing(self):
        def revoked(method, url, *args, **kw):
            raise urllib.error.HTTPError(url, 400, "invalid_grant", {}, None)
        for token in (str(self.dir / "no-such-file"), token_file(self.dir / "token.json")):
            os.environ["COLAB_TOKEN_PATH"] = token
            with mock.patch.object(drive_cache, "http", revoked):
                code, report = self.run_job()
            self.assertEqual((code, report["error"]["code"], report["runtime_cleanup"]), (1, "auth", "not_started"))
            self.assertIn("consent.py --scope colab", report["error"]["message"])
            self.assertEqual(self.intents(), [])
            self.assertTrue(runner.lease_path(self.state).exists())

    def test_local_fallback_and_sweep(self):
        os.environ.update(COLAB_TOKEN_PATH=str(self.dir / "no-such-file"), LOCAL_VLM_BASE_URL="http://localhost:9/v1")

        def client(base, model):
            return lambda builders, mode: [json.dumps({"findings": []}) for build in builders if build()]
        with mock.patch.object(remote_infer, "chat_client", client):
            code, report = self.run_job()
        self.assertEqual((code, report["accelerator"], report["runtime_cleanup"]),
                         (0, "local-openai-compat", "not_started"))
        runner.save_json(self.state / "intents" / "x.json", {"id": "x"})
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(runner.command_sweep(), 1)
        summary = json.loads(out.getvalue())
        self.assertIn("consent.py", summary["error"])
        self.assertEqual(summary["still_in_flight"], 0)


    def test_network_failure_does_not_blame_the_sign_in(self):
        os.environ["COLAB_TOKEN_PATH"] = token_file(self.dir / "token.json")

        def unreachable(method, url, *args, **kw):
            raise urllib.error.URLError("unreachable")

        def busy(method, url, *args, **kw):
            raise urllib.error.HTTPError(url, 503, "busy", {}, None)
        for send, reason in ((unreachable, "URLError"), (busy, "HTTP 503"), (lambda *a, **kw: ({}, b"<html>"), "JSONDecodeError")):
            with mock.patch.object(drive_cache, "http", send):
                code, report = self.run_job()
            message = report["error"]["message"]
            self.assertEqual((code, report["error"]["code"], report["runtime_cleanup"]), (1, "auth", "not_started"))
            self.assertNotIn("consent.py", message)
            self.assertIn(reason, message)
            self.assertIn("retry later", message)
            self.assertEqual(self.intents(), [])


class OutputErrors(Base):
    def test_out_is_a_file_and_state_dir_is_unusable(self):
        (self.dir / "file").write_text("x")
        err, out = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(runner.command_run(self.dir, self.dir / "file", 60), 1)
        self.assertEqual(json.loads(err.getvalue())["error"]["code"], "output")
        os.environ["STATE_DIR"] = str(self.dir / "file" / "state")
        with contextlib.redirect_stdout(out):
            self.assertEqual(runner.command_sweep(), 1)
        self.assertIn("error", json.loads(out.getvalue()))


class BrokenCache(Base):
    def test_failed_install_after_a_hit_drops_the_entry(self):
        installs, forgotten = [], []

        class Kernel:
            def run(self, code, timeout=900):
                if "'pip'" in code:
                    installs.append("--force-reinstall" in code)
                    if len(installs) == 1:
                        raise runner.JobError("remote_step")
                return ""

        class Cache:
            status, pulled, note = "hit", True, None

            def __init__(self, *args):
                pass

            def restore(self):
                pass

            def forget(self):
                forgotten.append(True)
                self.status = "fallback_cold"

        session = mock.Mock(kernel=Kernel())
        with mock.patch.object(drive_cache, "Cache", Cache):
            status = runner.cold_setup(session, {"sku": "G4"}, self.state, {}).status
        self.assertEqual((status, installs, forgotten), ("fallback_cold", [False, True], [True]))


class FakeCloud:
    """OAuth, Colab API, Drive, the runtime's contents API and its kernel. The proxy token expires after long steps."""

    def __init__(self):
        self.runtimes, self.files, self.steps, self.tokens, self.valid = {}, {}, [], 0, None

    def http(self, method, url, headers=None, data=None, timeout=60):
        if "oauth2" in url:
            return {}, b'{"access_token": "t"}'
        parsed = runner.urllib.parse.urlsplit(url)
        if parsed.netloc == runner.COLAB_HOST:
            return {}, json.dumps(self.colab(method, parsed.path[len("/v1beta/"):], parsed.query, data, url)).encode()
        if method == "POST":
            return {"Location": drive_cache.UPLOAD + "?upload_id=u"}, b""
        if url.startswith(drive_cache.API + "/generateIds"):
            return {}, b'{"ids": ["f"]}'
        if url.startswith(drive_cache.API + "/f"):
            return {}, json.dumps({"sha256Checksum": SHA, "size": "3"}).encode()
        return {}, b'{"files": []}'

    def colab(self, method, path, query, data, url):
        if method == "POST":
            spec = json.loads(data)["runtimeSpec"]
            if spec["accelerator"] != "G4":
                raise urllib.error.HTTPError(url, 429, "quota", {}, None)
            name = "runtimes/" + runner.urllib.parse.parse_qs(query)["runtimeId"][0]
            self.runtimes[name] = spec
            return {"name": "operations/1"}
        if path.startswith("operations/"):
            return {"done": True}
        if method == "DELETE":
            self.runtimes.pop(path, None)
            return {}
        if path not in self.runtimes:
            raise urllib.error.HTTPError(url, 404, "gone", {}, None)
        self.tokens += 1
        self.valid = "p%d" % self.tokens
        return {"runtimeSpec": self.runtimes[path], "connectionInfo": {"url": "https://runtime.invalid", "token": self.valid}}

    # contents API (stands in for http.client.HTTPSConnection)
    def connect(self, host, timeout=None):
        cloud, answer = self, {}

        class Connection:
            def request(self, method, url, body, headers):
                path = url.split("?")[0][len("/api/"):]
                status, value = 200, {}
                if headers["X-Colab-Runtime-Proxy-Token"] != cloud.valid:
                    status = 401
                elif path == "kernels":
                    value = {"id": "k"}
                else:
                    path = path[len("contents/"):]
                    if any(part.startswith(".") for part in path.split("/")):
                        status = 400  # stock Jupyter refuses hidden files
                    elif method == "GET":
                        value = {"content": cloud.files[path]}
                    elif json.loads(body)["type"] == "file":
                        cloud.files[path] = runner.base64.b64decode(json.loads(body)["content"]).decode("latin-1")
                answer["response"] = mock.Mock(status=status, read=lambda: json.dumps(value).encode())

            def getresponse(self):
                return answer["response"]

            def close(self):
                pass
        return Connection()

    def websocket(self, url, **kw):
        cloud, inbox = self, []

        def send(raw):
            message = json.loads(raw)
            out = cloud.execute(message["content"]["code"])
            parent = {"msg_id": message["header"]["msg_id"]}
            for kind, content in (("stream", {"name": "stdout", "text": out}), ("execute_reply", {"status": "ok"}),
                                  ("status", {"execution_state": "idle"})):
                inbox.append(json.dumps({"parent_header": parent, "header": {"msg_type": kind}, "content": content}))
        return mock.Mock(send=send, recv=lambda: inbox.pop(0))

    def execute(self, code):
        step = re.search(r"drive_cache\.py', '(\w+)'", code)
        if "memory.total" in code:
            return "81920\n"
        if "driver_version" in code:
            return "3.12\nGPU, 1\n"
        if step:
            name = step.group(1)
            self.steps.append(name)
            if name == "pack":
                self.files["content/ukit/cache-pack.json"] = json.dumps({"ok": True, "sha256": SHA, "size": 3})
            if name == "put":
                assert "content/ukit/auth/put.json" in self.files
                self.files["content/ukit/cache-put.json"] = '{"ok": true}'
        elif "/auth'" in code and "rmtree" in code:
            self.files.pop("content/ukit/auth/put.json", None)
        elif "'serve'" in code:
            self.valid = None
        elif "remote_infer.py" in code:
            self.files["content/ukit/job/results.json"] = json.dumps({"images": {"0000.png": {"findings": [], "pass2": "none"}}})
            self.valid = None
        return ""


class ColdStart(Base):
    def test_cold_start_to_confirmed_delete(self):
        (self.dir / "in").mkdir()
        Image.new("RGB", (50, 50), "white").save(self.dir / "in" / "a.png")
        cloud = FakeCloud()
        os.environ.update(COLAB_TOKEN_PATH=token_file(self.dir / "t.json"), GOOGLE_CLOUD_QUOTA_PROJECT="my-project",
                          DRIVE_TOKEN_PATH=token_file(self.dir / "d.json"))
        import websocket
        with mock.patch.object(drive_cache, "http", cloud.http), \
                mock.patch.object(runner.http.client, "HTTPSConnection", cloud.connect), \
                mock.patch.object(websocket, "create_connection", cloud.websocket), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = runner.command_run(self.dir / "in", self.dir / "out", 60)
        report = json.loads((self.dir / "out" / "report.json").read_text())
        self.assertEqual(code, 0, report.get("error"))
        self.assertEqual((report["status"], report["accelerator"], report["cache"], report["cache_note"],
                          report["runtime_cleanup"]), ("complete", "G4", "stored", None, "confirmed_404"))
        self.assertEqual(cloud.steps, ["snapshot", "pack", "put"])
        self.assertIn("content/ukit/job/part-0000", cloud.files)
        self.assertEqual((cloud.runtimes, self.intents()), ({}, []))


if __name__ == "__main__":
    unittest.main()
