import contextlib, io, json, os, re, shutil, signal, subprocess, sys, tarfile, tempfile, threading, time, unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
import helpers  # noqa: F401
import colab_runner as runner
import contrast, decision_router as dr, drive_cache, remote_infer
import test_colab_visual_qa as base
from PIL import Image

EMPTY = json.dumps({"findings": []})


def screenshots(folder, count, size=(1170, 2532)):
    folder.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "white").save(folder / "000.png")
    for i in range(1, count):
        shutil.copy(folder / "000.png", folder / ("%03d.png" % i))


def answer(content):
    return io.BytesIO(json.dumps({"choices": [{"message": {"content": content}}]}).encode())


class Senders(base.Base):
    def test_200_images_keep_the_model_busy(self):
        screenshots(self.dir / "img", 200)
        spans = []

        def urlopen(request, timeout):
            start = time.monotonic()
            time.sleep(0.5)
            spans.append((start, time.monotonic()))
            return answer(EMPTY)
        started = time.monotonic()
        with mock.patch.object(remote_infer.urllib.request, "urlopen", urlopen):
            remote_infer.run(remote_infer.chat_client("http://stand-in/v1", "m"), self.dir / "img")
        total, busy, end = time.monotonic() - started, 0, started
        for a, b in sorted(spans):
            busy, end = busy + max(0, b - max(a, end)), max(end, b)
        self.assertEqual(len(spans), 200)
        self.assertLess(total - busy, 10)

    def test_messages_are_built_by_the_senders_and_answers_keep_order(self):
        live, most, lock = [0], [0], threading.Lock()

        def build(i):
            def built():
                with lock:
                    live[0] += 1
                    most[0] = max(most[0], live[0])
                return [{"n": i}]
            return built

        def urlopen(request, timeout):
            n = json.loads(request.data)["messages"][0]["n"]
            time.sleep(0.01 * (n % 3))
            with lock:
                live[0] -= 1
            if n == 5:
                raise OSError("down")
            return answer(str(n))
        with mock.patch.object(remote_infer.urllib.request, "urlopen", urlopen):
            ask = remote_infer.chat_client("http://stand-in/v1", "m")
            self.assertEqual(ask([build(i) for i in range(40)], "pass1"), [None if i == 5 else str(i) for i in range(40)])
            self.assertLessEqual(most[0], remote_infer.WORKERS)

            def broken():
                raise ValueError("cannot build")
            err = io.StringIO()
            with contextlib.redirect_stderr(err), self.assertRaises(ValueError):
                ask([build(0), broken] + [build(i) for i in range(100)], "pass1")
            self.assertEqual(err.getvalue(), "")

    def test_small_png_is_sent_as_it_is(self):
        Image.new("RGB", (20, 20), "red").save(self.dir / "a.png", compress_level=0)
        self.assertEqual(remote_infer.image_url(self.dir / "a.png", 400), remote_infer.data_url((self.dir / "a.png").read_bytes()))
        self.assertNotEqual(remote_infer.image_url(self.dir / "a.png", 100),
                            remote_infer.data_url((self.dir / "a.png").read_bytes()))

    def test_size_comparisons_are_one_ask(self):
        screenshots(self.dir / "img", 4, (30, 30))
        paths = sorted((self.dir / "img").glob("*.png"))
        calls = []

        def ask(builders, mode):
            built = [b() for b in builders]
            calls.append((mode, len(built)))
            if mode == "inventory":  # the desktop capture of screen 1 has no inventory
                return [json.dumps({"items": ["save"]})] * (len(built) - 1) + [None]
            return [json.dumps({"missing": [0]})] * len(built)
        out = remote_infer.parity_pass(ask, paths, [[0, 0, 0, 0], [0, 2, 3, 0], [1, 0, 0, 0], [1, 2, 3, 0]])
        self.assertEqual(calls, [("inventory", 4), ("missing", 2)])
        self.assertEqual((out["comparisons"], out["errors"]), (4, 2))
        self.assertEqual([(f["screen"], f["classes"], f["where"]) for f in out["findings"]],
                         [(0, [0, 2], "save"), (0, [2, 0], "save")])


class SlowCloud(base.FakeCloud):
    """FakeCloud whose cache steps and purge can be slow, fail or be interrupted by a signal."""

    def __init__(self, **at):
        super().__init__()
        self.at, self.codes = at, []

    def execute(self, code):
        self.codes.append(code)
        step = re.search(r"drive_cache\.py', '(\w+)'", code)
        name = step.group(1) if step else "infer" if "remote_infer.py" in code else None
        if "/auth'" in code and "rmtree" in code:
            name = "purge"
            self.files.pop("content/ukit/auth/pull.json", None)
        out = super().execute(code)
        if name == "pull":
            self.files["content/ukit/cache-pull.json"] = '{"ok": false, "reason": "checksum mismatch"}'
        if name in self.at:
            self.at[name](self)
        return out

    def websocket(self, url, **kw):
        cloud, inbox = self, []

        def send(raw):
            message = json.loads(raw)
            try:
                out, status = cloud.execute(message["content"]["code"]), "ok"
            except RuntimeError:
                out, status = "", "error"
            parent = {"msg_id": message["header"]["msg_id"]}
            for kind, content in (("stream", {"name": "stdout", "text": out}), ("execute_reply", {"status": status}),
                                  ("status", {"execution_state": "idle"})):
                inbox.append(json.dumps({"parent_header": parent, "header": {"msg_type": kind}, "content": content}))
        return mock.Mock(send=send, recv=lambda: inbox.pop(0))


def sleeps(cloud):
    time.sleep(30)


def fails(cloud):
    raise RuntimeError("step")


def interrupts(cloud):
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(30)


class Job(base.Base):
    def run_job(self, cloud, timeout=60, count=1):
        source = self.dir / "in"
        if not source.exists():
            screenshots(source, count, (50, 50))
        os.environ.update(COLAB_TOKEN_PATH=base.token_file(self.dir / "t.json"), GOOGLE_CLOUD_QUOTA_PROJECT="my-project",
                          DRIVE_TOKEN_PATH=base.token_file(self.dir / "d.json"))
        import websocket
        started = time.monotonic()
        with mock.patch.object(drive_cache, "http", cloud.http), \
                mock.patch.object(runner.http.client, "HTTPSConnection", cloud.connect), \
                mock.patch.object(websocket, "create_connection", cloud.websocket), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = runner.command_run(source, self.dir / "out", timeout)
        return code, json.loads((self.dir / "out" / "report.json").read_text()), time.monotonic() - started

    def after(self, cloud, step):
        at = next(i for i, c in enumerate(cloud.codes) if "'%s'" % step in c and "drive_cache.py" in c)
        return cloud.codes[at + 1:]

    def assert_kept(self, report):
        self.assertEqual((report["status"], [i["file"] for i in report["images"]][:1]), ("complete", ["000.png"]))


class Save(Job):
    def test_save_runs_after_the_result_and_a_waiter_gets_the_runtime_later(self):
        fd, _ = runner.take_ticket(self.state)
        self.addCleanup(os.close, fd)
        cloud = SlowCloud()
        with mock.patch.object(runner, "take_ticket", wraps=runner.take_ticket), \
                mock.patch.object(runner, "runner_lock", lambda state, blocking=True: contextlib.nullcontext(True)):
            code, report, _ = self.run_job(cloud)
        self.assertEqual((code, report["cache"], report["runtime_cleanup"]), (0, "stored", "handed_off"))
        self.assertEqual(cloud.steps, ["snapshot", "pack", "put"])
        order = [i for i, c in enumerate(cloud.codes) if "remote_infer.py', " in c or "'pack'" in c or c == runner.WIPE]
        self.assertEqual([cloud.codes[i] == runner.WIPE for i in order], [True, False, False, True])
        self.assertIn("'pack'", cloud.codes[order[2]])

    def test_slow_save_is_cut_off_by_the_deadline(self):
        for step in ("pack", "put"):
            cloud = SlowCloud(**{step: sleeps})
            code, report, took = self.run_job(cloud, timeout=2)
            self.assertLess(took, 6)
            self.assertEqual((code, report["cache"], report["runtime_cleanup"]), (0, "fallback_cold", "confirmed_404"))
            self.assertIn("cut off", report["cache_note"])
            self.assert_kept(report)
            self.assertEqual(self.after(cloud, step), [])  # no purge, no wipe on a busy kernel
            self.assertEqual((cloud.runtimes, self.intents()), ({}, []))

    def test_signal_during_put_keeps_the_result_and_deletes_the_runtime(self):
        fd, _ = runner.take_ticket(self.state)
        self.addCleanup(os.close, fd)
        cloud = SlowCloud(put=interrupts)
        with mock.patch.object(runner, "runner_lock", lambda state, blocking=True: contextlib.nullcontext(True)):
            code, report, took = self.run_job(cloud)
        self.assertLess(took, 2)
        self.assertEqual((code, report["cache"], report["runtime_cleanup"]), (0, "fallback_cold", "confirmed_404"))
        self.assert_kept(report)
        self.assertEqual(self.after(cloud, "put"), [])

    def test_failed_save_and_unconfirmed_purge(self):
        fd, _ = runner.take_ticket(self.state)
        self.addCleanup(os.close, fd)
        for at, cleanup in (({"put": fails}, "handed_off"), ({"put": fails, "purge": fails}, "confirmed_404")):
            cloud = SlowCloud(**at)
            with mock.patch.object(runner, "runner_lock", lambda state, blocking=True: contextlib.nullcontext(True)):
                code, report, _ = self.run_job(cloud)
            runner.lease_path(self.state).unlink(missing_ok=True)
            for intent in self.intents():
                intent.unlink()
            self.assertEqual((code, report["cache"], report["runtime_cleanup"]), (0, "fallback_cold", cleanup))
            self.assertIn("save: ", report["cache_note"])
            self.assert_kept(report)

    def test_corrupt_archive_is_replaced(self):
        self.assertEqual(self.run_job(SlowCloud())[1]["cache"], "stored")
        cloud = SlowCloud()
        report = self.run_job(cloud)[1]
        self.assertEqual(cloud.steps, ["snapshot", "pull", "pack", "put"])
        self.assertEqual((report["cache"], report["cache_note"]), ("fallback_cold", "restore: checksum mismatch"))

    @unittest.skipUnless(base.HAS_ZSTD, "needs the zstandard module or the zstd binary")
    def test_archive_holds_no_job_and_no_auth(self):
        base_dir = self.dir.resolve()  # the cache stores real paths; macOS temp folders are behind a symlink
        vm, lib = base_dir / "ukit", base_dir / "lib"
        for folder in (vm / "job", vm / "auth", Path(str(vm) + "-compile"), lib):
            folder.mkdir(parents=True)
        paths = {"purelib": str(lib), "platlib": str(lib), "scripts": str(lib)}
        with mock.patch.object(drive_cache.sysconfig, "get_paths", lambda: paths):
            drive_cache.vm_step("snapshot", vm)
            for path in (vm / "job" / "shot.png", vm / "auth" / "put.json", Path(str(vm) + "-compile") / "c", lib / "p.py"):
                path.write_text("x")
            drive_cache.vm_step("pack", vm)
        with drive_cache.decompressing(Path(str(vm) + "-cache.tar.zst")) as stream, \
                tarfile.open(fileobj=stream, mode="r|") as tar:
            names = ["/" + m.name for m in tar]
        self.assertEqual(sorted(names[1:]), sorted([str(lib / "p.py"), str(Path(str(vm) + "-compile") / "c")]))


class CancelJob(Job):
    def slow_contrast(self, seconds):
        def measure(im):
            time.sleep(seconds)
            return [], 0, 0
        return mock.patch.object(contrast, "measure", measure)

    def test_on_the_vm(self):
        cloud = SlowCloud(infer=interrupts)
        with self.slow_contrast(0.3):
            code, report, took = self.run_job(cloud, count=50)
        self.assertLess(took, 2)
        self.assertEqual((code, report["error"]["code"], report["runtime_cleanup"]), (1, "aborted", "confirmed_404"))
        self.assertGreater(report["contrast_check"]["errors"], 0)
        self.assertEqual(len(report["images"]), 50)

    def test_a_run_that_is_not_cancelled_waits_for_slower_contrast(self):
        with self.slow_contrast(0.4):
            code, report, _ = self.run_job(SlowCloud(), count=6)
        self.assertEqual((code, report["contrast_check"]["errors"], report["contrast_check"]["images_measured"]), (0, 0, 6))

    def test_after_the_result_is_held(self):
        timer = threading.Timer(1, os.kill, (os.getpid(), signal.SIGINT))
        timer.start()
        self.addCleanup(timer.cancel)
        with self.slow_contrast(0.3):
            code, report, took = self.run_job(SlowCloud(), count=30)
        self.assertLess(took, 3)
        self.assertEqual((code, report["status"], len(report["images"])), (0, "partial", 30))
        self.assertNotIn("error", report)


class RacingCloud(SlowCloud):
    """No winner inside the race window: the G4 operation finishes only during the loser drain."""

    def __init__(self, during_drain, polls=5):
        super().__init__()
        self.during_drain, self.polls, self.left = during_drain, 0, polls

    def colab(self, method, path, query, data, url):
        if path.startswith("operations/"):
            self.polls += 1
            if self.polls > 1:
                self.during_drain(self)
            return {"done": self.polls >= self.left}
        return super().colab(method, path, query, data, url)


class CancelRelease(Job):
    def local(self):
        """LOCAL_VLM_BASE_URL with a stand-in that records every request."""
        asked = []

        def urlopen(request, timeout):
            asked.append(request)
            return answer(EMPTY)
        os.environ.update(LOCAL_VLM_BASE_URL="http://stand-in/v1", RACE_WINDOW_SECONDS="0")
        mock.patch.object(remote_infer.urllib.request, "urlopen", urlopen).start()
        return asked

    def assert_aborted(self, cloud, asked, code, report):
        self.assertEqual((code, report["error"]["code"], report["runtime_cleanup"]), (1, "aborted", "confirmed_404"))
        self.assertEqual((asked, cloud.runtimes, self.intents()), ([], {}, []))

    def test_sigint_during_the_loser_drain(self):
        asked, sent = self.local(), []

        def once(cloud):
            if not sent:
                sent.append(os.kill(os.getpid(), signal.SIGINT))
        cloud = RacingCloud(once)
        code, report, _ = self.run_job(cloud)
        self.assert_aborted(cloud, asked, code, report)

    def test_deadline_during_the_loser_drain(self):
        asked = self.local()
        cloud = RacingCloud(lambda cloud: time.sleep(0.5))
        code, report, _ = self.run_job(cloud, timeout=1)
        self.assert_aborted(cloud, asked, code, report)

    def test_a_second_signal_during_release_does_not_cut_the_delete(self):
        class Cloud(SlowCloud):
            def colab(self, method, path, query, data, url):
                if method == "DELETE":
                    os.kill(os.getpid(), signal.SIGINT)
                    time.sleep(0.2)
                return super().colab(method, path, query, data, url)
        cloud = Cloud(infer=interrupts)
        code, report, _ = self.run_job(cloud)
        self.assert_aborted(cloud, [], code, report)

    def test_sigint_while_the_winner_is_deleted_after_the_result_is_held(self):
        class Cloud(SlowCloud):
            sent = False

            def colab(self, method, path, query, data, url):
                if method == "DELETE" and not self.sent and any("remote_infer.py', " in c for c in self.codes):
                    self.sent = True
                    os.kill(os.getpid(), signal.SIGINT)
                    time.sleep(0.2)
                return super().colab(method, path, query, data, url)
        cloud = Cloud()

        def measure(im):
            time.sleep(0.6)
            return [], 0, 0
        with mock.patch.object(contrast, "measure", measure):
            code, report, _ = self.run_job(cloud, count=4)
        self.assertTrue(cloud.sent)
        self.assertEqual((code, report["status"], report["runtime_cleanup"]), (0, "partial", "confirmed_404"))
        self.assertNotIn("error", report)

    def test_a_second_signal_before_the_report_is_written_is_ignored(self):
        write = runner.write_report

        def signalled_write(out, report):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.2)
            write(out, report)
        with mock.patch.object(runner, "intake", lambda *a: os.kill(os.getpid(), signal.SIGINT) or time.sleep(30)), \
                mock.patch.object(runner, "write_report", signalled_write):
            code, report, _ = self.run_job(SlowCloud())
        self.assertEqual((code, report["error"]["code"]), (1, "aborted"))


class Warm(Job):
    def lease(self, cloud):
        intent = {"id": "w", "sku": "G4", "runtime": "runtimes/warm", "operation": "operations/0", "created_at": time.time()}
        cloud.runtimes[intent["runtime"]] = {"accelerator": "G4"}
        runner.save_json(runner.intent_path(self.state, intent), intent)
        runner.save_json(runner.lease_path(self.state), {
            "intent": intent, "kernel_id": "k", "created_at": intent["created_at"], "expires": time.time() + 100,
            "setup": [runner.model_name(), runner.vllm_package()]})

    def cloud(self, alive=None, refuse=False, stuck=False):
        class Cloud(SlowCloud):
            def execute(self, code):
                if code == runner.ALIVE and alive:
                    alive(self)
                return super().execute(code)

            def colab(self, method, path, query, data, url):
                if method == "DELETE" and stuck and path == "runtimes/warm":
                    return {}
                if method == "POST" and refuse:
                    raise urllib.error.HTTPError(url, 429, "quota", {}, None)
                return super().colab(method, path, query, data, url)
        cloud = Cloud()
        self.lease(cloud)
        return cloud

    def test_healthy_warm_runtime_is_used_and_handed_on(self):
        fd, _ = runner.take_ticket(self.state)
        self.addCleanup(os.close, fd)
        with mock.patch.object(runner, "runner_lock", lambda state, blocking=True: contextlib.nullcontext(True)):
            code, report, _ = self.run_job(self.cloud())
        self.assertEqual((code, report["cache"], report["runtime_cleanup"]), (0, "warm", "handed_off"))
        self.assertEqual([p.stem for p in self.intents()], ["w"])

    def test_sigint_while_the_warm_runtime_is_checked(self):
        cloud = self.cloud(alive=interrupts)
        with mock.patch.object(runner.Session, "close", autospec=True, side_effect=runner.Session.close) as close:
            code, report, _ = self.run_job(cloud)
        self.assertEqual((code, report["error"]["code"], report["runtime_cleanup"]), (1, "aborted", "confirmed_404"))
        self.assertEqual((cloud.runtimes, self.intents()), ({}, []))
        close.assert_called_once()

    def test_unconfirmed_delete_of_a_dead_warm_runtime_and_race_refused(self):
        code, report, _ = self.run_job(self.cloud(alive=fails, refuse=True, stuck=True))
        self.assertEqual((code, report["error"]["code"], report["runtime_cleanup"]),
                         (1, "colab_unavailable", "stop_unconfirmed"))
        self.assertEqual([p.stem for p in self.intents()], ["w"])

    def test_unconfirmed_delete_of_a_dead_warm_runtime_and_race_won(self):
        code, report, _ = self.run_job(self.cloud(alive=fails, stuck=True))
        self.assertEqual((code, report["status"], report["runtime_cleanup"]), (0, "complete", "stop_unconfirmed"))
        self.assertEqual([p.stem for p in self.intents()], ["w"])


class Prepared(base.Base):
    def test_inspect_prepares_images_as_they_are_sent_and_sends_several_at_once(self):
        screenshots(self.dir / "img", 30, (20, 20))
        built, live, seen, lock = [], [0], [], threading.Lock()
        messages = remote_infer.image_messages

        def counted(*args, **kw):
            built.append(1)
            return messages(*args, **kw)

        def urlopen(request, timeout):
            with lock:
                live[0] += 1
                seen.append((len(built), live[0]))
            time.sleep(0.05)
            with lock:
                live[0] -= 1
            return answer(EMPTY)
        with mock.patch.object(remote_infer, "image_messages", counted), \
                mock.patch.object(remote_infer.urllib.request, "urlopen", urlopen):
            remote_infer.inspect(remote_infer.chat_client("http://stand-in/v1", "m"), sorted((self.dir / "img").glob("*.png")))
        self.assertLessEqual(seen[0][0], remote_infer.WORKERS)
        self.assertGreater(max(n for _, n in seen), 1)


class ModelServer(BaseHTTPRequestHandler):
    def do_POST(self):
        self.server.hit.set()
        time.sleep(20)

    def log_message(self, *args):
        pass


class CancelProcess(base.Base):
    def start(self, **env):
        screenshots(self.dir / "in", 200)
        return subprocess.Popen(
            [sys.executable, runner.__file__, "run", str(self.dir / "in"), "--out", str(self.dir / "out")],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **env})

    def finish(self, process, *signals):
        started = time.monotonic()
        for i, s in enumerate(signals):
            if i:
                time.sleep(1)
            process.send_signal(s)  # does nothing once the process has ended
        _, err = process.communicate(timeout=30)
        self.assertLess(time.monotonic() - started, 2)
        report = json.loads((self.dir / "out" / "report.json").read_text())
        self.assertEqual((process.returncode, report["error"]["code"], len(report["images"])), (1, "aborted", 200))
        self.assertEqual(len(err.strip().splitlines()), 1, err)  # abandoned threads print nothing

    def test_while_queued_one_signal_is_enough(self):
        with runner.runner_lock(self.state):
            process = self.start(LOCAL_VLM_BASE_URL="http://127.0.0.1:9/v1")
            deadline = time.monotonic() + 60
            while not list((self.state / "queue").glob("[0-9]*")) and time.monotonic() < deadline:
                time.sleep(0.05)
            time.sleep(0.5)
            self.finish(process, signal.SIGINT, signal.SIGINT)

    def test_during_local_requests(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), ModelServer)
        server.hit, server.daemon_threads = threading.Event(), True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        process = self.start(LOCAL_VLM_BASE_URL="http://127.0.0.1:%d/v1" % server.server_port)
        self.assertTrue(server.hit.wait(60))
        self.finish(process, signal.SIGTERM)


class EarlyErrors(base.Base):
    def run_job(self):
        started = time.monotonic()
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            code = runner.command_run(self.dir / "in", self.dir / "out", 60)
        return code, json.loads((self.dir / "out" / "report.json").read_text()), time.monotonic() - started

    def test_settings_and_count_are_checked_before_any_decode(self):
        screenshots(self.dir / "in", 200)
        for extra, code_name, words in ((None, "config", "are required"), (None, "auth", "consent.py"),
                                        ("201.png", "too_many_images", "more than 200")):
            if code_name == "auth":
                os.environ.update(COLAB_TOKEN_PATH=str(self.dir / "none"), GOOGLE_CLOUD_QUOTA_PROJECT="p")
            if extra:
                shutil.copy(self.dir / "in" / "000.png", self.dir / "in" / extra)
            code, report, took = self.run_job()
            self.assertLess(took, 1)
            self.assertEqual((code, report["error"]["code"], report["images"], report["contrast_check"],
                              report["runtime_cleanup"]), (1, code_name, [], None, "not_started"))
            self.assertIn(words, report["error"]["message"])

    def test_nothing_readable_still_completes(self):
        (self.dir / "in").mkdir()
        (self.dir / "in" / "a.png").write_text("not an image")
        code, report, _ = self.run_job()
        self.assertEqual((code, report["status"], len(report["rejected_inputs"])), (0, "complete", 1))


class ParallelIntake(base.Base):
    def test_same_result_as_one_thread(self):
        source = self.dir / "in"
        screenshots(source, 12, (60, 40))
        (source / "002.png").write_text("not an image")
        (source / "005.png").write_bytes((source / "000.png").read_bytes()[:60])  # good header, broken body
        (source / "secret.png").write_text("x")
        os.symlink("000.png", source / "004a.png")
        results = []
        for workers in (1, 8):
            work = self.dir / ("work%d" % workers)
            with mock.patch.object(runner, "INTAKE_WORKERS", workers), \
                    mock.patch.dict(os.environ, {"LOCAL_VLM_BASE_URL": "x"}):
                names, rejected = runner.intake(source, work)
            results.append((names, rejected, [(p.name, p.read_bytes()) for p in sorted((work / "img").iterdir())]))
        self.assertEqual(results[0], results[1])
        self.assertEqual([r["file"] for r in results[0][1]], ["002.png", "004a.png", "005.png", "secret.png"])
        self.assertEqual([n for n, _ in results[0][2]], ["%04d.png" % i for i in range(10)])

    def test_a_link_swapped_in_after_selection_is_refused(self):
        screenshots(self.dir / "in", 1, (20, 20))
        os.symlink("000.png", self.dir / "in" / "link")
        with self.assertRaises(OSError) as caught, runner.open_image(self.dir / "in" / "link"):
            pass
        self.assertEqual(runner.refusal(caught.exception), "symlink")

    def test_200_images(self):
        screenshots(self.dir / "in", 200)
        started = time.monotonic()
        with mock.patch.dict(os.environ, {"LOCAL_VLM_BASE_URL": "x"}):
            self.assertEqual(len(runner.intake(self.dir / "in", self.dir / "work")[0]), 200)
        self.assertLess(time.monotonic() - started, 10)


def request(ident, name="decide_batch"):
    return {"jsonrpc": "2.0", "id": ident, "method": "tools/call", "params": {"name": name, "arguments": {}}}


class Mcp(unittest.TestCase):
    def serve(self, lines, tool, out=None):
        out = out or io.StringIO()
        with mock.patch.dict(dr.TOOLS, {"decide_batch": (tool, {})}):
            served = dr.serve(io.StringIO("".join(json.dumps(line) + "\n" for line in lines)), out)
        return served, out

    def test_calls_run_in_parallel_and_eof_drains(self):
        def slow():
            time.sleep(0.3)
            return {"ok": True}
        started = time.monotonic()
        served, out = self.serve([request(i) for i in range(5)] + [{"jsonrpc": "2.0", "id": "p", "method": "ping"}], slow)
        self.assertLess(time.monotonic() - started, 0.6)
        ids = [json.loads(line)["id"] for line in out.getvalue().splitlines()]
        self.assertEqual((served, ids[0], sorted(ids[1:])), (True, "p", [0, 1, 2, 3, 4]))

    def test_an_unexpected_exception_is_answered_and_spares_the_batch(self):
        results = iter([RuntimeError("boom"), {"ok": True}])

        def tool():
            value = next(results)
            if isinstance(value, Exception):
                raise value
            return value
        _, out = self.serve([[request(1), request(2)]], tool)
        first, second = json.loads(out.getvalue())
        self.assertEqual((first["id"], first["error"]["code"]), (1, -32603))
        self.assertEqual((second["id"], second["result"]["isError"]), (2, False))

    def test_a_gone_client_drops_calls_not_started(self):
        ran = []

        def slow():
            ran.append(1)
            time.sleep(0.1)
            return {"ok": True}

        class Broken(io.StringIO):
            def write(self, text):
                raise BrokenPipeError
        served, _ = self.serve([request(i) for i in range(40)], slow, Broken())
        self.assertFalse(served)
        self.assertLessEqual(len(ran), 2 * dr.WORKERS)


if __name__ == "__main__":
    unittest.main()
