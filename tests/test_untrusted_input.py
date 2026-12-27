"""Input the kit does not trust: the browser on the loopback port, the screenshot folder, the VM and error texts."""
import contextlib, errno, http.client, io, json, os, queue, shutil, signal, socket, struct, subprocess, sys, threading, time
import tempfile, unittest, urllib.error, urllib.parse, urllib.request, zlib
from unittest import mock
import helpers
import colab_runner as runner
import consent, drive_cache, remote_infer
import test_colab_visual_qa as base
import test_speed_and_cancel as speed
from PIL import Image

MARKER = "MADE-UP-PROXY-TOKEN"
FINDING = {"category": "overlap", "severity": "high", "where": "top", "detail": "d"}


def handshake_error(*_args, **_kw):
    import websocket
    raise websocket.WebSocketException("Handshake status 500 colab-runtime-proxy-token=%s %s" % (MARKER, "x" * 10000))


def png_header(width, height):
    """A PNG that announces its size and holds no pixels."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", b"") + chunk(b"IEND", b""))


class Receiver(unittest.TestCase):
    def start(self, timeout):
        addresses, out = queue.Queue(), {}

        def url(client, scope, redirect, state, verifier):
            addresses.put(redirect)
            return redirect

        def wait():
            try:
                out["query"] = consent.wait_for_redirect("mine", "v", {}, "s", timeout)[0]
            except ValueError as e:
                out["error"] = str(e)
        patched = mock.patch.object(consent, "authorization_url", url)
        patched.start()
        self.addCleanup(patched.stop)
        thread = threading.Thread(target=wait)
        with contextlib.redirect_stdout(io.StringIO()):
            thread.start()
            address = addresses.get(timeout=5)
        return address, thread, out

    def get(self, url):
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.read().decode()

    def test_only_the_redirect_of_this_sign_in_ends_the_wait(self):
        address, thread, out = self.start(30)
        for wrong in ("", "?code=x", "?state=other&code=x", "?state=mine", "favicon.ico?state=mine&code=x"):
            self.assertEqual(self.get(address + wrong)[0], 404, wrong)
        status, page = self.get(address + "?state=mine&code=x")
        self.assertEqual((status, page.startswith("Done.")), (200, True))
        thread.join(5)
        self.assertEqual(out, {"query": "state=mine&code=x"})

    def test_a_silent_connection_does_not_outlast_the_timeout(self):
        started = time.monotonic()
        address, thread, out = self.start(2)
        with socket.create_connection(("127.0.0.1", urllib.parse.urlsplit(address).port)):
            thread.join(8)
        self.assertLess(time.monotonic() - started, 6)
        self.assertIn("timed out", out["error"])

    def test_a_silent_connection_does_not_hold_up_the_redirect(self):
        address, thread, out = self.start(30)
        with socket.create_connection(("127.0.0.1", urllib.parse.urlsplit(address).port)):
            self.get(address + "?state=mine&code=x")
            thread.join(5)
        self.assertEqual(out, {"query": "state=mine&code=x"})

    def test_the_browser_gets_its_page_when_consent_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = os.path.join(tmp, "c.json")
            with open(client, "w") as f:
                json.dump({"installed": {"client_id": "i", "client_secret": "s"}}, f)
            program = subprocess.Popen(
                [sys.executable, "-u", str(helpers.ROOT / "modules" / "colab-visual-qa" / "consent.py"), "--scope",
                 "colab", "--client-secret", client, "--out", os.path.join(tmp, "t.json"), "--timeout", "30"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            with program:
                url = next(line for line in program.stdout if line.startswith("https://"))
                query = urllib.parse.parse_qs(urllib.parse.urlsplit(url.strip()).query)
                status, page = self.get("%s?state=%s&error=access_denied" % (query["redirect_uri"][0], query["state"][0]))
                _, err = program.communicate(timeout=10)
        self.assertEqual((status, page.startswith("The sign-in was not completed."), program.returncode), (200, True, 1))
        self.assertIn("access_denied", err)


class Intake(base.Base):
    def setUp(self):
        super().setUp()
        self.source = self.dir / "in"
        self.source.mkdir()
        os.environ["LOCAL_VLM_BASE_URL"] = "http://localhost:9/v1"

    def intake(self):
        names, rejected = runner.intake(self.source, self.dir / "work")
        return names, {r["file"]: r["reason"] for r in rejected}

    def test_only_regular_png_jpeg_and_webp_within_the_pixel_limit(self):
        for name in ("ok.png", "ok.jpg", "ok.webp"):
            Image.new("RGB", (20, 20), "white").save(self.source / name)
        Image.new("1", (2880, 17400), 1).save(self.source / "tall.png")
        (self.source / "a.png").write_text("%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\n%%EndComments\n")
        Image.new("RGB", (5, 5)).save(self.source / "bmp.png", format="BMP")
        os.mkfifo(self.source / "b.png")
        (self.source / "huge.png").write_bytes(png_header(13400, 13400))
        names, rejected = self.intake()
        self.assertEqual(names, ["ok.jpg", "ok.png", "ok.webp", "tall.png"])
        self.assertEqual(rejected, {"a.png": "unreadable image", "bmp.png": "unreadable image",
                                    "b.png": "not a regular file", "huge.png": runner.TOO_LARGE})

    def two_images_over_budget(self, during):
        for name in ("a.png", "b.png"):
            Image.new("RGB", (50, 50), "white").save(self.source / name)
        convert, save, live, most = Image.Image.convert, Image.Image.save, [0], [0]

        def held_convert(im, *args, **kw):
            live[0] += 1
            most[0] = max(most[0], live[0])
            during()
            return convert(im, *args, **kw)

        def released_save(im, *args, **kw):
            save(im, *args, **kw)
            live[0] -= 1
        for target, name, value in ((runner, "PIXEL_LIMIT", 3000), (Image.Image, "convert", held_convert),
                                    (Image.Image, "save", released_save)):
            mock.patch.object(target, name, value).start()
        return most

    def test_images_that_do_not_fit_together_wait_for_each_other(self):
        most = self.two_images_over_budget(lambda: time.sleep(0.2))
        self.assertEqual(self.intake(), (["a.png", "b.png"], {}))
        self.assertEqual(most, [1])

    def test_waiting_images_are_dropped_on_a_cancel(self):
        for name in ("c.png", "d.png"):
            Image.new("RGB", (50, 50), "white").save(self.source / name)
        opened = []

        def interrupt():
            opened.append(1)
            time.sleep(0.2)
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.5)
        self.two_images_over_budget(interrupt)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(runner.command_run(self.source, self.dir / "out", 60), 1)
        self.assertEqual(len(opened), 1)

    @unittest.skipUnless(sys.platform.startswith("linux"), "reads the peak memory from /proc")
    def test_peak_memory_does_not_grow_with_the_number_of_large_images(self):
        Image.new("RGB", (4000, 3000), "white").save(self.source / "000.png")  # 46 MiB decoded
        code = ("import sys, pathlib, colab_runner as r\n"
                "r.PIXEL_LIMIT = 13_000_000\n"
                "r.intake(sys.argv[1], pathlib.Path(sys.argv[2]))\n"
                "print(next(l for l in open('/proc/self/status') if l.startswith('VmHWM')).split()[1])")

        def peak(count):
            for i in range(1, count):
                shutil.copy(self.source / "000.png", self.source / ("%03d.png" % i))
            done = subprocess.run([sys.executable, "-c", code, str(self.source), str(self.dir / ("work%d" % count))],
                                  cwd=helpers.ROOT / "modules" / "colab-visual-qa", capture_output=True, text=True,
                                  check=True, timeout=120)
            return int(done.stdout) // 1024
        few, many = peak(2), peak(12)
        self.assertLess(many - few, 100, (few, many))

    def test_a_cancel_while_an_image_waits_ends_the_run(self):
        def interrupt():
            time.sleep(0.2)  # the other worker is waiting for its share by now
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.5)
        self.two_images_over_budget(interrupt)
        started = time.monotonic()
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(runner.command_run(self.source, self.dir / "out", 60), 1)
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(json.loads((self.dir / "out" / "report.json").read_text())["error"]["code"], "aborted")


PARITY = {**FINDING, "category": "layout_mismatch"}


class Results(base.Base):
    PLAN = [[0, 0, 0, 0], [0, 0, 1, 0]]  # one screen, one state, ios and android phones
    PLACE = {"axis": 1, "screen": 0, "cls": 0, "platforms": [0, 1], "images": [0, 1]}

    def merged(self, result):
        report = {"status": "failed", "rejected_inputs": [{"file": "\udcff.png", "reason": "unreadable image"}]}
        runner.merge(report, ["a.png", "b.png"], ["home"], self.PLAN, result, {0: ([], 0, 0), 1: ([], 0, 0)})
        runner.write_report(self.dir, report)
        return report, (self.dir / "report.json").read_text()

    def test_a_well_formed_result_is_merged_unchanged(self):
        image = {"findings": [FINDING], "pass2": "thinking"}
        report, _ = self.merged({"images": {"0000.png": image, "0001.png": {"error": True}, "other.png": image},
                                 "parity": {"comparisons": 9, "errors": 0, "findings": [{**self.PLACE, **PARITY}]}})
        self.assertEqual([(i["status"], i["pass2"], i["findings"]) for i in report["images"]],
                         [("ok", "thinking", [FINDING]), ("error", None, [])])
        self.assertEqual(report["parity"], {"comparisons": 1, "errors": 0, "findings": [
            {**self.PLACE, "screen": "home", "images": ["a.png", "b.png"], **PARITY}]})

    def test_a_result_out_of_shape_marks_the_image_and_copies_nothing(self):
        for finding in ({**FINDING, "extra": "COPIED"}, {**FINDING, "detail": "COPIED" + "x" * 10000},
                        {**FINDING, "where": "COPIED\ud800"}, {**FINDING, "category": ["COPIED"]}):
            report, text = self.merged({"images": {"0000.png": {"findings": [finding], "pass2": "none"}}})
            self.assertEqual([i["status"] for i in report["images"]], ["error", "error"])
            self.assertNotIn("COPIED", text)
        for image in ({"findings": [FINDING] * 9, "pass2": "none"}, {"findings": [], "pass2": "COPIED"},
                      {"error": 1}, ["COPIED"]):
            self.assertEqual(self.merged({"images": {"0000.png": image}})[0]["images"][0]["status"], "error")
        for result in ({}, {"images": []}, {"images": None, "parity": []}):
            report, _ = self.merged(result)
            self.assertEqual((report["status"], report["parity"]),
                             ("partial", {"comparisons": 1, "errors": 1, "findings": []}))

    def test_parity_places_come_from_the_host(self):
        bad = [{**self.PLACE, "images": [-1, 0]}, {**self.PLACE, "images": [0.0, 1]}, {**self.PLACE, "screen": False},
               {**self.PLACE, "axis": 3}, {**self.PLACE, "extra": 1}]
        report, _ = self.merged({"parity": {"errors": 0, "findings": [{**p, **PARITY} for p in bad]}})
        self.assertEqual(report["parity"], {"comparisons": 1, "errors": 5, "findings": []})
        report, _ = self.merged({"parity": {"errors": 0, "findings": [{**self.PLACE, **PARITY}] * 20000}})
        self.assertEqual(len(report["parity"]["findings"]), remote_infer.MAX_FINDINGS)
        for errors in (-1, 2, True, "0"):
            report, _ = self.merged({"parity": {"errors": errors, "findings": [{**self.PLACE, **PARITY}]}})
            self.assertEqual(report["parity"], {"comparisons": 1, "errors": 1, "findings": []})

    def test_the_answers_of_an_honest_run_pass(self):
        def ask(builders, mode):
            answers = {"pass1": {"findings": [{**FINDING, "where": "w" * 500, "bbox": [0, 0, 9, 9]}]},
                       "think": {"findings": [FINDING]}, "parity": {"findings": [
                           {**FINDING, "category": "layout_mismatch"}]},
                       "inventory": {"items": ["save"]}, "missing": {"missing": [0]}}
            return [json.dumps(answers[mode]) for build in builders if build()]
        (self.dir / "img").mkdir()
        for i in range(3):
            Image.new("RGB", (30, 30)).save(self.dir / "img" / ("%04d.png" % i))
        plan = [[0, 0, 0, 0], [0, 0, 1, 0], [0, 2, 3, 0]]
        result = json.loads(json.dumps(remote_infer.run(ask, self.dir / "img", [0, 0, 0], plan)))
        for image in result["images"].values():
            self.assertEqual(runner.checked_image(image), image)
        self.assertEqual(runner.checked_parity(result["parity"], plan), result["parity"])

    def test_the_vm_cannot_say_more_than_the_cache_needs(self):
        self.assertEqual(drive_cache.said({"reason": "r" * 1000}), "r" * 200)
        self.assertEqual(drive_cache.said({"reason": {"a": 1}}), "failed")


class ResultsFile(speed.Job):
    def test_a_result_that_is_not_an_object_fails_every_image_but_not_the_run(self):
        class Cloud(speed.SlowCloud):
            def execute(self, code):
                out = super().execute(code)
                if "remote_infer.py', " in code:
                    self.files["content/ukit/job/results.json"] = "[1]"
                return out
        code, report, _ = self.run_job(Cloud())
        self.assertEqual((code, report["status"], [i["status"] for i in report["images"]]), (0, "partial", ["error"]))


class CacheAnswer(speed.Job):
    def test_the_pack_answer_cannot_name_the_file_or_the_key(self):
        def pack(cloud):
            cloud.files["content/ukit/cache-pack.json"] = json.dumps(
                {"ok": True, "sha256": base.SHA, "size": 3, "id": "theirs", "key": "theirs"})
        self.assertEqual(self.run_job(speed.SlowCloud(pack=pack))[1]["cache"], "stored")
        entry = next(iter(json.loads((self.state / "drive-cache.json").read_text()).values()))
        self.assertNotIn("theirs", (entry["id"], entry["key"]))


class ErrorTexts(speed.Job):
    def output(self, cloud, **patches):
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(speed.contextlib, "redirect_stderr",
                                                               lambda stream: contextlib.nullcontext()):
            code, report, _ = self.run_job(cloud)
        text = (self.dir / "out" / "report.json").read_text() + err.getvalue()
        self.assertEqual(code, 1)
        self.assertNotIn(MARKER, text)
        self.assertLess(len(text), 3000)
        return report

    def test_a_rejected_runtime_keeps_its_reason(self):
        class Cloud(speed.SlowCloud):
            def execute(self, code):
                return "100\n" if "memory.total" in code else super().execute(code)
        report = self.output(Cloud())
        self.assertIn("rejected: VRAM ['100'] MiB", report["colab_outcomes"].values())

    def test_a_handshake_text_before_a_runtime_is_won(self):
        cloud = speed.SlowCloud()
        cloud.websocket = handshake_error
        report = self.output(cloud)
        self.assertIn("rejected: WebSocketException", report["colab_outcomes"].values())

    def test_a_handshake_text_after_the_race(self):
        report = self.output(speed.SlowCloud(infer=handshake_error))
        self.assertEqual(report["error"], {"code": "WebSocketException", "message": "WebSocketException"})

    def test_a_handshake_text_in_sweep(self):
        out = io.StringIO()
        with mock.patch.object(runner, "sweep_intents", handshake_error), contextlib.redirect_stdout(out):
            self.assertEqual(runner.command_sweep(), 1)
        self.assertEqual(json.loads(out.getvalue())["error"], "WebSocketException")

    def test_an_unusable_state_dir_is_still_explained(self):
        (self.dir / "file").write_text("x")
        os.environ["STATE_DIR"] = str(self.dir / "file")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(runner.command_sweep(), 1)
        self.assertIn(str(self.dir / "file"), json.loads(out.getvalue())["error"])

    def test_system_errors_keep_their_text_and_others_their_name(self):
        refused = OSError(errno.ECONNREFUSED, "Connection refused")
        self.assertIn("Connection refused", runner.why(urllib.error.URLError(refused)))
        self.assertEqual(runner.why(urllib.error.URLError("https://x/?token=" + MARKER)), "URLError")
        self.assertEqual(runner.why(http.client.InvalidURL(MARKER)), "InvalidURL")

    def test_a_kernel_error_name_is_checked(self):
        for ename, shown in (("MemoryError", "MemoryError"), ("see https://x/" + MARKER, "Error"), ("", "Error"),
                             ("a" * 81, "Error"), (7, "Error")):
            inbox = []
            kernel = runner.Kernel.__new__(runner.Kernel)

            def send(raw):
                parent = {"msg_id": json.loads(raw)["header"]["msg_id"]}
                for kind, content in (("error", {"ename": ename}), ("execute_reply", {"status": "error", "ename": ename}),
                                      ("status", {"execution_state": "idle"})):
                    inbox.append(json.dumps({"parent_header": parent, "header": {"msg_type": kind}, "content": content}))
            kernel.socket, kernel.session = mock.Mock(send=send, recv=lambda: inbox.pop(0)), "s"
            kernel.timeout_error = TimeoutError
            with self.assertRaises(runner.JobError) as raised:
                kernel.run("x")
            self.assertEqual(str(raised.exception), "remote step failed: " + shown)

    def test_a_bad_race_window_is_explained(self):
        os.environ["RACE_WINDOW_SECONDS"] = "abc"
        report = self.run_job(speed.SlowCloud())[1]
        self.assertEqual(report["error"], {"code": "config", "message": "RACE_WINDOW_SECONDS must be a whole number"})

    def test_a_reply_cut_short_does_not_stop_the_cleanup(self):
        def send(method, url, headers=None, data=None, timeout=60):
            raise http.client.IncompleteRead(b"half")
        colab = runner.Colab("t", "p", send)
        colab.token, colab.minted = "t", time.monotonic()
        with self.assertRaises(ConnectionResetError):
            colab.call("GET", "runtimes/x")
        self.assertFalse(colab.delete("runtimes/x", tries=2))


class Answers(unittest.TestCase):
    def test_load_json_raises_only_value_error(self):
        for text in (None, 7, ["x"], chr(96) * 3 + "{}" + chr(96) * 3, "[" * 100000):
            with self.assertRaises(ValueError):
                remote_infer.load_json(text)


if __name__ == "__main__":
    unittest.main()
