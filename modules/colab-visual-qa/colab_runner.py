#!/usr/bin/env python3
"""Batch visual inspection of screenshots on a Colab GPU through the official Public Colab API.

  colab_runner.py run <input_dir> --out <out_dir>   # inspect; writes report.json and SHA256SUMS
  colab_runner.py sweep                             # release runtimes left behind by a crashed run

Env: COLAB_TOKEN_PATH, GOOGLE_CLOUD_QUOTA_PROJECT, DRIVE_TOKEN_PATH (optional cache), LOCAL_VLM_BASE_URL and
LOCAL_VLM_MODEL (optional fallback), STATE_DIR (~/.cache/ultra-kit/colab-qa), VLM_MODEL, VLLM_PACKAGE,
RACE_WINDOW_SECONDS (180), HANDOFF_GRACE_SECONDS (180).
"""
import argparse, base64, contextlib, errno, fcntl, fnmatch, hashlib, http.client, json, os, re, signal, sys, tarfile
import stat, tempfile, threading, time, urllib.error, urllib.parse, urllib.request, uuid, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import drive_cache, remote_infer  # noqa: E402  (siblings; the folder name is not a Python package)
# contrast (numpy), Pillow and websocket-client are imported inside "run", so --help and sweep need only the stdlib

COLAB_HOST = "colaboratory.googleapis.com"
# name -> (accelerator, shape) of runtimeSpec. Order is the tie-break.
SKUS = {"G4": ("G4", "SHAPE_STANDARD"), "A100-80GB": ("A100", "SHAPE_HIGHMEM"), "H100": ("H100", "SHAPE_STANDARD")}
MIN_VRAM_MIB = 75000
POLL, DRAIN_WINDOW, ORPHAN_AGE = 3, 300, 600
WARM_MAX_AGE, VM_LIFETIME, WATCHDOG_MARGIN = 4800, 7800, 600
MAX_IMAGES, PART = 200, 8 << 20
INTAKE_WORKERS = 8
PIXEL_LIMIT = 178_956_970  # per image (Pillow refuses more when it opens one) and for all images decoded at once
TOO_LARGE = "too large (over 178 megapixels); split the capture"
FORMATS = ("PNG", "JPEG", "WEBP")
CANCELS = (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)
BASE = "/content/ukit"
EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
SECRET_NAMES = (".env*", "*.pem", "*.key", "*secret*", "*token*", "*credential*")
TICKET = re.compile(r"[0-9]{19}-[0-9]+")


class Abort(BaseException):
    """SIGTERM or the job deadline. BaseException so that no "except Exception" swallows it."""


class Cancel:
    """Handler of SIGINT, SIGTERM and SIGALRM for one run. The first one is enough: later ones are ignored.
    Once the inspection result is held it only stops optional work (the cache save and unmeasured contrast).
    While a runtime is being released it is only remembered, and ends the run after the deletes."""

    def __init__(self):
        self.stop, self.held, self.saving = threading.Event(), False, False
        self.releasing, self.late = False, None

    def __call__(self, signum, frame):
        for s in CANCELS:
            signal.signal(s, signal.SIG_IGN)
        self.stop.set()
        if self.releasing:
            self.late = signum
        elif self.saving or not self.held:
            self.throw(signum)

    @staticmethod
    def throw(signum):
        raise KeyboardInterrupt() if signum == signal.SIGINT else Abort()

    @contextlib.contextmanager
    def release(self):
        self.releasing = True
        try:
            yield
        finally:  # also when a delete failed: a cancel must not fall through to the local model
            self.releasing = False
            if self.late and not self.held:
                self.throw(self.late)


class JobError(Exception):
    def __init__(self, code, message=""):
        super().__init__(message or code)
        self.code = code


class ApiError(Exception):
    def __init__(self, status):
        super().__init__("Colab API HTTP %s" % status)
        self.status = status


def why(error):
    """An exception as far as the kit may repeat it: other texts can quote a URL with a token, or a whole response."""
    ours = isinstance(error, (JobError, ApiError, remote_infer.NoAnswer))
    if not ours and isinstance(error, urllib.error.URLError) and isinstance(error.reason, BaseException):
        error = error.reason
    if ours or (isinstance(error, OSError) and error.errno is not None):
        return str(error)[:500]
    return drive_cache.why(error)  # an HTTP status, else the type name


def error_name(name):
    """The exception name a kernel reports is text from the VM."""
    return name if isinstance(name, str) and name.isidentifier() and len(name) <= 80 else "Error"


def env(name, default=None):
    return os.environ.get(name) or default


def model_name():
    return env("VLM_MODEL", "Qwen/Qwen3.8-27B")


def vllm_package():
    return env("VLLM_PACKAGE", "vllm==0.34.0")


def state_dir():
    path = Path(env("STATE_DIR", "~/.cache/ultra-kit/colab-qa")).expanduser()
    for d in (path, path / "queue", path / "intents"):
        d.mkdir(mode=0o700, parents=True, exist_ok=True)
        os.chmod(d, 0o700)
    return path


def save_json(path, value):
    """Durable atomic write."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(value, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


# ---- Public Colab API ----

class Colab:
    def __init__(self, token_path=None, quota_project=None, send=None):
        self.token_path = token_path or env("COLAB_TOKEN_PATH")
        self.project = quota_project or env("GOOGLE_CLOUD_QUOTA_PROJECT")
        if not (self.token_path and self.project):
            raise JobError("config", "COLAB_TOKEN_PATH and GOOGLE_CLOUD_QUOTA_PROJECT are required")
        self.send = send or drive_cache.http
        self.token, self.minted = None, 0

    def check_token(self):
        """The token file is readable and complete. No network."""
        try:
            drive_cache.saved_token(self.token_path)
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise self.sign_in_again(e)

    def authenticate(self):
        self.check_token()
        try:
            self.token, self.minted = drive_cache.access_token(self.token_path, self.send), time.monotonic()
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:  # HTTPError is an OSError
            if isinstance(e, urllib.error.HTTPError) and e.code in (400, 401):
                raise self.sign_in_again(e)
            raise JobError("auth", "no token could be obtained from Google's token endpoint (%s); retry later"
                           % drive_cache.why(e))

    def sign_in_again(self, error):
        return JobError("auth", "Colab OAuth token failed (%s); sign in again with: python3 "
                        "modules/colab-visual-qa/consent.py --scope colab --client-secret <client.json> --out %s"
                        % (drive_cache.why(error), self.token_path))

    def call(self, method, path, params=None, body=None):
        if self.token is None or time.monotonic() - self.minted > 2400:
            self.authenticate()
        url = "https://%s/v1beta/%s" % (COLAB_HOST, path)
        if params:
            url += "?" + urllib.parse.urlencode(params)
        # the quota project header goes to this host only
        headers = {"Authorization": "Bearer " + self.token, "x-goog-user-project": self.project,
                   "Content-Type": "application/json"}
        try:
            _, data = self.send(method, url, headers, None if body is None else json.dumps(body).encode())
        except urllib.error.HTTPError as e:
            e.close()
            raise ApiError(e.code)
        except http.client.HTTPException:  # as an OSError, so that delete() tries again and cleanup finishes
            raise ConnectionResetError(errno.ECONNRESET, "Colab API answer cut short") from None
        return json.loads(data) if data else {}

    def create(self, intent):
        accelerator, shape = SKUS[intent["sku"]]
        return self.call("POST", "runtimes", {"runtimeId": intent["runtime"].split("/")[1], "requestId": intent["id"]},
                         {"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": accelerator, "shape": shape}})

    def get(self, name):
        """The resource, or None when the service answers 404."""
        try:
            return self.call("GET", name)
        except ApiError as e:
            if e.status == 404:
                return None
            raise

    def delete(self, name, tries=10):
        """True only when a GET answered 404 after the DELETE (teardown is asynchronous)."""
        for attempt in range(tries):
            try:
                if self.get(name) is None:
                    return True
                if attempt % 3 == 0:
                    try:
                        self.call("DELETE", name)
                    except ApiError as e:
                        if e.status != 404:
                            raise
            except (ApiError, JobError, OSError, ValueError):
                pass
            if attempt + 1 < tries:
                time.sleep(POLL)
        return False

    def connection(self, name):
        info = (self.get(name) or {}).get("connectionInfo") or {}
        if not (info.get("url") and info.get("token")):
            raise JobError("connection", "runtime has no connection info")
        return info["url"].rstrip("/"), info["token"]


# ---- runtime proxy: contents API and Jupyter kernel ----

class Proxy:
    """One keep-alive connection to the runtime's Jupyter server."""

    def __init__(self, url, token):
        self.url, self.token = url, token
        parsed = urllib.parse.urlsplit(url)
        self.host, self.prefix = parsed.netloc, parsed.path.rstrip("/")
        self.secure = parsed.scheme != "http"  # Colab is always https
        self.connection = None
        self.headers = {"X-Colab-Runtime-Proxy-Token": token, "X-Colab-Client-Agent": "colab-cli",
                        "Content-Type": "application/json"}

    def request(self, method, path, body=None, params=None):
        query = urllib.parse.urlencode({"authuser": "0", "colab-runtime-proxy-token": self.token, **(params or {})})
        data = None if body is None else json.dumps(body).encode()
        if self.connection is None:
            kind = http.client.HTTPSConnection if self.secure else http.client.HTTPConnection
            self.connection = kind(self.host, timeout=300)
        try:
            self.connection.request(method, "%s/api/%s?%s" % (self.prefix, path, query), data, self.headers)
            response = self.connection.getresponse()
            answer = response.read()
        except (OSError, http.client.HTTPException):
            self.close()
            raise
        if response.status >= 300:
            raise JobError("runtime_http", "runtime proxy HTTP %d" % response.status)
        return json.loads(answer) if answer else None

    def write(self, path, data):
        self.request("PUT", "contents/" + path.lstrip("/"),
                     {"type": "file", "format": "base64", "content": base64.b64encode(data).decode()})

    def write_json(self, path, value):
        self.write(path, json.dumps(value).encode())

    def mkdir(self, path):
        self.request("PUT", "contents/" + path.lstrip("/"), {"type": "directory"})

    def read_json(self, path):
        found = self.request("GET", "contents/" + path.lstrip("/"), params={"type": "file", "format": "text", "content": "1"})
        return json.loads(found["content"])

    def close(self):
        if self.connection:
            self.connection.close()
            self.connection = None


class Kernel:
    def __init__(self, proxy, kernel_id=None):
        import websocket  # websocket-client
        self.id = kernel_id or proxy.request("POST", "kernels", {})["id"]
        self.session = uuid.uuid4().hex
        query = urllib.parse.urlencode({"session_id": self.session, "authuser": "0",
                                        "colab-runtime-proxy-token": proxy.token})
        self.socket = websocket.create_connection(
            "%s://%s%s/api/kernels/%s/channels?%s" % ("wss" if proxy.secure else "ws", proxy.host, proxy.prefix, self.id, query),
            header=["%s: %s" % (k, v) for k, v in proxy.headers.items() if k.startswith("X-")], timeout=30)
        self.timeout_error = websocket.WebSocketTimeoutException

    def run(self, code, timeout=900):
        """Runs one cell and returns its stdout. Raises on a kernel error, timeout or lost connection."""
        msg_id = uuid.uuid4().hex
        self.socket.send(json.dumps({
            "channel": "shell", "metadata": {}, "parent_header": {}, "buffers": [],
            "header": {"msg_id": msg_id, "msg_type": "execute_request", "session": self.session, "username": "ukit",
                       "version": "5.3"},
            "content": {"code": code, "silent": False, "store_history": False, "allow_stdin": False,
                        "user_expressions": {}, "stop_on_error": True}}))
        deadline, out, failed, idle, replied = time.monotonic() + timeout, [], None, False, False
        while not (idle and replied):
            if time.monotonic() > deadline:
                raise JobError("kernel_timeout")
            try:
                raw = self.socket.recv()
            except self.timeout_error:
                self.socket.ping()
                continue
            if not raw:
                raise JobError("kernel_lost")
            message = json.loads(raw)
            if message.get("parent_header", {}).get("msg_id") != msg_id:
                continue
            kind, content = message["header"]["msg_type"], message.get("content", {})
            if kind == "stream" and content.get("name") == "stdout":
                out.append(content.get("text", ""))
            elif kind == "error":
                failed = error_name(content.get("ename"))
            elif kind == "status" and content.get("execution_state") == "idle":
                idle = True
            elif kind == "execute_reply":
                replied = True
                if content.get("status") != "ok":
                    failed = failed or error_name(content.get("ename"))
        if failed:
            raise JobError("remote_step", "remote step failed: " + failed)
        return "".join(out)

    def close(self):
        with contextlib.suppress(Exception):
            self.socket.close()


# ---- intents, race, sweep ----

def intent_path(state, intent):
    return state / "intents" / (intent["id"] + ".json")


def drop_intent(state, intent):
    intent_path(state, intent).unlink(missing_ok=True)


def release(colab, state, intent):
    if colab.delete(intent["runtime"]):
        drop_intent(state, intent)
        return True
    return False


def operation_state(colab, intent):
    """(done, error) of the create operation; (None, None) when it is unknown."""
    if not intent.get("operation"):
        return None, None
    op = colab.get(intent["operation"])
    if op is None:
        return None, None
    return bool(op.get("done")), op.get("error")


class Race:
    """Every SKU is requested at once; one verified runtime is used and every other one is deleted."""

    def __init__(self, colab, state):
        self.colab, self.state, self.flying, self.thread = colab, state, {}, None
        self.outcomes, self.mine = {}, []

    def submit(self):
        for sku in SKUS:
            request_id = str(uuid.uuid4())
            intent = {"id": request_id, "sku": sku, "runtime": "runtimes/ukit-" + uuid.UUID(request_id).hex,
                      "operation": None, "created_at": time.time()}
            save_json(intent_path(self.state, intent), intent)  # on disk before anything can be allocated
            self.mine.append(intent)
            try:
                op = self.colab.create(intent)
            except ApiError as e:
                self.outcomes[sku] = "HTTP %s" % e.status
                if e.status in (429, 503) or (400 <= e.status < 500 and e.status not in (408, 409)):
                    drop_intent(self.state, intent)  # refused: nothing will appear
                continue
            except (JobError, OSError, ValueError) as e:
                self.outcomes[sku] = type(e).__name__  # outcome unknown: the intent stays for a sweep
                continue
            intent["operation"] = op.get("name")
            save_json(intent_path(self.state, intent), intent)
            self.flying[sku] = {"intent": intent, "since": time.monotonic()}

    def poll(self):
        """One pass: intents whose operation finished successfully, removed from flying."""
        ready = []
        for sku in list(self.flying):
            intent = self.flying[sku]["intent"]
            try:
                done, error = operation_state(self.colab, intent)
            except (ApiError, JobError, OSError, ValueError):
                continue
            if not done:
                continue
            del self.flying[sku]
            if error:
                self.outcomes[sku] = "operation error %s" % error.get("code")
                drop_intent(self.state, intent)
            else:
                ready.append(intent)
        return ready

    def winner(self, window, verify):
        """(intent, session) of the first runtime that passes verify, or None."""
        deadline, ready = time.monotonic() + window, []
        self.submit()
        while True:
            ready += self.poll()
            while ready:
                intent = ready.pop(0)
                try:
                    session = verify(intent)
                except Exception as e:  # including websocket errors: try the next runtime
                    self.outcomes[intent["sku"]] = "rejected: %s" % why(e)
                    release(self.colab, self.state, intent)
                    continue
                self.drain(ready)
                return intent, session
            if not self.flying or time.monotonic() > deadline:
                return None
            time.sleep(POLL)

    def drain(self, extra):
        """Delete losers as they arrive. The API cannot cancel an operation, so wait (bounded) until it is done."""
        def loop(extra):
            for intent in extra:
                release(self.colab, self.state, intent)
            while self.flying and any(time.monotonic() < f["since"] + DRAIN_WINDOW for f in self.flying.values()):
                for intent in self.poll():
                    release(self.colab, self.state, intent)
                if self.flying:
                    time.sleep(POLL)
        self.thread = threading.Thread(target=loop, args=(list(extra),), daemon=True)
        self.thread.start()

    def finish(self, keep=None):
        """Waits for the drain and releases what an interrupted race left. -> True when nothing but keep remains.
        Whatever is still flying or unconfirmed keeps its intent file for the next sweep."""
        if self.thread is None and self.flying:
            self.drain([])
        if self.thread:
            self.thread.join(DRAIN_WINDOW + 60)
        clean = True
        for intent in self.mine:
            if intent["id"] == keep or not intent_path(self.state, intent).exists():
                continue
            # only an allocation that is known to have finished can be confirmed gone
            if intent["sku"] in self.flying or not intent.get("operation") or not release(self.colab, self.state, intent):
                clean = False
        return clean


def lease_path(state):
    return state / "warm_lease.json"


def live_lease(state):
    lease = load_json(lease_path(state))
    if lease and time.time() < lease.get("expires", 0) and time.time() - lease.get("created_at", 0) < WARM_MAX_AGE:
        return lease
    lease_path(state).unlink(missing_ok=True)  # its intent stays and is swept
    return None


def sweep_intents(colab_factory, state):
    """Releases every runtime recorded on disk except the warm one. Caller holds runner.lock."""
    result = {"swept_intents": 0, "confirmed_404": 0, "still_in_flight": 0}
    lease = live_lease(state)
    paths = [p for p in sorted((state / "intents").glob("*.json")) if not (lease and p.stem == lease["intent"]["id"])]
    if not paths:
        return result
    colab = colab_factory()
    colab.authenticate()  # one clear sign-in error instead of every intent looking "in flight"
    for path in paths:
        intent = load_json(path)
        if not intent:
            continue
        result["swept_intents"] += 1
        try:
            done, error = operation_state(colab, intent)
            if done is False:
                gone = False  # may still allocate
            elif error:
                gone = True
            elif colab.get(intent["runtime"]) is not None:
                gone = colab.delete(intent["runtime"])
            else:
                # absent: final once the operation is done, else only after the grace period
                gone = done is True or time.time() - intent["created_at"] > ORPHAN_AGE
        except (ApiError, JobError, OSError, ValueError, KeyError):
            gone = False
        if gone:
            path.unlink(missing_ok=True)
            result["confirmed_404"] += 1
        else:
            result["still_in_flight"] += 1
    return result


# ---- queue ----

def take_ticket(state):
    """A file whose flock the kernel releases however this process dies."""
    name = "%019d-%d" % (time.time_ns(), os.getpid())
    tmp = state / "queue" / (".tmp-" + name)
    fd = os.open(tmp, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(fd, fcntl.LOCK_EX)
    os.rename(tmp, state / "queue" / name)
    return fd, state / "queue" / name


def probe_queue(state, own=None):
    """(number of live waiters, dead tickets removed)."""
    waiting = removed = 0
    for path in (state / "queue").iterdir():
        if not TICKET.fullmatch(path.name) or path.name == own:
            continue
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            path.unlink(missing_ok=True)
            removed += 1
        except BlockingIOError:
            waiting += 1
        finally:
            os.close(fd)
    return waiting, removed


@contextlib.contextmanager
def runner_lock(state, blocking=True):
    fd = os.open(state / "runner.lock", os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True
    finally:
        os.close(fd)


# ---- intake ----

class NotRegular(Exception):
    pass


@contextlib.contextmanager
def open_image(path):
    """A regular PNG, JPEG or WebP file, opened without following a symlink, also one swapped in after selection.
    Only the header is read until the caller asks for pixels."""
    from PIL import Image
    # O_NONBLOCK: opening a FIFO would wait for a writer
    with open(path, "rb", opener=lambda p, flags: os.open(p, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as f:
        if not stat.S_ISREG(os.fstat(f.fileno()).st_mode):
            raise NotRegular()
        with Image.open(f, formats=FORMATS) as im:
            yield im


def refusal(error):
    from PIL import Image
    if isinstance(error, NotRegular):
        return "not a regular file"
    if isinstance(error, Image.DecompressionBombError):
        return TOO_LARGE
    return "symlink" if isinstance(error, OSError) and error.errno == errno.ELOOP else "unreadable image"


class Budget:
    """Pixels held by the images being decoded. An image that does not fit waits for the others."""

    def __init__(self, total):
        self.total, self.free, self.closed = total, total, False
        self.changed = threading.Condition()

    @contextlib.contextmanager
    def share(self, pixels):
        """Yields False when the run was cancelled while waiting."""
        pixels = min(pixels, self.total)  # one image alone always gets its turn
        with self.changed:
            self.changed.wait_for(lambda: self.closed or pixels <= self.free)
            granted = not self.closed
            if granted:
                self.free -= pixels
        try:
            yield granted
        finally:
            if granted:
                with self.changed:
                    self.free += pixels
                    self.changed.notify_all()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()


def intake(input_dir, work):
    """Copies the screenshots as metadata-free work/img/NNNN.png. -> (relative names, rejected).
    The cheap checks (image count, settings) come before any pixel is decoded."""
    from PIL import Image  # a missing Pillow is reported, not taken for unreadable images
    warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)  # the limit is PIXEL_LIMIT
    Image.core.set_block_size(64 << 20)  # glibc returns freed blocks above 32 MiB at once, not per thread later
    root, entries, readable = Path(input_dir), [], 0  # entries: (name, path to decode, why rejected), walk order
    (work / "img").mkdir(parents=True)
    (work / "staging").mkdir(mode=0o700)
    for folder, dirs, files in os.walk(root):
        dirs.sort()
        links = [d for d in dirs if os.path.islink(os.path.join(folder, d))]
        for name in sorted(files + links):
            path = Path(folder) / name
            rel = path.relative_to(root).as_posix()
            if path.is_symlink():
                entries.append((rel, None, "symlink"))
            elif any(fnmatch.fnmatch(part.lower(), pattern) for part in rel.split("/") for pattern in SECRET_NAMES):
                entries.append((rel, None, "secret-like name"))
            elif name.lower().endswith(EXTENSIONS):
                try:
                    with open_image(path):
                        pass  # header only
                except Exception as e:
                    entries.append((rel, None, refusal(e)))
                    continue
                readable += 1
                if readable > MAX_IMAGES:
                    raise JobError("too_many_images", "more than %d images" % MAX_IMAGES)
                entries.append((rel, path, None))
    if readable and not env("LOCAL_VLM_BASE_URL"):  # nothing to fall back on: fail before the work, not after it
        Colab().check_token()

    budget = Budget(PIXEL_LIMIT)

    def clean(entry):
        index, (_, path, reason) = entry
        if path is None:
            return reason
        try:
            with open_image(path) as im, budget.share(im.width * im.height) as granted:
                if not granted:
                    return "cancelled"  # never reported: the run is ending
                copy = im.convert("RGB")
                im.close()  # the decoded original, before the copy is encoded
                copy.info.clear()
                copy.save(work / "staging" / ("%d.png" % index))
                del copy  # before the share is given back
        except Exception as e:
            return refusal(e)

    pool = ThreadPoolExecutor(INTAKE_WORKERS)
    try:
        reasons = list(pool.map(clean, enumerate(entries)))
    finally:  # on a cancel: drop what has not started, wait for the images in progress
        budget.close()  # cancel_futures does not reach workers that already wait
        pool.shutdown(cancel_futures=True)
    names, rejected = [], []
    for index, ((rel, _, _), reason) in enumerate(zip(entries, reasons)):
        if reason:
            rejected.append({"file": rel, "reason": reason})
        else:
            os.replace(work / "staging" / ("%d.png" % index), work / "img" / ("%04d.png" % len(names)))
            names.append(rel)
    return names, rejected


def layout(names):
    """groups (same folder) and parity entries from <screen>/<platform>-<class>/<state>.<ext>."""
    folders = [n.rpartition("/")[0] for n in names]
    group_ids = {f: i for i, f in enumerate(dict.fromkeys(folders))}
    screens, states, parity, seen = {}, {}, [], set()
    for name in names:
        parts, entry = name.split("/"), None
        if len(parts) >= 3:
            platform, _, cls = parts[-2].partition("-")
            if platform in remote_infer.PLATFORMS and cls in remote_infer.CLASSES:
                c, p = remote_infer.CLASSES.index(cls), remote_infer.PLATFORMS.index(platform)
                if p in remote_infer.REFERENCE[c]:
                    screen = screens.setdefault("/".join(parts[:-2]), len(screens))
                    state = states.setdefault(Path(parts[-1]).stem, len(states))
                    entry = [screen, c, p, state]
        if entry and tuple(entry) in seen:
            entry = None
        if entry:
            seen.add(tuple(entry))
        parity.append(entry)
    return [group_ids[f] for f in folders], parity, list(screens)


# ---- one job on Colab ----

WATCHDOG = """import os, threading, time
os.makedirs(%(base)r, exist_ok=True)
open(%(base)r + '/deadline', 'w').write(str(time.time() + %(seconds)d))
from google.colab import runtime
def ukit_watch(start=time.time()):
    try:
        deadline = float(open(%(base)r + '/deadline').read())
    except (OSError, ValueError):
        deadline = start + 3600
    if time.time() > min(deadline, start + %(lifetime)d):
        runtime.unassign()
    else:
        t = threading.Timer(10, ukit_watch); t.daemon = True; t.start()
ukit_watch()
"""

SERVE = """import os, subprocess, sys, time, urllib.request
env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS='1', TQDM_DISABLE='1',
           VLLM_CACHE_ROOT=%(cache)r + '/vllm', TRITON_CACHE_DIR=%(cache)r + '/triton', TORCHINDUCTOR_CACHE_DIR=%(cache)r + '/inductor')
ukit_server = subprocess.Popen(['vllm', 'serve', %(model)r, '--host', '127.0.0.1', '--port', '8000', '--max-model-len', '32768',
    '--limit-mm-per-prompt', '{"image": 4}', '--no-enable-prefix-caching', '--mm-processor-cache-gb', '0'],
    env=env, stdout=open(%(base)r + '/server.log', 'ab'), stderr=subprocess.STDOUT, start_new_session=True)
while True:
    assert ukit_server.poll() is None, 'model server exited'
    try:
        urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=5).close()
        break
    except OSError:
        time.sleep(3)
"""

ALIVE = "import urllib.request\nurllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=10).close()"
WIPE = "import shutil, os\nshutil.rmtree(%r, ignore_errors=True)\nassert not os.path.exists(%r)" % (BASE + "/job", BASE + "/job")


def set_deadline(kernel, seconds):
    kernel.run("import time\nopen(%r, 'w').write(str(time.time() + %d))" % (BASE + "/deadline", seconds), 60)


class Session:
    def __init__(self, colab, intent, kernel_id=None):
        self.colab, self.intent = colab, intent
        self.proxy = Proxy(*colab.connection(intent["runtime"]))
        self.kernel = Kernel(self.proxy, kernel_id)

    def refresh_proxy(self):
        """The proxy token is short-lived: fetch a new one before using the contents API after a long step."""
        self.proxy.close()
        self.proxy = Proxy(*self.colab.connection(self.intent["runtime"]))

    def close(self):
        self.kernel.close()
        self.proxy.close()


def verify_runtime(colab, intent, timeout):
    """Right machine, enough VRAM, watchdog armed. Runs before any screenshot leaves this host."""
    accelerator, shape = SKUS[intent["sku"]]
    spec = (colab.get(intent["runtime"]) or {}).get("runtimeSpec") or {}
    if spec.get("accelerator") != accelerator or (shape == "SHAPE_HIGHMEM" and spec.get("shape") != shape):
        raise JobError("gpu_shape", "runtime shape %s" % spec)
    session = Session(colab, intent)
    try:
        lines = session.kernel.run("import subprocess\nprint(subprocess.check_output(['nvidia-smi', "
                                   "'--query-gpu=memory.total', '--format=csv,noheader,nounits'], text=True))", 90).split()
        if not lines or not all(x.isascii() and x.isdigit() for x in lines):
            raise JobError("gpu_shape", "VRAM unreadable")
        if min(map(int, lines)) < MIN_VRAM_MIB:
            raise JobError("gpu_shape", "VRAM %s MiB" % lines)
        session.kernel.run(WATCHDOG % {"base": BASE, "seconds": timeout + WATCHDOG_MARGIN, "lifetime": VM_LIFETIME}, 60)
    except BaseException:
        session.close()
        raise
    return session


def report_cache(report, cache):
    if cache.status != "miss":  # "miss" is not settled until the save
        report["cache"] = cache.status
    if cache.status == "fallback_cold":
        report["cache_note"] = cache.note


def save_cache(cache, cancel, report):
    """The optional save, after the result is held. A cancel or the deadline cuts it off without failing the job.
    -> False when the runtime must not be handed on."""
    reusable, cut = True, "save: cut off by a signal or the deadline"
    try:
        try:
            cancel.saving = True
            if not cancel.stop.is_set():
                reusable = cache.push()
            elif cache.status in ("miss", "fallback_cold"):
                cache.fall_back(cut)
        finally:
            cancel.saving = False
    except (Abort, KeyboardInterrupt):
        reusable = False  # the kernel may still be busy
        if cache.status != "stored":
            cache.fall_back(cut)
    report_cache(report, cache)
    return reusable


def cold_setup(session, intent, state, report):
    """Cache restore, packages, model server. -> the Cache, whose save is still to come."""
    kernel = session.kernel
    session.proxy.mkdir(BASE)
    for name in ("remote_infer.py", "drive_cache.py"):
        session.proxy.write(BASE + "/" + name, (HERE / name).read_bytes())
    identity = kernel.run("import sys, subprocess\nprint(sys.version)\nprint(subprocess.check_output(['nvidia-smi', "
                          "'--query-gpu=name,driver_version', '--format=csv,noheader'], text=True))", 90)
    key = hashlib.sha256(json.dumps([identity, vllm_package(), model_name()]).encode()).hexdigest()

    def step(name):
        kernel.run("import subprocess, sys\nsubprocess.run([sys.executable, %r, %r, %r], check=True, timeout=900)"
                   % (BASE + "/drive_cache.py", name, BASE), 960)

    def put(name, value):
        kernel.run("import os\nos.makedirs(%r, mode=0o700, exist_ok=True)" % (BASE + "/auth"), 60)
        session.proxy.write_json(BASE + "/" + name, value)

    def purge():
        kernel.run("import os, shutil\nshutil.rmtree(%r, ignore_errors=True)\nassert not os.path.exists(%r)"
                   % (BASE + "/auth", BASE + "/auth"), 60)

    cache = drive_cache.Cache(env("DRIVE_TOKEN_PATH"), state, intent["sku"], key, step, put,
                              lambda name: session.proxy.read_json(BASE + "/" + name), purge)
    cache.restore()  # leaves no token on the VM, or raises
    report_cache(report, cache)

    def install(force):
        args = ["-m", "pip", "install", "-q"] + (["--force-reinstall"] if force else []) + [vllm_package()]
        kernel.run("import subprocess, sys\nsubprocess.run([sys.executable] + %r, check=True)" % args, 1800)

    def serve():
        kernel.run(SERVE % {"cache": BASE + "-compile", "model": model_name(), "base": BASE}, 1800)

    try:
        install(force=cache.pulled and cache.status != "hit")
        serve()
    except JobError:
        if cache.status != "hit":
            raise
        cache.forget()
        kernel.run("import shutil\nif 'ukit_server' in globals():\n    ukit_server.kill()\n    ukit_server.wait()\n"
                   "shutil.rmtree(%r, ignore_errors=True)" % (BASE + "-compile"), 120)
        install(force=True)
        serve()
    report_cache(report, cache)
    session.refresh_proxy()  # installing and loading can be long
    return cache


def upload_job(session, work, count, groups, parity):
    archive = work / "job.tar"
    (work / "request.json").write_text(json.dumps({"groups": groups, "parity": parity}))
    with tarfile.open(archive, "w") as tar:
        for i in range(count):
            tar.add(work / "img" / ("%04d.png" % i), "img/%04d.png" % i)
        tar.add(work / "request.json", "request.json")
    session.kernel.run(WIPE, 60)
    session.proxy.mkdir(BASE + "/job")
    parts = 0
    with open(archive, "rb") as f:
        for chunk in iter(lambda: f.read(PART), b""):
            session.proxy.write(BASE + "/job/part-%04d" % parts, chunk)
            parts += 1
    session.kernel.run(
        "import shutil, tarfile, os\njob = %r\n"
        "with open(job + '/job.tar', 'wb') as out:\n"
        "    for i in range(%d):\n"
        "        with open(job + '/part-%%04d' %% i, 'rb') as part:\n"
        "            shutil.copyfileobj(part, out)\n"
        "        os.remove(job + '/part-%%04d' %% i)\n"
        "with tarfile.open(job + '/job.tar') as tar:\n"
        "    tar.extractall(job, filter='data')\n" % (BASE + "/job", parts), 300)


def adopt(colab, state, race):
    """(intent, session) of the warm runtime, or None after releasing an unusable one. The intent goes to
    race first, so that race.finish() releases and reports it however this ends."""
    lease = live_lease(state)
    if not lease:
        return None
    intent = lease["intent"]
    race.mine.append(intent)
    lease_path(state).unlink(missing_ok=True)  # from here a killed run leaves an ordinary orphan intent
    if lease.get("setup") == [model_name(), vllm_package()]:
        session = None
        try:
            session = Session(colab, intent, lease["kernel_id"])
            session.kernel.run(ALIVE, 60)
            return intent, session
        except BaseException as e:
            if session:
                session.close()
            if not isinstance(e, Exception):  # a cancel
                raise
    release(colab, state, intent)
    return None


def run_on_colab(work, count, groups, parity, state, own_ticket, timeout, report, cancel):
    """-> remote_infer result, or None when no runtime could be had. Sets report accelerator/cache/cleanup."""
    try:
        window = int(env("RACE_WINDOW_SECONDS", 180))
    except ValueError:
        raise JobError("config", "RACE_WINDOW_SECONDS must be a whole number") from None
    colab = Colab()
    import websocket  # noqa: F401  fail before a runtime is rented, not after
    colab.authenticate()  # before a warm lease is touched or an intent written
    race, intent, session, result = Race(colab, state), None, None, None
    cache, reusable = None, True
    try:
        warm = adopt(colab, state, race)
        if warm:
            intent, session = warm
            report["cache"] = "warm"
            set_deadline(session.kernel, timeout + WATCHDOG_MARGIN)
        else:
            won = race.winner(window, lambda i: verify_runtime(colab, i, timeout))
            if not won:
                report["colab_outcomes"] = race.outcomes
                return None
            intent, session = won
        report["accelerator"] = intent["sku"]
        if not warm:
            cache = cold_setup(session, intent, state, report)
        upload_job(session, work, count, groups, parity)
        session.kernel.run("import subprocess, sys\nsubprocess.run([sys.executable, %r, %r, 'http://127.0.0.1:8000', %r], "
                           "check=True)" % (BASE + "/remote_infer.py", BASE + "/job", model_name()), timeout)
        session.refresh_proxy()
        result = session.proxy.read_json(BASE + "/job/results.json")
        if not isinstance(result, dict):
            result = {}  # a result all the same: every image is an error, and no second run elsewhere
        cancel.held = True
        if cache:
            reusable = save_cache(cache, cancel, report)
        return result
    finally:
        with cancel.release():
            cleanup(colab, state, race, intent, session, result is not None and reusable, own_ticket, report)


def cleanup(colab, state, race, intent, session, succeeded, own_ticket, report):
    """WARM_LEASED when another run is queued, else delete and confirm 404. Always drains the losers."""
    handed = False
    if intent and session and succeeded and time.time() - intent["created_at"] < WARM_MAX_AGE \
            and probe_queue(state, own_ticket)[0]:
        try:
            grace = int(env("HANDOFF_GRACE_SECONDS", 180))
            session.kernel.run(WIPE, 60)
            set_deadline(session.kernel, grace)
            save_json(lease_path(state), {"intent": intent, "kernel_id": session.kernel.id, "created_at": intent["created_at"],
                                          "expires": time.time() + grace, "setup": [model_name(), vllm_package()]})
            handed = True
        except Exception:
            pass  # the job succeeded; just delete the runtime
    if session:
        session.close()
    used = intent is not None
    if intent and not handed:
        released = release(colab, state, intent)
    else:
        released = True
    released = race.finish(intent["id"] if intent else None) and released
    if not released:
        report["runtime_cleanup"] = "stop_unconfirmed"
    elif handed:
        report["runtime_cleanup"] = "handed_off"
    elif used or any(i.get("operation") for i in race.mine):  # something was allocated
        report["runtime_cleanup"] = "confirmed_404"


# ---- commands ----

def measure_contrast(work, count, out, stop):
    from PIL import Image
    import contrast
    for i in range(count):
        if stop.is_set():
            return
        try:
            with Image.open(work / "img" / ("%04d.png" % i)) as im:
                out[i] = contrast.measure(im)
        except Exception:
            out[i] = None


# The model ran on another machine: only what the host expects is copied into the report.
PASS2 = ("none", "thinking", "fallback", "kept")
PLACE = {1: ("axis", "screen", "cls", "platforms", "images"), 2: ("axis", "screen", "classes", "images")}


def checked_finding(finding, categories, severities):
    """category, severity, where and detail of a finding, within the limits. Raises on anything else."""
    text = {k: finding[k] for k in ("category", "severity", "where", "detail")}
    if text["category"] not in categories or text["severity"] not in severities:
        raise ValueError("finding")
    for key, limit in (("where", remote_infer.WHERE_LIMIT), ("detail", remote_infer.DETAIL_LIMIT)):
        if not isinstance(text[key], str) or len(text[key]) > limit:
            raise ValueError(key)
        text[key].encode()  # a lone surrogate
    return text


def checked_image(model):
    error = {"error": True}
    if not isinstance(model, dict) or set(model) != {"findings", "pass2"} or model["pass2"] not in PASS2:
        return error
    findings = model["findings"]
    if not isinstance(findings, list) or len(findings) > remote_infer.MAX_FINDINGS \
            or not all(isinstance(f, dict) and len(f) == 4 for f in findings):
        return error
    try:
        return {"findings": [checked_finding(f, remote_infer.CATEGORIES, remote_infer.SEVERITIES) for f in findings],
                "pass2": model["pass2"]}
    except (KeyError, ValueError):
        return error


def places(plan):
    """The places the findings of the host's own comparisons can have."""
    one, two = remote_infer.plan(plan)
    cells = remote_infer.cells_of(plan)
    for c in one:
        yield {"axis": 1, "screen": c["screen"], "cls": c["cls"], "platforms": c["platforms"], "images": c["images"]}
    for c in two:
        yield {"axis": 2, "screen": c["screen"], "classes": c["classes"],
               "images": [remote_infer.images_of(cells, c["screen"], cls)[0] for cls in c["classes"]]}


def checked_parity(parity, plan):
    """The VM's parity, rebuilt around the comparisons of the host's plan."""
    if not any(plan):
        return None
    comparisons = sum(map(len, remote_infer.plan(plan)))
    if not comparisons:
        return {"comparisons": 0, "errors": 0, "findings": []}
    if not (isinstance(parity, dict) and isinstance(parity.get("findings"), list)
            and type(parity.get("errors")) is int and 0 <= parity["errors"] <= comparisons):
        return {"comparisons": comparisons, "errors": comparisons, "findings": []}
    # the JSON text of a place is its identity: 0.0 and true are not 0 and 1
    expected, room = {}, {}
    for place in places(plan):
        key = json.dumps(place, sort_keys=True)
        expected[key], room[key] = place, room.get(key, 0) + remote_infer.MAX_FINDINGS
    findings, errors = [], parity["errors"]
    for f in parity["findings"]:
        try:
            names = PLACE[f["axis"]]
            if set(f) != {*names, "category", "severity", "where", "detail"}:
                raise ValueError("keys")
            key = json.dumps({k: f[k] for k in names}, sort_keys=True)
            categories, severities = (remote_infer.PARITY_CATEGORIES, remote_infer.SEVERITIES) if f["axis"] == 1 \
                else (["feature_missing"], ["high"])
            text = checked_finding(f, categories, severities)
            if not room[key]:
                raise ValueError("too many")
            room[key] -= 1
            findings.append({**expected[key], **text})
        except (KeyError, TypeError, ValueError, RecursionError):
            errors += 1
    return {"comparisons": comparisons, "errors": errors, "findings": findings}


def merge(report, names, screens, plan, result, measured):
    import contrast
    images, flagged = [], []
    answered = (result or {}).get("images")
    for i, name in enumerate(names):
        model = checked_image(answered.get("%04d.png" % i) if isinstance(answered, dict) else None)
        pixels = measured.get(i)
        findings = list(model.get("findings", [])) + (pixels[0] if pixels else [])
        status = "error" if model.get("error") or pixels is None else "ok"
        images.append({"file": name, "status": status, "pass2": model.get("pass2"), "findings": findings})
        if findings:
            flagged.append(name)
    report["images"], report["flagged"] = images, flagged
    good = [m for m in measured.values() if m]
    report["contrast_check"] = {"method": contrast.METHOD, "images_measured": len(good),
                                "errors": len(names) - len(good), "text_boxes": sum(m[1] for m in good),
                                "skipped_narrow": sum(m[2] for m in good)}
    parity = None if result is None else checked_parity(result.get("parity"), plan)
    if parity:
        for f in parity["findings"]:
            f["screen"] = screens[f["screen"]]
            f["images"] = [names[i] for i in f["images"]]
    report["parity"] = parity
    if result is not None:
        ok = all(i["status"] == "ok" for i in images) and not (parity and parity["errors"])
        report["status"] = "complete" if ok else "partial"


def write_report(out_dir, report):
    data = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8", "backslashreplace")  # a lone surrogate
    tmp = out_dir / "report.json.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, out_dir / "report.json")
    (out_dir / "SHA256SUMS").write_text("%s  report.json\n" % hashlib.sha256(data).hexdigest())


def inspect_images(work, names, groups, parity, state, own_ticket, timeout, report, cancel):
    fallback = env("LOCAL_VLM_BASE_URL")
    result = None
    try:
        result = run_on_colab(work, len(names), groups, parity, state, own_ticket, timeout, report, cancel)
    except (JobError, ApiError, OSError, ValueError, KeyError, ImportError):
        if report["accelerator"] or not fallback:
            raise
    if result is None:
        if not fallback:
            raise JobError("colab_unavailable", "no Colab runtime: %s" % report.get("colab_outcomes"))
        report["accelerator"] = "local-openai-compat"
        ask = remote_infer.chat_client(fallback, env("LOCAL_VLM_MODEL", model_name()))
        result = remote_infer.run(ask, work / "img", groups, parity)
        cancel.held = True
    return result


def command_run(input_dir, out_dir, timeout):
    cancel = Cancel()
    before = {s: signal.signal(s, cancel) for s in CANCELS}
    try:
        return run_job(input_dir, out_dir, timeout, cancel)
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)


def run_job(input_dir, out_dir, timeout, cancel):
    out_dir = Path(out_dir)
    report = {"status": "failed", "accelerator": None, "cache": None, "cache_note": None, "contrast_check": None, "parity": None,
              "flagged": [], "images": [], "runtime_cleanup": "not_started", "rejected_inputs": []}

    try:
        try:  # before any lock or GPU: results that cannot be written must not cost anything
            out_dir.mkdir(parents=True, exist_ok=True)
            tempfile.TemporaryFile(dir=out_dir).close()
        except OSError as e:
            raise JobError("output", "cannot write to --out: %s" % e)
        if not os.path.isdir(input_dir):
            raise JobError("input", "input is not a directory")
        with tempfile.TemporaryDirectory(prefix="ukit-") as tmp:
            work = Path(tmp)
            names, report["rejected_inputs"] = intake(input_dir, work)
            if not names:
                report["status"] = "complete"
            else:
                import contrast  # noqa: F401  a missing numpy is reported here, not from the measuring thread
                groups, parity, screens = layout(names)
                measured, result, ticket = {}, None, None
                measuring = threading.Thread(target=measure_contrast, args=(work, len(names), measured, cancel.stop),
                                             daemon=True)
                measuring.start()
                state = state_dir()
                try:
                    ticket, ticket_path = take_ticket(state)
                    with runner_lock(state):
                        probe_queue(state, ticket_path.name)
                        with contextlib.suppress(Exception):  # an unreachable API must not block the fallback
                            sweep_intents(Colab, state)
                        signal.alarm(timeout)
                        try:
                            result = inspect_images(work, names, groups, parity, state, ticket_path.name, timeout, report,
                                                    cancel)
                        finally:
                            signal.alarm(0)
                finally:
                    cancel.held = True  # from here a cancel only stops the measuring
                    if ticket is not None:
                        ticket_path.unlink(missing_ok=True)
                        os.close(ticket)
                    while measuring.is_alive() and not cancel.stop.is_set():
                        measuring.join(0.1)
                    measuring.join(1)  # the image in progress
                    merge(report, names, screens, parity, result, dict(measured))
    except Abort:
        report["error"] = {"code": "aborted", "message": "deadline or SIGTERM"}
    except KeyboardInterrupt:
        report["error"] = {"code": "aborted", "message": "interrupted"}
    except ImportError as e:
        report["error"] = {"code": type(e).__name__, "message": "%s; run: pip install -r requirements.txt" % e}
    except Exception as e:
        report["error"] = {"code": e.code if isinstance(e, JobError) else type(e).__name__, "message": why(e)}
    try:
        write_report(out_dir, report)
    except OSError as e:
        report.setdefault("error", {"code": "output", "message": "cannot write the report: %s" % e})
    if "error" in report:
        print(json.dumps({"error": report["error"], "runtime_cleanup": report["runtime_cleanup"]}), file=sys.stderr)
        return 1
    print(json.dumps({"status": report["status"], "report": str(out_dir / "report.json"),
                      "flagged": len(report["flagged"]), "accelerator": report["accelerator"]}))
    return 0


def command_sweep():
    summary = {"runner_active": False, "swept_intents": 0, "confirmed_404": 0, "still_in_flight": 0, "cleaned_tickets": 0}
    try:
        state = state_dir()
        with runner_lock(state, blocking=False) as held:
            if not held:
                summary["runner_active"] = True
            else:
                summary["cleaned_tickets"] = probe_queue(state)[1]
                summary.update(sweep_intents(Colab, state))
    except Exception as e:
        summary["error"] = why(e)
    print(json.dumps(summary))
    return 1 if summary.get("error") or summary["still_in_flight"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("input_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--timeout", type=int, default=3000, help="job deadline in seconds after the queue")
    sub.add_parser("sweep")
    args = parser.parse_args(argv)
    if args.command == "sweep":
        return command_sweep()
    return command_run(args.input_dir, args.out, args.timeout)


if __name__ == "__main__":
    sys.exit(main())
