"""Optional Google Drive (drive.file scope) cache of the VM's package delta and compile cache.

Host side (class Cache): the Drive refresh token never leaves the host. The VM gets either a short-lived access token
for one download (removed and verified absent before any screenshot is uploaded) or a resumable-upload URI that can write
exactly one file. No failure here fails a job: it degrades to a cold install.

VM side (python3 drive_cache.py snapshot|pull|pack|put <base>): standard library and the zstandard module Colab preinstalls
(the zstd binary only where the module is missing). Failures are reported as a secret-free reason in cache-<step>.json.
"""
import contextlib, hashlib, io, json, os, shutil, subprocess, sys, sysconfig, tarfile, urllib.error, urllib.parse, urllib.request
from pathlib import Path

TOKEN_URI = "https://oauth2.googleapis.com/token"
API = "https://www.googleapis.com/drive/v3/files"
UPLOAD = "https://www.googleapis.com/upload/drive/v3/files"
PREFIX = "ultra-kit-cache-"
CHUNK = 8 << 20


def http(method, url, headers=None, data=None, timeout=60):
    """-> (headers, body bytes). HTTP errors raise."""
    request = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as r:
            return r.headers, r.read()
    except urllib.error.HTTPError as e:
        e.close()  # it owns the response body; callers only need the status
        raise


def saved_token(token_path):
    """The fields consent.py wrote; raises when the file is unreadable or incomplete."""
    saved = json.loads(Path(token_path).read_text())
    return {key: saved[key] for key in ("refresh_token", "client_id", "client_secret")}


def access_token(token_path, send=None):
    """A short-lived access token from an authorized_user JSON file written by consent.py."""
    form = {"grant_type": "refresh_token", **saved_token(token_path)}
    _, body = (send or http)("POST", TOKEN_URI, {"Content-Type": "application/x-www-form-urlencoded"},
                             urllib.parse.urlencode(form).encode())
    return json.loads(body)["access_token"]


class CacheError(Exception):
    """A reason this module or its VM side wrote, safe to show."""


def said(answer):
    """The reason in an answer of the VM, which is not trusted."""
    reason = answer.get("reason", "failed")
    return reason[:200] if isinstance(reason, str) else "failed"


def why(error):
    """One line without tokens or URLs: exception texts can carry the upload URI."""
    if isinstance(error, CacheError):
        return str(error)
    if isinstance(error, urllib.error.HTTPError):
        error.close()  # it owns the response body
        return "HTTP %d" % error.code
    return type(error).__name__


class Drive:
    def __init__(self, token, send=None):
        self.token, self.send = token, send or http

    def call(self, method, url, params=None, headers=None, body=None):
        if params:
            url += "?" + urllib.parse.urlencode(params)
        headers = {"Authorization": "Bearer " + self.token, **(headers or {})}
        if body is not None:
            headers["Content-Type"] = "application/json; charset=UTF-8"
            body = json.dumps(body).encode()
        return self.send(method, url, headers, body)

    def json(self, *args, **kw):
        return json.loads(self.call(*args, **kw)[1])

    def upload_session(self, name):
        """(file id chosen beforehand, resumable upload URI): the URI alone can write that one file."""
        file_id = self.json("GET", API + "/generateIds", {"count": 1})["ids"][0]
        headers, _ = self.call("POST", UPLOAD, {"uploadType": "resumable"},
                               {"X-Upload-Content-Type": "application/zstd"}, {"id": file_id, "name": name})
        url = headers["Location"]
        if not url.startswith(UPLOAD):
            raise ValueError("unexpected upload session host")
        return file_id, url

    def info(self, file_id):
        return self.json("GET", API + "/" + file_id, {"fields": "id,size,sha256Checksum"})

    def older(self, prefix, keep):
        """Ids of this app's files of one slot, except keep."""
        found, page = [], None
        while True:
            answer = self.json("GET", API, {"q": "name contains '%s' and trashed=false" % prefix, "pageSize": 100,
                                            "fields": "nextPageToken,files(id,name)", **({"pageToken": page} if page else {})})
            found += [f["id"] for f in answer.get("files", []) if f["name"].startswith(prefix) and f["id"] != keep]
            page = answer.get("nextPageToken")
            if not page:
                return found

    def delete(self, file_id):
        self.call("DELETE", API + "/" + file_id)  # permanent, not the trash


class Cache:
    """One cold setup of one GPU slot.

    run(step) runs "drive_cache.py <step> <base>" on the VM; put(name, obj) writes base/name there; get(name) reads it;
    purge() removes base/auth there and raises unless it is gone.
    """

    def __init__(self, token_path, state_dir, slot, key, run, put, get, purge, send=None):
        self.token_path, self.run, self.put, self.get, self.purge, self.send = token_path, run, put, get, purge, send
        self.manifest_path = Path(state_dir) / "drive-cache.json"
        self.slot, self.key = slot, key
        self.status = "miss" if token_path else "off"
        self.pulled = False  # the VM's packages may be half restored
        self.note = None  # first reason for "fallback_cold"

    def fall_back(self, reason):
        self.status = "fallback_cold"
        self.note = self.note or reason

    def drive(self):
        return Drive(access_token(self.token_path, self.send), self.send)

    def manifest(self):
        try:
            return json.loads(self.manifest_path.read_text())
        except (OSError, ValueError):
            return {}

    def save(self, manifest):
        tmp = self.manifest_path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(manifest, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.manifest_path)

    def restore(self):
        """Raises only when a token may still be on the VM (the caller must then stop before sending anything)."""
        if self.status == "off":
            return
        sent = False
        try:
            self.run("snapshot")
            entry = self.manifest().get(self.slot)
            if entry and entry.get("key") == self.key:
                token = self.drive().token
                sent = True
                self.put("auth/pull.json", {"token": token, **entry})
                self.pulled = True
                self.run("pull")
                pulled = self.get("cache-pull.json")
                if pulled.get("ok"):
                    self.status = "hit"
                else:
                    self.fall_back("restore: %s" % said(pulled))
        except Exception as e:
            self.fall_back("restore: %s" % why(e))
        finally:
            if sent:
                self.purge()

    def forget(self):
        """The restored files do not work: drop the entry so this and later runs install cold."""
        manifest = self.manifest()
        manifest.pop(self.slot, None)
        self.save(manifest)
        self.fall_back("restored cache did not work; entry removed")

    def push(self):
        """Saves when due. -> False when base/auth may still be on the VM, which must then not be reused.
        A cancel (BaseException) leaves at once: the kernel is busy, so nothing more is run on it."""
        if self.status not in ("miss", "fallback_cold"):
            return True
        sent = False
        try:
            self.run("pack")
            packed = self.get("cache-pack.json")
            if "sha256" not in packed:
                raise CacheError(said(packed))
            drive = self.drive()
            prefix = PREFIX + self.slot + "-"
            file_id, url = drive.upload_session(prefix + packed["sha256"][:12] + ".tar.zst")
            sent = True
            self.put("auth/put.json", {"url": url})
            self.run("put")
            uploaded = self.get("cache-put.json")
            if not uploaded.get("ok"):
                raise CacheError(said(uploaded))
            drive = self.drive()  # the upload may outlast the first token
            stored = drive.info(file_id)
            if stored.get("sha256Checksum") != packed["sha256"] or int(stored.get("size", -1)) != packed["size"]:
                drive.delete(file_id)
                raise CacheError("upload does not match")
            manifest = self.manifest()
            manifest[self.slot] = {"id": file_id, "key": self.key, "sha256": packed["sha256"], "size": packed["size"]}
            self.save(manifest)
            if self.status == "miss":
                self.status = "stored"
            for old in drive.older(prefix, file_id):
                drive.delete(old)
        except Exception as e:
            self.fall_back("save: %s" % why(e))
        if sent:
            try:
                self.purge()
            except Exception:
                return False
        return True


# ---- VM side ----

def roots(base):
    """Directories the cache may write: package directories, console scripts and the compile cache."""
    paths = sysconfig.get_paths()
    found = {os.path.realpath(paths[k]) for k in ("purelib", "platlib", "scripts")}
    return sorted(found | {os.path.realpath(str(base) + "-compile")})


def under(path, prefixes):
    return any(path.startswith(p + "/") for p in prefixes)


def snapshot(prefixes):
    found = {}
    for prefix in prefixes:
        for root, _, files in os.walk(prefix):
            for name in files:
                path = os.path.join(root, name)
                st = os.lstat(path)
                found[path] = [st.st_size, st.st_mtime_ns]
    return found


REMOVED = "ukit-removed.json"  # first member: files the install deleted (old versions), deleted again on restore


def zstandard_module():
    try:
        import zstandard
    except ImportError:
        return None
    return zstandard


@contextlib.contextmanager
def compressing(dest):
    """A writable stream that lands zstd-compressed in dest; complete only after the block ends."""
    zstandard = zstandard_module()
    if zstandard:
        with open(dest, "wb") as raw, zstandard.ZstdCompressor(level=3, threads=-1).stream_writer(raw) as out:
            yield out
        return
    with subprocess.Popen(["zstd", "-T0", "-3", "-q", "-f", "-o", str(dest)], stdin=subprocess.PIPE) as zstd:
        yield zstd.stdin
    if zstd.returncode:
        raise OSError("zstd failed")


@contextlib.contextmanager
def decompressing(src):
    zstandard = zstandard_module()
    if zstandard:
        with open(src, "rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as out:
            yield out
        return
    with subprocess.Popen(["zstd", "-d", "-c", "-q", str(src)], stdout=subprocess.PIPE) as zstd:
        yield zstd.stdout
    if zstd.returncode:
        raise OSError("zstd failed")


def pack(paths, dest, removed=()):
    with compressing(dest) as out, tarfile.open(fileobj=out, mode="w|") as tar:
        listed = json.dumps(sorted(removed)).encode()
        info = tarfile.TarInfo(REMOVED)
        info.size = len(listed)
        tar.addfile(info, io.BytesIO(listed))
        for path in sorted(paths):
            if os.path.isfile(path) and not os.path.islink(path):
                tar.add(path, path.lstrip("/"), recursive=False)
    return {"sha256": digest(dest), "size": os.path.getsize(dest)}


def path_checker(prefixes):
    """-> check(path): returns it, or raises unless it lies under a prefix both as written and with symlinks resolved.
    The prefixes may themselves sit below a symlink (macOS /var is one)."""
    written = [os.path.normpath(p) for p in prefixes]
    resolved = [os.path.realpath(p) for p in prefixes]

    def check(path):
        real = os.path.join(os.path.realpath(os.path.dirname(path)), os.path.basename(path))
        if not (os.path.normpath(path) == path and under(path, written) and under(real, resolved)):
            raise ValueError("path leaves the cached tree")
        return path
    return check


def prune(folder, checked, prefixes):
    """Removes folders a deletion left empty (an empty dist-info reads as version None), never a prefix itself."""
    while under(folder, [os.path.normpath(p) for p in prefixes]):
        try:
            os.rmdir(checked(folder))
        except (OSError, ValueError):  # not empty, already gone or a link
            return
        folder = os.path.dirname(folder)


def unpack(src, prefixes):
    """Regular files under prefixes only; anything else in the archive is an error."""
    checked = path_checker(prefixes)
    with decompressing(src) as stream, tarfile.open(fileobj=stream, mode="r|") as tar:
        for m in tar:
            if m.name == REMOVED:
                for path in json.loads(tar.extractfile(m).read()):
                    if os.path.lexists(checked(path)):
                        os.unlink(path)
                    prune(os.path.dirname(path), checked, prefixes)
                continue
            path = checked("/" + m.name)
            if not m.isreg():
                raise ValueError("member type")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if os.path.lexists(path):
                os.unlink(path)
            with open(path, "xb") as f:
                shutil.copyfileobj(tar.extractfile(m), f, CHUNK)
            os.chmod(path, m.mode & 0o777)
            os.utime(path, (m.mtime, m.mtime))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def take(path):
    """A secret file is read once and removed before it is used."""
    value = json.loads(path.read_text())
    path.unlink()
    return value


def vm_step(step, base):
    """Runs one step; pull, pack and put leave their outcome in cache-<step>.json instead of raising."""
    base = Path(base)
    if step == "snapshot":
        (base / "cache-snapshot.json").write_text(json.dumps(snapshot(roots(base))))
        return
    try:
        outcome = transfer(step, base, Path(str(base) + "-cache.tar.zst"))
    except Exception as e:
        outcome = {"ok": False, "reason": why(e)}
    (base / ("cache-%s.json" % step)).write_text(json.dumps(outcome))


def transfer(step, base, archive):
    if step == "pull":
        asked = take(base / "auth" / "pull.json")
        request = urllib.request.Request(API + "/" + asked["id"] + "?alt=media",
                                         headers={"Authorization": "Bearer " + asked.pop("token")})
        try:
            with urllib.request.urlopen(request, timeout=300) as r, open(archive, "wb") as f:
                shutil.copyfileobj(r, f, CHUNK)
            if digest(archive) != asked["sha256"]:
                raise CacheError("checksum mismatch")
            unpack(archive, roots(base))
        finally:
            archive.unlink(missing_ok=True)
    elif step == "pack":
        before = json.loads((base / "cache-snapshot.json").read_text())
        after = snapshot(roots(base))
        changed = [p for p, v in after.items() if before.get(p) != v]
        removed = [p for p in before if p not in after]
        return {"ok": True, **pack(changed, archive, removed)}
    elif step == "put":
        url = take(base / "auth" / "put.json")["url"]
        try:
            with open(archive, "rb") as f:
                request = urllib.request.Request(url, data=f, method="PUT",
                                                 headers={"Content-Length": str(archive.stat().st_size)})
                urllib.request.urlopen(request, timeout=900).close()
        finally:
            archive.unlink(missing_ok=True)
    return {"ok": True}


if __name__ == "__main__":
    vm_step(sys.argv[1], sys.argv[2])
