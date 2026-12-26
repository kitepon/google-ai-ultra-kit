"""No credential or private key in the text files of this repository (tracked files, or the whole tree without git)."""
import os, re, subprocess, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", ".venv", "venv", "__pycache__", "captures", "report", "out"}
# The patterns are written so that their own source text does not match them.
PATTERNS = {
    "access token": r"ya29\.[0-9A-Za-z_-]",
    "refresh token": r"(?<![:\w])1/{2}[0-9A-Za-z_-]{10,}",
    "client secret": r"GOCSPX[-]",
    "API key": r"AIza[0-9A-Za-z_-]{10,}",
    "private key": r"-----[B]EGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----",
}


def problems(text):
    return [name for name, pattern in PATTERNS.items() if re.search(pattern, text)]


def names(root):
    if (root / ".git").exists():
        try:
            listed = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True).stdout
            return [n for n in listed.decode().split("\0") if n]
        except (OSError, subprocess.SubprocessError):
            pass  # no git here: walk the tree instead
    found = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP]
        found += [(Path(folder) / f).relative_to(root).as_posix() for f in files]
    return found


def scan(root):
    bad = {}
    for name in names(root):
        path = root / name
        if SKIP.intersection(Path(name).parts) or not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\x00" in raw:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if problems(text):
            bad[name] = problems(text)
    return bad


class Lint(unittest.TestCase):
    def test_repository_is_clean(self):
        self.assertEqual(scan(ROOT), {})

    def test_the_lint_detects(self):
        for leak in ("ya29." + "abc", "1/" + "/0abcdefghij", "GOCSPX" + "-x", "AIza" + "0123456789",
                     "-----" + "BEGIN PRIVATE KEY-----", "-----" + "BEGIN RSA PRIVATE KEY-----"):
            self.assertTrue(problems(leak), leak)

    def test_a_fork_without_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in (("README.md", b"a coo" b"kie on a Mac" b"Book, write to someone" b"@example.com"),
                               ("captures/a.png", b"\x89PNG\x00\xff"), (".venv/lib/x.py", b"AIza" + b"0123456789"),
                               ("blob.bin", b"\xff\xfe")):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(data)
            self.assertEqual(scan(root), {})
            (root / "leak.txt").write_text("-----" + "BEGIN PRIVATE KEY-----")
            self.assertEqual(scan(root), {"leak.txt": ["private key"]})


if __name__ == "__main__":
    unittest.main()
