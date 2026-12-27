"""No credential or private key in the text files of this repository: tracked files and new files that git does not
ignore, so that a secret is reported before "git add". Without git the whole tree, ignored files included."""
import json, os, re, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", ".venv", "venv", "__pycache__", "captures", "report", "out"}
# The patterns are written so that their own source text does not match them. They ask for a value, not a mere prefix.
PATTERNS = {
    "access token": r"ya29\.[0-9A-Za-z_-]{20,}",
    "refresh token": r"(?<![:\w])1/{2}(?=[A-Za-z_-]*[0-9])(?=[0-9a-z_-]*[A-Z])[0-9A-Za-z_-]{20,}",
    "client secret": r"GOCSPX[-][0-9A-Za-z_-]{20,}",
    "API key": r"AIza[0-9A-Za-z_-]{20,}",
    "auth key": r"(?<!\w)AQ\.(?=[A-Za-z_-]*[0-9])(?=[0-9a-z_-]*[A-Z])[0-9A-Za-z_-]{20,}",
    "private key": r"-----[B]EGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----[\s\S]{0,200}?[0-9A-Za-z+/=]{40,}",
}


def problems(text):
    return [name for name, pattern in PATTERNS.items() if re.search(pattern, text)]


def names(root):
    if (root / ".git").exists():
        try:
            listed = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=root,
                                    capture_output=True, check=True).stdout
            return [os.fsdecode(n) for n in listed.split(b"\0") if n]
        except (OSError, subprocess.SubprocessError):
            pass  # no git here: walk the tree instead
    found = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP]
        found += [(Path(folder) / f).relative_to(root).as_posix() for f in files]
    return found


def text_of(path):
    """The text of a regular UTF-8 file, else None. A symlink is skipped: git stores only the link."""
    if path.is_symlink() or not path.is_file():
        return None
    try:
        with open(path, "rb") as f:
            head = f.read(8000)
            if b"\x00" in head:
                return None  # a binary file, however large
            return (head + f.read()).decode("utf-8")
    except (PermissionError, UnicodeDecodeError):  # git cannot add an unreadable file either
        return None


def scan(root):
    bad = {}
    for name in names(root):
        if SKIP.intersection(Path(name).parts):
            continue
        text = text_of(root / name)
        if text is not None and problems(text):
            bad[name] = problems(text)
    return bad


# made-up values, put together here so that this file stays clean
VALUE = "Ab3" + "x" * 37
AUTH_KEY = "AQ" + "." + VALUE
KEY_BODY = "-----" + "BEGIN PRIVATE KEY-----\n" + "M" * 64


class Lint(unittest.TestCase):
    def test_repository_is_clean(self):
        self.assertEqual(scan(ROOT), {})

    def test_the_lint_detects(self):
        for leak in ("ya29." + VALUE, "1/" + "/0" + VALUE, "GOCSPX" + "-" + "a" * 28, "AIza" + "a" * 35, AUTH_KEY,
                     '{"key": "' + AUTH_KEY + '"}', KEY_BODY, KEY_BODY.replace("BEGIN ", "BEGIN RSA "),
                     json.dumps({"private_key": KEY_BODY})):
            self.assertTrue(problems(leak), leak)

    def test_prose_and_code_are_clean(self):
        for text in ("client secrets start with GOCSPX" + "- and access tokens with ya29" + ".a0...",
                     "FAQ.HowToUseTheKitWithYourOwnProject2", "import a_query as AQ; AQ.compute_daily_average_index()",
                     "x = total 1/" + "/denominator_of_the_whole_series", "// see 1/" + "/initialise-the-client-before-use",
                     'if line.startswith("-----' + 'BEGIN PRIVATE KEY-----"):'):
            self.assertEqual(problems(text), [], text)

    def test_a_fork_without_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in (("README.md", b"a coo" b"kie on a Mac" b"Book, write to someone" b"@example.com"),
                               ("captures/a.png", b"\x89PNG\x00\xff"), (".venv/lib/x.py", AUTH_KEY.encode()),
                               ("blob.bin", b"\xff\xfe"), ("weights.bin", b"\x00" + AUTH_KEY.encode())):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_bytes(data)
            self.assertEqual(scan(root), {})
            (root / "leak.txt").write_text(KEY_BODY)
            self.assertEqual(scan(root), {"leak.txt": ["private key"]})

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_new_files_are_reported_before_git_add(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "clone"
            (root / "modules" / "colab-visual-qa").mkdir(parents=True)
            (root / ".venv").mkdir()
            shutil.copy(ROOT / ".gitignore", root)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            client = root / "modules" / "colab-visual-qa" / "client.json"
            for path, text in ((client, "GOCSPX" + "-" + "a" * 28), (root / ".env", AUTH_KEY),
                               (root / ".venv" / "x.py", AUTH_KEY), (root / "notes.md", "an ordinary new file")):
                path.write_text(text)
            (Path(tmp) / "outside.txt").write_text(AUTH_KEY)
            os.symlink(Path(tmp) / "outside.txt", root / "link.txt")
            (root / "new.bin").write_bytes(b"\x00" + AUTH_KEY.encode())
            if sys.platform.startswith("linux"):  # a name that is not UTF-8
                with open(os.fsencode(root) + b"/\x93\xfa.txt", "wb") as f:
                    f.write(b"ordinary")
            self.assertEqual(scan(root), {})
            (root / "new.py").write_text("KEY = '%s'" % AUTH_KEY)
            self.assertEqual(scan(root), {"new.py": ["auth key"]})
            subprocess.run(["git", "add", "-f", client.relative_to(root).as_posix()], cwd=root, check=True)
            self.assertEqual(scan(root), {"new.py": ["auth key"],
                                          "modules/colab-visual-qa/client.json": ["client secret"]})


if __name__ == "__main__":
    unittest.main()
