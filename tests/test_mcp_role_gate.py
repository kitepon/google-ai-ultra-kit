import io, json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import helpers
import mcp_role_gate

GATE = str(helpers.ROOT / "modules" / "mcp-role-gate" / "mcp_role_gate.py")
UPSTREAM = r'''
import json, sys
def reply(m):
    if "id" not in m:
        return None
    if m["method"] == "tools/list":
        result = {"tools": [{"name": "read"}, {"name": "write"}], "nextCursor": "c"}
    else:
        result = {"called": m["params"]["name"]}
    return {"jsonrpc": "2.0", "id": m["id"], "result": result}
for line in sys.stdin:
    m = json.loads(line)
    out = [r for r in map(reply, m) if r] if isinstance(m, list) else reply(m)
    if isinstance(m, dict) and m.get("method") == "tools/call" and "id" not in m:
        print("NOTIFIED " + m["params"]["name"], file=sys.stderr)
    if out:
        print(json.dumps(out), flush=True)
'''


def call(name, ident=None):
    message = {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": name}}
    return message if ident is None else {**message, "id": ident}


def run(lines, role="readonly", allow="read"):
    return subprocess.run([sys.executable, GATE, "--", sys.executable, "-c", UPSTREAM], input=lines, capture_output=True,
                          text=True, timeout=30, env={**os.environ, "MCP_ROLE": role, "MCP_ALLOW_TOOLS": allow})


class Filter(unittest.TestCase):
    def shown(self, requests, answers):
        """The tool names in what the client gets for these upstream answers."""
        out = io.BytesIO()
        gate = mcp_role_gate.Gate("readonly", {"read"}, io.BytesIO(), out)
        for request in requests:
            gate.from_client(json.dumps(request))
        for answer in answers:
            gate.from_child(json.dumps(answer))
        return [json.loads(line)["result"] for line in out.getvalue().splitlines()]

    def answer(self, ident, tools):
        return {"jsonrpc": "2.0", "id": ident, "result": {"tools": tools, "nextCursor": "c"}}

    def test_the_filter_does_not_depend_on_ids(self):
        ask = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        both = [{"name": "read"}, {"name": "write"}]
        only = {"tools": [{"name": "read"}], "nextCursor": "c"}
        self.assertEqual(self.shown([ask], [self.answer(1, both)]), [only])
        self.assertEqual(self.shown([ask, ask], [self.answer(1, both)] * 2), [only, only])
        self.assertEqual(self.shown([{**ask, "id": 1.0}], [self.answer(1, both)]), [only])

    def test_a_name_that_is_not_a_string_is_dropped(self):
        odd = [{"name": ["read"]}, {"name": {}}, "read", {"name": "read"}]
        self.assertEqual([r["tools"] for r in self.shown([], [self.answer(1, odd), self.answer(2, "read")])],
                         [[{"name": "read"}], []])

    def test_tools_that_are_not_a_list_become_empty_and_later_answers_arrive(self):
        answers = [self.answer(1, 5), self.answer(2, None), self.answer(3, [{"name": "read"}])]
        self.assertEqual([r["tools"] for r in self.shown([], answers)], [[], [], [{"name": "read"}]])


class Gate(unittest.TestCase):
    def test_readonly(self):
        lines = [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, call("write", 2), call("write"),
                 [call("read", 3), call("write", 4), call("write")]]
        done = run("".join(json.dumps(m) + "\n" for m in lines) + "{broken\n")
        replies = []
        for line in done.stdout.splitlines():
            message = json.loads(line)
            replies += message if isinstance(message, list) else [message]
        by_id = {r["id"]: r for r in replies}
        self.assertEqual(by_id[1]["result"], {"tools": [{"name": "read"}], "nextCursor": "c"})
        self.assertEqual(by_id[2]["error"]["code"], -32601)
        self.assertEqual(by_id[4]["error"]["code"], -32601)
        self.assertEqual(by_id[3]["result"], {"called": "read"})
        self.assertEqual(by_id[None]["error"]["code"], -32700)
        self.assertNotIn("NOTIFIED", done.stderr)
        self.assertEqual(done.returncode, 0)

    def test_deeply_nested_json_fails_closed(self):
        done = run("[" * 200000 + "]" * 200000 + "\n" + json.dumps(call("read", 1)) + "\n")
        replies = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual([r.get("error", {}).get("code") for r in replies], [-32700, None])
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_curator_passes(self):
        done = run(json.dumps(call("write", 1)) + "\n", role="curator", allow="")
        self.assertEqual(json.loads(done.stdout)["result"], {"called": "write"})

    def test_startup_errors_are_distinct(self):
        messages = set()
        for done in (run("", allow=""), run("", role="read-only"),
                     subprocess.run([sys.executable, GATE], capture_output=True, text=True, timeout=30)):
            self.assertEqual(done.returncode, 2)
            messages.add(done.stderr)
        self.assertEqual(len(messages), 3)

    def test_help(self):
        for flag in ("-h", "--help"):
            done = subprocess.run([sys.executable, GATE, flag], capture_output=True, text=True, timeout=30)
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            self.assertIn("MCP_ALLOW_TOOLS", done.stdout)

    @unittest.skipIf(os.geteuid() == 0, "root can search any directory")
    def test_unsearchable_path_entry(self):
        with tempfile.TemporaryDirectory() as tmp:
            locked, bin_dir = Path(tmp, "locked"), Path(tmp, "bin")
            locked.mkdir()
            bin_dir.mkdir()
            (bin_dir / "not-executable").write_text("x")
            (bin_dir / "not-executable").chmod(0o644)
            locked.chmod(0)
            try:
                env = {**os.environ, "MCP_ALLOW_TOOLS": "a", "MCP_ROLE": "readonly",
                       "PATH": os.pathsep.join([str(locked), str(bin_dir), os.environ["PATH"]])}
                for command, code in (("no-such-mcp-server-xyz", 127), ("not-executable", 126)):
                    done = subprocess.run([sys.executable, GATE, "--", command], capture_output=True, text=True,
                                          timeout=30, env=env)
                    self.assertEqual(done.returncode, code, done.stderr)
            finally:
                locked.chmod(0o700)

    def test_command_that_cannot_start(self):
        for command, code in (("no-such-mcp-server-xyz", 127), (str(helpers.ROOT / "LICENSE"), 126)):
            done = subprocess.run([sys.executable, GATE, "--", command], capture_output=True, text=True, timeout=30,
                                  env={**os.environ, "MCP_ALLOW_TOOLS": "a", "MCP_ROLE": "readonly"})
            self.assertEqual(done.returncode, code)
            self.assertNotIn("Traceback", done.stderr)


if __name__ == "__main__":
    unittest.main()
