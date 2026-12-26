#!/usr/bin/env python3
"""Read-only role gate in front of any stdio MCP server (stdlib only, line-delimited JSON-RPC 2.0).

  MCP_ALLOW_TOOLS=search,read mcp_role_gate.py -- upstream-mcp-command [args...]
  MCP_ROLE=curator mcp_role_gate.py -- upstream-mcp-command      # everything passes through

In the default "readonly" role, tools/list shows only MCP_ALLOW_TOOLS and other tools/call are not forwarded.
"""
import errno, json, os, shutil, subprocess, sys, threading

HELP = """usage: mcp_role_gate.py [-h | --help] -- <command> [args...]

Runs <command>, a stdio MCP server, behind a tool allowlist.

environment:
  MCP_ROLE         readonly (default) or curator (everything passes through)
  MCP_ALLOW_TOOLS  comma-separated tool names; required when readonly

In readonly, tools/list shows only the allowed tools and other tools/call get error -32601."""


class Gate:
    def __init__(self, role, allow, to_child, to_client):
        self.readonly, self.allow = role != "curator", allow
        self.to_child, self.to_client = to_child, to_client
        self.pending = {}
        self.pending_lock, self.stdout_lock = threading.Lock(), threading.Lock()

    def reply(self, message):
        data = json.dumps(message).encode() + b"\n" if not isinstance(message, bytes) else message
        with self.stdout_lock:
            self.to_client.write(data)
            self.to_client.flush()

    def admit(self, item):
        """True when this client message may reach the upstream server."""
        if not isinstance(item, dict):
            self.reply({"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "invalid request"}})
            return False
        if item.get("method") == "tools/call":
            params = item.get("params")
            name = params.get("name") if isinstance(params, dict) else None
            if not isinstance(name, str) or name not in self.allow:
                if "id" in item:
                    self.reply({"jsonrpc": "2.0", "id": item["id"],
                                "error": {"code": -32601, "message": "tool not allowed in readonly role"}})
                return False
        if item.get("method") == "tools/list" and "id" in item:
            with self.pending_lock:
                self.pending[json.dumps(item["id"])] = True
        return True

    def from_client(self, line):
        if not self.readonly:
            return self.forward(line)
        try:
            message = json.loads(line)
            json.dumps(message)  # it is re-serialised below
        except (ValueError, RecursionError):
            return self.reply({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}})
        if isinstance(message, list):
            kept = [item for item in message if self.admit(item)]
            if kept:
                self.forward(json.dumps(kept).encode() + b"\n")
        elif self.admit(message):
            # re-serialised so the upstream parses exactly what was judged (duplicate keys)
            self.forward(json.dumps(message).encode() + b"\n")

    def forward(self, data):
        self.to_child.write(data)
        self.to_child.flush()

    def filtered(self, item):
        if not (isinstance(item, dict) and "method" not in item and "id" in item):
            return item
        with self.pending_lock:
            listed = self.pending.pop(json.dumps(item["id"]), None)
        result = item.get("result")
        if listed and isinstance(result, dict):
            tools = result.get("tools")
            result["tools"] = [t for t in tools if isinstance(t, dict) and t.get("name") in self.allow] \
                if isinstance(tools, list) else []
        return item

    def from_child(self, line):
        if not self.readonly:
            return self.reply(line)
        try:
            message = json.loads(line)
            self.reply([self.filtered(i) for i in message] if isinstance(message, list) else self.filtered(message))
        except (ValueError, RecursionError):
            return  # not protocol output; never pass an unjudged line to the client


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    own = argv[:argv.index("--")] if "--" in argv else argv  # after "--", --help belongs to the upstream command
    if "-h" in own or "--help" in own:
        print(HELP)
        return 0
    role = os.environ.get("MCP_ROLE", "readonly")
    allow = {t.strip() for t in os.environ.get("MCP_ALLOW_TOOLS", "").split(",") if t.strip()}
    command = argv[1:] if argv[:1] == ["--"] else []
    problem = None
    if not command:
        problem = "missing '-- <command>' (the upstream MCP server); see --help"
    elif role not in ("readonly", "curator"):
        problem = "invalid MCP_ROLE %r: use readonly or curator" % role
    elif role == "readonly" and not allow:
        problem = "MCP_ALLOW_TOOLS is empty: list the tools readonly may use, or set MCP_ROLE=curator"
    if problem:
        print("mcp_role_gate: " + problem, file=sys.stderr)
        return 2
    try:
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    except OSError as e:
        # a PATH directory we cannot search turns "no such command" into PermissionError
        bare = not any(s and s in command[0] for s in (os.sep, os.altsep))
        missing = isinstance(e, FileNotFoundError) or (
            isinstance(e, PermissionError) and bare and shutil.which(command[0], mode=os.F_OK) is None)
        reason = os.strerror(errno.ENOENT) if missing else e.strerror
        print("mcp_role_gate: cannot start %r: %s" % (command[0], reason), file=sys.stderr)
        return 127 if missing else 126
    gate = Gate(role, allow, child.stdin, sys.stdout.buffer)

    def pump_out():
        for line in child.stdout:
            gate.from_child(line)

    def pump_in():
        try:
            for line in sys.stdin.buffer:
                if line.strip():
                    gate.from_client(line)
            child.stdin.close()
        except (BrokenPipeError, ValueError):
            return
        try:
            child.wait(2)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(2)
            except subprocess.TimeoutExpired:
                child.kill()

    out = threading.Thread(target=pump_out)
    out.start()
    threading.Thread(target=pump_in, daemon=True).start()
    code = child.wait()
    out.join()
    sys.stdout.flush()
    os._exit(code if code >= 0 else 128 - code)  # the stdin pump may still be blocked in a read


if __name__ == "__main__":
    sys.exit(main())
