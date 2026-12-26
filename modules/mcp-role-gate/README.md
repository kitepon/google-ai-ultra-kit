# mcp-role-gate

Give some agent sessions read-only access to an MCP server that also has write tools. One file, standard library only,
any `stdio` MCP server.

```json
{"command": "python3",
 "args": ["/path/to/mcp_role_gate.py", "--", "your-official-mcp-server", "--stdio"],
 "env": {"MCP_ROLE": "readonly", "MCP_ALLOW_TOOLS": "search,get_document"}}
```

- `readonly` (default): `tools/list` shows only the allowlist (`nextCursor` kept); any other `tools/call` gets `-32601`
  and is never forwarded, inside batches too. Malformed input gets `-32700`.
- `curator`: a plain pass-through.
- `--help` before `--` prints usage. Startup mistakes exit `2` with a message; a command that cannot start exits
  `127` (not found) or `126`.

The gate covers tools only; resources and prompts of the upstream server pass through. It is a guard against an agent
writing by mistake, not a sandbox: a session that can change its own environment or start the upstream server directly is
not restricted by it.

Architecture, contracts, and guards: [docs/architecture.md](../../docs/architecture.md).
