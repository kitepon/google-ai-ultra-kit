# Security

## Scope: as is

This is an MIT-licensed reference kit, provided "AS IS": no warranty and no SLA. It is not a managed product or a hosted
service. You run the scripts on your own machine and you own your local credentials, your Google Cloud projects and
budgets, and your Colab runtimes.

## Local security boundaries

Details and state tables: [docs/architecture.md](docs/architecture.md).

- `modules/colab-visual-qa/consent.py`: Desktop OAuth 2.0 with PKCE (`S256`), a `127.0.0.1` loopback redirect and a
  `state` check. `include_granted_scopes` is omitted and each token must carry exactly one scope (`colaboratory` or
  `drive.file`). Token files are written atomically with mode `0600`; any process running as the same local OS user can
  read them.
- `modules/colab-visual-qa/colab_runner.py`: `STATE_DIR` is `0700`. The refresh tokens (`COLAB_TOKEN_PATH`,
  `DRIVE_TOKEN_PATH`) are never uploaded to the VM. `x-goog-user-project` is sent only to
  `https://colaboratory.googleapis.com`. Symlinks and secret-like file names are filtered out before upload (by name, not
  by content). A watchdog in the VM calls `google.colab.runtime.unassign()` at its deadline, and a deletion counts only
  once the API answers HTTP 404.
- `modules/colab-visual-qa/drive_cache.py`: `drive.file` scope only. The download is checked against the SHA-256 in the
  local manifest (kept in the `0700` `STATE_DIR`) before unpacking, and paths that leave the cached tree are refused. A
  cold-cache upload uses a resumable session URI, minted on the host, that can write one file. The short-lived access token
  used for a download is removed, and verified absent, before screenshots are uploaded.
- `modules/mcp-role-gate/mcp_role_gate.py`: in `readonly`, only tools in `MCP_ALLOW_TOOLS` can be called, in single
  and JSON-RPC batch `tools/call` alike (disallowed notifications are dropped); malformed JSON fails closed with
  `-32700`. It guards against accidental writes by cooperating agent configs. It is not an OS sandbox: a process that can
  change its own environment or start the upstream server directly is not restricted by it.

## Reporting a vulnerability

**Do not report security vulnerabilities in public Issues.** Never paste OAuth client secrets, refresh or access tokens,
`GEMINI_API_KEY`, or billing account IDs into an Issue or a Pull Request.

Report a vulnerability in the published reference code privately through
[GitHub Private Vulnerability Reporting](https://github.com/kitepon/google-ai-ultra-kit/security/advisories/new).
Studio site: [kitepon.dev](https://kitepon.dev/). See [CONTRIBUTING.md](CONTRIBUTING.md) for the as-is posture.
