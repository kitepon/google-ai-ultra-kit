# Guide for AI coding agents

You are adapting this kit for one user. Take the modules the user needs; each folder under `modules/` stands alone.

## Map

| Path | Entry point | Configure with |
|---|---|---|
| `modules/colab-visual-qa/` | `python3 colab_runner.py run <dir> --out <dir>` / `sweep` | `COLAB_TOKEN_PATH`, `GOOGLE_CLOUD_QUOTA_PROJECT`, optional `DRIVE_TOKEN_PATH`, `LOCAL_VLM_BASE_URL` |
| `modules/decision-router/` | `python3 decision_router.py yes-no\|route\|batch\|mcp` | `GEMINI_API_KEY` |
| `modules/mcp-role-gate/` | `python3 mcp_role_gate.py -- <upstream command>` | `MCP_ROLE`, `MCP_ALLOW_TOOLS` |
| `modules/gcp-credit-guard/` | `python3 check_credit_budget.py --tier pro\|5x\|20x` | `GCP_BILLING_ACCOUNT_ID` |

Diagrams, contracts, state tables and guards: [`docs/architecture.md`](docs/architecture.md). Read it before changing code.

## Where to adapt

- Model on the Colab GPU: `VLM_MODEL`, `VLLM_PACKAGE` (pin versions that match the current Colab driver).
- Defect categories and prompts: top of `remote_infer.py`.
- GPU types: `SKUS` in `colab_runner.py`.
- Screenshot capture is yours to write; the runner only reads a folder. For cross-platform comparison lay it out as
  `<screen>/<platform>-<class>/<state>.png` (for example `home/ios-phone/base.png`).

## Rules to keep

- Use only official, documented APIs. Do not script consumer web apps.
- Secrets come from files or environment variables outside the repository. Never commit them, log them, or copy refresh
  tokens to a cloud VM.
- Anything that rents a GPU must record what it asked for before asking, and confirm deletion (HTTP 404).
- Confirm with the user before a step that spends money or compute units.
- Run `python3 -m unittest discover -s tests` after changes; it includes a lint for secrets and private identifiers.

API names, models, prices and limits change. Check the current official documentation before relying on them.
