# google-ai-ultra-kit

[![Tests](https://github.com/kitepon/google-ai-ultra-kit/actions/workflows/test.yml/badge.svg)](https://github.com/kitepon/google-ai-ultra-kit/actions/workflows/test.yml)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](requirements.txt)

> Hand your AI coding agent small, readable tools for the developer side of a Google AI Ultra (or Pro) subscription.

Small, readable building blocks for getting real work out of a Google AI Ultra (or Pro) subscription through **official
developer surfaces**: the Public Colab API, the Gemini Decisions API, Google Cloud budgets, and the MCP protocol.
Made to be handed to your AI coding agent, which adapts it to your environment. Start it with [`AGENTS.md`](AGENTS.md).

**Provided as is.** A reference kit, not a product: no packages, no releases to track, no issue support, no promises.
Fork it and change it. [MIT License](LICENSE). Not affiliated with or endorsed by Google.
Made by [kitepon.dev](https://kitepon.dev/).

Design and contracts: [docs/architecture.md](docs/architecture.md). Security: [SECURITY.md](SECURITY.md).
Contributing: [CONTRIBUTING.md](CONTRIBUTING.md).

| Part | What it does | Needs |
|---|---|---|
| [`modules/colab-visual-qa`](modules/colab-visual-qa/README.md) | Finds visual defects in app screenshots with a vision model on a Colab GPU, plus pixel contrast on your CPU | Colab compute units, a Cloud project, Pillow, numpy, websocket-client |
| [`modules/decision-router`](modules/decision-router/README.md) | Calibrated yes/no, routing and batch judgments (CLI and MCP) | stdlib only; Gemini API key (Paid Tier) |
| [`modules/mcp-role-gate`](modules/mcp-role-gate/README.md) | Read-only role in front of any stdio MCP server | stdlib only |
| [`modules/gcp-credit-guard`](modules/gcp-credit-guard/README.md) | Checks your budget alert covers the monthly developer credit | stdlib only; gcloud |
| [`skills/external-reference-librarian`](skills/external-reference-librarian/SKILL.md) | Agent skill: external-reference librarian | |
| [`skills/ultra-media-studio-pipeline`](skills/ultra-media-studio-pipeline/SKILL.md) | Agent skill: human-operated media studio workflow | |
| [`guides/ultra-benefits-and-traps.md`](guides/ultra-benefits-and-traps.md) | Plan differences, activation traps, expiry | |

## Quickstart

Python 3.11+ on Linux or macOS. **3 of the 4 modules (`decision-router`, `mcp-role-gate`, `gcp-credit-guard`) run on the
standard library with zero `pip install`.** Only `colab-visual-qa` needs `requirements.txt`, and it uses `flock`.

**With an AI coding agent**, give it [`AGENTS.md`](AGENTS.md) and [`docs/architecture.md`](docs/architecture.md):

```text
Read AGENTS.md and docs/architecture.md in this repository.
Adapt only the modules I need to my environment, and ask me before anything that spends money or compute units.
```

**By hand**, offline and with no account:

```sh
git clone https://github.com/kitepon/google-ai-ultra-kit.git
cd google-ai-ultra-kit

# zero install
python3 modules/mcp-role-gate/mcp_role_gate.py --help
PYTHONPATH=tests python3 -m unittest test_decision_router test_mcp_role_gate test_credit_budget

# full offline suite
pip install -r requirements.txt
python3 -m unittest discover -s tests
```

Cloud features spend your own credits and compute units. Read each module's README before running it.
