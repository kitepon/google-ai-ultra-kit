import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for module in ("decision-router", "mcp-role-gate", "gcp-credit-guard", "colab-visual-qa"):
    sys.path.insert(0, str(ROOT / "modules" / module))
