"""Entrypoint do Painel Diário do Confinamento (local e Hugging Face Spaces)."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.dashboard import build_dashboard  # noqa: E402

demo = build_dashboard(
    splits_dir=_REPO_ROOT / "data" / "splits",
    bundle_dir=_REPO_ROOT / "outputs" / "panel_test_bundle",
)

if __name__ == "__main__":
    demo.launch()
