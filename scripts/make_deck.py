"""Build the v3 deck with measured results from the latest pipeline run."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve  # noqa: E402
from src.deck import build_deck  # noqa: E402

SOURCE = "Churn_Prediction_Text_Analytics_v2.pptx"
OUTPUT = "Churn_Prediction_Text_Analytics_v3.pptx"


def main() -> int:
    cfg = load_config()
    reports = resolve(cfg["paths"]["reports_dir"])
    results = reports / "results.json"
    source = ROOT / SOURCE
    if not results.is_file():
        raise SystemExit("reports/results.json not found - run scripts/run_pipeline.py first")
    if not source.is_file():
        raise SystemExit(f"Source deck not found: {source}")
    out = build_deck(results, source, ROOT / OUTPUT, resolve(cfg["paths"]["figures_dir"]))
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
