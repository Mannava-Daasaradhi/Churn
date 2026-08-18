"""Render the written report from the latest pipeline results."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve  # noqa: E402
from src.report import build_report  # noqa: E402


def main() -> int:
    cfg = load_config()
    reports = resolve(cfg["paths"]["reports_dir"])
    results = reports / "results.json"
    if not results.is_file():
        raise SystemExit("reports/results.json not found - run scripts/run_pipeline.py first")
    out = build_report(results, reports / "REPORT.md")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
