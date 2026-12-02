#!/usr/bin/env python3
"""Build TopoCross-SWIS end to end.

    python3 scripts/run_pipeline.py                 # August detector (from processed) + Phases 2–6
    python3 scripts/run_pipeline.py --through 3     # stop after Phase 3
    python3 scripts/run_pipeline.py --august raw    # rebuild August from raw TH1/TH2/BLK/MAG first
    python3 scripts/run_pipeline.py --sensitivity   # also re-run labels + Phase 5/6 for every shock reference
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import run_label_sensitivity, run_phases  # noqa: E402


def main(argv: list[str] | None = None, default_through: int = 6) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--through", type=int, default=default_through, choices=range(2, 7), help="last phase to build")
    parser.add_argument("--august", choices=["processed", "raw", "skip"], default="processed",
                        help="re-run the August detector from processed data (default), rebuild from raw files, or skip")
    parser.add_argument("--sensitivity", action="store_true", help="run the August shock-reference sensitivity analysis")
    parser.add_argument("--strict-research-ready", action="store_true", help="exit 2 unless Phases 2 and 3 are research-ready")
    args = parser.parse_args(argv)

    if args.august != "skip":
        extra = ["--from-processed"] if args.august == "processed" else []
        subprocess.run([sys.executable, str(ROOT / "scripts" / "rebuild_processed.py"), *extra], check=True)
        subprocess.run([sys.executable, str(ROOT / "scripts" / "identify_shock.py")], check=True)

    result = run_phases(ROOT, args.through)
    summary = {
        "phase2_research_ready": result["phase2"].get("research_ready"),
        "phase3_valid": result.get("phase3", {}).get("phase3_valid"),
        "phase5_evidence": result.get("phase5", {}).get("evidence_status"),
        "phase6_ranking": result.get("phase6", {}).get("model_ranking"),
    }
    if args.sensitivity:
        if args.through < 4:
            parser.error("--sensitivity needs --through 4 or later")
        table = run_label_sensitivity(ROOT, include_phase6=args.through >= 6)
        summary["sensitivity_rows"] = int(len(table))
    print(json.dumps(summary, indent=2, default=str))
    if "phase3" in result and not result["phase3"]["phase3_valid"]:
        raise SystemExit(1)
    if args.strict_research_ready and not (result["phase2"]["research_ready"] and result.get("phase3", {}).get("research_ready")):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
