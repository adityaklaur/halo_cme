#!/usr/bin/env python3
"""Identify the August 2024 interplanetary shock in the Aditya-L1 data.

Uses IPShocks jump criteria (src/shock_id.py), which are independent of the
TopoCross detector, and writes the evidence plus the external cross-check
references to outputs/phase3/shock_identification.json.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.shock_id import identify_shock  # noqa: E402

SEARCH = ("2024-08-09 00:00", "2024-08-15 23:59")


def main() -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "prototype.yaml").read_text(encoding="utf-8"))
    frame = pd.read_csv(ROOT / "data" / "processed" / "aug2024_features_1min.csv", parse_dates=["timestamp"], low_memory=False)
    primary = identify_shock(frame, *SEARCH, window=8)
    robustness = {f"window_{w}_min": identify_shock(frame, *SEARCH, window=w)["shock_time"] for w in (8, 10, 15)}
    with_density = identify_shock(frame, *SEARCH, window=8, require_density=True)["shock_time"]
    configured = str(pd.Timestamp(cfg["event"]["shock_time"]))
    report = {
        "event": "AUG2024_COMPLEX_ICME_01",
        "identified": primary,
        "window_robustness": robustness,
        "with_density_criterion_required": with_density,
        "configured_shock_time": configured,
        "configured_matches_identification": configured == primary["shock_time"],
        "external_references": cfg["event"].get("reference_markers", {}),
        "notes": [
            "SWIS one-minute proton density is noisy for this event, so the density ratio is reported but not required.",
            "NASA OMNI_HRO_1MIN (source spacecraft Wind, ID 51) places the shock at the bow-shock nose at 12:48 UTC with a ~48 min time shift, i.e. ~12:00 UTC at Wind near L1.",
            "arXiv:2507.17523 reports 09:33 UTC; no discontinuity is present at that time in Aditya-L1 or OMNI data.",
        ],
    }
    out = ROOT / "outputs" / "phase3" / "shock_identification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("window_robustness", "configured_shock_time", "configured_matches_identification")}, indent=2))
    return report


if __name__ == "__main__":
    main()
