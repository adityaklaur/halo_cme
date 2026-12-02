#!/usr/bin/env python3
"""Download the NASA OMNI 1-minute reference series for every multi-event source.

Each source in ``config/multievent_sources.yaml`` declares a CDAWeb HAPI URL.
The raw HAPI CSV is saved under ``data/external/omni/raw/`` and a normalized
copy (fill values → NaN, continuity checked) is written to
``data/external/omni/<source_id>_omni_1min.csv``. The normalized files are
small and are committed to the repository so tests and the dashboard work on a
fresh clone; this script recreates them from the official source.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.multievent_processor import omni_quality, read_omni_csv  # noqa: E402


def download(url: str, target: Path, timeout: float = 120.0) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "TopoCross-SWIS research prototype"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 (fixed https URL)
        data = response.read()
    if not data.strip():
        raise RuntimeError(f"Empty OMNI response from {url}")
    target.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download raw files that already exist")
    args = parser.parse_args()

    config = yaml.safe_load((ROOT / "config" / "multievent_sources.yaml").read_text(encoding="utf-8"))
    omni_dir = ROOT / "data" / "external" / "omni"
    report = {}
    for source in config["sources"]:
        source_id = source["source_id"]
        raw = ROOT / source["omni_raw_file"]
        if args.force or not raw.exists():
            print(f"Downloading OMNI for {source_id} …", flush=True)
            download(source["omni_source_url"], raw)
        frame = read_omni_csv(raw)
        normalized = omni_dir / f"{source_id}_omni_1min.csv"
        frame.to_csv(normalized, index=False)
        quality = omni_quality(frame, source["start_date"], source["end_date"])
        report[source_id] = quality
        print(f"  {source_id}: {quality['records']} rows, continuous={quality['continuous_minute_index']}, "
              f"fully valid {quality['fully_valid_fraction']:.1%}")
    (omni_dir / "omni_download_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
