"""Non-UI services used by the Streamlit dashboard (app.py).

Pipeline runners, raw-file upload handling and data-coverage checks live here
so the dashboard module only contains presentation code.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def run_rebuild():
    return run_script_with_terminal_logs(ROOT / "scripts" / "rebuild_processed.py")


def run_uploaded_swis_only_build(selected: list[str] | None = None):
    extra_args = ["--pairs", ",".join(selected)] if selected else []
    return run_script_with_terminal_logs(ROOT / "scripts" / "build_uploaded_swis_only.py", extra_args)


def run_phase2_build():
    return run_script_with_terminal_logs(ROOT / "scripts" / "build_phases2_and3.py")


def run_phase3_build():
    return run_script_with_terminal_logs(ROOT / "scripts" / "phase3_ground_truth.py")


def run_phase4_build():
    return run_script_with_terminal_logs(ROOT / "scripts" / "build_phase4_features.py")


def run_phase5_build():
    return run_script_with_terminal_logs(ROOT / "scripts" / "run_phase5_experiment.py")


def run_phase6_build():
    return run_script_with_terminal_logs(ROOT / "scripts" / "run_phase6_ml.py")


def run_phases2_to6_build():
    return run_script_with_terminal_logs(ROOT / "scripts" / "build_phases2_to6.py")


def run_script_with_terminal_logs(script_path: Path, extra_args: list[str] | None = None) -> subprocess.CompletedProcess:
    command = [sys.executable, str(script_path), *(extra_args or [])]
    print(f"[TopoCross] Starting: {' '.join(command)}", flush=True)
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return_code = process.wait()
    print(f"[TopoCross] Finished with exit code {return_code}", flush=True)
    return subprocess.CompletedProcess(command, return_code, stdout="".join(lines), stderr="")


def process_output(result: subprocess.CompletedProcess) -> str:
    output = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()
    return output or "Full logs were streamed to the terminal running Streamlit."


def save_uploaded_raw_files(files, destination: Path) -> list[Path]:
    destination.mkdir(parents=True, exist_ok=True)
    saved = []
    for uploaded in files or []:
        safe_name = Path(uploaded.name).name
        target = destination / safe_name
        target.write_bytes(uploaded.getbuffer())
        saved.append(target)
    return saved


def available_swis_only_pairs() -> list[str]:
    pattern = re.compile(r"_(20\d{6})_.*_(V\d+)\.cdf$")
    pairs_by_kind = []
    for kind in ["th1", "th2"]:
        folder = ROOT / "data" / "raw" / kind
        pairs = set()
        if folder.exists():
            for path in folder.glob("*.cdf"):
                match = pattern.search(path.name)
                if match:
                    pairs.add(f"{match.group(1)}_{match.group(2)}")
        pairs_by_kind.append(pairs)
    return sorted(set.intersection(*pairs_by_kind)) if pairs_by_kind else []


def clear_uploaded_raw_files() -> None:
    raw = ROOT / "data" / "raw"
    for child in ["th1", "th2", "blk", "mag"]:
        folder = raw / child
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)


def full_rebuild_coverage() -> tuple[pd.DataFrame, bool]:
    cfg = yaml.safe_load((ROOT / "config" / "prototype.yaml").read_text())
    version = cfg["swis"]["version"]
    start = pd.Timestamp(cfg["processing"]["start_date"])
    end = pd.Timestamp(cfg["processing"]["end_date"])
    dates = [d.strftime("%Y%m%d") for d in pd.date_range(start, end, freq="D")]
    specs = {
        "TH1": [(ROOT / "data" / "raw" / "th1", lambda d: f"*{d}*{version}.cdf"), (ROOT / "tha1", lambda d: f"*{d}*{version}.cdf")],
        "TH2": [(ROOT / "data" / "raw" / "th2", lambda d: f"*{d}*{version}.cdf"), (ROOT / "tha2", lambda d: f"*{d}*{version}.cdf")],
        "BLK": [(ROOT / "data" / "raw" / "blk", lambda d: f"*{d}*{version}.cdf"), (ROOT / "swis_BLK", lambda d: f"*{d}*{version}.cdf")],
        "MAG L2": [(ROOT / "data" / "raw" / "mag", lambda d: f"L2_AL1_MAG_{d}_V00.nc"), (ROOT / "mag_2026Aug23T210145602", lambda d: f"L2_AL1_MAG_{d}_V00.nc")],
    }
    rows = []
    all_present = True
    for date in dates:
        row = {"date": date}
        for label, locations in specs.items():
            found = False
            for folder, pattern in locations:
                if folder.exists() and list(folder.glob(pattern(date))):
                    found = True
                    break
            row[label] = "OK" if found else "MISSING"
            all_present = all_present and found
        rows.append(row)
    return pd.DataFrame(rows), all_present
