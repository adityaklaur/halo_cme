#!/usr/bin/env python3
"""Compatibility wrapper: builds Phases 2–3 (see scripts/run_pipeline.py for all options)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_pipeline import main  # noqa: E402

if __name__ == "__main__":
    main(["--august", "skip", "--through", "3", *sys.argv[1:]], default_through=3)
