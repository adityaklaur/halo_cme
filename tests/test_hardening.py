"""Tests for the label correction, evaluation fixes and dashboard hardening."""
from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd
import yaml

from src.eval_metrics import alarm_with_hysteresis, false_alarm_episodes, metric_row, summary_row
from src.shock_id import identify_shock

ROOT = Path(__file__).resolve().parents[1]


# ── Shock identification ────────────────────────────────────────────────────

def test_shock_is_identified_independently_at_configured_time():
    frame = pd.read_csv(ROOT / "data" / "processed" / "aug2024_features_1min.csv", parse_dates=["timestamp"], low_memory=False)
    result = identify_shock(frame, "2024-08-09 00:00", "2024-08-15 23:59", window=8)
    cfg = yaml.safe_load((ROOT / "config" / "prototype.yaml").read_text())
    assert result["shock_time"] == str(pd.Timestamp(cfg["event"]["shock_time"])) == "2024-08-10 12:20:00"
    assert result["b_ratio"] >= 1.2 and result["t_ratio"] >= 1 / 1.5 and result["dv_km_s"] > 20


def test_no_discontinuity_at_paper_reported_time():
    """arXiv:2507.17523 reports 09:33 UTC; the data show no jump there."""
    frame = pd.read_csv(ROOT / "data" / "processed" / "aug2024_features_1min.csv", parse_dates=["timestamp"], low_memory=False)
    result = identify_shock(frame, "2024-08-10 09:00", "2024-08-10 10:30", window=8)
    assert result["shock_time"] is None


def test_shock_identification_robust_to_window_length():
    frame = pd.read_csv(ROOT / "data" / "processed" / "aug2024_features_1min.csv", parse_dates=["timestamp"], low_memory=False)
    times = [pd.Timestamp(identify_shock(frame, "2024-08-10 06:00", "2024-08-10 18:00", window=w)["shock_time"]) for w in (8, 10, 15)]
    assert max(times) - min(times) <= pd.Timedelta(minutes=5)


def test_labels_use_in_situ_shock():
    labels = yaml.safe_load((ROOT / "config" / "phase3_labels.yaml").read_text())
    august = next(e for e in labels["events"] if e["event_id"] == "AUG2024_COMPLEX_ICME_01")
    assert august["shock_reference"] == "2024-08-10T12:20:00"
    assert august["shock_reference_status"] == "IN_SITU_IPSHOCKS_CRITERIA"


def test_detector_calibrated_from_baseline_not_frozen_constants():
    cfg = yaml.safe_load((ROOT / "config" / "prototype.yaml").read_text())
    assert cfg["detector"]["calibration"] == "baseline"
    assert "transition_step_baseline" not in cfg["detector"]
    report = json.loads((ROOT / "data" / "processed" / "pipeline_report.json").read_text())
    assert report["detector"]["calibration"] == "baseline"
    assert set(report["evaluation_against_each_reference_marker"]) >= set(cfg["event"]["reference_markers"])


# ── Evaluation logic ────────────────────────────────────────────────────────

def _frame(scores, targets, start="2024-01-01"):
    n = len(scores)
    return pd.DataFrame({
        "event_id": "E1",
        "independent_interval_id": "I1",
        "timestamp": pd.date_range(start, periods=n, freq="min"),
        "score": np.asarray(scores, dtype=float),
        "target_binary": np.asarray(targets, dtype=int),
    })


def test_hysteresis_keeps_alarm_through_brief_dips():
    f = _frame([0, 5, 5, 5, 2, 5, 5, 0, 0], [0] * 9)
    on = f["score"] >= 4
    hold = f["score"] >= 1.5
    alarm = alarm_with_hysteresis(f, on, hold, persistence=2)
    assert alarm.tolist() == [False, False, True, True, True, True, True, False, False]
    plain = alarm_with_hysteresis(f, on, None, persistence=2)
    assert plain.tolist() == [False, False, True, True, False, False, True, False, False]


def test_nearby_alarms_merge_into_one_episode():
    f = _frame([0] * 120, [0] * 120)
    pred = np.zeros(120, dtype=bool)
    pred[10:15] = True
    pred[30:35] = True   # 15 min after the first → same episode with a 30 min gap
    pred[90:95] = True   # far away → new episode
    f["predicted_binary"] = pred
    assert false_alarm_episodes(f, merge_gap_minutes=30) == 2
    assert false_alarm_episodes(f, merge_gap_minutes=0) == 3


def test_summary_auc_ignores_single_class_folds():
    a = _frame(np.r_[np.zeros(50), np.ones(50)], np.r_[np.zeros(50), np.ones(50)])
    a["fold"] = "A"
    b = _frame(np.random.default_rng(0).random(60), np.zeros(60), start="2024-02-01")
    b["fold"] = "B"
    b["event_id"] = "E2"
    rows = []
    preds = []
    for frame in (a, b):
        frame["model"] = "m"
        frame["predicted_binary"] = frame["score"] >= 0.5
        row, _ = metric_row(frame, "model", "m", frame["fold"].iloc[0], "score")
        rows.append(row)
        preds.append(frame)
    folds = pd.DataFrame(rows)
    assert np.isnan(folds.loc[folds.fold == "B", "pr_auc"]).all()
    summary = summary_row(pd.concat(preds), folds, "model", "m", "score", n_boot=50)
    assert summary["pr_auc_scorable_folds"] == 1
    assert summary["pr_auc"] == folds.loc[folds.fold == "A", "pr_auc"].iloc[0]
    assert 0 <= summary["pr_auc_chance_level"] <= 1


def test_phase5_and_phase6_reports_expose_scorable_folds():
    for path, key in [("outputs/phase5/phase5_summary_metrics.csv", "mode"), ("outputs/phase6/phase6_summary_metrics.csv", "model")]:
        table = pd.read_csv(ROOT / path)
        assert {"pr_auc_scorable_folds", "pr_auc_chance_level", "f1_ci95_low", "f1_ci95_high"}.issubset(table.columns)
        assert (table["pr_auc_scorable_folds"] >= 1).all()


def test_label_sensitivity_covers_every_reference():
    cfg = yaml.safe_load((ROOT / "config" / "prototype.yaml").read_text())
    table = pd.read_csv(ROOT / "outputs" / "sensitivity" / "label_sensitivity_summary.csv")
    assert set(table["reference"]) == set(cfg["event"]["reference_markers"])
    assert {5, 6}.issubset(set(table["phase"]))


# ── Dashboard hardening ─────────────────────────────────────────────────────

def test_rebuild_buttons_are_gated():
    source = (ROOT / "app.py").read_text()
    for label in ["Rebuild Phases 2 to 6", "Rebuild Phase 3 ground truth", "Rebuild Phase 4 features",
                  "Re-run Phase 5 ablation", "Re-run Phase 6 baseline ML", "Build processed data now"]:
        assert f'if ADMIN and st.button("{label}")' in source
    assert "ENABLE_DATA_MANAGER = ADMIN" in source


def test_admin_gate_defaults(monkeypatch):
    import types

    fake_st = types.SimpleNamespace(secrets={}, session_state={}, sidebar=None)
    # Evaluate just the gate functions from app.py against a stub Streamlit object.
    source = (ROOT / "app.py").read_text()
    start = source.index("def _secret(")
    end = source.index("\n\n\n", source.index("def admin_controls_enabled("))
    namespace = {"st": fake_st, "os": __import__("os"), "hmac": __import__("hmac"), "ROOT": Path("/mount/src/halo_cme")}
    exec(compile("from __future__ import annotations\n" + source[start:end], "gate", "exec"), namespace)
    monkeypatch.delenv("TOPOCROSS_ADMIN", raising=False)
    assert namespace["admin_controls_enabled"]() is False            # Streamlit Cloud path
    namespace["ROOT"] = Path("/Users/someone/halo_cme")
    assert namespace["admin_controls_enabled"]() is True             # local run
    monkeypatch.setenv("TOPOCROSS_ADMIN", "0")
    assert namespace["admin_controls_enabled"]() is False            # explicit override
