"""Single entry point for the TopoCross-SWIS build (Phases 2–6) and the
label-sensitivity analysis. The scripts in scripts/build_phases*.py are thin
wrappers around :func:`run_phases`.
"""
from __future__ import annotations

from pathlib import Path
import json
import shutil

import numpy as np
import pandas as pd
import yaml

from src.ground_truth import build_phase3_ground_truth
from src.phase4_features import build_phase4_features
from src.phase5_experiment import build_phase5_experiment
from src.phase6_ml import build_phase6_ml
from src.scientific_dataset import build_phase2_dataset

LABEL_COLUMNS = [
    "research_label",
    "icme_binary",
    "shock_binary",
    "solar_transient_binary",
    "phase3_label_confidence",
    "phase3_boundary_status",
]


def run_phases(root: Path, through: int = 6) -> dict:
    """Build Phase 2 → ``through`` with the standard config/output layout."""
    if not 2 <= through <= 6:
        raise ValueError("through must be between 2 and 6")
    result: dict[str, dict] = {}
    result["phase2"] = build_phase2_dataset(root, root / "config" / "phase2_events.yaml", root / "data" / "scientific")
    if through >= 3:
        result["phase3"] = build_phase3_ground_truth(root, root / "config" / "phase3_labels.yaml", root / "outputs" / "phase3")
    if through >= 4:
        result["phase4"] = build_phase4_features(root, root / "config" / "phase4_features.yaml", root / "outputs" / "phase4")
    features = root / "outputs" / "phase4" / "phase4_feature_dataset.csv"
    if through >= 5:
        result["phase5"] = build_phase5_experiment(
            root, root / "config" / "phase5_experiment.yaml", features, root / "outputs" / "phase5"
        )
    if through >= 6:
        result["phase6"] = build_phase6_ml(
            root,
            root / "config" / "phase6_ml.yaml",
            features,
            root / "outputs" / "phase4" / "phase4_feature_dictionary.csv",
            root / "outputs" / "phase6",
        )
    return result


def _relabel_phase4(phase4: pd.DataFrame, phase3: pd.DataFrame) -> pd.DataFrame:
    """Swap label columns into the (label-free) Phase 4 feature matrix."""
    keys = ["event_id", "timestamp"]
    labels = phase3[keys + [c for c in LABEL_COLUMNS if c in phase3.columns]]
    base = phase4.drop(columns=[c for c in LABEL_COLUMNS if c in phase4.columns])
    merged = base.merge(labels, on=keys, how="left", validate="one_to_one")
    if merged["icme_binary"].isna().any():
        raise ValueError("Relabelled Phase 4 matrix has rows without Phase 3 labels")
    return merged


def run_label_sensitivity(root: Path, event_id: str = "AUG2024_COMPLEX_ICME_01", include_phase6: bool = True) -> pd.DataFrame:
    """Re-run labels + Phase 5/6 for every August shock reference marker.

    Phase 4 features never use labels, so they are reused; only the label
    columns change. Results go to outputs/sensitivity/.
    """
    proto = yaml.safe_load((root / "config" / "prototype.yaml").read_text(encoding="utf-8"))
    references: dict[str, str] = dict(proto["event"].get("reference_markers", {}))
    labels_cfg = yaml.safe_load((root / "config" / "phase3_labels.yaml").read_text(encoding="utf-8"))
    phase4 = pd.read_csv(root / "outputs" / "phase4" / "phase4_feature_dataset.csv", parse_dates=["timestamp"], low_memory=False)
    out_root = root / "outputs" / "sensitivity"
    rows: list[dict] = []
    for name, shock in references.items():
        work = out_root / name
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        variant = json.loads(json.dumps(labels_cfg))
        for event in variant["events"]:
            if event["event_id"] == event_id:
                event["shock_reference"] = shock
                event["shock_reference_status"] = f"SENSITIVITY_{name.upper()}"
        cfg_path = work / "phase3_labels.yaml"
        cfg_path.write_text(yaml.safe_dump(variant, sort_keys=False), encoding="utf-8")
        build_phase3_ground_truth(root, cfg_path, work / "phase3")
        phase3 = pd.read_csv(work / "phase3" / "phase3_ground_truth_dataset.csv", parse_dates=["timestamp"], low_memory=False)
        features = work / "phase4_relabelled.csv"
        _relabel_phase4(phase4, phase3).to_csv(features, index=False)
        p5 = build_phase5_experiment(root, root / "config" / "phase5_experiment.yaml", features, work / "phase5")
        for m in p5["summary_metrics"]:
            rows.append({"reference": name, "shock_time": shock, "phase": 5, "method": m["mode"], **_pick(m)})
        if include_phase6:
            p6 = build_phase6_ml(
                root, root / "config" / "phase6_ml.yaml", features,
                root / "outputs" / "phase4" / "phase4_feature_dictionary.csv", work / "phase6",
            )
            shutil.rmtree(work / "phase6" / "models", ignore_errors=True)  # artifacts not needed here
            for m in p6["summary_metrics"]:
                rows.append({"reference": name, "shock_time": shock, "phase": 6, "method": m["model"], **_pick(m)})
        for bulky in [features, work / "phase3" / "phase3_ground_truth_dataset.csv",
                      work / "phase5" / "phase5_predictions.csv", work / "phase6" / "phase6_predictions.csv"]:
            bulky.unlink(missing_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv(out_root / "label_sensitivity_summary.csv", index=False)
    (out_root / "label_sensitivity_summary.json").write_text(
        json.dumps({"event_id": event_id, "references": references,
                    "rows": table.replace({np.nan: None}).to_dict(orient="records")}, indent=2),
        encoding="utf-8",
    )
    return table


def _pick(metric: dict) -> dict:
    keys = ["precision", "recall", "f1", "f1_ci95_low", "f1_ci95_high", "pr_auc", "pr_auc_chance_level",
            "roc_auc", "false_alarms_per_day", "false_alarms_per_day_ci95_low", "false_alarms_per_day_ci95_high",
            "detection_rate", "median_detection_delay_minutes"]
    return {k: metric.get(k) for k in keys}
