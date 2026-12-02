"""Shared event-wise evaluation for the Phase 5 rule ablation and Phase 6 baselines.

Design notes (why these choices):

* **Alarm rule with hysteresis.** An alarm switches on after ``persistence``
  consecutive minutes at or above the *on* threshold and stays on until the
  score drops below a lower *off* threshold. A single threshold makes alarms
  flicker on noisy one-minute data, which inflates false-alarm counts.
* **Alarm episodes.** Alarms separated by less than ``merge_gap_minutes`` are one
  operational episode; an operator would not receive a new warning every few
  minutes for the same disturbance.
* **Ranking metrics per fold.** Held-out independent intervals are often a single
  class (an all-quiet control or an all-event window), where PR-AUC/ROC-AUC are
  undefined. Pooling scores from different fold models is not meaningful either,
  because each model has its own score scale. Summary AUCs are therefore the
  mean over the folds that contain both classes, and the number of such folds
  is reported next to them.
* **Uncertainty.** Threshold metrics in the summary get a day-block bootstrap
  confidence interval so that small-sample results are not over-read.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve, roc_auc_score

DEFAULT_MERGE_GAP_MINUTES = 30


# ── Ranking metrics ─────────────────────────────────────────────────────────

def _clean(y: np.ndarray, score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    score = np.asarray(score, dtype=float)
    valid = np.isfinite(score)
    return np.asarray(y)[valid].astype(int), score[valid]


def safe_pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    y, score = _clean(y, score)
    if len(y) == 0 or np.unique(y).size < 2:
        return float("nan")
    precision, recall, _ = precision_recall_curve(y, score)
    order = np.argsort(recall)
    return float(auc(recall[order], precision[order]))


def safe_roc_auc(y: np.ndarray, score: np.ndarray) -> float:
    y, score = _clean(y, score)
    if len(y) == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


# ── Alarm logic ─────────────────────────────────────────────────────────────

def alarm_with_hysteresis(
    frame: pd.DataFrame,
    on: pd.Series,
    hold: pd.Series | None,
    persistence: int,
    group_column: str = "event_id",
) -> pd.Series:
    """Alarm state per minute, computed separately inside every event window.

    ``on``   – minute is at/above the trigger threshold.
    ``hold`` – minute is at/above the (lower) release threshold; ``None`` means
               no hysteresis (alarm ends as soon as ``on`` is false).
    """
    persistence = max(1, int(persistence))
    result = pd.Series(False, index=frame.index)
    order = frame.sort_values([group_column, "timestamp"]).index
    for _, index in frame.loc[order].groupby(group_column, sort=False).groups.items():
        trig = on.loc[index].fillna(False).astype(bool).to_numpy()
        keep = trig if hold is None else hold.loc[index].fillna(False).astype(bool).to_numpy()
        out = np.zeros(len(trig), dtype=bool)
        run = 0
        active = False
        for i in range(len(trig)):
            run = run + 1 if trig[i] else 0
            if active:
                active = bool(keep[i])
            if not active and run >= persistence:
                active = True
            out[i] = active
        result.loc[index] = out
    return result


def alarm_episodes(timestamps: pd.Series, flags: pd.Series, merge_gap_minutes: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Contiguous alarm runs, merged when separated by < ``merge_gap_minutes``."""
    data = pd.DataFrame({"t": pd.to_datetime(timestamps).to_numpy(), "f": flags.astype(bool).to_numpy()}).sort_values("t")
    episodes: list[list[pd.Timestamp]] = []
    start = prev = None
    for t, f in zip(data["t"], data["f"]):
        if f:
            if start is None:
                start = t
            prev = t
        elif start is not None:
            episodes.append([start, prev])
            start = None
    if start is not None:
        episodes.append([start, prev])
    merged: list[list[pd.Timestamp]] = []
    gap = pd.Timedelta(minutes=int(merge_gap_minutes))
    for ep in episodes:
        if merged and ep[0] - merged[-1][1] <= gap:
            merged[-1][1] = ep[1]
        else:
            merged.append(ep)
    return [(a, b) for a, b in merged]


def false_alarm_episodes(frame: pd.DataFrame, merge_gap_minutes: int = DEFAULT_MERGE_GAP_MINUTES) -> int:
    """Alarm episodes that start on a negative (non-event) minute."""
    total = 0
    for _, event in frame.groupby("event_id", sort=False):
        event = event.sort_values("timestamp")
        target = event.set_index("timestamp")["target_binary"]
        for start, _end in alarm_episodes(event["timestamp"], event["predicted_binary"], merge_gap_minutes):
            if int(target.get(start, 0)) == 0:
                total += 1
    return total


# ── Event detection timing ──────────────────────────────────────────────────

def event_detection_rows(frame: pd.DataFrame, key_name: str, key: str, fold: str) -> list[dict]:
    rows: list[dict] = []
    for event_id, event in frame.groupby("event_id", sort=False):
        event = event.sort_values("timestamp")
        positive = event.loc[event["target_binary"] == 1]
        if positive.empty:
            continue
        reference = positive["timestamp"].min()
        onset_is_internal = bool(reference > event["timestamp"].min())
        alarms = event.loc[event["predicted_binary"].astype(bool), "timestamp"]
        detected_at = alarms.min() if not alarms.empty else pd.NaT
        after = alarms[alarms >= reference]
        detected_for_delay = after.min() if (onset_is_internal and not after.empty) else pd.NaT
        delay = (detected_for_delay - reference).total_seconds() / 60.0 if pd.notna(detected_for_delay) else np.nan
        # Signed offset of the *first* alarm in the window: negative = alarm
        # before the labeled onset (possible early warning or false alarm).
        first_offset = (
            (detected_at - reference).total_seconds() / 60.0
            if onset_is_internal and pd.notna(detected_at)
            else np.nan
        )
        rows.append({
            key_name: key,
            "fold": fold,
            "event_id": event_id,
            "independent_interval_id": event["independent_interval_id"].iloc[0],
            "reference_positive_onset": reference if onset_is_internal else pd.NaT,
            "onset_reference_status": "INTERNAL_LABELED_BOUNDARY" if onset_is_internal else "WINDOW_START_NOT_EXACT_ONSET",
            "detected_at": detected_at,
            "detected": bool(pd.notna(detected_at)),
            "detection_delay_minutes": delay,
            "first_alarm_offset_minutes": first_offset,
        })
    return rows


# ── Metric rows ─────────────────────────────────────────────────────────────

def _threshold_counts(y: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    y = y.astype(int)
    pred = pred.astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    return tn, fp, fn, tp


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def metric_row(
    frame: pd.DataFrame,
    key_name: str,
    key: str,
    fold: str,
    score_column: str,
    merge_gap_minutes: int = DEFAULT_MERGE_GAP_MINUTES,
) -> tuple[dict, list[dict]]:
    valid = frame[score_column].notna()
    sub = frame.loc[valid]
    y = sub["target_binary"].astype(int).to_numpy()
    pred = sub["predicted_binary"].astype(bool).to_numpy()
    score = sub[score_column].to_numpy(float)
    tn, fp, fn, tp = _threshold_counts(y, pred)
    precision, recall, f1 = _prf(tp, fp, fn)
    delays = event_detection_rows(sub, key_name, key, fold)
    delay_values = [r["detection_delay_minutes"] for r in delays if np.isfinite(r["detection_delay_minutes"])]
    episodes = false_alarm_episodes(sub, merge_gap_minutes)
    negative_minutes = int((y == 0).sum())
    positive_events = len(delays)
    detected_events = sum(int(r["detected"]) for r in delays)
    row = {
        key_name: key,
        "fold": fold,
        "records": int(len(sub)),
        "positive_minutes": int(y.sum()),
        "negative_minutes": negative_minutes,
        "positive_rate": float(y.mean()) if len(y) else np.nan,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "pr_auc": safe_pr_auc(y, score),
        "roc_auc": safe_roc_auc(y, score),
        "false_alarm_episodes": int(episodes),
        "false_alarms_per_day": episodes / (negative_minutes / 1440.0) if negative_minutes else np.nan,
        "positive_events": positive_events,
        "detected_events": detected_events,
        "detection_rate": detected_events / positive_events if positive_events else np.nan,
        "median_detection_delay_minutes": float(np.median(delay_values)) if delay_values else np.nan,
        "missed_events": positive_events - detected_events,
    }
    return row, delays


def _bootstrap_ci(sub: pd.DataFrame, n_boot: int, seed: int, merge_gap_minutes: int) -> dict:
    """Day-block bootstrap for precision, recall, F1 and false alarms per day."""
    days = sub["timestamp"].dt.floor("D")
    keys = days.astype("int64").to_numpy()
    unique = np.unique(keys)
    if len(unique) < 3 or n_boot <= 0:
        return {}
    by_day = {k: sub.loc[keys == k] for k in unique}
    stats = {"precision": [], "recall": [], "f1": [], "false_alarms_per_day": []}
    rng = np.random.default_rng(seed)
    per_day = {}
    for k, d in by_day.items():
        y = d["target_binary"].astype(int).to_numpy()
        p = d["predicted_binary"].astype(bool).to_numpy()
        tn, fp, fn, tp = _threshold_counts(y, p)
        per_day[k] = (fp, fn, tp, int((y == 0).sum()), false_alarm_episodes(d, merge_gap_minutes))
    for _ in range(n_boot):
        sample = rng.choice(unique, size=len(unique), replace=True)
        fp = fn = tp = neg = eps = 0
        for k in sample:
            a, b, c, d, e = per_day[k]
            fp += a; fn += b; tp += c; neg += d; eps += e
        precision, recall, f1 = _prf(tp, fp, fn)
        stats["precision"].append(precision)
        stats["recall"].append(recall)
        stats["f1"].append(f1)
        stats["false_alarms_per_day"].append(eps / (neg / 1440.0) if neg else np.nan)
    out = {}
    for name, values in stats.items():
        arr = np.asarray(values, dtype=float)
        arr = arr[np.isfinite(arr)]
        if len(arr):
            out[f"{name}_ci95_low"] = float(np.quantile(arr, 0.025))
            out[f"{name}_ci95_high"] = float(np.quantile(arr, 0.975))
    return out


def summary_row(
    predictions: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    key_name: str,
    key: str,
    score_column: str,
    merge_gap_minutes: int = DEFAULT_MERGE_GAP_MINUTES,
    n_boot: int = 500,
    seed: int = 7,
) -> dict:
    """Pooled threshold metrics + fold-wise ranking metrics + bootstrap CIs."""
    row, _ = metric_row(predictions, key_name, key, "ALL_EVENTWISE_FOLDS", score_column, merge_gap_minutes)
    folds = fold_metrics.loc[fold_metrics[key_name] == key]
    for metric in ("pr_auc", "roc_auc"):
        values = pd.to_numeric(folds[metric], errors="coerce").dropna()
        row[metric] = float(values.mean()) if len(values) else np.nan
        row[f"{metric}_scorable_folds"] = int(len(values))
    scorable = folds.loc[pd.to_numeric(folds["pr_auc"], errors="coerce").notna()]
    row["pr_auc_chance_level"] = float(scorable["positive_rate"].mean()) if len(scorable) else np.nan
    row["auc_note"] = (
        "Mean over held-out folds containing both classes; single-class folds "
        "(all-quiet controls or all-event windows) have no defined AUC."
    )
    sub = predictions.loc[predictions[score_column].notna()].copy()
    sub["timestamp"] = pd.to_datetime(sub["timestamp"])
    row.update(_bootstrap_ci(sub, n_boot, seed, merge_gap_minutes))
    return row
