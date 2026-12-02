"""Independent interplanetary-shock identification for label construction.

The minute-level labels must not come from the project's own detector, or the
detector would be graded against itself. This module applies the jump criteria
used by the Heliospheric Shock Database (IPShocks; Kilpua et al. 2015,
Ann. Geophys. 33, 1381) to the Aditya-L1 one-minute series:

    B_down / B_up  >= 1.2
    N_down / N_up  >= 1.2
    T_down / T_up  >= 1 / 1.5
    V_down - V_up  >  20 km/s       (fast-forward shock)

Upstream/downstream values are medians of ``window`` minutes immediately
before/after the candidate minute. Because SWIS one-minute proton density can be
too noisy for the density ratio, the density criterion can be reported without
being required (``require_density=False``); the outcome of every criterion is
returned so the choice stays visible.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CRITERIA = {"b_ratio": 1.2, "n_ratio": 1.2, "t_ratio": 1 / 1.5, "dv_km_s": 20.0}


def jump_table(frame: pd.DataFrame, start: str, end: str, window: int = 8) -> pd.DataFrame:
    cols = {"bmag_gse": "B", "proton_density": "N", "proton_thermal": "T", "proton_bulk_speed": "V"}
    data = frame.set_index("timestamp").loc[start:end, list(cols)].rename(columns=cols)
    up = data.rolling(window, min_periods=max(3, window // 2)).median().shift(1)
    down = data[::-1].rolling(window, min_periods=max(3, window // 2)).median()[::-1].shift(-1)
    out = pd.DataFrame(index=data.index)
    out["b_ratio"] = down["B"] / up["B"]
    out["n_ratio"] = down["N"] / up["N"]
    out["t_ratio"] = down["T"] / up["T"]
    out["dv_km_s"] = down["V"] - up["V"]
    out["b_ok"] = out["b_ratio"] >= CRITERIA["b_ratio"]
    out["n_ok"] = out["n_ratio"] >= CRITERIA["n_ratio"]
    out["t_ok"] = out["t_ratio"] >= CRITERIA["t_ratio"]
    out["v_ok"] = out["dv_km_s"] > CRITERIA["dv_km_s"]
    return out


def identify_shock(
    frame: pd.DataFrame,
    start: str,
    end: str,
    window: int = 8,
    require_density: bool = False,
) -> dict:
    """Return the shock minute (largest field jump inside the first run of minutes
    meeting the criteria) together with the jump ratios that justify it."""
    table = jump_table(frame, start, end, window)
    ok = table["b_ok"] & table["t_ok"] & table["v_ok"]
    if require_density:
        ok &= table["n_ok"]
    if not ok.any():
        return {"shock_time": None, "criteria": CRITERIA, "window_minutes": window,
                "require_density": require_density, "search_interval": [start, end]}
    flags = ok.to_numpy()
    first = int(np.argmax(flags))
    last = first
    while last + 1 < len(flags) and flags[last + 1]:
        last += 1
    run = table.iloc[first:last + 1]
    shock = run["b_ratio"].idxmax()
    row = table.loc[shock]
    return {
        "shock_time": str(shock),
        "qualifying_run": [str(run.index[0]), str(run.index[-1])],
        "b_ratio": float(row["b_ratio"]),
        "n_ratio": float(row["n_ratio"]),
        "t_ratio": float(row["t_ratio"]),
        "dv_km_s": float(row["dv_km_s"]),
        "density_criterion_met": bool(row["n_ok"]),
        "criteria": CRITERIA,
        "window_minutes": window,
        "require_density": require_density,
        "search_interval": [start, end],
        "method": "IPShocks jump criteria (Kilpua et al. 2015) on Aditya-L1 MAG + SWIS one-minute data",
    }
