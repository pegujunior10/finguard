"""Behavioural features for fraud detection.

All features look only at a user's *earlier* transactions, so nothing from the
future leaks into a prediction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HOUR = 3600
DAY = 24 * HOUR


def _count_in_window(times: np.ndarray, window: float) -> np.ndarray:
    """Number of earlier events within `window` seconds (excluding the event itself)."""
    starts = np.searchsorted(times, times - window, side="left")
    return np.arange(len(times)) - starts


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-user velocity and spend-deviation features.

    Expects columns: user_id, timestamp (seconds), amount. Returns a copy.
    """
    out = df.sort_values(["user_id", "timestamp"]).copy()
    groups = out.groupby("user_id", sort=False)

    out["tx_count_1h"] = 0
    out["tx_count_24h"] = 0
    for _, idx in groups.indices.items():
        t = out["timestamp"].to_numpy()[idx]
        out.iloc[idx, out.columns.get_loc("tx_count_1h")] = _count_in_window(t, HOUR)
        out.iloc[idx, out.columns.get_loc("tx_count_24h")] = _count_in_window(t, DAY)

    # Mean and std of the user's previous amounts (shifted: excludes the current one).
    prev_mean = groups["amount"].transform(lambda s: s.shift().expanding().mean())
    prev_std = groups["amount"].transform(lambda s: s.shift().expanding().std())
    out["amount_vs_user_mean"] = out["amount"] / prev_mean
    out["amount_zscore_user"] = (out["amount"] - prev_mean) / prev_std.replace(0, np.nan)
    out["secs_since_prev_tx"] = groups["timestamp"].diff()
    out["user_tx_number"] = groups.cumcount()
    return out.sort_index()


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["hour_of_day"] = (out["timestamp"] // HOUR) % 24
    out["log_amount"] = np.log1p(out["amount"])
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = add_time_features(df)
    if "user_id" in out:
        out = add_velocity_features(out)
    return out
