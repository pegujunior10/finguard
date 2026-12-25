"""Shared helpers: time-based split and model saving."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


def time_split(df: pd.DataFrame, test_fraction: float, time_col: str = "timestamp"):
    """Train on the earliest rows, test on the latest. Never shuffle time series."""
    df = df.sort_values(time_col)
    cut = int(len(df) * (1 - test_fraction))
    return df.iloc[:cut], df.iloc[cut:]


def save_bundle(path: Path, model, features: list[str], meta: dict) -> None:
    joblib.dump({"model": model, "features": features, "meta": meta}, path)


def load_bundle(path: Path) -> dict:
    return joblib.load(path)


def write_report(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
