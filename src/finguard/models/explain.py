"""Plain-language reasons for a single prediction, using SHAP."""
from __future__ import annotations

import pandas as pd
import shap

_explainers: dict[int, shap.TreeExplainer] = {}


def top_reasons(model, row: pd.DataFrame, k: int = 3) -> list[dict]:
    """Return the k features that pushed this prediction up the most."""
    key = id(model)
    if key not in _explainers:
        _explainers[key] = shap.TreeExplainer(model)
    values = _explainers[key].shap_values(row)
    if isinstance(values, list):  # older SHAP returns one array per class
        values = values[1]
    contrib = pd.Series(values[0], index=row.columns).sort_values(ascending=False)
    return [{"feature": f, "value": None if pd.isna(row.iloc[0][f]) else float(row.iloc[0][f]),
             "impact": round(float(v), 4)} for f, v in contrib.head(k).items()]
