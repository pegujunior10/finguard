"""Replay held-out test transactions against the API, like a live card feed.

Usage:  python -m finguard.simulator.replay --rate 5 --limit 500
"""
from __future__ import annotations

import argparse
import math
import time

import pandas as pd
import requests

from finguard.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--rate", type=float, default=5, help="transactions per second")
    ap.add_argument("--limit", type=int, default=500)
    args = ap.parse_args()

    cfg = load_config()
    test = pd.read_parquet(cfg["paths"]["processed"] / "fraud_test_scored.parquet").head(args.limit)
    feature_cols = [c for c in test.columns if c not in {"label", "score"}]
    flagged = caught = 0
    for i, row in enumerate(test.itertuples(index=False), 1):
        feats = {c: (None if isinstance(v, float) and math.isnan(v) else float(v))
                 for c, v in zip(feature_cols, (getattr(row, c) for c in feature_cols))}
        r = requests.post(f"{args.api}/score_transaction", json={"features": feats}, timeout=10).json()
        if r["decision"] == "flag_for_review":
            flagged += 1
            caught += int(row.label == 1)
            print(f"[{i}] ALERT p={r['probability']:.3f} true_label={row.label} reasons={r['reasons'][0]['feature']}")
        time.sleep(1 / args.rate)
    print(f"Done: {flagged} flagged, {caught} of them real fraud.")


if __name__ == "__main__":
    main()
