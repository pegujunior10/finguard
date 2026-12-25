"""Turn raw Kaggle files into one clean parquet file per task.

Every fraud dataset is mapped to the same columns:
  timestamp (seconds), amount, label, optional user_id, plus numeric features.

Usage:  python -m finguard.data.prepare fraud   |   python -m finguard.data.prepare credit
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from finguard.config import load_config


def prepare_fraud() -> pd.DataFrame:
    cfg = load_config()
    raw = cfg["paths"]["raw"]
    if cfg["fraud"]["dataset"] == "ulb":
        df = pd.read_csv(raw / "ulb" / "creditcard.csv")
        df = df.rename(columns={"Time": "timestamp", "Amount": "amount", "Class": "label"})
    else:
        tx = pd.read_csv(raw / "ieee" / "train_transaction.csv")
        ident = pd.read_csv(raw / "ieee" / "train_identity.csv")
        df = tx.merge(ident, on="TransactionID", how="left")
        df = df.rename(columns={"TransactionDT": "timestamp", "TransactionAmt": "amount",
                                "isFraud": "label", "card1": "user_id"})
        # Keep numeric columns only; encode a few useful categoricals as codes.
        for col in ["ProductCD", "card4", "card6", "P_emaildomain", "DeviceType"]:
            if col in df:
                df[col] = df[col].astype("category").cat.codes
        df = df.select_dtypes(include=[np.number])
    df = df.sort_values("timestamp").reset_index(drop=True)
    out = cfg["paths"]["processed"] / "fraud.parquet"
    df.to_parquet(out, index=False)
    print(f"fraud: {len(df):,} rows, fraud rate {df['label'].mean():.4%} -> {out}")
    return df


def prepare_credit() -> pd.DataFrame:
    cfg = load_config()
    df = pd.read_csv(cfg["paths"]["raw"] / "home_credit" / "application_train.csv")
    df = df.rename(columns={"TARGET": "label"})
    # Age band is kept for the fairness audit, not as a model feature.
    age = -df["DAYS_BIRTH"] / 365.25
    df["AGE_BAND"] = pd.cut(age, [0, 30, 45, 60, 120], labels=["<30", "30-45", "45-60", "60+"]).astype(str)
    df["DEBT_TO_INCOME"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_TO_INCOME"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    out = cfg["paths"]["processed"] / "credit.parquet"
    df.to_parquet(out, index=False)
    print(f"credit: {len(df):,} applicants, default rate {df['label'].mean():.2%} -> {out}")
    return df


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "fraud"
    {"fraud": prepare_fraud, "credit": prepare_credit}[task]()
