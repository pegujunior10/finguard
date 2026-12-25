"""Train the credit-default models and run the fairness audit.

Usage:  python -m finguard.models.train_credit
"""
from __future__ import annotations

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from finguard.config import load_config
from finguard.evaluation import metrics as M
from finguard.evaluation.fairness import fairness_report
from finguard.models.common import lgbm_params, save_bundle, write_report

# Protected attributes are never model inputs; they are used only to audit fairness.
EXCLUDE = {"label", "SK_ID_CURR", "CODE_GENDER", "AGE_BAND", "DAYS_BIRTH"}


def scores(name, y, p) -> dict:
    return {"model": name, "roc_auc": M.roc_auc(y, p), "gini": M.gini(y, p), "ks": M.ks_statistic(y, p)}


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(cfg["paths"]["processed"] / "credit.parquet")
    # Home Credit has no application date, so we use a stratified random split.
    train, test = train_test_split(df, test_size=cfg["credit"]["test_fraction"],
                                   stratify=df["label"], random_state=42)
    features = [c for c in df.select_dtypes(include=[np.number]).columns if c not in EXCLUDE]
    Xtr, ytr, Xte, yte = train[features], train["label"], test[features], test["label"]

    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    results = []
    with mlflow.start_run(run_name="credit_logreg_baseline"):
        base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000))
        base.fit(Xtr, ytr)
        r = scores("logreg_baseline", yte, base.predict_proba(Xte)[:, 1])
        mlflow.log_metrics({k: v for k, v in r.items() if k != "model"})
        results.append(r)

    with mlflow.start_run(run_name="credit_lightgbm"):
        params, rounds, val_frac = lgbm_params(cfg)
        fit, val = train_test_split(train, test_size=val_frac, stratify=train["label"], random_state=42)
        model = lgb.LGBMClassifier(**params)
        model.fit(fit[features], fit["label"], eval_set=[(val[features], val["label"])],
                  eval_metric="auc", callbacks=[lgb.early_stopping(rounds, verbose=False)])
        p = model.predict_proba(Xte)[:, 1]
        r = scores("lightgbm", yte, p)
        mlflow.log_metrics({k: v for k, v in r.items() if k != "model"})
        results.append(r)

    # Reject the riskiest 15% of applicants (adjust to the lender's appetite).
    threshold = float(np.quantile(p, 0.85))
    rejected = (p >= threshold).astype(int)
    fairness = {col: fairness_report(yte, rejected, test[col].astype(str))
                for col in cfg["credit"]["sensitive_features"]}

    save_bundle(cfg["paths"]["models"] / "credit_lgbm.joblib", model, features, {"threshold": threshold})
    write_report(cfg["paths"]["reports"] / "credit_results.json",
                 {"results": results, "threshold": threshold, "fairness": fairness})
    print(pd.DataFrame(results).round(4).to_string(index=False))
    for col, rep in fairness.items():
        print(f"{col}: demographic parity diff {rep['demographic_parity_difference']:.3f}")


if __name__ == "__main__":
    main()
