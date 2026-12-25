"""Train the fraud models: a logistic regression baseline and LightGBM.

Usage:  python -m finguard.models.train_fraud
Then:   mlflow ui      (to compare runs at http://localhost:5000)
"""
from __future__ import annotations

import lightgbm as lgb
import mlflow
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from finguard.config import load_config
from finguard.evaluation import metrics as M
from finguard.features.fraud_features import build_features
from finguard.models.common import lgbm_params, save_bundle, time_split, write_report

DROP = {"label", "timestamp", "TransactionID", "user_id"}


def evaluate(name, y, score, amounts, cfg) -> dict:
    thr, cost = M.best_cost_threshold(y, score, amounts, cfg["fraud"]["review_cost"])
    res = {
        "model": name,
        "pr_auc": M.pr_auc(y, score),
        "roc_auc": M.roc_auc(y, score),
        f"recall_at_fpr_{cfg['fraud']['max_fpr']}": M.recall_at_fpr(y, score, cfg["fraud"]["max_fpr"]),
        "best_threshold": thr,
        "total_cost": cost,
        "cost_if_no_model": float(amounts[y == 1].sum()),
    }
    res["cost_saved"] = res["cost_if_no_model"] - cost
    return res


def main() -> None:
    cfg = load_config()
    df = pd.read_parquet(cfg["paths"]["processed"] / "fraud.parquet")
    df = build_features(df)
    train, test = time_split(df, cfg["fraud"]["test_fraction"])
    features = [c for c in df.columns if c not in DROP]
    Xtr, ytr, Xte, yte = train[features], train["label"], test[features], test["label"]
    amounts = test["amount"].to_numpy()

    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    results = []

    with mlflow.start_run(run_name="fraud_logreg_baseline"):
        base = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000, class_weight="balanced"))
        base.fit(Xtr, ytr)
        r = evaluate("logreg_baseline", yte.to_numpy(), base.predict_proba(Xte)[:, 1], amounts, cfg)
        mlflow.log_metrics({k: v for k, v in r.items() if isinstance(v, float)})
        results.append(r)

    with mlflow.start_run(run_name="fraud_lightgbm"):
        params, rounds, val_frac = lgbm_params(cfg)
        # Early stopping uses the end of the training period, never the test set.
        fit, val = time_split(train, val_frac)
        model = lgb.LGBMClassifier(**params)
        model.fit(fit[features], fit["label"], eval_set=[(val[features], val["label"])],
                  eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(rounds, verbose=False)])
        score = model.predict_proba(Xte)[:, 1]
        r = evaluate("lightgbm", yte.to_numpy(), score, amounts, cfg)
        r["trees"] = int(model.best_iteration_)
        mlflow.log_params({**params, "best_iteration": r["trees"]})
        mlflow.log_metrics({k: v for k, v in r.items() if isinstance(v, float)})
        results.append(r)

    save_bundle(cfg["paths"]["models"] / "fraud_lgbm.joblib", model, features,
                {"threshold": r["best_threshold"], "dataset": cfg["fraud"]["dataset"]})
    test.assign(score=score).to_parquet(cfg["paths"]["processed"] / "fraud_test_scored.parquet")
    write_report(cfg["paths"]["reports"] / "fraud_results.json", {"results": results})
    print(pd.DataFrame(results).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
