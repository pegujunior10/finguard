"""Risk analyst dashboard.

Run:  streamlit run dashboard/app.py
"""
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

from finguard.config import load_config

CURRENCY = load_config()["fraud"].get("currency", "")
st.set_page_config(page_title="FinGuard", layout="wide")
API = st.sidebar.text_input("API URL", "http://127.0.0.1:8000")
st.title("FinGuard risk dashboard")
tab_fraud, tab_credit, tab_live, tab_drift = st.tabs(["Fraud models", "Credit & fairness", "Live alerts", "Drift"])


def load(name):
    p = REPORTS / name
    return json.loads(p.read_text()) if p.exists() else None


with tab_fraud:
    rep = load("fraud_results.json")
    if not rep:
        st.info("Run `python -m finguard.models.train_fraud` first.")
    else:
        df = pd.DataFrame(rep["results"])
        best = df.iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("PR-AUC", f"{best['pr_auc']:.3f}")
        c2.metric("Cost saved", f"{best['cost_saved']:,.0f} {CURRENCY}")
        c3.metric("Decision threshold", f"{best['best_threshold']:.2f}")
        st.dataframe(df.round(4), width="stretch")

with tab_credit:
    rep = load("credit_results.json")
    if not rep:
        st.info("Run `python -m finguard.models.train_credit` first.")
    else:
        st.dataframe(pd.DataFrame(rep["results"]).round(4), width="stretch")
        for col, f in rep["fairness"].items():
            st.subheader(f"Fairness by {col}")
            st.write(f"Demographic parity difference: **{f['demographic_parity_difference']:.3f}**, "
                     f"equal opportunity difference: **{f['equal_opportunity_difference']:.3f}**")
            st.dataframe(pd.DataFrame(f["by_group"]).round(4))

with tab_live:
    st.caption("Start the API and `python -m finguard.simulator.replay`, then refresh.")
    if st.button("Refresh"):
        pass
    try:
        rows = requests.get(f"{API}/recent", params={"limit": 200}, timeout=5).json()
        alerts = [r for r in rows if r["decision"] in ("flag_for_review", "high_risk")]
        st.metric("Alerts in last 200 scores", len(alerts))
        if alerts:
            st.dataframe(pd.DataFrame([{"id": a["score_id"], "p": a["probability"],
                                        "top_reason": a["reasons"][0]["feature"]} for a in alerts]))
    except requests.RequestException:
        st.warning("API not reachable.")

with tab_drift:
    p = ROOT / "data" / "processed" / "fraud_test_scored.parquet"
    if p.exists():
        from finguard.evaluation.drift import psi
        df = pd.read_parquet(p)
        half = len(df) // 2
        st.metric("Score PSI (first vs second half of test period)",
                  f"{psi(df['score'][:half], df['score'][half:]):.3f}")
        st.plotly_chart(px.histogram(df, x="score", color="label", nbins=50, log_y=True))
    else:
        st.info("Train the fraud model first.")
