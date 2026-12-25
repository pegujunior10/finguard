"""Scoring API.

Run:   uvicorn finguard.api.main:app --reload --port 8000
Docs:  http://127.0.0.1:8000/docs  (use 127.0.0.1: on Windows "localhost" adds ~2 s per request)
"""
from __future__ import annotations

import uuid
from collections import OrderedDict

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from finguard.config import load_config
from finguard.models.common import load_bundle
from finguard.models.explain import top_reasons

app = FastAPI(title="FinGuard scoring API", version="0.1.0")
_bundles: dict[str, dict] = {}
_recent: OrderedDict[str, dict] = OrderedDict()  # last 1,000 scores, for /explain and the dashboard


class ScoreRequest(BaseModel):
    features: dict[str, float | None] = Field(
        ..., description="Feature name -> value. Missing features are treated as unknown.")


class ScoreResponse(BaseModel):
    score_id: str
    probability: float
    decision: str
    threshold: float
    reasons: list[dict]


def _bundle(kind: str) -> dict:
    if kind not in _bundles:
        path = load_config()["paths"]["models"] / f"{kind}_lgbm.joblib"
        if not path.exists():
            raise HTTPException(503, f"Model '{kind}' not trained yet. Run finguard.models.train_{kind}.")
        _bundles[kind] = load_bundle(path)
    return _bundles[kind]


def _score(kind: str, req: ScoreRequest, labels: tuple[str, str]) -> ScoreResponse:
    b = _bundle(kind)
    row = pd.DataFrame([{f: req.features.get(f) for f in b["features"]}], dtype=float)
    p = float(b["model"].predict_proba(row)[:, 1][0])
    thr = b["meta"]["threshold"]
    res = ScoreResponse(score_id=uuid.uuid4().hex[:12], probability=round(p, 6),
                        decision=labels[0] if p >= thr else labels[1], threshold=thr,
                        reasons=top_reasons(b["model"], row))
    _recent[res.score_id] = {"kind": kind, **res.model_dump()}
    while len(_recent) > 1000:
        _recent.popitem(last=False)
    return res


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/score_transaction", response_model=ScoreResponse)
def score_transaction(req: ScoreRequest) -> ScoreResponse:
    return _score("fraud", req, ("flag_for_review", "approve"))


@app.post("/score_applicant", response_model=ScoreResponse)
def score_applicant(req: ScoreRequest) -> ScoreResponse:
    return _score("credit", req, ("high_risk", "low_risk"))


@app.get("/explain/{score_id}")
def explain(score_id: str) -> dict:
    if score_id not in _recent:
        raise HTTPException(404, "Unknown or expired score_id")
    return _recent[score_id]


@app.get("/recent")
def recent(limit: int = 100) -> list[dict]:
    return list(_recent.values())[-limit:]
