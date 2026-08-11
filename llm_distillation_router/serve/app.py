"""FastAPI serving layer.

Endpoints:
  POST /predict  — route a single ticket
  POST /predict/batch — route several at once
  GET  /metrics  — serve evaluation_results.json to the dashboard
  GET  /labels   — the routing taxonomy, so the UI stays in sync with config
  GET  /health   — liveness + which engine is loaded
"""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from llm_distillation_router.labels import get_abstain_key, get_classes, get_confidence_threshold
from llm_distillation_router.paths import EVAL_RESULTS_PATH
from llm_distillation_router.serve.engine import Engine, get_default_engine

app = FastAPI(
    title="llm-distillation-router",
    description="Route tickets to the right team with a distilled student model.",
    version="0.1.0",
)

# The dashboard runs on a different port in dev; allow it through.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: Engine | None = None


def get_engine() -> Engine:
    """Lazily build the engine so import stays cheap and testable."""
    global _engine
    if _engine is None:
        _engine = get_default_engine()
    return _engine


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, description="The ticket body to route.")
    ticket_id: str = "adhoc"


class BatchPredictRequest(BaseModel):
    tickets: list[PredictRequest]


class PredictResponse(BaseModel):
    predicted_category: str
    confidence: float
    latency_ms: float
    needs_human: bool


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    prediction = get_engine().predict(req.text, ticket_id=req.ticket_id)
    return PredictResponse(
        predicted_category=prediction.predicted_category,
        confidence=round(prediction.confidence, 4),
        latency_ms=round(prediction.latency_ms, 2),
        needs_human=prediction.needs_human,
    )


@app.post("/predict/batch", response_model=list[PredictResponse])
def predict_batch(req: BatchPredictRequest) -> list[PredictResponse]:
    engine = get_engine()
    results = []
    for ticket in req.tickets:
        prediction = engine.predict(ticket.text, ticket_id=ticket.ticket_id)
        results.append(
            PredictResponse(
                predicted_category=prediction.predicted_category,
                confidence=round(prediction.confidence, 4),
                latency_ms=round(prediction.latency_ms, 2),
                needs_human=prediction.needs_human,
            )
        )
    return results


@app.get("/labels")
def labels() -> dict:
    return {
        "classes": [
            {"key": c.key, "label": c.label, "description": c.description} for c in get_classes()
        ],
        "abstain_key": get_abstain_key(),
        "confidence_threshold": get_confidence_threshold(),
    }


@app.get("/metrics")
def metrics() -> dict:
    if not EVAL_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                "No evaluation results yet. Run "
                "`python -m llm_distillation_router.cli evaluate`."
            ),
        )
    with EVAL_RESULTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "engine": type(get_engine()).__name__,
        "has_eval_results": EVAL_RESULTS_PATH.exists(),
    }
