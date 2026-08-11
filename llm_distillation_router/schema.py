"""Pydantic data contracts shared across the pipeline."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Ticket(BaseModel):
    """A single support ticket to be routed."""

    id: str
    text: str


class Label(BaseModel):
    """A gold or teacher-assigned label for a ticket."""

    ticket_id: str
    category: str
    reasoning: str = ""
    source: str = "gold"  # gold | offline | groq | gemini | ollama


class Prediction(BaseModel):
    """A single pipeline's prediction for one ticket."""

    ticket_id: str
    pipeline: str  # teacher | student_zero_shot | student_few_shot | student_finetuned
    predicted_category: str
    confidence: float = Field(ge=0.0, le=1.0)
    latency_ms: float
    needs_human: bool = False


class EvalRow(BaseModel):
    """One row of the evaluation harness output: gold + every pipeline's prediction."""

    ticket_id: str
    text: str
    gold_category: str
    predictions: dict[str, Prediction]
