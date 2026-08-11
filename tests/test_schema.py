"""Data-contract tests."""

import pytest
from pydantic import ValidationError

from llm_distillation_router.schema import Prediction, Ticket


def test_ticket_roundtrip():
    ticket = Ticket(id="t1", text="printer is broken")
    assert ticket.model_dump() == {"id": "t1", "text": "printer is broken"}


def test_prediction_rejects_out_of_range_confidence():
    for bad in (-0.1, 1.5):
        with pytest.raises(ValidationError):
            Prediction(
                ticket_id="t1",
                pipeline="student_finetuned",
                predicted_category="hr",
                confidence=bad,
                latency_ms=1.0,
            )


def test_prediction_defaults_to_no_escalation():
    pred = Prediction(
        ticket_id="t1",
        pipeline="student_finetuned",
        predicted_category="hr",
        confidence=0.9,
        latency_ms=1.0,
    )
    assert pred.needs_human is False
