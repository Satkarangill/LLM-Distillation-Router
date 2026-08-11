"""FastAPI contract tests. These run offline with no key and no GPU."""

import pytest
from fastapi.testclient import TestClient

from llm_distillation_router.labels import get_abstain_key, get_class_keys
from llm_distillation_router.serve.app import app


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "engine" in body


def test_labels_matches_taxonomy(client):
    body = client.get("/labels").json()
    assert [c["key"] for c in body["classes"]] == get_class_keys()
    assert body["abstain_key"] == get_abstain_key()


def test_predict_returns_valid_category(client):
    resp = client.post("/predict", json={"text": "I cannot log into my email account"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_category"] in get_class_keys() + [get_abstain_key()]
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["latency_ms"] >= 0


def test_predict_routes_obvious_tickets_correctly(client):
    """Sanity check that the model is actually learning, not just returning valid shapes."""
    cases = [
        ("My laptop will not connect to the VPN and I need remote access", "it_support"),
        ("Please approve my expense report for the client dinner", "finance"),
        ("How many vacation days do I have left this year?", "hr"),
    ]
    for text, expected in cases:
        body = client.post("/predict", json={"text": text}).json()
        assert body["predicted_category"] == expected, f"{text!r} -> {body}"


def test_predict_rejects_empty_text(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_predict_batch(client):
    resp = client.post(
        "/predict/batch",
        json={"tickets": [{"text": "printer is jammed"}, {"text": "payroll is wrong"}]},
    )
    assert resp.status_code == 200
    assert len(resp.json()) == 2


def test_metrics_served(client):
    """/metrics either serves a report or explains how to generate one."""
    resp = client.get("/metrics")
    assert resp.status_code in (200, 404)
    if resp.status_code == 200:
        assert "pipelines" in resp.json()
