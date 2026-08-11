"""Evaluation-harness tests.

The harness is the project's main claim, so its failure modes matter: it must
not silently report metrics that overstate results.
"""

from llm_distillation_router.eval.harness import _build_roi
from llm_distillation_router.eval.metrics import score_pipeline


def test_score_pipeline_perfect_predictions():
    gold = ["hr", "finance", "it_support"]
    scores = score_pipeline(gold, list(gold), [1.0, 2.0, 3.0])
    assert scores["accuracy"] == 1.0
    assert scores["macro_f1"] == 1.0
    assert scores["abstain_rate"] == 0.0


def test_score_pipeline_counts_abstentions():
    gold = ["hr", "finance"]
    scores = score_pipeline(gold, ["needs_human", "finance"], [1.0, 1.0])
    assert scores["accuracy"] == 0.5
    assert scores["abstain_rate"] == 0.5


def test_latency_percentiles_ordered():
    scores = score_pipeline(["hr"] * 5, ["hr"] * 5, [1.0, 2.0, 3.0, 4.0, 100.0])
    latency = scores["latency_ms"]
    assert latency["p50"] <= latency["p95"]


def _fake_pipelines(teacher_acc: float, student_acc: float) -> dict:
    def row(acc):
        return {
            "accuracy": acc,
            "latency_ms": {"p50": 1.0, "p95": 2.0, "mean": 1.0},
            "cost_per_1k_tickets_usd": 0.0,
        }

    return {
        "teacher": row(teacher_acc),
        "student_zero_shot": row(0.1),
        "student_few_shot": row(0.2),
        "student_finetuned": row(student_acc),
    }


def test_roi_omits_comparison_for_offline_stand_in():
    """The offline teacher is a heuristic, not a model.

    Publishing "accuracy retained" against it would overstate the result, so
    those fields must be withheld and the caveat surfaced instead.
    """
    roi = _build_roi(_fake_pipelines(0.3, 0.7), teacher_provider="offline")
    assert roi["accuracy_retained_pct"] is None
    assert roi["latency_speedup_x"] is None
    assert "caveat" in roi
    assert roi["teacher_is_real_model"] is False


def test_roi_reports_comparison_for_real_teacher():
    roi = _build_roi(_fake_pipelines(0.8, 0.75), teacher_provider="groq")
    assert roi["teacher_is_real_model"] is True
    assert roi["accuracy_retained_pct"] is not None
    assert "caveat" not in roi


def test_roi_always_reports_distillation_lift():
    """The zero-shot -> fine-tuned lift is the honest headline and is always present."""
    roi = _build_roi(_fake_pipelines(0.3, 0.7), teacher_provider="offline")
    assert roi["lift_over_zero_shot_pts"] == 60.0
    assert roi["lift_over_few_shot_pts"] == 50.0
