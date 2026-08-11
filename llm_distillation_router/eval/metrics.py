"""Scoring: accuracy, macro/micro F1, per-class F1, confusion matrix, latency."""

from __future__ import annotations

import statistics

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from llm_distillation_router.labels import get_abstain_key, get_class_keys


def score_pipeline(
    gold: list[str], predicted: list[str], latencies_ms: list[float]
) -> dict:
    """Score one pipeline's predictions against gold labels.

    Abstentions are kept as their own column in the confusion matrix rather
    than being dropped, so the cost of over-abstaining stays visible.
    """
    class_keys = get_class_keys() + [get_abstain_key()]

    matrix = confusion_matrix(gold, predicted, labels=class_keys).tolist()
    per_class_f1 = f1_score(
        gold, predicted, labels=class_keys, average=None, zero_division=0
    )

    sorted_latencies = sorted(latencies_ms)
    return {
        "accuracy": float(accuracy_score(gold, predicted)),
        "macro_f1": float(f1_score(gold, predicted, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(gold, predicted, average="micro", zero_division=0)),
        "per_class_f1": {k: float(v) for k, v in zip(class_keys, per_class_f1)},
        "latency_ms": {
            "mean": float(statistics.fmean(latencies_ms)) if latencies_ms else 0.0,
            "p50": _percentile(sorted_latencies, 50),
            "p95": _percentile(sorted_latencies, 95),
        },
        "abstain_rate": (
            predicted.count(get_abstain_key()) / len(predicted) if predicted else 0.0
        ),
        "confusion_matrix": {"labels": class_keys, "matrix": matrix},
    }


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(round((pct / 100) * (len(sorted_values) - 1))))
    return float(sorted_values[idx])
