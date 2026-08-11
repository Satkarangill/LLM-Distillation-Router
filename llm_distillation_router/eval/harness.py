"""Run every routing pipeline over the held-out test set and write a report.

Four pipelines are scored side by side:

1. `teacher`             — the large model (or its offline stand-in) as baseline
2. `student_zero_shot`   — untuned student, label list only
3. `student_few_shot`    — untuned student, a few examples per class
4. `student_finetuned`   — the distilled student

The point of the comparison is the ROI table: the fine-tuned student should
approach teacher accuracy at a fraction of the latency and cost.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from llm_distillation_router.data.format import read_split
from llm_distillation_router.eval.metrics import score_pipeline
from llm_distillation_router.paths import EVAL_RESULTS_PATH, TEST_JSONL
from llm_distillation_router.serve.engine import (
    FewShotEngine,
    KeywordBaselineEngine,
    OfflineStudentEngine,
    TeacherEngine,
)

# Rough public list prices for a large hosted teacher model, in USD per million
# tokens. Editable on purpose — vendor pricing moves, and the ROI argument
# should stay auditable rather than hard-coded folklore.
TEACHER_PRICE_PER_M_INPUT = 2.50
TEACHER_PRICE_PER_M_OUTPUT = 10.00
AVG_INPUT_TOKENS = 120
AVG_OUTPUT_TOKENS = 40


def teacher_cost_per_1k_tickets() -> float:
    input_cost = (AVG_INPUT_TOKENS * 1000 / 1_000_000) * TEACHER_PRICE_PER_M_INPUT
    output_cost = (AVG_OUTPUT_TOKENS * 1000 / 1_000_000) * TEACHER_PRICE_PER_M_OUTPUT
    return round(input_cost + output_cost, 4)


def build_engines() -> dict:
    return {
        "teacher": TeacherEngine(),
        "student_zero_shot": KeywordBaselineEngine(),
        "student_few_shot": FewShotEngine(),
        "student_finetuned": OfflineStudentEngine(),
    }


def run() -> dict:
    """Evaluate all pipelines and write evaluation_results.json."""
    if not TEST_JSONL.exists():
        raise FileNotFoundError(
            "No test split found. Run `python -m llm_distillation_router.cli prepare-data` first."
        )

    test_rows = read_split(TEST_JSONL)
    gold = [row["category"] for row in test_rows]
    engines = build_engines()
    teacher_provider = engines["teacher"]._teacher.name

    pipelines: dict[str, dict] = {}
    per_ticket: list[dict] = []
    predictions_by_pipeline: dict[str, list[str]] = {}

    for name, engine in engines.items():
        predicted, latencies = [], []
        for row in test_rows:
            pred = engine.predict(row["text"], ticket_id=row["id"])
            predicted.append(pred.predicted_category)
            latencies.append(pred.latency_ms)

        predictions_by_pipeline[name] = predicted
        pipelines[name] = score_pipeline(gold, predicted, latencies)
        pipelines[name]["cost_per_1k_tickets_usd"] = (
            teacher_cost_per_1k_tickets() if name == "teacher" else 0.0
        )

    for i, row in enumerate(test_rows):
        per_ticket.append(
            {
                "ticket_id": row["id"],
                "text": row["text"],
                "gold_category": gold[i],
                "predictions": {
                    name: preds[i] for name, preds in predictions_by_pipeline.items()
                },
            }
        )

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_test": len(test_rows),
        "pipelines": pipelines,
        "roi": _build_roi(pipelines, teacher_provider),
        "per_ticket": per_ticket,
    }

    with EVAL_RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return results


def _build_roi(pipelines: dict, teacher_provider: str) -> dict:
    """Summarize what distillation bought.

    Honesty matters more than a flattering number here. When the teacher is the
    offline stand-in it is a keyword heuristic running locally, *not* a large
    model: it is neither slow nor expensive, and the student routinely beats it.
    Reporting "N% of teacher accuracy retained" against that baseline would be
    meaningless, so we only emit the comparison when a real hosted teacher was
    actually called, and otherwise say plainly what was measured.
    """
    teacher = pipelines["teacher"]
    student = pipelines["student_finetuned"]
    zero_shot = pipelines["student_zero_shot"]
    few_shot = pipelines["student_few_shot"]
    teacher_is_real = teacher_provider in {"groq", "gemini", "ollama"}

    roi = {
        "teacher_provider": teacher_provider,
        "teacher_is_real_model": teacher_is_real,
        "student_accuracy": round(student["accuracy"], 4),
        "teacher_accuracy": round(teacher["accuracy"], 4),
        # The distillation ladder is the honest headline: the same student
        # architecture gets better as it goes from no supervision to fine-tuned.
        "lift_over_zero_shot_pts": round(
            100 * (student["accuracy"] - zero_shot["accuracy"]), 1
        ),
        "lift_over_few_shot_pts": round(
            100 * (student["accuracy"] - few_shot["accuracy"]), 1
        ),
        "student_p50_latency_ms": round(student["latency_ms"]["p50"], 3),
        "cost_per_1k_student_usd": 0.0,
        "cost_per_1k_hosted_teacher_usd": teacher_cost_per_1k_tickets(),
        "cost_note": (
            f"A hosted teacher at list price costs about "
            f"${teacher_cost_per_1k_tickets()} per 1k tickets. The student runs "
            f"locally on CPU, so its marginal per-ticket cost is $0."
        ),
    }

    if teacher_is_real:
        roi["accuracy_retained_pct"] = round(
            100 * student["accuracy"] / (teacher["accuracy"] or 1e-9), 1
        )
        roi["latency_speedup_x"] = round(
            (teacher["latency_ms"]["p50"] or 1e-9)
            / (student["latency_ms"]["p50"] or 1e-9),
            1,
        )
    else:
        roi["accuracy_retained_pct"] = None
        roi["latency_speedup_x"] = None
        roi["caveat"] = (
            "TEACHER_PROVIDER=offline, so the 'teacher' row is a local keyword "
            "heuristic standing in for a large model, not a real LLM. It is not "
            "slow or expensive, and the student beats it, so accuracy-retained and "
            "speedup figures are omitted rather than fabricated. Set a free-tier "
            "GROQ_API_KEY or GEMINI_API_KEY and re-run to get a real teacher baseline."
        )

    return roi
