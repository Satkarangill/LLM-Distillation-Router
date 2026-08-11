"""Enrich labeled tickets with teacher-generated chain-of-thought rationales.

This step is optional: gold labels already come from the dataset. It exists to
demonstrate the distillation pattern (teacher reasoning -> student training
signal) and runs for $0 with the offline provider.
"""

from __future__ import annotations

from llm_distillation_router.teacher.client import get_teacher


def enrich(rows: list[dict], limit: int | None = None) -> list[dict]:
    """Attach a `reasoning` field to each row using the configured teacher."""
    teacher = get_teacher()
    target = rows if limit is None else rows[:limit]

    for row in target:
        category, reasoning = teacher.classify(row["text"], row.get("category"))
        row["category"] = row.get("category") or category
        row["reasoning"] = reasoning
        row["teacher_source"] = teacher.name

    return rows
