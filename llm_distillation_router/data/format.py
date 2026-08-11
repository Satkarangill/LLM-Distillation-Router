"""Split raw tickets into train/test and write conversational JSONL."""

from __future__ import annotations

import json
import random

from llm_distillation_router.labels import get_classes
from llm_distillation_router.paths import PROCESSED_DIR, TEST_JSONL, TRAIN_JSONL

SEED = 42


def build_system_prompt() -> str:
    """The instruction the student model is trained and evaluated against."""
    lines = [
        "You are a ticket routing assistant. Given a ticket, decide which team "
        "should handle it. Respond with strict JSON: "
        '{"category": "<class key>", "reasoning": "<one sentence>"}.',
        "",
        "Allowed classes:",
    ]
    lines += [f"- {c.key}: {c.description}" for c in get_classes()]
    return "\n".join(lines)


def stratified_split(rows: list[dict], test_size: int) -> tuple[list[dict], list[dict]]:
    """Split holding out roughly equal counts per class, so rare teams still appear in test."""
    rng = random.Random(SEED)
    by_category: dict[str, list[dict]] = {}
    for row in rows:
        by_category.setdefault(row["category"], []).append(row)

    per_class = max(1, test_size // max(1, len(by_category)))
    train, test = [], []
    for category_rows in by_category.values():
        shuffled = category_rows[:]
        rng.shuffle(shuffled)
        test.extend(shuffled[:per_class])
        train.extend(shuffled[per_class:])

    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def to_conversational(row: dict, system_prompt: str) -> dict:
    """Convert a labeled ticket into the chat format HF trainers expect."""
    assistant = json.dumps(
        {"category": row["category"], "reasoning": row.get("reasoning", "")},
        ensure_ascii=False,
    )
    return {
        "id": row["id"],
        "category": row["category"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": assistant},
        ],
        "text": row["text"],
    }


def _write_jsonl(path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_splits(rows: list[dict], test_size: int = 28) -> tuple[int, int]:
    """Write train/test conversational JSONL. Returns (n_train, n_test)."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    system_prompt = build_system_prompt()
    train, test = stratified_split(rows, test_size)
    _write_jsonl(TRAIN_JSONL, [to_conversational(r, system_prompt) for r in train])
    _write_jsonl(TEST_JSONL, [to_conversational(r, system_prompt) for r in test])
    return len(train), len(test)


def read_split(path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
