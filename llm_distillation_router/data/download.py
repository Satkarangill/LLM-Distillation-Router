"""Load raw tickets, either from the bundled sample or an optional HF dataset.

The bundled sample is the default so the whole pipeline runs offline with no
network access and no cost. Passing a Hugging Face dataset id swaps in a larger
corpus, and requires the optional `datasets` dependency.
"""

from __future__ import annotations

import json

from llm_distillation_router.labels import map_raw_category
from llm_distillation_router.paths import SAMPLE_DATA


def load_sample() -> list[dict]:
    """Read the bundled sample tickets. Already uses routing-taxonomy keys."""
    rows = []
    with SAMPLE_DATA.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_huggingface(dataset_id: str, text_field: str, category_field: str) -> list[dict]:
    """Load a ticketing dataset from Hugging Face and map it into the taxonomy.

    Requires `pip install datasets` (commented out in requirements.txt).
    """
    from datasets import load_dataset

    ds = load_dataset(dataset_id, split="train")
    return [
        {
            "id": f"hf{i:06d}",
            "text": row[text_field],
            "category": map_raw_category(str(row[category_field])),
        }
        for i, row in enumerate(ds)
    ]
