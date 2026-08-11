"""YAML config loading for labels, teacher, and train configs."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import yaml

from llm_distillation_router.paths import CONFIG_DIR


def _load_yaml(name: str) -> dict[str, Any]:
    path = CONFIG_DIR / name
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def load_labels_config() -> dict[str, Any]:
    return _load_yaml("labels.yaml")


@lru_cache(maxsize=1)
def load_teacher_config() -> dict[str, Any]:
    return _load_yaml("teacher.yaml")


@lru_cache(maxsize=1)
def load_train_config() -> dict[str, Any]:
    return _load_yaml("train.yaml")
