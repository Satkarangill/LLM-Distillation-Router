"""Routing taxonomy: class list, raw-category mapping, and the abstain rule."""

from __future__ import annotations

from dataclasses import dataclass

from llm_distillation_router.config import load_labels_config


@dataclass(frozen=True)
class RoutingClass:
    key: str
    label: str
    description: str


def get_classes() -> list[RoutingClass]:
    cfg = load_labels_config()
    return [RoutingClass(**c) for c in cfg["classes"]]


def get_class_keys() -> list[str]:
    return [c.key for c in get_classes()]


def get_abstain_key() -> str:
    return load_labels_config()["abstain"]["key"]


def get_confidence_threshold() -> float:
    return float(load_labels_config()["abstain"]["confidence_threshold"])


def map_raw_category(raw_category: str) -> str:
    """Map a raw source-dataset category/intent to a routing class key.

    Unknown raw categories fall back to "general" rather than raising, since
    real-world label vocabularies drift and a router must degrade gracefully.
    """
    cfg = load_labels_config()
    mapping = cfg["raw_category_map"]
    return mapping.get(raw_category.upper(), "general")


def apply_abstain(predicted_category: str, confidence: float) -> tuple[str, bool]:
    """Return (final_category, needs_human) applying the confidence threshold."""
    threshold = get_confidence_threshold()
    if confidence < threshold:
        return get_abstain_key(), True
    return predicted_category, False
