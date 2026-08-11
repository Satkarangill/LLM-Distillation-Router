"""Taxonomy and abstain-logic tests."""

from llm_distillation_router.labels import (
    apply_abstain,
    get_abstain_key,
    get_class_keys,
    get_confidence_threshold,
    map_raw_category,
)


def test_taxonomy_has_expected_shape():
    keys = get_class_keys()
    assert len(keys) == 7
    assert len(set(keys)) == len(keys), "class keys must be unique"
    assert get_abstain_key() not in keys, "abstain must not be a routable class"


def test_threshold_is_above_chance():
    """A threshold at or below chance would never abstain, defeating the point."""
    chance = 1 / len(get_class_keys())
    assert chance < get_confidence_threshold() < 1.0


def test_apply_abstain_escalates_low_confidence():
    category, needs_human = apply_abstain("finance", get_confidence_threshold() - 0.01)
    assert needs_human is True
    assert category == get_abstain_key()


def test_apply_abstain_routes_confident_prediction():
    category, needs_human = apply_abstain("finance", 0.99)
    assert needs_human is False
    assert category == "finance"


def test_apply_abstain_boundary_is_inclusive():
    """Exactly at the threshold should route, not escalate."""
    _, needs_human = apply_abstain("finance", get_confidence_threshold())
    assert needs_human is False


def test_map_raw_category_known_and_unknown():
    assert map_raw_category("PAYROLL") == "hr"
    assert map_raw_category("payroll") == "hr", "mapping should be case-insensitive"
    # Unknown labels must degrade to general rather than raise, since real
    # source datasets drift.
    assert map_raw_category("SOME_UNSEEN_LABEL") == "general"
