"""Shared fixtures.

The offline demo depends on prepared splits and a fitted student. Rather than
require a manual setup step before `pytest`, build them once per session if
they are missing — this is what keeps CI a single command.
"""

import pytest

from llm_distillation_router.paths import STUDENT_MODEL_PATH, TEST_JSONL, TRAIN_JSONL


@pytest.fixture(scope="session", autouse=True)
def prepared_pipeline():
    if TRAIN_JSONL.exists() and TEST_JSONL.exists() and STUDENT_MODEL_PATH.exists():
        return

    from llm_distillation_router.data.download import load_sample
    from llm_distillation_router.data.format import write_splits
    from llm_distillation_router.serve.engine import OfflineStudentEngine
    from llm_distillation_router.teacher.generate import enrich

    write_splits(enrich(load_sample()), test_size=56)
    OfflineStudentEngine(auto_train=False).train()
