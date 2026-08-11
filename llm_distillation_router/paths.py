"""Central path constants, resolved relative to the repo root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
SAMPLE_DATA = DATA_DIR / "sample" / "tickets.jsonl"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_JSONL = PROCESSED_DIR / "train.jsonl"
TEST_JSONL = PROCESSED_DIR / "test.jsonl"
ARTIFACTS_DIR = ROOT / "artifacts"
STUDENT_MODEL_PATH = ARTIFACTS_DIR / "student_offline.joblib"
EVAL_RESULTS_PATH = ROOT / "evaluation_results.json"
