"""Inference engines.

Two implementations sit behind one interface:

* `OfflineStudentEngine` — a TF-IDF + logistic-regression classifier trained on
  the prepared train split. It is the keyless, GPU-free stand-in for the
  distilled student: it produces real calibrated probabilities, runs in
  milliseconds on CPU, and lets the entire project be demoed and evaluated for
  $0. This is what CI, the tests, and the default API use.
* `GGUFStudentEngine` — the actual fine-tuned Llama/Qwen student, quantized to
  GGUF Q4_K_M and served through llama-cpp-python. Optional: only used when a
  `.gguf` artifact exists and `llama-cpp-python` is installed.
"""

from __future__ import annotations

import json
import re
import time

from llm_distillation_router.data.format import read_split
from llm_distillation_router.labels import apply_abstain, get_class_keys, get_classes
from llm_distillation_router.paths import ARTIFACTS_DIR, STUDENT_MODEL_PATH, TRAIN_JSONL
from llm_distillation_router.schema import Prediction


class Engine:
    """Common interface: text in, Prediction out."""

    pipeline_name = "student"

    def predict(self, text: str, ticket_id: str = "adhoc") -> Prediction:
        start = time.perf_counter()
        category, confidence = self._infer(text)
        latency_ms = (time.perf_counter() - start) * 1000
        final_category, needs_human = apply_abstain(category, confidence)
        return Prediction(
            ticket_id=ticket_id,
            pipeline=self.pipeline_name,
            predicted_category=final_category,
            confidence=confidence,
            latency_ms=latency_ms,
            needs_human=needs_human,
        )

    def _infer(self, text: str) -> tuple[str, float]:
        raise NotImplementedError


class OfflineStudentEngine(Engine):
    """TF-IDF + logistic regression, trained on the prepared train split."""

    pipeline_name = "student_finetuned"

    def __init__(self, auto_train: bool = True) -> None:
        self._model = None
        if STUDENT_MODEL_PATH.exists():
            self._load()
        elif auto_train and TRAIN_JSONL.exists():
            self.train()

    def train(self) -> None:
        """Fit the classifier and persist it. Cheap enough to run on import."""
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, make_pipeline

        rows = read_split(TRAIN_JSONL)
        texts = [r["text"] for r in rows]
        labels = [r["category"] for r in rows]

        # Word n-grams catch topical vocabulary ("invoice", "vpn"); character
        # n-grams catch morphology and typos, which matter a lot on short,
        # noisy ticket text where a single word can decide the route.
        features = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1
                    ),
                ),
            ]
        )
        model = make_pipeline(
            features,
            LogisticRegression(max_iter=2000, C=10.0, class_weight="balanced"),
        )
        model.fit(texts, labels)

        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, STUDENT_MODEL_PATH)
        self._model = model

    def _load(self) -> None:
        import joblib

        self._model = joblib.load(STUDENT_MODEL_PATH)

    def _infer(self, text: str) -> tuple[str, float]:
        if self._model is None:
            raise RuntimeError(
                "No student model available. Run `python -m llm_distillation_router.cli "
                "prepare-data` first."
            )
        probs = self._model.predict_proba([text])[0]
        classes = self._model.classes_
        best_idx = int(probs.argmax())
        return str(classes[best_idx]), float(probs[best_idx])


class KeywordBaselineEngine(Engine):
    """Zero-shot baseline: score a ticket against each class description.

    Stands in for prompting an untuned model with just the label list. It is
    deliberately weak — its job is to show how much the distillation step buys.
    """

    pipeline_name = "student_zero_shot"

    def __init__(self) -> None:
        self._keywords = {c.key: set(_tokens(c.description)) for c in get_classes()}

    def _infer(self, text: str) -> tuple[str, float]:
        tokens = set(_tokens(text))
        scores = {key: len(tokens & words) for key, words in self._keywords.items()}
        total = sum(scores.values())
        best = max(scores, key=lambda k: scores[k])
        if total == 0:
            return "general", 0.15
        return best, min(0.95, scores[best] / total)


class FewShotEngine(Engine):
    """Few-shot baseline: nearest-neighbour over a handful of training examples.

    Mirrors putting 3 examples per class in the prompt of an untuned model:
    better than zero-shot, still well short of a fine-tuned student.
    """

    pipeline_name = "student_few_shot"

    def __init__(self, shots_per_class: int = 3) -> None:
        self._examples: list[tuple[set[str], str]] = []
        if not TRAIN_JSONL.exists():
            return
        counts: dict[str, int] = {}
        for row in read_split(TRAIN_JSONL):
            category = row["category"]
            if counts.get(category, 0) >= shots_per_class:
                continue
            counts[category] = counts.get(category, 0) + 1
            self._examples.append((set(_tokens(row["text"])), category))

    def _infer(self, text: str) -> tuple[str, float]:
        tokens = set(_tokens(text))
        if not self._examples:
            return "general", 0.2

        best_category, best_score = "general", 0.0
        for example_tokens, category in self._examples:
            union = tokens | example_tokens
            score = len(tokens & example_tokens) / len(union) if union else 0.0
            if score > best_score:
                best_category, best_score = category, score

        if best_score == 0.0:
            return "general", 0.2
        return best_category, min(0.9, 0.3 + best_score)


class TeacherEngine(Engine):
    """Wraps the configured teacher so it can be scored like any other pipeline."""

    pipeline_name = "teacher"

    def __init__(self) -> None:
        from llm_distillation_router.teacher.client import get_teacher

        self._teacher = get_teacher()

    def _infer(self, text: str) -> tuple[str, float]:
        category, _ = self._teacher.classify(text)
        return category, 0.95


class GGUFStudentEngine(Engine):
    """The real distilled student: quantized GGUF served on CPU via llama.cpp."""

    pipeline_name = "student_finetuned"

    def __init__(self, model_path: str, n_ctx: int = 1024) -> None:
        from llama_cpp import Llama

        self._llm = Llama(model_path=model_path, n_ctx=n_ctx, verbose=False)
        self._allowed = get_class_keys()

    def _infer(self, text: str) -> tuple[str, float]:
        from llm_distillation_router.data.format import build_system_prompt

        prompt = f"{build_system_prompt()}\n\nTicket: {text}\nJSON:"
        out = self._llm(prompt, max_tokens=96, temperature=0.0, stop=["\n\n"])
        content = out["choices"][0]["text"]

        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                category = str(data.get("category", "")).strip()
                if category in self._allowed:
                    return category, 0.9
            except json.JSONDecodeError:
                pass
        return "general", 0.3


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3]


def get_default_engine() -> Engine:
    """Pick the best available engine: real GGUF student if present, else offline."""
    gguf_files = sorted(ARTIFACTS_DIR.glob("*.gguf")) if ARTIFACTS_DIR.exists() else []
    if gguf_files:
        try:
            return GGUFStudentEngine(str(gguf_files[0]))
        except ImportError:
            pass
    return OfflineStudentEngine()
