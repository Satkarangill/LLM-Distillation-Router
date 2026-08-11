"""Provider-agnostic teacher client.

All providers implement `classify(text) -> (category, reasoning)`. The default
`offline` provider makes no network calls at all, which keeps the pipeline
free and reproducible. If a hosted provider is configured but its key is
missing, we fall back to offline rather than crashing — a missing free-tier
key should degrade the project, not break it.
"""

from __future__ import annotations

import json
import os
import re

from llm_distillation_router.config import load_teacher_config
from llm_distillation_router.labels import get_class_keys, get_classes


class TeacherClient:
    """Base interface. Subclasses override `classify`."""

    name = "offline"

    def classify(self, text: str, gold_category: str | None = None) -> tuple[str, str]:
        raise NotImplementedError


class OfflineTeacher(TeacherClient):
    """Zero-cost teacher: keyword heuristics, plus the gold label when available.

    During dataset enrichment the gold label is known, so the "teacher" only
    needs to supply a rationale. At inference time (no gold label) it falls
    back to keyword scoring over the class descriptions.
    """

    name = "offline"

    def __init__(self) -> None:
        self._keywords = {c.key: _tokenize(c.description) for c in get_classes()}

    def classify(self, text: str, gold_category: str | None = None) -> tuple[str, str]:
        if gold_category:
            return gold_category, f"Ticket content indicates this belongs to {gold_category}."

        tokens = set(_tokenize(text))
        scores = {
            key: len(tokens & set(words)) for key, words in self._keywords.items()
        }
        best = max(scores, key=lambda k: scores[k])
        if scores[best] == 0:
            best = "general"
        return best, f"Keyword overlap suggests {best}."


class HTTPTeacher(TeacherClient):
    """Free-tier hosted teacher (Groq or Gemini) or a local Ollama server."""

    def __init__(self, provider: str, cfg: dict) -> None:
        self.name = provider
        self.cfg = cfg
        self.system_prompt = cfg["system_prompt"]
        self.allowed = get_class_keys()

    def classify(self, text: str, gold_category: str | None = None) -> tuple[str, str]:
        import httpx

        prompt = (
            f"{self.system_prompt}\n\nAllowed classes: {', '.join(self.allowed)}\n\n"
            f"Ticket: {text}"
        )
        if self.name == "ollama":
            oc = self.cfg["ollama"]
            resp = httpx.post(
                f"{oc['host']}/api/generate",
                json={"model": oc["model"], "prompt": prompt, "stream": False},
                timeout=60,
            )
            content = resp.json().get("response", "")
        elif self.name == "groq":
            gc = self.cfg["groq"]
            resp = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                json={
                    "model": gc["model"],
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=60,
            )
            content = resp.json()["choices"][0]["message"]["content"]
        else:  # gemini
            gc = self.cfg["gemini"]
            resp = httpx.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{gc['model']}:generateContent",
                params={"key": os.environ["GEMINI_API_KEY"]},
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=60,
            )
            content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]

        return _parse_response(content, self.allowed)


def _tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 3]


def _parse_response(content: str, allowed: list[str]) -> tuple[str, str]:
    """Pull category/reasoning out of a model response that should be JSON."""
    match = re.search(r"\{.*\}", content, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            category = str(data.get("category", "")).strip()
            if category in allowed:
                return category, str(data.get("reasoning", ""))
        except json.JSONDecodeError:
            pass

    lowered = content.lower()
    for key in allowed:
        if key in lowered:
            return key, "Parsed from unstructured teacher response."
    return "general", "Teacher response could not be parsed; defaulted to general."


def get_teacher() -> TeacherClient:
    """Build the configured teacher, degrading to offline if a key is missing."""
    cfg = load_teacher_config()
    provider = os.environ.get("TEACHER_PROVIDER") or cfg.get("provider", "offline")

    if provider == "groq" and not os.environ.get("GROQ_API_KEY"):
        provider = "offline"
    if provider == "gemini" and not os.environ.get("GEMINI_API_KEY"):
        provider = "offline"

    if provider == "offline":
        return OfflineTeacher()
    return HTTPTeacher(provider, cfg)
