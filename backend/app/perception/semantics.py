"""Semantic perception: the meaning of the user's words, as structured evidence.

Produced by the conversation layer (language model or offline lexicon) and consumed by the
emotion engine, which alone decides what that evidence does to the AI's emotions.
"""

from __future__ import annotations

from dataclasses import dataclass

INTENTS: tuple[str, ...] = (
    "greeting", "farewell", "question", "sharing_good_news", "sharing_bad_news",
    "complaint", "insult", "compliment", "gratitude", "apology", "small_talk",
    "request", "other",
)


@dataclass(frozen=True)
class SemanticAppraisal:
    valence: float  # -1 (very negative) .. +1 (very positive)
    arousal: float  # 0 (calm) .. 1 (intense)
    intent: str  # one of INTENTS
    intensity: float  # 0..1
    source: str  # "llm" or "lexicon"
