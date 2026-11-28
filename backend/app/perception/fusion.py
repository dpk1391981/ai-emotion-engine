"""Face + voice fusion.

Each modality is weak alone: a raised voice can be anger or excitement, a neutral face
can hide a sad voice. Combined, they disambiguate each other:

    raised voice + frown or neutral face  -> upset   (e.g. being scolded)
    raised voice + smile                  -> happy / excited
    rhythmic bursts or a laughing face    -> laughing (either confirms the other)
    soft voice + sad face                 -> sad, more confidently than either alone

Evidence is combined with a noisy-OR, so two independent cues reinforce each other
without exceeding 1. Output keys match the face expressions the emotion engine appraises.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.perception.audio.prosody import VoiceEstimate
from app.perception.vision.expression import ExpressionEstimate

KEYS: tuple[str, ...] = (
    "smiling", "laughing", "surprised", "frowning", "sad", "fear", "disgust", "contempt",
)
LABELS = {
    "smiling": "happy",
    "laughing": "laughing",
    "surprised": "surprised",
    "frowning": "upset",
    "sad": "sad",
    "fear": "afraid",
    "disgust": "disgusted",
    "contempt": "contemptuous",
}


def _noisy_or(*ps: float) -> float:
    out = 1.0
    for p in ps:
        out *= 1.0 - max(0.0, min(1.0, p))
    return 1.0 - out


@dataclass(frozen=True)
class Fused:
    evidence: dict[str, float]  # per expression key, 0..1 (already includes confidence)
    sources: dict[str, str]  # "face", "voice" or "both"
    label: str  # "neutral" or a LABELS value
    key: str | None
    confidence: float

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "source": self.sources.get(self.key, "face") if self.key else None,
        }


def fuse(face: ExpressionEstimate | None, voice: VoiceEstimate | None) -> Fused:
    fe = dict.fromkeys(KEYS, 0.0)
    face_valence = 0.0
    if face is not None and face.face_present:
        fe = {k: face.scores.get(k, 0.0) * face.confidence for k in KEYS}
        face_valence = face.valence

    ve = dict.fromkeys(KEYS, 0.0)
    if voice is not None and voice.speaking:
        c = voice.confidence
        agitated = voice.scores.get("agitated", 0.0) * c
        ve["laughing"] = voice.scores.get("laughing", 0.0) * c
        # A raised voice reads as upset unless the face is clearly happy.
        ve["frowning"] = agitated * (1.0 if face_valence <= 0.1 else 0.25)
        ve["smiling"] = agitated * 0.5 if face_valence > 0.3 else 0.0
        ve["sad"] = voice.scores.get("soft", 0.0) * c * 0.8

    evidence = {k: _noisy_or(fe[k], ve[k]) for k in KEYS}
    sources = {
        k: "both" if fe[k] > 0.2 and ve[k] > 0.2 else ("voice" if ve[k] > fe[k] else "face")
        for k in KEYS
    }
    key = max(KEYS, key=lambda k: evidence[k])
    if evidence[key] < 0.25:
        return Fused(evidence, sources, "neutral", None, 1.0 - evidence[key])
    return Fused(evidence, sources, LABELS[key], key, evidence[key])
