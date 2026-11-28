"""Semantic appraisal: what the user's *words* mean, as structured evidence.

The language model (or, offline, a small lexicon) classifies each user message:

    {"valence": -1..1, "arousal": 0..1, "intent": "...", "intensity": 0..1}

This is *evidence for* the emotion engine, never a command to it. The engine applies its
own bounded rules (see EmotionStateEngine.on_meaning), so a model cannot set the AI's
emotions directly.
"""

from __future__ import annotations

import json
import re

from app.perception.semantics import INTENTS, SemanticAppraisal


def _num(v: object, lo: float, hi: float, default: float) -> float:
    try:
        f = float(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if f != f:  # NaN
        return default
    return max(lo, min(hi, f))


def parse_appraisal(line: str) -> SemanticAppraisal | None:
    """Parses the model's appraisal line. Tolerates code fences and extra text; clamps
    every number; unknown intents become "other". Returns None if it isn't an appraisal."""
    s = line.strip().strip("`").strip()
    if s.lower().startswith("json"):
        s = s[4:].strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(data, dict) or not ({"valence", "intent"} & data.keys()):
        return None
    intent = str(data.get("intent", "other")).strip().lower()
    return SemanticAppraisal(
        valence=_num(data.get("valence"), -1.0, 1.0, 0.0),
        arousal=_num(data.get("arousal"), 0.0, 1.0, 0.3),
        intent=intent if intent in INTENTS else "other",
        intensity=_num(data.get("intensity"), 0.0, 1.0, 0.5),
        source="llm",
    )


def parse_perform(line: str) -> tuple[str | None, str | None]:
    """The body action and/or acted expression the model named in its appraisal line
    ("action": "dance", "expression": "smile"), if any and if known."""
    from app.expression.performances import ACTIONS, EXPRESSIONS
    m = re.search(r"\{.*\}", line.strip().strip("`"), re.DOTALL)
    if not m:
        return None, None
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return None, None
    if not isinstance(data, dict):
        return None, None
    action = str(data.get("action") or "").strip().lower() or None
    expression = str(data.get("expression") or "").strip().lower() or None
    return (action if action in ACTIONS else None,
            expression if expression in EXPRESSIONS else None)


# ------------------------------------------------------------------ offline lexicon

_PHRASES: dict[str, tuple[str, ...]] = {
    "insult": ("stupid", "idiot", "dumb", "useless", "shut up", "hate you", "worthless",
               "you suck", "pathetic", "moron", "garbage", "annoying", "rubbish"),
    "apology": ("sorry", "apologize", "apologise", "my bad", "forgive me"),
    "gratitude": ("thank you", "thanks", "thank u", "appreciate it", "grateful"),
    "compliment": ("you're great", "you are great", "you're amazing", "you are amazing",
                   "love you", "good job", "well done", "you're smart", "you are smart",
                   "you're cute", "you are cute", "you're nice", "you are nice", "you're kind"),
    "sharing_bad_news": ("failed", "lost my", "died", "passed away", "i'm sick", "i am sick",
                         "broke up", "got fired", "i'm sad", "i am sad", "depressed", "lonely",
                         "bad day", "terrible day", "i'm tired", "i am tired", "stressed",
                         "anxious", "scared", "worried", "hurts", "crying", "i'm upset"),
    "sharing_good_news": ("i passed", "i won", "got the job", "promoted", "i'm happy",
                          "i am happy", "great day", "good news", "got engaged", "got married",
                          "it's my birthday", "excited", "i did it"),
    "complaint": ("not working", "doesn't work", "too slow", "wrong", "problem", "frustrated",
                  "annoyed"),
    "farewell": ("bye", "goodbye", "see you", "good night", "take care", "gotta go"),
    "greeting": ("hello", "hi", "hey", "good morning", "good afternoon", "good evening"),
}
_POSITIVE = ("good", "great", "happy", "love", "nice", "awesome", "amazing", "wonderful",
             "fun", "glad", "excited", "fantastic", "best", "beautiful", "cool", "yay")
_NEGATIVE = ("bad", "sad", "hate", "terrible", "awful", "angry", "upset", "worst", "tired",
             "hurt", "sick", "lonely", "stupid", "useless", "wrong", "cry", "afraid", "sorry")
_VALENCE = {"insult": -0.8, "complaint": -0.5, "sharing_bad_news": -0.7, "apology": -0.1,
            "sharing_good_news": 0.8, "compliment": 0.8, "gratitude": 0.7, "greeting": 0.3,
            "farewell": 0.1}


def _contains(text: str, phrase: str) -> bool:
    return re.search(rf"(?<![a-z']){re.escape(phrase)}(?![a-z'])", text) is not None


def lexicon_appraisal(text: str) -> SemanticAppraisal:
    """Fast, local, approximate. Used offline, and as an instant first reaction."""
    t = " ".join(text.lower().split())
    words = re.findall(r"[a-z']+", t)
    pos = sum(w in _POSITIVE for w in words)
    neg = sum(w in _NEGATIVE for w in words)
    exclaim = min(3, t.count("!"))

    intent = "small_talk"
    for name in ("insult", "apology", "gratitude", "compliment", "sharing_bad_news",
                 "sharing_good_news", "complaint", "farewell", "greeting"):
        if any(_contains(t, p) for p in _PHRASES[name]):
            intent = name
            break
    else:
        if t.endswith("?") or (words and words[0] in (
            "what", "why", "how", "when", "where", "who", "which", "can", "could", "do",
            "does", "are", "is", "will", "would", "should",
        )):
            intent = "question"

    valence = _VALENCE.get(intent, 0.0)
    if pos or neg:
        valence = 0.6 * valence + 0.4 * (pos - neg) / (pos + neg)
    hits = pos + neg + (1 if intent not in ("small_talk", "question") else 0)
    return SemanticAppraisal(
        valence=max(-1.0, min(1.0, valence)),
        arousal=min(1.0, 0.3 + 0.15 * exclaim + 0.1 * hits),
        intent=intent,
        intensity=min(1.0, 0.4 + 0.15 * hits + 0.1 * exclaim),
        source="lexicon",
    )
