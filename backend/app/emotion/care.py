"""Care: does this person need help right now, and what kind?

A caring person doesn't wait for a single sad frame. They notice a *pattern*: the face has
looked low for a while, the voice went soft, the hands went to the face, the words said
"I feel so alone". This module turns every channel into evidence and fuses it:

    face (sad / worried display, CNN valence) ─┐
    voice (soft, tense) ───────────────────────┤ noisy-OR ─► concern now ─► slow "low mood"
    body (hands on face/head, slump, look down)┤             (rises in ~4 s, fades in ~20 s)
    words (distress, health, crisis) ──────────┘                         │
                                     age group (a child or a senior: more watchful)
                                                                         ▼
       level 0 fine · 1 noticed · 2 concerned (it lasts) · 3 urgent (safety or health words)
       need: comfort · company · rest · health · safety

Noisy-OR treats each channel as an independent chance that something is wrong: one strong
cue is enough to notice, and several weak ones add up the way they do for a person.

Everything here is an estimate from visible and audible signals, never a diagnosis. Level 3
comes only from explicit words (a crisis, an emergency, a child in danger), never from a face.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from app.perception.audio.prosody import VoiceEstimate
from app.perception.vision.expression import ExpressionEstimate

# ---------------------------------------------------------------- words (English + Hinglish)


def _rx(*phrases: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z])(?:" + "|".join(phrases) + r")(?![a-z])", re.I)


CRISIS = _rx(r"suicid\w*", r"kill (?:my ?self|me)", r"end (?:my|this) life", r"end it all",
             r"(?:want|wanna|going) to die", r"don'?t want to (?:live|be alive|wake up)",
             r"no reason to live", r"better off (?:dead|without me)", r"hurt(?:ing)? my ?self",
             r"self[- ]?harm", r"cut(?:ting)? my ?self", r"marna (?:chahta|chahti|hai)",
             r"mar jaana", r"mar jaun", r"jeena nahi", r"khudkushi", r"aatmahatya",
             r"zindagi khatam")
HEALTH_URGENT = _rx(r"chest pain", r"heart attack", r"can'?t breathe", r"cannot breathe",
                    r"trouble breathing", r"breathless", r"i (?:just )?fell", r"fell down",
                    r"have fallen", r"fainted", r"passing out", r"bleeding", r"stroke",
                    r"seene (?:me|mein) dard", r"saans (?:nahi|lene)", r"chakkar aa\w*")
DANGER = _rx(r"(?:someone|he|she|they) (?:hit|beat|hurt|touched?) me", r"bull(?:y|ied|ying)",
             r"a stranger", r"i'?m lost", r"i am lost", r"kidnap\w*", r"scared of (?:him|her|them)",
             r"keep (?:it|this) (?:a )?secret", r"(?:maarta|maarti|maarte) (?:hai|hain)")
HEALTH = _rx(r"dizzy", r"giddy", r"headache", r"pain", r"fever", r"sick", r"unwell",
             r"not feeling (?:well|good)", r"weak", r"can'?t sleep", r"no sleep", r"insomnia",
             r"medicines?", r"\bbp\b", r"sugar", r"bimaar", r"dard", r"bukhar", r"kamzori",
             r"neend nahi", r"thakaan")
TIRED = _rx(r"tired", r"exhausted", r"sleepy", r"long day", r"worn out", r"thak (?:gaya|gayi|gaye)")
LONELY = _rx(r"lonely", r"alone", r"no one (?:cares|to talk)", r"nobody", r"miss (?:him|her|them|you|my)",
             r"akela", r"akeli", r"koi nahi")
DISTRESS = _rx(r"sad", r"depressed", r"depression", r"crying", r"cried", r"upset", r"stress(?:ed)?",
               r"anxious", r"anxiety", r"worried", r"scared", r"afraid", r"hopeless", r"broken",
               r"heart ?broken", r"lost my (?:job|mother|father|mom|dad|friend|pet)", r"failed",
               r"break ?up", r"broke up", r"passed away", r"died", r"udaas", r"dukhi", r"pareshan",
               r"tension", r"ro (?:raha|rahi|rahe)", r"dar lag")
BETTER = _rx(r"(?:i'?m|feeling|feel) (?:better|fine|okay|good|great)", r"all good", r"theek hoon",
             r"achha lag raha", r"thank you")

_NEGATED = re.compile(r"(?:\bnot|n't|\bno|\bnever|\bnahi|\bnahin)\s+(?:\w+\s+)?$")


def said(rx: re.Pattern[str], text: str) -> bool:
    """True if a phrase occurs and isn't negated just before it ("I'm not sad", "I don't want
    to die" are not distress or crisis; "I don't want to live" is, by its own pattern)."""
    for m in rx.finditer(text):
        if not _NEGATED.search(text[max(0, m.start() - 16):m.start()]):
            return True
    return False


# How long each kind of cue keeps counting (seconds for its weight to halve).
_HALF_LIFE = {"hands_on_face": 15.0, "hands_on_head": 12.0, "slump": 25.0, "look_down": 10.0,
              "arms_crossed": 8.0, "thumbs_down": 10.0, "distress": 90.0, "lonely": 150.0,
              "tired": 90.0, "health": 150.0}
_WEIGHT = {"hands_on_face": 0.55, "hands_on_head": 0.45, "slump": 0.35, "look_down": 0.22,
           "arms_crossed": 0.15, "thumbs_down": 0.2, "distress": 0.55, "lonely": 0.5,
           "tired": 0.3, "health": 0.45}
URGENT_HOLD_S = 600.0  # an explicit crisis or emergency keeps the AI watchful this long
VULNERABILITY = {"child": 1.2, "teen": 1.1, "adult": 1.0, "senior": 1.15, "unknown": 1.0}
RISE_TAU_S = 4.0
FALL_TAU_S = 20.0
NOTICED_AT = 0.3
CONCERNED_AT = 0.5
CONCERNED_HOLD_S = 12.0  # concern must last this long (within the last minute) to be level 2
LEVEL_DROP_S = 8.0  # a level falls only after this long below its threshold

HELPLINES = (("Tele-MANAS (free, 24x7)", "14416"), ("Tele-MANAS", "1-800-891-4416"),
             ("Emergency", "112"))


@dataclass(frozen=True)
class CareState:
    level: int = 0  # 0 fine, 1 noticed, 2 concerned, 3 urgent
    need: str = ""  # comfort | company | rest | health | safety | ""
    reasons: tuple[str, ...] = ()
    score: float = 0.0
    urgent_kind: str = ""  # crisis | health | danger (level 3 only)

    def as_dict(self) -> dict[str, object]:
        return {"level": self.level, "need": self.need, "reasons": list(self.reasons),
                "score": round(self.score, 2), "urgent": self.urgent_kind}


FINE = CareState()


@dataclass
class CareAnalyzer:
    age_group: str = "unknown"
    _cues: dict[str, tuple[float, float]] = field(default_factory=dict)  # name -> (strength, at)
    _mood: float = 0.0  # slow "low mood" evidence (0..1)
    _last: float | None = None
    _concern_s: list[tuple[float, float]] = field(default_factory=list)  # (at, dt) above CONCERNED_AT
    _urgent: tuple[str, float] | None = None
    _level: int = 0
    _below_since: float | None = None
    state: CareState = FINE

    def set_age_group(self, group: str) -> None:
        self.age_group = group if group in VULNERABILITY else "unknown"

    # ------------------------------------------------------------------ evidence in

    def on_gesture(self, name: str, now: float) -> None:
        if name in _WEIGHT:
            self._cues[name] = (_WEIGHT[name], now)
        elif name in ("laugh", "thumbs_up", "hands_up", "clap"):
            self._relief(now)

    def on_words(self, text: str, now: float) -> str | None:
        """The user's words. Returns the urgent kind ("crisis", "health", "danger") if any."""
        t = " ".join(text.lower().split())
        if said(CRISIS, t):
            self._urgent = ("crisis", now)
            return "crisis"
        if said(HEALTH_URGENT, t):
            self._urgent = ("health", now)
            return "health"
        if said(DANGER, t) and self.age_group in ("child", "teen", "unknown"):
            self._urgent = ("danger", now)
            return "danger"
        if said(BETTER, t) and not said(DISTRESS, t):
            self._relief(now)
            return None
        senior = self.age_group == "senior"
        for name, rx, w in (("lonely", LONELY, None), ("health", HEALTH, 0.6 if senior else None),
                            ("tired", TIRED, None), ("distress", DISTRESS, None)):
            if said(rx, t):
                self._cues[name] = (w or _WEIGHT[name], now)
        return None

    def _relief(self, now: float) -> None:
        """A real smile, a laugh, "I'm better now": the worry eases (it doesn't vanish)."""
        self._mood *= 0.5
        for k in ("distress", "tired", "look_down", "slump"):
            if k in self._cues:
                s, at = self._cues[k]
                self._cues[k] = (s * 0.5, at)

    def reset_urgent(self) -> None:
        self._urgent = None

    # ------------------------------------------------------------------ fusion

    def _cue(self, name: str, now: float) -> float:
        c = self._cues.get(name)
        if c is None:
            return 0.0
        s, at = c
        return s * 0.5 ** ((now - at) / _HALF_LIFE.get(name, 20.0))

    def update(self, est: ExpressionEstimate | None, voice: VoiceEstimate | None,
               now: float) -> CareState:
        dt = 0.0 if self._last is None else max(0.0, min(0.5, now - self._last))
        self._last = now
        reasons: list[tuple[float, str]] = []

        face = 0.0
        joy = 0.0
        if est is not None and est.face_present and est.confidence >= 0.3:
            s = est.scores
            face = max(s.get("sad", 0.0), 0.85 * s.get("fear", 0.0), 0.45 * s.get("frowning", 0.0),
                       0.35 * s.get("contempt", 0.0))
            face = max(face, 0.6 * max(0.0, -est.valence - 0.15))  # the CNN's valence, low
            joy = max(s.get("smiling", 0.0), s.get("laughing", 0.0))
            face *= 1 - min(1.0, 1.4 * joy)
            if face >= 0.25:
                reasons.append((face, "their face has looked sad or worried"))
        tone = 0.0
        if voice is not None and voice.dominant in ("soft", "agitated") and voice.confidence >= 0.4:
            tone = 0.45 if voice.dominant == "soft" else 0.35
            reasons.append((tone, "their voice sounded low" if voice.dominant == "soft"
                            else "their voice sounded tense"))
        if voice is not None and voice.dominant == "laughing":
            joy = max(joy, 0.6)

        cues = {k: self._cue(k, now) for k in _WEIGHT}
        text = {"hands_on_face": "hands over their face", "hands_on_head": "hands on their head",
                "slump": "slumped, looking tired", "look_down": "looking down",
                "arms_crossed": "arms crossed", "thumbs_down": "a thumbs down",
                "distress": "said something painful", "lonely": "said they feel alone",
                "tired": "said they're tired", "health": "mentioned not feeling well"}
        for k, v in cues.items():
            if v >= 0.15:
                reasons.append((v, text[k]))

        # Noisy-OR: each channel is an independent chance that something is wrong.
        keep = 1.0
        for v in (face, tone, *cues.values()):
            keep *= 1 - min(0.95, v)
        now_concern = 1 - keep
        if joy >= 0.5:
            now_concern *= 0.5  # a real smile right now: noticed, not alarmed
        tau = RISE_TAU_S if now_concern > self._mood else FALL_TAU_S
        if dt:
            self._mood += (now_concern - self._mood) * (1 - math.exp(-dt / tau))
        score = min(1.0, max(now_concern * 0.8, self._mood) * VULNERABILITY.get(self.age_group, 1.0))

        if score >= CONCERNED_AT and dt:
            self._concern_s.append((now, dt))
        self._concern_s = [(t, d) for t, d in self._concern_s if now - t <= 60.0]
        sustained = sum(d for _, d in self._concern_s)

        urgent = self._urgent if self._urgent and now - self._urgent[1] < URGENT_HOLD_S else None
        if urgent is None:
            self._urgent = None
        want = 3 if urgent else 2 if (score >= CONCERNED_AT and sustained >= CONCERNED_HOLD_S) \
            else 1 if score >= NOTICED_AT else 0
        if want >= self._level:
            self._level, self._below_since = want, None
        else:
            self._below_since = self._below_since if self._below_since is not None else now
            if now - self._below_since >= LEVEL_DROP_S:
                self._level, self._below_since = want, None

        need = ""
        if self._level == 3 and urgent:
            need = "health" if urgent[0] == "health" else "safety"
            reasons.insert(0, (2.0, {"crisis": "said something that sounds like they may hurt themselves",
                                     "health": "mentioned a possible health emergency",
                                     "danger": "may be unsafe"}[urgent[0]]))
        elif self._level >= 1:
            if cues["health"] >= 0.2 or (self.age_group == "senior" and cues["hands_on_head"] >= 0.2):
                need = "health"
            elif cues["lonely"] >= 0.2 or (self.age_group == "senior" and self._level >= 2 and tone == 0):
                need = "company"
            elif cues["tired"] >= 0.2 or cues["slump"] >= 0.2:
                need = "rest"
            else:
                need = "comfort"
        reasons.sort(key=lambda r: -r[0])
        self.state = CareState(self._level, need, tuple(dict.fromkeys(r for _, r in reasons))[:4],
                               score, urgent[0] if urgent and self._level == 3 else "")
        return self.state
