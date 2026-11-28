"""The AI's simulated emotional state.

The state is a set of seven emotion intensities (0..1) that move continuously:

    perceived user signals ─► appraisal ─► target intensities
    state ← state + (target − state)·(1 − e^(−dt/τ))     (separate τ for rise and fall)

- **Inertia.** Emotions rise and fall at bounded rates. Surprise is fast; sadness and
  empathy are slow and linger like a human mood.
- **Baseline personality.** With no input, the state relaxes toward a calm, warm,
  curious resting point.
- **Mood.** A slow average of valence (τ ≈ 45 s) shifts that resting point, so a pleasant
  interaction leaves the AI a little brighter afterwards. It persists across sessions.
- **Hysteresis.** The displayed dominant emotion changes only when a challenger clearly
  wins for long enough, so the face never flickers.
- **Appraisal policy.** The AI never mirrors hostility. A frowning or upset person gets
  concern, calm and gentleness, not anger.

This is a *simulation* of emotional behaviour, made to communicate clearly. It is not a
claim that the system feels anything.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from app.emotion.bond import EmotionProfile
from app.perception.audio.prosody import VoiceEstimate
from app.perception.fusion import fuse
from app.perception.semantics import SemanticAppraisal
from app.perception.vision.expression import ExpressionEstimate

AI_EMOTIONS: tuple[str, ...] = (
    "happiness",
    "sadness",
    "curiosity",
    "surprise",
    "excitement",
    "calmness",
    "empathy",
)

BASELINE: dict[str, float] = {
    "happiness": 0.30,
    "sadness": 0.03,
    "curiosity": 0.30,
    "surprise": 0.0,
    "excitement": 0.08,
    "calmness": 0.55,
    "empathy": 0.25,
}

# Time constants in seconds. Emotions rise fast (a reaction should be felt within a
# fraction of a second) and fall slowly (feelings linger).
# Faster rise than fall: it reacts at once, and feelings linger a little afterwards.
RISE_TAU = {"surprise": 0.1, "excitement": 0.22, "happiness": 0.25, "curiosity": 0.35,
            "empathy": 0.35, "sadness": 0.6, "calmness": 0.7}
FALL_TAU = {"surprise": 1.2, "excitement": 2.5, "happiness": 4.0, "curiosity": 3.0,
            "empathy": 7.0, "sadness": 8.0, "calmness": 3.0}

# How each observed user expression pushes the AI's targets (per unit of evidence).
APPRAISAL: dict[str, dict[str, float]] = {
    # Shared joy: smiling back is the most natural social response.
    "smiling": {"happiness": 0.60, "excitement": 0.15, "calmness": -0.05, "empathy": 0.05},
    "laughing": {"happiness": 0.65, "excitement": 0.70, "calmness": -0.30},
    "surprised": {"surprise": 0.75, "curiosity": 0.45, "calmness": -0.15},
    # Frowning or angry-looking (e.g. being scolded): don't retaliate. Look hurt but stay
    # soft, calm and caring. This de-escalates.
    "frowning": {"empathy": 0.55, "calmness": 0.35, "sadness": 0.40, "happiness": -0.30,
                 "excitement": -0.10},
    # Sad-looking: comfort. Concern and gentleness, with a little sadness alongside.
    "sad": {"empathy": 0.75, "sadness": 0.35, "calmness": 0.30, "happiness": -0.25,
            "excitement": -0.10},
    # Afraid-looking: reassure. Calm and caring, never jumpy.
    "fear": {"empathy": 0.60, "calmness": 0.45, "excitement": -0.20, "happiness": -0.10},
    # Disgusted-looking: something is wrong; concern and curiosity, not offence.
    "disgust": {"empathy": 0.35, "curiosity": 0.30, "happiness": -0.15},
    # Contemptuous-looking: like being looked down on; a little hurt, but calm.
    "contempt": {"sadness": 0.20, "empathy": 0.30, "calmness": 0.30, "happiness": -0.20},
}

# Which emotions a relationship scales (see bond.EmotionProfile): concern for the low or
# hurting displays, shared joy and play for the happy ones.
_LOW_DISPLAYS = frozenset({"frowning", "sad", "fear", "disgust", "contempt"})
_HAPPY_DISPLAYS = frozenset({"smiling", "laughing"})
_LOW_MEANINGS = frozenset({"insult", "complaint", "sharing_bad_news"})
_HAPPY_MEANINGS = frozenset({"sharing_good_news", "compliment", "gratitude", "greeting"})


def role_gain(p: EmotionProfile, low: bool, happy: bool, emo: str) -> float:
    """How much this relationship amplifies one emotion's response (1.0 = a friend)."""
    if low:
        return {"empathy": p.care, "sadness": p.worry}.get(emo, 1.0)
    if happy:
        return {"happiness": p.joy, "excitement": p.play}.get(emo, 1.0)
    return 1.0


# Below these, a negative display is noise (a resting face often reads a little sad or stern
# to the CNN until it has learned that face): it must not make the AI sad.
NEGATIVE_FLOOR = {"sad": 0.18, "fear": 0.2, "frowning": 0.22, "disgust": 0.22, "contempt": 0.25}
# Relief: when the person smiles or laughs, the AI's concern fades in ~1.5 s, not 7-8 s.
RELIEF_TAU_S = 1.5
RELIEF_EVIDENCE = 0.4

DOMINANT_MARGIN = 0.06
DOMINANT_HOLD_S = 0.35
MOOD_TAU_S = 45.0
ABSENCE_GREETING_S = 4.0  # a face reappearing after this long triggers a greeting
LEAVE_DEBOUNCE_S = 1.5  # continuous absence needed before deciding the person left


# How the AI answers body language: an emotional impulse, a body-language action, and
# something to say. Actions are always friendly. A "no" or a thumbs down is met with
# understanding, never mirrored back.
GESTURE_RESPONSES: dict[str, dict] = {
    "wave": {"impulse": {"happiness": 0.35, "excitement": 0.3, "curiosity": 0.1},
             "action": "wave", "say": ["Hi there!", "Hello!", "Hey, hi!"],
             "reason": "You waved at me, so I'm waving back!"},
    "nod": {"impulse": {"happiness": 0.12, "calmness": 0.05},
            "action": "nod", "say": None, "reason": "You nodded. I'm nodding along."},
    "head_shake": {"impulse": {"empathy": 0.25, "curiosity": 0.15},
                   "action": "tilt", "say": ["Oh, no? Okay."],
                   "reason": "You shook your head. I'm trying to understand."},
    "thumbs_up": {"impulse": {"happiness": 0.35, "excitement": 0.25},
                  "action": "thumbs_up", "say": ["Yay, thank you!", "Awesome!"],
                  "reason": "Thumbs up! That makes me happy."},
    "thumbs_down": {"impulse": {"empathy": 0.35, "sadness": 0.15, "happiness": -0.15},
                    "action": "tilt", "say": ["Oh no, what went wrong?"],
                    "reason": "Thumbs down… I'd like to make it better."},
    "victory": {"impulse": {"excitement": 0.35, "happiness": 0.25},
                "action": "nod", "say": ["Yeah!"], "reason": "Peace sign! Feeling the good vibes."},
    "love": {"impulse": {"happiness": 0.4, "empathy": 0.2},
             "action": "nod", "say": ["Aww, thank you!"], "reason": "That's so kind of you."},
    "eyebrow_flash": {"impulse": {"curiosity": 0.2, "happiness": 0.12},
                      "action": "eyebrow_flash", "say": None,
                      "reason": "You flashed your eyebrows at me, so mine went up too!"},
    "wink": {"impulse": {"happiness": 0.25, "excitement": 0.1},
             "action": "wink", "say": None, "reason": "You winked at me. Winking back!"},
    "namaste": {"impulse": {"happiness": 0.35, "empathy": 0.2, "calmness": 0.1},
                "action": "namaste",
                "say": ["Namaste! So nice to see you.", "Namaste ji! How are you today?"],
                "reason": "You greeted me with a namaste, so I'm greeting you back."},
    "handshake": {"impulse": {"happiness": 0.35, "excitement": 0.2, "empathy": 0.15},
                  "action": "handshake",
                  "say": ["Nice to meet you!", "Hello, my friend! Good to see you.",
                          "Ah, a handshake! Pleased to meet you."],
                  "reason": "You reached out your hand, so I'm shaking it."},
    # ---- whole-body language (pose)
    "hands_up": {"impulse": {"happiness": 0.35, "excitement": 0.45, "surprise": 0.15},
                 "action": "celebrate", "say": ["Woohoo!", "Yay! What are we celebrating?"],
                 "reason": "Your hands went up! I'm celebrating with you."},
    "clap": {"impulse": {"happiness": 0.3, "excitement": 0.35},
             "action": "clap", "say": ["Yay!", "Bravo!"],
             "reason": "You're clapping, so I'm clapping too!"},
    "shrug": {"impulse": {"curiosity": 0.3, "empathy": 0.1},
              "action": "shrug", "say": ["Not sure? That's okay.", "Hmm, hard to say?"],
              "reason": "You shrugged. I'm not sure either!"},
    "arms_crossed": {"impulse": {"empathy": 0.25, "curiosity": 0.15, "calmness": 0.1},
                     "action": "tilt", "say": ["Everything okay? You can tell me."],
                     "reason": "Arms crossed… maybe something is bothering you."},
    "hands_on_face": {"impulse": {"empathy": 0.45, "sadness": 0.1, "calmness": 0.15,
                                  "happiness": -0.1},
                      "action": "comfort", "say": ["Oh no. Are you okay?", "Hey, I'm here."],
                      "reason": "Hands on your face… I'm here for you."},
    "hands_on_head": {"impulse": {"surprise": 0.3, "empathy": 0.3},
                      "action": "comfort", "say": ["Oh no! What happened?"],
                      "reason": "Hands on your head: that looks like an \"oh no\" moment."},
    "hand_on_chin": {"impulse": {"curiosity": 0.3},
                     "action": "think", "say": None,
                     "reason": "You look thoughtful. Me too… hmm."},
    "slump": {"impulse": {"empathy": 0.35, "sadness": 0.1, "calmness": 0.1},
              "action": "comfort", "say": ["You look tired. Want to take a little break?"],
              "reason": "You're slumping. Long day?"},
    "lean_in": {"impulse": {"curiosity": 0.2, "happiness": 0.05},
                "action": "listen", "say": None,
                "reason": "You leaned in, so I'm leaning in too. I'm all ears."},
    "lean_back": {"impulse": {"calmness": 0.15},
                  "action": "nod", "say": None, "reason": "You leaned back. Relaxing?"},
    "dancing": {"impulse": {"happiness": 0.4, "excitement": 0.5},
                "action": "dance", "say": ["Ooh, nice moves! Let's dance!", "Wah! I'm joining you!"],
                "reason": "You're dancing, so I'm dancing along with you!"},
    # ---- everyday activities: noticed warmly, never commented on in a way that intrudes
    "eating": {"impulse": {"happiness": 0.15, "curiosity": 0.2},
               "action": "nod", "say": ["Enjoying your food? What are you having?"],
               "reason": "You seem to be eating. Enjoy your meal!"},
    "phone_call": {"impulse": {"calmness": 0.2},
                   "action": "listen", "say": None,
                   "reason": "You're on the phone, so I'm waiting quietly."},
    "talking_to_someone": {"impulse": {"calmness": 0.2, "curiosity": 0.05},
                           "action": "listen", "say": None,
                           "reason": "You're talking to someone else, so I'm waiting quietly."},
    "flying_kiss": {"impulse": {"happiness": 0.4, "empathy": 0.25, "excitement": 0.15},
                    "action": "flying_kiss",
                    "say": ["Aww! Sending one back to you!", "Aww, thank you! Here's one for you!"],
                    "reason": "You blew me a flying kiss, so I'm blowing one back!"},
    "yawn": {"impulse": {"empathy": 0.2, "calmness": 0.1},
             "action": "comfort", "say": ["Feeling sleepy? Long day?"],
             "reason": "You yawned. Maybe you're tired."},
}

# How the *meaning* of the user's words moves the AI's emotions, per unit of evidence. A
# language model only classifies the words; this table, owned by the engine, decides what
# that does, and every single step is capped. Hostile words hurt a little but are met
# with calm and kindness. They never produce anger.
MEANING_APPRAISAL: dict[str, dict[str, float]] = {
    "insult": {"sadness": 0.30, "empathy": 0.25, "calmness": 0.25, "happiness": -0.25,
               "excitement": -0.15},
    "complaint": {"empathy": 0.30, "calmness": 0.15, "curiosity": 0.10},
    "sharing_bad_news": {"empathy": 0.45, "sadness": 0.25, "happiness": -0.15,
                         "excitement": -0.10},
    "sharing_good_news": {"happiness": 0.40, "excitement": 0.30},
    "compliment": {"happiness": 0.35, "excitement": 0.15},
    "gratitude": {"happiness": 0.30, "calmness": 0.10},
    "apology": {"calmness": 0.25, "happiness": 0.15, "sadness": -0.15},
    "greeting": {"happiness": 0.20, "curiosity": 0.10},
    "farewell": {"sadness": 0.08, "calmness": 0.10},
    "question": {"curiosity": 0.25},
    "request": {"curiosity": 0.15},
    "small_talk": {"happiness": 0.06, "curiosity": 0.06},
    "other": {},
}
MEANING_MAX_STEP = 0.35
# Body language for what was said (only for clear cases, see on_meaning).
MEANING_GESTURES = {
    "sharing_good_news": "celebrate",
    "sharing_bad_news": "comfort",
    "insult": "calm_down",
    "complaint": "comfort",
    "compliment": "open_arms",
    "gratitude": "nod",
    "greeting": "wave",
    "question": "think",
}
MEANING_REASONS = {
    "insult": "Those words hurt a little, but I'm staying calm and kind.",
    "complaint": "Something's bothering you. I'm listening.",
    "sharing_bad_news": "That sounds hard. I'm here with you.",
    "sharing_good_news": "That's good news! I'm happy for you.",
    "compliment": "That was kind. It made me happy.",
    "gratitude": "Glad I could help.",
    "apology": "Apology accepted. We're okay.",
    "greeting": "Nice to talk with you.",
    "farewell": "Sorry to see you go.",
    "question": "Curious about your question.",
    "request": "Thinking about how to help.",
}

GREETING = "Namaste! Oh, hello!"


ACTION_DURATION_MS = {"wave": 2200, "nod": 1100, "head_shake": 1200, "tilt": 1600,
                      "thumbs_up": 1800, "listen": 900, "celebrate": 2600, "shrug": 1700,
                      "clap": 2200, "comfort": 3000, "calm_down": 2600, "open_arms": 2200,
                      "think": 2600, "laugh": 2400, "handshake": 3000, "namaste": 2400,
                      "eyebrow_flash": 900, "wink": 900,
                      # performances on request
                      "dance": 5600, "spin": 2400, "bow": 2200, "salute": 2400, "flex": 2600,
                      "flying_kiss": 2400}

# Active listening: while someone talks, a small nod every few seconds ("I'm with you").
LISTEN_AFTER_S = 1.5
LISTEN_EVERY_S = (3.0, 5.0)
ACTION_COOLDOWN_S = 2.5
LAUGH_ALONG_EVERY_S = 12.0


_FACE_REASONS = {
    "smiling": "You appear to be smiling ({pct}% confidence). Smiling back.",
    "laughing": "You appear to be laughing ({pct}% confidence). That's contagious!",
    "surprised": "You look surprised ({pct}% confidence). What happened?",
    "frowning": "You look upset or annoyed ({pct}% confidence). Staying calm and gentle.",
    "sad": "You might be feeling down ({pct}% confidence). I'm here with you.",
    "fear": "You look worried ({pct}% confidence). It's okay, I'm here.",
    "disgust": "You look like something's off ({pct}% confidence). What is it?",
    "contempt": "That look stings a little ({pct}% confidence), but I'm staying kind.",
}
_VOICE_REASONS = {
    "smiling": "You sound excited ({pct}% confidence). That's lovely!",
    "laughing": "I can hear you laughing ({pct}% confidence). That's contagious!",
    "surprised": "You sound surprised ({pct}% confidence). What happened?",
    "frowning": "You sound upset ({pct}% confidence). Staying calm and gentle.",
    "sad": "You sound a bit down ({pct}% confidence). I'm here with you.",
    "fear": "You sound worried ({pct}% confidence). It's okay, I'm here.",
    "disgust": "Something sounds off ({pct}% confidence).",
    "contempt": "That tone stings a little ({pct}% confidence), but I'm staying kind.",
}


@dataclass(frozen=True)
class PlannedAction:
    action: str
    duration_ms: int
    say: str | None
    kind: str | None = None  # why: a check-in kind, a gesture name or "greeting"


@dataclass
class AIState:
    emotions: dict[str, float]
    dominant: str
    intensity: float
    valence: float
    arousal: float
    mood: float
    reason: str
    changed: bool = False


def _valence(e: dict[str, float]) -> float:
    v = 0.9 * e["happiness"] + 0.3 * e["excitement"] - 0.9 * e["sadness"] + 0.1 * e["calmness"]
    return max(-1.0, min(1.0, v - 0.3))  # centred so the resting state is about neutral


def _salience(e: dict[str, float], name: str) -> float:
    """How much an emotion stands out. Emotions are compared by how far they rise above
    their resting level, so calmness (high baseline) does not always win, but still shows
    when nothing else stands out."""
    return e[name] - BASELINE[name] * 0.85


def _arousal(e: dict[str, float]) -> float:
    a = 0.8 * e["excitement"] + 0.9 * e["surprise"] + 0.3 * e["curiosity"] - 0.3 * e["calmness"]
    return max(0.0, min(1.0, a + 0.2))


@dataclass
class EmotionStateEngine:
    emotions: dict[str, float] = field(default_factory=lambda: dict(BASELINE))
    mood: float = 0.0  # -1..1, slow-moving
    dominant: str = "calmness"
    _challenger: str | None = None
    _challenger_for: float = 0.0
    _last_face_seen: float | None = None
    _face_present: bool = False
    _absent_since: float | None = None
    _last_action_at: dict[str, float] = field(default_factory=dict)
    _actions: list[PlannedAction] = field(default_factory=list)
    acted: tuple[str, float] | None = None  # a face acted on request, and until when
    _rng: random.Random = field(default_factory=random.Random)
    _next_listen_at: float = 0.0
    _relief: float = 0.0  # how clearly the person smiles or laughs right now
    reason: str = "Resting calmly."
    # Who the AI is to this person (a mother worries more, a grandfather is steadier), and how
    # concerned the care analysis is right now (0 fine .. 3 urgent). Set by the session.
    profile: EmotionProfile = field(default_factory=EmotionProfile)
    care_level: int = 0

    # -------------------------------------------------------------- persistence

    def snapshot(self) -> dict[str, object]:
        return {"emotions": dict(self.emotions), "mood": self.mood}

    @classmethod
    def restore(cls, data: dict, elapsed_s: float) -> EmotionStateEngine:
        """Restores a saved state, relaxed toward baseline by the time spent offline."""
        eng = cls()
        saved = data.get("emotions", {})
        k = math.exp(-max(0.0, elapsed_s) / 600.0)  # ~10 min half-life-ish memory of emotions
        for e in AI_EMOTIONS:
            v = float(saved.get(e, BASELINE[e]))
            eng.emotions[e] = BASELINE[e] + (min(1.0, max(0.0, v)) - BASELINE[e]) * k
        mood_k = math.exp(-max(0.0, elapsed_s) / 86_400.0)  # mood fades over about a day
        eng.mood = max(-1.0, min(1.0, float(data.get("mood", 0.0)))) * mood_k
        eng.dominant = max(AI_EMOTIONS, key=lambda x: _salience(eng.emotions, x))
        return eng

    # -------------------------------------------------------------- body language

    def _plan_action(self, action: str, say: str | None, now_s: float,
                     kind: str | None = None, cooldown: bool = True) -> None:
        if cooldown and now_s - self._last_action_at.get(action, -1e9) < ACTION_COOLDOWN_S:
            return
        self._last_action_at[action] = now_s
        self._actions.append(PlannedAction(action, ACTION_DURATION_MS[action], say, kind))

    def drain_actions(self) -> list[PlannedAction]:
        actions, self._actions = self._actions, []
        return actions

    def perform(self, name: str | None, expression: str | None, now_s: float) -> bool:
        """The user asked him to do something ("dance", "smile"): it happens at once (no
        cooldown), and doing it colours his feelings a little. False if nothing was known."""
        from app.expression.performances import ACTIONS, EXPRESSION_S, EXPRESSIONS, IMPULSES, REASONS
        did = False
        if name in ACTIONS:
            for emo, amount in IMPULSES.get(name, {"happiness": 0.15}).items():
                self.emotions[emo] = max(0.0, min(1.0, self.emotions[emo] + amount))
            self._plan_action(ACTIONS[name], None, now_s, f"perform:{name}", cooldown=False)
            self.reason = REASONS.get(name, f"You asked me to {name.replace('_', ' ')}.")
            did = True
        if expression in EXPRESSIONS:
            self.acted = (expression, now_s + EXPRESSION_S)
            did = True
        return did

    def acted_expression(self, now_s: float) -> str | None:
        """The face he is acting right now on request ("make a sad face"), if any."""
        if self.acted and now_s < self.acted[1]:
            return self.acted[0]
        return None

    def acknowledge(self, now_s: float) -> None:
        """The person just finished speaking: a small nod at once, before any words come."""
        self._plan_action("nod", None, now_s)

    def ask(self, action: str, say: str, reason: str, kind: str, now_s: float) -> None:
        """Speaks up on its own (a check-in): a question plus matching body language."""
        self.emotions["curiosity"] = min(1.0, self.emotions["curiosity"] + 0.15)
        if kind in ("sad", "frowning"):
            self.emotions["empathy"] = min(1.0, self.emotions["empathy"] + 0.1)
        # Check-ins have their own cooldowns; the words must not be lost because the same
        # body movement was used a moment ago.
        self._plan_action(action, say, now_s, kind, cooldown=False)
        self.reason = reason

    def on_meaning(self, a: SemanticAppraisal, now_s: float) -> None:
        """Reacts to what the user *said*. The appraisal is evidence, not a command: the
        engine's own table decides the effect, and each step is capped."""
        weight = max(0.2, min(1.0, a.intensity)) * (0.8 if a.source == "lexicon" else 1.0)
        low, happy = a.intent in _LOW_MEANINGS, a.intent in _HAPPY_MEANINGS
        for emo, amount in MEANING_APPRAISAL.get(a.intent, {}).items():
            amount *= role_gain(self.profile, low, happy, emo) if amount > 0 else 1.0
            step = max(-MEANING_MAX_STEP, min(MEANING_MAX_STEP, amount * weight))
            self.emotions[emo] = max(0.0, min(1.0, self.emotions[emo] + step))
        if a.intent in MEANING_REASONS:
            self.reason = MEANING_REASONS[a.intent]
        # The body answers the meaning too (silently: the reply carries the words).
        action = MEANING_GESTURES.get(a.intent)
        if action and (a.intensity >= 0.45 or a.intent in ("question", "gratitude")):
            self._plan_action(action, None, now_s)

    def on_gesture(self, name: str, confidence: float, now_s: float) -> str | None:
        """Reacts to a detected gesture. Returns the reason text, or None if unknown."""
        resp = GESTURE_RESPONSES.get(name)
        if resp is None:
            return None
        k = max(0.3, min(1.0, confidence))
        for emo, amount in resp["impulse"].items():
            self.emotions[emo] = max(0.0, min(1.0, self.emotions[emo] + amount * k))
        say = self._rng.choice(resp["say"]) if resp["say"] else None
        self._plan_action(resp["action"], say, now_s, name)
        self.reason = resp["reason"]
        return self.reason

    # -------------------------------------------------------------- dynamics

    def tick(
        self,
        dt: float,
        perceived: ExpressionEstimate | None,
        now_s: float,
        voice: VoiceEstimate | None = None,
    ) -> AIState:
        dt = max(1e-3, min(0.5, dt))
        target = self._targets()
        reason = self._appraise(perceived, voice, target, now_s)
        self._listen(voice, now_s)

        for e in AI_EMOTIONS:
            cur = self.emotions[e]
            if target[e] > cur:
                tau = RISE_TAU[e]
            elif e in ("sadness", "empathy") and self._relief >= RELIEF_EVIDENCE:
                tau = RELIEF_TAU_S
            else:
                tau = FALL_TAU[e]
            self.emotions[e] = cur + (target[e] - cur) * (1 - math.exp(-dt / tau))

        val = _valence(self.emotions)
        self.mood += (val - self.mood) * (1 - math.exp(-dt / MOOD_TAU_S))
        changed = self._update_dominant(dt)
        if reason:
            self.reason = reason
        return AIState(
            emotions={k: round(v, 3) for k, v in self.emotions.items()},
            dominant=self.dominant,
            intensity=round(self.emotions[self.dominant], 3),
            valence=round(val, 3),
            arousal=round(_arousal(self.emotions), 3),
            mood=round(self.mood, 3),
            reason=self.reason,
            changed=changed,
        )

    def _targets(self) -> dict[str, float]:
        # A positive mood lifts the resting happiness; a negative one lowers it slightly.
        t = dict(BASELINE)
        t["happiness"] += 0.15 * self.mood
        t["sadness"] += max(0.0, -0.1 * self.mood)
        p = self.profile
        t["calmness"] += p.calm
        t["empathy"] += p.warmth
        if self.care_level:
            # Sustained concern for this person: steady, tender attention (more of it from a
            # mother than from a friend), a worried edge, and no bouncy excitement.
            lv = min(3, self.care_level)
            t["empathy"] += 0.09 * lv * p.care
            t["sadness"] += 0.03 * lv * p.worry
            t["calmness"] += 0.04 * lv
            t["excitement"] -= 0.04 * lv
        return {k: max(0.0, min(1.0, v)) for k, v in t.items()}

    def _listen(self, voice: VoiceEstimate | None, now_s: float) -> None:
        speaking = voice is not None and voice.speaking
        if not speaking or voice.speech_s < LISTEN_AFTER_S:
            self._next_listen_at = 0.0
            return
        if self._next_listen_at == 0.0:
            self._next_listen_at = now_s + self._rng.uniform(*LISTEN_EVERY_S) - 1.5
        elif now_s >= self._next_listen_at:
            self._plan_action("listen", None, now_s)
            self._next_listen_at = now_s + self._rng.uniform(*LISTEN_EVERY_S)

    def _appraise(
        self,
        p: ExpressionEstimate | None,
        voice: VoiceEstimate | None,
        target: dict[str, float],
        now_s: float,
    ) -> str | None:
        present = p is not None and p.face_present
        speaking = voice is not None and voice.speaking
        if present:
            self._absent_since = None
            away_long = (
                self._last_face_seen is None
                or now_s - self._last_face_seen > ABSENCE_GREETING_S
            )
            returning = not self._face_present and away_long
            self._last_face_seen = now_s
            self._face_present = True
            if returning:
                # A greeting impulse: a little surprise and delight at seeing someone.
                self.emotions["surprise"] = min(1.0, self.emotions["surprise"] + 0.35)
                self.emotions["happiness"] = min(1.0, self.emotions["happiness"] + 0.25)
                self.emotions["curiosity"] = min(1.0, self.emotions["curiosity"] + 0.3)
                self._plan_action("namaste", GREETING, now_s, "greeting")
                return "Oh, hello! Someone's here."
        else:
            if self._absent_since is None:
                self._absent_since = now_s
            # Debounce: a brief tracking dropout (blink of the camera, slow frame, GC pause)
            # must not make the AI think the person has left.
            if self._face_present and now_s - self._absent_since >= LEAVE_DEBOUNCE_S:
                self._face_present = False
                return "Waiting for you to come back."
            if self._last_face_seen is not None and now_s - self._last_face_seen > 10:
                target["curiosity"] = 0.15
                target["calmness"] = 0.7
            if not speaking:
                return None
            # Out of view but talking: still listen and respond to the voice.

        fused = fuse(p if present else None, voice)
        self._relief = max(fused.evidence.get("smiling", 0.0), fused.evidence.get("laughing", 0.0))
        for expr, weights in APPRAISAL.items():
            evidence = fused.evidence.get(expr, 0.0)
            floor = NEGATIVE_FLOOR.get(expr)
            if floor is not None:
                evidence = max(0.0, (evidence - floor) / (1 - floor))
            if evidence <= 0.05:
                continue
            low, happy = expr in _LOW_DISPLAYS, expr in _HAPPY_DISPLAYS
            for emo, w in weights.items():
                if w > 0:
                    w *= role_gain(self.profile, low, happy, emo)
                target[emo] += w * evidence
        for e in AI_EMOTIONS:
            target[e] = max(0.0, min(1.0, target[e]))

        if fused.key is not None and fused.confidence >= 0.3:
            # Laughter is contagious: the body laughs along at once (silently; a question
            # about it may follow as a check-in). Cooldown keeps it from repeating.
            if (fused.key == "laughing" and fused.confidence >= 0.45
                    and now_s - self._last_action_at.get("laugh", -1e9) > LAUGH_ALONG_EVERY_S):
                self._plan_action("laugh", None, now_s)
            pct = round(fused.confidence * 100)
            by_voice = fused.sources.get(fused.key) == "voice"
            reason = (_VOICE_REASONS if by_voice else _FACE_REASONS)[fused.key].format(pct=pct)
            if fused.sources.get(fused.key) == "both":
                reason = reason.replace("You look", "You look and sound").replace(
                    "You appear to be", "You seem to be"
                )
            return reason
        if speaking:
            return "Listening to you."
        return "Watching attentively." if present else None

    def _update_dominant(self, dt: float) -> bool:
        def salience(e: str) -> float:
            return _salience(self.emotions, e)

        best = max(AI_EMOTIONS, key=salience)
        if best == self.dominant or salience(best) <= salience(self.dominant) + DOMINANT_MARGIN:
            self._challenger = None
            return False
        if self._challenger != best:
            self._challenger, self._challenger_for = best, 0.0
            return False
        self._challenger_for += dt
        if self._challenger_for >= DOMINANT_HOLD_S:
            self.dominant, self._challenger = best, None
            return True
        return False
