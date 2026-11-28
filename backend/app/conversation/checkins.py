"""Proactive check-ins: the AI starts a conversation when it notices something.

Rule-based on purpose (no language model needed): a held expression, looking away, or a
long quiet moment leads to a short, kind question, the way a friend would ask "what
happened?". Phase 5 adds listening, so the answer can be heard and replied to.

Anti-nagging and turn-taking rules:
- each expression asks at most once per episode (it must end before it can ask again),
- every kind of question has its own cooldown,
- nothing is asked while the AI itself is talking, and only a short, natural pause after it
  stops (sadness and worry: QUICK_GAP_S, the rest: GLOBAL_GAP_S): a sad face shown right after
  he finished a sentence still gets a gentle question within a couple of seconds,
- nothing is asked while you are talking; questions about your *voice* come after you
  pause, the way a person waits for you to finish.

Care escalation (see emotion/care.py): if the person still looks or sounds low well after the
first question, the AI follows up once in a different way (presence and comfort, rest, health,
company), never repeating itself; explicit crisis or emergency words get an immediate, calm
safety response.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from app.emotion.care import CareState
from app.perception.audio.prosody import VoiceEstimate
from app.perception.vision.expression import ExpressionEstimate


@dataclass(frozen=True)
class CheckIn:
    kind: str
    say: str
    action: str  # body language that goes with the words
    reason: str  # shown in the dashboard: why the AI asked
    # In a call: what the face changed from, and when, for the voice ("their face changed
    # suddenly from smiling to sad, while you were talking").
    detail: str = ""


@dataclass(frozen=True)
class _Rule:
    hold_s: float
    min_confidence: float
    phrases: tuple[str, ...]
    action: str
    cooldown_s: float
    reason: str


EXPRESSION_RULES: dict[str, _Rule] = {
    "surprised": _Rule(0.5, 0.45, ("Whoa! What happened?", "Oh! What was that?"),
                       "open_arms", 25.0, "You looked surprised, so I asked."),
    "laughing": _Rule(1.0, 0.45, ("Haha! What's so funny? Tell me!",
                                  "Your laugh is contagious! Is there some good news?",
                                  "Haha, you look so happy! What happened?"),
                      "laugh", 30.0, "You were laughing, so I laughed and asked why."),
    # A person notices a sad face within a second or two, so the question comes quickly.
    "sad": _Rule(1.2, 0.3, ("Hey{a}… you look a little sad. Do you want to talk about it?",
                            "Hey{a}, is everything okay? You look a bit down. I'm here for you.",
                            "Oh{a}, you seem sad. What happened? Take your time, I'm listening."),
                 "comfort", 40.0, "You looked down, so I checked in."),
    "frowning": _Rule(2.5, 0.4, ("You look upset. Did I do something wrong? I'm listening.",
                                 "Something on your mind? I'm listening."),
                      "calm_down", 60.0, "You looked upset, so I asked gently."),
    "fear": _Rule(1.2, 0.4, ("You look worried{a}. Is everything okay?",
                             "Hey{a}, it's okay. What's worrying you?"),
                  "comfort", 45.0, "You looked worried, so I checked on you."),
    "disgust": _Rule(1.5, 0.5, ("Ew, what was that? Something you don't like?",),
                     "tilt", 60.0, "You looked put off, so I asked."),
}

LOOK_AWAY = _Rule(2.0, 0.0, ("What are you looking at?", "Is something over there?"),
                  "tilt", 45.0, "You looked away, so I got curious.")
LOOK_AWAY_ENTER_DEG = 30.0
LOOK_AWAY_EXIT_DEG = 20.0

QUIET = _Rule(45.0, 0.0, ("Do you want to say something? I'm here.",
                          "I'm here if you want to talk."),
              "nod", 180.0, "It was quiet for a while, so I offered to talk.")

# Tone of voice, asked about once the person pauses (they can't be heard as words yet).
VOICE_RULES: dict[str, _Rule] = {
    "agitated": _Rule(1.5, 0.35, ("You sound upset. I'm listening.",
                                  "I can hear something's wrong. Take your time."),
                      "tilt", 45.0, "You sounded upset, so I gently checked in."),
    "soft": _Rule(3.0, 0.35, ("You sound a little down. Do you want to talk about it?",
                              "You sound tired. I'm here with you."),
                  "tilt", 90.0, "You sounded down, so I checked in."),
}
# A turn ends after this much silence; shorter pauses (between sentences, a breath, slow
# sad speech) belong to the same turn.
PAUSE_S = 1.2

GLOBAL_GAP_S = 10.0
# Sadness and worry don't wait the full gap: a short, natural pause after the AI stops talking.
QUICK_GAP_S = 2.5
QUICK_KINDS = frozenset({"sad", "fear", "care_comfort", "care_company", "care_rest", "care_health",
                         "care_safety", "care_danger", "care_health_urgent"})

# Follow-ups when the care analysis says the person is still low (level 2) or in danger
# (level 3). Each fires once per episode of concern; the urgent ones have no cooldown beyond it.
CARE_RULES: dict[str, _Rule] = {
    "care_comfort": _Rule(0.0, 0.0, ("I'm right here with you{a}. You don't have to explain anything. "
                                     "Do you want to talk, or shall I just keep you company?",),
                          "comfort", 120.0, "You still seemed low, so I stayed close and offered comfort."),
    "care_company": _Rule(0.0, 0.0, ("Come{a}, talk to me for a bit. How has your day been?",),
                          "comfort", 150.0, "You seemed a little lonely, so I kept you company."),
    "care_rest": _Rule(0.0, 0.0, ("You look tired{a}. How about a little break and some water?",),
                       "comfort", 150.0, "You looked tired, so I suggested a break."),
    "care_health": _Rule(0.0, 0.0, ("Are you feeling okay{a}? Any pain or dizziness? Have you eaten "
                                    "and taken your medicines?",),
                         "comfort", 150.0, "You might not be feeling well, so I asked about your health."),
    "care_safety": _Rule(0.0, 0.0, ("I'm really glad you told me{a}. You matter so much. Please reach "
                                    "someone right now: call Tele-MANAS on 14416, free and anytime, or "
                                    "112 if you're in danger. I'm right here with you.",),
                         "comfort", 0.0, "What you said worried me, so I shared where to get help now."),
    "care_health_urgent": _Rule(0.0, 0.0, ("That sounds serious{a}. Please call 112 or someone at home "
                                           "right now. Is anyone with you?",),
                                "comfort", 0.0, "That sounded like a health emergency, so I asked you to get help."),
    "care_danger": _Rule(0.0, 0.0, ("I'm so glad you told me{a}. Please go to your parents or a teacher "
                                    "you trust right now and tell them. If you're in danger, call 112.",),
                         "comfort", 0.0, "You might not be safe, so I asked you to tell a trusted grown-up."),
}
URGENT_KINDS = {"crisis": "care_safety", "health": "care_health_urgent", "danger": "care_danger"}
FOLLOW_UP_AFTER_S = 25.0  # a level-2 follow-up comes at least this long after the first question

# An expression builds up "evidence" while it shows (as the label, or as a clear score just
# below it) and loses it slowly when it doesn't. Real sad faces flicker between "sad" and
# "neutral"; a short flicker must not restart the clock, or the question never comes.
LEAN = {"sad": 0.2, "fear": 0.25, "frowning": 0.28, "laughing": 0.3, "surprised": 0.3,
        "disgust": 0.3}
EVIDENCE_DECAY = 0.5  # evidence lost per second while the expression is absent

# In a live call (OpenAI Realtime) the browser decides when a notice is spoken: at once if the
# call is quiet, else with the very next reply, and never over the user. So a sudden change of
# expression is passed on at once, even while someone talks, instead of waiting for a quiet
# 10 s that never comes in a conversation (by then the surprise was long over). Faster holds,
# and while the user talks only the expression itself counts (not a score just below it:
# speaking moves the brows and mouth).
CALL_HOLD_S = {"surprised": 0.35, "laughing": 0.6, "sad": 0.9, "fear": 0.8, "frowning": 1.5,
               "disgust": 1.2}
CALL_MIN_GAP_S = 6.0  # between two noticed changes, so it never feels like being watched
SETTLED_S = 1.2  # an expression shown this long is "how they looked" before a change
_SHOWN = {"neutral": "relaxed", "smiling": "smiling", "laughing": "laughing",
          "surprised": "surprised", "sad": "sad", "frowning": "upset", "fear": "worried",
          "disgust": "put off", "contempt": "unconvinced"}


@dataclass
class CheckInPolicy:
    global_gap_s: float = GLOBAL_GAP_S
    rng: random.Random = field(default_factory=random.Random)
    _last_activity: float = -1e9
    _last_fired: dict[str, float] = field(default_factory=dict)
    _episode_fired: set[str] = field(default_factory=set)
    _away_since: float | None = None
    _present_since: float | None = None
    _speech_until: float = -1e9
    _last_user_speech: float = -1e9
    # Tone accumulated over the current turn (seconds per tone), across short pauses.
    _turn_tone_s: dict[str, float] = field(default_factory=dict)
    _turn_conf: float = 0.0
    _turn_upbeat: bool = False
    _last_voice_update: float | None = None
    _evidence: dict[str, float] = field(default_factory=dict)
    _last_face_update: float | None = None
    # How the AI addresses this person in its own phrases (", beta", ", Papa"), from the bond.
    address: str = ""
    _ai_speaking: bool = False
    _ai_quiet_at: float = -1e9
    _care_level: int = 0
    _care_fired: set[str] = field(default_factory=set)  # care follow-ups asked this episode
    _asked_low_at: float = -1e9  # the last question about looking low (sad, fear, care)
    # The expression they settled into, and the one showing now (for "changed from … to …").
    _settled: str = "neutral"
    _label: str = "neutral"
    _label_since: float = 0.0
    _call_noticed_at: float = -1e9

    def note_activity(self, now_s: float) -> None:
        """Any AI speech, gesture reply or greeting: wait before asking anything."""
        self._last_activity = now_s

    def note_ai_speaking(self, speaking: bool, now_s: float) -> None:
        """The AI's voice started or stopped. The pause before a check-in counts from when it
        stopped, not from when it started (a long sentence must not eat the whole gap)."""
        if self._ai_speaking and not speaking:
            self._ai_quiet_at = now_s
        if speaking:
            self._last_activity = now_s
        self._ai_speaking = speaking

    def _gap_ok(self, kind: str, now_s: float) -> bool:
        """Is it a natural moment to speak up? Never while the AI talks; for sadness and worry,
        a short pause after its voice stopped; for anything else, the full gap."""
        if self._ai_speaking:
            return False
        if kind in QUICK_KINDS:
            return now_s - max(self._ai_quiet_at, self._last_activity) >= QUICK_GAP_S
        return now_s - max(self._ai_quiet_at, self._last_activity) >= self.global_gap_s

    def _ready(self, kind: str, rule: _Rule, now_s: float) -> bool:
        return (
            kind not in self._episode_fired
            and now_s - self._last_fired.get(kind, -1e9) >= rule.cooldown_s
        )

    def _fire(self, kind: str, rule: _Rule, now_s: float) -> CheckIn:
        self._episode_fired.add(kind)
        self._last_fired[kind] = now_s
        self._last_activity = now_s
        if kind in QUICK_KINDS:
            self._asked_low_at = now_s
        a = f", {self.address}" if self.address else ""
        return CheckIn(kind, self.rng.choice(rule.phrases).replace("{a}", a), rule.action, rule.reason)

    def _care(self, care: CareState | None, now_s: float) -> CheckIn | None:
        """Escalation from the care analysis (see the module docstring)."""
        level = care.level if care else 0
        if level == 0 and self._care_level > 0:
            self._care_fired.clear()  # the episode of concern is over
        self._care_level = level
        if care is None or level < 2:
            return None
        if level == 3 and care.urgent_kind:
            kind = URGENT_KINDS.get(care.urgent_kind, "care_safety")
            if kind not in self._care_fired and not self._ai_speaking:
                self._care_fired.add(kind)
                return self._fire(kind, CARE_RULES[kind], now_s)
            return None
        kind = f"care_{care.need or 'comfort'}"
        rule = CARE_RULES.get(kind)
        if (rule is None or kind in self._care_fired or self._care_fired & {"care_comfort", "care_company",
                                                                            "care_rest", "care_health"}
                or now_s - self._asked_low_at < FOLLOW_UP_AFTER_S
                or now_s - self._last_fired.get(kind, -1e9) < rule.cooldown_s
                or not self._gap_ok(kind, now_s)):
            return None
        self._care_fired.add(kind)
        return self._fire(kind, rule, now_s)

    def _update_evidence(self, est: ExpressionEstimate, now_s: float, talking: bool = False) -> None:
        """Evidence per expression. An episode ends once its evidence has drained away; the
        same feeling can then be asked about again later (after its cooldown)."""
        dt = 0.0 if self._last_face_update is None else min(0.5, now_s - self._last_face_update)
        self._last_face_update = now_s
        for kind in EXPRESSION_RULES:
            shows = est.face_present and (
                est.dominant == kind or (not talking and est.scores.get(kind, 0.0) >= LEAN.get(kind, 0.3)))
            ev = self._evidence.get(kind, 0.0)
            ev = ev + dt if shows else max(0.0, ev - EVIDENCE_DECAY * dt)
            self._evidence[kind] = ev
            if ev == 0.0:
                self._episode_fired.discard(kind)

    def _track_voice(self, voice: VoiceEstimate | None, face_valence: float, now_s: float) -> bool:
        """Accumulates the tone of the current turn. Returns True while the user talks."""
        dt = 0.0 if self._last_voice_update is None else min(0.2, now_s - self._last_voice_update)
        self._last_voice_update = now_s
        if voice is None or not voice.speaking:
            return False
        self._speech_until = now_s + PAUSE_S
        self._last_user_speech = now_s
        if voice.dominant in VOICE_RULES:
            tone = voice.dominant
            self._turn_tone_s[tone] = self._turn_tone_s.get(tone, 0.0) + dt
            self._turn_conf = max(self._turn_conf, voice.confidence)
            # A raised voice with a happy face is excitement, not upset.
            self._turn_upbeat = self._turn_upbeat or face_valence > 0.3
        return True

    def _after_utterance(self, now_s: float) -> CheckIn | None:
        tones, conf, upbeat = self._turn_tone_s, self._turn_conf, self._turn_upbeat
        self._turn_tone_s, self._turn_conf, self._turn_upbeat = {}, 0.0, False
        if not tones:
            return None
        tone = max(tones, key=lambda k: tones[k])
        rule = VOICE_RULES[tone]
        if tone == "agitated" and upbeat:
            return None
        kind = f"voice_{tone}"
        if (
            tones[tone] >= rule.hold_s
            and conf >= rule.min_confidence
            and self._ready(kind, rule, now_s)
        ):
            ci = self._fire(kind, rule, now_s)
            self._episode_fired.discard(kind)  # voice episodes end with the turn
            return ci
        return None

    def _track_label(self, est: ExpressionEstimate, now_s: float) -> None:
        label = est.dominant if est.face_present and est.confidence >= 0.35 else "neutral"
        if label != self._label:
            if now_s - self._label_since >= SETTLED_S:
                self._settled = self._label
            self._label, self._label_since = label, now_s

    def _call_change(self, est: ExpressionEstimate, now_s: float, talking: bool,
                     ai_talking: bool) -> CheckIn | None:
        """A live call: a sudden change of expression, passed on at once (see CALL_HOLD_S)."""
        if not est.face_present or now_s - self._call_noticed_at < CALL_MIN_GAP_S:
            return None
        due = [k for k, r in EXPRESSION_RULES.items()
               if self._evidence.get(k, 0.0) >= CALL_HOLD_S.get(k, r.hold_s)
               and est.confidence >= r.min_confidence + (0.1 if talking else 0.0)
               and (est.dominant == k or not talking) and self._ready(k, r, now_s)]
        if not due:
            return None
        kind = max(due, key=lambda k: (k == est.dominant, self._evidence[k]))
        ci = self._fire(kind, EXPRESSION_RULES[kind], now_s)
        self._call_noticed_at = now_s
        before = self._settled if self._settled != kind else "neutral"
        who = (" while you were talking" if ai_talking else " while they were talking" if talking
               else "")
        detail = (f"Their face changed suddenly from {_SHOWN.get(before, before)} to "
                  f"{_SHOWN.get(kind, kind)} just now{who}. If it fits what was just said, connect "
                  f"it (did something you said surprise or upset them?); otherwise simply ask.")
        return CheckIn(ci.kind, ci.say, ci.action, ci.reason, detail)

    def update(
        self,
        est: ExpressionEstimate,
        yaw: float | None,
        now_s: float,
        voice: VoiceEstimate | None = None,
        conversation_active: bool = False,
        care: CareState | None = None,
        live_call: bool = False,
        ai_talking: bool = False,
    ) -> CheckIn | None:
        """`live_call`: an OpenAI Realtime call is on (the browser times what is said)."""
        talking = self._track_voice(voice, est.valence if est.face_present else 0.0, now_s)
        self._track_label(est, now_s)
        if care is not None and care.level == 3 and care.urgent_kind:
            # Explicit danger words: answered as soon as the AI isn't mid-sentence (the person
            # has just said it, so they've finished their thought).
            urgent = self._care(care, now_s)
            if urgent:
                return urgent
        if conversation_active:
            # The conversation answers what was said (and how), so no separate tone check-ins.
            self._turn_tone_s.clear()
        if live_call:
            self._update_evidence(est, now_s, talking)
            return self._call_change(est, now_s, talking, ai_talking) or (
                None if talking or now_s < self._speech_until else self._care(care, now_s))
        if talking or now_s < self._speech_until:
            return None  # never interrupt; wait for the pause
        if self._turn_tone_s and now_s - self._last_activity >= self.global_gap_s:
            ci = self._after_utterance(now_s)
            if ci:
                return ci
        elif self._turn_tone_s:
            self._after_utterance(-1e9)  # within the gap after other speech: let it go
        if not est.face_present:
            self._away_since = None
            self._present_since = None
            self._episode_fired.discard("look_away")
            return self._care(care, now_s)  # words and voice can still show they need care
        if self._present_since is None:
            self._present_since = now_s

        self._update_evidence(est, now_s)

        # Looking away (with hysteresis so a borderline angle doesn't flicker).
        if yaw is not None and abs(yaw) >= LOOK_AWAY_ENTER_DEG:
            if self._away_since is None:
                self._away_since = now_s
        elif yaw is None or abs(yaw) < LOOK_AWAY_EXIT_DEG:
            self._away_since = None
            self._episode_fired.discard("look_away")

        due = [k for k, r in EXPRESSION_RULES.items()
               if self._evidence.get(k, 0.0) >= r.hold_s and est.confidence >= r.min_confidence
               and self._ready(k, r, now_s) and self._gap_ok(k, now_s)]
        if due:
            kind = max(due, key=lambda k: (k == est.dominant, self._evidence[k]))
            return self._fire(kind, EXPRESSION_RULES[kind], now_s)

        follow = self._care(care, now_s)
        if follow:
            return follow

        if now_s - self._last_activity < self.global_gap_s or self._ai_speaking:
            return None

        if (
            self._away_since is not None
            and now_s - self._away_since >= LOOK_AWAY.hold_s
            and self._ready("look_away", LOOK_AWAY, now_s)
        ):
            return self._fire("look_away", LOOK_AWAY, now_s)

        quiet_for = now_s - max(self._last_activity, self._present_since, self._last_user_speech)
        if (
            not conversation_active
            and est.dominant == "neutral"
            and quiet_for >= QUIET.hold_s
            and now_s - self._last_fired.get("quiet", -1e9) >= QUIET.cooldown_s
        ):
            self._last_fired["quiet"] = now_s
            self._last_activity = now_s
            return CheckIn("quiet", self.rng.choice(QUIET.phrases), QUIET.action, QUIET.reason)
        return None
