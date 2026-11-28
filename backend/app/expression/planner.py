"""Expression planner: AI emotional state ─► robot face parameters.

The frontend avatar is a dumb renderer. It springs toward these targets and adds only
autonomic motion (blinking, breathing, idle glances). All emotional decisions are made here,
so a different avatar (3D, physical robot) can consume the same parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

from app.core.protocol import BoundingBox
from app.emotion.engine import BASELINE, AIState
from app.perception.audio.prosody import VoiceEstimate
from app.perception.vision.expression import ExpressionEstimate

EMOTION_COLORS = {
    "happiness": "#facc15",
    "sadness": "#60a5fa",
    "curiosity": "#a78bfa",
    "surprise": "#f472b6",
    "excitement": "#fb923c",
    "calmness": "#34d399",
    "empathy": "#f9a8d4",
}


# Fast "reflex" layer: an immediate facial echo of the user's expression, the way people
# unconsciously mirror each other within a few hundred milliseconds. It rides on top of
# the slower emotional state. It follows the same policy as the emotions: negative
# displays are answered with concern, never mirrored as anger.
REFLEX: dict[str, dict[str, float]] = {
    # Smiles are answered with a real smile (teeth showing), laughter with laughter.
    "smiling": {"mouth_curve": 0.85, "eye_squint": 0.6, "cheek_glow": 0.4},
    "laughing": {"mouth_curve": 0.9, "laugh": 1.0, "eye_squint": 0.7, "cheek_glow": 0.5},
    "surprised": {"brow_raise": 0.9, "eye_open": 0.4, "mouth_open": 0.45, "mouth_curve": -0.15},
    # Negative displays: visible concern and sympathy (inner brows up, the mouth turns down),
    # never anger back.
    "frowning": {"brow_tilt": 0.6, "mouth_curve": -0.45, "head_tilt": 4.0},
    "sad": {"brow_tilt": 0.9, "mouth_curve": -0.7, "eye_open": -0.12, "head_tilt": 6.0},
    "fear": {"brow_tilt": 0.7, "brow_raise": 0.2, "mouth_curve": -0.3},
    "disgust": {"brow_tilt": 0.35, "mouth_curve": -0.35},
    "contempt": {"brow_tilt": 0.45, "mouth_curve": -0.3},
}

SUBTLE_BOOST = {"sad": 2.0, "fear": 1.8, "frowning": 1.5, "contempt": 1.4}
LAUGH_FLOOR = 0.3
# A little below each detection threshold: weaker negative readings are noise (a resting face
# often reads a little sad to the CNN at first) and must not make the face look sad.
NEGATIVE_FLOOR = {"sad": 0.18, "fear": 0.2, "frowning": 0.22, "disgust": 0.22, "contempt": 0.25}

# While it speaks, the face follows the feeling of the sentence (the same style the voice
# uses): smiling while saying something cheerful, concerned while comforting.
SPEECH_FACE: dict[str, dict[str, float]] = {
    "cheerful": {"mouth_curve": 0.55, "eye_squint": 0.4, "cheek_glow": 0.3, "brow_raise": 0.15},
    "warm": {"mouth_curve": 0.4, "eye_squint": 0.25},
    "gentle": {"brow_tilt": 0.55, "mouth_curve": -0.15, "head_tilt": 5.0},
    "curious": {"brow_raise": 0.35, "head_tilt": 6.0},
    "calm": {"mouth_curve": 0.15},
}


def _c(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return round(max(lo, min(hi, v)), 3)


if TYPE_CHECKING:
    from app.perception.vision.body import Posture


@dataclass
class FaceParams:
    mouth_curve: float  # -1 frown … +1 smile
    mouth_open: float  # 0..1
    brow_raise: float  # -1 lowered … +1 raised
    brow_tilt: float  # -1 angled down inward … +1 inner corners up (sad/concerned)
    eye_open: float  # 0.3..1.4 (1 = normal)
    eye_squint: float  # 0..1 happy "smiling eyes"
    head_tilt: float  # degrees
    cheek_glow: float  # 0..1
    laugh: float  # 0..1 laughter bounce
    tear: float  # 0..1
    gaze_x: float | None  # -1..1, None = idle wandering
    gaze_y: float | None
    color: str
    mode: str = "idle"  # idle | listening | thinking | speaking (conversation)
    body_lean: float = 0.0  # mirrors the user's lean: + toward them
    body_sway: float = 0.0
    blink_cue: int = 0  # increases when the user blinks (the avatar may blink along)

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def plan_face(
    state: AIState,
    user_bbox: BoundingBox | None,
    perceived: ExpressionEstimate | None = None,
    voice: VoiceEstimate | None = None,
    mode: str = "idle",
    posture: Posture | None = None,
    speech_style: str | None = None,
    blink_cue: int = 0,
    acted: str | None = None,
) -> FaceParams:
    e = state.emotions
    h, s, c = e["happiness"], e["sadness"], e["curiosity"]
    u, x, k, m = e["surprise"], e["excitement"], e["calmness"], e["empathy"]
    # Intensity above resting level; the baseline itself should look content, not grinning.
    hx = max(0.0, h - BASELINE["happiness"])
    calm_x = k - BASELINE["calmness"]
    emp_x = m - BASELINE["empathy"]
    cur_x = c - BASELINE["curiosity"]
    laugh = _c((x - 0.4) * 2.2) * _c((h - 0.45) * 3)

    gaze_x = gaze_y = None
    if user_bbox is not None:
        cx = user_bbox.x + user_bbox.w / 2
        cy = user_bbox.y + user_bbox.h / 2
        # The camera image is not mirrored, so a person on the image's left is on the
        # robot's right as seen on screen. The robot looks toward them.
        gaze_x = _c((0.5 - cx) * 2.4, -1, 1)
        gaze_y = _c((cy - 0.45) * 2.0, -1, 1)

    r: dict[str, float] = {}
    joy = 0.0  # how clearly the person smiles or laughs right now
    if perceived is not None and perceived.face_present:
        for expr, gains in REFLEX.items():
            ev = perceived.scores.get(expr, 0.0) * perceived.quality
            floor = NEGATIVE_FLOOR.get(expr)
            if floor is not None:
                ev = max(0.0, (ev - floor) / (1 - floor))
            # Sad, worried and upset faces are subtle displays (lower scores than a smile),
            # so the same evidence gets a stronger visible answer.
            ev = min(1.0, ev * SUBTLE_BOOST.get(expr, 1.0))
            if expr in ("smiling", "laughing"):
                joy = max(joy, ev)
            if expr == "laughing":
                # A broad smile also scores a little "laughing"; only a real laugh makes him
                # laugh along (his smile answers the smile).
                ev = max(0.0, (ev - LAUGH_FLOOR) / (1 - LAUGH_FLOOR))
            if ev > 0.05:
                for param, gain in gains.items():
                    r[param] = r.get(param, 0.0) + gain * ev

    if voice is not None and voice.speaking:
        # Hearing laughter makes it smile straight away, even before the face confirms it.
        ev = voice.scores.get("laughing", 0.0) * voice.confidence
        if ev > 0.05:
            for param, gain in REFLEX["laughing"].items():
                r[param] = r.get(param, 0.0) + gain * ev

    if mode == "speaking" and speech_style in SPEECH_FACE:
        for param, gain in SPEECH_FACE[speech_style].items():
            r[param] = r.get(param, 0.0) + gain

    if acted:
        # A face he was asked to make ("smile for me", "show me a sad face"): acted over
        # everything else for a few seconds; his own feelings are untouched.
        from app.expression.performances import EXPRESSIONS
        for param, gain in EXPRESSIONS.get(acted, {}).items():
            r[param] = r.get(param, 0.0) + gain
        if acted in ("smile", "laugh", "love", "proud", "shy"):
            joy = max(joy, 0.8)  # relaxes any concern in the brows, like a real smile

    # Conversational body language: attentive while you talk, eyes drift away while it
    # thinks (people look away to think), and back to you when it speaks.
    if mode == "listening":
        r["brow_raise"] = r.get("brow_raise", 0.0) + 0.12
        r["head_tilt"] = r.get("head_tilt", 0.0) + 3.0
    elif mode == "thinking":
        r["brow_raise"] = r.get("brow_raise", 0.0) - 0.08
        r["mouth_curve"] = r.get("mouth_curve", 0.0) - 0.08
        r["head_tilt"] = r.get("head_tilt", 0.0) - 4.0

    def rf(name: str) -> float:
        return r.get(name, 0.0)

    # Concern (inner brows up) from the slower emotional state, relaxed at once when the
    # person smiles: a smile under worried brows reads as pained, not happy.
    brow_tilt = 1.1 * s + 0.75 * emp_x - 0.2 * hx + rf("brow_tilt")
    if brow_tilt > 0 and joy > 0.05:
        brow_tilt *= 1 - 0.85 * min(1.0, joy / 0.6)

    return FaceParams(
        # Surprise flattens the smile (the open mouth becomes an "o").
        mouth_curve=_c(
            0.25 + 1.3 * hx + 0.3 * x - 1.3 * s - 0.25 * m * (1 - hx) - 0.4 * u
            + rf("mouth_curve"),
            -1,
            1,
        ),
        mouth_open=_c(0.75 * laugh + 0.7 * u + 0.1 * x + rf("mouth_open")),
        brow_raise=_c(0.9 * u + 0.35 * c + 0.2 * hx - 0.15 * s + rf("brow_raise"), -1, 1),
        brow_tilt=_c(brow_tilt, -1, 1),
        eye_open=_c(1.0 + 0.45 * u + 0.1 * c - 0.3 * s - 0.15 * calm_x + rf("eye_open"), 0.3, 1.4),
        eye_squint=_c(1.6 * hx + 0.6 * laugh + rf("eye_squint")),
        head_tilt=round(10 * cur_x + 7 * emp_x + 3 * s + rf("head_tilt"), 2),
        cheek_glow=_c(1.4 * hx + 0.4 * x + 0.3 * emp_x + rf("cheek_glow")),
        laugh=_c(max(laugh, rf("laugh"))),
        tear=_c((s - 0.45) * 2.5),
        gaze_x=0.55 if mode == "thinking" else gaze_x,
        gaze_y=-0.5 if mode == "thinking" else gaze_y,
        color=EMOTION_COLORS.get(state.dominant, "#7c8cff"),
        mode=mode,
        # Rapport: lean in when they lean in (gently, never the full amount).
        body_lean=_c(0.6 * posture.lean, -0.6, 0.6) if posture and posture.present else 0.0,
        body_sway=_c(0.5 * posture.sway, -0.5, 0.5) if posture and posture.present else 0.0,
        blink_cue=blink_cue,
    )
