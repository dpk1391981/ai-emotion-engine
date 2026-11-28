"""Facial expression estimation: a deep-learning CNN fused with FACS movement rules.

    face snapshot ─► EmotionNet CNN (8 categories) ─► excess over YOUR neutral face ──┐
    blendshapes ─► AdaptiveBaseline (per-person neutral) ─► FACS rule model ───────────┤
                         quality-weighted fusion (CNN 65 %, rules 35 %) ◄──────────────┘
    ─► temporal smoothing ─► dominant label with hysteresis ─► ExpressionEstimate

The two sources fail differently (the CNN sees texture such as wrinkles and teeth; the
rules see precise muscle movements), so each covers the other's blind spots. Everything
here describes *visible expression*: "appears to be smiling", never what the person feels.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from app.perception.vision.emotion_cnn import CnnEmotion

# The 7 basic expression displays (Ekman) plus laughing. "frowning" is the anger display.
EXPRESSIONS: tuple[str, ...] = (
    "smiling", "laughing", "surprised", "frowning", "sad", "fear", "disgust", "contempt",
)
# How the CNN's categories map onto ours (happiness splits into smiling / laughing).
_CNN_TO_KEY = {"anger": "frowning", "sadness": "sad", "surprise": "surprised",
               "fear": "fear", "disgust": "disgust", "contempt": "contempt"}
CNN_WEIGHT = 0.65
# A CNN reading is a snapshot: as it ages, the live movement rules take over, so a new smile
# shows at once instead of waiting for the next snapshot.
CNN_FRESH_S = 0.3
CNN_FADE_S = 0.8
# A CNN that sees "neutral" must not erase clear muscle movement: subtle sadness or worry is
# often below what the CNN reports, while the rules see the lip corners drop. The fused score
# never falls below this share of the rule score.
RULE_FLOOR = 0.75
# Per expression, where the rules alone are known to be unreliable on real faces: MediaPipe's
# browDown barely moves on angry faces (median 0.00 on real AffectNet anger photos) but varies
# a lot between relaxed faces and while people talk or concentrate. A frown needs the CNN too.
# Measured (209 real faces): brow weight 1.7 -> 0.8 and floor 0.75 -> 0.4 cut false "frowning"
# from 21 to 9 and raised neutral faces read as neutral from 50 % to 67 % (anger recall 57 % ->
# 47 %: a missed frown is far better than a worried AI human answering a frown nobody made).
RULE_FLOOR_FOR = {"frowning": 0.4}
FROWN_BROW_W = 0.8
# Speaking moves the brows, lips and jaw: while the mic hears ordinary speech, displays that
# speech imitates need clearer evidence (smiles still count).
TALKING_DAMP = {"frowning": 0.65, "surprised": 0.65, "fear": 0.65, "disgust": 0.65,
                "contempt": 0.65, "sad": 0.8}
# Sad and worried faces are low-intensity displays, so they need less to count.
THRESHOLDS = {"sad": 0.26, "fear": 0.3, "contempt": 0.4}
NEUTRAL = "neutral"
SMOOTH_TAU = {"sad": 0.35, "fear": 0.25}
AUTO_NEUTRAL_AFTER_S = 6.0  # calm seconds before the learned resting face is used
AUTO_NEUTRAL_FAST_TAU_S = 2.0
AUTO_NEUTRAL_SLOW_TAU_S = 120.0
AUTO_BIAS_CLASSES = frozenset({"anger", "sadness", "contempt", "disgust", "fear"})
AUTO_NEUTRAL_CAP = 0.6
# The resting face is learned only while every movement rule is below this. (Movement, not the
# fused label: a CNN that reads a resting face as "sad" must not stop the face being learned.)
CALM_BELOW = 0.3
# Until the CNN's view of this resting face is learned, a negative reading with no supporting
# movement counts for this much: many resting faces read "sad" or "stern" to a CNN at first.
UNLEARNED_NEGATIVE = 0.5
# ...and with no facial movement behind it, only this share of that (a real user's relaxed face
# read 0.85-0.95 "sad" in the first seconds after the camera started).
UNLEARNED_STILL = 0.5

# A face profile ("Teach Arjun my face") multiplies each display by a per-person gain. Measured
# on a real user's sessions: a profile fitted from a faint acted frown had a frowning gain of
# 3.0, which turned ordinary brow movement while talking (rule score ~0.12) into "frowning"
# (24 of 32 frowning frames had no anger in the CNN at all). So a gain:
# - never amplifies the noise floor (scores below GAIN_DEADZONE stay as they are),
# - is capped per display (a weak expression is helped, never invented),
# - only amplifies a negative display (frown, sad, fear…) that the CNN at least weakly sees.
GAIN_DEADZONE = 0.12
GAIN_CAP = {"frowning": 1.4, "sad": 1.5, "fear": 1.4, "disgust": 1.3, "contempt": 1.3,
            "surprised": 1.4, "smiling": 1.7, "laughing": 1.8}
NEGATIVE_DISPLAYS = frozenset({"frowning", "sad", "fear", "disgust", "contempt"})
CNN_SUPPORT_MIN = 0.1  # the CNN's (rest-relative) reading needed before a negative gain applies
# A saved face profile was learned in another session (other light, camera, distance). Its
# resting face is a prior: once today's resting face has been seen calm for a while, the two are
# blended, up to this share for today's (it read "sad 0.40" at rest when today's face read 0.05).
PROFILE_ADAPT_MAX = 0.75
PROFILE_ADAPT_S = 45.0  # calm seconds for today's resting face to reach that share


def apply_gain(v: float, gain: float, key: str, cnn_support: float | None) -> float:
    """A per-person gain on one display score (see GAIN_DEADZONE above)."""
    g = min(gain, GAIN_CAP.get(key, 1.5))
    if g <= 1.0:
        return _sat(v * g)
    if key in NEGATIVE_DISPLAYS and cnn_support is not None and cnn_support < CNN_SUPPORT_MIN:
        return v
    if v <= GAIN_DEADZONE:
        return v
    return _sat(GAIN_DEADZONE + (v - GAIN_DEADZONE) * g)


# Gaze blendshapes describe where the eyes look, not expression, so they never enter the
# baseline or the model.
_IGNORED_PREFIXES = ("eyeLook", "_neutral")


def _sat(v: float) -> float:
    return 0.0 if v <= 0 else 1.0 if v >= 1 else v


# A face's rise in a display, relative to how it reads at rest, as a change in odds: a face that
# already reads 0.35 "sad" at rest shows real sadness at ~0.6, only +0.25 but almost 3x the odds.
# (Measured on a real user whose relaxed face read 0.30-0.45 sad and whose sad face 0.6-0.78.)
ODDS_FULL = math.log(8.0)  # this rise in odds (x8) counts as a full display
ODDS_REF_FLOOR = 0.2  # rest levels below this are treated as this (no runaway ratios near zero)
USE_ODDS = True
# A resting face does not give the CNN one steady reading: it wanders. Measured on a real user's
# 24 sessions (calm frames, no movement against their own resting face): P(sadness) moved by
# 1.0-1.3 in log-odds (often 0.45 to 0.85 within seconds; up to 1.7 in some sessions). Counted
# from the average, every upward wander looked like sadness: 818 of 1046 replayed "sad" labels had
# no facial movement at all, and the AI human answered them with worried brows. So once this
# face's resting wander is learned (in standard deviations, from the same calm moments as its
# average), a negative CNN reading with no movement behind it counts only beyond that wander;
# with clear movement (MOVEMENT_SUPPORT_FULL) it counts as before.
# Measured (tools/trace_replay on that user's 47 sessions; tools/face_eval on 209 real photos):
# negative labels without movement 999 -> 395, movement-backed "sad" 228 -> 220; photos: neutral
# faces read as neutral 63 % -> 70 %, mean accuracy 69.3 % -> 65.4 % (anger, fear and disgust on
# a stranger's photo, where the CNN is all there is, are missed a little more often).
SPREAD_PRIOR = 1.0  # log-odds SD of a typical resting face (that user's median, 1.05)
SPREAD_MIN = 0.6  # a very still face still wanders this much (no hair-trigger on steady faces)
SPREAD_MAX = 2.0
Z_ONSET = 1.25  # within this many SD is how this face rests...
Z_SPAN = 1.5  # ...and the display is full this far beyond it
SPREAD_TAU_S = 8.0  # the wander is averaged over at least this long
MOVEMENT_SUPPORT_FULL = 0.15  # a movement-rule score at which the CNN counts in full again
# Movements one display shares with another: a fearful face raises the brows and widens the eyes
# like a surprised one (AU1+AU2+AU5; fear adds AU4 and AU20), so that movement backs a CNN "fear".
SHARED_MOVEMENT: dict[str, tuple[str, ...]] = {"fear": ("surprised",)}
SURPRISE_STILL = 0.5  # a CNN "surprise" with no brow raise, wide eyes or jaw drop counts this much
_LOGIT_CLIP = 5.0


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return max(-_LOGIT_CLIP, min(_LOGIT_CLIP, math.log(p / (1 - p))))


def _rise(v: float, n: float, spread: float | None = None) -> float:
    """How much more of a display the face shows than at rest (0..1).

    Without `spread`: the larger of the plain rise and the rise in odds. With `spread` (this
    face's resting wander in log-odds): only the part of the rise beyond its normal wander."""
    sub = max(0.0, v - n) / max(0.05, 1.0 - n)
    if not USE_ODDS:
        return sub
    nf = max(n, ODDS_REF_FLOOR)
    if v <= nf:
        return sub if spread is None else 0.0
    odds = (min(v, 0.999) / (1 - min(v, 0.999))) / (nf / (1 - nf))
    if spread is None:
        return max(sub, min(1.0, math.log(odds) / ODDS_FULL))
    z = math.log(odds) / min(SPREAD_MAX, max(SPREAD_MIN, spread))
    return _sat((z - Z_ONSET) / Z_SPAN)


def movement_support(rules: Mapping[str, float] | None, key: str) -> float:
    """How clearly the face's own movement backs a display (0..1, see MOVEMENT_SUPPORT_FULL)."""
    if not rules:
        return 0.0
    v = max([rules.get(key, 0.0)] + [rules.get(k, 0.0) for k in SHARED_MOVEMENT.get(key, ())])
    return _sat(v / MOVEMENT_SUPPORT_FULL)


def cnn_display(probs: Mapping[str, float], neutral: Mapping[str, float] | None,
                laugh_share: float, spread: Mapping[str, float] | None = None) -> dict[str, float]:
    """CNN probabilities as display strengths. With a neutral reference (this person's
    resting face), each category counts only by how much more of it the face shows; with
    `spread` (its resting wander per category), only by how far it goes beyond that wander."""
    if neutral:
        probs = {k: (_rise(v, neutral[k], spread.get(k) if spread else None) if k in neutral else v)
                 for k, v in probs.items()}
    out = {key: probs.get(cls, 0.0) for cls, key in _CNN_TO_KEY.items()}
    happy = probs.get("happiness", 0.0)
    out["smiling"] = happy * (1 - laugh_share)
    out["laughing"] = happy * laugh_share
    return out


_POSITIVE = ("smiling", "laughing")
# Displays that also open the mouth without any happiness: crying, snarling, gasping.
_NOT_HAPPY = ("frowning", "sad", "fear", "disgust", "contempt", "surprised")


def fuse(rules: Mapping[str, float], cnn: Mapping[str, float] | None, w: float) -> dict[str, float]:
    """CNN and FACS rules combined; a "neutral" CNN never erases clear muscle movement.

    One exception: an open mouth looks alike to the movement rules whether a person laughs,
    cries, snarls or gasps. When the CNN (which sees the whole face) is confident the display
    is something else and sees no happiness at all, a smile or laugh from the rules alone is vetoed
    (checked on real crying and angry faces that the rules alone read as laughing)."""
    if cnn is None:
        return {k: rules.get(k, 0.0) for k in EXPRESSIONS}
    pos = sum(cnn.get(k, 0.0) for k in _POSITIVE)
    neg = sum(cnn.get(k, 0.0) for k in _NOT_HAPPY)
    veto = _sat((neg - 0.35) / 0.35) * (1 - _sat(pos / 0.25)) * _sat(w / CNN_WEIGHT)
    out: dict[str, float] = {}
    for k in EXPRESSIONS:
        r = rules.get(k, 0.0)
        if k in _POSITIVE and veto > 0:
            r *= 1 - 0.8 * veto
        out[k] = max(w * cnn.get(k, 0.0) + (1 - w) * r, RULE_FLOOR_FOR.get(k, RULE_FLOOR) * r)
    return out


def correct_with(baseline: Mapping[str, float], bs: Mapping[str, float]) -> dict[str, float]:
    """Blendshapes relative to a fixed resting face (0 = as at rest, 1 = fully moved)."""
    out: dict[str, float] = {}
    for k, v in bs.items():
        if k.startswith(_IGNORED_PREFIXES):
            continue
        b = baseline.get(k, 0.0)
        out[k] = _sat((v - b) / max(1e-3, 1 - b))
    return out


class ExpressionModel(Protocol):
    """Maps baseline-corrected blendshapes (0..1) to expression intensities (0..1)."""

    def score(self, bs: Mapping[str, float]) -> dict[str, float]: ...


class BlendshapeRuleModel:
    """FACS-inspired rules over ARKit/MediaPipe blendshapes.

    The rough Action Unit correspondences:
      smile        AU12 lip-corner puller (+ AU6 cheek raiser for a genuine smile)
      laugh        AU6 + AU12 + AU25 lips parted + AU26 jaw drop. MediaPipe's jawOpen stays
                   low (0.0-0.25) even in a big open-mouthed laugh; the opening shows mostly as
                   mouthLowerDown, so both count (checked on real laughing faces)
      surprise     AU1+AU2 brow raise + AU5 upper-lid raise + AU26
      frown/anger  AU4 brow lowerer + AU7 lid tightener + AU24 lip press
      sad          AU15 lip-corner depressor + AU1 inner brow raise (without AU2) + AU17
      fear         AU1+AU2+AU4 raised brows drawn together + AU5 + AU20 lip stretch
      disgust      AU9 nose wrinkle + AU10 upper-lip raise
      contempt     one-sided AU12/AU14 (a smirk), without a full smile

    The weights are heuristics, gathered in one place so they are easy to tune.
    """

    def score(self, bs: Mapping[str, float]) -> dict[str, float]:
        def g(name: str) -> float:
            return bs.get(name, 0.0)

        def pair(base: str) -> float:
            return (g(base + "Left") + g(base + "Right")) / 2

        smile = pair("mouthSmile")
        cheek = pair("cheekSquint")
        jaw = g("jawOpen")
        lips_apart = pair("mouthLowerDown")
        brow_down = pair("browDown")
        brow_inner = g("browInnerUp")
        brow_outer = pair("browOuterUp")
        eye_wide = pair("eyeWide")
        mouth_frown = pair("mouthFrown")
        press = pair("mouthPress")
        sneer = pair("noseSneer")
        stretch = pair("mouthStretch")
        upper_up = pair("mouthUpperUp")
        lid_tight = pair("eyeSquint")
        shrug = g("mouthShrugLower")
        smirk = max(abs(g("mouthSmileLeft") - g("mouthSmileRight")),
                    abs(g("mouthDimpleLeft") - g("mouthDimpleRight")))
        no_smile = 1 - _sat(2 * smile)

        opening = _sat(1.6 * jaw + 0.9 * lips_apart)
        laughing = _sat(2.2 * smile * opening + 0.4 * cheek * opening)
        smiling = _sat(1.4 * smile + 0.25 * cheek) * (1 - 0.6 * laughing)
        surprised = _sat(0.5 * brow_inner + 0.45 * brow_outer + 0.6 * eye_wide + 0.45 * jaw) * (
            1 - _sat(1.5 * smile)) * (1 - 0.6 * _sat(2 * stretch))
        fear = _sat(0.55 * brow_inner + 0.3 * brow_outer + 0.5 * eye_wide + 1.0 * stretch
                    + 1.2 * brow_down * brow_inner) * no_smile * _sat(3 * (stretch + eye_wide))
        anger_cues = FROWN_BROW_W * brow_down + 0.5 * lid_tight * no_smile + 0.4 * press + 0.3 * sneer
        frowning = _sat(anger_cues) * (1 - 0.8 * _sat(2 * smile)) * (1 - 0.5 * _sat(2 * brow_inner))
        inner_only = brow_inner * (1 - _sat(2 * brow_outer))  # AU1 without AU2
        sad = _sat(2.8 * mouth_frown + 1.1 * inner_only + 0.3 * press + 0.4 * shrug) * no_smile
        disgust = _sat(1.6 * sneer + 1.2 * upper_up + 0.4 * mouth_frown) * no_smile
        contempt = _sat(2.5 * smirk - 0.15) * (1 - _sat(1.2 * smile))
        return {
            "smiling": smiling,
            "laughing": laughing,
            "surprised": surprised,
            "frowning": frowning,
            "sad": sad,
            "fear": fear,
            "disgust": disgust,
            "contempt": contempt,
        }


# Blendshapes that are close to zero on virtually every resting face. Their baseline is
# capped low, so a person who starts out smiling still reads as smiling.
_LOW_REST_PREFIXES = (
    "mouthSmile", "jawOpen", "cheekSquint", "eyeWide", "browOuterUp", "mouthFrown",
    "noseSneer", "mouthStretch", "mouthUpperUp", "mouthDimple", "mouthLowerDown",
)


class AdaptiveBaseline:
    """Learns each person's resting face, so a naturally low brow does not read as a frown.

    - The update is asymmetric. The baseline falls quickly when a value drops below it (the
      face relaxed) and rises more slowly (15 s).
    - After a short warm-up it learns only while the face is calm (no movement rule above
      CALM_BELOW), so expressions are never absorbed. During a smile the eyes narrow and the
      brows dip; learning that as "rest" made the relaxed face read as raised brows and wide
      eyes ("surprised") for a minute after every smile. A warm-up spent smiling is corrected
      once the face relaxes.
    - Per-key caps come from facial anatomy. Brows, lid squint and lip press legitimately
      sit high at rest for some faces (cap 0.6). Smiles, jaw opening and wide eyes do not
      (cap 0.15), so they can never be mistaken for a resting face.
    - `calibrate()` sets the current face as neutral immediately (subject to the same caps).
    """

    def __init__(
        self,
        fall_tau_s: float = 1.5,
        rise_tau_s: float = 15.0,
        cap: float = 0.6,
        low_rest_cap: float = 0.15,
        warmup_s: float = 4.0,
        calm_fall_tau_s: float = 4.0,
    ):
        self.fall_tau = fall_tau_s
        self.rise_tau = rise_tau_s
        self.cap = cap
        self.low_rest_cap = low_rest_cap
        self.warmup_s = warmup_s
        self.calm_fall_tau = calm_fall_tau_s
        self.values: dict[str, float] = {}
        self._calibrate_next = False
        self._age = 0.0

    def calibrate(self) -> None:
        self._calibrate_next = True

    def _cap(self, key: str) -> float:
        return self.low_rest_cap if key.startswith(_LOW_REST_PREFIXES) else self.cap

    def correct(self, bs: Mapping[str, float], dt: float, calm: bool = True) -> dict[str, float]:
        """`calm`: no expression is showing (the estimator's last reading)."""
        snap = self._calibrate_next
        self._calibrate_next = False
        warm = self._age < self.warmup_s
        self._age += dt
        out: dict[str, float] = {}
        for k, v in bs.items():
            if k.startswith(_IGNORED_PREFIXES):
                continue
            cap = self._cap(k)
            b = self.values.get(k)
            if b is None or snap:
                b = min(v, cap)
            elif warm or calm:
                fall = self.fall_tau if warm else self.calm_fall_tau
                tau = fall if v < b else self.rise_tau
                b += (v - b) * (1 - math.exp(-dt / tau))
                b = min(b, cap)
            self.values[k] = b
            out[k] = _sat((v - b) / max(1e-3, 1 - b))
        return out


@dataclass
class ExpressionEstimate:
    scores: dict[str, float]
    dominant: str  # one of EXPRESSIONS or "neutral"
    intensity: float  # score of the dominant expression (1 - max score for neutral)
    confidence: float  # signal quality × temporal stability
    valence: float  # -1..1 (how positive the *display* looks)
    arousal: float  # 0..1 (how activated the display looks)
    face_present: bool = True
    quality: float = 1.0  # signal quality alone (no stability ramp); used by fast reflexes
    held_ms: float = 0.0
    changed: bool = False  # the dominant label switched on this update
    cnn: dict[str, float] | None = None  # the CNN's own 8-class reading, if it was used
    model: str = "facs"  # "cnn+facs" when the CNN contributed

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {
            "scores": {k: round(v, 3) for k, v in self.scores.items()},
            "dominant": self.dominant,
            "intensity": round(self.intensity, 3),
            "confidence": round(self.confidence, 3),
            "valence": round(self.valence, 3),
            "arousal": round(self.arousal, 3),
            "model": self.model,
        }
        if self.cnn:
            out["cnn"] = {k: round(v, 3) for k, v in self.cnn.items()}
        return out


ABSENT = ExpressionEstimate(
    scores={e: 0.0 for e in EXPRESSIONS},
    dominant=NEUTRAL,
    intensity=0.0,
    confidence=0.0,
    valence=0.0,
    arousal=0.0,
    face_present=False,
    quality=0.0,
)


@dataclass
class FacialExpressionEstimator:
    """Per-session stateful estimator (baseline, smoothing, hysteresis)."""

    model: ExpressionModel = field(default_factory=BlendshapeRuleModel)
    # Tuned for responsiveness: the One Euro filter upstream already removes jitter, so
    # this stage only needs light smoothing.
    smoothing_tau_s: float = 0.07
    activation_threshold: float = 0.35  # minimum score to leave "neutral"
    switch_margin: float = 0.08  # a challenger must beat the incumbent by this much…
    switch_hold_ms: float = 150.0  # …for this long before the label changes
    stable_after_ms: float = 300.0  # full confidence once a label has held this long

    baseline: AdaptiveBaseline = field(default_factory=AdaptiveBaseline)
    _scores: dict[str, float] = field(default_factory=lambda: {e: 0.0 for e in EXPRESSIONS})
    _last_t: float | None = None
    _dominant: str = NEUTRAL
    _dominant_since: float = 0.0
    _challenger: str | None = None
    _challenger_since: float = 0.0
    _cnn_neutral: dict[str, float] | None = None  # the CNN's reading of YOUR neutral face
    _calibrate_cnn: bool = False
    # Learned automatically from calm moments until the person calibrates (or teaches it
    # their face): fast for the first seconds, then very slowly.
    _auto_neutral: dict[str, float] | None = None
    _auto_s: float = 0.0
    # How much the CNN's reading of this resting face wanders (log-odds mean and variance per
    # negative category), learned in the same calm moments (see SPREAD_PRIOR).
    _rest_logit: dict[str, float] = field(default_factory=dict)
    _rest_var: dict[str, float] = field(default_factory=dict)
    _personal: bool = False  # neutral set by the person (button or face profile)
    _profile_ref: bool = False  # that neutral came from a saved profile (another session)
    gains: dict[str, float] = field(default_factory=dict)  # per-person expression gains
    last_rules: dict[str, float] = field(default_factory=dict)  # for the profile recorder
    last_corrected: dict[str, float] = field(default_factory=dict)  # for facial gestures
    last_cnn_live: dict[str, float] | None = None
    last_cnn_w: float = 0.0  # the CNN's share in the last fusion (diagnostics)
    last_cnn_age: float | None = None

    def calibrate(self) -> None:
        """Takes the current face as this person's neutral face (rules and CNN)."""
        self.baseline.calibrate()
        self._calibrate_cnn = True

    def apply_profile(self, cnn_neutral: Mapping[str, float] | None,
                      baseline: Mapping[str, float], gains: Mapping[str, float]) -> None:
        """A person's face profile (see profile.py): their resting face and how strongly
        they show each expression."""
        if cnn_neutral:
            self._cnn_neutral = dict(cnn_neutral)
            self._personal = True
            self._profile_ref = True
        for k, v in baseline.items():
            self.baseline.values[k] = min(max(0.0, v), self.baseline._cap(k))
        self.gains = {k: v for k, v in gains.items() if k in EXPRESSIONS}

    def neutral_reference(self) -> dict[str, float] | None:
        if self._cnn_neutral is not None:
            if self._profile_ref and self._auto_neutral is not None and self._auto_s >= AUTO_NEUTRAL_AFTER_S:
                # The saved resting face, moved toward today's (light, camera, distance).
                w = min(PROFILE_ADAPT_MAX, PROFILE_ADAPT_MAX * self._auto_s / PROFILE_ADAPT_S)
                today = self._auto_neutral
                return {k: (1 - w) * v + w * today.get(k, v) if k in AUTO_BIAS_CLASSES else v
                        for k, v in self._cnn_neutral.items()}
            return self._cnn_neutral
        if self._auto_neutral is None or self._auto_s < AUTO_NEUTRAL_AFTER_S:
            return None
        # Only the negative-looking bias of a resting face is removed, never smiles or surprise.
        return {k: min(AUTO_NEUTRAL_CAP, v) for k, v in self._auto_neutral.items() if k in AUTO_BIAS_CLASSES}

    def neutral_spread(self) -> dict[str, float] | None:
        """How far this resting face's CNN reading normally wanders, per negative category
        (log-odds SD), once a few calm seconds have been seen (None before that)."""
        if self._auto_s < AUTO_NEUTRAL_AFTER_S or not self._rest_var:
            return None
        return {k: math.sqrt(self._rest_var.get(k, SPREAD_PRIOR ** 2)) for k in AUTO_BIAS_CLASSES}

    def _learn_neutral(self, cnn: CnnEmotion, rules: Mapping[str, float], quality: float,
                       dt: float) -> None:
        """Most resting faces look a little angry or sad to a CNN. While the face is calm
        (no muscle movement against this person's own resting face), learn what the CNN
        sees, and how much that reading wanders, and later count only what goes beyond it."""
        if quality < 0.5 or max(rules.values(), default=0.0) > CALM_BELOW:
            return
        if cnn.probs.get("happiness", 0.0) > 0.3 or cnn.probs.get("surprise", 0.0) > 0.3:
            return  # a soft smile the movement rules missed is still a smile, not a resting face
        tau = AUTO_NEUTRAL_FAST_TAU_S if self._auto_s < AUTO_NEUTRAL_AFTER_S else AUTO_NEUTRAL_SLOW_TAU_S
        a = 1 - math.exp(-dt / tau)
        # The wander is learned even when the person set their resting face themselves: the
        # reference is theirs, but how much the reading drifts around it is today's. It starts
        # from the typical value and is averaged over longer (a few still seconds at the start
        # must not make every later wander look like an expression).
        av = 1 - math.exp(-dt / max(tau, SPREAD_TAU_S))
        for k in AUTO_BIAS_CLASSES:
            x = _logit(cnn.probs.get(k, 0.0))
            mu = self._rest_logit.get(k)
            if mu is None:
                self._rest_logit[k], self._rest_var[k] = x, SPREAD_PRIOR ** 2
                continue
            d = x - mu
            self._rest_logit[k] = mu + a * d
            self._rest_var[k] = (1 - av) * (self._rest_var[k] + av * d * d)
        if self._personal and not self._profile_ref:
            self._auto_s += dt
            return
        if self._auto_neutral is None:
            self._auto_neutral = dict(cnn.probs)
        else:
            for k, v in cnn.probs.items():
                self._auto_neutral[k] += (v - self._auto_neutral.get(k, 0.0)) * a
        self._auto_s += dt

    def _cnn_display(self, cnn: CnnEmotion, laugh_share: float,
                     rules: Mapping[str, float] | None = None) -> dict[str, float]:
        if self._calibrate_cnn:
            self._cnn_neutral = dict(cnn.probs)
            self._calibrate_cnn = False
            self._personal = True
            self._profile_ref = False  # calibrated now, in this light: use it as it is
        ref = self.neutral_reference()
        out = cnn_display(cnn.probs, ref, laugh_share)
        spread = self.neutral_spread() if ref else None
        if spread is not None:
            # A negative reading with no facial movement behind it counts only beyond this
            # face's normal resting wander; with clear movement (lip corners down, inner brows
            # up…) the CNN confirms what the muscles show and counts in full.
            beyond = cnn_display(cnn.probs, ref, laugh_share, spread)
            for k in NEGATIVE_DISPLAYS:
                support = movement_support(rules, k)
                out[k] = beyond[k] + (out[k] - beyond[k]) * support
        # Surprise has a clear movement signature that the rules see well (brows up, eyes
        # wide, jaw drop: 73 % of real surprised photos score >= 0.12). A CNN "surprise" with
        # none of it came after head turns and camera bumps in real sessions ("Whoa! What
        # happened?" to someone adjusting their laptop), so on its own it counts for less.
        support = _sat((rules or {}).get("surprised", 0.0) / MOVEMENT_SUPPORT_FULL)
        out["surprised"] *= SURPRISE_STILL + (1 - SURPRISE_STILL) * support
        if ref is None and not self._personal:  # not learned yet: "sad" may be how it looks
            for k in NEGATIVE_DISPLAYS:
                support = movement_support(rules, k)
                out[k] *= UNLEARNED_NEGATIVE * (UNLEARNED_STILL + (1 - UNLEARNED_STILL) * support)
        return out

    def reset_presence(self) -> None:
        self._last_t = None

    def update(
        self,
        blendshapes: Mapping[str, float],
        quality: float,
        t_ms: float,
        cnn: CnnEmotion | None = None,
        talking: bool = False,
    ) -> ExpressionEstimate:
        """`talking`: the mic hears ordinary speech (not laughter). A smile while talking
        opens the mouth like a laugh does, so it counts as smiling."""
        dt = 1 / 15 if self._last_t is None else max(1e-3, min(1.0, (t_ms - self._last_t) / 1000))
        self._last_t = t_ms

        calm = max(self.last_rules.values(), default=0.0) < CALM_BELOW
        corrected = self.baseline.correct(blendshapes, dt, calm)
        self.last_corrected = corrected
        raw = self.model.score(corrected)
        if talking and raw.get("laughing", 0.0) > 0.0:
            lg = raw["laughing"]
            raw["smiling"] = max(raw.get("smiling", 0.0), 0.9 * lg)
            raw["laughing"] = 0.3 * lg
        self.last_rules = dict(raw)
        self.last_cnn_live = None
        self.last_cnn_w = 0.0
        self.last_cnn_age = None
        cnn_view: dict[str, float] | None = None
        if cnn is not None:
            self._learn_neutral(cnn, raw, quality, dt)
            # A visibly open-mouthed smile is laughing; otherwise CNN "happiness" is smiling.
            laugh_share = _sat(1.4 * raw.get("laughing", 0.0))
            c = self._cnn_display(cnn, laugh_share, raw)
            self.last_cnn_live = c
            cnn_view = c
            age = max(0.0, time.monotonic() - cnn.t)
            fresh = 1 - _sat((age - CNN_FRESH_S) / (CNN_FADE_S - CNN_FRESH_S))
            w = CNN_WEIGHT * _sat(quality / 0.6) * fresh  # less on a poor view or old reading
            self.last_cnn_w, self.last_cnn_age = w, age
            raw = fuse(raw, c, w)
        if talking:
            raw = {k: v * TALKING_DAMP.get(k, 1.0) for k, v in raw.items()}
        if self.gains:
            raw = {k: apply_gain(v, self.gains.get(k, 1.0), k,
                                 None if cnn_view is None else cnn_view.get(k, 0.0))
                   for k, v in raw.items()}
        for k in EXPRESSIONS:
            # Sadness and worry come on slowly: a little more smoothing keeps a resting face's
            # momentary flickers out without missing real ones.
            a = 1 - math.exp(-dt / SMOOTH_TAU.get(k, self.smoothing_tau_s))
            self._scores[k] += (raw.get(k, 0.0) - self._scores[k]) * a

        changed = self._update_dominant(t_ms)
        s = self._scores
        if self._dominant == NEUTRAL:
            intensity = 1 - max(s.values())
        else:
            intensity = s[self._dominant]
        held = t_ms - self._dominant_since
        stability = min(1.0, held / self.stable_after_ms)
        confidence = max(0.0, min(1.0, quality * (0.4 + 0.6 * stability)))

        valence = max(-1.0, min(1.0,
            0.8 * s["smiling"] + 1.0 * s["laughing"] - 0.8 * s["sad"] - 0.6 * s["frowning"]
            - 0.7 * s["fear"] - 0.7 * s["disgust"] - 0.4 * s["contempt"]
        ))
        arousal = max(0.0, min(1.0,
            0.25 * s["smiling"] + 0.9 * s["laughing"] + 0.8 * s["surprised"] + 0.45 * s["frowning"]
            + 0.7 * s["fear"] + 0.3 * s["disgust"]
        ))
        if cnn is not None:  # the CNN also estimates valence and arousal directly
            valence = 0.6 * cnn.valence + 0.4 * valence
            arousal = 0.6 * max(0.0, min(1.0, cnn.arousal)) + 0.4 * arousal
        return ExpressionEstimate(
            scores=dict(s),
            dominant=self._dominant,
            intensity=intensity,
            confidence=confidence,
            valence=valence,
            arousal=arousal,
            quality=quality,
            held_ms=held,
            changed=changed,
            cnn={k: round(v, 3) for k, v in cnn.probs.items()} if cnn else None,
            model="cnn+facs" if cnn else "facs",
        )

    def _thr(self, k: str) -> float:
        return THRESHOLDS.get(k, self.activation_threshold)

    def _update_dominant(self, t_ms: float) -> bool:
        s = self._scores
        # Each expression is compared by how far it is above its own threshold.
        top = max(EXPRESSIONS, key=lambda k: s[k] - self._thr(k))
        candidate = top if s[top] >= self._thr(top) else NEUTRAL
        if candidate == self._dominant:
            self._challenger = None
            return False
        cur = self._dominant
        current_score = s[cur] - self._thr(cur) if cur != NEUTRAL else 0.0
        cand_score = s[candidate] - self._thr(candidate) if candidate != NEUTRAL else 0.0
        # Moving to neutral only requires the incumbent to fade below threshold minus margin.
        beats = (
            current_score < -self.switch_margin
            if candidate == NEUTRAL
            else cand_score > current_score + self.switch_margin or cur == NEUTRAL
        )
        if not beats:
            self._challenger = None
            return False
        if self._challenger != candidate:
            self._challenger = candidate
            self._challenger_since = t_ms
            return False
        if t_ms - self._challenger_since >= self.switch_hold_ms:
            self._dominant = candidate
            self._dominant_since = t_ms
            self._challenger = None
            return True
        return False
