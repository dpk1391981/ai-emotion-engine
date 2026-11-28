"""Personal face profile: "Teach Arjun your face".

A general expression model is trained on thousands of other people. Faces differ: one
person's resting face looks a little angry to the CNN, another smiles with closed lips,
another frowns with the brows only. A one-minute guided session fixes most of this:

    neutral ─► the CNN's reading of YOUR resting face (subtracted from then on) and your
               resting blendshapes (the FACS rules' zero point)
    smile, laugh, sad, surprised, frown ─► how strongly YOUR face shows each one; a gain per
               expression brings your deliberate display up to a clear score, capped so your
               neutral face and your other expressions do not trigger it
    nod, shake ─► how big YOUR head gestures are; the detector's thresholds follow them

The fit is reported honestly: recognition accuracy on what you just showed, before and after.
It describes visible expression only, and is kept in your browser (never on the server).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from app.perception.vision.expression import (
    EXPRESSIONS,
    NEUTRAL,
    THRESHOLDS,
    CNN_WEIGHT,
    BlendshapeRuleModel,
    cnn_display,
    correct_with,
    fuse,
)

# Bumped whenever the expression model changes so much that a saved profile's numbers no
# longer fit (2: the CNN ensemble was replaced by the calibrated single model, new laugh rule).
PROFILE_VERSION = 2
EXPRESSION_STEPS = ("neutral", "smiling", "laughing", "sad", "surprised", "frowning")
HEAD_STEPS = ("nod", "head_shake")
STEPS = EXPRESSION_STEPS + HEAD_STEPS
SETTLE_SHARE = 0.3  # the first 30 % of each step is the face getting there: not used
TARGET = 0.8  # a deliberate display should score about this after the gain
GAIN_RANGE = (0.7, 3.0)
DEFAULT_THRESHOLD = 0.35
MIN_SAMPLES = 8
# Expressions that share muscles: a smile and a laugh are told apart by the open mouth,
# so neither caps the other's gain.
_RELATED = {("smiling", "laughing"), ("laughing", "smiling")}


def threshold(k: str) -> float:
    return THRESHOLDS.get(k, DEFAULT_THRESHOLD)


@dataclass
class _Sample:
    bs: dict[str, float]
    rules_live: dict[str, float]
    cnn_probs: dict[str, float] | None
    cnn_live: dict[str, float] | None
    pitch: float | None
    yaw: float | None


@dataclass
class FaceProfile:
    cnn_neutral: dict[str, float] | None
    baseline: dict[str, float]
    gains: dict[str, float]
    nod_swing: float | None
    shake_swing: float | None
    version: int = PROFILE_VERSION

    def as_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "cnn_neutral": {k: round(v, 4) for k, v in (self.cnn_neutral or {}).items()} or None,
            "baseline": {k: round(v, 4) for k, v in self.baseline.items()},
            "gains": {k: round(v, 3) for k, v in self.gains.items()},
            "nod_swing": None if self.nod_swing is None else round(self.nod_swing, 2),
            "shake_swing": None if self.shake_swing is None else round(self.shake_swing, 2),
        }


@dataclass
class FitResult:
    profile: FaceProfile
    report: dict[str, dict[str, float]]  # step -> {"before": %, "after": %}
    notes: list[str]


def classify(scores: Mapping[str, float]) -> str:
    """The instant label for a score set: the expression furthest above its threshold."""
    top = max(EXPRESSIONS, key=lambda k: scores.get(k, 0.0) - threshold(k))
    return top if scores.get(top, 0.0) >= threshold(top) else NEUTRAL


@dataclass
class ProfileRecorder:
    """Collects face frames while the person shows each expression on cue."""

    samples: dict[str, list[_Sample]] = field(default_factory=dict)
    gestures: dict[str, list[str]] = field(default_factory=dict)
    step: str | None = None

    def set_step(self, step: str | None) -> None:
        self.step = step if step in STEPS else None

    def add(self, bs: Mapping[str, float], rules_live: Mapping[str, float],
            cnn_probs: Mapping[str, float] | None, cnn_live: Mapping[str, float] | None,
            pitch: float | None, yaw: float | None) -> None:
        if self.step is None:
            return
        self.samples.setdefault(self.step, []).append(_Sample(
            dict(bs), dict(rules_live), dict(cnn_probs) if cnn_probs else None,
            dict(cnn_live) if cnn_live else None, pitch, yaw))

    def add_gesture(self, name: str) -> None:
        if self.step is not None:
            self.gestures.setdefault(self.step, []).append(name)

    def fit(self) -> FitResult | None:
        return fit_profile(self.samples, self.gestures)


def _settled(samples: list[_Sample]) -> list[_Sample]:
    return samples[int(len(samples) * SETTLE_SHARE):]


def _mean(dicts: list[Mapping[str, float]]) -> dict[str, float]:
    keys = {k for d in dicts for k in d}
    return {k: sum(d.get(k, 0.0) for d in dicts) / len(dicts) for k in keys}


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, int(q * (len(v) - 1) + 0.5))]


def fit_profile(samples: dict[str, list[_Sample]], gestures: dict[str, list[str]]) -> FitResult | None:
    neutral = _settled(samples.get("neutral", []))
    if len(neutral) < MIN_SAMPLES:
        return None
    notes: list[str] = []
    model = BlendshapeRuleModel()

    # 1. the resting face
    baseline = _mean([s.bs for s in neutral])
    with_cnn = [s.cnn_probs for s in neutral if s.cnn_probs]
    cnn_neutral = _mean(with_cnn) if len(with_cnn) >= 3 else None

    def scores_after(s: _Sample, gains: Mapping[str, float]) -> dict[str, float]:
        rules = model.score(correct_with(baseline, s.bs))
        c = None
        if s.cnn_probs:
            laugh_share = min(1.0, 1.4 * rules.get("laughing", 0.0))
            c = cnn_display(s.cnn_probs, cnn_neutral, laugh_share)
        f = fuse(rules, c, CNN_WEIGHT)
        return {k: min(1.0, v * gains.get(k, 1.0)) for k, v in f.items()}

    def scores_before(s: _Sample) -> dict[str, float]:
        return fuse(s.rules_live, s.cnn_live, CNN_WEIGHT if s.cnn_live else 0.0)

    steps = {k: _settled(v) for k, v in samples.items() if k in EXPRESSION_STEPS}
    steps = {k: v for k, v in steps.items() if len(v) >= MIN_SAMPLES}
    unit = {k: [scores_after(s, {}) for s in v] for k, v in steps.items()}

    # 2. a gain per expression, from how strongly this face shows it…
    gains: dict[str, float] = {}
    for e in EXPRESSION_STEPS[1:]:
        if e not in unit:
            continue
        vals = sorted((sc[e] for sc in unit[e]), reverse=True)
        strong = vals[: max(1, int(len(vals) * 0.6))]
        m = sum(strong) / len(strong)
        g = min(GAIN_RANGE[1], max(GAIN_RANGE[0], TARGET / max(m, 0.05)))
        # …capped so the resting face and the other expressions don't trigger it
        others = [sc[e] for step, scs in unit.items() if step != e and (step, e) not in _RELATED
                  for sc in scs]
        p90 = _pct(others, 0.9)
        if p90 > 0:
            cap = 0.9 * threshold(e) / p90
            if cap < g:
                if cap < TARGET / max(m, 0.05) * 0.6:
                    notes.append(f"Your {e} face looks a lot like your other expressions, "
                                 "so it is recognised less reliably.")
                g = max(GAIN_RANGE[0], cap)
        gains[e] = g

    # 3. how well it works now, on what was just shown
    report: dict[str, dict[str, float]] = {}
    for step, ss in steps.items():
        before = sum(classify(scores_before(s)) == step for s in ss) / len(ss)
        after = sum(classify(scores_after(s, gains)) == step for s in ss) / len(ss)
        report[step] = {"before": round(100 * before), "after": round(100 * after)}

    # 4. head gestures: thresholds from the size of this person's nods and shakes
    nod_swing = shake_swing = None
    for step, axis in (("nod", "pitch"), ("head_shake", "yaw")):
        vals = [getattr(s, axis) for s in samples.get(step, []) if getattr(s, axis) is not None]
        if len(vals) < MIN_SAMPLES:
            continue
        amplitude = _pct(vals, 0.95) - _pct(vals, 0.05)
        swing = 0.45 * amplitude
        if step == "nod":
            nod_swing = min(10.0, max(3.0, swing))
        else:
            shake_swing = min(14.0, max(4.0, swing))
        seen = step in gestures.get(step, [])
        report[step] = {"before": 100 if seen else 0, "after": -1}  # after: checked live
        if amplitude < 6:
            notes.append(f"Your {'nod' if step == 'nod' else 'head shake'} was small; "
                         "it is now detected from smaller movements.")

    return FitResult(FaceProfile(cnn_neutral, baseline, gains, nod_swing, shake_swing),
                     report, notes)
