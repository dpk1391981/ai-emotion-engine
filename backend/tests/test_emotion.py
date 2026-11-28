"""Behavioural tests for expression estimation, the emotion engine and the face planner."""

from app.emotion.engine import BASELINE, EmotionStateEngine
from app.emotion.store import EmotionStateStore
from app.expression.planner import plan_face
from app.perception.vision.expression import (
    ABSENT,
    AdaptiveBaseline,
    BlendshapeRuleModel,
    ExpressionEstimate,
    FacialExpressionEstimator,
)

# MediaPipe sends every blendshape on every frame; tests mimic that with a full neutral face.
ALL_KEYS = ["mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight",
            "jawOpen", "browDownLeft", "browDownRight", "mouthPressLeft", "mouthPressRight",
            "mouthFrownLeft", "mouthFrownRight", "browInnerUp", "browOuterUpLeft",
            "browOuterUpRight", "eyeWideLeft", "eyeWideRight", "noseSneerLeft", "noseSneerRight"]
NEUTRAL_FACE = dict.fromkeys(ALL_KEYS, 0.0)


def face(**kw):
    return {**NEUTRAL_FACE, **kw}


SMILE = face(mouthSmileLeft=0.8, mouthSmileRight=0.8, cheekSquintLeft=0.4, cheekSquintRight=0.4)
LAUGH = {**SMILE, "jawOpen": 0.55}
FROWN = face(browDownLeft=0.6, browDownRight=0.6, mouthPressLeft=0.3, mouthPressRight=0.3)
SAD = face(mouthFrownLeft=0.35, mouthFrownRight=0.35, browInnerUp=0.5)
SURPRISE = face(browInnerUp=0.7, browOuterUpLeft=0.7, browOuterUpRight=0.7,
                eyeWideLeft=0.5, eyeWideRight=0.5, jawOpen=0.4)


def run(estimator, bs, seconds=1.0, quality=1.0, t0=0.0, hz=15):
    est = None
    for i in range(int(seconds * hz)):
        est = estimator.update(bs, quality, t0 + i * 1000 / hz)
    return est, t0 + seconds * 1000


def fresh_estimator():
    est = FacialExpressionEstimator()
    run(est, NEUTRAL_FACE, 0.2)  # learn an all-zero neutral baseline
    return est


# ------------------------------------------------------------------ expression model

def test_rule_model_separates_expressions():
    m = BlendshapeRuleModel()
    for bs, expected in [(SMILE, "smiling"), (LAUGH, "laughing"), (FROWN, "frowning"),
                         (SAD, "sad"), (SURPRISE, "surprised")]:
        scores = m.score(bs)
        assert max(scores, key=scores.get) == expected, (expected, scores)


def test_estimator_detects_each_expression_with_confidence():
    for bs, expected in [(SMILE, "smiling"), (LAUGH, "laughing"), (FROWN, "frowning"),
                         (SAD, "sad"), (SURPRISE, "surprised")]:
        est, _ = run(fresh_estimator(), bs, 1.5)
        assert est.dominant == expected, (expected, est.scores)
        assert est.confidence > 0.8


def test_confidence_scales_with_signal_quality():
    est, _ = run(fresh_estimator(), SMILE, 1.5, quality=0.4)
    assert est.dominant == "smiling" and est.confidence <= 0.4


def test_brief_twitch_does_not_flip_label():
    """Hysteresis: a 100 ms smile flicker must not change the dominant label."""
    e = fresh_estimator()
    _, t = run(e, NEUTRAL_FACE, 1.0, t0=1000)
    est, t = run(e, SMILE, 0.1, t0=t)
    est, _ = run(e, NEUTRAL_FACE, 0.5, t0=t)
    assert est.dominant == "neutral"


def test_adaptive_baseline_absorbs_resting_brow():
    """A naturally low brow (like browDown 0.43 at rest) must not read as a frown."""
    rest = face(browDownLeft=0.43, browDownRight=0.43)
    e = FacialExpressionEstimator()
    est, _ = run(e, rest, 2.0)
    assert est.dominant == "neutral"
    # …while a genuine frown on top of that resting face is still detected.
    deeper = face(browDownLeft=0.95, browDownRight=0.95, mouthPressLeft=0.4, mouthPressRight=0.4)
    est, _ = run(e, deeper, 1.5, t0=2000)
    assert est.dominant == "frowning"


def test_smiling_from_the_first_frame_is_still_a_smile():
    """A user who is already smiling when the camera starts must not have it absorbed."""
    est, _ = run(FacialExpressionEstimator(), SMILE, 2.0)
    assert est.dominant == "smiling"


def test_calibrating_while_smiling_cannot_erase_smiles():
    e = fresh_estimator()
    e.calibrate()
    est, _ = run(e, SMILE, 1.5, t0=500)
    assert est.dominant == "smiling"


def test_baseline_falls_fast_rises_slow():
    b = AdaptiveBaseline()
    b.correct({"x": 0.5}, 0.1)  # "x" is not a low-rest key, so its cap is 0.6
    for _ in range(50):
        b.correct({"x": 0.0}, 0.1)  # relaxed for 5 s
    assert b.values["x"] < 0.05
    for _ in range(30):
        b.correct({"x": 0.8}, 0.1, calm=False)  # an expression held for 3 s: never learned
    assert b.values["x"] < 0.05
    for _ in range(30):
        b.correct({"x": 0.3}, 0.1)  # a calm face sitting a little higher: learned gradually
    assert 0.02 < b.values["x"] < 0.12


def test_calibrate_sets_current_face_as_neutral():
    e = fresh_estimator()
    e.calibrate()
    est, _ = run(e, FROWN, 1.0, t0=500)
    assert est.dominant == "neutral"


# ------------------------------------------------------------------ emotion engine

def perceived(expr, conf=0.9, score=0.85):
    scores = {k: 0.0 for k in ("smiling", "laughing", "surprised", "frowning", "sad")}
    scores[expr] = score
    return ExpressionEstimate(scores=scores, dominant=expr, intensity=score, confidence=conf,
                              valence=0, arousal=0)


def simulate(engine, p, seconds, t0=0.0, hz=10):
    state = None
    for i in range(int(seconds * hz)):
        state = engine.tick(1 / hz, p, t0 + i / hz)
    return state, t0 + seconds


def test_smile_makes_ai_happy():
    eng = EmotionStateEngine()
    state, _ = simulate(eng, perceived("smiling"), 4)
    assert state.dominant == "happiness"
    assert state.emotions["happiness"] > BASELINE["happiness"] + 0.3


def test_laughter_makes_ai_excited_and_laugh():
    eng = EmotionStateEngine()
    state, _ = simulate(eng, perceived("laughing"), 4)
    assert state.emotions["excitement"] > 0.5 and state.emotions["happiness"] > 0.6
    assert plan_face(state, None).laugh > 0.3


def test_being_scolded_makes_ai_gentle_not_hostile():
    """Frowning/angry user: concern and calm, never anger, and a little hurt."""
    eng = EmotionStateEngine()
    state, _ = simulate(eng, perceived("frowning"), 5)
    assert state.dominant in {"empathy", "calmness", "sadness"}
    assert state.emotions["happiness"] < BASELINE["happiness"]
    assert state.emotions["excitement"] <= BASELINE["excitement"]
    face = plan_face(state, None)
    assert face.brow_tilt > 0.2  # concerned (inner brows up), not angry (inner brows down)
    assert face.mouth_curve < 0.2


def test_sad_user_gets_empathy():
    eng = EmotionStateEngine()
    state, _ = simulate(eng, perceived("sad"), 5)
    assert state.dominant == "empathy"
    assert "here with you" in state.reason


def test_emotions_linger_then_recover():
    """Inertia: after the user stops looking sad, empathy fades gradually, not instantly."""
    eng = EmotionStateEngine()
    _, t = simulate(eng, perceived("sad"), 5)
    peak = eng.emotions["empathy"]
    state, t = simulate(eng, perceived("smiling", conf=0.0), 1, t0=t)
    assert state.emotions["empathy"] > BASELINE["empathy"] + 0.5 * (peak - BASELINE["empathy"])
    state, _ = simulate(eng, perceived("smiling", conf=0.0), 30, t0=t)
    assert abs(state.emotions["empathy"] - BASELINE["empathy"]) < 0.05


def test_no_random_switching_under_noise():
    """Jittery, ambiguous evidence must not make the dominant emotion flicker."""
    import random

    rng = random.Random(7)
    eng = EmotionStateEngine()
    switches = 0
    for i in range(300):
        expr = rng.choice(["smiling", "surprised"])
        state = eng.tick(0.1, perceived(expr, conf=0.3, score=0.4), i / 10)
        switches += state.changed
    assert switches <= 3


def test_brief_dropout_does_not_make_ai_think_user_left():
    eng = EmotionStateEngine()
    _, t = simulate(eng, perceived("smiling"), 3)
    for i in range(8):  # 0.8 s of lost tracking
        state = eng.tick(0.1, ABSENT, t + i / 10)
        assert "come back" not in state.reason
    _, t = simulate(eng, ABSENT, 2, t0=t + 0.8)
    assert "come back" in eng.reason


def test_greeting_when_face_appears():
    eng = EmotionStateEngine()
    simulate(eng, ABSENT, 6)
    state = eng.tick(0.1, perceived("smiling"), 6.1)
    assert "hello" in state.reason.lower()


def test_state_persists_and_decays(tmp_path):
    store = EmotionStateStore(tmp_path / "s.json")
    eng = EmotionStateEngine()
    simulate(eng, perceived("smiling"), 6)
    import asyncio

    asyncio.run(store.save(eng))
    restored = store.load()
    assert abs(restored.emotions["happiness"] - eng.emotions["happiness"]) < 0.02
    # After a long time offline, emotions relax back toward baseline.
    old = EmotionStateEngine.restore({**eng.snapshot()}, elapsed_s=6 * 3600)
    assert abs(old.emotions["happiness"] - BASELINE["happiness"]) < 0.01


def test_gaze_follows_user():
    from app.core.protocol import BoundingBox

    state, _ = simulate(EmotionStateEngine(), perceived("smiling"), 1)
    left_of_image = plan_face(state, BoundingBox(x=0.05, y=0.3, w=0.2, h=0.3))
    right_of_image = plan_face(state, BoundingBox(x=0.75, y=0.3, w=0.2, h=0.3))
    assert left_of_image.gaze_x > 0.3 and right_of_image.gaze_x < -0.3


# ------------------------------------------------------------------ visible face reactions

def _seen(expr: str, score: float = 0.9):
    from app.perception.vision.expression import ExpressionEstimate
    scores = dict.fromkeys(("smiling", "laughing", "surprised", "frowning", "sad", "fear",
                            "disgust", "contempt"), 0.0)
    scores[expr] = score
    return ExpressionEstimate(scores=scores, dominant=expr, intensity=score, confidence=0.9,
                              valence=0, arousal=0, quality=1.0)


def test_your_laugh_makes_it_laugh_and_your_sadness_shows_on_its_face():
    from app.expression.planner import plan_face
    eng = EmotionStateEngine()
    st = eng.tick(0.1, None, 0.0)
    laughing = plan_face(st, None, _seen("laughing"))
    assert laughing.laugh > 0.8 and laughing.mouth_curve > 0.8
    sad = plan_face(st, None, _seen("sad"))
    assert sad.brow_tilt > 0.6 and sad.mouth_curve < -0.2


def test_its_face_follows_the_feeling_of_what_it_says():
    from app.expression.planner import plan_face
    st = EmotionStateEngine().tick(0.1, None, 0.0)
    cheerful = plan_face(st, None, None, None, "speaking", None, "cheerful")
    gentle = plan_face(st, None, None, None, "speaking", None, "gentle")
    assert cheerful.mouth_curve > gentle.mouth_curve + 0.5
    assert gentle.brow_tilt > cheerful.brow_tilt + 0.4
