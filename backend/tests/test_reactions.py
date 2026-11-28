"""How the AI human's face answers yours (from a real session's numbers, Nov 2026)."""

from app.emotion.engine import EmotionStateEngine
from app.expression.planner import plan_face
from app.perception.vision.expression import EXPRESSIONS, ExpressionEstimate


def seen(dominant: str, **scores: float) -> ExpressionEstimate:
    s = {e: 0.0 for e in EXPRESSIONS}
    s.update(scores)
    return ExpressionEstimate(scores=s, dominant=dominant, intensity=max(s.values()),
                              confidence=1.0, valence=0.0, arousal=0.2, quality=1.0)


def run(engine, est, seconds, t0):
    face = None
    for i in range(int(seconds * 10)):
        state = engine.tick(0.1, est, t0 + i * 0.1)
        face = plan_face(state, None, est)
    return face, t0 + seconds


def test_a_resting_face_that_reads_a_little_sad_does_not_make_him_sad():
    """Until the CNN has learned a person's resting face it often reads it a little sad
    (scores ~0.2, below the threshold). That noise must not turn his face sad."""
    e = EmotionStateEngine()
    face, _ = run(e, seen("neutral", sad=0.2), 6, 0.0)
    assert face.mouth_curve > 0.2 and face.brow_tilt < 0.25


def test_a_smile_after_a_sad_moment_relaxes_his_concern_at_once():
    e = EmotionStateEngine()
    face, t = run(e, seen("sad", sad=0.6), 4, 0.0)
    assert face.brow_tilt > 0.5 and face.mouth_curve < 0.0  # visible sympathy
    face, t = run(e, seen("smiling", smiling=0.85), 1.0, t)
    assert face.mouth_curve > 0.8 and face.brow_tilt < 0.15  # a real smile, not a pained one
    face, _ = run(e, seen("neutral"), 2.0, t)
    assert face.mouth_curve > 0.3  # and he doesn't sink back into sadness


def test_he_laughs_only_at_a_real_laugh():
    e = EmotionStateEngine()
    face, _ = run(e, seen("smiling", smiling=0.8, laughing=0.25), 2, 0.0)
    assert face.laugh < 0.15 and face.mouth_curve > 0.8
    e = EmotionStateEngine()
    face, _ = run(e, seen("laughing", laughing=0.9, smiling=0.4), 2, 0.0)
    assert face.laugh > 0.6
