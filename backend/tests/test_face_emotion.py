"""Deep-learning facial emotion (CNN), the 8-emotion FACS rules, and their fusion."""

import asyncio
import io
import struct
import time
from pathlib import Path

import pytest
from PIL import Image

from app.config import Settings
from app.core.protocol import FaceFeatures
from app.core.session import SessionManager
from app.emotion.engine import BASELINE, EmotionStateEngine
from app.perception.vision.emotion_cnn import (
    CNN_CLASSES,
    CnnEmotion,
    NullEmotionCNN,
    OnnxEmotionCNN,
    preprocess,
)
from app.perception.vision.expression import ExpressionEstimate, FacialExpressionEstimator

from .conftest import face_frame

MODEL = Path(__file__).resolve().parents[1] / "models" / "enet_b0_8_va_mtl.onnx"
PORTRAIT = Path("/tmp/claude-1000/-var-www-html-aiemtion/c0f25e8b-af00-457b-b86a-5f74d3e77d04"
                "/scratchpad/e2e/face.jpg")
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="emotion CNN model not downloaded")

KEYS = ["mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight", "jawOpen",
        "browDownLeft", "browDownRight", "mouthPressLeft", "mouthPressRight", "mouthFrownLeft",
        "mouthFrownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "eyeWideLeft",
        "eyeWideRight", "noseSneerLeft", "noseSneerRight", "mouthStretchLeft",
        "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight", "eyeSquintLeft",
        "eyeSquintRight", "mouthDimpleLeft", "mouthDimpleRight", "mouthShrugLower",
        "mouthLowerDownLeft", "mouthLowerDownRight"]
NEUTRAL = dict.fromkeys(KEYS, 0.0)


def face(**kw):
    return {**NEUTRAL, **kw}


def cnn(top: str, p: float = 0.9, valence: float = 0.0) -> CnnEmotion:
    rest = (1 - p) / 7
    return CnnEmotion({c: (p if c == top else rest) for c in CNN_CLASSES}, valence, 0.3,
                      time.monotonic())


def run(est, bs, seconds, quality=1.0, cnn_reading=None, t0=0.0, hz=15):
    out = None
    for i in range(int(seconds * hz)):
        out = est.update(bs, quality, t0 + i * 1000 / hz, cnn=cnn_reading)
    return out, t0 + seconds * 1000


def fresh():
    e = FacialExpressionEstimator()
    run(e, NEUTRAL, 0.3)
    return e


# ------------------------------------------------------------------ the CNN itself

@needs_model
@pytest.mark.skipif(not PORTRAIT.exists(), reason="test portrait not available")
async def test_cnn_recognises_a_real_smiling_face():
    img = Image.open(PORTRAIT).convert("RGB").crop((330, 150, 530, 380)).resize((224, 224))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=90)
    r = await OnnxEmotionCNN(MODEL).classify(buf.getvalue())
    assert r is not None and r.top[0] == "happiness" and r.top[1] > 0.9
    assert r.valence > 0.5


@needs_model
async def test_cnn_ignores_a_broken_snapshot():
    assert await OnnxEmotionCNN(MODEL).classify(b"not a jpeg") is None


def test_preprocess_makes_network_input():
    buf = io.BytesIO()
    Image.new("RGB", (300, 260), (120, 90, 80)).save(buf, format="JPEG")
    x = preprocess(buf.getvalue())
    assert x.shape == (1, 3, 224, 224) and str(x.dtype) == "float32"


async def test_without_a_model_the_cnn_is_simply_off():
    n = NullEmotionCNN()
    assert not n.available and await n.classify(b"") is None


# ------------------------------------------------------------------ FACS rules: 8 emotions

@pytest.mark.parametrize("bs,expected", [
    (face(browInnerUp=0.7, browOuterUpLeft=0.5, browOuterUpRight=0.5, eyeWideLeft=0.6,
          eyeWideRight=0.6, mouthStretchLeft=0.6, mouthStretchRight=0.6, browDownLeft=0.3,
          browDownRight=0.3), "fear"),
    (face(noseSneerLeft=0.6, noseSneerRight=0.6, mouthUpperUpLeft=0.5,
          mouthUpperUpRight=0.5), "disgust"),
    (face(mouthSmileLeft=0.45, mouthSmileRight=0.05, mouthDimpleLeft=0.3), "contempt"),
    (face(browDownLeft=0.7, browDownRight=0.7, eyeSquintLeft=0.5, eyeSquintRight=0.5,
          mouthPressLeft=0.5, mouthPressRight=0.5), "frowning"),
    (face(browInnerUp=0.7, browOuterUpLeft=0.7, browOuterUpRight=0.7, eyeWideLeft=0.5,
          eyeWideRight=0.5, jawOpen=0.4), "surprised"),
])
def test_rules_recognise_each_expression(bs, expected):
    est, _ = run(fresh(), bs, 1.5)
    assert est.dominant == expected, est.scores


# ------------------------------------------------------------------ fusion

def learned(rest_sadness: float = 0.1, seconds: float = 8.0):
    """An estimator that has watched this person's calm resting face for a while."""
    e = FacialExpressionEstimator()
    _, t = run(e, NEUTRAL, seconds, cnn_reading=cnn("sadness", rest_sadness))
    return e, t


def test_cnn_sees_what_the_rules_miss():
    e, t = learned()
    est, _ = run(e, NEUTRAL, 1.5, cnn_reading=cnn("sadness", 0.9, valence=-0.6), t0=t)
    assert est.dominant == "sad" and est.model == "cnn+facs"
    assert est.valence < -0.2


def test_a_resting_face_that_wanders_is_not_read_as_sad():
    """Real user: their relaxed face read 0.45-0.85 "sad" to the CNN, changing every few
    frames. Counted from the average, every upward wander was "sad" and Arjun looked worried.
    A reading within this face's normal wander is how it rests; clear movement still counts."""
    e = FacialExpressionEstimator()
    t = 0.0
    for k in range(20):  # 10 s calm, the reading wandering between 0.45 and 0.85
        _, t = run(e, NEUTRAL, 0.5, cnn_reading=cnn("sadness", (0.45, 0.85)[k % 2]), t0=t)
    assert e.neutral_spread()["sadness"] > 0.6
    still, t = run(e, NEUTRAL, 1.5, cnn_reading=cnn("sadness", 0.85), t0=t)
    assert still.dominant == "neutral", still.scores
    sad_mouth = face(mouthFrownLeft=0.08, mouthFrownRight=0.08, browInnerUp=0.06)
    sad, _ = run(e, sad_mouth, 1.5, cnn_reading=cnn("sadness", 0.9), t0=t)
    assert sad.dominant == "sad", sad.scores


def test_poor_view_trusts_the_rules_more():
    smile = face(mouthSmileLeft=0.8, mouthSmileRight=0.8, cheekSquintLeft=0.4,
                 cheekSquintRight=0.4)
    est, _ = run(fresh(), smile, 1.5, quality=0.15, cnn_reading=cnn("anger", 0.9))
    assert est.dominant == "smiling"


def test_cnn_happiness_with_an_open_mouth_is_laughing():
    laugh = face(mouthSmileLeft=0.8, mouthSmileRight=0.8, jawOpen=0.55)
    est, _ = run(fresh(), laugh, 1.5, cnn_reading=cnn("happiness", 0.95, valence=0.9))
    assert est.dominant == "laughing"


def test_calibration_removes_a_personal_resting_face_bias():
    """Some resting faces look 'sad' to a CNN. Until the face is known, a CNN-only "sad" with
    no movement counts for half (a real user's relaxed face read "sad" for 20 s otherwise);
    after calibrating, only a change counts."""
    resting = cnn("sadness", 0.6)
    e = fresh()
    before, t = run(e, NEUTRAL, 1.5, cnn_reading=resting)
    assert before.dominant == "neutral"
    e.calibrate()
    after, t = run(e, NEUTRAL, 1.5, cnn_reading=resting, t0=t)
    assert after.dominant == "neutral"
    really_sad, _ = run(e, NEUTRAL, 1.5, cnn_reading=cnn("sadness", 0.97), t0=t)
    assert really_sad.dominant == "sad"


# ------------------------------------------------------------------ the AI's response

def perceived(expr: str) -> ExpressionEstimate:
    scores = dict.fromkeys(("smiling", "laughing", "surprised", "frowning", "sad", "fear",
                            "disgust", "contempt"), 0.0)
    scores[expr] = 0.85
    return ExpressionEstimate(scores=scores, dominant=expr, intensity=0.85, confidence=0.9,
                              valence=-0.5, arousal=0.6)


def test_a_worried_face_is_reassured():
    eng = EmotionStateEngine()
    state = None
    for i in range(50):
        state = eng.tick(0.1, perceived("fear"), i / 10)
    assert state.emotions["empathy"] > BASELINE["empathy"] + 0.2
    assert state.emotions["calmness"] > BASELINE["calmness"]
    assert state.emotions["excitement"] <= BASELINE["excitement"]
    assert "worried" in state.reason


# ------------------------------------------------------------------ wiring

class FakeCNN:
    name = "fake-cnn"
    available = True

    def __init__(self, reading: CnnEmotion) -> None:
        self.reading = reading
        self.calls = 0

    async def prepare(self) -> None:
        return None

    async def classify(self, jpeg: bytes) -> CnnEmotion:
        self.calls += 1
        await asyncio.sleep(0.01)
        return CnnEmotion(self.reading.probs, self.reading.valence, self.reading.arousal,
                          time.monotonic())


async def test_face_snapshots_reach_the_cnn_and_the_estimate():
    fake = FakeCNN(cnn("surprise", 0.95))
    mgr = SessionManager(Settings(env="test", state_file="", tts_provider="none"), cnn=fake)
    s = mgr.create()
    snap = b"AEEF" + struct.pack("<Id", 1, 1000.0) + b"\xff\xd8jpeg"
    s.on_binary(snap)
    s.on_binary(snap)  # arrives while the first is being read: skipped
    await asyncio.sleep(0.05)
    assert fake.calls == 1
    est = None
    # Brows a little raised: a CNN "surprise" with no surprise movement at all counts for
    # less (see SURPRISE_STILL), so the face shows a little of it.
    brows_up = {**NEUTRAL, "browInnerUp": 0.3, "browOuterUpLeft": 0.25, "browOuterUpRight": 0.25}
    for i in range(30):
        s.handle(FaceFeatures.model_validate(face_frame(seq=i, ts=1000 + i * 66,
                                                        blendshapes=brows_up)))
        est = s._perceived
    assert est is not None and est.model == "cnn+facs" and est.dominant == "surprised"
    await mgr.close(s.id)


def test_welcome_asks_for_snapshots_only_when_the_cnn_is_there():
    with_cnn = SessionManager(Settings(env="test", state_file="", tts_provider="none"),
                              cnn=FakeCNN(cnn("neutral"))).create()
    without = SessionManager(Settings(env="test", state_file="", tts_provider="none")).create()
    hello = {"type": "hello", "client": "pytest"}
    from app.core.protocol import client_message_adapter
    msg = client_message_adapter.validate_python(hello)
    assert with_cnn.handle(msg)[0].face_crop_hz == 10.0
    assert without.handle(msg)[0].face_crop_hz == 0


def test_a_neutral_cnn_does_not_erase_a_visibly_sad_mouth():
    sad = face(mouthFrownLeft=0.18, mouthFrownRight=0.18, browInnerUp=0.15)
    est, _ = run(fresh(), sad, 1.5, cnn_reading=cnn("neutral", 0.85))
    assert est.dominant == "sad", est.scores


# ------------------------------------------------------------------ laughing (real-face findings)

def test_an_open_mouthed_laugh_is_laughing_even_with_little_jaw_drop():
    """On real laughing faces MediaPipe's jawOpen stays low (0.0-0.25); the lips part
    instead (mouthLowerDown). A laugh must not be read as a mere smile."""
    laugh = face(mouthSmileLeft=0.9, mouthSmileRight=0.9, cheekSquintLeft=0.5,
                 cheekSquintRight=0.5, jawOpen=0.08, mouthLowerDownLeft=0.5,
                 mouthLowerDownRight=0.5)
    est, _ = run(fresh(), laugh, 1.5)
    assert est.dominant == "laughing", est.scores
    est, _ = run(fresh(), laugh, 1.5, cnn_reading=cnn("happiness", 0.9, valence=0.8))
    assert est.dominant == "laughing", est.scores


def test_a_closed_smile_is_still_a_smile():
    smile = face(mouthSmileLeft=0.8, mouthSmileRight=0.8, cheekSquintLeft=0.4,
                 cheekSquintRight=0.4, mouthLowerDownLeft=0.03, mouthLowerDownRight=0.03)
    est, _ = run(fresh(), smile, 1.5, cnn_reading=cnn("happiness", 0.85, valence=0.7))
    assert est.dominant == "smiling", est.scores


def test_talking_with_a_smile_is_smiling_not_laughing():
    talking_smile = face(mouthSmileLeft=0.7, mouthSmileRight=0.7, jawOpen=0.25,
                         mouthLowerDownLeft=0.3, mouthLowerDownRight=0.3)
    e = fresh()
    out = None
    for i in range(23):
        out = e.update(talking_smile, 1.0, i * 66.0, talking=True)
    assert out.dominant == "smiling", out.scores


def test_crying_with_an_open_mouth_is_not_read_as_laughing():
    """The movement rules alone can mistake an open, stretched crying mouth for a laugh;
    the CNN sees sadness and no happiness, and vetoes it."""
    crying = face(mouthSmileLeft=0.35, mouthSmileRight=0.35, jawOpen=0.2,
                  mouthLowerDownLeft=0.4, mouthLowerDownRight=0.4, browInnerUp=0.5)
    est, _ = run(fresh(), crying, 1.5, cnn_reading=cnn("sadness", 0.85, valence=-0.7))
    assert est.dominant not in ("laughing", "smiling"), est.scores


def test_after_a_smile_the_relaxed_face_is_neutral_again():
    """During a smile the eyes narrow and the brows dip. If the resting-face baseline learned
    that, the relaxed face afterwards read as raised brows and wide eyes ("surprised") for
    about a minute."""
    rest = face(eyeWideLeft=0.3, eyeWideRight=0.3, browOuterUpLeft=0.3, browOuterUpRight=0.3,
                browInnerUp=0.25)
    smile = face(mouthSmileLeft=0.85, mouthSmileRight=0.85, cheekSquintLeft=0.5,
                 cheekSquintRight=0.5)
    e = FacialExpressionEstimator()
    _, t = run(e, rest, 6)
    est, t = run(e, smile, 6, t0=t)
    assert est.dominant == "smiling"
    est, _ = run(e, rest, 3, t0=t)
    assert est.dominant == "neutral", est.scores


def test_a_concentrating_brow_alone_is_not_a_frown():
    """Lowered brows while listening or thinking are not anger: on real faces MediaPipe's
    browDown hardly moves for anger but varies a lot on relaxed faces. A frown needs the CNN."""
    focused = face(browDownLeft=0.3, browDownRight=0.3)
    est, _ = run(fresh(), focused, 1.5, cnn_reading=cnn("neutral", 0.8))
    assert est.dominant == "neutral", est.scores
    angry = face(browDownLeft=0.3, browDownRight=0.3, eyeSquintLeft=0.3, eyeSquintRight=0.3)
    est, _ = run(fresh(), angry, 1.5, cnn_reading=cnn("anger", 0.8, valence=-0.6))
    assert est.dominant == "frowning", est.scores


def test_talking_does_not_read_as_surprise():
    """Speaking opens the jaw and lifts the brows for emphasis."""
    speaking = face(jawOpen=0.3, browInnerUp=0.35, browOuterUpLeft=0.3, browOuterUpRight=0.3)
    e = fresh()
    out = None
    for i in range(23):
        out = e.update(speaking, 1.0, i * 66.0, cnn=cnn("neutral", 0.7), talking=True)
    assert out.dominant == "neutral", out.scores


def test_before_the_resting_face_is_known_a_sad_reading_needs_some_movement():
    """Real sessions: in the first seconds after the camera started, a relaxed face read
    0.85-0.95 "sad" to the CNN with no movement at all, and Arjun greeted it with worried
    brows. A slight sad movement (lip corners down, inner brows up) with that reading is sad."""
    est, _ = run(fresh(), NEUTRAL, 1.5, cnn_reading=cnn("sadness", 0.95, valence=-0.7))
    assert est.dominant == "neutral", est.scores
    slight = face(mouthFrownLeft=0.05, mouthFrownRight=0.05, browInnerUp=0.05)
    est, _ = run(fresh(), slight, 1.5)
    assert est.dominant == "neutral", est.scores  # the movement alone is too faint...
    est, _ = run(fresh(), slight, 1.5, cnn_reading=cnn("sadness", 0.95, valence=-0.7))
    assert est.dominant == "sad", est.scores  # ...but with the CNN's reading it is clear


def test_a_relaxed_face_is_learned_even_after_starting_with_a_smile():
    """Real session: the call started with a smile, so the warm-up learned the brows of a
    smiling face; the relaxed face then showed a slight "frown" movement that blocked all
    resting-face learning while the CNN's resting "sad" bias kept the label at sad for 20 s."""
    from app.perception.vision.expression import FacialExpressionEstimator
    smile = face(mouthSmileLeft=0.65, mouthSmileRight=0.65, browDownLeft=0.29, browDownRight=0.29)
    relaxed = face(browDownLeft=0.45, browDownRight=0.45, eyeSquintLeft=0.22, eyeSquintRight=0.22)
    e = FacialExpressionEstimator()
    _, t = run(e, smile, 4, cnn_reading=cnn("happiness", 0.8, valence=0.6))
    labels = []
    for k in range(10):  # 10 s relaxed; the CNN reads this resting face as rather sad
        out, t = run(e, relaxed, 1, cnn_reading=cnn("sadness", 0.47), t0=t)
        labels.append(out.dominant)
    assert labels.count("sad") <= 1 and labels[-1] == "neutral", labels


def test_raised_brows_and_wide_eyes_back_a_cnn_fear_reading():
    """Fear shares the surprise movement (AU1+AU2+AU5): measured on 209 real photos, counting it
    raised fear from 31 % to 41 % with neutral faces unchanged."""
    from app.perception.vision.expression import movement_support
    assert movement_support({"surprised": 0.2, "fear": 0.0}, "fear") == 1.0
    assert movement_support({"surprised": 0.2, "sad": 0.0}, "sad") == 0.0
    assert movement_support(None, "fear") == 0.0
