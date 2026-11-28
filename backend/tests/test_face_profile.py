"""Personal face profile: a hard-to-read face becomes readable after the guided session."""

import time

from app.core.protocol import CalibrationStep, FaceFeatures
from app.config import Settings
from app.core.session import SessionManager
from app.perception.vision.emotion_cnn import CNN_CLASSES
from app.perception.vision.expression import FacialExpressionEstimator
from app.perception.vision.profile import ProfileRecorder, classify

from .conftest import face_frame

KEYS = ["mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight", "jawOpen",
        "browDownLeft", "browDownRight", "mouthFrownLeft", "mouthFrownRight", "browInnerUp",
        "browOuterUpLeft", "browOuterUpRight", "eyeWideLeft", "eyeWideRight", "mouthPressLeft",
        "mouthPressRight", "eyeSquintLeft", "eyeSquintRight"]
# This person's resting face: brows a little low and pressed lips. The CNN reads it as angry.
REST = {**dict.fromkeys(KEYS, 0.0), "browDownLeft": 0.3, "browDownRight": 0.3,
        "mouthPressLeft": 0.25, "mouthPressRight": 0.25}
REST_CNN = {"anger": 0.6, "neutral": 0.27, "sadness": 0.05}
# …and they show expressions gently.
SHOWS = {
    "smiling": ({"mouthSmileLeft": 0.22, "mouthSmileRight": 0.22, "cheekSquintLeft": 0.1,
                 "cheekSquintRight": 0.1}, {"happiness": 0.45, "anger": 0.3, "neutral": 0.2}),
    "sad": ({"mouthFrownLeft": 0.08, "mouthFrownRight": 0.08, "browInnerUp": 0.12},
            {"anger": 0.45, "sadness": 0.3, "neutral": 0.2}),
    "surprised": ({"browOuterUpLeft": 0.3, "browOuterUpRight": 0.3, "browInnerUp": 0.25,
                   "eyeWideLeft": 0.25, "eyeWideRight": 0.25, "jawOpen": 0.2},
                  {"surprise": 0.5, "anger": 0.25, "neutral": 0.2}),
}


def probs(d):
    p = {c: d.get(c, 0.0) for c in CNN_CLASSES}
    rest = 1 - sum(p.values())
    p["contempt"] += max(0.0, rest)
    return p


def feed(rec: ProfileRecorder, est: FacialExpressionEstimator, step, bs, cnn_p, n=60):
    from app.perception.vision.emotion_cnn import CnnEmotion
    rec.set_step(step)
    for i in range(n):
        c = CnnEmotion(probs(cnn_p), 0.0, 0.0, time.monotonic())
        est.update(bs, 1.0, i * 66.0, cnn=c)
        rec.add(bs, est.last_rules, c.probs, est.last_cnn_live, None, None)


def test_a_hard_to_read_face_is_recognised_after_teaching():
    est = FacialExpressionEstimator()
    est._personal = True  # compare against the plain model, without the automatic neutral
    rec = ProfileRecorder()
    feed(rec, est, "neutral", REST, REST_CNN)
    for step, (delta, cnn_p) in SHOWS.items():
        feed(rec, est, step, {**REST, **delta}, cnn_p)
    fit = rec.fit()
    assert fit is not None
    r = fit.report
    assert r["neutral"]["before"] < 50, r  # the resting face read as angry before…
    assert r["neutral"]["after"] >= 90, r  # …and as neutral after
    for step in SHOWS:
        assert r[step]["after"] >= 80, r
        assert r[step]["after"] >= r[step]["before"], r
    assert fit.profile.cnn_neutral and fit.profile.cnn_neutral["anger"] > 0.5


def test_the_resting_face_is_learned_automatically_without_teaching():
    from app.perception.vision.emotion_cnn import CnnEmotion
    est = FacialExpressionEstimator()
    out = None
    for i in range(15 * 10):  # 10 s of a calm, "angry-looking" resting face
        out = est.update(REST, 1.0, i * 66.0, cnn=CnnEmotion(probs(REST_CNN), -0.3, 0.2,
                                                            time.monotonic()))
    assert out.dominant == "neutral", out.scores


def test_classify_uses_each_threshold():
    assert classify({"sad": 0.3}) == "sad"  # sad needs less
    assert classify({"smiling": 0.3}) == "neutral"


async def test_session_runs_the_guided_session_and_returns_a_profile():
    mgr = SessionManager(Settings(env="test", state_file="", tts_provider="none"))
    s = mgr.create()
    t = 1000.0
    out = []
    for step, bs in (("neutral", REST), ("smiling", {**REST, **SHOWS["smiling"][0]})):
        out += s.handle(CalibrationStep(type="calibration.step", label=step))
        for i in range(40):
            t += 66
            out += s.handle(FaceFeatures.model_validate(face_frame(seq=int(t), ts=t, blendshapes=bs)))
    res = s.handle(CalibrationStep(type="calibration.step", label="done"))
    result = [m for m in res if m.type == "calibration.result"][0]
    assert result.ok and result.profile is not None and "neutral" in result.report
    assert s.profile_recorder is None
    await mgr.close(s.id)


def test_a_smile_at_the_start_is_never_learned_as_the_resting_face():
    from app.perception.vision.emotion_cnn import CnnEmotion
    soft = {"mouthSmileLeft": 0.12, "mouthSmileRight": 0.1, "cheekSquintLeft": 0.08,
            "cheekSquintRight": 0.08}
    neutral = {"mouthSmileLeft": 0.02, "mouthSmileRight": 0.02}
    est = FacialExpressionEstimator()
    out = None
    for i, (bs, p) in enumerate([(soft, {"happiness": 0.6, "neutral": 0.3})] * 60
                                + [(neutral, {"neutral": 0.7, "sadness": 0.1})] * 30
                                + [(soft, {"happiness": 0.6, "neutral": 0.3})] * 18):
        out = est.update(bs, 1.0, i * 166.0, cnn=CnnEmotion(probs(p), 0.3, 0.2, time.monotonic()))
    assert out.dominant == "smiling", out.scores


def test_a_profile_from_an_older_expression_model_is_not_applied():
    from app.core.protocol import FaceProfileData, FaceProfileMsg
    s = SessionManager(Settings(env="test", state_file="", tts_provider="none")).create()
    old = FaceProfileData(version=1, cnn_neutral={"happiness": 0.4}, baseline={"mouthSmileLeft": 0.1},
                          gains={"smiling": 2.5}, nod_swing=4.0)
    out = s.handle(FaceProfileMsg(type="face.profile", profile=old))
    assert s.expressions.gains == {} and s.expressions._cnn_neutral is None
    assert s.head_gestures.pitch.min_swing == 4.0  # head-gesture sizes still apply
    assert "out of date" in out[0].text
