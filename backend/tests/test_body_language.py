"""Gesture detection, reflex latency, and the AI's body-language responses."""

import math

from app.core.protocol import HandObservation, HeadPose
from app.emotion.engine import BASELINE, EmotionStateEngine
from app.expression.planner import plan_face
from app.perception.vision.expression import ExpressionEstimate, FacialExpressionEstimator
from app.perception.vision.gestures import HandGestureDetector, HeadGestureDetector, ZigZag

from .conftest import face_frame, recv


def head_series(det, yaw_fn, pitch_fn, seconds, hz=30, t0=0.0):
    events = []
    for i in range(int(seconds * hz)):
        t = t0 + i * 1000 / hz
        ev = det.update(HeadPose(yaw=yaw_fn(t / 1000), pitch=pitch_fn(t / 1000), roll=0), t)
        if ev:
            events.append(ev)
    return events


def hand(x, y=0.4, gesture="Open_Palm", score=0.9, size=0.12, handedness="Right"):
    return HandObservation(handedness=handedness, gesture=gesture, gesture_score=score,
                           x=x, y=y, size=size)


# ------------------------------------------------------------------ zig-zag

def test_zigzag_ignores_jitter_and_counts_real_swings():
    z = ZigZag(min_swing=5.0, window_ms=2000)
    for i in range(60):  # ±1° jitter at 30 Hz: never a reversal
        n = z.update(i * 33, math.sin(i * 1.7))
    assert n == 0
    z.reset()
    for i in range(60):  # ±10° swings at 2 Hz: several reversals
        n = z.update(i * 33, 10 * math.sin(2 * math.pi * 2 * i * 0.033))
    assert n >= 3


# ------------------------------------------------------------------ head gestures

def test_nod_detected():
    det = HeadGestureDetector()
    events = head_series(det, lambda t: 0.5 * math.sin(t * 3),
                         lambda t: 10 * math.sin(2 * math.pi * 2.2 * t), 1.5)
    assert [e.name for e in events] == ["nod"]


def test_head_shake_detected():
    det = HeadGestureDetector()
    events = head_series(det, lambda t: 15 * math.sin(2 * math.pi * 2.5 * t),
                         lambda t: 0.5 * math.sin(t * 3), 1.5)
    assert [e.name for e in events] == ["head_shake"]


def test_looking_around_slowly_is_not_a_gesture():
    det = HeadGestureDetector()
    events = head_series(det, lambda t: 25 * math.sin(2 * math.pi * 0.25 * t),
                         lambda t: 8 * math.sin(2 * math.pi * 0.2 * t), 6)
    assert events == []


# ------------------------------------------------------------------ hand gestures

def test_wave_detected_once_with_refractory():
    det = HandGestureDetector()
    events = []
    for i in range(60):  # 2 s of waving at 2.5 Hz, 15 Hz sampling
        t = i * 1000 / 15
        x = 0.7 + 0.08 * math.sin(2 * math.pi * 2.5 * t / 1000)
        events += det.update([hand(x)], t)
    assert [e.name for e in events] == ["wave"]


def test_moving_a_fist_is_not_a_wave():
    det = HandGestureDetector()
    events = []
    for i in range(60):
        t = i * 1000 / 15
        x = 0.7 + 0.08 * math.sin(2 * math.pi * 2.5 * t / 1000)
        events += det.update([hand(x, gesture="Closed_Fist")], t)
    assert events == []


def test_thumbs_up_needs_to_be_held():
    det = HandGestureDetector()
    flash = det.update([hand(0.5, gesture="Thumb_Up")], 0) + det.update(
        [hand(0.5, gesture="Thumb_Up")], 200)
    assert flash == []  # a 200 ms flash is not enough
    events = []
    for i in range(4, 12):
        events += det.update([hand(0.5, gesture="Thumb_Up")], i * 66)
    assert [e.name for e in events] == ["thumbs_up"]


def test_low_score_static_gesture_ignored():
    det = HandGestureDetector()
    events = []
    for i in range(20):
        events += det.update([hand(0.5, gesture="Thumb_Up", score=0.4)], i * 66)
    assert events == []


# ------------------------------------------------------------------ responses

def test_wave_makes_ai_wave_back_and_say_hi():
    eng = EmotionStateEngine()
    eng.on_gesture("wave", 0.9, now_s=1.0)
    actions = eng.drain_actions()
    assert [a.action for a in actions] == ["wave"]
    assert actions[0].say and "h" in actions[0].say.lower()
    assert eng.emotions["happiness"] > BASELINE["happiness"]
    # No duplicate wave within the cooldown.
    eng.on_gesture("wave", 0.9, now_s=2.0)
    assert eng.drain_actions() == []


def test_head_shake_is_met_with_understanding_not_mirrored():
    eng = EmotionStateEngine()
    eng.on_gesture("head_shake", 0.9, now_s=1.0)
    assert [a.action for a in eng.drain_actions()] == ["tilt"]
    assert eng.emotions["empathy"] > BASELINE["empathy"]


def test_greeting_includes_a_wave():
    eng = EmotionStateEngine()
    for i in range(60):
        eng.tick(0.1, None, i / 10)
    est = ExpressionEstimate(scores={"smiling": 0.5}, dominant="smiling", intensity=0.5,
                             confidence=0.8, valence=0.4, arousal=0.2)
    eng.tick(0.1, est, 6.1)
    assert any(a.action == "namaste" for a in eng.drain_actions())


# ------------------------------------------------------------------ latency

def test_reflex_mirrors_a_smile_within_two_frames():
    """The face must start responding immediately, before the slow emotion catches up."""
    eng = EmotionStateEngine()
    rest = plan_face(eng.tick(1 / 30, None, 0.0), None)
    estimator = FacialExpressionEstimator()
    smile = {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8, "cheekSquintLeft": 0.4,
             "cheekSquintRight": 0.4, "jawOpen": 0.0}
    neutral = dict.fromkeys(smile, 0.0)
    for i in range(5):
        estimator.update(neutral, 1.0, i * 33)
    est = None
    for i in range(5, 7):  # two frames of smiling (~66 ms)
        est = estimator.update(smile, 1.0, i * 33)
    face = plan_face(eng.tick(1 / 30, est, 0.1), None, est)
    assert face.mouth_curve > rest.mouth_curve + 0.25
    assert face.eye_squint > rest.eye_squint + 0.2


def test_emotion_reaches_happiness_quickly():
    eng = EmotionStateEngine()
    est = ExpressionEstimate(scores={"smiling": 0.85}, dominant="smiling", intensity=0.85,
                             confidence=0.9, valence=0.7, arousal=0.2)
    state = None
    for i in range(24):  # 0.8 s at 30 Hz
        state = eng.tick(1 / 30, est, i / 30)
    assert state.dominant == "happiness"


# ------------------------------------------------------------------ end to end

def test_wave_over_websocket_produces_ai_wave(client):
    with client.websocket_connect("/ws/session") as ws:
        for i in range(40):
            t = 1000 + i * 1000 / 15
            x = 0.7 + 0.08 * math.sin(2 * math.pi * 2.5 * (t - 1000) / 1000)
            ws.send_json({"type": "hand.features", "seq": i, "ts": t, "hands": [
                {"handedness": "Right", "gesture": "Open_Palm", "gesture_score": 0.9,
                 "x": x, "y": 0.4, "size": 0.12}]})
        assert recv(ws, "timeline.event", limit=400)["label"] == "wave"
        action = recv(ws, "ai.action", limit=400)
        assert action["action"] == "wave" and action["say"]


def test_nod_over_websocket(client):
    with client.websocket_connect("/ws/session") as ws:
        for i in range(45):
            t = 1000 + i * 1000 / 30
            pitch = 10 * math.sin(2 * math.pi * 2.2 * (t - 1000) / 1000)
            ws.send_json(face_frame(seq=i, ts=t, head_pose={"yaw": 0, "pitch": pitch, "roll": 0}))
        # The fixture face is smiling, so a "smiling" event may arrive first.
        labels = []
        while "nod" not in labels and len(labels) < 10:
            ev = recv(ws, "timeline.event", limit=600)
            if ev["source"] == "user":
                labels.append(ev["label"])
        assert "nod" in labels


def test_reaching_out_a_hand_is_a_handshake():
    from app.core.protocol import HandObservation
    from app.perception.vision.gestures import HandGestureDetector
    d = HandGestureDetector()
    names = []
    for i in range(40):
        size = 0.08 if i < 10 else 0.22  # the hand comes toward the camera, then stays
        h = HandObservation(handedness="Right", gesture="None", x=0.5, y=0.6, size=size)
        names += [e.name for e in d.update([h], i * 66.0)]
    assert names == ["handshake"]


def test_eyebrow_flash_and_wink_are_recognised_but_not_surprise_or_blinks():
    from app.perception.vision.gestures import FacialGestureDetector
    d = FacialGestureDetector()
    rest = {"browOuterUpLeft": 0.0, "browOuterUpRight": 0.0, "browInnerUp": 0.0,
            "eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05, "jawOpen": 0.0}
    up = {**rest, "browOuterUpLeft": 0.6, "browOuterUpRight": 0.6, "browInnerUp": 0.5}
    seq = [rest] * 5 + [up] * 8 + [rest] * 5  # ~0.5 s raise
    names = [e.name for i, f in enumerate(seq) for e in d.update(f, i * 66.0)]
    assert names == ["eyebrow_flash"]
    d = FacialGestureDetector()
    names = [e.name for i, f in enumerate([rest] * 5 + [up] * 40 + [rest] * 5)
             for e in d.update(f, i * 66.0)]
    assert names == []  # held for 2.6 s: surprise, not a flash
    d = FacialGestureDetector()
    wink = {**rest, "eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.1}
    blink = {**rest, "eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.85}
    names = [e.name for i, f in enumerate([rest] * 3 + [blink] * 3 + [rest] * 6 + [wink] * 5 + [rest] * 3)
             for e in d.update(f, i * 66.0)]
    assert names == ["wink"]


def test_ordinary_blinks_are_counted_not_reported_as_gestures():
    from app.perception.vision.gestures import FacialGestureDetector
    d = FacialGestureDetector()
    rest = {"eyeBlinkLeft": 0.05, "eyeBlinkRight": 0.05}
    shut = {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.85}
    events = [e for i, f in enumerate([rest, shut, shut, rest, rest, shut, rest] * 2)
              for e in d.update(f, i * 66.0)]
    assert events == [] and d.blinks == 4
