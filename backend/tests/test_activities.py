"""Everyday activities and waves: eating, a phone call, yawning, talking to someone else,
and waves that the old palm-and-label check missed (user's request: "he should take
gestures, e.g. when I am eating or talking to someone else")."""

import math
import random

from app.core.protocol import HandObservation
from app.perception.vision.body import L_WR, R_WR, BodyLanguageAnalyzer
from app.perception.vision.gestures import FacialGestureDetector, HandGestureDetector, SideTalkDetector

from .test_body_pose import pose, run


def test_hand_to_mouth_again_and_again_is_eating():
    a = BodyLanguageAnalyzer()
    rest = pose(hands_visible=True)
    bite = pose(hands_visible=True, at={L_WR: (0.53, 0.47)})  # wrist just below the mouth
    names, t = run(a, rest, 2)
    for _ in range(3):
        n1, t = run(a, bite, 1.0, t0=t)
        n2, t = run(a, rest, 3.0, t0=t)
        names += n1 + n2
    assert names.count("eating") == 1 and "hand_on_chin" not in names


def test_touching_the_face_twice_is_not_eating():
    a = BodyLanguageAnalyzer()
    names, t = run(a, pose(hands_visible=True), 2)
    for _ in range(2):
        n, t = run(a, pose(hands_visible=True, at={L_WR: (0.53, 0.47)}), 1.0, t0=t)
        n2, t = run(a, pose(hands_visible=True), 3, t0=t)
        names += n + n2
    assert "eating" not in names


def test_a_hand_held_at_the_ear_is_a_phone_call():
    a = BodyLanguageAnalyzer()
    names, t = run(a, pose(hands_visible=True), 2)
    n, _ = run(a, pose(hands_visible=True, at={R_WR: (0.43, 0.36)}), 3.5, t0=t)
    assert n.count("phone_call") == 1


def test_a_wide_open_mouth_without_a_smile_or_voice_is_a_yawn():
    d = FacialGestureDetector()
    yawn = {"jawOpen": 0.6, "mouthSmileLeft": 0.05, "mouthSmileRight": 0.05}
    events = [e.name for i in range(30) for e in d.update(yawn, i * 66.0)]
    assert events.count("yawn") == 1
    d2 = FacialGestureDetector()  # the same mouth while talking (or shouting) is not a yawn
    assert not [e for i in range(30) for e in d2.update(yawn, i * 66.0, talking=True)]


def test_talking_while_turned_away_is_talking_to_someone_else():
    s = SideTalkDetector()
    fired, t = [], 0.0
    for i in range(40):  # 4 s: head turned 45 degrees, speaking
        t = i * 100.0
        s.face(45.0, t)
        ev = s.voice(True, True, t)
        if ev:
            fired.append(ev.name)
    assert fired == ["talking_to_someone"] and s.active
    assert not s.voice(False, True, t + 100) and s.recently(t + 1000)  # the sentence just ended
    assert not s.recently(t + 3000)


def test_talking_to_arjun_facing_him_is_not_side_talk():
    s = SideTalkDetector()
    for i in range(40):
        s.face(8.0, i * 100.0)
        assert s.voice(True, True, i * 100.0) is None


def _wave(det, rate, freq, amp, seed, tips=True):
    rnd = random.Random(seed)
    for i in range(int(2.5 * rate)):
        t = i * 1000 / rate
        x = 0.62 + amp * math.sin(2 * math.pi * freq * t / 1000)
        kw = dict(handedness="Left", gesture="Open_Palm" if rnd.random() < 0.2 else "None",
                  gesture_score=0.8, x=x, y=0.35, size=0.13)
        if tips:
            kw.update(tip_x=0.62 + 1.6 * amp * math.sin(2 * math.pi * freq * t / 1000), tip_y=0.25,
                      open=True)
        if any(e.name == "wave" for e in det.update([HandObservation(**kw)], t)):
            return True
    return False


def test_a_quick_hi_is_seen_even_when_the_moving_hand_blurs():
    """The canned "Open_Palm" label is seen in only 20 % of frames and the palm swings
    ±0.03: the old check found 2 of 20 such waves at 10 Hz."""
    assert sum(_wave(HandGestureDetector(), 10, 2.0, 0.03, s) for s in range(20)) == 20
    assert sum(_wave(HandGestureDetector(), 6, 2.0, 0.03, s) for s in range(20)) == 20


def test_a_slow_open_handed_talking_gesture_is_not_a_wave():
    det = HandGestureDetector()
    for i in range(60):
        t = i * 100.0
        x = 0.6 + 0.04 * math.sin(2 * math.pi * 0.6 * t / 1000)
        h = HandObservation(handedness="Left", gesture="Open_Palm", gesture_score=0.8, x=x,
                            y=0.45, size=0.13, tip_x=x, tip_y=0.35, open=True)
        assert not [e for e in det.update([h], t) if e.name == "wave"]


def _kiss_run(det, path_fn, pucker_fn, seconds=2.5, hz=12):
    from app.core.protocol import BoundingBox
    box = BoundingBox(x=0.4, y=0.2, w=0.2, h=0.3)  # mouth at (0.5, 0.434), face width 0.2
    fired = []
    for i in range(int(seconds * hz)):
        t = i * 1000 / hz
        det.face(pucker_fn(t), box, t)
        x, y, size = path_fn(t)
        h = HandObservation(handedness="Right", gesture="None", gesture_score=0.5, x=x, y=y + 0.05,
                            size=size, tip_x=x, tip_y=y, open=True)
        if (ev := det.hands([h], t)) is not None:
            fired.append(ev.name)
    return fired


def test_a_flying_kiss_is_recognised():
    """User's request: "if I blow a flying kiss, he blows one back"."""
    from app.perception.vision.gestures import FlyingKissDetector

    def kiss(t):  # fingers at the lips for 0.6 s, then out toward the camera (bigger) and up
        if t < 600:
            return 0.5, 0.45, 0.12
        k = min(1.0, (t - 600) / 500)
        return 0.5 + 0.25 * k, 0.45 - 0.05 * k, 0.12 + 0.06 * k
    assert _kiss_run(FlyingKissDetector(), kiss, lambda t: 0.6 if t < 900 else 0.1) == ["flying_kiss"]


def test_eating_is_not_a_flying_kiss():
    from app.perception.vision.gestures import FlyingKissDetector

    def bite(t):  # hand at the mouth, then back down to the plate
        if t < 600:
            return 0.5, 0.45, 0.12
        k = min(1.0, (t - 600) / 500)
        return 0.5 + 0.05 * k, 0.45 + 0.4 * k, 0.12
    assert _kiss_run(FlyingKissDetector(), bite, lambda t: 0.5) == []


# ---------------------------------------------------------------- dancing (he dances along)

def _moving(seconds, torso=lambda t: (0.0, 0.0), wrists=lambda t: ({},), hz=15, t0=0.0, a=None):
    """A person whose whole upper body moves by torso(t) (image units) and whose wrists go to
    wrists(t) (absolute points, optional): returns the analyzer and the events."""
    from .test_body_pose import BASE
    a = a or BodyLanguageAnalyzer()
    names = []
    for i in range(int(seconds * hz)):
        t = i / hz
        dx, dy = torso(t)
        at = {k: (x + dx, y + dy) for k, (x, y) in BASE.items()}
        at.update(wrists(t)[0])
        names += [e.name for e in a.update(pose(hands_visible=True, at=at), t0 + t * 1000)]
    return a, names


def test_swaying_to_a_beat_is_dancing_and_he_keeps_dancing_along():
    beat = lambda t: (0.04 * math.sin(2 * math.pi * 1.2 * t), 0.0)  # noqa: E731 - side to side
    a, names = _moving(16, beat)
    assert 2 <= names.count("dancing") <= 3  # again every few seconds while it lasts
    assert a.posture.label == "dancing"


def test_bouncing_with_pumping_arms_is_dancing():
    bounce = lambda t: (0.0, 0.025 * math.sin(2 * math.pi * 2.0 * t))  # noqa: E731
    pump = lambda t: ({L_WR: (0.66, 0.6 + 0.12 * math.sin(2 * math.pi * 2.0 * t)),  # noqa: E731
                       R_WR: (0.34, 0.6 + 0.12 * math.sin(2 * math.pi * 2.0 * t + math.pi))},)
    _, names = _moving(6, bounce, pump)
    assert "dancing" in names


def test_talking_and_fidgeting_is_not_dancing():
    rng = random.Random(3)
    jitter = lambda t: (rng.uniform(-0.006, 0.006), rng.uniform(-0.004, 0.004))  # noqa: E731
    _, names = _moving(20, jitter)
    assert "dancing" not in names


def test_waving_one_hand_is_not_dancing():
    wave = lambda t: ({R_WR: (0.30 + 0.06 * math.sin(2 * math.pi * 2.5 * t), 0.30)},)  # noqa: E731
    small = lambda t: (0.004 * math.sin(2 * math.pi * 2.5 * t), 0.0)  # noqa: E731
    _, names = _moving(8, small, wave)
    assert "dancing" not in names


def test_shifting_in_the_chair_is_not_dancing():
    shift = lambda t: (min(0.06, 0.06 * t / 0.8) if t > 2 else 0.0, 0.0)  # noqa: E731 - one move
    _, names = _moving(8, shift)
    assert "dancing" not in names


def test_he_answers_dancing_with_a_dance():
    from app.emotion.engine import GESTURE_RESPONSES
    assert GESTURE_RESPONSES["dancing"]["action"] == "dance"
