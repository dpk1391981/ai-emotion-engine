from app.core.protocol import FaceFeatures
from app.core.rate_limit import TokenBucket
from app.perception.vision import FaceSignalTracker, assess_quality

from .conftest import face_frame


def make(**kw) -> FaceFeatures:
    return FaceFeatures.model_validate(face_frame(**kw))


def test_frontal_face_is_high_quality():
    a = assess_quality(make())
    assert a.face_present and a.quality == 1.0 and a.issues == []


def test_no_face():
    a = assess_quality(make(present=False, bbox=None, head_pose=None, blendshapes={}))
    assert not a.face_present and a.quality == 0.0 and "no_face" in a.issues


def test_turned_head_reduces_quality_monotonically():
    q = [
        assess_quality(make(head_pose={"yaw": y, "pitch": 0, "roll": 0})).quality
        for y in (0, 30, 40, 55)
    ]
    assert q[0] == 1.0 and q[0] > q[1] > q[2] > q[3] == 0.0
    turned = make(head_pose={"yaw": 30, "pitch": 0, "roll": 0})
    assert "head_turned" in assess_quality(turned).issues


def test_small_face_penalised():
    a = assess_quality(make(bbox={"x": 0.45, "y": 0.45, "w": 0.12, "h": 0.12}))
    assert "face_too_small" in a.issues and a.quality < 1.0


def test_unstable_tracking_penalised():
    assert assess_quality(make(), presence_ratio=0.5).quality < 0.8


def test_tracker_rate_and_presence():
    t = FaceSignalTracker(window_s=2.0)
    for i in range(16):
        res = t.update(make(seq=i), recv_ms=1000 + i * 66.7)
    assessment, hz = res
    assert 14 <= hz <= 16
    assert assessment.quality == 1.0

    # Face disappears for a while -> presence ratio falls -> quality of next face frame drops.
    for i in range(16, 30):
        t.update(make(seq=i, present=False), recv_ms=1000 + i * 66.7)
    assessment, _ = t.update(make(seq=30), recv_ms=1000 + 30 * 66.7)
    assert "unstable_tracking" in assessment.issues


def test_token_bucket_refills():
    now = [0.0]
    b = TokenBucket(rate=2, burst=2, clock=lambda: now[0])
    assert b.allow() and b.allow() and not b.allow()
    now[0] = 0.5
    assert b.allow() and not b.allow()
