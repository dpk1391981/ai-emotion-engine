"""Whole-body language from pose points: what it detects, and how the AI answers."""

from app.config import Settings
from app.core.protocol import AIAction, BodyFeatures, BodyStatus
from app.core.session import SessionManager
from app.perception.vision.body import (
    L_EL,
    L_SH,
    L_WR,
    NOSE,
    R_EL,
    R_SH,
    R_WR,
    BodyLanguageAnalyzer,
)

# A person facing the camera, as normalised image points (their left is on the image right).
BASE = {
    NOSE: (0.50, 0.35), 7: (0.55, 0.33), 8: (0.45, 0.33), 9: (0.52, 0.40), 10: (0.48, 0.40),
    L_SH: (0.62, 0.55), R_SH: (0.38, 0.55), L_EL: (0.66, 0.75), R_EL: (0.34, 0.75),
    L_WR: (0.65, 0.95), R_WR: (0.35, 0.95),
}


def pose(hands_visible=False, **moves) -> list[float]:
    pts = dict(BASE)
    pts.update(moves.get("at", {}))
    out: list[float] = []
    for i in range(33):
        x, y = pts.get(i, (0.5, 0.9))
        vis = 0.9 if i in pts else 0.1
        if i in (L_WR, R_WR, L_EL, R_EL) and not hands_visible:
            vis = 0.2
        out += [x, y, 0.0, vis]
    return out


def run(a: BodyLanguageAnalyzer, pts, seconds, t0=0.0, hz=15):
    events = []
    for i in range(int(seconds * hz)):
        events += a.update(pts, t0 + i * 1000 / hz)
    return [e.name for e in events], t0 + seconds * 1000


def settled():
    a = BodyLanguageAnalyzer()
    names, t = run(a, pose(), 2.0)
    assert names == []
    return a, t


def test_calm_upright_person_triggers_nothing():
    a = BodyLanguageAnalyzer()
    names, _ = run(a, pose(hands_visible=True), 10)
    assert names == [] and a.posture.label == "upright"


def test_hands_up_is_a_celebration():
    a, t = settled()
    names, _ = run(a, pose(True, at={L_WR: (0.62, 0.12), R_WR: (0.38, 0.12)}), 0.6, t)
    assert names == ["hands_up"] and a.posture.label == "hands up"


def test_arms_crossed():
    a, t = settled()
    names, _ = run(a, pose(True, at={L_WR: (0.43, 0.75), R_WR: (0.57, 0.75)}), 1.2, t)
    assert names == ["arms_crossed"]


def test_hands_on_face():
    a, t = settled()
    names, _ = run(a, pose(True, at={L_WR: (0.53, 0.37), R_WR: (0.47, 0.37)}), 1.0, t)
    assert names == ["hands_on_face"]


def test_slumping_is_noticed_only_when_it_lasts():
    a, t = settled()
    sunk = pose(at={NOSE: (0.50, 0.47), 7: (0.55, 0.45), 8: (0.45, 0.45), 9: (0.52, 0.52),
                    10: (0.48, 0.52)})
    names, t = run(a, sunk, 1.0, t)
    assert names == []
    names, _ = run(a, sunk, 1.0, t)
    assert names == ["slump"]


def test_leaning_in_is_mirrored():
    a, t = settled()
    closer = {k: (0.5 + (x - 0.5) * 1.3, 0.45 + (y - 0.45) * 1.3) for k, (x, y) in BASE.items()}
    names, _ = run(a, pose(at=closer), 1.0, t)
    assert names == ["lean_in"] and a.posture.lean > 0.5


def test_a_quick_shrug():
    a, t = settled()
    up = {L_SH: (0.62, 0.515), R_SH: (0.38, 0.515)}
    names, _ = run(a, pose(at=up), 0.3, t)
    assert names == ["shrug"]


def test_clapping():
    a, t = settled()
    names = []
    for i in range(24):  # ~3 claps a second for 1.6 s
        gap = 0.03 if i % 2 else 0.13
        pts = pose(True, at={L_WR: (0.5 + gap, 0.72), R_WR: (0.5 - gap, 0.72)})
        names += [e.name for e in a.update(pts, t + i * 1000 / 15)]
    assert names == ["clap"]


def test_nobody_visible():
    a, t = settled()
    run(a, [], 0.5, t)
    assert not a.posture.present


def test_session_reacts_with_its_whole_body():
    s = SessionManager(Settings(env="test", state_file="", tts_provider="none")).create()
    out = []
    for i in range(15 * 3):
        up = i >= 30
        pts = pose(True, at={L_WR: (0.62, 0.12), R_WR: (0.38, 0.12)}) if up else pose()
        out += s.handle(BodyFeatures(type="body.features", seq=i, ts=i * 66.7, points=pts))
        out += s.tick()
    status = [m for m in out if isinstance(m, BodyStatus)]
    acts = [m for m in out if isinstance(m, AIAction)]
    assert status[-1].label == "hands up"
    assert any(a.action == "celebrate" for a in acts)


def test_the_body_answers_what_was_said():
    from app.emotion.engine import EmotionStateEngine
    from app.perception.semantics import SemanticAppraisal

    eng = EmotionStateEngine()
    eng.on_meaning(SemanticAppraisal(intent="sharing_good_news", valence=0.8, arousal=0.6,
                                     intensity=0.8, source="llm"), 10.0)
    eng.on_meaning(SemanticAppraisal(intent="insult", valence=-0.8, arousal=0.6,
                                     intensity=0.9, source="llm"), 20.0)
    eng.on_meaning(SemanticAppraisal(intent="small_talk", valence=0.1, arousal=0.2,
                                     intensity=0.9, source="llm"), 30.0)
    acts = [(x.action, x.say) for x in eng.drain_actions()]
    assert acts == [("celebrate", None), ("calm_down", None)]


def test_palms_together_is_a_namaste():
    from app.perception.vision.body import BodyLanguageAnalyzer
    a = BodyLanguageAnalyzer()
    names = []
    for i in range(30):
        pts = [0.0] * (33 * 4)
        def put(k, x, y):
            pts[k * 4:k * 4 + 4] = [x, y, 0.0, 0.99]
        put(0, 0.5, 0.30)                       # nose
        put(7, 0.56, 0.29); put(8, 0.44, 0.29)  # ears
        put(9, 0.52, 0.34); put(10, 0.48, 0.34)
        put(11, 0.62, 0.45); put(12, 0.38, 0.45)  # shoulders
        put(13, 0.60, 0.62); put(14, 0.40, 0.62)  # elbows
        put(15, 0.51, 0.55); put(16, 0.49, 0.55)  # wrists together at the chest
        names += [e.name for e in a.update(pts, i * 80.0)]
    assert names == ["namaste"]
