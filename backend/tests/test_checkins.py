"""Proactive check-ins: when the AI asks, when it stays quiet, and the session wiring."""

import pytest

from app.config import Settings
from app.conversation.checkins import CheckInPolicy
from app.conversation.phrases import all_phrases
from app.core.protocol import AIAction, FaceFeatures
from app.core.session import Session
from app.perception.vision.expression import ABSENT, ExpressionEstimate

from .conftest import face_frame


def est(dominant="neutral", held_s=0.0, conf=0.9):
    scores = dict.fromkeys(("smiling", "laughing", "surprised", "frowning", "sad"), 0.0)
    if dominant != "neutral":
        scores[dominant] = 0.8
    return ExpressionEstimate(scores=scores, dominant=dominant, intensity=0.8, confidence=conf,
                              valence=0, arousal=0, held_ms=held_s * 1000)


def run(policy, dominant, seconds, t0, yaw=0.0, conf=0.9, hz=15):
    fired = []
    for i in range(int(seconds * hz)):
        ci = policy.update(est(dominant, held_s=i / hz, conf=conf), yaw, t0 + i / hz)
        if ci:
            fired.append(ci)
    return fired, t0 + seconds


def test_surprise_gets_asked_about_after_a_moment():
    p = CheckInPolicy()
    fired, _ = run(p, "surprised", 1.0, t0=100)
    assert len(fired) == 1 and fired[0].kind == "surprised" and "?" in fired[0].say


def test_brief_expression_is_not_asked_about():
    p = CheckInPolicy()
    fired, _ = run(p, "surprised", 0.3, t0=100)
    assert fired == []


def test_one_question_per_episode():
    p = CheckInPolicy()
    fired, _ = run(p, "sad", 90, t0=100)  # sad for a minute and a half
    assert [c.kind for c in fired] == ["sad"]


def test_new_episode_after_cooldown_can_ask_again():
    p = CheckInPolicy()
    fired1, t = run(p, "sad", 4, t0=100)
    _, t = run(p, "neutral", 70, t0=t)
    fired2, _ = run(p, "sad", 4, t0=t)
    assert len(fired1) == 1 and len(fired2) == 1


def test_low_confidence_is_not_asked_about():
    p = CheckInPolicy()
    fired, _ = run(p, "sad", 5, t0=100, conf=0.2)
    assert fired == []


def test_global_gap_after_other_speech():
    p = CheckInPolicy()
    p.note_activity(100.0)  # e.g. the AI just waved hello
    fired, t = run(p, "surprised", 5, t0=100)
    assert fired == []  # within 10 s of other speech
    fired, _ = run(p, "neutral", 1, t0=t)
    fired, _ = run(p, "surprised", 1, t0=112)
    assert [c.kind for c in fired] == ["surprised"]


def test_looking_away_is_noticed():
    p = CheckInPolicy()
    fired, _ = run(p, "neutral", 3, t0=100, yaw=40)
    assert [c.kind for c in fired] == ["look_away"]


def test_long_quiet_offers_to_talk_but_not_repeatedly():
    p = CheckInPolicy()
    fired, _ = run(p, "neutral", 120, t0=100, hz=2)
    assert [c.kind for c in fired] == ["quiet"]


def test_absence_resets_presence():
    p = CheckInPolicy()
    assert p.update(ABSENT, None, 100.0) is None


def test_every_phrase_is_prepared_for_the_voice():
    phrases = all_phrases()
    assert "Whoa! What happened?" in phrases and "Namaste! Oh, hello!" in phrases
    assert len(phrases) == len(set(phrases))


def test_session_asks_out_loud(monkeypatch: pytest.MonkeyPatch):
    """Wiring: a held surprised face in a live session produces a spoken question."""
    clock = [1000.0]
    monkeypatch.setattr("app.core.session.time.monotonic", lambda: clock[0])
    s = Session(settings=Settings(env="test", state_file="", tts_provider="none"))
    surprised = {"browInnerUp": 0.7, "browOuterUpLeft": 0.7, "browOuterUpRight": 0.7,
                 "eyeWideLeft": 0.5, "eyeWideRight": 0.5, "jawOpen": 0.4,
                 "mouthSmileLeft": 0.0, "mouthSmileRight": 0.0}
    neutral = dict.fromkeys(surprised, 0.0)
    said = []
    for i in range(15 * 16):  # 16 s at 15 Hz
        clock[0] += 1 / 15
        bs = surprised if i >= 15 * 14 else neutral  # surprised for the last 2 s
        frame = FaceFeatures.model_validate(face_frame(seq=i, ts=clock[0] * 1000, blendshapes=bs))
        s.handle(frame)
        said += [m.say for m in s.tick() if isinstance(m, AIAction) and m.say]
    assert said[0] == "Namaste! Oh, hello!"  # the greeting comes first
    assert any("happened" in x or "What was that" in x for x in said[1:])


def test_a_flickering_sad_face_is_still_asked_about():
    """Real sad faces flicker between sad and neutral; that must not restart the clock."""
    p = CheckInPolicy()
    fired, t = [], 100.0
    for i in range(int(6 * 15)):
        dom = "neutral" if i % 10 in (3, 7) else "sad"  # a dropout every few frames
        ci = p.update(est(dom, held_s=0.3), 0.0, t + i / 15)
        if ci:
            fired.append(ci)
    assert [c.kind for c in fired] == ["sad"] and "?" in fired[0].say


# ------------------------------------------------------------------ live calls: sudden changes

def call(policy, dominant, seconds, t0, talking=False, ai_talking=False, conf=0.9, hz=15):
    from app.perception.audio.prosody import VoiceEstimate
    fired = []
    for i in range(int(seconds * hz)):
        voice = VoiceEstimate(speaking=True, scores={"calm": 0.8}, dominant="calm",
                              confidence=0.7, level_rel_db=0.0, pitch_rel_st=None, speech_s=2.0) if talking else None
        ci = policy.update(est(dominant, held_s=i / hz, conf=conf), 0.0, t0 + i / hz, voice,
                           conversation_active=True, live_call=True, ai_talking=ai_talking)
        if ci:
            fired.append(ci)
    return fired, t0 + seconds


def test_in_a_call_a_sudden_surprise_is_passed_on_at_once_even_while_talking():
    """User's request: when their face suddenly changes in a conversation, Arjun should notice.
    In a call the browser times the words (never over the user), so the notice goes at once,
    with what the face changed from."""
    p = CheckInPolicy()
    p.note_ai_speaking(True, 100.0)  # Arjun was just talking...
    p.note_ai_speaking(False, 101.0)
    _, t = call(p, "smiling", 3, t0=101)
    fired, _ = call(p, "surprised", 0.6, t0=t, talking=True)
    assert [c.kind for c in fired] == ["surprised"]
    assert "from smiling to surprised" in fired[0].detail and "while they were talking" in fired[0].detail


def test_in_a_call_a_flicker_is_not_a_change_and_changes_are_spaced_out():
    p = CheckInPolicy()
    _, t = call(p, "neutral", 2, t0=100)
    fired, t = call(p, "surprised", 0.2, t0=t)  # a flicker
    assert fired == []
    _, t = call(p, "neutral", 2, t0=t)
    fired, t = call(p, "sad", 1.5, t0=t, ai_talking=True)
    assert [c.kind for c in fired] == ["sad"] and "while you were talking" in fired[0].detail
    fired, _ = call(p, "fear", 1.5, t0=t)  # 1.5 s later: too soon after the last one
    assert fired == []


def test_without_a_call_check_ins_still_wait_for_a_pause():
    p = CheckInPolicy()
    fired, _ = run(p, "neutral", 1, t0=100)
    from app.perception.audio.prosody import VoiceEstimate
    talking = VoiceEstimate(speaking=True, scores={"calm": 0.8}, dominant="calm", confidence=0.7,
                            level_rel_db=0.0, pitch_rel_st=None, speech_s=2.0)
    fired = [ci for i in range(30) if (ci := p.update(est("surprised"), 0.0, 101 + i / 15, talking))]
    assert fired == []
