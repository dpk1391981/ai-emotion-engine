"""Tone of voice, face+voice fusion, active listening and turn-taking."""

import pytest

from app.config import Settings
from app.conversation.checkins import PAUSE_S, VOICE_RULES, CheckInPolicy
from app.core.protocol import AIAction, VoiceFeatures
from app.core.session import Session
from app.emotion.engine import BASELINE, EmotionStateEngine
from app.perception.audio.prosody import SILENCE, VoiceEstimate, VoiceToneEstimator
from app.perception.fusion import fuse
from app.perception.vision.expression import ExpressionEstimate

from .conftest import recv

NORMAL = dict(level_db=-30, noise_db=-60, pitch_hz=140, pitch_semitone_std=2.5,
              voiced_ratio=0.7, centroid_hz=1500, hf_ratio=0.6, rhythm_hz=4.5,
              rhythm_strength=0.1, mod_depth_db=6)
ANGRY = dict(NORMAL, level_db=-18, pitch_hz=210, pitch_semitone_std=4.5, hf_ratio=1.5)
SOFT = dict(NORMAL, level_db=-40, pitch_hz=118, pitch_semitone_std=1.0, hf_ratio=0.35)
LAUGH = dict(NORMAL, level_db=-24, pitch_hz=190, rhythm_hz=5.0, rhythm_strength=0.8,
             mod_depth_db=20, voiced_ratio=0.5)


def feed(est, kind, seconds, t0, speaking=True, hz=10, ai_speaking=False):
    out = None
    for i in range(int(seconds * hz)):
        f = VoiceFeatures(type="voice.features", seq=i, ts=t0 + i * 1000 / hz, speaking=speaking,
                          speech_s=i / hz, ai_speaking=ai_speaking, **kind)
        out = est.update(f, t0 + i * 1000 / hz)
    return out, t0 + seconds * 1000


def warmed():
    est = VoiceToneEstimator()
    _, t = feed(est, NORMAL, 6, 0)  # learns the speaker's normal voice
    return est, t


# ------------------------------------------------------------------ tone

def test_normal_voice_is_calm():
    est, _ = warmed()
    v, _ = feed(est, NORMAL, 2, 6000)
    assert v.dominant == "calm" and v.confidence > 0.6


@pytest.mark.parametrize(
    "kind,expected", [(ANGRY, "agitated"), (SOFT, "soft"), (LAUGH, "laughing")]
)
def test_tones_relative_to_the_speakers_normal_voice(kind, expected):
    est, t = warmed()
    v, _ = feed(est, kind, 2, t)
    assert v.dominant == expected, v.scores


def test_silence_and_own_voice_are_ignored():
    est, t = warmed()
    v, t = feed(est, ANGRY, 2, t, speaking=False)
    assert v.dominant == "silent" and not v.speaking
    v, _ = feed(est, ANGRY, 2, t, ai_speaking=True)  # the avatar talking, picked up by the mic
    assert v.dominant == "silent"


def test_noisy_room_lowers_confidence():
    est, t = warmed()
    noisy = dict(NORMAL, noise_db=-38)
    v, _ = feed(est, noisy, 2, t)
    assert v.confidence < 0.4


def test_brief_shout_does_not_move_the_baseline_much():
    est, t = warmed()
    before = est.baseline.level
    feed(est, ANGRY, 3, t)
    assert abs(est.baseline.level - before) < 1.5


# ------------------------------------------------------------------ fusion

def face(dominant="neutral", score=0.8, conf=0.9, valence=0.0):
    scores = dict.fromkeys(("smiling", "laughing", "surprised", "frowning", "sad"), 0.0)
    if dominant != "neutral":
        scores[dominant] = score
    return ExpressionEstimate(scores=scores, dominant=dominant, intensity=score, confidence=conf,
                              valence=valence, arousal=0.5)


def voice(**scores):
    base = dict.fromkeys(("calm", "agitated", "soft", "laughing"), 0.0)
    base.update(scores)
    return VoiceEstimate(True, base, max(base, key=base.get), 0.9, 0.0, 0.0, 2.0)


def test_raised_voice_with_neutral_face_reads_as_upset():
    f = fuse(face(), voice(agitated=0.8))
    assert f.label == "upset" and f.sources["frowning"] == "voice"


def test_raised_voice_with_smile_reads_as_happy_not_upset():
    f = fuse(face("smiling", valence=0.7), voice(agitated=0.8))
    assert f.label == "happy" and f.evidence["frowning"] < 0.25


def test_two_cues_reinforce_each_other():
    sad_face = fuse(face("sad", score=0.5), None).evidence["sad"]
    both = fuse(face("sad", score=0.5), voice(soft=0.7)).evidence["sad"]
    assert both > sad_face + 0.2 and both <= 1.0


def test_laughter_heard_without_seeing_a_face():
    f = fuse(None, voice(laughing=0.8))
    assert f.label == "laughing"


# ------------------------------------------------------------------ engine

def test_being_scolded_by_voice_alone_gets_a_calm_caring_response():
    eng = EmotionStateEngine()
    state = None
    for i in range(50):
        state = eng.tick(0.1, face(), i / 10, voice(agitated=0.85))
    assert state.dominant in {"empathy", "calmness", "sadness"}
    assert state.emotions["happiness"] < BASELINE["happiness"]
    assert "sound upset" in state.reason


def test_active_listening_nods_while_you_talk():
    eng = EmotionStateEngine()
    talking = VoiceEstimate(True, dict(calm=0.9, agitated=0, soft=0, laughing=0), "calm", 0.8,
                            0.0, 0.0, 0.0)
    nods = 0
    for i in range(120):  # 12 s of talking
        talking.speech_s = i / 10
        eng.tick(0.1, face(), i / 10, talking)
        nods += sum(a.action == "listen" for a in eng.drain_actions())
    assert 2 <= nods <= 4
    for i in range(120, 200):  # silence: no more nods
        eng.tick(0.1, face(), i / 10, SILENCE)
        assert not [a for a in eng.drain_actions() if a.action == "listen"]


def test_listening_nods_say_nothing():
    eng = EmotionStateEngine()
    talking = VoiceEstimate(True, dict(calm=1, agitated=0, soft=0, laughing=0), "calm", 0.8,
                            0.0, 0.0, 10.0)
    said = []
    for i in range(80):
        eng.tick(0.1, face(), i / 10, talking)
        said += [a.say for a in eng.drain_actions() if a.action == "listen"]
    assert said and all(s is None for s in said)  # the greeting wave speaks; not counted


# ------------------------------------------------------------------ turn-taking

def upset_voice(held_s):
    return VoiceEstimate(True, dict(calm=0.1, agitated=0.8, soft=0, laughing=0), "agitated",
                         0.8, 8.0, 3.0, held_s, held_ms=held_s * 1000)


def test_never_interrupts_and_asks_after_the_pause():
    p = CheckInPolicy()
    neutral = face()
    neutral = ExpressionEstimate(**{**neutral.__dict__, "face_present": True})
    for i in range(30):  # 3 s of upset talking
        assert p.update(neutral, 0, 100 + i / 10, upset_voice(i / 10)) is None
    asked = []
    for i in range(30, 50):  # silence afterwards
        ci = p.update(neutral, 0, 100 + i / 10, SILENCE)
        if ci:
            asked.append((i / 10, ci))
    assert len(asked) == 1
    t, ci = asked[0]
    assert t >= 3.0 + PAUSE_S - 0.11 and ci.kind == "voice_agitated"
    assert ci.say in VOICE_RULES["agitated"].phrases


def test_excited_voice_with_a_smile_is_not_asked_about():
    p = CheckInPolicy()
    happy = face("smiling", valence=0.7)
    for i in range(30):
        p.update(happy, 0, 100 + i / 10, upset_voice(i / 10))
    asked = [p.update(happy, 0, 103 + i / 10, SILENCE) for i in range(20)]
    assert not any(c and c.kind == "voice_agitated" for c in asked)


# ------------------------------------------------------------------ wiring

def test_session_reports_voice_and_responds(monkeypatch):
    clock = [5000.0]
    monkeypatch.setattr("app.core.session.time.monotonic", lambda: clock[0])
    s = Session(settings=Settings(env="test", state_file="", tts_provider="none"))
    statuses, actions = [], []
    for i, kind in enumerate([NORMAL] * 60 + [ANGRY] * 30):
        clock[0] += 0.1
        f = VoiceFeatures(type="voice.features", seq=i, ts=clock[0] * 1000, speaking=True,
                          speech_s=i / 10, **kind)
        statuses += [m for m in s.handle(f) if m.type == "perception.voice"]
        actions += [m for m in s.tick() if isinstance(m, AIAction)]
    assert statuses[-1].dominant == "agitated" and statuses[-1].fused["label"] == "upset"
    assert any(a.action == "listen" for a in actions)  # nodding along while hearing you


def test_voice_features_over_websocket(client):
    with client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "voice.features", "seq": 1, "ts": 1000, "speaking": True,
                      "speech_s": 0.5, **NORMAL})
        msg = recv(ws, "perception.voice")
        assert msg["speaking"] is True and set(msg["scores"]) == {"calm", "agitated", "soft",
                                                                 "laughing"}


def test_slow_speech_with_pauses_counts_as_one_turn():
    """Sad speech is slow with ~1 s pauses between sentences: still one turn, still asked."""
    p = CheckInPolicy()
    neutral = face()
    soft = VoiceEstimate(True, dict(calm=0.2, agitated=0, soft=0.8, laughing=0), "soft", 0.8,
                         -8.0, -3.0, 1.0)
    t, asked = 100.0, []
    for _ in range(3):  # three sentences of 1.4 s, each followed by a 1.0 s pause
        for _ in range(42):
            asked.append(p.update(neutral, 0, t, soft))
            t += 1 / 30
        for _ in range(30):
            asked.append(p.update(neutral, 0, t, SILENCE))
            t += 1 / 30
    assert not any(asked)  # never interrupts, and short pauses don't end the turn
    after = [p.update(neutral, 0, t + i / 30, SILENCE) for i in range(60)]
    fired = [c for c in after if c]
    assert len(fired) == 1 and fired[0].kind == "voice_soft"
