"""Realtime (speech-to-speech): short-lived keys, live turns, one voice for everything."""

import pytest

from app.config import Settings
from app.conversation.realtime import RealtimeMinter, RealtimeUnavailable
from app.core.protocol import RealtimeState, RealtimeTurn
from app.core.session import SessionManager


class _Resp:
    def __init__(self, status, data):
        self.status_code, self._data = status, data

    def json(self):
        return self._data


class FakeOpenAI:
    def __init__(self, status=200):
        self.status, self.calls = status, []

    async def post(self, url, headers, json):
        self.calls.append((url, json))
        if self.status != 200:
            return _Resp(self.status, {"error": {"message": "nope"}})
        return _Resp(200, {"value": "ek_test", "expires_at": 123})


def settings(**kw):
    return Settings(env="test", state_file="", tts_provider="none",
                    openai_api_key="sk-test", **kw)


async def test_mints_a_short_lived_key_with_our_session_settings():
    fake = FakeOpenAI()
    m = RealtimeMinter(settings(realtime_voice="cedar"), client=fake)
    out = await m.mint()
    assert out["key"] == "ek_test" and out["voice"] == "cedar" and "Arjun" in out["instructions"]
    url, body = fake.calls[0]
    assert url.endswith("/v1/realtime/client_secrets")
    assert body["expires_after"]["seconds"] <= 600
    td = body["session"]["audio"]["input"]["turn_detection"]
    assert td["type"] == "semantic_vad" and td["create_response"] is False
    assert body["session"]["audio"]["input"]["transcription"]["model"]


async def test_cost_guard_and_missing_key():
    m = RealtimeMinter(settings(realtime_sessions_per_hour=1), client=FakeOpenAI())
    await m.mint()
    with pytest.raises(RealtimeUnavailable):
        await m.mint()
    with pytest.raises(RealtimeUnavailable):
        await RealtimeMinter(Settings(env="test", state_file="", openai_api_key=None)).mint()


async def test_openai_refusal_is_reported():
    with pytest.raises(RealtimeUnavailable, match="refused"):
        await RealtimeMinter(settings(), client=FakeOpenAI(401)).mint()


async def test_live_turns_reach_the_chat_and_the_emotion_engine_and_check_ins_use_the_call_voice():
    mgr = SessionManager(settings())
    s = mgr.create()
    sent = []
    s.conversation.emit = sent.append
    assert s.conversation.status().realtime
    s.handle(RealtimeState(type="realtime.state", state="idle"))
    assert s.conversation.realtime_live
    before = s.engine.emotions["happiness"]
    s.handle(RealtimeTurn(type="realtime.turn", role="user", text="I got the job, I'm so happy!"))
    s.handle(RealtimeTurn(type="realtime.turn", role="ai", text="Arre wah, congratulations!"))
    turns = [m for m in sent if m.type == "conversation.turn"]
    assert [t.role for t in turns] == ["user", "ai"]
    assert s.engine.emotions["happiness"] > before
    assert list(s.conversation.history)[-1] == ("ai", "Arre wah, congratulations!")
    # a laugh is not a turn
    s.handle(RealtimeTurn(type="realtime.turn", role="user", text="Hahaha"))
    assert len([m for m in sent if m.type == "conversation.turn"]) == 2
    # something the AI says on its own goes to the call's voice
    s.engine._plan_action("wave", "Hello!", 0.0)
    out = s.tick()
    assert any(m.type == "realtime.say" and m.text == "Hello!" for m in out)
    s.engine.ask("comfort", "You look sad.", "r", "sad", 100.0)
    out = s.tick()
    says = [m for m in out if m.type == "realtime.say"]
    assert says and "what happened" in says[0].prompt and "Never say they ARE sad" in says[0].prompt
    assert not any(m.type == "ai.action" and m.say for m in out)
    s.handle(RealtimeState(type="realtime.state", state="thinking"))
    assert any(a.action == "nod" for a in s.engine.drain_actions())  # instant acknowledgement
    await mgr.close(s.id)


def test_session_endpoint_refuses_other_websites(client):
    r = client.post("/api/realtime/session", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403


# ------------------------------------------------------------------ the emotional brain in a call

async def test_in_a_call_nothing_noticed_is_lost_because_the_call_is_busy():
    from app.perception.vision.gestures import GestureEvent
    mgr = SessionManager(settings())
    s = mgr.create()
    s.handle(RealtimeState(type="realtime.state", state="listening"))  # someone has the floor
    assert s.conversation.realtime_live
    s.engine.on_gesture("wave", 0.9, 0.0)  # a wave: worth words
    says = [m for m in s.tick() if m.type == "realtime.say"]
    assert says and says[0].kind == "wave" and says[0].speak  # the browser times it
    # a nod: no words of its own, but the voice must know for its next reply
    notes = [m for m in s._on_gesture(GestureEvent("nod", 0.8, 0.0)) if m.type == "realtime.say"]
    assert notes and notes[0].kind == "nod" and not notes[0].speak and "yes" in notes[0].prompt
    await mgr.close(s.id)


async def test_a_sad_face_brings_a_gentle_what_happened_during_a_call(monkeypatch):
    import app.core.session as S
    from app.perception.vision.expression import EXPRESSIONS, ExpressionEstimate
    clock = [1000.0]
    monkeypatch.setattr(S.time, "monotonic", lambda: clock[0])
    mgr = SessionManager(settings())
    s = mgr.create()
    s.handle(RealtimeState(type="realtime.state", state="listening"))  # busy, as calls usually are
    scores = dict.fromkeys(EXPRESSIONS, 0.0)
    scores["sad"] = 0.5
    sad = ExpressionEstimate(scores=scores, dominant="sad", intensity=0.5, confidence=0.9,
                             valence=-0.5, arousal=0.2)
    calm = ExpressionEstimate(scores=dict.fromkeys(EXPRESSIONS, 0.0), dominant="neutral",
                              intensity=1.0, confidence=0.9, valence=0.0, arousal=0.1)
    for _ in range(240):  # 12 s calm: he greets you, then a pause before any check-in
        clock[0] += 0.05
        s._perceived, s._perceived_at = calm, clock[0]
        s.tick()
    says = []
    for _ in range(80):  # 4 s of a sad face
        clock[0] += 0.05
        s._perceived, s._perceived_at = sad, clock[0]
        says += [m for m in s.tick() if m.type == "realtime.say"]
    assert says and says[0].kind == "sad" and says[0].speak
    assert "what happened" in says[0].prompt
    await mgr.close(s.id)


def test_a_shrug_while_talking_is_just_talking():
    from app.core.protocol import BodyFeatures
    from app.perception.audio.prosody import VoiceEstimate
    from tests.test_body_pose import BASE, L_SH, R_SH, pose
    import time as _t
    mgr = SessionManager(settings())
    s = mgr.create()
    seq = [0]

    def feed(pts, seconds, t0):
        names = []
        for i in range(int(seconds * 15)):
            seq[0] += 1
            out = s._on_body(BodyFeatures(type="body.features", seq=seq[0], ts=t0 + i * 66.0, points=pts))
            names += [m.label for m in out if m.type == "timeline.event"]
        return names, t0 + seconds * 1000
    _, t = feed(pose(), 2.0, 0.0)
    s._voice_est = VoiceEstimate(speaking=True, scores={"calm": 0.8, "agitated": 0.0, "soft": 0.0,
                                                        "laughing": 0.0},
                                 dominant="calm", confidence=0.8, level_rel_db=0.0,
                                 pitch_rel_st=None, speech_s=2.0)
    s._voice_at = _t.monotonic()
    up = {L_SH: (0.62, 0.515), R_SH: (0.38, 0.515)}
    names, _ = feed(pose(at={**BASE, **up}), 0.3, t)
    assert "shrug" not in names


def test_noise_reduction_suits_the_microphone():
    m = RealtimeMinter(settings())
    noise = lambda cfg: cfg["audio"]["input"].get("noise_reduction")  # noqa: E731
    assert noise(m.session_config()) == {"type": "far_field"}  # laptop / room mic by default
    assert noise(m.session_config("near_field")) == {"type": "near_field"}  # headset, phone
    assert noise(m.session_config("nonsense")) == {"type": "far_field"}
    assert noise(RealtimeMinter(settings(realtime_noise_reduction="off")).session_config()) is None


async def test_in_a_call_a_sudden_change_of_face_reaches_the_voice_at_once(monkeypatch):
    """User's request: with the Realtime call on, every change of emotion must be noticed and
    answered. Smiling, then suddenly surprised while they talk: the call's voice is told at
    once, with what the face changed from (the browser holds it for the next reply)."""
    import app.core.session as S
    from app.perception.audio.prosody import VoiceEstimate
    from app.perception.vision.expression import EXPRESSIONS, ExpressionEstimate
    clock = [1000.0]
    monkeypatch.setattr(S.time, "monotonic", lambda: clock[0])
    mgr = SessionManager(settings())
    s = mgr.create()
    s.handle(RealtimeState(type="realtime.state", state="idle"))

    def face(label):
        scores = dict.fromkeys(EXPRESSIONS, 0.0)
        if label != "neutral":
            scores[label] = 0.8
        return ExpressionEstimate(scores=scores, dominant=label, intensity=0.8, confidence=0.9,
                                  valence=0.5 if label == "smiling" else 0.0, arousal=0.3)
    says = []
    for _ in range(80):  # 4 s smiling (his greeting comes and goes)
        clock[0] += 0.05
        s._perceived, s._perceived_at = face("smiling"), clock[0]
        s.tick()
    s._voice_est = VoiceEstimate(speaking=True, scores={"calm": 0.8}, dominant="calm",
                                 confidence=0.8, level_rel_db=0.0, pitch_rel_st=None, speech_s=1.0)
    for _ in range(20):  # 1 s suddenly surprised, while talking
        clock[0] += 0.05
        s._voice_at = clock[0]
        s._perceived, s._perceived_at = face("surprised"), clock[0]
        says += [m for m in s.tick() if m.type == "realtime.say"]
    assert [m.kind for m in says] == ["surprised"] and says[0].speak
    assert "from smiling to surprised" in says[0].prompt and "while they were talking" in says[0].prompt
    await mgr.close(s.id)


async def test_talking_to_someone_else_is_not_answered():
    """Turned away and speaking: the browser is told (side_talk) so the call holds its reply,
    and the call's voice gets a note that those words were not for it."""
    from app.core.protocol import FaceFeatures, VoiceFeatures
    from tests.conftest import face_frame
    mgr = SessionManager(settings())
    s = mgr.create()
    s.handle(RealtimeState(type="realtime.state", state="listening"))
    out = []
    for i in range(40):  # 4 s, head turned 45 degrees, speaking
        ts = 10_000 + i * 100
        s.handle(FaceFeatures.model_validate(face_frame(seq=i, ts=ts, head_pose={"yaw": 45.0, "pitch": 0.0, "roll": 0.0})))
        out += s.handle(VoiceFeatures(type="voice.features", seq=i, ts=ts, speaking=True, speech_s=i / 10,
                                      level_db=-30, noise_db=-55, pitch_hz=140, pitch_semitone_std=2,
                                      voiced_ratio=0.8, centroid_hz=1500, hf_ratio=0.5, rhythm_hz=None,
                                      rhythm_strength=0, mod_depth_db=10, ai_speaking=False))
    assert [m for m in out if m.type == "perception.voice"][-1].side_talk
    notes = [m for m in out if m.type == "realtime.say" and m.kind == "talking_to_someone"]
    assert notes and not notes[0].speak and "NOT for you" in notes[0].prompt
    await mgr.close(s.id)


def test_the_call_voice_can_move_his_body_and_face():
    """User's request: "when I say dance or move or say hello, can he do it?" The Realtime
    voice gets a `perform` tool (OpenAI function calling) and is told to use it."""
    cfg = RealtimeMinter(settings()).session_config()
    tool = cfg["tools"][0]
    assert tool["name"] == "perform" and cfg["tool_choice"] == "auto"
    props = tool["parameters"]["properties"]
    assert {"dance", "spin", "wave", "namaste", "flying_kiss", "salute"} <= set(props["action"]["enum"])
    assert {"smile", "sad", "surprised", "laugh"} <= set(props["expression"]["enum"])
    assert "call the `perform` tool" in cfg["instructions"]


async def test_a_perform_call_makes_him_dance_and_smile():
    from app.core.protocol import RealtimeAction
    mgr = SessionManager(settings())
    s = mgr.create()
    s.handle(RealtimeState(type="realtime.state", state="speaking"))
    happy_before = s.engine.emotions["happiness"]
    s.handle(RealtimeAction(type="realtime.action", action="dance", expression="smile"))
    out = s.tick()
    acts = [m for m in out if m.type == "ai.action"]
    assert acts and acts[0].action == "dance" and acts[0].duration_ms >= 5000
    face = [m for m in out if m.type == "ai.state"][0].face
    assert face["mouth_curve"] > 0.7  # acting the smile he was asked for
    assert s.engine.emotions["happiness"] > happy_before  # and dancing is fun
    s.handle(RealtimeAction(type="realtime.action", action="hug", expression=None))
    assert [m.action for m in s.tick() if m.type == "ai.action"] == ["open_arms"]
    s.handle(RealtimeAction(type="realtime.action", action="rm -rf", expression="evil"))  # unknown: ignored
    assert not [m for m in s.tick() if m.type == "ai.action"]
    await mgr.close(s.id)


async def test_a_flying_kiss_is_blown_back():
    from app.perception.vision.gestures import GestureEvent
    mgr = SessionManager(settings())
    s = mgr.create()
    s.handle(RealtimeState(type="realtime.state", state="idle"))
    s._on_gesture(GestureEvent("flying_kiss", 0.8, 0.0))
    out = s.tick()
    assert [m.action for m in out if m.type == "ai.action"] == ["flying_kiss"]
    say = [m for m in out if m.type == "realtime.say"][0]
    assert say.kind == "flying_kiss" and "don't call perform" in say.prompt
    await mgr.close(s.id)
