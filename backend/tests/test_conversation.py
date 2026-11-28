"""Conversation: turn-taking, barge-in, the engine's authority over emotions, memory
consent, context for the model, providers and fallbacks."""

import asyncio
import json
import shutil
import struct

import httpx
import pytest

from app.config import Settings
from app.conversation.checkins import CheckInPolicy
from app.conversation.llm import LLMError, OfflineCompanion, OpenAICompatibleLLM, ReplyRequest
from app.conversation.manager import ConversationManager, speakable
from app.conversation.memory import ConversationMemory
from app.conversation.prompt import SIGNAL_NOTE, SYSTEM_PROMPT, build_messages
from app.conversation.stt import NullSTT, Transcript, pcm16_to_float
from app.core.protocol import (
    AISpeech,
    AIStop,
    ConversationStatus,
    ConversationTurn,
    FaceFeatures,
)
from app.core.session import SessionManager
from app.emotion.engine import AI_EMOTIONS, BASELINE, MEANING_MAX_STEP, EmotionStateEngine
from app.perception.audio.prosody import VoiceEstimate

from .conftest import face_frame, recv
from .test_tts import FakeTTS


class Clock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


class ScriptedLLM:
    name = "scripted"
    model = "test"
    available = True

    def __init__(self, chunks: list[str], delay: float = 0.0, fail: bool = False) -> None:
        self.chunks, self.delay, self.fail = chunks, delay, fail
        self.requests: list[ReplyRequest] = []

    async def stream(self, req: ReplyRequest):
        self.requests.append(req)
        if self.fail:
            raise LLMError("service down")
        for c in self.chunks:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield c

    async def complete(self, messages, max_tokens) -> str:
        return "Likes chess. Had an exam this week."


class FakeSTT:
    name, model, available, ready = "fake", "test", True, True

    def __init__(self, text: str = "I got the job!") -> None:
        self.text = text

    async def prepare(self) -> None:
        return None

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript:
        return Transcript(self.text, 0.9, len(pcm) / 2 / sample_rate)


HEADER = '{"valence": 0.2, "arousal": 0.3, "intent": "small_talk", "intensity": 0.3}\n'


def make(llm=None, stt=None, memory=None, clock=None):
    engine = EmotionStateEngine()
    out: list = []
    m = ConversationManager(
        llm=llm or OfflineCompanion(), stt=stt or NullSTT(), tts=FakeTTS(),
        memory=memory or ConversationMemory(None), engine=engine,
        context_fn=lambda: {"note": SIGNAL_NOTE}, clock=clock or Clock(),
    )
    m.emit = out.append
    return m, engine, out


async def drain(m: ConversationManager) -> None:
    for _ in range(50):
        pending = [t for t in m._tasks if not t.done()]
        if not pending:
            return
        await asyncio.wait(pending, timeout=0.5)


def turns(out, role):
    return [x for x in out if isinstance(x, ConversationTurn) and x.role == role]


# ------------------------------------------------------------------ replies

async def test_typed_message_gets_a_spoken_reply():
    m, _, out = make()
    m.on_text("hello there")
    await drain(m)
    user = turns(out, "user")
    ai = turns(out, "ai")
    speech = [x for x in out if isinstance(x, AISpeech)]
    assert user[-1].final and user[-1].text == "hello there"
    assert ai and speech and speech[0].reply_id == ai[0].reply_id == 1
    assert [r for r, _ in m.history] == ["user", "ai"]


async def test_sentences_stream_in_order_and_are_speakable():
    llm = ScriptedLLM([HEADER, "Sure! ", "**This** is", " great. And ", "🎉 more."])
    m, _, out = make(llm)
    m.on_text("tell me something")
    await drain(m)
    ai = turns(out, "ai")
    assert [t.text for t in ai] == ["Sure!", "This is great.", "And more."]
    assert [t.seq for t in ai] == [0, 1, 2]
    assert speakable("# Hi *there* `x` 😀") == "Hi there x"


async def test_first_sentence_is_spoken_before_the_model_finishes():
    """Low latency: speech starts after the first sentence, not after the whole reply."""
    llm = ScriptedLLM([HEADER, "First sentence. ", "Second ", "sentence ", "is slow."], delay=0.05)
    m, _, out = make(llm)
    m.on_text("go")
    for _ in range(40):
        await asyncio.sleep(0.02)
        if any(isinstance(x, AISpeech) for x in out):
            break
    first = [x for x in out if isinstance(x, AISpeech)]
    assert first and first[0].seq == 0
    assert not any(t.text.startswith("Second") for t in turns(out, "ai"))
    await drain(m)


# ------------------------------------------------------------------ emotion authority

async def test_model_appraisal_is_only_evidence_and_is_bounded():
    """A model claiming extreme values or trying to set emotions cannot take control."""
    evil = ('{"valence": -50, "intent": "insult", "intensity": 99, "happiness": 1, '
            '"set_emotion": "rage", "your_simulated_emotions": {"anger": 1}}\n')
    m, engine, _ = make(ScriptedLLM([evil, "Okay."]))
    before = dict(engine.emotions)
    m.on_text("hmm")
    await drain(m)
    for e in AI_EMOTIONS:
        assert abs(engine.emotions[e] - before[e]) <= MEANING_MAX_STEP + 0.05
    assert set(engine.emotions) == set(AI_EMOTIONS)  # no new emotion such as "anger"
    assert engine.emotions["happiness"] < before["happiness"]
    assert "calm" in engine.reason


async def test_insult_hurts_but_never_makes_it_hostile():
    m, engine, _ = make()
    m.on_text("You are stupid and useless!")
    await drain(m)
    assert engine.emotions["empathy"] > BASELINE["empathy"]
    assert engine.emotions["calmness"] > BASELINE["calmness"]
    assert engine.emotions["excitement"] <= BASELINE["excitement"]
    assert engine.emotions["happiness"] < BASELINE["happiness"]


async def test_engine_reacts_to_meaning_before_the_model_answers():
    m, engine, _ = make(ScriptedLLM([HEADER, "I hear you."], delay=0.3))
    m.on_text("I failed my exam and I'm sad")
    await asyncio.sleep(0.05)  # the model hasn't produced anything yet
    assert engine.emotions["empathy"] > BASELINE["empathy"] + 0.1
    await drain(m)


async def test_good_news_makes_it_happy():
    m, engine, _ = make()
    m.on_text("I got the job!!")
    await drain(m)
    assert engine.emotions["happiness"] > BASELINE["happiness"] + 0.2


# ------------------------------------------------------------------ turn-taking

async def test_waits_for_the_user_to_finish_speaking():
    clock = Clock()
    m, _, out = make(stt=FakeSTT("I passed my driving test"), clock=clock)
    m.set_consent(listen=True, remember=False)
    m.on_voice(True, 1.0, 25, False, clock.t)
    m.on_audio(b"\x00\x00" * 16000, 16000)
    await drain(m)  # transcribed, but the user is still talking
    m.tick(clock.t)
    assert not turns(out, "ai")
    clock.t += 0.1
    m.on_voice(False, 0.0, 25, False, clock.t)
    clock.t += 0.5
    m.tick(clock.t)  # a short pause is not the end of the turn
    assert m._reply_task is None
    clock.t += 1.0
    m.tick(clock.t)
    await drain(m)
    assert turns(out, "ai")


async def test_barge_in_stops_it_talking():
    llm = ScriptedLLM([HEADER, "One. ", "Two. ", "Three. ", "Four. ", "Five."], delay=0.05)
    m, _, out = make(llm)
    m.on_text("count")
    for _ in range(60):
        await asyncio.sleep(0.02)
        if m.state == "speaking":
            break
    assert m.state == "speaking"
    m.on_voice(True, 2.6, 22, True, m.clock())  # the user keeps talking over it, clearly
    await drain(m)
    assert any(isinstance(x, AIStop) for x in out)
    assert len(turns(out, "ai")) < 5
    assert m.history[-1][1].endswith("...")


async def test_echo_of_its_own_voice_is_not_a_barge_in():
    llm = ScriptedLLM([HEADER, "One. ", "Two. ", "Three."], delay=0.05)
    m, _, out = make(llm)
    m.on_text("count")
    for _ in range(60):
        await asyncio.sleep(0.02)
        if m.state == "speaking":
            break
    m.on_voice(True, 1.5, 8, True, m.clock())  # quiet leak of its own voice
    await drain(m)
    assert not any(isinstance(x, AIStop) for x in out)
    assert len(turns(out, "ai")) == 3


def test_tone_check_ins_yield_to_the_conversation():
    p = CheckInPolicy()
    from .test_voice import SILENCE, face, upset_voice
    for i in range(30):
        p.update(face(), 0, 100 + i / 10, upset_voice(i / 10), conversation_active=True)
    asked = [p.update(face(), 0, 103 + i / 10, SILENCE, conversation_active=True)
             for i in range(30)]
    assert not any(asked)


# ------------------------------------------------------------------ resilience

async def test_model_failure_falls_back_to_offline():
    m, _, out = make(ScriptedLLM([], fail=True))
    m.on_text("hello")
    await drain(m)
    assert turns(out, "ai")
    notices = [x.notice for x in out if isinstance(x, ConversationStatus) and x.notice]
    assert notices and "offline" in notices[-1]


# ------------------------------------------------------------------ memory and consent

async def test_memory_needs_consent_and_can_be_forgotten(tmp_path):
    path = tmp_path / "memory.json"
    llm = ScriptedLLM([HEADER, "Nice."])
    m, _, _ = make(llm, memory=ConversationMemory(path))
    m.on_text("I like chess")
    await drain(m)
    assert not path.exists()  # no consent: nothing written

    m.set_consent(listen=False, remember=True)
    m.on_text("My cat is called Mochi")
    await drain(m)
    saved = json.loads(path.read_text())
    assert any("Mochi" in t["text"] for t in saved["turns"])

    m2, _, _ = make(llm, memory=ConversationMemory(path))  # a later session
    m2.set_consent(listen=False, remember=True)
    m2.on_text("what's my cat called?")
    await drain(m2)
    assert "Mochi" in (llm.requests[-1].memory or "")

    await m2.forget()
    assert not path.exists()


# ------------------------------------------------------------------ context for the model

async def test_model_sees_estimates_with_confidence_and_quality():
    llm = ScriptedLLM([HEADER, "Hi!"])
    mgr = SessionManager(Settings(env="test", state_file="", tts_provider="none"), llm=llm)
    s = mgr.create()
    s.handle(FaceFeatures.model_validate(face_frame(seq=1, ts=1000)))
    s.conversation.on_text("hi")
    await drain(s.conversation)
    ctx = llm.requests[0].context
    assert ctx["note"] == SIGNAL_NOTE
    assert {"confidence", "signal_quality", "expression"} <= set(ctx["user_face"])
    assert ctx["your_simulated_emotions"]["dominant"] in AI_EMOTIONS
    msgs = build_messages("hi", [], ctx)
    assert msgs[0]["content"] == SYSTEM_PROMPT and "NOT what they actually feel" in SYSTEM_PROMPT
    assert any("signal_quality" in mm["content"] for mm in msgs if mm["role"] == "system")


# ------------------------------------------------------------------ providers

def _sse(*deltas: str) -> str:
    events = [json.dumps({"choices": [{"delta": {"content": d}}]}) for d in deltas]
    return "".join(f"data: {e}\n\n" for e in events) + "data: [DONE]\n\n"


SSE = _sse('{"valence": 0.5, "intent": "greeting"}\n', "Hi there!")


async def test_openai_compatible_streaming_and_parameters():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("authorization"),
                     json.loads(request.content)))
        return httpx.Response(200, text=SSE, headers={"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    req = ReplyRequest("hello", [], {"note": SIGNAL_NOTE})
    llm = OpenAICompatibleLLM("sk-test", "gpt-test", client=client)
    assert "".join([c async for c in llm.stream(req)]).endswith("Hi there!")
    url, auth, body = seen[-1]
    assert url.endswith("/chat/completions") and auth == "Bearer sk-test"
    assert body["stream"] is True and body["max_completion_tokens"] > 0

    local = OpenAICompatibleLLM(None, "llama3", base_url="http://localhost:11434/v1",
                                client=client)
    _ = [c async for c in local.stream(req)]
    _, auth, body = seen[-1]
    assert auth is None and "max_tokens" in body  # Ollama-style servers


async def test_openai_error_is_raised_for_fallback():
    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: httpx.Response(401, text='{"error":"bad key"}')))
    llm = OpenAICompatibleLLM("sk-bad", "gpt-test", client=client)
    with pytest.raises(LLMError):
        _ = [c async for c in llm.stream(ReplyRequest("x", [], {}))]


def test_audio_is_resampled_to_16k():
    pcm = struct.pack("<22050h", *([1000] * 22050))
    assert len(pcm16_to_float(pcm, 22050)) == 16000


@pytest.mark.skipif(shutil.which("espeak-ng") is None, reason="needs espeak-ng")
async def test_local_whisper_transcribes_real_speech():
    from app.conversation.stt import LocalWhisperSTT
    from app.expression.tts import EspeakNgTTS, parse_wav

    stt = LocalWhisperSTT("base.en")
    if not stt.is_cached():
        pytest.skip("Whisper model not downloaded yet")
    clip = await EspeakNgTTS().synthesize("Hello, how are you today?")
    rate, _, _, pcm = parse_wav(clip.wav)
    t = await stt.transcribe(pcm, rate)
    assert t is not None and "how are you" in t.text.lower()


# ------------------------------------------------------------------ over the WebSocket

def test_conversation_over_websocket(client):
    with client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "hello", "client": "pytest"})
        status = recv(ws, "conversation.status")
        assert status["offline"] is True and status["llm"] == "offline"
        ws.send_json({"type": "conversation.text", "text": "I got the job!"})
        user = recv(ws, "conversation.turn", limit=300)
        assert user["role"] == "user"
        ai = recv(ws, "conversation.turn", limit=300)
        while ai["role"] != "ai":
            ai = recv(ws, "conversation.turn", limit=300)
        assert ai["text"]


def test_audio_frames_are_validated(client):
    with client.websocket_connect("/ws/session") as ws:
        ws.send_bytes(b"nope")
        assert recv(ws, "error")["code"] == "invalid_audio"
        ws.send_bytes(b"AEEA" + struct.pack("<I", 5) + b"\x00\x00")
        assert recv(ws, "error")["code"] == "invalid_audio"


def test_voice_estimate_type_is_unchanged():
    # Guard: the conversation uses VoiceEstimate fields that other modules rely on.
    v = VoiceEstimate(True, {"calm": 1.0}, "calm", 0.9, 0.0, 0.0, 1.0)
    assert v.speaking and v.speech_s == 1.0


async def test_unreachable_local_model_answers_offline_with_a_clear_notice():
    def refuse(request):
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    llm = OpenAICompatibleLLM(None, "llama3.2", base_url="http://localhost:11434/v1",
                              client=client)
    m, _, out = make(llm)
    m.on_text("hello")
    await drain(m)
    assert turns(out, "ai")  # still answered (offline)
    status = m.status()
    assert status.offline and "isn't running" in (status.notice or "")
    assert llm.reachable is False


class DeafSTT(FakeSTT):
    """Hears a voice but recognises no words (mumbling, far from the mic, noise)."""

    async def transcribe(self, pcm: bytes, sample_rate: int) -> None:
        return None


async def test_speech_without_words_gets_a_gentle_notice_not_silence():
    from app.conversation.manager import NOT_HEARD_NOTICE

    m, _, out = make(stt=DeafSTT())
    m.set_consent(True, False)
    m.on_audio(b"\x00\x01" * 16000 * 2, 16000)  # 2 s of voice, no words
    await drain(m)
    assert m.status().notice == NOT_HEARD_NOTICE and not turns(out, "user")
    assert m.state == "idle"

    m.stt = FakeSTT("can you hear me now")  # the next try works: the notice goes away
    m.on_audio(b"\x00\x01" * 16000 * 2, 16000)
    await drain(m)
    assert m.status().notice is None
    assert m.stats["utterances"] == 2 and m.stats["transcripts"] == 1


async def test_a_short_noise_without_words_is_ignored_quietly():
    m, _, out = make(stt=DeafSTT())
    m.set_consent(True, False)
    m.on_audio(b"\x00\x01" * 8000, 16000)  # 0.5 s: a cough or a click
    await drain(m)
    assert m.status().notice is None


async def test_speech_is_counted_as_ignored_without_consent():
    m, _, out = make(stt=FakeSTT())
    m.on_audio(b"\x00\x01" * 16000, 16000)
    await drain(m)
    assert not turns(out, "user") and m.stats["speech_ignored"] == 1


def test_the_ai_never_starts_talking_over_the_user(monkeypatch):
    """A face appears while the user is talking: the AI waves, silently. Once they have
    finished (and their turn is handled), it may speak unprompted again."""
    from app.config import Settings
    from app.core.protocol import AIAction, FaceFeatures, VoiceFeatures
    from app.core.session import SessionManager

    from .conftest import face_frame

    clock = [1000.0]
    monkeypatch.setattr("app.core.session.time.monotonic", lambda: clock[0])
    s = SessionManager(Settings(env="test", state_file="", tts_provider="none")).create()
    actions: list[AIAction] = []
    for i in range(15 * 4):  # 4 s at 15 Hz, talking the whole time
        clock[0] += 1 / 15
        s.handle(FaceFeatures.model_validate(face_frame(seq=i, ts=clock[0] * 1000)))
        s.handle(VoiceFeatures(type="voice.features", seq=i, ts=clock[0] * 1000, speaking=True,
                               speech_s=i / 15, level_db=-30, noise_db=-60))
        actions += [m for m in s.tick() if isinstance(m, AIAction)]
    assert any(a.action == "namaste" for a in actions), "the greeting gesture still happens"
    assert not any(a.say for a in actions), "but nothing is said over the user"
    assert s.conversation.busy(clock[0])

    for i in range(15 * 2):  # the user stops talking
        clock[0] += 1 / 15
        s.handle(VoiceFeatures(type="voice.features", seq=100 + i, ts=clock[0] * 1000,
                               speaking=False, level_db=-60, noise_db=-60))
        s.tick()
    assert not s.conversation.busy(clock[0])


async def test_a_short_sound_or_laugh_does_not_stop_it_talking():
    llm = ScriptedLLM([HEADER, "One. ", "Two. ", "Three."], delay=0.05)
    m, _, out = make(llm)
    m.on_text("count")
    for _ in range(60):
        await asyncio.sleep(0.02)
        if m.state == "speaking":
            break
    m.on_voice(True, 1.0, 22, True, m.clock())  # a laugh at what it said
    await drain(m)
    assert not any(isinstance(x, AIStop) for x in out)
    assert len(turns(out, "ai")) == 3


def test_laughter_noise_and_listening_sounds_are_not_turns():
    from app.conversation.manager import not_a_turn
    assert not_a_turn("Hahaha!", 0.9, False)
    assert not_a_turn("ha ha ha", 0.9, False)
    assert not_a_turn("Thank you.", 0.3, False)  # speech-to-text hallucination on noise
    assert not_a_turn("Hmm, okay.", 0.9, True)  # listening while it talks
    assert not not_a_turn("Okay.", 0.9, False)  # but an answer when it asked something
    assert not not_a_turn("Wait, stop please", 0.8, True)  # real words do interrupt


# ------------------------------------------------------------------ speech-to-text under load

class SlowSTT:
    """A busy laptop: every pass takes a while; it records what it was asked to transcribe."""
    name, model, available, ready = "slow", "test", True, True

    def __init__(self, delay: float = 0.05) -> None:
        self.delay, self.calls = delay, []

    async def prepare(self) -> None:
        return None

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript:
        self.calls.append(len(pcm) / 2 / sample_rate)
        await asyncio.sleep(self.delay)
        return Transcript(f"part {len(self.calls)}", 0.9, len(pcm) / 2 / sample_rate)


async def test_sentences_queued_behind_a_slow_transcription_go_in_one_pass():
    """Real session: four sentences took 1.8 + 6.9 + 4.8 + 3.0 s one after another, and the
    reply waited for all of them. Whatever queues up meanwhile is transcribed together."""
    clock = Clock()
    stt = SlowSTT()
    m, _, out = make(stt=stt, clock=clock)
    m.set_consent(listen=True, remember=False)
    m.on_audio(b"\x00\x00" * 32000, 16000)
    await asyncio.sleep(0.01)  # the first sentence is being transcribed...
    for seconds in (3.0, 1.5):  # ...while two more arrive
        m.on_audio(b"\x00\x00" * int(16000 * seconds), 16000)
    await drain(m)
    assert len(stt.calls) == 2  # the first sentence, then the two that queued, together
    assert stt.calls[1] == pytest.approx(3.0 + 1.5 + 0.3, abs=0.01)
    assert m._transcribing == 0 and m._pending == ["part 1", "part 2"]
    clock.t += 2
    m.tick(clock.t)
    await drain(m)
    assert turns(out, "ai")


async def test_cloud_transcription_falls_back_to_the_local_model():
    from app.conversation.stt import OpenAISTT

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "down"}})

    local = FakeSTT("local words")
    stt = OpenAISTT("sk-test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                    fallback=local)
    t = await stt.transcribe(b"\x00\x01" * 16000, 16000)
    assert t is not None and t.text == "local words"


async def test_cloud_transcription_hears_any_language():
    from app.conversation.stt import OpenAISTT

    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = request.content
        return httpx.Response(200, json={"text": "नमस्ते, आप कैसे हैं?"})

    stt = OpenAISTT("sk-test", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    t = await stt.transcribe(b"\x00\x01" * 16000, 16000)
    assert t is not None and t.text.startswith("नमस्ते")
    assert b'name="language"' not in seen["body"]  # not forced to English
    assert b"gpt-4o-mini-transcribe" in seen["body"]


def test_with_a_key_speech_to_text_is_the_multilingual_cloud_model():
    from app.conversation.stt import OpenAISTT, create_stt

    stt = create_stt("auto", "base.en", "sk-test", "gpt-4o-mini-transcribe")
    assert isinstance(stt, OpenAISTT) and stt.model == "gpt-4o-mini-transcribe"
    local = create_stt("local", "base.en", "sk-test", "gpt-4o-mini-transcribe")
    assert not isinstance(local, OpenAISTT)


# ------------------------------------------------------------------ Hindi

@pytest.mark.parametrize("text,lang", [
    ("नमस्ते अर्जुन, आप कैसे हैं?", "hindi"),
    ("मेरा phone खराब हो गया", "hindi"),
    ("aap kaise ho? main theek hoon", "hindi_roman"),
    ("kaise ho", "hindi_roman"),
    ("yaar aaj office mein bahut kaam tha, I am so tired", "hinglish"),
    ("I passed my driving test today!", "english"),
    ("main to so gaya tha", "hindi_roman"),
    ("ok", None),
])
def test_the_language_of_a_message(text, lang):
    from app.conversation.language import detect_language
    assert detect_language(text) == lang


async def test_hindi_gets_a_hindi_reply_instruction():
    llm = ScriptedLLM([HEADER, "मैं बिल्कुल ठीक हूँ, आप बताइए?"])
    m, _, out = make(llm=llm)
    m.on_text("नमस्ते अर्जुन, आप कैसे हैं?")
    await drain(m)
    hint = llm.requests[0].language_hint
    assert hint and "Hindi" in hint and "Devanagari" in hint
    msgs = build_messages("नमस्ते", [], {}, language_hint=hint)
    assert msgs[-2] == {"role": "system", "content": hint}
    english = ScriptedLLM([HEADER, "Great!"])
    m2, _, _ = make(llm=english)
    m2.on_text("I passed my driving test today!")
    await drain(m2)
    assert english.requests[0].language_hint is None


def test_the_persona_answers_in_the_users_language():
    assert "Pure Hindi from them: reply ONLY in natural, simple spoken Hindi" in SYSTEM_PROMPT
    from app.conversation.prompt import realtime_instructions
    assert "When you speak Hindi, speak fluent, natural Hindi" in realtime_instructions()


async def test_typed_chat_can_ask_him_to_dance():
    header = '{"valence": 0.6, "arousal": 0.6, "intent": "request", "intensity": 0.5, "action": "dance", "expression": "laugh"}\n'
    llm = ScriptedLLM([header, "Ye lo, meri bhangra!"])
    m, engine, out = make(llm=llm)
    m.on_text("Arjun, dance karo!")
    await drain(m)
    assert [a.action for a in engine.drain_actions()][-1] == "dance"  # after the "I hear you" nod
    assert engine.acted_expression(engine.acted[1] - 1) == "laugh"
    assert "action" in SYSTEM_PROMPT and "flying_kiss" in SYSTEM_PROMPT
