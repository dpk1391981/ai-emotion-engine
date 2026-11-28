"""The engine voice: WAV repair, silence trimming, caching, HTTP serving, WebSocket flow."""

import asyncio
import io
import math
import shutil
import struct
import wave

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.expression.tts import EspeakNgTTS, SpeechClip, parse_wav, to_wav, trim_and_normalize
from app.main import create_app

from .conftest import recv

HAS_ESPEAK = shutil.which("espeak-ng") is not None


def tone(ms: int, rate: int = 22050, amp: float = 0.3) -> bytes:
    n = rate * ms // 1000
    return b"".join(
        struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * 220 * i / rate)))
        for i in range(n)
    )


def silence(ms: int, rate: int = 22050) -> bytes:
    return b"\x00\x00" * (rate * ms // 1000)


class FakeTTS:
    """A voice without subprocesses, for deterministic protocol tests."""

    name = "fake"
    available = True

    def __init__(self) -> None:
        self.clips: dict[str, SpeechClip] = {}

    async def synthesize(self, text: str, mood: str | None = None) -> SpeechClip:
        clip = SpeechClip("0123456789abcdef", text, to_wav(tone(200), 22050), 200)
        self.clips[clip.id] = clip
        return clip

    def get(self, clip_id: str) -> SpeechClip | None:
        return self.clips.get(clip_id)

    async def prewarm(self, phrases) -> None:
        return None


def test_parse_wav_tolerates_streaming_sizes():
    pcm = tone(50)
    header = b"RIFF" + struct.pack("<I", 0x7FFFF000) + b"WAVE"
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 22050, 44100, 2, 16)
    data = b"data" + struct.pack("<I", 0x7FFFF000) + pcm
    rate, channels, width, out = parse_wav(header + fmt + data)
    assert (rate, channels, width) == (22050, 1, 2) and out == pcm


def test_parse_wav_rejects_garbage():
    with pytest.raises(ValueError):
        parse_wav(b"not audio at all")


def test_trim_and_normalize():
    pcm = silence(300) + tone(200, amp=0.3) + silence(300)
    out = trim_and_normalize(pcm, 22050)
    assert len(out) < len(pcm) * 0.5  # most of the silence is gone
    samples = struct.unpack(f"<{len(out) // 2}h", out)
    assert 0.85 * 32767 <= max(abs(s) for s in samples) <= 32767  # normalised peak
    assert trim_and_normalize(silence(200), 22050) == b""


def test_quiet_audio_is_boosted_at_most_4x():
    out = trim_and_normalize(tone(200, amp=0.05), 22050)
    samples = struct.unpack(f"<{len(out) // 2}h", out)
    assert max(abs(s) for s in samples) <= 4 * 0.05 * 32767 + 2


def test_to_wav_has_correct_header():
    wav = to_wav(tone(100), 22050)
    with wave.open(io.BytesIO(wav)) as w:
        assert w.getframerate() == 22050 and w.getnframes() == 2205


@pytest.mark.skipif(not HAS_ESPEAK, reason="espeak-ng not installed")
def test_espeak_synthesis_cache_and_safety():
    async def run():
        tts = EspeakNgTTS()
        clip = await tts.synthesize("Hi there!")
        assert clip is not None and 300 <= clip.duration_ms <= 2500
        with wave.open(io.BytesIO(clip.wav)) as w:  # a valid, correctly sized WAV
            assert w.getnchannels() == 1 and w.getnframes() > 0
        assert await tts.synthesize("Hi   there!") is clip  # cached (whitespace-normalised)
        assert tts.get(clip.id) is clip
        # Text that looks like command-line options is spoken, never interpreted.
        assert await tts.synthesize("-v --help") is not None
        # The default voice has no echo: f3's 120 ms echo made speech sound broken.
        _, _, _, pcm = parse_wav(clip.wav)
        x = struct.unpack(f"<{len(pcm) // 2}h", pcm)
        lag = int(0.12 * 22050)
        energy = sum(v * v for v in x)
        echo = sum(x[i] * x[i + lag] for i in range(len(x) - lag)) / energy
        assert abs(echo) < 0.02
        # Concurrent requests for one phrase share one synthesis.
        a, b, c = await asyncio.gather(*(tts.synthesize("Same phrase") for _ in range(3)))
        assert a is b is c
        # Cancelling one waiter must not cancel the shared synthesis for the others.
        first = asyncio.create_task(tts.synthesize("Shared and cancelled"))
        await asyncio.sleep(0)
        second = asyncio.create_task(tts.synthesize("Shared and cancelled"))
        await asyncio.sleep(0)
        second.cancel()
        assert (await first) is not None

    asyncio.run(run())


def _app_with(tts) -> TestClient:
    settings = Settings(env="test", log_level="WARNING", state_file="", tts_provider="none",
                        ws_rate_limit_per_sec=1000, ws_rate_limit_burst=1000)
    return TestClient(create_app(settings, tts_provider=tts))


def test_clip_endpoint():
    tts = FakeTTS()
    with _app_with(tts) as client:
        asyncio.run(tts.synthesize("hello"))
        r = client.get("/api/tts/0123456789abcdef.wav")
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
        assert r.content.startswith(b"RIFF")
        assert client.get("/api/tts/ffffffffffffffff.wav").status_code == 404
        assert client.get("/api/tts/../../etc.wav").status_code == 404


def test_wave_produces_action_then_speech():
    with _app_with(FakeTTS()) as client, client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "hello", "client": "pytest"})
        assert recv(ws, "welcome")["tts"] is True
        for i in range(40):
            t = 1000 + i * 1000 / 15
            x = 0.7 + 0.08 * math.sin(2 * math.pi * 2.5 * (t - 1000) / 1000)
            ws.send_json({"type": "hand.features", "seq": i, "ts": t, "hands": [
                {"handedness": "Right", "gesture": "Open_Palm", "gesture_score": 0.9,
                 "x": x, "y": 0.4, "size": 0.12}]})
        action = recv(ws, "ai.action", limit=500)
        speech = recv(ws, "ai.speech", limit=500)
        assert speech["text"] == action["say"]
        assert speech["audio_url"] == "/api/tts/0123456789abcdef.wav"
        assert speech["duration_ms"] == 200


def test_welcome_reports_no_voice_when_disabled(client):
    with client.websocket_connect("/ws/session") as ws:
        ws.send_json({"type": "hello", "client": "pytest"})
        assert recv(ws, "welcome")["tts"] is False


# ------------------------------------------------------------------ natural (OpenAI) voice

def test_speaking_style_follows_the_words_then_the_mood():
    from app.expression.tts import speaking_style
    assert speaking_style("You look a little sad. Do you want to talk about it?") == "gentle"
    assert speaking_style("Haha! What's so funny?") == "cheerful"
    assert speaking_style("Nice to meet you!") == "warm"
    assert speaking_style("The weather is nice.", "empathy") == "gentle"


class _Resp:
    def __init__(self, status: int, content: bytes) -> None:
        self.status_code, self.content = status, content


class _FakeHTTP:
    def __init__(self, status: int = 200) -> None:
        self.status, self.calls = status, []

    async def post(self, url, headers, json):
        self.calls.append(json)
        import math
        import struct as st
        pcm = b"".join(st.pack("<h", int(12000 * math.sin(i / 8))) for i in range(24000))
        return _Resp(self.status, pcm)


async def test_natural_voice_speaks_with_feeling_and_caches_known_phrases(tmp_path):
    from app.expression.tts import OpenAITTS
    http = _FakeHTTP()
    tts = OpenAITTS("k", client=http, cache_dir=str(tmp_path))
    await tts.prewarm(["Hey, is everything okay? You look a bit down."])
    assert "softly" in http.calls[0]["instructions"] and http.calls[0]["voice"] == "ash"
    clip = await tts.synthesize("Hey, is everything okay? You look a bit down.")
    assert clip and 900 < clip.duration_ms < 1100 and tts.get(clip.id) is clip
    assert len(http.calls) == 1  # cached
    # a fresh engine finds it on disk: paid for only once
    again = OpenAITTS("k", client=_FakeHTTP(), cache_dir=str(tmp_path))
    assert (await again.synthesize("Hey, is everything okay? You look a bit down.")).id == clip.id


async def test_natural_voice_falls_back_to_the_local_voice():
    from app.expression.tts import OpenAITTS

    class Local:
        name, available = "local", True

        async def synthesize(self, text, mood=None):
            return SpeechClip("local1", text, b"", 500)

        def get(self, clip_id):
            return None

    tts = OpenAITTS("k", client=_FakeHTTP(status=500), fallback=Local())
    clip = await tts.synthesize("Hello!")
    assert clip and clip.id == "local1"
