"""Text-to-speech for the avatar, generated in the engine.

Speaking from the engine (rather than the browser's speechSynthesis) makes the voice work in
every browser without flags, and gives the page real audio to lip-sync to.

    phrase ─► provider (espeak-ng, local) ─► fix WAV header ─► trim silence ─► normalise
          ─► cached clip ─► GET /api/tts/{id}.wav ─► browser plays it, mouth follows loudness

Providers are replaceable through `TTSProvider`:

    openai     a natural human voice (gpt-4o-mini-tts) that is told HOW to speak: gently when
               you look sad, cheerfully when you laugh, warmly when greeting. Uses the OpenAI
               key; falls back to espeak-ng whenever it fails or is offline.
    espeak-ng  tiny and fully local, robotic.
"""

from __future__ import annotations

import array
import asyncio
import contextlib
import hashlib
import io
import logging
import shutil
import struct
import sys
import wave
from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 300


@dataclass(frozen=True)
class SpeechClip:
    id: str
    text: str
    wav: bytes
    duration_ms: int


class TTSProvider(Protocol):
    name: str

    @property
    def available(self) -> bool: ...

    async def synthesize(self, text: str, mood: str | None = None, *, voice: str | None = None,
                         persona: str | None = None) -> SpeechClip | None: ...

    def get(self, clip_id: str) -> SpeechClip | None: ...

    async def prewarm(self, phrases: Iterable[str]) -> None: ...


# ---------------------------------------------------------------------- audio helpers


def parse_wav(data: bytes) -> tuple[int, int, int, bytes]:
    """Returns (sample_rate, channels, sample_width_bytes, pcm).

    Tolerates the oversized RIFF/data lengths espeak-ng writes when streaming to stdout.
    """
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    i = 12
    fmt: tuple[int, int, int] | None = None
    while i + 8 <= len(data):
        chunk_id = data[i : i + 4]
        size = struct.unpack("<I", data[i + 4 : i + 8])[0]
        if chunk_id == b"fmt ":
            tag, channels, rate, _byte_rate, _align, bits = struct.unpack(
                "<HHIIHH", data[i + 8 : i + 24]
            )
            if tag != 1:
                raise ValueError("WAV is not PCM")
            fmt = (rate, channels, bits // 8)
        elif chunk_id == b"data":
            if fmt is None:
                raise ValueError("WAV data chunk before fmt chunk")
            return (*fmt, data[i + 8 : min(len(data), i + 8 + size)])
        i += 8 + size + (size & 1)
    raise ValueError("WAV has no data chunk")


def trim_and_normalize(
    pcm: bytes, rate: int, *, threshold: float = 0.02, pad_ms: int = 25, peak: float = 0.89
) -> bytes:
    """Trims leading and trailing silence (the voice starts sooner) and peak-normalises
    16-bit mono PCM, so loudness and lip-sync levels are consistent between phrases."""
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) // 2 * 2])
    if sys.byteorder == "big":
        samples.byteswap()
    if not samples:
        return b""
    limit = threshold * 32767
    first = next((i for i, s in enumerate(samples) if abs(s) > limit), None)
    if first is None:
        return b""
    last = next(i for i in range(len(samples) - 1, -1, -1) if abs(samples[i]) > limit)
    pad = rate * pad_ms // 1000
    trimmed = samples[max(0, first - pad) : min(len(samples), last + pad + 1)]

    loudest = max(abs(s) for s in trimmed)
    gain = min(4.0, peak * 32767 / loudest) if loudest else 1.0
    out = array.array("h", (max(-32768, min(32767, round(s * gain))) for s in trimmed))
    if sys.byteorder == "big":
        out.byteswap()
    return out.tobytes()


def to_wav(pcm: bytes, rate: int, channels: int = 1, sample_width: int = 2) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(sample_width)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


# ---------------------------------------------------------------------- providers


class NullTTS:
    """Used when speech is disabled or no engine is installed; the page falls back to
    browser speech or silent lip movement."""

    name = "none"
    available = False

    async def synthesize(self, text: str, mood: str | None = None, *, voice: str | None = None,
                         persona: str | None = None) -> SpeechClip | None:
        return None

    def get(self, clip_id: str) -> SpeechClip | None:
        return None

    async def prewarm(self, phrases: Iterable[str]) -> None:
        return None


class EspeakNgTTS:
    """Local espeak-ng voice. Text goes in through stdin, never argv (no option injection)."""

    name = "espeak-ng"

    def __init__(
        self,
        voice: str = "en-us",
        speed: int = 150,
        pitch: int = 50,
        word_gap: int = 1,
        binary: str | None = None,
        cache_size: int = 128,
        timeout_s: float = 5.0,
    ) -> None:
        self.binary = binary or shutil.which("espeak-ng")
        self.voice = voice
        self.speed = speed
        self.pitch = pitch
        self.word_gap = word_gap
        self.cache_size = cache_size
        self.timeout_s = timeout_s
        self._by_text: OrderedDict[str, SpeechClip] = OrderedDict()
        self._by_id: dict[str, SpeechClip] = {}
        self._inflight: dict[str, asyncio.Future[SpeechClip | None]] = {}

    @property
    def available(self) -> bool:
        return self.binary is not None

    def get(self, clip_id: str) -> SpeechClip | None:
        return self._by_id.get(clip_id)

    async def prewarm(self, phrases: Iterable[str]) -> None:
        """Synthesises known phrases ahead of time, so the first reply is instant."""
        for phrase in phrases:
            await self.synthesize(phrase)

    async def synthesize(self, text: str, mood: str | None = None, *, voice: str | None = None,
                         persona: str | None = None) -> SpeechClip | None:
        # (One local voice for everyone: espeak-ng's variants sound broken.)
        text = " ".join(text.split())[:MAX_TEXT_CHARS]
        if not text or not self.available:
            return None
        cached = self._by_text.get(text)
        if cached:
            self._by_text.move_to_end(text)
            return cached
        if text in self._inflight:  # the same phrase is already being made: share it
            # shield(): if this waiter is cancelled, the shared synthesis keeps going.
            return await asyncio.shield(self._inflight[text])

        future: asyncio.Future[SpeechClip | None] = asyncio.get_running_loop().create_future()
        self._inflight[text] = future
        clip: SpeechClip | None = None
        try:
            clip = await self._run(text)
            self._store(clip)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a voice failure must never break the session
            logger.warning("speech synthesis failed", extra={"error": str(exc)[:200]})
        finally:
            self._inflight.pop(text, None)
            if not future.done():
                future.set_result(clip)
        return clip

    async def _run(self, text: str) -> SpeechClip:
        assert self.binary is not None
        proc = await asyncio.create_subprocess_exec(
            self.binary, "--stdout", "--stdin",
            # Hindi text needs espeak-ng's Hindi voice (the English one skips Devanagari).
            "-v", "hi" if any("\u0900" <= ch <= "\u097f" for ch in text) else self.voice,
            "-s", str(self.speed), "-p", str(self.pitch),
            "-g", str(self.word_gap),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out, err = await asyncio.wait_for(
                proc.communicate(text.encode("utf-8")), self.timeout_s
            )
        except (asyncio.TimeoutError, asyncio.CancelledError):
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            await proc.wait()
            raise
        if proc.returncode != 0:
            detail = err.decode(errors="replace")[:160]
            raise RuntimeError(f"espeak-ng exited {proc.returncode}: {detail}")

        rate, channels, width, pcm = parse_wav(out)
        if channels != 1 or width != 2:
            raise RuntimeError(f"unexpected audio format: {channels} ch, {width * 8} bit")
        pcm = trim_and_normalize(pcm, rate)
        if not pcm:
            raise RuntimeError("synthesised audio was silent")
        key = f"{self.name}|{self.voice}|{self.speed}|{self.pitch}|{self.word_gap}|{text}"
        clip_id = hashlib.sha1(key.encode()).hexdigest()[:16]
        return SpeechClip(clip_id, text, to_wav(pcm, rate), round(len(pcm) / (rate * 2) * 1000))

    def _store(self, clip: SpeechClip) -> None:
        self._by_text[clip.text] = clip
        self._by_id[clip.id] = clip
        while len(self._by_text) > self.cache_size:
            _, old = self._by_text.popitem(last=False)
            self._by_id.pop(old.id, None)


# ---------------------------------------------------------------------- natural voice

_BASE_STYLE = ("You are {who} talking face to face on a video call. "
               "Speak natural Indian English with a gentle, clear Indian accent. Sound human, "
               "with relaxed pacing and real expression.")
# A sentence in Hindi (Devanagari) is spoken as Hindi, not read with English sounds.
_BASE_STYLE_HINDI = ("You are {who} talking face to face on a video call. "
                     "Speak fluent, natural Hindi as spoken in North India, with correct Hindi "
                     "pronunciation. Sound human, with relaxed pacing and real expression.")
_DEFAULT_WHO = "a friendly, warm young Indian man"
STYLE_VERSION = "2"  # bump when the instructions change, so cached clips are remade
STYLES = {
    "gentle": "Speak softly, slowly and with genuine care and concern, like comforting a "
              "friend who looks sad. Warm, quiet, reassuring.",
    "cheerful": "Speak brightly with a big smile in your voice, amused, with a light natural "
                "chuckle where it fits. Energetic and playful.",
    "warm": "Speak warmly and happily, like greeting a friend you are glad to see.",
    "curious": "Speak with lively curiosity and interest.",
    "calm": "Speak calmly and evenly, friendly and attentive.",
}
# The AI's dominant emotion -> how its sentences are spoken.
_MOOD_STYLE = {"empathy": "gentle", "sadness": "gentle", "happiness": "cheerful",
               "excitement": "cheerful", "surprise": "curious", "curiosity": "curious",
               "calmness": "calm"}
_GENTLE_WORDS = ("sad", "down", "okay?", "worried", "worrying", "upset", "tired", "here for you",
                 "here with you", "sorry", "wrong", "listening", "take your time", "break",
                 "oh no", "what happened?",
                 # Hindi (Devanagari and Roman)
                 "उदास", "दुखी", "परेशान", "चिंता", "माफ़", "माफ", "क्या हुआ", "ठीक हो", "मैं यहाँ",
                 "मैं हूँ ना", "udaas", "pareshan", "dukhi", "kya hua", "main hoon na")
_CHEERFUL_WORDS = ("haha", "funny", "yay", "woohoo", "awesome", "bravo", "contagious", "yeah!",
                   "celebrat", "thank you",
                   "हाहा", "बधाई", "वाह", "मज़ा", "शाबाश", "badhai", "shabash", "wah ")
_WARM_WORDS = ("hello", "hi ", "hi!", "hey", "meet you", "good to see", "namaste",
               "नमस्ते", "नमस्कार", "स्वागत", "मिलकर")


def speaking_style(text: str, mood: str | None = None) -> str:
    """How a sentence should sound: from its own words first, else the AI's mood."""
    t = f" {text.lower()} "
    if any(w in t for w in _CHEERFUL_WORDS):
        return "cheerful"
    if any(w in t for w in _GENTLE_WORDS):
        return "gentle"
    if any(w in t for w in _WARM_WORDS):
        return "warm"
    return _MOOD_STYLE.get(mood or "", "warm")


class OpenAITTS:
    """Natural voice via OpenAI's speech API, with an emotional speaking style per sentence.

    Known phrases (greetings, check-ins) are cached on disk, so they are paid for once and
    play instantly afterwards. Any failure falls back to the local voice for that sentence.
    """

    name = "openai"
    available = True
    RATE = 24_000  # "pcm" responses: 24 kHz, 16-bit, mono

    def __init__(self, api_key: str, model: str = "gpt-4o-mini-tts", voice: str = "ash",
                 fallback: TTSProvider | None = None, cache_dir: str | None = None,
                 base_url: str = "https://api.openai.com/v1", client: object | None = None,
                 timeout_s: float = 12.0, cache_size: int = 256) -> None:
        import httpx

        self._key = api_key
        self.model = model
        self.voice = voice
        self.fallback = fallback or NullTTS()
        self.cache_dir = cache_dir
        self.url = base_url.rstrip("/") + "/audio/speech"
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0))
        self.cache_size = cache_size
        self._by_key: OrderedDict[str, SpeechClip] = OrderedDict()
        self._by_id: dict[str, SpeechClip] = {}
        self._inflight: dict[str, asyncio.Future[SpeechClip | None]] = {}

    def get(self, clip_id: str) -> SpeechClip | None:
        return self._by_id.get(clip_id) or self.fallback.get(clip_id)

    async def prewarm(self, phrases: Iterable[str]) -> None:
        for phrase in phrases:
            await self.synthesize(phrase, persist=True)

    def _key_for(self, text: str, style: str, voice: str | None = None, persona: str | None = None) -> str:
        v = voice or self.voice
        extra = f"|{persona}" if persona else ""  # the default persona keeps its cached clips
        return hashlib.sha1(f"{self.model}|{v}|{STYLE_VERSION}|{style}|{text}{extra}".encode()).hexdigest()[:16]

    def _disk(self, clip_id: str) -> str | None:
        if not self.cache_dir:
            return None
        import os
        return os.path.join(self.cache_dir, f"{clip_id}.wav")

    async def synthesize(self, text: str, mood: str | None = None, persist: bool = False, *,
                         voice: str | None = None, persona: str | None = None) -> SpeechClip | None:
        """`voice` and `persona` ("a loving Indian mother of about 50"): who is speaking, for
        the relationship the person chose (default: the configured voice, a young man)."""
        text = " ".join(text.split())[:MAX_TEXT_CHARS]
        if not text:
            return None
        style = speaking_style(text, mood)
        clip_id = self._key_for(text, style, voice, persona)
        if clip_id in self._by_id:
            self._by_key.move_to_end(clip_id)
            return self._by_id[clip_id]
        path = self._disk(clip_id)
        if path:
            with contextlib.suppress(OSError, ValueError):
                with open(path, "rb") as f:
                    data = f.read()
                rate, _ch, _w, pcm = parse_wav(data)
                clip = SpeechClip(clip_id, text, data, round(len(pcm) / (rate * 2) * 1000))
                self._store(clip)
                return clip
        if clip_id in self._inflight:
            return await asyncio.shield(self._inflight[clip_id])
        future: asyncio.Future[SpeechClip | None] = asyncio.get_running_loop().create_future()
        self._inflight[clip_id] = future
        clip: SpeechClip | None = None
        try:
            clip = await self._request(text, style, clip_id, voice, persona)
            self._store(clip)
            if persist and path:
                import os
                os.makedirs(self.cache_dir or ".", exist_ok=True)
                with open(path, "wb") as f:
                    f.write(clip.wav)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - fall back to the local voice
            logger.warning("natural voice failed, using the local voice",
                           extra={"error": str(exc)[:200]})
            clip = await self.fallback.synthesize(text) if self.fallback.available else None
        finally:
            self._inflight.pop(clip_id, None)
            if not future.done():
                future.set_result(clip)
        return clip

    async def _request(self, text: str, style: str, clip_id: str, voice: str | None = None,
                       persona: str | None = None) -> SpeechClip:
        hindi = any("\u0900" <= ch <= "\u097f" for ch in text)
        base = (_BASE_STYLE_HINDI if hindi else _BASE_STYLE).format(who=persona or _DEFAULT_WHO)
        resp = await self._client.post(  # type: ignore[attr-defined]
            self.url,
            headers={"Authorization": f"Bearer {self._key}"},
            json={"model": self.model, "voice": voice or self.voice, "input": text,
                  "instructions": f"{base} {STYLES[style]}", "response_format": "pcm"},
        )
        if resp.status_code != 200:
            raise RuntimeError(f"speech API returned {resp.status_code}")
        pcm = trim_and_normalize(resp.content, self.RATE, threshold=0.01, pad_ms=40)
        if not pcm:
            raise RuntimeError("synthesised audio was silent")
        return SpeechClip(clip_id, text, to_wav(pcm, self.RATE),
                          round(len(pcm) / (self.RATE * 2) * 1000))

    def _store(self, clip: SpeechClip) -> None:
        self._by_key[clip.id] = clip
        self._by_id[clip.id] = clip
        while len(self._by_key) > self.cache_size:
            old, _ = self._by_key.popitem(last=False)
            self._by_id.pop(old, None)


def create_tts(
    provider: str, voice: str, speed: int, pitch: int, word_gap: int = 1,
    openai_key: str | None = None, openai_model: str = "gpt-4o-mini-tts",
    openai_voice: str = "ash", cache_dir: str | None = None,
) -> TTSProvider:
    if provider in ("auto", "openai") and openai_key:
        local = create_tts("espeak-ng", voice, speed, pitch, word_gap)
        return OpenAITTS(openai_key, openai_model, openai_voice, fallback=local,
                         cache_dir=cache_dir)
    if provider == "openai":
        logger.warning("tts_provider=openai needs an OpenAI key; using the local voice")
    if provider in ("espeak-ng", "auto", "openai"):
        tts = EspeakNgTTS(voice=voice, speed=speed, pitch=pitch, word_gap=word_gap)
        if tts.available:
            return tts
        logger.warning("espeak-ng not found: the engine voice is off (sudo apt install espeak-ng)")
    return NullTTS()
