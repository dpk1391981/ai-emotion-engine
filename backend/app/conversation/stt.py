"""Speech-to-text: turns one finished utterance (PCM audio) into text.

Providers are replaceable:
- OpenAISTT        OpenAI's transcription API (gpt-4o-mini-transcribe): the default when an
                   OpenAI key is set. It understands Hindi, Hinglish and English, answers in
                   about a second whatever this computer is doing, and leaves the CPU to the
                   camera. The audio of each sentence goes to OpenAI (as in a Realtime call).
                   If it fails, the local model takes over for that sentence.
- LocalWhisperSTT  faster-whisper on this computer (no key, or AEE_STT_PROVIDER=local; the model
                   downloads once, about 145 MB for base.en). base.en hears English only. On a
                   busy laptop running on battery saver it measured 1-9 s per sentence (and the
                   face tracking fell from 9 to 3 fps while it ran).
- NullSTT          speech-to-text off; typed messages still work

Audio is held in memory only for one transcription, then discarded. It is never stored.
"""

from __future__ import annotations

import asyncio
import io
import logging
import math
import wave
from dataclasses import dataclass
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

TARGET_SR = 16_000
MIN_SECONDS = 0.3
# Whisper sometimes "hears" these in near-silence or noise.
_HALLUCINATIONS = {"thank you.", "thanks for watching!", "thanks for watching.", "you", "bye.", "."}


@dataclass(frozen=True)
class Transcript:
    text: str
    confidence: float  # 0..1, from the average token probability
    duration_s: float
    no_speech: float = 0.0  # the model's probability that there was no speech


class STTProvider(Protocol):
    name: str
    model: str

    @property
    def available(self) -> bool: ...

    @property
    def ready(self) -> bool: ...

    async def prepare(self) -> None: ...

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript | None: ...


def pcm16_to_float(pcm: bytes, sample_rate: int) -> np.ndarray:
    """16-bit little-endian PCM to float32 at 16 kHz (linear resampling if needed)."""
    x = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    if sample_rate != TARGET_SR and len(x) > 1:
        n = max(1, int(round(len(x) * TARGET_SR / sample_rate)))
        x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def _plausible(t: Transcript) -> bool:
    text = t.text.strip().lower()
    if not text:
        return False
    if t.no_speech > 0.6 and t.confidence < 0.5:
        return False
    return not (text in _HALLUCINATIONS and (t.no_speech > 0.3 or t.duration_s < 1.0))


class NullSTT:
    name = "none"
    model = ""
    available = False
    ready = False

    async def prepare(self) -> None:
        return None

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript | None:
        return None


class LocalWhisperSTT:
    """faster-whisper (CTranslate2) on the CPU, int8. One transcription at a time."""

    name = "local-whisper"

    def __init__(self, model: str = "base.en", cpu_threads: int = 4) -> None:
        self.model = model
        self.cpu_threads = cpu_threads
        self._model = None
        self._error: str | None = None
        self._loading: asyncio.Future[None] | None = None
        self._lock = asyncio.Lock()

    @property
    def available(self) -> bool:
        return self._error is None

    @property
    def ready(self) -> bool:
        return self._model is not None

    def is_cached(self) -> bool:
        """True if the model files are already downloaded (so loading is quick)."""
        try:
            from huggingface_hub import try_to_load_from_cache

            hit = try_to_load_from_cache(f"Systran/faster-whisper-{self.model}", "model.bin")
            return isinstance(hit, str)
        except Exception:  # noqa: BLE001
            return False

    def _load(self) -> None:
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model, device="cpu", compute_type="int8", cpu_threads=self.cpu_threads
        )

    async def prepare(self) -> None:
        """Loads (and on first run downloads) the model in a background thread."""
        if self._model is not None or self._error is not None:
            return
        if self._loading is None:
            self._loading = asyncio.ensure_future(asyncio.to_thread(self._load))
        try:
            await asyncio.shield(self._loading)
            logger.info("speech-to-text ready", extra={"model": self.model})
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a missing model must not break the engine
            self._error = str(exc)[:200]
            logger.warning("speech-to-text unavailable", extra={"error": self._error})

    def _run(self, audio: np.ndarray) -> Transcript | None:
        assert self._model is not None
        segments, _info = self._model.transcribe(
            audio,
            beam_size=1,  # greedy: fastest, and accurate enough for short turns
            language="en" if self.model.endswith(".en") else None,
            vad_filter=False,  # the browser already cut the utterance
            condition_on_previous_text=False,
            without_timestamps=True,
        )
        segs = list(segments)
        text = " ".join(s.text.strip() for s in segs).strip()
        if not segs or not text:
            return None
        avg_lp = sum(s.avg_logprob for s in segs) / len(segs)
        return Transcript(
            text=text,
            confidence=float(min(1.0, max(0.0, math.exp(avg_lp)))),
            duration_s=len(audio) / TARGET_SR,
            no_speech=float(max(s.no_speech_prob for s in segs)),
        )

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript | None:
        if not self.ready:
            await self.prepare()
        if not self.ready:
            return None
        audio = pcm16_to_float(pcm, sample_rate)
        if len(audio) < TARGET_SR * MIN_SECONDS:
            return None
        async with self._lock:
            t = await asyncio.to_thread(self._run, audio)
        return t if t and _plausible(t) else None


# Steers the transcription toward how people talk to Arjun: Hindi in Devanagari, English as is.
_OPENAI_PROMPT = "नमस्ते अर्जुन, आप कैसे हैं? Hello Arjun, how are you doing today?"


class OpenAISTT:
    """OpenAI transcription API (any language: the model hears which one is spoken)."""

    name = "openai"
    available = True
    ready = True

    def __init__(self, api_key: str, model: str = "gpt-4o-mini-transcribe",
                 base_url: str = "https://api.openai.com/v1", client=None,
                 fallback: STTProvider | None = None) -> None:
        import httpx

        self.model = model
        self._url = base_url.rstrip("/") + "/audio/transcriptions"
        self._key = api_key
        # A conversation can't wait long: after this the local model answers instead.
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=3.0))
        self.fallback = fallback

    async def prepare(self) -> None:
        return None

    async def transcribe(self, pcm: bytes, sample_rate: int) -> Transcript | None:
        audio = pcm16_to_float(pcm, sample_rate)
        if len(audio) < TARGET_SR * MIN_SECONDS:
            return None
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(TARGET_SR)
            w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
        try:
            resp = await self._client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._key}"},
                data={"model": self.model, "response_format": "json", "prompt": _OPENAI_PROMPT},
                files={"file": ("speech.wav", buf.getvalue(), "audio/wav")},
            )
        except Exception as exc:  # noqa: BLE001 - offline or slow: the local model answers
            logger.warning("transcription service unreachable", extra={"error": str(exc)[:120]})
            return await self._local(pcm, sample_rate)
        if resp.status_code != 200:
            logger.warning("transcription failed", extra={"status": resp.status_code})
            return await self._local(pcm, sample_rate)
        text = str(resp.json().get("text", "")).strip()
        if text == _OPENAI_PROMPT:  # the prompt echoed back from silence
            return None
        t = Transcript(text=text, confidence=0.9, duration_s=len(audio) / TARGET_SR)
        return t if _plausible(t) else None

    async def _local(self, pcm: bytes, sample_rate: int) -> Transcript | None:
        if self.fallback is None or not self.fallback.available:
            return None
        return await self.fallback.transcribe(pcm, sample_rate)


def create_stt(provider: str, model: str, api_key: str | None, openai_model: str) -> STTProvider:
    local: STTProvider | None = None
    if provider in ("auto", "local", "openai"):
        try:
            import faster_whisper  # noqa: F401

            local = LocalWhisperSTT(model=model)
        except ImportError:
            if provider == "local":
                logger.warning("faster-whisper is not installed: speech-to-text is off")
    if provider in ("auto", "openai") and api_key:
        return OpenAISTT(api_key=api_key, model=openai_model, fallback=local)
    return local or NullSTT()
