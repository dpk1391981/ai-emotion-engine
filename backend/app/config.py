"""Application settings, loaded from environment variables (prefix ``AEE_``) or ``.env``."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AEE_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "Artificial Emotion Engine"
    version: str = "0.1.0"
    env: Literal["development", "production", "test"] = "development"

    log_level: str = "INFO"
    log_json: bool = False

    # Browser origins allowed to call the API *and* open WebSocket sessions.
    # The WS origin check stops arbitrary websites from connecting to the local engine.
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )

    ws_max_message_bytes: int = Field(default=16_384, ge=1024)
    # Face (30 Hz) + hands (15 Hz) + pings fit comfortably under this.
    ws_rate_limit_per_sec: float = Field(default=120.0, gt=0)
    ws_rate_limit_burst: int = Field(default=240, ge=1)

    # Rate the client is asked to send face features at (it may send fewer).
    face_feature_max_hz: float = Field(default=30.0, gt=0, le=60)

    # How often the AI's emotional state is updated and pushed to the client.
    emotion_tick_hz: float = Field(default=30.0, gt=0, le=60)
    # Where the AI's own emotional state is saved between sessions. Empty = don't persist.
    state_file: str = "data/ai_state.json"

    # The avatar's voice, generated locally in the engine. "none" disables it.
    # "auto": the natural OpenAI voice when a key is set (espeak-ng as backup), else espeak-ng.
    tts_provider: Literal["auto", "openai", "espeak-ng", "none"] = "auto"
    tts_openai_model: str = "gpt-4o-mini-tts"
    tts_openai_voice: str = Field(default="ash", pattern=r"^[a-z]{2,20}$")  # a warm male voice
    tts_cache_dir: str = "data/tts_cache"  # known phrases, so they are paid for only once
    # Plain "en-us" measured clearest. Variants such as +f3 add echo, breath and roughness,
    # which sound broken. A clean female alternative is "en-us+Annie".
    tts_voice: str = Field(default="en-us", pattern=r"^[A-Za-z0-9+_-]{1,40}$")
    tts_speed: int = Field(default=150, ge=80, le=400)  # words per minute
    tts_pitch: int = Field(default=50, ge=0, le=99)
    tts_word_gap: int = Field(default=1, ge=0, le=10)  # extra pause between words, x10 ms

    # Speech-to-speech with OpenAI Realtime (the fastest, most natural voice): the browser talks
    # to OpenAI directly over WebRTC with a short-lived key minted here. Needs the OpenAI key.
    realtime_enabled: bool = True
    realtime_model: str = Field(default="gpt-realtime-2.1", pattern=r"^[A-Za-z0-9._-]{3,60}$")
    realtime_voice: str = Field(default="cedar", pattern=r"^[a-z]{2,20}$")
    realtime_transcribe_model: str = "gpt-4o-mini-transcribe"
    # Background-noise removal before the model listens: far_field suits laptop and room mics
    # (the browser asks for near_field with a headset or on a phone held close), off disables.
    realtime_noise_reduction: Literal["near_field", "far_field", "off"] = "far_field"
    realtime_sessions_per_hour: int = Field(default=30, ge=1, le=500)  # cost guard
    # Turn-taking: "semantic" (waits for a finished thought) or "server" (a fixed silence).
    # Eagerness "adaptive": quick for teens and adults, more patient for children and seniors.
    realtime_turn: Literal["semantic", "server"] = "semantic"
    realtime_eagerness: Literal["adaptive", "low", "medium", "high", "auto"] = "adaptive"
    realtime_silence_ms: int = Field(default=550, ge=200, le=2000)  # "server" only

    # Conversation. "auto": OpenAI when a key is set (or a local OpenAI-compatible server such
    # as Ollama via llm_base_url), otherwise the offline companion.
    llm_provider: Literal["auto", "openai", "offline"] = "auto"
    openai_api_key: SecretStr | None = None
    llm_model: str = "gpt-4.1-mini"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_max_tokens: int = Field(default=180, ge=32, le=1000)
    # Speech-to-text. "auto": local Whisper when installed, else OpenAI with a key, else off.
    stt_provider: Literal["auto", "local", "openai", "none"] = "auto"
    stt_model: str = "base.en"
    stt_openai_model: str = "gpt-4o-mini-transcribe"
    # Conversation memory (only written with the user's consent). Empty = never persist.
    memory_file: str = "data/memory.json"
    # Deep-learning facial emotion CNN (EfficientNet-B0, ONNX). Missing file = rules only.
    face_cnn_model: str = "models/enet_b0_8_va_mtl.onnx"
    # Ensemble partner (see emotion_cnn.py): enet_b0_8_best_vgaf, +3 % on unseen real faces for
    # ~17 ms per snapshot (start.sh downloads it; missing file = B0 alone). "" turns it off;
    # models/enet_b2_8.onnx is the older, slower B2 option.
    face_cnn_second_model: str = "models/enet_b0_8_best_vgaf.onnx"
    # Opt-in diagnostic trace of the face pipeline (numbers only), one file per session.
    trace_dir: str = ""
    face_crop_hz: float = Field(default=10.0, ge=0, le=15)  # face snapshots per second
    ws_max_audio_bytes: int = Field(default=2_000_000, ge=10_000)  # one utterance, ~30 s

    @property
    def openai_key(self) -> str | None:
        return self.openai_api_key.get_secret_value() if self.openai_api_key else None


@lru_cache
def get_settings() -> Settings:
    return Settings()
