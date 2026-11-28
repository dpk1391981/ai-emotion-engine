"""FastAPI application factory.

Run with:  uvicorn app.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import health, realtime, tts, ws
from app.config import Settings, get_settings
from app.conversation.llm import create_llm
from app.conversation.memory import ConversationMemory
from app.conversation.phrases import all_phrases
from app.conversation.stt import LocalWhisperSTT, create_stt
from app.core.session import SessionManager
from app.expression.tts import TTSProvider, create_tts
from app.conversation.realtime import RealtimeMinter
from app.logging_config import configure_logging
from app.perception.vision.emotion_cnn import create_emotion_cnn

logger = logging.getLogger("aee")


def create_app(
    settings: Settings | None = None, tts_provider: TTSProvider | None = None
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)
    voice = tts_provider or create_tts(
        settings.tts_provider,
        settings.tts_voice,
        settings.tts_speed,
        settings.tts_pitch,
        settings.tts_word_gap,
        openai_key=settings.openai_key,
        openai_model=settings.tts_openai_model,
        openai_voice=settings.tts_openai_voice,
        cache_dir=settings.tts_cache_dir or None,
    )
    llm = create_llm(settings.llm_provider, settings.openai_key, settings.llm_model,
                     settings.llm_base_url, settings.llm_max_tokens)
    stt = create_stt(settings.stt_provider, settings.stt_model, settings.openai_key,
                     settings.stt_openai_model)
    memory = ConversationMemory(Path(settings.memory_file) if settings.memory_file else None)
    cnn = create_emotion_cnn(settings.face_cnn_model, settings.face_cnn_second_model or None)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "AEE backend starting",
            extra={"version": settings.version, "env": settings.env, "voice": voice.name,
                   "llm": f"{llm.name}:{llm.model}", "stt": f"{stt.name}:{stt.model}"},
        )
        # Prepare every known phrase in the background, so the first reply is instant.
        background = [asyncio.create_task(voice.prewarm(all_phrases())),
                      asyncio.create_task(cnn.prepare())]
        if hasattr(llm, "ensure_reachable"):
            background.append(asyncio.create_task(llm.ensure_reachable()))
        # Load speech-to-text now only if its model is already on disk; otherwise it is
        # downloaded when the user first switches on "hear my words".
        if isinstance(stt, LocalWhisperSTT) and stt.is_cached():
            background.append(asyncio.create_task(stt.prepare()))
        yield
        for task in background:
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.gather(*background)
        logger.info("AEE backend stopped")

    app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan)
    app.state.settings = settings
    app.state.tts = voice
    app.state.llm = llm
    app.state.stt = stt
    app.state.cnn = cnn
    app.state.realtime = RealtimeMinter(settings)
    app.state.sessions = SessionManager(settings, tts_available=voice.available, llm=llm,
                                        stt=stt, tts=voice, memory=memory, cnn=cnn)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(tts.router)
    app.include_router(ws.router)
    app.include_router(realtime.router)
    return app


app = create_app()
