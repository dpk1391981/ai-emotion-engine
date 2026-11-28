"""WebSocket gateway: origin check, size limits, rate limiting, validation, dispatch.

Each connection runs three concurrent tasks:
    receiver ─┐
    ticker  ──┼─► outbound queue ─► sender (the only task that writes to the socket)
The single writer means frames from different tasks can never interleave. When the AI
decides to say something, the ticker sends the gesture at once and a short-lived task
sends the voice clip as soon as it is synthesised (instantly when it is cached).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, status
from pydantic import BaseModel, ValidationError

from app.core.protocol import AIAction, AISpeech, ErrorMessage, client_message_adapter
from app.core.session import Session, SessionManager
from app.expression.tts import TTSProvider

logger = logging.getLogger(__name__)
router = APIRouter()

_OUTBOUND_MAX = 256
_PERSIST_EVERY_S = 30.0


def _enqueue(queue: asyncio.Queue[str], msg: BaseModel) -> None:
    """Non-blocking enqueue. If the client is too slow, drop the oldest message (state is
    resent continuously, so the newest one matters most)."""
    data = msg.model_dump_json(exclude_none=True)
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    queue.put_nowait(data)


async def _sender(ws: WebSocket, queue: asyncio.Queue[str]) -> None:
    while True:
        await ws.send_text(await queue.get())


async def _speak(tts: TTSProvider, text: str, queue: asyncio.Queue[str],
                 session: Session | None = None) -> None:
    conv = session.conversation if session else None
    who = {"voice": conv.voice, "persona": conv.voice_persona} if conv and conv.voice else {}
    clip = await tts.synthesize(text, **who)
    if clip:
        _enqueue(queue, AISpeech(text=clip.text, audio_url=f"/api/tts/{clip.id}.wav",
                                 duration_ms=clip.duration_ms))


async def _ticker(
    session: Session, manager: SessionManager, queue: asyncio.Queue[str], tts: TTSProvider
) -> None:
    interval = 1.0 / session.settings.emotion_tick_hz
    loop = asyncio.get_running_loop()
    next_at = loop.time()
    last_persist = next_at
    speech_tasks: set[asyncio.Task[None]] = set()
    try:
        while True:
            for msg in session.tick():
                _enqueue(queue, msg)
                if isinstance(msg, AIAction) and msg.say and tts.available:
                    task = asyncio.create_task(_speak(tts, msg.say, queue, session))
                    speech_tasks.add(task)
                    task.add_done_callback(speech_tasks.discard)
            now = loop.time()
            if now - last_persist > _PERSIST_EVERY_S:
                last_persist = now
                await manager.persist(session)
            next_at += interval
            # Fixed-rate schedule that never tries to catch up a backlog after a stall.
            next_at = max(next_at, loop.time())
            await asyncio.sleep(next_at - loop.time())
    finally:
        for task in speech_tasks:
            task.cancel()


async def _receiver(ws: WebSocket, session: Session, queue: asyncio.Queue[str]) -> None:
    settings = session.settings
    while True:
        message = await ws.receive()
        if message["type"] == "websocket.disconnect":
            raise WebSocketDisconnect(message.get("code", 1000))

        data = message.get("bytes")
        if data is not None:
            # A finished utterance for speech-to-text (only used with the user's consent).
            if len(data) > settings.ws_max_audio_bytes or not session.rate_limiter.allow():
                session.dropped += 1
                _enqueue(queue, ErrorMessage(code="too_large", message="audio frame rejected"))
                continue
            for reply in session.on_binary(data):
                _enqueue(queue, reply)
            continue

        raw = message.get("text")
        if raw is None:
            continue
        if len(raw) > settings.ws_max_message_bytes:
            session.dropped += 1
            _enqueue(queue, ErrorMessage(code="too_large", message="message exceeds size limit"))
            continue

        if not session.rate_limiter.allow():
            session.dropped += 1
            # Tell the client once per 100 drops so we don't add to the flood.
            if session.dropped % 100 == 1:
                _enqueue(queue, ErrorMessage(code="rate_limited", message="slow down"))
            continue

        try:
            msg = client_message_adapter.validate_json(raw)
        except ValidationError as exc:
            session.dropped += 1
            first = exc.errors()[0] if exc.errors() else {}
            detail = f"{'.'.join(map(str, first.get('loc', [])))}: {first.get('msg', '')}"
            _enqueue(queue, ErrorMessage(code="invalid_message", message=detail[:200]))
            continue

        for reply in session.handle(msg):
            _enqueue(queue, reply)


@router.websocket("/ws/session")
async def session_socket(websocket: WebSocket) -> None:
    settings = websocket.app.state.settings
    manager: SessionManager = websocket.app.state.sessions

    # Browsers always send Origin. Rejecting unknown origins stops a random website from
    # opening a socket to the local engine. Non-browser clients (tests, CLI) send no Origin.
    origin = websocket.headers.get("origin")
    if origin is not None and origin not in settings.allowed_origins:
        logger.warning("rejected websocket origin", extra={"origin": origin})
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
        return

    await websocket.accept()
    session = manager.create()
    logger.info("session opened", extra={"session": session.id})
    queue: asyncio.Queue[str] = asyncio.Queue(maxsize=_OUTBOUND_MAX)
    if session.conversation:
        session.conversation.emit = lambda msg: _enqueue(queue, msg)

    tasks = [
        asyncio.create_task(_receiver(websocket, session, queue), name="receiver"),
        asyncio.create_task(_sender(websocket, queue), name="sender"),
        asyncio.create_task(
            _ticker(session, manager, queue, websocket.app.state.tts), name="ticker"
        ),
    ]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            exc = t.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, RuntimeError)):
                logger.error("session task failed", exc_info=exc,
                             extra={"session": session.id, "task": t.get_name()})
                with contextlib.suppress(RuntimeError):
                    await websocket.close(code=status.WS_1011_INTERNAL_ERROR)
    finally:
        for t in tasks:
            t.cancel()
        # wait(), not gather(): if this task is itself being cancelled, gather would raise a
        # *new* CancelledError in place of ours, and callers that track their own
        # cancellation (e.g. anyio cancel scopes) would no longer recognise it.
        await asyncio.wait(tasks)
        await manager.close(session.id)
