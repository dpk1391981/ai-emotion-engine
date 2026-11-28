"""OpenAI Realtime (speech-to-speech) for the conversation.

    browser ──WebRTC audio──► OpenAI Realtime ──► voice back to the browser (lips follow it)
       │                                      └─► transcripts (data channel)
       └── asks this engine for a short-lived key; sends the transcripts back here, so the
           emotion engine, chat, memory of the conversation and timeline keep working.

The OpenAI key never leaves this computer: the browser only gets an ephemeral key that
expires after a few minutes and can only open a Realtime session with our settings.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field

from app.config import Settings
from app.conversation.prompt import realtime_instructions
from app.expression.performances import tool_definition
from app.emotion.bond import FRIEND, Bond

logger = logging.getLogger(__name__)

CLIENT_SECRETS_URL = "https://api.openai.com/v1/realtime/client_secrets"
NOISE_REDUCTION = ("near_field", "far_field")
KEY_TTL_S = 120  # the browser must connect within this time; a live call keeps running


class RealtimeUnavailable(Exception):
    pass


@dataclass
class RealtimeMinter:
    settings: Settings
    client: object | None = None
    _minted: deque[float] = field(default_factory=deque)

    @property
    def available(self) -> bool:
        return bool(self.settings.realtime_enabled and self.settings.openai_key)

    def voice_for(self, bond: Bond) -> str:
        """The friend speaks with the configured voice; other relationships with their own
        (a father's deeper voice, a mother's warm one…)."""
        return (bond.spec.realtime_voice or self.settings.realtime_voice) if bond.role != "friend" \
            else self.settings.realtime_voice

    def turn_detection(self, bond: Bond) -> dict:
        """When the person's turn is over. Measured on a real call: with semantic VAD at "low"
        eagerness the AI waited up to its 8 s maximum after the person stopped, which felt
        slow. "high" (at most 2 s, usually much less) answers like a person does; a senior or a
        young child, who often pause mid-thought, get "medium" (at most 4 s). The browser starts
        each reply itself (after adding the live context), and decides itself whether a sound
        while he speaks is a real interruption: a "hmm", a laugh or his own echo must not cut
        him off (interrupt_response off)."""
        s = self.settings
        if s.realtime_turn == "server":
            return {"type": "server_vad", "threshold": 0.6, "prefix_padding_ms": 300,
                    "silence_duration_ms": s.realtime_silence_ms,
                    "create_response": False, "interrupt_response": False}
        eagerness = bond.turn_eagerness if s.realtime_eagerness == "adaptive" else s.realtime_eagerness
        return {"type": "semantic_vad", "eagerness": eagerness,
                "create_response": False, "interrupt_response": False}

    def session_config(self, mic: str | None = None, bond: Bond = FRIEND) -> dict:
        """`mic`: "near_field" (a headset or a phone held close) or "far_field" (a laptop or
        room microphone): OpenAI's noise reduction is tuned for each. Default: the setting.
        `bond`: who the AI is to this person (persona, voice, turn-taking patience)."""
        s = self.settings
        noise = mic if mic in NOISE_REDUCTION else s.realtime_noise_reduction
        return {
            "type": "realtime",
            "model": s.realtime_model,
            "instructions": realtime_instructions(bond),
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    # Background noise (a fan, traffic, a TV) is removed before the model
                    # listens, so turns are detected and words heard more reliably.
                    **({"noise_reduction": {"type": noise}} if noise != "off" else {}),
                    "transcription": {"model": s.realtime_transcribe_model},
                    "turn_detection": self.turn_detection(bond),
                },
                "output": {"voice": self.voice_for(bond)},
            },
            # His body and face: "dance karo", "turn around", "smile for me" (see performances.py).
            "tools": [tool_definition()],
            "tool_choice": "auto",
        }

    async def mint(self, mic: str | None = None, bond: Bond = FRIEND) -> dict:
        if not self.available:
            raise RealtimeUnavailable("Realtime voice needs AEE_OPENAI_API_KEY in backend/.env")
        now = time.monotonic()
        while self._minted and now - self._minted[0] > 3600:
            self._minted.popleft()
        if len(self._minted) >= self.settings.realtime_sessions_per_hour:
            raise RealtimeUnavailable("Too many voice sessions this hour (cost guard).")
        import httpx

        client = self.client or httpx.AsyncClient(timeout=httpx.Timeout(10.0, connect=5.0))
        try:
            r = await client.post(  # type: ignore[attr-defined]
                CLIENT_SECRETS_URL,
                headers={"Authorization": f"Bearer {self.settings.openai_key}"},
                json={"expires_after": {"anchor": "created_at", "seconds": KEY_TTL_S},
                      "session": self.session_config(mic, bond)},
            )
        finally:
            if self.client is None:
                await client.aclose()  # type: ignore[attr-defined]
        if r.status_code != 200:
            detail = ""
            try:
                detail = (r.json().get("error") or {}).get("message", "")[:200]
            except Exception:  # noqa: BLE001
                pass
            logger.warning("realtime key refused", extra={"status": r.status_code, "detail": detail})
            raise RealtimeUnavailable(f"OpenAI refused the voice session ({r.status_code}). {detail}")
        data = r.json()
        self._minted.append(now)
        turn = self.turn_detection(bond)
        logger.info("realtime session key minted", extra={
            "model": self.settings.realtime_model, "role": bond.role,
            "turn": turn.get("eagerness") or turn["type"]})
        return {
            "key": data.get("value"),
            "expires_at": data.get("expires_at"),
            "model": self.settings.realtime_model,
            "voice": self.voice_for(bond),
            "instructions": realtime_instructions(bond),
            "turn": turn,
        }
