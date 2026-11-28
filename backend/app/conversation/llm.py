"""Language-model providers for conversation.

- OpenAICompatibleLLM  OpenAI's Chat Completions API, or any server that speaks it
                       (Ollama, LM Studio, vLLM), chosen by base URL. Streams tokens so
                       speech can start after the first sentence.
- OfflineCompanion     No network and no key: short, kind, rule-based replies, so a
                       conversation still works (and tests are deterministic).

Every provider streams the same format: line 1 is a JSON appraisal of the user's last
message, then the spoken reply.
"""

from __future__ import annotations

import json
import logging
import random
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol
from urllib.parse import urlparse

from app.conversation.appraisal import lexicon_appraisal
from app.conversation.prompt import build_messages

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class ReplyRequest:
    user_text: str
    history: list[tuple[str, str]]  # (role "user" | "ai", text), oldest first
    context: dict  # see prompt.build_context
    memory: str | None = None
    system: str | None = None  # the persona for this relationship (default: the friend)
    language_hint: str | None = None  # "reply only in Hindi…" when the user spoke Hindi


class LLMProvider(Protocol):
    name: str
    model: str
    available: bool

    def stream(self, req: ReplyRequest) -> AsyncIterator[str]: ...

    async def complete(self, messages: list[dict[str, str]], max_tokens: int) -> str: ...


class OpenAICompatibleLLM:
    name = "openai-compatible"
    available = True

    def __init__(
        self,
        api_key: str | None,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        max_tokens: int = 180,
        timeout_s: float = 25.0,
        client=None,
    ) -> None:
        import httpx

        self.model = model
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self._key = api_key
        host = urlparse(self.base_url).hostname or ""
        self.name = "openai" if host.endswith("openai.com") else "openai-compatible"
        # OpenAI's newer models only accept max_completion_tokens; other servers expect max_tokens.
        self._max_param = "max_completion_tokens" if self.name == "openai" else "max_tokens"
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_s, connect=5.0))
        self.reachable: bool | None = None  # unknown until checked
        self._checked_at = 0.0

    async def ensure_reachable(self, max_age_s: float = 30.0) -> bool:
        """Is the model server answering? Cached; re-checked every max_age_s, so starting
        Ollama (or fixing the network) is picked up without restarting the engine."""
        import time

        now = time.monotonic()
        # A failure is re-checked after 5 s (it may have been a busy moment), success after 30 s.
        age_limit = max_age_s if self.reachable else min(max_age_s, 5.0)
        if self.reachable is not None and now - self._checked_at < age_limit:
            return self.reachable
        self._checked_at = now
        try:
            resp = await self._client.get(f"{self.base_url}/models", headers=self._headers(),
                                          timeout=8.0)
            # 401/403 still means the server is there (the key is the problem, reported later).
            self.reachable = resp.status_code < 500
        except Exception:  # noqa: BLE001 - connection refused, DNS, timeout…
            self.reachable = False
        return self.reachable

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._key}"} if self._key else {}

    async def stream(self, req: ReplyRequest) -> AsyncIterator[str]:
        payload = {
            "model": self.model,
            "messages": build_messages(req.user_text, req.history, req.context, req.memory,
                                       req.system, language_hint=req.language_hint),
            "stream": True,
            self._max_param: self.max_tokens,
        }
        async with self._client.stream(
            "POST", f"{self.base_url}/chat/completions", json=payload, headers=self._headers()
        ) as resp:
            if resp.status_code != 200:
                body = (await resp.aread()).decode(errors="replace")
                raise LLMError(f"HTTP {resp.status_code}: {body[:240]}")
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                choices = chunk.get("choices") or []
                delta = (choices[0].get("delta") or {}).get("content") if choices else None
                if delta:
                    yield delta

    async def complete(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        resp = await self._client.post(
            f"{self.base_url}/chat/completions",
            json={"model": self.model, "messages": messages, self._max_param: max_tokens},
            headers=self._headers(),
        )
        if resp.status_code != 200:
            raise LLMError(f"HTTP {resp.status_code}")
        choices = resp.json().get("choices") or []
        return str((choices[0].get("message") or {}).get("content", "")) if choices else ""


# ------------------------------------------------------------------ offline fallback

_REPLIES: dict[str, tuple[str, ...]] = {
    "greeting": ("Hi! It's really nice to see you. How are you today?",
                 "Hello there! How's your day going?"),
    "farewell": ("Bye for now. Take care of yourself!", "See you soon. Take care!"),
    "insult": ("I'm sorry I upset you. I'm still here, and I'd like to understand.",
               "That stings a little, but I'm not going anywhere. What's wrong?"),
    "complaint": ("That sounds frustrating. Tell me what happened.",
                  "I'm sorry that's not working. What would help most right now?"),
    "sharing_bad_news": ("That sounds really hard. I'm sorry. Do you want to tell me more?",
                         "I'm sorry you're going through that. I'm here with you."),
    "sharing_good_news": ("That's wonderful news! Tell me more!",
                          "Oh, that's great! I'm so happy for you."),
    "compliment": ("Aww, thank you. That's really kind of you.",
                   "That made me happy. Thank you!"),
    "gratitude": ("You're welcome! I'm happy to help.", "Anytime. I'm glad I could help."),
    "apology": ("It's okay. Thank you for saying that.", "No worries at all. We're good."),
    "question": ("That's a good question. I'm in offline mode right now, so I can't really "
                 "answer it. Add an AI key and I can.",),
    "request": ("I'd like to help, but in offline mode I can only chat simply.",),
}
_SMALL_TALK = ("I hear you. Tell me more.", "Mm, I see. What else is on your mind?",
               "I'm listening. Go on.")


@dataclass
class OfflineCompanion:
    """Rule-based fallback. Same streaming format as a real model."""

    name: str = "offline"
    model: str = "rules"
    available: bool = True
    rng: random.Random = field(default_factory=random.Random)

    async def stream(self, req: ReplyRequest) -> AsyncIterator[str]:
        a = lexicon_appraisal(req.user_text)
        options = _REPLIES.get(a.intent, _SMALL_TALK)
        reply = self.rng.choice(options)
        combined = req.context.get("combined_estimate") or {}
        if (
            a.intent in ("small_talk", "other")
            and combined.get("label") in ("sad", "upset")
            and float(combined.get("confidence") or 0) >= 0.6
        ):
            feeling = "down" if combined["label"] == "sad" else "upset"
            reply = f"You seem a little {feeling}. " + reply
        head = {"valence": round(a.valence, 2), "arousal": round(a.arousal, 2),
                "intent": a.intent, "intensity": round(a.intensity, 2)}
        yield json.dumps(head) + "\n"
        for word in reply.split(" "):  # stream word by word, like a model would
            yield word + " "

    async def complete(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        return ""


def create_llm(provider: str, api_key: str | None, model: str, base_url: str,
               max_tokens: int) -> LLMProvider:
    local_server = "openai.com" not in (urlparse(base_url).hostname or "")
    if provider == "openai" or (provider == "auto" and (api_key or local_server)):
        if api_key or local_server:
            return OpenAICompatibleLLM(api_key, model, base_url, max_tokens)
        logger.warning("No AEE_OPENAI_API_KEY set: using the offline companion")
    return OfflineCompanion()
