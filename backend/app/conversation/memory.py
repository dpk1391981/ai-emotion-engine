"""Conversational memory, only with the user's consent.

Without consent, the conversation lives in RAM for the session and is gone when it ends.
With consent, recent turns and a short summary are kept in one local JSON file, which the
user can delete at any time ("Forget"). Audio is never stored.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class MemoryRecord:
    summary: str = ""
    turns: list[dict] = field(default_factory=list)  # {"role", "text", "t"}
    updated_at: float = 0.0

    def as_prompt(self, recent: int = 6) -> str | None:
        parts = []
        if self.summary:
            parts.append(f"Summary: {self.summary}")
        if self.turns:
            lines = [f"{'You' if t['role'] == 'ai' else 'User'}: {t['text']}"
                     for t in self.turns[-recent:]]
            parts.append("Last exchanges:\n" + "\n".join(lines))
        return "\n".join(parts) or None


class ConversationMemory:
    def __init__(self, path: Path | None, max_turns: int = 40) -> None:
        self.path = path
        self.max_turns = max_turns

    def load(self) -> MemoryRecord:
        if self.path is None:
            return MemoryRecord()
        try:
            data = json.loads(self.path.read_text())
            return MemoryRecord(
                summary=str(data.get("summary", ""))[:2000],
                turns=[t for t in data.get("turns", []) if isinstance(t, dict)][-self.max_turns:],
                updated_at=float(data.get("updated_at", 0)),
            )
        except FileNotFoundError:
            return MemoryRecord()
        except (ValueError, TypeError, OSError) as exc:
            logger.warning("could not read memory, starting fresh", extra={"error": str(exc)})
            return MemoryRecord()

    def _write(self, rec: MemoryRecord) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"summary": rec.summary, "turns": rec.turns[-self.max_turns:],
                                   "updated_at": time.time()}))
        os.replace(tmp, self.path)

    async def save(self, rec: MemoryRecord) -> None:
        if self.path is None:
            return
        try:
            await asyncio.to_thread(self._write, rec)
        except OSError as exc:
            logger.warning("could not save memory", extra={"error": str(exc)})

    async def forget(self) -> None:
        if self.path is None:
            return
        try:
            await asyncio.to_thread(self.path.unlink)
        except FileNotFoundError:
            pass
