"""Persists the AI's emotional state between sessions (emotional continuity).

Only the AI's own state is stored. Nothing about the user (no images, no expression
history) is written to disk.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path

from app.emotion.engine import EmotionStateEngine

logger = logging.getLogger(__name__)


class EmotionStateStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> EmotionStateEngine:
        try:
            data = json.loads(self.path.read_text())
            elapsed = time.time() - float(data.get("saved_at", time.time()))
            return EmotionStateEngine.restore(data, elapsed)
        except FileNotFoundError:
            return EmotionStateEngine()
        except (ValueError, TypeError, OSError) as exc:
            logger.warning("could not read AI state, starting fresh", extra={"error": str(exc)})
            return EmotionStateEngine()

    def _write(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.path)  # atomic, so a crash never leaves a half-written file

    async def save(self, engine: EmotionStateEngine) -> None:
        data = {**engine.snapshot(), "saved_at": time.time()}
        try:
            await asyncio.to_thread(self._write, data)
        except OSError as exc:
            logger.warning("could not save AI state", extra={"error": str(exc)})
