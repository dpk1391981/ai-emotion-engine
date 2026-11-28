"""Opt-in diagnostic trace of the face pipeline (numbers only, never images, audio or words).

Turned on with AEE_TRACE_DIR (start.sh sets it when run as `AEE_TRACE=1 ./start.sh`). For each
session it records, about 5 times a second, what the pipeline saw and decided:

    raw blendshapes (key ones) ─► baseline ─► FACS rule scores ─┐
    CNN probabilities, their age and weight ───────────────────┴─► fused scores ─► label
    and what the AI human's face was told to do in return

It is written as JSON lines to <dir>/<time>-<session>.jsonl when the session ends, so a
problem such as "it doesn't see my smile" can be checked against real numbers.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.core.protocol import FaceFeatures
    from app.perception.vision.expression import ExpressionEstimate, FacialExpressionEstimator

logger = logging.getLogger(__name__)

EVERY_MS = 200.0
MAX_RECORDS = 20_000  # about an hour at 5 per second
_KEYS = ("smiling", "laughing", "sad", "surprised", "frowning", "fear")
_CNN = ("happiness", "neutral", "sadness", "surprise", "anger", "fear", "disgust", "contempt")


def _r(v: float | None, d: int = 3) -> float | None:
    return None if v is None else round(float(v), d)


def _pair(bs: dict[str, float], base: str) -> float:
    return (bs.get(base + "Left", 0.0) + bs.get(base + "Right", 0.0)) / 2


class SessionTrace:
    def __init__(self, directory: str, session_id: str) -> None:
        self.dir = Path(directory)
        self.session_id = session_id
        self.t0 = time.monotonic()
        self.records: list[dict] = []
        self._last_face = -1e9
        self._last_ai = -1e9

    def _t(self) -> float:
        return round((time.monotonic() - self.t0) * 1000)

    def _add(self, rec: dict) -> None:
        if len(self.records) < MAX_RECORDS:
            self.records.append(rec)

    def face(self, frame: FaceFeatures, quality: float, issues: list[str],
             est: ExpressionEstimate, ex: FacialExpressionEstimator) -> None:
        t = self._t()
        if t - self._last_face < EVERY_MS and not est.changed:
            return
        self._last_face = t
        bs = frame.blendshapes
        base = ex.baseline.values
        hp = frame.head_pose
        cnn = est.cnn or {}
        ref = ex.neutral_reference()
        self._add({
            "k": "face", "t": t, "q": _r(quality, 2), "iss": issues or None,
            "fps": frame.fps, "inf": frame.inference_ms,
            "hp": [hp.yaw, hp.pitch, hp.roll] if hp else None,
            "bs": {
                "smile": _r(_pair(bs, "mouthSmile")), "jaw": _r(bs.get("jawOpen", 0.0)),
                "cheek": _r(_pair(bs, "cheekSquint")), "brIn": _r(bs.get("browInnerUp", 0.0)),
                "brDn": _r(_pair(bs, "browDown")), "brOut": _r(_pair(bs, "browOuterUp")),
                "frown": _r(_pair(bs, "mouthFrown")), "press": _r(_pair(bs, "mouthPress")),
                "squint": _r(_pair(bs, "eyeSquint")), "wide": _r(_pair(bs, "eyeWide")),
                "sneer": _r(_pair(bs, "noseSneer")), "stretch": _r(_pair(bs, "mouthStretch")),
                "blink": [_r(bs.get("eyeBlinkLeft", 0.0), 2), _r(bs.get("eyeBlinkRight", 0.0), 2)],
                "lookH": _r(_pair(bs, "eyeLookOut") - _pair(bs, "eyeLookIn"), 2),
                "lookV": _r(_pair(bs, "eyeLookUp") - _pair(bs, "eyeLookDown"), 2),
            },
            "base": {k: _r(base.get(n, 0.0)) for k, n in (
                ("smile", "mouthSmileLeft"), ("jaw", "jawOpen"), ("frown", "mouthFrownLeft"),
                ("brIn", "browInnerUp"), ("brDn", "browDownLeft"), ("blink", "eyeBlinkLeft"))},
            "rules": {k: _r(ex.last_rules.get(k, 0.0)) for k in _KEYS},
            "cnn": {k: cnn.get(k) for k in _CNN} if cnn else None,
            "cnnAge": _r(ex.last_cnn_age, 3), "cnnW": _r(ex.last_cnn_w, 2),
            "ref": {k: _r(v) for k, v in ref.items()} if ref else None,
            "gains": ex.gains or None,
            "sc": {k: _r(est.scores.get(k, 0.0)) for k in _KEYS},
            "dom": est.dominant, "conf": _r(est.confidence, 2),
        })

    def ai(self, face: dict, dominant: str, mode: str) -> None:
        t = self._t()
        if t - self._last_ai < EVERY_MS:
            return
        self._last_ai = t
        keep = ("mouth_curve", "mouth_open", "laugh", "brow_raise", "brow_tilt", "eye_open", "eye_squint")
        self._add({"k": "ai", "t": t, "dom": dominant, "mode": mode,
                   "face": {k: _r(face[k], 2) for k in keep if isinstance(face.get(k), (int, float))}})

    def event(self, kind: str, name: str, conf: float | None = None) -> None:
        self._add({"k": kind, "t": self._t(), "name": name, "conf": _r(conf, 2)})

    def write(self, summary: dict) -> Path | None:
        if not self.records:
            return None
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            path = self.dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{self.session_id}.jsonl"
            with path.open("w") as f:
                f.write(json.dumps({"k": "summary", **summary}) + "\n")
                for r in self.records:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
            return path
        except OSError as exc:
            logger.warning("could not write the diagnostic trace", extra={"error": str(exc)[:120]})
            return None
