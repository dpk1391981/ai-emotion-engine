"""Deep-learning facial emotion recognition (a convolutional neural network).

Model: HSEmotion `enet_b0_8_va_mtl` (A. Savchenko, Apache-2.0). It is an EfficientNet-B0 CNN
trained on AffectNet (~400k real-world faces) to recognise 8 expression categories plus
valence and arousal. Input: an upright 224x224 RGB face snapshot, made in the browser
from the face landmarks. It runs with ONNX Runtime on the CPU in about 25 ms per face (the face and its mirror
image, averaged).

Like every expression model, it estimates what a face *shows*, not what a person feels.
"""

from __future__ import annotations

import asyncio
import io
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

# Output order of the HSEmotion 8-class models.
CNN_CLASSES: tuple[str, ...] = (
    "anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise",
)
INPUT_SIZE = 224
MAX_JPEG_BYTES = 200_000
# Optional ensemble partner: EfficientNet-B2 (HSEmotion enet_b2_8, 260 px), off by default.
# Measured on real AffectNet faces (8 classes, 320 validation images): B0 alone 65.6 %; B2 as
# first wired in (raw softmax, weight 0.55) 66.2 %, but its logits are on a much smaller scale,
# so its probabilities are nearly flat and they diluted every reading: P(happiness) on smiling
# faces fell from 0.79 to 0.53, enough to miss many smiles. Calibrated (temperature 0.4) and
# weighted 0.3 it reaches 66.9 % with P(happiness) 0.72, for about 3x the CPU time. Not worth
# the latency by default; set AEE_FACE_CNN_SECOND_MODEL to use it.
SECOND_INPUT = 260
SECOND_EVERY_S = 0.3
SECOND_FRESH_S = 0.45  # an older B2 reading may describe a different expression: not used
SECOND_WEIGHT = 0.3
SECOND_TEMPERATURE = 0.4  # B2's logits are ~2.5x too small: sharpen them before the softmax
# The default partner (downloaded by start.sh): HSEmotion enet_b0_8_best_vgaf, the same
# EfficientNet-B0 size, fine-tuned further on in-the-wild video (VGAF). The two models make
# different mistakes (vgaf is much better on fear, B0 on neutral and sad), so their average beats
# both. Measured on 486 unseen real faces, full pipeline: mean 61.1 % -> 64.2 %, fear 41 % -> 49 %,
# neutral faces read as neutral 59 % -> 66 %, wrong negative labels 54 -> 49. Read on every
# snapshot without the mirror copy (the mirror added nothing here): ~17 ms extra per face.
PARTNER_WEIGHT = 0.5
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class CnnEmotion:
    probs: dict[str, float]  # CNN_CLASSES -> probability, sums to 1
    valence: float  # -1..1
    arousal: float  # roughly -1..1 (AffectNet scale)
    t: float  # monotonic time of the result

    @property
    def top(self) -> tuple[str, float]:
        k = max(self.probs, key=lambda c: self.probs[c])
        return k, self.probs[k]


class EmotionCNN(Protocol):
    name: str
    available: bool

    async def prepare(self) -> None: ...

    async def classify(self, jpeg: bytes) -> CnnEmotion | None: ...


def preprocess(jpeg: bytes, size: int = INPUT_SIZE) -> np.ndarray:
    """JPEG bytes to the network input: 1x3xSxS, ImageNet-normalised."""
    from PIL import Image

    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - _MEAN) / _STD
    return x.transpose(2, 0, 1)[None].astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


class NullEmotionCNN:
    name = "none"
    available = False

    async def prepare(self) -> None:
        return None

    async def classify(self, jpeg: bytes) -> CnnEmotion | None:
        return None


class OnnxEmotionCNN:
    name = "enet_b0_8_va_mtl"

    def __init__(self, path: Path, threads: int = 2, second_path: Path | None = None) -> None:
        self.path = path
        self.second_path = second_path
        self._second = None
        self._second_b2 = False
        self._second_at = -1e9
        self._second_p: np.ndarray | None = None
        self.threads = threads
        self._session = None
        self._error: str | None = None
        self._lock = asyncio.Lock()

    @property
    def available(self) -> bool:
        return self._error is None and self.path.exists()

    def _load(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads  # leave CPU for everything else
        self._session = ort.InferenceSession(
            str(self.path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        try:
            self._load_second()
        except Exception as exc:  # noqa: BLE001 - the ensemble is optional
            logger.warning("second emotion CNN unavailable", extra={"error": str(exc)[:200]})

    async def prepare(self) -> None:
        if self._session is not None or self._error is not None:
            return
        async with self._lock:
            if self._session is None and self._error is None:
                try:
                    await asyncio.to_thread(self._load)
                    logger.info("emotion CNN ready", extra={"model": self.name})
                except Exception as exc:  # noqa: BLE001
                    self._error = str(exc)[:200]
                    logger.warning("emotion CNN unavailable", extra={"error": self._error})

    def _load_second(self) -> None:
        """The stronger EfficientNet-B2 (260 px) for an ensemble, if downloaded."""
        if self.second_path is None or not self.second_path.exists():
            return
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        self._second = ort.InferenceSession(str(self.second_path), sess_options=opts,
                                            providers=["CPUExecutionProvider"])
        self._second_b2 = "b2" in self.second_path.name
        self.name = f"enet_b0_8_va_mtl+{self.second_path.stem}"

    def _run_second(self, jpeg: bytes) -> np.ndarray | None:
        """Every few snapshots: the B2 model's reading (face and mirror, averaged)."""
        now = time.monotonic()
        if self._second is None:
            return None
        if not self._second_b2:  # the B0 partner: every snapshot, one pass
            x = preprocess(jpeg)
            out = self._second.run(None, {self._second.get_inputs()[0].name: x})[0]
            return softmax(out[0][:8])
        if now - self._second_at >= SECOND_EVERY_S:
            x = preprocess(jpeg, SECOND_INPUT)
            both = np.concatenate([x, x[:, :, :, ::-1]], axis=0).copy()
            outs = self._second.run(None, {self._second.get_inputs()[0].name: both})[0]
            t = SECOND_TEMPERATURE
            self._second_p = (softmax(outs[0][:8] / t) + softmax(outs[1][:8] / t)) / 2
            self._second_at = now
        return self._second_p if now - self._second_at < SECOND_FRESH_S else None

    def _run(self, jpeg: bytes) -> CnnEmotion:
        assert self._session is not None
        x = preprocess(jpeg)
        # Test-time augmentation: the face and its mirror image are read together and the
        # results averaged. Faces are near-symmetric, so this cancels much of the noise from
        # lighting on one side, a slightly turned head or crop jitter (~12 ms extra).
        both = np.concatenate([x, x[:, :, :, ::-1]], axis=0).copy()
        outs = self._session.run(None, {self._session.get_inputs()[0].name: both})[0]
        p = (softmax(outs[0][:8]) + softmax(outs[1][:8])) / 2
        out = outs.mean(axis=0)
        p2 = self._run_second(jpeg)
        if p2 is not None:  # ensemble: the partner model (or a calibrated B2, a minority vote)
            w = SECOND_WEIGHT if self._second_b2 else PARTNER_WEIGHT
            p = (1 - w) * p + w * p2
        return CnnEmotion(
            probs={c: float(v) for c, v in zip(CNN_CLASSES, p, strict=True)},
            valence=float(np.clip(out[8], -1, 1)) if len(out) > 8 else 0.0,
            arousal=float(np.clip(out[9], -1, 1)) if len(out) > 9 else 0.0,
            t=time.monotonic(),
        )

    async def classify(self, jpeg: bytes) -> CnnEmotion | None:
        if len(jpeg) > MAX_JPEG_BYTES:
            return None
        if self._session is None:
            await self.prepare()
        if self._session is None:
            return None
        try:
            return await asyncio.to_thread(self._run, jpeg)
        except Exception as exc:  # noqa: BLE001 - one bad snapshot must not break anything
            logger.debug("CNN could not read a face snapshot", extra={"error": str(exc)[:120]})
            return None


def create_emotion_cnn(path: str, second: str | None = None) -> EmotionCNN:
    p = Path(path)
    if p.exists():
        return OnnxEmotionCNN(p, second_path=Path(second) if second else None)
    logger.warning("emotion CNN model not found; face emotions use facial-movement rules only",
                   extra={"path": path})
    return NullEmotionCNN()
