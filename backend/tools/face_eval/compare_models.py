"""Each candidate emotion CNN on its own, on the same real-face crops (.run/face_eval/feats.json).

    backend/.venv/bin/python backend/tools/face_eval/compare_models.py [model.onnx ...]

Top-1 accuracy per expression (7 classes; contempt has no photos here), and the mean confidence
(probability scale matters for the app's thresholds, not for top-1).
"""

from __future__ import annotations

import base64
import collections
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / ".run" / "face_eval"
C8 = ("anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
C7 = ("anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise")
LABEL = {"anger": "anger", "disgust": "disgust", "fear": "fear", "happy": "happiness",
         "neutral": "neutral", "sad": "sadness", "surprise": "surprise"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prep(jpeg: bytes, size: int) -> np.ndarray:
    img = Image.open(io.BytesIO(jpeg)).convert("RGB").resize((size, size), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def main() -> None:
    feats = [f for f in json.loads((DATA / "feats.json").read_text()) if not f.get("missing")]
    models = sys.argv[1:] or [str(ROOT / "backend/models/enet_b0_8_va_mtl.onnx"),
                              str(ROOT / "backend/models/enet_b2_8.onnx"),
                              *sorted(str(p) for p in (DATA / "models").glob("*.onnx"))]
    for path in models:
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        size = s.get_inputs()[0].shape[2]
        names = C7 if s.get_outputs()[0].shape[1] == 7 else C8
        hits, tot, conf = collections.Counter(), collections.Counter(), []
        t0 = time.perf_counter()
        for f in feats:
            x = prep(base64.b64decode(f["crop"]), size)
            o = s.run(None, {s.get_inputs()[0].name: np.concatenate([x, x[:, :, :, ::-1]], 0).copy()})[0]
            p = (softmax(o[0][: len(names)]) + softmax(o[1][: len(names)])) / 2
            hits[f["cls"]] += names[int(p.argmax())] == LABEL[f["cls"]]
            tot[f["cls"]] += 1
            conf.append(float(p.max()))
        ms = (time.perf_counter() - t0) * 1000 / len(feats)
        acc = {c: hits[c] / tot[c] for c in tot}
        print(f"{Path(path).name:26s} mean {np.mean(list(acc.values())):.1%} | "
              + " ".join(f"{c[:4]} {acc[c]:.0%}" for c in sorted(acc))
              + f" | confidence {np.mean(conf):.2f} | {ms:.0f} ms/face (with mirror)")


if __name__ == "__main__":
    main()
