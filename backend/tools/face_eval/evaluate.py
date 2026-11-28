"""Expression accuracy on real faces, through the app's own pipeline.

    backend/.venv/bin/python backend/tools/face_eval/evaluate.py [--compare-odds]

Input: .run/face_eval/feats.json (extract_features.cjs: MediaPipe blendshapes and the app's face
crop for each photo). For each face: the EmotionNet CNN reads the crop (cached), the engine's
FacialExpressionEstimator runs 1.6 s of frames, and the label is compared with the photo's.

Each photo is a different person, so their own resting face is unknown: the average neutral
photo stands in for it (blendshape baseline and the CNN's resting reading), as if the app had
watched them for a few calm seconds.
"""

from __future__ import annotations

import argparse
import base64
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.protocol import FaceFeatures  # noqa: E402
from app.perception.vision import expression as X  # noqa: E402
from app.perception.vision.emotion_cnn import CNN_CLASSES, CnnEmotion, preprocess, softmax  # noqa: E402
from app.perception.vision.features import assess_quality  # noqa: E402

DATA = ROOT / ".run" / "face_eval"
TARGET = {"anger": "frowning", "disgust": "disgust", "fear": "fear", "happy": ("smiling", "laughing"),
          "neutral": "neutral", "sad": "sad", "surprise": "surprised"}


def cnn_probs(feats: list[dict]) -> dict[str, list]:
    cache = DATA / "cnn_b0.json"
    if cache.exists():
        return json.loads(cache.read_text())
    import onnxruntime as ort
    s = ort.InferenceSession(str(ROOT / "backend/models/enet_b0_8_va_mtl.onnx"), providers=["CPUExecutionProvider"])
    out = {}
    for f in feats:
        x = preprocess(base64.b64decode(f["crop"]))
        o = s.run(None, {s.get_inputs()[0].name: np.concatenate([x, x[:, :, :, ::-1]], 0).copy()})[0]
        out[f"{f['cls']}/{f['file']}"] = [((softmax(o[0][:8]) + softmax(o[1][:8])) / 2).tolist(), o.mean(0)[8:10].tolist()]
    cache.write_text(json.dumps(out))
    return out


SPREAD = True


def evaluate(feats: list[dict], P: dict, label: str) -> float:
    rest_bs = {k: float(np.mean([f["bs"][k] for f in feats if f["cls"] == "neutral"])) for k in feats[0]["bs"]}
    rest_cnn = {c: float(np.mean([P[f"{f['cls']}/{f['file']}"][0][i] for f in feats if f["cls"] == "neutral"]))
                for i, c in enumerate(CNN_CLASSES)}
    hits, tot = collections.Counter(), collections.Counter()
    confusion = collections.defaultdict(collections.Counter)
    for f in feats:
        est = X.FacialExpressionEstimator()
        for k, v in rest_bs.items():
            est.baseline.values[k] = min(v, est.baseline._cap(k))
        est._auto_neutral, est._auto_s = dict(rest_cnn), 10.0  # resting face already learned
        if SPREAD:  # ...and how much a typical resting face's CNN reading wanders around it
            est._rest_logit = {c: X._logit(rest_cnn[c]) for c in X.AUTO_BIAS_CLASSES}
            est._rest_var = {c: X.SPREAD_PRIOR ** 2 for c in X.AUTO_BIAS_CLASSES}
        hp = f["pose"]
        frame = FaceFeatures(type="face.features", seq=1, ts=0, present=True,
                             blendshapes={k: min(1.0, max(0.0, v)) for k, v in f["bs"].items()},
                             head_pose=hp, bbox=f["bbox"])
        q = assess_quality(frame).quality
        p, va = P[f"{f['cls']}/{f['file']}"]
        e = None
        for i in range(24):
            cnn = CnnEmotion({c: float(v) for c, v in zip(CNN_CLASSES, p)}, va[0], va[1], time.monotonic())
            e = est.update(frame.blendshapes, q, i * 66.0, cnn=cnn)
        tgt = TARGET[f["cls"]]
        ok = e.dominant in tgt if isinstance(tgt, tuple) else e.dominant == tgt
        hits[f["cls"]] += ok
        tot[f["cls"]] += 1
        confusion[f["cls"]][e.dominant] += 1
    acc = {c: hits[c] / tot[c] for c in tot}
    mean = float(np.mean(list(acc.values())))
    print(f"{label:34s} mean {mean:.1%} | " + " ".join(f"{c} {acc[c]:.0%}" for c in sorted(acc)))
    false_sad = sum(confusion[c]["sad"] for c in confusion if c != "sad")
    print(f"{'':34s} false 'sad' on other faces: {false_sad}; neutral faces read as: {dict(confusion['neutral'].most_common(4))}")
    return mean


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare-odds", action="store_true", help="also run the plain-subtraction rule")
    ap.add_argument("--compare-spread", action="store_true",
                    help="also run without the resting-wander rule (as before it was learned)")
    args = ap.parse_args()
    feats = [f for f in json.loads((DATA / "feats.json").read_text()) if not f.get("missing")]
    P = cnn_probs(feats)
    print(f"{len(feats)} faces")
    if args.compare_odds:
        X.USE_ODDS = False
        evaluate(feats, P, "rest subtracted (before)")
        X.USE_ODDS = True
    global SPREAD
    if args.compare_spread:
        SPREAD = False
        evaluate(feats, P, "without resting wander")
        SPREAD = True
    evaluate(feats, P, "current")


if __name__ == "__main__":
    main()
