"""Replays recorded sessions (.run/traces/*.jsonl) through the engine's expression estimator.

    backend/.venv/bin/python backend/tools/trace_replay/replay.py [trace.jsonl ...]

Each face record holds the live FACS rule scores, the CNN reading (and its age) and whether the
user was talking. The estimator's CNN handling, fusion, smoothing and labels run as in the app,
so a change to that code can be measured on the user's real sessions (the label counts, and how
many negative labels had no supporting facial movement). Numbers only: the traces hold no
images, audio or words.
"""

from __future__ import annotations

import collections
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "backend"))

from app.perception.vision import expression as X  # noqa: E402
from app.perception.vision.emotion_cnn import CNN_CLASSES, CnnEmotion  # noqa: E402

NEG = ("sad", "frowning", "fear", "disgust", "contempt")


class Recorded:
    """An expression model that returns the rule scores recorded live for the current frame."""

    def __init__(self) -> None:
        self.rules: dict[str, float] = {}

    def score(self, bs):  # noqa: ANN001 - same shape as BlendshapeRuleModel.score
        return {k: self.rules.get(k, 0.0) for k in X.EXPRESSIONS}


def replay(path: str) -> collections.Counter:
    model = Recorded()
    est = X.FacialExpressionEstimator(model=model)
    mode = "idle"
    out: collections.Counter = collections.Counter()
    for line in open(path):
        r = json.loads(line)
        if r.get("k") == "ai":
            mode = r["mode"]
            continue
        if r.get("k") != "face":
            continue
        model.rules = r["rules"]
        cnn = None
        if r.get("cnn") and all(r["cnn"].get(c) is not None for c in CNN_CLASSES):
            age = r.get("cnnAge") or 0.0
            cnn = CnnEmotion({c: float(r["cnn"][c]) for c in CNN_CLASSES}, 0.0, 0.0,
                             time.monotonic() - age)
        e = est.update({}, r.get("q") or 0.0, float(r["t"]), cnn=cnn, talking=mode == "listening")
        out[e.dominant] += 1
        out["recorded:" + r["dom"]] += 1
        if e.dominant in NEG + ("surprised",):
            key = {"sad": "sad", "frowning": "frowning", "fear": "fear",
                   "surprised": "surprised"}.get(e.dominant)
            if key is None or r["rules"].get(key, 0.0) < 0.12:
                out["no-movement:" + e.dominant] += 1
    return out


def main() -> None:
    files = sys.argv[1:] or sorted(glob.glob(str(ROOT / ".run/traces/*.jsonl")))
    total: collections.Counter = collections.Counter()
    for f in files:
        total += replay(f)
    labels = ("neutral", "smiling", "laughing", "surprised") + NEG
    print("label       replayed  recorded-live  replayed-without-movement")
    for k in labels:
        print(f"{k:<11} {total[k]:8d}  {total['recorded:' + k]:13d}  {total['no-movement:' + k]:8d}")


if __name__ == "__main__":
    main()
