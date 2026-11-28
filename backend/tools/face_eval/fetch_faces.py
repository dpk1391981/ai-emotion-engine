"""Download a small labelled set of real face photos for checking expression accuracy.

AffectNet-HQ (a Hugging Face copy, research use) through the public datasets-server API:
100 photos for each of 7 expressions (--per-class), resized to at most 640 px, into .run/face_eval/hq/<label>/.
The photos stay on this computer and are never part of the app.

    backend/.venv/bin/python -I backend/tools/face_eval/fetch_faces.py [--per-class 30]
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / ".run" / "face_eval" / "hq"
DATASET = "Toraneko125/affectnethq"
NAMES = ["anger", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
API = "https://datasets-server.huggingface.co"
# The /filter index does not cover every label; these row offsets lie inside the later labels.
OFFSETS = {"sad": tuple(range(21000, 24400, 200)), "surprise": tuple(range(25000, 28400, 200))}


def get(url: str) -> dict:
    for attempt in range(6):
        try:
            return json.load(urllib.request.urlopen(url, timeout=60))
        except Exception:  # noqa: BLE001 - rate limits: wait and retry
            time.sleep(3 + 4 * attempt)
    return {}


def save(row: dict, folder: Path) -> bool:
    try:
        data = urllib.request.urlopen(row["row"]["image"]["src"], timeout=30).read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        if min(im.size) < 200:
            return False
        im.thumbnail((640, 640))
        im.save(folder / f"{row['row_idx']}.jpg", quality=92)
        return True
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=100)
    n = ap.parse_args().per_class
    for label, name in enumerate(NAMES):
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        got = len(list(folder.glob("*.jpg")))
        if name in OFFSETS:
            for off in OFFSETS[name]:
                if got >= n:
                    break
                q = urllib.parse.urlencode({"dataset": DATASET, "config": "default", "split": "train",
                                            "offset": off, "length": 100})
                for r in get(f"{API}/rows?{q}").get("rows", []):
                    if got < n and r["row"]["label"] == label and not (folder / f"{r['row_idx']}.jpg").exists():
                        got += save(r, folder)
        off = 0
        while got < n and off < 1000 and name not in OFFSETS:
            q = urllib.parse.urlencode({"dataset": DATASET, "config": "default", "split": "train",
                                        "where": f'"label"={label}', "offset": off, "length": 20})
            rows = get(f"{API}/filter?{q}").get("rows", [])
            if not rows:
                break
            off += len(rows)
            for r in rows:
                if got < n and not (folder / f"{r['row_idx']}.jpg").exists():
                    got += save(r, folder)
            time.sleep(1)
        print(f"{name}: {got}")


if __name__ == "__main__":
    main()
