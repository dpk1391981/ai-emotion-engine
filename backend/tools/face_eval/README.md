# Face expression evaluation (real faces, the app's own pipeline)

Measures how well the app reads expressions on real photos, end to end: MediaPipe in a
browser (blendshapes and the vision worker's face crop), then the engine's FACS rules, CNN,
fusion, smoothing and labels. Use it before and after any change to the expression code.

```bash
# 1. ~700 labelled photos (AffectNet-HQ via the Hugging Face datasets-server) into .run/face_eval/hq
backend/.venv/bin/python -I backend/tools/face_eval/fetch_faces.py
# 2. MediaPipe features + face crops in headless Chromium (needs Playwright with Chromium)
PLAYWRIGHT=/path/to/node_modules/playwright [CHROME=/path/to/chrome] node backend/tools/face_eval/extract_features.cjs
# 3. accuracy per expression through the engine (--compare-odds: also the older rule)
backend/.venv/bin/python backend/tools/face_eval/evaluate.py
# optional: any emotion CNN on its own, on the same crops
backend/.venv/bin/python backend/tools/face_eval/compare_models.py [model.onnx ...]
```

The photos stay in `.run/face_eval/` on this computer; they are not part of the app. Each
photo is a different person, so the average neutral photo stands in for "their" resting face.
