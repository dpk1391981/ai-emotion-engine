# AEE technology guide

What runs where, which deep-learning models are used, what OpenAI does (and does not) do, and
which file implements each part. For the design and the measured accuracy see
[ARCHITECTURE.md](ARCHITECTURE.md).

```
 BROWSER (your computer or phone)                       ENGINE (Python, 127.0.0.1:8000)
 ───────────────────────────────                        ────────────────────────────────
 camera ─► MediaPipe Face Landmarker (DL) ─ blendshapes ─► FACS rules ─┐
        │                                └ face crop ───► EmotionNet CNN (DL) ─┤─► fusion ─► your
        ├► MediaPipe Gesture Recognizer (DL) ─ hands ───► gesture detector     │   expression
        └► MediaPipe Pose Landmarker (DL) ─── body ─────► body language        │
 mic ───► voice features (signal processing) ───────────► tone of voice ───────┘
        └► (classic mode) one utterance ────────────────► Whisper speech-to-text (DL)
                                                              │
                                    emotion engine (simulated feelings) ◄──┘
                                                              │
 3D AI human "Arjun" (three.js) ◄── face plan, gestures ──── expression planner
        ▲ voice                                               │
        └──── OpenAI (cloud): Realtime voice call, or chat reply + text-to-speech
```

Raw video never leaves the browser. Only face *numbers* (blendshapes, head angles) and a small
224×224 face snapshot go to the local engine. Only conversation (your speech or text, plus a
few lines of live context) goes to OpenAI, and only when a key is set.

## 1. Deep learning and the CNN

| Model | What it does | Where it runs | File |
|---|---|---|---|
| **MediaPipe Face Landmarker** (BlazeFace detector + face-mesh network + blendshape network) | 478 face landmarks, head pose, 52 ARKit blendshapes (smile, brow raise, blink, eye direction…) | Browser, Web Worker, WebGL GPU (WASM CPU fallback), ~10–30 fps | `frontend/src/lib/perception/vision.worker.ts`, `faceTracker.ts` |
| **EmotionNet CNN**: HSEmotion `enet_b0_8_va_mtl` (EfficientNet-B0, trained on ~400k AffectNet faces, Apache-2.0) | 8 expression probabilities (anger, contempt, disgust, fear, happiness, neutral, sadness, surprise) + valence and arousal | Engine, ONNX Runtime on CPU, ~10 face snapshots/s, ~25–40 ms each (face + mirror image averaged) | `backend/app/perception/vision/emotion_cnn.py` |
| HSEmotion `enet_b2_8` (EfficientNet-B2), optional | A second CNN for an ensemble, temperature-calibrated (T = 0.4, weight 0.3). Off by default: about +1 % accuracy for 3× the CPU time | Engine (only with `AEE_FACE_CNN_SECOND_MODEL`) | same file |
| **MediaPipe Gesture Recognizer** | 21 hand landmarks per hand + signs (open palm, thumbs up, victory…) | Browser worker, up to 15 fps (slows down if the face lane falls behind) | `handTracker.ts` |
| **MediaPipe Pose Landmarker (lite)** | 33 body points: shoulders, arms, wrists | Browser worker, up to 8 fps | `poseTracker.ts` |
| **Whisper `base.en`** (faster-whisper / CTranslate2) | Speech-to-text in classic voice mode | Engine, CPU, local (downloads once, ~145 MB) | `backend/app/conversation/stt.py` |

### How the face is read

1. **Landmarks and blendshapes** (MediaPipe, browser), smoothed with a One Euro filter.
2. **Face snapshot**: the worker rotates the face upright by the eye corners, crops it with a
   margin, and sends a 224×224 JPEG to the engine.
3. **CNN** (EmotionNet): the snapshot and its mirror image are classified together and averaged
   (test-time augmentation).
4. **FACS rules**: Action-Unit rules over the blendshapes, measured against *your* resting face
   (an adaptive baseline that learns only while your face is calm). Examples: laugh = cheek
   raise + lip-corner pull + lips apart + jaw drop; sad = lip corners down + inner brows up.
5. **Fusion**: 65 % CNN + 35 % rules, weighted by image quality and how fresh the CNN reading is.
   The rules keep subtle sadness the CNN misses; the CNN vetoes rule mistakes (crying read as
   laughing, a concentrating brow read as a frown).
6. **Personalisation**: the CNN's reading of your resting face is learned automatically, and
   "Teach Arjun my face" fits a personal profile (kept only in your browser).
7. **Smoothing + hysteresis** → label (smiling, laughing, surprised, frowning, sad, fear,
   disgust, contempt, neutral) with a confidence.

Measured on 209 real faces through this exact pipeline: 69 % mean over 7 expressions, 100 %
for smiles and laughs (details in ARCHITECTURE.md). Re-run the measurement any time with the
tool in `backend/tools/face_eval/` (download faces, extract features in a browser, evaluate).

**Why this CNN** (each alone on the same 209 real faces, Nov 2026): EfficientNet-B0 `va_mtl`
69.3 % at 59 ms/face; B2-7 classes 69.3 % at 113 ms; B0 fine-tuned on video (AFEW / VGAF)
68.5 / 68.9 %; B2-8 classes 66.0 %; MobileViT 65.5 % at 213 ms; MobileFaceNet 43.6 %. Ensembles
gain at most 2 points (71.3 % for three models at ~4× the CPU) and none helps sadness, so the
single B0 stays: bigger is slower here, not better.

### Other signals (no extra models; geometry and timing on the network outputs)

| Signal | How | File |
|---|---|---|
| Blinks, winks, eyebrow flash | blendshape timing against your resting face | `gestures.py` (FacialGestureDetector), `faceSignals.ts` |
| Eye movement (look away / down / back) | head angle + eye-in-head angle against the learned "looking at Arjun" direction | `gestures.py` (GazeDetector) |
| Nod / head shake | zig-zag oscillation on head pitch / yaw | `gestures.py` (HeadGestureDetector) |
| Wave, handshake, signs | hand motion, size growth toward the camera, MediaPipe gesture labels | `gestures.py` (HandGestureDetector) |
| Namaste, shrug, arms crossed, lean, slump | pose geometry | `body.py` |

## 2. Voice

### Reading your voice (local, no AI service)
The mic runs through an AudioWorklet and a Web Worker that compute loudness, pitch,
pitch variation, speech rhythm and spectrum (analysed every 20 ms). No audio is sent for this, only
the numbers. The engine compares them with *your* normal voice: calm, raised (agitated), soft,
or laughing ("ha-ha" bursts at 3–8 Hz). Files: `frontend/src/lib/audio/`,
`backend/app/perception/audio/prosody.py`, face+voice fusion in `perception/fusion.py`.

### Arjun's voice: two modes

| | Realtime voice (default with a key) | Classic voice |
|---|---|---|
| How | speech-to-speech call over WebRTC, browser ↔ OpenAI directly | your speech → Whisper (local) → chat model → text-to-speech |
| Speed | typically under 1 s from the end of your sentence | 2–4 s |
| Hears your tone directly | yes (the model hears the audio) | via the voice-feature numbers |
| Lip sync | from the live audio stream | from the audio clip |
| Files | `frontend/src/lib/conversation/realtimeCall.ts`, `backend/app/conversation/realtime.py`, `api/realtime.py` | `conversation/manager.py`, `stt.py`, `llm.py`, `expression/tts.py` |

Without a key, or offline: local Whisper still transcribes, an offline companion replies, and
espeak-ng speaks.

## 3. OpenAI: what is used and where

The key lives only in `backend/.env` (`AEE_OPENAI_API_KEY`) and never reaches the browser.

| OpenAI service | Model (this install) | Used for | Called from |
|---|---|---|---|
| **Realtime API** (WebRTC) | `gpt-realtime-2.1-mini` (`AEE_REALTIME_MODEL`), voice `ash` (`AEE_REALTIME_VOICE`) | The live voice call: hears you, thinks, answers in Arjun's voice | The **browser** connects to `api.openai.com/v1/realtime/calls` with a short-lived key (must be used within 2 minutes) that the **engine** mints at `POST /v1/realtime/client_secrets` (`conversation/realtime.py`). Cost guard: 30 calls/hour |
| Realtime transcription | `gpt-4o-mini-transcribe` | Text of what you said in a call (chat log, emotion engine, history) | inside the Realtime session |
| **Chat Completions** | `gpt-4.1-mini` (`AEE_LLM_MODEL`) | Classic mode replies, plus a one-line appraisal of your message's meaning (valence, intent) | engine, `conversation/llm.py` |
| **Text-to-speech** | `gpt-4o-mini-tts`, voice `onyx` (`AEE_TTS_OPENAI_VOICE`) | Classic mode voice, with speaking styles (gentle, cheerful, warm, curious, calm); clips cached on disk | engine, `expression/tts.py` |
| Speech-to-text (optional) | `whisper-1` | Only if `AEE_STT_PROVIDER=openai`; the default is local Whisper | engine, `conversation/stt.py` |

**What is sent to OpenAI:** your words (audio in a call, text in classic mode), the
conversation so far, the persona instructions, and a few lines of *live context*, for example
"face appears: smiling (0.82)", "tone of voice: laughing", "looked away", "your simulated
emotion: happiness". The live context is described to the model as estimates, never facts.
Never sent: video, face images, or the face snapshots (the CNN runs locally).

The prompts are in `backend/app/conversation/prompt.py` (persona "Arjun": warm Indian
English, honest that he is an AI) and `situations.py` (what to say when he notices you look
sad, laugh, wave, shake hands…).

### Keeping the voice in sync with what the camera sees (the "emotional brain")

In a Realtime call the voice model chooses the words, but the perception and emotion engine is
the brain that tells it what is going on:

- **Before every reply** the browser adds an *emotional brief* (`lib/conversation/emotionalBrief.ts`):
  your face right now, what it mostly showed over the last 20 seconds, how it changed over the
  last minutes, your tone of voice, your gestures and eye movement, Arjun's own feeling, and
  "how to respond now" (for example: you look low → gently say you seem a bit down and ask
  what happened or whether you'd like help; you laugh → laugh along and ask what's funny).
- **What the engine notices is never dropped** for bad timing (`realtimeCall.ts`): a check-in
  ("you look sad") or a gesture reply (a wave, a namaste, a handshake) is spoken at once if the
  call is quiet, otherwise at the next quiet moment or folded into the next reply (fresh for
  12 s). Gestures without words of their own (a nod = yes, a head shake = no, looking away)
  only shape the next reply.
- **His face follows his words as he says them:** the first words of each reply stream to the
  engine, which sets his speaking style (gentle, cheerful, warm…) for the face at once.

### Background noise

The call's audio goes through OpenAI's input noise reduction, tuned to the microphone: the
browser asks for "near field" with a headset or on a phone and "far field" with a laptop or
room microphone (`AEE_REALTIME_NOISE_REDUCTION` sets the default, `off` disables it). The
tone-of-voice analysis now uses the browser's noise suppression too (a fan or a TV must not
count as talking), with automatic gain kept off so loud and soft speech still differ.

## 4. The emotion engine (Arjun's simulated feelings)

Not a neural network: a small dynamical model of 7 emotions (happiness, sadness, curiosity,
surprise, excitement, calmness, empathy) plus a slow mood. Your expression, tone and gestures
push targets ("appraisal"); each emotion rises and falls with its own time constant; when you
smile after a sad moment his concern fades quickly ("relief"). The expression planner turns
this into face targets (smile, brows, eyes, laugh) plus a fast mirroring reflex.
Files: `backend/app/emotion/engine.py`, `backend/app/expression/planner.py`.

## 5. The 3D AI human

| Part | Technology |
|---|---|
| Rendering | three.js (WebGL), ~60 fps, pixel budget so the face tracker keeps its GPU time |
| Character | Rocketbox Business_Male_06 (GLB) with ARKit face morphs: Duchenne smile, laugh, brows, blinks, lip sync |
| Body | hand goals solved with two-bone IK (wrist target, elbow direction, finger and palm direction, all moving with the body): the "hi" wave, the handshake offer and the namaste; other gestures (nod, laugh, comfort, thumbs up…) as joint angles |
| Look | shirt dye shader, baked ambient occlusion, emotion-coloured rim light |
| Stage | video loop backdrop, live canvas "aura" (drifting lights, halo that follows his voice), ambience loop |
| Files | `frontend/src/components/avatar/HumanAvatar3D.tsx`, `lib/avatar3d/rigs.ts`, `poses.ts`, `humanLook.ts` |

**ArtCraft tools used for assets** (content creation, not recognition): EffectCraft for the
studio backdrop loop, SoundCraft for the room ambience, TextureCraft for the baked shadows and
shirt texture.

## 6. Stack

| Layer | Technology |
|---|---|
| Browser app | Next.js 16, React 19, TypeScript, Web Workers, WebGL/WASM, Web Audio (AudioWorklet), WebRTC, OffscreenCanvas |
| Engine | Python 3.10, FastAPI, Uvicorn, asyncio, Pydantic, ONNX Runtime, CTranslate2 (faster-whisper), NumPy, Pillow, httpx |
| Link | WebSocket (JSON + binary face snapshots and audio), HTTP for voice clips |
| Phone | LAN HTTPS proxy with an access key (`AEE_LAN=1 ./start.sh`) |
| Diagnostics | session-close log line; opt-in numbers-only trace (`AEE_TRACE=1`) in `.run/traces/` |
