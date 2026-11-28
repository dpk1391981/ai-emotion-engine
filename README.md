# Artificial Emotion Engine (AEE): meet Arjun

**A 3D AI human who reads your face, your gestures and your voice, and reacts the way a person would.**

Talk to Arjun like you're on a video call. Smile and he smiles back. Look low and he gently asks
what happened. Wave, do a namaste or blow a flying kiss, and he answers in kind. Say
*"Arjun, dance karo"* and he breaks into bhangra. Speak Hindi and he replies in Hindi.

▶ **Demo:** [docs/arjun-moves-demo.mp4](docs/arjun-moves-demo.mp4)

> **Scope.** AEE reads **visible signals** (a smile, a raised brow, a wave) and gives each one a
> confidence score. It does not claim to know how anyone really feels, and Arjun's own emotions
> are a simulation, designed to communicate clearly.

---

## Contents

- [Features](#features)
- [How it works](#how-it-works)
- [Tech stack](#tech-stack)
- [Quick start](#quick-start)
- [Things to try](#things-to-try)
- [Configuration](#configuration)
- [Open it on your phone](#open-it-on-your-phone)
- [Project structure](#project-structure)
- [Development and tests](#development-and-tests)
- [Accuracy: an honest note](#accuracy-an-honest-note)
- [Privacy](#privacy)
- [Troubleshooting](#troubleshooting)
- [Credits and licenses](#credits-and-licenses)

## Features

- **Reads facial expressions** with two deep-learning CNNs (EfficientNet-B0, trained on AffectNet
  and fine-tuned on in-the-wild video), cross-checked against FACS rules on MediaPipe's 52 facial blendshapes. It learns each
  person's resting face, so a relaxed face isn't mistaken for "sad".
- **Notices sudden changes** (smiling to sad, suddenly surprised) and asks about them mid-conversation.
- **Understands gestures and body language**: wave, namaste, handshake, thumbs up, peace,
  nod and head shake, clapping, shrugging, hands up, leaning in. **Dance, and he dances with you.** He also notices eating, a phone
  call, a yawn, a flying kiss, and when you turn away to talk to someone else (then he waits
  instead of answering words that weren't meant for him).
- **Hears how you speak**: loud, soft, raised, laughing. Voice tone is fused with your face, so a
  raised voice with a smile reads as excitement and a raised voice with a frown as upset.
- **Natural voice conversation** through OpenAI Realtime (WebRTC, under a second to reply,
  interruptible), with the classic pipeline (speech-to-text, LLM, TTS) as a fallback and a
  fully offline mode.
- **Hindi, English and Hinglish**: he answers in the language you use (pure Hindi in, pure Hindi out).
- **Takes instructions**: "dance", "turn around", "bow", "salute", "namaste", "say hello",
  "flying kiss", "smile", "look surprised" and more, through OpenAI function calling.
- **Has his own emotion engine**: feelings build up and fade like a real mood. The engine
  decides how Arjun feels, not the language model.
- **A photoreal 3D human** (three.js): skin with soft light scattering, wet eyes with catchlights,
  matte cotton, soft shadows, PBR Neutral tone mapping and film grain. A lip-synced face, an
  81-bone skeleton with fingers, and 52 ARKit face shapes.
- **No GPU needed.** Everything runs on an ordinary laptop: face and hand tracking in the
  browser, the emotion CNN on the CPU.

## How it works

```mermaid
flowchart LR
  subgraph Browser["Browser (on your device)"]
    CAM[Webcam] --> MP[MediaPipe<br/>face · hands · pose]
    MIC[Microphone] --> DSP[Voice tone<br/>pitch · loudness]
    MP --> FEAT[Numeric features<br/>+ 224px face crop]
    AV[3D avatar<br/>three.js]
  end
  subgraph Engine["Engine (FastAPI, 127.0.0.1)"]
    CNN[Two emotion CNNs<br/>EfficientNet-B0 · ONNX]
    FACS[FACS rules +<br/>personal baseline]
    FUSE[Face + voice fusion]
    GEST[Gesture & activity<br/>detectors]
    EMO[Emotion engine<br/>appraisal · mood dynamics]
    PLAN[Expression planner<br/>face · body · voice]
  end
  RT[(OpenAI Realtime<br/>voice + perform tool)]
  FEAT -- WebSocket --> CNN & FACS & GEST
  DSP --> FUSE
  CNN & FACS --> FUSE --> EMO
  GEST --> EMO --> PLAN -- WebSocket --> AV
  Browser <-- WebRTC --> RT
  RT -- "perform(dance)" --> PLAN
```

1. **Perception (browser).** MediaPipe CNNs track 478 face points, 52 facial-muscle movements,
   21 points per hand and 33 body points, all on the browser GPU. Only numbers and a small
   upright face crop go to the engine.
2. **Understanding (engine).** The two emotion CNNs (averaged) and the FACS rules each score 8 expressions.
   They are fused, judged against the person's learned resting face, and combined with voice tone.
   Rule-based detectors recognise gestures and activities.
3. **Feeling.** The emotion engine appraises what happened (you smiled, you said something kind,
   you looked away) and updates Arjun's mood, which rises and fades over time.
4. **Responding.** The planner turns his mood and your signals into a facial expression, a body
   gesture and a voice style. In a Realtime call, an emotional brief is passed to the voice
   model, and its `perform` tool lets it make Arjun dance, bow or wave on request.

Full design, behaviour policy and measured latencies: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Every model, and exactly where OpenAI is used: [docs/TECHNOLOGY.md](docs/TECHNOLOGY.md).
Interactive flow diagram: [docs/architecture-flow.html](docs/architecture-flow.html).

## Tech stack

| Area | Technology |
|---|---|
| Face, hand and body tracking | MediaPipe Face Landmarker, Gesture Recognizer, Pose Landmarker (CNNs, WebGL in the browser) |
| Expression recognition | Two HSEmotion EfficientNet-B0 CNNs (`enet_b0_8_va_mtl` + `enet_b0_8_best_vgaf`) on ONNX Runtime + FACS Action-Unit rules |
| Voice conversation | OpenAI Realtime (WebRTC) with function calling; or `gpt-4o-mini-transcribe` / local Whisper (faster-whisper) + any OpenAI-compatible LLM (OpenAI, Ollama) |
| Voice output | OpenAI TTS with emotional style, or espeak-ng offline |
| Voice tone | Hand-written DSP: YIN pitch, FFT brightness, voice activity |
| Backend | Python 3.10+, FastAPI, Pydantic, WebSockets |
| Frontend | Next.js, React, TypeScript |
| 3D | three.js, MeshPhysicalMaterial with custom shader patches; Microsoft Rocketbox avatars |
| Asset and video tools | TextureCraft (baked ambient occlusion), FilmCraft (demo video edit) |

## Quick start

**Requirements:** Python 3.10+, Node.js 18.18+ (20 LTS recommended), a webcam, and Chrome, Edge
or Firefox. Optional: `sudo apt install espeak-ng` for the offline voice.

```bash
git clone <this-repo-url> aee && cd aee
./start.sh     # first run installs everything, then opens the browser
./stop.sh      # stop
```

Open **http://localhost:3000** and click **Start camera**.

On the first run, `start.sh` creates the Python environment, installs the npm packages,
downloads the vision models and the emotion CNN, and builds an optimized frontend. Later runs
start in a few seconds, and it rebuilds automatically when the code changes. Logs go to
`.run/backend.log` and `.run/frontend.log`.

**Add an OpenAI key for natural conversation** (optional; without one it runs in offline mode with
short built-in replies):

```bash
cp backend/.env.example backend/.env
# then edit backend/.env:
AEE_OPENAI_API_KEY=sk-...
AEE_LLM_MODEL=gpt-4.1-mini        # optional; any chat model
```

Or use a free local model with [Ollama](https://ollama.com), with no key:

```
AEE_LLM_BASE_URL=http://localhost:11434/v1
AEE_LLM_MODEL=llama3.2
```

Restart with `./stop.sh && ./start.sh`. With a key, the **⚡ Realtime voice call** becomes the
default way to talk: tap **Start video call** and just speak.

> **Run it plugged in.** No GPU is needed, but battery saver makes everything 2–3× slower. The
> app shows a note when it detects battery saver.

## Things to try

| Do this | Arjun… |
|---|---|
| Smile / laugh | smiles back / laughs along: "What's so funny?" |
| Look surprised | raises his brows: "Whoa! What happened?" |
| Frown or scold him | stays calm and gentle, looks a little hurt, asks if something is wrong |
| Look sad | shows care and asks if you want to talk about it |
| Wave / namaste / flying kiss | waves back / does a namaste / blows a kiss back |
| Thumbs up, peace sign, "I love you" sign | answers with a gesture and a phrase |
| Nod / shake your head | nods along / tilts his head to understand |
| Eat, take a phone call, yawn | notices and mentions it kindly |
| Turn and talk to someone else | waits quietly instead of answering |
| Dance in front of the camera | joins in with his own dance, for as long as you keep going |
| Say "dance karo", "bow", "salute", "turn around" | does it |
| Say "smile", "look sad", "act surprised" | makes the face |
| Speak in Hindi | replies in pure Hindi |
| Speak softly and slowly | "You sound tired. I'm here with you." |

Open **http://localhost:3000/avatar** (the avatar studio) to try every gesture, move and expression.

**URL options:** `?man=classic|casual`, `?kurta=peacock|saffron|emerald|#hex`,
`?shirt=teal|navy|#hex`, `?look=robot`, `?avatar=2d` (light 2D face for slow computers),
`?avatar=anime`, `?detail=0` (turns off the photographic shaders on a weak GPU),
`?tone=aces|agx|neutral`, `?delegate=cpu` (force CPU tracking).

If it misreads your resting face, relax and click **Calibrate neutral face**. It also learns
your resting face over time.

## Configuration

Settings use the `AEE_` prefix, either in `backend/.env` or set before `./start.sh`.

| Setting | Effect |
|---|---|
| `AEE_OPENAI_API_KEY` | Enables the LLM, OpenAI voice, speech-to-text and Realtime calls |
| `AEE_LLM_MODEL`, `AEE_LLM_BASE_URL` | Chat model, and an OpenAI-compatible endpoint (e.g. Ollama) |
| `AEE_REALTIME_MODEL` | e.g. `gpt-realtime-2.1-mini` (cheaper) |
| `AEE_REALTIME_VOICE` | `cedar` (default), `ash`, `echo`, `verse`, `ballad`, `marin` … |
| `AEE_REALTIME_ENABLED=false` | Turns Realtime calls off |
| `AEE_REALTIME_SESSIONS_PER_HOUR` | Cost guard: maximum calls started per hour |
| `AEE_STT_PROVIDER=local` | Keep speech-to-text on this computer (local Whisper, English) |
| `AEE_TTS_PROVIDER=espeak-ng` | Local voice only (nothing sent to OpenAI) |
| `AEE_TTS_OPENAI_VOICE` | OpenAI TTS voice (`ash` default, `onyx` deeper) |
| `AEE_BACKEND_PORT` / `AEE_FRONTEND_PORT` | Ports (default 8000 / 3000) |
| `AEE_DEV=1` | Frontend in hot-reload dev mode |
| `AEE_TRACE=1` | Numbers-only face-pipeline trace per session in `.run/traces/` (stays on; `AEE_TRACE=0` turns it off) |
| `AEE_NO_BROWSER=1` | Don't open a browser tab |

In a Realtime call your browser talks to OpenAI directly over WebRTC. The engine only hands it a
short-lived key, so your OpenAI key never leaves your computer.

## Open it on your phone

```bash
./stop.sh && AEE_LAN=1 ./start.sh
```

The terminal prints a link like `https://192.168.x.x:3443/?key=…` for a phone **on the same
Wi-Fi**. The phone warns once about the self-signed certificate: tap **Advanced → Proceed**
(phones only allow the camera on HTTPS). The link carries a private access key; anyone without
it gets "403". Choose your own key with `AEE_LAN_KEY=MySecret2026`. Plain `./start.sh` turns
phone access off again.

On a phone the dashboard becomes a **video call**: Arjun fills the screen, your camera floats in
the corner, and live captions show what he says.

## Project structure

```
.
├── start.sh / stop.sh            one-command setup, run and stop
├── backend/                      the engine (Python, FastAPI)
│   ├── app/
│   │   ├── api/                  WebSocket session, Realtime key, TTS endpoints
│   │   ├── perception/
│   │   │   ├── vision/           emotion CNN, FACS expression rules, gestures, body language
│   │   │   ├── audio/            voice-tone DSP (prosody)
│   │   │   └── fusion.py         face + voice fusion
│   │   ├── emotion/              Arjun's emotion engine, care and bond
│   │   ├── expression/           expression planner, performances (dance, bow…), TTS
│   │   ├── conversation/         LLM, prompts, speech-to-text, language, check-ins, Realtime
│   │   └── core/                 session loop, protocol, power detection, tracing
│   ├── tests/                    pytest suite
│   └── tools/                    face_eval (accuracy on real faces), trace_replay
├── frontend/                     the dashboard (Next.js, React, TypeScript)
│   ├── src/
│   │   ├── app/                  pages: / (dashboard), /avatar (avatar studio)
│   │   ├── components/           dashboard, 3D avatar
│   │   ├── hooks/                webcam, mic, face/hand/body trackers, engine socket
│   │   └── lib/                  avatar3d (rigs, poses, realism shaders), Realtime call, audio
│   ├── assets/avatars/           Rocketbox avatars converted to GLB, baked AO maps
│   └── scripts/                  model download, LAN HTTPS proxy, avatar converter
└── docs/                         architecture, technology guide, flow diagram, demo video
```

## Development and tests

```bash
cd backend
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest                  # 238 tests: perception, emotions, gestures, voice, conversation
.venv/bin/ruff check app tests
cd ../frontend && npx tsc --noEmit
```

Measurement tools:
- `backend/tools/face_eval/` measures expression accuracy end to end on about 700 labelled
  real photos (AffectNet-HQ), with the app's own CNN setup. Use it before and after any change to the expression code.
- `backend/tools/trace_replay/` replays a recorded session trace (`AEE_TRACE=1`) through the
  current rules, to check a fix against what really happened.

## Accuracy: an honest note

Emotions are messy. On about 700 labelled real faces (`face_eval`, AffectNet-HQ), the full
pipeline picks the right expression about **2 times out of 3**: 63.5% mean across 7 expressions
(happy 91%, surprise 71%, neutral 67%, anger 63%, disgust 55%, sad 53%, fear 45%), and 64.2% on
the 486 photos that were never used for tuning. That is in line with how hard the task is: people
labelling the same photos disagree too, and fear and surprise, or anger and disgust, look alike.

Two lessons shaped it:
- **A CNN reads many relaxed faces as "sad".** So AEE learns each person's resting face, and
  only treats a reading as an emotion when it clearly goes beyond how that face normally rests.
  On its own, the CNN reads only 42% of relaxed faces as neutral; the pipeline reads 67%, so
  Arjun doesn't keep asking "are you okay?" when you are simply relaxed. That trade costs some
  photo accuracy, on purpose.
- **Two models that make different mistakes beat one.** The main CNN is averaged with a second
  EfficientNet-B0 fine-tuned on in-the-wild video (much better on fear). On unseen faces that
  raised accuracy from 61.1% to 64.2% and relaxed faces read as neutral from 59% to 66%, for
  about 17 ms of CPU per face snapshot.

## Privacy

- The camera and microphone stay off until you click.
- Face and hand tracking run on your device. Only numeric features and a small face crop go to
  the engine, which listens on `127.0.0.1` only and rejects other websites.
- Nothing about you is stored. Face crops and audio are analysed in memory and dropped. Only
  Arjun's own mood is saved. **Remember our chats** (off by default) keeps conversation memory
  on your computer, and **Forget** deletes it.
- With an OpenAI key, what you say goes to OpenAI: your voice during a Realtime call or for
  speech-to-text, and the text for replies. Use offline mode or Ollama to keep everything local.

## Troubleshooting

- **"Port … is in use".** Run `./stop.sh`, or choose another port.
- **Camera permission denied.** Allow the camera for `localhost` in the browser's site settings.
- **"engine offline".** The backend isn't running. Run `./start.sh` and check `.run/backend.log`.
- **Slow tracking / "Inference backend: CPU".** The browser can't use the GPU (check
  `chrome://gpu`), or the laptop is on battery saver. It still works, just more slowly.
- **He doesn't answer when I speak.** Without a Realtime call, **Hear my words** must be
  ticked. The badge shows *Listening…* then *Hearing you…* while you talk. `.run/backend.log`
  logs `speech transcribed` (length only) for every sentence.
- **No voice.** Install espeak-ng (`sudo apt install espeak-ng`), or add an OpenAI key. Click
  once on the page, because browsers block sound until you do.

## Credits and licenses

- **3D avatars:** [Microsoft Rocketbox](https://github.com/microsoft/Microsoft-Rocketbox), MIT
  License (see `frontend/assets/avatars/ROCKETBOX-LICENSE.md`). Converted to GLB in this project.
- **Expression CNN:** [HSEmotion](https://github.com/HSE-asavchenko/face-emotion-recognition)
  by Andrey Savchenko, downloaded on first run.
- **Face, hand and pose models:** [MediaPipe](https://ai.google.dev/edge/mediapipe) by Google,
  downloaded on first run.
- **Anime character** (`?avatar=anime`): a CC0 VRoid sample, downloaded on first run.
- **Speech-to-text:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (OpenAI Whisper).
- Built with [Claude Code](https://claude.com/claude-code). Ambient occlusion baked in
  TextureCraft, demo video edited in FilmCraft.

Third-party models and assets keep their own licenses.
