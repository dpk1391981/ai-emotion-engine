# Artificial Emotion Engine (AEE): System Architecture

> A shorter, practical overview of every model, the voice, and where OpenAI is used: [TECHNOLOGY.md](TECHNOLOGY.md).

> **Scope statement.** AEE estimates *observable expressive signals* (a smile, a raised
> brow, a wave, a nod) and reports them with confidence scores. It never claims to know
> what a person actually feels. Every user-facing label is phrased as "appears to be /
> looks", and every estimate carries a confidence value. The AI's own emotions are a
> *simulation* designed to communicate clearly, not a claim of feeling.

---

## 0. Technical summary

### The AI models (deep learning)

| # | Model | Network type | What it does | Runs on | Size | Speed |
|---|---|---|---|---|---|---|
| 1 | MediaPipe **Face Landmarker** (BlazeFace detector, Face Mesh, blendshape head) | **CNNs** (detector and landmark regressor) + a small MLP | Finds the face: 478 3-D points, 52 facial-muscle movements, head pose | Browser GPU (WebGL) | 3.8 MB | ~25 ms per frame, ~26 fps on the dev laptop |
| 2 | **EmotionNet**: HSEmotion EfficientNet-B0 (`enet_b0_8_va_mtl`) | **CNN** (EfficientNet-B0, trained on AffectNet, ~400k real faces) | 8 facial expressions plus valence and arousal, from an upright 224×224 face snapshot | Engine CPU (ONNX Runtime) | 16 MB | ~10 ms per face, 10 per second |
| 3 | MediaPipe **Gesture Recognizer** (palm detector, hand landmarks, gesture classifier) | **CNNs** + MLP | 21 points per hand and the hand sign (open palm, thumbs up, peace…) | Browser GPU | 8.4 MB | 24 per second |
| 3b | MediaPipe **Pose Landmarker** (lite) | **CNNs** (BlazePose detector + landmark network) | 33 body points with visibility: shoulders, elbows, wrists, head, hips | Browser GPU | 5.8 MB | 12 per second |
| 4 | **Whisper base.en** (faster-whisper / CTranslate2, int8) | Transformer encoder–decoder (convolutional audio front-end) | Speech to text | Engine CPU | ~145 MB | ~0.6 s per 5 s of speech |
| 5 | **Language model**: OpenAI `gpt-4.1-mini`, or Ollama `llama3.2`, or offline rules | Transformer LLM | Replies, plus a meaning appraisal of the user's words | OpenAI cloud / local Ollama / none | – / ~2 GB / – | First sentence in ~0.5–1 s |

**Body language** (`backend/app/perception/vision/body.py`) reads the 33 pose points relative to
your shoulder width and your own usual posture: hands up, clapping, shrugging, arms crossed, hands
on face or head, hand on chin, slumping, leaning in or back. Each one moves the AI's feelings and
gets a body answer (celebrate, clap, shrug, hand on heart, thinking pose…). The avatar also
mirrors your lean.

**3D avatar** (`frontend/src/components/avatar/HumanAvatar3D.tsx`, rigs in
`frontend/src/lib/avatar3d/rigs.ts`): a realistic man, Microsoft Rocketbox *Male_Adult_08* (MIT),
converted to `frontend/assets/avatars/aee-man.glb`. He has an 81-bone skeleton with fingers, the 52
ARKit face shapes and 15 visemes, rendered with physically based materials, filmic tone mapping
and a studio environment light. Each frame the engine's face parameters become ARKit shapes:
smile with cheek raise, frown, brows, eye widening and squint, blink and gaze. The voice audio
becomes visemes. Actions blend over a living rest pose (breathing, sway, talking hand gestures).
By default he looks fully human (`frontend/src/lib/avatar3d/humanLook.ts`): added teeth (an
upper row on the head, a lower row that follows the jaw and visemes) in a dark mouth cavity,
smoothed hair edges, and a shirt recoloured in the shader (`?shirt=`). `?look=robot`
(`android.ts`) makes him an android with a human face: a ceramic and graphite body whose seams glow
in the AI's emotion colour. A normalizing rig converts the pose library (`poses.ts`, written for a T-pose) to his skeleton.
The camera frames him like a video call and widens for big gestures. `/avatar` is a studio
page to try every gesture. Other characters: `?avatar=anime` (CC0 VRoid character, three-vrm),
`?avatar=2d` (the 2D face, also used if WebGL is unavailable).

Not deep learning, on purpose (explainable, instant): the FACS expression rules, voice-tone DSP
(YIN pitch, FFT brightness, noise floor, voice activity), face+voice fusion (noisy-OR), the
emotion engine (appraisal and dynamics), turn-taking, and the espeak-ng voice (formant synthesis).

### Face emotion pipeline (the main focus)

```
camera 30 fps ─► Face Landmarker CNNs (browser GPU) ─► 478 points · 52 movements · head pose
   │                                                  │
   │ ~6/s: rotate upright by the eye corners,         │ FACS rules: Action-Unit scores for the
   │ crop with margin ─► 224×224 JPEG ─► engine       │ 8 expressions, on a per-person baseline
   ▼                                                  ▼
EmotionNet CNN (EfficientNet-B0, 10 ms) ─► 8 probabilities + valence/arousal
   ─► excess over YOUR neutral face (after "Calibrate neutral face")
   ─► fusion: 65 % CNN + 35 % FACS, with the CNN weighted down on a poor view
   ─► smoothing (70 ms) ─► dominant expression with hysteresis (150 ms hold)
   ─► confidence = signal quality × stability ─► + voice tone ─► emotion engine ─► avatar
```

The 8 displays are happy, laughing (happy with an open mouth), surprised, sad, angry, fearful,
disgusted and contempt, plus neutral.

**Accuracy, honestly.** The model's authors report about 62% on AffectNet's 8 classes. Those are
in-the-wild photos, where human annotators often disagree. Clear expressions are recognised far
more reliably. Fusion with the FACS rules, per-person calibration, quality weighting and
temporal smoothing make it steadier on a live webcam. It still estimates *displayed*
expressions, never true feelings.

**Measured end to end (Nov 2026).** 209 real AffectNet-HQ faces (7 classes × 30) were run
through the app's own pipeline: MediaPipe in a browser (blendshapes + the worker's face crop),
then the engine's rules, CNN and fusion. Correct label rate per class:

| | happy (smile/laugh) | surprise | sad | anger | disgust | fear | neutral¹ | mean |
|---|---|---|---|---|---|---|---|---|
| FACS rules alone | 93 % | 53 % | 17 % | 27 % | 3 % | 3 % | 47 % | 35 % |
| CNN + rules (before the fixes) | 97 % | 63 % | 63 % | 37 % | 37 % | 38 % | 50 % | 55 % |
| CNN + rules (now) | 100 % | 77 % | 70 % | 47 % | 67 % | 41 % | 67 % | 67 % |

¹ each photo is a different person, so the per-person resting face is replaced by an average;
on a live webcam the baseline is learned from *your* face.

What the measurements changed:

- **One CNN, not two.** A second model (EfficientNet-B2) had been blended in at 55 %. Its logits
  are on a much smaller scale, so its probabilities were nearly flat: happiness on smiling
  faces fell from 0.79 to 0.53 and many soft smiles were missed. It is now optional
  (`AEE_FACE_CNN_SECOND_MODEL`), temperature-calibrated (T = 0.4) and weighted 0.3; it adds
  about 1 % accuracy for 3× the CPU time, so it is off by default.
- **Laughing.** MediaPipe's `jawOpen` stays low (0.0–0.25) even in a big open-mouthed laugh;
  the opening shows as `mouthLowerDown`. The laugh rule (AU6 + AU12 + AU25 + AU26) now uses both:
  8 of 30 happy faces read as laughing instead of 2. A smile while *talking* (the mic hears
  words, not laughter) counts as smiling. An open mouth looks alike to the rules when someone
  laughs, cries, snarls or gasps, so a confident non-happy CNN reading vetoes a rules-only laugh.
- **Resting face.** The baseline learned whenever a value dipped below it. During a smile the
  eyes narrow and brows dip, so after every smile the relaxed face read as "surprised" for about
  a minute. It now learns only while the face is calm (after a 4 s warm-up). Lip parting is
  capped low like smiles (lips are closed at rest).
- **Frowning.** On real angry faces MediaPipe's `browDown` barely moves (median 0.00), but it
  varies a lot between relaxed faces, and people lower their brows to concentrate or while
  talking: in a live call the rules read "frowning" 57 % of the time. The brow weight went from
  1.7 to 0.8 and a frown now needs the CNN's support (rule floor 0.4): false "frowning" 21 → 9,
  relaxed faces read as neutral 50 % → 67 % (anger 57 % → 47 %). While the mic hears ordinary
  speech, frown, surprise, fear, disgust, contempt and sadness need clearer evidence.
- **The AI's answer.** Below-threshold negative readings (a resting face often reads a little
  sad until it is learned) no longer change his face or feelings, and when you smile his
  concern fades in ~1.5 s instead of 7–8 s, with his brows relaxing at once (a smile under
  worried brows reads as pained).
- **Sadness on a face that looks a little sad at rest.** One user's relaxed face read 0.30–0.45
  "sad" to the CNN and their sad face 0.6–0.78: subtracting the resting level left too little.
  A display now counts by the larger of the plain rise and the rise in *odds* over the learned
  resting reading (×8 odds = full strength), and sadness is smoothed over 0.35 s (it comes on
  slowly; resting flickers don't). On that user's two sessions: clear sad moments caught 85 % →
  89 % of the time (worst moment 63 % → 76 %) with no more false "sad"; on the 209 real faces
  the mean rose 66.8 % → 69.3 % (sad 67 → 70 %, anger 47 → 53 %, fear 38 → 45 %).
- **Resting-face learning can't deadlock.** Learning is gated on movement rules below 0.3, not
  on the fused label; until a face is learned, a CNN-only negative reading counts half (a
  relaxed face once read "sad" for the first 20 s of a call).
- **Quality.** Head-pose limits were widened (pitch 22–42°, yaw 25–50°): a laptop camera sits
  above the screen and people tip their head back to laugh.
- **CNN freshness.** On a busy laptop the face lane runs at 5–8 fps; readings up to 0.3 s old
  now keep full weight (fading by 0.8 s) instead of fading after 0.12 s.

Live timeline check (6 fps, readings 0.1–0.3 s old): neutral → smile (shown after 167 ms) →
neutral → laugh → neutral → sad → neutral, each read correctly, with no "surprised" afterwards.

**Diagnostic trace.** `AEE_TRACE=1 ./start.sh` writes, per session, about 5 records a second to
`.run/traces/` (JSON lines): key blendshapes, baseline, rule scores, CNN probabilities with age
and weight, fused scores, label, and the AI face it caused. Numbers only, never images, audio
or words; off unless asked for.

### What the camera picks up besides the expression

| Signal | How | Shown as |
|---|---|---|
| Blinks | both lids closed 30–600 ms, relative to the resting lid | counted, flash; the avatar loosely blinks along |
| Eyebrows | raise above the resting height; quick up-down = eyebrow flash | "Eyebrows raised", "Eyebrow flash!" |
| Eye movement | head angle + eye-in-head angle (eyeLook*, ~30°) against the learned "looking at Arjun" direction | look_away (1.5 s), look_down (2.5 s), eye_contact (back after ≥ 2 s) |
| Head | nod / shake (zig-zag on pitch / yaw) | "Nodding (yes)", "Shaking head (no)" |
| Hands | wave, handshake (a hand pushed toward the camera and held), namaste, signs | timeline + "What Arjun notices" |

The call view's **What Arjun notices** card (under your camera tile; tap the tile on a phone)
lights up each one live. Eye movement and gestures also reach the voice model as plain words
("looked away (thinking, or distracted?)").

### Technology stack

| Layer | Technology |
|---|---|
| Browser app | Next.js 16, React 19, TypeScript; Web Workers; WebGL/WASM (MediaPipe Tasks); Web Audio (AudioWorklet, AnalyserNode); OffscreenCanvas; SVG avatar animated at 60 fps |
| Engine | Python 3.10, FastAPI, asyncio, Uvicorn, Pydantic; ONNX Runtime (CNN); CTranslate2 (Whisper); NumPy; Pillow; httpx |
| Link | WebSocket: JSON messages plus binary frames (face snapshots, utterance audio); HTTP for voice clips |
| Voice out | OpenAI gpt-4o-mini-tts (natural male voice, speaking style per sentence: gentle / cheerful / warm / curious / calm), espeak-ng as offline fallback; lip shapes from the audio spectrum |
| Storage | Local JSON files: the AI's mood, and conversation memory only with consent |
| Run | `./start.sh` / `./stop.sh` install, download models, build and run everything |

---

## 1. High-level architecture

```
┌──────────────────────────── Browser (Next.js / React) ─────────────────────────────┐
│                                                                                     │
│  Webcam ─┬─► Worker A: MediaPipe FaceLandmarker (GPU) ─► One Euro filters ──┐       │
│          │   478 landmarks · 52 blendshapes · head pose          30 Hz     │       │
│          └─► Worker B: MediaPipe GestureRecognizer (GPU) ─► palm/size/sign ┤       │
│              21 landmarks × 2 hands · canned gestures          15 Hz      │ compact │
│  Mic ─► AudioWorklet ─► Worker C: pitch (YIN), loudness, rhythm  10 Hz   ┤ numbers │
│                                                                           │ only    │
│  Dashboard ◄─ ai.state (30 Hz) / ai.action / timeline ◄──┐                ▼         │
│  · camera + landmark & hand overlay                      │         WebSocket client │
│  · your expression + confidence, body language           │                │         │
│  · android avatar (SVG, 60 fps springs) + voice + lips   │                │         │
└──────────────────────────────────────────────────────────┼────────────────┼─────────┘
                                                           │   ws://127.0.0.1:8000
┌──────────────────────────── Backend (Python / FastAPI, asyncio) ──────────┼─────────┐
│  Gateway: origin check · size limit · token bucket · single-writer queue  ▼         │
│                                                                                     │
│  PERCEPTION   quality ─► expression (personal baseline, hysteresis)                 │
│               head gestures (nod / shake) · hand gestures (wave, 👍, ✌, 🤟)          │
│               voice tone vs. your normal voice (calm, raised, soft, laughing)       │
│               face + voice fusion (raised voice + frown = upset; + smile = happy)   │
│                     │ ExpressionEstimate, GestureEvent                              │
│                     ▼                                                               │
│  EMOTION      EmotionStateEngine: 7 emotions, appraisal, inertia, mood, persistence │
│                     │ AIState, PlannedAction                                        │
│                     ▼                                                               │
│  EXPRESSION   planner: emotion face + fast reflex layer ─► FaceParams              │
│               body-language actions (wave, nod, tilt, thumbs up) + words to say     │
│               voice: espeak-ng ─► cached WAV clips ─► /api/tts/{id}.wav             │
│                                                                                     │
│  CONVERSATION check-ins: asks "What happened?" etc. when it notices something       │
│               your words: utterance audio (consent) ─► local Whisper ─► turn manager│
│               ─► instant lexicon appraisal ─► emotion engine                        │
│               ─► language model (OpenAI / Ollama / offline), streamed:              │
│                  line 1 meaning appraisal ─► emotion engine (bounded, it decides)   │
│                  sentences ─► espeak-ng clips ─► avatar (lips follow the audio)     │
│                                                                                     │
│  CONVERSATION (Phase 5)  STT ─► LLM provider ─► TTS, all fed by the AI state        │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### Key decision: vision runs in the browser

Raw video never leaves the page. Two Web Workers run MediaPipe on the GPU, and only small
numeric packets (about 1.5 KB) go to the backend. Compared with streaming frames to a Python
OpenCV process, this has lower latency (no JPEG round trip), better privacy and far less bandwidth.
The backend's layers only see typed feature messages, so a server-side vision provider can
be added later without touching reasoning or expression.

### Layering rule

Dependencies point one way: **perception ← emotion ← expression**. A downstream layer may
import upstream *data types*. An upstream layer never imports a downstream one. The session
orchestrator (`core/session.py`) is the only place the layers are wired together.

---

## 2. Modules

### Frontend (`frontend/src/`)

| Module | Responsibility |
|---|---|
| `lib/perception/visionLane.ts` | Base class for a vision lane: dedicated worker, `requestVideoFrameCallback` loop, one frame in flight (drop rather than queue), optional rate cap, watchdog |
| `lib/perception/vision.worker.ts` | Runs one MediaPipe task (face or gesture) on GPU, falling back to CPU; transferable results |
| `lib/perception/faceTracker.ts` | Face lane: One Euro filtering of landmarks, blendshapes and head pose |
| `lib/perception/handTracker.ts` | Hand lane (15 Hz): palm centre, palm size, canned gesture |
| `lib/perception/oneEuro.ts` | Adaptive low-pass filter: no jitter at rest, little lag in motion |
| `lib/ws/client.ts` | WebSocket client: reconnect with backoff, ping/RTT, lossy sends under backpressure |
| `lib/audio/micTracker.ts`, `voiceAnalysis.worker.ts` | Mic (echo cancellation on, AGC and noise suppression off): AudioWorklet tap, worker computes YIN pitch, loudness, minimum-statistics noise floor, VAD, FFT brightness, 3-8 Hz rhythm |
| `lib/expression/voice.ts` | Speech for short phrases (local voices preferred) and a lip-sync envelope |
| `components/avatar/AndroidAvatar.tsx` | Human-like android: eyes, lids, brows, lips, teeth, ears, arm and hand; springs, blinking, saccades, actions |
| `components/dashboard/*` | Camera, companion, expression, body language, timeline, pipeline panels |

### Backend (`backend/app/`)

| Package | Responsibility |
|---|---|
| `api/ws.py` | Gateway with three tasks per connection (receiver, 30 Hz ticker, single writer) |
| `core/protocol.py` | Pydantic schemas for every message (discriminated unions); mirrored in `frontend/src/lib/protocol.ts` |
| `core/session.py` | Per-session orchestration of all layers |
| `perception/vision/features.py` | Signal quality: head angle, face size, framing, tracking stability |
| `perception/vision/expression.py` | Adaptive per-person baseline, then the rule model (FACS-inspired, replaceable), smoothing and hysteresis |
| `perception/vision/gestures.py` | Zig-zag oscillation detection (nod, shake, wave) and held static signs |
| `emotion/engine.py` | Simulated emotions: appraisal, rise/fall dynamics, mood, dominant-emotion hysteresis, gesture responses |
| `emotion/store.py` | Saves the AI's own state between sessions (atomic JSON write; no user data) |
| `expression/planner.py` | Emotion to face parameters, plus the fast reflex layer |
| `perception/audio/prosody.py` | Tone of voice from prosody features, relative to a learned speaker baseline, with hysteresis |
| `perception/fusion.py` | Face + voice fusion (noisy-OR): disambiguates raised voice (upset vs excited), reinforces sad/laughing |
| `expression/tts.py` | Engine voice: natural OpenAI voice with emotional style and a disk cache for known phrases (paid once), falling back to espeak-ng via stdin, WAV header repair, silence trim, normalisation, cache, pre-warm |
| `conversation/manager.py` | Turns (end after 0.9 s of silence), barge-in (stop when the user talks), streaming sentences to speech, fallback to offline replies, consent-gated memory |
| `conversation/stt.py` | Speech-to-text providers: local faster-whisper (base.en, int8, ~0.6 s per 5 s of speech), OpenAI, none |
| `conversation/llm.py` | Language-model providers: any OpenAI-compatible API (OpenAI, Ollama, LM Studio) with streaming, and the offline companion |
| `conversation/prompt.py` | System prompt and per-turn context: face/voice estimates with confidence and signal quality, plus a read-only view of the AI's emotions |
| `conversation/appraisal.py` | Meaning appraisal: robust parser for the model's JSON line and the offline lexicon |
| `conversation/memory.py` | Memory with consent: recent turns and a short summary in one local JSON file; forget deletes it |
| `perception/semantics.py` | The semantic appraisal type (meaning of words as evidence for the engine) |
| `conversation/checkins.py` | Proactive questions from held expressions, looking away and long quiet, with anti-nagging rules |

---

## 3. Libraries and models

| Area | Choice | Notes |
|---|---|---|
| Face | MediaPipe `FaceLandmarker` (float16) | 478 landmarks, 52 ARKit-style blendshapes, transform matrix |
| Hands | MediaPipe `GestureRecognizer` (float16) | 21 landmarks per hand, plus Open_Palm, Thumb_Up/Down, Victory, ILoveYou, … |
| Expression | Rule model over baseline-corrected blendshapes | Swap in an ONNX FER model via the `ExpressionModel` protocol |
| Voice out | espeak-ng in the engine (local, about 1 MB) | Clips are pre-generated at startup, played with Web Audio, and the lips follow the loudness. Browser speech is the fallback. Piper/Kokoro can replace it for a more natural voice |
| Next | Silero VAD, faster-whisper, prosody (librosa), LLM provider abstraction, Piper TTS | Phases 2b and 5 |

---

## 4. Real-time behaviour

### Two-speed response: reflex plus emotion

People mirror a smile within about 300 ms, while their mood changes more slowly. AEE does both:

1. **Reflex layer** (`planner.REFLEX`). The face echoes your expression right away, scaled
   by signal quality. It follows the same policy as the emotions: a frown is answered with
   concern, never mirrored back as anger.
2. **Emotional state** (`engine.py`). Emotions rise fast (τ = 0.12–1.0 s) and fall slowly
   (τ = 1.2–8 s). The displayed label changes only with a clear margin held for 0.35 s.

Measured backend reaction against the running server, with frames at 30 Hz:

| Input | Face starts reacting | Emotion label switches |
|---|---|---|
| Smile | 26 ms | 393 ms (Happy) |
| Frown | 51 ms | 751 ms (Caring) |

End to end, add the camera and inference time (about 25–40 ms on a laptop GPU) and the
avatar's spring (τ = 90 ms).

### Stability (no random switching)

- One Euro filtering on every signal.
- A per-person adaptive baseline. Brows, lid squint and lip press may be absorbed (some faces rest
  low-browed); smiles, jaw opening and wide eyes are capped low (nobody rests smiling).
- Minimum-duration and margin gates for expression labels, emotion labels and gestures.
- Presence debounce: a tracking dropout under 1.5 s is not treated as "you left".

### Emotional behaviour policy

| User signal | AI response |
|---|---|
| Smile | Smiles back (reflex), becomes happy |
| Laugh | Laughs along: open mouth, bounce, excitement |
| Surprise | Raises brows and widens eyes; curious |
| Frown or angry look (being scolded) | Does **not** retaliate. Concerned brows, softer face, a little hurt, calm and caring: *"Staying calm and gentle."* |
| Sad look | Empathy: *"I'm here with you."* A tear appears only when its own sadness runs high |
| Wave | Waves back and says hi |
| Nod | Nods along |
| Head shake / thumbs down | Tilts its head with understanding |
| Thumbs up, peace sign, "I love you" sign | Happy reply, gesture, short phrase |
| Face appears after an absence | Greets with a wave: *"Oh, hello!"* |
| Surprise held for 0.5 s | Asks *"Whoa! What happened?"* |
| Sad or upset look held for 2.5 s | Checks in gently: *"Do you want to talk about it?"* |
| Looking away for 2 s / quiet for 45 s | *"What are you looking at?"* / *"I'm here if you want to talk."* |

| You talk (mic on) | Small listening nods every 3-5 s |
| Raised voice, then a pause | *"You sound upset. I'm listening."*, never while you're still talking |
| Soft, slow voice, then a pause | *"You sound tired. I'm here with you."* |

| You reach a hand toward the camera and hold it | Reaches out for a handshake: *"Nice to meet you!"* |
| You laugh | Laughs along at once (head back, shoulders shaking), then asks *"What's so funny?"* |

Check-ins ask once per episode, each kind has a cooldown, and nothing is asked within 10 s
of other speech, so the AI never nags. An expression builds up evidence while it shows and
loses it slowly when it doesn't, so a sad face that flickers to "neutral" for a moment still
gets asked about (after about 2 s). Sad and worried faces have lower thresholds than other
expressions (they are subtle displays), and a CNN reading of "neutral" can never erase clear
muscle movement: the fused score keeps at least 75 % of the FACS rule score.

### Conversation and the emotion engine

The emotion engine stays the **only authority** over the AI's simulated emotions. The
language model gets a read-only view of them and must not claim different feelings. For each
user message it returns a classification of meaning (valence, arousal, intent, intensity).
The engine maps that through its own table (`MEANING_APPRAISAL`) and caps every step at 0.35,
so a model can never set emotions directly. Tests enforce this, including a hostile model
output that tries to inject emotions. An instant local appraisal makes the face react before
the model has answered. Insults are met with a little hurt plus calm and kindness, never anger.

### Expressions while talking

Lip shapes come from the sound being played. Loudness opens the jaw, and the balance of low,
middle and high frequencies tells round ("oo"), spread ("ee") and teeth ("s") apart. The
shapes are delayed by the audio output latency so they match what is heard. Speech beats add
an eyebrow flash and a slight nod at each sentence start, a glance away and back, and raised
brows at the end of questions. Conversation modes add listening (attentive tilt), thinking
(gaze up and away, one brow raised, lips pressed, more blinking) and speaking. Turn-taking: a turn ends after 1.2 s of silence, and
shorter pauses (breaths, slow sad speech) belong to the same turn.

---

## 5. Folder structure

```
aiemtion/
├── start.sh / stop.sh            # one-command run and stop
├── README.md
├── docs/ARCHITECTURE.md
├── backend/
│   ├── requirements*.txt, pyproject.toml, .env.example
│   ├── app/
│   │   ├── main.py, config.py, logging_config.py
│   │   ├── api/        health.py, ws.py
│   │   ├── core/       protocol.py, session.py, rate_limit.py
│   │   ├── perception/vision/  features.py, expression.py, gestures.py
│   │   ├── perception/audio/   prosody.py      perception/fusion.py
│   │   ├── emotion/    engine.py, store.py
│   │   ├── expression/ planner.py, tts.py
│   │   └── conversation/ manager.py, stt.py, llm.py, prompt.py, appraisal.py,
│   │                     memory.py, checkins.py, phrases.py
│   ├── data/           # AI's saved emotional state (generated)
│   └── tests/          # 110 tests: protocol, quality, expressions, emotions, gestures,
│                       #   voice tone, fusion, turn-taking, check-ins, voice, conversation
└── frontend/
    ├── scripts/setup-mediapipe.mjs   # copies WASM, downloads both models (local serving)
    ├── public/mediapipe/             # generated
    └── src/
        ├── app/                      # layout, page, styles
        ├── components/avatar/        # AndroidAvatar
        ├── components/dashboard/     # panels
        ├── hooks/                    # webcam, face/hand trackers, engine socket, tick
        └── lib/                      # perception/, expression/, ws/, protocol.ts
```

---

## 6. Running

```bash
./start.sh     # first run installs everything (Python venv, npm, models) and builds
./stop.sh
```

See the README for options and troubleshooting.

---

## 7. Privacy

- The camera is off until you click **Start camera**. A visible badge shows while it's on, and stopping releases the device.
- Video and sound stay on this computer. The browser computes numeric features, and ~6 times a second
  sends a small upright face snapshot (224×224) to the local engine (`127.0.0.1`) for the emotion CNN.
  Snapshots are analysed in memory and never stored.
- With the OpenAI option, the *text* of your words and the numeric estimates go to OpenAI for the reply.
  With the local or offline option, nothing leaves the computer.
- The microphone is off until **Start mic** is clicked. Echo cancellation stays on, and packets sent while the
  avatar is talking are flagged, so the AI never analyses its own voice.
- The WebSocket rejects foreign origins, so other websites cannot connect to the local engine.
- Models and WASM are served by the app itself. There are no third-party calls at runtime. The voice is
  generated locally by espeak-ng.
- The only thing written to disk is the AI's own emotional state.

---

## 8. Phase status

| Phase | Status |
|---|---|
| 1. Webcam and landmarks | Done |
| 2a. Facial expression estimates | Done |
| 3. AI emotional state | Done |
| 4. Animated android face, voice, lip sync | Done |
| 4b. Body language in and out | Done |
| 2b. Voice tone (mic: raised, soft, laughing) and face+voice fusion | Done |
| 5a. Voice out and proactive check-ins | Done |
| 5b. Conversation: speech-to-text, emotion-aware LLM, turn-taking, memory with consent, visemes | Done (offline mode until an API key is added) |
| 6. End-to-end testing and optimisation | Ongoing (E2E harness and latency measurements exist) |


## Look and feel (2026-11)

- **The AI human** is an Indian man (Rocketbox Male_Adult_04) by default; `?man=classic` for
  the first model. His persona in conversation is "Arjun": warm Indian English, an occasional
  common Hindi word, Hindi/Hinglish when the user uses it. He greets with a **namaste** (palms
  together, small bow) and answers a user's namaste (palms together at the chest, seen by the
  pose tracker) the same way. He also laughs along, offers a handshake, and comforts.
- **The stage** (dashboard hero and studio): an EffectCraft studio loop behind him, a glow in
  his current emotion colour, a quiet SoundCraft ambience that ducks while he speaks, and a
  light room reverb on his voice. Ambient occlusion baked in TextureCraft gives his face depth.
- **Update:** the default is now a young Indian gentleman in a maroon kurta with gold trim
  (Rocketbox Male_Adult_15, beard lightened, fairer skin, cap hidden); `?man=casual` and
  `?man=classic` select the other two. Smiles raise the cheeks and show the upper teeth; a
  laugh opens the jaw in "ha-ha" bursts with both rows of teeth, crinkled eyes and nose.
- **Hand gestures (2026-11-27)** are placed by goals, not guessed joint angles (`poses.ts`
  `HandGoal`, solved in `rigs.ts` with two-bone IK in the body's own frame, so they bow and turn
  with him). A goal gives the wrist position from the shoulder, which way the elbow points, and
  which way the fingers and the palm face. While a gesture fades in or out the wrist travels in
  an arc from where the hand hung, so hands are *raised* with the elbow bending, never swung
  out on a straight arm.
  - **"Hi" wave:** the hand comes up beside the head, elbow below the shoulder, palm to you,
    and rocks side to side about three times.
  - **Handshake offer:** the whole arm reaches toward the viewer at lower-chest height, hand
    open and upright (thumb up), a slight lean in, a gentle pump.
  - **Namaste:** the hands rise upright and apart, fold together at the heart (the gap closes),
    a slow bow, then unfold before lowering; the hands turn upright ahead of the arms, so they
    never pass through a twisted "V".
  - Checked from the front and the side in the avatar studio: `window.aeeHold("wave", 0.5)`
    freezes a gesture, `window.__aee3d.orbit = -1.2` looks from his right.

## Personal face profile ("Teach Arjun my face")

A general CNN is trained on other people; one person's resting face may look angry or sad
to it. Three layers fix this, from automatic to guided:

1. **Automatic resting face:** while the FACS rules see no movement against the person's own
   baseline, the CNN's reading is learned (fast for the first 6 calm seconds, then with a
   120 s time constant) and subtracted. Stops "angry 60 %" on a relaxed face.
2. **Flip test-time augmentation:** each snapshot and its mirror image are classified together
   and averaged (~25 ms instead of ~11 ms on the CPU).
3. **Guided session (~45 s):** neutral, smile, laugh, sad, surprised, annoyed, nod, shake on
   cue. `profile.py` fits the resting CNN reading and blendshapes, a gain per expression
   (capped so the neutral face and other expressions don't trigger it), and personal nod and
   shake thresholds, and reports recognition before/after on the session itself. The profile
   is stored only in the browser (localStorage) and re-sent on connect; "Forget my face
   profile" deletes it. Check-ins are muted during the session (the expressions are acted).

## Realtime voice (speech-to-speech)

`POST /api/realtime/session` mints an OpenAI Realtime client secret (2-minute TTL, cost guard
per hour) with the session settings: model, voice, persona instructions, input transcription,
and semantic VAD (low eagerness, `create_response: false`). The browser (`realtimeCall.ts`)
opens WebRTC to `https://api.openai.com/v1/realtime/calls` with that key; the `oai-events`
data channel carries the events. At each committed user turn the browser adds a "Live
context" block (visible expression, tone of voice, recent gestures, the AI's simulated emotion)
to the instructions and sends `response.create`. Transcripts go back to the engine as
`realtime.turn` (chat, history, emotion appraisal) and the call state as `realtime.state`
(face mode, a nod the moment you stop, turn-taking). Check-ins and greetings are sent to the
browser as `realtime.say` and spoken in the call's voice. The voice plays through an <audio>
element (so echo cancellation knows it) and is tapped by Web Audio for lip sync. While a call
is live the engine ignores the classic speech-to-text path.
