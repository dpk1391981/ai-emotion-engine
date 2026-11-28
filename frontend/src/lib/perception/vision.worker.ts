/// <reference lib="webworker" />
/**
 * Runs one MediaPipe vision task off the main thread: face landmarks, or hand gestures.
 *
 * - Prefers the GPU (WebGL on an OffscreenCanvas) and falls back to CPU (WASM SIMD).
 * - Handles one frame at a time. The main thread sends a new frame only after a result
 *   comes back, so frames are dropped instead of queued and latency never builds up.
 * - Results go back as transferable typed arrays, so nothing is copied.
 */
import { FaceLandmarker, FilesetResolver, GestureRecognizer, PoseLandmarker } from "@mediapipe/tasks-vision";
import type { Delegate, FromWorker, ToWorker, VisionTask, WorkerHand } from "./workerProtocol";

const ctx = self as unknown as DedicatedWorkerGlobalScope;

// Bundlers emit this worker as either a classic or a module worker (Turbopack picks classic).
// MediaPipe ships one WASM loader for each, so pick the one that matches at runtime.
// `importScripts()` with no arguments is a no-op in classic workers and throws in module workers.
const IS_MODULE_WORKER = (() => {
  try {
    importScripts();
    return false;
  } catch {
    return true;
  }
})();

// In module workers MediaPipe loads its glue with `import(url)`. Bundlers replace that
// runtime-computed import with a stub that throws ("expression is too dynamic"). MediaPipe
// tries `self.import` first, so we supply a native dynamic import the bundler ignores.
(self as unknown as { import: (url: string) => Promise<unknown> }).import = (url: string) =>
  import(/* webpackIgnore: true */ /* turbopackIgnore: true */ url);

type Runner =
  | { kind: "face"; task: FaceLandmarker }
  | { kind: "gesture"; task: GestureRecognizer }
  | { kind: "pose"; task: PoseLandmarker };

let runner: Runner | null = null;
let lastTs = -1;
let namesSent = false;
let cropHz = 0;
let lastCropAt = 0;
let cropCanvas: OffscreenCanvas | null = null;

/**
 * An upright 224x224 snapshot of the face for the emotion CNN: rotated so the eyes are
 * level, centred on the face with a margin. Drawn now (before the frame is released),
 * encoded to JPEG asynchronously.
 */
function snapshotFace(bitmap: ImageBitmap, face: { x: number; y: number }[], ts: number) {
  const W = bitmap.width;
  const H = bitmap.height;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const p of face) {
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }
  const cx = ((minX + maxX) / 2) * W;
  const cy = ((minY + maxY) / 2) * H;
  const size = Math.max((maxX - minX) * W, (maxY - minY) * H) * 1.25;
  if (size < 40) return; // too small to read an expression
  const r = face[33]!; // eye corners: right (image left) and left
  const l = face[263]!;
  const roll = Math.atan2((l.y - r.y) * H, (l.x - r.x) * W);
  cropCanvas ??= new OffscreenCanvas(224, 224);
  const ctx = cropCanvas.getContext("2d");
  if (!ctx) return;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, 224, 224);
  ctx.translate(112, 112);
  ctx.rotate(-roll);
  ctx.scale(224 / size, 224 / size);
  ctx.translate(-cx, -cy);
  ctx.drawImage(bitmap, 0, 0);
  void cropCanvas
    .convertToBlob({ type: "image/jpeg", quality: 0.88 })
    .then((b) => b.arrayBuffer())
    .then((jpeg) => post({ type: "crop", ts, jpeg }, [jpeg]))
    .catch(() => {});
}

const post = (msg: FromWorker, transfer: Transferable[] = []) => ctx.postMessage(msg, transfer);

async function create(task: VisionTask, wasmPath: string, modelPath: string, delegate: Delegate): Promise<Runner> {
  const fileset = await FilesetResolver.forVisionTasks(wasmPath, IS_MODULE_WORKER);
  const baseOptions = { modelAssetPath: modelPath, delegate };
  const canvas = delegate === "GPU" ? new OffscreenCanvas(1, 1) : undefined;
  if (task === "face") {
    const t = await FaceLandmarker.createFromOptions(fileset, {
      baseOptions,
      canvas,
      runningMode: "VIDEO",
      numFaces: 1,
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.5,
      minFacePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    return { kind: "face", task: t };
  }
  if (task === "pose") {
    const t = await PoseLandmarker.createFromOptions(fileset, {
      baseOptions,
      canvas,
      runningMode: "VIDEO",
      numPoses: 1,
      minPoseDetectionConfidence: 0.5,
      minPosePresenceConfidence: 0.5,
      minTrackingConfidence: 0.5,
    });
    return { kind: "pose", task: t };
  }
  const t = await GestureRecognizer.createFromOptions(fileset, {
    baseOptions,
    canvas,
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  return { kind: "gesture", task: t };
}

async function init(msg: Extract<ToWorker, { type: "init" }>) {
  const t0 = performance.now();
  const order: Delegate[] = msg.preferGpu ? ["GPU", "CPU"] : ["CPU"];
  let lastErr: unknown;
  for (const delegate of order) {
    try {
      runner = await create(msg.task, msg.wasmPath, msg.modelPath, delegate);
      post({ type: "ready", delegate, loadMs: Math.round(performance.now() - t0) });
      return;
    } catch (err) {
      lastErr = err;
      console.warn(`[vision.worker:${msg.task}] ${delegate} delegate failed`, err);
    }
  }
  post({ type: "error", message: `The ${msg.task} model failed to load: ${String(lastErr)}`, fatal: true });
}

function detectFace(task: FaceLandmarker, bitmap: ImageBitmap, ts: number, t: number) {
  const t0 = performance.now();
  const res = task.detectForVideo(bitmap, t);
  const inferenceMs = performance.now() - t0;
  const face = res.faceLandmarks[0];

  if (!face) {
    post({ type: "result", ts, inferenceMs, landmarks: null, blendshapeNames: null, blendshapeScores: null, matrix: null });
    return;
  }

  const landmarks = new Float32Array(face.length * 3);
  for (let i = 0; i < face.length; i++) {
    const p = face[i]!;
    landmarks[i * 3] = p.x;
    landmarks[i * 3 + 1] = p.y;
    landmarks[i * 3 + 2] = p.z;
  }

  const cats = res.faceBlendshapes[0]?.categories ?? [];
  const scores = new Float32Array(cats.length);
  for (let i = 0; i < cats.length; i++) scores[i] = cats[i]!.score;
  let names: string[] | null = null;
  if (!namesSent && cats.length) {
    names = cats.map((c) => c.categoryName);
    namesSent = true;
  }

  const m = res.facialTransformationMatrixes[0];
  const matrix = m ? Float32Array.from(m.data) : null;

  if (cropHz > 0 && ts - lastCropAt >= 1000 / cropHz) {
    lastCropAt = ts;
    snapshotFace(bitmap, face, ts);
  }

  const transfer: Transferable[] = [landmarks.buffer, scores.buffer];
  if (matrix) transfer.push(matrix.buffer);
  post(
    { type: "result", ts, inferenceMs, landmarks, blendshapeNames: names, blendshapeScores: scores, matrix },
    transfer,
  );
}

function detectHands(task: GestureRecognizer, bitmap: ImageBitmap, ts: number, t: number) {
  const t0 = performance.now();
  const res = task.recognizeForVideo(bitmap, t);
  const inferenceMs = performance.now() - t0;
  const hands: WorkerHand[] = [];
  const transfer: Transferable[] = [];
  res.landmarks.forEach((lm, i) => {
    const landmarks = new Float32Array(lm.length * 3);
    for (let j = 0; j < lm.length; j++) {
      landmarks[j * 3] = lm[j]!.x;
      landmarks[j * 3 + 1] = lm[j]!.y;
      landmarks[j * 3 + 2] = lm[j]!.z;
    }
    const handedness = (res.handedness ?? res.handednesses)?.[i]?.[0]?.categoryName ?? "";
    const g = res.gestures[i]?.[0];
    hands.push({ landmarks, handedness, gesture: g?.categoryName || "None", score: g?.score ?? 0 });
    transfer.push(landmarks.buffer);
  });
  post({ type: "hands", ts, inferenceMs, hands }, transfer);
}

function detectPose(task: PoseLandmarker, bitmap: ImageBitmap, ts: number, t: number) {
  const t0 = performance.now();
  const res = task.detectForVideo(bitmap, t);
  const inferenceMs = performance.now() - t0;
  const lm = res.landmarks[0];
  if (!lm) {
    post({ type: "pose", ts, inferenceMs, points: null });
    return;
  }
  const points = new Float32Array(lm.length * 4);
  for (let i = 0; i < lm.length; i++) {
    const p = lm[i]!;
    points[i * 4] = p.x;
    points[i * 4 + 1] = p.y;
    points[i * 4 + 2] = p.z;
    points[i * 4 + 3] = p.visibility ?? 0;
  }
  post({ type: "pose", ts, inferenceMs, points }, [points.buffer]);
}

function detect(bitmap: ImageBitmap, ts: number) {
  if (!runner) {
    bitmap.close();
    return;
  }
  // MediaPipe VIDEO mode needs strictly increasing timestamps.
  const t = ts > lastTs ? ts : lastTs + 1;
  lastTs = t;
  try {
    if (runner.kind === "face") detectFace(runner.task, bitmap, ts, t);
    else if (runner.kind === "pose") detectPose(runner.task, bitmap, ts, t);
    else detectHands(runner.task, bitmap, ts, t);
  } catch (err) {
    post({ type: "error", message: `Detection failed: ${String(err)}`, fatal: false });
  } finally {
    bitmap.close();
  }
}

ctx.onmessage = (e: MessageEvent<ToWorker>) => {
  const msg = e.data;
  switch (msg.type) {
    case "init":
      void init(msg);
      break;
    case "frame":
      detect(msg.bitmap, msg.ts);
      break;
    case "crops":
      cropHz = Math.max(0, Math.min(15, msg.hz));
      break;
    case "dispose":
      runner?.task.close();
      runner = null;
      ctx.close();
      break;
  }
};
