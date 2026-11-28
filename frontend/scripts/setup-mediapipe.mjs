#!/usr/bin/env node
/**
 * Makes MediaPipe run fully locally (no CDN calls at runtime, for privacy and offline use):
 *   1. copies the WASM runtime from node_modules into public/mediapipe/wasm
 *   2. downloads the face, gesture and pose models into public/mediapipe/ (once)
 *   3. puts the 3D avatars in public/avatars/: the realistic man (shipped in assets/), and a
 *      CC0 VRoid character (downloaded once, used with ?avatar=anime)
 *
 * Runs automatically on `npm install`. Never fails the install: it prints a warning instead.
 */
import { createHash } from "node:crypto";
import { createWriteStream, existsSync, mkdirSync, copyFileSync, readdirSync, readFileSync, statSync, renameSync, rmSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const outDir = join(root, "public", "mediapipe");
const wasmSrc = join(root, "node_modules", "@mediapipe", "tasks-vision", "wasm");
const wasmDst = join(outDir, "wasm");
const BASE = "https://storage.googleapis.com/mediapipe-models";
const MODELS = [
  {
    file: "face_landmarker.task",
    url: process.env.AEE_FACE_MODEL_URL ?? `${BASE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
  },
  {
    file: "gesture_recognizer.task",
    url: process.env.AEE_GESTURE_MODEL_URL ?? `${BASE}/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task`,
  },
  {
    file: "pose_landmarker_lite.task",
    url: process.env.AEE_POSE_MODEL_URL ?? `${BASE}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
  },
  {
    // "Sakurada Fumiriya", a VRoid Studio sample character released under CC0 (licence
    // embedded in the file). Pinned to a commit and checked by hash.
    file: "aee-avatar.vrm",
    dir: join(root, "public", "avatars"),
    url: "https://raw.githubusercontent.com/madjin/vrm-samples/e16eb187100149a315ad92c3c9968f1d5baa6c7d/vroid/beta/Sakurada_Fumiriya.vrm",
    sha256: "d8fb05f33e377df028cb6b9d58c441ce68326c41fa23f6c735d40c65ae3dc710",
  },
];
const MIN_MODEL_BYTES = 1_000_000;

function copyWasm() {
  if (!existsSync(wasmSrc)) {
    console.warn("[mediapipe] @mediapipe/tasks-vision not installed yet; skipping WASM copy");
    return;
  }
  mkdirSync(wasmDst, { recursive: true });
  for (const f of readdirSync(wasmSrc)) copyFileSync(join(wasmSrc, f), join(wasmDst, f));
  console.log(`[mediapipe] WASM runtime -> public/mediapipe/wasm`);
}

async function downloadModel({ file, url, dir = outDir, sha256 }) {
  const modelPath = join(dir, file);
  if (existsSync(modelPath) && statSync(modelPath).size > MIN_MODEL_BYTES) {
    console.log(`[mediapipe] ${file} already present`);
    return;
  }
  mkdirSync(dir, { recursive: true });
  const tmp = `${modelPath}.part`;
  console.log(`[mediapipe] downloading ${file}…`);
  const res = await fetch(url);
  if (!res.ok || !res.body) throw new Error(`${file}: HTTP ${res.status}`);
  await pipeline(Readable.fromWeb(res.body), createWriteStream(tmp));
  const size = statSync(tmp).size;
  if (size < MIN_MODEL_BYTES) {
    rmSync(tmp, { force: true });
    throw new Error(`${file} looks truncated (${size} bytes)`);
  }
  if (sha256 && createHash("sha256").update(readFileSync(tmp)).digest("hex") !== sha256) {
    rmSync(tmp, { force: true });
    throw new Error(`${file} failed its integrity check`);
  }
  renameSync(tmp, modelPath);
  console.log(`[mediapipe] ${file} saved (${(size / 1e6).toFixed(1)} MB)`);
}

// The AI's realistic 3D body ships with the project (converted from MIT-licensed Rocketbox).
function copyAvatar() {
  for (const name of ["aee-man.glb", "aee-man-indian.glb", "aee-man-indian-ao-head.jpg", "aee-man-indian-ao-body.jpg",
    "aee-man-young.glb", "aee-man-young-ao-head.jpg", "aee-man-young-ao-body.jpg",
    "aee-man-gentleman.glb", "aee-man-gentleman-ao-head.jpg", "aee-man-gentleman-ao-body.jpg", "aee-man-gentleman-capmask.png"]) {
    const src = join(root, "assets", "avatars", name);
    const dst = join(root, "public", "avatars", name);
    if (!existsSync(src) || (existsSync(dst) && statSync(dst).size === statSync(src).size)) continue;
    mkdirSync(dirname(dst), { recursive: true });
    copyFileSync(src, dst);
    console.log(`[mediapipe] 3D avatar -> public/avatars/${name}`);
  }
}

try {
  copyWasm();
  copyAvatar();
  for (const model of MODELS) {
    try {
      await downloadModel(model);
    } catch (err) {
      console.warn(`[mediapipe] ${err.message}`);
    }
  }
} catch (err) {
  console.warn(`[mediapipe] setup incomplete: ${err.message}. Re-run: npm run setup:mediapipe`);
}
