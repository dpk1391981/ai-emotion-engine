/// <reference lib="webworker" />
/**
 * Voice feature extraction, off the main thread. Raw microphone samples come in; ten times
 * a second, compact prosody features go out (never audio):
 *
 *   samples ─► downsample (~16 kHz) ─► 40 ms frames every 20 ms
 *     frame: loudness (dB), adaptive noise floor, voice activity,
 *            pitch (YIN), spectral brightness (FFT)
 *   every 100 ms: summary over the last 0.5-1.5 s (levels, pitch median and spread,
 *            voicing, brightness, and the 3-8 Hz loudness rhythm typical of laughter)
 */
import type { VoiceFeatureValues } from "./micTracker";

const ctx = self as unknown as DedicatedWorkerGlobalScope;

type In =
  | { type: "init"; sampleRate: number }
  | { type: "audio"; samples: Float32Array }
  | { type: "capture"; on: boolean } // consent: cut out utterances for speech-to-text
  | { type: "suppress"; on: boolean }; // the avatar is talking: don't capture its voice

const FRAME_HZ = 50; // one frame every 20 ms

interface Frame {
  db: number;
  speechy: boolean;
  f0: number | null;
  centroid: number;
  hf: number;
}

let decim = 3;
let rate = 16000;
let frameLen = 640;
let hop = 320;
let ring = new Float32Array(8192);
let ringN = 0;
let acc = 0;
let accN = 0;
let fftN = 1024;
let win = new Float32Array(0);
let re = new Float64Array(0);
let im = new Float64Array(0);
let yinBuf = new Float32Array(0);

const history: Frame[] = [];
/** Recent frame levels (5 s) for the noise-floor estimate. */
const levels: number[] = [];
let noiseDb = -60;
let speaking = false;
let speechStart = 0;
let lastSpeechy = -1000;
let speechyRun = 0;
let frameIndex = 0;

// ---- utterance capture (only with consent) ----
const PRE_ROLL_S = 0.6; // normal lead-in before speech is confirmed
const MAX_PRE_ROLL_S = 1.6; // after an interruption: recover the start of what was said
const MAX_UTTERANCE_S = 30;
let capture = false;
let suppress = false;
let pre = new Int16Array(0); // ring buffer of the last MAX_PRE_ROLL_S of audio
let preIdx = 0;
let preFilled = 0;
let uttChunks: Int16Array[] = [];
let uttCur = new Int16Array(4096);
let uttCurN = 0;
let uttLen = 0;
let inUtt = false;
// Sentence capture uses its own, more sensitive voice detector than the tone analysis:
// quiet laptop mics (auto gain is off) rarely reach +9 dB, and a 300 ms hangover chops a
// sentence at every breath. Speech-to-text drops anything that isn't words anyway.
const CAP_MARGIN_DB = 5;
const CAP_HANGOVER = 40; // frames: 800 ms of quiet ends a sentence
let capSpeaking = false;
let capRun = 0;
let capLast = -1000;
let capStart = 0;

function startUtterance() {
  // Lead-in: normally PRE_ROLL_S; if speech began while suppressed, reach further back.
  const spokenFor = (frameIndex - capStart) / FRAME_HZ;
  const want = Math.min(MAX_PRE_ROLL_S, Math.max(PRE_ROLL_S, spokenFor + 0.3));
  const n = Math.min(preFilled, Math.round(want * rate));
  const lead = new Int16Array(n);
  for (let k = 0; k < n; k++) lead[k] = pre[(preIdx - n + k + pre.length) % pre.length]!;
  uttChunks = n ? [lead] : [];
  uttLen = n;
  uttCurN = 0;
  inUtt = true;
}

function endUtterance(send: boolean) {
  inUtt = false;
  if (uttCurN) uttChunks.push(uttCur.slice(0, uttCurN));
  const total = uttLen;
  const chunks = uttChunks;
  uttChunks = [];
  uttCurN = 0;
  uttLen = 0;
  if (!send || total < rate * 0.35) return; // too short to be words
  const pcm = new Int16Array(total);
  let off = 0;
  let peak = 1;
  for (const c of chunks) {
    pcm.set(c, off);
    off += c.length;
  }
  for (let k = 0; k < total; k++) peak = Math.max(peak, Math.abs(pcm[k]!));
  // Quiet mic: bring the sentence up to a normal level so speech-to-text can read it.
  const gain = Math.min(8, (0.7 * 32767) / peak);
  if (gain > 1.2) for (let k = 0; k < total; k++) pcm[k] = Math.round(pcm[k]! * gain);
  ctx.postMessage({ type: "utterance", pcm, sampleRate: Math.round(rate) }, [pcm.buffer]);
}

function captureSample(v: number) {
  const s = Math.max(-32768, Math.min(32767, Math.round(v * 32767)));
  pre[preIdx] = s;
  preIdx = (preIdx + 1) % pre.length;
  if (preFilled < pre.length) preFilled++;
  if (!inUtt) return;
  uttCur[uttCurN++] = s;
  uttLen++;
  if (uttCurN === uttCur.length) {
    uttChunks.push(uttCur);
    uttCur = new Int16Array(4096);
    uttCurN = 0;
  }
}

function updateUtterance() {
  // The avatar started talking mid-sentence: keep what you said up to now (your voice,
  // recorded before the avatar's), and stop recording before its voice comes in.
  if (inUtt && suppress) endUtterance(true);
  else if (inUtt && (!capSpeaking || !capture)) endUtterance(true);
  else if (inUtt && uttLen > rate * MAX_UTTERANCE_S) {
    endUtterance(true);
    if (capSpeaking && capture) startUtterance();
  } else if (!inUtt && capture && !suppress && capSpeaking) startUtterance();
}

function init(sampleRate: number) {
  decim = Math.max(1, Math.floor(sampleRate / 16000));
  rate = sampleRate / decim;
  frameLen = Math.round(rate * 0.04);
  hop = Math.round(rate / FRAME_HZ);
  fftN = 1;
  while (fftN < frameLen) fftN <<= 1;
  win = new Float32Array(frameLen);
  for (let i = 0; i < frameLen; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (frameLen - 1));
  re = new Float64Array(fftN);
  im = new Float64Array(fftN);
  yinBuf = new Float32Array(Math.ceil(rate / 70) + 2);
  ring = new Float32Array(frameLen * 4);
  ringN = 0;
  history.length = 0;
  levels.length = 0;
  pre = new Int16Array(Math.ceil(rate * MAX_PRE_ROLL_S));
  preIdx = 0;
  preFilled = 0;
  noiseDb = -60;
}

// ---------------------------------------------------------------------- DSP

/** YIN pitch estimate (de Cheveigné & Kawahara, 2002) for 70-450 Hz. */
function yin(x: Float32Array): number | null {
  const tauMin = Math.floor(rate / 450);
  const tauMax = Math.min(Math.ceil(rate / 70), yinBuf.length - 2);
  const W = frameLen - tauMax - 1;
  if (W < tauMax / 2) return null;
  const d = yinBuf;
  for (let tau = 1; tau <= tauMax; tau++) {
    let sum = 0;
    for (let j = 0; j < W; j++) {
      const diff = x[j]! - x[j + tau]!;
      sum += diff * diff;
    }
    d[tau] = sum;
  }
  d[0] = 1;
  let running = 0;
  for (let tau = 1; tau <= tauMax; tau++) {
    running += d[tau]!;
    d[tau] = running > 0 ? (d[tau]! * tau) / running : 1;
  }
  let tau = -1;
  for (let t = tauMin; t <= tauMax; t++) {
    if (d[t]! < 0.15) {
      while (t + 1 <= tauMax && d[t + 1]! < d[t]!) t++;
      tau = t;
      break;
    }
  }
  if (tau < 0) {
    let best = tauMin;
    for (let t = tauMin + 1; t <= tauMax; t++) if (d[t]! < d[best]!) best = t;
    if (d[best]! >= 0.35) return null;
    tau = best;
  }
  let refined = tau;
  if (tau > 1 && tau < tauMax) {
    const s0 = d[tau - 1]!;
    const s1 = d[tau]!;
    const s2 = d[tau + 1]!;
    const denom = s0 + s2 - 2 * s1;
    if (denom !== 0) refined = tau + (s0 - s2) / (2 * denom);
  }
  return rate / refined;
}

/** In-place iterative radix-2 FFT. */
function fft(r: Float64Array, i: Float64Array) {
  const n = r.length;
  for (let a = 1, b = 0; a < n; a++) {
    let bit = n >> 1;
    for (; b & bit; bit >>= 1) b ^= bit;
    b ^= bit;
    if (a < b) {
      [r[a], r[b]] = [r[b]!, r[a]!];
      [i[a], i[b]] = [i[b]!, i[a]!];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let s = 0; s < n; s += len) {
      let cr = 1;
      let ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const ar = r[s + k]!;
        const ai = i[s + k]!;
        const br = r[s + k + len / 2]! * cr - i[s + k + len / 2]! * ci;
        const bi = r[s + k + len / 2]! * ci + i[s + k + len / 2]! * cr;
        r[s + k] = ar + br;
        i[s + k] = ai + bi;
        r[s + k + len / 2] = ar - br;
        i[s + k + len / 2] = ai - bi;
        const t = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = t;
      }
    }
  }
}

function spectrum(x: Float32Array): { centroid: number; hf: number } {
  re.fill(0);
  im.fill(0);
  for (let k = 0; k < frameLen; k++) re[k] = x[k]! * win[k]!;
  fft(re, im);
  const binHz = rate / fftN;
  let num = 0;
  let den = 0;
  let low = 1e-12;
  let high = 0;
  const maxHz = Math.min(5000, rate / 2);
  for (let b = 1; b < fftN / 2; b++) {
    const f = b * binHz;
    if (f < 80 || f > maxHz) continue;
    const p = re[b]! * re[b]! + im[b]! * im[b]!;
    num += f * p;
    den += p;
    if (f < 1000) low += p;
    else if (f <= 4000) high += p;
  }
  return { centroid: den > 0 ? num / den : 0, hf: high / low };
}

// ---------------------------------------------------------------------- frames

function processFrame(x: Float32Array) {
  let sum = 0;
  for (let k = 0; k < frameLen; k++) sum += x[k]! * x[k]!;
  const db = 20 * Math.log10(Math.sqrt(sum / frameLen) + 1e-9);

  // Noise floor by minimum statistics: the quietest 5% of the last 5 s. Speech always has
  // short gaps, so this tracks the room's background level and follows it when it changes.
  // Digital silence (e.g. the first frames from a device) is ignored, so it can't drag
  // the floor down and make room noise look like speech.
  if (db > -100) {
    levels.push(db);
    if (levels.length > 250) levels.shift();
  }
  if (levels.length >= 10) {
    const sorted = [...levels].sort((a, b) => a - b);
    const floor = sorted[Math.floor(sorted.length * 0.05)]! + 2;
    noiseDb += (floor - noiseDb) * (floor < noiseDb ? 0.5 : 0.05);
  }
  const speechy = db > noiseDb + 9 && db > -70;

  // Voice activity with onset confirmation (3 frames) and a 300 ms hangover.
  if (speechy) {
    speechyRun++;
    lastSpeechy = frameIndex;
  } else speechyRun = 0;
  if (!speaking && speechyRun >= 3) {
    speaking = true;
    speechStart = frameIndex - 2;
  }
  if (speaking && frameIndex - lastSpeechy > 15) speaking = false;
  if (db > noiseDb + CAP_MARGIN_DB && db > -75) {
    capRun++;
    capLast = frameIndex;
  } else capRun = 0;
  if (!capSpeaking && capRun >= 3) {
    capSpeaking = true;
    capStart = frameIndex - 2;
  }
  if (capSpeaking && frameIndex - capLast > CAP_HANGOVER) capSpeaking = false;
  updateUtterance();

  let f0: number | null = null;
  let centroid = 0;
  let hf = 0;
  if (db > noiseDb + 6) {
    f0 = yin(x);
    ({ centroid, hf } = spectrum(x));
  }
  history.push({ db, speechy, f0, centroid, hf });
  if (history.length > 100) history.shift();
  frameIndex++;
  if (frameIndex % 5 === 0) emit();
}

const median = (v: number[]) => {
  if (!v.length) return 0;
  const s = [...v].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)]!;
};

function emit() {
  const last = (n: number) => history.slice(-n);
  const h25 = last(25);
  const h50 = last(50);
  const h75 = last(75);

  const speechDb = h25.filter((f) => f.speechy).map((f) => f.db);
  const level = speechDb.length
    ? 10 * Math.log10(speechDb.reduce((a, d) => a + 10 ** (d / 10), 0) / speechDb.length)
    : history.at(-1)?.db ?? -100;

  const pitches = h50.map((f) => f.f0).filter((v): v is number => v !== null);
  const pitch = pitches.length >= 3 ? median(pitches) : null;
  const longPitches = h75.map((f) => f.f0).filter((v): v is number => v !== null);
  let spread = 0;
  if (pitch && longPitches.length >= 4) {
    const st = longPitches.map((p) => 12 * Math.log2(p / pitch));
    const m = st.reduce((a, b) => a + b, 0) / st.length;
    spread = Math.sqrt(st.reduce((a, b) => a + (b - m) ** 2, 0) / st.length);
  }
  const speechy75 = h75.filter((f) => f.speechy).length;
  const voicedRatio = speechy75 ? Math.min(1, longPitches.length / speechy75) : 0;
  const bright = h50.filter((f) => f.speechy && f.centroid > 0);

  // Loudness rhythm: autocorrelation of the dB envelope at 3-8 Hz (laughter pulses).
  let rhythmHz: number | null = null;
  let rhythmStrength = 0;
  let depth = 0;
  if (h75.length >= 50 && speechy75 >= 10) {
    const env = h75.map((f) => Math.max(f.db, noiseDb));
    const mean = env.reduce((a, b) => a + b, 0) / env.length;
    const e = env.map((v) => v - mean);
    const energy = e.reduce((a, v) => a + v * v, 0) || 1;
    for (let lag = 6; lag <= 16; lag++) {
      let s = 0;
      for (let k = 0; k + lag < e.length; k++) s += e[k]! * e[k + lag]!;
      const r = s / energy;
      if (r > rhythmStrength) {
        rhythmStrength = r;
        rhythmHz = FRAME_HZ / lag;
      }
    }
    const sorted = [...env].sort((a, b) => a - b);
    depth = sorted[Math.floor(sorted.length * 0.9)]! - sorted[Math.floor(sorted.length * 0.1)]!;
  }

  const r2 = (v: number) => Math.round(v * 100) / 100;
  const features: VoiceFeatureValues = {
    speaking,
    speech_s: speaking ? Math.min(3600, r2((frameIndex - speechStart) / FRAME_HZ)) : 0,
    level_db: r2(Math.max(-160, Math.min(10, level))),
    noise_db: r2(Math.max(-160, Math.min(10, noiseDb))),
    pitch_hz: pitch ? r2(pitch) : null,
    pitch_semitone_std: r2(Math.min(48, spread)),
    voiced_ratio: r2(voicedRatio),
    centroid_hz: r2(bright.length ? median(bright.map((f) => f.centroid)) : 0),
    hf_ratio: r2(Math.min(1000, bright.length ? median(bright.map((f) => f.hf)) : 1)),
    rhythm_hz: rhythmHz ? r2(rhythmHz) : null,
    rhythm_strength: r2(Math.max(-1, Math.min(1, rhythmStrength))),
    mod_depth_db: r2(Math.min(120, depth)),
  };
  ctx.postMessage({ type: "features", features });
}

// ---------------------------------------------------------------------- input

function push(samples: Float32Array) {
  for (let k = 0; k < samples.length; k++) {
    acc += samples[k]!;
    if (++accN < decim) continue;
    ring[ringN++] = acc / decim;
    captureSample(acc / decim);
    acc = 0;
    accN = 0;
    if (ringN >= frameLen) {
      processFrame(ring.subarray(0, frameLen));
      ring.copyWithin(0, hop, ringN);
      ringN -= hop;
    }
  }
}

ctx.onmessage = (e: MessageEvent<In>) => {
  const msg = e.data;
  if (msg.type === "init") init(msg.sampleRate);
  else if (msg.type === "audio") push(msg.samples);
  else if (msg.type === "capture") {
    capture = msg.on;
    if (!capture && inUtt) endUtterance(false);
  } else suppress = msg.on;
};
