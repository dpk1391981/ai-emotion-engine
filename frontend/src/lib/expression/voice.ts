/**
 * The avatar's voice and lip-sync envelope.
 *
 * Preferred path: the engine synthesises each phrase (espeak-ng, local) and sends a WAV
 * clip URL. We play it through Web Audio and read its loudness every frame, so the mouth
 * follows the real sound.
 *
 *   clip URL ─► fetch + decode (cached) ─► source ─► analyser ─► gain ─► speakers
 *                                                      └─► level() for lip sync
 *
 * Fallbacks: the browser's own speech synthesis (if it has voices), else a silent mouth
 * animation timed to the phrase, so the body language always stays coherent.
 * Browsers only allow audio after a user gesture: call unlock() from a click or keypress.
 */

const WORD_MS = 330;

interface QueuedClip {
  url: string;
  durationMs: number;
  text?: string;
}

/** Lip shape for this frame, 0..1 each. */
export interface MouthShape {
  open: number; // jaw opening (loudness)
  wide: number; // lips spread: "ee", "eh"
  round: number; // lips rounded: "oo", "oh", "w"
  teeth: number; // teeth showing: "s", "sh", "f", "t"
}

/** What the voice is doing, for gestures that go with speech. */
export interface SpeechBeat {
  sinceStart: number; // seconds since the current sentence started (as heard)
  progress: number; // 0..1 through the sentence
  question: boolean;
}

const CLOSED: MouthShape = { open: 0, wide: 0, round: 0, teeth: 0 };
const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

/** A small, warm room: 0.5 s of decaying, slightly low-passed noise with early reflections. */
function roomImpulse(ctx: AudioContext): AudioBuffer {
  const sr = ctx.sampleRate;
  const len = Math.floor(sr * 0.5);
  const buf = ctx.createBuffer(2, len, sr);
  for (let c = 0; c < 2; c++) {
    const d = buf.getChannelData(c);
    let lp = 0;
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      lp += 0.35 * ((Math.random() * 2 - 1) - lp); // gentle low-pass: no hiss
      d[i] = lp * Math.exp(-t / 0.11);
    }
    for (const [ms, g] of [[7, 0.5], [13, 0.35], [21, 0.25], [29, 0.18]] as const) {
      const k = Math.floor(((ms + c * 1.5) / 1000) * sr);
      d[k] = (d[k] ?? 0) + g * (c ? -1 : 1);
    }
  }
  return buf;
}

export class AvatarVoice {
  enabled = true;
  private ctx: AudioContext | null = null;
  private analyser: AnalyserNode | null = null;
  private gain: GainNode | null = null;
  private source: AudioBufferSourceNode | null = null;
  // A live voice stream (the Realtime call): played by an <audio> element (so the browser's
  // echo cancellation knows it), tapped here only for lip sync.
  private liveEl: HTMLAudioElement | null = null;
  private liveSrc: MediaStreamAudioSourceNode | null = null;
  private liveAnalyser: AnalyserNode | null = null;
  private liveVoiceAt = -1e9;
  private liveTalkStart = 0;
  private samples: Float32Array<ArrayBuffer> = new Float32Array(1024);
  private spectrum: Float32Array<ArrayBuffer> = new Float32Array(512);
  private shape: MouthShape = { ...CLOSED };
  private shapes: { t: number; s: MouthShape }[] = [];
  private clipStart = 0;
  private clipMs = 0;
  private clipText = "";
  private envelope = 0;
  private clips = new Map<string, Promise<AudioBuffer>>();
  /** Sentences waiting to be spoken, in order. */
  private queue: QueuedClip[] = [];
  /** Recent lip levels, so the mouth can be delayed to match the audio output latency. */
  private levels: { t: number; v: number }[] = [];
  private clipEndedAt = 0;
  private starting = false;
  // Browser speech fallback and silent mouth animation.
  private browserVoice: SpeechSynthesisVoice | null = null;
  private speakingUntil = 0;
  private browserSpeaking = false;
  private lastWordAt = 0;

  constructor() {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) return;
    this.pickBrowserVoice();
    window.speechSynthesis.addEventListener("voiceschanged", () => this.pickBrowserVoice());
  }

  /** Creates or resumes the audio output. Must run inside a user gesture handler. */
  unlock(): void {
    if (typeof window === "undefined") return;
    try {
      if (!this.ctx) {
        // "playback" uses larger audio buffers: no crackle or dropouts when the CPU is busy.
        const ctx = new AudioContext({ latencyHint: "playback" });
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 1024; // ~47 Hz bands at 48 kHz: enough to tell vowels apart
        const gain = ctx.createGain();
        analyser.connect(gain).connect(ctx.destination);
        // A touch of room: a short, soft reverb in parallel, so the voice sounds like it is
        // in the same room as the picture (the lip-sync analyser stays on the dry signal).
        const room = ctx.createConvolver();
        room.buffer = roomImpulse(ctx);
        const wet = ctx.createGain();
        wet.gain.value = 0.11;
        gain.connect(room).connect(wet).connect(ctx.destination);
        this.ctx = ctx;
        this.analyser = analyser;
        this.gain = gain;
      }
      if (this.ctx.state === "suspended") void this.ctx.resume();
    } catch (err) {
      console.warn("[voice] audio output unavailable", err);
    }
  }

  get unlocked(): boolean {
    return this.ctx?.state === "running";
  }

  get browserVoiceName(): string | null {
    if (!this.browserVoice) return null;
    return `${this.browserVoice.name}${this.browserVoice.localService ? "" : " (online)"}`;
  }

  /** Lip sync for a live voice stream that `el` is already playing. */
  attachLive(stream: MediaStream, el: HTMLAudioElement) {
    this.detachLive();
    this.liveEl = el;
    el.muted = !this.enabled;
    this.unlock();
    if (!this.ctx) return;
    const an = this.ctx.createAnalyser();
    an.fftSize = 1024;
    this.liveSrc = this.ctx.createMediaStreamSource(stream);
    this.liveSrc.connect(an); // analysis only: the <audio> element does the playing
    this.liveAnalyser = an;
  }

  detachLive() {
    this.liveSrc?.disconnect();
    this.liveSrc = null;
    this.liveAnalyser = null;
    this.liveEl = null;
    this.liveTalkStart = 0;
  }

  setEnabled(on: boolean) {
    this.enabled = on;
    if (this.liveEl) this.liveEl.muted = !on;
    if (this.gain) this.gain.gain.value = on ? 1 : 0;
    if (!on && typeof window !== "undefined" && "speechSynthesis" in window) window.speechSynthesis.cancel();
  }

  /** Starts fetching and decoding a clip early, so playback starts without delay. */
  private load(url: string): Promise<AudioBuffer> {
    let p = this.clips.get(url);
    if (!p) {
      const ctx = this.ctx!;
      p = fetch(url)
        .then((r) => {
          if (!r.ok) throw new Error(`clip ${r.status}`);
          return r.arrayBuffer();
        })
        .then((buf) => ctx.decodeAudioData(buf));
      p.catch(() => this.clips.delete(url));
      this.clips.set(url, p);
    }
    return p;
  }

  /**
   * Plays an engine voice clip; the mouth follows its loudness. A sentence never cuts off
   * the one being spoken: it waits for it to finish.
   */
  async playClip(url: string, durationMs: number, text = ""): Promise<void> {
    if (this.liveEl) return; // a live call is speaking: never a second voice on top
    if (this.source || this.starting) {
      this.queue.push({ url, durationMs, text });
      if (this.ctx) void this.load(url).catch(() => {}); // decode while waiting
      return;
    }
    const now = performance.now();
    // Whatever happens, the mouth moves for the length of the phrase.
    this.speakingUntil = now + durationMs;
    this.lastWordAt = now;
    if (!this.ctx || !this.analyser) return; // not unlocked yet: silent mouth animation
    this.starting = true;
    try {
      if (this.ctx.state === "suspended") await this.ctx.resume();
      const buffer = await this.load(url);
      if (!this.starting) return; // stopped while loading
      const src = this.ctx.createBufferSource();
      src.buffer = buffer;
      src.connect(this.analyser);
      src.onended = () => {
        if (this.source !== src) return;
        this.source = null;
        this.clipEndedAt = performance.now();
        const next = this.queue.shift();
        if (next) void this.playClip(next.url, next.durationMs, next.text);
      };
      this.source = src;
      src.start();
      this.clipStart = performance.now() + this.outputLatencyMs();
      this.clipMs = buffer.duration * 1000;
      this.clipText = text;
      this.speakingUntil = performance.now() + buffer.duration * 1000 + this.outputLatencyMs();
    } catch (err) {
      console.warn("[voice] could not play clip", err);
      const next = this.queue.shift();
      if (next) void this.playClip(next.url, next.durationMs, next.text);
    } finally {
      this.starting = false;
    }
  }

  private outputLatencyMs(): number {
    const ctx = this.ctx;
    if (!ctx) return 0;
    return ((ctx.outputLatency || 0) + (ctx.baseLatency || 0)) * 1000;
  }

  /** Fallback when the engine has no voice: the browser's speech synthesis. */
  speak(text: string) {
    const now = performance.now();
    const words = text.trim().split(/\s+/).length;
    this.speakingUntil = now + Math.max(600, words * WORD_MS + 200);
    this.lastWordAt = now;
    if (!this.enabled || !this.browserVoice) return;
    const synth = window.speechSynthesis;
    synth.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.voice = this.browserVoice;
    u.rate = 1.03;
    u.pitch = 1.15;
    u.onstart = () => {
      this.browserSpeaking = true;
      this.lastWordAt = performance.now();
    };
    u.onboundary = () => {
      this.lastWordAt = performance.now();
    };
    u.onend = u.onerror = () => {
      this.browserSpeaking = false;
      this.speakingUntil = Math.min(this.speakingUntil, performance.now());
    };
    synth.speak(u);
  }

  /**
   * Lip shape for this frame, read from the sound being played: loudness opens the jaw,
   * and the balance of low, middle and high frequencies tells "oo" (energy low, lips
   * round) from "ee" (strong middle, lips wide) and "s"/"f" (high hiss, teeth). It is
   * delayed by the output latency so the lips match what is heard.
   */
  mouth(now: number): MouthShape {
    const open = this.level(now);
    const live = !this.source && this.liveAnalyser !== null;
    const an = live ? this.liveAnalyser : this.analyser;
    if (!an || (!this.source && !live && !this.shapes.length)) {
      if (open <= 0) return CLOSED;
      // No audio to analyse (silent animation): vary the shape by syllable.
      const syl = Math.floor(now / 190);
      return { open, wide: syl % 3 === 0 ? 0.6 : 0.15, round: syl % 3 === 1 ? 0.6 : 0, teeth: 0 };
    }
    let target = CLOSED;
    if (this.source || (live && open > 0)) {
      an.getFloatFrequencyData(this.spectrum);
      const binHz = (this.ctx?.sampleRate ?? 48000) / (this.spectrum.length * 2);
      let low = 1e-12;
      let mid = 1e-12;
      let high = 1e-12;
      for (let b = 1; b < this.spectrum.length; b++) {
        const f = b * binHz;
        const p = 10 ** (this.spectrum[b]! / 10);
        if (f >= 250 && f < 900) low += p;
        else if (f >= 900 && f < 2400) mid += p;
        else if (f >= 2400 && f < 6000) high += p;
      }
      const vowel = mid / (low + mid);
      const voiced = clamp01(this.envelope * 2);
      target = {
        open: this.envelope,
        wide: clamp01((vowel - 0.35) * 2.2) * voiced,
        round: clamp01((0.5 - vowel) * 2.4) * voiced,
        teeth: clamp01((high / (low + mid + high) - 0.12) * 3),
      };
    }
    for (const k of ["wide", "round", "teeth"] as const) {
      const up = target[k] > this.shape[k];
      this.shape[k] += (target[k] - this.shape[k]) * (up ? 0.5 : 0.25);
    }
    this.shape.open = target.open;
    if (live) return { ...this.shape, open }; // heard as it plays: no latency to wait for
    this.shapes.push({ t: now, s: { ...this.shape } });
    const due = now - this.outputLatencyMs();
    while (this.shapes.length > 1 && this.shapes[1]!.t <= due) this.shapes.shift();
    const shown = this.shapes[0]!.t <= due ? this.shapes[0]!.s : CLOSED;
    if (!this.source && this.shapes.length === 1) this.shapes = [];
    return { ...shown, open };
  }

  /** The sentence being spoken right now (as heard), or null when silent. */
  beat(now: number): SpeechBeat | null {
    if (!this.source && this.liveTalkStart > 0) {
      return { sinceStart: (now - this.liveTalkStart) / 1000, progress: 0.5, question: false };
    }
    if (!this.source || now < this.clipStart) return null;
    const sinceStart = (now - this.clipStart) / 1000;
    return {
      sinceStart,
      progress: Math.min(1, (sinceStart * 1000) / Math.max(1, this.clipMs)),
      question: this.clipText.trim().endsWith("?"),
    };
  }

  /** True while the avatar is talking (plus a short tail), so the mic can ignore it. */
  isSpeaking(now: number): boolean {
    return this.source !== null || this.browserSpeaking || now < this.speakingUntil + 400
      || now - this.liveVoiceAt < 500;
  }

  /** Mouth opening for lip sync, 0..1 (0 when silent). Call once per animation frame. */
  level(now: number): number {
    const v = this.computeLevel(now);
    this.lastLevel = v;
    return v;
  }

  /** The level from the last level() call (the avatar calls it every frame): for read-only
   *  visuals such as the stage aura, which must not advance the lip-sync state again. */
  lastLevel = 0;

  private computeLevel(now: number): number {
    if (!this.source && this.liveAnalyser) {
      // The live call's voice: loudness as it plays.
      this.liveAnalyser.getFloatTimeDomainData(this.samples);
      let sum = 0;
      for (let i = 0; i < this.samples.length; i++) sum += this.samples[i]! * this.samples[i]!;
      const rms = Math.sqrt(sum / this.samples.length);
      if (rms > 0.02) {
        if (now - this.liveVoiceAt > 700) this.liveTalkStart = now;
        this.liveVoiceAt = now;
      } else if (now - this.liveVoiceAt > 700) this.liveTalkStart = 0;
      const target = Math.min(1, Math.max(0, (rms - 0.015) * 5.5));
      this.envelope += (target - this.envelope) * (target > this.envelope ? 0.6 : 0.3);
      if (this.envelope > 0.01 || this.liveTalkStart > 0) return this.envelope;
    }
    // Once a clip's tail has been shown (output latency + jaw closing), leave the audio path.
    if (!this.source && this.levels.length && now - this.clipEndedAt > this.outputLatencyMs() + 300) {
      this.levels = [];
      this.envelope = 0;
    }
    if (this.analyser && (this.source || this.levels.length)) {
      // Real lip sync: RMS loudness of what is playing. The analyser sees the sound before
      // it reaches the speakers, so the mouth is delayed by the output latency to match.
      let target = 0;
      if (this.source) {
        this.analyser.getFloatTimeDomainData(this.samples);
        let sum = 0;
        for (let i = 0; i < this.samples.length; i++) sum += this.samples[i]! * this.samples[i]!;
        const rms = Math.sqrt(sum / this.samples.length);
        target = Math.min(1, Math.max(0, (rms - 0.015) * 5.5));
      }
      // Quick to open, a little slower to close, like a real jaw.
      this.envelope += (target - this.envelope) * (target > this.envelope ? 0.6 : 0.3);
      this.levels.push({ t: now, v: this.envelope });
      const due = now - this.outputLatencyMs();
      while (this.levels.length > 1 && this.levels[1]!.t <= due) this.levels.shift();
      return this.levels[0]!.t <= due ? this.levels[0]!.v : 0;
    }
    this.envelope = 0;
    if (!this.browserSpeaking && now >= this.speakingUntil) return 0;
    // No audio to measure: a syllable-rate animation, accented at word starts.
    const t = now / 1000;
    const syllable = 0.5 + 0.5 * Math.sin(t * 2 * Math.PI * 5.2) * Math.sin(t * 2 * Math.PI * 1.3 + 1);
    const accent = Math.exp(-(now - this.lastWordAt) / 260);
    return Math.min(1, 0.18 + 0.5 * Math.abs(syllable) + 0.25 * accent);
  }

  stop() {
    this.queue = [];
    this.starting = false;
    this.shapes = [];
    this.shape = { ...CLOSED };
    this.levels = [];
    this.speakingUntil = 0;
    this.browserSpeaking = false;
    try {
      this.source?.stop();
    } catch {
      /* already stopped */
    }
    this.source = null;
    if (typeof window !== "undefined" && "speechSynthesis" in window) window.speechSynthesis.cancel();
  }

  private pickBrowserVoice() {
    const voices = window.speechSynthesis.getVoices();
    const en = voices.filter((v) => v.lang.toLowerCase().startsWith("en"));
    this.browserVoice =
      en.find((v) => v.localService) ?? voices.find((v) => v.localService) ?? en[0] ?? voices[0] ?? null;
  }
}
