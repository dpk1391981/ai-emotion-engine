/**
 * Microphone pipeline (off until started):
 *
 *   mic ─► AudioWorklet "mic-tap" (copies samples) ─► Web Worker (features) ─► onFeatures
 *
 * Echo cancellation (the avatar's own voice) and noise suppression (a fan, traffic, a TV) are
 * on; automatic gain is off: it would flatten exactly the loudness cues we measure.
 */

export interface VoiceFeatureValues {
  speaking: boolean;
  speech_s: number;
  level_db: number;
  noise_db: number;
  pitch_hz: number | null;
  pitch_semitone_std: number;
  voiced_ratio: number;
  centroid_hz: number;
  hf_ratio: number;
  rhythm_hz: number | null;
  rhythm_strength: number;
  mod_depth_db: number;
}

export type MicStatus = "off" | "requesting" | "live" | "error";

interface Options {
  onFeatures?: (f: VoiceFeatureValues) => void;
  /** A finished utterance (only while capture is on): 16-bit mono PCM. */
  onUtterance?: (pcm: Int16Array, sampleRate: number) => void;
  onStatus?: (status: MicStatus, error?: string) => void;
}

function describeError(err: unknown): string {
  const name = err instanceof DOMException ? err.name : "";
  if (name === "NotAllowedError" || name === "SecurityError")
    return "Microphone permission was denied. Allow it in your browser's site settings.";
  if (name === "NotFoundError") return "No microphone was found.";
  if (name === "NotReadableError") return "The microphone is in use by another application.";
  return `Could not start the microphone: ${err instanceof Error ? err.message : String(err)}`;
}

export class MicTracker {
  latest: VoiceFeatureValues | null = null;
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private worker: Worker | null = null;
  private node: AudioWorkletNode | null = null;
  private captureOn = false;
  private suppressOn = false;
  private starting = false;

  /** Consent: cut out utterances for speech-to-text. */
  setCapture(on: boolean): void {
    if (on === this.captureOn) return;
    this.captureOn = on;
    this.worker?.postMessage({ type: "capture", on });
  }

  /** The avatar is talking: don't capture (its own voice could be transcribed). */
  setSuppressed(on: boolean): void {
    if (on === this.suppressOn) return;
    this.suppressOn = on;
    this.worker?.postMessage({ type: "suppress", on });
  }

  constructor(private readonly opts: Options = {}) {}

  async start(): Promise<void> {
    if (this.stream || this.starting) return; // already on, or turning on
    this.starting = true;
    this.opts.onStatus?.("requesting");
    try {
      if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
        throw new Error("Microphone access needs http://localhost or https.");
      }
      this.stream = await navigator.mediaDevices.getUserMedia({
        // Noise suppression on (a fan, traffic or a TV must not count as talking, nor colour
        // the tone); automatic gain stays off, or loud and soft speech would sound the same.
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: false, channelCount: 1 },
        video: false,
      });
      const ctx = new AudioContext({ latencyHint: "interactive" });
      this.ctx = ctx;
      await ctx.audioWorklet.addModule("/audio/mic-worklet.js");
      const worker = new Worker(new URL("./voiceAnalysis.worker.ts", import.meta.url), {
        type: "module",
        name: "aee-voice",
      });
      this.worker = worker;
      worker.postMessage({ type: "init", sampleRate: ctx.sampleRate });
      worker.postMessage({ type: "capture", on: this.captureOn });
      worker.postMessage({ type: "suppress", on: this.suppressOn });
      worker.onmessage = (
        e: MessageEvent<
          | { type: "features"; features: VoiceFeatureValues }
          | { type: "utterance"; pcm: Int16Array; sampleRate: number }
        >,
      ) => {
        if (e.data.type === "features") {
          this.latest = e.data.features;
          this.opts.onFeatures?.(e.data.features);
        } else this.opts.onUtterance?.(e.data.pcm, e.data.sampleRate);
      };

      const source = ctx.createMediaStreamSource(this.stream);
      const node = new AudioWorkletNode(ctx, "mic-tap", { numberOfInputs: 1, numberOfOutputs: 1 });
      node.port.onmessage = (e: MessageEvent<Float32Array>) =>
        worker.postMessage({ type: "audio", samples: e.data }, [e.data.buffer]);
      // A silent connection to the output keeps the graph running; nothing is heard.
      const mute = ctx.createGain();
      mute.gain.value = 0;
      source.connect(node).connect(mute).connect(ctx.destination);
      this.node = node;
      if (ctx.state === "suspended") await ctx.resume();

      this.stream.getAudioTracks()[0]?.addEventListener("ended", () => {
        this.stop();
        this.opts.onStatus?.("error", "The microphone was disconnected or access was revoked.");
      });
      this.opts.onStatus?.("live");
    } catch (err) {
      this.stop(false);
      this.opts.onStatus?.("error", describeError(err));
    } finally {
      this.starting = false;
    }
  }

  stop(report = true): void {
    this.stream?.getTracks().forEach((t) => t.stop()); // turns the microphone off
    this.stream = null;
    this.node?.disconnect();
    this.node = null;
    void this.ctx?.close().catch(() => {});
    this.ctx = null;
    this.worker?.terminate();
    this.worker = null;
    this.latest = null;
    if (report) this.opts.onStatus?.("off");
  }
}
