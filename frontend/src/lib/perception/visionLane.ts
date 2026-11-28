/**
 * One real-time vision "lane": a dedicated Web Worker running one MediaPipe task, fed
 * camera frames with strict backpressure.
 *
 *   <video> ──rVFC──► ImageBitmap ──transfer──► Worker ──transfer──► handleResult()
 *
 * - requestVideoFrameCallback fires once per new camera frame (no duplicate work).
 * - At most one frame is in flight per lane. Frames that arrive while the worker is busy
 *   are dropped, never queued, so results always describe the latest frame.
 * - `maxHz` lets a lower-priority lane (hands) run slower and leave GPU time for the face.
 * - Several lanes can share one <video>; each runs its own worker in parallel.
 */
import type { Delegate, FromWorker, VisionTask } from "./workerProtocol";

export interface LaneStats {
  delegate: Delegate | null;
  modelLoadMs: number | null;
  cameraFps: number;
  processedFps: number;
  inferenceMs: number;
  /** From frame grab to processed result, on the main thread. */
  pipelineMs: number;
  droppedFrames: number;
  frames: number;
}

export type LaneStatus = "idle" | "loading" | "running" | "error";

export interface LaneOptions {
  wasmPath?: string;
  modelPath: string;
  preferGpu?: boolean;
  maxInputWidth?: number;
  /** Upper bound on frames processed per second (default: every camera frame). */
  maxHz?: number;
  onStatus?: (status: LaneStatus, error?: string) => void;
}

export interface FrameEntry {
  ts: number;
  epoch: number;
  sentAt: number;
}

const EMA = 0.1;
/** If the worker has not answered for this long, assume the result was lost and move on. */
const WATCHDOG_MS = 5000;

type ResultMsg = Extract<FromWorker, { type: "result" | "hands" | "pose" }>;

export abstract class VisionLane<R extends ResultMsg> {
  private worker: Worker | null = null;
  private readyPromise: Promise<void> | null = null;
  private video: HTMLVideoElement | null = null;
  private running = false;
  /** Frames sent to the worker and not yet answered, keyed by timestamp. Normally 0 or 1. */
  private pending = new Map<number, FrameEntry>();
  private frameHandle = 0;
  private usingRvfc = false;
  private lastSentAt = 0;
  private lastResultAt = 0;
  private lastCamFrameAt = 0;

  readonly stats: LaneStats = {
    delegate: null,
    modelLoadMs: null,
    cameraFps: 0,
    processedFps: 0,
    inferenceMs: 0,
    pipelineMs: 0,
    droppedFrames: 0,
    frames: 0,
  };

  protected constructor(
    private readonly task: VisionTask,
    protected readonly opts: LaneOptions,
  ) {}

  /** Handles one worker result for a frame captured at `entry`. */
  protected abstract handleResult(msg: R, entry: FrameEntry): void;
  /** Clears any per-stream state (filters, latest result) when starting or stopping. */
  protected abstract resetState(): void;

  /** A face snapshot from the worker (face lane only). */
  protected handleCrop(_jpeg: ArrayBuffer, _captureEpochMs: number): void {}

  /** Sends a control message to this lane's worker. */
  protected post(msg: { type: "crops"; hz: number }): void {
    this.worker?.postMessage(msg);
  }

  /** Changes the rate cap while running (e.g. hands slow down when the face lane struggles). */
  setMaxHz(hz: number | undefined): void {
    this.opts.maxHz = hz;
  }

  /** Starts the worker and loads the model. Safe to call more than once. */
  load(): Promise<void> {
    if (this.readyPromise) return this.readyPromise;
    this.opts.onStatus?.("loading");
    this.readyPromise = new Promise<void>((resolve, reject) => {
      const worker = new Worker(new URL("./vision.worker.ts", import.meta.url), {
        type: "module",
        name: `aee-${this.task}`,
      });
      this.worker = worker;

      worker.onmessage = (e: MessageEvent<FromWorker>) => {
        const msg = e.data;
        if (msg.type === "ready") {
          this.stats.delegate = msg.delegate;
          this.stats.modelLoadMs = msg.loadMs;
          resolve();
        } else if (msg.type === "error") {
          if (msg.fatal) {
            this.opts.onStatus?.("error", msg.message);
            reject(new Error(msg.message));
          } else {
            console.warn(`[${this.task}]`, msg.message);
            this.pending.clear();
          }
        } else if (msg.type === "crop") {
          this.handleCrop(msg.jpeg, performance.timeOrigin + msg.ts);
        } else {
          this.onWorkerResult(msg as R);
        }
      };
      worker.onerror = (e) => {
        const message = `The ${this.task} worker crashed: ${e.message || "unknown error"}`;
        this.opts.onStatus?.("error", message);
        reject(new Error(message));
      };

      const origin = self.location.origin;
      worker.postMessage({
        type: "init",
        task: this.task,
        wasmPath: new URL(this.opts.wasmPath ?? "/mediapipe/wasm", origin).href,
        modelPath: new URL(this.opts.modelPath, origin).href,
        preferGpu: this.opts.preferGpu ?? true,
      });
    });
    this.readyPromise.catch(() => {
      this.readyPromise = null;
      this.worker?.terminate();
      this.worker = null;
    });
    return this.readyPromise;
  }

  async start(video: HTMLVideoElement): Promise<void> {
    await this.load();
    this.video = video;
    this.running = true;
    this.pending.clear();
    this.resetState();
    this.usingRvfc = "requestVideoFrameCallback" in HTMLVideoElement.prototype;
    this.opts.onStatus?.("running");
    this.schedule();
  }

  stop(): void {
    this.running = false;
    if (this.video && this.usingRvfc) this.video.cancelVideoFrameCallback(this.frameHandle);
    else cancelAnimationFrame(this.frameHandle);
    this.video = null;
    this.pending.clear();
    this.resetState();
    this.stats.cameraFps = this.stats.processedFps = 0;
    this.lastResultAt = this.lastCamFrameAt = 0;
    this.opts.onStatus?.("idle");
  }

  dispose(): void {
    this.stop();
    this.worker?.postMessage({ type: "dispose" });
    this.worker = null;
    this.readyPromise = null;
  }

  // ------------------------------------------------------------------ frame loop

  private schedule(): void {
    if (!this.running || !this.video) return;
    this.frameHandle = this.usingRvfc
      ? this.video.requestVideoFrameCallback(this.onFrame)
      : requestAnimationFrame(() => this.onFrame());
  }

  private onFrame = (): void => {
    if (!this.running || !this.video) return;
    const video = this.video;
    this.schedule(); // book the next frame callback before doing any work

    const now = performance.now();
    if (this.lastCamFrameAt) {
      const dt = now - this.lastCamFrameAt;
      if (dt > 0) this.stats.cameraFps += EMA * (1000 / dt - this.stats.cameraFps);
    }
    this.lastCamFrameAt = now;

    if (this.opts.maxHz && now - this.lastSentAt < 1000 / this.opts.maxHz - 2) return;
    if (this.pending.size) {
      const oldest = this.pending.values().next().value!;
      if (now - oldest.sentAt < WATCHDOG_MS) {
        this.stats.droppedFrames++; // worker busy: drop this frame rather than queue it
        return;
      }
      this.pending.clear(); // lost result
    }
    if (video.readyState < 2 || !video.videoWidth || !this.worker) return;

    const maxW = this.opts.maxInputWidth ?? 720;
    const resize =
      video.videoWidth > maxW
        ? {
            resizeWidth: maxW,
            resizeHeight: Math.round((video.videoHeight * maxW) / video.videoWidth),
            resizeQuality: "medium" as const,
          }
        : undefined;

    const entry: FrameEntry = { ts: now, epoch: performance.timeOrigin + now, sentAt: now };
    this.pending.set(entry.ts, entry);
    this.lastSentAt = now;
    createImageBitmap(video, resize)
      .then((bitmap) => {
        if (!this.running || !this.pending.has(entry.ts) || !this.worker) {
          bitmap.close();
          return;
        }
        this.worker.postMessage({ type: "frame", bitmap, ts: entry.ts }, [bitmap]);
      })
      .catch(() => this.pending.delete(entry.ts));
  };

  private onWorkerResult(msg: R): void {
    const entry = this.pending.get(msg.ts);
    // The worker answers in order, so anything older than this result will never be answered.
    for (const ts of this.pending.keys()) if (ts <= msg.ts) this.pending.delete(ts);
    if (!this.running || !entry) return;

    const now = performance.now();
    const s = this.stats;
    s.frames++;
    s.inferenceMs += EMA * (msg.inferenceMs - s.inferenceMs);
    if (this.lastResultAt) s.processedFps += EMA * (1000 / (now - this.lastResultAt) - s.processedFps);
    this.lastResultAt = now;

    this.handleResult(msg, entry);
    s.pipelineMs += EMA * (performance.now() - entry.ts - s.pipelineMs);
  }
}
