/**
 * Body lane: MediaPipe PoseLandmarker (lite) ─► 33 body points with visibility.
 * Runs at a capped rate so the face lane keeps priority on the GPU. What the posture
 * *means* (hands up, arms crossed, slumping…) is decided by the backend.
 */
import { VisionLane, type FrameEntry, type LaneOptions } from "./visionLane";
import type { PoseResult } from "./workerProtocol";

export interface PoseTrackerOptions extends Omit<LaneOptions, "modelPath"> {
  modelPath?: string;
  onResult?: (points: Float32Array | null, captureEpochMs: number) => void;
}

export class PoseTracker extends VisionLane<PoseResult> {
  private readonly onResult?: (points: Float32Array | null, captureEpochMs: number) => void;
  latest: Float32Array | null = null;

  constructor(opts: PoseTrackerOptions = {}) {
    super("pose", {
      maxHz: 8, // posture changes slowly; leaves the GPU to the face lane
      ...opts,
      modelPath: opts.modelPath ?? "/mediapipe/pose_landmarker_lite.task",
    });
    this.onResult = opts.onResult;
  }

  protected resetState(): void {
    this.latest = null;
  }

  protected handleResult(msg: PoseResult, entry: FrameEntry): void {
    this.latest = msg.points;
    this.onResult?.(msg.points, entry.epoch);
  }
}
