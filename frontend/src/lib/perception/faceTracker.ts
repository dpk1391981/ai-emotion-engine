/**
 * Face lane: MediaPipe FaceLandmarker results ─► One Euro filters ─► TrackedFace.
 */
import type { BoundingBox, HeadPose } from "@/lib/protocol";
import { boundingBox, headPoseFromMatrix } from "./geometry";
import { FILTER_TUNING, OneEuroVector } from "./oneEuro";
import { VisionLane, type FrameEntry, type LaneOptions, type LaneStats, type LaneStatus } from "./visionLane";
import type { FaceResult } from "./workerProtocol";

export interface TrackedFace {
  present: boolean;
  /** Filtered landmarks, 478 × (x, y, z). */
  landmarks: Float32Array | null;
  blendshapes: Record<string, number>;
  headPose?: HeadPose;
  bbox?: BoundingBox;
  /** Capture time, ms since epoch. */
  captureEpochMs: number;
  inferenceMs: number;
}

export type TrackerStats = LaneStats;
export type TrackerStatus = LaneStatus;

export interface FaceTrackerOptions extends Omit<LaneOptions, "modelPath"> {
  modelPath?: string;
  onResult?: (face: TrackedFace) => void;
  /** An upright 224x224 JPEG of the face, for the emotion CNN. */
  onCrop?: (jpeg: ArrayBuffer, captureEpochMs: number) => void;
}

const EMPTY: TrackedFace = { present: false, landmarks: null, blendshapes: {}, captureEpochMs: 0, inferenceMs: 0 };

export class FaceTracker extends VisionLane<FaceResult> {
  private blendNames: string[] = [];
  private lmFilter = new OneEuroVector(478 * 3, FILTER_TUNING.landmarks);
  private bsFilter = new OneEuroVector(64, FILTER_TUNING.blendshapes);
  private poseFilter = new OneEuroVector(3, FILTER_TUNING.headPose);
  private poseBuf = [0, 0, 0];
  private readonly onResult?: (face: TrackedFace) => void;
  private readonly onCrop?: (jpeg: ArrayBuffer, captureEpochMs: number) => void;
  private cropHz = 0;

  latest: TrackedFace = EMPTY;

  constructor(opts: FaceTrackerOptions = {}) {
    super("face", { ...opts, modelPath: opts.modelPath ?? "/mediapipe/face_landmarker.task" });
    this.onResult = opts.onResult;
    this.onCrop = opts.onCrop;
  }

  /** How often to send face snapshots to the emotion CNN (0 turns them off). */
  setCropRate(hz: number): void {
    if (hz === this.cropHz) return;
    this.cropHz = hz;
    this.post({ type: "crops", hz });
  }

  protected handleCrop(jpeg: ArrayBuffer, captureEpochMs: number): void {
    this.onCrop?.(jpeg, captureEpochMs);
  }

  protected resetState(): void {
    this.lmFilter.reset();
    this.bsFilter.reset();
    this.poseFilter.reset();
    this.latest = EMPTY;
  }

  protected handleResult(msg: FaceResult, entry: FrameEntry): void {
    if (msg.blendshapeNames) this.blendNames = msg.blendshapeNames;

    if (!msg.landmarks) {
      this.latest = { ...EMPTY, captureEpochMs: entry.epoch, inferenceMs: msg.inferenceMs };
    } else {
      const t = msg.ts;
      const landmarks = this.lmFilter.filter(msg.landmarks, t) as Float32Array;

      const blendshapes: Record<string, number> = {};
      if (msg.blendshapeScores) {
        const scores = this.bsFilter.filter(msg.blendshapeScores, t);
        for (let i = 0; i < scores.length && i < this.blendNames.length; i++) {
          const name = this.blendNames[i]!;
          if (name === "_neutral") continue; // a model artefact, not a facial movement
          blendshapes[name] = Math.min(1, Math.max(0, scores[i]!));
        }
      }

      let headPose: HeadPose | undefined;
      const raw = msg.matrix ? headPoseFromMatrix(msg.matrix) : undefined;
      if (raw) {
        this.poseBuf[0] = raw.yaw;
        this.poseBuf[1] = raw.pitch;
        this.poseBuf[2] = raw.roll;
        const [yaw, pitch, roll] = this.poseFilter.filter(this.poseBuf, t) as number[];
        headPose = { yaw: yaw!, pitch: pitch!, roll: roll! };
      }

      this.latest = {
        present: true,
        landmarks,
        blendshapes,
        headPose,
        bbox: boundingBox(landmarks),
        captureEpochMs: entry.epoch,
        inferenceMs: msg.inferenceMs,
      };
    }
    this.onResult?.(this.latest);
  }
}
