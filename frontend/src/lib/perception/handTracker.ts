/**
 * Hand lane: MediaPipe GestureRecognizer ─► TrackedHand[] (landmarks, palm centre, size,
 * canned gesture). It runs at a capped rate (15 Hz by default) so the face lane keeps
 * priority on the GPU. Gesture *timing* (waves, held signs) is decided by the backend.
 */
import { VisionLane, type FrameEntry, type LaneOptions } from "./visionLane";
import type { HandsResult } from "./workerProtocol";

export interface TrackedHand {
  /**
   * MediaPipe labels handedness assuming a mirrored (selfie) image. Our frames are not
   * mirrored, so the labels are swapped. They are only used as stable per-hand keys.
   */
  handedness: string;
  /** "Open_Palm", "Thumb_Up", "Victory", "Closed_Fist", "Pointing_Up", "ILoveYou", … or "None". */
  gesture: string;
  score: number;
  /** 21 × (x, y, z), normalised image coordinates. */
  landmarks: Float32Array;
  /** Palm centre (mean of wrist and the four knuckles). */
  x: number;
  y: number;
  /** Wrist to middle-finger knuckle distance, normalised. */
  size: number;
  /** Fingertip centre (index to little finger): swings more than the palm in a wave. */
  tipX: number;
  tipY: number;
  /** At least three fingers extended, judged from the joints (the canned "Open_Palm" label
   *  drops out while the hand moves). */
  open: boolean;
}

export interface HandTrackerOptions extends Omit<LaneOptions, "modelPath"> {
  modelPath?: string;
  onResult?: (hands: TrackedHand[], captureEpochMs: number) => void;
}

const PALM = [0, 5, 9, 13, 17];
const TIPS = [8, 12, 16, 20];
const PIPS = [6, 10, 14, 18];

export class HandTracker extends VisionLane<HandsResult> {
  private readonly onResult?: (hands: TrackedHand[], captureEpochMs: number) => void;
  latest: TrackedHand[] = [];

  constructor(opts: HandTrackerOptions = {}) {
    super("gesture", {
      maxHz: 15, // enough for waves and signs; the face lane gets the GPU first
      ...opts,
      modelPath: opts.modelPath ?? "/mediapipe/gesture_recognizer.task",
    });
    this.onResult = opts.onResult;
  }

  protected resetState(): void {
    this.latest = [];
  }

  protected handleResult(msg: HandsResult, entry: FrameEntry): void {
    this.latest = msg.hands.map((h) => {
      const lm = h.landmarks;
      let x = 0;
      let y = 0;
      for (const i of PALM) {
        x += lm[i * 3]!;
        y += lm[i * 3 + 1]!;
      }
      const size = Math.hypot(lm[9 * 3]! - lm[0]!, lm[9 * 3 + 1]! - lm[1]!);
      const fromWrist = (i: number) => Math.hypot(lm[i * 3]! - lm[0]!, lm[i * 3 + 1]! - lm[1]!);
      let tipX = 0;
      let tipY = 0;
      let extended = 0;
      TIPS.forEach((tip, k) => {
        tipX += lm[tip * 3]!;
        tipY += lm[tip * 3 + 1]!;
        if (fromWrist(tip) > 1.15 * fromWrist(PIPS[k]!)) extended++;
      });
      return {
        handedness: h.handedness,
        gesture: h.gesture,
        score: h.score,
        landmarks: lm,
        x: x / PALM.length,
        y: y / PALM.length,
        size,
        tipX: tipX / TIPS.length,
        tipY: tipY / TIPS.length,
        open: extended >= 3,
      };
    });
    this.onResult?.(this.latest, entry.epoch);
  }
}
