/** Messages between the main thread and a vision Web Worker. */

export type Delegate = "GPU" | "CPU";

/** Which MediaPipe task a worker instance runs. Each task gets its own worker and GPU context. */
export type VisionTask = "face" | "gesture" | "pose";

export type ToWorker =
  | { type: "init"; task: VisionTask; wasmPath: string; modelPath: string; preferGpu: boolean }
  | { type: "frame"; bitmap: ImageBitmap; ts: number }
  | { type: "crops"; hz: number } // face snapshots for the emotion CNN (0 = off)
  | { type: "dispose" };

export interface WorkerHand {
  /** 21 × (x, y, z), normalised. */
  landmarks: Float32Array;
  handedness: string;
  gesture: string;
  score: number;
}

export type FaceResult = {
  type: "result";
  ts: number;
  inferenceMs: number;
  /** 478 × (x, y, z), normalised. null when no face was found. */
  landmarks: Float32Array | null;
  /** Blendshape names, sent once; afterwards only scores are sent. */
  blendshapeNames: string[] | null;
  blendshapeScores: Float32Array | null;
  /** 4x4 column-major facial transformation matrix. */
  matrix: Float32Array | null;
};

export type HandsResult = {
  type: "hands";
  ts: number;
  inferenceMs: number;
  hands: WorkerHand[];
};

export type PoseResult = {
  type: "pose";
  ts: number;
  inferenceMs: number;
  /** 33 × (x, y, z, visibility), normalised. null when no body was found. */
  points: Float32Array | null;
};

export type FromWorker =
  | { type: "ready"; delegate: Delegate; loadMs: number }
  | { type: "crop"; ts: number; jpeg: ArrayBuffer } // upright 224x224 face snapshot
  | { type: "error"; message: string; fatal: boolean }
  | FaceResult
  | HandsResult
  | PoseResult;
