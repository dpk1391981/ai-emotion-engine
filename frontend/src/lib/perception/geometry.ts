import type { BoundingBox, HeadPose } from "@/lib/protocol";

const RAD2DEG = 180 / Math.PI;

/**
 * Euler angles in degrees from MediaPipe's 4x4 facial transformation matrix
 * (column-major, the same layout as THREE.Matrix4.fromArray).
 * Scale is divided out, so a face nearer the camera gives the same angles.
 *
 * Conventions, from the subject's point of view:
 *   yaw   > 0  head turned to the subject's left
 *   pitch > 0  head tilted up
 *   roll  > 0  head tilted toward the subject's left shoulder
 * Only the sizes matter for signal quality; Phase 4 gaze-following uses the signs.
 */
export function headPoseFromMatrix(m: ArrayLike<number>): HeadPose | undefined {
  if (m.length < 16) return undefined;
  // Element (row r, column c) of a column-major matrix is m[c * 4 + r].
  const sx = Math.hypot(m[0]!, m[1]!, m[2]!);
  const sy = Math.hypot(m[4]!, m[5]!, m[6]!);
  const sz = Math.hypot(m[8]!, m[9]!, m[10]!);
  if (!sx || !sy || !sz) return undefined;
  const r00 = m[0]! / sx;
  const r10 = m[1]! / sx;
  const r20 = m[2]! / sx;
  const r21 = m[6]! / sy;
  const r22 = m[10]! / sz;

  const yaw = Math.asin(Math.max(-1, Math.min(1, -r20))) * RAD2DEG;
  const pitch = Math.atan2(r21, r22) * RAD2DEG;
  const roll = Math.atan2(r10, r00) * RAD2DEG;
  return { yaw, pitch, roll };
}

/** Tight box around the landmarks (stride 3: x, y, z), normalised 0..1. */
export function boundingBox(landmarks: Float32Array): BoundingBox | undefined {
  if (landmarks.length < 3) return undefined;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < landmarks.length; i += 3) {
    const x = landmarks[i]!;
    const y = landmarks[i + 1]!;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  return { x: minX, y: minY, w: maxX - minX, h: maxY - minY };
}

export const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
