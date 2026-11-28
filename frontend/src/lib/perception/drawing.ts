/**
 * Draws the landmark overlay on a canvas. Each layer is batched into a single path and a
 * single stroke, so drawing the full mesh costs well under 1 ms.
 */

export interface MeshConnections {
  tesselation: Uint16Array;
  contours: Uint16Array;
  irises: Uint16Array;
  hand: Uint16Array;
}

let cached: MeshConnections | null = null;

/** Loaded lazily, so the MediaPipe bundle stays off the main thread until the camera starts. */
export async function loadMeshConnections(): Promise<MeshConnections> {
  if (cached) return cached;
  const { FaceLandmarker, GestureRecognizer } = await import("@mediapipe/tasks-vision");
  const pack = (conns: { start: number; end: number }[]) => {
    const out = new Uint16Array(conns.length * 2);
    conns.forEach((c, i) => {
      out[i * 2] = c.start;
      out[i * 2 + 1] = c.end;
    });
    return out;
  };
  cached = {
    tesselation: pack(FaceLandmarker.FACE_LANDMARKS_TESSELATION),
    contours: pack(FaceLandmarker.FACE_LANDMARKS_CONTOURS),
    irises: pack([
      ...FaceLandmarker.FACE_LANDMARKS_LEFT_IRIS,
      ...FaceLandmarker.FACE_LANDMARKS_RIGHT_IRIS,
    ]),
    hand: pack(GestureRecognizer.HAND_CONNECTIONS),
  };
  return cached;
}

function strokeConnections(
  ctx: CanvasRenderingContext2D,
  lm: Float32Array,
  conns: Uint16Array,
  w: number,
  h: number,
) {
  const n = lm.length / 3;
  ctx.beginPath();
  for (let i = 0; i < conns.length; i += 2) {
    const a = conns[i]!;
    const b = conns[i + 1]!;
    if (a >= n || b >= n) continue;
    ctx.moveTo(lm[a * 3]! * w, lm[a * 3 + 1]! * h);
    ctx.lineTo(lm[b * 3]! * w, lm[b * 3 + 1]! * h);
  }
  ctx.stroke();
}

export interface OverlayOptions {
  mesh: boolean;
  contours: boolean;
}

export function drawFaceOverlay(
  ctx: CanvasRenderingContext2D,
  landmarks: Float32Array | null,
  conns: MeshConnections | null,
  opts: OverlayOptions,
) {
  const { width: w, height: h } = ctx.canvas;
  ctx.clearRect(0, 0, w, h);
  if (!landmarks || !conns) return;

  const scale = Math.max(1, w / 640);
  ctx.lineJoin = "round";
  if (opts.mesh) {
    ctx.strokeStyle = "rgba(125, 211, 252, 0.22)";
    ctx.lineWidth = 0.6 * scale;
    strokeConnections(ctx, landmarks, conns.tesselation, w, h);
  }
  if (opts.contours) {
    ctx.strokeStyle = "rgba(167, 139, 250, 0.9)";
    ctx.lineWidth = 1.4 * scale;
    strokeConnections(ctx, landmarks, conns.contours, w, h);
    ctx.strokeStyle = "rgba(52, 211, 153, 0.95)";
    strokeConnections(ctx, landmarks, conns.irises, w, h);
  }
}

/** Draws hand skeletons on top of the face overlay (call after drawFaceOverlay). */
export function drawHands(
  ctx: CanvasRenderingContext2D,
  hands: { landmarks: Float32Array; gesture: string }[],
  conns: MeshConnections | null,
) {
  if (!conns || hands.length === 0) return;
  const { width: w, height: h } = ctx.canvas;
  const scale = Math.max(1, w / 640);
  for (const hand of hands) {
    const recognised = hand.gesture !== "None";
    ctx.strokeStyle = recognised ? "rgba(251, 191, 36, 0.95)" : "rgba(244, 114, 182, 0.85)";
    ctx.lineWidth = 2 * scale;
    strokeConnections(ctx, hand.landmarks, conns.hand, w, h);
    ctx.fillStyle = "rgba(255, 255, 255, 0.9)";
    for (let i = 0; i < hand.landmarks.length; i += 3) {
      ctx.beginPath();
      ctx.arc(hand.landmarks[i]! * w, hand.landmarks[i + 1]! * h, 2.2 * scale, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}
