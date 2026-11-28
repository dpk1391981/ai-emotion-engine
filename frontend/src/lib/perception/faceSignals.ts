/**
 * Instant, on-screen mirror of the small face signals: blinks, eyebrow raises and where the
 * eyes look. The engine does the reading that matters (expression, gestures, eye-movement
 * events); this only shows them the moment they happen, from the face lane's own results.
 *
 * Everything is relative to the person's own resting face (slow averages learned while the
 * signal is at rest), so heavy lids, high brows or a camera above the screen do not count.
 */
import type { TrackedFace } from "./faceTracker";

export type GazeLabel = "at_you" | "away" | "down" | "none";

export interface FaceSignalsState {
  blinks: number;
  lastBlinkAt: number; // performance.now()
  eyesClosed: boolean;
  browRaise: number; // 0..1 above rest
  browRaisedAt: number;
  gaze: GazeLabel;
  gazeSince: number;
}

const EYE_DEG = 30;
const AWAY_DEG = 22;
const DOWN_DEG = 18;
const UP_DEG = 28; // looking up needs more: people tip their head back when they laugh

function pair(bs: Record<string, number>, base: string): number {
  return ((bs[`${base}Left`] ?? 0) + (bs[`${base}Right`] ?? 0)) / 2;
}

export class FaceSignals {
  readonly state: FaceSignalsState = {
    blinks: 0, lastBlinkAt: -1e9, eyesClosed: false, browRaise: 0, browRaisedAt: -1e9,
    gaze: "none", gazeSince: 0,
  };
  private last: TrackedFace | null = null;
  private lastT = 0;
  private closedSince = 0;
  private lidRest: number | null = null;
  private browRest: number | null = null;
  private baseH: number | null = null;
  private baseV: number | null = null;
  private rawGaze: GazeLabel = "none";
  private rawSince = 0;

  reset(): void {
    this.last = null;
    this.state.gaze = "none";
    this.state.eyesClosed = false;
  }

  /** Call with each new face result (cheap: a few dozen operations). */
  update(face: TrackedFace, now: number): void {
    if (face === this.last) return;
    this.last = face;
    const s = this.state;
    if (!face.present) {
      s.gaze = "none";
      s.eyesClosed = false;
      this.closedSince = 0;
      return;
    }
    const dt = this.lastT ? Math.min(1, Math.max(0, (now - this.lastT) / 1000)) : 0;
    this.lastT = now;
    const bs = face.blendshapes;
    const ease = (tau: number) => (dt ? 1 - Math.exp(-dt / tau) : 1);

    // ---- blinks: both lids well below their resting position, briefly
    const lid = Math.min(bs.eyeBlinkLeft ?? 0, bs.eyeBlinkRight ?? 0);
    this.lidRest ??= lid;
    const closed = lid > Math.max(0.45, this.lidRest + 0.3);
    if (!closed) this.lidRest += (Math.min(lid, 0.4) - this.lidRest) * ease(8);
    if (closed && !this.closedSince) this.closedSince = now;
    if (!closed && this.closedSince) {
      const held = now - this.closedSince;
      if (held >= 30 && held <= 600) {
        s.blinks++;
        s.lastBlinkAt = now;
      }
      this.closedSince = 0;
    }
    s.eyesClosed = closed && now - this.closedSince > 600;

    // ---- eyebrows: raised above their resting height
    const brow = (pair(bs, "browOuterUp") + (bs.browInnerUp ?? 0)) / 2;
    this.browRest ??= brow;
    s.browRaise = Math.max(0, Math.min(1, (brow - this.browRest) / 0.35));
    // Slow, both ways (a smile or frown dips the brows; learning that fast would make the
    // relaxed brows read as "raised" afterwards); slower still while clearly raised.
    this.browRest += (brow - this.browRest) * ease(s.browRaise >= 0.45 ? 60 : 20);
    if (s.browRaise >= 0.45) s.browRaisedAt = now;

    // ---- where the eyes look: head angle + eye-in-head angle, against the usual direction
    const hp = face.headPose;
    if (!hp) return;
    // + = toward the person's own left, the same sign as head yaw
    const eyeH = ((bs.eyeLookOutLeft ?? 0) + (bs.eyeLookInRight ?? 0) - (bs.eyeLookInLeft ?? 0) - (bs.eyeLookOutRight ?? 0)) / 2;
    const h = hp.yaw + EYE_DEG * eyeH;
    const v = hp.pitch + EYE_DEG * (pair(bs, "eyeLookUp") - pair(bs, "eyeLookDown"));
    this.baseH ??= h;
    this.baseV ??= v;
    const dh = h - this.baseH;
    const dv = v - this.baseV;
    const raw: GazeLabel = Math.abs(dh) > AWAY_DEG || dv > UP_DEG ? "away" : dv < -DOWN_DEG ? "down" : "at_you";
    if (raw === "at_you") {
      const a = ease(20);
      this.baseH += dh * a;
      this.baseV += dv * a;
    }
    if (raw !== this.rawGaze) {
      this.rawGaze = raw;
      this.rawSince = now;
    }
    const need = raw === "away" ? 900 : raw === "down" ? 1500 : 250;
    if (raw !== s.gaze && now - this.rawSince >= need) {
      s.gaze = raw;
      s.gazeSince = now;
    }
  }
}
