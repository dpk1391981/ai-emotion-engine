/**
 * Body language for the 3D avatar, as plain numbers (no three.js here, so it is easy to test).
 *
 * Arms are described side-independently and mirrored when applied:
 *   raise  upper arm in the frontal plane: -1.25 hangs down, 0 is the T-pose, +1.2 is up
 *   fwd    upper arm swung forward
 *   twist  upper arm roll (turns the palm)
 *   bend   elbow flexion (forearm forward)
 *   lift   forearm up/out in the frontal plane (negative: across the body)
 *   roll   forearm roll before the lift (swings the forearm outward, palm up: shrug)
 *   palm   hand roll about the forearm (turns the palm toward the viewer: wave)
 *   wrist  hand bend
 *   curl   finger curl 0..1 (1 = fist)
 *   thumb  1 = thumb sticks out (thumbs up); negative tucks it in alongside the hand (namaste)
 */

export interface ArmPose {
  raise: number;
  fwd: number;
  twist: number;
  bend: number;
  lift: number;
  roll: number;
  palm: number;
  wrist: number;
  curl: number;
  thumb: number;
}

/**
 * A hand placed directly (inverse kinematics) instead of by joint angles, in the body's own
 * frame, so it bows and turns with the chest. Side-independent: x points outward (away from
 * the body's midline), y up, z forward (toward the viewer). Mirrored for the left hand.
 */
export interface HandGoal {
  w: number; // 0..1: how much the goal overrides the arm angles
  x: number; y: number; z: number; // the wrist, measured from that side's shoulder joint (m)
  px: number; py: number; pz: number; // which way the elbow points
  fx: number; fy: number; fz: number; // where the fingers point
  nx: number; ny: number; nz: number; // which way the palm faces
}

export interface BodyPose {
  r: ArmPose; // the avatar's right arm (on the left of the screen)
  l: ArmPose;
  head: [number, number, number]; // x: down, y: turn, z: tilt (radians)
  spine: [number, number, number]; // x: lean forward, y: turn, z: side lean
  shoulders: number; // 1 = shrugged up
  bounce: number; // vertical body offset (m)
  /** 0..1: hands turned upright, palms facing each other (namaste), whatever the arms do. */
  palmsTogether?: number;
  /** Namaste: half the gap between the wrists (m); wide while folding, 0.012 pressed together. */
  palmsGap?: number;
  ikR?: HandGoal;
  ikL?: HandGoal;
  /** Whole-body turn about the vertical axis (radians, from the hips): "turn around". Applied
   *  as is, never smoothed or blended, so a full turn (2π) ends where it began instead of
   *  unwinding backwards. */
  turn?: number;
}

export const REST_ARM: ArmPose = { raise: -1.22, fwd: 0.12, twist: 0, bend: 0.3, lift: 0, roll: 0, palm: 0, wrist: 0, curl: 0.25, thumb: 0 };

/** A fresh rest pose. Each arm is its own object: sharing one would tie the arms together. */
export function restPose(): BodyPose {
  return { r: { ...REST_ARM }, l: { ...REST_ARM }, head: [0, 0, 0], spine: [0, 0, 0], shoulders: 0, bounce: 0 };
}
export const REST: Readonly<BodyPose> = restPose();

/** Actions the engine can ask for (ai.action). */
export type BodyAction =
  | "wave" | "nod" | "head_shake" | "tilt" | "thumbs_up" | "listen"
  | "celebrate" | "shrug" | "clap" | "comfort" | "calm_down" | "open_arms" | "think"
  | "laugh" | "handshake" | "namaste" | "eyebrow_flash" | "wink"
  // performances on request ("dance!", "turn around", "salute")
  | "dance" | "spin" | "bow" | "salute" | "flex" | "flying_kiss";

/** Performances asked for by the user: small reactions (a nod) must not cut them off. */
export const PERFORMANCES: ReadonlySet<string> = new Set(["dance", "spin", "bow", "salute", "flex", "namaste", "handshake", "flying_kiss"]);

/** A flying kiss: how puckered his lips are at `el` seconds into it (0..1). */
export function kissAt(el: number): number {
  const s = (x: number) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };
  return s((el - 0.25) / 0.25) * (1 - s((el - 1.0) / 0.25));
}

// Hand roll that shows the palm to the viewer, and forearm roll for palms-up (radians).
export const PALM_FORWARD = -1.5;
export const ROLL_PALM_UP = 1.4;

type Partial2<T> = { [K in keyof T]?: T[K] extends object ? Partial<T[K]> : T[K] };
export type PoseDelta = Partial2<BodyPose>;

const sin = (el: number, hz: number, phase = 0) => Math.sin(el * 2 * Math.PI * hz + phase);

/** The pose an action asks for at `el` seconds into it (before blending with the rest pose). */
export function actionPose(action: string, el: number): PoseDelta {
  switch (action) {
    case "wave": { // "Hi!": the hand comes up beside the head, palm to you, and waves
      const waving = el > 0.3 ? sin(el - 0.3, 2.4) : 0; // side to side, about 3 times
      return {
        // Joint angles close to the goal below, so rising and lowering bend the elbow
        // naturally instead of swinging a straight arm out to the side.
        r: { raise: -0.5, fwd: 0.35, twist: 0, bend: 0.35, lift: 1.95, palm: PALM_FORWARD, wrist: 0, curl: 0.05, thumb: 0.15 },
        ikR: {
          // Beside the head, a little in front. (The forearm is ~25 cm: a wrist much higher than
          // this would force the elbow up to shoulder height, a stiff "hail" instead of a wave.)
          w: 1, x: 0.18 + 0.06 * waving, y: 0.12, z: 0.12,
          px: 0.6, py: -1, pz: 0.2, // elbow down and out
          fx: 0.35 * waving, fy: 1, fz: 0.08, // fingers up, the hand rocking with the wave
          nx: -0.15, ny: 0, nz: 1, // palm toward you
        },
        head: [0, 0, 0.09],
        spine: [0, 0, -0.03],
      };
    }
    case "thumbs_up":
      return {
        r: { raise: -0.75, fwd: 0.55, twist: 0, bend: 0.5, lift: 1.65, wrist: 0, curl: 1, thumb: 1 },
        head: [0, 0, 0.08],
        bounce: 0.006 * sin(el, 3),
      };
    case "celebrate":
      return {
        r: { raise: 0.95 + 0.12 * sin(el, 2.6), fwd: 0.15, bend: 0.2, lift: 0.2, curl: 0.7 },
        l: { raise: 0.95 + 0.12 * sin(el, 2.6, 0.4), fwd: 0.15, bend: 0.2, lift: 0.2, curl: 0.7 },
        head: [-0.12, 0, 0.05 * sin(el, 1.3)],
        spine: [-0.05, 0, 0],
        bounce: 0.015 * Math.abs(sin(el, 2.6)),
      };
    case "shrug":
      return {
        r: { raise: -1.15, fwd: 0.2, twist: 0, bend: 1.25, lift: 0.85, roll: ROLL_PALM_UP, curl: 0.1 },
        l: { raise: -1.15, fwd: 0.2, twist: 0, bend: 1.25, lift: 0.85, roll: ROLL_PALM_UP, curl: 0.1 },
        head: [0, 0, 0.16],
        shoulders: 1,
      };
    case "clap": {
      const c = 0.5 + 0.5 * sin(el, 3.2);
      return {
        r: { raise: -0.95, fwd: 0.85, bend: 1.2, lift: -0.15 - 0.35 * c, curl: 0.05 },
        l: { raise: -0.95, fwd: 0.85, bend: 1.2, lift: -0.15 - 0.35 * c, curl: 0.05 },
        head: [-0.04, 0, 0],
        bounce: 0.006 * c,
      };
    }
    case "comfort": // a hand on the heart: "I'm here for you"
      return {
        r: { raise: -0.95, fwd: 0.6, twist: 0.9, bend: 2.2, lift: -0.55, curl: 0.15 },
        head: [0.08, 0, 0.14],
        spine: [0.04, 0, 0],
      };
    case "calm_down": // palms down, a gentle "easy, easy"
      return {
        r: { raise: -1.05, fwd: 0.7, twist: 0.9, bend: 1.2 + 0.15 * sin(el, 1.4), lift: 0, curl: 0 },
        l: { raise: -1.05, fwd: 0.7, twist: 0.9, bend: 1.2 + 0.15 * sin(el, 1.4), lift: 0, curl: 0 },
        head: [0.05, 0, 0.06],
      };
    case "open_arms":
      return {
        r: { raise: -0.8, fwd: 0.45, twist: 0.5, bend: 0.4, lift: 0.25, curl: 0.05 },
        l: { raise: -0.8, fwd: 0.45, twist: 0.5, bend: 0.4, lift: 0.25, curl: 0.05 },
        head: [-0.05, 0, 0],
      };
    case "think": // hand to the chin, "hmm"
      return {
        // The upper-arm roll turns the elbow so the forearm rises toward the face.
        r: { raise: -1.15, fwd: 0.75, twist: 1.15, bend: 2.65, lift: -0.3, curl: 0.6 },
        head: [0.04, 0.08, 0.12],
      };
    case "laugh": { // head back, shoulders shaking, a hand on the belly
      const h = Math.abs(sin(el, 4.2));
      return {
        r: { raise: -1.0, fwd: 0.55, twist: 0.7, bend: 1.75, lift: -0.35, curl: 0.35 },
        head: [-0.16 + 0.07 * h, 0.05 * sin(el, 0.7), 0.1],
        spine: [-0.05 + 0.04 * h, 0, 0.02],
        shoulders: 0.45 * h,
        bounce: 0.012 * h,
      };
    }
    case "namaste": { // the hands rise apart, fold together at the heart, a slow bow, unfold
      const smooth = (x: number) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };
      // Together for most of it: the palms meet by ~0.45 s and part only at the very end.
      const fold = smooth((el - 0.15) / 0.3) * (1 - smooth((el - 1.75) / 0.25));
      const bow = smooth((el - 0.65) / 0.4) * (1 - smooth((el - 1.45) / 0.4));
      // Fingers a touch past straight (this model's resting fingers are curved, which with the
      // palms facing made them bend into each other and cross); found by rendering variants.
      const arm = { raise: -1.08, fwd: 0.5, twist: 0.4, bend: 2.38, lift: -0.5, palm: -1.55, wrist: 0.72, curl: -0.12, thumb: -1.9 };
      return {
        r: arm, l: { ...arm },
        head: [0.05 + 0.22 * bow, 0, 0], spine: [0.03 + 0.12 * bow, 0, 0],
        palmsTogether: 1, palmsGap: 0.02 + 0.035 * (1 - fold), // 0.02: the palm surfaces just touch
      };
    }
    case "handshake": { // reach out toward you, hand open and upright (thumb up), a gentle shake
      const pump = el > 0.7 && el < 2.2 ? sin(el - 0.7, 2.2) : 0;
      return {
        // Joint angles close to the goal: the arm swings forward from the shoulder (with the arm
        // down, "twist" is what brings it forward), so the hand travels out in front, not by the hip.
        r: { raise: -1.15, fwd: 0.2, twist: 0.75, bend: 0.3, lift: 0, palm: 0, wrist: 0, curl: 0.12, thumb: 0.75 },
        ikR: {
          // Out toward you at lower-chest height (seen from the camera, a hand this close looks
          // lower than it is, so it is held a little high).
          w: 1, x: -0.04, y: -0.13 + 0.035 * pump, z: 0.44,
          px: 0.7, py: -1, pz: 0.15, // elbow down and a little out: the whole arm reaches
          fx: -0.12, fy: -0.1 + 0.12 * pump, fz: 1, // fingers toward you
          nx: -1, ny: 0.1, nz: 0, // palm facing his other hand: thumb up
        },
        head: [0.08, 0, 0.06],
        spine: [0.07, 0.05, 0],
      };
    }
    case "dance": { // bhangra: elbows out at shoulder height, hands up by the head, bouncing
      // 120 beats a minute, in three phases: arms rise into bhangra position with shoulder
      // bounces; then the arms pump in turn (one hand up, the other down on each beat) as the
      // chest twists; then both hands twist "screw in the light bulb", shoulders still bouncing.
      // Hands are placed by inverse kinematics (checked in renders: with joint angles alone the
      // arms went straight up, a "hands up" rather than a dance).
      const beat = 2; // beats per second
      const hop = Math.abs(sin(el, beat / 2)); // one bump per beat
      const pump = el > 1.6 && el < 3.6 ? sin(el - 1.6, beat / 2) : 0; // ±1, swaps every beat
      const twist = el >= 3.6 ? sin(el - 3.6, beat) : 0;
      const goal = (side: 1 | -1): HandGoal => ({
        w: 1,
        x: 0.27 + 0.02 * hop, y: 0.26 + 0.09 * side * pump + 0.03 * hop, z: 0.1,
        px: 1, py: -0.35, pz: 0.1, // elbows out to the sides
        fx: 0.15, fy: 1, fz: 0.1, // fingers up
        nx: 0.75 * twist * side, ny: 0, nz: 1, // palm to you, twisting on the beat
      });
      const arm: Partial<ArmPose> = { raise: 0.1, fwd: 0.2, twist: 0, bend: 1.4, lift: 1.3, palm: PALM_FORWARD, wrist: 0, curl: el >= 3.6 ? 0.08 : 0.25, thumb: 0.3 };
      return {
        r: arm, l: { ...arm }, ikR: goal(1), ikL: goal(-1),
        head: [-0.05 + 0.07 * hop, 0.12 * sin(el, beat / 2), 0.08 * sin(el, beat / 2, 0.6)],
        spine: [-0.04, 0.14 * sin(el, beat / 2), 0.05 * sin(el, beat / 2)],
        shoulders: 0.75 * hop,
        bounce: 0.024 * hop,
      };
    }
    case "spin": { // turn around once: a smooth 360°, eased in and out, arms a little out
      const smooth = (x: number) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };
      const p = smooth((el - 0.2) / 1.8);
      const swing = Math.sin(Math.PI * p);
      return {
        turn: 2 * Math.PI * p,
        r: { raise: -0.9 - 0.15 * swing, fwd: 0.15, bend: 0.5, lift: 0.3 * swing, curl: 0.3 },
        l: { raise: -0.9 - 0.15 * swing, fwd: 0.15, bend: 0.5, lift: 0.3 * swing, curl: 0.3 },
        head: [-0.04, 0, 0.05 * swing],
        bounce: 0.01 * swing,
      };
    }
    case "bow": { // a respectful bow from the waist, a hand on the heart
      const smooth = (x: number) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };
      const b = smooth((el - 0.2) / 0.5) * (1 - smooth((el - 1.4) / 0.5));
      return {
        r: { raise: -0.95, fwd: 0.6, twist: 0.9, bend: 2.2, lift: -0.55, curl: 0.15 },
        head: [0.12 + 0.25 * b, 0, 0],
        spine: [0.06 + 0.32 * b, 0, 0],
      };
    }
    case "salute": { // right hand to the brow, crisp, held a moment
      const smooth = (x: number) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };
      const snap = smooth((el - 0.1) / 0.35);
      return {
        r: { raise: -0.35, fwd: 0.3, twist: 0, bend: 1.6, lift: 1.4, palm: -0.5, wrist: 0, curl: 0, thumb: -0.3 },
        ikR: {
          // The wrist out beside the head, so the flat hand slopes up to the edge of the brow
          // (a render showed the hand over the eye when the wrist sat in front of the face).
          // (Renders: with the wrist in front of the face the hand covered the eye; with it out
          // beside the head it read as "hi". Here the forearm slopes up so the fingertips land
          // on the temple.)
          w: snap, x: 0.02, y: 0.17, z: 0.12,
          px: 1, py: -0.15, pz: 0.2, // the elbow out to the side, at shoulder height
          fx: -0.65, fy: 0.75, fz: 0.05, // fingertips up and in, to the temple
          nx: 0.05, ny: -0.6, nz: 0.8, // palm forward and down
        },
        head: [-0.04, 0, 0],
        spine: [-0.02, 0, 0],
      };
    }
    case "flex": { // "strong!": both arms up, elbows bent, fists, a proud little bounce
      const pulse = Math.abs(sin(el, 1.6));
      return {
        r: { raise: 0.05 + 0.08 * pulse, fwd: 0.15, twist: 0.2, bend: 1.9 + 0.2 * pulse, lift: 1.3, curl: 1, thumb: -0.4 },
        l: { raise: 0.05 + 0.08 * pulse, fwd: 0.15, twist: 0.2, bend: 1.9 + 0.2 * pulse, lift: 1.3, curl: 1, thumb: -0.4 },
        head: [-0.08, 0, 0.06 * sin(el, 0.8)],
        spine: [-0.06, 0, 0],
        shoulders: 0.3 * pulse,
        bounce: 0.008 * pulse,
      };
    }
    case "flying_kiss": { // fingers to the lips (a pucker), then the kiss is sent to you
      const smooth = (x: number) => { const c = Math.min(1, Math.max(0, x)); return c * c * (3 - 2 * c); };
      const send = smooth((el - 1.0) / 0.55); // 0 at the lips … 1 sent out toward you
      return {
        r: { raise: -0.85, fwd: 0.6, twist: 0.6, bend: 2.3 - 1.3 * send, lift: -0.2 + 0.5 * send, palm: -0.4, wrist: 0, curl: 0.75 - 0.7 * send, thumb: -0.2 + 0.4 * send },
        ikR: {
          // Fingertips at the lips (the wrist just below and in front), then out to you.
          // (Bunched fingertips on the lips: a render with the hand higher and open covered the
          // nose, an "oops" rather than a kiss.)
          w: smooth(el / 0.4), x: -0.11 + 0.19 * send, y: 0.05 + 0.02 * send, z: 0.2 + 0.24 * send,
          px: 0.6, py: -1, pz: 0, // the elbow down and a little out
          fx: -0.35 + 0.35 * send, fy: 1 - 0.8 * send, fz: 0.25 + 0.75 * send, // fingers up to the lips, then toward you
          nx: 0, ny: 0.95 * send, nz: -1 + 1.3 * send, // the palm faces the lips, then opens upward (the kiss "sent")
        },
        head: [0.03 - 0.06 * send, 0, 0.06 + 0.06 * send],
        spine: [0.02 + 0.03 * send, 0.04, 0],
      };
    }
    case "eyebrow_flash": // the head lifts a touch with the brows
      return { head: [-0.07 * Math.sin(Math.min(1, el / 0.9) * Math.PI), 0, 0.03] };
    case "wink": // a small, playful head tilt toward the winking eye
      return { head: [0.03, 0, -0.1 * Math.sin(Math.min(1, el / 0.9) * Math.PI)] };
    case "nod":
      return { head: [0.2 * Math.max(0, sin(el, 2.4)), 0, 0] };
    case "listen":
      return { head: [0.09 * Math.max(0, sin(el, 1.6)), 0, 0.05] };
    case "head_shake":
      return { head: [0, 0.28 * sin(el, 2.8), 0] };
    case "tilt":
      return { head: [0, 0, 0.24], spine: [0, 0, -0.03] };
    default:
      return {};
  }
}

/** Arms that an action uses (so idle and talking gestures leave them alone). */
export function armsUsed(action: string): { r: boolean; l: boolean } {
  const both = ["celebrate", "shrug", "clap", "calm_down", "open_arms", "namaste", "dance", "spin", "flex"];
  const right = ["wave", "thumbs_up", "comfort", "think", "laugh", "handshake", "bow", "salute", "flying_kiss"];
  return { r: both.includes(action) || right.includes(action), l: both.includes(action) };
}

const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

function blendArm(base: ArmPose, d: Partial<ArmPose> | undefined, w: number): ArmPose {
  if (!d || w <= 0) return base;
  const out = { ...base };
  for (const k of Object.keys(d) as (keyof ArmPose)[]) out[k] = lerp(base[k], d[k]!, w);
  return out;
}

function blendGoal(base: HandGoal | undefined, d: HandGoal | undefined, w: number): HandGoal | undefined {
  if (!d || w <= 0) return base;
  const b = base ?? { ...d, w: 0 }; // a goal appearing fades in from where it will be
  const out = { ...b };
  for (const k of Object.keys(d) as (keyof HandGoal)[]) out[k] = lerp(b[k], d[k], w);
  return out;
}

/** base + weight × (delta − base), per field. */
export function blend(base: BodyPose, d: PoseDelta, w: number): BodyPose {
  if (w <= 0) return base;
  const v3 = (a: [number, number, number], b?: [number, number, number]) =>
    b ? ([lerp(a[0], b[0], w), lerp(a[1], b[1], w), lerp(a[2], b[2], w)] as [number, number, number]) : a;
  return {
    r: blendArm(base.r, d.r, w),
    l: blendArm(base.l, d.l, w),
    head: v3(base.head, d.head as [number, number, number] | undefined),
    spine: v3(base.spine, d.spine as [number, number, number] | undefined),
    shoulders: d.shoulders === undefined ? base.shoulders : lerp(base.shoulders, d.shoulders, w),
    bounce: d.bounce === undefined ? base.bounce : lerp(base.bounce, d.bounce, w),
    palmsTogether: lerp(base.palmsTogether ?? 0, d.palmsTogether ?? base.palmsTogether ?? 0, w),
    palmsGap: d.palmsGap ?? base.palmsGap,
    ikR: blendGoal(base.ikR, d.ikR as HandGoal | undefined, w),
    ikL: blendGoal(base.ikL, d.ikL as HandGoal | undefined, w),
    turn: d.turn ?? base.turn, // never weighted (see BodyPose.turn)
  };
}

/** Smooth in/out envelope over an action's life (p = 0..1). */
export function envelope(p: number, attack = 0.15, release = 0.2): number {
  if (p <= 0 || p >= 1) return 0;
  const s = (x: number) => x * x * (3 - 2 * x);
  return Math.min(s(Math.min(1, p / attack)), s(Math.min(1, (1 - p) / release)));
}
