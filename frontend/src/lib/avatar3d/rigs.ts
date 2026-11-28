/**
 * Rig adapters: one animation loop drives different 3D humans.
 *
 *   ArkitHumanRig  a realistic glTF human (MakeHuman/MPFB style skeleton, A-pose) with the 52
 *                  ARKit face shapes and 15 visemes: fine, muscle-level expressions.
 *   VrmRig         a VRM character (VRoid): expressions happy/sad/relaxed/surprised + a/i/u/e/o.
 *
 * Body poses (poses.ts) are written for a T-pose with world-aligned joint rotations (VRM's
 * "normalized" rig). The ARKit rig converts them to its own skeleton: each bone's T-pose
 * orientation is derived from its rest direction, joint rotations accumulate down the chain
 * in world space, and the local rotation is solved from the parent's target.
 */
import * as THREE from "three";
import type { VRM, VRMHumanBoneName } from "@pixiv/three-vrm";
import type { MouthShape } from "@/lib/expression/voice";
import type { FaceParams } from "@/lib/protocol";
import type { ArmPose, BodyPose, HandGoal } from "./poses";

const Y_AXIS = new THREE.Vector3(0, 1, 0);

export interface FaceFrame {
  face: FaceParams | null;
  awake: boolean;
  blink: number; // 0..1 from the blink timer
  shape: MouthShape | null; // lip shape from the voice audio
  gazeX: number;
  gazeY: number;
  t: number;
  /** 0..1: one eye closed in a wink (his left eye), with a half smile on that side. */
  wink?: number;
  /** 0..1: lips puckered for a kiss (a flying kiss). */
  kiss?: number;
}

export interface AvatarRig {
  readonly root: THREE.Object3D;
  readonly headY: number;
  readonly hipsY: number;
  /** Top of the head (hair), for framing. */
  readonly topY: number;
  /** Realistic humans are framed as a portrait (chest up), widening for big gestures. */
  readonly portrait: boolean;
  applyPose(p: BodyPose, gazeX: number): void;
  applyFace(f: FaceFrame, dt: number): void;
  update(dt: number): void;
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const follow = (cur: number, target: number, dt: number, tau: number) =>
  cur + (target - cur) * (1 - Math.exp(-dt / tau));

type Setter = (bone: VRMHumanBoneName, x: number, y: number, z: number) => void;

const FINGERS = ["Index", "Middle", "Ring", "Little"] as const;
const OVERDRIVE: Record<string, number> = {
  mouthSmileLeft: 1.9, mouthSmileRight: 1.9, browOuterUpLeft: 1.6, browOuterUpRight: 1.6, browInnerUp: 1.5, cheekSquintLeft: 1.4, cheekSquintRight: 1.4,
};
// Palms pressed flat, fingers together and up, thumbs resting toward the chest. (The roll that
// stands the fingers up leaves this skeleton's palms facing OUT: the backs of the hands met and
// the thumbs pointed at the viewer, a mirrored namaste that only looked right from the front.
// A half turn about the fingers' axis fixes it; checked from the front and both sides.)
const PALM_TURN = 0; // about the vertical, after that half turn: palms face each other squarely
const PALM_TILT = -0.04; // about the forward axis: fingers straight up, tips meeting (found by rendering variants)
// Where the wrists meet for a namaste, from the chest bone: [half the gap, up, forward] (m).
// Close to the sternum (the hands had floated a forearm's length out, like an offering).
const NAMASTE_TARGET: [number, number, number] = [0.02, -0.05, 0.155];
// The elbows of a namaste: down, a little out and back (body space, x outward).
const NAMASTE_POLE: [number, number, number] = [0.3, -1, -0.25];
// The palm's normal in the T-pose (normalized space): this skeleton's hands face down.
const PALM_REST_Y = -1;
// Namaste hand orientation (right hand; the left is mirrored), as an euler in normalized space.
const PALM_EULER: [number, number, number] = [0, 0, -Math.PI / 2];
const PHALANX = ["Proximal", "Intermediate", "Distal"] as const;
// Namaste: how far each finger turns toward the middle finger (radians, right hand).
const FINGER_CLOSE: Record<string, number> = { Index: -0.14, Middle: 0, Ring: 0.12, Little: 0.26 };

/** Writes a body pose as normalized (world-aligned, T-pose relative) joint rotations. */
function writePose(set: Setter, p: BodyPose, gazeX: number) {
  for (const side of ["right", "left"] as const) {
    const a: ArmPose = side === "right" ? p.r : p.l;
    // Mirroring left from right: rotations about y and z change sign, about x (roll) don't.
    const s = side === "right" ? 1 : -1;
    set(`${side}UpperArm`, a.twist, a.fwd * s, a.raise * s);
    set(`${side}LowerArm`, a.roll, a.bend * s, a.lift * s);
    set(`${side}Hand`, a.palm, 0, a.wrist * s);
    // Namaste: the fingers close together, straight, instead of fanning out as they rest
    // (a user's screenshot showed them splayed in a V). Each finger turns toward the middle one
    // in the palm's plane (about the palm normal, y in this frame).
    const together = p.palmsTogether ?? 0;
    for (const fng of FINGERS) {
      PHALANX.forEach((ph, i) => {
        const close = i === 0 ? together * (FINGER_CLOSE[fng] ?? 0) * s : 0;
        set(`${side}${fng}${ph}` as VRMHumanBoneName, 0, close, -a.curl * s * (i === 0 ? 1.1 : 1.3));
      });
    }
    // thumb < 0: tucked alongside the hand (namaste), independent of the finger curl
    const thumbCurl = a.thumb < 0 ? -a.thumb : a.curl * (1 - a.thumb);
    set(`${side}ThumbProximal` as VRMHumanBoneName, 0, -thumbCurl * s * 0.6, 0);
    set(`${side}ThumbDistal` as VRMHumanBoneName, 0, -thumbCurl * s * 0.8, 0);
    set(`${side}Shoulder`, 0, 0, p.shoulders * 0.18 * s);
  }
  set("spine", p.spine[0] * 0.5, p.spine[1] * 0.5, p.spine[2] * 0.5);
  set("chest", p.spine[0] * 0.5, p.spine[1] * 0.5, p.spine[2] * 0.5);
  set("neck", p.head[0] * 0.4, p.head[1] * 0.4, p.head[2] * 0.4);
  // Gaze pulls the head a little toward where the eyes look.
  set("head", p.head[0] * 0.6, p.head[1] * 0.6 + gazeX * 0.18, p.head[2] * 0.6);
}

// ======================================================================== ARKit human

/** VRM humanoid bone -> MakeHuman / Mixamo-style bone name. */
function arkitBoneName(b: string): string | null {
  const fixed: Record<string, string> = {
    hips: "Hips", spine: "Spine", chest: "Spine1", upperChest: "Spine2", neck: "Neck", head: "Head",
  };
  if (fixed[b]) return fixed[b]!;
  const m = /^(right|left)(.+)$/.exec(b);
  if (!m) return null;
  const S = m[1] === "right" ? "Right" : "Left";
  const part = m[2]!;
  const arm: Record<string, string> = { Shoulder: "Shoulder", UpperArm: "Arm", LowerArm: "ForeArm", Hand: "Hand" };
  if (arm[part]) return S + arm[part];
  const f = /^(Thumb|Index|Middle|Ring|Little)(Metacarpal|Proximal|Intermediate|Distal)$/.exec(part);
  if (!f) return null;
  const finger = f[1] === "Little" ? "Pinky" : f[1]!;
  const n = f[1] === "Thumb"
    ? { Metacarpal: 1, Proximal: 2, Distal: 3, Intermediate: 2 }[f[2]!]
    : { Proximal: 1, Intermediate: 2, Distal: 3, Metacarpal: 1 }[f[2]!];
  return `${S}Hand${finger}${n}`;
}

interface RigBone {
  node: THREE.Object3D;
  parent: RigBone | null; // nearest animated ancestor
  parentRestWorld: THREE.Quaternion; // world rotation of node.parent at rest (if not animated)
  tWorld: THREE.Quaternion; // this bone's world rotation in a T-pose
  restPos: THREE.Vector3;
  norm: THREE.Quaternion; // normalized rotation for this frame
  world: THREE.Quaternion; // scratch: target world rotation
  acc: THREE.Quaternion; // scratch: accumulated normalized rotation
}

const VRM_BONES: VRMHumanBoneName[] = [
  "hips", "spine", "chest", "upperChest", "neck", "head",
  ...(["right", "left"] as const).flatMap((s) => [
    `${s}Shoulder`, `${s}UpperArm`, `${s}LowerArm`, `${s}Hand`,
    ...(["Thumb", "Index", "Middle", "Ring", "Little"] as const).flatMap((f) =>
      (f === "Thumb" ? ["Metacarpal", "Proximal", "Distal"] : ["Proximal", "Intermediate", "Distal"]).map((p) => `${s}${f}${p}`),
    ),
  ]),
] as VRMHumanBoneName[];

export class ArkitHumanRig implements AvatarRig {
  readonly portrait = true;
  /** Teeth that follow the jaw (see humanLook.ts). */
  mouth: { setJaw(open: number): void } | null = null;
  readonly topY: number;
  readonly headY: number;
  readonly hipsY: number;
  private bones = new Map<string, RigBone>();
  private order: RigBone[] = [];
  private morphs = new Map<string, { mesh: THREE.Mesh; i: number }[]>();
  private values = new Map<string, number>();
  private euler = new THREE.Euler();
  private turnQ = new THREE.Quaternion();
  private rHand: RigBone | undefined;
  private lHand: RigBone | undefined;
  // Upright hand, palm facing the body's midline, relative to the T-pose (normalized space).
  private palmR = new THREE.Quaternion();
  private palmL = new THREE.Quaternion();
  private armLen = { right: [0.28, 0.25], left: [0.28, 0.25] } as Record<"right" | "left", [number, number]>;
  /** Where each wrist was (from the shoulder, body frame) when its hand goal began. */
  private pathStart: Record<"right" | "left", THREE.Vector3 | null> = { right: null, left: null };

  constructor(readonly root: THREE.Object3D) {
    root.updateMatrixWorld(true);
    const byNode = new Map<THREE.Object3D, RigBone>();
    for (const vb of VRM_BONES) {
      const name = arkitBoneName(vb);
      const node = name ? root.getObjectByName(name) : undefined;
      if (!node) continue;
      const rb: RigBone = {
        node, parent: null,
        parentRestWorld: node.parent ? node.parent.getWorldQuaternion(new THREE.Quaternion()) : new THREE.Quaternion(),
        tWorld: node.getWorldQuaternion(new THREE.Quaternion()),
        restPos: node.position.clone(),
        norm: new THREE.Quaternion(), world: new THREE.Quaternion(), acc: new THREE.Quaternion(),
      };
      this.bones.set(vb, rb);
      byNode.set(node, rb);
    }
    // Nearest animated ancestor; processing order = depth.
    const depth = (o: THREE.Object3D) => { let d = 0; for (let p = o.parent; p; p = p.parent) d++; return d; };
    for (const rb of this.bones.values()) {
      for (let p = rb.node.parent; p; p = p.parent) {
        const hit = byNode.get(p);
        if (hit) { rb.parent = hit; break; }
      }
    }
    this.order = [...this.bones.values()].sort((a, b) => depth(a.node) - depth(b.node));
    this.rHand = this.bones.get("rightHand");
    this.lHand = this.bones.get("leftHand");
    const [hx, hy, hz] = PALM_EULER;
    const turn = PALM_TURN;
    const tilt = PALM_TILT;
    // world-space: turn the palm toward the midline (about the vertical), then straighten the
    // fingers up (about the forward axis)
    this.palmR.setFromAxisAngle(new THREE.Vector3(0, 0, 1), -tilt)
      .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), turn + Math.PI))
      .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(hx, hy, hz)));
    this.palmL.setFromAxisAngle(new THREE.Vector3(0, 0, 1), tilt)
      .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 1, 0), -turn - Math.PI))
      .multiply(new THREE.Quaternion().setFromEuler(new THREE.Euler(hx, -hy, -hz)));

    // T-pose orientation of the arm chains: turn each bone's rest direction onto ±X.
    const pos = (o: THREE.Object3D) => o.getWorldPosition(new THREE.Vector3());
    for (const side of ["right", "left"] as const) {
      const [u, l, h] = [`${side}UpperArm`, `${side}LowerArm`, `${side}Hand`].map((n) => this.bones.get(n)?.node);
      if (u && l && h) this.armLen[side] = [pos(u).distanceTo(pos(l)), pos(l).distanceTo(pos(h))];
    }
    for (const side of ["right", "left"] as const) {
      const tDir = new THREE.Vector3(side === "right" ? -1 : 1, 0, 0);
      const chain: [VRMHumanBoneName, VRMHumanBoneName][] = [
        [`${side}UpperArm`, `${side}LowerArm`], [`${side}LowerArm`, `${side}Hand`], [`${side}Hand`, `${side}MiddleProximal`],
      ];
      let handFix: THREE.Quaternion | null = null;
      for (const [a, b] of chain) {
        const A = this.bones.get(a);
        const B = this.bones.get(b);
        if (!A || !B) continue;
        const dir = pos(B.node).sub(pos(A.node)).normalize();
        const fix = new THREE.Quaternion().setFromUnitVectors(dir, tDir);
        A.tWorld.premultiply(fix);
        if (a.endsWith("Hand")) handFix = fix;
      }
      if (handFix) {
        for (const [vb, rb] of this.bones) {
          if (vb.startsWith(side) && /(Thumb|Index|Middle|Ring|Little)/.test(vb)) rb.tWorld.premultiply(handFix);
        }
      }
    }

    root.traverse((o) => {
      const mesh = o as THREE.Mesh;
      if (!mesh.isMesh || !mesh.morphTargetDictionary || !mesh.morphTargetInfluences) return;
      mesh.frustumCulled = false;
      for (const [name, i] of Object.entries(mesh.morphTargetDictionary)) {
        const list = this.morphs.get(name) ?? [];
        list.push({ mesh, i });
        this.morphs.set(name, list);
      }
    });
    this.headY = pos(this.bones.get("head")?.node ?? root).y;
    this.topY = new THREE.Box3().setFromObject(root).max.y; // top of the hair
    this.hipsY = pos(this.bones.get("hips")?.node ?? root).y;
  }

  applyPose(p: BodyPose, gazeX: number) {
    for (const rb of this.order) rb.norm.identity();
    writePose((b, x, y, z) => {
      const rb = this.bones.get(b);
      // Poses are written in VRM's normalized frame. For this skeleton the arms need x and z
      // mirrored, while the trunk and head keep their forward/back sense (checked visually:
      // sad lowers the head, a nod goes down first).
      if (!rb) return;
      const trunk = b === "spine" || b === "chest" || b === "upperChest" || b === "neck" || b === "head";
      rb.norm.setFromEuler(this.euler.set(trunk ? x : -x, y, -z));
    }, p, gazeX);
    // A whole-body turn ("turn around") from the hips: everything above follows, and hand
    // goals (measured in the chest's frame) turn with it.
    const hipsBone = this.bones.get("hips");
    if (hipsBone && p.turn) hipsBone.norm.premultiply(this.turnQ.setFromAxisAngle(Y_AXIS, p.turn));
    // Accumulate down the chain in world space, then solve each local rotation.
    const together = p.palmsTogether ?? 0;
    for (const rb of this.order) {
      if (rb.parent) rb.acc.copy(rb.parent.acc).multiply(rb.norm);
      else rb.acc.copy(rb.norm);
      // Namaste: the hands are set directly in world space (fingers up, palms facing).
      if (together > 0 && (rb === this.rHand || rb === this.lHand)) {
        // Upright a little ahead of the arms, so the hands never pass through a twisted "V";
        // and they bow with the body.
        const u = Math.min(1, together * 3);
        const upright = u * u * (3 - 2 * u); // fully upright from a third of the way in
        const palm = (rb === this.rHand ? this.palmR : this.palmL).clone().premultiply(this.bodyFrame());
        rb.acc.slerp(palm, upright);
      }
      rb.world.copy(rb.acc).multiply(rb.tWorld);
      const parentWorld = rb.parent ? rb.parent.world : rb.parentRestWorld;
      rb.node.quaternion.copy(parentWorld).invert().multiply(rb.world);
    }
    const hips = this.bones.get("hips");
    if (hips) hips.node.position.y = hips.restPos.y + p.bounce;
    const goals: ["right" | "left", HandGoal | undefined][] = [["right", p.ikR], ["left", p.ikL]];
    const anyGoal = goals.some(([, g]) => g && g.w > 0.01);
    if (together > 0.01 || anyGoal) this.root.updateMatrixWorld(true);
    if (together > 0.01) {
      this.reachChest("right", together, p.palmsGap);
      this.reachChest("left", together, p.palmsGap);
    }
    for (const [side, g] of goals) {
      if (g && g.w > 0.01) this.reachGoal(side, g);
      else this.pathStart[side] = null;
    }
  }

  /** The body's frame (bows and turns with the chest), for hand goals. */
  private bodyFrame(): THREE.Quaternion {
    return (this.bones.get("upperChest") ?? this.bones.get("chest"))?.acc ?? new THREE.Quaternion();
  }

  /**
   * A hand goal (poses.ts): the wrist to a point measured from the shoulder, the elbow toward
   * the pole, and the hand turned so the fingers and the palm face the given ways.
   */
  private reachGoal(side: "right" | "left", g: HandGoal) {
    const up = this.bones.get(`${side}UpperArm`);
    const ha = this.bones.get(`${side}Hand`);
    if (!up || !ha) return;
    const sx = side === "right" ? -1 : 1; // outward, in world x (he faces +z)
    const body = this.bodyFrame();
    const vec = (x: number, y: number, z: number) => new THREE.Vector3(sx * x, y, z).applyQuaternion(body);
    const S = up.node.getWorldPosition(new THREE.Vector3());
    const T = S.clone().add(vec(g.x, g.y, g.z));
    const pole = vec(g.px, g.py, g.pz);
    // Hand: rest frame (fingers along the T-pose arm, palm down) onto the goal's frame.
    const F = vec(g.fx, g.fy, g.fz).normalize();
    const N = vec(g.nx, g.ny, g.nz);
    N.sub(F.clone().multiplyScalar(N.dot(F))).normalize();
    const f0 = new THREE.Vector3(sx, 0, 0);
    const n0 = new THREE.Vector3(0, PALM_REST_Y, 0);
    const m1 = new THREE.Matrix4().makeBasis(F, N, F.clone().cross(N));
    const m0 = new THREE.Matrix4().makeBasis(f0, n0, f0.clone().cross(n0));
    const handAcc = new THREE.Quaternion().setFromRotationMatrix(m1.multiply(m0.transpose()));
    const handWorld = handAcc.multiply(ha.tWorld);
    // While the goal fades in or out, the wrist travels from where the arm would put it to the
    // goal (the solver keeping the elbow down), so a hand is *raised*, elbow bending, rather
    // than a straight arm swung out. Fully solved from a small weight on, so it never pops.
    // The path starts where the hand hung when the gesture began (in the body's frame), not
    // where the half-blended arm angles would put it (that swings out sideways).
    const inv = body.clone().invert();
    const start = (this.pathStart[side] ??= ha.node.getWorldPosition(new THREE.Vector3()).sub(S).applyQuaternion(inv));
    const W0 = S.clone().add(start.clone().applyQuaternion(body));
    const travel = g.w * g.w * (3 - 2 * g.w);
    // Real arms move in an arc: mid-way the hand swings a little forward and out, clear of the
    // body (a straight line from a hanging hand to the front would brush past the belly).
    const arc = Math.sin(Math.PI * travel);
    const path = W0.lerp(T, travel).add(vec(0.04 * arc, 0, 0.12 * arc));
    this.reach(side, path, pole, Math.min(1, g.w * 4), handWorld, g.w);
  }

  /**
   * Two-bone inverse kinematics: the wrist to `T`, the elbow bent toward `pole`. With
   * `handWorld`, the hand also turns to that world rotation (else it keeps its own).
   */
  private reach(side: "right" | "left", T: THREE.Vector3, pole0: THREE.Vector3, w: number,
                handWorld: THREE.Quaternion | null, handW = w) {
    const up = this.bones.get(`${side}UpperArm`);
    const lo = this.bones.get(`${side}LowerArm`);
    const ha = this.bones.get(`${side}Hand`);
    if (!up || !lo || !ha) return;
    const v = () => new THREE.Vector3();
    const S = up.node.getWorldPosition(v());
    const E0 = lo.node.getWorldPosition(v());
    const a = this.armLen[side][0];
    const b = this.armLen[side][1];
    const dir = T.clone().sub(S);
    const d = Math.min(Math.max(dir.length(), Math.abs(a - b) + 0.01), (a + b) * 0.999);
    dir.normalize();
    const cosA = THREE.MathUtils.clamp((a * a + d * d - b * b) / (2 * a * d), -1, 1);
    const pole = pole0.clone().sub(dir.clone().multiplyScalar(pole0.dot(dir))).normalize();
    const E = S.clone().addScaledVector(dir, a * cosA).addScaledVector(pole, a * Math.sqrt(1 - cosA * cosA));
    const Wt = S.clone().addScaledVector(dir, d);
    const q = new THREE.Quaternion();
    // upper arm: aim the elbow
    const upParent = up.parent ? up.parent.world : up.parentRestWorld;
    q.setFromUnitVectors(E0.clone().sub(S).normalize(), E.clone().sub(S).normalize());
    const upWorld = up.world.clone().slerp(q.clone().multiply(up.world), w);
    up.node.quaternion.copy(upParent).invert().multiply(upWorld);
    up.world.copy(upWorld);
    up.node.updateWorldMatrix(false, true);
    // forearm: aim the wrist
    const E1 = lo.node.getWorldPosition(v());
    const W1 = ha.node.getWorldPosition(v());
    const loWorld0 = upWorld.clone().multiply(lo.node.quaternion);
    q.setFromUnitVectors(W1.clone().sub(E1).normalize(), Wt.clone().sub(E1).normalize());
    const loWorld = loWorld0.clone().slerp(q.clone().multiply(loWorld0), w);
    lo.node.quaternion.copy(upWorld).invert().multiply(loWorld);
    lo.world.copy(loWorld);
    // hand: the goal's rotation, or its own world rotation kept
    if (handWorld) ha.world.slerp(handWorld, handW);
    ha.node.quaternion.copy(loWorld).invert().multiply(ha.world);
    ha.node.updateWorldMatrix(false, true);
  }

  /**
   * Namaste: each wrist goes to a point at the centre of the chest (palms pressed together,
   * wrists touching, `gap` apart while folding), the elbows down and a little out, the way
   * people hold their arms. The hands keep their upright, palm-facing orientation.
   */
  private reachChest(side: "right" | "left", w: number, gap = NAMASTE_TARGET[0]) {
    const chest = this.bones.get("upperChest") ?? this.bones.get("chest");
    if (!chest) return;
    const sx = side === "right" ? -1 : 1;
    const body = this.bodyFrame();
    const [, oy, oz] = NAMASTE_TARGET;
    const c = chest.node.getWorldPosition(new THREE.Vector3());
    const T = c.add(new THREE.Vector3(sx * gap, oy, oz).applyQuaternion(body));
    const [px, py, pz] = NAMASTE_POLE;
    this.reach(side, T, new THREE.Vector3(sx * px, py, pz).applyQuaternion(body), w, null);
  }

  private set(name: string, target: number, dt: number, tau = 0.07) {
    const list = this.morphs.get(name);
    if (!list) return;
    // This face's smile and cheek-raise shapes are subtle, so they may be driven past 100 %.
    const max = OVERDRIVE[name] ?? 1;
    const v = follow(this.values.get(name) ?? 0, Math.min(max, Math.max(0, target)), dt, tau);
    this.values.set(name, v);
    for (const { mesh, i } of list) mesh.morphTargetInfluences![i] = v;
  }

  applyFace(f: FaceFrame, dt: number) {
    const face = f.face;
    const sh = f.shape ?? { open: 0, wide: 0, round: 0, teeth: 0 };
    const laugh = face?.laugh ?? 0;
    const curve = face?.mouth_curve ?? 0.1;
    const smile = clamp01((curve - 0.08) * 1.35);
    const frown = clamp01(-curve * 1.3);
    const tilt = face?.brow_tilt ?? 0; // + inner brows up (sad, concerned)
    const raise = face?.brow_raise ?? 0;
    const eyeOpen = face?.eye_open ?? (f.awake ? 1 : 0.08);
    const squint = face?.eye_squint ?? 0;
    const thinking = face?.mode === "thinking";
    // Laughter comes in bursts ("ha-ha-ha"): the jaw drops and bounces about 5 times a second.
    const laughOpen = laugh * (0.28 + 0.18 * Math.abs(Math.sin(f.t * 16)));
    // A soft, kind resting face: a hint of a smile whenever he is awake and not sad.
    const warm = f.awake && frown < 0.05 ? 0.2 : 0;

    // A real (Duchenne) smile is two muscles: the lip corners pull up and out (AU12) and the
    // cheeks rise until the eyes crinkle (AU6). A big smile parts the lips to show the upper
    // teeth; laughter drops the jaw. No nose wrinkle and no raised upper lip: those read as
    // disgust or anger (checked with the emotion CNN on his rendered face).
    this.set("mouthSmileLeft", 1.7 * clamp01(warm + smile) + 0.2 * laugh, dt);
    this.set("mouthSmileRight", 1.62 * clamp01(warm * 0.9 + smile * 0.95) + 0.2 * laugh, dt); // slightly asymmetric
    this.set("mouthDimpleLeft", smile * 0.25, dt);
    this.set("mouthDimpleRight", smile * 0.2, dt);
    this.set("cheekSquintLeft", 1.4 * clamp01(smile * 0.8 + laugh * 0.9 + squint * 0.3), dt);
    this.set("cheekSquintRight", 1.4 * clamp01(smile * 0.8 + laugh * 0.9 + squint * 0.3), dt);
    this.set("mouthUpperUpLeft", clamp01(smile * 0.12 + laugh * 0.15), dt);
    this.set("mouthUpperUpRight", clamp01(smile * 0.12 + laugh * 0.15), dt);
    this.set("mouthLowerDownLeft", clamp01(smile * 0.05 + laugh * 0.15), dt);
    this.set("mouthLowerDownRight", clamp01(smile * 0.05 + laugh * 0.15), dt);
    this.set("mouthStretchLeft", 0, dt);
    this.set("mouthStretchRight", 0, dt);
    this.set("noseSneerLeft", 0, dt);
    this.set("noseSneerRight", 0, dt);
    this.set("mouthFrownLeft", frown * 0.8, dt, 0.12);
    this.set("mouthFrownRight", frown * 0.8, dt, 0.12);
    this.set("mouthShrugLower", frown * 0.45 + (thinking ? 0.25 : 0), dt, 0.12);
    this.set("mouthPressLeft", thinking ? 0.35 : frown * 0.2, dt, 0.12);
    this.set("mouthPressRight", thinking ? 0.35 : frown * 0.2, dt, 0.12);
    this.set("mouthLeft", thinking ? 0.18 : 0, dt, 0.2);
    // A kiss: the lips purse and push forward, and the smile gives way while they do.
    const kiss = f.kiss ?? 0;
    if (kiss > 0) {
      this.set("mouthPucker", 0.95 * kiss, dt, 0.06);
      this.set("mouthFunnel", 0.25 * kiss, dt, 0.06);
      for (const k of ["mouthSmileLeft", "mouthSmileRight", "mouthDimpleLeft", "mouthDimpleRight"])
        this.set(k, (this.values.get(k) ?? 0) * (1 - 0.8 * kiss), dt, 0.06);
    } else {
      this.set("mouthPucker", 0, dt, 0.1);
      this.set("mouthFunnel", 0, dt, 0.1);
    }

    // Brows: inner corners up for sadness and concern; all up for surprise; down to think.
    this.set("browInnerUp", tilt * 0.9 + Math.max(0, raise) * 1.1, dt, 0.08);
    // Happy faces have relaxed, slightly lifted brows (flat, low brows look stern).
    const happyBrow = 0.22 * Math.max(smile, laugh);
    this.set("browOuterUpLeft", Math.max(0, raise) * 1.5 + happyBrow, dt, 0.08);
    this.set("browOuterUpRight", Math.max(0, raise) * 1.5 + happyBrow, dt, 0.08);
    this.set("browDownLeft", Math.max(0, -raise) * 0.8 + (thinking ? 0.3 : 0), dt, 0.1);
    this.set("browDownRight", Math.max(0, -raise) * 0.8 + (thinking ? 0.22 : 0), dt, 0.1);

    // Eyes: wide in surprise, narrowed by laughter, blinking, looking at you.
    this.set("eyeWideLeft", (eyeOpen - 1) * 2.5 + Math.max(0, raise) * 0.3, dt, 0.05);
    this.set("eyeWideRight", (eyeOpen - 1) * 2.5 + Math.max(0, raise) * 0.3, dt, 0.05);
    this.set("eyeSquintLeft", clamp01(squint * 0.4 + smile * 0.25 + laugh * 0.35), dt);
    this.set("eyeSquintRight", clamp01(squint * 0.4 + smile * 0.25 + laugh * 0.35), dt);
    const lid = Math.max(f.blink, clamp01((1 - eyeOpen) * 1.15));
    const wink = f.wink ?? 0;
    this.set("eyeBlinkLeft", Math.max(lid, wink), dt, 0.025);
    this.set("eyeBlinkRight", lid, dt, 0.025);
    if (wink > 0) {
      this.set("cheekSquintLeft", (this.values.get("cheekSquintLeft") ?? 0) + 0.6 * wink, dt, 0.04);
      this.set("mouthSmileLeft", (this.values.get("mouthSmileLeft") ?? 0) + 0.6 * wink, dt, 0.04);
    }
    const gx = f.gazeX;
    const gy = f.gazeY;
    // gaze +x = toward the screen's right = the avatar's left.
    this.set("eyeLookOutLeft", gx * 0.9, dt, 0.04);
    this.set("eyeLookInRight", gx * 0.9, dt, 0.04);
    this.set("eyeLookInLeft", -gx * 0.9, dt, 0.04);
    this.set("eyeLookOutRight", -gx * 0.9, dt, 0.04);
    this.set("eyeLookDownLeft", gy * 0.8, dt, 0.04);
    this.set("eyeLookDownRight", gy * 0.8, dt, 0.04);
    this.set("eyeLookUpLeft", -gy * 0.8, dt, 0.04);
    this.set("eyeLookUpRight", -gy * 0.8, dt, 0.04);

    // Jaw and lips: speech visemes from the audio, plus surprise and laughter.
    const o = clamp01(sh.open * 1.2);
    const speaking = o > 0.03;
    this.set("jawOpen", Math.max(o * 0.45, laughOpen, smile * 0.06, speaking ? 0 : (face?.mouth_open ?? 0) * 0.6), dt, 0.04);
    this.set("viseme_aa", o * (1 - sh.round) * (1 - 0.6 * sh.wide), dt, 0.04);
    this.set("viseme_E", o * sh.wide * 0.75, dt, 0.04);
    this.set("viseme_I", clamp01(o * sh.wide * 0.35 + sh.teeth * 0.25), dt, 0.04);
    this.set("viseme_O", o * sh.round * 0.85, dt, 0.04);
    this.set("viseme_U", sh.round * (1 - o) * 0.5 + o * sh.round * 0.25, dt, 0.04);
    this.set("viseme_SS", sh.teeth * 0.6, dt, 0.04);
    this.set("viseme_FF", sh.teeth * o * 0.3, dt, 0.04);
    this.set("viseme_PP", speaking && sh.open < 0.08 ? 0.5 : 0, dt, 0.03);
    const v = (k: string) => this.values.get(k) ?? 0;
    this.mouth?.setJaw(Math.min(1, v("jawOpen") + 0.6 * v("viseme_aa") + 0.4 * v("viseme_O") + 0.3 * v("viseme_E")));
  }

  update() {}
}

// ======================================================================== VRM

export class VrmRig implements AvatarRig {
  readonly portrait = false;
  readonly root: THREE.Object3D;
  readonly topY: number;
  readonly headY: number;
  readonly hipsY: number;
  private expr: Record<string, number> = {};
  private hipsBaseY: number;

  constructor(private readonly vrm: VRM, private readonly lookTarget: THREE.Object3D) {
    this.root = vrm.scene;
    if (vrm.lookAt) vrm.lookAt.target = lookTarget;
    vrm.scene.updateMatrixWorld(true);
    const v = new THREE.Vector3();
    vrm.humanoid.getNormalizedBoneNode("head")?.getWorldPosition(v);
    this.headY = v.y;
    this.topY = v.y + 0.22;
    const hips = vrm.humanoid.getNormalizedBoneNode("hips");
    hips?.getWorldPosition(v);
    this.hipsY = v.y;
    this.hipsBaseY = hips?.position.y ?? 0;
  }

  applyPose(p: BodyPose, gazeX: number) {
    const h = this.vrm.humanoid;
    writePose((b, x, y, z) => h.getNormalizedBoneNode(b)?.rotation.set(x, y, z), p, gazeX);
    const hips = h.getNormalizedBoneNode("hips");
    if (hips) {
      hips.position.y = this.hipsBaseY + p.bounce;
      hips.rotation.y = p.turn ?? 0; // "turn around"
    }
  }

  private setExpr(name: string, target: number, dt: number, tau = 0.08) {
    const em = this.vrm.expressionManager;
    if (!em?.getExpression(name)) return;
    const v = follow(this.expr[name] ?? 0, clamp01(target), dt, tau);
    this.expr[name] = v;
    em.setValue(name, v);
  }

  applyFace(f: FaceFrame, dt: number) {
    const face = f.face;
    const shape = f.shape;
    if (face) {
      const smile = clamp01((face.mouth_curve - 0.12) * 1.7) * (1 - face.laugh);
      const joy = clamp01(face.laugh * 1.15 + Math.max(0, face.mouth_curve - 0.8) * 1.5);
      const sorrow = clamp01(face.brow_tilt * 1.1 + Math.max(0, -face.mouth_curve) * 0.9) * (1 - joy);
      const surprise = clamp01(face.brow_raise * 0.9 + (shape && shape.open > 0.05 ? 0 : face.mouth_open * 0.5));
      this.setExpr("relaxed", smile * (1 - sorrow), dt);
      this.setExpr("happy", joy, dt, 0.06);
      this.setExpr("sad", sorrow, dt, 0.15);
      this.setExpr("Surprised", surprise * (1 - joy), dt, 0.05);
      this.setExpr("surprised", surprise * (1 - joy), dt, 0.05);
      this.setExpr("blink", Math.max(f.blink, 1 - clamp01(face.eye_open)) * (1 - joy * 0.8), dt, 0.03);
    } else {
      for (const n of ["relaxed", "happy", "sad", "Surprised", "surprised"]) this.setExpr(n, 0, dt);
      this.setExpr("blink", f.awake ? f.blink : 0.92, dt, 0.05);
    }
    const sh = shape ?? { open: 0, wide: 0, round: 0, teeth: 0 };
    const o = clamp01(sh.open * 1.25);
    this.setExpr("aa", o * (1 - sh.round) * (1 - 0.5 * sh.wide), dt, 0.04);
    this.setExpr("ee", o * sh.wide * 0.8, dt, 0.04);
    this.setExpr("ih", clamp01(o * sh.wide * 0.4 + sh.teeth * 0.35), dt, 0.04);
    this.setExpr("ou", o * sh.round, dt, 0.04);
    this.setExpr("oh", o * sh.round * 0.4 * (1 - sh.wide), dt, 0.04);
  }

  update(dt: number) {
    this.vrm.update(dt); // spring bones (hair, clothes), expressions, look-at
  }
}
