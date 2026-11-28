"use client";

/**
 * 3D human avatar (three.js).
 *
 * The backend sends *target* face parameters (FaceParams, 30 Hz) and body-language actions
 * (ai.action). Every animation frame this component:
 *   1. turns the face parameters and the voice's audio into facial expressions and lip
 *      shapes (through a rig adapter: 52 ARKit face shapes on the realistic human),
 *   2. blends the active action (wave, celebrate, shrug, clap, hand on heart…) over a living
 *      rest pose (breathing, weight shifts, hand gestures while talking),
 *   3. springs every joint toward its target (smooth, never snapping), and
 *   4. frames the person like a video call, widening the shot for big gestures.
 * Nothing re-renders in React per frame.
 *
 * Characters: the realistic man (default; Microsoft Rocketbox, MIT), the VRoid character
 * (?avatar=anime), or the
 * 2D face (?avatar=2d, handled by the panel).
 */
import { memo, useEffect, useRef, type RefObject } from "react";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { VRMLoaderPlugin, VRMUtils, type VRM } from "@pixiv/three-vrm";
import type { ActiveAction } from "@/hooks/useEngineSocket";
import type { AvatarVoice } from "@/lib/expression/voice";
import type { AIStateMsg } from "@/lib/protocol";
import { actionPose, armsUsed, blend, envelope, kissAt, restPose, type ArmPose, type BodyPose, type HandGoal } from "@/lib/avatar3d/poses";
import { addDetail, enableShadows, toPhysical } from "@/lib/avatar3d/realism";

// Khronos PBR Neutral: in side-by-side renders it kept his wheatish skin warm with depth, where
// ACES washed it pale and AgX turned it grey.
const TONE_DEFAULT = "neutral";
import { ArkitHumanRig, VrmRig, type AvatarRig } from "@/lib/avatar3d/rigs";
import { applyAndroidLook, type AndroidLook } from "@/lib/avatar3d/android";
import { KURTA_COLORS, SHIRT_COLORS, addMouth, applyBakedShadows, applyHumanLook, applyKurta, hideParts } from "@/lib/avatar3d/humanLook";

/** Render at most this many pixels (about 1.4 MP); the face tracker shares the GPU. */
const MAX_RENDER_PIXELS = 1.4e6;

/** The realistic men: a young, fit, fair Indian man in a coloured shirt by default;
 * ?man=gentleman (kurta), ?man=casual (leather jacket), ?man=classic (the first one). */
export const HUMAN_URLS = {
  young: "/avatars/aee-man-young.glb",
  gentleman: "/avatars/aee-man-gentleman.glb",
  casual: "/avatars/aee-man-indian.glb",
  classic: "/avatars/aee-man.glb",
} as const;
export const HUMAN_URL = HUMAN_URLS.young;
type Man = keyof typeof HUMAN_URLS;
// Per model: its own soft shadows (baked in TextureCraft) and parts to hide.
const MAN_EXTRAS: Partial<Record<Man, { ao: Record<string, string>; aoK: Record<string, number>; hide?: string }>> = {
  young: {
    ao: { head: "/avatars/aee-man-young-ao-head.jpg", body: "/avatars/aee-man-young-ao-body.jpg" },
    aoK: { head: 0.7, body: 0.6 },
  },
  gentleman: {
    ao: { head: "/avatars/aee-man-gentleman-ao-head.jpg", body: "/avatars/aee-man-gentleman-ao-body.jpg" },
    aoK: { head: 0.7, body: 0.6 },
    hide: "/avatars/aee-man-gentleman-capmask.png", // the model's cap: his own hair shows
  },
  casual: {
    ao: { head: "/avatars/aee-man-indian-ao-head.jpg", body: "/avatars/aee-man-indian-ao-body.jpg" },
    aoK: { head: 0.75, body: 0.6 },
  },
};
export const AVATAR_URL = "/avatars/aee-avatar.vrm";

interface Props {
  stateRef: RefObject<AIStateMsg | null>;
  actionRef: RefObject<ActiveAction | null>;
  voice: AvatarVoice | null;
  online: boolean;
  /** Called once: true when the 3D avatar is showing, false if it can't (no WebGL / model). */
  onReady?: (ok: boolean) => void;
}

const clamp01 = (v: number) => Math.min(1, Math.max(0, v));
const follow = (cur: number, target: number, dt: number, tau: number) =>
  cur + (target - cur) * (1 - Math.exp(-dt / tau));
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;

export const HumanAvatar3D = memo(function HumanAvatar3D({ stateRef, actionRef, voice, online, onReady }: Props) {
  const hostRef = useRef<HTMLDivElement>(null);
  const onlineRef = useRef(online);
  onlineRef.current = online;
  const readyRef = useRef(onReady);
  readyRef.current = onReady;

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    let disposed = false;
    let raf = 0;
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    } catch {
      readyRef.current?.(false);
      return;
    }
    // Light on the GPU: the camera's vision models share it and must keep priority.
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.25));
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    host.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(24, 1, 0.1, 20);
    // Soft studio light: warm key, cool fill, and a rim light tinted by the AI's emotion.
    const key = new THREE.DirectionalLight(0xfff1e6, 2.4);
    key.position.set(-1.2, 2.2, 2.5);
    const fill = new THREE.DirectionalLight(0xdbe7ff, 0.9);
    fill.position.set(1.5, 1.2, 1.5);
    const rim = new THREE.DirectionalLight(0x64748b, 2.2);
    rim.position.set(0, 2, -2.5);
    const ambient = new THREE.AmbientLight(0xffffff, 0.55);
    scene.add(key, fill, rim, ambient);

    const resize = () => {
      const w = host.clientWidth || 360;
      const h = host.clientHeight || 440;
      // A pixel budget: a full-screen call on a big monitor would otherwise render 2-3x the
      // pixels and take GPU time from the face tracker (fewer face frames = missed smiles).
      renderer.setPixelRatio(Math.max(0.6, Math.min(window.devicePixelRatio || 1, 1.25, Math.sqrt(MAX_RENDER_PIXELS / (w * h)))));
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(host);
    resize();

    let rig: AvatarRig | null = null;
    const lookTarget = new THREE.Object3D();
    scene.add(lookTarget);
    // `orbit` (radians, tests only): look from the side to check a gesture's depth.
    const stats: { frames: number; rig: AvatarRig | null; kind: string; weight: number; orbit?: number } = { frames: 0, rig: null, kind: "", weight: 0 };
    let disposeModel: (() => void) | null = null;
    let android: AndroidLook | null = null;

    const want = new URLSearchParams(window.location.search).get("avatar");
    const loadHuman = async () => {
      const asked = new URLSearchParams(window.location.search).get("man");
      let man: Man = asked === "classic" || asked === "casual" || asked === "gentleman" ? asked : "young";
      const gltf = await new GLTFLoader().loadAsync(HUMAN_URLS[man]).catch((err) => {
        if (man === "classic") throw err;
        console.warn(`[avatar3d] ${man} model not available, using the classic one`, err);
        man = "classic";
        return new GLTFLoader().loadAsync(HUMAN_URLS.classic);
      });
      const ownOutfit = man !== "classic";
      // Realistic skin and cloth: physically based light from a soft studio environment.
      // ?tone=aces|agx|neutral compares tone mappers; ?detail=0 turns the photographic pass off.
      const q0 = new URLSearchParams(window.location.search);
      const tone = q0.get("tone") ?? TONE_DEFAULT;
      renderer.toneMapping = tone === "agx" ? THREE.AgXToneMapping : tone === "neutral" ? THREE.NeutralToneMapping : THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = tone === "agx" ? 1.15 : tone === "neutral" ? 0.82 : 0.92;
      const detail = q0.get("detail") !== "0" && q0.get("look") !== "robot";
      const pmrem = new THREE.PMREMGenerator(renderer);
      scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      pmrem.dispose();
      key.intensity = 1.6;
      fill.intensity = 0.5;
      ambient.intensity = 0.15;
      scene.add(gltf.scene);
      if (detail) toPhysical(gltf.scene); // before the recolouring and baked shadows patch it
      // A natural human by default. The Indian man wears his own clothes (leather jacket,
      // hoodie, T-shirt); the classic man's shirt is recoloured (?shirt=teal|royal|coral|
      // green|navy|#hex). ?look=robot makes him an android with a human face.
      const q = new URLSearchParams(window.location.search);
      if (q.get("look") === "robot") android = applyAndroidLook(gltf.scene);
      else {
        const s = ownOutfit ? null : (q.get("shirt") ?? "burgundy");
        applyHumanLook(gltf.scene, s === null ? null : SHIRT_COLORS[s] ?? (/^#[0-9a-f]{6}$/i.test(s) ? s : SHIRT_COLORS.burgundy!));
      }
      const extras = MAN_EXTRAS[man];
      if (extras) {
        applyBakedShadows(gltf.scene, extras.ao, extras.aoK);
        if (extras.hide) hideParts(gltf.scene, "head", extras.hide);
      }
      if ((man === "gentleman" || man === "young") && q.get("look") !== "robot") {
        // A coloured kurta or shirt (?kurta= / ?shirt= maroon|peacock|saffron|emerald|royal|white|#hex).
        const k = q.get("kurta") ?? q.get("shirt") ?? "maroon";
        const col = KURTA_COLORS[k] ?? (/^#[0-9a-f]{6}$/i.test(k) ? k : KURTA_COLORS.maroon!);
        if (man === "young") applyKurta(gltf.scene, col, { hemZ: 90, trim: false }); // the shirt, above the belt
        else applyKurta(gltf.scene, col);
      }
      if (detail) {
        addDetail(gltf.scene); // skin light, wet eyes, cotton (chained onto the patches above)
        enableShadows(renderer, key, gltf.scene, scene);
      }
      disposeModel = () => gltf.scene.traverse((o) => (o as THREE.Mesh).geometry?.dispose());
      stats.kind = "human";
      const humanRig = new ArkitHumanRig(gltf.scene);
      humanRig.mouth = addMouth(gltf.scene);
      return humanRig;
    };
    const loadVrm = async () => {
      const loader = new GLTFLoader();
      loader.register((parser) => new VRMLoaderPlugin(parser));
      const gltf = await loader.loadAsync(AVATAR_URL);
      const v = gltf.userData.vrm as VRM;
      VRMUtils.rotateVRM0(v); // VRM 0.x models face away from the camera
      v.scene.traverse((o) => (o.frustumCulled = false));
      scene.add(v.scene);
      disposeModel = () => VRMUtils.deepDispose(v.scene);
      stats.kind = "vrm";
      return new VrmRig(v, lookTarget);
    };
    (want === "anime" ? loadVrm() : loadHuman().catch((err) => {
      console.warn("[avatar3d] realistic human unavailable, trying the VRoid character", err);
      return loadVrm();
    }))
      .then((r) => {
        if (disposed) return;
        rig = r;
        stats.rig = r;
        host.parentElement?.classList.toggle("realistic", stats.kind === "human");
        (window as unknown as { __aee3d?: unknown }).__aee3d = stats; // for tests: frames drawn
        readyRef.current?.(true);
      })
      .catch((err) => {
        console.warn("[avatar3d] no 3D model available, using the 2D face", err);
        readyRef.current?.(false);
      });

    // ---- animated state
    const cur: BodyPose = restPose();
    let blinkStart = -1;
    let nextBlink = performance.now() + 1500;
    let lastBlinkCue = -1;
    let lastOwnBlink = 0;
    let last = performance.now();
    let rimColor = "";
    let beatSide = 1;
    let wide = 0; // 0 = portrait framing, 1 = waist-up (big gestures)
    let tall = 0; // 1 = room above his head for raised hands (dance, celebrate, flex)
    let lastBeatStart = -1;
    const gaze = { x: 0, y: 0 };
    const idleGaze = { x: 0, y: 0, next: 0 };

    let lastDraw = 0;
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      if (now - lastDraw < 1000 / 31) return; // 30 fps is smooth for a body; saves GPU time
      lastDraw = now;
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const t = now / 1000;
      if (!rig) return;
      const awake = onlineRef.current;
      const state = awake ? stateRef.current : null;
      const face = state?.face;
      const mode = face?.mode ?? "idle";
      const shape = awake ? (voice?.mouth(now) ?? null) : null;
      const beat = awake ? (voice?.beat(now) ?? null) : null;

      // ---------------- body pose
      let pose: BodyPose = restPose();
      // Breathing and slow weight shifts: never perfectly still.
      const breathe = Math.sin(t * 1.6);
      pose.spine = [0.015 * breathe, 0.03 * Math.sin(t * 0.37), 0.025 * Math.sin(t * 0.23 + 1)];
      pose.head = [0.02 * Math.sin(t * 0.9), 0.04 * Math.sin(t * 0.31 + 2), 0.03 * Math.sin(t * 0.53)];
      pose.r = { ...pose.r, raise: pose.r.raise + 0.02 * breathe, fwd: pose.r.fwd + 0.03 * Math.sin(t * 0.4) };
      pose.l = { ...pose.l, raise: pose.l.raise + 0.02 * breathe, fwd: pose.l.fwd + 0.03 * Math.sin(t * 0.4 + 1) };

      if (face) {
        // Feelings in the body: sadness droops the head and shoulders, joy lifts and bounces.
        const sad = clamp01(face.brow_tilt * 1.2 + Math.max(0, -face.mouth_curve));
        pose.head[0] += 0.14 * sad + 0.06 * (face.gaze_y ?? 0) * -1;
        pose.spine[0] += 0.06 * sad;
        pose.head[2] += (face.head_tilt * Math.PI) / 180;
        pose.bounce = 0.008 * face.laugh * Math.abs(Math.sin(t * 9));
        // Mirroring: lean toward the user when they lean in (rapport).
        pose.spine[0] += 0.12 * (face.body_lean ?? 0);
        pose.spine[2] += 0.08 * (face.body_sway ?? 0);
        if (mode === "listening") {
          pose.spine[0] += 0.05;
          pose.head[2] += 0.06;
        }
        if (mode === "thinking") pose = blend(pose, actionPose("think", t), 0.55);
      } else if (!awake) {
        pose.head[0] += 0.25; // asleep: head lowered
      }

      // Hand gestures while talking: an arm lifts a little on stressed syllables.
      const busyArms = { r: false, l: false };
      stats.weight = 0;
      const act = awake ? actionRef.current : null;
      if (act) {
        const el = (now - act.startedAt) / 1000;
        const p = (el * 1000) / act.duration_ms;
        const w = envelope(p);
        if (w > 0) {
          pose = blend(pose, actionPose(act.action, el), w);
          stats.weight = w;
          Object.assign(busyArms, armsUsed(act.action));
        }
      }
      if (beat) {
        if (beat.sinceStart < 0.05 && lastBeatStart !== beat.sinceStart) beatSide = -beatSide;
        lastBeatStart = beat.sinceStart;
        const amp = (shape?.open ?? 0) * 0.35 + 0.15;
        const side = beatSide > 0 ? "r" : "l";
        if (!busyArms[side]) {
          const a = pose[side];
          pose[side] = { ...a, bend: a.bend + 0.55 * amp + 0.25, fwd: a.fwd + 0.25 * amp, twist: a.twist + 0.3, curl: 0.15 };
        }
        pose.head[0] += (shape?.open ?? 0) * 0.04; // small nods on loud syllables
      }

      // Spring every joint toward the pose (fast enough to feel live, never snapping).
      const tau = 0.11;
      for (const side of ["r", "l"] as const) {
        for (const k of Object.keys(cur[side]) as (keyof ArmPose)[]) {
          cur[side][k] = follow(cur[side][k], pose[side][k], dt, tau);
        }
      }
      for (let i = 0; i < 3; i++) {
        cur.head[i] = follow(cur.head[i]!, pose.head[i]!, dt, 0.09);
        cur.spine[i] = follow(cur.spine[i]!, pose.spine[i]!, dt, 0.2);
      }
      cur.shoulders = follow(cur.shoulders, pose.shoulders, dt, 0.1);
      cur.bounce = follow(cur.bounce, pose.bounce, dt, 0.05);
      cur.turn = pose.turn ?? 0; // already smooth; smoothing would unwind a full turn backwards
      cur.palmsTogether = follow(cur.palmsTogether ?? 0, pose.palmsTogether ?? 0, dt, 0.12);
      cur.palmsGap = follow(cur.palmsGap ?? 0.012, pose.palmsGap ?? 0.012, dt, 0.08);
      // Hand goals (inverse kinematics) glide in and out like every joint.
      for (const k of ["ikR", "ikL"] as const) {
        const tgt = pose[k];
        if (!tgt && !cur[k]) continue;
        const c = (cur[k] ??= { ...tgt!, w: 0 });
        const goal = tgt ?? { ...c, w: 0 };
        for (const f of Object.keys(goal) as (keyof HandGoal)[]) c[f] = follow(c[f], goal[f], dt, 0.09);
        if (!tgt && c.w < 0.003) cur[k] = undefined;
      }

      rig.applyPose(cur, gaze.x);

      // ---------------- eyes: follow the user, otherwise glance around
      let gx: number;
      let gy: number;
      if (face?.gaze_x != null && face.gaze_y != null) {
        gx = face.gaze_x;
        gy = face.gaze_y;
      } else {
        if (now > idleGaze.next) {
          idleGaze.x = (Math.random() - 0.5) * 0.8;
          idleGaze.y = (Math.random() - 0.5) * 0.4;
          idleGaze.next = now + 1400 + Math.random() * 2600;
        }
        gx = idleGaze.x;
        gy = idleGaze.y;
      }
      gaze.x = follow(gaze.x, gx, dt, 0.08);
      gaze.y = follow(gaze.y, gy, dt, 0.08);
      lookTarget.position.set(camera.position.x + gaze.x * 0.6, camera.position.y + gaze.y * 0.35, camera.position.z);

      // ---------------- face
      const heavy = clamp01(face?.brow_tilt ?? 0);
      // Blink synchrony: people in conversation loosely blink together. When the user
      // blinks, sometimes blink a moment later (if not blinked very recently).
      const cue = face?.blink_cue ?? 0;
      if (cue !== lastBlinkCue) {
        if (lastBlinkCue >= 0 && blinkStart < 0 && Math.random() < 0.45 && now - lastOwnBlink > 1200) {
          nextBlink = Math.min(nextBlink, now + 180 + Math.random() * 250);
        }
        lastBlinkCue = cue;
      }
      if (blinkStart < 0 && now > nextBlink && awake) {
        blinkStart = now;
        lastOwnBlink = now;
      }
      let blink = 0;
      if (blinkStart >= 0) {
        const p = (now - blinkStart) / (150 + 80 * heavy);
        if (p >= 1) {
          blinkStart = -1;
          nextBlink = now + (Math.random() < 0.15 ? 120 : 2000 + Math.random() * 4000) * (mode === "thinking" ? 0.6 : 1);
        } else blink = 1 - Math.abs(1 - 2 * p);
      }
      // A laugh action laughs with the whole face too, not only the body.
      let faceNow = face ?? null;
      if (faceNow && act?.action === "laugh" && stats.weight > 0) {
        const w = stats.weight;
        faceNow = { ...faceNow, laugh: Math.max(faceNow.laugh, w), mouth_curve: Math.max(faceNow.mouth_curve, 0.9 * w), eye_squint: Math.max(faceNow.eye_squint, 0.5 * w) };
      } else if (faceNow && act?.action === "namaste" && stats.weight > 0) {
        // A warm smile, and the eyes lower softly during the bow.
        const el = (now - act.startedAt) / 1000;
        const bowing = el > 0.7 && el < 1.8 ? 1 : 0;
        faceNow = { ...faceNow, mouth_curve: Math.max(faceNow.mouth_curve, 0.55 * stats.weight), eye_open: Math.min(faceNow.eye_open, 1 - 0.45 * bowing) };
      } else if (faceNow && act?.action === "handshake" && stats.weight > 0) {
        faceNow = { ...faceNow, mouth_curve: Math.max(faceNow.mouth_curve, 0.6 * stats.weight) };
      } else if (faceNow && act?.action === "eyebrow_flash" && stats.weight > 0) {
        // Brows up, quick and friendly, with a little smile: "hey, you!"
        faceNow = { ...faceNow, brow_raise: Math.max(faceNow.brow_raise, stats.weight), mouth_curve: Math.max(faceNow.mouth_curve, 0.45 * stats.weight), eye_open: Math.max(faceNow.eye_open, 1 + 0.15 * stats.weight) };
      }
      const wink = act?.action === "wink" ? stats.weight : 0;
      if (faceNow && wink > 0) faceNow = { ...faceNow, mouth_curve: Math.max(faceNow.mouth_curve, 0.5 * wink) };
      const kiss = act?.action === "flying_kiss" ? kissAt((now - act.startedAt) / 1000) * stats.weight : 0;
      // After the kiss is sent, a warm smile.
      if (faceNow && act?.action === "flying_kiss" && kiss < 0.3 && stats.weight > 0.3)
        faceNow = { ...faceNow, mouth_curve: Math.max(faceNow.mouth_curve, 0.7), eye_squint: Math.max(faceNow.eye_squint, 0.5) };
      rig.applyFace({ face: faceNow, awake, blink, shape, gazeX: gaze.x, gazeY: gaze.y, t, wink, kiss }, dt);

      // ---------------- emotion colour: rim light and stage glow
      const color = face?.color ?? "#64748b";
      if (color !== rimColor) {
        rimColor = color;
        rim.color.set(color);
        android?.setColor(color);
        host.parentElement?.style.setProperty("--emotion", color);
      }

      // ---------------- camera: like a video call. A realistic human is framed from the
      // chest up and the shot widens smoothly to the waist for big arm gestures.
      const armsBusy = busyArms.r || busyArms.l || Math.abs(cur.r.raise - restPose().r.raise) > 0.5;
      wide = follow(wide, rig.portrait ? (armsBusy ? 1 : 0) : 1, dt, 0.45);
      const handsHigh = act && ["dance", "celebrate", "flex", "salute"].includes(act.action) && stats.weight > 0.05;
      tall = follow(tall, handsHigh ? 1 : 0, dt, 0.45);
      const top = rig.topY + lerp(0.05, 0.12, wide) + 0.2 * tall;
      const bottom = lerp(rig.topY - 0.78, rig.hipsY - 0.02, wide);
      const span = top - bottom;
      const halfV = THREE.MathUtils.degToRad(camera.fov / 2);
      const distV = span / 2 / Math.tan(halfV);
      // A tall phone screen frames him like a video call (head and shoulders, shoulders may
      // touch the edges) instead of pulling back until his whole width fits.
      const narrow = camera.aspect < 0.8;
      const halfW = lerp(narrow ? 0.2 : 0.42, narrow ? 0.4 : 0.68, wide);
      const distH = halfW / Math.tan(Math.atan(Math.tan(halfV) * camera.aspect));
      const dist = Math.max(distV, distH);
      let cy = bottom + span / 2;
      if (narrow) {
        // Width decides the distance on a phone, so more height is visible than the span:
        // hang the picture from the top of his head (with room for the on-screen labels),
        // putting his face about a third of the way down, like a video call.
        const visH = 2 * dist * Math.tan(halfV);
        cy = rig.topY + lerp(0.2, 0.14, wide) - visH / 2;
      }
      // Keep the lens near eye level (looking slightly down when the shot widens), so he
      // looks at you rather than over your head.
      const orbit = stats.orbit ?? 0;
      camera.position.set(dist * Math.sin(orbit), lerp(rig.headY + 0.07, rig.headY - 0.02, wide), dist * Math.cos(orbit));
      camera.lookAt(0, cy, 0);

      android?.tick(t, shape?.open ?? 0);
      rig.update(dt);
      renderer.render(scene, camera);
      stats.frames++;
    };
    raf = requestAnimationFrame(loop);

    return () => {
      disposed = true;
      cancelAnimationFrame(raf);
      ro.disconnect();
      disposeModel?.();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [stateRef, actionRef, voice]);

  return <div ref={hostRef} className="avatar3d" role="img" aria-label="3D AI companion" />;
});
