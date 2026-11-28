"use client";

/**
 * Human-like android avatar.
 *
 * The backend sends *target* face parameters (FaceParams, 30 Hz) and discrete body-language
 * actions (ai.action). This component:
 *   1. springs every face parameter toward its target at 60 fps,
 *   2. plays actions: waving, thumbs up, nodding, shaking or tilting the head,
 *   3. adds autonomic life: blinking, micro-saccades, breathing, idle glances, lip sync,
 *   4. writes SVG attributes directly through refs (no React re-render per frame).
 */
import { memo, useEffect, useId, useRef, type RefObject } from "react";
import type { ActiveAction } from "@/hooks/useEngineSocket";
import type { AvatarVoice } from "@/lib/expression/voice";
import type { AIStateMsg, FaceParams } from "@/lib/protocol";

type Num = Exclude<keyof FaceParams, "color" | "gaze_x" | "gaze_y" | "mode" | "body_lean" | "body_sway" | "blink_cue">;
const NUM_KEYS: Num[] = [
  "mouth_curve", "mouth_open", "brow_raise", "brow_tilt", "eye_open",
  "eye_squint", "head_tilt", "cheek_glow", "laugh", "tear",
];
const RESTING: Record<Num, number> = {
  mouth_curve: 0.2, mouth_open: 0, brow_raise: 0, brow_tilt: 0, eye_open: 1,
  eye_squint: 0, head_tilt: 0, cheek_glow: 0, laugh: 0, tear: 0,
};
// Engine offline: asleep, eyes closed, head slightly lowered.
const ASLEEP: Record<Num, number> = { ...RESTING, eye_open: 0.06, mouth_curve: 0.1, head_tilt: -5 };

// Spring time constants (s): quick, so reactions feel immediate but never snap.
const TAU: Partial<Record<Num, number>> = { mouth_open: 0.05, laugh: 0.08, head_tilt: 0.22, eye_open: 0.07 };
const DEFAULT_TAU = 0.09;

const EYES = [
  { key: "L", cx: 160, cy: 205, s: 1 }, // s: direction from the eye toward the nose
  { key: "R", cx: 240, cy: 205, s: -1 },
] as const;
const EYE_W = 25;
const MOUTH_Y = 285;
const SKIN = "#e8b897";

const f = (v: number) => v.toFixed(2);
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const smooth = (a: number, b: number, x: number) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};

interface Props {
  stateRef: RefObject<AIStateMsg | null>;
  actionRef: RefObject<ActiveAction | null>;
  voice: AvatarVoice | null;
  online: boolean;
}

export const AndroidAvatar = memo(function AndroidAvatar({ stateRef, actionRef, voice, online }: Props) {
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");
  const id = (name: string) => `${uid}-${name}`;
  const nodes = useRef(new Map<string, SVGElement>());
  const bind = (k: string) => (n: SVGElement | null) => {
    if (n) nodes.current.set(k, n);
    else nodes.current.delete(k);
  };
  const svgRef = useRef<SVGSVGElement>(null);
  const onlineRef = useRef(online);
  onlineRef.current = online;

  useEffect(() => {
    const N = (k: string) => nodes.current.get(k);
    const set = (k: string, attr: string, v: string) => N(k)?.setAttribute(attr, v);
    const P = (p: readonly [number, number]) => `${f(p[0])} ${f(p[1])}`;

    const cur: Record<Num, number> = { ...ASLEEP };
    const gaze = { x: 0, y: 0 };
    const idle = { x: 0, y: 0, next: 0 };
    const sacc = { x: 0, y: 0, next: 0 };
    let blinkStart = -1;
    let nextBlink = performance.now() + 1800;
    let doubleBlink = false;
    let last = performance.now();
    let color = "";
    let raf = 0;

    const frame = (now: number) => {
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      const t = now / 1000;
      const awake = onlineRef.current;
      const state = awake ? stateRef.current : null;
      const target: Record<Num, number> = state ? { ...RESTING, ...pickNums(state.face) } : ASLEEP;
      for (const k of NUM_KEYS) {
        cur[k] += (target[k] - cur[k]) * (1 - Math.exp(-dt / (TAU[k] ?? DEFAULT_TAU)));
      }

      const mode = state?.face.mode ?? "idle";
      const beat = awake ? (voice?.beat(now) ?? null) : null; // the sentence being spoken
      const shape = awake ? (voice?.mouth(now) ?? null) : null; // lip shape from the audio

      // ---- gaze: follow the person, otherwise glance around; plus tiny micro-saccades.
      let gx: number;
      let gy: number;
      if (state?.face.gaze_x != null && state.face.gaze_y != null) {
        gx = state.face.gaze_x;
        gy = state.face.gaze_y;
      } else {
        if (now > idle.next) {
          idle.x = (Math.random() - 0.5) * 0.9;
          idle.y = (Math.random() - 0.5) * 0.5;
          idle.next = now + 1400 + Math.random() * 2600;
        }
        gx = idle.x;
        gy = idle.y;
      }
      // Speakers glance away briefly as a sentence starts, then come back to you.
      if (beat && beat.sinceStart < 0.55) {
        const k = Math.sin((beat.sinceStart / 0.55) * Math.PI);
        gx += 0.35 * k;
        gy -= 0.2 * k;
      }
      const ga = 1 - Math.exp(-dt / 0.07);
      gaze.x += (gx - gaze.x) * ga;
      gaze.y += (gy - gaze.y) * ga;
      if (now > sacc.next) {
        sacc.x = (Math.random() - 0.5) * 1.2;
        sacc.y = (Math.random() - 0.5) * 0.8;
        sacc.next = now + 450 + Math.random() * 900;
      }

      // ---- blink every 2-6 s (sometimes twice). More often while thinking or excited;
      // slower, heavier blinks when sad or concerned.
      const heavy = Math.max(0, cur.brow_tilt);
      const blinkMs = 160 + 80 * heavy;
      const blinkEvery = (mode === "thinking" ? 0.6 : 1) * (1 + 0.5 * heavy - 0.3 * cur.laugh);
      if (blinkStart < 0 && now > nextBlink && awake) blinkStart = now;
      let blink = 1;
      if (blinkStart >= 0) {
        const p = (now - blinkStart) / blinkMs;
        if (p >= 1) {
          blinkStart = -1;
          if (doubleBlink) {
            doubleBlink = false;
            nextBlink = now + 110;
          } else {
            doubleBlink = Math.random() < 0.18;
            nextBlink = now + (2000 + Math.random() * 4000) * blinkEvery;
          }
        } else blink = Math.abs(1 - 2 * p) ** 0.8;
      }

      // ---- body-language actions
      let armRaise = 0;
      let armSwing = 0;
      let handSwing = 0;
      let thumbs = false;
      let nodY = 0;
      let shakeX = 0;
      let shakeR = 0;
      let tiltExtra = 0;
      const act = awake ? actionRef.current : null;
      if (act) {
        const el = (now - act.startedAt) / 1000;
        const p = (el * 1000) / act.duration_ms;
        if (p >= 0 && p < 1) {
          const env = smooth(0, 0.16, p) * (1 - smooth(0.8, 1, p));
          const w = (hz: number, phase = 0) => Math.sin(el * 2 * Math.PI * hz + phase);
          switch (act.action) {
            case "wave":
              armRaise = env;
              armSwing = w(2.3) * 12 * env;
              handSwing = w(2.3, 0.9) * 10 * env;
              tiltExtra = 4 * env;
              break;
            case "thumbs_up":
              armRaise = env;
              thumbs = true;
              armSwing = w(3) * 2.5 * env;
              break;
            case "nod":
              nodY = w(2.4) * 7 * env;
              break;
            case "listen": // a small "mm-hm" nod while you talk
              nodY = Math.max(0, w(1.6)) * 3.5 * env;
              break;
            case "head_shake":
              shakeX = w(2.8) * 8 * env;
              shakeR = w(2.8) * 3 * env;
              break;
            case "tilt":
              tiltExtra = 9 * env;
              break;
          }
        }
      }

      // ---- head and body motion
      const breathe = Math.sin(t * 1.6);
      const laughBounce = cur.laugh * Math.abs(Math.sin(t * 14)) * -5;
      // Never perfectly still: tiny slow drifts on several unrelated rhythms.
      const drift = awake ? 1 : 0.3;
      const microX = drift * (1.0 * Math.sin(t * 0.82) + 0.6 * Math.sin(t * 1.83 + 1));
      const microY = drift * 0.8 * Math.sin(t * 1.07 + 2);
      const microR = drift * (0.7 * Math.sin(t * 0.69 + 0.5) + 0.3 * Math.sin(t * 1.61));
      // Talking: small nods on loud syllables and as each sentence starts; questions tilt.
      const talkNod = shape ? shape.open * 2.2 : 0;
      const startNod = beat && beat.sinceStart < 0.4 ? Math.sin((beat.sinceStart / 0.4) * Math.PI) * 2.5 : 0;
      const questionTilt = beat?.question ? 4 * smooth(0.55, 1, beat.progress) : 0;
      const headX = gaze.x * 3 + shakeX + cur.laugh * Math.sin(t * 9) * 1.5 + microX;
      const headY = breathe * 1.2 + laughBounce + nodY + microY + talkNod + startNod;
      const headR = cur.head_tilt + tiltExtra + shakeR + microR + questionTilt;
      set("head", "transform", `translate(${f(headX)} ${f(headY)}) rotate(${f(headR)} 200 300)`);
      set("torso", "transform", `translate(0 ${f(breathe * 0.8 + laughBounce * 0.3)})`);
      set("arm", "transform", `translate(0 ${f((1 - armRaise) * 300)}) rotate(${f(armSwing)} 340 470)`);
      set("hand", "transform", `rotate(${f(handSwing)} 330 318)`);
      set("palm", "opacity", thumbs ? "0" : "1");
      set("thumbs", "opacity", thumbs ? "1" : "0");

      // ---- emotion colour (ear LEDs, chest light, iris rims, stage glow)
      const nextColor = state?.face.color ?? "#64748b";
      if (nextColor !== color) {
        color = nextColor;
        for (const k of ["ledL", "ledR", "core", "coreGlow"]) N(k)?.style.setProperty("fill", color);
        for (const k of ["rimL", "rimR"]) N(k)?.style.setProperty("stroke", color);
        svgRef.current?.parentElement?.style.setProperty("--emotion", color);
      }
      set("coreGlow", "opacity", f(0.35 + 0.2 * Math.sin(t * 2.4)));

      // ---- eyes and brows
      const sq = cur.eye_squint;
      const tilt = cur.brow_tilt;
      const openness = Math.max(0, cur.eye_open);
      // Pupils widen with interest (a smile, raised brows, laughter).
      const interest = clamp(0.5 * sq + 0.4 * Math.max(0, cur.brow_raise) + 0.4 * cur.laugh, 0, 1);
      const pupil = 4.4 + 1.5 * interest;
      // Eyebrow flash as a sentence starts; brows rise at the end of a question.
      const flash = beat && beat.sinceStart < 0.35 ? (1 - beat.sinceStart / 0.35) * 0.35 : 0;
      const qRaise = beat?.question ? 0.3 * smooth(0.5, 1, beat.progress) : 0;
      for (const { key, cx, cy, s } of EYES) {
        const upOpen = 14 * openness * (1 - 0.35 * sq);
        const low = 8.5 * (1 - 0.8 * sq);
        // Closed: the upper lid comes down onto the lower lid's curve.
        const up = -low * 0.9 + (upOpen + low * 0.9) * blink;
        const droop = Math.max(0, tilt) * 5; // outer corner droops when sad or concerned
        const inner = [cx + s * EYE_W, cy + 1.5] as const;
        const outer = [cx - s * EYE_W, cy - 1 + droop] as const;
        const u1 = [cx - s * EYE_W * 0.55, cy - up * 1.33 + droop * 0.9] as const;
        const u2 = [cx + s * EYE_W * 0.35, cy - up * 1.33] as const;
        const l1 = [cx + s * EYE_W * 0.4, cy + low * 1.33] as const;
        const l2 = [cx - s * EYE_W * 0.5, cy + low * 1.33 + droop * 0.3] as const;
        const upper = `M ${P(outer)} C ${P(u1)} ${P(u2)} ${P(inner)}`;
        const shape = `${upper} C ${P(l1)} ${P(l2)} ${P(outer)} Z`;
        set(`eye${key}`, "d", shape);
        set(`clip${key}`, "d", shape);
        set(`lash${key}`, "d", upper);
        set(`lower${key}`, "d", `M ${P(inner)} C ${P(l1)} ${P(l2)} ${P(outer)}`);
        const lift = 8 + 2.5 * openness;
        const ctl1 = Math.min(u1[1], cy - 10) - lift;
        const ctl2 = Math.min(u2[1], cy - 10) - lift;
        set(
          `crease${key}`,
          "d",
          `M ${f(outer[0] + s * 2)} ${f(outer[1] - lift * 0.6)} C ${f(u1[0])} ${f(ctl1)} ${f(u2[0])} ${f(ctl2)} ${f(inner[0] - s * 5)} ${f(inner[1] - lift * 0.75)}`,
        );
        set(`caruncle${key}`, "cx", f(inner[0] - s * 2.5));
        set(`caruncle${key}`, "cy", f(inner[1] - 0.5));
        set(`iris${key}`, "transform", `translate(${f(gaze.x * 8 + sacc.x)} ${f(gaze.y * 4.5 + sacc.y)})`);
        set(`pupil${key}`, "r", f(pupil));

        // Brows: raised for surprise and curiosity; inner ends up when sad or concerned.
        // Thinking: one brow lifts a little ("hmm").
        const hmm = mode === "thinking" && key === "L" ? 0.28 : 0;
        const by = cy - 33 - (cur.brow_raise + flash + qRaise + hmm) * 9;
        const yIn = by - tilt * 9;
        const yOut = by + tilt * 3 + cur.brow_raise * 1.5;
        const bix = cx + s * 21;
        const box = cx - s * 27;
        const ax = cx - s * 5;
        const ay = Math.min(yIn, yOut) - 7 - cur.brow_raise * 2.5;
        set(
          `brow${key}`,
          "d",
          `M ${f(box)} ${f(yOut - 1.4)} Q ${f(ax)} ${f(ay - 3.2)} ${f(bix)} ${f(yIn - 3.8)} L ${f(bix)} ${f(yIn + 3.8)} Q ${f(ax)} ${f(ay + 3.6)} ${f(box)} ${f(yOut + 1.4)} Z`,
        );
      }

      // ---- mouth: lips, teeth and tongue, shaped by smile, opening, laughter and speech
      const c = cur.mouth_curve;
      const laughOpen = cur.laugh * (0.5 + 0.35 * Math.abs(Math.sin(t * 14)));
      const sh = shape ?? { open: 0, wide: 0, round: 0, teeth: 0 };
      const talking = sh.open > 0.02;
      const open = clamp(Math.max(cur.mouth_open, laughOpen, sh.open * 0.62, sh.teeth * 0.12), 0, 1);
      // Speech: "oo" rounds the lips, "ee" spreads them. Otherwise an open mouth is an "o".
      const oShape = talking ? sh.round : open * (1 - cur.laugh);
      const press = mode === "thinking" ? 0.6 : 0; // lips pressed while thinking
      const half = Math.max(12, 26 * (1 + 0.16 * c - 0.38 * oShape + 0.22 * sh.wide) * (1 - 0.08 * press));
      const cornerY = MOUTH_Y - c * 7;
      const mid = MOUTH_Y + c * 5;
      const topMid = mid - open * 6 - oShape * 4;
      const botMid = mid + open * 22;
      const topCtrl = 2 * topMid - cornerY;
      const botCtrl = 2 * botMid - cornerY;
      const L = 200 - half;
      const R = 200 + half;
      const interior = `M ${f(L)} ${f(cornerY)} Q 200 ${f(topCtrl)} ${f(R)} ${f(cornerY)} Q 200 ${f(botCtrl)} ${f(L)} ${f(cornerY)} Z`;
      set("mouth", "d", interior);
      set("mouthClip", "d", interior);
      const upperH = 7 * (1 - 0.3 * Math.max(0, c)) * (1 - 0.45 * press);
      const bowY = topMid - upperH;
      set(
        "lipUpper",
        "d",
        `M ${f(L)} ${f(cornerY)} C ${f(L + half * 0.45)} ${f(cornerY - upperH * 0.55)} ${f(200 - half * 0.22)} ${f(bowY - 2.5)} 200 ${f(bowY + 1.2)} C ${f(200 + half * 0.22)} ${f(bowY - 2.5)} ${f(R - half * 0.45)} ${f(cornerY - upperH * 0.55)} ${f(R)} ${f(cornerY)} Q 200 ${f(topCtrl)} ${f(L)} ${f(cornerY)} Z`,
      );
      const lowerH = 8.5 * (1 - 0.25 * Math.max(0, c)) * (1 - 0.45 * press);
      const lowerBot = botMid + lowerH;
      set(
        "lipLower",
        "d",
        `M ${f(L)} ${f(cornerY)} Q 200 ${f(botCtrl)} ${f(R)} ${f(cornerY)} Q 200 ${f(2 * lowerBot - cornerY)} ${f(L)} ${f(cornerY)} Z`,
      );
      set("lipShine", "cy", f(lowerBot - lowerH * 0.5));
      set("lipShine", "rx", f(half * 0.32));
      set("teethTop", "y", f(topMid - 2));
      set("teethTop", "height", f(7 + open * 3 + sh.teeth * 3));
      set("teethBottom", "y", f(botMid - 4 - open * 2));
      set("tongue", "cy", f(botMid));
      set("tongue", "rx", f(half * 0.55));
      set("tongue", "ry", f(2 + open * 6));

      // ---- cheeks rise with a real smile; expression lines
      set("blushL", "opacity", f(cur.cheek_glow * 0.5));
      set("blushR", "opacity", f(cur.cheek_glow * 0.5));
      set("blushL", "cy", f(254 - 5 * sq));
      set("blushR", "cy", f(254 - 5 * sq));
      // Smile folds from the nose to the mouth corners.
      const fold = clamp((c - 0.25) * 1.6, 0, 1) * 0.5 + cur.laugh * 0.3;
      set("foldL", "d", `M 183 253 Q ${f(L - 9)} ${f(cornerY - 9)} ${f(L - 3)} ${f(cornerY + 2)}`);
      set("foldR", "d", `M 217 253 Q ${f(R + 9)} ${f(cornerY - 9)} ${f(R + 3)} ${f(cornerY + 2)}`);
      set("foldL", "opacity", f(fold));
      set("foldR", "opacity", f(fold));
      // Forehead lines when the brows go up; worry lines between them when concerned.
      set("forehead", "opacity", f(clamp((cur.brow_raise + flash + qRaise - 0.3) * 1.8, 0, 1) * 0.45));
      set("worry", "opacity", f(clamp((tilt - 0.25) * 2, 0, 1) * 0.5));
      const fall = (t * 0.55) % 1;
      set("tear", "opacity", f(cur.tear * (1 - fall) * 0.9));
      set("tear", "transform", `translate(0 ${f(fall * 40)})`);

      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [stateRef, actionRef, voice]);

  return (
    <svg ref={svgRef} viewBox="0 0 400 470" className="avatar" role="img" aria-label="Animated AI companion">
      <defs>
        <radialGradient id={id("skin")} cx="0.46" cy="0.4" r="0.65">
          <stop offset="0" stopColor="#f6d3b8" />
          <stop offset="0.7" stopColor={SKIN} />
          <stop offset="1" stopColor="#d49c7c" />
        </radialGradient>
        <linearGradient id={id("hair")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#3b312c" />
          <stop offset="1" stopColor="#1d1816" />
        </linearGradient>
        <linearGradient id={id("suit")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#2e3d61" />
          <stop offset="1" stopColor="#182036" />
        </linearGradient>
        <linearGradient id={id("sclera")} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#d8ccc4" />
          <stop offset="0.45" stopColor="#fbf8f5" />
        </linearGradient>
        <radialGradient id={id("iris")} cx="0.5" cy="0.5" r="0.5">
          <stop offset="0" stopColor="#7fb3cf" />
          <stop offset="0.55" stopColor="#4a7d9c" />
          <stop offset="1" stopColor="#24465c" />
        </radialGradient>
        <filter id={id("soft")} x="-50%" y="-50%" width="200%" height="200%">
          <feGaussianBlur stdDeviation="6" />
        </filter>
        <filter id={id("glow")} x="-100%" y="-100%" width="300%" height="300%">
          <feGaussianBlur stdDeviation="4" />
        </filter>
        <clipPath id={id("clipL")}>
          <path ref={bind("clipL")} />
        </clipPath>
        <clipPath id={id("clipR")}>
          <path ref={bind("clipR")} />
        </clipPath>
        <clipPath id={id("mouthClip")}>
          <path ref={bind("mouthClip")} />
        </clipPath>
      </defs>

      {/* body */}
      <g ref={bind("torso")}>
        <path
          d="M 24 470 C 30 418 90 392 160 378 C 175 374 186 372 200 372 C 214 372 225 374 240 378 C 310 392 370 418 376 470 Z"
          fill={`url(#${id("suit")})`}
        />
        <path d="M 168 374 Q 200 402 232 374 Z" fill="#d9a483" />
        <path d="M 166 373 Q 200 404 234 373" stroke="#40527e" strokeWidth="4" fill="none" />
        <circle ref={bind("coreGlow")} cx="200" cy="436" r="20" className="avatar-color" filter={`url(#${id("glow")})`} />
        <circle cx="200" cy="436" r="15" fill="#151c2e" stroke="#40527e" strokeWidth="2.5" />
        <circle ref={bind("core")} cx="200" cy="436" r="8" className="avatar-color" />
      </g>

      {/* neck */}
      <path d="M 172 286 L 228 286 L 233 378 L 167 378 Z" fill="#dca788" />
      <ellipse cx="200" cy="304" rx="44" ry="15" fill="#000" opacity="0.13" />

      <g ref={bind("head")}>
        {/* ears with LED ear-pieces */}
        <ellipse cx="102" cy="212" rx="14" ry="27" fill="#dfab8b" />
        <path d="M 106 196 Q 94 211 104 230" stroke="#b77d61" strokeWidth="2.5" fill="none" strokeLinecap="round" />
        <circle cx="100" cy="214" r="8.5" fill="#aeb8cb" stroke="#6f7a93" strokeWidth="1.5" />
        <circle ref={bind("ledL")} cx="100" cy="214" r="3.6" className="avatar-color" />
        <ellipse cx="298" cy="212" rx="14" ry="27" fill="#dfab8b" />
        <path d="M 294 196 Q 306 211 296 230" stroke="#b77d61" strokeWidth="2.5" fill="none" strokeLinecap="round" />
        <circle cx="300" cy="214" r="8.5" fill="#aeb8cb" stroke="#6f7a93" strokeWidth="1.5" />
        <circle ref={bind("ledR")} cx="300" cy="214" r="3.6" className="avatar-color" />

        {/* face */}
        <path
          d="M 200 84 C 262 84 298 130 298 198 C 298 264 262 320 200 328 C 138 320 102 264 102 198 C 102 130 138 84 200 84 Z"
          fill={`url(#${id("skin")})`}
        />
        <ellipse ref={bind("blushL")} cx="146" cy="254" rx="21" ry="12" fill="#f08e8e" opacity="0" filter={`url(#${id("soft")})`} />
        <ellipse ref={bind("blushR")} cx="254" cy="254" rx="21" ry="12" fill="#f08e8e" opacity="0" filter={`url(#${id("soft")})`} />

        {/* nose */}
        <path d="M 193 214 C 195 232 191 244 189 252" stroke="#a86a50" strokeWidth="2" fill="none" opacity="0.35" strokeLinecap="round" />
        <path d="M 186 254 Q 191 262 200 262 Q 209 262 214 254" stroke="#a86a50" strokeWidth="2.2" fill="none" opacity="0.55" strokeLinecap="round" />
        <ellipse cx="193" cy="258" rx="3.4" ry="1.8" fill="#8c5546" opacity="0.5" />
        <ellipse cx="207" cy="258" rx="3.4" ry="1.8" fill="#8c5546" opacity="0.5" />
        <ellipse cx="201" cy="249" rx="5" ry="3.5" fill="#fff" opacity="0.18" />

        {/* expression lines (shown by the animation loop) */}
        <path ref={bind("foldL")} stroke="#a86a50" strokeWidth="1.8" fill="none" opacity="0" strokeLinecap="round" />
        <path ref={bind("foldR")} stroke="#a86a50" strokeWidth="1.8" fill="none" opacity="0" strokeLinecap="round" />
        <g ref={bind("forehead")} opacity="0" stroke="#a86a50" strokeWidth="1.4" fill="none" strokeLinecap="round">
          <path d="M 168 152 Q 200 145 232 152" />
          <path d="M 174 160 Q 200 154 226 160" />
        </g>
        <g ref={bind("worry")} opacity="0" stroke="#a86a50" strokeWidth="1.5" fill="none" strokeLinecap="round">
          <path d="M 195 166 Q 194 172 196 179" />
          <path d="M 205 166 Q 206 172 204 179" />
        </g>

        {/* eyes */}
        {EYES.map(({ key, cx, cy }) => (
          <g key={key}>
            <path ref={bind(`crease${key}`)} stroke="#a86a50" strokeWidth="1.8" fill="none" opacity="0.45" strokeLinecap="round" />
            <path ref={bind(`eye${key}`)} fill={`url(#${id("sclera")})`} />
            <g clipPath={`url(#${id(`clip${key}`)})`}>
              <g ref={bind(`iris${key}`)}>
                <circle cx={cx} cy={cy} r="11.5" fill={`url(#${id("iris")})`} />
                <circle ref={bind(`rim${key}`)} cx={cx} cy={cy} r="11.2" fill="none" strokeWidth="1.6" className="avatar-stroke" opacity="0.55" />
                <circle cx={cx} cy={cy} r="11.5" fill="none" stroke="#1b2f3d" strokeWidth="1.2" />
                <circle ref={bind(`pupil${key}`)} cx={cx} cy={cy} r="4.8" fill="#0b0b10" />
                <circle cx={cx + 3.6} cy={cy - 4} r="2.6" fill="#fff" opacity="0.95" />
                <circle cx={cx - 3} cy={cy + 3.4} r="1.2" fill="#fff" opacity="0.6" />
              </g>
            </g>
            <circle ref={bind(`caruncle${key}`)} r="2" fill="#e09a96" opacity="0.8" />
            <path ref={bind(`lash${key}`)} stroke="#2a1d18" strokeWidth="3.2" fill="none" strokeLinecap="round" />
            <path ref={bind(`lower${key}`)} stroke="#a86a50" strokeWidth="1.2" fill="none" opacity="0.45" />
            <path ref={bind(`brow${key}`)} fill="#3a2a23" />
          </g>
        ))}
        <path ref={bind("tear")} d="M 172 222 q 5 9 0 13 q -5 -4 0 -13 z" fill="#9bd8f5" opacity="0" />

        {/* mouth */}
        <path ref={bind("mouth")} fill="#4a1c22" stroke="#7d3b3f" strokeWidth="1.4" />
        <g clipPath={`url(#${id("mouthClip")})`}>
          <rect ref={bind("teethTop")} x="160" width="80" fill="#f7f3ee" />
          <rect ref={bind("teethBottom")} x="160" width="80" height="6" fill="#ece6de" />
          <ellipse ref={bind("tongue")} cx="200" fill="#c45a66" />
        </g>
        <path ref={bind("lipUpper")} fill="#b9636b" />
        <path ref={bind("lipLower")} fill="#c97880" />
        <ellipse ref={bind("lipShine")} cx="200" ry="1.6" fill="#fff" opacity="0.25" />

        {/* hair */}
        <path
          d="M 96 205 C 86 118 136 62 202 62 C 270 62 316 116 304 205 C 300 168 288 142 266 128 C 246 140 220 140 196 128 C 176 120 150 122 132 140 C 118 154 106 176 101 205 Z"
          fill={`url(#${id("hair")})`}
        />
        <path d="M 150 80 Q 200 64 252 80" stroke="#fff" strokeWidth="6" fill="none" opacity="0.07" strokeLinecap="round" />
      </g>

      {/* arm and hand for waving / thumbs up (parked below the frame when idle) */}
      <g ref={bind("arm")} transform="translate(0 300)">
        <path d="M 342 486 L 331 336" stroke="#24304d" strokeWidth="30" strokeLinecap="round" />
        <path d="M 331.6 344 L 330.4 334" stroke="#40527e" strokeWidth="32" />
        <g ref={bind("hand")}>
          <g ref={bind("palm")}>
            <rect x="309" y="272" width="42" height="46" rx="15" fill={SKIN} />
            <rect x="311" y="242" width="9.5" height="38" rx="4.75" fill={SKIN} transform="rotate(-8 316 280)" />
            <rect x="322" y="236" width="9.5" height="44" rx="4.75" fill={SKIN} transform="rotate(-2 327 280)" />
            <rect x="333" y="239" width="9.5" height="41" rx="4.75" fill={SKIN} transform="rotate(4 338 280)" />
            <rect x="343" y="248" width="8.5" height="32" rx="4.25" fill={SKIN} transform="rotate(10 347 280)" />
            <rect x="296" y="282" width="10" height="28" rx="5" fill={SKIN} transform="rotate(-38 306 300)" />
            <path d="M 318 300 Q 330 306 342 300" stroke="#b77d61" strokeWidth="1.4" fill="none" opacity="0.6" />
          </g>
          <g ref={bind("thumbs")} opacity="0">
            <rect x="311" y="280" width="40" height="36" rx="13" fill={SKIN} />
            <path d="M 318 290 H 346 M 318 299 H 346 M 318 308 H 344" stroke="#b77d61" strokeWidth="1.4" opacity="0.6" />
            <rect x="311" y="244" width="12" height="42" rx="6" fill={SKIN} />
            <rect x="313" y="247" width="8" height="7" rx="3" fill="#f3d2c2" />
          </g>
        </g>
      </g>
    </svg>
  );
});

function pickNums(face: FaceParams): Partial<Record<Num, number>> {
  const out: Partial<Record<Num, number>> = {};
  for (const k of NUM_KEYS) {
    const v = face[k];
    if (typeof v === "number" && Number.isFinite(v)) out[k] = v;
  }
  return out;
}
