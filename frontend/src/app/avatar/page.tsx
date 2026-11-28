"use client";

/**
 * Avatar studio: try every gesture and emotion of the 3D avatar without a camera.
 * URL options (used by tests): ?action=wave&emotion=happy
 */
import { StageBackdrop } from "@/components/avatar/StageBackdrop";
import { useEffect, useRef, useState } from "react";
import { HumanAvatar3D } from "@/components/avatar/HumanAvatar3D";
import type { ActiveAction } from "@/hooks/useEngineSocket";
import type { AIActionName, AIStateMsg, FaceParams } from "@/lib/protocol";

const ACTIONS: AIActionName[] = [
  "wave", "thumbs_up", "celebrate", "clap", "shrug", "comfort", "calm_down", "open_arms", "think", "namaste", "laugh", "handshake", "eyebrow_flash", "wink",
  "nod", "head_shake", "tilt", "dance", "spin", "bow", "salute", "flex", "flying_kiss",
];

const NEUTRAL: FaceParams = {
  mouth_curve: 0.2, mouth_open: 0, brow_raise: 0, brow_tilt: 0, eye_open: 1, eye_squint: 0,
  head_tilt: 0, cheek_glow: 0, laugh: 0, tear: 0, color: "#64748b", mode: "idle",
};
const EMOTIONS: Record<string, Partial<FaceParams>> = {
  neutral: {},
  smile: { mouth_curve: 0.7, eye_squint: 0.3, cheek_glow: 0.4, color: "#facc15" },
  laugh: { mouth_curve: 0.9, laugh: 0.9, eye_squint: 0.7, cheek_glow: 0.6, color: "#facc15" },
  sad: { mouth_curve: -0.55, brow_tilt: 0.95, eye_open: 0.85, head_tilt: 6, color: "#60a5fa" },
  surprised: { brow_raise: 1, mouth_open: 0.6, eye_open: 1.2, color: "#f472b6" },
  caring: { mouth_curve: 0.25, brow_tilt: 0.45, head_tilt: 6, color: "#34d399" },
  annoyed: { mouth_curve: -0.35, brow_raise: -0.9, eye_squint: 0.4, color: "#f87171" },
};

export default function AvatarStudio() {
  const stateRef = useRef<AIStateMsg | null>(null);
  const actionRef = useRef<ActiveAction | null>(null);
  const [emotion, setEmotion] = useState("neutral");
  const [ready, setReady] = useState<boolean | null>(null);
  const seq = useRef(0);

  const play = (action: AIActionName, durationMs = 3000) => {
    actionRef.current = {
      type: "ai.action", action, duration_ms: durationMs, id: ++seq.current,
      startedAt: performance.now(),
    } as ActiveAction;
  };

  useEffect(() => {
    const q = new URLSearchParams(location.search);
    if (q.get("emotion")) setEmotion(q.get("emotion")!);
  }, []);
  useEffect(() => {
    // ?action=… repeats one gesture once the model is showing (for screenshots).
    const a = new URLSearchParams(location.search).get("action") as AIActionName | null;
    if (!a || !ready) return;
    play(a, 6000);
    const timer = setInterval(() => play(a, 6000), 6200);
    return () => clearInterval(timer);
  }, [ready]);

  // For tests: window.aeeHold("namaste", 1.2) freezes a gesture at 1.2 s into it (full
  // strength), so a pose can be rendered exactly; aeeHold(null) lets go.
  // window.__aee3d.orbit = 1.2 looks from the side.
  useEffect(() => {
    let hold: { action: AIActionName; at: number; ms?: number } | null = null;
    const w = window as unknown as { aeeHold: (a: AIActionName | null, at?: number, ms?: number) => void };
    // `ms`: the gesture's real length, to see it fading in or out at `at`.
    w.aeeHold = (a, at = 1, ms) => { hold = a ? { action: a, at, ms } : null; if (!a) actionRef.current = null; };
    // window.aeePlay("dance", 5600) plays a gesture once at its real length (demo recordings).
    (window as unknown as { aeePlay: (a: AIActionName, ms: number) => void }).aeePlay = (a, ms) => { hold = null; play(a, ms); };
    const timer = setInterval(() => {
      if (!hold) return;
      actionRef.current = {
        type: "ai.action", action: hold.action, duration_ms: hold.ms ?? Math.max(1000, hold.at * 2000), id: 999,
        startedAt: performance.now() - hold.at * 1000,
      } as ActiveAction;
    }, 30);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    stateRef.current = {
      type: "ai.state", emotions: {} as AIStateMsg["emotions"], dominant: "calmness", intensity: 0.5,
      valence: 0, arousal: 0, mood: 0, reason: "", face: { ...NEUTRAL, ...EMOTIONS[emotion] },
    } as AIStateMsg;
  }, [emotion]);

  return (
    <main className="studio">
      <h1>Avatar studio</h1>
      <div className="avatar-stage studio-stage">
        <StageBackdrop />
        <HumanAvatar3D stateRef={stateRef} actionRef={actionRef} voice={null} online onReady={setReady} />
      </div>
      <p className="muted small" data-ready={String(ready)}>
        {ready === null ? "Loading the 3D avatar…" : ready ? "3D avatar ready." : "3D avatar unavailable (WebGL or model missing)."}
      </p>
      <div className="studio-row">
        {ACTIONS.map((a) => (
          <button key={a} className="btn btn-ghost btn-small" onClick={() => play(a)}>{a.replace("_", " ")}</button>
        ))}
      </div>
      <div className="studio-row">
        {Object.keys(EMOTIONS).map((e) => (
          <button key={e} className={`btn btn-small ${e === emotion ? "btn-primary" : "btn-ghost"}`} onClick={() => setEmotion(e)}>{e}</button>
        ))}
      </div>
    </main>
  );
}
