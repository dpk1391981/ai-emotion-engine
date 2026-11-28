"use client";

import { useEffect, useRef, useState } from "react";
import type { CalibrationLabel, CalibrationResultMsg } from "@/lib/protocol";

/**
 * "Teach Arjun your face": about 45 seconds of showing expressions on cue. The engine learns
 * your resting face and how strongly you show each expression, then reports how well your
 * expressions are recognised before and after. The profile stays in this browser.
 */
const STEPS: { label: CalibrationLabel; say: string; hint: string; s: number }[] = [
  { label: "neutral", say: "Relax your face", hint: "Look at the camera, no expression", s: 5 },
  { label: "smiling", say: "Give a big smile", hint: "A real smile, like seeing a friend", s: 4 },
  { label: "laughing", say: "Laugh!", hint: "Ha ha ha — mouth open", s: 4 },
  { label: "sad", say: "Make a sad face", hint: "Corners of the mouth down, brows up", s: 4 },
  { label: "surprised", say: "Look surprised", hint: "Eyebrows up, eyes wide, mouth open", s: 4 },
  { label: "frowning", say: "Look annoyed", hint: "Frown, brows down and together", s: 4 },
  { label: "nod", say: "Nod your head", hint: "Yes, yes, yes", s: 4 },
  { label: "head_shake", say: "Shake your head", hint: "No, no, no", s: 4 },
];
const READY_S = 1.6;
const NAMES: Record<string, string> = {
  neutral: "Neutral", smiling: "Smile", laughing: "Laugh", sad: "Sad", surprised: "Surprised",
  frowning: "Annoyed", nod: "Nod", head_shake: "Head shake",
};

interface Props {
  open: boolean;
  camLive: boolean;
  result: CalibrationResultMsg | null;
  onStartCamera: () => void;
  onStep: (label: CalibrationLabel) => void;
  onForget: () => void;
  onClose: () => void;
}

type Phase = { kind: "intro" } | { kind: "ready" | "show"; i: number; t0: number } | { kind: "learning" } | { kind: "result" };

export function FaceTeach({ open, camLive, result, onStartCamera, onStep, onForget, onClose }: Props) {
  const [phase, setPhase] = useState<Phase>({ kind: "intro" });
  const [, force] = useState(0);
  const stepRef = useRef(onStep);
  stepRef.current = onStep;

  useEffect(() => {
    if (open) setPhase({ kind: "intro" });
  }, [open]);

  // The script: ready (pause) -> show (record) -> next … -> done.
  useEffect(() => {
    if (phase.kind !== "ready" && phase.kind !== "show") return;
    const step = STEPS[phase.i]!;
    const dur = (phase.kind === "ready" ? READY_S : step.s) * 1000;
    const tick = setInterval(() => force((n) => n + 1), 100);
    const next = setTimeout(() => {
      if (phase.kind === "ready") {
        stepRef.current(step.label);
        setPhase({ kind: "show", i: phase.i, t0: performance.now() });
      } else if (phase.i + 1 < STEPS.length) {
        stepRef.current("pause");
        setPhase({ kind: "ready", i: phase.i + 1, t0: performance.now() });
      } else {
        stepRef.current("done");
        setPhase({ kind: "learning" });
      }
    }, dur);
    return () => { clearTimeout(next); clearInterval(tick); };
  }, [phase]);

  useEffect(() => {
    if (phase.kind === "learning" && result) setPhase({ kind: "result" });
  }, [phase.kind, result]);

  if (!open) return null;
  const cancel = () => {
    if (phase.kind === "ready" || phase.kind === "show") stepRef.current("cancel");
    onClose();
  };

  let body: React.ReactNode;
  if (phase.kind === "intro") {
    body = (
      <>
        <h2>Teach Arjun your face</h2>
        <p>Everyone shows feelings a little differently. In about 45 seconds you show a few
          expressions on cue, and Arjun learns how <em>your</em> face shows them.</p>
        <p className="muted small">Only numbers about your face are kept, in this browser. You can forget them any time.</p>
        {camLive ? (
          <button className="btn btn-primary" onClick={() => { stepRef.current("pause"); setPhase({ kind: "ready", i: 0, t0: performance.now() }); }}>Start</button>
        ) : (
          <button className="btn btn-primary" onClick={onStartCamera}>Start camera first</button>
        )}
      </>
    );
  } else if (phase.kind === "ready" || phase.kind === "show") {
    const step = STEPS[phase.i]!;
    const dur = (phase.kind === "ready" ? READY_S : step.s) * 1000;
    const p = Math.min(1, (performance.now() - phase.t0) / dur);
    body = (
      <>
        <p className="teach-count">{phase.i + 1} / {STEPS.length}</p>
        <p className="teach-say">{phase.kind === "ready" ? "Get ready…" : step.say}</p>
        <p className="teach-hint">{phase.kind === "ready" ? `Next: ${step.say.toLowerCase()}` : step.hint}</p>
        <div className={`teach-bar ${phase.kind}`}><span style={{ width: `${p * 100}%` }} /></div>
      </>
    );
  } else if (phase.kind === "learning") {
    body = <p className="teach-say">Learning your face…</p>;
  } else {
    body = result && result.ok ? (
      <>
        <h2>Arjun knows your face now</h2>
        <table className="teach-table">
          <thead><tr><th>You showed</th><th>Before</th><th>Now</th></tr></thead>
          <tbody>
            {Object.entries(result.report).map(([k, r]) => (
              <tr key={k}>
                <td>{NAMES[k] ?? k}</td>
                <td>{r.before}%</td>
                <td className={r.after < 0 ? "" : r.after >= r.before ? "good" : "warn"}>
                  {r.after < 0 ? "tuned to you" : `${r.after}%`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted small">How often each expression was recognised during the session, before and after learning your face.</p>
        {result.notes.map((n) => <p key={n} className="notice">{n}</p>)}
        <div className="teach-actions">
          <button className="btn btn-primary" onClick={onClose}>Done</button>
          <button className="btn btn-ghost" onClick={() => setPhase({ kind: "intro" })}>Do it again</button>
        </div>
      </>
    ) : (
      <>
        <h2>Let&apos;s try again</h2>
        {(result?.notes ?? []).map((n) => <p key={n}>{n}</p>)}
        <button className="btn btn-primary" onClick={() => setPhase({ kind: "intro" })}>Try again</button>
      </>
    );
  }

  return (
    <div className="teach-overlay" role="dialog" aria-modal="true" aria-label="Teach Arjun your face">
      <div className="teach-card">
        {body}
        {phase.kind !== "result" && <button className="teach-close" onClick={cancel} aria-label="Cancel">✕</button>}
        {phase.kind === "result" && result?.ok && (
          <button className="link-btn small" onClick={() => { onForget(); onClose(); }}>Forget my face profile</button>
        )}
      </div>
    </div>
  );
}
