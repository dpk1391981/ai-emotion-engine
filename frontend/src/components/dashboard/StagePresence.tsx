"use client";

import { useEffect, useRef, type RefObject } from "react";
import type { AvatarVoice } from "@/lib/expression/voice";
import type { MicTracker } from "@/lib/audio/micTracker";

/**
 * What Arjun is doing right now, always visible during a call: a small live waveform and a
 * word. Listening (bars follow your voice), Thinking (a soft shimmer), Speaking (bars follow
 * his voice). Below it, how he feels (simulated) and what he sees on your face (an estimate).
 */
export type Presence = "offline" | "off" | "connecting" | "listening" | "hearing" | "thinking" | "speaking";

const LABEL: Record<Presence, string> = {
  offline: "Engine offline",
  off: "Ready",
  connecting: "Connecting…",
  listening: "Listening",
  hearing: "Hearing you",
  thinking: "Thinking",
  speaking: "Speaking",
};

const BARS = 5;

interface Props {
  presence: Presence;
  voice: AvatarVoice | null;
  micRef: RefObject<MicTracker | null>;
  feeling: string | null;
  feelingColor: string | undefined;
  seen: string | null;
}

export function StagePresence({ presence, voice, micRef, feeling, feelingColor, seen }: Props) {
  const bars = useRef<(HTMLSpanElement | null)[]>([]);
  const presenceRef = useRef(presence);
  presenceRef.current = presence;

  useEffect(() => {
    let raf = 0;
    const lv = new Array<number>(BARS).fill(0.15);
    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      const p = presenceRef.current;
      const t = now / 1000;
      let level = 0;
      if (p === "speaking") level = voice?.lastLevel ?? 0;
      else if (p === "hearing" || p === "listening") {
        const db = micRef.current?.latest?.level_db ?? -80;
        level = Math.max(0, Math.min(1, (db + 58) / 40));
      }
      for (let i = 0; i < BARS; i++) {
        let target: number;
        if (p === "thinking") target = 0.25 + 0.35 * (0.5 + 0.5 * Math.sin(t * 5 - i * 0.9));
        else if (p === "connecting") target = 0.2 + 0.25 * (0.5 + 0.5 * Math.sin(t * 2.4 - i * 0.6));
        else if (p === "speaking" || p === "hearing" || p === "listening") {
          // centre bars a little taller, each with its own flutter, like a voice
          const shape = 1 - Math.abs(i - (BARS - 1) / 2) / BARS;
          const flutter = 0.65 + 0.35 * Math.sin(t * (9 + i * 2.3) + i);
          target = 0.14 + level * shape * flutter * 1.15;
          if (p === "listening" && level < 0.05) target = 0.14 + 0.06 * (0.5 + 0.5 * Math.sin(t * 1.6 - i * 0.7));
        } else target = 0.12;
        lv[i]! += (target - lv[i]!) * 0.35;
        const el = bars.current[i];
        if (el) el.style.transform = `scaleY(${Math.min(1, lv[i]!).toFixed(3)})`;
      }
    };
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [voice, micRef]);

  return (
    <div className={`stage-presence p-${presence}`} role="status" aria-live="polite">
      <div className="presence-main">
        <span className="presence-wave" aria-hidden="true">
          {Array.from({ length: BARS }, (_, i) => (
            <span key={i} ref={(el) => { bars.current[i] = el; }} />
          ))}
        </span>
        <span className="presence-label">
          <b>Arjun</b> · {LABEL[presence]}
        </span>
      </div>
      {(feeling || seen) && (
        <div className="presence-sub">
          {feeling && (
            <span title="His simulated emotion">
              <i className="presence-dot" style={{ background: feelingColor }} /> Feeling {feeling.toLowerCase()}
            </span>
          )}
          {seen && <span title="An estimate of your visible expression, not your feelings">You look {seen}</span>}
        </div>
      )}
    </div>
  );
}
