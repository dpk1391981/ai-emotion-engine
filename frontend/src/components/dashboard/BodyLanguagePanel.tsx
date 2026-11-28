"use client";

import type { TrackedHand } from "@/lib/perception/handTracker";
import type { BodyStatusMsg, TimelineEventMsg } from "@/lib/protocol";

const GESTURES = new Set([
  "wave", "nod", "head_shake", "thumbs_up", "thumbs_down", "victory", "love",
  "hands_up", "clap", "shrug", "arms_crossed", "hands_on_face", "hands_on_head", "hand_on_chin",
  "slump", "lean_in", "lean_back",
]);

const HAND_SHAPE: Record<string, string> = {
  None: "Hand visible",
  Open_Palm: "Open palm",
  Closed_Fist: "Fist",
  Pointing_Up: "Pointing up",
  Thumb_Up: "Thumb up",
  Thumb_Down: "Thumb down",
  Victory: "Peace sign",
  ILoveYou: "\"I love you\" sign",
};

const RECENT_MS = 12_000;

interface Props {
  hands: TrackedHand[];
  live: boolean;
  timeline: TimelineEventMsg[];
  error: string | null;
  posture: BodyStatusMsg | null;
}

export function BodyLanguagePanel({ hands, live, timeline, error, posture }: Props) {
  const now = Date.now();
  const recent = timeline.filter((e) => e.source === "user" && GESTURES.has(e.label)).slice(0, 4);

  return (
    <section className="panel">
      <header className="panel-header">
        <h2>Body language</h2>
        <span className={`pill ${hands.length ? "pill-good" : "pill-muted"}`}>
          {!live ? "camera off" : hands.length ? `${hands.length} hand${hands.length > 1 ? "s" : ""}` : "no hands"}
        </span>
      </header>

      {error && <p className="error-text small">{error}</p>}

      <div className="chips">
        {hands.map((h, i) => (
          <span key={i} className={`chip ${h.gesture !== "None" ? "chip-on" : ""}`}>
            {HAND_SHAPE[h.gesture] ?? h.gesture}
            {h.gesture !== "None" && <span className="muted"> {Math.round(h.score * 100)}%</span>}
          </span>
        ))}
        {live && hands.length === 0 && <span className="muted small">Raise a hand into view.</span>}
      </div>

      <div className="subsection">
        <h3>Posture</h3>
        {posture?.present ? (
          <div className="chips">
            <span className={`chip ${posture.label !== "upright" ? "chip-on" : ""}`}>{posture.label}</span>
            <span className="muted small">
              lean {posture.lean > 0.15 ? "in" : posture.lean < -0.15 ? "back" : "neutral"}
            </span>
          </div>
        ) : (
          <p className="muted small">{live ? "Shoulders not in view. Sit back a little so your upper body shows." : "Camera off."}</p>
        )}
      </div>

      <div className="subsection">
        <h3>Recognised gestures</h3>
        {recent.length ? (
          <ul className="gesture-list">
            {recent.map((e) => (
              <li key={`${e.t}-${e.label}`} className={now - e.t < 2500 ? "fresh" : ""}>
                {e.text}
                {e.confidence != null && <span className="muted"> · {Math.round(e.confidence * 100)}%</span>}
                {now - e.t < RECENT_MS && <span className="muted small"> · just now</span>}
              </li>
            ))}
          </ul>
        ) : (
          <p className="muted small">Try waving, a thumbs up, hands up, clapping, a shrug, crossing your arms, or nodding.</p>
        )}
      </div>
    </section>
  );
}
