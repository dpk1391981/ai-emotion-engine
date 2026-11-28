"use client";

import type { FaceSignalsState } from "@/lib/perception/faceSignals";
import type { ExpressionEstimate, TimelineEventMsg, VoiceStatusMsg } from "@/lib/protocol";

/**
 * "What Arjun notices": everything the camera and mic pick up, live, so you can see it work.
 * Each row lights up the moment its signal shows: your expression, blinks and where you look,
 * eyebrow raises, nods and shakes, hand gestures (a handshake, a namaste), your tone of voice.
 * These are estimates of what is *shown*, never claims about what you feel.
 */
interface Props {
  open: boolean;
  onToggle: () => void;
  camLive: boolean;
  micLive: boolean;
  expression: ExpressionEstimate | null | undefined;
  signals: FaceSignalsState | null;
  timeline: TimelineEventMsg[];
  voice: VoiceStatusMsg | null;
}

const EXPR: Record<string, [string, string]> = {
  neutral: ["🙂", "Relaxed"],
  smiling: ["😊", "Smiling"],
  laughing: ["😄", "Laughing"],
  surprised: ["😮", "Surprised"],
  frowning: ["😠", "Frowning"],
  sad: ["😔", "Looking low"],
  fear: ["😟", "Looking worried"],
  disgust: ["😖", "Looking put off"],
  contempt: ["😏", "Smirking"],
};
const HEAD: Record<string, string> = { nod: "Nodding (yes)", head_shake: "Shaking head (no)" };
const HANDS: Record<string, string> = {
  handshake: "🤝 Handshake", namaste: "🙏 Namaste", wave: "👋 Waving", thumbs_up: "👍 Thumbs up",
  thumbs_down: "👎 Thumbs down", victory: "✌️ Peace sign", love: "🤟 Love sign", clap: "👏 Clapping",
  hands_up: "🙌 Hands up", shrug: "🤷 Shrug",
};
const VOICE: Record<string, string> = {
  laughing: "Laughing", calm: "Calm", soft: "Soft, quiet", agitated: "Tense, loud", silent: "Quiet",
};
const GAZE: Record<string, string> = {
  at_you: "Looking at Arjun", away: "Looking away", down: "Looking down", none: "—",
};

function latest(timeline: TimelineEventMsg[], names: Record<string, string> | Set<string>, withinMs: number) {
  const now = Date.now();
  for (const e of timeline) {
    if (now - e.t > withinMs) break;
    const has = names instanceof Set ? names.has(e.label) : e.label in names;
    if (e.source === "user" && has) return e;
  }
  return null;
}

export function SignalsCard({ open, onToggle, camLive, micLive, expression, signals, timeline, voice }: Props) {
  const now = performance.now();
  const e = expression;
  const shown = e && e.confidence >= 0.3 ? e.dominant : "neutral";
  const [emoji, word] = EXPR[shown] ?? EXPR.neutral!;
  const exprOn = camLive && shown !== "neutral";
  const blink = signals ? now - signals.lastBlinkAt < 350 : false;
  const flash = latest(timeline, new Set(["eyebrow_flash"]), 2500);
  const browOn = Boolean(flash) || (signals ? now - signals.browRaisedAt < 600 : false);
  const head = latest(timeline, HEAD, 3000);
  const hand = latest(timeline, HANDS, 5000);
  const wink = latest(timeline, new Set(["wink"]), 2500);
  // Tipping the head back to laugh is not looking away.
  const gazeOff = (signals?.gaze === "away" || signals?.gaze === "down") && shown !== "laughing";
  const gazeLabel = !signals || signals.gaze === "none" ? "none" : gazeOff ? signals.gaze : "at_you";
  const tone = voice && voice.dominant !== "silent" && voice.confidence >= 0.35 ? voice.dominant : "silent";

  return (
    <aside className={`signals-card ${open ? "open" : ""}`} aria-label="What Arjun notices">
      <button className="signals-head" onClick={onToggle} aria-expanded={open}>
        <span>What Arjun notices</span>
        <span className="signals-chevron" aria-hidden="true">{open ? "▾" : "▸"}</span>
      </button>
      {open && (
        <ul className="signals-list">
          {!camLive ? (
            <li className="sig muted-row">Camera off: start it to share your expressions.</li>
          ) : (
            <>
              <li className={`sig ${exprOn ? "on" : ""}`}>
                <i aria-hidden="true">{emoji}</i>
                <span>{word}</span>
                {e && shown !== "neutral" && <b>{Math.round(100 * (e.scores[shown as keyof typeof e.scores] ?? e.intensity))}%</b>}
              </li>
              <li className={`sig ${blink ? "flash" : ""} ${gazeOff ? "on" : ""}`}>
                <i aria-hidden="true">👁</i>
                <span>{signals?.eyesClosed ? "Eyes closed" : GAZE[gazeLabel]}</span>
                <b title="Blinks counted">{signals?.blinks ?? 0} blinks</b>
              </li>
              <li className={`sig ${browOn || wink ? "on" : ""}`}>
                <i aria-hidden="true">〰</i>
                <span>{wink ? "Wink 😉" : flash ? "Eyebrow flash!" : browOn ? "Eyebrows raised" : "Eyebrows relaxed"}</span>
              </li>
              <li className={`sig ${head ? "on" : ""}`}>
                <i aria-hidden="true">↕</i>
                <span>{head ? HEAD[head.label] : "Head steady"}</span>
              </li>
              <li className={`sig ${hand ? "on" : ""}`}>
                <i aria-hidden="true">✋</i>
                <span>{hand ? HANDS[hand.label] : "No hand gesture"}</span>
              </li>
            </>
          )}
          {micLive && (
            <li className={`sig ${tone === "laughing" ? "on" : ""}`}>
              <i aria-hidden="true">🎙</i>
              <span>{tone === "silent" ? "Voice: quiet" : `Voice: ${VOICE[tone] ?? tone}`}</span>
            </li>
          )}
        </ul>
      )}
    </aside>
  );
}
