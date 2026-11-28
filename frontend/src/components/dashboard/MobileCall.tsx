"use client";

import type { ReactNode } from "react";
import type { ChatItem } from "@/hooks/useEngineSocket";

/**
 * The call view (every screen size): the AI human fills the window, your camera floats in a
 * corner, a control dock sits at the bottom with live captions above it, and what he is
 * doing (listening, thinking, speaking) is always visible. Before the first call, a short
 * welcome explains what happens and starts the call in one tap.
 */
interface Props {
  camLive: boolean;
  micLive: boolean;
  talkLabel: string;
  chat: ChatItem[];
  chatOpen: boolean;
  onCamera: () => void;
  onMic: () => void;
  onChat: () => void;
  onDetails: () => void;
  onTeach: () => void;
  /** The presence indicator (StagePresence). */
  presence: ReactNode;
  /** Show the welcome card (nothing started yet). */
  welcome: boolean;
  onStartCall: () => void;
  onJustChat: () => void;
  online: boolean;
  /** What you say goes to OpenAI (Realtime call, or its speech-to-text). */
  voiceCloud?: boolean;
}

const Icon = {
  cam: (on: boolean) => (
    <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 7.5A2.5 2.5 0 0 1 5.5 5h8A2.5 2.5 0 0 1 16 7.5v1.3l3.6-2.2a1 1 0 0 1 1.4.9v9a1 1 0 0 1-1.4.9L16 15.2v1.3a2.5 2.5 0 0 1-2.5 2.5h-8A2.5 2.5 0 0 1 3 16.5z" fill="currentColor" />{!on && <path d="M3 3l18 18" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />}</svg>
  ),
  mic: (on: boolean) => (
    <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a3 3 0 0 1 3 3v6a3 3 0 0 1-6 0V6a3 3 0 0 1 3-3zm-7 9a1 1 0 0 1 2 0 5 5 0 0 0 10 0 1 1 0 1 1 2 0 7 7 0 0 1-6 6.93V21a1 1 0 1 1-2 0v-2.07A7 7 0 0 1 5 12z" fill="currentColor" />{!on && <path d="M3 3l18 18" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" />}</svg>
  ),
  chat: () => (
    <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3h11A2.5 2.5 0 0 1 20 5.5v8a2.5 2.5 0 0 1-2.5 2.5H10l-4.4 3.5A1 1 0 0 1 4 18.7z" fill="currentColor" /></svg>
  ),
  face: () => (
    <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3a9 9 0 1 1 0 18 9 9 0 0 1 0-18zm-3.2 6.2a1.3 1.3 0 1 0 0 2.6 1.3 1.3 0 0 0 0-2.6zm6.4 0a1.3 1.3 0 1 0 0 2.6 1.3 1.3 0 0 0 0-2.6zM7.9 14a.9.9 0 0 0-.7 1.4 5.8 5.8 0 0 0 9.6 0 .9.9 0 0 0-.7-1.4z" fill="currentColor" /></svg>
  ),
  more: () => (
    <svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="5" cy="12" r="2" fill="currentColor" /><circle cx="12" cy="12" r="2" fill="currentColor" /><circle cx="19" cy="12" r="2" fill="currentColor" /></svg>
  ),
};

/** A short haptic tick, like native call buttons (Android Chrome; a no-op elsewhere). */
function tap<T extends unknown[]>(fn: (...a: T) => void) {
  return (...a: T) => {
    try { navigator.vibrate?.(8); } catch { /* not supported */ }
    fn(...a);
  };
}

export function MobileCall({
  camLive, micLive, talkLabel, chat, chatOpen, onCamera, onMic, onChat, onDetails, onTeach,
  presence, welcome, onStartCall, onJustChat, online, voiceCloud = false,
}: Props) {
  // Captions: what he is saying now, or what you are saying.
  const caption = chat[chat.length - 1] ?? null;
  return (
    <>
      <div className="stage-brand" aria-hidden="true">
        <span className={`brand-dot ${online ? "on" : ""}`} /> AEE <span>· Artificial Emotion Engine</span>
      </div>
      {presence}
      {welcome && (
        <div className="call-welcome" role="dialog" aria-label="Start a call with Arjun">
          <p className="welcome-kicker">Namaste 🙏</p>
          <h2>Talk with Arjun, face to face</h2>
          <p className="welcome-text">
            He sees your expressions and hears your tone, then reacts like a friend would: a smile back,
            a laugh, a kind word when you look low. Talk in Hindi, English or both: he answers in yours.{" "}
            {voiceCloud
              ? "Your camera is read on this device and nothing is recorded; what you say goes to OpenAI so he can understand and answer."
              : "Camera and mic are processed on this device; nothing is recorded."}
          </p>
          <div className="welcome-actions">
            <button className="btn btn-primary btn-big" onClick={tap(onStartCall)} disabled={!online}>
              Start video call
            </button>
            <button className="btn btn-ghost btn-big" onClick={tap(onJustChat)}>Just type</button>
          </div>
          {!online && <p className="welcome-note">The engine is offline: run ./start.sh</p>}
        </div>
      )}
      {caption && !chatOpen && !welcome && (
        <div className={`call-caption ${caption.role === "user" ? "you" : ""}`} aria-live="polite">
          {caption.role === "user" && <span className="call-caption-who">You</span>}
          {caption.text}
        </div>
      )}
      <nav className="call-bar" aria-label="Call controls">
        <button className={`call-btn ${camLive ? "on" : "off"}`} onClick={tap(onCamera)} aria-pressed={camLive}>
          {Icon.cam(camLive)}
          <span>{camLive ? "Camera" : "Camera off"}</span>
        </button>
        <button className={`call-btn ${micLive ? "on" : "off"}`} onClick={tap(onMic)} aria-pressed={micLive}>
          {Icon.mic(micLive)}
          <span>{talkLabel}</span>
        </button>
        <button className={`call-btn ${chatOpen ? "active" : ""}`} onClick={tap(onChat)} aria-pressed={chatOpen}>
          {Icon.chat()}
          <span>Chat</span>
        </button>
        <button className="call-btn" onClick={tap(onTeach)}>
          {Icon.face()}
          <span>Teach face</span>
        </button>
        <button className="call-btn" onClick={tap(onDetails)}>
          {Icon.more()}
          <span>Details</span>
        </button>
      </nav>
    </>
  );
}
