"use client";

import type { RealtimeCallState } from "@/lib/conversation/realtimeCall";
import { useEffect, useRef, useState, type FormEvent } from "react";
import type { ChatItem } from "@/hooks/useEngineSocket";
import type { MicStatus } from "@/lib/audio/micTracker";
import type { ConversationStatusMsg } from "@/lib/protocol";

const STATE_LABEL: Record<string, string> = {
  idle: "Ready",
  listening: "Listening…",
  transcribing: "Hearing you…",
  thinking: "Thinking…",
  speaking: "Speaking",
};

interface Props {
  status: ConversationStatusMsg | null;
  chat: ChatItem[];
  listen: boolean;
  remember: boolean;
  micLive: boolean;
  micStatus: MicStatus;
  micError: string | null;
  onStartMic: () => void;
  userSpeaking: boolean;
  online: boolean;
  onListen: (on: boolean) => void;
  onRemember: (on: boolean) => void;
  onForget: () => void;
  onSay: (text: string) => void;
  realtime: {
    available: boolean;
    pref: boolean;
    state: RealtimeCallState;
    error: string | null;
    onPref: (on: boolean) => void;
    onStart: () => void;
    onEnd: () => void;
  };
}

const RT_STATE: Record<RealtimeCallState, string> = {
  off: "", connecting: "connecting…", idle: "listening", listening: "hearing you",
  thinking: "thinking…", speaking: "talking", error: "",
};

export function ConversationPanel({
  status, chat, listen, remember, micLive, micStatus, micError, onStartMic, userSpeaking, online,
  onListen, onRemember, onForget, onSay, realtime: rt,
}: Props) {
  const [text, setText] = useState("");
  const [confirmForget, setConfirmForget] = useState(false);
  const listRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = listRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [chat]);

  const submit = (e: FormEvent) => {
    e.preventDefault();
    const t = text.trim();
    if (!t) return;
    onSay(t);
    setText("");
  };

  const state = status?.state ?? "idle";
  const shownState = state === "idle" && listen && micLive && userSpeaking ? "listening" : state;
  const local = status?.stt === "local-whisper";
  const model = !status ? "—" : status.offline ? "Offline mode" : `${status.llm === "openai" ? "OpenAI" : status.llm} · ${status.llm_model}`;

  return (
    <section className="panel conversation">
      <header className="panel-header">
        <h2>Conversation</h2>
        <div className="panel-actions">
          <span
            className={`pill ${status?.offline ? "pill-muted" : "pill-good"}`}
            title={status?.offline ? "Simple built-in replies. Add AEE_OPENAI_API_KEY in backend/.env for natural conversation." : "Language model"}
          >
            {model}
          </span>
          <span className={`pill ${shownState === "idle" ? "pill-muted" : "pill-warn"}`}>{STATE_LABEL[shownState]}</span>
        </div>
      </header>

      <div className="consent">
        {rt.available && (
          <div className="rt-row">
            <label className="toggle-row">
              <input type="checkbox" checked={rt.pref} onChange={(e) => rt.onPref(e.target.checked)} disabled={!online} />
              <span>
                <strong>⚡ Realtime voice</strong>
                <span className="muted small"> Fastest and most natural: he answers in under a second. During a call your voice goes to OpenAI.</span>
              </span>
            </label>
            {rt.pref && (rt.state === "off" || rt.state === "error" ? (
              <button className="btn btn-primary" onClick={rt.onStart} disabled={!online}>Start voice call</button>
            ) : (
              <button className="btn btn-danger" onClick={rt.onEnd}>End call · {RT_STATE[rt.state]}</button>
            ))}
            {rt.error && <p className="notice">{rt.error}</p>}
          </div>
        )}
        <label className="toggle-row">
          <input type="checkbox" checked={listen} onChange={(e) => onListen(e.target.checked)} disabled={!online} />
          <span>
            <strong>Hear my words</strong>
            <span className="muted small">
              {local
                ? " Your speech is turned into text on this computer. Audio isn't stored."
                : status?.stt === "openai"
                  ? " Your speech is sent to OpenAI to be turned into text."
                  : " Speech-to-text isn't available; you can still type."}
            </span>
          </span>
        </label>
        <label className="toggle-row">
          <input type="checkbox" checked={remember} onChange={(e) => onRemember(e.target.checked)} disabled={!online} />
          <span>
            <strong>Remember our chats</strong>
            <span className="muted small"> Kept on this computer between sessions.</span>
          </span>
          {remember &&
            (confirmForget ? (
              <span className="forget-confirm">
                Delete all memory?{" "}
                <button className="btn btn-danger btn-small" onClick={() => { onForget(); setConfirmForget(false); }}>Delete</button>{" "}
                <button className="btn btn-ghost btn-small" onClick={() => setConfirmForget(false)}>Keep</button>
              </span>
            ) : (
              <button className="btn btn-ghost btn-small" onClick={() => setConfirmForget(true)}>Forget</button>
            ))}
        </label>
      </div>

      {listen && micStatus !== "live" && (
        <p className={`notice mic-notice${micStatus === "error" ? " mic-error" : ""}`}>
          {micStatus === "requesting"
            ? "Turning on the microphone…"
            : micStatus === "error"
              ? (micError ?? "The microphone could not start.")
              : "The microphone is off, so I can't hear you yet."}
          {micStatus !== "requesting" && (
            <button className="btn btn-primary btn-small" onClick={onStartMic}>
              {micStatus === "error" ? "Try again" : "Turn on mic"}
            </button>
          )}
        </p>
      )}
      {!listen && online && micLive && status?.stt && status.stt !== "none" && (
        <p className={`notice${userSpeaking ? " mic-notice" : ""}`}>
          {userSpeaking
            ? "I can hear you talking, but “Hear my words” is off, so I can't answer what you say."
            : "The mic is only reading your tone. To talk with me, switch on “Hear my words”."}
          <button className="btn btn-primary btn-small" onClick={() => onListen(true)}>
            Hear my words
          </button>
        </p>
      )}
      {listen && status && !status.stt_ready && local && (
        <p className="notice">Preparing speech recognition… (the first time, this downloads about 145 MB)</p>
      )}
      {status?.notice && <p className="notice">{status.notice}</p>}

      <div className="chat" ref={listRef} aria-live="polite">
        {chat.length === 0 ? (
          <p className="muted small chat-empty">
            {listen ? "Say something, or type below." : "Type a message, or switch on “Hear my words” and talk."}
          </p>
        ) : (
          chat.map((it) => (
            <div key={it.key} className={`bubble bubble-${it.role}${it.pending ? " pending" : ""}`}>
              <span className="bubble-who">{it.role === "user" ? "You" : "AEE"}</span>
              <span className="bubble-text">
                {it.text}
                {it.interrupted && <span className="muted"> …</span>}
              </span>
            </div>
          ))
        )}
      </div>

      <form className="say" onSubmit={submit}>
        <input
          id="conversation-input"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder={online ? "Type a message…" : "Engine offline"}
          maxLength={1000}
          disabled={!online}
          autoComplete="off"
        />
        <button className="btn btn-primary" type="submit" disabled={!online || !text.trim()}>Send</button>
      </form>
      <p className="disclaimer">It reads your expression and tone as estimates, not as your real feelings.</p>
    </section>
  );
}
