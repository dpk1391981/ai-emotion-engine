"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { PERFORMANCES } from "@/lib/avatar3d/poses";
import type {
  AIActionMsg,
  AISpeechMsg,
  AIStateMsg,
  ConversationStatusMsg,
  ConversationTurnMsg,
  TimelineEventMsg,
  VisionStatusMsg,
  VoiceStatusMsg,
  BodyStatusMsg,
  CalibrationLabel,
  CalibrationResultMsg,
  FaceProfile,
} from "@/lib/protocol";
import { EngineSocket, type SocketState } from "@/lib/ws/client";

const DEFAULT_URL = "ws://127.0.0.1:8000/ws/session";
const PROFILE_KEY = "aee.faceProfile";

export function loadFaceProfile(): FaceProfile | null {
  try {
    const p = JSON.parse(localStorage.getItem(PROFILE_KEY) ?? "null") as FaceProfile | null;
    return p && typeof p === "object" && p.baseline ? p : null;
  } catch {
    return null;
  }
}

function saveFaceProfile(p: FaceProfile) {
  try { localStorage.setItem(PROFILE_KEY, JSON.stringify(p)); } catch { /* private mode */ }
}
const TIMELINE_MAX = 60;

/** A voice clip ready to play: the message plus its absolute URL. */
export interface SpeechClip extends AISpeechMsg {
  id: number;
  url: string;
}

/**
 * On this computer the page talks to the engine directly. Opened from another device (a phone
 * on the same Wi-Fi, through the LAN proxy started by `AEE_LAN=1 ./start.sh`), it uses the
 * page's own origin, where the proxy forwards /ws and /api to the engine.
 */
function resolveEngineUrl(url: string): string {
  if (typeof window === "undefined") return url;
  const h = window.location.hostname;
  if (h === "localhost" || h === "127.0.0.1" || h === "::1") return url;
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/session`;
}

/** The engine's HTTP origin, derived from its WebSocket URL (ws://host:port → http://host:port). */
function engineHttpBase(wsUrl: string): string {
  const u = new URL(wsUrl);
  u.protocol = u.protocol === "wss:" ? "https:" : "http:";
  u.pathname = "/";
  return u.toString();
}

/** One line of the conversation transcript. */
export interface ChatItem {
  key: string;
  role: "user" | "ai";
  text: string;
  pending?: boolean; // user: still talking / being transcribed
  interrupted?: boolean; // ai: stopped because the user started talking
  confidence?: number | null;
}

const CHAT_MAX = 80;

/** Merges a conversation.turn message into the transcript. */
function mergeTurn(items: ChatItem[], m: ConversationTurnMsg): ChatItem[] {
  const out = [...items];
  const last = out[out.length - 1];
  if (m.role === "user") {
    if (last?.role === "user" && last.pending) {
      // Spoken fragments of one turn join up; the final message carries the full text.
      out[out.length - 1] = {
        ...last,
        text: m.final ? m.text : `${last.text} ${m.text}`.trim(),
        pending: !m.final,
        confidence: m.confidence ?? last.confidence,
      };
    } else {
      out.push({ key: `u${Date.now()}${out.length}`, role: "user", text: m.text, pending: !m.final,
                 confidence: m.confidence });
    }
  } else {
    const key = `ai${m.reply_id ?? "x"}`;
    const i = out.findIndex((it) => it.key === key);
    if (i >= 0) out[i] = { ...out[i]!, text: `${out[i]!.text} ${m.text}`.trim() };
    else out.push({ key, role: "ai", text: m.text });
  }
  return out.slice(-CHAT_MAX);
}

/** An action as the avatar sees it: the message plus when it started locally. */
export interface ActiveAction extends AIActionMsg {
  id: number;
  startedAt: number; // performance.now()
}

/**
 * Owns the backend connection. High-rate data (vision status, AI state at 30 Hz) goes
 * into refs, so it never triggers re-renders. The avatar animates from the refs directly,
 * and panels read them on the dashboard's UI tick. Timeline events and actions are rare,
 * so they live in state.
 */
export function useEngineSocket(url = process.env.NEXT_PUBLIC_AEE_WS_URL || DEFAULT_URL) {
  const socketRef = useRef<EngineSocket | null>(null);
  const visionRef = useRef<VisionStatusMsg | null>(null);
  const aiStateRef = useRef<AIStateMsg | null>(null);
  const voiceRef = useRef<VoiceStatusMsg | null>(null);
  const bodyRef = useRef<BodyStatusMsg | null>(null);
  const actionRef = useRef<ActiveAction | null>(null);
  const [state, setState] = useState<SocketState>("closed");
  const [timeline, setTimeline] = useState<TimelineEventMsg[]>([]);
  const [lastAction, setLastAction] = useState<ActiveAction | null>(null);
  const [lastSpeech, setLastSpeech] = useState<SpeechClip | null>(null);
  const [calibration, setCalibration] = useState<CalibrationResultMsg | null>(null);
  const [realtimeSay, setRealtimeSay] = useState<{ id: number; text: string; prompt: string; kind: string; speak: boolean } | null>(null);
  const [engineHttp, setEngineHttp] = useState("");
  const [engineVoice, setEngineVoice] = useState(false);
  const [conversation, setConversation] = useState<ConversationStatusMsg | null>(null);
  const [chat, setChat] = useState<ChatItem[]>([]);
  const [stopCount, setStopCount] = useState(0);

  useEffect(() => {
    let actionId = 0;
    let speechId = 0;
    const wsUrl = resolveEngineUrl(url);
    const httpBase = engineHttpBase(wsUrl);
    setEngineHttp(httpBase);
    const socket = new EngineSocket(wsUrl);
    socketRef.current = socket;
    const offState = socket.onState((s) => {
      setState(s);
      if (s !== "open") {
        visionRef.current = null;
        voiceRef.current = null;
        bodyRef.current = null;
        aiStateRef.current = null;
        setEngineVoice(false);
      }
    });
    const offMsg = socket.onMessage((m) => {
      if (m.type === "perception.vision") visionRef.current = m;
      else if (m.type === "perception.voice") voiceRef.current = m;
      else if (m.type === "perception.body") bodyRef.current = m;
      else if (m.type === "welcome") {
        setEngineVoice(Boolean(m.tts));
        // A face profile from an earlier session (kept only in this browser).
        const saved = loadFaceProfile();
        if (saved) socket.send({ type: "face.profile", profile: saved });
      }
      else if (m.type === "realtime.say") setRealtimeSay({ id: Date.now() + Math.random(), text: m.text, prompt: m.prompt, kind: m.kind ?? "", speak: m.speak !== false });
      else if (m.type === "calibration.result") {
        setCalibration(m);
        if (m.ok && m.profile) saveFaceProfile(m.profile);
      }
      else if (m.type === "conversation.status") setConversation(m);
      else if (m.type === "conversation.turn") setChat((prev) => mergeTurn(prev, m));
      else if (m.type === "ai.stop") {
        setStopCount((n) => n + 1);
        setChat((prev) => prev.map((it) => (it.key === `ai${m.reply_id}` ? { ...it, interrupted: true } : it)));
      }
      else if (m.type === "ai.speech") {
        setLastSpeech({ ...m, id: ++speechId, url: new URL(m.audio_url, httpBase).toString() });
      }
      else if (m.type === "ai.state") aiStateRef.current = m;
      else if (m.type === "ai.action") {
        const now = performance.now();
        const cur = actionRef.current;
        // A dance, a bow or a salute the user asked for plays to the end: a listening nod or a
        // head tilt arriving meanwhile must not cut it off (its words still come through).
        const busy = cur && PERFORMANCES.has(cur.action) && now < cur.startedAt + cur.duration_ms;
        if (busy && !PERFORMANCES.has(m.action)) {
          if (m.say) setLastAction({ ...m, id: ++actionId, startedAt: now, action: cur.action, duration_ms: 0 });
          return;
        }
        const a: ActiveAction = { ...m, id: ++actionId, startedAt: now };
        actionRef.current = a;
        setLastAction(a);
      } else if (m.type === "timeline.event") {
        setTimeline((prev) => [m, ...prev].slice(0, TIMELINE_MAX));
      }
    });
    socket.connect();
    return () => {
      offState();
      offMsg();
      socket.dispose();
      socketRef.current = null;
    };
  }, [url]);

  const calibrate = useCallback(() => socketRef.current?.send({ type: "calibrate" }), []);
  const calibrationStep = useCallback((label: CalibrationLabel) => {
    if (label !== "done" && label !== "cancel" && label !== "pause") setCalibration(null);
    socketRef.current?.send({ type: "calibration.step", label });
  }, []);
  const realtimeTurn = useCallback((role: "user" | "ai", text: string, final = true) => {
    socketRef.current?.send({ type: "realtime.turn", role, text, final });
    // the engine echoes it as a conversation.turn for the chat
  }, []);
  const realtimeState = useCallback((state: "off" | "connecting" | "idle" | "listening" | "thinking" | "speaking") =>
    socketRef.current?.send({ type: "realtime.state", state }), []);
  /** The call's voice decided to do something with his body or face ("dance", "smile"). */
  const realtimeAction = useCallback((action: string | null, expression: string | null) =>
    socketRef.current?.send({ type: "realtime.action", action, expression }), []);
  const forgetFaceProfile = useCallback(() => {
    try { localStorage.removeItem(PROFILE_KEY); } catch { /* private mode */ }
    setCalibration(null);
  }, []);
  const say = useCallback((text: string) => socketRef.current?.send({ type: "conversation.text", text }), []);
  const setConsent = useCallback(
    (listen: boolean, remember: boolean) =>
      socketRef.current?.send({ type: "conversation.consent", listen, remember }),
    [],
  );
  const forget = useCallback(() => {
    socketRef.current?.send({ type: "memory.forget" });
    setChat([]);
  }, []);

  return {
    socketRef,
    visionRef,
    aiStateRef,
    voiceRef,
    bodyRef,
    actionRef,
    lastAction,
    lastSpeech,
    engineVoice,
    state,
    timeline,
    calibrate,
    calibrationStep,
    realtimeTurn,
    realtimeState,
    realtimeAction,
    realtimeSay,
    engineHttp,
    calibration,
    forgetFaceProfile,
    conversation,
    chat,
    stopCount,
    say,
    setConsent,
    forget,
  };
}
