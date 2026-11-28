"use client";

import { RealtimeCall, type RealtimeCallState } from "@/lib/conversation/realtimeCall";
import { ExpressionHistory, emotionalBrief } from "@/lib/conversation/emotionalBrief";
import { FaceTeach } from "@/components/dashboard/FaceTeach";
import { MobileCall } from "@/components/dashboard/MobileCall";
import { StagePresence, type Presence } from "@/components/dashboard/StagePresence";
import { SignalsCard } from "@/components/dashboard/SignalsCard";
import { useNewVersion } from "@/hooks/useNewVersion";
import { useCallback, useEffect, useRef, useState } from "react";
import { useEngineSocket } from "@/hooks/useEngineSocket";
import { useFaceTracker } from "@/hooks/useFaceTracker";
import { useHandTracker } from "@/hooks/useHandTracker";
import { useBodyTracker } from "@/hooks/useBodyTracker";
import { useMic } from "@/hooks/useMic";
import { useTick } from "@/hooks/useTick";
import { useWebcam } from "@/hooks/useWebcam";
import { AvatarVoice } from "@/lib/expression/voice";
import { AICompanionPanel } from "./AICompanionPanel";
import { BodyLanguagePanel } from "./BodyLanguagePanel";
import { ConversationPanel } from "./ConversationPanel";
import { FaceSignalsPanel } from "./FaceSignalsPanel";
import { RoadmapPanel } from "./RoadmapPanel";
import { SystemPanel } from "./SystemPanel";
import { TimelinePanel } from "./TimelinePanel";
import { VoicePanel } from "./VoicePanel";
import { WebcamPanel } from "./WebcamPanel";

const RT_LABEL: Record<RealtimeCallState, string> = {
  off: "Tap to talk", connecting: "Connecting…", idle: "Listening", listening: "Hearing you",
  thinking: "Thinking…", speaking: "Arjun is talking", error: "Tap to retry",
};

const SEEN_LABEL: Record<string, string> = {
  smiling: "smiley", laughing: "like you're laughing", surprised: "surprised", frowning: "puzzled",
  sad: "a little low", fear: "worried", disgust: "put off", contempt: "unconvinced",
};
const AI_FEELING: Record<string, string> = {
  happiness: "Happy", sadness: "Sad", curiosity: "Curious", surprise: "Surprised",
  excitement: "Excited", calmness: "Calm", empathy: "Caring",
};

const UI_HZ = 10; // panel refresh rate; the video overlay and the avatar animate at full frame rate
const CONSENT_KEY = "aee.consent";

function loadConsent(): { listen: boolean; remember: boolean } {
  try {
    const v = JSON.parse(localStorage.getItem(CONSENT_KEY) ?? "{}");
    return { listen: v.listen === true, remember: v.remember === true };
  } catch {
    return { listen: false, remember: false };
  }
}

export function Dashboard() {
  const cam = useWebcam();
  const engine = useEngineSocket();
  const live = cam.status === "live";
  const face = useFaceTracker(cam.videoRef, engine.socketRef, live);
  const hands = useHandTracker(cam.videoRef, engine.socketRef, live);
  const body = useBodyTracker(cam.videoRef, engine.socketRef, live);
  // One voice for the avatar, shared with the mic so it can ignore the avatar's own speech.
  const [voice] = useState(() => (typeof window !== "undefined" ? new AvatarVoice() : null));
  // Conversation consent: off until the user opts in; remembered in this browser only.
  const [consent, setConsentState] = useState({ listen: false, remember: false });
  useEffect(() => setConsentState(loadConsent()), []);
  const online = engine.state === "open";
  // ---- Realtime voice call (speech-to-speech): the fastest way to talk to him, and with an
  // OpenAI key THE way to talk. Then the mic never transcribes on its own: a real session
  // showed why. A click resumed the mic, the slow local pipeline heard everything while the
  // button still said "Tap to talk", and replies came 15-30 s late.
  const [rtPref, setRtPref] = useState(true);
  useEffect(() => {
    try { setRtPref(localStorage.getItem("aee.realtime") !== "off"); } catch { /* private mode */ }
  }, []);
  const rtAvailable = Boolean(engine.conversation?.realtime);
  const useRealtime = rtAvailable && rtPref;
  const mic = useMic(
    engine.socketRef,
    () => voice?.isSpeaking(performance.now()) ?? false,
    consent.listen && online && !useRealtime,
  );
  const micLive = mic.status === "live";
  const { start: startMic, stop: stopMic } = mic;
  // Switched off by the user in the Voice panel: never turn it back on by ourselves.
  const micStoppedByUser = useRef(false);
  const consentRef = useRef(consent);
  consentRef.current = consent;
  const startMicByUser = useCallback(() => {
    micStoppedByUser.current = false;
    startMic();
  }, [startMic]);
  const stopMicByUser = useCallback(() => {
    micStoppedByUser.current = true;
    stopMic();
  }, [stopMic]);
  // "Hear my words" is remembered between visits, but a browser only allows audio after you
  // interact with the page. So the mic comes back on at your first click or key press
  // (for example "Start camera"), instead of the page waiting forever.
  const micOff = mic.status === "off";
  useEffect(() => {
    // (In a Realtime call the mic starts with the call instead.)
    if (!consent.listen || !micOff || micStoppedByUser.current || useRealtime) return;
    const resume = () =>
      // After the click's own handlers: that click may have unticked "Hear my words".
      setTimeout(() => {
        if (consentRef.current.listen && !micStoppedByUser.current) startMic();
      }, 0);
    window.addEventListener("click", resume, { once: true, capture: true });
    window.addEventListener("keydown", resume, { once: true, capture: true });
    return () => {
      window.removeEventListener("click", resume, { capture: true });
      window.removeEventListener("keydown", resume, { capture: true });
    };
  }, [consent.listen, micOff, startMic, useRealtime]);
  const { setConsent } = engine;
  useEffect(() => {
    if (online) setConsent(consent.listen, consent.remember);
  }, [online, consent, setConsent]);
  const updateConsent = useCallback(
    (next: { listen: boolean; remember: boolean }) => {
      consentRef.current = next;
      setConsentState(next);
      try {
        localStorage.setItem(CONSENT_KEY, JSON.stringify(next));
      } catch {
        /* private mode: consent still applies for this visit */
      }
      if (next.listen && mic.status !== "live") {
        micStoppedByUser.current = false;
        mic.start(); // hearing words needs the mic
      }
    },
    [mic],
  );
  // The engine says "stop talking" (the user started speaking): silence the voice now.
  useEffect(() => {
    if (engine.stopCount) voice?.stop();
  }, [engine.stopCount, voice]);

  useTick(UI_HZ, live || online || micLive);

  // The face lane comes first: if it falls behind (a busy laptop GPU), the body slows down so
  // expressions and blinks are not missed. Hands run fast only while a hand is in view: a wave
  // swings at 1-4 Hz and needs about 12 frames a second, but with no hand up, a few frames a
  // second are enough to notice one rising. Checked twice a second.
  useEffect(() => {
    if (!live) return;
    const id = setInterval(() => {
      const fps = face.trackerRef.current?.stats.processedFps ?? 0;
      if (!fps) return;
      const handUp = (hands.trackerRef.current?.latest.length ?? 0) > 0;
      const handHz = handUp ? (fps < 18 ? 12 : 15) : fps < 10 ? 5 : 8;
      const poseHz = fps < 10 ? 3 : fps < 18 ? 5 : 8;
      hands.trackerRef.current?.setMaxHz(handHz);
      body.trackerRef.current?.setMaxHz(poseHz);
    }, 500);
    return () => clearInterval(id);
  }, [live, face.trackerRef, hands.trackerRef, body.trackerRef]);

  // Browser-only values render only after hydration, so the server HTML and the first
  // client render match.
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);

  const start = useCallback(() => {
    // Load both models while the camera permission prompt is open, so all finish together.
    void face.trackerRef.current?.load().catch(() => {});
    void hands.trackerRef.current?.load().catch(() => {});
    void cam.start();
  }, [cam, face.trackerRef, hands.trackerRef]);

  // A video call with the AI human, on every screen; "Details" shows the full dashboard.
  const [callView, setCallView] = useState(true);
  const [chatOpen, setChatOpen] = useState(false);
  const [teachOpen, setTeachOpen] = useState(false);
  const [rtState, setRtState] = useState<RealtimeCallState>("off");
  const [rtError, setRtError] = useState<string | null>(null);
  const rtRef = useRef<RealtimeCall | null>(null);
  const timelineRef = useRef(engine.timeline);
  // Your expression over the last minute, for the emotional brief ("looked low for 20 s").
  const exprHistRef = useRef(new ExpressionHistory());
  useEffect(() => {
    if (!live) return;
    const id = setInterval(() => exprHistRef.current.push(engine.visionRef.current?.expression), 250);
    return () => clearInterval(id);
  }, [live, engine.visionRef]);
  timelineRef.current = engine.timeline;
  const rtLive = rtState === "idle" || rtState === "listening" || rtState === "thinking" || rtState === "speaking";
  const startCall = useCallback(() => {
    setRtError(null);
    voice?.unlock();
    voice?.stop(); // one voice only: whatever the classic voice was saying stops now
    engine.realtimeState("connecting");
    rtRef.current ??= new RealtimeCall({
      engineHttp: engine.engineHttp,
      voice,
      // Before every reply: what the camera, the mic and the emotion engine notice right now.
      getContext: () => emotionalBrief({
        expression: engine.visionRef.current?.expression, voice: engine.voiceRef.current,
        ai: engine.aiStateRef.current, timeline: timelineRef.current, history: exprHistRef.current,
      }),
      onState: (st) => {
        setRtState(st);
        engine.realtimeState(st === "error" ? "off" : st);
      },
      onTurn: (role, text) => engine.realtimeTurn(role, text),
      onPartial: (text) => engine.realtimeTurn("ai", text, false), // his face follows his words
      onError: setRtError,
      // Said to someone else in the room (turned away while speaking): he waits quietly.
      holdReply: () => engine.voiceRef.current?.side_talk === true,
      // "Dance karo!", "smile for me": his body and face do it at once.
      onAction: (action, expression) => engine.realtimeAction(action, expression),
    });
    void rtRef.current.start();
    if (!micLive) startMicByUser(); // tone-of-voice analysis keeps running alongside
  }, [engine, voice, micLive, startMicByUser]);
  const endCall = useCallback(() => {
    rtRef.current?.stop();
  }, []);
  // In call mode the mic runs only with the call (for the tone of voice): a mic left on without
  // a call would look as if he were listening when he isn't.
  useEffect(() => {
    if (useRealtime && micLive && !rtLive && rtState !== "connecting") stopMic();
  }, [useRealtime, micLive, rtLive, rtState, stopMic]);
  useEffect(() => () => rtRef.current?.stop(), []);
  useEffect(() => {
    const n = engine.realtimeSay;
    if (n && rtLive) rtRef.current?.say(n.prompt, n.kind, n.speak);
  }, [engine.realtimeSay]); // only when a new line arrives
  const setRealtimePref = useCallback((on: boolean) => {
    setRtPref(on);
    try { localStorage.setItem("aee.realtime", on ? "on" : "off"); } catch { /* private mode */ }
    if (!on) rtRef.current?.stop();
  }, []);
  const sayText = useCallback((text: string) => {
    if (rtLive && rtRef.current) {
      rtRef.current.sendText(text);
      engine.realtimeTurn("user", text);
    } else engine.say(text);
  }, [rtLive, engine]);

  const toggleMicForCall = useCallback(() => {
    if (useRealtime) {
      if (rtLive || rtState === "connecting") return endCall();
      // Tapping talk is agreeing to be heard: next time the camera button joins the call too.
      if (!consent.listen) updateConsent({ ...consent, listen: true });
      return startCall();
    }
    if (micLive) return stopMicByUser();
    // Talking in a call means he should hear your words: tapping the mic is that consent.
    if (!consent.listen) updateConsent({ ...consent, listen: true });
    startMicByUser();
  }, [useRealtime, rtLive, rtState, endCall, startCall, micLive, stopMicByUser, startMicByUser, consent, updateConsent]);

  // What he is doing now, for the presence indicator.
  const convState = engine.conversation?.state ?? "idle";
  const presence: Presence = !online
    ? "offline"
    : useRealtime
      ? ({ off: "off", error: "off", connecting: "connecting", idle: "listening", listening: "hearing", thinking: "thinking", speaking: "speaking" } as const)[rtState]
      : voice?.isSpeaking(performance.now()) || convState === "speaking"
        ? "speaking"
        : convState === "thinking" || convState === "transcribing"
          ? "thinking"
          : convState === "listening" || mic.trackerRef.current?.latest?.speaking
            ? "hearing"
            : micLive ? "listening" : "off";
  const aiNow = online ? engine.aiStateRef.current : null;
  const seenExpr = live ? engine.visionRef.current?.expression : undefined;
  const seen = seenExpr && seenExpr.confidence >= 0.4 && seenExpr.dominant !== "neutral" ? SEEN_LABEL[seenExpr.dominant] ?? seenExpr.dominant : null;
  // "What Arjun notices": open by default on wide screens; on phones a tap on your camera
  // tile shows it. The choice is remembered in this browser.
  const [signalsOpen, setSignalsOpen] = useState(false);
  useEffect(() => {
    let v: string | null = null;
    try { v = localStorage.getItem("aee.signals"); } catch { /* private mode */ }
    setSignalsOpen(v ? v === "open" : window.matchMedia("(min-width: 701px)").matches);
  }, []);
  const toggleSignals = useCallback(() => {
    setSignalsOpen((o) => {
      try { localStorage.setItem("aee.signals", o ? "closed" : "open"); } catch { /* private mode */ }
      return !o;
    });
  }, []);
  // The welcome card shows until a call (camera or voice) starts or they choose to type.
  const [welcomeDone, setWelcomeDone] = useState(false);
  const inCall = live || rtLive || rtState === "connecting" || micLive;
  useEffect(() => { if (inCall) setWelcomeDone(true); }, [inCall]);
  // The camera button in the call: a call is camera and voice together, so once they have
  // agreed to be heard, turning the camera on joins the voice call too (the first time, the
  // talk button asks).
  const startVideo = useCallback(() => {
    start();
    if (useRealtime && consent.listen && !rtLive && rtState !== "connecting") startCall();
  }, [start, useRealtime, consent.listen, rtLive, rtState, startCall]);
  const startVideoCall = useCallback(() => {
    setWelcomeDone(true);
    if (!live) start();
    if (!(useRealtime ? rtLive || rtState === "connecting" : micLive)) toggleMicForCall();
  }, [live, start, useRealtime, rtLive, rtState, micLive, toggleMicForCall]);

  // A rebuilt app: reload by itself when nothing is live, else offer a button.
  const newVersion = useNewVersion(live || micLive || rtLive || rtState === "connecting");

  // Battery saver slows the camera reading, the face model and the voice 2-3x (measured on
  // this laptop): say so once, instead of letting him seem slow or deaf.
  const [powerNoteClosed, setPowerNoteClosed] = useState(false);
  const power = mounted ? engine.socketRef.current?.welcome?.power : null;
  const slowPower = Boolean(power?.on_battery && (power.saver || (power.battery ?? 100) < 25));

  const faceTracker = mounted ? face.trackerRef.current : null;
  const handTracker = mounted ? hands.trackerRef.current : null;
  const socket = mounted ? engine.socketRef.current : null;
  const vision = live ? engine.visionRef.current : null;

  return (
    <main className={`dashboard ${callView ? "call-view" : ""} ${chatOpen ? "chat-open" : ""}`}>
      <header className="topbar">
        <div>
          <h1>Artificial Emotion Engine</h1>
          <p className="muted small">
            Reads visible expressions and body language with confidence, and responds with simulated
            emotions. It does not claim to know how anyone really feels.
          </p>
        </div>
        {!online && mounted && (
          <span className="pill pill-bad" role="status">
            engine offline: run ./start.sh
          </span>
        )}
      </header>

      {newVersion && (
        <button className="new-version" onClick={() => location.reload()}>
          A new version of Arjun is ready: tap to reload
        </button>
      )}

      {slowPower && !powerNoteClosed && !newVersion && (
        <button className="power-note" onClick={() => setPowerNoteClosed(true)}
          title="Battery saver slows the camera reading, the face model and the voice. No special GPU is needed.">
          🔋 Battery saver is on: Arjun will see and answer more slowly. Plug in for the smoothest call. ✕
        </button>
      )}

      {face.error && (
        <div className="banner banner-error" role="alert">
          {face.error}
        </div>
      )}

      {mounted && callView && (
        <MobileCall
          camLive={live}
          micLive={useRealtime ? rtLive : micLive}
          talkLabel={useRealtime ? RT_LABEL[rtState] : micLive ? "Talking" : "Tap to talk"}
          chat={engine.chat}
          chatOpen={chatOpen}
          onCamera={() => (live ? cam.stop() : startVideo())}
          onMic={toggleMicForCall}
          onChat={() => setChatOpen((o) => !o)}
          onDetails={() => { setChatOpen(false); setCallView(false); window.scrollTo(0, 0); }}
          onTeach={() => setTeachOpen(true)}
          online={mounted && online}
          welcome={!welcomeDone && !chatOpen && !teachOpen}
          onStartCall={startVideoCall}
          voiceCloud={useRealtime || engine.conversation?.stt === "openai"}
          onJustChat={() => { setWelcomeDone(true); setChatOpen(true); }}
          presence={
            <StagePresence
              presence={presence}
              voice={voice}
              micRef={mic.trackerRef}
              feeling={aiNow ? AI_FEELING[aiNow.dominant] ?? null : null}
              feelingColor={aiNow?.face.color}
              seen={seen}
            />
          }
        />
      )}
      {mounted && callView && !chatOpen && (
        <SignalsCard
          open={signalsOpen}
          onToggle={toggleSignals}
          camLive={live}
          micLive={micLive}
          expression={live ? engine.visionRef.current?.expression : null}
          signals={live ? face.signalsRef.current.state : null}
          timeline={engine.timeline}
          voice={micLive ? engine.voiceRef.current : null}
        />
      )}
      {mounted && !callView && (
        <button className="back-to-call" onClick={() => { setCallView(true); window.scrollTo(0, 0); }}>
          ← Back to call
        </button>
      )}

      <FaceTeach
        open={teachOpen}
        camLive={live}
        result={engine.calibration}
        onStartCamera={start}
        onStep={engine.calibrationStep}
        onForget={engine.forgetFaceProfile}
        onClose={() => setTeachOpen(false)}
      />

      <div className="grid">
        <div className="col-main">
          {/* The AI human is the centre of the page; your camera sits beside him. */}
          <div className="duo hero">
            <AICompanionPanel
              stateRef={engine.aiStateRef}
              actionRef={engine.actionRef}
              lastAction={engine.lastAction}
              lastSpeech={engine.lastSpeech}
              engineVoice={engine.engineVoice}
              voice={voice}
              online={mounted && online}
            />
            <WebcamPanel
              videoRef={cam.videoRef}
              trackerRef={face.trackerRef}
              handTrackerRef={hands.trackerRef}
              status={cam.status}
              trackerLoading={face.status === "loading"}
              error={cam.error}
              resolution={cam.resolution}
              onStart={start}
              onStop={cam.stop}
              onStageClick={callView ? toggleSignals : undefined}
            />
          </div>
          <ConversationPanel
            status={engine.conversation}
            chat={engine.chat}
            listen={consent.listen}
            remember={consent.remember}
            micLive={micLive}
            micStatus={mounted ? mic.status : "off"}
            micError={mic.error}
            onStartMic={startMicByUser}
            userSpeaking={Boolean(mounted && mic.trackerRef.current?.latest?.speaking)}
            online={mounted && online}
            onListen={(on) => updateConsent({ ...consent, listen: on })}
            onRemember={(on) => updateConsent({ ...consent, remember: on })}
            onForget={engine.forget}
            onSay={sayText}
            realtime={{
              available: rtAvailable, pref: rtPref, state: rtState, error: rtError,
              onPref: setRealtimePref, onStart: startCall, onEnd: endCall,
            }}
          />
          <TimelinePanel events={engine.timeline} />
          <SystemPanel
            stats={faceTracker ? { ...faceTracker.stats } : null}
            handStats={handTracker ? { ...handTracker.stats } : null}
            socketState={engine.state}
            rttMs={socket?.rttMs ?? null}
            sessionId={socket?.welcome?.session_id ?? null}
            vision={vision}
          />
        </div>
        <div className="col-side">
          <FaceSignalsPanel
            face={live ? (faceTracker?.latest ?? null) : null}
            vision={vision}
            live={live}
            onCalibrate={engine.calibrate}
            onTeach={() => setTeachOpen(true)}
          />
          <VoicePanel
            status={mic.status}
            error={mic.error}
            local={mounted && micLive ? (mic.trackerRef.current?.latest ?? null) : null}
            voice={micLive ? engine.voiceRef.current : null}
            onStart={startMicByUser}
            onStop={stopMicByUser}
          />
          <BodyLanguagePanel
            hands={live ? (handTracker?.latest ?? []) : []}
            live={live}
            timeline={engine.timeline}
            error={hands.error ?? body.error}
            posture={live ? engine.bodyRef.current : null}
          />
          <RoadmapPanel />
        </div>
      </div>
    </main>
  );
}
