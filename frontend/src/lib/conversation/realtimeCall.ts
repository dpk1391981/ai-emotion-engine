/**
 * Speech-to-speech with OpenAI Realtime over WebRTC: the fastest, most natural way to talk
 * to the AI human (typically well under a second from the end of your sentence to his voice).
 *
 *   mic ──WebRTC──► OpenAI Realtime ──WebRTC──► <audio> (lips follow it via AvatarVoice)
 *                         │ data channel "oai-events": turns, transcripts, state
 *   engine: mints a short-lived key (the OpenAI key never reaches the browser), receives the
 *   transcripts so the emotion engine, chat and history keep working, and asks for check-ins
 *   to be spoken in this same voice.
 *
 * Each reply is started here (turn detection has create_response off) so the live context —
 * the user's visible expression, tone of voice and the AI's simulated emotions — is added to
 * the instructions first.
 */
import type { AvatarVoice } from "@/lib/expression/voice";
import { spokenLanguageHint } from "./language";

export type RealtimeCallState = "off" | "connecting" | "idle" | "listening" | "thinking" | "speaking" | "error";

interface Options {
  engineHttp: string; // e.g. http://127.0.0.1:8000/ (or the page origin behind the LAN proxy)
  voice: AvatarVoice | null;
  getContext: () => string;
  onState: (s: RealtimeCallState) => void;
  onTurn: (role: "user" | "ai", text: string) => void;
  /** The first words of his reply while it streams (so his face can follow them at once). */
  onPartial?: (text: string) => void;
  onError: (message: string) => void;
  /** True when the turn that just ended was said to someone else in the room (turned away):
   *  then he doesn't answer it. */
  holdReply?: () => boolean;
  /** The voice used his body or face (its `perform` tool): "dance", "smile"… */
  onAction?: (action: string | null, expression: string | null) => void;
}

/** Something the emotion engine noticed (you look sad, you waved, you nodded…). */
interface Notice {
  prompt: string;
  kind: string;
  at: number;
  speak: boolean; // worth speaking up for on its own (a wave), or only for the next reply (a nod)
}
const NOTICE_MAX_AGE_MS = 12000; // older than this, it is no longer "just now"
const QUIET_BEFORE_SPEAKING_MS = 1300; // after either of you spoke, wait this long before speaking up

const CALLS_URL = "https://api.openai.com/v1/realtime/calls";

/** Which noise reduction suits this microphone: a headset or a phone held close is "near
 *  field"; a laptop or desk microphone a little way off is "far field". */
async function micKind(): Promise<"near_field" | "far_field"> {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    const input = devices.find((d) => d.kind === "audioinput" && d.deviceId === "default") ?? devices.find((d) => d.kind === "audioinput");
    if (input && /head|earbud|airpod|buds|bluetooth|hands-?free|wireless/i.test(input.label)) return "near_field";
  } catch { /* labels unavailable: guess from the device */ }
  return matchMedia("(pointer: coarse)").matches ? "near_field" : "far_field";
}

export class RealtimeCall {
  state: RealtimeCallState = "off";
  private pc: RTCPeerConnection | null = null;
  private dc: RTCDataChannel | null = null;
  private mic: MediaStream | null = null;
  private audio: HTMLAudioElement | null = null;
  private instructions = "";
  private responding = false;
  private aiText = "";
  private partialSent = false;
  private pending: Notice[] = [];
  private flushTimer: ReturnType<typeof setTimeout> | null = null;
  /** What the user said most recently (for the reply's language: Hindi in, Hindi out). */
  private userText: string[] = [];
  private toolCalls = new Set<string>(); // function calls already carried out
  private followUp = false; // after a tool call: let him speak about it
  private spoke = false; // this response had words

  constructor(private readonly o: Options) {}

  private set(s: RealtimeCallState) {
    if (s === this.state) return;
    this.state = s;
    this.o.onState(s);
    if (s === "idle") this.scheduleFlush(QUIET_BEFORE_SPEAKING_MS); // a quiet moment: anything to say?
    else if (s === "listening" && this.flushTimer) {
      clearTimeout(this.flushTimer); // they have the floor; the notice goes with the next reply
      this.flushTimer = null;
    }
  }

  async start(): Promise<void> {
    if (this.state !== "off" && this.state !== "error") return;
    this.set("connecting");
    try {
      const r = await fetch(new URL("api/realtime/session", this.o.engineHttp), {
        method: "POST",
        // Sent as plain text on purpose: a "simple" request, so the browser needs no CORS
        // pre-flight to reach the engine on its own port. The engine reads it as JSON.
        body: JSON.stringify({ mic: await micKind() }),
      });
      if (!r.ok) {
        const d = (await r.json().catch(() => ({}))) as { detail?: string };
        throw new Error(d.detail || `The engine could not start a voice call (${r.status}).`);
      }
      const session = (await r.json()) as { key: string; instructions: string };
      this.instructions = session.instructions;

      const pc = new RTCPeerConnection();
      this.pc = pc;
      const audio = document.createElement("audio");
      audio.autoplay = true;
      audio.setAttribute("playsinline", "");
      this.audio = audio;
      pc.ontrack = (e) => {
        const stream = e.streams[0];
        if (!stream) return;
        audio.srcObject = stream;
        void audio.play().catch(() => {});
        this.o.voice?.attachLive(stream, audio);
      };
      this.mic = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      for (const t of this.mic.getAudioTracks()) pc.addTrack(t, this.mic);
      const dc = pc.createDataChannel("oai-events");
      this.dc = dc;
      dc.onopen = () => this.set("idle");
      dc.onmessage = (e) => this.onEvent(e.data);
      pc.onconnectionstatechange = () => {
        if (pc.connectionState === "failed" || pc.connectionState === "disconnected") {
          this.fail("The voice call dropped. Tap to talk to reconnect.");
        }
      };
      const offer = await pc.createOffer();
      await pc.setLocalDescription(offer);
      const ans = await fetch(CALLS_URL, {
        method: "POST",
        body: offer.sdp,
        headers: { Authorization: `Bearer ${session.key}`, "Content-Type": "application/sdp" },
      });
      if (!ans.ok) throw new Error(`OpenAI did not accept the call (${ans.status}).`);
      await pc.setRemoteDescription({ type: "answer", sdp: await ans.text() });
    } catch (err) {
      this.fail(err instanceof Error ? err.message : String(err));
    }
  }

  private fail(message: string) {
    this.cleanup();
    this.set("error");
    this.o.onError(message);
  }

  private send(ev: object) {
    if (this.dc?.readyState === "open") this.dc.send(JSON.stringify(ev));
  }

  /** What was noticed and not yet answered (freshest first), emptied as it is handed over. */
  private takeNotices(): string {
    const now = performance.now();
    const fresh = this.pending.filter((n) => now - n.at < NOTICE_MAX_AGE_MS).reverse();
    this.pending = [];
    if (!fresh.length) return "";
    return "Noticed just now (react to it naturally in your own words; the most important one first):\n"
      + fresh.map((n) => `- ${n.prompt}`).join("\n");
  }

  private scheduleFlush(delayMs: number) {
    if (this.flushTimer) clearTimeout(this.flushTimer);
    this.flushTimer = setTimeout(() => {
      this.flushTimer = null;
      this.flush();
    }, delayMs);
  }

  /** Speaks up about something noticed, if the call is quiet (else it waits for the next turn). */
  private flush() {
    if (this.state !== "idle" || this.responding) return;
    const now = performance.now();
    if (!this.pending.some((n) => n.speak && now - n.at < NOTICE_MAX_AGE_MS)) return;
    this.respond("You noticed something just now (below). Speak up about it on your own, briefly and kindly.");
  }

  /** The voice decided to move or make a face: do it at once, report back, and make sure
   *  he says something while he does it. */
  private onToolCall(callId?: string, name?: string, args?: string) {
    if (!callId || this.toolCalls.has(callId)) return; // reported twice (arguments, then the item)
    this.toolCalls.add(callId);
    let action: string | null = null;
    let expression: string | null = null;
    try {
      const a = JSON.parse(args || "{}") as { action?: unknown; expression?: unknown };
      action = typeof a.action === "string" ? a.action : null;
      expression = typeof a.expression === "string" ? a.expression : null;
    } catch { /* malformed: nothing to do */ }
    if (name === "perform" && (action || expression)) this.o.onAction?.(action, expression);
    this.send({
      type: "conversation.item.create",
      item: { type: "function_call_output", call_id: callId, output: JSON.stringify({ ok: true, doing: action ?? expression }) },
    });
    this.followUp = true;
  }

  /** Starts a reply, with the live signals added to the instructions for this turn. */
  private respond(extra = "", noTools = false) {
    if (this.flushTimer) {
      clearTimeout(this.flushTimer);
      this.flushTimer = null;
    }
    const notices = this.takeNotices();
    // The transcript of the turn being answered usually arrives a moment after the reply
    // starts, so this follows the language of their last few sentences (they hear the audio
    // itself too); a switch is picked up from the next turn.
    const language = spokenLanguageHint(this.userText);
    const withContext = `${this.instructions}\n\nLive context (estimates, never facts; do not read out):\n${this.o.getContext()}`
      + (notices ? `\n\n${notices}` : "") + (language ? `\n\n${language}` : "");
    this.send({ type: "session.update", session: { type: "realtime", instructions: withContext } });
    // A per-response instruction replaces the session's, so it carries the context too.
    // (After a tool call, the follow-up only speaks: no second tool call in a loop.)
    this.send(extra || noTools
      ? { type: "response.create", response: { instructions: extra ? `${withContext}\n\n${extra}` : withContext, ...(noTools ? { tool_choice: "none" } : {}) } }
      : { type: "response.create" });
    this.responding = true;
  }

  /**
   * Something the emotion engine noticed. Nothing is dropped for bad timing: said at once if
   * the call is quiet, otherwise at the next quiet moment or as part of the next reply (whichever
   * comes first), while still fresh. `speak: false` (a nod): only shapes the next reply.
   */
  say(situation: string, kind = "", speak = true) {
    const now = performance.now();
    this.pending = this.pending.filter((n) => (!kind || n.kind !== kind) && now - n.at < NOTICE_MAX_AGE_MS);
    this.pending.push({ prompt: situation, kind, at: now, speak });
    if (speak) this.scheduleFlush(this.state === "idle" && !this.responding ? 250 : QUIET_BEFORE_SPEAKING_MS);
  }

  /** A typed message during the call. */
  private heard(text: string) {
    this.userText = [...this.userText, text].slice(-3);
  }

  sendText(text: string) {
    this.heard(text);
    this.send({ type: "conversation.item.create", item: { type: "message", role: "user", content: [{ type: "input_text", text }] } });
    if (this.state === "speaking") this.send({ type: "response.cancel" });
    this.set("thinking");
    this.respond();
  }

  private onEvent(raw: string) {
    let ev: {
      type?: string; transcript?: string; delta?: string; call_id?: string; name?: string; arguments?: string;
      item?: { type?: string; call_id?: string; name?: string; arguments?: string };
      response?: { status?: string; status_details?: { error?: { message?: string } } }; error?: { message?: string };
    };
    try {
      ev = JSON.parse(raw);
    } catch {
      return;
    }
    switch (ev.type) {
      case "input_audio_buffer.speech_started":
        this.set("listening");
        break;
      case "input_audio_buffer.speech_stopped":
        this.set("thinking");
        break;
      case "input_audio_buffer.committed": // the turn is over: answer it
        if (this.o.holdReply?.()) { // ...unless it was said to someone else in the room
          this.set("idle");
          break;
        }
        if (!this.responding) this.respond();
        break;
      case "conversation.item.input_audio_transcription.completed":
        if (ev.transcript?.trim()) {
          this.heard(ev.transcript.trim());
          this.o.onTurn("user", ev.transcript.trim());
        }
        break;
      case "response.created":
        this.partialSent = false;
        this.spoke = false;
        break;
      case "response.function_call_arguments.done":
        this.onToolCall(ev.call_id, ev.name, ev.arguments);
        break;
      case "response.output_item.done":
        if (ev.item?.type === "function_call") this.onToolCall(ev.item.call_id, ev.item.name, ev.item.arguments);
        break;
      case "response.output_audio_transcript.delta":
      case "response.audio_transcript.delta":
        this.aiText += ev.delta ?? "";
        this.spoke = true;
        if (!this.partialSent && this.aiText.trim().length >= 24) {
          this.partialSent = true; // his first words: the face takes their feeling now
          this.o.onPartial?.(this.aiText.trim());
        }
        break;
      case "response.output_audio_transcript.done":
      case "response.audio_transcript.done": {
        const text = (ev.transcript ?? this.aiText).trim();
        this.aiText = "";
        if (text) this.o.onTurn("ai", text);
        break;
      }
      case "output_audio_buffer.started":
        this.set("speaking");
        break;
      case "output_audio_buffer.stopped":
      case "output_audio_buffer.cleared":
        if (this.state === "speaking") this.set("idle");
        break;
      case "response.done":
        this.responding = false;
        if (ev.response?.status === "failed") this.o.onError(ev.response.status_details?.error?.message ?? "The reply failed.");
        if (this.followUp) {
          this.followUp = false;
          // He moved without a word: now he speaks about it, while still doing it.
          if (!this.spoke) {
            this.respond("You are doing it right now (your body is moving): say something short, warm and fun about it, in the user's language.", true);
            break;
          }
        }
        if (this.state === "thinking") this.set("idle");
        break;
      case "error":
        if (ev.error?.message) this.o.onError(ev.error.message);
        break;
    }
  }

  private cleanup() {
    if (this.flushTimer) clearTimeout(this.flushTimer);
    this.flushTimer = null;
    this.pending = [];
    try { this.dc?.close(); } catch { /* closed */ }
    try { this.pc?.close(); } catch { /* closed */ }
    this.mic?.getTracks().forEach((t) => t.stop());
    if (this.audio) this.audio.srcObject = null;
    this.o.voice?.detachLive();
    this.dc = null;
    this.pc = null;
    this.mic = null;
    this.audio = null;
    this.responding = false;
  }

  stop() {
    this.cleanup();
    this.set("off");
  }
}
