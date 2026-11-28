/**
 * Resilient WebSocket client for the AEE backend.
 *  - typed messages, with a `hello` handshake on every (re)connect
 *  - exponential backoff with jitter (0.5 s up to 10 s)
 *  - ping every 2 s, smoothed round-trip time
 *  - backpressure: high-rate sends are dropped while the socket buffer is full
 */
import {
  PROTOCOL_VERSION,
  parseServerMessage,
  type ClientMessage,
  type ServerMessage,
  type WelcomeMsg,
} from "@/lib/protocol";

export type SocketState = "connecting" | "open" | "closed";

type Listener<T> = (value: T) => void;

const PING_INTERVAL_MS = 2000;
const MAX_BUFFERED_BYTES = 64 * 1024;

export class EngineSocket {
  private ws: WebSocket | null = null;
  private retry = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private pingTimer: ReturnType<typeof setInterval> | null = null;
  private disposed = false;
  private msgListeners = new Set<Listener<ServerMessage>>();
  private stateListeners = new Set<Listener<SocketState>>();

  state: SocketState = "closed";
  welcome: WelcomeMsg | null = null;
  rttMs: number | null = null;
  sent = 0;
  dropped = 0;

  constructor(private readonly url: string) {}

  connect(): void {
    if (this.disposed || this.ws) return;
    this.setState("connecting");
    let ws: WebSocket;
    try {
      ws = new WebSocket(this.url);
    } catch (err) {
      console.error("[EngineSocket] invalid URL", err);
      this.scheduleReconnect();
      return;
    }
    this.ws = ws;

    ws.onopen = () => {
      this.retry = 0;
      this.setState("open");
      this.rawSend({ type: "hello", client: "aee-dashboard", protocol: PROTOCOL_VERSION });
      this.ping();
      this.pingTimer = setInterval(() => this.ping(), PING_INTERVAL_MS);
    };
    ws.onmessage = (e) => {
      if (typeof e.data !== "string") return;
      const msg = parseServerMessage(e.data);
      if (!msg) return;
      if (msg.type === "welcome") this.welcome = msg;
      else if (msg.type === "pong") {
        const rtt = performance.now() - msg.t;
        this.rttMs = this.rttMs === null ? rtt : this.rttMs * 0.8 + rtt * 0.2;
      } else if (msg.type === "error") console.warn(`[EngineSocket] server: ${msg.code}: ${msg.message}`);
      this.msgListeners.forEach((l) => l(msg));
    };
    ws.onclose = () => {
      this.cleanupSocket();
      this.setState("closed");
      this.scheduleReconnect();
    };
    ws.onerror = () => {
      // onclose always follows and handles the reconnect.
    };
  }

  /** Reliable send, for control messages. */
  send(msg: ClientMessage): boolean {
    return this.rawSend(msg);
  }

  /** Lossy send, for high-rate streams. Drops the message if the socket is backed up. */
  sendLossy(msg: ClientMessage): boolean {
    if (this.ws && this.ws.bufferedAmount > MAX_BUFFERED_BYTES) {
      this.dropped++;
      return false;
    }
    return this.rawSend(msg);
  }

  /** Binary frame (a voice utterance). */
  sendBinary(data: ArrayBuffer): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    this.ws.send(data);
    this.sent++;
    return true;
  }

  onMessage(l: Listener<ServerMessage>): () => void {
    this.msgListeners.add(l);
    return () => this.msgListeners.delete(l);
  }

  onState(l: Listener<SocketState>): () => void {
    this.stateListeners.add(l);
    return () => this.stateListeners.delete(l);
  }

  dispose(): void {
    this.disposed = true;
    if (this.reconnectTimer) clearTimeout(this.reconnectTimer);
    const ws = this.ws;
    this.cleanupSocket();
    ws?.close(1000, "client closing");
    this.msgListeners.clear();
    this.stateListeners.clear();
  }

  // ------------------------------------------------------------------ internals

  private rawSend(msg: ClientMessage): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(msg));
    this.sent++;
    return true;
  }

  private ping() {
    this.rawSend({ type: "ping", t: performance.now() });
  }

  private cleanupSocket() {
    if (this.pingTimer) clearInterval(this.pingTimer);
    this.pingTimer = null;
    if (this.ws) {
      this.ws.onopen = this.ws.onmessage = this.ws.onclose = this.ws.onerror = null;
    }
    this.ws = null;
    this.welcome = null;
  }

  private scheduleReconnect() {
    if (this.disposed) return;
    const base = Math.min(10_000, 500 * 2 ** this.retry++);
    const delay = base * (0.75 + Math.random() * 0.5);
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, delay);
  }

  private setState(s: SocketState) {
    if (this.state === s) return;
    this.state = s;
    this.stateListeners.forEach((l) => l(s));
  }
}
