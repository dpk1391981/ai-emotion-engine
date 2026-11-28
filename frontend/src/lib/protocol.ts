/**
 * WebSocket protocol. Mirrors backend/app/core/protocol.py; keep the two in sync.
 */

export const PROTOCOL_VERSION = 1;

// ---------------------------------------------------------------- client -> server

export interface BoundingBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface HeadPose {
  yaw: number;
  pitch: number;
  roll: number;
}

export interface HelloMsg {
  type: "hello";
  client: string;
  protocol: number;
}

export interface PingMsg {
  type: "ping";
  t: number;
}

export interface FaceFeaturesMsg {
  type: "face.features";
  seq: number;
  ts: number; // capture time, ms since epoch
  present: boolean;
  bbox?: BoundingBox;
  head_pose?: HeadPose;
  blendshapes: Record<string, number>;
  inference_ms: number;
  fps: number;
}

export interface HandObservation {
  handedness: string;
  gesture: string;
  gesture_score: number;
  x: number;
  y: number;
  size: number;
  /** Fingertip centre and an open hand judged from the finger joints (for waves). */
  tip_x?: number;
  tip_y?: number;
  open?: boolean;
}

export interface HandFeaturesMsg {
  type: "hand.features";
  seq: number;
  ts: number;
  hands: HandObservation[];
}

/** Compact voice features, about 10 per second. Raw audio never leaves the browser. */
export interface VoiceFeaturesMsg {
  type: "voice.features";
  seq: number;
  ts: number;
  speaking: boolean;
  ai_speaking: boolean;
  speech_s: number;
  level_db: number;
  noise_db: number;
  pitch_hz: number | null;
  pitch_semitone_std: number;
  voiced_ratio: number;
  centroid_hz: number;
  hf_ratio: number;
  rhythm_hz: number | null;
  rhythm_strength: number;
  mod_depth_db: number;
}

export interface CalibrateMsg {
  type: "calibrate";
}

/** listen: transcribe my speech (on this computer). remember: keep memory between sessions. */
export interface ConversationConsentMsg {
  type: "conversation.consent";
  listen: boolean;
  remember: boolean;
}

export interface ConversationTextMsg {
  type: "conversation.text";
  text: string;
}

export interface MemoryForgetMsg {
  type: "memory.forget";
}

export interface BodyFeaturesMsg {
  type: "body.features";
  seq: number;
  ts: number;
  /** 33 × (x, y, z, visibility); [] = no body visible. */
  points: number[];
}

export interface BodyStatusMsg {
  type: "perception.body";
  present: boolean;
  lean: number;
  sway: number;
  label: string;
}

export type CalibrationLabel =
  | "neutral" | "smiling" | "laughing" | "sad" | "surprised" | "frowning"
  | "nod" | "head_shake" | "pause" | "done" | "cancel";

/** Guided "teach it your face": what the person is showing right now. */
export interface CalibrationStepMsg {
  type: "calibration.step";
  label: CalibrationLabel;
}

/** A person's face profile, kept in their browser (localStorage) and sent on connect. */
export interface FaceProfile {
  version: number;
  cnn_neutral: Record<string, number> | null;
  baseline: Record<string, number>;
  gains: Record<string, number>;
  nod_swing: number | null;
  shake_swing: number | null;
}

export interface RealtimeTurnMsg {
  type: "realtime.turn";
  role: "user" | "ai";
  text: string;
  /** false: his reply's first words while it streams (his face follows them at once). */
  final?: boolean;
}

export interface RealtimeStateMsg {
  type: "realtime.state";
  state: "off" | "connecting" | "idle" | "listening" | "thinking" | "speaking";
}

/** The call's voice used his body or face on purpose ("dance for me", "smile!"). */
export interface RealtimeActionMsg {
  type: "realtime.action";
  action: string | null;
  expression: string | null;
}

export interface RealtimeSayMsg {
  type: "realtime.say";
  text: string;
  /** The situation the AI noticed, for the voice to react to in its own words. */
  prompt: string;
  /** What was noticed ("sad", "wave", "nod"…); one pending notice per kind. */
  kind?: string;
  /** false: only for the voice to know (a nod): it shapes the next reply, no speaking up. */
  speak?: boolean;
}

export interface FaceProfileMsg {
  type: "face.profile";
  profile: FaceProfile;
}

/** Who the AI is to this person (see lib/bond.ts), chosen when they open the app. */
export type BondRole = "friend" | "father" | "mother" | "brother" | "sister" | "son" | "daughter"
  | "grandfather" | "grandmother" | "mentor";
export interface RelationshipSetMsg {
  type: "relationship.set";
  role: BondRole;
  ai_name?: string;
  user_name?: string;
  user_age?: number | null;
  user_gender?: "male" | "female" | "unspecified";
}

/** How concerned the AI is for the person (0 fine, 1 noticed, 2 concerned, 3 urgent). */
export interface CareStatusMsg {
  type: "care.status";
  level: 0 | 1 | 2 | 3;
  need: "" | "comfort" | "company" | "rest" | "health" | "safety";
  reasons: string[];
  urgent: "" | "crisis" | "health" | "danger";
  help: { label: string; number: string }[];
}

/** The relationship in effect, as the engine understood it. */
export interface BondStatusMsg {
  type: "bond.status";
  role: BondRole;
  ai_name: string;
  address: string;
  user_relation: string;
  age_group: "child" | "teen" | "adult" | "senior" | "unknown";
  persona_age: number;
}

export type ClientMessage =
  | HelloMsg
  | PingMsg
  | FaceFeaturesMsg
  | HandFeaturesMsg
  | BodyFeaturesMsg
  | VoiceFeaturesMsg
  | CalibrateMsg
  | ConversationConsentMsg
  | ConversationTextMsg
  | MemoryForgetMsg
  | CalibrationStepMsg
  | FaceProfileMsg
  | RealtimeTurnMsg
  | RealtimeStateMsg
  | RealtimeActionMsg
  | RelationshipSetMsg;

// ---------------------------------------------------------------- server -> client

export interface WelcomeMsg {
  type: "welcome";
  session_id: string;
  protocol: number;
  server_version: string;
  face_feature_max_hz: number;
  /** The engine can speak: it sends ai.speech clips. */
  tts?: boolean;
  /** >0: send face snapshots this often for the emotion CNN. */
  face_crop_hz?: number;
  /** The engine computer's power state (battery saver makes everything 2-3x slower). */
  power?: { on_battery: boolean | null; battery: number | null; saver: boolean | null } | null;
}

export interface PongMsg {
  type: "pong";
  t: number;
  server_time: number;
}

export interface VisionStatusMsg {
  type: "perception.vision";
  seq: number;
  face_present: boolean;
  quality: number;
  issues: string[];
  received_hz: number;
  transit_ms?: number;
  expression?: ExpressionEstimate;
}

export type VoiceTone = "calm" | "agitated" | "soft" | "laughing";

/** Estimated tone of voice (how it sounds, not what is felt), plus the face+voice fusion. */
export interface VoiceStatusMsg {
  type: "perception.voice";
  seq: number;
  speaking: boolean;
  scores: Record<VoiceTone, number>;
  dominant: VoiceTone | "silent";
  confidence: number;
  level_rel_db: number;
  pitch_rel_st?: number | null;
  fused?: { label: string; confidence: number; source: "face" | "voice" | "both" | null };
  /** Talking to someone else (turned away), now or a moment ago: not a turn for Arjun. */
  side_talk?: boolean;
}

export type UserExpression =
  | "neutral"
  | "smiling"
  | "laughing"
  | "surprised"
  | "frowning"
  | "sad"
  | "fear"
  | "disgust"
  | "contempt";

/** Estimated *displayed* expression; describes the face, not the person's feelings. */
export interface ExpressionEstimate {
  scores: Record<Exclude<UserExpression, "neutral">, number>;
  dominant: UserExpression;
  intensity: number;
  confidence: number;
  valence: number;
  arousal: number;
  /** "cnn+facs" when the deep-learning CNN contributed, else "facs" (movement rules). */
  model?: string;
  /** The CNN's own reading: anger, contempt, disgust, fear, happiness, neutral, sadness, surprise. */
  cnn?: Record<string, number>;
}

export type AIEmotion =
  | "happiness"
  | "sadness"
  | "curiosity"
  | "surprise"
  | "excitement"
  | "calmness"
  | "empathy";

/** Target face parameters chosen by the backend expression planner. */
export interface FaceParams {
  mouth_curve: number;
  mouth_open: number;
  brow_raise: number;
  brow_tilt: number;
  eye_open: number;
  eye_squint: number;
  head_tilt: number;
  cheek_glow: number;
  laugh: number;
  tear: number;
  gaze_x?: number | null;
  gaze_y?: number | null;
  color: string;
  /** Conversation body language. */
  mode?: "idle" | "listening" | "thinking" | "speaking";
  /** Posture mirroring: lean toward you (+) or back (-), and sideways sway. */
  body_lean?: number;
  body_sway?: number;
  /** Increases each time the user blinks; the avatar sometimes blinks along. */
  blink_cue?: number;
}

export interface AIStateMsg {
  type: "ai.state";
  emotions: Record<AIEmotion, number>;
  dominant: AIEmotion;
  intensity: number;
  valence: number;
  arousal: number;
  mood: number;
  reason: string;
  face: FaceParams;
}

export type AIActionName =
  | "wave" | "nod" | "head_shake" | "tilt" | "thumbs_up" | "listen"
  | "celebrate" | "shrug" | "clap" | "comfort" | "calm_down" | "open_arms" | "think"
  | "laugh" | "handshake" | "namaste" | "eyebrow_flash" | "wink"
  | "dance" | "spin" | "bow" | "salute" | "flex" | "flying_kiss";

/** A body-language action for the avatar, optionally with words to say. */
export interface AIActionMsg {
  type: "ai.action";
  action: AIActionName;
  duration_ms: number;
  say?: string | null;
}

/** A spoken clip from the engine: fetch `audio_url` (WAV, relative to the engine) and play it. */
export interface AISpeechMsg {
  type: "ai.speech";
  text: string;
  audio_url: string;
  duration_ms: number;
  reply_id?: number | null;
  seq?: number | null;
}

export interface AIStopMsg {
  type: "ai.stop";
  reply_id: number;
}

export type ConversationState = "idle" | "listening" | "transcribing" | "thinking" | "speaking";

export interface ConversationStatusMsg {
  type: "conversation.status";
  state: ConversationState;
  listen: boolean;
  remember: boolean;
  llm: string;
  llm_model: string;
  offline: boolean;
  stt: string;
  stt_ready: boolean;
  notice?: string | null;
  /** Speech-to-speech (OpenAI Realtime) is available, and connected right now. */
  realtime?: boolean;
  realtime_live?: boolean;
}

export interface ConversationTurnMsg {
  type: "conversation.turn";
  role: "user" | "ai";
  text: string;
  final: boolean;
  reply_id?: number | null;
  seq?: number | null;
  confidence?: number | null;
}

export interface TimelineEventMsg {
  type: "timeline.event";
  t: number;
  source: "user" | "ai" | "system";
  label: string;
  confidence?: number;
  text: string;
}

export interface ErrorMsg {
  type: "error";
  code: string;
  message: string;
}

export interface CalibrationResultMsg {
  type: "calibration.result";
  ok: boolean;
  report: Record<string, { before: number; after: number }>;
  notes: string[];
  profile: FaceProfile | null;
}

export type ServerMessage =
  | WelcomeMsg
  | PongMsg
  | VisionStatusMsg
  | BodyStatusMsg
  | VoiceStatusMsg
  | AIStateMsg
  | AIActionMsg
  | AISpeechMsg
  | AIStopMsg
  | ConversationStatusMsg
  | ConversationTurnMsg
  | TimelineEventMsg
  | CalibrationResultMsg
  | RealtimeSayMsg
  | CareStatusMsg
  | BondStatusMsg
  | ErrorMsg;

const SERVER_TYPES = new Set([
  "welcome",
  "pong",
  "perception.vision",
  "perception.voice",
  "perception.body",
  "calibration.result",
  "realtime.say",
  "care.status",
  "bond.status",
  "ai.state",
  "ai.action",
  "ai.speech",
  "ai.stop",
  "conversation.status",
  "conversation.turn",
  "timeline.event",
  "error",
]);

export function parseServerMessage(raw: string): ServerMessage | null {
  try {
    const msg = JSON.parse(raw) as { type?: unknown };
    return typeof msg.type === "string" && SERVER_TYPES.has(msg.type)
      ? (msg as ServerMessage)
      : null;
  } catch {
    return null;
  }
}
