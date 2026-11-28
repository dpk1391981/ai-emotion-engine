"""Typed WebSocket protocol shared by every module.

Every message is a JSON object with a ``type`` discriminator. The frontend mirror lives in
``frontend/src/lib/protocol.ts``; keep the two in sync.
"""

from __future__ import annotations

import time
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

PROTOCOL_VERSION = 1


def now_ms() -> float:
    return time.time() * 1000.0


class _Msg(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------- client -> server


class Hello(_Msg):
    type: Literal["hello"]
    client: str = Field(max_length=64)
    protocol: int = PROTOCOL_VERSION


class Ping(_Msg):
    type: Literal["ping"]
    t: float  # client timestamp (ms), echoed back for RTT measurement


class BoundingBox(_Msg):
    """Face box in normalised image coordinates (0..1)."""

    x: float = Field(ge=-0.5, le=1.5)
    y: float = Field(ge=-0.5, le=1.5)
    w: float = Field(ge=0, le=2)
    h: float = Field(ge=0, le=2)


class HeadPose(_Msg):
    """Head rotation in degrees. 0/0/0 means facing the camera."""

    yaw: float = Field(ge=-180, le=180)
    pitch: float = Field(ge=-180, le=180)
    roll: float = Field(ge=-180, le=180)


class FaceFeatures(_Msg):
    """Compact per-frame face features. Raw video never leaves the browser."""

    type: Literal["face.features"]
    seq: int = Field(ge=0)
    ts: float  # client capture timestamp (ms since epoch)
    present: bool
    bbox: BoundingBox | None = None
    head_pose: HeadPose | None = None
    # MediaPipe / ARKit-style blendshape name -> activation (0..1). At most 52 are expected.
    blendshapes: dict[Annotated[str, Field(max_length=40)], Annotated[float, Field(ge=0, le=1)]] = (
        Field(default_factory=dict, max_length=64)
    )
    inference_ms: float = Field(default=0, ge=0)
    fps: float = Field(default=0, ge=0)


class HandObservation(_Msg):
    """One tracked hand, reduced to what gesture detection needs (no images)."""

    handedness: str = Field(default="", max_length=8)
    gesture: str = Field(default="None", max_length=20)  # MediaPipe canned gesture label
    gesture_score: float = Field(default=0, ge=0, le=1)
    x: float = Field(ge=-0.5, le=1.5)  # palm centre, normalised image coordinates
    y: float = Field(ge=-0.5, le=1.5)
    size: float = Field(ge=0, le=2)  # palm size (wrist to middle knuckle), normalised
    # Fingertips (they swing more than the palm in a wave) and an open hand judged from the
    # finger joints themselves (the canned "Open_Palm" label drops out when the hand moves).
    tip_x: float | None = Field(default=None, ge=-0.5, le=1.5)
    tip_y: float | None = Field(default=None, ge=-0.5, le=1.5)
    open: bool | None = None


class HandFeatures(_Msg):
    type: Literal["hand.features"]
    seq: int = Field(ge=0)
    ts: float
    hands: list[HandObservation] = Field(default_factory=list, max_length=2)


class BodyFeatures(_Msg):
    """33 MediaPipe Pose points × (x, y, z, visibility), normalised; [] = no body visible.
    Computed in the browser: no images are sent."""

    type: Literal["body.features"]
    seq: int = Field(ge=0)
    ts: float
    points: list[float] = Field(default_factory=list, max_length=33 * 4)


class VoiceFeatures(_Msg):
    """Compact voice features, about 10 per second. Raw audio never leaves the browser."""

    type: Literal["voice.features"]
    seq: int = Field(ge=0)
    ts: float
    speaking: bool
    ai_speaking: bool = False  # the avatar was talking: ignore (its own voice)
    speech_s: float = Field(default=0, ge=0, le=3600)  # length of the current utterance
    level_db: float = Field(ge=-160, le=10)  # speech loudness (dBFS)
    noise_db: float = Field(ge=-160, le=10)  # background noise floor (dBFS)
    pitch_hz: float | None = Field(default=None, ge=30, le=1200)
    pitch_semitone_std: float = Field(default=0, ge=0, le=48)  # pitch variability
    voiced_ratio: float = Field(default=0, ge=0, le=1)
    centroid_hz: float = Field(default=0, ge=0, le=24000)  # spectral brightness
    hf_ratio: float = Field(default=1, ge=0, le=1000)  # energy 1-4 kHz vs below 1 kHz
    rhythm_hz: float | None = Field(default=None, ge=0, le=30)  # loudness pulse rate
    rhythm_strength: float = Field(default=0, ge=-1, le=1)
    mod_depth_db: float = Field(default=0, ge=0, le=120)  # loudness swing within bursts


class ConversationConsent(_Msg):
    """listen: transcribe my speech (on this computer). remember: keep memory between sessions."""

    type: Literal["conversation.consent"]
    listen: bool
    remember: bool


class ConversationText(_Msg):
    """A typed message to the AI."""

    type: Literal["conversation.text"]
    text: str = Field(min_length=1, max_length=1000)


class MemoryForget(_Msg):
    type: Literal["memory.forget"]


class Calibrate(_Msg):
    """Use the user's current face as their personal neutral expression."""

    type: Literal["calibrate"]


CalibrationLabel = Literal["neutral", "smiling", "laughing", "sad", "surprised", "frowning",
                           "nod", "head_shake", "pause", "done", "cancel"]


class CalibrationStep(_Msg):
    """Guided "teach it your face": the expression the person is showing right now (or a
    pause between steps, done, cancel)."""

    type: Literal["calibration.step"]
    label: CalibrationLabel


class FaceProfileData(_Msg):
    """A person's face profile (kept in their browser, sent again when they reconnect)."""

    version: int = Field(default=1, ge=1, le=10)
    cnn_neutral: dict[str, Annotated[float, Field(ge=0, le=1)]] | None = Field(default=None, max_length=8)
    baseline: dict[str, Annotated[float, Field(ge=0, le=1)]] = Field(default_factory=dict, max_length=64)
    gains: dict[str, Annotated[float, Field(ge=0.5, le=3.5)]] = Field(default_factory=dict, max_length=8)
    nod_swing: float | None = Field(default=None, ge=2, le=15)
    shake_swing: float | None = Field(default=None, ge=3, le=20)


class FaceProfileMsg(_Msg):
    type: Literal["face.profile"]
    profile: FaceProfileData


class RealtimeAction(_Msg):
    """The call's voice used his body or face on purpose (its `perform` tool)."""

    type: Literal["realtime.action"]
    action: str | None = Field(default=None, max_length=32)
    expression: str | None = Field(default=None, max_length=32)


class RealtimeTurn(_Msg):
    """A finished turn of the speech-to-speech conversation (from the browser's Realtime
    connection), so the emotion engine, chat and history follow it."""

    type: Literal["realtime.turn"]
    role: Literal["user", "ai"]
    text: str = Field(min_length=1, max_length=4000)
    # False: the first words of his reply while it is still streaming, so his face can take the
    # sentence's feeling as he starts to speak (not only once he has finished).
    final: bool = True


class RelationshipSet(_Msg):
    """Who the AI is to this person (chosen when they open the app), and who they are."""

    type: Literal["relationship.set"]
    role: Literal["friend", "father", "mother", "brother", "sister", "son", "daughter",
                  "grandfather", "grandmother", "mentor"] = "friend"
    ai_name: str = Field(default="", max_length=24)
    user_name: str = Field(default="", max_length=32)
    user_age: int | None = Field(default=None, ge=3, le=110)
    user_gender: Literal["male", "female", "unspecified"] = "unspecified"


class RealtimeState(_Msg):
    """What the Realtime conversation is doing (face and turn-taking follow it)."""

    type: Literal["realtime.state"]
    state: Literal["off", "connecting", "idle", "listening", "thinking", "speaking"]


ClientMessage = Annotated[
    Hello | Ping | FaceFeatures | HandFeatures | BodyFeatures | VoiceFeatures | Calibrate
    | CalibrationStep | FaceProfileMsg | RealtimeTurn | RealtimeState | RealtimeAction
    | RelationshipSet | ConversationConsent | ConversationText | MemoryForget,
    Field(discriminator="type"),
]
client_message_adapter: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)


# ---------------------------------------------------------------- server -> client


class Welcome(_Msg):
    type: Literal["welcome"] = "welcome"
    session_id: str
    protocol: int = PROTOCOL_VERSION
    server_version: str
    face_feature_max_hz: float
    tts: bool = False  # the engine can speak (sends ai.speech clips)
    face_crop_hz: float = 0  # >0: send face snapshots this often for the emotion CNN
    # This computer's power state (battery saver makes everything 2-3x slower), if known.
    power: dict[str, Any] | None = None


class Pong(_Msg):
    type: Literal["pong"] = "pong"
    t: float
    server_time: float = Field(default_factory=now_ms)


class BodyStatus(_Msg):
    """The user's posture, as read from the body points (an estimate, not a judgement)."""

    type: Literal["perception.body"] = "perception.body"
    present: bool
    lean: float = 0.0  # -1 leaning back … +1 leaning in
    sway: float = 0.0
    label: str = ""


class VisionStatus(_Msg):
    """Backend's view of the incoming face signal: is it usable, and how reliable is it?"""

    type: Literal["perception.vision"] = "perception.vision"
    seq: int
    face_present: bool
    quality: float = Field(ge=0, le=1)  # weight the signal gets in later fusion
    issues: list[str] = Field(default_factory=list)
    received_hz: float
    transit_ms: float | None = None  # client capture -> server receive (needs synced clocks)
    # Estimated *displayed* expression; describes the face, not the person's feelings.
    expression: dict[str, Any] | None = None


class VoiceStatus(_Msg):
    """Estimated *tone of voice* (how it sounds, not what is felt) plus the face+voice fusion."""

    type: Literal["perception.voice"] = "perception.voice"
    seq: int
    speaking: bool
    scores: dict[str, float]
    dominant: str
    confidence: float = Field(ge=0, le=1)
    level_rel_db: float
    pitch_rel_st: float | None = None
    fused: dict[str, Any] | None = None
    # The person is (or was a moment ago) talking to someone else, turned away: not a turn.
    side_talk: bool = False


class AIStateMsg(_Msg):
    """The AI's simulated emotional state and the face it should be showing."""

    type: Literal["ai.state"] = "ai.state"
    emotions: dict[str, float]
    dominant: str
    intensity: float
    valence: float
    arousal: float
    mood: float
    reason: str
    face: dict[str, Any]


AIActionName = Literal["wave", "nod", "head_shake", "tilt", "thumbs_up", "listen",
                       "celebrate", "shrug", "clap", "comfort", "calm_down", "open_arms",
                       "think", "laugh", "handshake", "namaste",
                       "eyebrow_flash", "wink",
                       # performances on request
                       "dance", "spin", "bow", "salute", "flex", "flying_kiss"]


class AIAction(_Msg):
    """A body-language action for the avatar to perform, optionally with words to say."""

    type: Literal["ai.action"] = "ai.action"
    action: AIActionName
    duration_ms: int
    say: str | None = None


class AISpeech(_Msg):
    """A spoken clip for the avatar: fetch `audio_url` (WAV) from the engine and play it."""

    type: Literal["ai.speech"] = "ai.speech"
    text: str
    audio_url: str
    duration_ms: int
    reply_id: int | None = None  # set for conversation replies (sentences play in order)
    seq: int | None = None


class AIStop(_Msg):
    """Stop speaking now (the user started talking)."""

    type: Literal["ai.stop"] = "ai.stop"
    reply_id: int


class ConversationStatus(_Msg):
    type: Literal["conversation.status"] = "conversation.status"
    state: str  # idle | listening | transcribing | thinking | speaking
    listen: bool
    remember: bool
    llm: str
    llm_model: str
    offline: bool
    stt: str
    stt_ready: bool
    notice: str | None = None
    realtime: bool = False  # speech-to-speech is available (OpenAI key set)
    realtime_live: bool = False  # …and the browser is connected to it now


class ConversationTurn(_Msg):
    type: Literal["conversation.turn"] = "conversation.turn"
    role: Literal["user", "ai"]
    text: str
    final: bool = True  # user: the turn is complete; ai: always streamed per sentence
    reply_id: int | None = None
    seq: int | None = None
    confidence: float | None = None  # speech-to-text confidence for spoken user turns


class TimelineEvent(_Msg):
    type: Literal["timeline.event"] = "timeline.event"
    t: float = Field(default_factory=now_ms)
    source: Literal["user", "ai", "system"]
    label: str
    confidence: float | None = None
    text: str


class ErrorMessage(_Msg):
    type: Literal["error"] = "error"
    code: str
    message: str


class RealtimeSay(_Msg):
    """Something the AI wants to say on its own (a greeting, a check-in) while the browser's
    Realtime voice is connected: it is spoken in that voice instead of a separate clip."""

    type: Literal["realtime.say"] = "realtime.say"
    text: str  # what it would have said (for the chat and the timeline)
    prompt: str  # the situation, for the voice to react to in its own words
    kind: str = ""  # what was noticed ("sad", "wave", "nod"…): one pending notice per kind
    # False: only for the voice to know (a nod, a lean): it shapes the next reply but is not
    # worth speaking up for on its own.
    speak: bool = True


class CareStatus(_Msg):
    """How concerned the AI is for the person right now, and why (see emotion/care.py).
    Sent when it changes. Help lines are included only when it is urgent."""

    type: Literal["care.status"] = "care.status"
    level: int = Field(ge=0, le=3)  # 0 fine, 1 noticed, 2 concerned, 3 urgent
    need: str = ""  # comfort | company | rest | health | safety
    reasons: list[str] = Field(default_factory=list)
    urgent: str = ""  # crisis | health | danger
    help: list[dict[str, str]] = Field(default_factory=list)  # [{label, number}]


class BondStatus(_Msg):
    """The relationship now in effect, as the engine understood it."""

    type: Literal["bond.status"] = "bond.status"
    role: str
    ai_name: str
    address: str  # how the AI calls the user ("beta", "Papa"…)
    user_relation: str  # what the user is to the AI ("daughter", "father"…)
    age_group: str
    persona_age: int


class CalibrationResult(_Msg):
    """The fitted face profile and an honest before/after accuracy report."""

    type: Literal["calibration.result"] = "calibration.result"
    ok: bool
    report: dict[str, dict[str, float]] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    profile: FaceProfileData | None = None


ServerMessage = (
    Welcome | Pong | VisionStatus | BodyStatus | VoiceStatus | AIStateMsg | AIAction | AISpeech
    | AIStop | ConversationStatus | ConversationTurn | TimelineEvent | ErrorMessage
    | CalibrationResult | RealtimeSay | CareStatus | BondStatus
)
