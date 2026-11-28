"""Session registry and per-session orchestration.

A session wires the layers together through typed messages:

    face.features ─► perception (quality, expression, head gestures) ─┐
    hand.features ─► perception (hand gestures) ──────────────────────┤
                                                                      ▼
    tick (30 Hz) ──────────────────► emotion engine ─► expression planner ─► ai.state
                                                    └► body-language actions ─► ai.action

The layers never call each other directly; the session is the only place they meet.
"""

from __future__ import annotations

import asyncio
import logging
import struct
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings
from app.conversation.checkins import CheckInPolicy
from app.conversation.llm import LLMProvider, OfflineCompanion
from app.conversation.manager import ConversationManager
from app.conversation.memory import ConversationMemory
from app.conversation.prompt import build_context
from app.conversation.stt import NullSTT, STTProvider
from app.core.protocol import (
    AIAction,
    AIStateMsg,
    BodyFeatures,
    BondStatus,
    CareStatus,
    RelationshipSet,
    BodyStatus,
    BoundingBox,
    Calibrate,
    CalibrationResult,
    CalibrationStep,
    FaceProfileData,
    FaceProfileMsg,
    RealtimeAction,
    RealtimeSay,
    RealtimeState,
    RealtimeTurn,
    ClientMessage,
    ConversationConsent,
    ConversationText,
    ErrorMessage,
    FaceFeatures,
    HandFeatures,
    Hello,
    MemoryForget,
    Ping,
    Pong,
    ServerMessage,
    TimelineEvent,
    VisionStatus,
    VoiceFeatures,
    VoiceStatus,
    Welcome,
    now_ms,
)
from app.core.power import describe as describe_power
from app.core.power import power_state
from app.core.rate_limit import TokenBucket
from app.emotion.bond import FRIEND, Bond, make_bond
from app.emotion.care import HELPLINES, CareAnalyzer, CareState
from app.emotion.engine import EmotionStateEngine
from app.emotion.store import EmotionStateStore
from app.expression.planner import plan_face
from app.expression.tts import NullTTS, TTSProvider
from app.perception.audio.prosody import SILENCE, VoiceEstimate, VoiceToneEstimator
from app.perception.fusion import fuse
from app.perception.vision import FaceSignalTracker
from app.perception.vision.body import BodyLanguageAnalyzer
from app.core.trace import SessionTrace
from app.perception.vision.emotion_cnn import CnnEmotion, EmotionCNN, NullEmotionCNN
from app.perception.vision.expression import ABSENT, ExpressionEstimate, FacialExpressionEstimator
from app.perception.vision.gestures import (
    FacialGestureDetector,
    GazeDetector,
    GestureEvent,
    HandGestureDetector,
    FlyingKissDetector,
    HeadGestureDetector,
    SideTalkDetector,
)
from app.perception.vision.profile import PROFILE_VERSION, ProfileRecorder
from app.conversation.situations import NOTES, situation_prompt

logger = logging.getLogger(__name__)

# A client clock more than this far from ours makes transit time meaningless, so it is omitted.
_MAX_PLAUSIBLE_TRANSIT_MS = 5_000.0
# Perception older than this counts as "no face" (camera stopped, tab hidden, etc.).
_PERCEPTION_STALE_S = 2.0
# Voice features arrive about 10 times a second; older than this means the mic stopped.
_VOICE_STALE_S = 0.6
_VOICE_TEXT = {
    "agitated": "Voice sounds raised / tense",
    "soft": "Voice sounds soft / low",
    "laughing": "Laughter in the voice",
}

_USER_LABELS = {
    "neutral": "Neutral expression",
    "smiling": "Smiling",
    "laughing": "Laughing",
    "surprised": "Surprised look",
    "frowning": "Angry / frowning look",
    "sad": "Sad-looking expression",
    "fear": "Fearful / worried look",
    "disgust": "Disgusted look",
    "contempt": "Contemptuous look (smirk)",
}
# Body "gestures" that talking itself produces; not counted while the user speaks.
_MOVES_WITH_SPEECH = frozenset({"shrug", "lean_in", "lean_back"})
# A CNN reading older than this no longer describes the face. (On a busy laptop the face lane
# may run at 5-8 fps, so readings are often 0.2-0.4 s old by the time they are used.)
_CNN_STALE_S = 0.9


@dataclass
class Session:
    settings: Settings
    engine: EmotionStateEngine = field(default_factory=EmotionStateEngine)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.monotonic)
    client: str | None = None
    tts_available: bool = False
    messages: int = 0
    dropped: int = 0
    rate_limiter: TokenBucket = field(init=False)
    face: FaceSignalTracker = field(default_factory=FaceSignalTracker)
    expressions: FacialExpressionEstimator = field(default_factory=FacialExpressionEstimator)
    head_gestures: HeadGestureDetector = field(default_factory=HeadGestureDetector)
    profile_recorder: ProfileRecorder | None = None
    face_gestures: FacialGestureDetector = field(default_factory=FacialGestureDetector)
    gaze: GazeDetector = field(default_factory=GazeDetector)
    side_talk: SideTalkDetector = field(default_factory=SideTalkDetector)
    flying_kiss: FlyingKissDetector = field(default_factory=FlyingKissDetector)
    # Numbers for the session-end log line (never images or words).
    _diag: dict = field(default_factory=lambda: {"first_face": 0.0, "last_face": 0.0, "face_seen": 0,
                                                  "cnn_readings": 0, "cnn_ms_total": 0.0, "labels": {}})
    hand_gestures: HandGestureDetector = field(default_factory=HandGestureDetector)
    body: BodyLanguageAnalyzer = field(default_factory=BodyLanguageAnalyzer)
    _body_at: float = -1e9
    checkins: CheckInPolicy = field(default_factory=CheckInPolicy)
    # Who the AI is to this person, and whether they seem to need care (see emotion/).
    bond: Bond = FRIEND
    care: CareAnalyzer = field(default_factory=CareAnalyzer)
    _care_sent: tuple | None = None
    voice: VoiceToneEstimator = field(default_factory=VoiceToneEstimator)
    conversation: ConversationManager | None = None
    cnn: EmotionCNN = field(default_factory=NullEmotionCNN)

    _perceived: ExpressionEstimate | None = None
    _perceived_at: float = 0.0
    _user_bbox: BoundingBox | None = None
    _user_yaw: float | None = None
    _voice_est: VoiceEstimate | None = None
    _voice_at: float = 0.0
    _last_voice_label: str = "silent"
    _last_tick: float | None = None
    _last_user_label: str = "neutral"
    _face_quality: float = 0.0
    _cnn_result: CnnEmotion | None = None
    _cnn_busy: bool = False
    _tasks: set = field(default_factory=set)
    _recent_gestures: deque = field(default_factory=lambda: deque(maxlen=8))
    _checkin_detail: dict = field(default_factory=dict)  # kind -> "their face changed from…"
    trace: SessionTrace | None = None

    def __post_init__(self) -> None:
        self.rate_limiter = TokenBucket(
            self.settings.ws_rate_limit_per_sec, self.settings.ws_rate_limit_burst
        )
        if self.settings.trace_dir:
            self.trace = SessionTrace(self.settings.trace_dir, self.id)

    # ------------------------------------------------------------------ inbound

    def handle(self, msg: ClientMessage) -> list[ServerMessage]:
        """Processes one validated client message and returns the replies to send."""
        self.messages += 1
        if isinstance(msg, FaceFeatures):
            return self._on_face(msg)
        if isinstance(msg, HandFeatures):
            return self._on_hands(msg)
        if isinstance(msg, BodyFeatures):
            return self._on_body(msg)
        if isinstance(msg, VoiceFeatures):
            return self._on_voice(msg)
        if isinstance(msg, Ping):
            return [Pong(t=msg.t)]
        if isinstance(msg, ConversationText):
            if self.conversation:
                self.conversation.on_text(msg.text)
            return []
        if isinstance(msg, ConversationConsent):
            if self.conversation:
                self.conversation.set_consent(msg.listen, msg.remember)
            return []
        if isinstance(msg, MemoryForget):
            if self.conversation:
                self.conversation.spawn(self.conversation.forget())
            return []
        if isinstance(msg, RealtimeState):
            if self.conversation:
                self.conversation.on_realtime_state(msg.state)
            if self.trace:
                self.trace.event("rt", msg.state)
            return []
        if isinstance(msg, RealtimeAction):
            if self.engine.perform(msg.action, msg.expression, time.monotonic()) and self.trace:
                self.trace.event("perform", f"{msg.action or '-'}/{msg.expression or '-'}")
            return []
        if isinstance(msg, RelationshipSet):
            return self.set_bond(make_bond(msg.role, msg.ai_name, msg.user_name, msg.user_age,
                                           msg.user_gender))
        if isinstance(msg, RealtimeTurn):
            if self.conversation and not msg.final:
                if msg.role == "ai":
                    self.conversation.on_realtime_partial(msg.text)
                return []
            if self.conversation:
                self.conversation.on_realtime_turn(msg.role, msg.text)
            if msg.role == "ai":
                self.checkins.note_activity(time.monotonic())  # no check-in on top of his words
            return []
        if isinstance(msg, CalibrationStep):
            return self._on_calibration_step(msg.label)
        if isinstance(msg, FaceProfileMsg):
            if msg.profile.version < PROFILE_VERSION:
                # Made with an older expression model: its numbers no longer fit. Head-gesture
                # sizes still do.
                self.head_gestures.set_swings(msg.profile.nod_swing, msg.profile.shake_swing)
                return [TimelineEvent(
                    source="system", label="face profile",
                    text="Expression reading was improved, so your saved face profile is out of "
                         "date. Teach Arjun your face again for the best accuracy.")]
            self._apply_profile(msg.profile)
            return [TimelineEvent(source="system", label="face profile",
                                  text="Using your personal face profile.")]
        if isinstance(msg, Calibrate):
            self.expressions.calibrate()
            return [TimelineEvent(source="system", label="calibrated",
                                  text="Your current face is now your neutral baseline.")]
        if isinstance(msg, Hello):
            self.client = msg.client
            logger.info("session hello", extra={"session": self.id, "client": msg.client})
            out: list[ServerMessage] = [
                Welcome(
                    session_id=self.id,
                    server_version=self.settings.version,
                    face_feature_max_hz=self.settings.face_feature_max_hz,
                    tts=self.tts_available,
                    face_crop_hz=self.settings.face_crop_hz if self.cnn.available else 0,
                    power=power_state(),
                )
            ]
            if self.conversation:
                out.append(self.conversation.status())
            return out
        return []  # pragma: no cover - the union is exhaustive

    def _on_face(self, frame: FaceFeatures) -> list[ServerMessage]:
        recv = now_ms()
        result = self.face.update(frame, recv)
        if result is None:
            return []
        assessment, hz = result
        out: list[ServerMessage] = []

        self._face_quality = assessment.quality
        if assessment.face_present:
            t = frame.ts or recv
            dg = self._diag
            dg["first_face"] = dg["first_face"] or t
            dg["last_face"] = t
            dg["face_seen"] += 1
            v = self._fresh_voice()
            talking = bool(v and v.speaking and v.scores.get("laughing", 0.0) < 0.3)
            est = self.expressions.update(frame.blendshapes, assessment.quality, t,
                                          cnn=self._fresh_cnn(), talking=talking)
            self._user_bbox = frame.bbox
            # Head gestures need a reasonably frontal, stable face to be trustworthy.
            pose = frame.head_pose if assessment.quality >= 0.3 else None
            gesture = self.head_gestures.update(pose, t)
            if self.profile_recorder is not None:
                cnn = self._fresh_cnn()
                self.profile_recorder.add(
                    frame.blendshapes, self.expressions.last_rules,
                    cnn.probs if cnn else None, self.expressions.last_cnn_live,
                    frame.head_pose.pitch if frame.head_pose else None,
                    frame.head_pose.yaw if frame.head_pose else None)
                if gesture:
                    self.profile_recorder.add_gesture(gesture.name)
            if gesture:
                out.extend(self._on_gesture(gesture))
            if assessment.quality >= 0.5 and self.profile_recorder is None:
                for fg in self.face_gestures.update(self.expressions.last_corrected, t,
                                                    talking=talking):
                    out.extend(self._on_gesture(fg))
            self.side_talk.face(frame.head_pose.yaw if frame.head_pose else None, t)
            lc = self.expressions.last_corrected
            self.flying_kiss.face(max(lc.get("mouthPucker", 0.0), 0.8 * lc.get("mouthFunnel", 0.0)),
                                  frame.bbox, t)
            if self.profile_recorder is None:
                hp = frame.head_pose
                for ge in self.gaze.update(frame.blendshapes, hp.yaw if hp else None,
                                           hp.pitch if hp else None, t,
                                           laughing=est.dominant == "laughing"):
                    out.extend(self._on_gesture(ge))
            self._user_yaw = frame.head_pose.yaw if frame.head_pose else None
            self._diag["labels"][est.dominant] = self._diag["labels"].get(est.dominant, 0) + 1
            if self.trace:
                self.trace.face(frame, assessment.quality, assessment.issues, est, self.expressions)
            if est.changed and est.dominant != self._last_user_label:
                self._last_user_label = est.dominant
                out.append(TimelineEvent(
                    source="user", label=est.dominant, confidence=round(est.confidence, 2),
                    text=_USER_LABELS.get(est.dominant, est.dominant),
                ))
        else:
            est = ABSENT
            self.expressions.reset_presence()
            self.head_gestures.reset()
            self.face_gestures.reset()
            self.gaze.reset()
            self._user_yaw = None
            self._user_bbox = None
        self._perceived = est
        self._perceived_at = time.monotonic()

        transit = recv - frame.ts
        out.insert(0, VisionStatus(
            seq=frame.seq,
            face_present=assessment.face_present,
            quality=assessment.quality,
            issues=assessment.issues,
            received_hz=hz,
            transit_ms=round(transit, 1) if 0 <= transit < _MAX_PLAUSIBLE_TRANSIT_MS else None,
            expression=est.as_dict() if assessment.face_present else None,
        ))
        return out

    def _on_body(self, msg: BodyFeatures) -> list[ServerMessage]:
        out: list[ServerMessage] = []
        # Talking moves the shoulders and the upper body: while you speak, a "shrug" or a lean
        # is far more likely speech than a gesture (a real session had 9 false shrugs).
        v = self._fresh_voice()
        talking = bool(v and v.speaking)
        for gesture in self.body.update(msg.points, msg.ts or now_ms()):
            if talking and gesture.name in _MOVES_WITH_SPEECH:
                continue
            out.extend(self._on_gesture(gesture))
        self._body_at = time.monotonic()
        p = self.body.posture
        out.append(BodyStatus(present=p.present, lean=round(p.lean, 2), sway=round(p.sway, 2),
                              label=p.label))
        return out

    def _on_hands(self, msg: HandFeatures) -> list[ServerMessage]:
        out: list[ServerMessage] = []
        t = msg.ts or now_ms()
        for gesture in self.hand_gestures.update(msg.hands, t):
            out.extend(self._on_gesture(gesture))
        if (kiss := self.flying_kiss.hands(msg.hands, t)) is not None:
            out.extend(self._on_gesture(kiss))
        return out

    def _on_voice(self, msg: VoiceFeatures) -> list[ServerMessage]:
        est = self.voice.update(msg, msg.ts or now_ms())
        self._voice_est = est
        self._voice_at = time.monotonic()
        side: list[ServerMessage] = []
        face_now = self._fresh_face()
        t_voice = msg.ts or now_ms()
        ev = self.side_talk.voice(msg.speaking and not msg.ai_speaking,
                                  bool(face_now and face_now.face_present), t_voice)
        if ev:
            side = self._on_gesture(ev)
        side_talk = self.side_talk.recently(t_voice)
        if self.conversation:
            # Words said to someone else in the room are not a turn for Arjun.
            self.conversation.side_talk = side_talk
            self.conversation.on_voice(msg.speaking, msg.speech_s, msg.level_db - msg.noise_db,
                                       msg.ai_speaking, self._voice_at)
        face = self._fresh_face()
        fused = fuse(face, est)
        out: list[ServerMessage] = [VoiceStatus(
            seq=msg.seq,
            speaking=est.speaking,
            scores={k: round(v, 3) for k, v in est.scores.items()},
            dominant=est.dominant,
            confidence=round(est.confidence, 3),
            level_rel_db=round(est.level_rel_db, 1),
            pitch_rel_st=None if est.pitch_rel_st is None else round(est.pitch_rel_st, 2),
            fused=fused.as_dict(),
            side_talk=side_talk,
        )]
        out.extend(side)
        label = est.dominant if est.dominant in ("agitated", "soft", "laughing") else "calm"
        if est.changed and label != self._last_voice_label and est.speaking:
            self._last_voice_label = label
            if label != "calm":
                out.append(TimelineEvent(source="user", label=f"voice_{label}",
                                         confidence=round(est.confidence, 2),
                                         text=_VOICE_TEXT[label]))
        return out

    def _fresh_face(self) -> ExpressionEstimate | None:
        fresh = time.monotonic() - self._perceived_at < _PERCEPTION_STALE_S
        return self._perceived if fresh and self._perceived is not None else None

    def _fresh_voice(self) -> VoiceEstimate | None:
        fresh = time.monotonic() - self._voice_at < _VOICE_STALE_S
        return self._voice_est if fresh else None

    def on_binary(self, data: bytes) -> list[ServerMessage]:
        """Binary frames: b"AEEF" face snapshot (emotion CNN) or b"AEEA" utterance audio."""
        if data[:4] == b"AEEF":
            return self.on_face_crop(data)
        return self.on_audio_frame(data)

    def on_face_crop(self, data: bytes) -> list[ServerMessage]:
        """b"AEEF" + uint32 seq + float64 capture time (ms) + JPEG of an upright face."""
        if len(data) < 16 or not self.cnn.available:
            return []
        if self._cnn_busy:
            return []  # still reading the previous snapshot: skip, never fall behind
        self._cnn_busy = True
        task = asyncio.get_running_loop().create_task(self._classify(data[16:]))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return []

    async def _classify(self, jpeg: bytes) -> None:
        t0 = time.monotonic()
        try:
            result = await self.cnn.classify(jpeg)
            if result is not None:
                self._cnn_result = result
                self._diag["cnn_readings"] += 1
                self._diag["cnn_ms_total"] += (time.monotonic() - t0) * 1000
        finally:
            self._cnn_busy = False

    def _fresh_cnn(self) -> CnnEmotion | None:
        r = self._cnn_result
        return r if r is not None and time.monotonic() - r.t < _CNN_STALE_S else None

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.wait(self._tasks)
        if self.conversation:
            await self.conversation.close()

    def on_audio_frame(self, data: bytes) -> list[ServerMessage]:
        """One finished utterance: b"AEEA" + uint32 sample rate + 16-bit mono PCM."""
        if len(data) < 8 or data[:4] != b"AEEA":
            return [ErrorMessage(code="invalid_audio", message="unknown audio frame")]
        (rate,) = struct.unpack("<I", data[4:8])
        if not 8000 <= rate <= 48000:
            return [ErrorMessage(code="invalid_audio", message="unsupported sample rate")]
        if self.conversation:
            self.conversation.on_audio(data[8:], rate)
        return []

    def conversation_context(self) -> dict:
        """What the language model may know this turn: estimates with their confidence and
        signal quality, plus a read-only view of the AI's simulated emotions."""
        now = time.monotonic()
        face = self._fresh_face()
        voice = self._fresh_voice()
        face_ctx = None
        if face is not None and face.face_present:
            top = sorted(face.scores.items(), key=lambda kv: -kv[1])[:3]
            face_ctx = {
                "visible": True,
                "expression": face.dominant,
                "confidence": round(face.confidence, 2),
                "signal_quality": round(self._face_quality, 2),
                "scores": {k: round(v, 2) for k, v in top},
                "model": face.model,
            }
        voice_ctx = None
        if voice is not None:
            voice_ctx = {"tone": voice.dominant, "confidence": round(voice.confidence, 2)}
        fused = fuse(face, voice).as_dict() if (face or voice) else None
        e = self.engine
        c = self.care.state
        return build_context(
            care=c.as_dict() if c.level else None,
            face=face_ctx,
            voice=voice_ctx,
            combined=fused,
            gestures=[name for t, name in self._recent_gestures if now - t < 15],
            ai_state={
                "dominant": e.dominant,
                "intensity": round(e.emotions[e.dominant], 2),
                "mood": round(e.mood, 2),
                "levels": {k: round(v, 2) for k, v in e.emotions.items()},
            },
        )

    def _maybe_check_in(self, est: ExpressionEstimate, voice: VoiceEstimate | None,
                        care: CareState | None = None) -> None:
        now = time.monotonic()
        conv = self.conversation
        if conv is not None and conv.busy(now) and not conv.realtime_live:
            return  # the user (or the conversation) has the floor: don't interrupt
        if self.profile_recorder is not None:
            return  # teaching it your face: those expressions are acted, not felt
        live = bool(conv and conv.realtime_live)
        check_in = self.checkins.update(est, self._user_yaw, now, voice,
                                        conversation_active=bool(conv and (conv.listen or conv.realtime_live)),
                                        care=care, live_call=live,
                                        ai_talking=bool(conv and conv.state == "speaking"))
        if check_in:
            if self.trace:
                self.trace.event("checkin", check_in.kind)
            if check_in.detail:
                self._checkin_detail[check_in.kind] = check_in.detail
            self.engine.ask(check_in.action, check_in.say, check_in.reason, check_in.kind, now)

    def _on_calibration_step(self, label: str) -> list[ServerMessage]:
        if label == "cancel":
            self.profile_recorder = None
            return []
        if label == "done":
            rec, self.profile_recorder = self.profile_recorder, None
            fit = rec.fit() if rec else None
            if fit is None:
                return [CalibrationResult(ok=False, notes=[
                    "Not enough of your face was seen. Keep your face in view and try again."])]
            data = FaceProfileData.model_validate(fit.profile.as_dict())
            self._apply_profile(data)
            logger.info("face profile fitted", extra={  # numbers only
                "session": self.id, "report": fit.report})
            return [CalibrationResult(ok=True, report=fit.report, notes=fit.notes, profile=data),
                    TimelineEvent(source="system", label="face profile",
                                  text="Learned your face: expressions are now read for you.")]
        if self.profile_recorder is None:
            self.profile_recorder = ProfileRecorder()
        self.profile_recorder.set_step(None if label == "pause" else label)
        return []

    def set_bond(self, bond: Bond) -> list[ServerMessage]:
        """The relationship the person chose: it shapes the AI's feelings, words and voice."""
        changed = bond != self.bond
        self.bond = bond
        self.engine.profile = bond.profile
        self.checkins.address = bond.address
        self.care.set_age_group(bond.age_group)
        if self.conversation:
            self.conversation.set_bond(bond)
        logger.info("relationship set", extra={  # no names
            "session": self.id, "role": bond.role, "age_group": bond.age_group})
        out: list[ServerMessage] = [BondStatus(
            role=bond.role, ai_name=bond.name, address=bond.address,
            user_relation=bond.user_relation, age_group=bond.age_group,
            persona_age=bond.persona_age)]
        if changed and bond.role != "friend":
            out.append(TimelineEvent(source="system", label="relationship",
                                     text=f"{bond.name} is now {bond.spec.title}."))
        return out

    def on_user_words(self, text: str, now: float) -> None:
        """What the person said (typed or spoken), for the care analysis. Words are checked
        here and never stored."""
        urgent = self.care.on_words(text, now)
        if urgent:
            logger.info("care: urgent words", extra={"session": self.id, "kind": urgent})
            if self.trace:
                self.trace.event("care_words", urgent)

    def _care_message(self, c: CareState) -> CareStatus | None:
        key = (c.level, c.need, c.urgent_kind)
        if key == self._care_sent:
            return None
        self._care_sent = key
        if self.trace:
            self.trace.event("care", f"L{c.level}:{c.need or '-'}", c.score)
        return CareStatus(level=c.level, need=c.need, reasons=list(c.reasons), urgent=c.urgent_kind,
                          help=[{"label": a, "number": b} for a, b in HELPLINES] if c.level == 3 else [])

    def _apply_profile(self, p: FaceProfileData) -> None:
        self.expressions.apply_profile(p.cnn_neutral, p.baseline, p.gains)
        self.head_gestures.set_swings(p.nod_swing, p.shake_swing)

    def _on_gesture(self, g: GestureEvent) -> list[ServerMessage]:
        # (No check-in pause here: a nod or a shift in the chair is not the AI speaking. The
        # pause starts when he actually says something.)
        self._recent_gestures.append((time.monotonic(), g.name))
        self.engine.on_gesture(g.name, g.confidence, time.monotonic())
        self.care.on_gesture(g.name, time.monotonic())
        if self.trace:
            self.trace.event("gesture", g.name, g.confidence)
        out: list[ServerMessage] = [TimelineEvent(source="user", label=g.name,
                                                  confidence=round(g.confidence, 2), text=g.text)]
        if g.name in NOTES and self.conversation is not None and self.conversation.realtime_live:
            # The call's voice should know (it shapes the next reply), without speaking up.
            out.append(RealtimeSay(text="", prompt=NOTES[g.name], kind=g.name, speak=False))
        return out

    # ------------------------------------------------------------------ periodic

    def tick(self) -> list[ServerMessage]:
        """Advances the AI's emotional state one step. Called at `emotion_tick_hz`."""
        now = time.monotonic()
        dt = 1 / self.settings.emotion_tick_hz if self._last_tick is None else now - self._last_tick
        self._last_tick = now

        fresh = self._perceived is not None and now - self._perceived_at < _PERCEPTION_STALE_S
        perceived = self._perceived if fresh else ABSENT
        voice = self._fresh_voice() or SILENCE
        care = self.care.update(perceived if fresh else None, voice, now)
        self.engine.care_level = care.level
        self._maybe_check_in(perceived, voice, care)
        mode = "idle"
        if self.conversation:
            self.conversation.tick(now)
            mode = self.conversation.face_mode
        state = self.engine.tick(dt, perceived, now, voice)
        posture = self.body.posture if now - self._body_at < 1.0 else None
        style = self.conversation.speech_style if self.conversation else None
        face = plan_face(state, self._user_bbox if fresh else None, perceived, voice, mode,
                         posture, style, self.face_gestures.blinks,
                         acted=self.engine.acted_expression(now))
        if self.trace:
            self.trace.ai(face.as_dict(), state.dominant, mode)

        out: list[ServerMessage] = [AIStateMsg(
            emotions=state.emotions, dominant=state.dominant, intensity=state.intensity,
            valence=state.valence, arousal=state.arousal, mood=state.mood,
            reason=state.reason, face=face.as_dict(),
        )]
        if (cm := self._care_message(care)) is not None:
            out.append(cm)
        if state.changed:
            out.append(TimelineEvent(source="ai", label=state.dominant, text=state.reason))
        # Never start talking over the user: the gesture stays (a wave, a nod), the words go.
        busy = self.conversation is not None and self.conversation.busy(now)
        live = self.conversation is not None and self.conversation.realtime_live
        for act in self.engine.drain_actions():
            if live:
                # In a call the browser hears the call and decides when to say it: at once if
                # it's quiet, else with the next reply. Nothing noticed is dropped for being
                # busy. (Gestures without words, like a nod, reach the voice as notes from
                # _on_gesture.)
                if act.say:
                    prompt = situation_prompt(act.kind, act.say)
                    detail = self._checkin_detail.pop(act.kind or "", "")
                    out.append(RealtimeSay(text=act.say, prompt=f"{prompt} {detail}".strip(),
                                           kind=act.kind or act.action))
                    self.checkins.note_activity(now)
                out.append(AIAction(action=act.action, duration_ms=act.duration_ms, say=None))
                if act.say:
                    out.append(TimelineEvent(source="ai", label=act.action,
                                             text=f'{act.action.replace("_", " ").capitalize()}: "{act.say}"'))
                continue
            say = None if busy else act.say
            out.append(AIAction(action=act.action, duration_ms=act.duration_ms, say=say))
            if say:
                self.checkins.note_activity(now)
            text = act.action.replace("_", " ").capitalize()
            if say:
                text += f': "{say}"'
            out.append(TimelineEvent(source="ai", label=act.action, text=text))
        return out

    def summary(self) -> dict[str, object]:
        d = self._diag
        span = (d["last_face"] - d["first_face"]) / 1000 if d["first_face"] else 0.0
        diag = {
            "power": describe_power(power_state()),
            "face_fps": round(d["face_seen"] / span, 1) if span > 1 else None,
            "cnn_readings": d["cnn_readings"],
            "cnn_ms_avg": round(d["cnn_ms_total"] / d["cnn_readings"]) if d["cnn_readings"] else None,
            "expressions_seen": dict(sorted(d["labels"].items(), key=lambda kv: -kv[1])[:6]),
        }
        return {
            **diag,
            "session": self.id,
            "client": self.client,
            "duration_s": round(time.monotonic() - self.started, 1),
            "messages": self.messages,
            "face_frames": self.face.frames,
            "dropped": self.dropped,
            "out_of_order": self.face.out_of_order,
            **(self.conversation.stats if self.conversation else {}),
        }


class SessionManager:
    def __init__(
        self,
        settings: Settings,
        tts_available: bool = False,
        llm: LLMProvider | None = None,
        stt: STTProvider | None = None,
        tts: TTSProvider | None = None,
        memory: ConversationMemory | None = None,
        cnn: EmotionCNN | None = None,
    ) -> None:
        self.settings = settings
        self.cnn = cnn or NullEmotionCNN()
        self.tts_available = tts_available
        self.llm = llm or OfflineCompanion()
        self.stt = stt or NullSTT()
        self.tts = tts or NullTTS()
        self.memory = memory or ConversationMemory(None)
        self.store = EmotionStateStore(Path(settings.state_file)) if settings.state_file else None
        self._sessions: dict[str, Session] = {}

    def create(self) -> Session:
        engine = self.store.load() if self.store else EmotionStateEngine()
        session = Session(settings=self.settings, engine=engine, tts_available=self.tts_available,
                          cnn=self.cnn)
        session.conversation = ConversationManager(
            llm=self.llm, stt=self.stt, tts=self.tts, memory=self.memory,
            engine=engine, context_fn=session.conversation_context,
        )
        session.conversation.on_speech = session.checkins.note_activity
        session.conversation.on_ai_speaking = session.checkins.note_ai_speaking
        session.conversation.on_user_words = session.on_user_words
        session.conversation.realtime_available = bool(
            self.settings.realtime_enabled and self.settings.openai_key)
        self._sessions[session.id] = session
        return session

    async def close(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session:
            await session.close()
            if self.store:
                await self.store.save(session.engine)
            summary = session.summary()
            if session.trace and (path := session.trace.write(summary)):
                summary["trace"] = str(path)
            logger.info("session closed", extra=summary)

    async def persist(self, session: Session) -> None:
        if self.store:
            await self.store.save(session.engine)

    @property
    def active(self) -> int:
        return len(self._sessions)
