"""Body-language detection: head nods and shakes, hand waves, and static hand gestures.

Everything works on short time windows of already-filtered signals:

    head pose (30 Hz) ─► HeadGestureDetector ─► "nod" | "head_shake"
    hands     (15 Hz) ─► HandGestureDetector ─► "wave" | "thumbs_up" | "thumbs_down" |
                                                "victory" | "love"

Oscillations (nod, shake, wave) are found with a zig-zag reversal counter that ignores
wiggles smaller than a minimum swing, so tracking jitter never counts as a gesture.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from app.core.protocol import HandObservation, HeadPose

GESTURE_TEXT = {
    "wave": "Waving hello",
    "nod": "Nodding (yes)",
    "head_shake": "Shaking head (no)",
    "thumbs_up": "Thumbs up",
    "thumbs_down": "Thumbs down",
    "victory": "Peace / victory sign",
    "love": "\"I love you\" sign",
    "handshake": "Reaching out a hand (handshake)",
    "eyebrow_flash": "Eyebrow flash (quick raise of the eyebrows)",
    "wink": "Wink",
    "namaste": "Namaste (palms together)",
    # eye movement
    "look_away": "Looking away (thinking, or distracted?)",
    "look_down": "Looking down",
    "eye_contact": "Looking back at Arjun",
    # body language (pose)
    "hands_up": "Both hands up (celebrating?)",
    "clap": "Clapping",
    "shrug": "Shrugging",
    "arms_crossed": "Arms crossed",
    "hands_on_face": "Hands on face",
    "hands_on_head": "Hands on head",
    "hand_on_chin": "Hand on chin (thinking)",
    "slump": "Slumped posture",
    "lean_in": "Leaning in",
    "lean_back": "Leaning back",
    "dancing": "Dancing",
    # everyday activities
    "eating": "Eating or drinking",
    "phone_call": "On the phone",
    "talking_to_someone": "Talking to someone else (turned away while speaking)",
    "yawn": "Yawning",
    "flying_kiss": "Blowing a flying kiss",
}

# MediaPipe canned gesture labels -> our gesture names.
_STATIC_GESTURES = {
    "Thumb_Up": "thumbs_up",
    "Thumb_Down": "thumbs_down",
    "Victory": "victory",
    "ILoveYou": "love",
}


@dataclass(frozen=True)
class GestureEvent:
    name: str
    confidence: float
    t_ms: float

    @property
    def text(self) -> str:
        return GESTURE_TEXT.get(self.name, self.name)


class ZigZag:
    """Counts direction reversals of a 1-D signal within a time window.

    A reversal is registered only after the signal retreats at least `min_swing` from its
    latest extreme, so small jitter is ignored however fast it is.
    """

    def __init__(self, min_swing: float, window_ms: float) -> None:
        self.min_swing = min_swing
        self.window_ms = window_ms
        self.reversals: deque[float] = deque()
        self._dir = 0
        self._ext: float | None = None
        self._lo = 0.0
        self._hi = 0.0

    def reset(self) -> None:
        self.reversals.clear()
        self._dir = 0
        self._ext = None

    def update(self, t_ms: float, v: float, min_swing: float | None = None) -> int:
        swing = self.min_swing if min_swing is None else min_swing
        if self._ext is None:
            self._ext = self._lo = self._hi = v
        elif self._dir == 0:
            self._lo, self._hi = min(self._lo, v), max(self._hi, v)
            if v - self._lo >= swing:
                self._dir, self._ext = 1, v
            elif self._hi - v >= swing:
                self._dir, self._ext = -1, v
        elif self._dir > 0:
            if v > self._ext:
                self._ext = v
            elif self._ext - v >= swing:
                self.reversals.append(t_ms)
                self._dir, self._ext = -1, v
        else:
            if v < self._ext:
                self._ext = v
            elif v - self._ext >= swing:
                self.reversals.append(t_ms)
                self._dir, self._ext = 1, v
        while self.reversals and t_ms - self.reversals[0] > self.window_ms:
            self.reversals.popleft()
        return len(self.reversals)


class HeadGestureDetector:
    """Nod = pitch oscillation; shake = yaw oscillation; the other axis must stay quieter."""

    WINDOW_MS = 1300.0
    REFRACTORY_MS = 1200.0

    def __init__(self) -> None:
        self.pitch = ZigZag(min_swing=6.0, window_ms=self.WINDOW_MS)
        self.yaw = ZigZag(min_swing=9.0, window_ms=self.WINDOW_MS)
        self._hist: deque[tuple[float, float, float]] = deque()
        self._quiet_until = 0.0

    def reset(self) -> None:
        self.pitch.reset()
        self.yaw.reset()
        self._hist.clear()

    def set_swings(self, nod: float | None, shake: float | None) -> None:
        """Personal thresholds (from the face profile): smaller nods count for a person who
        nods gently."""
        if nod:
            self.pitch.min_swing = nod
        if shake:
            self.yaw.min_swing = shake

    def update(self, pose: HeadPose | None, t_ms: float) -> GestureEvent | None:
        if pose is None:
            self.reset()
            return None
        n_pitch = self.pitch.update(t_ms, pose.pitch)
        n_yaw = self.yaw.update(t_ms, pose.yaw)
        self._hist.append((t_ms, pose.yaw, pose.pitch))
        while self._hist and t_ms - self._hist[0][0] > self.WINDOW_MS:
            self._hist.popleft()
        if t_ms < self._quiet_until or len(self._hist) < 4:
            return None

        yaws = [h[1] for h in self._hist]
        pitches = [h[2] for h in self._hist]
        yaw_range = max(yaws) - min(yaws)
        pitch_range = max(pitches) - min(pitches)

        event = None
        if n_pitch >= 2 and pitch_range > 1.3 * yaw_range:
            event = GestureEvent("nod", min(1.0, pitch_range / 16), t_ms)
        elif n_yaw >= 2 and yaw_range > 1.3 * pitch_range:
            event = GestureEvent("head_shake", min(1.0, yaw_range / 24), t_ms)
        if event:
            self.reset()
            self._quiet_until = t_ms + self.REFRACTORY_MS
        return event


class _HandTrack:
    def __init__(self) -> None:
        self.x = ZigZag(min_swing=0.04, window_ms=1600.0)
        self.open_hist: deque[tuple[float, bool]] = deque()
        self.static_label: str | None = None
        self.static_since = 0.0
        self.last_seen = 0.0
        self.size_hist: deque[tuple[float, float, float]] = deque()  # (t, size, x)
        self.reach_since: float | None = None


class HandGestureDetector:
    """Wave = an open hand swinging side to side; static signs must be held briefly."""

    WAVE_REVERSALS = 3
    WAVE_MAX_SPACING_MS = 600.0  # mean time between the last reversals (about 0.8 Hz or faster)
    STATIC_HOLD_MS = 300.0
    STATIC_MIN_SCORE = 0.6
    REFRACTORY_MS = {"wave": 4000.0, "handshake": 8000.0}
    DEFAULT_REFRACTORY_MS = 3000.0
    LOST_AFTER_MS = 400.0
    # Handshake: a hand pushed out toward the camera (it suddenly looks much bigger) and held
    # there, still, for a moment.
    REACH_MIN_SIZE = 0.16
    REACH_GROWTH = 1.35  # vs. its size up to 1.5 s earlier
    REACH_HOLD_MS = 450.0

    def __init__(self) -> None:
        self._tracks: dict[str, _HandTrack] = {}
        self._last_fired: dict[str, float] = {}

    def _can_fire(self, name: str, t_ms: float) -> bool:
        wait = self.REFRACTORY_MS.get(name, self.DEFAULT_REFRACTORY_MS)
        return t_ms - self._last_fired.get(name, -1e12) >= wait

    def update(self, hands: list[HandObservation], t_ms: float) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        for i, h in enumerate(hands):
            # Handedness labels assume a mirrored image, and ours is not, so they are only
            # used as stable keys to tell the two hands apart.
            key = h.handedness or f"hand{i}"
            tr = self._tracks.get(key)
            if tr is None or t_ms - tr.last_seen > self.LOST_AFTER_MS:
                tr = self._tracks[key] = _HandTrack()
            tr.last_seen = t_ms

            # --- wave: lateral oscillation of an open hand, scaled to the hand's size so
            # near and far hands behave alike. The fingertips are followed when known: a "hi"
            # flicks the hand at the wrist, and the palm itself hardly moves. Simulated waves
            # (10 Hz, palm swinging ±0.03, "Open_Palm" seen in 20 % of frames because the
            # moving hand blurs): 2 of 20 found with the palm and the canned label, 20 of 20
            # with the fingertips and the open hand judged from the finger joints.
            swing = min(0.12, max(0.02, 0.45 * h.size))
            reversals = tr.x.update(t_ms, h.tip_x if h.tip_x is not None else h.x, swing)
            tr.open_hist.append((t_ms, bool(h.open) or h.gesture == "Open_Palm"))
            while tr.open_hist and t_ms - tr.open_hist[0][0] > 1600.0:
                tr.open_hist.popleft()
            open_ratio = sum(o for _, o in tr.open_hist) / len(tr.open_hist)
            raised = h.y < 0.85 or (h.tip_y is not None and h.tip_y < 0.75)
            # A wave swings at about 1-4 Hz; an open hand moving while someone talks is slower
            # (simulated at 0.6 Hz it passed the reversal count alone 10 times out of 10).
            revs = tr.x.reversals
            brisk = len(revs) >= 3 and (revs[-1] - revs[-3]) / 2 <= self.WAVE_MAX_SPACING_MS
            if (
                reversals >= self.WAVE_REVERSALS
                and brisk
                and open_ratio >= 0.35
                and raised
                and self._can_fire("wave", t_ms)
            ):
                events.append(GestureEvent("wave", min(1.0, 0.5 + open_ratio / 2), t_ms))
                self._last_fired["wave"] = t_ms
                tr.x.reset()

            # --- handshake: the hand reaches toward the camera and stays there, still.
            tr.size_hist.append((t_ms, h.size, h.x))
            while tr.size_hist and t_ms - tr.size_hist[0][0] > 1500.0:
                tr.size_hist.popleft()
            smallest = min(sz for _, sz, _ in tr.size_hist)
            recent = [x for t, _, x in tr.size_hist if t_ms - t <= self.REACH_HOLD_MS]
            still = max(recent) - min(recent) < 0.6 * h.size
            reaching = h.size >= self.REACH_MIN_SIZE and h.gesture not in _STATIC_GESTURES
            if reaching and tr.reach_since is None and h.size >= self.REACH_GROWTH * smallest:
                tr.reach_since = t_ms
            elif not reaching or not still:
                tr.reach_since = None
            if (tr.reach_since is not None and t_ms - tr.reach_since >= self.REACH_HOLD_MS
                    and self._can_fire("handshake", t_ms)):
                events.append(GestureEvent("handshake", 0.8, t_ms))
                self._last_fired["handshake"] = t_ms
                tr.reach_since = None

            # --- static signs: thumbs up/down, victory, "I love you".
            confident = h.gesture_score >= self.STATIC_MIN_SCORE
            label = _STATIC_GESTURES.get(h.gesture) if confident else None
            if label != tr.static_label:
                tr.static_label, tr.static_since = label, t_ms
            elif (
                label
                and t_ms - tr.static_since >= self.STATIC_HOLD_MS
                and self._can_fire(label, t_ms)
            ):
                events.append(GestureEvent(label, round(h.gesture_score, 2), t_ms))
                self._last_fired[label] = t_ms
        return events


class FacialGestureDetector:
    """Small, quick facial gestures, from blendshapes relative to the person's resting face.

    eyebrow_flash  both brows jump up and come back down within about a second: the universal
                   friendly "hey!" signal (a held raise is surprise, not a flash)
    wink           one eye closes briefly while the other stays open (a blink closes both)
    """

    FLASH_UP, FLASH_DOWN = 0.42, 0.22
    FLASH_MIN_MS, FLASH_MAX_MS = 100.0, 1300.0
    WINK_CLOSED, WINK_OPEN, WINK_DIFF = 0.55, 0.3, 0.4
    WINK_MIN_MS, WINK_MAX_MS = 120.0, 1000.0
    REFRACTORY_MS = 3500.0

    def __init__(self) -> None:
        self._flash_since: float | None = None
        self._yawn_since: float | None = None
        self._wink_since: float | None = None
        self._blink_since: float | None = None
        self._last: dict[str, float] = {}
        self.blinks = 0  # ordinary blinks seen (both eyes); the avatar loosely syncs to them

    # A yawn: the mouth opens wide and stays open for about a second or more, without a smile
    # and without speech (a laugh or a shout opens it too, but with a smile or a voice).
    YAWN_OPEN, YAWN_MIN_MS, YAWN_REFRACTORY_MS = 0.35, 900.0, 60000.0

    def reset(self) -> None:
        self._flash_since = self._wink_since = None
        self._yawn_since = None

    def _fire(self, name: str, t: float, conf: float, refractory: float | None = None) -> GestureEvent | None:
        if t - self._last.get(name, -1e12) < (refractory or self.REFRACTORY_MS):
            return None
        self._last[name] = t
        return GestureEvent(name, round(conf, 2), t)

    def update(self, bs: dict[str, float], t: float, talking: bool = False) -> list[GestureEvent]:
        out: list[GestureEvent] = []
        g = bs.get
        opening = max(g("jawOpen", 0.0), 0.8 * (g("mouthLowerDownLeft", 0.0) + g("mouthLowerDownRight", 0.0)) / 2)
        smile = (g("mouthSmileLeft", 0.0) + g("mouthSmileRight", 0.0)) / 2
        if opening >= self.YAWN_OPEN and smile < 0.25 and not talking:
            if self._yawn_since is None:
                self._yawn_since = t
            elif t - self._yawn_since >= self.YAWN_MIN_MS:
                ev = self._fire("yawn", t, 0.7, self.YAWN_REFRACTORY_MS)
                if ev:
                    out.append(ev)
        else:
            self._yawn_since = None
        brows = (g("browOuterUpLeft", 0.0) + g("browOuterUpRight", 0.0) + g("browInnerUp", 0.0)) / 3
        if brows >= self.FLASH_UP and g("jawOpen", 0.0) < 0.3:
            if self._flash_since is None:
                self._flash_since = t
        elif brows <= self.FLASH_DOWN and self._flash_since is not None:
            held = t - self._flash_since
            self._flash_since = None
            if self.FLASH_MIN_MS <= held <= self.FLASH_MAX_MS:
                ev = self._fire("eyebrow_flash", t, 0.8)
                if ev:
                    out.append(ev)
        elif self._flash_since is not None and t - self._flash_since > self.FLASH_MAX_MS:
            self._flash_since = None  # held too long: that's surprise, not a flash

        lo, hi = sorted((g("eyeBlinkLeft", 0.0), g("eyeBlinkRight", 0.0)))
        if lo >= 0.5:  # both eyes closed: a blink
            if self._blink_since is None:
                self._blink_since = t
        elif self._blink_since is not None:
            if 40.0 <= t - self._blink_since <= 500.0:
                self.blinks += 1
            self._blink_since = None
        if hi >= self.WINK_CLOSED and lo <= self.WINK_OPEN and hi - lo >= self.WINK_DIFF:
            if self._wink_since is None:
                self._wink_since = t
        elif self._wink_since is not None:
            held = t - self._wink_since
            self._wink_since = None
            if self.WINK_MIN_MS <= held <= self.WINK_MAX_MS and hi < self.WINK_CLOSED:
                ev = self._fire("wink", t, 0.75)
                if ev:
                    out.append(ev)
        return out


class FlyingKissDetector:
    """A flying kiss: lips puckered and a hand at the mouth, then the hand sent out toward the
    camera or outward (not back down, as when eating).

    Face frames give the mouth (from the face box) and the pucker; hand frames give the hand.
    The hand may hide the lips at the moment of the kiss, so a pucker seen at any point around
    the gesture counts."""

    PUCKER = 0.35  # mouthPucker (or most of mouthFunnel) against the person's resting face
    NEAR = 0.8  # the hand within this many face widths of the mouth...
    AWAY = 1.1  # ...then this far from it (less on screen when it comes toward the camera)
    SEND_MS = 1800.0
    PUCKER_WINDOW_MS = 1500.0
    REFRACTORY_MS = 8000.0

    def __init__(self) -> None:
        self._mouth: tuple[float, float, float, float] | None = None  # x, y, face width, t
        self._pucker_at = -1e12
        self._near_at: float | None = None
        self._near_size = 0.0
        self._last = -1e12

    def face(self, pucker: float, bbox, t: float) -> None:  # noqa: ANN001 - BoundingBox
        if bbox is None:
            return
        self._mouth = (bbox.x + bbox.w / 2, bbox.y + 0.78 * bbox.h, max(0.05, bbox.w), t)
        if pucker >= self.PUCKER:
            self._pucker_at = t

    def hands(self, hands: list[HandObservation], t: float) -> GestureEvent | None:
        if self._mouth is None or t - self._mouth[3] > 1000 or not hands:
            return None
        mx, my, fw, _ = self._mouth

        def where(h: HandObservation) -> tuple[float, float]:
            hx = h.tip_x if h.tip_x is not None else h.x
            hy = h.tip_y if h.tip_y is not None else h.y
            return math.hypot(hx - mx, hy - my) / fw, hy

        h = min(hands, key=lambda o: where(o)[0])
        dist, hy = where(h)
        if dist <= self.NEAR:
            if self._near_at is None:
                self._near_size = h.size
            self._near_at = t
            return None
        if self._near_at is None:
            return None
        if t - self._near_at > self.SEND_MS:
            self._near_at = None
            return None
        sent_out = h.size >= 1.15 * self._near_size or hy <= my + 0.5 * fw  # forward or out, not down
        puckered = abs(t - self._pucker_at) <= self.PUCKER_WINDOW_MS or t - self._pucker_at <= self.SEND_MS
        if dist >= self.AWAY and sent_out and puckered and t - self._last >= self.REFRACTORY_MS:
            self._near_at = None
            self._last = t
            return GestureEvent("flying_kiss", 0.8, t)
        return None


class SideTalkDetector:
    """Talking to someone else: the person speaks while their head is turned well away from
    the screen (or just turned out of view). Arjun then stays quiet instead of answering words
    that were not meant for him, the way a polite friend on a video call waits.

    Fires `talking_to_someone` once per episode (and `active` stays true while it lasts)."""

    YAW_DEG = 28.0
    SPEECH_MS = 1200.0  # speaking this long, turned away, before it counts
    TURNED_SHARE = 0.7  # of the recent face frames
    WINDOW_MS = 1500.0
    OUT_OF_VIEW_MS = 3000.0  # the face left the view this recently (turned fully away)
    REFRACTORY_MS = 20000.0

    def __init__(self) -> None:
        self._turned: deque[tuple[float, bool]] = deque()
        self._last_face = -1e12
        self._speech_since: float | None = None
        self._last_fired = -1e12
        self.active = False
        self._active_at = -1e12

    def recently(self, t: float, within_ms: float = 1500.0) -> bool:
        """Talking to someone else now or a moment ago (the end of a sentence comes just
        after the voice stops, and it still belongs to that side conversation)."""
        return self.active or t - self._active_at <= within_ms

    def face(self, yaw: float | None, t: float) -> None:
        if yaw is None:
            return
        self._last_face = t
        self._turned.append((t, abs(yaw) >= self.YAW_DEG))
        while self._turned and t - self._turned[0][0] > self.WINDOW_MS:
            self._turned.popleft()

    def voice(self, speaking: bool, face_present: bool, t: float) -> GestureEvent | None:
        recent = [x for ts, x in self._turned if t - ts <= self.WINDOW_MS]
        turned = (bool(recent) and sum(recent) >= self.TURNED_SHARE * len(recent)
                  if face_present else t - self._last_face <= self.OUT_OF_VIEW_MS and any(recent))
        if not (speaking and turned):
            self._speech_since = None
            if not speaking:
                self.active = False
            return None
        self._speech_since = self._speech_since if self._speech_since is not None else t
        if t - self._speech_since < self.SPEECH_MS:
            return None
        was, self.active = self.active, True
        self._active_at = t
        if was or t - self._last_fired < self.REFRACTORY_MS:
            return None
        self._last_fired = t
        return GestureEvent("talking_to_someone", 0.7, t)


class GazeDetector:
    """Eye movement: where the person looks, from the eyes and the head together.

    gaze angle ≈ head angle + eye-in-head angle (the eyeLook* blendshapes, ~30° at full
    scale). The camera usually sits above or beside the screen, so "looking at Arjun" is not
    straight into the lens: the resting gaze direction is learned (slowly, only while the
    person looks that way) and only clear departures from it count.

    look_away    eyes (or head) turned well to a side or up, for 1.5 s
    look_down    gaze well below the usual direction for 2.5 s (reading, shy, low?)
    eye_contact  back to looking at Arjun after looking away for at least 2 s
    """

    EYE_DEG = 30.0
    AWAY_DEG, DOWN_DEG, UP_DEG = 22.0, 18.0, 28.0
    AWAY_MS, DOWN_MS, RETURN_AFTER_MS = 1500.0, 2500.0, 2000.0
    REFRACTORY_MS = 10000.0
    BASE_TAU_MS = 20000.0

    def __init__(self) -> None:
        self.base_h: float | None = None
        self.base_v: float | None = None
        self.state = "at_you"
        self._since = 0.0
        self._raw_state = "at_you"
        self._raw_since = 0.0
        self._fired_episode = False
        self._last: dict[str, float] = {}
        self._last_t: float | None = None

    def reset(self) -> None:
        self._last_t = None
        self._raw_state = self.state = "at_you"
        self._fired_episode = False

    @staticmethod
    def direction(bs: dict[str, float], yaw: float, pitch: float) -> tuple[float, float]:
        g = bs.get
        # + = toward the person's own left (the same sign as head yaw)
        h = ((g("eyeLookOutLeft", 0.0) + g("eyeLookInRight", 0.0))
             - (g("eyeLookInLeft", 0.0) + g("eyeLookOutRight", 0.0))) / 2
        v = ((g("eyeLookUpLeft", 0.0) + g("eyeLookUpRight", 0.0))
             - (g("eyeLookDownLeft", 0.0) + g("eyeLookDownRight", 0.0))) / 2
        return yaw + GazeDetector.EYE_DEG * h, pitch + GazeDetector.EYE_DEG * v

    def _fire(self, name: str, t: float) -> GestureEvent | None:
        if t - self._last.get(name, -1e12) < self.REFRACTORY_MS:
            return None
        self._last[name] = t
        return GestureEvent(name, 0.7, t)

    def update(self, bs: dict[str, float], yaw: float | None, pitch: float | None,
               t: float, laughing: bool = False) -> list[GestureEvent]:
        """`laughing`: people tip their head back when they laugh; that is not looking away."""
        if yaw is None or pitch is None or not bs:
            return []
        gh, gv = self.direction(bs, yaw, pitch)
        dt = 0.0 if self._last_t is None else max(0.0, min(1000.0, t - self._last_t))
        self._last_t = t
        if self.base_h is None or self.base_v is None:
            self.base_h, self.base_v = gh, gv
        dh, dv = gh - self.base_h, gv - self.base_v
        up = dv > (self.UP_DEG + (20.0 if laughing else 0.0))
        raw = ("away" if abs(dh) > self.AWAY_DEG or up
               else "down" if dv < -self.DOWN_DEG else "at_you")
        if raw == "at_you" and dt:
            # learn where "looking at Arjun" is for this person and camera
            a = 1 - math.exp(-dt / self.BASE_TAU_MS)
            self.base_h += dh * a
            self.base_v += dv * a
        if raw != self._raw_state:
            self._raw_state, self._raw_since = raw, t
        held = t - self._raw_since
        out: list[GestureEvent] = []
        prev = self.state
        if raw == "away" and held >= self.AWAY_MS:
            self.state = "away"
        elif raw == "down" and held >= self.DOWN_MS:
            self.state = "down"
        elif raw == "at_you" and held >= 300.0:
            self.state = "at_you"
        if self.state != prev:
            if self.state in ("away", "down"):
                self._since = self._raw_since  # when the eyes actually left
                ev = self._fire("look_away" if self.state == "away" else "look_down", t)
                if ev:
                    out.append(ev)
            elif self.state == "at_you" and t - self._since >= self.RETURN_AFTER_MS:
                ev = self._fire("eye_contact", t)
                if ev:
                    out.append(ev)
        return out
