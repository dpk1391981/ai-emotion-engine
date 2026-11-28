"""Body language from the 33 MediaPipe Pose points (computed in the browser, no images).

Turns posture into events the emotion engine reacts to, plus a continuous posture the
avatar mirrors (leaning in or back, swaying):

    hands_up       both hands above the head                       (celebrating)
    clap           hands meeting repeatedly in front of the chest
    shrug          shoulders jump up for a moment                   ("I don't know")
    arms_crossed   forearms crossed in front of the body            (closed, guarded)
    hands_on_face  both hands at the face                           (upset, embarrassed)
    hands_on_head  both hands on top of / beside the head           ("oh no!")
    hand_on_chin   one hand at the chin                             (thinking)
    namaste        palms pressed together in front of the chest     (greeting)
    slump          head sinks toward the shoulders and stays        (tired, low)
    eating         a hand comes up to the mouth again and again      (eating or drinking)
    phone_call     a hand held at the ear                            (on the phone)
    dancing        the body grooves in a rhythm for a few seconds   (dancing: he dances along)
    lean_in        clearly closer to the camera than usual          (interested)
    lean_back      clearly further back than usual                  (relaxed, distant)

Everything is measured relative to the shoulder width, so it works at any distance, and
relative to the person's own usual posture (a slowly adapting baseline).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.perception.vision.gestures import GestureEvent, ZigZag

NOSE, L_EAR, R_EAR = 0, 7, 8
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR = 11, 12, 13, 14, 15, 16
MOUTH_L, MOUTH_R = 9, 10
N_POINTS = 33

HOLD_MS = {"hands_up": 250.0, "arms_crossed": 700.0, "hands_on_face": 450.0,
           "hands_on_head": 400.0, "hand_on_chin": 900.0, "slump": 1500.0,
           "lean_in": 700.0, "lean_back": 900.0, "namaste": 600.0, "phone_call": 2500.0}
REFRACTORY_MS = 5000.0
# Eating or drinking: separate trips of a hand up to the mouth (each shorter than a "thinking"
# hand on the chin, with a pause between them for chewing) within a minute. One or two trips
# are a scratch, a cough or fixing glasses: in a real session two face touches while adjusting
# the laptop were taken for eating, so it takes three.
BITE_MAX_MS = 4000.0
BITE_GAP_MS = 1500.0
BITES_FOR_EATING = 3
BITE_WINDOW_MS = 60000.0
EATING_REFRACTORY_MS = 120000.0
# Dancing: the torso (shoulder line) sways, bounces or rocks back and forth in a rhythm, with
# enough movement, for a few seconds. Talking, nodding, a wave (one arm, the torso still) or a
# shift in the chair do not repeat like that. Re-reported every DANCE_REFRACTORY_MS while it lasts,
# so he keeps dancing along (his dance is 5.6 s long).
DANCE_WINDOW_MS = 3000.0
DANCE_MIN_SPAN_MS = 2400.0
DANCE_REVERSALS = 4  # back-and-forth turns of the torso in the window (two full beats)
DANCE_TORSO_SPEED = 0.45  # mean torso movement, shoulder widths per second
DANCE_ARMS_SPEED = 1.2  # ...or less torso but busy arms (both) with a rhythmic torso
DANCE_REFRACTORY_MS = 7000.0
BASELINE_TAU_S = 12.0  # how quickly "your usual posture" adapts (only while calm)


@dataclass(frozen=True)
class Posture:
    present: bool
    lean: float = 0.0  # -1 leaning back … +1 leaning in
    sway: float = 0.0  # -1 … +1 shoulder line tilt (roll), as seen in the image
    label: str = "upright"

    def as_dict(self) -> dict[str, object]:
        return {"present": self.present, "lean": round(self.lean, 2),
                "sway": round(self.sway, 2), "label": self.label}


ABSENT = Posture(present=False, label="not visible")


@dataclass
class _P:
    x: float
    y: float
    v: float


class BodyLanguageAnalyzer:
    def __init__(self) -> None:
        self._base: dict[str, float] | None = None
        self._since: dict[str, float] = {}  # condition -> when it started holding
        self._last_fired: dict[str, float] = {}
        self._active: set[str] = set()  # sustained postures already reported
        self._clap = ZigZag(min_swing=0.25, window_ms=1600.0)
        self._sh_hist: list[tuple[float, float]] = []  # (t, shoulders height) for shrugs
        self._bites: list[float] = []  # when a hand last came up to the mouth (eating)
        self._at_mouth_since: float | None = None
        # dancing: recent (t, torso x, torso y, roll, left wrist, right wrist), in shoulder widths
        self._groove: list[tuple[float, float, float, float, float, float, float, float]] = []
        self._sway = ZigZag(min_swing=0.08, window_ms=DANCE_WINDOW_MS)
        self._bounce = ZigZag(min_swing=0.06, window_ms=DANCE_WINDOW_MS)
        self._rock = ZigZag(min_swing=5.0, window_ms=DANCE_WINDOW_MS)
        self.dancing = False
        self._last_t: float | None = None
        self.posture: Posture = ABSENT

    # ------------------------------------------------------------------ helpers

    def _fire(self, name: str, t_ms: float, conf: float, out: list[GestureEvent]) -> None:
        if t_ms - self._last_fired.get(name, -1e12) < REFRACTORY_MS:
            return
        self._last_fired[name] = t_ms
        out.append(GestureEvent(name, round(min(1.0, conf), 2), t_ms))

    def _held(self, name: str, cond: bool, t_ms: float) -> bool:
        """True once `cond` has held for HOLD_MS[name]; reported once per episode."""
        if not cond:
            self._since.pop(name, None)
            self._active.discard(name)
            return False
        start = self._since.setdefault(name, t_ms)
        if t_ms - start >= HOLD_MS[name] and name not in self._active:
            self._active.add(name)
            return True
        return False

    # ------------------------------------------------------------------ update

    def update(self, points: list[float], t_ms: float) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        if len(points) < N_POINTS * 4:
            self._lost()
            return events
        p = [_P(points[i * 4], points[i * 4 + 1], points[i * 4 + 3]) for i in range(N_POINTS)]
        ls, rs, nose = p[L_SH], p[R_SH], p[NOSE]
        if min(ls.v, rs.v, nose.v) < 0.5:
            self._lost()
            return events
        sw = math.hypot(ls.x - rs.x, ls.y - rs.y)
        if sw < 0.05:
            self._lost()
            return events
        dt = 0.0 if self._last_t is None else max(0.0, min(0.5, (t_ms - self._last_t) / 1000))
        self._last_t = t_ms
        mx, my = (ls.x + rs.x) / 2, (ls.y + rs.y) / 2
        head_h = (my - nose.y) / sw  # nose height above the shoulders (shrinks: slump/shrug)
        roll = math.degrees(math.atan2(rs.y - ls.y, rs.x - ls.x))
        roll = roll - 180 if roll > 90 else roll + 180 if roll < -90 else roll

        base = self._base
        if base is None:
            base = self._base = {"sw": sw, "head_h": head_h, "my": my}
        lean_ratio = sw / base["sw"] - 1
        lean = max(-1.0, min(1.0, lean_ratio / 0.18))
        sink = (base["head_h"] - head_h)  # + when the head sinks toward the shoulders
        sh_up = (base["my"] - my) / sw  # + when the shoulders rise in the image

        def vis(i: int) -> bool:
            return p[i].v >= 0.5

        lw, rw = p[L_WR], p[R_WR]
        both_hands = vis(L_WR) and vis(R_WR)
        near = lambda a, b, r: math.hypot(a.x - b.x, a.y - b.y) < r * sw  # noqa: E731

        # hands up: both wrists above the head
        hands_up = both_hands and lw.y < nose.y - 0.35 * sw and rw.y < nose.y - 0.35 * sw
        if self._held("hands_up", hands_up, t_ms):
            self._fire("hands_up", t_ms, min(lw.v, rw.v), events)

        # hands on the head: both wrists at or above the ears, close to the head
        ear_y = min(p[L_EAR].y, p[R_EAR].y)
        on_head = (both_hands and not hands_up and lw.y < ear_y + 0.1 * sw
                   and rw.y < ear_y + 0.1 * sw and near(lw, nose, 1.0) and near(rw, nose, 1.0))
        if self._held("hands_on_head", on_head, t_ms):
            self._fire("hands_on_head", t_ms, min(lw.v, rw.v), events)

        # hands on the face: both wrists close to the nose, below the eyes
        on_face = (both_hands and not on_head and near(lw, nose, 0.6) and near(rw, nose, 0.6))
        if self._held("hands_on_face", on_face, t_ms):
            self._fire("hands_on_face", t_ms, min(lw.v, rw.v), events)

        # one hand at the chin
        mouth = _P((p[MOUTH_L].x + p[MOUTH_R].x) / 2, (p[MOUTH_L].y + p[MOUTH_R].y) / 2, 1)
        chin = _P(mouth.x, mouth.y + 0.15 * sw, 1)
        one_chin = (not on_face) and (
            (vis(L_WR) and near(lw, chin, 0.35) and not (vis(R_WR) and near(rw, chin, 0.6)))
            or (vis(R_WR) and near(rw, chin, 0.35) and not (vis(L_WR) and near(lw, chin, 0.6))))
        # eating: a wrist comes up to the mouth (food or a cup is in the fingers, so the wrist
        # stops a little below and beside it) and goes down again; repeated, that is a meal.
        at_mouth = (not on_face) and any(vis(i) and near(p[i], mouth, 0.42) and p[i].y > nose.y
                                         for i in (L_WR, R_WR))
        if at_mouth and self._at_mouth_since is None:
            self._at_mouth_since = t_ms
        elif not at_mouth and self._at_mouth_since is not None:
            if (t_ms - self._at_mouth_since <= BITE_MAX_MS
                    and (not self._bites or self._at_mouth_since - self._bites[-1] >= BITE_GAP_MS)):
                self._bites.append(t_ms)
            self._at_mouth_since = None
        self._bites = [b for b in self._bites if t_ms - b <= BITE_WINDOW_MS]
        if (len(self._bites) >= BITES_FOR_EATING
                and t_ms - self._last_fired.get("eating", -1e12) >= EATING_REFRACTORY_MS):
            self._last_fired["eating"] = t_ms
            self._bites.clear()
            events.append(GestureEvent("eating", 0.7, t_ms))
        eating_now = bool(self._bites) or self._at_mouth_since is not None
        if self._held("hand_on_chin", one_chin and not eating_now, t_ms):
            self._fire("hand_on_chin", t_ms, 0.8, events)

        # on the phone: one hand held at the ear for a few seconds
        at_ear = any(vis(w) and vis(e) and near(p[w], p[e], 0.45) for w, e in ((L_WR, L_EAR), (R_WR, R_EAR)))
        if self._held("phone_call", at_ear and not on_head, t_ms):
            self._fire("phone_call", t_ms, 0.7, events)

        # arms crossed: wrists in front of the body, each on the other side of the midline
        crossed = (both_hands and vis(L_EL) and vis(R_EL)
                   and my + 0.2 * sw < lw.y < my + 1.6 * sw and my + 0.2 * sw < rw.y < my + 1.6 * sw
                   and (lw.x - mx) * (ls.x - mx) < 0 and (rw.x - mx) * (rs.x - mx) < 0
                   and abs(lw.x - mx) > 0.08 * sw and abs(rw.x - mx) > 0.08 * sw)
        if self._held("arms_crossed", crossed, t_ms):
            self._fire("arms_crossed", t_ms, min(lw.v, rw.v), events)

        # namaste: both hands together, still, in front of the chest at the body's midline
        namaste = (both_hands and near(lw, rw, 0.32) and my - 0.1 * sw < (lw.y + rw.y) / 2 < my + 1.3 * sw
                   and abs((lw.x + rw.x) / 2 - mx) < 0.35 * sw)
        if self._held("namaste", namaste, t_ms):
            self._fire("namaste", t_ms, min(lw.v, rw.v), events)

        # clapping: the distance between the hands opens and closes quickly, close together,
        # in front of the chest
        if both_hands and my < (lw.y + rw.y) / 2 < my + 1.8 * sw:
            d = math.hypot(lw.x - rw.x, lw.y - rw.y) / sw
            n = self._clap.update(t_ms, d)
            if n >= 4 and d < 0.9:
                self._fire("clap", t_ms, 0.8, events)
                self._clap.reset()
        else:
            self._clap.reset()

        # shrug: the shoulders jump up quickly (within 0.6 s) and the head doesn't move up
        self._sh_hist.append((t_ms, sh_up))
        while self._sh_hist and t_ms - self._sh_hist[0][0] > 600:
            self._sh_hist.pop(0)
        low = min(v for _, v in self._sh_hist)
        # Both shoulders must really be in view: when the camera shows only the face, the
        # pose model guesses shoulders below the frame, and a jumpy guess looks like a shrug.
        shoulders_seen = min(ls.v, rs.v) >= 0.8 and max(ls.y, rs.y) <= 0.95
        if shoulders_seen and sh_up - low > 0.1 and sink > 0.06:
            self._fire("shrug", t_ms, min(1.0, (sh_up - low) * 5), events)

        # slump: the head sinks toward the shoulders and stays there
        slumped = sink > 0.22 and sh_up < 0.06
        if self._held("slump", slumped, t_ms):
            self._fire("slump", t_ms, min(1.0, sink * 2.5), events)

        if self._held("lean_in", lean_ratio > 0.16, t_ms):
            self._fire("lean_in", t_ms, min(1.0, lean_ratio * 4), events)
        if self._held("lean_back", lean_ratio < -0.16, t_ms):
            self._fire("lean_back", t_ms, min(1.0, -lean_ratio * 4), events)

        # dancing: a rhythmic torso (sway, bounce or rock) with plenty of movement
        clapping = t_ms - self._last_fired.get("clap", -1e12) < 2500.0  # clapping along is a clap
        dancing = self._dance(t_ms, mx / base["sw"], my / base["sw"], roll,
                              (lw.x - mx) / sw if vis(L_WR) else math.nan, (lw.y - my) / sw if vis(L_WR) else math.nan,
                              (rw.x - mx) / sw if vis(R_WR) else math.nan, (rw.y - my) / sw if vis(R_WR) else math.nan)
        self.dancing = dancing and not clapping
        if (self.dancing and t_ms - self._last_fired.get("dancing", -1e12) >= DANCE_REFRACTORY_MS):
            self._last_fired["dancing"] = t_ms
            events.append(GestureEvent("dancing", 0.75, t_ms))

        # Learn the usual posture slowly, only while nothing special is going on.
        calm = (not (hands_up or on_head or on_face or crossed or slumped or self.dancing)
                and abs(sh_up) < 0.1)
        if calm and dt > 0:
            a = 1 - math.exp(-dt / BASELINE_TAU_S)
            base["sw"] += (sw - base["sw"]) * a
            base["head_h"] += (head_h - base["head_h"]) * a
            base["my"] += (my - base["my"]) * a

        label = ("dancing" if self.dancing else "hands up" if hands_up else "hands on head" if on_head
                 else "hands on face" if on_face else "arms crossed" if crossed
                 else "slumped" if slumped else "leaning in" if lean_ratio > 0.16
                 else "leaning back" if lean_ratio < -0.16 else "upright")
        self.posture = Posture(True, lean, max(-1.0, min(1.0, roll / 15)), label)
        return events

    def _dance(self, t_ms: float, x: float, y: float, roll: float,
               lx: float, ly: float, rx: float, ry: float) -> bool:
        """True while the torso moves back and forth in a rhythm, with enough energy."""
        self._groove.append((t_ms, x, y, roll, lx, ly, rx, ry))
        while self._groove and t_ms - self._groove[0][0] > DANCE_WINDOW_MS:
            self._groove.pop(0)
        turns = max(self._sway.update(t_ms, x), self._bounce.update(t_ms, y),
                    self._rock.update(t_ms, roll))
        g = self._groove
        span = g[-1][0] - g[0][0]
        if span < DANCE_MIN_SPAN_MS or turns < DANCE_REVERSALS:
            return False
        secs = span / 1000
        steps = list(zip(g, g[1:], strict=False))
        torso = sum(math.hypot(b[1] - a[1], b[2] - a[2]) + abs(b[3] - a[3]) / 60
                    for a, b in steps) / secs

        def arm(i: int) -> float:
            d = [math.hypot(b[i] - a[i], b[i + 1] - a[i + 1]) for a, b in steps]
            d = [v for v in d if not math.isnan(v)]
            return sum(d) / secs if len(d) >= 0.6 * (len(g) - 1) else 0.0

        arms = min(arm(4), arm(6))  # both arms: a wave moves only one
        return torso >= DANCE_TORSO_SPEED or (
            torso >= 0.5 * DANCE_TORSO_SPEED and arms >= DANCE_ARMS_SPEED)

    def _lost(self) -> None:
        self.posture = ABSENT
        self._groove.clear()
        self._sway.reset()
        self._bounce.reset()
        self._rock.reset()
        self.dancing = False
        self._since.clear()
        self._active.clear()
        self._clap.reset()
        self._sh_hist.clear()
        self._at_mouth_since = None
        self._last_t = None
