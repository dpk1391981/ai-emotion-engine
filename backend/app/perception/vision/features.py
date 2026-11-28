"""Face signal quality assessment.

Phase 1 decides how much the face signal can be trusted. Expression estimates from
Phase 2 are multiplied by this quality, so a turned head, a tiny face or a flickering
detection lowers confidence instead of producing a confident wrong reading.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

from app.core.protocol import FaceFeatures

# Thresholds. Blendshape accuracy drops off past these angles. A laptop webcam sits above the
# screen, so a face looking at the screen is already pitched 10-20 degrees, and people tip their
# head back when they laugh: the soft limits leave room for both.
YAW_SOFT, YAW_HARD = 25.0, 50.0
PITCH_SOFT, PITCH_HARD = 22.0, 42.0
ROLL_SOFT, ROLL_HARD = 20.0, 45.0
# Face box area as a fraction of the frame.
MIN_AREA_HARD, MIN_AREA_SOFT = 0.01, 0.04


def _falloff(value: float, soft: float, hard: float) -> float:
    """1.0 up to ``soft``, linearly down to 0.0 at ``hard``."""
    v = abs(value)
    if v <= soft:
        return 1.0
    if v >= hard:
        return 0.0
    return 1.0 - (v - soft) / (hard - soft)


@dataclass(frozen=True)
class VisionAssessment:
    face_present: bool
    quality: float
    issues: list[str] = field(default_factory=list)


def assess_quality(frame: FaceFeatures, presence_ratio: float = 1.0) -> VisionAssessment:
    """Score a single frame from 0 to 1, given how consistently the face was seen recently."""
    if not frame.present:
        return VisionAssessment(face_present=False, quality=0.0, issues=["no_face"])

    issues: list[str] = []
    score = 1.0

    if frame.head_pose is not None:
        hp = frame.head_pose
        pose = min(
            _falloff(hp.yaw, YAW_SOFT, YAW_HARD),
            _falloff(hp.pitch, PITCH_SOFT, PITCH_HARD),
            _falloff(hp.roll, ROLL_SOFT, ROLL_HARD),
        )
        if pose < 1.0:
            issues.append("head_turned")
        score *= pose
    else:
        issues.append("no_head_pose")
        score *= 0.8

    if frame.bbox is not None:
        area = max(0.0, frame.bbox.w) * max(0.0, frame.bbox.h)
        if area < MIN_AREA_HARD:
            size = 0.0
        elif area < MIN_AREA_SOFT:
            size = (area - MIN_AREA_HARD) / (MIN_AREA_SOFT - MIN_AREA_HARD)
        else:
            size = 1.0
        if size < 1.0:
            issues.append("face_too_small")
        score *= size

        cx, cy = frame.bbox.x + frame.bbox.w / 2, frame.bbox.y + frame.bbox.h / 2
        if not (0.05 <= cx <= 0.95 and 0.05 <= cy <= 0.95):
            issues.append("face_at_edge")
            score *= 0.7

    if not frame.blendshapes:
        issues.append("no_blendshapes")
        score *= 0.5

    # A face that flickers in and out is a weak signal.
    if presence_ratio < 0.8:
        issues.append("unstable_tracking")
    score *= 0.5 + 0.5 * max(0.0, min(1.0, presence_ratio))

    score = max(0.0, min(1.0, score))
    if math.isnan(score):
        score = 0.0
    return VisionAssessment(face_present=True, quality=round(score, 3), issues=issues)


class FaceSignalTracker:
    """Per-session rolling stats over the incoming face feature stream."""

    def __init__(self, window_s: float = 2.0) -> None:
        self.window_ms = window_s * 1000.0
        self._arrivals: deque[float] = deque()
        self._presence: deque[tuple[float, bool]] = deque()
        self.last_seq: int = -1
        self.out_of_order: int = 0
        self.frames: int = 0

    def update(self, frame: FaceFeatures, recv_ms: float) -> tuple[VisionAssessment, float] | None:
        """Record a frame. Returns ``(assessment, received_hz)``, or ``None`` for a stale frame."""
        if frame.seq <= self.last_seq:
            self.out_of_order += 1
            return None
        self.last_seq = frame.seq
        self.frames += 1

        self._arrivals.append(recv_ms)
        self._presence.append((recv_ms, frame.present))
        cutoff = recv_ms - self.window_ms
        while self._arrivals and self._arrivals[0] < cutoff:
            self._arrivals.popleft()
        while self._presence and self._presence[0][0] < cutoff:
            self._presence.popleft()

        presence_ratio = sum(p for _, p in self._presence) / len(self._presence)
        span_ms = self._arrivals[-1] - self._arrivals[0]
        received_hz = (len(self._arrivals) - 1) / (span_ms / 1000.0) if span_ms > 0 else 0.0
        return assess_quality(frame, presence_ratio), round(received_hz, 1)
