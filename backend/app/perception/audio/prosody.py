"""Tone of voice from prosody: *how* something is said, not *what* is said.

The browser sends compact features about 10 times a second (never audio): loudness,
pitch, pitch variability, voicing, spectral brightness and loudness rhythm. This module
compares them with the speaker's own baseline and estimates tone:

    agitated  raised, tense voice: louder, higher, brighter (anger, shouting, excitement)
    soft      quiet, low, flat, dark voice (sadness, tiredness)
    laughing  rhythmic loudness bursts at 3-8 Hz with a deep swing ("ha-ha-ha")
    calm      none of the above

Tone alone is ambiguous: anger and excitement both sound raised. fusion.py combines it
with the face to tell them apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from app.core.protocol import VoiceFeatures

TONES: tuple[str, ...] = ("calm", "agitated", "soft", "laughing")
SILENT = "silent"


def _sat(v: float) -> float:
    return 0.0 if v <= 0 else 1.0 if v >= 1 else v


def semitones(hz: float) -> float:
    return 12 * math.log2(hz / 100.0)


@dataclass
class VoiceEstimate:
    speaking: bool
    scores: dict[str, float]
    dominant: str  # one of TONES, or "silent"
    confidence: float
    level_rel_db: float  # loudness relative to the speaker's normal voice
    pitch_rel_st: float | None  # pitch relative to normal, in semitones
    speech_s: float
    held_ms: float = 0.0
    changed: bool = False

    def as_dict(self) -> dict[str, object]:
        return {
            "speaking": self.speaking,
            "scores": {k: round(v, 3) for k, v in self.scores.items()},
            "dominant": self.dominant,
            "confidence": round(self.confidence, 3),
        }


SILENCE = VoiceEstimate(False, dict.fromkeys(TONES, 0.0), SILENT, 0.0, 0.0, None, 0.0)


@dataclass
class SpeakerBaseline:
    """The speaker's normal loudness, pitch and brightness, learned while they talk.

    It adapts quickly during the first seconds of speech, then slowly (tau 45 s), and
    after warm-up each update is clipped, so a burst of shouting barely moves it.
    """

    warmup_s: float = 3.0
    slow_tau_s: float = 45.0
    level: float | None = None
    pitch_st: float | None = None
    hf_log: float | None = None
    seen_s: float = 0.0

    @property
    def warm(self) -> float:
        return _sat(self.seen_s / self.warmup_s)

    def update(self, level: float, pitch_st: float | None, hf_log: float, dt: float) -> None:
        warming = self.seen_s < self.warmup_s
        self.seen_s += dt
        a = 1 - math.exp(-dt / (0.8 if warming else self.slow_tau_s))

        def step(cur: float | None, v: float | None, clip: float) -> float | None:
            if v is None:
                return cur
            if cur is None:
                return v
            delta = v - cur if warming else max(-clip, min(clip, v - cur))
            return cur + delta * a

        self.level = step(self.level, level, 6.0)
        # Keep the pitch baseline within normal adult speaking range (about 95-280 Hz).
        p = step(self.pitch_st, pitch_st, 3.0)
        self.pitch_st = None if p is None else max(semitones(95), min(semitones(280), p))
        self.hf_log = step(self.hf_log, hf_log, 0.5)


@dataclass
class VoiceToneEstimator:
    """Per-session: baseline, smoothing and hysteresis over the voice feature stream."""

    smoothing_tau_s: float = 0.25
    activation_threshold: float = 0.4
    switch_margin: float = 0.08
    switch_hold_ms: float = 300.0
    stable_after_ms: float = 600.0
    min_snr_db: float = 6.0

    baseline: SpeakerBaseline = field(default_factory=SpeakerBaseline)
    _scores: dict[str, float] = field(default_factory=lambda: dict.fromkeys(TONES, 0.0))
    _last_t: float | None = None
    _dominant: str = SILENT
    _dominant_since: float = 0.0
    _challenger: str | None = None
    _challenger_since: float = 0.0

    def reset_baseline(self) -> None:
        self.baseline = SpeakerBaseline()

    def update(self, f: VoiceFeatures, t_ms: float) -> VoiceEstimate:
        dt = 0.1 if self._last_t is None else max(0.01, min(0.5, (t_ms - self._last_t) / 1000))
        self._last_t = t_ms
        snr = f.level_db - f.noise_db
        speaking = f.speaking and not f.ai_speaking and snr >= self.min_snr_db

        raw = dict.fromkeys(TONES, 0.0)
        level_rel = 0.0
        pitch_rel: float | None = None
        if speaking:
            pitch_st = semitones(f.pitch_hz) if f.pitch_hz else None
            hf_log = math.log(max(f.hf_ratio, 1e-3))
            if f.voiced_ratio >= 0.2:
                self.baseline.update(f.level_db, pitch_st, hf_log, dt)
            b = self.baseline
            level_rel = f.level_db - (b.level if b.level is not None else f.level_db)
            if pitch_st is not None and b.pitch_st is not None:
                pitch_rel = pitch_st - b.pitch_st
            d_pitch = pitch_rel or 0.0
            d_hf = hf_log - (b.hf_log if b.hf_log is not None else hf_log)
            var = f.pitch_semitone_std

            raw["agitated"] = _sat(
                0.45 * _sat((level_rel - 3) / 9)
                + 0.30 * _sat((d_pitch - 1.0) / 5)
                + 0.25 * _sat(d_hf / 0.8)
                + 0.15 * _sat((var - 3) / 4)
            )
            raw["soft"] = _sat(
                0.40 * _sat((-level_rel - 2) / 8)
                + 0.30 * _sat((-d_pitch - 0.5) / 3)
                + 0.15 * _sat((2.0 - var) / 2)
                + 0.15 * _sat(-d_hf / 0.8)
            )
            rhythmic = f.rhythm_hz is not None and 3.0 <= f.rhythm_hz <= 8.0
            raw["laughing"] = (
                _sat((f.rhythm_strength - 0.25) / 0.4)
                * _sat((f.mod_depth_db - 8) / 10)
                * (1.0 if rhythmic else 0.0)
                * (0.6 + 0.4 * _sat((d_pitch + 1) / 4))
            )
            raw["calm"] = _sat(1 - max(raw["agitated"], raw["soft"], raw["laughing"]))

        a = 1 - math.exp(-dt / self.smoothing_tau_s)
        for k in TONES:
            self._scores[k] += (raw[k] - self._scores[k]) * a

        changed = self._update_dominant(speaking, t_ms)
        held = t_ms - self._dominant_since
        if not speaking:
            confidence = 0.0
        else:
            stability = _sat(held / self.stable_after_ms)
            confidence = (
                _sat((snr - self.min_snr_db) / 15)
                * (0.4 + 0.6 * self.baseline.warm)
                * (0.5 + 0.5 * stability)
            )
        return VoiceEstimate(
            speaking=speaking,
            scores=dict(self._scores),
            dominant=self._dominant,
            confidence=confidence,
            level_rel_db=level_rel,
            pitch_rel_st=pitch_rel,
            speech_s=f.speech_s if speaking else 0.0,
            held_ms=held,
            changed=changed,
        )

    def _update_dominant(self, speaking: bool, t_ms: float) -> bool:
        if not speaking:
            candidate = SILENT
        else:
            top = max(("agitated", "soft", "laughing"), key=lambda k: self._scores[k])
            candidate = top if self._scores[top] >= self.activation_threshold else "calm"
        if candidate == self._dominant:
            self._challenger = None
            return False
        if candidate in ("calm", SILENT) or self._dominant in ("calm", SILENT):
            beats = True  # entering or leaving an active tone only needs the hold time
        else:
            beats = self._scores[candidate] > self._scores[self._dominant] + self.switch_margin
        if not beats:
            self._challenger = None
            return False
        if self._challenger != candidate:
            self._challenger, self._challenger_since = candidate, t_ms
            return False
        hold = 0.0 if candidate == SILENT else self.switch_hold_ms
        if t_ms - self._challenger_since >= hold:
            self._dominant, self._dominant_since, self._challenger = candidate, t_ms, None
            return True
        return False
