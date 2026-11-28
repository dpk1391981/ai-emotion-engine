"use client";

import type { MicStatus, VoiceFeatureValues } from "@/lib/audio/micTracker";
import type { VoiceStatusMsg, VoiceTone } from "@/lib/protocol";
import { Meter } from "./Meter";

const TONE_LABEL: Record<VoiceTone, string> = {
  calm: "Calm",
  agitated: "Raised / tense",
  soft: "Soft / low",
  laughing: "Laughter",
};

const HEADLINE: Record<VoiceTone | "silent", string> = {
  silent: "Not speaking",
  calm: "Sounds calm",
  agitated: "Sounds raised or tense",
  soft: "Sounds soft or low",
  laughing: "Sounds like laughter",
};

const ORDER: VoiceTone[] = ["calm", "agitated", "soft", "laughing"];

interface Props {
  status: MicStatus;
  error: string | null;
  local: VoiceFeatureValues | null;
  voice: VoiceStatusMsg | null;
  onStart: () => void;
  onStop: () => void;
}

export function VoicePanel({ status, error, local, voice, onStart, onStop }: Props) {
  const live = status === "live";
  const snr = local ? Math.max(0, local.level_db - local.noise_db) : 0;
  const pill = !live ? "mic off" : local?.speaking ? "you're speaking" : "listening";

  return (
    <section className="panel">
      <header className="panel-header">
        <h2>Your voice</h2>
        <div className="panel-actions">
          <span className={`pill ${live ? (local?.speaking ? "pill-good" : "pill-muted") : "pill-muted"}`}>{pill}</span>
          {live ? (
            <button className="btn btn-danger" onClick={onStop}>Stop mic</button>
          ) : (
            <button className="btn btn-primary" onClick={onStart} disabled={status === "requesting"}>
              {status === "requesting" ? "Requesting…" : "Start mic"}
            </button>
          )}
        </div>
      </header>

      {error && <p className="error-text small" role="alert">{error}</p>}

      {!live ? (
        <p className="muted small">
          The microphone is off. When on, sound is analysed in your browser and only numbers (loudness,
          pitch, rhythm) go to the local engine. No audio is recorded or sent.
        </p>
      ) : (
        <>
          <div className="subsection">
            <Meter label="Loudness" value={snr / 40} display={`${snr.toFixed(0)} dB`} tone={local?.speaking ? "good" : "accent"} />
            <div className="voice-stats muted small">
              <span>Pitch {local?.pitch_hz ? `${Math.round(local.pitch_hz)} Hz` : "—"}</span>
              <span>Speaking {local?.speaking ? `${local.speech_s.toFixed(1)} s` : "—"}</span>
            </div>
          </div>

          <div className="subsection">
            {voice ? (
              <>
                <div className="expression-headline">
                  <span className="expression-label">{HEADLINE[voice.dominant]}</span>
                  {voice.speaking && <span className="muted small">{Math.round(voice.confidence * 100)}% confidence</span>}
                </div>
                {ORDER.map((k) => (
                  <Meter key={k} label={TONE_LABEL[k]} value={voice.scores[k] ?? 0} />
                ))}
                {voice.fused && (
                  <p className="fused">
                    Face + voice together: <strong>{voice.fused.label}</strong>
                    {voice.fused.label !== "neutral" && (
                      <span className="muted"> · {Math.round(voice.fused.confidence * 100)}%, from {voice.fused.source}</span>
                    )}
                  </p>
                )}
              </>
            ) : (
              <p className="muted small">Say something. It learns your normal voice in the first few seconds.</p>
            )}
            <p className="disclaimer">Estimates of how your voice sounds, not of how you feel.</p>
          </div>
        </>
      )}
    </section>
  );
}
