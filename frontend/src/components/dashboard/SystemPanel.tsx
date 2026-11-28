"use client";

import type { TrackerStats } from "@/lib/perception/faceTracker";
import type { VisionStatusMsg } from "@/lib/protocol";
import type { SocketState } from "@/lib/ws/client";

interface Props {
  stats: TrackerStats | null;
  handStats: TrackerStats | null;
  socketState: SocketState;
  rttMs: number | null;
  sessionId: string | null;
  vision: VisionStatusMsg | null;
}

const fmt = (v: number | null | undefined, digits = 0, unit = "") =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : `${v.toFixed(digits)}${unit}`;

function Stat({ label, value, warn }: { label: string; value: string; warn?: boolean }) {
  return (
    <div className={`stat ${warn ? "stat-warn" : ""}`}>
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
    </div>
  );
}

export function SystemPanel({ stats, handStats, socketState, rttMs, sessionId, vision }: Props) {
  const running = !!stats && stats.processedFps > 0;
  return (
    <section className="panel">
      <header className="panel-header">
        <h2>Pipeline</h2>
        <span className={`pill ${socketState === "open" ? "pill-good" : socketState === "connecting" ? "pill-warn" : "pill-bad"}`}>
          engine {socketState === "open" ? "connected" : socketState}
        </span>
      </header>
      <div className="stat-grid">
        <Stat label="Inference backend" value={stats?.delegate ?? "—"} warn={stats?.delegate === "CPU"} />
        <Stat label="Model load" value={fmt(stats?.modelLoadMs, 0, " ms")} />
        <Stat label="Camera" value={running ? fmt(stats?.cameraFps, 0, " fps") : "—"} />
        <Stat label="Tracking" value={running ? fmt(stats?.processedFps, 0, " fps") : "—"} />
        <Stat label="Inference" value={running ? fmt(stats?.inferenceMs, 1, " ms") : "—"} warn={(stats?.inferenceMs ?? 0) > 33} />
        <Stat label="Frame → result" value={running ? fmt(stats?.pipelineMs, 1, " ms") : "—"} warn={(stats?.pipelineMs ?? 0) > 50} />
        <Stat label="Frames dropped" value={stats ? String(stats.droppedFrames) : "—"} />
        <Stat
          label="Hand tracking"
          value={handStats && handStats.processedFps > 0 ? `${handStats.processedFps.toFixed(0)} fps · ${handStats.inferenceMs.toFixed(0)} ms` : "—"}
        />
        <Stat label="Engine RTT" value={fmt(rttMs, 1, " ms")} />
        <Stat label="Engine receive rate" value={vision ? fmt(vision.received_hz, 1, " Hz") : "—"} />
        <Stat label="Capture → engine" value={fmt(vision?.transit_ms, 1, " ms")} />
      </div>
      <p className="muted small mono">session {sessionId ?? "—"}</p>
    </section>
  );
}
