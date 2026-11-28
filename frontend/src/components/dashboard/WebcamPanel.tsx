"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import { drawFaceOverlay, drawHands, loadMeshConnections, type MeshConnections } from "@/lib/perception/drawing";
import type { FaceTracker } from "@/lib/perception/faceTracker";
import type { HandTracker } from "@/lib/perception/handTracker";
import type { WebcamStatus } from "@/hooks/useWebcam";

interface Props {
  videoRef: RefObject<HTMLVideoElement | null>;
  trackerRef: RefObject<FaceTracker | null>;
  handTrackerRef: RefObject<HandTracker | null>;
  status: WebcamStatus;
  trackerLoading: boolean;
  error: string | null;
  resolution: { w: number; h: number } | null;
  onStart: () => void;
  onStop: () => void;
  /** In the call view, a tap on the camera tile shows or hides "What Arjun notices". */
  onStageClick?: () => void;
}

export function WebcamPanel({
  videoRef,
  trackerRef,
  handTrackerRef,
  status,
  trackerLoading,
  error,
  resolution,
  onStart,
  onStop,
  onStageClick,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [mesh, setMesh] = useState(true);
  const [contours, setContours] = useState(true);
  const [conns, setConns] = useState<MeshConnections | null>(null);
  const live = status === "live";

  useEffect(() => {
    if (live && !conns) void loadMeshConnections().then(setConns);
  }, [live, conns]);

  // Overlay render loop. It reads the tracker's latest result directly, bypassing React.
  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    if (!live) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    let raf = 0;
    let lastLandmarks: Float32Array | null = null;
    let lastHands: unknown = null;
    const draw = () => {
      const video = videoRef.current;
      if (video && (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight)) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        lastLandmarks = null;
      }
      const lm = trackerRef.current?.latest.landmarks ?? null;
      const hands = handTrackerRef.current?.latest ?? [];
      if (lm !== lastLandmarks || hands !== lastHands) {
        // Redraw only when a new result has arrived.
        drawFaceOverlay(ctx, lm, conns, { mesh, contours });
        drawHands(ctx, hands, conns);
        lastLandmarks = lm;
        lastHands = hands;
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [live, conns, mesh, contours, videoRef, trackerRef, handTrackerRef]);

  const aspect = resolution ? `${resolution.w} / ${resolution.h}` : "16 / 9";

  return (
    <section className="panel webcam-panel">
      <header className="panel-header">
        <h2>Live camera</h2>
        <div className="panel-actions">
          {live && (
            <>
              <label className="toggle">
                <input type="checkbox" checked={mesh} onChange={(e) => setMesh(e.target.checked)} /> Mesh
              </label>
              <label className="toggle">
                <input type="checkbox" checked={contours} onChange={(e) => setContours(e.target.checked)} /> Contours
              </label>
            </>
          )}
          {live ? (
            <button className="btn btn-danger" onClick={onStop}>Stop camera</button>
          ) : (
            <button className="btn btn-primary" onClick={onStart} disabled={status === "requesting"}>
              {status === "requesting" ? "Requesting…" : "Start camera"}
            </button>
          )}
        </div>
      </header>

      <div
        className="video-stage"
        style={{ aspectRatio: aspect }}
        onClick={onStageClick}
        role={onStageClick ? "button" : undefined}
        aria-label={onStageClick ? "Show or hide what Arjun notices" : undefined}
      >
        <video ref={videoRef} className="mirror" playsInline muted aria-label="Your camera feed" />
        <canvas ref={canvasRef} className="mirror overlay" aria-hidden />

        {live && (
          <div className="privacy-badge" title="Video is processed on this device. Only numeric features are sent to the local engine.">
            <span className="rec-dot" /> Camera on · processed on this device
          </div>
        )}
        {live && trackerLoading && <div className="stage-note">Loading face model…</div>}
        {!live && (
          <div className="stage-placeholder">
            {error ? (
              <p className="error-text" role="alert">{error}</p>
            ) : (
              <>
                <p>The camera is off.</p>
                <p className="muted small">
                  Video stays on this computer: your browser and the local engine analyse it in memory.
                  Nothing is recorded or sent anywhere else.
                </p>
              </>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
