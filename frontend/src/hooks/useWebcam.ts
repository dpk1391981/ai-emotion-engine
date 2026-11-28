"use client";

import { useCallback, useEffect, useRef, useState } from "react";

export type WebcamStatus = "off" | "requesting" | "live" | "error";

const CONSTRAINTS: MediaStreamConstraints = {
  audio: false, // the microphone is a separate, explicit opt-in (Phase 2)
  video: {
    width: { ideal: 1280 },
    height: { ideal: 720 },
    frameRate: { ideal: 30, max: 60 },
    facingMode: "user",
  },
};

function describeError(err: unknown): string {
  const name = err instanceof DOMException ? err.name : "";
  switch (name) {
    case "NotAllowedError":
    case "SecurityError":
      return "Camera permission was denied. Allow camera access in your browser's site settings.";
    case "NotFoundError":
    case "OverconstrainedError":
      return "No compatible camera was found.";
    case "NotReadableError":
    case "AbortError":
      return "The camera is in use by another application, or the hardware failed to start.";
    default:
      return `Could not start camera: ${err instanceof Error ? err.message : String(err)}`;
  }
}

/** Camera lifecycle. The camera stays off until `start()` and is fully released by `stop()`. */
export function useWebcam() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const [status, setStatus] = useState<WebcamStatus>("off");
  const [error, setError] = useState<string | null>(null);
  const [resolution, setResolution] = useState<{ w: number; h: number } | null>(null);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop()); // turns the camera light off
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setResolution(null);
    setStatus("off");
  }, []);

  const start = useCallback(async () => {
    setError(null);
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setError("Camera access needs a secure context (http://localhost or https).");
      setStatus("error");
      return;
    }
    setStatus("requesting");
    try {
      const stream = await navigator.mediaDevices.getUserMedia(CONSTRAINTS);
      streamRef.current = stream;
      const video = videoRef.current;
      if (!video) throw new Error("video element not mounted");
      video.srcObject = stream;
      await video.play();
      setResolution({ w: video.videoWidth, h: video.videoHeight });
      // If the user revokes permission or unplugs the camera, reflect it in the UI.
      stream.getVideoTracks()[0]?.addEventListener("ended", () => {
        stop();
        setError("The camera was disconnected or access was revoked.");
        setStatus("error");
      });
      setStatus("live");
    } catch (err) {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      setError(describeError(err));
      setStatus("error");
    }
  }, [stop]);

  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), []);

  return { videoRef, status, error, resolution, start, stop };
}
