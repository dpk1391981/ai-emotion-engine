"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import { PoseTracker } from "@/lib/perception/poseTracker";
import type { EngineSocket } from "@/lib/ws/client";

const r3 = (v: number) => Math.round(v * 1000) / 1000;

/**
 * Runs whole-body pose tracking while `active` is true and streams the 33 body points
 * (numbers only, no images) to the backend, which reads the body language.
 */
export function useBodyTracker(
  videoRef: RefObject<HTMLVideoElement | null>,
  socketRef: RefObject<EngineSocket | null>,
  active: boolean,
) {
  const trackerRef = useRef<PoseTracker | null>(null);
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);
  const sentEmpty = useRef(false);

  if (trackerRef.current === null && typeof window !== "undefined") {
    const forceCpu = new URLSearchParams(window.location.search).get("delegate") === "cpu";
    trackerRef.current = new PoseTracker({
      preferGpu: !forceCpu,
      onStatus: (s, err) => setError(s === "error" ? (err ?? "Body tracking failed") : null),
      onResult: (points, epoch) => {
        const socket = socketRef.current;
        if (!socket || socket.state !== "open") return;
        if (!points) {
          if (sentEmpty.current) return; // tell the backend once that the body left
          sentEmpty.current = true;
        } else sentEmpty.current = false;
        socket.sendLossy({
          type: "body.features",
          seq: seq.current++,
          ts: Math.round(epoch),
          points: points ? Array.from(points, r3) : [],
        });
      },
    });
  }

  useEffect(() => {
    const tracker = trackerRef.current;
    const video = videoRef.current;
    if (!tracker || !active || !video) return;
    let cancelled = false;
    tracker.start(video).catch((err: unknown) => {
      if (!cancelled) setError(err instanceof Error ? err.message : String(err));
    });
    return () => {
      cancelled = true;
      tracker.stop();
    };
  }, [active, videoRef]);

  useEffect(() => () => trackerRef.current?.dispose(), []);

  return { trackerRef, error };
}
