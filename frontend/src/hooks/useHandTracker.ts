"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import { HandTracker, type TrackedHand } from "@/lib/perception/handTracker";
import type { HandFeaturesMsg } from "@/lib/protocol";
import type { EngineSocket } from "@/lib/ws/client";

const r4 = (v: number) => Math.round(v * 1e4) / 1e4;

function toFeatures(hands: TrackedHand[], seq: number, ts: number): HandFeaturesMsg {
  return {
    type: "hand.features",
    seq,
    ts: Math.round(ts),
    hands: hands.slice(0, 2).map((h) => ({
      handedness: h.handedness.slice(0, 8),
      gesture: h.gesture.slice(0, 20),
      gesture_score: Math.round(h.score * 1000) / 1000,
      x: r4(h.x),
      y: r4(h.y),
      size: r4(h.size),
      tip_x: r4(Math.min(1.5, Math.max(-0.5, h.tipX))),
      tip_y: r4(Math.min(1.5, Math.max(-0.5, h.tipY))),
      open: h.open,
    })),
  };
}

/**
 * Runs hand and gesture tracking while `active` is true and streams compact hand
 * features (palm position, size and gesture label; no images) to the backend.
 */
export function useHandTracker(
  videoRef: RefObject<HTMLVideoElement | null>,
  socketRef: RefObject<EngineSocket | null>,
  active: boolean,
) {
  const trackerRef = useRef<HandTracker | null>(null);
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);
  const sentEmpty = useRef(false);

  if (trackerRef.current === null && typeof window !== "undefined") {
    const forceCpu = new URLSearchParams(window.location.search).get("delegate") === "cpu";
    trackerRef.current = new HandTracker({
      preferGpu: !forceCpu,
      onStatus: (s, err) => setError(s === "error" ? (err ?? "Hand tracking failed") : null),
      onResult: (hands, epoch) => {
        const socket = socketRef.current;
        if (!socket || socket.state !== "open") return;
        // Send an empty list once when the hands leave, so the backend resets its tracks.
        if (hands.length === 0) {
          if (sentEmpty.current) return;
          sentEmpty.current = true;
        } else sentEmpty.current = false;
        socket.sendLossy(toFeatures(hands, seq.current++, epoch));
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
