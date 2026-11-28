"use client";

import { useEffect, useRef, useState, type RefObject } from "react";
import { FaceSignals } from "@/lib/perception/faceSignals";
import { FaceTracker, type TrackedFace, type TrackerStatus } from "@/lib/perception/faceTracker";
import type { FaceFeaturesMsg } from "@/lib/protocol";
import type { EngineSocket } from "@/lib/ws/client";

const round = (v: number, digits: number) => {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
};

/** Converts a tracked face into a compact wire packet (rounded, about 1.5 KB of JSON). */
function toFeatures(face: TrackedFace, seq: number, fps: number): FaceFeaturesMsg {
  const msg: FaceFeaturesMsg = {
    type: "face.features",
    seq,
    ts: Math.round(face.captureEpochMs),
    present: face.present,
    blendshapes: {},
    inference_ms: round(face.inferenceMs, 1),
    fps: round(fps, 1),
  };
  if (face.present) {
    for (const [k, v] of Object.entries(face.blendshapes)) msg.blendshapes[k] = round(v, 3);
    if (face.headPose) {
      msg.head_pose = {
        yaw: round(face.headPose.yaw, 1),
        pitch: round(face.headPose.pitch, 1),
        roll: round(face.headPose.roll, 1),
      };
    }
    if (face.bbox) {
      const b = face.bbox;
      msg.bbox = { x: round(b.x, 4), y: round(b.y, 4), w: round(b.w, 4), h: round(b.h, 4) };
    }
  }
  return msg;
}

/**
 * Runs the face tracker while `active` is true, and streams features to the backend at
 * the rate the server asked for in its welcome message.
 */
export function useFaceTracker(
  videoRef: RefObject<HTMLVideoElement | null>,
  socketRef: RefObject<EngineSocket | null>,
  active: boolean,
) {
  const trackerRef = useRef<FaceTracker | null>(null);
  const [status, setStatus] = useState<TrackerStatus>("idle");
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);
  const lastSent = useRef(0);
  const lastPresent = useRef(false);
  const cropSeq = useRef(0);
  // Blinks, eyebrow raises and eye direction, shown on screen the moment they happen.
  const signalsRef = useRef<FaceSignals>(null as unknown as FaceSignals);
  signalsRef.current ??= new FaceSignals();

  if (trackerRef.current === null && typeof window !== "undefined") {
    // `?delegate=cpu` forces CPU inference, for machines with broken or blocklisted GPU drivers.
    const forceCpu = new URLSearchParams(window.location.search).get("delegate") === "cpu";
    trackerRef.current = new FaceTracker({
      preferGpu: !forceCpu,
      onStatus: (s, err) => {
        setStatus(s);
        setError(err ?? null);
      },
      onCrop: (jpeg, epoch) => {
        // "AEEF" + uint32 seq + float64 capture time + JPEG: one face snapshot for the CNN.
        const socket = socketRef.current;
        if (!socket || socket.state !== "open") return;
        const frame = new Uint8Array(16 + jpeg.byteLength);
        frame.set([0x41, 0x45, 0x45, 0x46]);
        const view = new DataView(frame.buffer);
        view.setUint32(4, cropSeq.current++, true);
        view.setFloat64(8, epoch, true);
        frame.set(new Uint8Array(jpeg), 16);
        socket.sendBinary(frame.buffer);
      },
      onResult: (face) => {
        signalsRef.current.update(face, performance.now());
        const socket = socketRef.current;
        if (!socket || socket.state !== "open") return;
        // The engine says how often it wants face snapshots (0 when it has no CNN).
        trackerRef.current?.setCropRate(socket.welcome?.face_crop_hz ?? 0);
        const hz = socket.welcome?.face_feature_max_hz ?? 15;
        const now = performance.now();
        // Send at most `hz` packets per second, but always send presence changes right away.
        const presenceChanged = face.present !== lastPresent.current;
        if (!presenceChanged && now - lastSent.current < 1000 / hz) return;
        lastSent.current = now;
        lastPresent.current = face.present;
        const fps = trackerRef.current?.stats.processedFps ?? 0;
        socket.sendLossy(toFeatures(face, seq.current++, fps));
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
      signalsRef.current.reset();
    };
  }, [active, videoRef]);

  useEffect(() => () => trackerRef.current?.dispose(), []);

  return { trackerRef, signalsRef, status, error };
}
