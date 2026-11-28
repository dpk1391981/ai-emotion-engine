"use client";

import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { MicTracker, type MicStatus } from "@/lib/audio/micTracker";
import type { EngineSocket } from "@/lib/ws/client";

/**
 * The microphone: off until start(). Streams voice features (no audio) to the engine.
 * While the avatar is speaking, packets are flagged so the engine ignores its own voice.
 */
export function useMic(
  socketRef: RefObject<EngineSocket | null>,
  isAiSpeaking: () => boolean,
  listen: boolean,
) {
  const trackerRef = useRef<MicTracker | null>(null);
  const aiSpeaking = useRef(isAiSpeaking);
  aiSpeaking.current = isAiSpeaking;
  const [status, setStatus] = useState<MicStatus>("off");
  const [error, setError] = useState<string | null>(null);
  const seq = useRef(0);

  if (trackerRef.current === null && typeof window !== "undefined") {
    trackerRef.current = new MicTracker({
      onStatus: (s, err) => {
        setStatus(s);
        setError(err ?? null);
      },
      onUtterance: (pcm, sampleRate) => {
        // "AEEA" + uint32 sample rate + PCM: one finished utterance for speech-to-text.
        const frame = new Uint8Array(8 + pcm.byteLength);
        frame.set([0x41, 0x45, 0x45, 0x41]);
        new DataView(frame.buffer).setUint32(4, sampleRate, true);
        frame.set(new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength), 8);
        socketRef.current?.sendBinary(frame.buffer);
      },
      onFeatures: (f) => {
        trackerRef.current?.setSuppressed(aiSpeaking.current());
        const socket = socketRef.current;
        if (!socket || socket.state !== "open") return;
        socket.sendLossy({
          type: "voice.features",
          seq: seq.current++,
          ts: Date.now(),
          ai_speaking: aiSpeaking.current(),
          ...f,
        });
      },
    });
  }

  useEffect(() => trackerRef.current?.setCapture(listen), [listen]);

  const start = useCallback(() => void trackerRef.current?.start(), []);
  const stop = useCallback(() => trackerRef.current?.stop(), []);
  useEffect(() => () => trackerRef.current?.stop(false), []);

  return { trackerRef, status, error, start, stop };
}
