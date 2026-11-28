"use client";

import { useEffect, useState } from "react";

/**
 * Re-renders the caller at `hz` while `enabled` is true. Telemetry panels use it to read
 * high-rate refs at a steady UI rate, instead of re-rendering on every camera frame.
 */
export function useTick(hz: number, enabled = true): number {
  const [tick, setTick] = useState(0);
  useEffect(() => {
    if (!enabled) return;
    const id = setInterval(() => setTick((t) => t + 1), 1000 / hz);
    return () => clearInterval(id);
  }, [hz, enabled]);
  return tick;
}
