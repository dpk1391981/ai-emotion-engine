"use client";

import { useEffect, useRef, useState } from "react";

/**
 * True once the app on the server is a newer build than this page (checked every 20 s).
 * With nothing live (`busy` false: no camera, mic or call), the page simply reloads itself;
 * otherwise the caller shows a "reload" button, so a test or a call is never cut off.
 */
export function useNewVersion(busy: boolean): boolean {
  const [ready, setReady] = useState(false);
  const busyRef = useRef(busy);
  busyRef.current = busy;
  useEffect(() => {
    const mine = process.env.AEE_BUILD;
    if (!mine) return;
    let stop = false;
    const check = async () => {
      try {
        const r = await fetch("/version", { cache: "no-store" });
        const { build } = (await r.json()) as { build?: string };
        if (stop || !build || build === mine) return;
        if (!busyRef.current) location.reload();
        else setReady(true);
      } catch { /* server restarting: try again later */ }
    };
    const id = setInterval(check, 20000);
    return () => { stop = true; clearInterval(id); };
  }, []);
  useEffect(() => {
    if (ready && !busy) location.reload(); // the call or camera has ended: take the new version now
  }, [ready, busy]);
  return ready;
}
