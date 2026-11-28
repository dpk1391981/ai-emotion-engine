"use client";

import { useEffect, useRef } from "react";
import type { AvatarVoice } from "@/lib/expression/voice";

/**
 * A live layer over the studio loop: soft out-of-focus lights drifting slowly through the room,
 * and a halo behind his head that takes the colour of his current emotion (--emotion) and
 * swells gently with his voice while he talks. It makes the room feel alive and shows, at a
 * glance, that he is "on". Calm by design: slow, low contrast, capped at 30 fps, paused when
 * the tab is hidden, and a single still frame for people who prefer reduced motion.
 */
interface Props {
  voice: AvatarVoice | null;
}

interface Mote { x: number; y: number; r: number; vx: number; vy: number; a: number; phase: number; warm: boolean }

const MOTES = 26;

function parseColor(css: string): [number, number, number] {
  const m = css.trim().match(/^#([0-9a-f]{6})$/i);
  if (m) {
    const n = parseInt(m[1]!, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  const r = css.match(/(\d+)[,\s]+(\d+)[,\s]+(\d+)/);
  return r ? [Number(r[1]), Number(r[2]), Number(r[3])] : [100, 116, 139];
}

export function StageAura({ voice }: Props) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const voiceRef = useRef(voice);
  voiceRef.current = voice;

  useEffect(() => {
    const canvas = ref.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let w = 0, h = 0, dpr = 1;
    const resize = () => {
      dpr = 0.5; // soft, blurry light: half resolution looks the same and costs a quarter
      w = canvas.clientWidth;
      h = canvas.clientHeight;
      canvas.width = Math.max(1, Math.round(w * dpr));
      canvas.height = Math.max(1, Math.round(h * dpr));
    };
    const ro = new ResizeObserver(resize);
    ro.observe(canvas);
    resize();

    const rnd = (a: number, b: number) => a + Math.random() * (b - a);
    const motes: Mote[] = Array.from({ length: MOTES }, () => ({
      x: Math.random(), y: Math.random(), r: rnd(0.012, 0.05), vx: rnd(-0.004, 0.004), vy: rnd(-0.012, -0.003),
      a: rnd(0.05, 0.16), phase: rnd(0, Math.PI * 2), warm: Math.random() < 0.6,
    }));

    let color: [number, number, number] = [100, 116, 139];
    let colorAt = -1e9;
    let speak = 0; // smoothed voice level
    let last = performance.now();
    let raf = 0;

    const frame = (now: number) => {
      raf = requestAnimationFrame(frame);
      if (now - last < 33 && !reduced) return; // ~30 fps is plenty for slow light
      const dt = Math.min(0.1, (now - last) / 1000);
      last = now;
      if (now - colorAt > 400) {
        const host = canvas.closest(".avatar-stage") as HTMLElement | null;
        if (host) color = parseColor(getComputedStyle(host).getPropertyValue("--emotion") || "#64748b");
        colorAt = now;
      }
      const v = voiceRef.current;
      const target = v && v.isSpeaking(now) ? v.lastLevel : 0;
      speak += (target - speak) * Math.min(1, dt * (target > speak ? 10 : 3));

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const [cr, cg, cb] = color;
      const s = Math.min(w, h);

      // the halo behind his head: emotion colour, breathing slowly, swelling with his voice
      const breathe = reduced ? 0.5 : 0.5 + 0.5 * Math.sin(now / 1000 * 2 * Math.PI / 6);
      const hx = w / 2, hy = h * 0.36;
      const hr = s * (0.42 + 0.05 * breathe + 0.1 * speak);
      const halo = ctx.createRadialGradient(hx, hy, 0, hx, hy, hr);
      const ha = 0.16 + 0.06 * breathe + 0.22 * speak;
      halo.addColorStop(0, `rgba(${cr},${cg},${cb},${ha})`);
      halo.addColorStop(0.55, `rgba(${cr},${cg},${cb},${ha * 0.35})`);
      halo.addColorStop(1, `rgba(${cr},${cg},${cb},0)`);
      ctx.globalCompositeOperation = "lighter";
      ctx.fillStyle = halo;
      ctx.fillRect(0, 0, w, h);

      // a slow light sweep across the back wall, like sun moving through a window
      if (!reduced) {
        const sx = ((now / 1000) / 24 % 1) * (w * 1.6) - w * 0.3;
        const sweep = ctx.createLinearGradient(sx - w * 0.25, 0, sx + w * 0.25, h);
        sweep.addColorStop(0, "rgba(255,240,220,0)");
        sweep.addColorStop(0.5, "rgba(255,240,220,0.035)");
        sweep.addColorStop(1, "rgba(255,240,220,0)");
        ctx.fillStyle = sweep;
        ctx.fillRect(0, 0, w, h);
      }

      // drifting bokeh: warm room lights and a few in his colour
      for (const m of motes) {
        if (!reduced) {
          m.x += m.vx * dt;
          m.y += m.vy * dt;
          if (m.y < -0.08) { m.y = 1.08; m.x = Math.random(); }
          if (m.x < -0.08) m.x = 1.08;
          if (m.x > 1.08) m.x = -0.08;
        }
        const tw = 0.7 + 0.3 * Math.sin(now / 1000 * 0.7 + m.phase);
        const x = m.x * w, y = m.y * h, r = m.r * s * (1 + 0.25 * speak);
        const a = m.a * tw * (1 + 0.6 * speak);
        const [r0, g0, b0] = m.warm ? [255, 226, 186] : [cr, cg, cb];
        const g = ctx.createRadialGradient(x, y, 0, x, y, r);
        g.addColorStop(0, `rgba(${r0},${g0},${b0},${a})`);
        g.addColorStop(0.6, `rgba(${r0},${g0},${b0},${a * 0.45})`);
        g.addColorStop(1, `rgba(${r0},${g0},${b0},0)`);
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalCompositeOperation = "source-over";
      if (reduced) cancelAnimationFrame(raf);
    };
    raf = requestAnimationFrame(frame);
    const vis = () => {
      cancelAnimationFrame(raf);
      if (!document.hidden) { last = performance.now(); raf = requestAnimationFrame(frame); }
    };
    document.addEventListener("visibilitychange", vis);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      document.removeEventListener("visibilitychange", vis);
    };
  }, []);

  return <canvas ref={ref} className="stage-aura" aria-hidden="true" />;
}
