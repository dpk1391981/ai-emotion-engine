"use client";

import type { AvatarVoice } from "@/lib/expression/voice";
import { StageAura } from "./StageAura";

/**
 * The room behind the AI human: a softly lit, out-of-focus studio (a 12 s seamless loop made
 * in EffectCraft), plus a glow behind him in the colour of his current emotion (--emotion,
 * set by the 3D view). Purely decorative: muted, no controls, hidden from screen readers,
 * and very slow (a gentle drift), so it stays calm. StageAura adds live drifting lights
 * and a halo that swells with his voice.
 */
export function StageBackdrop({ voice }: { voice?: AvatarVoice | null }) {
  return (
    <div className="stage-backdrop" aria-hidden="true">
      <video className="stage-video" autoPlay muted loop playsInline preload="auto">
        <source src="/ambience/studio-bg.webm" type="video/webm" />
        <source src="/ambience/studio-bg.mp4" type="video/mp4" />
      </video>
      <div className="stage-glow" />
      <StageAura voice={voice ?? null} />
      <div className="stage-floor" />
    </div>
  );
}
