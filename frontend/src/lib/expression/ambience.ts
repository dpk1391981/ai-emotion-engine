/**
 * The room's sound: a quiet, warm ambience loop (composed in SoundCraft: a soft pad with room
 * reverb over a faint room tone), played gaplessly with Web Audio.
 *
 * - Starts only after the person's first click or key press (browsers require it).
 * - Very quiet, and it ducks further while the AI speaks, so words stay clear.
 * - The mic's echo cancellation removes it from what the mic hears.
 */
const SRC = ["/ambience/ambience.webm", "/ambience/ambience.m4a"];
const LEVEL = 0.22; // overall level (the file itself sits around -24 dBFS)
const DUCKED = 0.35; // share of LEVEL while the AI speaks

export class Ambience {
  private ctx: AudioContext | null = null;
  private gain: GainNode | null = null;
  private source: AudioBufferSourceNode | null = null;
  private loading = false;
  private enabled = true;
  private ducked = false;

  /** Call from a user gesture handler. */
  async start(): Promise<void> {
    if (!this.enabled || this.loading || this.source) {
      if (this.ctx?.state === "suspended") void this.ctx.resume();
      return;
    }
    this.loading = true;
    try {
      const ctx = this.ctx ?? new AudioContext({ latencyHint: "playback" });
      this.ctx = ctx;
      if (ctx.state === "suspended") void ctx.resume();
      const buffer = await this.load(ctx);
      if (!buffer || !this.enabled) return;
      const gain = ctx.createGain();
      gain.gain.value = 0;
      gain.connect(ctx.destination);
      const src = ctx.createBufferSource();
      src.buffer = buffer;
      src.loop = true;
      src.connect(gain);
      src.start();
      gain.gain.setTargetAtTime(LEVEL, ctx.currentTime, 1.5); // fade in gently
      this.gain = gain;
      this.source = src;
    } catch (err) {
      console.warn("[ambience] unavailable", err);
    } finally {
      this.loading = false;
    }
  }

  private async load(ctx: AudioContext): Promise<AudioBuffer | null> {
    for (const url of SRC) {
      try {
        const res = await fetch(url);
        if (!res.ok) continue;
        return await ctx.decodeAudioData(await res.arrayBuffer());
      } catch {
        // try the next format
      }
    }
    return null;
  }

  setEnabled(on: boolean): void {
    this.enabled = on;
    if (!on) this.stop();
  }

  /** Quieter while the AI talks. Cheap to call every frame. */
  duck(on: boolean): void {
    if (on === this.ducked || !this.gain || !this.ctx) return;
    this.ducked = on;
    this.gain.gain.setTargetAtTime(on ? LEVEL * DUCKED : LEVEL, this.ctx.currentTime, on ? 0.15 : 0.8);
  }

  stop(): void {
    if (this.gain && this.ctx) this.gain.gain.setTargetAtTime(0, this.ctx.currentTime, 0.3);
    const src = this.source;
    this.source = null;
    this.gain = null;
    if (src) setTimeout(() => { try { src.stop(); } catch { /* already stopped */ } }, 1200);
  }
}
