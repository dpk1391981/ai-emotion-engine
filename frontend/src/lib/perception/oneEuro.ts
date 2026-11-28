/**
 * One Euro filter (Casiez, Roussel & Vogel, CHI 2012).
 *
 * An adaptive low-pass filter. When a signal moves slowly the cutoff drops, which removes
 * jitter. When it moves fast the cutoff rises, so there is almost no lag. It suits face
 * signals well: a resting face stays still, and a sudden smile still registers at once.
 *
 *   minCutoff  Hz. Lower = smoother at rest (more lag on slow motion).
 *   beta       How much speed raises the cutoff. Higher = less lag on fast motion.
 *   dCutoff    Hz. Cutoff for the derivative estimate.
 */

export interface OneEuroParams {
  minCutoff: number;
  beta: number;
  dCutoff: number;
}

const alpha = (cutoff: number, dt: number) => {
  const tau = 1 / (2 * Math.PI * cutoff);
  return 1 / (1 + tau / dt);
};

/** Filters N parallel channels in one call. Allocation-free after construction. */
export class OneEuroVector {
  private x: Float32Array;
  private dx: Float32Array;
  private lastT = -1;

  constructor(
    readonly size: number,
    private params: OneEuroParams,
  ) {
    this.x = new Float32Array(size);
    this.dx = new Float32Array(size);
  }

  reset(): void {
    this.lastT = -1;
  }

  /**
   * Filters `input` in place and returns it.
   * @param tMs a monotonic timestamp in milliseconds.
   */
  filter(input: Float32Array | number[], tMs: number): Float32Array | number[] {
    const n = Math.min(this.size, input.length);
    if (this.lastT < 0 || tMs <= this.lastT || tMs - this.lastT > 1000) {
      // First sample, a clock glitch, or a long gap (face lost): restart from the raw value.
      for (let i = 0; i < n; i++) {
        this.x[i] = input[i]!;
        this.dx[i] = 0;
      }
      this.lastT = tMs;
      return input;
    }
    const dt = (tMs - this.lastT) / 1000;
    this.lastT = tMs;
    const { minCutoff, beta, dCutoff } = this.params;
    const aD = alpha(dCutoff, dt);
    for (let i = 0; i < n; i++) {
      const prev = this.x[i]!;
      const raw = input[i]!;
      const d = aD * ((raw - prev) / dt) + (1 - aD) * this.dx[i]!;
      this.dx[i] = d;
      const a = alpha(minCutoff + beta * Math.abs(d), dt);
      const v = a * raw + (1 - a) * prev;
      this.x[i] = v;
      input[i] = v;
    }
    return input;
  }
}

/**
 * Tuning for each signal family. Units differ, so `beta` differs:
 *   landmarks: normalised image coordinates (motion ≈ 0.1–2 units/s)
 *   blendshapes: activations 0..1 (an expression onset ≈ 2–8 units/s)
 *   head pose: degrees (turning ≈ 30–200 deg/s)
 */
export const FILTER_TUNING = {
  landmarks: { minCutoff: 1.2, beta: 15, dCutoff: 1 },
  blendshapes: { minCutoff: 2.0, beta: 0.6, dCutoff: 1 },
  headPose: { minCutoff: 1.0, beta: 0.04, dCutoff: 1 },
} satisfies Record<string, OneEuroParams>;
