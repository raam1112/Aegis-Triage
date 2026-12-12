/**
 * Deterministic PRNG utilities (Mulberry32 + Box-Muller Gaussian)
 * Ensures exact bit-reproducible runs with seed = 42 across every browser and test run.
 */

export class SeededRNG {
  private state: number;
  private spareNormal: number | null = null;

  constructor(seed: number = 42) {
    this.state = seed >>> 0;
  }

  /** Uniform float in [0, 1) */
  next(): number {
    this.state = (this.state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(this.state ^ (this.state >>> 15), 1 | this.state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Standard normal N(mean, sd^2) via Box-Muller transform */
  normal(mean: number = 0, sd: number = 1): number {
    if (this.spareNormal !== null) {
      const z = this.spareNormal;
      this.spareNormal = null;
      return mean + sd * z;
    }
    let u1 = this.next();
    let u2 = this.next();
    while (u1 <= 1e-12) u1 = this.next();
    const mag = Math.sqrt(-2.0 * Math.log(u1));
    const z0 = mag * Math.cos(2.0 * Math.PI * u2);
    const z1 = mag * Math.sin(2.0 * Math.PI * u2);
    this.spareNormal = z1;
    return mean + sd * z0;
  }

  /** Sample index from discrete probability vector */
  choice(probs: readonly number[]): number {
    const u = this.next();
    let acc = 0;
    for (let i = 0; i < probs.length; i++) {
      acc += probs[i];
      if (u <= acc) return i;
    }
    return probs.length - 1;
  }

  /** In-place Fisher-Yates deterministic shuffle */
  shuffle<T>(arr: T[]): T[] {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(this.next() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }
}
