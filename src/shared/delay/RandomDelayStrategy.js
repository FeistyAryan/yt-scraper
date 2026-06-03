/**
 * Randomized delay to mimic human pacing and reduce bot-pattern detection.
 */
export class RandomDelayStrategy {
  /** @param {{ enabled?: boolean, minMs?: number, maxMs?: number }} options */
  constructor(options = {}) {
    this.enabled = options.enabled ?? true;
    this.minMs = options.minMs ?? 2_000;
    this.maxMs = options.maxMs ?? 10_000;
  }

  /** @returns {number} */
  nextDelayMs() {
    if (!this.enabled) return 0;
    const span = Math.max(0, this.maxMs - this.minMs);
    return this.minMs + Math.floor(Math.random() * (span + 1));
  }

  /** @param {number} ms */
  async sleep(ms) {
    if (ms <= 0) return;
    await new Promise((resolve) => setTimeout(resolve, ms));
  }
}
