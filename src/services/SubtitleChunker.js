/**
 * Groups subtitle cues into training segments between min/max duration bounds.
 */
export class SubtitleChunker {
  /**
   * @param {{ minDurationSec: number, maxDurationSec: number }} bounds
   */
  constructor(bounds) {
    this.minDurationSec = bounds.minDurationSec;
    this.maxDurationSec = bounds.maxDurationSec;
  }

  /**
   * @param {import('../models/models.js').SubtitleCue[]} cues
   * @returns {import('../models/models.js').SubtitleCue[]}
   */
  chunk(cues) {
    const normalized = cues
      .map((cue) => ({
        ...cue,
        text: cue.text.trim(),
      }))
      .filter((cue) => cue.text.length > 0 && cue.endSec > cue.startSec);

    /** @type {import('../models/models.js').SubtitleCue[]} */
    const expanded = [];
    for (const cue of normalized) {
      expanded.push(...this.splitLongCue(cue));
    }

    /** @type {import('../models/models.js').SubtitleCue[]} */
    const merged = [];
    /** @type {import('../models/models.js').SubtitleCue | null} */
    let buffer = null;

    for (const cue of expanded) {
      if (!buffer) {
        buffer = { ...cue };
        continue;
      }

      const candidate = {
        startSec: buffer.startSec,
        endSec: cue.endSec,
        text: `${buffer.text} ${cue.text}`.trim(),
      };
      const candidateDuration = candidate.endSec - candidate.startSec;

      if (candidateDuration <= this.maxDurationSec) {
        buffer = candidate;
        continue;
      }

      merged.push(...this.finalizeBuffer(buffer));
      buffer = { ...cue };
    }

    if (buffer) {
      merged.push(...this.finalizeBuffer(buffer));
    }

    return merged.filter(
      (segment) => segment.endSec - segment.startSec >= this.minDurationSec,
    );
  }

  /**
   * @param {import('../models/models.js').SubtitleCue} cue
   * @returns {import('../models/models.js').SubtitleCue[]}
   */
  splitLongCue(cue) {
    const duration = cue.endSec - cue.startSec;
    if (duration <= this.maxDurationSec) return [cue];

    const parts = this.splitText(cue.text);
    if (parts.length <= 1) {
      return this.splitByTime(cue);
    }

    const totalChars = parts.reduce((sum, part) => sum + part.length, 0);
    /** @type {import('../models/models.js').SubtitleCue[]} */
    const chunks = [];
    let cursor = cue.startSec;

    for (let i = 0; i < parts.length; i += 1) {
      const ratio = parts[i].length / totalChars;
      const remaining = cue.endSec - cursor;
      const isLast = i === parts.length - 1;
      const sliceDuration = isLast ? remaining : Math.min(this.maxDurationSec, remaining * ratio);

      chunks.push({
        startSec: cursor,
        endSec: cursor + sliceDuration,
        text: parts[i],
      });
      cursor += sliceDuration;
    }

    return chunks.flatMap((part) =>
      part.endSec - part.startSec > this.maxDurationSec ? this.splitByTime(part) : [part],
    );
  }

  /**
   * @param {import('../models/models.js').SubtitleCue} cue
   * @returns {import('../models/models.js').SubtitleCue[]}
   */
  splitByTime(cue) {
    /** @type {import('../models/models.js').SubtitleCue[]} */
    const parts = [];
    let cursor = cue.startSec;

    while (cursor < cue.endSec) {
      const endSec = Math.min(cursor + this.maxDurationSec, cue.endSec);
      parts.push({
        startSec: cursor,
        endSec,
        text: cue.text,
      });
      cursor = endSec;
    }

    return parts;
  }

  /**
   * @param {import('../models/models.js').SubtitleCue} buffer
   * @returns {import('../models/models.js').SubtitleCue[]}
   */
  finalizeBuffer(buffer) {
    const duration = buffer.endSec - buffer.startSec;
    if (duration >= this.minDurationSec) return [buffer];
    return [];
  }

  /**
   * @param {string} text
   * @returns {string[]}
   */
  splitText(text) {
    return text
      .split(/(?<=[.!?।])\s+/)
      .map((part) => part.trim())
      .filter(Boolean);
  }
}
