/**
 * @param {string} raw
 */
function stripTags(raw) {
  return raw
    .replace(/<[^>]+>/g, '')
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&nbsp;/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * @param {string} timestamp
 * @returns {number}
 */
function parseTimestamp(timestamp) {
  const normalized = timestamp.trim().replace(',', '.');
  const parts = normalized.split(':').map(Number);
  if (parts.length === 3) {
    return parts[0] * 3600 + parts[1] * 60 + parts[2];
  }
  if (parts.length === 2) {
    return parts[0] * 60 + parts[1];
  }
  return Number(normalized);
}

/**
 * @param {string} content
 * @returns {import('../models/models.js').SubtitleCue[]}
 */
export function parseVtt(content) {
  const lines = content.replace(/\r/g, '').split('\n');
  /** @type {import('../models/models.js').SubtitleCue[]} */
  const rawCues = [];

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i].trim();
    if (!line.includes('-->')) continue;

    const [startRaw, endRaw] = line.split('-->').map((part) => part.trim().split(' ')[0]);
    const startSec = parseTimestamp(startRaw);
    const endSec = parseTimestamp(endRaw);

    // Skip YouTube's tiny "flash" transition cues (< 200ms) — they only
    // repeat the previous line and add no new content.
    if (endSec - startSec < 0.2) {
      i += 1;
      while (i < lines.length && lines[i].trim() !== '') i += 1;
      continue;
    }

    i += 1;
    const textLines = [];
    while (i < lines.length && lines[i].trim() !== '') {
      const raw = lines[i].trim();
      if (!raw.startsWith('NOTE') && !/^\d+$/.test(raw)) {
        textLines.push(raw);
      }
      i += 1;
    }

    // YouTube auto-captions rolling format: each cue has two lines —
    // line 1 = previous cue's text carried over (context),
    // line 2 = new words being added (with <c> word-timing tags).
    // Taking only the last line gives us the new content without repetition.
    // For manual subs (single line), last line = only line — no change.
    const newLine = textLines[textLines.length - 1] ?? '';
    const text = stripTags(newLine);

    if (text && endSec > startSec) {
      rawCues.push({ startSec, endSec, text });
    }
  }

  // Deduplicate: if adjacent cues have identical text (edge case in some
  // auto-cap formats), merge them into one spanning cue.
  /** @type {import('../models/models.js').SubtitleCue[]} */
  const cues = [];
  for (const cue of rawCues) {
    const prev = cues[cues.length - 1];
    if (prev && prev.text === cue.text) {
      prev.endSec = cue.endSec;
    } else {
      cues.push({ ...cue });
    }
  }

  return cues;
}

/**
 * @param {string} content
 * @returns {import('../models/models.js').SubtitleCue[]}
 */
export function parseSrt(content) {
  const blocks = content.replace(/\r/g, '').trim().split(/\n\s*\n/);
  /** @type {import('../models/models.js').SubtitleCue[]} */
  const cues = [];

  for (const block of blocks) {
    const lines = block.split('\n').map((line) => line.trim());
    const timingLine = lines.find((line) => line.includes('-->'));
    if (!timingLine) continue;

    const [startRaw, endRaw] = timingLine.split('-->').map((part) => part.trim());
    const startSec = parseTimestamp(startRaw);
    const endSec = parseTimestamp(endRaw);
    const text = stripTags(lines.slice(lines.indexOf(timingLine) + 1).join(' '));

    if (text && endSec > startSec) {
      cues.push({ startSec, endSec, text });
    }
  }

  return cues;
}

/**
 * @param {string} filePath
 * @param {string} content
 */
export function parseSubtitleFile(filePath, content) {
  const lower = filePath.toLowerCase();
  if (lower.endsWith('.srt')) return parseSrt(content);
  return parseVtt(content);
}

/**
 * @param {import('../models/models.js').SubtitleCue} cue
 */
export function cueToVtt(cue) {
  const fmt = (sec) => {
    const h = Math.floor(sec / 3600);
    const m = Math.floor((sec % 3600) / 60);
    const s = sec % 60;
    return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${s.toFixed(3).padStart(6, '0')}`;
  };

  return `WEBVTT\n\n${fmt(cue.startSec)} --> ${fmt(cue.endSec)}\n${cue.text}\n`;
}
