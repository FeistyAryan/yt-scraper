import { readFileSync, existsSync } from 'node:fs';
import { resolve } from 'node:path';

const DEFAULTS = {
  outputDir: './output',
  audio: {
    sampleRate: 24_000,
    channels: 1,
  },
  segments: {
    minDurationSec: 3,
    maxDurationSec: 10,
  },
  subtitles: {
    preferredLangs: ['hi', 'hi-IN'],
    preferManual: true,
  },
  audioTrack: {
    preferredLangs: ['hi', 'hi-IN'],
    preferDub: true,
  },
  delay: {
    enabled: true,
    minMs: 2_000,
    maxMs: 10_000,
  },
  ytDlp: {
    binary: 'yt-dlp',
    userAgent:
      'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36',
    sleepIntervalSec: 1,
    maxSleepIntervalSec: 5,
    proxy: null,
    /**
     * Optional extra yt-dlp CLI flags appended to every call (via baseArgs).
     * Example: ['--cookies', '/path/to/cookies.txt']
     */
    extraArgs: [],
  },
  ffmpeg: {
    binary: 'ffmpeg',
  },
};

function loadDotEnv() {
  const envPath = resolve(process.cwd(), '.env');
  if (!existsSync(envPath)) return;

  const content = readFileSync(envPath, 'utf8');
  for (const line of content.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#')) continue;
    const eq = trimmed.indexOf('=');
    if (eq === -1) continue;
    const key = trimmed.slice(0, eq).trim();
    const value = trimmed.slice(eq + 1).trim();
    if (!(key in process.env)) {
      process.env[key] = value;
    }
  }
}

loadDotEnv();

/**
 * @returns {typeof DEFAULTS}
 */
export function loadConfig(overrides = {}) {
  const config = structuredClone(DEFAULTS);

  if (process.env.OUTPUT_DIR) config.outputDir = process.env.OUTPUT_DIR;
  if (process.env.DELAY_MIN_MS) config.delay.minMs = Number(process.env.DELAY_MIN_MS);
  if (process.env.DELAY_MAX_MS) config.delay.maxMs = Number(process.env.DELAY_MAX_MS);
  if (process.env.PROXY_URL) config.ytDlp.proxy = process.env.PROXY_URL;

  return deepMerge(config, overrides);
}

function deepMerge(base, patch) {
  for (const [key, value] of Object.entries(patch)) {
    if (
      value &&
      typeof value === 'object' &&
      !Array.isArray(value) &&
      typeof base[key] === 'object'
    ) {
      base[key] = deepMerge(base[key], value);
    } else {
      base[key] = value;
    }
  }
  return base;
}
