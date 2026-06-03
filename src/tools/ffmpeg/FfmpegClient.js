import { mkdir } from 'node:fs/promises';
import { dirname } from 'node:path';
import { runCommand } from '../../shared/process/runCommand.js';

/**
 * Audio normalization adapter — mono 24 kHz PCM WAV for TTS training.
 */
export class FfmpegClient {
  /**
   * @param {import('../../config/index.js').loadConfig extends (...args: never) => infer R ? R : never} config
   */
  constructor(config) {
    this.binary = config.ffmpeg.binary;
    this.sampleRate = config.audio.sampleRate;
    this.channels = config.audio.channels;
  }

  /**
   * @param {string} inputPath
   * @param {string} outputPath
   */
  async convertToTrainingWav(inputPath, outputPath) {
    await mkdir(dirname(outputPath), { recursive: true });

    await runCommand(this.binary, [
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      '-i',
      inputPath,
      '-ac',
      String(this.channels),
      '-ar',
      String(this.sampleRate),
      '-c:a',
      'pcm_s16le',
      outputPath,
    ]);
  }

  /**
   * @param {string} inputPath
   * @param {string} outputPath
   * @param {number} startSec
   * @param {number} durationSec
   */
  async extractSegment(inputPath, outputPath, startSec, durationSec) {
    await mkdir(dirname(outputPath), { recursive: true });

    await runCommand(this.binary, [
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      '-ss',
      startSec.toFixed(3),
      '-i',
      inputPath,
      '-t',
      durationSec.toFixed(3),
      '-ac',
      String(this.channels),
      '-ar',
      String(this.sampleRate),
      '-c:a',
      'pcm_s16le',
      outputPath,
    ]);
  }
}
