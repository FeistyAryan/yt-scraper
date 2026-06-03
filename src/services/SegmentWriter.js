import { copyFile, mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { readFile } from 'node:fs/promises';
import { parseSubtitleFile, cueToVtt } from '../utils/subtitleParser.js';

/**
 * Persists hierarchical segment artifacts and metadata manifest.
 */
export class SegmentWriter {
  /** @param {import('../shared/storage/OutputLayout.js').OutputLayout} layout */
  constructor(layout) {
    this.layout = layout;
  }

  /**
   * @param {string} videoId
   * @param {string} sourceSubtitlePath
   */
  async copySourceSubtitle(videoId, sourceSubtitlePath) {
    const target = join(this.layout.sourceDir(videoId), 'subtitles.vtt');
    await copyFile(sourceSubtitlePath, target);
    return target;
  }

  /**
   * @param {string} videoId
   * @param {import('../models/models.js').SubtitleCue} cue
   * @param {number} index
   */
  async writeSegmentArtifacts(videoId, cue, index) {
    const dir = this.layout.segmentDir(videoId, index);
    await mkdir(dir, { recursive: true });

    const audioPath = join(dir, 'audio.wav');
    const transcriptPath = join(dir, 'transcript.txt');
    const captionPath = join(dir, 'caption.vtt');

    await writeFile(transcriptPath, `${cue.text.trim()}\n`, 'utf8');
    await writeFile(captionPath, cueToVtt(cue), 'utf8');

    return { audioPath, transcriptPath, captionPath };
  }

  /**
   * @param {string} subtitlePath
   */
  async readCues(subtitlePath) {
    const content = await readFile(subtitlePath, 'utf8');
    return parseSubtitleFile(subtitlePath, content);
  }
}
