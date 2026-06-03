import { mkdir, writeFile } from 'node:fs/promises';
import { join } from 'node:path';

/**
 * Hierarchical on-disk layout for scraped training data.
 */
export class OutputLayout {
  /** @param {string} rootDir */
  constructor(rootDir) {
    this.rootDir = rootDir;
  }

  /** @param {string} videoId */
  videoDir(videoId) {
    return join(this.rootDir, videoId);
  }

  /** @param {string} videoId */
  segmentsDir(videoId) {
    return join(this.videoDir(videoId), 'segments');
  }

  /** @param {string} videoId */
  sourceDir(videoId) {
    return join(this.videoDir(videoId), 'source');
  }

  /** @param {string} videoId @param {number} index */
  segmentDir(videoId, index) {
    return join(this.segmentsDir(videoId), String(index).padStart(6, '0'));
  }

  /** @param {string} videoId */
  metadataPath(videoId) {
    return join(this.videoDir(videoId), 'metadata.json');
  }

  /** @param {string} videoId */
  async ensureVideoDirs(videoId) {
    await mkdir(this.sourceDir(videoId), { recursive: true });
    await mkdir(this.segmentsDir(videoId), { recursive: true });
  }

  /**
   * @param {string} videoId
   * @param {Record<string, unknown>} metadata
   */
  async writeMetadata(videoId, metadata) {
    await this.ensureVideoDirs(videoId);
    await writeFile(this.metadataPath(videoId), `${JSON.stringify(metadata, null, 2)}\n`, 'utf8');
  }
}
