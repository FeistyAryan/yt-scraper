import { join } from 'node:path';

/**
 * Core single-video scrape pipeline shared by direct URL and channel modes.
 */
export class VideoPipeline {
  /**
   * @param {{
   *   config: ReturnType<import('../config/index.js').loadConfig>,
   *   logger: import('pino').Logger,
   *   ytDlp: import('../tools/yt-dlp/YtDlpClient.js').YtDlpClient,
   *   ffmpeg: import('../tools/ffmpeg/FfmpegClient.js').FfmpegClient,
   *   layout: import('../shared/storage/OutputLayout.js').OutputLayout,
   *   segmentWriter: import('./SegmentWriter.js').SegmentWriter,
   *   chunker: import('./SubtitleChunker.js').SubtitleChunker,
   * }} deps
   */
  constructor(deps) {
    this.config = deps.config;
    this.logger = deps.logger;
    this.ytDlp = deps.ytDlp;
    this.ffmpeg = deps.ffmpeg;
    this.layout = deps.layout;
    this.segmentWriter = deps.segmentWriter;
    this.chunker = deps.chunker;
  }

  /**
   * @param {string} url
   * @param {{ workDir: string }} options
   * @returns {Promise<import('../models/models.js').VideoScrapeResult>}
   */
  async run(url, options) {
    const metadata = await this.ytDlp.fetchMetadata(url);
    this.logger.info({ videoId: metadata.id, title: metadata.title }, 'Processing video');

    await this.layout.ensureVideoDirs(metadata.id);

    const [audioTrack, subtitleTrack] = await Promise.all([
      this.ytDlp.downloadAudio(url, joinWork(options.workDir, 'audio')),
      this.ytDlp.downloadSubtitles(url, joinWork(options.workDir, 'subs')),
    ]);

    const normalizedAudioPath = joinWork(this.layout.sourceDir(metadata.id), 'audio.wav');
    await this.ffmpeg.convertToTrainingWav(audioTrack.filePath, normalizedAudioPath);

    const sourceSubtitlePath = await this.segmentWriter.copySourceSubtitle(
      metadata.id,
      subtitleTrack.filePath,
    );

    const cues = await this.segmentWriter.readCues(sourceSubtitlePath);
    const chunks = this.chunker.chunk(cues);

    if (chunks.length === 0) {
      this.logger.warn({ videoId: metadata.id }, 'No subtitle chunks met duration constraints');
    }

    /** @type {import('../models/models.js').AudioSegment[]} */
    const segments = [];

    for (let index = 0; index < chunks.length; index += 1) {
      const cue = chunks[index];
      const durationSec = cue.endSec - cue.startSec;
      const paths = await this.segmentWriter.writeSegmentArtifacts(metadata.id, cue, index + 1);

      await this.ffmpeg.extractSegment(
        normalizedAudioPath,
        paths.audioPath,
        cue.startSec,
        durationSec,
      );

      segments.push({
        id: `${metadata.id}_${String(index + 1).padStart(6, '0')}`,
        index: index + 1,
        startSec: cue.startSec,
        endSec: cue.endSec,
        durationSec,
        text: cue.text,
        audioPath: paths.audioPath,
        transcriptPath: paths.transcriptPath,
        captionPath: paths.captionPath,
      });
    }

    const outputDir = this.layout.videoDir(metadata.id);
    const manifest = {
      schemaVersion: 1,
      scrapedAt: new Date().toISOString(),
      video: metadata,
      audio: {
        ...audioTrack,
        filePath: normalizedAudioPath,
        sampleRate: this.config.audio.sampleRate,
        channels: this.config.audio.channels,
      },
      subtitle: {
        ...subtitleTrack,
        sourcePath: sourceSubtitlePath,
      },
      segmentPolicy: this.config.segments,
      segments: segments.map(({ audioPath, transcriptPath, captionPath, ...rest }) => ({
        ...rest,
        audioFile: 'audio.wav',
        transcriptFile: 'transcript.txt',
        captionFile: 'caption.vtt',
      })),
    };

    await this.layout.writeMetadata(metadata.id, manifest);

    this.logger.info(
      { videoId: metadata.id, segmentCount: segments.length, outputDir },
      'Video scrape complete',
    );

    return {
      video: metadata,
      audio: { ...audioTrack, filePath: normalizedAudioPath },
      subtitle: subtitleTrack,
      segments,
      outputDir,
    };
  }
}

/** @param {string} base @param {string} part */
function joinWork(base, part) {
  return join(base, part);
}
