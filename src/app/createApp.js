import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { VideoPipeline } from '../services/VideoPipeline.js';
import { ChannelPipeline } from '../services/ChannelPipeline.js';
import { SubtitleChunker } from '../services/SubtitleChunker.js';
import { SegmentWriter } from '../services/SegmentWriter.js';
import { YtDlpClient } from '../tools/yt-dlp/YtDlpClient.js';
import { FfmpegClient } from '../tools/ffmpeg/FfmpegClient.js';
import { OutputLayout } from '../shared/storage/OutputLayout.js';
import { RandomDelayStrategy } from '../shared/delay/RandomDelayStrategy.js';
import { createLogger } from '../shared/logger.js';
import { loadConfig } from '../config/index.js';
import { assertBinaryExists } from '../shared/process/runCommand.js';

/**
 * Composition root — wires dependencies for CLI and future workers/queues.
 * @param {Record<string, unknown>} [configOverrides]
 */
export async function createApp(configOverrides = {}) {
  const config = loadConfig(configOverrides);
  const logger = createLogger();

  await assertBinaryExists(config.ytDlp.binary);
  await assertBinaryExists(config.ffmpeg.binary);

  const ytDlp = new YtDlpClient(config, logger);
  const ffmpeg = new FfmpegClient(config);
  const layout = new OutputLayout(config.outputDir);
  const segmentWriter = new SegmentWriter(layout);
  const chunker = new SubtitleChunker(config.segments);
  const delayStrategy = new RandomDelayStrategy(config.delay);

  const videoPipeline = new VideoPipeline({
    config,
    logger,
    ytDlp,
    ffmpeg,
    layout,
    segmentWriter,
    chunker,
  });

  const createTempDir = () => mkdtemp(join(tmpdir(), 'yt-scraper-'));
  const cleanupDir = (dir) => rm(dir, { recursive: true, force: true });

  const channelPipeline = new ChannelPipeline({
    logger,
    ytDlp,
    videoPipeline,
    delayStrategy,
    createTempDir,
    cleanupDir,
  });

  return {
    logger,
    videoPipeline,
    channelPipeline,
    createTempDir,
    cleanupDir,
  };
}
