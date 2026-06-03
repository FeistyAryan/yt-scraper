/**
 * Enumerates channel videos and delegates each item to VideoPipeline.
 */
export class ChannelPipeline {
  /**
   * @param {{
   *   logger: import('pino').Logger,
   *   ytDlp: import('../tools/yt-dlp/YtDlpClient.js').YtDlpClient,
   *   videoPipeline: import('./VideoPipeline.js').VideoPipeline,
   *   delayStrategy: import('../shared/delay/RandomDelayStrategy.js').RandomDelayStrategy,
   *   createTempDir: () => Promise<string>,
   *   cleanupDir: (dir: string) => Promise<void>,
   * }} deps
   */
  constructor(deps) {
    this.logger = deps.logger;
    this.ytDlp = deps.ytDlp;
    this.videoPipeline = deps.videoPipeline;
    this.delayStrategy = deps.delayStrategy;
    this.createTempDir = deps.createTempDir;
    this.cleanupDir = deps.cleanupDir;
  }

  /**
   * @param {string} channelUrl
   * @param {{ limit?: number, dryRun?: boolean }} [options]
   */
  async run(channelUrl, options = {}) {
    const videos = await this.ytDlp.listChannelVideos(channelUrl);
    const limited = options.limit ? videos.slice(0, options.limit) : videos;

    this.logger.info(
      { channelUrl, totalVideos: videos.length, processing: limited.length },
      'Channel scrape started',
    );

    if (options.dryRun) {
      return { totalVideos: videos.length, queued: limited, results: [] };
    }

    /** @type {import('../models/models.js').VideoScrapeResult[]} */
    const results = [];
    /** @type {Array<{ videoId: string, url: string, error: string }>} */
    const failures = [];

    for (let i = 0; i < limited.length; i += 1) {
      const entry = limited[i];
      const workDir = await this.createTempDir();

      try {
        this.logger.info(
          { index: i + 1, total: limited.length, videoId: entry.id },
          'Channel item',
        );
        const result = await this.videoPipeline.run(entry.url, { workDir });
        results.push(result);
      } catch (error) {
        const message = error instanceof Error ? error.message : String(error);
        failures.push({ videoId: entry.id, url: entry.url, error: message });
        this.logger.error({ videoId: entry.id, err: error }, 'Video failed inside channel scrape');
      } finally {
        await this.cleanupDir(workDir);
      }

      const hasMore = i < limited.length - 1;
      if (hasMore) {
        const delayMs = this.delayStrategy.nextDelayMs();
        this.logger.info({ delayMs }, 'Waiting before next channel video');
        await this.delayStrategy.sleep(delayMs);
      }
    }

    return {
      totalVideos: videos.length,
      processed: limited.length,
      succeeded: results.length,
      failed: failures.length,
      failures,
      results,
    };
  }
}
