#!/usr/bin/env node

import { Command } from 'commander';
import { createApp } from '../app/createApp.js';
import { ScraperError } from '../models/errors.js';

const program = new Command();

program
  .name('yt-scraper')
  .description('Scrape YouTube audio + Hindi subtitles for TTS dataset collection')
  .version('0.1.0');

program
  .command('video')
  .description('Scrape a single YouTube video')
  .requiredOption('-u, --url <url>', 'YouTube video URL')
  .option('-o, --output <dir>', 'Output directory override')
  .action(async (options) => {
    const app = await createApp({
      ...(options.output ? { outputDir: options.output } : {}),
    });

    const workDir = await app.createTempDir();
    try {
      const result = await app.videoPipeline.run(options.url, { workDir });
      app.logger.info(
        {
          videoId: result.video.id,
          segments: result.segments.length,
          outputDir: result.outputDir,
        },
        'Done',
      );
    } finally {
      await app.cleanupDir(workDir);
    }
  });

program
  .command('channel')
  .description('Scrape all videos from a YouTube channel')
  .requiredOption('-u, --url <url>', 'YouTube channel URL')
  .option('-o, --output <dir>', 'Output directory override')
  .option('-l, --limit <count>', 'Process only the first N videos', (value) => Number(value))
  .option('--dry-run', 'List channel videos without downloading')
  .option('--no-delay', 'Disable randomized delay between channel videos')
  .action(async (options) => {
    const app = await createApp({
      ...(options.output ? { outputDir: options.output } : {}),
      ...(options.delay === false ? { delay: { enabled: false } } : {}),
    });

    const summary = await app.channelPipeline.run(options.url, {
      limit: options.limit,
      dryRun: options.dryRun,
    });

    app.logger.info(summary, 'Channel scrape finished');
  });

program.parseAsync(process.argv).catch((error) => {
  if (error instanceof ScraperError) {
    console.error(`[${error.name}] ${error.message}`);
    if (error.context && Object.keys(error.context).length > 0) {
      console.error(error.context);
    }
    process.exitCode = 1;
    return;
  }

  console.error(error);
  process.exitCode = 1;
});
