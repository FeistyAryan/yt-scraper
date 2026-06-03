import { mkdir, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { DownloadError } from '../../models/errors.js';
import { runCommand } from '../../shared/process/runCommand.js';
import {
  buildAudioFormatSelector,
  buildSubtitleLangArg,
  classifyAudioTrack,
  selectBestSubtitleFile,
} from './trackSelector.js';

/**
 * Thin adapter around yt-dlp. Keeps CLI flags and IO concerns isolated from business logic.
 */
export class YtDlpClient {
  /**
   * @param {import('../../config/index.js').loadConfig extends (...args: never) => infer R ? R : never} config
   * @param {import('pino').Logger} logger
   */
  constructor(config, logger) {
    this.config = config;
    this.logger = logger;
    this.binary = config.ytDlp.binary;
  }

  /**
   * Shared yt-dlp flags applied to every invocation (anti-block + consistency).
   *
   * Think of this as "default settings" so we don't repeat the same flags in
   * fetchMetadata, downloadAudio, downloadSubtitles, and listChannelVideos.
   * `extraArgs` in config appends project-specific flags (e.g. `--cookies`) here.
   *
   * @returns {string[]}
   */
  baseArgs() {
    const args = [
      '--no-progress',
      '--no-warnings',
      '--user-agent',
      this.config.ytDlp.userAgent,
      '--sleep-interval',
      String(this.config.ytDlp.sleepIntervalSec),
      '--max-sleep-interval',
      String(this.config.ytDlp.maxSleepIntervalSec),
      '--retries',
      '3',
      '--fragment-retries',
      '3',
    ];

    if (this.config.ytDlp.proxy) {
      args.push('--proxy', this.config.ytDlp.proxy);
    }

    if (this.config.ytDlp.extraArgs.length > 0) {
      args.push(...this.config.ytDlp.extraArgs);
    }

    return args;
  }

  /**
   * @param {string} url
   * @returns {Promise<import('../../models/models.js').VideoMetadata>}
   */
  async fetchMetadata(url) {
    const { stdout } = await runCommand(this.binary, [
      ...this.baseArgs(),
      '--dump-single-json',
      '--no-playlist',
      url,
    ]);

    const data = JSON.parse(stdout);
    return {
      id: data.id,
      title: data.title,
      url: data.webpage_url ?? url,
      channel: data.channel,
      channelId: data.channel_id,
      durationSec: data.duration,
    };
  }

  /**
   * @param {string} channelUrl
   * @returns {Promise<Array<{ id: string, title: string, url: string }>>}
   */
  async listChannelVideos(channelUrl) {
    const { stdout } = await runCommand(this.binary, [
      ...this.baseArgs(),
      '--flat-playlist',
      '--print',
      '%(id)s\t%(title)s\t%(webpage_url)s',
      channelUrl,
    ]);

    return stdout
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean)
      .map((line) => {
        const [id, title, url] = line.split('\t');
        return { id, title, url };
      })
      .filter((entry) => entry.id && entry.url);
  }

  /**
   * @param {string} url
   * @param {string} format
   * @returns {Promise<Record<string, unknown> | undefined>}
   */
  async probeSelectedFormat(url, format) {
    const { stdout } = await runCommand(this.binary, [
      ...this.baseArgs(),
      '--no-playlist',
      '-J',
      '-f',
      format,
      url,
    ]);

    const data = JSON.parse(stdout);
    if (data.format && typeof data.format === 'object') {
      return data.format;
    }
    if (data.requested_formats?.[0]) {
      return data.requested_formats[0];
    }
    if (data.format_id) {
      return {
        format_id: data.format_id,
        language: data.language,
        format_note: data.format_note,
        ext: data.ext,
      };
    }
    return undefined;
  }

  /**
   * @param {string} url
   * @param {string} workDir
   * @returns {Promise<import('../../models/models.js').AudioTrackInfo>}
   */
  async downloadAudio(url, workDir) {
    await mkdir(workDir, { recursive: true });

    const outputTemplate = join(workDir, '%(id)s.%(ext)s');
    const format = buildAudioFormatSelector(
      this.config.audioTrack.preferredLangs,
      this.config.audioTrack.preferDub,
    );

    let selectedFormat;
    try {
      selectedFormat = await this.probeSelectedFormat(url, format);
    } catch (error) {
      throw new DownloadError('Could not resolve an audio format for this video', {
        url,
        format,
        stderr: /** @type {import('execa').ExecaError} */ (error).stderr,
      });
    }

    const trackInfo = classifyAudioTrack(selectedFormat, this.config.audioTrack.preferredLangs);

    this.logger.info({ url, format, trackInfo }, 'Downloading audio via yt-dlp');

    try {
      await runCommand(this.binary, [
        ...this.baseArgs(),
        '--no-playlist',
        '-f',
        format,
        '-x',
        '--audio-format',
        'best',
        '-o',
        outputTemplate,
        url,
      ]);
    } catch (error) {
      throw new DownloadError('Audio download failed', {
        url,
        stderr: /** @type {import('execa').ExecaError} */ (error).all,
      });
    }

    const files = await readdir(workDir);
    const audioFile = files.find((name) => /\.(m4a|webm|opus|mp3|wav|ogg)$/i.test(name));
    if (!audioFile) {
      throw new DownloadError('Audio file missing after yt-dlp download', { url, workDir });
    }

    return {
      language: trackInfo.language,
      source: trackInfo.source,
      filePath: join(workDir, audioFile),
    };
  }

  /**
   * @param {string} url
   * @param {string} workDir
   * @returns {Promise<import('../../models/models.js').SubtitleTrackInfo>}
   */
  async downloadSubtitles(url, workDir) {
    await mkdir(workDir, { recursive: true });

    const subLangs = buildSubtitleLangArg(this.config.subtitles.preferredLangs);
    const outputTemplate = join(workDir, '%(id)s');

    try {
      await runCommand(this.binary, [
        ...this.baseArgs(),
        '--no-playlist',
        '--skip-download',
        '--write-subs',
        '--write-auto-subs',
        '--sub-langs',
        subLangs,
        '--convert-subs',
        'vtt',
        '-o',
        outputTemplate,
        url,
      ]);
    } catch (error) {
      throw new DownloadError('Subtitle download failed', {
        url,
        stderr: /** @type {import('execa').ExecaError} */ (error).all,
      });
    }

    const files = await readdir(workDir);
    const subtitleFiles = files.filter((name) => name.endsWith('.vtt'));
    const selected = selectBestSubtitleFile(
      subtitleFiles.map((name) => join(workDir, name)),
      {
        preferredLangs: this.config.subtitles.preferredLangs,
        preferManual: this.config.subtitles.preferManual,
      },
    );

    if (!selected) {
      throw new DownloadError('No Hindi subtitles found (manual or auto)', { url, workDir });
    }

    return {
      language: selected.language,
      kind: selected.kind,
      filePath: selected.filePath,
    };
  }
}
