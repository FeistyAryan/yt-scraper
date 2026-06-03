/**
 * @typedef {Object} VideoMetadata
 * @property {string} id
 * @property {string} title
 * @property {string} url
 * @property {string} [channel]
 * @property {string} [channelId]
 * @property {number} [durationSec]
 */

/**
 * @typedef {'manual' | 'auto'} SubtitleKind
 */

/**
 * @typedef {Object} SubtitleTrackInfo
 * @property {string} language
 * @property {SubtitleKind} kind
 * @property {string} filePath
 */

/**
 * @typedef {Object} AudioTrackInfo
 * @property {string} language
 * @property {'dub' | 'original'} source
 * @property {string} filePath
 */

/**
 * @typedef {Object} SubtitleCue
 * @property {number} startSec
 * @property {number} endSec
 * @property {string} text
 */

/**
 * @typedef {Object} AudioSegment
 * @property {string} id
 * @property {number} index
 * @property {number} startSec
 * @property {number} endSec
 * @property {number} durationSec
 * @property {string} text
 * @property {string} audioPath
 * @property {string} transcriptPath
 * @property {string} captionPath
 */

/**
 * @typedef {Object} VideoScrapeResult
 * @property {VideoMetadata} video
 * @property {AudioTrackInfo} audio
 * @property {SubtitleTrackInfo} subtitle
 * @property {AudioSegment[]} segments
 * @property {string} outputDir
 */

export {};
