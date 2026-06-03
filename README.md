# yt-scraper

YouTube audio + subtitle scraper for building a **Hindi TTS** training dataset.

Downloads Hindi-preferring audio (dub when available), normalizes to **mono 24 kHz WAV**, aligns **VTT/SRT** captions, and emits **3–10 second** hierarchical segments ready for downstream sanitization (pyannote overlap removal, ASR backfill later).

## Prerequisites

Install system dependencies:

```bash
# Debian/Ubuntu
sudo apt install ffmpeg

# yt-dlp (pick one)
sudo apt install yt-dlp
# or: pip install yt-dlp
# or: https://github.com/yt-dlp/yt-dlp#installation
```

Node.js **20+** required.

## Setup

```bash
npm install
cp .env.example .env   # optional: proxy + delay tuning
```

## Usage

Use the npm scripts below — that is the intended way to run this project locally.

```bash
npm run scrape:video -- --url "https://www.youtube.com/watch?v=VIDEO_ID"
npm run scrape:channel -- --url "https://www.youtube.com/@ChannelHandle" --limit 5
```

### Single video (recommended for first test)

```bash
npm run scrape:video -- --url "https://www.youtube.com/watch?v=VIDEO_ID"
```

### Channel

```bash
# Dry-run: list videos only
npm run scrape:channel -- --url "https://www.youtube.com/@ChannelHandle" --dry-run

# Process first 5 videos
npm run scrape:channel -- --url "https://www.youtube.com/@ChannelHandle" --limit 5
```

## Output layout

```
output/
  {video_id}/
    metadata.json
    source/
      audio.wav          # full normalized mono 24 kHz reference
      subtitles.vtt      # best available Hindi track (manual > auto)
    segments/
      000001/
        audio.wav
        transcript.txt
        caption.vtt
      000002/
        ...
```

## Architecture

Separation of concerns for maintainability at scale:

| Layer | Responsibility |
|-------|----------------|
| **CLI** | Argument parsing only |
| **Services** | Pipelines, chunking, segment writing |
| **Tools** | `yt-dlp`, `ffmpeg` wrappers |
| **Shared** | Delays, logging, storage layout, shell runner |
| **Models** | Types + typed errors |

Both `video` and `channel` commands delegate to the same `VideoPipeline`.

## yt-dlp flags (`baseArgs` + `extraArgs`)

Every yt-dlp call goes through `YtDlpClient.baseArgs()` in `src/tools/yt-dlp/YtDlpClient.js`.

**`baseArgs`** = shared defaults so we don't copy-paste flags into four different methods:

- realistic User-Agent
- sleep jitter between yt-dlp's own HTTP requests
- retries
- proxy from `PROXY_URL` (if set)

**`extraArgs`** in `src/config/index.js` = optional hook for *your* flags, appended to every yt-dlp call. Use this when you need something like cookies without editing adapter code:

```js
extraArgs: ['--cookies', '/path/to/cookies.txt'],
```

Leave it as `[]` until you need it.

## Anti-blocking strategy

Your proposed approach is **directionally correct** but not sufficient alone at **10k hours** from one IP.

What this project implements now:

- **Randomized delays** between channel videos (`DELAY_MIN_MS` / `DELAY_MAX_MS`)
- **yt-dlp sleep intervals** between internal requests
- **Configurable proxy** via `PROXY_URL`
- **Realistic User-Agent** header

Recommended as you scale:

1. **Residential proxy rotation** once volume increases
2. **Conservative concurrency** (default: one video at a time)
3. **Checkpoint/resume DB** (next milestone for channel runs)
4. **YouTube Data API** only for metadata/discovery — not for bulk audio (quota limits)

Delays alone mimic humans; they do **not** guarantee safety at massive scale.

## Subtitle policy

1. Prefer **manual Hindi** subtitles
2. Fall back to **auto Hindi**
3. Text is aligned to downloaded audio for now
4. When dub audio ≠ subtitle language, segments are still emitted — run **Whisper / Gemini ASR** later to replace transcripts

## Next steps (not in v1)

- pyannote overlap sanitization (Python worker)
- ASR backfill for mismatched dub/sub pairs
- Job queue + resume for multi-week channel scrapes
- Dataset manifest export (CSV/Parquet)

## License

Private — training data pipeline.
