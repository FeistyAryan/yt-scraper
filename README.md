# yt-scraper

YouTube audio + subtitle scraper for building a **Hindi TTS** training dataset.

Downloads Hindi-preferring audio (dub when available), normalizes to **mono 24 kHz WAV**, aligns Hindi captions, and emits **3–10 second** segments. Includes checkpoint/resume for channel runs and a flat training manifest (`wav|text` per clip).

Exposed two ways over one shared engine:

- a **CLI** (`yt-scraper …`) for quick terminal runs, and
- a **FastAPI** service for HTTP/background-job usage.

---

## What it does

1. Fetches video metadata via `yt-dlp`
2. Skips videos with **no Hindi subtitles** (manual or auto)
3. Downloads Hindi audio + best available Hindi subtitle track
4. Normalizes full audio to **mono 24 kHz PCM WAV**
5. Chunks subtitles into **3–10 second** segments
6. Extracts one WAV + transcript per segment
7. Appends clips to **`dataset.manifest.txt`** for training
8. Remembers completed video IDs in **`scrape_state.json`** (resume-safe)

---

## Prerequisites

```bash
# ffmpeg
sudo apt install ffmpeg

# yt-dlp — use latest release (apt version is often too old for YouTube)
sudo curl -L https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp \
  -o /usr/local/bin/yt-dlp && sudo chmod a+rx /usr/local/bin/yt-dlp
yt-dlp --version   # should be 2025.x or later
```

Python **3.11+** required.

---

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e .            # installs the package + the `yt-scraper` command
cp .env.example .env        # optional: proxy + delay tuning
```

---

## Usage — CLI

### Single video (start here)

```bash
yt-scraper video --url "https://www.youtube.com/watch?v=VIDEO_ID"
```

Use quotes around the URL — do **not** escape `?` or `=`.

### Channel

```bash
# Dry-run: list videos only, no downloads
yt-scraper channel --url "https://www.youtube.com/@ChannelHandle" --dry-run

# Process first 5 videos
yt-scraper channel --url "https://www.youtube.com/@ChannelHandle" --limit 5

# Full channel (resume-safe — skips already-completed video IDs)
yt-scraper channel --url "https://www.youtube.com/@ChannelHandle"

# Disable the randomized inter-video delay
yt-scraper channel --url "https://www.youtube.com/@ChannelHandle" --no-delay
```

Re-running the same channel skips videos already in `scrape_state.json`. Tracking is by **video ID**, not list position.

### Export training manifest

Rebuild `dataset.manifest.txt` from all segments already in `output/`:

```bash
yt-scraper export-manifest
```

Run this after manual cleanup or the Python filter steps that delete bad segments.

---

## Usage — HTTP API

Start the server (no frontend required — call it with curl, Postman, or any client):

```bash
uvicorn yt_scraper.api.main:app --reload
```

Interactive docs at `http://localhost:8000/docs`.

| Method & path | Purpose |
|---------------|---------|
| `POST /scrape/video` | Scrape one video, runs to completion, returns a summary |
| `POST /scrape/channel` | Starts a background job, returns a `job_id` immediately |
| `GET /jobs/{job_id}` | Poll a channel job's status / progress / result |
| `POST /export-manifest` | Rebuild the manifest from `output/` |
| `GET /health` | Liveness check |

```bash
# Single video (blocks until done — a single video is short)
curl -X POST localhost:8000/scrape/video \
  -H 'content-type: application/json' \
  -d '{"url": "https://www.youtube.com/watch?v=VIDEO_ID"}'

# Channel — returns {"job_id": "...", "status": "pending"} right away
curl -X POST localhost:8000/scrape/channel \
  -H 'content-type: application/json' \
  -d '{"url": "https://www.youtube.com/@ChannelHandle", "limit": 5}'

# Poll progress
curl localhost:8000/jobs/<job_id>
```

Channel jobs run in-process (no Redis/Celery). Durability comes from `scrape_state.json`: if the server restarts mid-run, re-submitting the channel resumes from where it left off. The API uses the server's configured output directory (set `OUTPUT_DIR` before launching to change it).

---

## Output layout

```
output/
  {video_id}/
    metadata.json          # scrape metadata, audio/sub track info, segment list
    source/
      audio.wav            # full normalized mono 24 kHz reference
      subtitles.vtt        # best Hindi track (manual > auto)
    segments/
      000001/
        audio.wav          # 3–10s clip, mono 24 kHz
        transcript.txt     # plain Hindi text — use this for TTS training
        caption.vtt        # timed caption (debug/reference only)
      000002/
        ...

dataset.manifest.txt       # flat training index: absolute_wav_path|transcript
scrape_state.json          # completed / skipped / failed video IDs
```

### Training manifest format

One line per clip, pipe-delimited:

```text
/abs/path/to/segments/000001/audio.wav|हिंदी वाक्य यहाँ
/abs/path/to/segments/000002/audio.wav|अगला वाक्य
```

Your TTS trainer reads this file — it does not walk nested folders. Train on `transcript.txt` content, not `caption.vtt` timestamps.

---

## Architecture

The engine is interface-agnostic. The CLI and the API are thin adapters over the same service layer, so behavior lives in exactly one place and adding/removing an interface never ripples into the core.

```
src/yt_scraper/
  cli.py            CLI adapter (Typer): video, channel, export-manifest
  container.py      composition root — wires all dependencies
  config.py         defaults + .env / env-var overrides
  models.py         Pydantic data contracts + SubtitleCue
  errors.py         typed exception hierarchy
  logging_config.py structlog (pretty in dev, JSON in prod)
  delay.py          randomized inter-video delay
  process/          async subprocess runner
  services/         VideoPipeline, ChannelPipeline, SubtitleChunker, SegmentWriter
  tools/            yt-dlp and ffmpeg adapters
  storage/          OutputLayout, ScrapeStateStore, ManifestWriter
  subtitles/        VTT/SRT parser (handles YouTube rolling auto-caption format)
  api/              FastAPI adapter: main, routes, schemas, background jobs
```

| Layer | Responsibility |
|-------|----------------|
| **CLI / API** | Adapters — parse input, call the service layer |
| **Container** | Dependency wiring + fail-fast binary checks |
| **Services** | Pipelines, chunking, segment writing |
| **Tools** | `yt-dlp`, `ffmpeg` wrappers (async subprocess) |
| **Storage** | Output layout, resume state, training manifest |
| **Models / Errors** | Data contracts + typed errors |

The whole engine is `async` (it's IO-bound on subprocess calls); the CLI wraps it in `asyncio.run()`.

---

## Config

Defaults live in `src/yt_scraper/config.py`. Override via `.env`:

| Variable | Default | Purpose |
|----------|---------|---------|
| `OUTPUT_DIR` | `./output` | Where scraped data is written |
| `DELAY_MIN_MS` | `2000` | Min delay between channel videos |
| `DELAY_MAX_MS` | `10000` | Max delay between channel videos |
| `PROXY_URL` | — | Optional rotating proxy |
| `LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `APP_ENV` | `development` | `production` switches logs to JSON |

For cookies or custom yt-dlp flags, set `extra_args` on `YtDlpConfig` in `config.py`, e.g. `["--cookies", "/path/to/cookies.txt"]`.

---

## Subtitle & audio policy

**Subtitles**
1. Skip entire video if no Hindi subs (manual or auto)
2. Prefer manual Hindi over auto Hindi
3. YouTube auto-caption rolling format is deduplicated (no repeated phrase stacking)
4. Auto-caption tracks are cut using their **word-level timestamps**, not cue
   display times — segment boundaries land between words, preferring the largest
   speech pause that fits the 3–10 s window. Non-speech annotations (`[संगीत]`,
   `[Music]`, …) are stripped. Boundary padding / global timing offset are tunable
   in `SegmentConfig` (`src/yt_scraper/config.py`)

**Audio**
1. Prefer Hindi dub track when available
2. Fall back through language-tagged streams, then combined `b/best`
3. Normalize to mono 24 kHz PCM WAV

---

## Anti-blocking

- Randomized delays between channel videos
- yt-dlp internal sleep jitter
- Configurable proxy (`PROXY_URL`)
- Realistic User-Agent on every request
- One video at a time (no concurrency)

At 10k+ hours, add residential proxy rotation — delays alone are not sufficient at that scale.

---

## Pipeline after scraping

Post-processing lives in [`postprocess/`](postprocess/README.md) and has its own,
heavier ML dependencies (TensorFlow, torch, faster-whisper) kept separate from
the scraper so the API server stays lean. Use a dedicated virtualenv:

```bash
cd postprocess
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Step 1 — Clean clips

Drop music/noise (inaSpeechSegmenter classifies every frame) and speaker
inconsistencies (ECAPA-TDNN embeddings — mid-clip voice changes, per-video
voice outliers). No HF token needed:

```bash
python clean_clips.py
```

Output: `dataset_clean.manifest.txt` + `clean_report.json`

### Step 2 — ASR verification: keep / flag / drop

Runs faster-whisper on each clip and compares with the subtitle (CER).
Captions are a cross-check, not ground truth — near-perfect matches are kept,
small mismatches are flagged for human review, large ones dropped:

```bash
python asr_verify.py --device cuda
```

Output: `dataset_asr_verified.manifest.txt` (keep), `dataset_review.manifest.txt`
(+ `.details.jsonl` for human diffing), `asr_report.json`

### Step 3 — TTS training

Train on the verified manifest — each row is one `audio.wav` + Hindi transcript.
Fold in reviewed clips from the review manifest as humans clear them.

See [`postprocess/README.md`](postprocess/README.md) for thresholds, tokens, and tuning.

---

## License

Private — internal training data pipeline.
