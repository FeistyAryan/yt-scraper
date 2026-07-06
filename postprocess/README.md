# Python filters — overlap & music/noise discard

Post-processing step for `dataset.manifest.txt`. Discards clips that are unsuitable for Hindi TTS training:

- **Overlap** — two or more voices at once (pyannote)
- **Music / noise** — any meaningful background music or non-speech content (PANNs)

Clips are **not modified** — bad clips are excluded from `dataset_clean.manifest.txt` only.

---

## Setup

```bash
cd python
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Hugging Face token (overlap filter)

1. Create a token at https://huggingface.co/settings/tokens
2. Accept model terms: https://huggingface.co/pyannote/overlapped-speech-detection
3. Export token:

```bash
export HF_TOKEN=hf_xxxxxxxx
```

---

## Usage

From the repo root (after `npm run export:manifest`):

```bash
cd python
source .venv/bin/activate
python filter_clips.py
```

Custom paths:

```bash
python filter_clips.py \
  --input ../dataset.manifest.txt \
  --output ../dataset_clean.manifest.txt \
  --report ../filter_report.json
```

### Options

| Flag | Default | Purpose |
|------|---------|---------|
| `--min-overlap-ms` | `50` | Drop if overlapped speech ≥ this |
| `--max-music-score` | `0.15` | Drop if music score ≥ this |
| `--min-speech-score` | `0.35` | Drop if speech score below this |
| `--max-non-speech-score` | `0.25` | Drop if non-speech score ≥ this |
| `--device` | `cpu` | `cpu` or `cuda` |
| `--skip-overlap` | — | Music filter only (no HF token) |
| `--skip-music` | — | Overlap filter only |

Tune thresholds on ~20 clips from your channels, then run on the full manifest.

---

## Output

| File | Contents |
|------|----------|
| `dataset_clean.manifest.txt` | Kept clips only — same `wav\|text` format |
| `filter_report.json` | Counts, thresholds, sample of dropped clips |

---

## Step 2: ASR transcript verification

After filtering, run `asr_verify.py` to confirm that each clip's subtitle actually
matches what's spoken in the audio. Uses `faster-whisper` (CTranslate2 backend).

```
scrape → dataset.manifest.txt
filter → dataset_clean.manifest.txt        ← filter_clips.py
ASR    → dataset_asr_verified.manifest.txt ← asr_verify.py   (this step)
train  → TTS
```

Filtering before ASR saves compute — no point transcribing clips you'll discard anyway.

### First run: calibrate your threshold

Run with `--max-cer 1.0` to keep everything and just collect CER scores:

```bash
python asr_verify.py --max-cer 1.0
```

Open `asr_report.json` and look at `cer_distribution`. Find where the natural gap
is between good clips (low CER) and bad ones (high CER), then set `--max-cer` to
that value. Typically lands between 0.15 and 0.30 for Hindi auto-captions.

### Production run

```bash
python asr_verify.py --max-cer 0.2 --device cuda
```

Custom paths:

```bash
python asr_verify.py \
  --input ../dataset_clean.manifest.txt \
  --output ../dataset_asr_verified.manifest.txt \
  --report ../asr_report.json \
  --model-size medium \
  --max-cer 0.2
```

### Options

| Flag | Default | Purpose |
|------|---------|---------|
| `--model-size` | `medium` | `tiny/base/small/medium/large-v2/large-v3` — medium fits in 4 GB VRAM |
| `--device` | `cuda` | `cpu` or `cuda` |
| `--max-cer` | `0.2` | Drop clip if CER > this. Use `1.0` for a dry calibration run |
| `--min-hindi-prob` | `0.5` | Drop clip if Whisper's Hindi confidence is below this |

### Output

| File | Contents |
|------|----------|
| `dataset_asr_verified.manifest.txt` | Kept clips — same `wav\|text` format |
| `asr_report.json` | CER distribution (mean/median/p90), dropped clip samples |

---

## Scale

The filter streams the manifest line-by-line. **90k rows is fine** — one row per clip, ~100–200 bytes each (~18 MB total). At 10k hours you may have **millions** of rows; same approach works, just takes longer. Use `--device cuda` if available.
