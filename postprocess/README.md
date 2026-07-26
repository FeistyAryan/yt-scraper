# Post-processing — align, clean, verify, finalize

Turns scraper downloads (`output/<video_id>/source/` — 48 kHz mono WAV + VTT)
into a TTS-ready 24 kHz manifest. Audio stays 48 kHz mono through every gate;
only `finalize_clips.py` writes new audio.

```
scrape    → output/<id>/source/{audio.wav, subtitles.vtt}
align     → output/<id>/segments_aligned/…             ← align_captions.py  (MMS forced aligner + chunker)
manifest  → dataset_aligned.manifest.txt               ← path|transcript, one clip per line
clean     → dataset_clean.manifest.txt                 ← clean_clips.py     (ina + pyannote overlap + ECAPA)
verify    → dataset_asr_verified.manifest.txt          ← asr_verify.py      (whisper CER keep/flag/drop)
          → dataset_review.manifest.txt                ← flagged clips → human review
finalize  → dataset_final.manifest.txt                 ← finalize_clips.py  (DFN3 + DNSMOS gate + 24 kHz)
train     → TTS
```

## Setup

```bash
cd postprocess
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Models download on first run, except:
- `pyannote/segmentation-3.0` needs `HF_TOKEN` in the environment (gated repo —
  accept its conditions on Hugging Face once). Keep the token in `postprocess/.env`.
- DFN3 denoising uses the standalone `deep-filter` binary at
  `.models/deep-filter/deep-filter` (from the
  [DeepFilterNet releases page](https://github.com/Rikorose/DeepFilterNet/releases);
  the PyPI package has no wheels for Python ≥ 3.12).

---

## Step 1 — `align_captions.py` (forced alignment + chunking)

Aligns every caption word to the audio with torchaudio's MMS forced aligner
(Devanagari romanized via uroman, digits spelled out in Hindi first), then cuts
3–10 s chunks at real word boundaries. This replaces YouTube's caption
timestamps entirely — they drift up to several seconds near music.

```bash
python align_captions.py ../output/<video_id>            # GPU if available
```

- Writes `source/alignment.json` (per-word timings + scores) and
  `segments_aligned/NNNNNN/{audio.wav,transcript.txt}`.
- **Exit code 2 = video rejected** (median alignment score < 0.30): the audio
  doesn't match the captions — usually a wrong-language track. This is the
  first language gate.
- Chunks overlapping runs of low-score words (garbled captions) are skipped.
- Long audio is aligned in ~120 s streaming blocks with prefix-accept, so
  hour-long podcasts run in constant memory with no drift accumulation.

Then build the manifest the next stages read:

```bash
for t in ../output/*/segments_aligned/*/transcript.txt; do
  printf '%s|%s\n' "$(realpath "${t%transcript.txt}audio.wav")" "$(cat "$t")"
done > ../dataset_aligned.manifest.txt
```

## Step 2 — `clean_clips.py` (content, overlap, speaker)

**Stage 1: inaSpeechSegmenter** — classifies every moment as
speech / music / noise / noEnergy; drops clips that are not nearly pure speech.

**Stage 2: pyannote/segmentation-3.0 overlap gate** — drops clips where two
people speak simultaneously (`overlap_sec`) or more than one distinct speaker
is active (`max_speakers`, catches handoffs with no overlap *and* sung vocals,
which ina scores as speech).

**Stage 3: ECAPA-TDNN** — *halves* check (voice changes mid-clip) and
*centroid* check (clip differs from its video's dominant voice — guests, ads).

```bash
set -a && source .env && set +a        # HF_TOKEN for pyannote
python clean_clips.py --input ../dataset_aligned.manifest.txt
```

| Flag | Default | Purpose |
|------|---------|---------|
| `--min-speech-ratio` | `0.85` | Drop if less of the clip is speech |
| `--max-music-ratio` | `0.05` | Drop if more of the clip is music |
| `--max-noise-ratio` | `0.10` | Drop if more of the clip is noise |
| `--max-overlap-sec` | `0.20` | Drop if simultaneous speech exceeds this |
| `--max-speakers` | `1` | Drop if more distinct speakers are active |
| `--min-halves-similarity` | `0.40` | Drop if clip halves embed below this cosine |
| `--min-centroid-similarity` | `0.50` | Drop if clip vs video centroid below this |
| `--skip-segmenter` / `--skip-overlap` / `--skip-speaker` | — | Disable a stage |
| `--device` | `cpu` | All three are light enough for CPU |

Output: `dataset_clean.manifest.txt` + `clean_report.json` (per-drop details and
score distributions — tune thresholds from a pilot before a full run).

## Step 3 — `asr_verify.py` (keep / flag / drop)

Runs faster-whisper on each clip and compares against the subtitle transcript
(CER). Captions are a **cross-check, not ground truth**, so three buckets:

| Bucket | Condition | Goes to |
|--------|-----------|---------|
| keep | `cer ≤ --review-cer` | `dataset_asr_verified.manifest.txt` |
| flag | `cer ≤ --max-cer` | `dataset_review.manifest.txt` (+ `.details.jsonl` for diffing) |
| drop | `cer > --max-cer` | report only — audio and text disagree badly |

Whisper's language ID doubles as the last language gate (`--min-hindi-prob`).

```bash
python asr_verify.py --max-cer 1.0 --review-cer 0.0      # dry run: scores only
python asr_verify.py --model-size large-v3 --device cuda # rented GPU — real run
```

**Calibrate first**: whisper adds its own errors, so the CER floor depends on
model size (`medium` scores ~0.15–0.25 on *clean* Hindi clips; `large-v3` is
markedly lower). Dry-run, look at `cer_distribution` in `asr_report.json`, set
`--review-cer` just above the good-clip cluster.

**Human review**: `dataset_review.manifest.details.jsonl` has one JSON per
flagged clip (`audio_path`, `cer`, `subtitle`, `asr`). Listen, pick the correct
text, move accepted lines into the verified manifest.

## Step 4 — `finalize_clips.py` (DFN3 + DNSMOS + 24 kHz)

Denoises each survivor with DeepFilterNet3 (delay-compensated, so word timings
hold), scores both versions with DNSMOS P.835, keeps whichever OVRL is higher
(catches the rare clip DFN3 makes worse), drops clips below the absolute
floor, and resamples the winner to 24 kHz mono 16-bit as `final.wav` next to
the source clip.

```bash
python finalize_clips.py                                  # reads dataset_asr_verified
python finalize_clips.py --min-ovrl 0                     # scores-only dry run
```

| Flag | Default | Purpose |
|------|---------|---------|
| `--min-ovrl` | `2.5` | Drop if the better version's DNSMOS OVRL is below this (provisional — calibrate on the pilot) |
| `--no-denoise` | — | Gate + resample only |
| `--sample-rate` | `24000` | Final training rate |
| `--batch-size` | `128` | Clips per deep-filter invocation |

Output: `dataset_final.manifest.txt` (points at the `final.wav` files) +
`finalize_report.json` with raw/denoised OVRL distributions and the
denoise delta.

## Calibration helper — `calibrate_offset.py`

Legacy (pre-aligner): measured the constant shift between caption word
timestamps and real speech. The forced aligner makes this obsolete; kept for
reference.

## Scale

Everything streams the manifest line-by-line; millions of rows are fine.
Whisper dominates compute (~90%) — `large-v3` wants a rented GPU, everything
else (aligner, ina, pyannote, ECAPA, DFN3, DNSMOS) runs faster than realtime
on CPU/laptop GPU and can overlap with whisper on the same box.
