#!/usr/bin/env python3
"""
Final stage — DeepFilterNet3 denoise, DNSMOS quality gate, 24 kHz resample.

For each clip that survived ASR verification:

  1. Denoise with the standalone `deep-filter` binary (DFN3, native 48 kHz,
     -D compensates the STFT/lookahead delay so word timings stay aligned).
  2. Score both versions with DNSMOS P.835 (OVRL/SIG/BAK, 16 kHz).
  3. Keep whichever version has the higher OVRL — DFN3 occasionally smears
     speech, and DNSMOS catches that as an OVRL drop on the denoised copy.
  4. Drop the clip entirely if even the better version scores below
     --min-ovrl (bad room, heavy compression — denoising can't save it).
  5. Resample the winner to 24 kHz mono 16-bit and write it as final.wav
     next to the source clip.

Denoising runs in batches: clips are symlinked under unique names into a
temp dir (every clip is named audio.wav, so batching them directly into one
output dir would collide) and deep-filter processes the whole batch in one
invocation.

Thresholds are provisional until the pilot run: inspect the ovrl
distributions in finalize_report.json, then re-run with a calibrated floor.

Usage:
  python finalize_clips.py
  python finalize_clips.py --input ../dataset_clean.manifest.txt --min-ovrl 0
  python finalize_clips.py --no-denoise          # resample-only run
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from filters.manifest import ManifestEntry, format_line, iter_manifest

DNSMOS_SAMPLE_RATE = 16_000
FINAL_WAV_NAME = "final.wav"


@dataclass
class DropRecord:
    audio_path: str
    reason: str
    detail: dict


def _summary(values: list[float]) -> dict:
    if not values:
        return {}
    return {
        "min": round(min(values), 4),
        "median": round(statistics.median(values), 4),
        "max": round(max(values), 4),
        "count": len(values),
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Denoise (DFN3), gate on DNSMOS, resample to 24 kHz.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=root / "dataset_asr_verified.manifest.txt")
    parser.add_argument("--output", type=Path, default=root / "dataset_final.manifest.txt")
    parser.add_argument("--report", type=Path, default=root / "finalize_report.json")
    parser.add_argument(
        "--deep-filter-bin",
        type=Path,
        default=Path(__file__).resolve().parent / ".models" / "deep-filter" / "deep-filter",
        help="Standalone deep-filter binary (DFN3)",
    )
    parser.add_argument(
        "--no-denoise",
        action="store_true",
        help="Skip DFN3; gate and resample the raw clips only",
    )
    parser.add_argument(
        "--min-ovrl",
        type=float,
        default=2.5,
        help="Drop if the better version's DNSMOS OVRL is below this. "
        "Provisional — calibrate from finalize_report.json on the pilot. "
        "Use 0 for a scores-only dry run that keeps everything.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=24_000,
        help="Final training sample rate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Clips per deep-filter invocation",
    )
    parser.add_argument("--max-drop-samples", type=int, default=200)
    return parser.parse_args()


def denoise_batch(
    binary: Path, entries: list[ManifestEntry], work_dir: Path
) -> dict[int, Path]:
    """Run deep-filter over one batch; return {batch_index: denoised_path}."""
    in_dir = work_dir / "in"
    out_dir = work_dir / "out"
    for stale in (in_dir, out_dir):
        shutil.rmtree(stale, ignore_errors=True)
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    links = []
    for i, entry in enumerate(entries):
        link = in_dir / f"{i}.wav"
        link.symlink_to(entry.audio_path.resolve())
        links.append(link)

    proc = subprocess.run(
        [str(binary), "-D", "-o", str(out_dir), *map(str, links)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"deep-filter failed: {proc.stderr.strip()[:500]}")

    return {i: out_dir / f"{i}.wav" for i in range(len(entries)) if (out_dir / f"{i}.wav").is_file()}


def main() -> None:
    args = parse_args()

    if not args.input.is_file():
        print(f"ERROR: Input manifest not found: {args.input}", file=sys.stderr)
        print("Run asr_verify.py first to generate dataset_asr_verified.manifest.txt", file=sys.stderr)
        sys.exit(1)
    if not args.no_denoise and not args.deep_filter_bin.is_file():
        print(f"ERROR: deep-filter binary not found: {args.deep_filter_bin}", file=sys.stderr)
        print("Download it from https://github.com/Rikorose/DeepFilterNet/releases", file=sys.stderr)
        sys.exit(1)

    import librosa
    import soundfile as sf
    from speechmos import dnsmos

    def score(path: Path) -> dict:
        wave, _ = librosa.load(str(path), sr=DNSMOS_SAMPLE_RATE, mono=True)
        result = dnsmos.run(wave, sr=DNSMOS_SAMPLE_RATE)
        return {k: float(v) for k, v in result.items()}

    stats: Counter = Counter()
    dropped_samples: list[dict] = []
    raw_ovrls: list[float] = []
    denoised_ovrls: list[float] = []
    deltas: list[float] = []

    def record_drop(record: DropRecord) -> None:
        stats["dropped"] += 1
        stats[f"dropped_{record.reason}"] += 1
        if len(dropped_samples) < args.max_drop_samples:
            dropped_samples.append(asdict(record))

    entries = list(iter_manifest(args.input))
    stats["total"] = len(entries)

    kept: list[ManifestEntry] = []
    with tempfile.TemporaryDirectory(prefix="finalize_") as tmp:
        work_dir = Path(tmp)
        batches = [
            entries[off : off + args.batch_size]
            for off in range(0, len(entries), args.batch_size)
        ]
        progress = tqdm(total=len(entries), desc="DFN3 + DNSMOS + resample", unit="clip")
        for batch in batches:
            present = [e for e in batch if e.audio_path.is_file()]
            for entry in batch:
                if not entry.audio_path.is_file():
                    record_drop(DropRecord(str(entry.audio_path), "missing_file", {}))
                    progress.update(1)

            denoised: dict[int, Path] = {}
            if not args.no_denoise and present:
                try:
                    denoised = denoise_batch(args.deep_filter_bin, present, work_dir)
                except RuntimeError as exc:
                    # Fall back to raw-only for this batch; the DNSMOS floor
                    # still gates, so nothing unvetted gets through.
                    stats["denoise_batch_failed"] += 1
                    print(f"WARNING: {exc}", file=sys.stderr)

            for i, entry in enumerate(present):
                try:
                    raw_scores = score(entry.audio_path)
                    raw_ovrls.append(raw_scores["ovrl_mos"])

                    chosen_path = entry.audio_path
                    chosen = "raw"
                    best = raw_scores
                    if i in denoised:
                        den_scores = score(denoised[i])
                        denoised_ovrls.append(den_scores["ovrl_mos"])
                        deltas.append(den_scores["ovrl_mos"] - raw_scores["ovrl_mos"])
                        if den_scores["ovrl_mos"] > raw_scores["ovrl_mos"]:
                            chosen_path = denoised[i]
                            chosen = "denoised"
                            best = den_scores

                    if best["ovrl_mos"] < args.min_ovrl:
                        record_drop(
                            DropRecord(
                                str(entry.audio_path),
                                "low_dnsmos",
                                {
                                    "ovrl": round(best["ovrl_mos"], 3),
                                    "sig": round(best["sig_mos"], 3),
                                    "bak": round(best["bak_mos"], 3),
                                    "version": chosen,
                                },
                            )
                        )
                        continue

                    wave, sr = librosa.load(str(chosen_path), sr=None, mono=True)
                    if sr != args.sample_rate:
                        wave = librosa.resample(wave, orig_sr=sr, target_sr=args.sample_rate)
                    final_path = entry.audio_path.parent / FINAL_WAV_NAME
                    sf.write(str(final_path), wave, args.sample_rate, subtype="PCM_16")

                    stats["kept"] += 1
                    stats[f"kept_{chosen}"] += 1
                    kept.append(ManifestEntry(audio_path=final_path, transcript=entry.transcript))
                except Exception as exc:
                    record_drop(DropRecord(str(entry.audio_path), "error", {"error": str(exc)}))
                finally:
                    progress.update(1)
        progress.close()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out_handle:
        for entry in kept:
            out_handle.write(format_line(entry) + "\n")

    report = {
        "finalized_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "denoise": not args.no_denoise,
        "thresholds": {"min_ovrl": args.min_ovrl},
        "sample_rate": args.sample_rate,
        "stats": dict(stats),
        "distributions": {
            "raw_ovrl": _summary(raw_ovrls),
            "denoised_ovrl": _summary(denoised_ovrls),
            "denoise_ovrl_delta": _summary(deltas),
        },
        "dropped_samples": dropped_samples,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"\nDone.  kept={stats['kept']}"
        f"  (denoised={stats.get('kept_denoised', 0)}  raw={stats.get('kept_raw', 0)})"
        f"  dropped={stats['dropped']}"
        f"  (low_dnsmos={stats.get('dropped_low_dnsmos', 0)}"
        f"  error={stats.get('dropped_error', 0)}"
        f"  missing={stats.get('dropped_missing_file', 0)})"
    )
    print(f"Final manifest : {args.output.resolve()}")
    print(f"Report         : {args.report.resolve()}")


if __name__ == "__main__":
    main()
