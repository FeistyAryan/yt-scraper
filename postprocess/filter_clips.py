#!/usr/bin/env python3
"""
Filter dataset.manifest.txt — discard clips with overlap or background music/noise.

Reads one clip per line (streaming — safe for 90k+ rows).
Writes kept clips to dataset_clean.manifest.txt and a JSON report.

Usage:
  export HF_TOKEN=hf_...   # required for overlap filter
  python filter_clips.py
  python filter_clips.py --input ../dataset.manifest.txt --output ../dataset_clean.manifest.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from filters.click_filter import ClickFilter
from filters.manifest import format_line, iter_manifest
from filters.music_filter import MusicFilter
from filters.overlap_filter import OverlapFilter


@dataclass
class DropRecord:
    audio_path: str
    reason: str
    detail: dict


def load_pipeline_token(explicit: str | None) -> str:
    token = explicit or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        print(
            "ERROR: Hugging Face token required for overlap detection.\n"
            "  1. Accept terms: https://huggingface.co/pyannote/overlapped-speech-detection\n"
            "  2. export HF_TOKEN=hf_...\n"
            "  Or pass --hf-token / use --skip-overlap to run music filter only.",
            file=sys.stderr,
        )
        sys.exit(1)
    return token


def build_overlap_filter(args: argparse.Namespace) -> OverlapFilter | None:
    if args.skip_overlap:
        return None
    token = load_pipeline_token(args.hf_token)
    return OverlapFilter(hf_token=token, device=args.device)


def build_music_filter(args: argparse.Namespace) -> MusicFilter | None:
    if args.skip_music:
        return None
    return MusicFilter(device=args.device)


def build_click_filter(args: argparse.Namespace) -> ClickFilter | None:
    if args.skip_clicks:
        return None
    return ClickFilter()


def evaluate_clip(
    entry,
    *,
    overlap_filter: OverlapFilter | None,
    music_filter: MusicFilter | None,
    click_filter: ClickFilter | None,
    args: argparse.Namespace,
) -> DropRecord | None:
    audio_path = entry.audio_path
    if not audio_path.is_file():
        return DropRecord(str(audio_path), "missing_file", {})

    if overlap_filter is not None:
        drop, result = overlap_filter.should_drop(
            audio_path,
            min_overlap_ms=args.min_overlap_ms,
        )
        if drop:
            return DropRecord(
                str(audio_path),
                "overlap",
                {
                    "overlap_seconds": round(result.overlap_seconds, 4),
                    "clip_seconds": round(result.clip_seconds, 4),
                    "overlap_ratio": round(result.overlap_ratio, 4),
                },
            )

    if music_filter is not None:
        drop, result = music_filter.should_drop(
            audio_path,
            max_music_score=args.max_music_score,
            min_speech_score=args.min_speech_score,
            max_non_speech_score=args.max_non_speech_score,
        )
        if drop:
            return DropRecord(
                str(audio_path),
                "music_or_noise",
                {
                    "music_score": round(result.music_score, 4),
                    "speech_score": round(result.speech_score, 4),
                    "non_speech_score": round(result.non_speech_score, 4),
                    "top_labels": result.top_labels,
                },
            )

    if click_filter is not None:
        drop, result = click_filter.should_drop(
            audio_path,
            max_spikes=args.max_click_spikes,
        )
        if drop:
            return DropRecord(
                str(audio_path),
                "click_or_pop",
                {
                    "spike_count": result.spike_count,
                    "max_spike_ratio": round(result.max_spike_ratio, 2),
                },
            )

    return None


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Filter TTS manifest — drop overlap and music/noise clips.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=root / "dataset.manifest.txt",
        help="Input manifest (default: ../dataset.manifest.txt)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "dataset_clean.manifest.txt",
        help="Output manifest for kept clips",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=root / "filter_report.json",
        help="JSON summary of filter results",
    )
    parser.add_argument("--hf-token", default=None, help="Hugging Face token (or HF_TOKEN env)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Inference device")
    parser.add_argument("--skip-overlap", action="store_true", help="Skip overlap filter")
    parser.add_argument("--skip-music", action="store_true", help="Skip music/noise filter")
    parser.add_argument("--skip-clicks", action="store_true", help="Skip click/pop filter")
    parser.add_argument(
        "--max-click-spikes",
        type=int,
        default=1,
        help="Drop if mid-clip spike count > this (default: 1 — zero tolerance)",
    )
    parser.add_argument(
        "--min-overlap-ms",
        type=float,
        default=10,
        help="Drop if overlapped speech >= this many ms (default: 10 — just above model noise floor)",
    )
    parser.add_argument(
        "--max-music-score",
        type=float,
        default=0.15,
        help="Drop if PANNs music score >= this (strict — default 0.15)",
    )
    parser.add_argument(
        "--min-speech-score",
        type=float,
        default=0.35,
        help="Drop if PANNs speech score < this (default 0.35)",
    )
    parser.add_argument(
        "--max-non-speech-score",
        type=float,
        default=0.25,
        help="Drop if PANNs non-speech score >= this (default 0.25)",
    )
    parser.add_argument(
        "--max-drop-samples",
        type=int,
        default=200,
        help="Max dropped clip details stored in report (default: 200)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input.is_file():
        print(f"ERROR: Input manifest not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    overlap_filter = build_overlap_filter(args)
    music_filter = build_music_filter(args)
    click_filter = build_click_filter(args)

    if overlap_filter is None and music_filter is None and click_filter is None:
        print("ERROR: All filters disabled — nothing to do.", file=sys.stderr)
        sys.exit(1)

    stats = Counter()
    dropped_samples: list[dict] = []

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()

    entries = list(iter_manifest(args.input))
    stats["total"] = len(entries)

    with args.output.open("w", encoding="utf-8") as out_handle:
        for entry in tqdm(entries, desc="Filtering clips", unit="clip"):
            drop = evaluate_clip(
                entry,
                overlap_filter=overlap_filter,
                music_filter=music_filter,
                click_filter=click_filter,
                args=args,
            )

            if drop is not None:
                stats["dropped"] += 1
                stats[f"dropped_{drop.reason}"] += 1
                if len(dropped_samples) < args.max_drop_samples:
                    dropped_samples.append(asdict(drop))
                continue

            stats["kept"] += 1
            out_handle.write(format_line(entry) + "\n")

    report = {
        "filtered_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "stats": dict(stats),
        "thresholds": {
            "min_overlap_ms": args.min_overlap_ms,
            "max_music_score": args.max_music_score,
            "min_speech_score": args.min_speech_score,
            "max_non_speech_score": args.max_non_speech_score,
        },
        "dropped_samples": dropped_samples,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"\nDone. kept={stats['kept']} dropped={stats['dropped']} "
        f"(overlap={stats.get('dropped_overlap', 0)}, "
        f"music/noise={stats.get('dropped_music_or_noise', 0)}, "
        f"click/pop={stats.get('dropped_click_or_pop', 0)}, "
        f"missing={stats.get('dropped_missing_file', 0)})"
    )
    print(f"Clean manifest: {args.output.resolve()}")
    print(f"Report:         {args.report.resolve()}")


if __name__ == "__main__":
    main()
