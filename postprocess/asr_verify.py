#!/usr/bin/env python3
"""
Verify dataset transcripts with faster-whisper ASR — keep / flag / drop.

For each clip in dataset_clean.manifest.txt, runs Whisper and computes CER
against the subtitle transcript. Captions are a cross-check, not ground truth,
so clips fall into three buckets:

  keep   cer <= --review-cer   subtitle and ASR agree — trust the transcript
  flag   cer <= --max-cer      small mismatch — routed to dataset_review.manifest.txt
                               for human listening (report has both texts to diff)
  drop   cer >  --max-cer      subtitle and audio diverge badly — neither trusted

Recommended workflow:
  1. Run once with --max-cer 1.0 --review-cer 0.0 to collect CER scores only.
  2. Inspect asr_report.json to see the CER distribution for your channels.
  3. Re-run with thresholds around the natural "good clip" cluster.

Usage:
  python asr_verify.py
  python asr_verify.py --input ../dataset_clean.manifest.txt --device cuda
  python asr_verify.py --model-size large-v3 --review-cer 0.15 --max-cer 0.5
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from filters.asr_filter import ASRFilter
from filters.manifest import format_line, iter_manifest


@dataclass
class DropRecord:
    audio_path: str
    reason: str
    detail: dict


def _drop_reason(result, min_hindi_prob: float) -> str:
    if result.language_detected != "hi" and result.language_probability < min_hindi_prob:
        return "wrong_language"
    return "high_cer"


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Verify TTS manifest transcripts with faster-whisper ASR.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=root / "dataset_clean.manifest.txt",
        help="Input manifest",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "dataset_asr_verified.manifest.txt",
        help="Output manifest for verified clips",
    )
    parser.add_argument(
        "--review-output",
        type=Path,
        default=root / "dataset_review.manifest.txt",
        help="Manifest for flagged clips awaiting human review",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=root / "asr_report.json",
        help="JSON report with CER stats and dropped clip samples",
    )
    parser.add_argument(
        "--model-size",
        default="medium",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="faster-whisper model size. medium fits comfortably in 4 GB VRAM.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cpu", "cuda"],
        help="Inference device",
    )
    parser.add_argument(
        "--compute-type",
        default=None,
        choices=["float16", "float32", "int8", "int8_float16"],
        help="Override compute type (default: float16 for cuda, int8 for cpu)",
    )
    parser.add_argument(
        "--review-cer",
        type=float,
        default=0.10,
        help=(
            "Keep clip outright if CER <= this. Above it (up to --max-cer) the "
            "clip is flagged for human review instead of kept."
        ),
    )
    parser.add_argument(
        "--max-cer",
        type=float,
        default=0.40,
        help=(
            "Drop clip if CER exceeds this value (0.0–1.0). "
            "Use 1.0 for a dry run that flags/keeps everything and only reports scores."
        ),
    )
    parser.add_argument(
        "--min-hindi-prob",
        type=float,
        default=0.5,
        help="Drop clip if Whisper's Hindi confidence is below this",
    )
    parser.add_argument(
        "--max-drop-samples",
        type=int,
        default=200,
        help="Max number of dropped clips logged in the report",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input.is_file():
        print(f"ERROR: Input manifest not found: {args.input}", file=sys.stderr)
        print(
            "Run clean_clips.py first to generate dataset_clean.manifest.txt",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Loading faster-whisper '{args.model_size}' on {args.device}...")
    asr = ASRFilter(
        model_size=args.model_size,
        device=args.device,
        compute_type=args.compute_type,
    )

    stats: Counter = Counter()
    dropped_samples: list[dict] = []
    flagged_samples: list[dict] = []
    cer_scores: list[float] = []

    # Full subtitle-vs-ASR diff for every flagged clip, one JSON per line —
    # this is what the human reviewer works from.
    review_details = args.review_output.with_suffix(".details.jsonl")

    for path in (args.output, args.review_output, review_details):
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            path.unlink()

    entries = list(iter_manifest(args.input))
    stats["total"] = len(entries)

    with args.output.open("w", encoding="utf-8") as out_handle, args.review_output.open(
        "w", encoding="utf-8"
    ) as review_handle, review_details.open("w", encoding="utf-8") as details_handle:
        for entry in tqdm(entries, desc="ASR verification", unit="clip"):
            if not entry.audio_path.is_file():
                stats["dropped"] += 1
                stats["dropped_missing_file"] += 1
                continue

            try:
                drop, result = asr.should_drop(
                    entry.audio_path,
                    entry.transcript,
                    max_cer=args.max_cer,
                    min_hindi_prob=args.min_hindi_prob,
                )
            except Exception as exc:
                stats["dropped"] += 1
                stats["dropped_error"] += 1
                if len(dropped_samples) < args.max_drop_samples:
                    dropped_samples.append(
                        asdict(DropRecord(str(entry.audio_path), "error", {"error": str(exc)}))
                    )
                continue

            cer_scores.append(result.cer_score)

            if drop:
                reason = _drop_reason(result, args.min_hindi_prob)
                stats["dropped"] += 1
                stats[f"dropped_{reason}"] += 1
                if len(dropped_samples) < args.max_drop_samples:
                    dropped_samples.append(
                        asdict(
                            DropRecord(
                                audio_path=str(entry.audio_path),
                                reason=reason,
                                detail={
                                    "cer": round(result.cer_score, 4),
                                    "subtitle": entry.transcript[:120],
                                    "asr": result.asr_transcript[:120],
                                    "language_detected": result.language_detected,
                                    "language_probability": round(result.language_probability, 4),
                                },
                            )
                        )
                    )
                continue

            if result.cer_score > args.review_cer:
                # Small mismatch — captions give constant tiny errors, so this is
                # not an automatic drop. A human decides whether audio or text wins.
                stats["flagged_for_review"] += 1
                review_handle.write(format_line(entry) + "\n")
                detail = {
                    "audio_path": str(entry.audio_path),
                    "cer": round(result.cer_score, 4),
                    "subtitle": entry.transcript,
                    "asr": result.asr_transcript,
                }
                details_handle.write(json.dumps(detail, ensure_ascii=False) + "\n")
                if len(flagged_samples) < args.max_drop_samples:
                    flagged_samples.append(detail)
                continue

            stats["kept"] += 1
            out_handle.write(format_line(entry) + "\n")

    # CER distribution — useful for tuning --max-cer on your specific channels.
    cer_stats: dict = {"threshold": args.max_cer, "sample_count": len(cer_scores)}
    if cer_scores:
        sorted_cers = sorted(cer_scores)
        n = len(sorted_cers)
        cer_stats.update(
            {
                "mean": round(statistics.mean(cer_scores), 4),
                "median": round(statistics.median(cer_scores), 4),
                "p75": round(sorted_cers[int(0.75 * n)], 4),
                "p90": round(sorted_cers[int(0.90 * n)], 4),
                "p95": round(sorted_cers[int(0.95 * n)], 4),
            }
        )

    report = {
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "review_output": str(args.review_output.resolve()),
        "model": args.model_size,
        "device": args.device,
        "thresholds": {
            "review_cer": args.review_cer,
            "max_cer": args.max_cer,
            "min_hindi_prob": args.min_hindi_prob,
        },
        "stats": dict(stats),
        "cer_distribution": cer_stats,
        "flagged_samples": flagged_samples,
        "dropped_samples": dropped_samples,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    kept = stats["kept"]
    flagged = stats["flagged_for_review"]
    dropped = stats["dropped"]
    print(
        f"\nDone.  kept={kept}  flagged={flagged}  dropped={dropped}"
        f"  (high_cer={stats.get('dropped_high_cer', 0)}"
        f"  wrong_language={stats.get('dropped_wrong_language', 0)}"
        f"  error={stats.get('dropped_error', 0)}"
        f"  missing={stats.get('dropped_missing_file', 0)})"
    )
    if cer_scores:
        print(
            f"CER   mean={cer_stats['mean']:.3f}"
            f"  median={cer_stats['median']:.3f}"
            f"  p90={cer_stats['p90']:.3f}"
        )
    print(f"Verified manifest : {args.output.resolve()}")
    print(f"Review manifest   : {args.review_output.resolve()}  ({flagged} clips for human check)")
    print(f"Report            : {args.report.resolve()}")


if __name__ == "__main__":
    main()
