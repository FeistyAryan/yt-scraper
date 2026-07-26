#!/usr/bin/env python3
"""Arbitrate ASR-flagged clips using saved forced-alignment evidence.

asr_verify flags mid-band clips (review_cer < CER <= max_cer) for human
review, but on code-switched Hinglish most flags are Whisper's own errors
(garbled loanword spellings, dropped edge words), not caption defects. Every
clip already passed MMS_FA forced alignment, and both models' outputs are on
disk — so this script re-reads the saved evidence and promotes clips where
the two independent models agree the caption matches the audio. No model
runs; it only moves manifest lines.

Promotion rule (both must hold):
  1. Every alignment word overlapping the clip scored >= --min-word-score —
     stricter than the aligner's own drop rule, which only rejects clustered
     low-score runs.
  2. Whisper's diff vs the caption contains no word insertions. An inserted
     word can be real speech missing from the caption — the one mid-band
     defect that genuinely poisons TTS training — so Whisper's word count
     always wins there. Deletions and substitutions are its known weaknesses
     on this content and are forgiven.

Promoted clips are appended to the verified manifest; the rest stay in the
review manifest (pending a stronger-model re-check, e.g. large-v3 on GPU).
Details JSONL is rewritten to match. Run after asr_verify.py:

  python arbitrate_review.py
  python arbitrate_review.py --dry-run     # report only, change nothing
"""

from __future__ import annotations

import argparse
import json
import sys
from bisect import bisect_left
from pathlib import Path

from filters.asr_filter import _normalize
from filters.manifest import iter_manifest

# Same floor align_captions.py uses to flag individual words.
DEFAULT_MIN_WORD_SCORE = 0.08


def count_insertions(reference: str, hypothesis: str) -> int:
    """Word-level insertions in hypothesis vs reference (standard DP alignment)."""
    ref = _normalize(reference).split()
    hyp = _normalize(hypothesis).split()
    n, m = len(ref), len(hyp)
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dist[i][0] = i
    for j in range(m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dist[i][j] = min(
                dist[i - 1][j] + 1,
                dist[i][j - 1] + 1,
                dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
            )
    insertions = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dist[i][j] == dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
        elif i > 0 and dist[i][j] == dist[i - 1][j] + 1:
            i -= 1
        else:
            insertions += 1
            j -= 1
    return insertions


class VideoAlignment:
    """Per-word alignment scores for one video, queried by clip time span."""

    def __init__(self, video_dir: Path) -> None:
        data = json.loads((video_dir / "source" / "alignment.json").read_text(encoding="utf-8"))
        # score == 0 marks symbol-only words pinned to a neighbour, not evidence.
        self.words = [w for w in data["words"] if w["score"] > 0]
        self.starts = [w["start"] for w in self.words]
        segments = json.loads(
            (video_dir / "segments_aligned" / "segments.json").read_text(encoding="utf-8")
        )
        self.spans = {s["index"]: (s["start_sec"], s["end_sec"]) for s in segments}

    def min_word_score(self, clip_index: int) -> float | None:
        span = self.spans.get(clip_index)
        if span is None:
            return None
        start, end = span
        lo = bisect_left(self.starts, start - 0.05)
        scores = [
            w["score"]
            for w in self.words[lo:]
            if w["start"] < end and w["end"] > start
        ]
        return min(scores) if scores else None


def clip_location(audio_path: Path) -> tuple[Path, int] | None:
    """output/<video>/segments_aligned/NNNNNN/audio.wav -> (video_dir, NNNNNN)."""
    seg_dir = audio_path.parent
    if seg_dir.parent.name != "segments_aligned":
        return None
    try:
        return seg_dir.parent.parent, int(seg_dir.name)
    except ValueError:
        return None


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--review-manifest",
        type=Path,
        default=root / "dataset_review.manifest.txt",
        help="Flagged-clip manifest written by asr_verify.py",
    )
    parser.add_argument(
        "--verified-manifest",
        type=Path,
        default=root / "dataset_asr_verified.manifest.txt",
        help="Verified manifest promoted clips are appended to",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=root / "arbitration_report.json",
        help="JSON report of every decision",
    )
    parser.add_argument(
        "--min-word-score",
        type=float,
        default=DEFAULT_MIN_WORD_SCORE,
        help="Every alignment word in the clip must score at least this",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be promoted without touching any manifest",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    details_path = args.review_manifest.with_suffix(".details.jsonl")
    for path in (args.review_manifest, details_path):
        if not path.is_file():
            print(f"ERROR: {path} not found — run asr_verify.py first", file=sys.stderr)
            return 1

    details: dict[str, dict] = {}
    for line in details_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            detail = json.loads(line)
            details[detail["audio_path"]] = detail

    alignments: dict[Path, VideoAlignment | None] = {}
    promoted: list = []
    remaining: list = []
    decisions: list[dict] = []

    for entry in iter_manifest(args.review_manifest):
        detail = details.get(str(entry.audio_path))
        location = clip_location(entry.audio_path)
        decision = {"audio_path": str(entry.audio_path), "promoted": False}

        if detail is None or location is None:
            decision["reason"] = "missing_details" if detail is None else "unrecognized_layout"
            remaining.append(entry)
            decisions.append(decision)
            continue

        video_dir, clip_index = location
        if video_dir not in alignments:
            try:
                alignments[video_dir] = VideoAlignment(video_dir)
            except (OSError, json.JSONDecodeError, KeyError) as exc:
                print(f"WARNING: cannot load alignment for {video_dir}: {exc}", file=sys.stderr)
                alignments[video_dir] = None
        alignment = alignments[video_dir]
        if alignment is None:
            decision["reason"] = "alignment_unavailable"
            remaining.append(entry)
            decisions.append(decision)
            continue

        min_score = alignment.min_word_score(clip_index)
        insertions = count_insertions(detail["subtitle"], detail["asr"])
        decision.update(
            cer=detail.get("cer"),
            min_word_score=round(min_score, 4) if min_score is not None else None,
            asr_insertions=insertions,
        )

        if min_score is None or min_score < args.min_word_score:
            decision["reason"] = "weak_alignment"
            remaining.append(entry)
        elif insertions > 0:
            decision["reason"] = "asr_heard_extra_words"
            remaining.append(entry)
        else:
            decision["promoted"] = True
            decision["reason"] = "alignment_and_asr_agree"
            promoted.append(entry)
        decisions.append(decision)

    print(
        f"flagged={len(promoted) + len(remaining)}  promoted={len(promoted)}"
        f"  still_pending={len(remaining)}"
    )

    args.report.write_text(
        json.dumps(
            {
                "min_word_score": args.min_word_score,
                "promoted": len(promoted),
                "still_pending": len(remaining),
                "dry_run": args.dry_run,
                "decisions": decisions,
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"report: {args.report.resolve()}")

    if args.dry_run:
        print("dry run — manifests untouched")
        return 0

    from filters.manifest import format_line

    with args.verified_manifest.open("a", encoding="utf-8") as handle:
        for entry in promoted:
            handle.write(format_line(entry) + "\n")

    remaining_paths = {str(e.audio_path) for e in remaining}
    with args.review_manifest.open("w", encoding="utf-8") as handle:
        for entry in remaining:
            handle.write(format_line(entry) + "\n")
    with details_path.open("w", encoding="utf-8") as handle:
        for audio_path, detail in details.items():
            if audio_path in remaining_paths:
                handle.write(json.dumps(detail, ensure_ascii=False) + "\n")

    print(f"verified manifest: {args.verified_manifest.resolve()} (+{len(promoted)})")
    print(f"review manifest  : {args.review_manifest.resolve()} ({len(remaining)} pending large-v3)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
