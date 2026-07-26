#!/usr/bin/env python3
"""
Clean dataset.manifest.txt — stage 1 (inaSpeechSegmenter) + stage 2 (pyannote
overlap gate) + stage 3 (ECAPA speaker checks).

Stage 1 partitions every clip into speech/music/noise/noEnergy and drops clips
that are not nearly pure speech. Stage 2 drops clips where two people speak
simultaneously or more than one distinct speaker is active
(pyannote/segmentation-3.0, needs HF_TOKEN). Stage 3 embeds each survivor with
ECAPA-TDNN, drops clips whose two halves disagree (speaker switch mid-clip),
then compares each clip against its video's centroid and drops voice outliers.

Writes kept clips to dataset_clean.manifest.txt (the input asr_verify.py
expects) plus a JSON report with per-drop details and similarity stats.

Usage:
  python clean_clips.py
  python clean_clips.py --device cuda --skip-speaker
  python clean_clips.py --min-speech-ratio 0.8 --min-centroid-similarity 0.4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from tqdm import tqdm

from filters.manifest import ManifestEntry, format_line, iter_manifest


@dataclass
class DropRecord:
    audio_path: str
    reason: str
    detail: dict


def video_key(entry: ManifestEntry) -> str:
    """Group clips by source video: output/<video_id>/<segments dir>/000001/audio.wav."""
    parts = entry.audio_path.parts
    for marker in ("segments", "segments_aligned"):
        if marker in parts:
            return str(Path(*parts[: parts.index(marker)]))
    return str(entry.audio_path.parent)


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
        description="Drop music/noise clips (inaSpeechSegmenter) and speaker outliers (ECAPA).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=root / "dataset.manifest.txt")
    parser.add_argument("--output", type=Path, default=root / "dataset_clean.manifest.txt")
    parser.add_argument("--report", type=Path, default=root / "clean_report.json")
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Both stages are light enough for CPU; keep the GPU free for whisper.",
    )
    parser.add_argument("--skip-segmenter", action="store_true", help="Skip stage 1 (ina)")
    parser.add_argument(
        "--skip-overlap", action="store_true", help="Skip stage 2 (pyannote overlap)"
    )
    parser.add_argument("--skip-speaker", action="store_true", help="Skip stage 3 (ECAPA)")
    parser.add_argument(
        "--max-overlap-sec",
        type=float,
        default=0.20,
        help="Drop if two people speak simultaneously for longer than this",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        default=1,
        help="Drop if more than this many distinct speakers are active in the clip",
    )
    parser.add_argument(
        "--min-speech-ratio",
        type=float,
        default=0.85,
        help="Drop if less than this fraction of the clip is classified as speech",
    )
    parser.add_argument(
        "--max-music-ratio",
        type=float,
        default=0.05,
        help="Drop if more than this fraction is classified as music",
    )
    parser.add_argument(
        "--max-noise-ratio",
        type=float,
        default=0.10,
        help="Drop if more than this fraction is classified as noise",
    )
    parser.add_argument(
        "--min-halves-similarity",
        type=float,
        default=0.40,
        help="Drop if the two halves of a clip embed with cosine below this "
        "(voice changes mid-clip)",
    )
    parser.add_argument(
        "--min-centroid-similarity",
        type=float,
        default=0.50,
        help="Drop if a clip's embedding is below this cosine vs its video's centroid "
        "(different voice than the video's dominant speaker)",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=3,
        help="Skip the centroid check for videos with fewer kept clips than this",
    )
    parser.add_argument("--max-drop-samples", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.input.is_file():
        print(f"ERROR: Input manifest not found: {args.input}", file=sys.stderr)
        sys.exit(1)
    if args.skip_segmenter and args.skip_overlap and args.skip_speaker:
        print("ERROR: All stages disabled — nothing to do.", file=sys.stderr)
        sys.exit(1)

    # Torch-family models (pyannote, speechbrain) MUST load before TensorFlow
    # (ina): importing transformers after TF segfaults on a protobuf/ABI clash.
    overlap_gate = None
    if not args.skip_overlap:
        import os

        hf_token = os.environ.get("HF_TOKEN")
        if not hf_token:
            print("ERROR: HF_TOKEN not set (needed for pyannote/segmentation-3.0).", file=sys.stderr)
            sys.exit(1)
        print("Loading pyannote/segmentation-3.0 overlap gate...")
        from filters.overlap_gate import OverlapGate

        overlap_gate = OverlapGate(hf_token=hf_token, device=args.device)

    speaker_filter = None
    if not args.skip_speaker:
        print("Loading ECAPA-TDNN speaker embedder...")
        from filters.speaker_filter import SpeakerFilter, cosine

        speaker_filter = SpeakerFilter(device=args.device)

    segment_filter = None
    if not args.skip_segmenter:
        print("Loading inaSpeechSegmenter...")
        from filters.speech_segment_filter import SpeechSegmentFilter

        segment_filter = SpeechSegmentFilter(device=args.device)

    stats: Counter = Counter()
    dropped_samples: list[dict] = []
    speech_ratios: list[float] = []
    overlap_secs: list[float] = []
    halves_sims: list[float] = []
    centroid_sims: list[float] = []

    def record_drop(record: DropRecord) -> None:
        stats["dropped"] += 1
        stats[f"dropped_{record.reason}"] += 1
        if len(dropped_samples) < args.max_drop_samples:
            dropped_samples.append(asdict(record))

    entries = list(iter_manifest(args.input))
    stats["total"] = len(entries)

    # Pass 1: per-clip checks. Embeddings are kept for the centroid pass
    # (192 floats per clip — fine even at 100k clips).
    kept: list[tuple[ManifestEntry, "object"]] = []  # (entry, embedding | None)
    for entry in tqdm(entries, desc="Stage 1-3a: content, overlap, halves", unit="clip"):
        if not entry.audio_path.is_file():
            record_drop(DropRecord(str(entry.audio_path), "missing_file", {}))
            continue

        try:
            if segment_filter is not None:
                drop, seg_result = segment_filter.should_drop(
                    entry.audio_path,
                    min_speech_ratio=args.min_speech_ratio,
                    max_music_ratio=args.max_music_ratio,
                    max_noise_ratio=args.max_noise_ratio,
                )
                speech_ratios.append(seg_result.speech_ratio)
                if drop:
                    record_drop(
                        DropRecord(
                            str(entry.audio_path),
                            "music_or_noise",
                            {
                                "speech_ratio": round(seg_result.speech_ratio, 4),
                                "music_ratio": round(seg_result.music_ratio, 4),
                                "noise_ratio": round(seg_result.noise_ratio, 4),
                                "no_energy_ratio": round(seg_result.no_energy_ratio, 4),
                                "segments": seg_result.segments,
                            },
                        )
                    )
                    continue

            if overlap_gate is not None:
                ov = overlap_gate.analyze(entry.audio_path)
                overlap_secs.append(ov.overlap_sec)
                if ov.overlap_sec > args.max_overlap_sec or ov.max_speakers > args.max_speakers:
                    record_drop(
                        DropRecord(
                            str(entry.audio_path),
                            "overlap_or_multi_speaker",
                            {
                                "overlap_sec": ov.overlap_sec,
                                "overlap_ratio": ov.overlap_ratio,
                                "max_speakers": ov.max_speakers,
                            },
                        )
                    )
                    continue

            embedding = None
            if speaker_filter is not None:
                spk_result = speaker_filter.analyze(entry.audio_path)
                embedding = spk_result.embedding
                if spk_result.halves_similarity is not None:
                    halves_sims.append(spk_result.halves_similarity)
                    if spk_result.halves_similarity < args.min_halves_similarity:
                        record_drop(
                            DropRecord(
                                str(entry.audio_path),
                                "speaker_change_within_clip",
                                {"halves_similarity": round(spk_result.halves_similarity, 4)},
                            )
                        )
                        continue
        except Exception as exc:
            record_drop(DropRecord(str(entry.audio_path), "error", {"error": str(exc)}))
            continue

        kept.append((entry, embedding))

    # Pass 2: per-video centroid outliers.
    if speaker_filter is not None:
        import numpy as np

        groups: dict[str, list[int]] = defaultdict(list)
        for idx, (entry, _emb) in enumerate(kept):
            groups[video_key(entry)].append(idx)

        outlier_indices: set[int] = set()
        for key, indices in tqdm(groups.items(), desc="Stage 2b: video centroids", unit="video"):
            if len(indices) < args.min_group_size:
                stats["centroid_check_skipped_small_group"] += len(indices)
                continue
            embeddings = [kept[i][1] for i in indices]
            centroid = np.mean(embeddings, axis=0)
            for i in indices:
                sim = cosine(kept[i][1], centroid)
                centroid_sims.append(sim)
                if sim < args.min_centroid_similarity:
                    outlier_indices.add(i)
                    record_drop(
                        DropRecord(
                            str(kept[i][0].audio_path),
                            "speaker_outlier_in_video",
                            {
                                "centroid_similarity": round(sim, 4),
                                "video": key,
                            },
                        )
                    )

        kept = [item for i, item in enumerate(kept) if i not in outlier_indices]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as out_handle:
        for entry, _emb in kept:
            out_handle.write(format_line(entry) + "\n")
    stats["kept"] = len(kept)

    report = {
        "cleaned_at": datetime.now(timezone.utc).isoformat(),
        "input": str(args.input.resolve()),
        "output": str(args.output.resolve()),
        "device": args.device,
        "thresholds": {
            "min_speech_ratio": args.min_speech_ratio,
            "max_music_ratio": args.max_music_ratio,
            "max_noise_ratio": args.max_noise_ratio,
            "max_overlap_sec": args.max_overlap_sec,
            "max_speakers": args.max_speakers,
            "min_halves_similarity": args.min_halves_similarity,
            "min_centroid_similarity": args.min_centroid_similarity,
            "min_group_size": args.min_group_size,
        },
        "stats": dict(stats),
        "distributions": {
            "speech_ratio": _summary(speech_ratios),
            "overlap_sec": _summary(overlap_secs),
            "halves_similarity": _summary(halves_sims),
            "centroid_similarity": _summary(centroid_sims),
        },
        "dropped_samples": dropped_samples,
    }

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(
        f"\nDone.  kept={stats['kept']}  dropped={stats['dropped']}"
        f"  (music/noise={stats.get('dropped_music_or_noise', 0)}"
        f"  overlap={stats.get('dropped_overlap_or_multi_speaker', 0)}"
        f"  speaker_change={stats.get('dropped_speaker_change_within_clip', 0)}"
        f"  speaker_outlier={stats.get('dropped_speaker_outlier_in_video', 0)}"
        f"  error={stats.get('dropped_error', 0)}"
        f"  missing={stats.get('dropped_missing_file', 0)})"
    )
    print(f"Clean manifest : {args.output.resolve()}")
    print(f"Report         : {args.report.resolve()}")


if __name__ == "__main__":
    main()
