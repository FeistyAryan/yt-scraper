"""Measure the timing shift between YouTube caption word timestamps and real speech.

Runs faster-whisper (word timestamps) over a scraped video's source audio, aligns
the recognized words to the caption words, and reports the distribution of
``asr_start - caption_start`` per matched word. The median is the value to set as
``SegmentConfig.timing_offset_sec`` in the scraper (a positive value means speech
happens *after* the caption timestamp; segment cuts are shifted by this amount).

Usage (from repo root, postprocess venv):
    postprocess/.venv/bin/python postprocess/calibrate_offset.py output/<video_id>
    ... --model small --device cpu

Word-for-word ASR accuracy doesn't matter — only enough exact token matches to
anchor the time axis (typically 30–60% of words match, hundreds of anchors).
"""

from __future__ import annotations

import argparse
import re
import statistics
import sys
from difflib import SequenceMatcher
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from yt_scraper.subtitles.parser import parse_vtt_words  # noqa: E402

_PUNCT_RE = re.compile(r"[^\wऀ-ॿ]+", re.UNICODE)


def normalize(token: str) -> str:
    return _PUNCT_RE.sub("", token).lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", help="output/<video_id> directory of a scraped video")
    parser.add_argument("--model", default="small", help="faster-whisper model size")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--language", default="hi")
    parser.add_argument(
        "--min-run",
        type=int,
        default=2,
        help="only count anchors inside runs of >= N consecutively matched words "
        "(guards against common short words matching the wrong occurrence)",
    )
    args = parser.parse_args()

    video_dir = Path(args.video_dir)
    audio_path = video_dir / "source" / "audio.wav"
    vtt_path = video_dir / "source" / "subtitles.vtt"
    if not audio_path.exists() or not vtt_path.exists():
        sys.exit(f"missing {audio_path} or {vtt_path}")

    caption_words = parse_vtt_words(vtt_path.read_text(encoding="utf-8"))
    if not caption_words:
        sys.exit("no word-level timing in subtitles.vtt (manual track?) — nothing to calibrate")

    from faster_whisper import WhisperModel

    print(f"loading faster-whisper {args.model} on {args.device} ...")
    model = WhisperModel(args.model, device=args.device, compute_type="int8")

    print(f"transcribing {audio_path} ...")
    segments, _info = model.transcribe(
        str(audio_path), language=args.language, word_timestamps=True, vad_filter=False
    )
    asr_words = [(w.start, normalize(w.word)) for seg in segments for w in seg.words]
    asr_words = [(t, w) for t, w in asr_words if w]

    cap_tokens = [normalize(w.text) for w in caption_words]
    asr_tokens = [w for _, w in asr_words]
    matcher = SequenceMatcher(a=cap_tokens, b=asr_tokens, autojunk=False)

    deltas: list[tuple[float, float, str]] = []  # (caption_start, delta, token)
    for block in matcher.get_matching_blocks():
        if block.size < args.min_run:
            continue
        for k in range(block.size):
            cap = caption_words[block.a + k]
            asr_start = asr_words[block.b + k][0]
            deltas.append((cap.start_sec, asr_start - cap.start_sec, cap.text))

    if len(deltas) < 10:
        sys.exit(f"only {len(deltas)} matched words — not enough anchors to calibrate")

    values = [d for _, d, _ in deltas]
    med = statistics.median(values)
    mean = statistics.fmean(values)
    stdev = statistics.stdev(values)

    print(f"\ncaption words: {len(caption_words)}  asr words: {len(asr_words)}  "
          f"matched anchors: {len(deltas)}")
    print(f"delta = asr_start - caption_start (positive: speech AFTER caption timestamp)")
    print(f"  median: {med:+.3f}s   mean: {mean:+.3f}s   stdev: {stdev:.3f}s")

    # Drift check: median per quarter of the video — is the shift constant?
    deltas.sort(key=lambda d: d[0])
    q = max(1, len(deltas) // 4)
    print("  by position in video:")
    for qi in range(0, len(deltas), q):
        part = [d for _, d, _ in deltas[qi : qi + q]]
        t0, t1 = deltas[qi][0], deltas[min(qi + q, len(deltas)) - 1][0]
        print(f"    {t0:6.1f}s–{t1:6.1f}s : median {statistics.median(part):+.3f}s  (n={len(part)})")

    print(f"\n=> suggested SegmentConfig.timing_offset_sec = {med:+.2f}")


if __name__ == "__main__":
    main()
