"""Groups subtitle cues into training segments between min/max duration bounds."""

from __future__ import annotations

import re

from ..config import SegmentConfig
from ..models import SubtitleCue, SubtitleWord

# Split on sentence boundaries (Latin + Devanagari danda).
_SENTENCE_RE = re.compile(r"(?<=[.!?।])\s+")


class SubtitleChunker:
    def __init__(self, bounds: SegmentConfig) -> None:
        self.min_duration_sec = bounds.min_duration_sec
        self.max_duration_sec = bounds.max_duration_sec
        self.start_pad_sec = bounds.boundary_start_pad_sec
        self.tail_pad_sec = bounds.boundary_tail_pad_sec
        self.timing_offset_sec = bounds.timing_offset_sec

    def chunk_words(self, words: list[SubtitleWord]) -> list[SubtitleCue]:
        """Chunk a word-timed stream (YouTube auto-captions) into segments.

        Cuts are placed *between* words, preferring the largest inter-word pause
        that keeps the segment inside the duration bounds, so boundaries land in
        silence instead of mid-word. Cue-based chunking can't do this — cue
        start/end are display times and words straddle them.
        """
        offset = self.timing_offset_sec
        words = [
            SubtitleWord(w.start_sec + offset, w.end_sec + offset, w.text.strip())
            for w in words
            if w.text.strip()
        ]

        segments: list[SubtitleCue] = []
        prev_cut = 0.0
        i = 0
        n = len(words)
        while i < n:
            seg_start = max(words[i].start_sec - self.start_pad_sec, prev_cut, 0.0)

            # Scan forward for cut candidates; keep the one with the largest
            # pause after it (>= keeps the latest among ties, packing more in).
            best_j = None
            best_gap = -1.0
            j = i
            while j < n:
                cut = self._cut_after(words, j)
                duration = cut - seg_start
                if duration > self.max_duration_sec:
                    break
                if duration >= self.min_duration_sec:
                    gap = self._gap_after(words, j)
                    if gap >= best_gap:
                        best_gap = gap
                        best_j = j
                j += 1

            if best_j is None:
                # No cut in [min, max] starting here: either the tail is too
                # short (j == n) or one word/pause jump overshoots max. Drop the
                # unusable words and continue after them.
                if j >= n:
                    break
                i = max(j, i + 1)
                continue

            cut = self._cut_after(words, best_j)
            segments.append(
                SubtitleCue(
                    start_sec=seg_start,
                    end_sec=cut,
                    text=" ".join(w.text for w in words[i : best_j + 1]),
                )
            )
            prev_cut = cut
            i = best_j + 1

        return segments

    def _gap_after(self, words: list[SubtitleWord], j: int) -> float:
        if j + 1 >= len(words):
            return float("inf")  # end of stream — always a safe cut
        return max(0.0, words[j + 1].start_sec - words[j].end_sec)

    def _cut_after(self, words: list[SubtitleWord], j: int) -> float:
        word_end = max(words[j].end_sec, words[j].start_sec)
        if j + 1 >= len(words):
            return word_end + self.tail_pad_sec
        # Take up to tail_pad of the following pause, but never reach into the
        # next word's start margin.
        cut = min(word_end + self.tail_pad_sec, words[j + 1].start_sec - self.start_pad_sec)
        return max(cut, word_end)

    def chunk(self, cues: list[SubtitleCue]) -> list[SubtitleCue]:
        normalized = [
            SubtitleCue(cue.start_sec, cue.end_sec, cue.text.strip())
            for cue in cues
            if cue.text.strip() and cue.end_sec > cue.start_sec
        ]

        expanded: list[SubtitleCue] = []
        for cue in normalized:
            expanded.extend(self._split_long_cue(cue))

        merged: list[SubtitleCue] = []
        buffer: SubtitleCue | None = None

        for cue in expanded:
            if buffer is None:
                buffer = SubtitleCue(cue.start_sec, cue.end_sec, cue.text)
                continue

            candidate = SubtitleCue(
                start_sec=buffer.start_sec,
                end_sec=cue.end_sec,
                text=f"{buffer.text} {cue.text}".strip(),
            )
            if candidate.end_sec - candidate.start_sec <= self.max_duration_sec:
                buffer = candidate
                continue

            merged.extend(self._finalize_buffer(buffer))
            buffer = SubtitleCue(cue.start_sec, cue.end_sec, cue.text)

        if buffer is not None:
            merged.extend(self._finalize_buffer(buffer))

        return [seg for seg in merged if seg.end_sec - seg.start_sec >= self.min_duration_sec]

    def _split_long_cue(self, cue: SubtitleCue) -> list[SubtitleCue]:
        duration = cue.end_sec - cue.start_sec
        if duration <= self.max_duration_sec:
            return [cue]

        parts = self._split_text(cue.text)
        if len(parts) <= 1:
            # Can't sentence-split. Time-splitting would emit multiple chunks with
            # identical text but different audio boundaries — wrong for TTS training.
            # Drop the cue rather than corrupt the dataset.
            return []

        total_chars = sum(len(part) for part in parts)
        chunks: list[SubtitleCue] = []
        cursor = cue.start_sec

        for i, part in enumerate(parts):
            ratio = len(part) / total_chars
            remaining = cue.end_sec - cursor
            is_last = i == len(parts) - 1
            slice_duration = remaining if is_last else min(self.max_duration_sec, remaining * ratio)
            chunks.append(SubtitleCue(cursor, cursor + slice_duration, part))
            cursor += slice_duration

        result: list[SubtitleCue] = []
        for part in chunks:
            if part.end_sec - part.start_sec > self.max_duration_sec:
                result.extend(self._split_by_time(part))
            else:
                result.append(part)
        return result

    def _split_by_time(self, cue: SubtitleCue) -> list[SubtitleCue]:
        parts: list[SubtitleCue] = []
        cursor = cue.start_sec
        while cursor < cue.end_sec:
            end_sec = min(cursor + self.max_duration_sec, cue.end_sec)
            parts.append(SubtitleCue(cursor, end_sec, cue.text))
            cursor = end_sec
        return parts

    def _finalize_buffer(self, buffer: SubtitleCue) -> list[SubtitleCue]:
        if buffer.end_sec - buffer.start_sec >= self.min_duration_sec:
            return [buffer]
        return []

    def _split_text(self, text: str) -> list[str]:
        return [part.strip() for part in _SENTENCE_RE.split(text) if part.strip()]
