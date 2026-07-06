"""Persists per-segment artifacts (audio path targets, transcript, caption)."""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..models import SubtitleCue, SubtitleWord
from ..storage.output_layout import OutputLayout
from ..subtitles.parser import (
    cue_to_vtt,
    has_word_timing,
    parse_subtitle_file,
    parse_vtt_words,
)


@dataclass(frozen=True)
class SegmentPaths:
    audio_path: str
    transcript_path: str
    caption_path: str


class SegmentWriter:
    def __init__(self, layout: OutputLayout) -> None:
        self.layout = layout

    async def copy_source_subtitle(self, video_id: str, source_subtitle_path: str) -> str:
        target = self.layout.source_dir(video_id) / "subtitles.vtt"
        await asyncio.to_thread(shutil.copyfile, source_subtitle_path, target)
        return str(target)

    async def write_segment_artifacts(
        self, video_id: str, cue: SubtitleCue, index: int
    ) -> SegmentPaths:
        seg_dir = self.layout.segment_dir(video_id, index)
        audio_path = seg_dir / "audio.wav"
        transcript_path = seg_dir / "transcript.txt"
        caption_path = seg_dir / "caption.vtt"

        def _write() -> None:
            seg_dir.mkdir(parents=True, exist_ok=True)
            transcript_path.write_text(f"{cue.text.strip()}\n", encoding="utf-8")
            caption_path.write_text(cue_to_vtt(cue), encoding="utf-8")

        await asyncio.to_thread(_write)
        return SegmentPaths(
            audio_path=str(audio_path),
            transcript_path=str(transcript_path),
            caption_path=str(caption_path),
        )

    async def read_subtitles(
        self, subtitle_path: str
    ) -> tuple[list[SubtitleCue], list[SubtitleWord] | None]:
        """Parse the subtitle file; ``words`` is set when the track carries
        word-level timing (YouTube auto-captions) and is the preferred source
        for cutting audio."""
        content = await asyncio.to_thread(Path(subtitle_path).read_text, "utf-8")
        cues = parse_subtitle_file(subtitle_path, content)
        words = None
        if not subtitle_path.lower().endswith(".srt") and has_word_timing(content):
            words = parse_vtt_words(content)
        return cues, words
