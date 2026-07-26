"""Shared data contracts.

Pydantic models are used for anything that gets serialized (metadata.json, API
responses). ``SubtitleCue`` is a plain dataclass — it's an internal, mutable
value object used in hot parsing/chunking loops, so it stays lightweight.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

SubtitleKind = Literal["manual", "auto"]
AudioSource = Literal["dub", "original"]


class VideoMetadata(BaseModel):
    id: str
    title: str
    url: str
    channel: str | None = None
    channel_id: str | None = None
    duration_sec: float | None = None
    # All available subtitle language codes (manual + auto), derived from the
    # single metadata fetch so no extra --list-subs call is needed.
    subtitle_langs: list[str] = []
    # Human-uploaded tracks only (yt-dlp "subtitles", not "automatic_captions").
    manual_subtitle_langs: list[str] = []


class ChannelVideo(BaseModel):
    """A single entry from a channel/playlist listing (flat, pre-download)."""

    id: str
    title: str
    url: str


class SubtitleTrackInfo(BaseModel):
    language: str
    kind: SubtitleKind
    file_path: str


class AudioTrackInfo(BaseModel):
    language: str
    source: AudioSource
    file_path: str


@dataclass
class SubtitleCue:
    """A single subtitle span. Mutable — parser merges adjacent duplicates in place."""

    start_sec: float
    end_sec: float
    text: str


@dataclass
class SubtitleWord:
    """A single word from a YouTube auto-caption track with word-level timing.

    ``end_sec`` is derived (next word's start, capped at the owning cue's end) —
    YouTube only marks word starts.
    """

    start_sec: float
    end_sec: float
    text: str


class AudioSegment(BaseModel):
    id: str
    index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    text: str
    audio_path: str
    transcript_path: str
    caption_path: str


class VideoScrapeResult(BaseModel):
    video: VideoMetadata
    audio: AudioTrackInfo
    subtitle: SubtitleTrackInfo
    segments: list[AudioSegment]
    output_dir: str
