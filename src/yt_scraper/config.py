"""Application configuration.

Layering mirrors the original JS: hard-coded defaults, overridden by a small set
of environment variables (loaded from .env), then optionally overridden by
caller-supplied values (e.g. CLI flags) via a deep merge.
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)


class AudioConfig(BaseModel):
    # 48 kHz through the whole pipeline: DeepFilterNet3 is native 48 kHz, and
    # every earlier gate resamples down internally anyway. The final 24 kHz
    # for TTS training happens in postprocess/finalize_clips.py, never before.
    sample_rate: int = 48_000
    channels: int = 1


class SegmentConfig(BaseModel):
    min_duration_sec: float = 3
    max_duration_sec: float = 8
    # Word-timed (auto-caption) boundary tuning. Caption timestamps jitter around
    # real speech by a few hundred ms, so cuts get a margin on each side.
    boundary_start_pad_sec: float = 0.10  # start this much before the first word's timestamp
    boundary_tail_pad_sec: float = 0.40  # keep this much after the last word (when a pause allows)
    # Uniform shift applied to all caption timestamps. YouTube's auto-caption word
    # tags run slightly late vs real speech, so cuts at next-word tags capture that
    # word's spoken onset; -0.2 was calibrated by ASR on scraped clips
    # (postprocess/calibrate_offset.py measures this per video).
    timing_offset_sec: float = -0.20


class SubtitleConfig(BaseModel):
    preferred_langs: list[str] = Field(default_factory=lambda: ["hi", "hi-IN"])
    prefer_manual: bool = True


class AudioTrackConfig(BaseModel):
    preferred_langs: list[str] = Field(default_factory=lambda: ["hi", "hi-IN"])
    prefer_dub: bool = True


class DelayConfig(BaseModel):
    enabled: bool = True
    min_ms: int = 2_000
    max_ms: int = 10_000


class YtDlpConfig(BaseModel):
    binary: str = "yt-dlp"
    user_agent: str = DEFAULT_USER_AGENT
    sleep_interval_sec: int = 1
    max_sleep_interval_sec: int = 5
    proxy: str | None = None
    # Extra yt-dlp CLI flags appended to every call, e.g. ["--cookies", "cookies.txt"].
    extra_args: list[str] = Field(default_factory=list)


class FfmpegConfig(BaseModel):
    binary: str = "ffmpeg"


class Config(BaseModel):
    output_dir: str = "./output"
    audio: AudioConfig = Field(default_factory=AudioConfig)
    segments: SegmentConfig = Field(default_factory=SegmentConfig)
    subtitles: SubtitleConfig = Field(default_factory=SubtitleConfig)
    audio_track: AudioTrackConfig = Field(default_factory=AudioTrackConfig)
    delay: DelayConfig = Field(default_factory=DelayConfig)
    yt_dlp: YtDlpConfig = Field(default_factory=YtDlpConfig)
    ffmpeg: FfmpegConfig = Field(default_factory=FfmpegConfig)


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``patch`` into ``base`` (dicts merged, everything else replaced)."""
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def _env_overrides() -> dict[str, Any]:
    """Environment-variable overrides, matching the original JS mapping."""
    overrides: dict[str, Any] = {}
    if os.environ.get("OUTPUT_DIR"):
        overrides["output_dir"] = os.environ["OUTPUT_DIR"]
    if os.environ.get("DELAY_MIN_MS"):
        overrides.setdefault("delay", {})["min_ms"] = int(os.environ["DELAY_MIN_MS"])
    if os.environ.get("DELAY_MAX_MS"):
        overrides.setdefault("delay", {})["max_ms"] = int(os.environ["DELAY_MAX_MS"])
    if os.environ.get("PROXY_URL"):
        overrides.setdefault("yt_dlp", {})["proxy"] = os.environ["PROXY_URL"]
    return overrides


def load_config(overrides: dict[str, Any] | None = None) -> Config:
    """Build the effective config: defaults → env vars → caller overrides."""
    load_dotenv()

    merged = Config().model_dump()
    merged = _deep_merge(merged, _env_overrides())
    if overrides:
        merged = _deep_merge(merged, overrides)

    return Config.model_validate(merged)
