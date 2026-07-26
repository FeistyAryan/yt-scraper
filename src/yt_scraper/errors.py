"""Structured exception hierarchy for the scraper.

Every error carries a ``context`` dict so callers (CLI, API, channel loop) can
surface actionable detail — the URL that failed, the yt-dlp stderr, etc.
"""

from __future__ import annotations

from typing import Any


class ScraperError(Exception):
    """Base error. Carries an arbitrary context dict alongside the message."""

    def __init__(self, message: str, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = context or {}


class DependencyError(ScraperError):
    """A required external binary (yt-dlp, ffmpeg) is missing or failed to run."""

    def __init__(self, binary: str, cause: Exception | None = None) -> None:
        super().__init__(f"{binary} is required but was not found or failed", {"binary": binary})
        self.binary = binary
        if cause is not None:
            self.__cause__ = cause


class DownloadError(ScraperError):
    """A yt-dlp download or metadata fetch failed."""


class SkipVideoError(ScraperError):
    """A video is unusable for the dataset (wrong language, no captions, …).

    Caught in the channel pipeline to skip and continue rather than halt the run.
    """


class NoSubtitlesError(SkipVideoError):
    """A video has no usable Hindi subtitles."""

    def __init__(self, video_id: str, url: str) -> None:
        super().__init__(
            "No manual (human-uploaded) Hindi subtitles — video skipped",
            {"video_id": video_id, "url": url},
        )
        self.video_id = video_id
        self.url = url


class WrongAudioLanguageError(SkipVideoError):
    """The best available audio track is not original Hindi.

    Dub tracks are rejected even when labeled Hindi: YouTube auto-dubs are
    synthetic voices, which must never enter TTS training data. Hindi captions
    on such videos are usually auto-translations of the original language.
    """

    def __init__(self, video_id: str, url: str, language: str, source: str) -> None:
        super().__init__(
            f"Audio track is '{language}' ({source}), not original Hindi — video skipped",
            {"video_id": video_id, "url": url, "language": language, "source": source},
        )
        self.video_id = video_id
        self.url = url
