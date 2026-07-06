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


class NoSubtitlesError(ScraperError):
    """A video has no usable Hindi subtitles.

    Caught in the channel pipeline to skip and continue rather than halt the run.
    """

    def __init__(self, video_id: str, url: str) -> None:
        super().__init__(
            "No Hindi subtitles available — video skipped",
            {"video_id": video_id, "url": url},
        )
        self.video_id = video_id
        self.url = url
