"""Async adapter around yt-dlp. Keeps CLI flags and IO isolated from business logic."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import structlog

from ...config import Config
from ...errors import DownloadError
from ...models import AudioTrackInfo, ChannelVideo, SubtitleTrackInfo, VideoMetadata
from ...process.run_command import run_command
from .track_selector import (
    AudioTrackClassification,
    build_audio_format_selector,
    build_subtitle_lang_arg,
    classify_audio_track,
    select_best_subtitle_file,
)

_AUDIO_EXT_RE = re.compile(r"\.(m4a|webm|opus|mp3|wav|ogg)$", re.IGNORECASE)
_HINDI_RE = re.compile(r"^hi", re.IGNORECASE)


def _detail(error: Exception, attr: str) -> str:
    """Pull captured stderr/combined output off a ProcessError, else stringify."""
    return getattr(error, attr, None) or str(error)


class YtDlpClient:
    def __init__(self, config: Config, logger: structlog.stdlib.BoundLogger) -> None:
        self.config = config
        self.logger = logger
        self.binary = config.yt_dlp.binary

    def base_args(self) -> list[str]:
        """Shared yt-dlp flags applied to every invocation (anti-block + consistency)."""
        cfg = self.config.yt_dlp
        args = [
            "--no-progress",
            "--no-warnings",
            "--user-agent",
            cfg.user_agent,
            "--sleep-interval",
            str(cfg.sleep_interval_sec),
            "--max-sleep-interval",
            str(cfg.max_sleep_interval_sec),
            "--retries",
            "3",
            "--fragment-retries",
            "3",
        ]
        if cfg.proxy:
            args += ["--proxy", cfg.proxy]
        if cfg.extra_args:
            args += cfg.extra_args
        return args

    async def fetch_metadata(self, url: str) -> VideoMetadata:
        try:
            result = await run_command(
                self.binary,
                [*self.base_args(), "--dump-single-json", "--no-playlist", url],
            )
        except Exception as error:
            raise DownloadError(
                "Failed to fetch video metadata",
                {"url": url, "stderr": _detail(error, "stderr")},
            ) from error

        data = json.loads(result.stdout)

        # Derive subtitle language codes from this single JSON fetch — avoids a
        # separate --list-subs round-trip.
        manual_langs = list((data.get("subtitles") or {}).keys())
        auto_langs = list((data.get("automatic_captions") or {}).keys())
        subtitle_langs = list(dict.fromkeys([*manual_langs, *auto_langs]))

        return VideoMetadata(
            id=data["id"],
            title=data["title"],
            url=data.get("webpage_url") or url,
            channel=data.get("channel"),
            channel_id=data.get("channel_id"),
            duration_sec=data.get("duration"),
            subtitle_langs=subtitle_langs,
            manual_subtitle_langs=manual_langs,
        )

    async def list_channel_videos(self, channel_url: str) -> list[ChannelVideo]:
        try:
            result = await run_command(
                self.binary,
                [
                    *self.base_args(),
                    "--flat-playlist",
                    "--print",
                    "%(id)s\t%(title)s\t%(webpage_url)s",
                    channel_url,
                ],
            )
        except Exception as error:
            raise DownloadError(
                "Failed to list channel videos",
                {"channel_url": channel_url, "stderr": _detail(error, "stderr")},
            ) from error

        videos: list[ChannelVideo] = []
        for line in result.stdout.split("\n"):
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            video_id, title, video_url = parts[0], parts[1], parts[2]
            if video_id and video_url:
                videos.append(ChannelVideo(id=video_id, title=title, url=video_url))
        return videos

    async def probe_selected_format(self, url: str, fmt: str) -> dict[str, Any] | None:
        result = await run_command(
            self.binary,
            [*self.base_args(), "--no-playlist", "-J", "-f", fmt, url],
        )
        data = json.loads(result.stdout)

        if isinstance(data.get("format"), dict):
            return data["format"]
        requested = data.get("requested_formats")
        if requested and requested[0]:
            return requested[0]
        if data.get("format_id"):
            return {
                "format_id": data.get("format_id"),
                "language": data.get("language"),
                "format_note": data.get("format_note"),
                "ext": data.get("ext"),
            }
        return None

    async def probe_audio_track(self, url: str) -> AudioTrackClassification:
        """Classify the audio track the format selector would pick, without downloading."""
        fmt = build_audio_format_selector(
            self.config.audio_track.preferred_langs,
            self.config.audio_track.prefer_dub,
        )
        try:
            selected_format = await self.probe_selected_format(url, fmt)
        except Exception as error:
            raise DownloadError(
                "Could not resolve an audio format for this video",
                {"url": url, "format": fmt, "stderr": _detail(error, "stderr")},
            ) from error
        return classify_audio_track(selected_format, self.config.audio_track.preferred_langs)

    async def download_audio(
        self, url: str, work_dir: str, track: AudioTrackClassification | None = None
    ) -> AudioTrackInfo:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)

        output_template = str(work / "%(id)s.%(ext)s")
        fmt = build_audio_format_selector(
            self.config.audio_track.preferred_langs,
            self.config.audio_track.prefer_dub,
        )

        if track is None:
            track = await self.probe_audio_track(url)
        self.logger.info("Downloading audio via yt-dlp", url=url, format=fmt, track=track)

        try:
            await run_command(
                self.binary,
                [
                    *self.base_args(),
                    "--no-playlist",
                    "-f",
                    fmt,
                    "-x",
                    "--audio-format",
                    "best",
                    "-o",
                    output_template,
                    url,
                ],
            )
        except Exception as error:
            raise DownloadError(
                "Audio download failed",
                {"url": url, "stderr": _detail(error, "combined")},
            ) from error

        audio_file = next((p for p in work.iterdir() if _AUDIO_EXT_RE.search(p.name)), None)
        if audio_file is None:
            raise DownloadError(
                "Audio file missing after yt-dlp download",
                {"url": url, "work_dir": work_dir},
            )

        return AudioTrackInfo(
            language=track.language,
            source=track.source,
            file_path=str(audio_file),
        )

    async def download_subtitles(self, url: str, work_dir: str) -> SubtitleTrackInfo:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)

        sub_langs = build_subtitle_lang_arg(self.config.subtitles.preferred_langs)
        output_template = str(work / "%(id)s")

        try:
            await run_command(
                self.binary,
                [
                    *self.base_args(),
                    "--no-playlist",
                    "--skip-download",
                    "--write-subs",
                    "--sub-langs",
                    sub_langs,
                    "--convert-subs",
                    "vtt",
                    "-o",
                    output_template,
                    url,
                ],
            )
        except Exception as error:
            raise DownloadError(
                "Subtitle download failed",
                {"url": url, "stderr": _detail(error, "combined")},
            ) from error

        vtt_files = [str(p) for p in work.iterdir() if p.name.endswith(".vtt")]
        selected = select_best_subtitle_file(
            vtt_files,
            self.config.subtitles.preferred_langs,
            self.config.subtitles.prefer_manual,
        )
        if selected is None:
            raise DownloadError(
                "No manual Hindi subtitles found",
                {"url": url, "work_dir": work_dir},
            )

        return SubtitleTrackInfo(
            language=selected.language,
            kind=selected.kind,
            file_path=selected.file_path,
        )
