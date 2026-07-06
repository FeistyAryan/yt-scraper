"""Enumerates channel videos and delegates each to the VideoPipeline.

Responsibilities:
  - Skip already-completed/​skipped video IDs (via ScrapeStateStore)
  - Distinguish "no Hindi subs" skips from real failures
  - Append successful segments to the training manifest after each video
  - Randomized delay between videos
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import structlog

from ..delay import RandomDelayStrategy
from ..errors import NoSubtitlesError, ScraperError
from ..models import ChannelVideo
from ..storage.manifest_writer import ManifestWriter
from ..storage.scrape_state_store import ScrapeStateStore
from .video_pipeline import VideoPipeline

# Progress callback invoked once per video (used by the API to update job state).
ProgressCallback = Callable[[dict[str, Any]], None]


class ChannelPipeline:
    def __init__(
        self,
        *,
        logger: structlog.stdlib.BoundLogger,
        yt_dlp,
        video_pipeline: VideoPipeline,
        delay_strategy: RandomDelayStrategy,
        state_store: ScrapeStateStore,
        manifest_writer: ManifestWriter,
        create_temp_dir: Callable[[], Awaitable[str]],
        cleanup_dir: Callable[[str], Awaitable[None]],
    ) -> None:
        self.logger = logger
        self.yt_dlp = yt_dlp
        self.video_pipeline = video_pipeline
        self.delay_strategy = delay_strategy
        self.state_store = state_store
        self.manifest_writer = manifest_writer
        self.create_temp_dir = create_temp_dir
        self.cleanup_dir = cleanup_dir

    async def run(
        self,
        channel_url: str,
        *,
        limit: int | None = None,
        dry_run: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        videos = await self.yt_dlp.list_channel_videos(channel_url)
        limited = videos[:limit] if limit else videos

        self.logger.info(
            "Channel scrape started",
            channel_url=channel_url,
            total_videos=len(videos),
            processing=len(limited),
        )

        if dry_run:
            return {"total_videos": len(videos), "queued": limited, "results": []}

        results = []
        already_done = 0
        skipped = 0
        failures: list[dict[str, Any]] = []

        for i, entry in enumerate(limited):
            # O(1) lookup — skip videos we've already finished (by ID, not position).
            if self.state_store.is_done(entry.id):
                already_done += 1
                self.logger.debug("Already processed — skipping", video_id=entry.id)
                self._report(on_progress, i, limited, entry, "already_done",
                             len(results), skipped, len(failures), already_done)
                continue

            work_dir = await self.create_temp_dir()
            status = "failed"
            try:
                self.logger.info(
                    "Channel item", index=i + 1, total=len(limited), video_id=entry.id
                )
                result = await self.video_pipeline.run(entry.url, work_dir)
                await self.state_store.mark_completed(entry.id)
                await self.manifest_writer.append_segments(result.segments)
                results.append(result)
                status = "completed"
            except NoSubtitlesError as error:
                skipped += 1
                status = "skipped"
                await self.state_store.mark_skipped(entry.id, error.message)
                self.logger.warning("Skipped — no Hindi subtitles", video_id=entry.id)
            except Exception as error:  # noqa: BLE001 — any failure is recorded, not fatal
                message = str(error)
                stderr = error.context.get("stderr") if isinstance(error, ScraperError) else None
                failure: dict[str, Any] = {
                    "video_id": entry.id,
                    "url": entry.url,
                    "error": message,
                }
                if stderr:
                    failure["stderr"] = str(stderr)[:500]
                failures.append(failure)
                await self.state_store.mark_failed(entry.id, message)
                self.logger.error(
                    "Video failed — will retry on next run", video_id=entry.id, err=message
                )
            finally:
                await self.cleanup_dir(work_dir)

            self._report(on_progress, i, limited, entry, status,
                         len(results), skipped, len(failures), already_done)

            if i < len(limited) - 1:
                delay_ms = self.delay_strategy.next_delay_ms()
                self.logger.info("Waiting before next video", delay_ms=delay_ms)
                await self.delay_strategy.sleep(delay_ms)

        return {
            "total_videos": len(videos),
            "processed": len(limited),
            "already_done": already_done,
            "succeeded": len(results),
            "skipped": skipped,
            "failed": len(failures),
            "failures": failures,
            "state": self.state_store.summary(),
        }

    @staticmethod
    def _report(
        on_progress: ProgressCallback | None,
        index: int,
        limited: list[ChannelVideo],
        entry: ChannelVideo,
        status: str,
        succeeded: int,
        skipped: int,
        failed: int,
        already_done: int,
    ) -> None:
        if on_progress is None:
            return
        on_progress(
            {
                "index": index + 1,
                "total": len(limited),
                "video_id": entry.id,
                "status": status,
                "succeeded": succeeded,
                "skipped": skipped,
                "failed": failed,
                "already_done": already_done,
            }
        )
