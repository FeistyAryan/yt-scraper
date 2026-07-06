"""Composition root — wires all dependencies together.

Both the CLI and the FastAPI app build a Container and then call into the same
service objects, so business logic lives in exactly one place.
"""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog

from .config import Config, load_config
from .delay import RandomDelayStrategy
from .logging_config import configure_logging, get_logger
from .process.run_command import assert_binary_exists
from .services.channel_pipeline import ChannelPipeline
from .services.segment_writer import SegmentWriter
from .services.subtitle_chunker import SubtitleChunker
from .services.video_pipeline import VideoPipeline
from .storage.manifest_writer import ManifestWriter
from .storage.output_layout import OutputLayout
from .storage.scrape_state_store import ScrapeStateStore
from .tools.ffmpeg.client import FfmpegClient
from .tools.ytdlp.client import YtDlpClient


async def _create_temp_dir() -> str:
    return await asyncio.to_thread(tempfile.mkdtemp, prefix="yt-scraper-")


async def _cleanup_dir(path: str) -> None:
    await asyncio.to_thread(shutil.rmtree, path, ignore_errors=True)


@dataclass
class Container:
    config: Config
    logger: structlog.stdlib.BoundLogger
    video_pipeline: VideoPipeline
    channel_pipeline: ChannelPipeline
    manifest_writer: ManifestWriter
    state_store: ScrapeStateStore
    create_temp_dir: Any
    cleanup_dir: Any


async def build_container(overrides: dict[str, Any] | None = None) -> Container:
    configure_logging()
    config = load_config(overrides)
    logger = get_logger("yt_scraper")

    # Fail fast if required binaries are missing.
    await assert_binary_exists(config.yt_dlp.binary)
    await assert_binary_exists(config.ffmpeg.binary)

    yt_dlp = YtDlpClient(config, logger)
    ffmpeg = FfmpegClient(config)
    layout = OutputLayout(config.output_dir)
    segment_writer = SegmentWriter(layout)
    chunker = SubtitleChunker(config.segments)
    delay_strategy = RandomDelayStrategy(config.delay)

    # State file + manifest live next to output/ so they survive across runs.
    sibling = Path(config.output_dir).resolve().parent
    state_store = ScrapeStateStore(sibling / "scrape_state.json")
    await state_store.load()

    manifest_writer = ManifestWriter(sibling / "dataset.manifest.txt")

    video_pipeline = VideoPipeline(
        config=config,
        logger=logger,
        yt_dlp=yt_dlp,
        ffmpeg=ffmpeg,
        layout=layout,
        segment_writer=segment_writer,
        chunker=chunker,
    )

    channel_pipeline = ChannelPipeline(
        logger=logger,
        yt_dlp=yt_dlp,
        video_pipeline=video_pipeline,
        delay_strategy=delay_strategy,
        state_store=state_store,
        manifest_writer=manifest_writer,
        create_temp_dir=_create_temp_dir,
        cleanup_dir=_cleanup_dir,
    )

    return Container(
        config=config,
        logger=logger,
        video_pipeline=video_pipeline,
        channel_pipeline=channel_pipeline,
        manifest_writer=manifest_writer,
        state_store=state_store,
        create_temp_dir=_create_temp_dir,
        cleanup_dir=_cleanup_dir,
    )
