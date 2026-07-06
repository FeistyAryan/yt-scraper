"""Hierarchical on-disk layout for scraped training data."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any


def _mkdirp(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


class OutputLayout:
    def __init__(self, root_dir: str) -> None:
        self.root_dir = Path(root_dir)

    def video_dir(self, video_id: str) -> Path:
        return self.root_dir / video_id

    def segments_dir(self, video_id: str) -> Path:
        return self.video_dir(video_id) / "segments"

    def source_dir(self, video_id: str) -> Path:
        return self.video_dir(video_id) / "source"

    def segment_dir(self, video_id: str, index: int) -> Path:
        return self.segments_dir(video_id) / f"{index:06d}"

    def metadata_path(self, video_id: str) -> Path:
        return self.video_dir(video_id) / "metadata.json"

    async def ensure_video_dirs(self, video_id: str) -> None:
        await asyncio.to_thread(_mkdirp, self.source_dir(video_id))
        await asyncio.to_thread(_mkdirp, self.segments_dir(video_id))

    async def write_metadata(self, video_id: str, metadata: dict[str, Any]) -> None:
        await self.ensure_video_dirs(video_id)
        text = json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
        await asyncio.to_thread(self.metadata_path(video_id).write_text, text, "utf-8")
