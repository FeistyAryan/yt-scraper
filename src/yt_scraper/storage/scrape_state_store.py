"""Tracks which video IDs have been scraped, for crash-safe channel resumes.

Backed by a set (O(1) membership) + dicts for reasons, persisted as JSON. Keyed
by video ID, never by list position, so resuming after a crash never
re-downloads anything that already succeeded.

File format::

    {
      "completed": ["id1", "id2"],
      "skipped":   {"id3": "No Hindi subtitles available"},
      "failed":    {"id4": "Download failed"}
    }
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any


class ScrapeStateStore:
    def __init__(self, file_path: str | Path) -> None:
        self.file_path = Path(file_path)
        self.completed: set[str] = set()
        self.skipped: dict[str, str] = {}
        self.failed: dict[str, str] = {}

    async def load(self) -> None:
        """Load existing state from disk. Safe to call when the file is absent."""
        if not self.file_path.exists():
            return
        raw = await asyncio.to_thread(self.file_path.read_text, "utf-8")
        data = json.loads(raw)
        self.completed = set(data.get("completed", []))
        self.skipped = dict(data.get("skipped", {}))
        self.failed = dict(data.get("failed", {}))

    async def save(self) -> None:
        """Persist current state to disk (called after every status change)."""
        data = {
            "completed": sorted(self.completed),
            "skipped": self.skipped,
            "failed": self.failed,
        }
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"

        def _write() -> None:
            self.file_path.parent.mkdir(parents=True, exist_ok=True)
            self.file_path.write_text(text, encoding="utf-8")

        await asyncio.to_thread(_write)

    def is_done(self, video_id: str) -> bool:
        return video_id in self.completed or video_id in self.skipped

    async def mark_completed(self, video_id: str) -> None:
        self.failed.pop(video_id, None)
        self.completed.add(video_id)
        await self.save()

    async def mark_skipped(self, video_id: str, reason: str) -> None:
        self.skipped[video_id] = reason
        await self.save()

    async def mark_failed(self, video_id: str, message: str) -> None:
        self.failed[video_id] = message
        await self.save()

    def summary(self) -> dict[str, Any]:
        return {
            "completed": len(self.completed),
            "skipped": len(self.skipped),
            "failed": len(self.failed),
            "failed_ids": dict(self.failed),
        }
