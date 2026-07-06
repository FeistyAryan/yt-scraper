"""Writes and maintains the flat training manifest.

Format (one line per clip, pipe-delimited, absolute paths)::

    /abs/path/to/segments/000001/audio.wav|हिंदी वाक्य

TTS trainers loop a single list — they don't walk nested folders. The manifest is
the index bridging scraped output to the training loop.

Two modes:
  - ``append_segments()`` → after each video finishes (streaming, crash-safe)
  - ``rebuild()``         → regenerate from scratch by scanning the output tree
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from ..models import AudioSegment


class ManifestWriter:
    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest_path = Path(manifest_path).resolve()

    async def append_segments(self, segments: list[AudioSegment]) -> None:
        """Append one video's segments. Append (not rewrite) means a mid-channel
        crash still preserves everything written for previous videos."""
        if not segments:
            return

        lines = "\n".join(
            f"{Path(seg.audio_path).resolve()}|{seg.text.strip()}" for seg in segments
        )

        def _append() -> None:
            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            with self.manifest_path.open("a", encoding="utf-8") as handle:
                handle.write(lines + "\n")

        await asyncio.to_thread(_append)

    async def rebuild(self, output_dir: str | Path) -> int:
        """Rebuild the manifest from scratch by scanning all output folders.

        Use after manual edits or Python filters that delete bad segments.
        """

        def _rebuild() -> int:
            root = Path(output_dir)
            lines: list[str] = []

            for video_dir in sorted(root.iterdir()) if root.exists() else []:
                if not video_dir.is_dir():
                    continue
                segments_dir = video_dir / "segments"
                if not segments_dir.exists():
                    continue

                for seg_dir in sorted(segments_dir.iterdir()):
                    if not seg_dir.is_dir():
                        continue
                    audio_path = (seg_dir / "audio.wav").resolve()
                    transcript_path = seg_dir / "transcript.txt"
                    if not audio_path.exists() or not transcript_path.exists():
                        continue
                    text = transcript_path.read_text(encoding="utf-8").strip()
                    if text:
                        lines.append(f"{audio_path}|{text}")

            self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
            self.manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return len(lines)

        return await asyncio.to_thread(_rebuild)
