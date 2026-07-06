"""Read and write pipe-delimited training manifests (one clip per line)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ManifestEntry:
    audio_path: Path
    transcript: str


def parse_line(line: str) -> ManifestEntry | None:
    """Parse `absolute/path/audio.wav|transcript text`. Split on first pipe only."""
    line = line.strip()
    if not line or line.startswith("#"):
        return None

    pipe = line.find("|")
    if pipe == -1:
        return None

    audio = line[:pipe].strip()
    text = line[pipe + 1 :].strip()
    if not audio or not text:
        return None

    return ManifestEntry(audio_path=Path(audio), transcript=text)


def format_line(entry: ManifestEntry) -> str:
    return f"{entry.audio_path.resolve()}|{entry.transcript}"


def iter_manifest(path: Path):
    """Stream manifest lines without loading the whole file into memory."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            entry = parse_line(line)
            if entry is not None:
                yield entry


def count_lines(path: Path) -> int:
    count = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if parse_line(line) is not None:
                count += 1
    return count
