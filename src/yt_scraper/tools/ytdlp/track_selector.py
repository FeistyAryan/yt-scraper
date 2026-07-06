"""Pure helpers for building yt-dlp format strings and ranking downloaded tracks.

No IO — kept separate from the client so the selection logic is trivially testable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...models import AudioSource, SubtitleKind


@dataclass(frozen=True)
class AudioTrackClassification:
    language: str
    source: AudioSource


@dataclass(frozen=True)
class SubtitleSelection:
    file_path: str
    language: str
    kind: SubtitleKind


def build_audio_format_selector(preferred_langs: list[str], prefer_dub: bool) -> str:
    """Build a yt-dlp ``-f`` selector string, most-preferred first.

    ``prefer_dub`` is accepted for interface parity but not used here — dub tracks
    are detected after selection in ``classify_audio_track`` via format_note.
    """
    selectors: list[str] = []
    for lang in preferred_langs:
        selectors.append(f"bestaudio[language={lang}]")
        # Combined audio+video stream — common when there's no separate audio track.
        selectors.append(f"b[language={lang}]")

    _ = prefer_dub  # intentionally unused (see docstring)

    selectors += [
        "bestaudio[language^=hi]",
        "bestaudio",
        "b[language^=hi]",
        "b",
        "best",
    ]

    # Dedupe while preserving order.
    return "/".join(dict.fromkeys(selectors))


def build_subtitle_lang_arg(preferred_langs: list[str]) -> str:
    return ",".join(preferred_langs)


def detect_subtitle_kind(file_name: str) -> SubtitleKind:
    lower = file_name.lower()
    if ".auto." in lower or "-auto." in lower or lower.endswith(".auto.vtt"):
        return "auto"
    return "manual"


def detect_subtitle_language(file_name: str) -> str | None:
    match = re.search(r"\.([a-z]{2}(?:-[a-z]{2})?)(?:[.\-]|$)", file_name, re.IGNORECASE)
    return match.group(1) if match else None


def classify_audio_track(
    fmt: dict[str, Any] | None, preferred_langs: list[str]
) -> AudioTrackClassification:
    """Classify the selected format as dub vs original and report its real language.

    ``preferred_langs`` is accepted for interface parity but not used.
    """
    _ = preferred_langs
    language = fmt.get("language") if isinstance(fmt, dict) else None
    if not isinstance(language, str):
        language = "unknown"

    note = fmt.get("format_note") if isinstance(fmt, dict) else None
    note = note.lower() if isinstance(note, str) else ""

    source: AudioSource = "dub" if "dub" in note else "original"
    return AudioTrackClassification(language=language, source=source)


def select_best_subtitle_file(
    file_paths: list[str], preferred_langs: list[str], prefer_manual: bool
) -> SubtitleSelection | None:
    """Pick the best subtitle file: preferred language first, then manual/auto bias."""
    ranked: list[tuple[float, SubtitleSelection]] = []

    for file_path in file_paths:
        base = Path(file_path).name
        language = detect_subtitle_language(base)
        if not language:
            continue

        lang_index = next(
            (i for i, lang in enumerate(preferred_langs) if lang.lower() == language.lower()),
            -1,
        )
        if lang_index == -1:
            continue

        kind = detect_subtitle_kind(base)
        kind_score = 0 if kind == "manual" else 1
        manual_bias = kind_score if prefer_manual else 1 - kind_score
        score = lang_index * 10 + manual_bias

        ranked.append((score, SubtitleSelection(file_path=file_path, language=language, kind=kind)))

    if not ranked:
        return None

    ranked.sort(key=lambda pair: pair[0])
    return ranked[0][1]
