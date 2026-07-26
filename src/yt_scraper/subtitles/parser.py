"""Parse VTT / SRT subtitle files into normalized cues."""

from __future__ import annotations

import re

from ..models import SubtitleCue, SubtitleWord

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"^\d+$")
# Inline word-start timestamps in YouTube auto-captions:
#   स्पीकर्स<00:00:02.340><c> से</c><00:00:02.760><c> तीन</c>
_WORD_TS_RE = re.compile(r"<(\d{1,2}:\d{2}:\d{2}[.,]\d{3})>")
# Non-speech annotations: [संगीत], [Music], [Applause], [हंसी], ...
_ANNOTATION_RE = re.compile(r"\[[^\]]*\]")
# A word's caption can linger on screen long after it is spoken (e.g. the last
# word before a music break) — cap how much of that display time counts as speech.
_MAX_WORD_SEC = 1.5


def _strip_tags(raw: str) -> str:
    text = _TAG_RE.sub("", raw)
    text = (
        text.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&nbsp;", " ")
    )
    text = _ANNOTATION_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def _parse_timestamp(timestamp: str) -> float:
    normalized = timestamp.strip().replace(",", ".")
    parts = normalized.split(":")
    if len(parts) == 3:
        return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return float(parts[0]) * 60 + float(parts[1])
    return float(normalized)


def _iter_vtt_blocks(content: str):
    """Yield ``(start_sec, end_sec, text_lines)`` per cue.

    YouTube's rolling auto-caption format puts whitespace-only lines *inside* cue
    blocks (e.g. before the first cue's tagged line), so only a truly empty line
    ends a block — whitespace-only lines are skipped, not terminators.
    """
    lines = content.replace("\r", "").split("\n")
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        if "-->" not in line:
            i += 1
            continue

        head, _, tail = line.partition("-->")
        start_sec = _parse_timestamp(head.strip().split(" ")[0])
        end_sec = _parse_timestamp(tail.strip().split(" ")[0])

        i += 1
        text_lines: list[str] = []
        while i < n and lines[i] != "":
            raw = lines[i].strip()
            if raw and not raw.startswith("NOTE") and not _DIGITS_RE.match(raw):
                text_lines.append(raw)
            i += 1
        i += 1

        yield start_sec, end_sec, text_lines


def parse_vtt(content: str) -> list[SubtitleCue]:
    raw_cues: list[SubtitleCue] = []

    # YouTube auto-captions use a rolling format (line 1 = previous cue's tail
    # carried over as context, line 2 = the new words), so there we keep only the
    # last line to avoid repetition. Manual subs instead wrap a single utterance
    # across multiple display lines, all of which are real content — joining them
    # is required or every multi-line cue loses all but its final line. Word-timing
    # tags appear only in the rolling format, so they tell the two apart.
    rolling = has_word_timing(content)

    for start_sec, end_sec, text_lines in _iter_vtt_blocks(content):
        # Skip YouTube's tiny "flash" transition cues (< 200ms) — they only
        # repeat the previous line and add no new content.
        if end_sec - start_sec < 0.2:
            continue

        raw_line = text_lines[-1] if rolling and text_lines else " ".join(text_lines)
        text = _strip_tags(raw_line)

        if text and end_sec > start_sec:
            raw_cues.append(SubtitleCue(start_sec=start_sec, end_sec=end_sec, text=text))

    # Deduplicate: merge adjacent cues with identical text into one spanning cue.
    cues: list[SubtitleCue] = []
    for cue in raw_cues:
        prev = cues[-1] if cues else None
        if prev is not None and prev.text == cue.text:
            prev.end_sec = cue.end_sec
        else:
            cues.append(SubtitleCue(cue.start_sec, cue.end_sec, cue.text))

    return cues


def has_word_timing(content: str) -> bool:
    return _WORD_TS_RE.search(content) is not None


def parse_vtt_words(content: str) -> list[SubtitleWord]:
    """Extract the word-level timing stream from a YouTube auto-caption VTT.

    Cue start/end times are display times and unreliable for cutting audio; the
    inline ``<hh:mm:ss.mmm>`` tags mark actual word starts. A word's end is the
    next word's start, capped at its own cue's end so real speech pauses (where
    the cue ends early) are preserved as gaps.
    """
    raw: list[tuple[float, str, float]] = []  # (start_sec, text, cue_end_sec)

    for start_sec, end_sec, text_lines in _iter_vtt_blocks(content):
        # Same rolling-format rule as parse_vtt: the last line carries the new
        # words; earlier lines repeat the previous cue. Flash cues (<200ms) only
        # repeat text and their last line has no word tags — the tagless path
        # below would double-add them, so skip.
        if end_sec - start_sec < 0.2 or not text_lines:
            continue

        line = text_lines[-1]
        parts = _WORD_TS_RE.split(line)
        # parts alternate: text, timestamp, text, timestamp, ... starting with text.
        cursor = start_sec
        for j, part in enumerate(parts):
            if j % 2 == 1:
                cursor = _parse_timestamp(part)
                continue
            text = _strip_tags(part)
            if not text:
                continue
            for word in text.split(" "):
                if word:
                    raw.append((cursor, word, end_sec))

    words: list[SubtitleWord] = []
    for i, (start_sec, text, cue_end_sec) in enumerate(raw):
        next_start = raw[i + 1][0] if i + 1 < len(raw) else cue_end_sec
        end_sec = max(start_sec, min(next_start, cue_end_sec, start_sec + _MAX_WORD_SEC))
        words.append(SubtitleWord(start_sec=start_sec, end_sec=end_sec, text=text))

    return words


def parse_srt(content: str) -> list[SubtitleCue]:
    blocks = re.split(r"\n\s*\n", content.replace("\r", "").strip())
    cues: list[SubtitleCue] = []

    for block in blocks:
        lines = [line.strip() for line in block.split("\n")]
        timing_line = next((line for line in lines if "-->" in line), None)
        if timing_line is None:
            continue

        head, _, tail = timing_line.partition("-->")
        start_sec = _parse_timestamp(head.strip())
        end_sec = _parse_timestamp(tail.strip())
        text = _strip_tags(" ".join(lines[lines.index(timing_line) + 1 :]))

        if text and end_sec > start_sec:
            cues.append(SubtitleCue(start_sec=start_sec, end_sec=end_sec, text=text))

    return cues


def parse_subtitle_file(file_path: str, content: str) -> list[SubtitleCue]:
    if file_path.lower().endswith(".srt"):
        return parse_srt(content)
    return parse_vtt(content)


def cue_to_vtt(cue: SubtitleCue) -> str:
    def fmt(sec: float) -> str:
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        s = sec % 60
        return f"{h:02d}:{m:02d}:{s:06.3f}"

    return f"WEBVTT\n\n{fmt(cue.start_sec)} --> {fmt(cue.end_sec)}\n{cue.text}\n"
