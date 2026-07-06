"""Verify clip transcripts using faster-whisper ASR.

Computes Character Error Rate (CER) between the Whisper output and the subtitle
transcript. High CER means the audio and subtitle don't agree — clip is dropped.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# CER helpers
# ---------------------------------------------------------------------------

def _levenshtein(a: str, b: str) -> int:
    """Standard DP edit distance (character-level)."""
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for ch_a in a:
        curr = [prev[0] + 1]
        for j, ch_b in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ch_a != ch_b)))
        prev = curr
    return prev[-1]


def _normalize(text: str) -> str:
    """NFC + lowercase + alphabetic chars only.

    Strips punctuation and digits so that subtitle punctuation style vs
    Whisper's punctuation style doesn't inflate CER artificially.
    isalpha() returns True for both Devanagari and Latin characters.
    """
    text = unicodedata.normalize("NFC", text)
    text = text.lower()
    text = "".join(ch for ch in text if ch.isalpha() or ch.isspace())
    return " ".join(text.split())


def compute_cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate: edit_distance(ref, hyp) / len(ref).

    Returns 1.0 when reference is empty (nothing to verify against).
    """
    ref = _normalize(reference)
    hyp = _normalize(hypothesis)
    if not ref:
        return 1.0
    return _levenshtein(ref, hyp) / len(ref)


# ---------------------------------------------------------------------------
# Filter class
# ---------------------------------------------------------------------------

@dataclass
class ASRResult:
    asr_transcript: str
    cer_score: float
    language_detected: str
    language_probability: float


class ASRFilter:
    """
    Loads faster-whisper once and reuses it across all clips.

    Language is pinned to Hindi so Whisper skips language detection on every
    clip — saves ~0.1s per clip, adds up over 90k rows.
    """

    def __init__(
        self,
        model_size: str = "medium",
        device: str = "cuda",
        compute_type: str | None = None,
    ):
        from faster_whisper import WhisperModel

        # float16 is safe on RTX 2050 (4 GB VRAM) and is the fastest option.
        # int8 on CPU trades a little accuracy for speed when no GPU is available.
        if compute_type is None:
            compute_type = "float16" if device == "cuda" else "int8"

        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def analyze(self, audio_path: Path, subtitle_transcript: str) -> ASRResult:
        """Transcribe one clip and return CER + language confidence."""
        segments, info = self.model.transcribe(
            str(audio_path),
            language="hi",    # pin to Hindi — skips per-clip language detection
            beam_size=5,
            vad_filter=True,  # ignore leading/trailing silence
        )
        # segments is a lazy generator — consume fully before anything else.
        asr_text = " ".join(seg.text.strip() for seg in segments).strip()

        return ASRResult(
            asr_transcript=asr_text,
            cer_score=compute_cer(subtitle_transcript, asr_text),
            language_detected=info.language,
            language_probability=info.language_probability,
        )

    def should_drop(
        self,
        audio_path: Path,
        subtitle_transcript: str,
        *,
        max_cer: float = 0.2,
        min_hindi_prob: float = 0.5,
    ) -> tuple[bool, ASRResult]:
        """Drop if CER exceeds max_cer or if Whisper isn't confident this is Hindi.

        The Hindi probability check catches silent clips and clips where the
        audio is actually in another language despite having Hindi subtitles.
        Note: language is pinned to 'hi' in transcribe(), so language_detected
        will almost always be 'hi' — this guard catches very low-confidence cases
        where Whisper's internal scorer still flags the audio as non-Hindi.
        """
        result = self.analyze(audio_path, subtitle_transcript)

        if result.language_detected != "hi" and result.language_probability < min_hindi_prob:
            return True, result

        return result.cer_score > max_cer, result
