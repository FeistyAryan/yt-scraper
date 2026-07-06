"""Detect overlapping speech with pyannote overlapped-speech-detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import torch
from pyannote.audio import Pipeline


@dataclass
class OverlapResult:
    has_overlap: bool
    overlap_seconds: float
    clip_seconds: float

    @property
    def overlap_ratio(self) -> float:
        if self.clip_seconds <= 0:
            return 0.0
        return self.overlap_seconds / self.clip_seconds


def _load_overlap_pipeline(hf_token: str) -> Pipeline:
    try:
        return Pipeline.from_pretrained(
            "pyannote/overlapped-speech-detection",
            token=hf_token,
        )
    except TypeError:
        # pyannote.audio < 3.1
        return Pipeline.from_pretrained(
            "pyannote/overlapped-speech-detection",
            use_auth_token=hf_token,
        )


class OverlapFilter:
    """
    Loads pyannote/overlapped-speech-detection once and reuses it for every clip.

    Requires a Hugging Face token with access to pyannote models:
    https://huggingface.co/pyannote/overlapped-speech-detection
    """

    def __init__(self, hf_token: str, device: str = "cpu"):
        self.device = torch.device(device)
        self.pipeline = _load_overlap_pipeline(hf_token)
        self.pipeline.to(self.device)

    def analyze(self, audio_path: Path) -> OverlapResult:
        clip_seconds = float(librosa.get_duration(path=str(audio_path)))
        output = self.pipeline(str(audio_path))

        overlap_seconds = 0.0
        for segment, _track, _label in output.itertracks(yield_label=True):
            overlap_seconds += segment.end - segment.start

        return OverlapResult(
            has_overlap=overlap_seconds > 0,
            overlap_seconds=overlap_seconds,
            clip_seconds=clip_seconds,
        )

    def should_drop(
        self,
        audio_path: Path,
        *,
        min_overlap_ms: float = 10,
    ) -> tuple[bool, OverlapResult]:
        """
        Drop if overlapping speech exceeds min_overlap_ms.

        Default is 10ms — just above pyannote's numerical noise floor (~1–5ms
        on clean single-speaker audio) so we don't false-drop clean clips,
        but any real vocal overlap is caught and discarded.

        For TTS: even a fraction of a second of a second voice teaches the model
        that speech comes with background voices.
        """
        result = self.analyze(audio_path)
        min_overlap_sec = min_overlap_ms / 1000.0
        return result.overlap_seconds >= min_overlap_sec, result
