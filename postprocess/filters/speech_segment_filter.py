"""Segment audio into speech/music/noise via inaSpeechSegmenter.

Unlike label-denylist tagging (PANNs), ina classifies *every* moment of the clip
into exactly one of: speech, music, noise, noEnergy. Anything that is not speech
lowers the speech ratio — no label list to maintain, nothing slips through
unnamed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Keep TensorFlow quiet before it gets imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass
class SpeechSegmentResult:
    speech_ratio: float
    music_ratio: float
    noise_ratio: float
    no_energy_ratio: float
    clip_seconds: float
    segments: list[tuple[str, float, float]]  # (label, start_sec, end_sec)


class SpeechSegmentFilter:
    """
    Uses inaSpeechSegmenter (CNN, TensorFlow) to partition a clip by content type.

    For TTS we want clips that are essentially all speech: any music bed, jingle,
    or noise floor loud enough to be classified as such is grounds to discard.
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._configure_tensorflow(device)

        from inaSpeechSegmenter import Segmenter

        # detect_gender=False keeps labels as plain 'speech' (vs male/female)
        # and skips a second model pass we don't need.
        self.segmenter = Segmenter(detect_gender=False)

    @staticmethod
    def _configure_tensorflow(device: str) -> None:
        # Scope GPU visibility inside TF only — CUDA_VISIBLE_DEVICES would also
        # blind torch (whisper/ECAPA) in the same process.
        import tensorflow as tf

        if device == "cpu":
            tf.config.set_visible_devices([], "GPU")
            return
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)

    def analyze(self, audio_path: Path) -> SpeechSegmentResult:
        segmentation = self.segmenter(str(audio_path))
        if not segmentation:
            raise ValueError(f"inaSpeechSegmenter returned no segments: {audio_path}")

        durations: dict[str, float] = {}
        clip_seconds = 0.0
        segments: list[tuple[str, float, float]] = []
        for label, start, end in segmentation:
            durations[label] = durations.get(label, 0.0) + (end - start)
            clip_seconds = max(clip_seconds, end)
            segments.append((label, round(float(start), 3), round(float(end), 3)))

        if clip_seconds <= 0:
            raise ValueError(f"Zero-length segmentation: {audio_path}")

        def ratio(label: str) -> float:
            return durations.get(label, 0.0) / clip_seconds

        return SpeechSegmentResult(
            speech_ratio=ratio("speech"),
            music_ratio=ratio("music"),
            noise_ratio=ratio("noise"),
            no_energy_ratio=ratio("noEnergy"),
            clip_seconds=clip_seconds,
            segments=segments,
        )

    def should_drop(
        self,
        audio_path: Path,
        *,
        min_speech_ratio: float = 0.85,
        max_music_ratio: float = 0.05,
        max_noise_ratio: float = 0.10,
    ) -> tuple[bool, SpeechSegmentResult]:
        """
        Drop unless the clip is nearly pure speech.

        min_speech_ratio is not 1.0 because leading/trailing pauses inside the
        clip legitimately classify as noEnergy.
        """
        result = self.analyze(audio_path)

        if result.music_ratio > max_music_ratio:
            return True, result
        if result.noise_ratio > max_noise_ratio:
            return True, result
        if result.speech_ratio < min_speech_ratio:
            return True, result

        return False, result
