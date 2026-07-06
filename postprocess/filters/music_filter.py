"""Detect background music and non-speech content via PANNs AudioSet tagging."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

# PANNs expects 32 kHz; clips are 24 kHz mono from the scraper.
PANN_SAMPLE_RATE = 32_000

# AudioSet label names used by panns_inference (index lookup at runtime).
MUSIC_LABELS = {
    "Music",
    "Musical instrument",
    "Background music",
    "Theme music",
    "Soundtrack music",
    "Jingle (music)",
}
NON_SPEECH_LABELS = {
    "Music",
    "Musical instrument",
    "Background music",
    "Theme music",
    "Soundtrack music",
    "Jingle (music)",
    "Singing",
    "Choir",
    "Yodeling",
    "Humming",
    "Whistling",
    "Applause",
    "Crowd",
    "Cheering",
    "Laughter",
    "Guitar",
    "Piano",
    "Drum",
    "Percussion",
}


@dataclass
class MusicResult:
    music_score: float
    speech_score: float
    non_speech_score: float
    top_labels: list[tuple[str, float]]

    @property
    def has_music_or_noise(self) -> bool:
        return self.non_speech_score > 0 or self.music_score > 0


class MusicFilter:
    """
    Uses PANNs (Pretrained Audio Neural Networks) to score music vs speech.

    Conservative for TTS: if the model thinks there is meaningful music or
    non-speech content beyond speech, we discard the clip entirely.
    """

    def __init__(self, device: str = "cpu"):
        from panns_inference import AudioTagging, labels

        self.device = device
        self.labels = labels
        self.model = AudioTagging(checkpoint_path=None, device=device)

        self._music_indices = [i for i, name in enumerate(labels) if name in MUSIC_LABELS]
        self._non_speech_indices = [
            i for i, name in enumerate(labels) if name in NON_SPEECH_LABELS
        ]
        self._speech_index = labels.index("Speech") if "Speech" in labels else None

    def _load_audio(self, audio_path: Path) -> np.ndarray:
        audio, _ = librosa.load(audio_path, sr=PANN_SAMPLE_RATE, mono=True)
        if audio.size == 0:
            raise ValueError(f"Empty audio file: {audio_path}")
        return audio.astype(np.float32)

    def analyze(self, audio_path: Path) -> MusicResult:
        audio = self._load_audio(audio_path)
        clipwise_output, _ = self.model.inference(audio[None, :])

        scores = clipwise_output[0]

        music_score = float(np.max(scores[self._music_indices])) if self._music_indices else 0.0
        non_speech_score = (
            float(np.max(scores[self._non_speech_indices])) if self._non_speech_indices else 0.0
        )
        speech_score = float(scores[self._speech_index]) if self._speech_index is not None else 0.0

        top_indices = np.argsort(scores)[::-1][:5]
        top_labels = [(self.labels[i], float(scores[i])) for i in top_indices]

        return MusicResult(
            music_score=music_score,
            speech_score=speech_score,
            non_speech_score=non_speech_score,
            top_labels=top_labels,
        )

    def should_drop(
        self,
        audio_path: Path,
        *,
        max_music_score: float = 0.15,
        min_speech_score: float = 0.35,
        max_non_speech_score: float = 0.25,
    ) -> tuple[bool, MusicResult]:
        """
        Drop if music/non-speech scores are too high or speech score is too low.

        Thresholds are intentionally strict — any meaningful music = discard.
        Tune with --max-music-score on real samples from your channels.
        """
        result = self.analyze(audio_path)

        if result.music_score >= max_music_score:
            return True, result
        if result.non_speech_score >= max_non_speech_score:
            return True, result
        if result.speech_score < min_speech_score:
            return True, result

        return False, result
