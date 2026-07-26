"""Speaker consistency checks via ECAPA-TDNN embeddings (SpeechBrain).

Two checks built on the same embedding model:
  1. Intra-clip: embed each half of a clip and compare — a low cosine similarity
     means the voice changes mid-clip (speaker switch, phone call, interview cut).
  2. Per-video: compare each clip's embedding against the video's centroid — a
     low similarity flags clips whose voice differs from the video's dominant
     speaker (guest lines, ad reads, intro voice-overs).

The centroid grouping itself lives in clean_clips.py; this module provides the
embeddings and the cosine helper.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np

ECAPA_SAMPLE_RATE = 16_000
DEFAULT_MODEL_SOURCE = "speechbrain/spkrec-ecapa-voxceleb"
# Each half must be at least this long for the intra-clip check to mean anything.
_MIN_HALF_SEC = 1.0


@dataclass
class SpeakerResult:
    embedding: np.ndarray  # L2-normalized full-clip embedding
    halves_similarity: float | None  # None when the clip is too short to split


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


class SpeakerFilter:
    """
    ECAPA-TDNN speaker embedder. Model weights (~80 MB) download once to
    ``savedir`` on first use; runs fine on CPU (~0.1x real time).
    """

    def __init__(self, device: str = "cpu", savedir: Path | None = None):
        import torch

        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:  # older speechbrain
            from speechbrain.pretrained import EncoderClassifier

        self._torch = torch
        self.device = device
        savedir = savedir or Path(__file__).resolve().parent.parent / ".models" / "ecapa"
        self.model = EncoderClassifier.from_hparams(
            source=DEFAULT_MODEL_SOURCE,
            savedir=str(savedir),
            run_opts={"device": device},
        )

    def _embed(self, audio: np.ndarray) -> np.ndarray:
        wav = self._torch.from_numpy(audio).unsqueeze(0)
        with self._torch.no_grad():
            emb = self.model.encode_batch(wav).squeeze().cpu().numpy()
        norm = np.linalg.norm(emb)
        return emb / norm if norm > 0 else emb

    def analyze(self, audio_path: Path) -> SpeakerResult:
        audio, _ = librosa.load(audio_path, sr=ECAPA_SAMPLE_RATE, mono=True)
        if audio.size == 0:
            raise ValueError(f"Empty audio file: {audio_path}")

        embedding = self._embed(audio)

        halves_similarity: float | None = None
        half = audio.size // 2
        if half >= int(_MIN_HALF_SEC * ECAPA_SAMPLE_RATE):
            first = self._embed(audio[:half])
            second = self._embed(audio[half:])
            halves_similarity = cosine(first, second)

        return SpeakerResult(embedding=embedding, halves_similarity=halves_similarity)
