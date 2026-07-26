"""Overlapped/multi-speaker detection with pyannote/segmentation-3.0.

The powerset model labels every ~17 ms frame as silence, one of up to three
speakers, or a two-speaker combination. Two independent drop signals per clip:

  * overlap_sec     — total time where two people speak simultaneously
  * max_speakers    — most distinct speakers active within one 10 s window
                      (catches interviewer→interviewee handoffs with no overlap)

Speaker identities are local to a window, so counts are taken per window and
maxed — never unioned across windows — to avoid double-counting one voice.

Replaces both the deprecated OverlappedSpeechDetection pipeline (removed in
pyannote.audio 4.x) and the ECAPA halves-cosine speaker-change heuristic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

WINDOW_SEC = 10.0  # segmentation-3.0 training chunk size
SAMPLE_RATE = 16_000
# A speaker must be active this long within a window to count as present.
MIN_SPEAKER_SEC = 0.5


@dataclass
class OverlapResult:
    overlap_sec: float
    overlap_ratio: float
    max_speakers: int


class OverlapGate:
    def __init__(self, hf_token: str, device: str = "cpu") -> None:
        import torch
        from pyannote.audio import Model
        from pyannote.audio.utils.powerset import Powerset

        self._torch = torch
        self.device = torch.device(device)
        self.model = (
            Model.from_pretrained("pyannote/segmentation-3.0", token=hf_token)
            .to(self.device)
            .eval()
        )
        specs = self.model.specifications
        powerset = Powerset(len(specs.classes), specs.powerset_max_classes)
        # mapping: (powerset_classes, speakers); row sum = speakers in that class
        self._mapping = powerset.mapping.to(self.device)

    def analyze(self, audio_path: Path) -> OverlapResult:
        import librosa

        torch = self._torch
        wave, _ = librosa.load(str(audio_path), sr=SAMPLE_RATE, mono=True)
        total_sec = len(wave) / SAMPLE_RATE
        window = int(WINDOW_SEC * SAMPLE_RATE)

        overlap_sec = 0.0
        max_speakers = 0
        with torch.inference_mode():
            for off in range(0, len(wave), window):
                chunk = wave[off : off + window]
                real_sec = len(chunk) / SAMPLE_RATE
                if real_sec < 0.1:
                    break
                padded = torch.zeros(1, 1, window)
                padded[0, 0, : len(chunk)] = torch.from_numpy(chunk)
                logits = self.model(padded.to(self.device))[0]  # (frames, powerset)
                frames = logits.shape[0]
                sec_per_frame = WINDOW_SEC / frames
                real_frames = min(frames, int(real_sec / sec_per_frame) + 1)

                # (frames, speakers) multilabel activation via the powerset argmax
                active = self._mapping[logits[:real_frames].argmax(dim=-1)]
                overlap_sec += float((active.sum(dim=-1) >= 2).sum()) * sec_per_frame
                speaker_secs = active.sum(dim=0) * sec_per_frame
                max_speakers = max(max_speakers, int((speaker_secs >= MIN_SPEAKER_SEC).sum()))

        return OverlapResult(
            overlap_sec=round(overlap_sec, 3),
            overlap_ratio=round(overlap_sec / total_sec, 4) if total_sec else 0.0,
            max_speakers=max_speakers,
        )
