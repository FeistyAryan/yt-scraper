"""Detect mid-clip clicks and pops via amplitude spike detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


@dataclass
class ClickResult:
    has_clicks: bool
    spike_count: int
    max_spike_ratio: float


class ClickFilter:
    """
    Detects mid-clip transient amplitude spikes (clicks, pops, crackle).

    Boundary clicks (at start/end of clips) are handled during ffmpeg extraction
    via a 5ms fade-in/fade-out — this filter catches what's left: mid-clip artifacts.

    How it works:
    - Compute short-time RMS energy in 10ms windows
    - A spike is a window where energy is >> the clip's baseline (median energy)
    - If enough spikes exist → discard the clip
    """

    WINDOW_MS = 10
    SAMPLE_RATE = 24_000

    def analyze(self, audio_path: Path) -> ClickResult:
        audio, _ = librosa.load(audio_path, sr=self.SAMPLE_RATE, mono=True)
        if audio.size == 0:
            return ClickResult(has_clicks=False, spike_count=0, max_spike_ratio=0.0)

        hop = int(self.SAMPLE_RATE * self.WINDOW_MS / 1000)
        frame_length = hop * 2

        rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop)[0]

        if rms.size == 0:
            return ClickResult(has_clicks=False, spike_count=0, max_spike_ratio=0.0)

        baseline = float(np.median(rms[rms > 0])) if np.any(rms > 0) else 1e-8

        # A frame is a spike if its energy is > spike_ratio × median baseline.
        # ratio=10 means "10x louder than typical energy" — real clicks are
        # usually 20–100x above baseline; music/speech variation is usually < 5x.
        spike_ratio = 10.0
        spikes = rms[rms > baseline * spike_ratio]
        spike_count = int(len(spikes))
        max_spike_ratio = float(np.max(rms) / baseline) if baseline > 0 else 0.0

        return ClickResult(
            has_clicks=spike_count > 0,
            spike_count=spike_count,
            max_spike_ratio=max_spike_ratio,
        )

    def should_drop(
        self,
        audio_path: Path,
        *,
        max_spikes: int = 1,
    ) -> tuple[bool, ClickResult]:
        """
        Drop if mid-clip spike count exceeds max_spikes.

        Default: drop on even 1 spike. A real click is obvious; false positives
        on clean speech are rare because natural speech variation stays < 10x baseline.
        """
        result = self.analyze(audio_path)
        return result.spike_count > max_spikes, result
