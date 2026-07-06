"""Audio normalization adapter — mono 24 kHz PCM WAV for TTS training."""

from __future__ import annotations

from pathlib import Path

from ...config import Config
from ...process.run_command import run_command


class FfmpegClient:
    def __init__(self, config: Config) -> None:
        self.binary = config.ffmpeg.binary
        self.sample_rate = config.audio.sample_rate
        self.channels = config.audio.channels

    async def convert_to_training_wav(self, input_path: str, output_path: str) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        await run_command(
            self.binary,
            [
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                input_path,
                "-ac",
                str(self.channels),
                "-ar",
                str(self.sample_rate),
                "-c:a",
                "pcm_s16le",
                output_path,
            ],
        )

    async def extract_segment(
        self, input_path: str, output_path: str, start_sec: float, duration_sec: float
    ) -> None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # 5ms fade-in + 5ms fade-out on every clip. ffmpeg cuts at arbitrary sample
        # positions — without fading, the abrupt start/end is a click/pop. 5ms is
        # inaudible to humans but eliminates the boundary artifact so the TTS model
        # never learns it.
        fade_duration = 0.005
        fade_out_start = max(0.0, duration_sec - fade_duration)
        audio_filter = (
            f"afade=t=in:st=0:d={fade_duration},"
            f"afade=t=out:st={fade_out_start:.4f}:d={fade_duration}"
        )

        await run_command(
            self.binary,
            [
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                f"{start_sec:.3f}",
                "-i",
                input_path,
                "-t",
                f"{duration_sec:.3f}",
                "-af",
                audio_filter,
                "-ac",
                str(self.channels),
                "-ar",
                str(self.sample_rate),
                "-c:a",
                "pcm_s16le",
                output_path,
            ],
        )
