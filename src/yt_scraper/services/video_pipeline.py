"""Core single-video scrape pipeline, shared by direct-URL and channel modes."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path

import structlog

from ..config import Config
from ..errors import NoSubtitlesError, WrongAudioLanguageError
from ..models import AudioSegment, AudioTrackInfo, VideoScrapeResult
from ..storage.output_layout import OutputLayout
from ..tools.ffmpeg.client import FfmpegClient
from ..tools.ytdlp.client import YtDlpClient
from .segment_writer import SegmentWriter
from .subtitle_chunker import SubtitleChunker


class VideoPipeline:
    def __init__(
        self,
        *,
        config: Config,
        logger: structlog.stdlib.BoundLogger,
        yt_dlp: YtDlpClient,
        ffmpeg: FfmpegClient,
        layout: OutputLayout,
        segment_writer: SegmentWriter,
        chunker: SubtitleChunker,
    ) -> None:
        self.config = config
        self.logger = logger
        self.yt_dlp = yt_dlp
        self.ffmpeg = ffmpeg
        self.layout = layout
        self.segment_writer = segment_writer
        self.chunker = chunker

    async def run(self, url: str, work_dir: str) -> VideoScrapeResult:
        """Scrape one video. Raises NoSubtitlesError when there are no manual
        Hindi subs — the caller (channel mode) should skip, not abort."""
        metadata = await self.yt_dlp.fetch_metadata(url)
        self.logger.info("Processing video", video_id=metadata.id, title=metadata.title)

        # Subtitle langs come from the metadata fetch — no extra round-trip.
        # Manual (human-uploaded) Hindi subs only: auto-captions are ASR output
        # and would poison TTS training text.
        has_hindi_subs = any(
            lang.lower().startswith("hi") for lang in metadata.manual_subtitle_langs
        )
        if not has_hindi_subs:
            raise NoSubtitlesError(metadata.id, url)

        # Probe the audio track before downloading anything. Non-Hindi originals
        # mean the Hindi subs are translations (human or auto) of other-language
        # speech; dub tracks (even "hi") are usually YouTube auto-dubs —
        # synthetic voices that must never enter TTS training data. "unknown" (untagged single-track videos) passes and
        # is caught downstream by the alignment/ASR language gates.
        probed_track = await self.yt_dlp.probe_audio_track(url)
        wrong_language = (
            probed_track.language != "unknown"
            and not probed_track.language.lower().startswith("hi")
        )
        if probed_track.source == "dub" or wrong_language:
            raise WrongAudioLanguageError(
                metadata.id, url, probed_track.language, probed_track.source
            )

        await self.layout.ensure_video_dirs(metadata.id)

        work = Path(work_dir)
        # Audio + subtitle downloads are independent; run them concurrently.
        audio_track, subtitle_track = await asyncio.gather(
            self.yt_dlp.download_audio(url, str(work / "audio"), track=probed_track),
            self.yt_dlp.download_subtitles(url, str(work / "subs")),
        )

        normalized_audio_path = self.layout.source_dir(metadata.id) / "audio.wav"
        await self.ffmpeg.convert_to_training_wav(
            audio_track.file_path, str(normalized_audio_path)
        )

        source_subtitle_path = await self.segment_writer.copy_source_subtitle(
            metadata.id, subtitle_track.file_path
        )

        cues, words = await self.segment_writer.read_subtitles(source_subtitle_path)
        if words:
            # Word-level timing (auto-captions) cuts at real word boundaries;
            # cue times are display times and clip words at segment edges.
            chunks = self.chunker.chunk_words(words)
            if subtitle_track.kind != "auto":
                # Only YouTube's ASR tracks carry word timing — filename-based
                # detection can't see this, so correct the label here.
                subtitle_track.kind = "auto"
        else:
            chunks = self.chunker.chunk(cues)

        if not chunks:
            self.logger.warning(
                "No subtitle chunks met duration constraints", video_id=metadata.id
            )

        segments: list[AudioSegment] = []
        for index, cue in enumerate(chunks, start=1):
            duration_sec = cue.end_sec - cue.start_sec
            paths = await self.segment_writer.write_segment_artifacts(metadata.id, cue, index)

            await self.ffmpeg.extract_segment(
                str(normalized_audio_path), paths.audio_path, cue.start_sec, duration_sec
            )

            segments.append(
                AudioSegment(
                    id=f"{metadata.id}_{index:06d}",
                    index=index,
                    start_sec=cue.start_sec,
                    end_sec=cue.end_sec,
                    duration_sec=duration_sec,
                    text=cue.text,
                    audio_path=paths.audio_path,
                    transcript_path=paths.transcript_path,
                    caption_path=paths.caption_path,
                )
            )

        await self._write_video_manifest(
            metadata=metadata,
            audio_track=audio_track,
            subtitle_track=subtitle_track,
            normalized_audio_path=normalized_audio_path,
            source_subtitle_path=source_subtitle_path,
            segments=segments,
        )

        output_dir = self.layout.video_dir(metadata.id)
        self.logger.info(
            "Video scrape complete",
            video_id=metadata.id,
            segment_count=len(segments),
            output_dir=str(output_dir),
        )

        return VideoScrapeResult(
            video=metadata,
            audio=AudioTrackInfo(
                language=audio_track.language,
                source=audio_track.source,
                file_path=str(normalized_audio_path),
            ),
            subtitle=subtitle_track,
            segments=segments,
            output_dir=str(output_dir),
        )

    async def _write_video_manifest(
        self,
        *,
        metadata,
        audio_track,
        subtitle_track,
        normalized_audio_path: Path,
        source_subtitle_path: str,
        segments: list[AudioSegment],
    ) -> None:
        audio_info = audio_track.model_dump()
        audio_info.update(
            file_path=str(normalized_audio_path),
            sample_rate=self.config.audio.sample_rate,
            channels=self.config.audio.channels,
        )

        subtitle_info = subtitle_track.model_dump()
        subtitle_info["source_path"] = source_subtitle_path

        manifest_segments = []
        for seg in segments:
            entry = seg.model_dump()
            for path_field in ("audio_path", "transcript_path", "caption_path"):
                entry.pop(path_field, None)
            entry.update(
                audio_file="audio.wav",
                transcript_file="transcript.txt",
                caption_file="caption.vtt",
            )
            manifest_segments.append(entry)

        video_manifest = {
            "schema_version": 1,
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "video": metadata.model_dump(),
            "audio": audio_info,
            "subtitle": subtitle_info,
            "segment_policy": self.config.segments.model_dump(),
            "segments": manifest_segments,
        }

        await self.layout.write_metadata(metadata.id, video_manifest)
