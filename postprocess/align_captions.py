"""Stage 2: force-align caption text to audio, then re-chunk on true word timings.

YouTube caption timestamps (cue times *and* word tags) drift vs real speech —
non-uniformly, up to ~7 s near music. This stage discards all caption timing
and keeps only the caption *text*: Meta's MMS_FA aligner (via torchaudio)
anchors every word to the audio itself, yielding per-word start/end plus a 0–1
confidence score. Chunks are then cut between words with the scraper's
pause-preferring chunker, with the old constant `timing_offset_sec` hack zeroed
(aligner timestamps need no offset).

Long audio is aligned in ~2-minute blocks: forced alignment costs
O(audio_frames × transcript_tokens), which explodes on hour-long podcasts.
Caption cue times are used ONLY as coarse block anchors (±BLOCK_SLACK_SEC
absorbs their drift); within a block the aligner sees real audio.

Per-word scores double as a wrong-text detector: if the caption doesn't match
the audio (wrong language, garbage auto-captions), scores collapse file-wide
and the video is rejected before any GPU is spent downstream.

Usage:
    .venv/bin/python align_captions.py ../output/3o_FmhDojig [--device cuda]

Outputs (inside the video dir):
    source/alignment.json      per-word timings + scores + summary stats
    segments_aligned/NNNNNN/   audio.wav + transcript.txt per segment
    segments_aligned/segments.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch
import torchaudio
import torchaudio.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from yt_scraper.config import SegmentConfig  # noqa: E402
from yt_scraper.models import SubtitleCue, SubtitleWord  # noqa: E402
from yt_scraper.services.subtitle_chunker import SubtitleChunker  # noqa: E402
from yt_scraper.subtitles.parser import parse_vtt  # noqa: E402

SAMPLE_RATE = 16_000  # MMS_FA input rate
WINDOW_SEC = 30  # emission window; bounds attention memory
BLOCK_SPAN_SEC = 120  # transcript block size; bounds forced_align memory
BLOCK_SLACK_SEC = 5.0  # audio margin around a block's caption cue span
# Median per-word probability below this ⇒ captions don't match the audio
# (wrong language / hallucinated track) ⇒ reject the whole video.
VIDEO_REJECT_MEDIAN_SCORE = 0.30
# Individual words below this are flagged. Isolated short flagged words are
# normal (coarticulated है/हो/के get low CTC confidence but correct timing, and
# the ASR CER gate arbitrates their text later); a chunk is only dropped when
# flags cluster — a run of consecutive flagged words, or one long flagged word —
# which means the caption genuinely diverges from the speech there.
WORD_FLAG_SCORE = 0.08
FLAG_RUN_LEN = 3
FLAG_LONG_WORD_SEC = 0.4

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Hindi numerals 0-99 are irregular; a table is the correct implementation.
_HINDI_NUMBERS = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह "
    "सत्रह अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस "
    "उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस "
    "उनचास पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ "
    "इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर बहत्तर "
    "तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी "
    "तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे "
    "चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()


def _spell_number(n: int) -> str:
    if n < 100:
        return _HINDI_NUMBERS[n]
    for scale, name in ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        if n >= scale:
            head = _spell_number(n // scale)
            rest = n % scale
            return f"{head} {name} {_spell_number(rest)}" if rest else f"{head} {name}"
    return _HINDI_NUMBERS[n]


def _spell_digits(word: str) -> str:
    """Digits romanize to nothing alignable — spell them out in Hindi.

    Approximate phrasing is fine: alignment only needs phonetic proximity, and
    a bad guess (e.g. the speaker said the English number) just flags the word.
    """
    ascii_word = word.translate(_DEVANAGARI_DIGITS)
    if ascii_word.isdigit() and len(ascii_word) <= 9:
        return _spell_number(int(ascii_word))
    return word


class Aligner:
    def __init__(self, device: str) -> None:
        import uroman

        self.device = device
        bundle = torchaudio.pipelines.MMS_FA
        self.model = bundle.get_model(with_star=False).to(device).eval()
        self.dictionary = bundle.get_dict(star=None)
        self._uroman = uroman.Uroman()

    def tokenize(self, words: list[str]) -> list[list[int]]:
        """Map each word to MMS token ids via uroman; unknown chars are dropped."""
        tokens: list[list[int]] = []
        for word in words:
            roman = str(self._uroman.romanize_string(_spell_digits(word), lcode="hin"))
            # id 0 is the CTC blank ('-'): uroman emits literal hyphens, drop them
            tokens.append(
                [
                    self.dictionary[ch]
                    for ch in roman.lower()
                    if ch in self.dictionary and self.dictionary[ch] != 0
                ]
            )
        return tokens

    def emissions(self, waveform: torch.Tensor) -> torch.Tensor:
        """CTC frame emissions, computed in windows to bound attention memory."""
        window = WINDOW_SEC * SAMPLE_RATE
        parts = []
        with torch.inference_mode():
            for off in range(0, waveform.shape[1], window):
                chunk = waveform[:, off : off + window]
                if chunk.shape[1] < 400:  # < one conv receptive field
                    break
                emission, _ = self.model(chunk.to(self.device))
                parts.append(emission[0].cpu())
        return torch.cat(parts).unsqueeze(0)

    def align_block(
        self, waveform: torch.Tensor, words: list[str], offset_sec: float
    ) -> list[dict]:
        """Align one transcript block against its audio slice."""
        emission = self.emissions(waveform)
        sec_per_frame = (waveform.shape[1] / emission.shape[1]) / SAMPLE_RATE

        word_tokens = self.tokenize(words)
        aligned_idx = [i for i, t in enumerate(word_tokens) if t]
        flat = [tok for t in word_tokens for tok in t]
        if not flat:
            return []
        targets = torch.tensor([flat], dtype=torch.int32)

        alignments, scores = F.forced_align(emission, targets, blank=0)
        spans = F.merge_tokens(alignments[0], scores[0].exp())

        # Regroup token spans into words by each word's token count.
        results: list[dict] = []
        cursor = 0
        for i in aligned_idx:
            n = len(word_tokens[i])
            word_spans = spans[cursor : cursor + n]
            cursor += n
            results.append(
                {
                    "text": words[i],
                    "start": round(offset_sec + word_spans[0].start * sec_per_frame, 3),
                    "end": round(offset_sec + word_spans[-1].end * sec_per_frame, 3),
                    "score": round(
                        sum(s.score * len(s) for s in word_spans)
                        / sum(len(s) for s in word_spans),
                        4,
                    ),
                }
            )

        # Words with no alignable tokens (symbols): pin to the previous word's end.
        for i, word in enumerate(words):
            if i in aligned_idx:
                continue
            prev_end = results[i - 1]["end"] if i > 0 else offset_sec
            results.insert(
                i, {"text": word, "start": prev_end, "end": prev_end, "score": 0.0}
            )
        return results


def word_estimates(cues: list[SubtitleCue]) -> list[tuple[str, float, float]]:
    """(word, est_start, est_end) per word; estimates come from the owning cue.

    Cue times drift vs real speech, so these are used ONLY to budget block
    audio windows — never as alignment anchors. A cue's *end* (display time)
    lingers long after its words are spoken — up to the whole outro for the
    last cue — so the estimate ends when the next cue appears (rolling captions
    show new words then), capped by a generous speech-rate bound for the final
    cue. Without this, the final block's window swallows outro music and CTC
    can hallucinate the last words inside a song.
    """
    estimates: list[tuple[str, float, float]] = []
    for k, cue in enumerate(cues):
        cue_words = cue.text.split()
        if k + 1 < len(cues):
            end = min(cue.end_sec, max(cues[k + 1].start_sec, cue.start_sec) + 0.5)
        else:
            end = min(cue.end_sec, cue.start_sec + 1.0 + 0.6 * len(cue_words))
        estimates.extend((word, cue.start_sec, end) for word in cue_words)
    return estimates


def align(audio_path: Path, cues: list[SubtitleCue], device: str) -> list[dict]:
    """Streaming block alignment.

    Each block gets an audio window budgeted from cue estimates. Words landing
    within BLOCK_SLACK_SEC of the window's end may have smeared into truncated
    audio, so only the prefix of words ending before that tail margin is
    accepted; the rest re-align in the next block, whose window starts at the
    last *accepted* word's end. Drift therefore never accumulates across blocks.
    """
    aligner = Aligner(device)

    waveform, sr = torchaudio.load(str(audio_path))
    waveform = waveform.mean(dim=0, keepdim=True)  # downmix, defensive
    if sr != SAMPLE_RATE:
        waveform = F.resample(waveform, sr, SAMPLE_RATE)
    total_sec = waveform.shape[1] / SAMPLE_RATE

    estimates = word_estimates(cues)
    n = len(estimates)
    words: list[dict] = []
    i = 0
    prev_end = 0.0
    blocks = 0
    while i < n:
        j = i + 1
        while j < n and estimates[j][2] - estimates[i][1] < BLOCK_SPAN_SEC:
            j += 1
        win_start = max(prev_end, estimates[i][1] - BLOCK_SLACK_SEC, 0.0)
        win_end = min(estimates[j - 1][2] + BLOCK_SLACK_SEC, total_sec)
        is_final = j >= n and win_end >= total_sec
        if win_end - win_start < 0.5:
            break

        block_wave = waveform[:, int(win_start * SAMPLE_RATE) : int(win_end * SAMPLE_RATE)]
        results = aligner.align_block(block_wave, [e[0] for e in estimates[i:j]], win_start)
        blocks += 1
        if not results:
            i = j
            continue

        if not is_final:
            cutoff = win_end - BLOCK_SLACK_SEC
            accepted = 0
            while accepted < len(results) and results[accepted]["end"] < cutoff:
                accepted += 1
            # Always take at least one word so the stream advances.
            accepted = max(accepted, 1)
            results = results[:accepted]

        words.extend(results)
        prev_end = results[-1]["end"]
        i += len(results)

    if blocks > 1:
        print(f"aligned in {blocks} streaming blocks of ~{BLOCK_SPAN_SEC}s")
    return words


def bad_alignment_spans(words: list[dict]) -> list[tuple[float, float]]:
    """Time spans where the caption genuinely diverges from the speech.

    A span is a run of >= FLAG_RUN_LEN consecutive flagged words, or a single
    flagged word spanning >= FLAG_LONG_WORD_SEC.
    """
    spans: list[tuple[float, float]] = []
    run: list[dict] = []
    for word in words + [{"score": 1.0, "start": 0.0, "end": 0.0}]:  # sentinel flush
        if word["score"] < WORD_FLAG_SCORE:
            run.append(word)
            continue
        if len(run) >= FLAG_RUN_LEN:
            spans.append((run[0]["start"], run[-1]["end"]))
        else:
            spans.extend(
                (w["start"], w["end"])
                for w in run
                if w["end"] - w["start"] >= FLAG_LONG_WORD_SEC
            )
        run = []
    return spans


def cut_segment(source: Path, dest_dir: Path, start: float, end: float, text: str) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{start:.3f}", "-to", f"{end:.3f}",
            "-i", str(source),
            "-c:a", "pcm_s16le",
            str(dest_dir / "audio.wav"),
        ],
        check=True,
    )
    (dest_dir / "transcript.txt").write_text(text + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_dir", type=Path, help="output/<video_id> directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-chunk", action="store_true", help="only write alignment.json")
    args = parser.parse_args()

    source_dir = args.video_dir / "source"
    audio_path = source_dir / "audio.wav"
    vtt_path = source_dir / "subtitles.vtt"
    if not audio_path.exists() or not vtt_path.exists():
        print(f"missing source files in {source_dir}", file=sys.stderr)
        return 1

    cues = parse_vtt(vtt_path.read_text(encoding="utf-8"))
    total_words = sum(len(c.text.split()) for c in cues)
    print(f"caption text: {total_words} words | aligning on {args.device}")

    words = align(audio_path, cues, args.device)

    scores = [w["score"] for w in words if w["score"] > 0]
    median_score = statistics.median(scores) if scores else 0.0
    flagged = [w for w in words if w["score"] < WORD_FLAG_SCORE]
    video_ok = median_score >= VIDEO_REJECT_MEDIAN_SCORE

    (source_dir / "alignment.json").write_text(
        json.dumps(
            {
                "words": words,
                "median_score": round(median_score, 4),
                "flagged_words": len(flagged),
                "video_ok": video_ok,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(
        f"aligned {len(words)} words | median score {median_score:.3f} "
        f"| {len(flagged)} flagged (< {WORD_FLAG_SCORE})"
    )
    if not video_ok:
        print("VIDEO REJECTED: captions do not match audio", file=sys.stderr)
        return 2
    if args.no_chunk:
        return 0

    # Aligner timestamps are anchored to real speech: no offset correction.
    config = SegmentConfig(timing_offset_sec=0.0)
    chunker = SubtitleChunker(config)
    bad_spans = bad_alignment_spans(words)
    subtitle_words = [SubtitleWord(w["start"], w["end"], w["text"]) for w in words]
    segments = chunker.chunk_words(subtitle_words)

    out_dir = args.video_dir / "segments_aligned"
    manifest = []
    kept = 0
    for seg in segments:
        if any(s < seg.end_sec and e > seg.start_sec for s, e in bad_spans):
            continue
        kept += 1
        seg_dir = out_dir / f"{kept:06d}"
        cut_segment(audio_path, seg_dir, seg.start_sec, seg.end_sec, seg.text)
        manifest.append(
            {
                "index": kept,
                "start_sec": round(seg.start_sec, 3),
                "end_sec": round(seg.end_sec, 3),
                "duration_sec": round(seg.end_sec - seg.start_sec, 3),
                "text": seg.text,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "segments.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    print(f"segments: {kept} written to {out_dir} ({len(segments) - kept} dropped for bad alignment spans)")
    for seg in manifest:
        print(
            f"  {seg['index']:3d}  {seg['start_sec']:8.2f} → {seg['end_sec']:8.2f}"
            f"  ({seg['duration_sec']:.2f}s)  {seg['text'][:60]}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
