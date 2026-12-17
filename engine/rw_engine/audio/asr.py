"""Speech recognition with faster-whisper (TODO.md E9.1, D9).

`WhisperAsr.transcribe(track)` turns a 16 kHz mono float32 track (from `decode_audio_for_asr`)
into words with millisecond timestamps on the file's timeline, plus the speech it could not
transcribe reliably (`UnrecognizedSpeech`, which E9.4 beeps whole: fail closed, AGENTS.md §6.2):
- speech that the Silero VAD hears but no word covers for ≥ `gap_ms` (words widened by
  `word_pad_ms`, because Whisper's word boundaries are approximate);
- words with probability < `min_word_prob` (user, 17.12): a misheard name or number would
  otherwise slip past the PII rules.

Language: forced (`pl`/`en`) or detected; a detected language other than pl/en falls back to
Polish (user, 17.12), since the PII rules only understand pl/en (D10).

Offline (AGENTS.md §6.1): the model is loaded from its SHA-256-verified local directory with
`local_files_only=True` and `HF_HUB_OFFLINE=1`; the VAD model ships inside the package.
faster-whisper never opens the media file itself: its decoder is incompatible with PyAV 19.

Failures: if nothing could be transcribed, `AsrError` (the caller beeps the whole track). If
transcription breaks after some segments, everything after the last good segment becomes
unrecognised speech. Exception messages are never logged or chained: they may quote the
transcript.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from rw_engine.audio.types import AsrError, AsrLanguage, Transcript, UnrecognizedSpeech, Word
from rw_engine.config import Settings
from rw_engine.errors import JobCancelled
from rw_engine.media.decode import ASR_SAMPLE_RATE, AudioTrack, Samples
from rw_engine.models.manifest import ModelIntegrityError, ModelStore

log = logging.getLogger(__name__)

#: Files of a faster-whisper model directory, as listed in models/manifest.yaml.
MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
SUPPORTED_LANGUAGES = ("pl", "en")
FALLBACK_LANGUAGE = "pl"

#: (start_ms, end_ms) relative to the first sample of the track.
Interval = tuple[int, int]
Vad = Callable[[Samples], list[Interval]]


@dataclass(frozen=True, slots=True)
class RawWord:
    """A word as faster-whisper returns it (seconds from the start of the passed samples)."""

    word: str
    start: float
    end: float
    probability: float


class _Segment(Protocol):
    @property
    def end(self) -> float: ...

    @property
    def words(self) -> Sequence[Any] | None: ...  # items have word/start/end/probability


class WhisperModelLike(Protocol):
    """The part of `faster_whisper.WhisperModel` used here (tests pass a stub)."""

    def detect_language(self, audio: Any, **kwargs: Any) -> tuple[str, float, list[tuple[str, float]]]: ...

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Iterable[Any], Any]: ...


# --- pure logic ---------------------------------------------------------------------------------


def _ms(seconds: float) -> int:
    return round(seconds * 1000)


def clean_words(raw: Iterable[Any], *, offset_ms: int, duration_ms: int, lang: str) -> list[Word]:
    """Whisper words → `Word`s on the file timeline: text stripped, empty words dropped, times
    clamped to the clip, starts non-decreasing, end ≥ start, probability clamped to 0..1."""
    words: list[Word] = []
    prev_start = 0
    for w in raw:
        text = str(w.word).strip()
        if not text:
            continue
        start = min(max(_ms(w.start), prev_start, 0), duration_ms)
        end = min(max(_ms(w.end), start), duration_ms)
        prob = min(max(float(w.probability), 0.0), 1.0)
        words.append(Word(text, offset_ms + start, offset_ms + end, prob, lang))
        prev_start = start
    return words


def _merge(spans: Iterable[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def find_unrecognized(
    speech: Sequence[Interval],
    words: Sequence[Word],
    *,
    gap_ms: int,
    word_pad_ms: int,
    min_word_prob: float,
) -> list[UnrecognizedSpeech]:
    """Fail-closed spans: VAD speech with no confident word nearby for ≥ `gap_ms`, and every word
    with probability < `min_word_prob`. Sorted, merged, non-empty. All times on one timeline."""
    confident = [w for w in words if w.prob >= min_word_prob]
    covered = _merge((w.start_ms - word_pad_ms, w.end_ms + word_pad_ms) for w in confident)
    spans: list[Interval] = []
    for s_start, s_end in speech:
        cursor = s_start
        for c_start, c_end in covered:
            if c_end <= cursor or c_start >= s_end:
                continue
            if c_start - cursor >= gap_ms:
                spans.append((cursor, c_start))
            cursor = max(cursor, c_end)
        if s_end - cursor >= gap_ms:
            spans.append((cursor, s_end))
    spans.extend((w.start_ms, w.end_ms) for w in words if w.prob < min_word_prob and w.end_ms > w.start_ms)
    return [UnrecognizedSpeech(s, e) for s, e in _merge(spans) if e > s]


def choose_language(requested: AsrLanguage, detected: str) -> str:
    if requested != "auto":
        return requested
    return detected if detected in SUPPORTED_LANGUAGES else FALLBACK_LANGUAGE


# --- the recogniser -----------------------------------------------------------------------------


class WhisperAsr:
    def __init__(
        self,
        model: WhisperModelLike,
        *,
        vad: Vad,
        gap_ms: int,
        word_pad_ms: int,
        min_word_prob: float,
        vad_options: Any = None,
    ) -> None:
        self._model = model
        self._vad = vad
        self._vad_options = vad_options
        self._gap_ms = gap_ms
        self._word_pad_ms = word_pad_ms
        self._min_word_prob = min_word_prob

    @classmethod
    def from_settings(cls, settings: Settings, store: ModelStore | None = None) -> WhisperAsr:
        """Loads the SHA-256-verified local model (`RW_ASR_MODEL`). Raises ModelIntegrityError if
        it is missing, AsrError if it can't be loaded."""
        model_dir = _model_dir(store or ModelStore.from_settings(settings), settings.asr_model)
        os.environ["HF_HUB_OFFLINE"] = "1"  # belt and braces: a local dir never needs the hub
        from faster_whisper import WhisperModel  # heavy import, only when the model is loaded
        from faster_whisper.vad import VadOptions

        try:
            model = WhisperModel(
                str(model_dir),
                device="cpu",
                compute_type="int8",
                cpu_threads=settings.asr_cpu_threads,
                local_files_only=True,
            )
        except Exception:
            log.error("asr model load failed", extra={"model": settings.asr_model})
            raise AsrError("ASR model could not be loaded") from None
        vad_options = VadOptions(
            threshold=settings.asr_vad_threshold,
            min_silence_duration_ms=settings.asr_vad_min_silence_ms,
            speech_pad_ms=settings.asr_vad_speech_pad_ms,
        )
        return cls(
            model,
            vad=_silero_vad(vad_options),
            vad_options=vad_options,
            gap_ms=settings.asr_gap_ms,
            word_pad_ms=settings.asr_word_pad_ms,
            min_word_prob=settings.asr_min_word_prob,
        )

    def transcribe(
        self,
        track: AudioTrack,
        language: AsrLanguage = "auto",
        progress: Callable[[float], None] | None = None,
    ) -> Transcript:
        if track.sample_rate != ASR_SAMPLE_RATE:
            raise ValueError(f"ASR needs {ASR_SAMPLE_RATE} Hz audio, got {track.sample_rate}")
        samples = np.ascontiguousarray(track.samples, dtype=np.float32)
        duration_ms = len(samples) * 1000 // ASR_SAMPLE_RATE
        offset = track.start_ms
        began = time.monotonic()
        try:
            speech = [(offset + s, offset + e) for s, e in self._vad(samples)] if len(samples) else []
        except Exception:
            log.error("asr vad failed")
            raise AsrError("voice activity detection failed") from None
        if not speech:
            return Transcript((), (), None)

        lang = self._language(samples, language)
        words: list[Word] = []
        failed_from_ms: int | None = None
        done_ms = 0
        try:
            for segment in self._segments(samples, lang):
                words.extend(
                    clean_words(segment.words or (), offset_ms=offset, duration_ms=duration_ms, lang=lang)
                )
                done_ms = min(max(_ms(segment.end), done_ms), duration_ms)
                if progress is not None and duration_ms > 0:
                    progress(done_ms / duration_ms)
        except JobCancelled:
            raise
        except Exception as exc:
            if done_ms == 0 and not words:
                log.error("asr transcription failed", extra={"error": type(exc).__name__})
                raise AsrError("transcription failed") from None
            log.warning(
                "asr transcription failed mid-track; the rest is unrecognised",
                extra={"error": type(exc).__name__, "at_ms": done_ms},
            )
            failed_from_ms = offset + done_ms
        words.sort(key=lambda w: w.start_ms)  # stable; segments are already in order
        unrecognized = find_unrecognized(
            speech,
            words,
            gap_ms=self._gap_ms,
            word_pad_ms=self._word_pad_ms,
            min_word_prob=self._min_word_prob,
        )
        if failed_from_ms is not None and failed_from_ms < offset + duration_ms:
            spans = [(u.start_ms, u.end_ms) for u in unrecognized] + [(failed_from_ms, offset + duration_ms)]
            unrecognized = [UnrecognizedSpeech(s, e) for s, e in _merge(spans)]
        log.info(
            "asr done",
            extra={
                "language": lang,
                "words": len(words),
                "unrecognized": len(unrecognized),
                "audio_ms": duration_ms,
                "elapsed_ms": round((time.monotonic() - began) * 1000),
            },
        )
        return Transcript(tuple(words), tuple(unrecognized), lang)

    def _language(self, samples: Samples, requested: AsrLanguage) -> str:
        if requested != "auto":
            return requested
        try:
            detected, _, _ = self._model.detect_language(
                samples, vad_filter=True, vad_parameters=self._vad_options
            )
        except Exception:
            log.error("asr language detection failed")
            raise AsrError("language detection failed") from None
        lang = choose_language(requested, detected)
        if lang != detected:
            log.warning("asr language not supported, using fallback", extra={"language": lang})
        return lang

    def _segments(self, samples: Samples, lang: str) -> Iterator[_Segment]:
        segments, _info = self._model.transcribe(
            samples,
            language=lang,
            word_timestamps=True,
            vad_filter=True,
            vad_parameters=self._vad_options,
        )
        yield from segments


def _model_dir(store: ModelStore, name: str) -> Path:
    paths = [store.path(f"whisper-{name}/{f}") for f in MODEL_FILES]  # verifies every file
    parent = paths[0].parent
    if any(p.parent != parent for p in paths):
        raise ModelIntegrityError("whisper model files are not in one directory")
    return parent


def _silero_vad(options: Any) -> Vad:
    from faster_whisper.vad import get_speech_timestamps

    def vad(samples: Samples) -> list[Interval]:
        chunks = get_speech_timestamps(samples, options, sampling_rate=ASR_SAMPLE_RATE)
        return [
            (int(c["start"]) * 1000 // ASR_SAMPLE_RATE, int(c["end"]) * 1000 // ASR_SAMPLE_RATE)
            for c in chunks
        ]

    return vad
