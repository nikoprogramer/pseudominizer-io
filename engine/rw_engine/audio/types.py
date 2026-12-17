"""Shared audio types (TODO.md E9.1). Pure: no model, no media library.

All times are integer milliseconds on the source file's own timeline (the same timeline as
`AudioTrack.start_ms` and the video frames' `pts_ms`), never seconds as floats.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from rw_engine.media.decode import AudioTrack

#: A language the PII rules understand (D10). "auto" lets the ASR pick one of them.
AsrLanguage = Literal["auto", "pl", "en"]


@dataclass(frozen=True, slots=True)
class Word:
    """One recognised word. `text` is transcript content: never log it (AGENTS.md §6.4)."""

    text: str  # as the ASR wrote it, surrounding whitespace stripped (punctuation kept)
    start_ms: int
    end_ms: int  # ≥ start_ms
    prob: float  # the ASR's word probability, 0..1
    lang: str  # ISO 639-1 language the word was transcribed in ("pl", "en")

    def __repr__(self) -> str:  # keeps transcript text out of logs and tracebacks
        return f"Word(start_ms={self.start_ms}, end_ms={self.end_ms}, prob={self.prob:.2f})"


@dataclass(frozen=True, slots=True)
class UnrecognizedSpeech:
    """Speech the ASR could not transcribe reliably. Fail closed: E9.4 beeps it whole."""

    start_ms: int
    end_ms: int  # > start_ms


@dataclass(frozen=True, slots=True)
class Transcript:
    words: tuple[Word, ...]  # in time order (start_ms non-decreasing)
    unrecognized: tuple[UnrecognizedSpeech, ...]  # sorted, non-overlapping
    language: str | None  # None when the track holds no speech at all


class Asr(Protocol):
    def transcribe(
        self,
        track: AudioTrack,
        language: AsrLanguage = "auto",
        progress: Callable[[float], None] | None = None,
    ) -> Transcript:
        """Words and unrecognised speech in `track` (16 kHz mono float32). `progress(fraction)` is
        called as transcription advances; whatever it raises (e.g. `JobCancelled`) propagates.
        Raises AsrError if the track could not be analysed at all: the caller must then treat the
        whole track as unrecognised speech (fail closed, AGENTS.md §6.2), never as silence."""
        ...


class AsrError(RuntimeError):
    """Speech recognition failed (the message never contains transcript or audio data)."""
