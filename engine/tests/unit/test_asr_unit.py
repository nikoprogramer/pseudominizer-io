"""ASR wrapper logic without the model (TODO.md E9.1): word cleanup, unrecognised speech (fail
closed), language choice, and failure handling, with a stub in place of faster-whisper."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from rw_engine.audio.asr import (
    RawWord,
    WhisperAsr,
    choose_language,
    clean_words,
    find_unrecognized,
)
from rw_engine.audio.types import AsrError, UnrecognizedSpeech, Word
from rw_engine.config import Settings
from rw_engine.errors import JobCancelled
from rw_engine.media.decode import ASR_SAMPLE_RATE, AudioTrack
from rw_engine.models.manifest import ModelIntegrityError


def _w(start: int, end: int, prob: float = 0.9, text: str = "x") -> Word:
    return Word(text, start, end, prob, "pl")


def _unrec(speech: list[tuple[int, int]], words: list[Word], **kw: Any) -> list[tuple[int, int]]:
    opts: dict[str, Any] = {"gap_ms": 500, "word_pad_ms": 250, "min_word_prob": 0.3} | kw
    return [(u.start_ms, u.end_ms) for u in find_unrecognized(speech, words, **opts)]


# --- find_unrecognized ------------------------------------------------------------------------------


def test_speech_fully_covered_by_words_is_recognised() -> None:
    assert _unrec([(0, 2000)], [_w(100, 900), _w(1000, 1900)]) == []


def test_speech_without_any_word_is_unrecognised_whole() -> None:
    assert _unrec([(1000, 3000)], []) == [(1000, 3000)]


def test_gap_inside_speech_beyond_padding_is_unrecognised() -> None:
    # Words cover 0..1250 and 2750..4000 once padded; 1250..2750 (1.5 s) has no word.
    assert _unrec([(0, 4000)], [_w(0, 1000), _w(3000, 4000)]) == [(1250, 2750)]


def test_short_gaps_are_ignored() -> None:
    # Padded coverage leaves 1250..1600 (350 ms) open: below gap_ms.
    assert _unrec([(0, 3000)], [_w(0, 1000), _w(1850, 3000)]) == []


def test_tail_of_speech_after_the_last_word() -> None:
    assert _unrec([(0, 3000)], [_w(0, 1000)]) == [(1250, 3000)]


def test_low_probability_word_is_unrecognised_and_gives_no_coverage() -> None:
    words = [_w(0, 1000), _w(1000, 1400, prob=0.2), _w(1400, 2000)]
    assert _unrec([(0, 2000)], words) == [(1000, 1400)]


def test_low_probability_word_outside_vad_speech_is_still_unrecognised() -> None:
    assert _unrec([], [_w(500, 800, prob=0.1)]) == [(500, 800)]


def test_threshold_is_exclusive() -> None:
    assert _unrec([(0, 1000)], [_w(0, 1000, prob=0.3)]) == []


def test_overlapping_spans_are_merged_and_sorted() -> None:
    # A gap 1250..2500 touches the low-probability word 2500..2700.
    words = [_w(0, 1000), _w(2500, 2700, prob=0.1), _w(2950, 4000)]
    assert _unrec([(0, 4000)], words) == [(1250, 2700)]


def test_multiple_speech_regions() -> None:
    speech = [(0, 1000), (5000, 7000)]
    assert _unrec(speech, [_w(0, 1000)]) == [(5000, 7000)]


@given(
    st.lists(st.tuples(st.integers(0, 60_000), st.integers(1, 5_000)), max_size=8),
    st.lists(st.tuples(st.integers(0, 60_000), st.integers(0, 2_000), st.floats(0, 1)), max_size=30),
)
def test_unrecognised_spans_are_sorted_disjoint_and_non_empty(
    speech_raw: list[tuple[int, int]], words_raw: list[tuple[int, int, float]]
) -> None:
    speech = [(s, s + d) for s, d in speech_raw]
    words = sorted((_w(s, s + d, p) for s, d, p in words_raw), key=lambda w: w.start_ms)
    spans = find_unrecognized(speech, words, gap_ms=500, word_pad_ms=250, min_word_prob=0.3)
    for a, b in itertools.pairwise(spans):
        assert a.end_ms < b.start_ms
    assert all(u.end_ms > u.start_ms for u in spans)
    # Every low-probability word lies inside a span.
    for w in words:
        if w.prob < 0.3 and w.end_ms > w.start_ms:
            assert any(u.start_ms <= w.start_ms and w.end_ms <= u.end_ms for u in spans)


# --- clean_words ------------------------------------------------------------------------------------


def test_words_are_stripped_offset_and_in_ms() -> None:
    raw = [RawWord(" Anna", 0.5004, 0.81, 0.97), RawWord(" Nowak.", 0.81, 1.2, 0.88)]
    words = clean_words(raw, offset_ms=1000, duration_ms=5000, lang="pl")
    assert [(w.text, w.start_ms, w.end_ms, w.lang) for w in words] == [
        ("Anna", 1500, 1810, "pl"),
        ("Nowak.", 1810, 2200, "pl"),
    ]


def test_empty_words_are_dropped() -> None:
    assert clean_words([RawWord("  ", 0.0, 0.2, 0.9)], offset_ms=0, duration_ms=1000, lang="pl") == []


def test_times_are_clamped_to_the_clip_and_monotonic() -> None:
    raw = [
        RawWord("a", -0.1, 0.3, 0.9),
        RawWord("b", 0.2, 0.1, 0.9),  # ends before it starts
        RawWord("c", 0.15, 0.4, 0.9),  # starts before the previous word
        RawWord("d", 0.9, 1.5, 0.9),  # runs past the end of the clip
    ]
    words = clean_words(raw, offset_ms=0, duration_ms=1000, lang="pl")
    assert [(w.start_ms, w.end_ms) for w in words] == [(0, 300), (200, 200), (200, 400), (900, 1000)]


def test_probability_is_clamped() -> None:
    (w,) = clean_words([RawWord("a", 0, 0.1, 1.2)], offset_ms=0, duration_ms=1000, lang="pl")
    assert w.prob == 1.0


def test_word_repr_hides_the_text() -> None:
    assert "Anna" not in repr(_w(0, 1, text="Anna"))


# --- choose_language --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("requested", "detected", "expected"),
    [
        ("pl", "en", "pl"),
        ("en", "pl", "en"),
        ("auto", "en", "en"),
        ("auto", "pl", "pl"),
        ("auto", "cy", "pl"),
    ],
)
def test_language_choice(requested: Any, detected: str, expected: str) -> None:
    assert choose_language(requested, detected) == expected


# --- WhisperAsr with a stub model -------------------------------------------------------------------


@dataclass
class _Seg:
    end: float
    words: list[RawWord] | None


@dataclass
class _Info:
    language: str


@dataclass
class _StubModel:
    segments: list[_Seg]
    detected: str = "pl"
    fail_at: int | None = None  # raise while producing this segment
    calls: list[dict[str, Any]] = field(default_factory=list)

    def detect_language(self, audio: Any, **kw: Any) -> tuple[str, float, list[tuple[str, float]]]:
        self.calls.append({"detect": True})
        return self.detected, 0.9, [(self.detected, 0.9)]

    def transcribe(self, audio: Any, **kw: Any) -> tuple[Iterator[_Seg], _Info]:
        self.calls.append(kw)

        def gen() -> Iterator[_Seg]:
            for i, seg in enumerate(self.segments):
                if i == self.fail_at:
                    raise RuntimeError("secret transcript text")
                yield seg

        return gen(), _Info(kw["language"])


def _track(seconds: float, start_ms: int = 0) -> AudioTrack:
    return AudioTrack(np.zeros(int(seconds * ASR_SAMPLE_RATE), np.float32), ASR_SAMPLE_RATE, start_ms)


def _asr(model: _StubModel, speech: list[tuple[int, int]]) -> WhisperAsr:
    return WhisperAsr(model, vad=lambda samples: speech, gap_ms=500, word_pad_ms=250, min_word_prob=0.3)


def test_transcribes_words_on_the_file_timeline() -> None:
    model = _StubModel([_Seg(1.0, [RawWord(" tak", 0.2, 0.6, 0.9)])])
    t = _asr(model, [(200, 600)]).transcribe(_track(2, start_ms=40))
    assert t.language == "pl"
    assert [(w.text, w.start_ms, w.end_ms) for w in t.words] == [("tak", 240, 640)]
    assert t.unrecognized == ()
    assert model.calls[-1]["word_timestamps"] is True
    assert model.calls[-1]["vad_filter"] is True


def test_vad_regions_are_shifted_to_the_file_timeline() -> None:
    t = _asr(_StubModel([_Seg(1.0, [])]), [(0, 1000)]).transcribe(_track(2, start_ms=40))
    assert t.unrecognized == (UnrecognizedSpeech(40, 1040),)


def test_no_speech_means_no_transcription() -> None:
    model = _StubModel([])
    t = _asr(model, []).transcribe(_track(2))
    assert t == type(t)((), (), None)
    assert model.calls == []


def test_empty_track() -> None:
    assert _asr(_StubModel([]), []).transcribe(_track(0)).language is None


def test_forced_language_skips_detection() -> None:
    model = _StubModel([_Seg(1.0, [])], detected="en")
    t = _asr(model, [(0, 100)]).transcribe(_track(1), language="pl")
    assert t.language == "pl"
    assert {"detect": True} not in model.calls


def test_unsupported_detected_language_falls_back_to_polish() -> None:
    model = _StubModel([_Seg(1.0, [])], detected="cy")
    assert _asr(model, [(0, 100)]).transcribe(_track(1)).language == "pl"
    assert model.calls[-1]["language"] == "pl"


def test_progress_follows_segments() -> None:
    seen: list[float] = []
    model = _StubModel([_Seg(1.0, []), _Seg(4.0, [])])
    _asr(model, [(0, 100)]).transcribe(_track(4), progress=seen.append)
    assert seen == [0.25, 1.0]


def test_cancellation_from_progress_propagates() -> None:
    def cancel(_: float) -> None:
        raise JobCancelled

    with pytest.raises(JobCancelled):
        _asr(_StubModel([_Seg(1.0, [])]), [(0, 100)]).transcribe(_track(2), progress=cancel)


def test_failure_mid_track_makes_the_rest_unrecognised() -> None:
    model = _StubModel(
        [_Seg(1.0, [RawWord("a", 0.1, 0.9, 0.9)]), _Seg(2.0, [RawWord("b", 1.1, 1.9, 0.9)])], fail_at=1
    )
    t = _asr(model, [(0, 1000)]).transcribe(_track(3, start_ms=100))
    assert [w.text for w in t.words] == ["a"]
    assert t.unrecognized == (UnrecognizedSpeech(1100, 3100),)


def test_failure_before_any_segment_raises_asr_error_without_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(AsrError) as err:
        _asr(_StubModel([_Seg(1.0, [])], fail_at=0), [(0, 100)]).transcribe(_track(2))
    assert "secret" not in str(err.value)
    assert err.value.__cause__ is None
    assert "secret" not in caplog.text


def test_language_detection_failure_raises_asr_error() -> None:
    class Broken(_StubModel):
        def detect_language(self, audio: Any, **kw: Any) -> tuple[str, float, list[tuple[str, float]]]:
            raise RuntimeError("boom")

    with pytest.raises(AsrError):
        _asr(Broken([]), [(0, 100)]).transcribe(_track(1))


def test_wrong_sample_rate_is_rejected() -> None:
    track = AudioTrack(np.zeros(100, np.float32), 44_100, 0)
    with pytest.raises(ValueError, match="16000"):
        _asr(_StubModel([]), []).transcribe(track)


def test_missing_model_is_an_integrity_error_not_a_download(settings: Settings) -> None:
    # `settings.model_dir` is an empty temp dir: loading must stop before faster-whisper is asked.
    with pytest.raises(ModelIntegrityError, match="rw-models fetch"):
        WhisperAsr.from_settings(settings)
