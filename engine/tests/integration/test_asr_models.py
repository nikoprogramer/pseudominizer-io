"""faster-whisper on the TTS fixtures (TODO.md E9.1). Needs the weights (`uv run rw-models fetch`);
runs with `scripts/check.ps1 -All`. Every network connection is blocked while the model loads and
transcribes: the ASR must work offline (AGENTS.md §6.1)."""

from __future__ import annotations

import json
import re
import socket
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from rw_engine.audio.asr import WhisperAsr
from rw_engine.audio.types import Transcript
from rw_engine.config import Settings
from rw_engine.media.decode import ASR_SAMPLE_RATE, AudioTrack, decode_audio_for_asr

pytestmark = [pytest.mark.models, pytest.mark.slow]

AUDIO = Path(__file__).parents[1] / "fixtures" / "audio"
SPEECH: dict[str, dict[str, Any]] = {
    s["file"]: s for s in json.loads((AUDIO / "transcripts.json").read_text(encoding="utf-8-sig"))
}
#: The SAPI voice reads the acronym out in full, so the reference is what is actually spoken.
SPOKEN_EXPANSIONS = {"PESEL": "powszechny elektroniczny system ewidencji ludności"}


@contextmanager
def _no_network() -> Iterator[None]:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("network access during ASR")

    with ExitStack() as stack:
        for target, attr in [
            (socket.socket, "connect"),
            (socket.socket, "connect_ex"),
            (socket, "create_connection"),
            (socket, "getaddrinfo"),
        ]:
            stack.enter_context(patch.object(target, attr, refuse))
        yield


@pytest.fixture(scope="module")
def results() -> dict[str, tuple[AudioTrack, Transcript]]:
    """Each fixture transcribed once, offline, with auto language detection."""
    out: dict[str, tuple[AudioTrack, Transcript]] = {}
    with _no_network():
        asr = WhisperAsr.from_settings(Settings(session_token="t" * 40))  # type: ignore[arg-type]
        for name in SPEECH:
            track = decode_audio_for_asr(AUDIO / name)
            assert track is not None
            out[name] = (track, asr.transcribe(track))
    return out


def _spoken_words(text: str) -> int:
    for short, spoken in SPOKEN_EXPANSIONS.items():
        text = text.replace(short, spoken)
    return len(text.split())


@pytest.mark.parametrize("name", list(SPEECH))
def test_language_and_word_count(results: dict[str, tuple[AudioTrack, Transcript]], name: str) -> None:
    _, t = results[name]
    assert t.language == SPEECH[name]["lang"][:2]
    expected = _spoken_words(SPEECH[name]["text"])
    assert abs(len(t.words) - expected) <= 0.2 * expected, (len(t.words), expected)


@pytest.mark.parametrize("name", list(SPEECH))
def test_timestamps_are_monotonic_and_inside_the_clip(
    results: dict[str, tuple[AudioTrack, Transcript]], name: str
) -> None:
    track, t = results[name]
    end = track.start_ms + len(track.samples) * 1000 // ASR_SAMPLE_RATE
    starts = [w.start_ms for w in t.words]
    assert starts == sorted(starts)
    assert all(track.start_ms <= w.start_ms <= w.end_ms <= end for w in t.words)
    assert all(track.start_ms <= u.start_ms < u.end_ms <= end for u in t.unrecognized)


def test_fake_pesel_and_phone_are_recognised_as_digits(
    results: dict[str, tuple[AudioTrack, Transcript]],
) -> None:
    _, t = results["pl_pii.wav"]
    digits = re.sub(r"\D", "", "".join(w.text for w in t.words))
    assert "44051401359" in digits
    assert "601234567" in digits


def test_clean_speech_is_fully_recognised(results: dict[str, tuple[AudioTrack, Transcript]]) -> None:
    for name in ("pl_plain.wav", "en_pii.wav"):
        assert results[name][1].unrecognized == (), name


def test_speech_after_the_last_word_is_unrecognised(
    results: dict[str, tuple[AudioTrack, Transcript]],
) -> None:
    # Whisper ends the final word ("…567") at ~14.3 s, but the voice keeps speaking until ~15.0 s
    # (measured RMS). The VAD hears it, so it must come back as unrecognised speech (fail closed).
    _, t = results["pl_pii.wav"]
    assert len(t.unrecognized) == 1
    (tail,) = t.unrecognized
    assert tail.start_ms >= t.words[-1].end_ms
    assert tail.end_ms >= 14_900
