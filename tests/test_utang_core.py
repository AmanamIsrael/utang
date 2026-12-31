"""Unit tests for utang text processing, audio mastering, engines, and CLI parsing."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from utang.audio import fade_edges, master_audio, trim_silence
from utang.cli import build_parser
from utang.engines import detect_engine, detect_stt_engine, load_engine
from utang.engines.base import TranscriptResult, TranscriptSegment
from utang.engines.caramel_engine import CaramelSpeechEngine, normalize_caramel_text
from utang.engines.tinyasr_stt import TinyASRTranscriber, group_tinyasr_segments, join_tinyasr_words
from utang.text import (
    normalize_spoken_symbols,
    parse_document,
    parse_podcast_script,
    split_chunks,
    strip_expressive_tags,
    strip_markdown,
)


def test_strip_markdown_removes_code_and_formats_headings() -> None:
    md = """---
title: Demo
---
# Intro Heading

Here is **bold** and a [link](https://example.com).

```python
print("ignore this code")
```

- First point
- Second point.
"""
    out = strip_markdown(md)
    assert "ignore this code" not in out
    assert "Intro Heading." in out
    assert "Here is bold and a link." in out
    assert "First point." in out
    assert "Second point." in out


def test_strip_markdown_converts_tables_and_symbols() -> None:
    md = """## Results

| Open | Requests | Paint p50 | Shown |
| --- | --- | --- | --- |
| Chat, first open | 6.3 → 5.5 | 66.8 → 26.9 ms | 38 → 82 % |
| Ticket, reload | 4 → 4 | 119.2 → 21.5 ms | 0 → 100 % |

Measured against #1405 in an A/B run after 30 s.
"""
    out = strip_markdown(md)
    assert "|" not in out
    assert "→" not in out
    assert "Chat, first open." in out
    assert "Requests: 6.3 to 5.5" in out
    assert "Paint P 50: 66.8 to 26.9 milliseconds" in out
    assert "Shown: 38 to 82 percent" in out
    assert "number 1405" in out
    assert "A B run after 30 seconds" in out


def test_normalize_spoken_symbols() -> None:
    assert normalize_spoken_symbols("120 ms → 27 ms (100 %)") == "120 milliseconds to 27 milliseconds (100 percent)"
    assert normalize_spoken_symbols("PR #1405 p95 A/B") == "PR number 1405 P 95 A B"


def test_normalize_caramel_text_replaces_dashes_and_expressive_tags() -> None:
    raw = "Wait a second — [chuckle] local AI – zero lag -- fast!"
    out = normalize_caramel_text(raw)
    assert "—" not in out
    assert "–" not in out
    assert "--" not in out
    assert "[chuckle]" not in out
    assert out == "Wait a second, local AI, zero lag, fast!"


def test_split_chunks_respects_max_chars() -> None:
    text = (
        "Sentence one is clear and short. "
        "Sentence two adds more context about running local speech synthesis quickly. "
        "Sentence three explains why chunking keeps long-form narration completely stable across thirty minutes."
    )
    chunks = split_chunks(text, max_chars=120)
    assert len(chunks) >= 2
    assert all(len(c) <= 120 for c in chunks)
    assert "Sentence one" in chunks[0]
    assert "thirty minutes." in chunks[-1]


def test_parse_podcast_script_handles_speakers_pauses_and_expressive_tags() -> None:
    script = """
# Comment line
[female]
Welcome back! [beat] Here we go.

[male]
Honestly, [chuckle] that was fast. [pause 0.7s]

[section]
FEMALE: Final thought.
"""
    segs = parse_podcast_script(script, known_voices={"female", "male"})
    speech = [s for s in segs if s.kind == "speech"]
    pauses = [s for s in segs if s.kind == "pause"]
    assert [s.voice for s in speech] == ["female", "female", "male", "female"]
    assert "[chuckle]" in speech[2].text
    assert strip_expressive_tags(speech[2].text) == "Honestly, that was fast."
    assert any(abs(p.pause_sec - 0.40) < 1e-6 for p in pauses)
    assert any(abs(p.pause_sec - 0.70) < 1e-6 for p in pauses)
    assert any(abs(p.pause_sec - 1.05) < 1e-6 for p in pauses)


def test_parse_document_inserts_section_pauses() -> None:
    doc = "## Part One\n\nFirst paragraph.\n\n## Part Two\n\nSecond paragraph."
    segs = parse_document(doc, voice="male", markdown=True)
    assert any(s.kind == "pause" and s.pause_sec >= 0.8 for s in segs)
    assert all(s.voice == "male" for s in segs if s.kind == "speech")


def test_audio_mastering_bounds_and_trimming() -> None:
    sr = 24000
    tone = 0.05 * np.sin(2 * np.pi * 220 * np.linspace(0, 0.5, sr // 2, dtype=np.float32))
    padded = np.concatenate([np.zeros(sr, dtype=np.float32), tone, np.zeros(sr, dtype=np.float32)])
    trimmed = trim_silence(padded, sr, pad_ms=20.0)
    assert len(trimmed) < len(padded) * 0.5
    faded = fade_edges(trimmed, sr, fade_ms=10.0)
    assert abs(float(faded[0])) < 1e-5
    mastered = master_audio(faded, target_rms_db=-17.5, ceiling=0.90)
    assert float(np.max(np.abs(mastered))) <= 0.9001


def test_srt_formatting() -> None:
    res = TranscriptResult(
        text="Hello world.",
        language="en",
        duration_s=2.5,
        elapsed_s=0.2,
        engine="mlx",
        model="test",
        segments=[TranscriptSegment(start=0.0, end=2.5, text="Hello world.")],
    )
    srt = res.to_srt()
    assert "00:00:00,000 --> 00:00:02,500" in srt
    assert "Hello world." in srt


def test_caramel_is_opt_in_and_mocked_synthesis_works() -> None:
    # Auto detection must never pick caramel when UTANG_ENGINE is unset
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("UTANG_ENGINE", None)
        with mock.patch("platform.system", return_value="Darwin"), mock.patch("platform.machine", return_value="arm64"):
            with mock.patch("importlib.util.find_spec", side_effect=lambda name: object() if name == "mlx_audio" else None):
                assert detect_engine() == "mlx"

    eng = load_engine("caramel", tone="thinking", best_of=2, stream=False)
    assert isinstance(eng, CaramelSpeechEngine)
    assert [v.id for v in eng.list_voices()] == ["female", "male"]

    fake_wav = 0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 0.25, 12000, dtype=np.float32))
    fake_rt = mock.MagicMock()
    fake_rt.synthesize_array.return_value = fake_wav
    fake_rt.stream.return_value = iter([fake_wav[:6000], fake_wav[6000:]])
    eng._runtime = fake_rt

    wav, sr = eng.synthesize("Fast — crisp audio.", voice="male")
    assert sr == 48000 and wav.size > 0
    fake_rt.synthesize_array.assert_called_once_with(
        "Fast, crisp audio.",
        voice="caramel-2-male",
        steps=16,
        style="thinking",
        best_of=2,
    )

    eng.stream_mode = True
    wav_s, sr_s = eng.synthesize("Stream — test.", voice="female")
    assert sr_s == 48000 and wav_s.size > 0
    fake_rt.stream.assert_called_once_with(
        "Stream, test.",
        voice="caramel-2-female",
        style="thinking",
        steps=7,
    )

    tc = unittest.TestCase()
    with tc.assertRaises(ValueError):
        CaramelSpeechEngine(tone="invalid")
    with tc.assertRaises(ValueError):
        CaramelSpeechEngine(best_of=5)


def test_tinyasr_stt_selection_and_formatting() -> None:
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("UTANG_STT_ENGINE", None)
        with mock.patch("utang.engines.find_tinyasr_library", return_value=Path("/usr/local/lib/libtinyasr.so")):
            assert detect_stt_engine("onnx", "auto") == "tinyasr"
            assert detect_stt_engine("mlx", "auto") == "whisper"
            assert detect_stt_engine("mlx", "tinyasr") == "tinyasr"
            assert detect_stt_engine("onnx", "whisper") == "whisper"
        with mock.patch("utang.engines.find_tinyasr_library", return_value=None):
            assert detect_stt_engine("onnx", "auto") == "whisper"

    words = [
        {"text": "Welcome", "start": 0.1, "end": 0.4},
        {"text": "to", "start": 0.4, "end": 0.5},
        {"text": "Zorvia.", "start": 0.5, "end": 1.0},
        {"text": "\n\n", "start": 1.0, "end": 1.0, "join": True},
        {"text": "Second", "start": 1.8, "end": 2.1},
        {"text": "paragraph.", "start": 2.1, "end": 2.6},
    ]
    assert join_tinyasr_words(words) == "Welcome to Zorvia.\n\nSecond paragraph."
    segs = group_tinyasr_segments(words)
    assert len(segs) == 2
    assert segs[0].text == "Welcome to Zorvia."
    assert segs[1].text == "Second paragraph."
    assert segs[0].start == 0.1 and segs[0].end == 1.0


def test_tinyasr_transcriber_mocked_context_and_decode() -> None:
    transcriber = TinyASRTranscriber(lib_path=Path("/fake/libtinyasr.so"))
    fake_lib = mock.MagicMock()
    fake_lib.tinyasr_file_new.return_value = 123
    fake_payload = json.dumps(
        [
            {"text": "Welcome", "start": 0.0, "end": 0.4},
            {"text": "to", "start": 0.4, "end": 0.5},
            {"text": "Zorvia.", "start": 0.5, "end": 0.9},
        ]
    ).encode("utf-8")
    # Return payload once after finish, None otherwise
    fake_lib.tinyasr_file_next.side_effect = [None, fake_payload, None]
    transcriber._lib = fake_lib
    transcriber._models_ptr = 456

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = Path(tf.name)
    try:
        sf.write(wav_path, np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
        res = transcriber.transcribe(wav_path, language="en", context="Zorvia")
    finally:
        wav_path.unlink(missing_ok=True)
        transcriber._models_ptr = None

    assert res.engine == "tinyasr"
    assert res.text == "Welcome to Zorvia."
    assert len(res.segments) == 1
    fake_lib.tinyasr_file_set_context.assert_called_once()
    fake_lib.tinyasr_file_free.assert_called_once_with(123)


def test_cli_parser_subcommands() -> None:
    ap = build_parser()
    a1 = ap.parse_args(["say", "Hello", "--voice", "male", "-o", "out.wav"])
    assert a1.command == "say" and a1.voice == "male" and a1.engine == "auto" and a1.stt_engine == "auto"
    a2 = ap.parse_args(["podcast", "ep.txt", "-o", "ep.mp3", "--speaker", "host=ref.wav"])
    assert a2.command == "podcast" and a2.speaker == ["host=ref.wav"]
    a3 = ap.parse_args(["--stt-engine", "tinyasr", "listen", "clip.wav", "--format", "srt", "--context", "Zorvia"])
    assert a3.command == "listen" and a3.stt_engine == "tinyasr" and a3.format == "srt" and a3.context == "Zorvia"
    a4 = ap.parse_args(["--engine", "caramel", "say", "Hi", "--tone", "excited", "--best-of", "4", "--stream"])
    assert a4.engine == "caramel" and a4.tone == "excited" and a4.best_of == 4 and a4.stream is True
