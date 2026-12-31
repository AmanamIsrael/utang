"""utang — fast local English TTS & STT for Apple Silicon (MLX) and Docker/Linux (ONNX)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from utang.audio import master_audio, silence, write_audio
from utang.engines import detect_engine, load_engine
from utang.engines.base import SpeechEngine, TranscriptResult
from utang.text import Segment, parse_document, parse_podcast_script, split_chunks

__version__ = "0.1.0"


@dataclass(frozen=True)
class RenderResult:
    output: str
    engine: str
    model: str
    sample_rate: int
    segments: int
    duration_s: float
    elapsed_s: float
    realtime_x: float

    def to_dict(self) -> dict:
        return asdict(self)


def _render_segments(
    engine: SpeechEngine,
    segments: list[Segment],
    out_path: Path,
    speaker_refs: dict[str, Path] | None = None,
    speed: float = 1.0,
) -> RenderResult:
    if not segments:
        raise ValueError("No speakable text found.")

    refs = speaker_refs or {}
    pieces: list[np.ndarray] = []
    sr = engine.sample_rate
    speech_count = 0

    t0 = time.perf_counter()
    for seg in segments:
        if seg.kind == "pause":
            if pieces:
                pieces.append(silence(seg.pause_sec, sr))
            continue

        ref_path = refs.get(seg.voice.lower())
        wav, sr = engine.synthesize(seg.text, voice=seg.voice, ref_audio=ref_path, speed=speed)
        if wav.size == 0:
            continue
        pieces.append(master_audio(wav, target_rms_db=-18.5))
        if seg.after_pause_sec > 0:
            pieces.append(silence(seg.after_pause_sec, sr))
        speech_count += 1

    if not pieces:
        raise RuntimeError("TTS engine produced empty audio.")

    # Trim trailing pause after final utterance
    if segments[-1].kind == "speech" and len(pieces) >= 2:
        pieces.pop()

    full = master_audio(np.concatenate(pieces), target_rms_db=-17.5)
    elapsed = time.perf_counter() - t0
    saved = write_audio(out_path, full, sr)
    dur = len(full) / float(sr)

    return RenderResult(
        output=str(saved),
        engine=engine.name,
        model=engine.tts_model_id,
        sample_rate=sr,
        segments=speech_count,
        duration_s=round(dur, 2),
        elapsed_s=round(elapsed, 2),
        realtime_x=round(dur / max(elapsed, 1e-4), 2),
    )


def speak(
    text: str,
    out_path: Path,
    voice: str = "female",
    ref_audio: Path | None = None,
    speed: float = 1.0,
    engine: SpeechEngine | None = None,
) -> RenderResult:
    eng = engine or load_engine()
    chunks = split_chunks(text, max_chars=240)
    segs = [Segment(kind="speech", voice=voice, text=c, after_pause_sec=0.22) for c in chunks]
    refs = {voice.lower(): ref_audio} if ref_audio else {}
    return _render_segments(eng, segs, out_path, speaker_refs=refs, speed=speed)


def read_document(
    text: str,
    out_path: Path,
    voice: str = "female",
    ref_audio: Path | None = None,
    speed: float = 1.0,
    markdown: bool = True,
    engine: SpeechEngine | None = None,
) -> RenderResult:
    eng = engine or load_engine()
    segs = parse_document(text, voice=voice, max_chars=240, markdown=markdown)
    refs = {voice.lower(): ref_audio} if ref_audio else {}
    return _render_segments(eng, segs, out_path, speaker_refs=refs, speed=speed)


def render_podcast(
    script_text: str,
    out_path: Path,
    default_voice: str = "female",
    speaker_refs: dict[str, Path] | None = None,
    speed: float = 1.0,
    engine: SpeechEngine | None = None,
) -> RenderResult:
    eng = engine or load_engine()
    known = {v.id for v in eng.list_voices()}
    if speaker_refs:
        known.update(speaker_refs.keys())
    segs = parse_podcast_script(script_text, known_voices=known, default_voice=default_voice)
    refs_norm = {k.lower(): v for k, v in (speaker_refs or {}).items()}
    return _render_segments(eng, segs, out_path, speaker_refs=refs_norm, speed=speed)


def transcribe(
    audio_path: Path,
    language: str = "en",
    context: str | None = None,
    engine: SpeechEngine | None = None,
) -> TranscriptResult:
    eng = engine or load_engine()
    return eng.transcribe(Path(audio_path), language=language, context=context)


__all__ = [
    "RenderResult",
    "TranscriptResult",
    "detect_engine",
    "load_engine",
    "read_document",
    "render_podcast",
    "speak",
    "transcribe",
]
