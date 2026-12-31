"""Shared protocols and dataclasses for utang TTS & STT engines."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class VoiceInfo:
    id: str
    gender: str
    accent: str
    description: str


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    language: str
    duration_s: float
    elapsed_s: float
    engine: str
    model: str
    segments: list[TranscriptSegment] = field(default_factory=list)

    @property
    def realtime_x(self) -> float:
        return round(self.duration_s / max(self.elapsed_s, 1e-4), 2)

    def to_srt(self) -> str:
        def _fmt(sec: float) -> str:
            ms = int(round(max(0.0, sec) * 1000))
            h, rem = divmod(ms, 3_600_000)
            m, rem = divmod(rem, 60_000)
            s, ms = divmod(rem, 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

        segs = self.segments or [TranscriptSegment(0.0, self.duration_s, self.text)]
        blocks = []
        for idx, seg in enumerate(segs, 1):
            blocks.append(f"{idx}\n{_fmt(seg.start)} --> {_fmt(seg.end)}\n{seg.text.strip()}\n")
        return "\n".join(blocks)


class SpeechEngine(Protocol):
    name: str
    tts_model_id: str
    stt_model_id: str
    sample_rate: int
    supports_voice_cloning: bool
    supports_expressive_tags: bool

    def list_voices(self) -> list[VoiceInfo]: ...

    def synthesize(
        self,
        text: str,
        voice: str = "female",
        ref_audio: Path | None = None,
        speed: float = 1.0,
    ) -> tuple[np.ndarray, int]: ...

    def transcribe(
        self,
        audio_path: Path,
        language: str = "en",
        context: str | None = None,
    ) -> TranscriptResult: ...
