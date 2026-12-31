"""Apple Silicon MLX engine: Chatterbox-Turbo 8-bit (TTS) + Whisper Large v3 Turbo 4-bit (STT)."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from utang.audio import ensure_wav_16k, fade_edges, trim_silence
from utang.engines.base import TranscriptResult, TranscriptSegment, VoiceInfo
from utang.engines.tinyasr_stt import DEFAULT_MODEL_FILE as TINYASR_DEFAULT_MODEL, TinyASRTranscriber

DEFAULT_TTS_MODEL = os.environ.get("UTANG_MLX_TTS_MODEL", "mlx-community/chatterbox-turbo-8bit")
DEFAULT_STT_MODEL = os.environ.get("UTANG_MLX_STT_MODEL", "mlx-community/whisper-large-v3-turbo-4bit")

VOICES_DIR = Path(__file__).resolve().parent.parent / "voices"

BUILTIN_VOICES: list[VoiceInfo] = [
    VoiceInfo(
        id="female",
        gender="female",
        accent="en-US",
        description="Crisp studio female English narrator (Chatterbox-Turbo built-in).",
    ),
    VoiceInfo(
        id="male",
        gender="male",
        accent="en-US",
        description="Clear broadcast male English narrator (synthetic Apache-2.0 reference).",
    ),
]


class MLXEngine:
    name = "mlx"
    supports_voice_cloning = True
    supports_expressive_tags = True

    def __init__(
        self,
        tts_model_id: str | None = None,
        stt_model_id: str | None = None,
        stt_engine: str = "whisper",
    ) -> None:
        self.tts_model_id = tts_model_id or DEFAULT_TTS_MODEL
        self.stt_engine = stt_engine
        if stt_engine == "tinyasr":
            self.stt_model_id = stt_model_id or f"tinyasr/{TINYASR_DEFAULT_MODEL}"
        else:
            self.stt_model_id = stt_model_id or DEFAULT_STT_MODEL
        self.sample_rate = 24000
        self._tts = None
        self._stt = None
        self._tinyasr: TinyASRTranscriber | None = None
        self._default_conds = None
        self._cond_cache: dict[str, object] = {}

    def list_voices(self) -> list[VoiceInfo]:
        return list(BUILTIN_VOICES)

    def _get_tts(self):
        if self._tts is None:
            from mlx_audio.tts.utils import load_model

            self._tts = load_model(self.tts_model_id)
            self.sample_rate = int(getattr(self._tts, "sample_rate", 24000))
            self._default_conds = getattr(self._tts, "_conds", None)
        return self._tts

    def _get_stt(self):
        if self._stt is None:
            from mlx_audio.stt.utils import load_model

            self._stt = load_model(self.stt_model_id)
        return self._stt

    def _resolve_conditionals(self, model, voice: str, ref_audio: Path | None):
        if ref_audio is not None:
            key = f"ref:{Path(ref_audio).resolve()}"
            if key not in self._cond_cache:
                model.prepare_conditionals(str(ref_audio))
                self._cond_cache[key] = model._conds
            return self._cond_cache[key]

        v = voice.lower().strip()
        if v == "female":
            return self._default_conds
        if v == "male":
            key = "builtin:male"
            if key not in self._cond_cache:
                ref_path = VOICES_DIR / "male.wav"
                if not ref_path.exists():
                    raise FileNotFoundError(f"Bundled male voice reference missing: {ref_path}")
                model.prepare_conditionals(str(ref_path))
                self._cond_cache[key] = model._conds
            return self._cond_cache[key]

        # Allow passing a file path directly as --voice for convenience
        candidate = Path(voice)
        if candidate.is_file():
            return self._resolve_conditionals(model, "custom", candidate)

        raise ValueError(f"Unknown MLX voice '{voice}'. Use 'female', 'male', or pass --ref /path/to/voice.wav.")

    def synthesize(
        self,
        text: str,
        voice: str = "female",
        ref_audio: Path | None = None,
        speed: float = 1.0,
    ) -> tuple[np.ndarray, int]:
        model = self._get_tts()
        conds = self._resolve_conditionals(model, voice=voice, ref_audio=ref_audio)
        if conds is not None:
            model._conds = conds

        chunks = list(model.generate(text=text, temperature=0.75))
        if not chunks:
            return np.zeros(0, dtype=np.float32), self.sample_rate
        wav = np.concatenate([np.asarray(c.audio, dtype=np.float32).reshape(-1) for c in chunks])
        sr = int(getattr(chunks[0], "sample_rate", self.sample_rate))
        wav = fade_edges(trim_silence(wav, sr), sr)
        return wav, sr

    def transcribe(
        self,
        audio_path: Path,
        language: str = "en",
        context: str | None = None,
    ) -> TranscriptResult:
        if self.stt_engine == "tinyasr":
            if self._tinyasr is None:
                model_file = self.stt_model_id.removeprefix("tinyasr/") if "/" in self.stt_model_id else self.stt_model_id
                self._tinyasr = TinyASRTranscriber(model_file=model_file)
            return self._tinyasr.transcribe(Path(audio_path), language=language, context=context)

        wav16, is_temp = ensure_wav_16k(Path(audio_path))
        try:
            dur = float(sf.info(str(wav16)).duration)
            model = self._get_stt()
            t0 = time.perf_counter()
            out = model.generate(str(wav16), language=language)
            elapsed = time.perf_counter() - t0

            segments: list[TranscriptSegment] = []
            for seg in getattr(out, "segments", None) or []:
                if isinstance(seg, dict):
                    segments.append(
                        TranscriptSegment(
                            start=float(seg.get("start", 0.0)),
                            end=float(seg.get("end", 0.0)),
                            text=str(seg.get("text", "")).strip(),
                        )
                    )
                else:
                    segments.append(
                        TranscriptSegment(
                            start=float(getattr(seg, "start", 0.0)),
                            end=float(getattr(seg, "end", 0.0)),
                            text=str(getattr(seg, "text", "")).strip(),
                        )
                    )
            return TranscriptResult(
                text=str(getattr(out, "text", "")).strip(),
                language=str(getattr(out, "language", language) or language),
                duration_s=round(dur, 2),
                elapsed_s=round(elapsed, 3),
                engine=self.name,
                model=self.stt_model_id,
                segments=segments,
            )
        finally:
            if is_temp:
                wav16.unlink(missing_ok=True)
