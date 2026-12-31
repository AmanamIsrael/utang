"""Optional Apple Silicon MLX engine for Caramel-2 (naklecha/caramel-2, Apache 2.0)."""

from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path
from typing import Iterator

import numpy as np

from utang.audio import fade_edges, trim_silence
from utang.engines.base import TranscriptResult, VoiceInfo
from utang.engines.tinyasr_stt import DEFAULT_MODEL_FILE as TINYASR_DEFAULT_MODEL, TinyASRTranscriber
from utang.text import strip_expressive_tags

CARAMEL_REPO_ID = os.environ.get("UTANG_CARAMEL_MODEL", "naklecha/caramel-2")
CARAMEL_WEIGHT_FILES = (
    "config.json",
    "tokenizer.json",
    "model.safetensors",
    "vocoder.safetensors",
    "voices.safetensors",
)

CARAMEL_TONES = ("normal", "thinking", "happy", "excited", "serious", "shout")

VOICE_MAP: dict[str, str] = {
    "female": "caramel-2-female",
    "male": "caramel-2-male",
    "caramel-2-female": "caramel-2-female",
    "caramel-2-male": "caramel-2-male",
}

BUILTIN_VOICES: list[VoiceInfo] = [
    VoiceInfo(
        id="female",
        gender="female",
        accent="en-US",
        description="Conversational 48 kHz female voice (caramel-2-female, supports --tone and --stream).",
    ),
    VoiceInfo(
        id="male",
        gender="male",
        accent="en-US",
        description="Conversational 48 kHz male voice (caramel-2-male, supports --tone and --stream).",
    ),
]


def get_caramel_cache_dir() -> Path:
    base = Path(os.environ.get("UTANG_CACHE_DIR", Path.home() / ".cache" / "utang"))
    target = base / "caramel-2"
    target.mkdir(parents=True, exist_ok=True)
    return target


def normalize_caramel_text(text: str) -> str:
    """Normalize text for Caramel-2 to avoid garbled syllables on em/en-dashes."""
    cleaned = strip_expressive_tags(text)
    # Em-dashes / en-dashes / spaced double-hyphens cause garbled syllables in Caramel-2:
    # replace clause-break dashes with commas (or drop duplicate punctuation cleanly).
    cleaned = re.sub(r"\s*[—–]\s*", ", ", cleaned)
    cleaned = re.sub(r"\s+--\s+", ", ", cleaned)
    cleaned = re.sub(r"([.!?])\s*,+", r"\1", cleaned)
    cleaned = re.sub(r",\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s+([,.;!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned


def ensure_caramel_weights(cache_dir: Path | None = None, repo_id: str = CARAMEL_REPO_ID) -> Path:
    """Lazy-download the 5 Caramel-2 weight files (~2.2 GB) into UTANG_CACHE_DIR/caramel-2."""
    target = cache_dir or get_caramel_cache_dir()
    target.mkdir(parents=True, exist_ok=True)
    missing = [f for f in CARAMEL_WEIGHT_FILES if not (target / f).exists()]
    if not missing:
        return target

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    for filename in missing:
        hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(target),
        )
    return target


class CaramelSpeechEngine:
    name = "caramel"
    supports_voice_cloning = False
    supports_expressive_tags = False

    def __init__(
        self,
        tts_model_id: str | None = None,
        stt_model_id: str | None = None,
        stt_engine: str = "whisper",
        tone: str = "normal",
        best_of: int = 1,
        stream: bool = False,
        steps: int | None = None,
    ) -> None:
        if tone not in CARAMEL_TONES:
            raise ValueError(f"Unknown Caramel-2 tone '{tone}'. Choose from: {', '.join(CARAMEL_TONES)}.")
        if not (1 <= int(best_of) <= 4):
            raise ValueError("--best-of must be between 1 and 4.")

        self.tts_model_id = tts_model_id or CARAMEL_REPO_ID
        self.stt_engine = stt_engine
        if stt_engine == "tinyasr":
            self.stt_model_id = stt_model_id or f"tinyasr/{TINYASR_DEFAULT_MODEL}"
        else:
            self.stt_model_id = stt_model_id or "mlx-community/whisper-large-v3-turbo-4bit"
        self.sample_rate = 48000
        self.tone = tone
        self.best_of = int(best_of)
        self.stream_mode = bool(stream)
        self.steps = steps
        self._runtime = None
        self._stt_delegate = None
        self._tinyasr: TinyASRTranscriber | None = None

    def list_voices(self) -> list[VoiceInfo]:
        return list(BUILTIN_VOICES)

    def _get_runtime(self):
        if self._runtime is None:
            weights_dir = ensure_caramel_weights(repo_id=self.tts_model_id)
            from utang.engines._caramel_runtime import CaramelEngine as _CaramelRuntime

            self._runtime = _CaramelRuntime(weights_dir=weights_dir)
        return self._runtime

    def _resolve_voice(self, voice: str) -> str:
        key = voice.lower().strip()
        if key in VOICE_MAP:
            return VOICE_MAP[key]
        raise ValueError(f"Unknown Caramel-2 voice '{voice}'. Choose 'female' or 'male'.")

    def stream_chunks(
        self,
        text: str,
        voice: str = "female",
        tone: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield 48 kHz mono chunks as Caramel-2 streams (steps=7, ~148 ms TTFA on M3 Pro)."""
        spoken = normalize_caramel_text(text)
        if not spoken:
            return
        rt = self._get_runtime()
        v = self._resolve_voice(voice)
        active_tone = tone or self.tone
        if active_tone not in CARAMEL_TONES:
            raise ValueError(f"Unknown Caramel-2 tone '{active_tone}'. Choose from: {', '.join(CARAMEL_TONES)}.")
        yield from rt.stream(spoken, voice=v, style=active_tone, steps=self.steps or 7)

    def synthesize(
        self,
        text: str,
        voice: str = "female",
        ref_audio: Path | None = None,
        speed: float = 1.0,
    ) -> tuple[np.ndarray, int]:
        if ref_audio is not None:
            raise ValueError(
                "Caramel-2 does not support zero-shot --ref voice cloning; "
                "use --engine mlx (default on Apple Silicon) for voice cloning."
            )
        spoken = normalize_caramel_text(text)
        if not spoken:
            return np.zeros(0, dtype=np.float32), self.sample_rate

        rt = self._get_runtime()
        v = self._resolve_voice(voice)

        if self.stream_mode:
            parts = list(rt.stream(spoken, voice=v, style=self.tone, steps=self.steps or 7))
            wav = np.concatenate([np.asarray(p, dtype=np.float32).reshape(-1) for p in parts]) if parts else np.zeros(0, dtype=np.float32)
        else:
            wav = rt.synthesize_array(
                spoken,
                voice=v,
                steps=self.steps or 16,
                style=self.tone,
                best_of=self.best_of,
            )

        if wav.size == 0:
            return wav, self.sample_rate
        return fade_edges(trim_silence(wav, self.sample_rate), self.sample_rate), self.sample_rate

    def transcribe(
        self,
        audio_path: Path,
        language: str = "en",
        context: str | None = None,
    ) -> TranscriptResult:
        """Delegate STT to tinyasr or MLX Whisper; Caramel-2 itself is TTS-only."""
        if self.stt_engine == "tinyasr":
            if self._tinyasr is None:
                model_file = self.stt_model_id.removeprefix("tinyasr/") if "/" in self.stt_model_id else self.stt_model_id
                self._tinyasr = TinyASRTranscriber(model_file=model_file)
            return self._tinyasr.transcribe(Path(audio_path), language=language, context=context)

        if self._stt_delegate is None:
            if importlib.util.find_spec("mlx_audio") is not None:
                from utang.engines.mlx_engine import MLXEngine

                self._stt_delegate = MLXEngine(stt_model_id=self.stt_model_id)
            else:
                raise RuntimeError(
                    "Caramel-2 is a TTS-only engine. Install `utang[mlx]` or `utang[cpu]` "
                    "and run `utang listen` with `--engine auto`."
                )
        return self._stt_delegate.transcribe(Path(audio_path), language=language, context=context)
