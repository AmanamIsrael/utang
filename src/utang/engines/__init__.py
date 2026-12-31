"""Engine auto-detection and factory."""

from __future__ import annotations

import importlib.util
import os
import platform

from utang.engines.base import SpeechEngine
from utang.engines.tinyasr_stt import find_tinyasr_library


def detect_engine() -> str:
    """Choose the default local speech backend (`mlx` on Apple Silicon, `onnx` on Linux/Docker).

    Caramel-2 is strictly opt-in via `--engine caramel` or `UTANG_ENGINE=caramel`.
    """
    forced = os.environ.get("UTANG_ENGINE", "").strip().lower()
    if forced in {"mlx", "onnx", "caramel"}:
        return forced

    if platform.system() == "Darwin" and platform.machine() == "arm64":
        if importlib.util.find_spec("mlx_audio") is not None:
            return "mlx"

    if importlib.util.find_spec("kokoro_onnx") is not None or importlib.util.find_spec("faster_whisper") is not None:
        return "onnx"

    if importlib.util.find_spec("mlx_audio") is not None:
        return "mlx"

    raise RuntimeError(
        "No default speech backend installed. Install `utang[mlx]` (Apple Silicon Mac) "
        "or `utang[cpu]` (Linux / Docker). For Caramel-2, install `utang[caramel]` and pass `--engine caramel`."
    )


def detect_stt_engine(tts_engine: str, requested: str = "auto") -> str:
    """Resolve the STT backend (`tinyasr` or `whisper`).

    - Explicit `--stt-engine` or `UTANG_STT_ENGINE` always wins.
    - On Linux/Docker (`onnx`), defaults to `tinyasr` when `libtinyasr` is installed
      (prebuilt in Docker), falling back to `whisper` (`faster-whisper`).
    - On Apple Silicon (`mlx`/`caramel`), defaults to `whisper` (`whisper-large-v3-turbo-4bit`)
      so native installs require zero Rust toolchain while `--stt-engine tinyasr` stays opt-in.
    """
    req = requested.lower().strip()
    if req in {"tinyasr", "whisper"}:
        return req
    if req != "auto":
        raise ValueError(f"Unknown STT engine '{requested}'. Expected 'auto', 'tinyasr', or 'whisper'.")

    forced = os.environ.get("UTANG_STT_ENGINE", "").strip().lower()
    if forced in {"tinyasr", "whisper"}:
        return forced

    if tts_engine == "onnx" and find_tinyasr_library() is not None:
        return "tinyasr"

    return "whisper"


def load_engine(
    engine_name: str = "auto",
    tts_model: str | None = None,
    stt_model: str | None = None,
    *,
    stt_engine: str = "auto",
    tone: str = "normal",
    best_of: int = 1,
    stream: bool = False,
) -> SpeechEngine:
    chosen = detect_engine() if engine_name == "auto" else engine_name.lower().strip()
    resolved_stt = detect_stt_engine(chosen, stt_engine)
    if chosen == "mlx":
        from utang.engines.mlx_engine import MLXEngine

        return MLXEngine(tts_model_id=tts_model, stt_model_id=stt_model, stt_engine=resolved_stt)
    if chosen == "onnx":
        from utang.engines.onnx_engine import ONNXEngine

        return ONNXEngine(tts_model_id=tts_model, stt_model_id=stt_model, stt_engine=resolved_stt)
    if chosen == "caramel":
        from utang.engines.caramel_engine import CaramelSpeechEngine

        return CaramelSpeechEngine(
            tts_model_id=tts_model,
            stt_model_id=stt_model,
            stt_engine=resolved_stt,
            tone=tone,
            best_of=best_of,
            stream=stream,
        )
    raise ValueError(f"Unknown engine '{engine_name}'. Expected 'auto', 'mlx', 'onnx', or 'caramel'.")
