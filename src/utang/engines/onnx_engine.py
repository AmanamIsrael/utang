"""Cross-platform CPU/Docker engine: Kokoro-82M ONNX (TTS) + Faster-Whisper int8 (STT)."""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from utang.audio import ensure_wav_16k, fade_edges, trim_silence
from utang.engines.base import TranscriptResult, TranscriptSegment, VoiceInfo
from utang.engines.tinyasr_stt import DEFAULT_MODEL_FILE as TINYASR_DEFAULT_MODEL, TinyASRTranscriber
from utang.text import strip_expressive_tags

KOKORO_RELEASE_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
KOKORO_MODEL_FILE = "kokoro-v1.0.onnx" if os.environ.get("UTANG_KOKORO_FP32") == "1" else "kokoro-v1.0.int8.onnx"
KOKORO_VOICES_FILE = "voices-v1.0.bin"

DEFAULT_STT_MODEL = os.environ.get("UTANG_ONNX_STT_MODEL", "base.en")

VOICE_MAP: dict[str, tuple[str, str]] = {
    "female": ("af_heart", "en-us"),
    "male": ("am_michael", "en-us"),
    "female-uk": ("bf_emma", "en-gb"),
    "male-uk": ("bm_george", "en-gb"),
}

BUILTIN_VOICES: list[VoiceInfo] = [
    VoiceInfo(id="female", gender="female", accent="en-US", description="Warm, clear American female narrator (af_heart)."),
    VoiceInfo(id="male", gender="male", accent="en-US", description="Resonant, clear American male narrator (am_michael)."),
    VoiceInfo(id="female-uk", gender="female", accent="en-GB", description="Crisp British female narrator (bf_emma)."),
    VoiceInfo(id="male-uk", gender="male", accent="en-GB", description="Broadcast British male narrator (bm_george)."),
]


def get_cache_dir() -> Path:
    base = Path(os.environ.get("UTANG_CACHE_DIR", Path.home() / ".cache" / "utang"))
    base.mkdir(parents=True, exist_ok=True)
    return base


def _download_if_missing(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)
    return dst


class ONNXEngine:
    name = "onnx"
    supports_voice_cloning = False
    supports_expressive_tags = False

    def __init__(
        self,
        tts_model_id: str | None = None,
        stt_model_id: str | None = None,
        stt_engine: str = "whisper",
    ) -> None:
        self.tts_model_id = tts_model_id or KOKORO_MODEL_FILE
        self.stt_engine = stt_engine
        if stt_engine == "tinyasr":
            self.stt_model_id = stt_model_id or f"tinyasr/{TINYASR_DEFAULT_MODEL}"
        else:
            self.stt_model_id = stt_model_id or DEFAULT_STT_MODEL
        self.sample_rate = 24000
        self._kokoro = None
        self._whisper = None
        self._tinyasr: TinyASRTranscriber | None = None

    def list_voices(self) -> list[VoiceInfo]:
        return list(BUILTIN_VOICES)

    def _get_tts(self):
        if self._kokoro is None:
            from kokoro_onnx import Kokoro

            cache = get_cache_dir() / "kokoro"
            model_path = _download_if_missing(f"{KOKORO_RELEASE_BASE}/{self.tts_model_id}", cache / self.tts_model_id)
            voices_path = _download_if_missing(f"{KOKORO_RELEASE_BASE}/{KOKORO_VOICES_FILE}", cache / KOKORO_VOICES_FILE)
            self._kokoro = Kokoro(str(model_path), str(voices_path))
        return self._kokoro

    def _get_stt(self):
        if self._whisper is None:
            from faster_whisper import WhisperModel

            threads = int(os.environ.get("UTANG_CPU_THREADS", min(4, os.cpu_count() or 4)))
            cache_dir = str(get_cache_dir() / "whisper")
            self._whisper = WhisperModel(
                self.stt_model_id,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
                download_root=cache_dir,
            )
        return self._whisper

    def synthesize(
        self,
        text: str,
        voice: str = "female",
        ref_audio: Path | None = None,
        speed: float = 1.0,
    ) -> tuple[np.ndarray, int]:
        if ref_audio is not None:
            raise ValueError(
                "Zero-shot --ref voice cloning requires the Apple Silicon MLX engine; "
                "use built-in voices (female, male, female-uk, male-uk) on the ONNX engine."
            )
        kokoro = self._get_tts()
        v_key = voice.lower().strip()
        if v_key in VOICE_MAP:
            k_voice, lang = VOICE_MAP[v_key]
        else:
            k_voice = voice
            lang = "en-gb" if voice.startswith(("bf_", "bm_")) else "en-us"

        spoken = strip_expressive_tags(text)
        if not spoken:
            return np.zeros(0, dtype=np.float32), self.sample_rate
        samples, sr = kokoro.create(spoken, voice=k_voice, speed=float(speed), lang=lang)
        wav = np.asarray(samples, dtype=np.float32).reshape(-1)
        self.sample_rate = int(sr)
        return fade_edges(trim_silence(wav, self.sample_rate), self.sample_rate), self.sample_rate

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
            audio_arr, _ = sf.read(str(wav16), dtype="float32", always_2d=False)
            if audio_arr.ndim > 1:
                audio_arr = audio_arr.mean(axis=1)
            dur = len(audio_arr) / 16000.0
            model = self._get_stt()
            t0 = time.perf_counter()
            kwargs: dict = {"language": language, "beam_size": 3, "vad_filter": True}
            if context and context.strip():
                kwargs["initial_prompt"] = context.strip()
            raw_segs, info = model.transcribe(audio_arr, **kwargs)
            segments: list[TranscriptSegment] = []
            parts: list[str] = []
            for seg in raw_segs:
                txt = seg.text.strip()
                if txt:
                    parts.append(txt)
                    segments.append(TranscriptSegment(start=float(seg.start), end=float(seg.end), text=txt))
            elapsed = time.perf_counter() - t0
            return TranscriptResult(
                text=" ".join(parts).strip(),
                language=getattr(info, "language", language) or language,
                duration_s=round(dur, 2),
                elapsed_s=round(elapsed, 3),
                engine=self.name,
                model=self.stt_model_id,
                segments=segments,
            )
        finally:
            if is_temp:
                wav16.unlink(missing_ok=True)
