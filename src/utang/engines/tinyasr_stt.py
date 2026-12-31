"""Native tinyasr (INT4 Zipformer) STT backend via ctypes C-ABI.

Uses dkaraush/tinyasr (Apache 2.0): ~34 MiB models, ~110-150x RT on Apple Silicon CPU,
built-in Silero VAD, word timestamps, automatic paragraph formatting (tinypar), and
context biasing for proper nouns / technical jargon.
"""

from __future__ import annotations

import ctypes
import gzip
import json
import os
import platform
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

from utang.audio import ensure_wav_16k
from utang.engines.base import TranscriptResult, TranscriptSegment

TINYASR_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
TINYASR_MODELS_BASE = f"https://raw.githubusercontent.com/dkaraush/tinyasr/{TINYASR_COMMIT}/models"

DEFAULT_MODEL_FILE = os.environ.get("UTANG_TINYASR_MODEL", "en-ru-uk.tzf")
VAD_MODEL_FILE = "silero_vad.onnx"
PARA_MODEL_FILE = "tinypar.tpar"


def get_tinyasr_cache_dir() -> Path:
    base = Path(os.environ.get("UTANG_CACHE_DIR", Path.home() / ".cache" / "utang"))
    target = base / "tinyasr"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _lib_filename() -> str:
    return "libtinyasr.dylib" if platform.system() == "Darwin" else "libtinyasr.so"


def find_tinyasr_library() -> Path | None:
    """Locate a prebuilt libtinyasr shared library if present."""
    env_path = os.environ.get("UTANG_TINYASR_LIB", "").strip()
    if env_path:
        p = Path(env_path).expanduser()
        if p.is_file():
            return p

    fname = _lib_filename()
    cache_base = Path(os.environ.get("UTANG_CACHE_DIR", Path.home() / ".cache" / "utang"))
    candidates = [
        cache_base / "tinyasr" / fname,
        Path("/usr/local/lib") / fname,
        Path("/usr/lib") / fname,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _download_gz_if_missing(url: str, dst: Path) -> Path:
    if dst.exists() and dst.stat().st_size > 1024:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    gz_tmp = dst.with_suffix(dst.suffix + ".gz.part")
    out_tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, gz_tmp)
        with gzip.open(gz_tmp, "rb") as src, open(out_tmp, "wb") as out:
            shutil.copyfileobj(src, out)
        out_tmp.replace(dst)
    finally:
        gz_tmp.unlink(missing_ok=True)
        out_tmp.unlink(missing_ok=True)
    return dst


def ensure_tinyasr_models(
    cache_dir: Path | None = None,
    model_file: str = DEFAULT_MODEL_FILE,
) -> tuple[Path, Path, Path]:
    """Lazy-download and decompress the ~34 MiB tinyasr English model, Silero VAD, and tinypar."""
    root = (cache_dir or get_tinyasr_cache_dir()) / "models"
    root.mkdir(parents=True, exist_ok=True)
    asr = _download_gz_if_missing(f"{TINYASR_MODELS_BASE}/{model_file}.gz", root / model_file)
    vad = _download_gz_if_missing(f"{TINYASR_MODELS_BASE}/{VAD_MODEL_FILE}.gz", root / VAD_MODEL_FILE)
    para = _download_gz_if_missing(f"{TINYASR_MODELS_BASE}/{PARA_MODEL_FILE}.gz", root / PARA_MODEL_FILE)
    return asr, vad, para


def join_tinyasr_words(words: list[dict]) -> str:
    """Join tinyasr word tokens while preserving paragraph breaks and join flags."""
    parts: list[str] = []
    for item in words:
        tok = str(item.get("text", ""))
        if not tok:
            continue
        if tok in ("\n", "\n\n"):
            if parts and not parts[-1].endswith("\n"):
                parts.append(tok)
        elif not parts or parts[-1].endswith("\n"):
            parts.append(tok)
        elif item.get("join"):
            parts.append(tok)
        else:
            parts.append(" " + tok)
    return "".join(parts).strip()


def group_tinyasr_segments(words: list[dict], max_words: int = 14) -> list[TranscriptSegment]:
    """Group word-level tinyasr timestamps into subtitle-ready sentence/clause segments."""
    segments: list[TranscriptSegment] = []
    buf: list[dict] = []

    def _flush() -> None:
        if not buf:
            return
        text = join_tinyasr_words(buf)
        if text:
            start = float(buf[0].get("start", 0.0))
            end = float(buf[-1].get("end", start))
            segments.append(TranscriptSegment(start=round(start, 3), end=round(max(end, start), 3), text=text))
        buf.clear()

    for w in words:
        tok = str(w.get("text", ""))
        if not tok:
            continue
        if tok in ("\n", "\n\n"):
            _flush()
            continue
        if buf:
            prev_end = float(buf[-1].get("end", 0.0))
            cur_start = float(w.get("start", prev_end))
            if cur_start - prev_end > 0.75:
                _flush()
        buf.append(w)
        if tok[-1] in ".!?" or len(buf) >= max_words:
            _flush()

    _flush()
    return segments


def _bind_lib(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.tinyasr_load_file.restype = ctypes.c_void_p
    lib.tinyasr_set_para_file.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.tinyasr_set_para_file.restype = ctypes.c_int
    lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.tinyasr_file_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t]
    lib.tinyasr_file_new.restype = ctypes.c_void_p
    lib.tinyasr_file_set_context.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_float,
    ]
    lib.tinyasr_file_push.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t]
    lib.tinyasr_file_finish.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_next.argtypes = [ctypes.c_void_p]
    lib.tinyasr_file_next.restype = ctypes.c_char_p
    lib.tinyasr_file_free.argtypes = [ctypes.c_void_p]
    lib.tinyasr_free.argtypes = [ctypes.c_void_p]
    return lib


class TinyASRTranscriber:
    """Offline file transcriber backed by libtinyasr (INT4 Zipformer + Silero VAD + tinypar)."""

    def __init__(
        self,
        model_file: str | None = None,
        lib_path: Path | None = None,
        threads: int | None = None,
        beam: int = 4,
    ) -> None:
        self.model_file = model_file or DEFAULT_MODEL_FILE
        self.lib_path = lib_path or find_tinyasr_library()
        self.threads = int(threads or os.environ.get("UTANG_CPU_THREADS", min(4, os.cpu_count() or 4)))
        self.beam = int(beam)
        self._lib = None
        self._models_ptr = None

    @property
    def model_label(self) -> str:
        return f"tinyasr/{self.model_file}"

    def _ensure_loaded(self) -> None:
        if self._models_ptr is not None:
            return
        if self.lib_path is None or not self.lib_path.is_file():
            raise RuntimeError(
                "libtinyasr shared library not found. Use the Docker image (prebuilt), "
                "or build dkaraush/tinyasr with `--features c-api` and set UTANG_TINYASR_LIB=/path/to/libtinyasr.dylib."
            )
        asr_path, vad_path, para_path = ensure_tinyasr_models(model_file=self.model_file)
        self._lib = _bind_lib(self.lib_path)
        err = ctypes.create_string_buffer(512)
        ptr = self._lib.tinyasr_load_file(str(asr_path).encode(), str(vad_path).encode(), err, 512)
        if not ptr:
            raise RuntimeError(f"tinyasr_load_file failed: {err.value.decode(errors='replace')}")
        ok = self._lib.tinyasr_set_para_file(ptr, str(para_path).encode(), err, 512)
        if ok != 1:
            self._lib.tinyasr_free(ptr)
            raise RuntimeError(f"tinyasr_set_para_file failed: {err.value.decode(errors='replace')}")
        self._lib.tinyasr_set_threads(ptr, max(1, self.threads))
        self._models_ptr = ptr

    def close(self) -> None:
        if self._lib is not None and self._models_ptr is not None:
            self._lib.tinyasr_free(self._models_ptr)
            self._models_ptr = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def transcribe(
        self,
        audio_path: Path,
        language: str = "en",
        context: str | None = None,
    ) -> TranscriptResult:
        self._ensure_loaded()
        assert self._lib is not None and self._models_ptr is not None

        wav16, is_temp = ensure_wav_16k(Path(audio_path))
        try:
            pcm, _ = sf.read(str(wav16), dtype="float32", always_2d=False)
            if pcm.ndim > 1:
                pcm = pcm.mean(axis=1)
            pcm = np.ascontiguousarray(pcm, dtype=np.float32)
            dur = len(pcm) / 16000.0

            err = ctypes.create_string_buffer(512)
            t0 = time.perf_counter()
            f_ptr = self._lib.tinyasr_file_new(
                self._models_ptr,
                (language or "en").encode(),
                self.beam,
                err,
                512,
            )
            if not f_ptr:
                raise RuntimeError(f"tinyasr_file_new failed: {err.value.decode(errors='replace')}")

            words: list[dict] = []
            try:
                if context and context.strip():
                    self._lib.tinyasr_file_set_context(
                        f_ptr,
                        context.strip().encode(),
                        None,
                        None,
                        ctypes.c_float(1.5),
                    )
                step = 16000 * 4  # 4-second chunks keep RAM bounded (~2-3 MiB)
                for offset in range(0, len(pcm), step):
                    chunk = pcm[offset : offset + step]
                    self._lib.tinyasr_file_push(
                        f_ptr,
                        chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        len(chunk),
                    )
                    while True:
                        raw = self._lib.tinyasr_file_next(f_ptr)
                        if not raw:
                            break
                        words.extend(json.loads(raw.decode("utf-8")))
                self._lib.tinyasr_file_finish(f_ptr)
                while True:
                    raw = self._lib.tinyasr_file_next(f_ptr)
                    if not raw:
                        break
                    words.extend(json.loads(raw.decode("utf-8")))
            finally:
                self._lib.tinyasr_file_free(f_ptr)

            elapsed = time.perf_counter() - t0
            return TranscriptResult(
                text=join_tinyasr_words(words),
                language=language or "en",
                duration_s=round(dur, 2),
                elapsed_s=round(elapsed, 3),
                engine="tinyasr",
                model=self.model_label,
                segments=group_tinyasr_segments(words),
            )
        finally:
            if is_temp:
                wav16.unlink(missing_ok=True)
