"""Audio post-processing, mastering, encoding, and local playback helpers."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def trim_silence(
    wav: np.ndarray,
    sr: int,
    threshold_db: float = -45.0,
    pad_ms: float = 45.0,
) -> np.ndarray:
    """Trim leading and trailing silence while preserving a short natural pad."""
    if wav.size < int(sr * 0.12):
        return wav.astype(np.float32, copy=False)
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-5:
        return wav.astype(np.float32, copy=False)
    thr = peak * (10.0 ** (threshold_db / 20.0))
    idx = np.where(np.abs(wav) > thr)[0]
    if idx.size == 0:
        return wav.astype(np.float32, copy=False)
    pad = int(sr * pad_ms / 1000.0)
    start = max(0, int(idx[0]) - pad)
    end = min(len(wav), int(idx[-1]) + pad)
    return wav[start:end].astype(np.float32, copy=False)


def fade_edges(wav: np.ndarray, sr: int, fade_ms: float = 10.0) -> np.ndarray:
    """Apply short linear fade-in/out to prevent clicks between stitched chunks."""
    n = min(len(wav) // 4, int(sr * fade_ms / 1000.0))
    if n <= 1:
        return wav.astype(np.float32, copy=False)
    out = wav.astype(np.float32, copy=True)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    out[:n] *= ramp
    out[-n:] *= ramp[::-1]
    return out


def master_audio(
    wav: np.ndarray,
    target_rms_db: float = -17.5,
    ceiling: float = 0.90,
) -> np.ndarray:
    """Normalize active speech RMS loudness with a gentle soft-clipping ceiling."""
    w = np.asarray(wav, dtype=np.float32).reshape(-1)
    if w.size == 0:
        return w
    active = w[np.abs(w) > 0.0056]
    rms = float(np.sqrt(np.mean(active**2))) if active.size > 100 else float(np.sqrt(np.mean(w**2)))
    if rms > 1e-6:
        gain = min(6.0, (10.0 ** (target_rms_db / 20.0)) / rms)
        w = w * gain
    knee = 0.82
    over = np.abs(w) > knee
    if np.any(over):
        sign = np.sign(w[over])
        excess = (np.abs(w[over]) - knee) / max(1e-6, ceiling - knee)
        w[over] = sign * (knee + (ceiling - knee) * np.tanh(excess))
    peak = float(np.max(np.abs(w)))
    if peak > ceiling:
        w = w * (ceiling / peak)
    return w.astype(np.float32)


def silence(seconds: float, sr: int) -> np.ndarray:
    """Create a mono float32 silence buffer of exact duration."""
    n = max(0, int(round(seconds * sr)))
    return np.zeros(n, dtype=np.float32)


def write_audio(path: Path, wav: np.ndarray, sr: int) -> Path:
    """Write WAV directly, or encode MP3/M4A/OGG via ffmpeg if requested by extension."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".wav"
    if ext == ".wav":
        sf.write(path, wav, sr, subtype="PCM_16")
        return path

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"ffmpeg is required to write {ext} files (or use .wav).")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        sf.write(tmp_path, wav, sr, subtype="PCM_16")
        codec_args: list[str]
        if ext == ".mp3":
            codec_args = ["-c:a", "libmp3lame", "-b:a", "192k"]
        elif ext in {".m4a", ".aac"}:
            codec_args = ["-c:a", "aac", "-b:a", "192k"]
        elif ext == ".ogg":
            codec_args = ["-c:a", "libvorbis", "-q:a", "5"]
        else:
            codec_args = []
        subprocess.run(
            [ffmpeg, "-y", "-i", str(tmp_path), *codec_args, str(path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def ensure_wav_16k(src: Path) -> tuple[Path, bool]:
    """Ensure an audio file is 16 kHz mono WAV for STT. Returns (path, is_temp)."""
    src = Path(src)
    if src.suffix.lower() == ".wav":
        try:
            info = sf.info(str(src))
            if info.samplerate == 16000 and info.channels == 1:
                return src, False
        except Exception:
            pass

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        if src.suffix.lower() == ".wav":
            return src, False
        raise RuntimeError("ffmpeg is required to transcribe non-WAV audio files.")

    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    subprocess.run(
        [ffmpeg, "-y", "-i", str(src), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(tmp_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return tmp_path, True


def play_audio(path: Path) -> None:
    """Play an audio file locally when a player is available."""
    if sys.platform == "darwin" and shutil.which("afplay"):
        subprocess.run(["afplay", str(path)], check=True)
        return
    for cmd in ("ffplay", "paplay", "aplay"):
        exe = shutil.which(cmd)
        if exe:
            args = [exe, "-nodisp", "-autoexit", str(path)] if cmd == "ffplay" else [exe, str(path)]
            subprocess.run(args, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
    raise RuntimeError("No local audio player found (afplay, ffplay, paplay, or aplay).")
