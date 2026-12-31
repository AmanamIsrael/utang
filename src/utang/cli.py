"""Command-line interface for utang — local English TTS & STT for humans and coding agents."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path

from utang import __version__, detect_engine, load_engine, read_document, render_podcast, speak, transcribe
from utang.audio import play_audio
from utang.engines import detect_stt_engine
from utang.engines.caramel_engine import CARAMEL_TONES
from utang.engines.tinyasr_stt import find_tinyasr_library


def _parse_speaker_refs(pairs: list[str] | None) -> dict[str, Path]:
    refs: dict[str, Path] = {}
    for item in pairs or []:
        if "=" not in item:
            raise SystemExit(f"Invalid --speaker '{item}'. Expected NAME=/path/to/ref.wav.")
        name, raw_path = item.split("=", 1)
        p = Path(raw_path).expanduser()
        if not p.is_file():
            raise SystemExit(f"Speaker reference audio not found: {p}")
        refs[name.strip().lower()] = p
    return refs


def _read_text_arg(value: str) -> str:
    if value == "-":
        return sys.stdin.read()
    return value


def _load_tts_engine(args: argparse.Namespace):
    return load_engine(
        args.engine,
        tts_model=args.tts_model,
        stt_model=args.stt_model,
        stt_engine=args.stt_engine,
        tone=getattr(args, "tone", "normal"),
        best_of=getattr(args, "best_of", 1),
        stream=getattr(args, "stream", False),
    )


def _add_caramel_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tone",
        default="normal",
        choices=list(CARAMEL_TONES),
        help="Delivery tone for --engine caramel (default: normal)",
    )
    parser.add_argument(
        "--best-of",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Parallel candidate count for --engine caramel (1=fastest, 4=best quality)",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Use fast streaming mode (steps=7) for --engine caramel",
    )


def _cmd_say(args: argparse.Namespace) -> int:
    text = _read_text_arg(args.text).strip()
    if not text:
        raise SystemExit("Provide text to speak (or pipe via stdin with '-').")

    engine = _load_tts_engine(args)
    cleanup_tmp = False
    if args.out:
        out_path = Path(args.out)
    else:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        out_path = Path(tmp.name)
        tmp.close()
        cleanup_tmp = True
        args.play = True

    try:
        res = speak(
            text=text,
            out_path=out_path,
            voice=args.voice,
            ref_audio=Path(args.ref) if args.ref else None,
            speed=args.speed,
            engine=engine,
        )
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            print(
                f"Saved {res.output} ({res.duration_s}s in {res.elapsed_s}s, {res.realtime_x}x RT, {res.engine})",
                file=sys.stderr,
            )
        if args.play:
            play_audio(Path(res.output))
    finally:
        if cleanup_tmp:
            out_path.unlink(missing_ok=True)
    return 0


def _cmd_read(args: argparse.Namespace) -> int:
    if args.input == "-":
        raw = sys.stdin.read()
    else:
        src = Path(args.input)
        if not src.is_file():
            raise SystemExit(f"Input file not found: {src}")
        raw = src.read_text(encoding="utf-8")

    engine = _load_tts_engine(args)
    res = read_document(
        text=raw,
        out_path=Path(args.out),
        voice=args.voice,
        ref_audio=Path(args.ref) if args.ref else None,
        speed=args.speed,
        markdown=not args.plain,
        engine=engine,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(
            f"Rendered {res.segments} segments -> {res.output} "
            f"({res.duration_s}s in {res.elapsed_s}s, {res.realtime_x}x RT, {res.engine})",
            file=sys.stderr,
        )
    if args.play:
        play_audio(Path(res.output))
    return 0


def _cmd_podcast(args: argparse.Namespace) -> int:
    if args.script == "-":
        script_text = sys.stdin.read()
    else:
        src = Path(args.script)
        if not src.is_file():
            raise SystemExit(f"Podcast script not found: {src}")
        script_text = src.read_text(encoding="utf-8")

    speaker_refs = _parse_speaker_refs(args.speaker)
    engine = _load_tts_engine(args)
    res = render_podcast(
        script_text=script_text,
        out_path=Path(args.out),
        default_voice=args.default_voice,
        speaker_refs=speaker_refs,
        speed=args.speed,
        engine=engine,
    )
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        print(
            f"Rendered podcast ({res.segments} turns) -> {res.output} "
            f"({res.duration_s}s in {res.elapsed_s}s, {res.realtime_x}x RT, {res.engine})",
            file=sys.stderr,
        )
    if args.play:
        play_audio(Path(res.output))
    return 0


def _cmd_listen(args: argparse.Namespace) -> int:
    audio_path = Path(args.audio)
    if not audio_path.is_file():
        raise SystemExit(f"Audio file not found: {audio_path}")

    engine = load_engine(args.engine, stt_model=args.stt_model, stt_engine=args.stt_engine)
    res = transcribe(audio_path, language=args.language, context=args.context, engine=engine)

    if args.format == "json":
        payload = {
            "text": res.text,
            "language": res.language,
            "duration_s": res.duration_s,
            "elapsed_s": res.elapsed_s,
            "realtime_x": res.realtime_x,
            "engine": res.engine,
            "model": res.model,
            "segments": [{"start": s.start, "end": s.end, "text": s.text} for s in res.segments],
        }
        rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    elif args.format == "srt":
        rendered = res.to_srt()
    else:
        rendered = res.text

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered + "\n", encoding="utf-8")
        print(
            f"Saved transcript -> {out} ({res.duration_s}s in {res.elapsed_s}s, {res.realtime_x}x RT)",
            file=sys.stderr,
        )
    else:
        print(rendered)
    return 0


def _cmd_voices(args: argparse.Namespace) -> int:
    engine = load_engine(args.engine)
    voices = engine.list_voices()
    if args.json:
        print(
            json.dumps(
                {
                    "engine": engine.name,
                    "supports_voice_cloning": engine.supports_voice_cloning,
                    "voices": [
                        {"id": v.id, "gender": v.gender, "accent": v.accent, "description": v.description}
                        for v in voices
                    ],
                },
                indent=2,
            )
        )
        return 0
    print(f"Engine: {engine.name} (voice cloning: {'yes (--ref wav)' if engine.supports_voice_cloning else 'no'})")
    for v in voices:
        print(f"  {v.id:10s} [{v.gender:6s}, {v.accent}]  {v.description}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    try:
        active = detect_engine() if args.engine == "auto" else args.engine
        active_stt = detect_stt_engine(active, args.stt_engine)
        eng = load_engine(active, tts_model=args.tts_model, stt_model=args.stt_model, stt_engine=active_stt)
        tts_model = eng.tts_model_id
        stt_model = eng.stt_model_id
    except Exception as exc:
        active = f"unavailable ({exc})"
        active_stt = "-"
        tts_model = "-"
        stt_model = "-"

    tiny_lib = find_tinyasr_library()
    info = {
        "version": __version__,
        "platform": f"{platform.system()} {platform.machine()}",
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "active_engine": active,
        "stt_engine": active_stt,
        "tts_model": tts_model,
        "stt_model": stt_model,
        "tinyasr_lib": str(tiny_lib) if tiny_lib else "not installed",
        "ffmpeg": shutil.which("ffmpeg") or "missing",
        "cache_dir": os.environ.get("UTANG_CACHE_DIR", str(Path.home() / ".cache" / "utang")),
    }
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        for k, v in info.items():
            print(f"{k:15s}: {v}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    engine = _load_tts_engine(args)

    # Warm up TTS once so steady-state speed reflects real usage
    t_warm = time.perf_counter()
    _ = engine.synthesize("Warm up.", voice="female")
    tts_load_s = round(time.perf_counter() - t_warm, 2)

    female_text = (
        "Most voice tools fail because they treat audio like an afterthought. "
        "Utang runs local English speech synthesis and transcription right on your machine, "
        "so your agents can research a topic and narrate a clean explainer in seconds."
    )
    male_text = (
        "Here is why local voice pipelines change how you work. "
        "Whether you are turning a dense engineering post into a podcast or listening to a quick update, "
        "there are zero API bills, zero rate limits, and clean studio pacing every single time."
    )

    f_res = speak(female_text, out_dir / f"bench_{engine.name}_female.wav", voice="female", engine=engine)
    m_res = speak(male_text, out_dir / f"bench_{engine.name}_male.wav", voice="male", engine=engine)

    # Benchmark STT roundtrip on the generated female clip
    stt_res = transcribe(Path(f_res.output), language="en", engine=engine)

    report = {
        "platform": f"{platform.system()} {platform.machine()}",
        "engine": engine.name,
        "tts_model": engine.tts_model_id,
        "stt_model": engine.stt_model_id,
        "tts_cold_load_s": tts_load_s,
        "tts_female": f_res.to_dict(),
        "tts_male": m_res.to_dict(),
        "stt_roundtrip": {
            "duration_s": stt_res.duration_s,
            "elapsed_s": stt_res.elapsed_s,
            "realtime_x": stt_res.realtime_x,
            "text": stt_res.text,
        },
    }
    print(json.dumps(report, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="utang",
        description="Fast local English TTS & STT for podcasts, explainers, articles, and coding agents.",
    )
    ap.add_argument("--version", action="version", version=f"utang {__version__}")
    ap.add_argument(
        "--engine",
        default="auto",
        choices=["auto", "mlx", "onnx", "caramel"],
        help="Speech backend (default: auto -> mlx on Apple Silicon, onnx on Linux/Docker; caramel is opt-in)",
    )
    ap.add_argument(
        "--stt-engine",
        default="auto",
        choices=["auto", "tinyasr", "whisper"],
        help="STT backend (default: auto -> tinyasr in Docker/when installed on CPU, whisper on Apple Silicon)",
    )
    ap.add_argument("--tts-model", default=None, help="Override TTS model ID")
    ap.add_argument("--stt-model", default=None, help="Override STT model ID")

    sub = ap.add_subparsers(dest="command", required=True)

    p_say = sub.add_parser("say", help="Speak short text (save audio and/or play immediately)")
    p_say.add_argument("text", help="Text to speak (use '-' to read from stdin)")
    p_say.add_argument("-v", "--voice", default="female", help="Voice ID (female, male, ...)")
    p_say.add_argument("--ref", default=None, help="Optional 5-15s reference WAV for voice cloning (MLX)")
    p_say.add_argument("--speed", type=float, default=1.0, help="Speech rate multiplier (ONNX)")
    _add_caramel_flags(p_say)
    p_say.add_argument("-o", "--out", default=None, help="Output path (.wav, .mp3, .m4a). Plays directly if omitted.")
    p_say.add_argument("--play", action="store_true", help="Play audio locally after rendering")
    p_say.add_argument("--json", action="store_true", help="Emit JSON metadata to stdout")
    p_say.set_defaults(func=_cmd_say)

    p_read = sub.add_parser("read", help="Narrate a long-form Markdown or text file")
    p_read.add_argument("input", help="Path to .md/.txt file (or '-' for stdin)")
    p_read.add_argument("-o", "--out", required=True, help="Output audio path (.wav, .mp3, .m4a)")
    p_read.add_argument("-v", "--voice", default="female", help="Voice ID (female, male, ...)")
    p_read.add_argument("--ref", default=None, help="Optional reference WAV for voice cloning (MLX)")
    p_read.add_argument("--speed", type=float, default=1.0, help="Speech rate multiplier (ONNX)")
    _add_caramel_flags(p_read)
    p_read.add_argument("--plain", action="store_true", help="Disable Markdown stripping")
    p_read.add_argument("--play", action="store_true", help="Play audio locally after rendering")
    p_read.add_argument("--json", action="store_true", help="Emit JSON metadata to stdout")
    p_read.set_defaults(func=_cmd_read)

    p_pod = sub.add_parser("podcast", help="Render a multi-speaker podcast script")
    p_pod.add_argument("script", help="Path to speaker-tagged script file (or '-' for stdin)")
    p_pod.add_argument("-o", "--out", required=True, help="Output audio path (.wav, .mp3, .m4a)")
    p_pod.add_argument("--default-voice", default="female", help="Fallback voice when untagged")
    p_pod.add_argument("--speaker", action="append", help="Bind custom speaker name: NAME=/path/to/ref.wav (MLX)")
    p_pod.add_argument("--speed", type=float, default=1.0, help="Speech rate multiplier (ONNX)")
    _add_caramel_flags(p_pod)
    p_pod.add_argument("--play", action="store_true", help="Play audio locally after rendering")
    p_pod.add_argument("--json", action="store_true", help="Emit JSON metadata to stdout")
    p_pod.set_defaults(func=_cmd_podcast)

    p_stt = sub.add_parser("listen", help="Transcribe English audio to text, JSON, or SRT")
    p_stt.add_argument("audio", help="Input audio file (.wav, .mp3, .m4a, .webm, .ogg)")
    p_stt.add_argument("-f", "--format", default="txt", choices=["txt", "json", "srt"], help="Output format")
    p_stt.add_argument("-o", "--out", default=None, help="Write transcript to file instead of stdout")
    p_stt.add_argument("--language", default="en", help="Language code (default: en)")
    p_stt.add_argument("--context", default=None, help="Optional proper nouns / domain terms to bias recognition")
    p_stt.set_defaults(func=_cmd_listen)

    p_voices = sub.add_parser("voices", help="List available voices for the active engine")
    p_voices.add_argument("--json", action="store_true", help="Emit JSON")
    p_voices.set_defaults(func=_cmd_voices)

    p_doc = sub.add_parser("doctor", help="Inspect platform, active engine, and model setup")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON")
    p_doc.set_defaults(func=_cmd_doctor)

    p_bench = sub.add_parser("bench", help="Benchmark male + female TTS and STT roundtrip speed")
    p_bench.add_argument("--out-dir", default="bench_out", help="Directory for benchmark WAVs")
    _add_caramel_flags(p_bench)
    p_bench.set_defaults(func=_cmd_bench)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
