# utang

Fast, offline English TTS and STT for your terminal, Docker containers, and coding agents.

Four commands cover the full workflow:
- **`say`** — speak a short alert or render a quick clip (`female`, `male`, or custom `--ref` voice cloning on Mac).
- **`read`** — narrate long Markdown docs, PRs, tables, and research notes with automatic chunking and loudness mastering.
- **`podcast`** — render two-host scripts (`[female]` / `[male]`, `[beat]`, `[section]`, `[pause 0.8s]`).
- **`listen`** — transcribe `.wav`, `.mp3`, `.m4a`, `.ogg`, or `.webm` files to text, JSON, or SRT subtitles (with optional `--context` hotwords).

`utang` auto-selects **MLX** (`Chatterbox-Turbo 8-bit` + `Whisper Large v3 Turbo 4-bit`) on Apple Silicon and **ONNX + tinyasr** (`Kokoro-82M int8` TTS + `tinyasr` INT4 Zipformer STT, with `Faster-Whisper` fallback) in Docker/Linux. An optional **`--engine caramel`** TTS backend (`naklecha/caramel-2`, Apache 2.0) and opt-in **`--stt-engine tinyasr`** are also available on Apple Silicon.

---

## Install

### Apple Silicon Mac (recommended)

```bash
uv tool install "git+https://github.com/AmanamIsrael/utang.git#egg=utang[mlx]"
# or from a local checkout:
uv pip install ".[mlx]"
```

### Optional Caramel-2 engine (Apple Silicon only)

Adds `--engine caramel` with `--tone` (`normal`, `thinking`, `happy`, `excited`, `serious`, `shout`), `--best-of 1..4`, and `--stream`:

```bash
uv pip install ".[caramel]"
# or both MLX + Caramel-2:
uv pip install ".[mlx,caramel]"
```

### Docker (Linux / Mac, pure CPU, no GPU needed)

Ships `Kokoro-82M int8` TTS and prebuilt **`tinyasr`** STT (`~34 MiB` model, auto-paragraphs, word timestamps, `--context` biasing):

```bash
docker build -t utang:latest .

docker run --rm -v utang-cache:/cache -v "$PWD:/work" utang:latest \
  say "Welcome to utang." --voice male -o /work/hello.wav
```

### Linux CPU (native Python)

Requires `espeak-ng`, `libsndfile1`, and `ffmpeg`:

```bash
uv pip install ".[cpu]"
```

---

## Add to your agent skills

`utang` ships a ready-to-use skill at [`skills/utang/SKILL.md`](skills/utang/SKILL.md) so coding agents can research topics, read complex Markdown/PRs aloud (`"read this to me"`), generate podcasts, and transcribe recordings.

Install with the Skills CLI:

```bash
npx skills add AmanamIsrael/utang
```

Or copy [`skills/utang/SKILL.md`](skills/utang/SKILL.md) manually into your agent's skill folder:
- **Claude Code:** `~/.claude/skills/utang/SKILL.md`
- **Codex / Antigravity / shared agents:** `~/.agents/skills/utang/SKILL.md`
- **Cursor:** `.cursor/skills/utang/SKILL.md`

---

## Quick usage

```bash
# Speak aloud on macOS (omit -o to play immediately) or save to file
utang say "All checks passed." --voice male
utang say "Welcome to utang." --voice female -o intro.wav

# Narrate Markdown, research notes, or PR changelogs
utang read notes.md --voice male -o briefing.mp3

# Render a two-host podcast
utang podcast script.txt -o episode.wav

# Transcribe audio to text, SRT, or JSON (with optional proper-noun biasing)
utang listen recording.m4a --context "Zorvia, IndexedDB" --format srt -o recording.srt

# Optional Caramel-2 conversational tone / streaming (Apple Silicon)
utang --engine caramel say "Hold on, let me check that." --tone thinking --stream -o check.wav

# Inspect setup or benchmark your machine
utang doctor
utang bench
```

## License

MIT. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE) for third-party model attributions (Chatterbox-Turbo: MIT, Kokoro-82M: Apache 2.0, Whisper: MIT, tinyasr: Apache 2.0, optional Caramel-2: Apache 2.0 by Cloudy).
