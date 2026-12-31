---
name: utang
description: Fast local English TTS and STT via the `utang` CLI (Apple Silicon MLX or Docker ONNX, plus optional Caramel-2). Use when the user asks to "read this to me", narrate complex Markdown/PRs/tables/research, speak a short status update, generate explainer voiceovers or two-host podcasts, or transcribe local audio files.
---

# utang

`utang` gives you fast, offline English speech synthesis (`say`, `read`, `podcast`) and transcription (`listen`) with zero API keys.

- **Default on Apple Silicon (`--engine auto` → `mlx`):** Chatterbox-Turbo 8-bit TTS (`female`, `male`, plus `--ref <wav>` voice cloning and `[chuckle]`/`[sigh]` cues) + Whisper Large v3 Turbo 4-bit STT. Best for technical docs, numbers, voice cloning, and explainers.
- **Default on Linux / Docker (`--engine auto` → `onnx`):** Kokoro-82M int8 TTS (`female`, `male`, `female-uk`, `male-uk`) + **`tinyasr` INT4 Zipformer STT** (`~34 MiB`, auto-paragraphs, word timestamps, `--context` hotword biasing; falls back to Faster-Whisper if `libtinyasr` is absent). Fast pure CPU, zero PyTorch.
- **Optional on Apple Silicon (`--engine caramel` / `--stt-engine tinyasr`):**
  - `--engine caramel`: Caramel-2 (`naklecha/caramel-2`, Apache 2.0, 48 kHz) for conversational tone (`--tone normal|thinking|happy|excited|serious|shout`) and low-latency streaming (`--stream`, `steps=7`). Requires `utang[caramel]`.
  - `--stt-engine tinyasr`: ultra-fast CPU STT (`~110–150× RT`, `0.14s` load, auto-paragraphs, `--context` biasing) if `libtinyasr` is installed (`UTANG_TINYASR_LIB`). Use `--stt-engine whisper` when you want max technical-jargon accuracy without hotwords.

## Check availability first

```bash
command -v utang && utang doctor
```

If `utang` is not on `PATH` locally, run it through Docker with a persistent model cache volume:

```bash
docker run --rm -v utang-cache:/cache -v "$PWD:/work" utang:latest <subcommand> ...
```

---

## "Read this to me" — Complex Markdown, PRs & Tables

When the user says **"read this to me"** (or hands you a PR description, changelog, benchmark report, RFC, or doc containing tables, numbers, or dense formatting), **do not dump raw Markdown blindly into TTS.** Rewrite it into a **listener-ready spoken script** first, then pass it to `utang read` (using the default `mlx` or `onnx` engine).

### Ear-Adaptation Rules

1. **Keep every real claim and caveat, drop visual-only noise:**
   - Remove UI/document-only cues like `(see Screenshots)`, raw URLs, commit SHAs, table pipes, and fenced code blocks.
   - Keep numbers, root causes, fixes, and trade-offs faithful — never invent metrics or drop caveats (e.g., if a metric is "within noise" or an A/B isolated a separate cause, say so).
2. **Summarize tables for the ear instead of reciting grids:**
   - Lead with the headline pattern of the table, then walk through each row or group of rows in natural English.
   - Use directional wording for arrows (`→` / `->`): say *"dropped from 66.8 down to 26.9 milliseconds"* or *"jumped from 38 to 82 percent"*.
3. **Spell out technical tokens so TTS never stumbles:**
   - `ms` → `milliseconds`, `s` → `seconds`, `%` → `percent`, `KB`/`MB` → `kilobytes`/`megabytes`
   - `p50` → `median` (or `P 50`), `p95` → `95th percentile` (or `P 95`)
   - `#1405` → `PR 1405` (or `issue 1405`)
   - `A/B` → `A-B test`
   - `IndexedDB` → `Indexed D B` (space camelCase acronyms so TTS never slurs them)
   - `24 kHz` → `24 kilohertz`, `$50/mo` → `50 dollars a month`
4. **Pace for listening with headings and crisp sentences:**
   - Keep sentences 12–24 words. Use Markdown headings (`## First...`, `## Second...`) — `utang read` inserts a `0.8s` pause before headings and `0.42s` between paragraphs.
   - When using `--engine caramel`, avoid em-dashes (`—`); `utang` normalizes them automatically, but plain commas/periods read cleanest.
5. **Verbatim mode:**
   - If the user asks to *"read this word for word"* or hands you plain prose/essays, keep the original wording and only normalize symbols (`→`, `ms`, `%`, `#123`).

### Example: Ear-adapted briefing

```bash
utang read - --voice male -o /tmp/pr_briefing.wav --json <<'EOF'
Here is what changed in this update.

## First: chats and tickets now open from the device, even after a reload.

Previously, reloading the page wiped local state, so opening a chat or ticket forced a network wait...
EOF
```

Add `--play` on macOS to play out loud immediately, or return the generated `.wav`/`.mp3` path.

---

## Core Commands

### 1. Short update or spoken notification (`say`)

```bash
# Speak directly on macOS (plays via afplay when -o is omitted)
utang say "The build is green and all tests passed." --voice male

# Save a short clip
utang say "Welcome to utang." --voice female -o intro.wav --json

# Optional Mac-only Caramel-2 conversational tone / fast streaming
utang --engine caramel say "Hold on, let me think about that." --voice female --tone thinking --stream -o reply.wav
```

Use `-` to pipe from stdin (`echo "Done." | utang say - --voice female`).

### 2. Long-form reading, research summaries & explainers (`read`)

```bash
utang read research_brief.md --voice male -o research_brief.mp3 --json
```

### 3. Two-host podcasts & dialogues (`podcast`)

Tag speakers with `[female]` and `[male]` (or `FEMALE:` / `MALE:`), plus `[beat]`, `[breath]`, `[section]`, and `[pause 0.8s]`:

```text
[female]
Welcome back! Today we are breaking down local speech pipelines. [beat]

[male]
Honestly, the biggest shift is latency. One command handles research briefs, podcasts, and transcripts.
```

```bash
utang podcast script.txt -o episode.wav --json

# Custom speaker voice cloning (Apple Silicon MLX only)
utang podcast script.txt \
  --speaker host=/path/to/host_ref.wav \
  --speaker guest=/path/to/guest_ref.wav \
  -o custom_episode.wav
```

### 4. Transcribe audio (`listen`)

```bash
utang listen interview.m4a
utang listen interview.m4a --context "Zorvia, IndexedDB, Paystack"
utang listen interview.m4a --format srt -o interview.srt
utang listen interview.m4a --format json
utang --stt-engine tinyasr listen long_call.m4a   # ultra-fast CPU STT with auto-paragraphs
```
