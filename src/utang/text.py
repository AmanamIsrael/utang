"""Text preparation for short speech, long-form Markdown reading, tables, and podcast scripts."""

from __future__ import annotations

import re
from dataclasses import dataclass

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[A-Z0-9\"'(\[])")
DIRECTIVE_RE = re.compile(r"\[([A-Za-z0-9_.\- ]+)\]")
EXPRESSIVE_TAGS = frozenset({"chuckle", "laugh", "sigh", "clear throat", "gasp", "cough"})
SPEAKER_COLON_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_\-]{0,23})\s*:\s*(.+)$")
TABLE_SEP_RE = re.compile(r"^\|?(\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?$")


@dataclass(frozen=True)
class Segment:
    kind: str  # "speech" | "pause"
    voice: str = "female"
    text: str = ""
    pause_sec: float = 0.0
    after_pause_sec: float = 0.28


def normalize_spoken_symbols(text: str) -> str:
    """Expand common technical shorthand and symbols so TTS pronounces them cleanly."""
    s = text
    # Arrows: "66.8 → 26.9 ms" or "0 -> 100 %"
    s = re.sub(r"\s*(?:→|->|⇒)\s*", " to ", s)
    # Percentages: "82 %" or "82%" -> "82 percent"
    s = re.sub(r"(\d(?:\.\d+)?)\s*%", r"\1 percent", s)
    # Time units attached to numbers: "120 ms", "26.9ms", "30 s"
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*ms\b", r"\1 milliseconds", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*µs\b", r"\1 microseconds", s)
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*s\b(?![a-zA-Z])", r"\1 seconds", s)
    # Issue / PR numbers: "#1405" -> "number 1405"
    s = re.sub(r"(?<!\w)#(\d+)\b", r"number \1", s)
    # Percentiles: "p50", "p95", "p99" -> "P 50", "P 95", "P 99"
    s = re.sub(r"\bp(50|90|95|99)\b", r"P \1", s)
    # Common slashes that read better with a space: "A/B" -> "A B"
    s = re.sub(r"\bA/B\b", "A B", s)
    # Collapse repeated whitespace
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def _table_to_prose(header_line: str, data_lines: list[str]) -> list[str]:
    """Convert a Markdown table into concise, speakable row-by-row prose."""
    headers = _split_table_row(header_line)
    if not headers or not data_lines:
        return []

    out: list[str] = ["[section]"]
    for row_line in data_lines:
        cells = _split_table_row(row_line)
        if not any(cells):
            continue
        label = cells[0] if cells else ""
        pairs: list[str] = []
        for idx in range(1, min(len(headers), len(cells))):
            val = cells[idx]
            col = headers[idx]
            if not val or val in {"-", "—", "N/A", "n/a"}:
                continue
            pairs.append(f"{col}: {val}")
        if label and pairs:
            sentence = f"{label}. " + "; ".join(pairs) + "."
        elif pairs:
            sentence = "; ".join(pairs) + "."
        else:
            sentence = f"{label}."
        out.append(normalize_spoken_symbols(sentence))
    out.append("[section]")
    return out


def strip_markdown(raw: str) -> str:
    """Convert Markdown articles, PRs, tables, or research reports into clean speakable prose."""
    text = raw.replace("\r\n", "\n")
    # Remove YAML frontmatter
    text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)
    # Remove fenced code blocks completely so TTS never reads raw syntax
    text = re.sub(r"```.*?```", "\n", text, flags=re.DOTALL)
    # Remove HTML comments and simple tags
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    # Replace Markdown images ![alt](url) with empty string, links [label](url) with label
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # Inline code backticks -> plain text
    text = re.sub(r"`([^`]+)`", r"\1", text)
    # Bold / italic markers
    text = re.sub(r"(\*\*|__)(.*?)\1", r"\2", text)
    text = re.sub(r"(?<!\w)(\*|_)(.+?)\1(?!\w)", r"\2", text)

    lines = text.splitlines()
    out_lines: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        raw_line = lines[i]
        stripped = raw_line.strip()

        if not stripped:
            out_lines.append("")
            i += 1
            continue

        # Detect Markdown table: header row with "|" followed by separator row
        if "|" in stripped and i + 1 < n and TABLE_SEP_RE.match(lines[i + 1].strip()):
            header_line = stripped
            i += 2
            data_lines: list[str] = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                data_lines.append(lines[i].strip())
                i += 1
            out_lines.extend(_table_to_prose(header_line, data_lines))
            continue

        # Horizontal rules -> section break
        if re.fullmatch(r"[-*_]{3,}", stripped):
            out_lines.append("[section]")
            i += 1
            continue

        # Standalone table separator lines (fallback)
        if TABLE_SEP_RE.match(stripped):
            i += 1
            continue

        # Headings get a natural section pause before them and terminal period if missing
        m_head = re.match(r"^#{1,6}\s+(.+)$", stripped)
        if m_head:
            heading = normalize_spoken_symbols(m_head.group(1).strip())
            if heading and heading[-1] not in ".!?":
                heading += "."
            if out_lines:
                out_lines.append("[section]")
            out_lines.append(heading)
            out_lines.append("")
            i += 1
            continue

        # Blockquotes and list bullets
        is_bullet = bool(re.match(r"^([-*+]|\d+[.)])\s+", stripped))
        cleaned = re.sub(r"^>\s*", "", stripped)
        cleaned = re.sub(r"^[-*+]\s+", "", cleaned)
        cleaned = re.sub(r"^\d+[.)]\s+", "", cleaned)
        cleaned = normalize_spoken_symbols(cleaned)
        if is_bullet and cleaned and cleaned[-1] not in ".!?:;…":
            cleaned += "."
        if is_bullet and out_lines and out_lines[-1] != "":
            out_lines.append("")
        out_lines.append(cleaned)
        i += 1

    return "\n".join(out_lines)


def split_chunks(text: str, max_chars: int = 240) -> list[str]:
    """Split text into natural sentence-bounded chunks sized for stable TTS generation."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    if len(clean) <= max_chars:
        return [clean]

    sentences = SENTENCE_SPLIT_RE.split(clean)
    chunks: list[str] = []
    cur = ""

    def _push_oversized(sent: str) -> None:
        if len(sent) <= max_chars:
            chunks.append(sent)
            return
        for sep in (" — ", " - ", "; ", ": ", ", "):
            if sep in sent:
                parts = sent.split(sep)
                sub = ""
                for p in parts:
                    cand = f"{sub}{sep}{p}" if sub else p
                    if len(cand) <= max_chars:
                        sub = cand
                    else:
                        if sub:
                            chunks.append(sub.strip())
                        sub = p
                if sub:
                    chunks.append(sub.strip())
                return
        words = sent.split()
        sub = ""
        for w in words:
            cand = f"{sub} {w}".strip()
            if len(cand) <= max_chars:
                sub = cand
            else:
                if sub:
                    chunks.append(sub)
                sub = w
        if sub:
            chunks.append(sub)

    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(s) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            _push_oversized(s)
            continue
        cand = f"{cur} {s}".strip() if cur else s
        if len(cand) <= max_chars:
            cur = cand
        else:
            if cur:
                chunks.append(cur)
            cur = s
    if cur:
        chunks.append(cur)
    return chunks


def strip_expressive_tags(text: str) -> str:
    """Strip paralinguistic cues like [chuckle] for engines that do not support them."""
    def _repl(m: re.Match[str]) -> str:
        tag = m.group(1).strip().lower()
        return "" if tag in EXPRESSIVE_TAGS else m.group(0)

    cleaned = DIRECTIVE_RE.sub(_repl, text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def parse_document(raw_text: str, voice: str = "female", max_chars: int = 240, markdown: bool = True) -> list[Segment]:
    """Parse long-form prose or Markdown into speech and pause segments."""
    prepared = strip_markdown(raw_text) if markdown else normalize_spoken_symbols(raw_text)
    paragraphs = re.split(r"\n\s*\n", prepared.strip())
    segments: list[Segment] = []

    def _push_pause(sec: float) -> None:
        if not segments:
            return
        if segments[-1].kind == "pause":
            if sec > segments[-1].pause_sec:
                segments[-1] = Segment(kind="pause", pause_sec=sec)
        else:
            segments.append(Segment(kind="pause", pause_sec=sec))

    for p_idx, para in enumerate(paragraphs):
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        if not lines:
            continue
        joined = " ".join(lines)
        if joined == "[section]":
            _push_pause(0.80)
            continue

        parts = re.split(r"(\[section\])", joined)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if part == "[section]":
                _push_pause(0.80)
                continue
            for chunk in split_chunks(part, max_chars=max_chars):
                after = 0.34 if chunk[-1] in "?!" else 0.26
                segments.append(Segment(kind="speech", voice=voice, text=chunk, after_pause_sec=after))

        if p_idx + 1 < len(paragraphs):
            _push_pause(0.42)

    return segments


def parse_podcast_script(
    script_text: str,
    known_voices: set[str],
    default_voice: str = "female",
    max_chars: int = 240,
) -> list[Segment]:
    """Parse a speaker-tagged podcast script into ordered speech and pause segments.

    Supports:
      - `[female]` / `[male]` / `[custom_host]` or `FEMALE: ...` / `MALE: ...`
      - `[beat]` (0.40s), `[breath]` (0.22s), `[section]` (1.05s), `[pause 0.8s]`
      - Inline expressive tags (`[chuckle]`, `[laugh]`, `[sigh]`) preserved in speech text
    """
    voice_lookup = {v.lower(): v for v in known_voices}
    cur_voice = default_voice
    prev_speaker: str | None = None
    segments: list[Segment] = []

    def _emit_speech(text: str, speaker: str) -> None:
        nonlocal prev_speaker
        cleaned = normalize_spoken_symbols(re.sub(r"\s+", " ", text).strip())
        if not cleaned:
            return
        if prev_speaker is not None and prev_speaker != speaker:
            segments.append(Segment(kind="pause", pause_sec=0.34))
        for chunk in split_chunks(cleaned, max_chars=max_chars):
            after = 0.32 if chunk[-1] in "?!" else 0.24
            segments.append(Segment(kind="speech", voice=speaker, text=chunk, after_pause_sec=after))
        prev_speaker = speaker

    for raw_line in script_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        # Support `SPEAKER: line` shorthand
        m_colon = SPEAKER_COLON_RE.match(line)
        if m_colon and m_colon.group(1).lower() in voice_lookup:
            cur_voice = voice_lookup[m_colon.group(1).lower()]
            line = m_colon.group(2).strip()

        pos = 0
        buf = ""
        for m in DIRECTIVE_RE.finditer(line):
            tag_raw = m.group(1).strip()
            tag_low = tag_raw.lower()

            # Preserve Chatterbox expressive cues inline inside the spoken text
            if tag_low in EXPRESSIVE_TAGS:
                buf += line[pos : m.end()]
                pos = m.end()
                continue

            buf += line[pos : m.start()]
            if buf.strip():
                _emit_speech(buf, cur_voice)
                buf = ""

            if tag_low in voice_lookup:
                cur_voice = voice_lookup[tag_low]
            elif tag_low == "beat":
                segments.append(Segment(kind="pause", pause_sec=0.40))
            elif tag_low == "breath":
                segments.append(Segment(kind="pause", pause_sec=0.22))
            elif tag_low == "section":
                segments.append(Segment(kind="pause", pause_sec=1.05))
            elif tag_low.startswith("pause"):
                parts = tag_low.split()
                if len(parts) == 2:
                    try:
                        sec = float(parts[1].rstrip("s"))
                        segments.append(Segment(kind="pause", pause_sec=max(0.05, min(sec, 5.0))))
                    except ValueError:
                        pass
            pos = m.end()

        buf += line[pos:]
        if buf.strip():
            _emit_speech(buf, cur_voice)

    return segments
