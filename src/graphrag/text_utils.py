"""Text utilities shared by ingestion, indexing, retrieval and generation.

The tokenizer is deliberately identifier-aware: error codes such as
``ERR_AUTH_503`` and service names such as ``auth-service`` are kept as whole
tokens *and* split into their parts so that both exact keyword matching and
looser conceptual matching work.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from typing import Iterable

STOPWORDS: frozenset[str] = frozenset(
    """
    a an the is are was were be been being am of to in on for and or with that this these those
    it its as at by from what which who whom how why when where does do did done should can could
    would will shall may might must if then than into over after before during about there their
    has have had i we you they he she them us our your my me but so such also per via not no yes
    any all each every some more most other another same own only just very too up down out off
    again further once here both few many much s t don now
    """.split()
)

_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_IDENT_RE = re.compile(r"[a-z0-9]+(?:[-_/][a-z0-9]+)+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_SPLIT_IDENT_RE = re.compile(r"[-_/]+")


def is_identifier_token(token: str) -> bool:
    """True for tokens that look like error codes, service names or paths."""
    return bool(
        any(ch in token for ch in "-_/")
        or token.startswith("err")
        or token.startswith("http")
        or (token.isdigit() and len(token) == 3)
    )


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Identifier-aware tokenizer used by BM25 and the hashing embedder.

    * CamelCase is split first (``ServiceA`` -> ``service``, ``a``).
    * Compound identifiers are emitted whole and as their parts
      (``err_auth_503`` -> ``err_auth_503``, ``err``, ``auth``, ``503``).
    * Remaining plain words are emitted individually.
    """
    if not text:
        return []
    text = _CAMEL_RE.sub(" ", text).lower()
    tokens: list[str] = []
    for ident in _IDENT_RE.findall(text):
        if keep_stopwords or ident not in STOPWORDS:
            tokens.append(ident)
        for part in _SPLIT_IDENT_RE.split(ident):
            if part and (keep_stopwords or part not in STOPWORDS):
                tokens.append(part)
    rest = _IDENT_RE.sub(" ", text)
    for word in _WORD_RE.findall(rest):
        if keep_stopwords or word not in STOPWORDS:
            tokens.append(word)
    return tokens


def content_tokens(text: str) -> list[str]:
    return tokenize(text, keep_stopwords=False)


def slugify(text: str, max_len: int = 60) -> str:
    """Lowercase, hyphenated identifier safe for source IDs and filenames."""
    slug = re.sub(r"[^A-Za-z0-9]+", "-", text or "").strip("-").lower()
    slug = re.sub(r"-{2,}", "-", slug)
    return (slug[:max_len].strip("-")) or "untitled"


def sanitize_source_id(source_id: str) -> str:
    """Source IDs may only contain ``[A-Za-z0-9_.-]`` so citations parse cleanly."""
    cleaned = re.sub(r"[^A-Za-z0-9_.\-]+", "-", (source_id or "").strip()).strip("-.")
    return cleaned or "source"


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

_ABBREVIATIONS = (
    "e.g.",
    "i.e.",
    "etc.",
    "vs.",
    "cf.",
    "fig.",
    "no.",
    "al.",
    "dr.",
    "mr.",
    "ms.",
    "inc.",
    "ltd.",
    "approx.",
    "dept.",
    "est.",
    "min.",
    "max.",
    "resp.",
)
_ABBREV_RE = re.compile(
    r"(?<![A-Za-z])(" + "|".join(re.escape(a) for a in _ABBREVIATIONS) + r")", re.IGNORECASE
)
_DECIMAL_RE = re.compile(r"(\d)\.(\d)")
_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")


def _protect(text: str) -> tuple[str, list[str]]:
    saved: list[str] = []

    def _stash(match: re.Match[str]) -> str:
        saved.append(match.group(0))
        return f"\uE000{len(saved) - 1}\uE001"

    text = _ABBREV_RE.sub(_stash, text)
    text = _DECIMAL_RE.sub(lambda m: f"{m.group(1)}\uE002{m.group(2)}", text)
    return text, saved


def _restore(text: str, saved: list[str]) -> str:
    def _put(match: re.Match[str]) -> str:
        return saved[int(match.group(1))]

    text = re.sub(r"\uE000(\d+)\uE001", _put, text)
    return text.replace("\uE002", ".")


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, protecting abbreviations and decimals."""
    out: list[str] = []
    for para in re.split(r"\n+", text or ""):
        para = para.strip()
        if not para:
            continue
        protected, saved = _protect(para)
        for piece in _SENT_BOUNDARY_RE.split(protected):
            piece = _restore(piece, saved).strip()
            if piece:
                out.append(piece)
    return out


_MD_PREFIX_RE = re.compile(r"^\s*(?:#{1,6}\s+|>\s*|[-*+\u2022]\s+|\d+[.)]\s+)")


def _clean_line(line: str) -> tuple[str, bool]:
    """Strip markdown decoration. Returns (cleaned, is_atomic)."""
    raw = line.rstrip()
    stripped = raw.strip()
    if not stripped:
        return "", False
    atomic = False
    if re.match(r"^\s*#{1,6}\s+", raw):
        atomic = True
    elif re.match(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+", raw):
        atomic = True
    elif stripped.startswith("|") or re.match(r"^\s*[-=]{3,}\s*$", stripped):
        atomic = True
    cleaned = _MD_PREFIX_RE.sub("", raw).strip()
    cleaned = re.sub(r"\s+#+\s*$", "", cleaned)
    return cleaned, atomic


def split_sentences_with_lines(
    text: str, base_line: int = 1, atomic_lines: bool = False
) -> list[tuple[str, int, int]]:
    """Split chunk text into ``(sentence, start_line, end_line)`` tuples.

    Line numbers are absolute (``base_line`` is the file line of the first line
    of ``text``). Markdown headings/bullets/table rows and, when
    ``atomic_lines=True``, every line (used for logs) form their own segment;
    other consecutive lines are joined into a paragraph before sentence
    splitting. Sentence spans are mapped back to the original line numbers.
    """
    lines = (text or "").split("\n")
    segments: list[tuple[str, list[int]]] = []
    para_chars: list[str] = []
    para_lines: list[int] = []

    def flush_para() -> None:
        if para_chars:
            segments.append(("".join(para_chars).strip(), list(para_lines)))
            para_chars.clear()
            para_lines.clear()

    for idx, raw in enumerate(lines):
        line_no = base_line + idx
        cleaned, atomic = _clean_line(raw)
        if not cleaned:
            flush_para()
            continue
        if atomic_lines or atomic:
            flush_para()
            segments.append((cleaned, [line_no] * len(cleaned)))
            continue
        if para_chars:
            para_chars.append(" ")
            para_lines.append(line_no - 1 if para_lines else line_no)
        para_chars.extend(cleaned)
        para_lines.extend([line_no] * len(cleaned))
    flush_para()

    results: list[tuple[str, int, int]] = []
    for seg_text, line_map in segments:
        if not seg_text:
            continue
        protected, saved = _protect(seg_text)
        pos = 0
        for match in _SENT_BOUNDARY_RE.finditer(protected):
            end = match.start()
            _emit_sentence(protected[pos:end], pos, line_map, saved, results)
            pos = match.end()
        _emit_sentence(protected[pos:], pos, line_map, saved, results)
    return results


def _emit_sentence(
    piece: str,
    offset: int,
    line_map: list[int],
    saved: list[str],
    results: list[tuple[str, int, int]],
) -> None:
    stripped = piece.strip()
    if not stripped:
        return
    lead = len(piece) - len(piece.lstrip())
    trail = len(piece) - len(piece.rstrip())
    start = offset + lead
    end = offset + len(piece) - trail  # exclusive
    sentence = _restore(stripped, saved)
    if not sentence:
        return
    if line_map:
        s_line = line_map[min(start, len(line_map) - 1)]
        e_line = line_map[max(0, min(end - 1, len(line_map) - 1))]
    else:
        s_line = e_line = 0
    results.append((sentence, s_line, e_line))


# ---------------------------------------------------------------------------
# Misc helpers
# ---------------------------------------------------------------------------

_LOG_LINE_RE = re.compile(
    r"^\s*(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}|\d{2}:\d{2}:\d{2})?.*?\b(?:TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\b"
)
_STACK_RE = re.compile(r"^\s*(?:at\s+\S|File\s+\"|Traceback\b|Caused by:|goroutine\s+\d+|panic:)")


def is_log_text(text: str) -> bool:
    """Heuristic used when ``kind='auto'`` to tell logs from prose docs."""
    if not text:
        return False
    if "Traceback (most recent call last)" in text:
        return True
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    log_like = sum(1 for ln in lines if _LOG_LINE_RE.match(ln) or _STACK_RE.match(ln))
    return log_like >= 2 and (log_like / len(lines)) >= 0.3


def truncate(text: str, limit: int = 240) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def unique_preserve(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def line_for_offset(line_starts: list[int], offset: int) -> int:
    """1-based line index for a character offset given sorted line starts."""
    return bisect_right(line_starts, offset)


def node_matches_entity(node: str, entity: str) -> bool:
    """Whether a graph node ID corresponds to a parsed query entity.

    ``auth-service`` matches only ``auth-service`` (not ``bank-gateway`` for
    ``gateway``), while a bare API path ``/v1/auth/validate`` matches any method
    node ending in that path (``POST /v1/auth/validate``).
    """
    n = str(node).lower()
    e = str(entity).lower().strip()
    if e.startswith("any "):
        e = e[4:]
    if not e:
        return False
    return n == e or n.endswith(" " + e)
