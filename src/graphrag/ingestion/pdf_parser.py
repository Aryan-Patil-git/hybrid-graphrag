"""Document ingestion: Markdown / TXT / RFC-like text and PDFs.

Every emitted :class:`~graphrag.models.Chunk` carries strict provenance:
``source_id``, ``title``, ``kind``, ``line_start``/``line_end`` (1-based,
inclusive), ``page`` (PDFs only) and ``section`` (headings when present).
"""
from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any, Optional, Union

from ..models import Chunk
from ..text_utils import is_log_text, slugify, truncate


class PdfDependencyMissing(RuntimeError):
    """Raised when a PDF is ingested but ``pypdf`` is not installed."""


def _load_pypdf() -> Any:
    try:
        import pypdf  # type: ignore

        return pypdf
    except ImportError as exc:  # pragma: no cover - exercised via monkeypatch in tests
        raise PdfDependencyMissing(
            "pypdf is not installed; PDF ingestion is unavailable. Install it with `pip install pypdf`."
        ) from exc


# ---------------------------------------------------------------------------
# Heading detection
# ---------------------------------------------------------------------------

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_NUM_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+(\S.*)$")
_SECTION_HEADING_RE = re.compile(r"^Section\s+(\d+(?:\.\d+)*)\s*[:.\-]\s*(.+)$", re.IGNORECASE)


def _detect_heading(lines: list[str], idx: int) -> Optional[str]:
    line = lines[idx].rstrip()
    stripped = line.strip()
    if not stripped:
        return None
    m = _MD_HEADING_RE.match(stripped)
    if m:
        return m.group(2).strip() or None
    m = _SECTION_HEADING_RE.match(stripped)
    if m:
        return f"Section {m.group(1)}: {m.group(2).strip()}"
    # RFC-style numbered headings: "2.1. 503 Service Unavailable" / "3. Retry-After"
    m = _NUM_HEADING_RE.match(stripped)
    if m and len(stripped) <= 90 and not stripped.endswith((".", ";", ",", ":")):
        prev_blank = idx == 0 or not lines[idx - 1].strip()
        next_blank = idx + 1 >= len(lines) or not lines[idx + 1].strip()
        if prev_blank and next_blank:
            return f"{m.group(1)}. {m.group(2).strip()}"
    return None


def _split_sections(text: str) -> list[tuple[Optional[str], list[tuple[int, str]]]]:
    lines = text.split("\n")
    sections: list[tuple[Optional[str], list[tuple[int, str]]]] = []
    current_title: Optional[str] = None
    current_lines: list[tuple[int, str]] = []
    for idx, line in enumerate(lines):
        heading = _detect_heading(lines, idx)
        if heading is not None:
            if current_lines:
                sections.append((current_title, current_lines))
            current_title = heading
            current_lines = []
        else:
            current_lines.append((idx + 1, line))
    if current_lines:
        sections.append((current_title, current_lines))
    return sections


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def _split_long_line(line_no: int, text: str, max_chars: int) -> list[tuple[int, str]]:
    if len(text) <= max_chars:
        return [(line_no, text)]
    pieces: list[tuple[int, str]] = []
    current = ""
    for word in text.split(" "):
        if current and len(current) + 1 + len(word) > max_chars:
            pieces.append((line_no, current))
            current = word
        else:
            current = word if not current else f"{current} {word}"
        while len(current) > max_chars:
            pieces.append((line_no, current[:max_chars]))
            current = current[max_chars:]
    if current:
        pieces.append((line_no, current))
    return pieces


def chunk_lines(
    numbered_lines: list[tuple[int, str]],
    max_chars: int = 900,
    overlap_lines: int = 1,
) -> list[tuple[str, int, int]]:
    """Pack ``(line_no, text)`` pairs into chunks of at most ``max_chars``.

    Returns ``(text, line_start, line_end)`` tuples. Line ranges are exact even
    when a single very long line has to be split into several pieces.
    """
    units: list[tuple[int, str]] = []
    for line_no, text in numbered_lines:
        stripped = text.rstrip()
        if not stripped.strip():
            continue
        units.extend(_split_long_line(line_no, stripped, max_chars))

    chunks: list[tuple[str, int, int]] = []
    i = 0
    n = len(units)
    while i < n:
        cur: list[tuple[int, str]] = []
        cur_len = 0
        while i < n:
            line_no, piece = units[i]
            add_len = len(piece) + (1 if cur else 0)
            if cur and cur_len + add_len > max_chars:
                break
            cur.append((line_no, piece))
            cur_len += add_len
            i += 1
        if not cur:  # safety: never loop forever
            line_no, piece = units[i]
            cur = [(line_no, piece[:max_chars])]
            i += 1
        text = "\n".join(piece for _, piece in cur)
        chunks.append((text, cur[0][0], cur[-1][0]))
        if overlap_lines > 0 and i < n and len(cur) > overlap_lines:
            overlap = cur[-overlap_lines:]
            ov_len = sum(len(p) for _, p in overlap) + len(overlap) - 1
            next_len = len(units[i][1]) + 1
            if ov_len + next_len <= max_chars:
                i -= len(overlap)
    return chunks


def _default_title(text: str, fallback: str) -> str:
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        m = _MD_HEADING_RE.match(stripped)
        if m and m.group(2).strip():
            return m.group(2).strip()
        return truncate(stripped, 80)
    return fallback


def parse_markdown_or_text(
    text: str,
    source_id: str,
    title: Optional[str] = None,
    kind: str = "doc",
    max_chars: int = 900,
    overlap_lines: int = 1,
    fmt: str = "markdown",
) -> list[Chunk]:
    """Parse Markdown / plain text / RFC-like documents into chunks."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    if not text.strip():
        return []
    title = title or _default_title(text, source_id)
    chunks: list[Chunk] = []
    index = 0
    for section, numbered_lines in _split_sections(text):
        for chunk_text, line_start, line_end in chunk_lines(numbered_lines, max_chars, overlap_lines):
            chunks.append(
                Chunk(
                    chunk_id=f"{source_id}#c{index:03d}",
                    source_id=source_id,
                    title=title,
                    kind=kind,
                    text=chunk_text,
                    line_start=line_start,
                    line_end=line_end,
                    page=None,
                    section=section,
                    metadata={"format": fmt, "char_len": len(chunk_text)},
                )
            )
            index += 1
    return chunks


def parse_pdf(
    source: Union[str, Path, bytes],
    source_id: str,
    title: Optional[str] = None,
    max_chars: int = 900,
    overlap_lines: int = 1,
) -> list[Chunk]:
    """Parse a PDF page by page using ``pypdf`` (optional dependency).

    Raises :class:`PdfDependencyMissing` when ``pypdf`` is unavailable so the
    caller can skip the file gracefully.
    """
    pypdf = _load_pypdf()
    stem = ""
    if isinstance(source, (str, Path)):
        path = Path(source)
        stem = path.stem
        reader = pypdf.PdfReader(str(path))
    else:
        reader = pypdf.PdfReader(io.BytesIO(source))

    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")
        except Exception:  # pragma: no cover - encrypted PDFs are skipped
            return []

    doc_title = title
    if not doc_title:
        try:
            meta_title = (reader.metadata or {}).get("/Title") if reader.metadata else None
        except Exception:
            meta_title = None
        doc_title = str(meta_title).strip() if meta_title else (stem or source_id)

    chunks: list[Chunk] = []
    index = 0
    for page_no, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except Exception:  # pragma: no cover - malformed page
            continue
        page_text = page_text.replace("\r\n", "\n").replace("\r", "\n")
        if not page_text.strip():
            continue
        numbered = [(i + 1, line) for i, line in enumerate(page_text.split("\n"))]
        for chunk_text, line_start, line_end in chunk_lines(numbered, max_chars, overlap_lines):
            chunks.append(
                Chunk(
                    chunk_id=f"{source_id}#c{index:03d}",
                    source_id=source_id,
                    title=doc_title,
                    kind="doc",
                    text=chunk_text,
                    line_start=line_start,
                    line_end=line_end,
                    page=page_no,
                    section=None,
                    metadata={"format": "pdf", "page": page_no, "char_len": len(chunk_text)},
                )
            )
            index += 1
    return chunks


def parse_file(
    path: Union[str, Path],
    source_id: Optional[str] = None,
    title: Optional[str] = None,
    kind: Optional[str] = None,
    max_chars: int = 900,
    overlap_lines: int = 1,
) -> list[Chunk]:
    """Dispatch a file to the right parser based on suffix / content."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    suffix = path.suffix.lower()
    stem = path.stem

    if suffix == ".pdf":
        sid = source_id or f"doc-{slugify(stem)}"
        return parse_pdf(path, sid, title=title, max_chars=max_chars, overlap_lines=overlap_lines)

    text = path.read_text(encoding="utf-8", errors="replace")
    resolved_kind = kind
    if resolved_kind in (None, "auto"):
        resolved_kind = "log" if (suffix == ".log" or is_log_text(text)) else "doc"

    if resolved_kind == "log":
        from .log_parser import parse_log_text

        sid = source_id or f"log-{slugify(stem)}"
        return parse_log_text(text, sid, title=title or stem)

    sid = source_id or f"doc-{slugify(stem)}"
    fmt = suffix.lstrip(".") or "text"
    return parse_markdown_or_text(
        text,
        sid,
        title=title,
        kind="doc",
        max_chars=max_chars,
        overlap_lines=overlap_lines,
        fmt=fmt,
    )
