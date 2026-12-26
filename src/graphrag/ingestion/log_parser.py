"""Crash dump / stack trace / service error log ingestion.

Each log *entry* (a timestamped header line plus its continuation lines such as
stack frames and ``Caused by:`` clauses) becomes one chunk whose line range
covers the whole entry. Structured metadata (timestamp, level, service,
exception, stack frames, error codes) is stored alongside the text.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Optional, Union

from ..models import Chunk
from ..text_utils import slugify

LOG_START_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+"
    r"(?P<level>TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\s+"
    r"(?:\[(?P<service>[^\]]+)\]|(?P<service2>[A-Za-z0-9_.\-]+)\s*[:|\-])\s*(?P<message>.*)$"
)
LOG_START_NO_TS_RE = re.compile(
    r"^(?P<level>TRACE|DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\s+"
    r"\[(?P<service>[^\]]+)\]\s*(?P<message>.*)$"
)

_PY_FRAME_RE = re.compile(r'File "(?P<file>[^"]+)", line (?P<line>\d+), in (?P<func>\S+)')
_AT_FRAME_RE = re.compile(
    r"^\s*at\s+(?:[\w.$/]+/)?(?P<func>[\w.$<>]+)\s*\((?P<loc>[^)]*)\)"
)
_EXC_RE = re.compile(
    r"^(?P<exc>[A-Za-z_][\w.]*(?:Error|Exception|Timeout|Failure|Fault|Interrupted))\b(?::\s*(?P<msg>.*))?$"
)
_CAUSED_BY_RE = re.compile(r"^\s*Caused by:\s*(?P<rest>.+)$")
_REQUEST_ID_RE = re.compile(r"\brequest_id[=:]\s*([A-Za-z0-9\-]+)")

_ERR_RE = re.compile(r"\bERR_[A-Z0-9]+(?:_[A-Z0-9]+)*\b")
_KEYWORD_ERR_RE = re.compile(
    r"\b(?:TIMEOUT|CONNECTION_REFUSED|CONNECTION_RESET|RATE_LIMITED|CIRCUIT_OPEN|OVERLOADED|"
    r"DEADLINE_EXCEEDED|UNAVAILABLE|OOMKILLED|PANIC|SEGFAULT|RETRY_EXHAUSTED)\b"
)
_HTTP_RE = re.compile(
    r"\b(?:HTTP(?:/\d(?:\.\d)?)?\s*(?:status(?:\s+code)?\s*)?|status(?:\s+code)?\s*[:=]?\s*|returns?\s+|returned\s+)([1-5]\d{2})\b",
    re.IGNORECASE,
)


def extract_error_codes_light(text: str) -> list[str]:
    """Quick error-code scan stored in log chunk metadata."""
    found: list[str] = []
    for m in _ERR_RE.finditer(text):
        found.append(m.group(0))
    for m in _KEYWORD_ERR_RE.finditer(text):
        found.append(m.group(0))
    for m in _HTTP_RE.finditer(text):
        found.append(f"HTTP_{m.group(1)}")
    seen: set[str] = set()
    out: list[str] = []
    for code in found:
        if code not in seen:
            seen.add(code)
            out.append(code)
    return out


def _parse_frame(line: str) -> Optional[dict[str, Any]]:
    m = _PY_FRAME_RE.search(line)
    if m:
        return {"function": m.group("func"), "file": m.group("file"), "line": int(m.group("line"))}
    m = _AT_FRAME_RE.match(line)
    if m:
        loc = m.group("loc").strip()
        file_part, line_no = loc, None
        if ":" in loc:
            file_part, maybe_line = loc.rsplit(":", 1)
            if maybe_line.isdigit():
                line_no = int(maybe_line)
        return {"function": m.group("func"), "file": file_part or None, "line": line_no}
    return None


def parse_log_entries(text: str) -> list[dict[str, Any]]:
    """Group raw log lines into structured entries (without chunk IDs)."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    entries: list[dict[str, Any]] = []
    current: Optional[dict[str, Any]] = None
    for line_no, raw in enumerate(text.split("\n"), start=1):
        if not raw.strip():
            continue
        m = LOG_START_RE.match(raw) or LOG_START_NO_TS_RE.match(raw)
        if m:
            g = m.groupdict()
            service = (g.get("service") or g.get("service2") or "unknown").strip()
            current = {
                "timestamp": g.get("ts"),
                "level": (g.get("level") or "INFO").upper(),
                "service": service,
                "message": (g.get("message") or "").strip(),
                "start_line": line_no,
                "end_line": line_no,
                "lines": [(line_no, raw)],
                "orphan": False,
            }
            entries.append(current)
            continue
        if current is None:
            current = {
                "timestamp": None,
                "level": "INFO",
                "service": "unknown",
                "message": raw.strip(),
                "start_line": line_no,
                "end_line": line_no,
                "lines": [(line_no, raw)],
                "orphan": True,
            }
            entries.append(current)
            continue
        current["lines"].append((line_no, raw))
        current["end_line"] = line_no
    return entries


def parse_log_text(
    text: str,
    source_id: str,
    title: Optional[str] = None,
) -> list[Chunk]:
    """Parse log text into one chunk per log entry."""
    entries = parse_log_entries(text)
    if not entries:
        return []
    title = title or f"Log {source_id}"
    chunks: list[Chunk] = []
    for index, entry in enumerate(entries):
        entry_text = "\n".join(line for _, line in entry["lines"])
        frames: list[dict[str, Any]] = []
        exception: Optional[str] = None
        caused_by: list[str] = []
        for _, line in entry["lines"][1:]:
            frame = _parse_frame(line)
            if frame:
                frames.append(frame)
                continue
            cb = _CAUSED_BY_RE.match(line)
            if cb:
                caused_by.append(cb.group("rest").strip())
                continue
            exc = _EXC_RE.match(line.strip())
            if exc and exception is None:
                exception = exc.group("exc")
        req = _REQUEST_ID_RE.search(entry_text)
        chunks.append(
            Chunk(
                chunk_id=f"{source_id}#e{index:03d}",
                source_id=source_id,
                title=title,
                kind="log",
                text=entry_text,
                line_start=entry["start_line"],
                line_end=entry["end_line"],
                page=None,
                section=f"{entry['level']} [{entry['service']}]",
                metadata={
                    "format": "log",
                    "timestamp": entry["timestamp"],
                    "level": entry["level"],
                    "service": entry["service"],
                    "message": entry["message"],
                    "error_codes": extract_error_codes_light(entry_text),
                    "exception": exception,
                    "stack_frames": frames,
                    "caused_by": caused_by,
                    "request_id": req.group(1) if req else None,
                    "orphan": entry["orphan"],
                },
            )
        )
    return chunks


def parse_log_file(
    path: Union[str, Path],
    source_id: Optional[str] = None,
    title: Optional[str] = None,
) -> list[Chunk]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    sid = source_id or f"log-{slugify(path.stem)}"
    return parse_log_text(text, sid, title=title or path.stem)
