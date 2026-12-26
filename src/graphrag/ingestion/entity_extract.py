"""Entity and relation extraction for technical documents and logs.

Extracted node types
--------------------
* ``Service``   -- ``auth-service``, ``ServiceA``, ``gateway``, ``postgres`` ...
* ``ErrorCode`` -- ``ERR_AUTH_503``, ``TIMEOUT``, ``HTTP_503`` ...
* ``API``       -- ``POST /v1/auth/validate`` (bare paths become ``ANY /path``)
* ``Document``  -- ``doc:<source_id>`` (the provenance anchor for DEFINED_IN)

Extracted edge types
--------------------
* ``CALLS``        service -> service (docs and logs)
* ``DEPENDS_ON``   service -> service / datastore
* ``EXPOSES``      service -> API
* ``DEFINED_IN``   entity -> ``doc:<source_id>``
* ``TRIGGERS``     service -> ErrorCode, or ErrorCode -> ErrorCode cascade

Every edge records provenance (``source_id``, ``chunk_id``, line range, page,
evidence snippet).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from ..models import Chunk
from ..text_utils import split_sentences_with_lines, truncate, unique_preserve

# ---------------------------------------------------------------------------
# Result structures
# ---------------------------------------------------------------------------


@dataclass
class EdgeSpec:
    source: str
    target: str
    type: str
    source_id: str
    chunk_id: str
    line_start: int
    line_end: int
    page: Optional[int] = None
    evidence: str = ""
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "type": self.type,
            "source_id": self.source_id,
            "chunk_id": self.chunk_id,
            "line_start": self.line_start,
            "line_end": self.line_end,
            "page": self.page,
            "evidence": self.evidence,
            "weight": self.weight,
        }


@dataclass
class ExtractionResult:
    nodes: dict[str, dict[str, Any]] = field(default_factory=dict)
    edges: list[EdgeSpec] = field(default_factory=list)

    def add_node(self, node_id: str, node_type: str, **attrs: Any) -> None:
        existing = self.nodes.get(node_id)
        if existing is None:
            self.nodes[node_id] = {"type": node_type, "name": node_id, **attrs}
        else:
            existing.update({k: v for k, v in attrs.items() if v is not None})

    def add_edge(self, edge: EdgeSpec) -> None:
        self.add_node(edge.source, _guess_type(edge.source))
        self.add_node(edge.target, _guess_type(edge.target))
        self.edges.append(edge)


def _guess_type(node_id: str) -> str:
    if node_id.startswith("doc:"):
        return "Document"
    if node_id.startswith("ERR_") or node_id.startswith("HTTP_") or node_id in KEYWORD_ERRORS:
        return "ErrorCode"
    if re.match(r"^(?:GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS|ANY) /", node_id):
        return "API"
    return "Service"


# ---------------------------------------------------------------------------
# Regexes / vocabularies
# ---------------------------------------------------------------------------

SERVICE_SUFFIXES = frozenset(
    {
        "service", "svc", "gateway", "proxy", "router", "engine", "worker", "api", "store",
        "cache", "db", "database", "queue", "broker", "indexer", "scheduler", "registry",
        "balancer", "collector", "agent", "server", "client",
    }
)
_GENERIC_PREFIXES = (
    "the a an this that your our my each every any some one per cross multi inter intra "
    "downstream upstream target calling caller callee two three single first second third "
    "other another same new old external internal remote local backend frontend web parent "
    "child root source destination dependent affected client server micro service-to"
).split()
_GENERIC_SERVICE_NAMES = frozenset(
    f"{prefix}-{suffix}" for prefix in _GENERIC_PREFIXES for suffix in SERVICE_SUFFIXES
) | frozenset({"service-to-service", "end-to-end", "peer-to-peer"})

_HYPH_SERVICE_RE = re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)+\b")
_CAMEL_SERVICE_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:Service|Gateway|Store|Cache|Queue|Worker|API|DB|Proxy|Router|Engine|Client|Server)"
    r"|Service[A-Z][A-Za-z0-9]*)\b"
)
_STANDALONE_SERVICE_RE = re.compile(
    r"\b(?:gateway|postgres|kafka|nginx|envoy|vault|consul)\b", re.IGNORECASE
)
_SERVICE_KV_RE = re.compile(r"\bservice\s*[=:]\s*([A-Za-z][A-Za-z0-9_.\-]*)", re.IGNORECASE)
_BRACKET_SERVICE_RE = re.compile(r"\[([a-z][a-z0-9]*(?:-[a-z0-9]+)+)\]")

KEYWORD_ERRORS = frozenset(
    {
        "TIMEOUT", "CONNECTION_REFUSED", "CONNECTION_RESET", "RATE_LIMITED", "CIRCUIT_OPEN",
        "OVERLOADED", "DEADLINE_EXCEEDED", "UNAVAILABLE", "OOMKILLED", "PANIC", "SEGFAULT",
        "RETRY_EXHAUSTED",
    }
)
_ERR_RE = re.compile(r"\bERR_[A-Z0-9]+(?:_[A-Z0-9]+)*\b")
_KEYWORD_ERR_RE = re.compile(r"\b(?:" + "|".join(sorted(KEYWORD_ERRORS, key=len, reverse=True)) + r")\b")
_HTTP_CONTEXT_RE = re.compile(
    r"\b(?:HTTP(?:/\d(?:\.\d)?)?\s*(?:status(?:\s+code)?\s*)?|status(?:\s+code)?\s*[:=]?\s*|"
    r"returns?\s+|returned\s+|responds?\s+with\s+|code\s*[:=]?\s*)([1-5]\d{2})\b",
    re.IGNORECASE,
)
_HTTP_REASON_RE = re.compile(
    r"\b([1-5]\d{2})\s*\((Service Unavailable|Gateway Timeout|Bad Gateway|Too Many Requests|"
    r"Internal Server Error|Unauthorized|Forbidden|Not Found|Bad Request|Conflict|Not Implemented|"
    r"Insufficient Storage)\)"
)

_API_RE = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)\s+(/[A-Za-z0-9_\-./{}:]+)")
_BARE_PATH_RE = re.compile(r"(?<![\w/])(/[a-z0-9][A-Za-z0-9_\-]*(?:/[A-Za-z0-9_\-{}:]+)+)")

_CALL_VERB_RE = re.compile(
    r"\b(?:calls?|calling|invokes?|invoking|queries|querying|"
    r"(?:routes?|forwards?|sends?|delegates?|proxies?|passes?|relays?|dispatches?)\s+(?:\w+\s+){0,3}?to|"
    r"talks?\s+to|connects?\s+to|links?\s+to|reaches)\b",
    re.IGNORECASE,
)
_DEPEND_VERB_RE = re.compile(
    r"\b(?:depends?\s+on|depending\s+on|relies?\s+on|relying\s+on|requires?|uses?|using|"
    r"is\s+backed\s+by|backed\s+by|reads?\s+from|writes?\s+to|stores?\s+(?:data\s+)?in)\b",
    re.IGNORECASE,
)
_PASSIVE_RE = re.compile(
    r"\b(?:is|are)\s+(?P<verb>called|invoked|queried|used|consumed|required|depended\s+on)\s+by\b",
    re.IGNORECASE,
)
_ARROW_RE = re.compile(r"\s*(?:->|→|=>|--+>)\s*")
_RETURN_VERB_RE = re.compile(
    r"\b(?:returns?|emits?|raises?|throws?|produces?|reports?|rejects?)\b", re.IGNORECASE
)
_PASSIVE_RETURN_RE = re.compile(
    r"\b(?:is|are)\s+(?:returned|emitted|raised|thrown|produced|reported)\s+by\b", re.IGNORECASE
)
_CAUSE_VERB_RE = re.compile(
    r"\b(?:causes?|triggers?|leads?\s+to|results?\s+in|propagates?\s+(?:as|to|into)|"
    r"surfaces?\s+as|escalates?\s+to|becomes|cascades?\s+(?:to|into|as))\b",
    re.IGNORECASE,
)
_IS_CAUSED_BY_RE = re.compile(r"\b(?:is|are)\s+caused\s+by\b", re.IGNORECASE)
_PASSIVE_WHEN_RE = re.compile(
    r"\b(?:is|are)\s+(?:returned|emitted|raised|thrown|produced|reported)\b[^.;]*?\bwhen\b",
    re.IGNORECASE,
)
_CLAUSE_END_RE = re.compile(r"\b(?:when|if|while|once|whenever)\b|;", re.IGNORECASE)
_CAUSED_BY_RE = re.compile(r"\bcaused\s+by\b[:\s]*", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Entity mention finders
# ---------------------------------------------------------------------------


@dataclass
class _Mention:
    name: str
    start: int
    end: int


def _merge_mentions(candidates: list[_Mention]) -> list[_Mention]:
    candidates.sort(key=lambda m: (m.start, -(m.end - m.start)))
    merged: list[_Mention] = []
    last_end = -1
    for cand in candidates:
        if cand.start < last_end:
            continue
        merged.append(cand)
        last_end = cand.end
    return merged


def find_service_mentions(text: str) -> list[_Mention]:
    """Locate service/datastore mentions with character spans."""
    cands: list[_Mention] = []
    for m in _HYPH_SERVICE_RE.finditer(text):
        name = m.group(0)
        suffix = name.rsplit("-", 1)[-1]
        if suffix in SERVICE_SUFFIXES and name not in _GENERIC_SERVICE_NAMES:
            cands.append(_Mention(name, m.start(), m.end()))
    for m in _CAMEL_SERVICE_RE.finditer(text):
        cands.append(_Mention(m.group(0), m.start(), m.end()))
    for m in _STANDALONE_SERVICE_RE.finditer(text):
        cands.append(_Mention(m.group(0).lower(), m.start(), m.end()))
    for m in _SERVICE_KV_RE.finditer(text):
        raw = m.group(1).rstrip(".-")
        candidate = raw.lower()
        if candidate and candidate not in _GENERIC_SERVICE_NAMES and candidate not in {"unknown", "none"}:
            cands.append(_Mention(candidate, m.start(1), m.start(1) + len(raw)))
    for m in _BRACKET_SERVICE_RE.finditer(text):
        name = m.group(1)
        suffix = name.rsplit("-", 1)[-1]
        if suffix in SERVICE_SUFFIXES and name not in _GENERIC_SERVICE_NAMES:
            cands.append(_Mention(name, m.start(1), m.end(1)))
    return _merge_mentions(cands)


def find_error_mentions(text: str) -> list[_Mention]:
    """Locate error codes: ``ERR_*``, keyword errors and HTTP status codes."""
    cands: list[_Mention] = []
    err_spans: list[tuple[int, int]] = []
    for m in _ERR_RE.finditer(text):
        cands.append(_Mention(m.group(0), m.start(), m.end()))
        err_spans.append((m.start(), m.end()))
    for m in _KEYWORD_ERR_RE.finditer(text):
        if any(s <= m.start() < e for s, e in err_spans):
            continue
        cands.append(_Mention(m.group(0), m.start(), m.end()))
    for regex in (_HTTP_CONTEXT_RE, _HTTP_REASON_RE):
        for m in regex.finditer(text):
            code = f"HTTP_{m.group(1)}"
            if any(s <= m.start(1) < e for s, e in err_spans):
                continue
            cands.append(_Mention(code, m.start(1), m.end(1)))
    return _merge_mentions(cands)


def _trim_path(path: str) -> str:
    path = path.rstrip(".,;:)")
    if path.endswith("}") and "{" not in path:
        path = path[:-1]
    return path.rstrip("/") or "/"


def find_api_mentions(text: str) -> list[_Mention]:
    """Locate ``METHOD /path`` endpoints and bare ``/a/b`` paths."""
    cands: list[_Mention] = []
    covered: list[tuple[int, int]] = []
    for m in _API_RE.finditer(text):
        path = _trim_path(m.group(2))
        end = m.start(2) + len(path)
        cands.append(_Mention(f"{m.group(1).upper()} {path}", m.start(), end))
        covered.append((m.start(2), end))
    for m in _BARE_PATH_RE.finditer(text):
        if any(s <= m.start() < e for s, e in covered):
            continue
        path = _trim_path(m.group(1))
        if path.count("/") < 2:
            continue
        cands.append(_Mention(f"ANY {path}", m.start(), m.start() + len(path)))
    return _merge_mentions(cands)


def extract_error_codes(text: str) -> list[str]:
    return unique_preserve(m.name for m in find_error_mentions(text))


def extract_services(text: str) -> list[str]:
    return unique_preserve(m.name for m in find_service_mentions(text))


def extract_apis(text: str) -> list[str]:
    return unique_preserve(m.name for m in find_api_mentions(text))


# ---------------------------------------------------------------------------
# Relation helpers
# ---------------------------------------------------------------------------


def _line_at(text: str, offset: int, base_line: int) -> int:
    return base_line + text.count("\n", 0, max(0, offset))


def _last_mention_before(mentions: list[_Mention], pos: int, max_gap: int = 200) -> Optional[_Mention]:
    best: Optional[_Mention] = None
    for m in mentions:
        if m.end <= pos and (pos - m.end) <= max_gap:
            if best is None or m.end > best.end:
                best = m
    return best


def _first_mention_after(mentions: list[_Mention], pos: int, max_gap: int = 80) -> Optional[_Mention]:
    for m in mentions:
        if m.start >= pos:
            return m if (m.start - pos) <= max_gap else None
    return None


def _mentions_between(mentions: list[_Mention], start: int, end: int) -> list[_Mention]:
    return [m for m in mentions if start <= m.start < end]


def _verbs_in_sentence(sentence: str) -> list[tuple[int, int, str]]:
    verbs: list[tuple[int, int, str]] = []
    for regex, vtype in ((_CALL_VERB_RE, "CALLS"), (_DEPEND_VERB_RE, "DEPENDS_ON")):
        for m in regex.finditer(sentence):
            verbs.append((m.start(), m.end(), vtype))
    verbs.sort(key=lambda v: (v[0], -(v[1] - v[0])))
    result: list[tuple[int, int, str]] = []
    last_end = -1
    for v in verbs:
        if v[0] < last_end:
            continue
        result.append(v)
        last_end = v[1]
    return result


def _sentence_service_edges(
    sentence: str, default_subject: Optional[str] = None
) -> list[tuple[str, str, str, int]]:
    """Return ``(source, target, type, char_offset)`` service relations."""
    services = find_service_mentions(sentence)
    edges: list[tuple[str, str, str, int]] = []
    verbs = _verbs_in_sentence(sentence)

    # Active voice: "<service> <verb> <service> [and <service> ...]"
    for idx, (v_start, v_end, vtype) in enumerate(verbs):
        subject = _last_mention_before(services, v_start)
        if subject is None:
            continue
        next_verb_start = verbs[idx + 1][0] if idx + 1 < len(verbs) else len(sentence)
        stop = next_verb_start
        boundary = _CLAUSE_END_RE.search(sentence, v_end, next_verb_start)
        if boundary:
            stop = boundary.start()
        for obj in _mentions_between(services, v_end, stop):
            if obj.name != subject.name:
                edges.append((subject.name, obj.name, vtype, v_start))

    # Passive voice: "<callee> is called by <caller>"
    for m in _PASSIVE_RE.finditer(sentence):
        callee = _last_mention_before(services, m.start())
        caller = _first_mention_after(services, m.end())
        if callee and caller and callee.name != caller.name:
            etype = "DEPENDS_ON" if "depended" in m.group("verb").lower() else "CALLS"
            edges.append((caller.name, callee.name, etype, m.start()))

    # Arrows: "gateway -> auth-service"
    for m in _ARROW_RE.finditer(sentence):
        src = _last_mention_before(services, m.start())
        dst = _first_mention_after(services, m.end(), max_gap=5)
        if src and dst and src.name != dst.name:
            edges.append((src.name, dst.name, "CALLS", m.start()))

    return edges


def _sentence_error_edges(
    sentence: str, default_subject: Optional[str] = None
) -> list[tuple[str, str, str, int, int]]:
    """Return ``(source, target, type, char_offset, weight)`` error relations."""
    errors = find_error_mentions(sentence)
    services = find_service_mentions(sentence)
    edges: list[tuple[str, str, str, int, int]] = []
    if not errors:
        return edges

    # "ERR_A is caused by ERR_B" -> ERR_B TRIGGERS ERR_A
    for m in _IS_CAUSED_BY_RE.finditer(sentence):
        effect = _last_mention_before(errors, m.start(), max_gap=200)
        cause = _first_mention_after(errors, m.end(), max_gap=80)
        if effect and cause and effect.name != cause.name:
            edges.append((cause.name, effect.name, "TRIGGERS", m.start(), 2))

    # "ERR_A is returned by S when <... ERR_B ...>" -> ERR_B TRIGGERS ERR_A
    for m in _PASSIVE_WHEN_RE.finditer(sentence):
        targets = [e for e in errors if m.start() <= e.start < m.end()]
        causes = [e for e in errors if e.start >= m.end()]
        for t in targets:
            for c in causes:
                if c.name != t.name:
                    edges.append((c.name, t.name, "TRIGGERS", m.start(), 2))

    # "<service> returns/emits/raises <ERR_X>"
    for vm in _RETURN_VERB_RE.finditer(sentence):
        subject_mention = _last_mention_before(services, vm.start(), max_gap=120)
        subject = subject_mention.name if subject_mention else default_subject
        if not subject:
            continue
        boundary = len(sentence)
        boundary_match = _CLAUSE_END_RE.search(sentence, vm.end())
        if boundary_match:
            boundary = boundary_match.start()
        later_verbs = [v.start() for v in _verbs_in_sentence(sentence) if v[0] >= vm.end()]
        later_returns = [r.start() for r in _RETURN_VERB_RE.finditer(sentence, vm.end())]
        if later_verbs:
            boundary = min(boundary, min(later_verbs))
        if later_returns:
            boundary = min(boundary, min(later_returns))
        for err in _mentions_between(errors, vm.end(), boundary):
            edges.append((subject, err.name, "TRIGGERS", vm.start(), 1))

    # "ERR_A is returned by <service>"
    for m in _PASSIVE_RETURN_RE.finditer(sentence):
        err = _last_mention_before(errors, m.start(), max_gap=60)
        svc = _first_mention_after(services, m.end(), max_gap=40)
        subject = svc.name if svc else default_subject
        if err and subject:
            edges.append((subject, err.name, "TRIGGERS", m.start(), 1))

    # "ERR_A causes / leads to / propagates as ... ERR_B"
    for vm in _CAUSE_VERB_RE.finditer(sentence):
        cause = _last_mention_before(errors, vm.start(), max_gap=120)
        if cause is None:
            continue
        target = _first_mention_after(errors, vm.end(), max_gap=80)
        if target is None or target.name == cause.name:
            continue
        edges.append((cause.name, target.name, "TRIGGERS", vm.start(), 2))
        for svc in _mentions_between(services, vm.end(), target.start):
            edges.append((svc.name, target.name, "TRIGGERS", svc.start, 1))

    return edges


def _doc_edges(
    chunk: Chunk, res: ExtractionResult, default_service: Optional[str]
) -> None:
    text = chunk.text
    for sentence, s_line, _e_line in split_sentences_with_lines(text, chunk.line_start, atomic_lines=False):
        if not sentence.strip():
            continue
        for src, dst, etype, offset in _sentence_service_edges(sentence, default_service):
            line = s_line + sentence.count("\n", 0, offset)
            res.add_edge(
                EdgeSpec(src, dst, etype, chunk.source_id, chunk.chunk_id, line, line, chunk.page, truncate(sentence, 240))
            )
        for src, dst, etype, offset, weight in _sentence_error_edges(sentence, default_service):
            line = s_line + sentence.count("\n", 0, offset)
            res.add_edge(
                EdgeSpec(src, dst, etype, chunk.source_id, chunk.chunk_id, line, line, chunk.page, truncate(sentence, 240), float(weight))
            )


def _log_edges(chunk: Chunk, res: ExtractionResult, default_service: Optional[str]) -> None:
    text = chunk.text
    lines = text.split("\n")
    base = chunk.line_start
    meta = chunk.metadata or {}
    service: Optional[str] = meta.get("service") or default_service
    if service in ("unknown", "Unknown", ""):
        service = default_service

    primary: list[tuple[str, int, str]] = []
    causes: list[tuple[int, str, list[_Mention], list[_Mention]]] = []
    for i, line in enumerate(lines):
        line_no = base + i
        m = _CAUSED_BY_RE.search(line)
        if m:
            if i == 0:
                for e in find_error_mentions(line[: m.start()]):
                    primary.append((e.name, line_no, line))
            clause = line[m.start():]
            causes.append((line_no, clause, find_error_mentions(clause), find_service_mentions(clause)))
        elif i == 0:
            for e in find_error_mentions(line):
                primary.append((e.name, line_no, line))

    if not primary:
        for i, line in enumerate(lines):
            if _CAUSED_BY_RE.search(line) or re.match(r"^\s*(?:at\s|File\s+\")", line):
                continue
            for e in find_error_mentions(line):
                primary.append((e.name, base + i, line))

    seen_primary: set[str] = set()
    primary_dedup: list[tuple[str, int, str]] = []
    for code, line_no, snippet in primary:
        if code not in seen_primary:
            seen_primary.add(code)
            primary_dedup.append((code, line_no, snippet))
    primary = primary_dedup

    if service:
        for code, line_no, snippet in primary:
            res.add_edge(
                EdgeSpec(service, code, "TRIGGERS", chunk.source_id, chunk.chunk_id, line_no, line_no, None, truncate(snippet, 240), 1.0)
            )

    for line_no, clause, c_errs, c_svcs in causes:
        for c in c_errs:
            for p_code, _p_line, _snip in primary:
                if c.name != p_code:
                    res.add_edge(
                        EdgeSpec(c.name, p_code, "TRIGGERS", chunk.source_id, chunk.chunk_id, line_no, line_no, None, truncate(clause, 240), 2.0)
                    )
            other_services = [d for d in c_svcs if d.name != service]
            if service and not other_services:
                res.add_edge(
                    EdgeSpec(service, c.name, "TRIGGERS", chunk.source_id, chunk.chunk_id, line_no, line_no, None, truncate(clause, 240), 1.0)
                )
            for d in c_svcs:
                res.add_edge(
                    EdgeSpec(d.name, c.name, "TRIGGERS", chunk.source_id, chunk.chunk_id, line_no, line_no, None, truncate(clause, 240), 1.0)
                )
                if service and d.name != service:
                    res.add_edge(
                        EdgeSpec(service, d.name, "DEPENDS_ON", chunk.source_id, chunk.chunk_id, line_no, line_no, None, truncate(clause, 240), 1.0)
                    )

    # Log call/dependency phrases (calling X, upstream X, downstream=X, to X, -> X, via X ...)
    if service:
        call_trigger = re.compile(
            r"\b(?:calling|calls?)\b|\b(?:upstream|downstream)\s*(?:service)?\s*[=:]?|->|→|\b(?:to|from|via)\b",
            re.IGNORECASE,
        )
        for m in call_trigger.finditer(text):
            svc = _first_mention_after(find_service_mentions(text), m.end(), max_gap=3)
            if svc and svc.name != service:
                line_no = _line_at(text, svc.start, base)
                line_text = lines[line_no - base] if 0 <= line_no - base < len(lines) else text
                res.add_edge(
                    EdgeSpec(service, svc.name, "CALLS", chunk.source_id, chunk.chunk_id, line_no, line_no, None, truncate(line_text, 240), 1.0)
                )
        depend_trigger = re.compile(r"\b(?:depends?\s+on|relies?\s+on)\b", re.IGNORECASE)
        for m in depend_trigger.finditer(text):
            svc = _first_mention_after(find_service_mentions(text), m.end(), max_gap=4)
            if svc and svc.name != service:
                line_no = _line_at(text, svc.start, base)
                res.add_edge(
                    EdgeSpec(service, svc.name, "DEPENDS_ON", chunk.source_id, chunk.chunk_id, line_no, line_no, None, truncate(text, 240), 1.0)
                )

    # Generic relation phrases on the header line ("auth-service calls token-service")
    header = lines[0] if lines else ""
    for src, dst, etype, offset in _sentence_service_edges(header, service):
        res.add_edge(
            EdgeSpec(src, dst, etype, chunk.source_id, chunk.chunk_id, base, base, None, truncate(header, 240), 1.0)
        )
    for src, dst, etype, offset, weight in _sentence_error_edges(header, service):
        res.add_edge(
            EdgeSpec(src, dst, etype, chunk.source_id, chunk.chunk_id, base, base, None, truncate(header, 240), float(weight))
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_chunk(chunk: Chunk, default_service: Optional[str] = None) -> ExtractionResult:
    """Extract graph nodes/edges with provenance from a single chunk."""
    res = ExtractionResult()
    doc_node = f"doc:{chunk.source_id}"
    text = chunk.text
    services = find_service_mentions(text)
    errors = find_error_mentions(text)
    apis = find_api_mentions(text)

    for m in services:
        res.add_node(m.name, "Service")
    for m in errors:
        res.add_node(m.name, "ErrorCode")
    for m in apis:
        res.add_node(m.name, "API")

    def add_edge_unique(source: str, target: str, etype: str, line: int, evidence: str, weight: float = 1.0) -> None:
        if source == target:
            return
        res.add_edge(EdgeSpec(source, target, etype, chunk.source_id, chunk.chunk_id, line, line, chunk.page, truncate(evidence, 240), weight))

    if chunk.kind == "log":
        _log_edges(chunk, res, default_service)
    else:
        res.add_node(doc_node, "Document", source_id=chunk.source_id, title=chunk.title, kind=chunk.kind)
        _doc_edges(chunk, res, default_service)
        # DEFINED_IN: everything mentioned in a document chunk is defined there
        for m in services + errors + apis:
            line = _line_at(text, m.start, chunk.line_start)
            snippet = text.split("\n")[line - chunk.line_start] if 0 <= line - chunk.line_start < len(text.split("\n")) else text
            res.add_edge(EdgeSpec(m.name, doc_node, "DEFINED_IN", chunk.source_id, chunk.chunk_id, line, line, chunk.page, truncate(snippet, 240), 1.0))
        # EXPOSES: service -> API for APIs described in the same chunk
        chunk_services = unique_preserve(m.name for m in services)
        if not chunk_services and default_service:
            chunk_services = [default_service]
        for api in apis:
            for svc_name in chunk_services:
                add_edge_unique(svc_name, api.name, "EXPOSES", _line_at(text, api.start, chunk.line_start), text, 1.0)

    # de-duplicate identical (source, target, type) edges inside the chunk, keeping strongest
    dedup: dict[tuple[str, str, str], EdgeSpec] = {}
    for e in res.edges:
        key = (e.source, e.target, e.type)
        existing = dedup.get(key)
        if existing is None:
            dedup[key] = e
        else:
            existing.weight = max(existing.weight, e.weight) + 0.1 * min(existing.weight, e.weight)
    res.edges = list(dedup.values())
    return res


def extract_entities(text: str, default_service: Optional[str] = None, kind: str = "doc") -> dict[str, Any]:
    """Convenience helper returning plain lists for ad-hoc extraction/testing."""
    chunk = Chunk(
        chunk_id="adhoc#c000",
        source_id="adhoc",
        title="adhoc",
        kind=kind,
        text=text,
        line_start=1,
        line_end=max(1, text.count("\n") + 1),
    )
    res = extract_chunk(chunk, default_service=default_service)
    out: dict[str, Any] = {
        "services": sorted({n for n, a in res.nodes.items() if a["type"] == "Service"}),
        "error_codes": sorted({n for n, a in res.nodes.items() if a["type"] == "ErrorCode"}),
        "apis": sorted({n for n, a in res.nodes.items() if a["type"] == "API"}),
        "calls": [],
        "depends_on": [],
        "triggers": [],
        "exposes": [],
        "defined_in": [],
        "edges": [e.to_dict() for e in res.edges],
    }
    type_map = {"CALLS": "calls", "DEPENDS_ON": "depends_on", "TRIGGERS": "triggers", "EXPOSES": "exposes", "DEFINED_IN": "defined_in"}
    for e in res.edges:
        bucket = type_map.get(e.type)
        if bucket:
            out[bucket].append((e.source, e.target))
    for key in ("calls", "depends_on", "triggers", "exposes", "defined_in"):
        out[key] = unique_preserve(out[key])
    return out
