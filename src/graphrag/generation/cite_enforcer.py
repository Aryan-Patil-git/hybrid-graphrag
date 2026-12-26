"""Strict citation enforcement.

Every generated claim (sentence) must carry at least one citation token of the
form ``[source_id:L12-L18]`` (prose/logs) or ``[source_id:p3]`` (PDF pages),
and every cited source + locator must resolve to a chunk that is actually in
the retrieved context.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from ..models import Chunk, Citation, Evidence
from ..text_utils import content_tokens, split_sentences, truncate, unique_preserve

#: Citation token: ``[source_id:L12-L18]``, ``[source_id:L12]`` or ``[source_id:p3]``.
#: A locator is mandatory, so graph-path notation such as ``-[TRIGGERS]->`` is never
#: mistaken for a citation.
CITATION_RE = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_.\-]*):(L\d+(?:-L?\d+)?|p\d+)\]")
_LOCATOR_RE = re.compile(r"^(?:L(\d+)(?:-L?(\d+))?|p(\d+))$")

UNSUPPORTED_REASONS = {
    "no_citation": "No citation token found in the claim.",
    "unknown_source": "Cited source is not present in the retrieved context.",
    "page_not_in_context": "Cited page is not part of the retrieved context for this source.",
    "line_range_not_in_context": "Cited line range is not covered by any retrieved chunk of this source.",
    "invalid_range": "Cited line range is reversed or malformed.",
    "low_grounding": "Claim text has too little lexical overlap with the cited chunk.",
}


def format_citation(
    source_id: str,
    line_start: Optional[int] = None,
    line_end: Optional[int] = None,
    page: Optional[int] = None,
) -> str:
    if page is not None:
        return f"[{source_id}:p{page}]"
    ls = line_start or 1
    le = line_end or ls
    return f"[{source_id}:L{ls}-L{le}]"


def parse_locator(locator: str) -> tuple[str, int, int]:
    """Return ``("page", n, n)`` or ``("lines", start, end)``."""
    m = _LOCATOR_RE.match(locator or "")
    if not m:
        raise ValueError(f"Malformed citation locator: {locator!r}")
    if m.group(3) is not None:
        n = int(m.group(3))
        return "page", n, n
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) is not None else a
    return "lines", a, b


@dataclass
class _Ctx:
    chunk_id: str
    source_id: str
    title: str
    kind: str
    text: str
    line_start: int
    line_end: int
    page: Optional[int]
    section: Optional[str]
    citation: str
    raw: dict[str, Any]


def _ctx_from(item: Any) -> _Ctx:
    if isinstance(item, Chunk):
        raw = item.to_dict()
    elif isinstance(item, Evidence):
        raw = item.to_dict()
    elif isinstance(item, dict):
        raw = dict(item)
    else:
        raise TypeError(f"Unsupported retrieved item type: {type(item)!r}")
    source_id = raw["source_id"]
    page = raw.get("page")
    line_start = int(raw.get("line_start", 1))
    line_end = int(raw.get("line_end", line_start))
    citation = raw.get("citation") or format_citation(source_id, line_start, line_end, page)
    return _Ctx(
        chunk_id=raw.get("chunk_id", f"{source_id}#?"),
        source_id=source_id,
        title=raw.get("title", source_id),
        kind=raw.get("kind", "doc"),
        text=raw.get("text", ""),
        line_start=line_start,
        line_end=line_end,
        page=page,
        section=raw.get("section"),
        citation=citation,
        raw=raw,
    )


def _retrieved_dict(ctx: _Ctx) -> dict[str, Any]:
    out = dict(ctx.raw)
    out.setdefault("chunk_id", ctx.chunk_id)
    out.setdefault("title", ctx.title)
    out.setdefault("kind", ctx.kind)
    out.setdefault("line_start", ctx.line_start)
    out.setdefault("line_end", ctx.line_end)
    out.setdefault("page", ctx.page)
    out.setdefault("section", ctx.section)
    out.setdefault("text", ctx.text)
    out["citation"] = ctx.citation
    return out


def split_claims(answer: str) -> list[str]:
    """Split an answer into claims: one per sentence / bullet line."""
    claims: list[str] = []
    for raw_line in (answer or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^(?:[-*+\u2022]\s+|\d+[.)]\s+|#{1,6}\s+)", "", line).strip()
        if not line:
            continue
        for sentence in split_sentences(line):
            sentence = sentence.strip()
            if sentence:
                claims.append(sentence)
    return claims


@dataclass
class _CiteCheck:
    token: str
    source_id: str
    locator: str
    valid: bool
    reason: Optional[str]
    citation: Optional[Citation]
    ctx: Optional[_Ctx]


class CiteEnforcer:
    """Validate claims against the retrieved context."""

    def __init__(
        self,
        retrieved: Iterable[Any],
        require_locator: bool = True,
        min_grounding: float = 0.0,
        strict: bool = True,
    ) -> None:
        self.context: list[_Ctx] = [_ctx_from(r) for r in retrieved]
        self.require_locator = bool(require_locator)
        self.min_grounding = float(min_grounding)
        self.strict = bool(strict)
        self._by_source: dict[str, list[_Ctx]] = {}
        for ctx in self.context:
            self._by_source.setdefault(ctx.source_id, []).append(ctx)
        self._ctx_tokens: dict[str, set[str]] = {ctx.chunk_id: set(content_tokens(ctx.text)) for ctx in self.context}

    # -- citation resolution ------------------------------------------------
    def _check_citation(self, token: str, source_id: str, locator: str) -> _CiteCheck:
        candidates = self._by_source.get(source_id)
        if not candidates:
            return _CiteCheck(token, source_id, locator, False, "unknown_source", None, None)
        if not locator:
            return _CiteCheck(token, source_id, locator, False, "missing_locator", None, None)
        try:
            kind, a, b = parse_locator(locator)
        except ValueError:
            return _CiteCheck(token, source_id, locator, False, "invalid_range", None, None)
        if kind == "page":
            for ctx in candidates:
                if ctx.page is not None and ctx.page == a:
                    cit = Citation(
                        source_id=source_id, chunk_id=ctx.chunk_id, title=ctx.title, kind=ctx.kind,
                        locator=locator, line_start=ctx.line_start, line_end=ctx.line_end, page=ctx.page,
                        citation=token, text=truncate(ctx.text, 600),
                    )
                    return _CiteCheck(token, source_id, locator, True, None, cit, ctx)
            return _CiteCheck(token, source_id, locator, False, "page_not_in_context", None, None)
        if b < a:
            return _CiteCheck(token, source_id, locator, False, "invalid_range", None, None)
        for ctx in candidates:
            if ctx.line_start <= a and b <= ctx.line_end:
                cit = Citation(
                    source_id=source_id, chunk_id=ctx.chunk_id, title=ctx.title, kind=ctx.kind,
                    locator=locator, line_start=a, line_end=b, page=ctx.page,
                    citation=token, text=truncate(ctx.text, 600),
                )
                return _CiteCheck(token, source_id, locator, True, None, cit, ctx)
        return _CiteCheck(token, source_id, locator, False, "line_range_not_in_context", None, None)

    # -- claim validation ---------------------------------------------------
    def validate_claim(self, claim: str) -> dict[str, Any]:
        matches = list(CITATION_RE.finditer(claim))
        checks = [self._check_citation(m.group(0), m.group(1), m.group(2)) for m in matches]
        valid_checks = [c for c in checks if c.valid]
        invalid_checks = [c for c in checks if not c.valid]

        claim_tokens = set(content_tokens(CITATION_RE.sub(" ", claim)))
        grounding = 0.0
        if claim_tokens and valid_checks:
            for check in valid_checks:
                ctx = check.ctx
                if ctx is None:
                    continue
                overlap = len(claim_tokens & self._ctx_tokens.get(ctx.chunk_id, set())) / len(claim_tokens)
                grounding = max(grounding, overlap)
        elif not claim_tokens and valid_checks:
            grounding = 1.0

        reason: Optional[str] = None
        if not matches:
            reason = "no_citation"
        elif invalid_checks:
            reason = invalid_checks[0].reason
        elif not valid_checks:
            reason = "no_citation"
        elif self.min_grounding > 0 and grounding < self.min_grounding:
            reason = "low_grounding"

        supported = reason is None
        return {
            "claim": claim,
            "supported": supported,
            "reason": reason,
            "citations": [c.token for c in valid_checks],
            "invalid_citations": [
                {"token": c.token, "source_id": c.source_id, "locator": c.locator, "reason": c.reason}
                for c in invalid_checks
            ],
            "grounding_score": round(float(grounding), 4),
            "_valid_objects": [c.citation for c in valid_checks if c.citation is not None],
        }

    def enforce(
        self,
        answer: str,
        graph_paths: Optional[list[dict[str, Any]]] = None,
        retrieved: Optional[list[Any]] = None,
    ) -> dict[str, Any]:
        """Validate ``answer``; in strict mode rebuild it from supported claims only."""
        claims = split_claims(answer)
        claim_results: list[dict[str, Any]] = []
        verified: list[Citation] = []
        unsupported: list[dict[str, Any]] = []
        supported_claims: list[str] = []
        total_citations = 0
        valid_citations = 0

        for claim in claims:
            res = self.validate_claim(claim)
            for obj in res.pop("_valid_objects"):
                verified.append(obj)
            claim_results.append(res)
            total_citations += len(res["citations"]) + len(res["invalid_citations"])
            valid_citations += len(res["citations"])
            if res["supported"]:
                supported_claims.append(claim)
            else:
                unsupported.append(
                    {
                        "claim": claim,
                        "reason": res["reason"],
                        "detail": UNSUPPORTED_REASONS.get(res["reason"] or "", ""),
                        "invalid_citations": res["invalid_citations"],
                    }
                )

        # de-duplicate verified citations while preserving order
        unique_citations: list[Citation] = []
        seen: set[tuple[str, str]] = set()
        for cit in verified:
            key = (cit.source_id, cit.locator)
            if key not in seen:
                seen.add(key)
                unique_citations.append(cit)

        if self.strict:
            final_answer = " ".join(supported_claims).strip()
        else:
            final_answer = (answer or "").strip()

        total_claims = len(claim_results)
        supported_count = len(supported_claims)
        retrieved_out = [_retrieved_dict(ctx) for ctx in self.context]
        if retrieved is not None:
            retrieved_out = retrieved
        return {
            "answer": final_answer,
            "citations": [c.to_dict() for c in unique_citations],
            "unsupported_claims": unsupported,
            "graph_paths": list(graph_paths or []),
            "retrieved": retrieved_out,
            "claims": claim_results,
            "stats": {
                "total_claims": total_claims,
                "supported_claims": supported_count,
                "unsupported_claims": len(unsupported),
                "citation_accuracy": round(supported_count / total_claims, 4) if total_claims else 1.0,
                "total_citations": total_citations,
                "valid_citations": valid_citations,
                "invalid_citations": total_citations - valid_citations,
                "citation_validity": round(valid_citations / total_citations, 4) if total_citations else 1.0,
            },
        }


def enforce_citations(
    answer: str,
    retrieved: Iterable[Any],
    graph_paths: Optional[list[dict[str, Any]]] = None,
    strict: bool = True,
    min_grounding: float = 0.0,
) -> dict[str, Any]:
    """Functional convenience wrapper around :class:`CiteEnforcer`."""
    enforcer = CiteEnforcer(retrieved, strict=strict, min_grounding=min_grounding)
    return enforcer.enforce(answer, graph_paths=graph_paths)
