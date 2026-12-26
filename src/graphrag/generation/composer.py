"""Answer generation: deterministic extractive composer + optional LLM path.

The extractive composer stitches verbatim sentences from the retrieved chunks
into a cited answer. Every sentence keeps the exact line range it came from, so
the output passes :class:`~graphrag.generation.cite_enforcer.CiteEnforcer`
without any model. Multi-hop graph paths are rendered as explicit claims whose
citations point at the chunks that justify each edge.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from ..models import Evidence, RetrievalResult
from ..text_utils import content_tokens, node_matches_entity, split_sentences_with_lines, truncate
from .cite_enforcer import CiteEnforcer, format_citation
from .llm_client import LLMClient

_STACK_FRAME_RE = re.compile(r'^\s*(?:at\s+\S|File\s+"|Traceback\b|\.\.\.|goroutine\s+\d+)')
_SKIP_LINE_RE = re.compile(r"^\s*(?:\|.*\||[-=]{3,}|```.*)\s*$")
_CAUSAL_QUERY_RE = re.compile(
    r"\b(?:why|how|cause[sd]?|causing|cascade[sd]?|trigger(?:s|ed)?|lead(?:s)?|led|result(?:s|ed)?|"
    r"affect(?:s|ed)?|impact(?:s|ed)?|propagat(?:e|es|ed)|root\s+cause|fail(?:s|ed|ure)?|outage|"
    r"depend(?:s|ency|encies)?|path|chain|downstream|upstream)\b",
    re.IGNORECASE,
)
_DEFINITIONAL_QUERY_RE = re.compile(
    r"\b(?:what\s+(?:does|is|are|do|did)|what's|meaning|mean|definition|define|explain|describe|overview)\b",
    re.IGNORECASE,
)


def _sentence_entity_hit(low: str, entity: str) -> bool:
    """Entity match inside a sentence, with special handling for HTTP_NNN codes."""
    e = entity.lower().strip()
    if e.startswith("any "):
        e = e[4:]
    if not e:
        return False
    if e.startswith("http_"):
        code = e[5:]
        if re.search(r"\bhttp(?:/\d(?:\.\d)?)?\s*(?:status\s*)?" + re.escape(code) + r"\b", low):
            return True
        return re.search(r"\b" + re.escape(code) + r"\s*\(", low) is not None
    return e in low


@dataclass
class ComposedAnswer:
    text: str
    mode: str
    notes: list[str] = field(default_factory=list)


class ExtractiveComposer:
    """Deterministic, citation-first answer composer (no model required)."""

    def __init__(
        self,
        max_sentences: int = 5,
        max_path_claims: int = 3,
        max_per_chunk: int = 1,
        min_sentence_chars: int = 12,
    ) -> None:
        self.max_sentences = int(max_sentences)
        self.max_path_claims = int(max_path_claims)
        self.max_per_chunk = int(max_per_chunk)
        self.min_sentence_chars = int(min_sentence_chars)

    # -- graph path claims --------------------------------------------------
    def _entity_hits(self, path: dict[str, Any], entities: list[str]) -> int:
        nodes = list(path.get("nodes", []))
        return sum(1 for ent in entities if any(node_matches_entity(n, ent) for n in nodes))

    def _path_claims(self, retrieval: RetrievalResult, evidence_by_id: dict[str, Evidence]) -> list[str]:
        from ..retrieval.hybrid_fusion import detect_query_intent

        entities = list(retrieval.parsed.get("entities", []))
        intent = detect_query_intent(retrieval.query or "", retrieval.parsed or {})
        failure_intent = intent == "failure"
        dependency_intent = intent == "dependency"
        candidates: list[tuple[float, dict[str, Any]]] = []
        for path in retrieval.graph_paths:
            if int(path.get("hops", 0)) < 2:
                continue
            edges = path.get("edges", [])
            if not edges or not all(e.get("chunk_id") in evidence_by_id for e in edges):
                continue
            hits = self._entity_hits(path, entities)
            # Only surface a multi-hop path when it connects at least two query
            # entities, or when the question is about failure/dependencies.
            if hits < 2 and not (failure_intent and hits >= 1):
                continue
            weight = sum(float(e.get("weight", 1.0)) for e in edges)
            n_edges = len(edges) or 1
            reversed_count = sum(1 for e in edges if e.get("reversed"))
            consistent = 1 if reversed_count in (0, len(edges)) else 0
            trigger_edges = sum(1 for e in edges if e.get("type") == "TRIGGERS")
            service_edges = sum(1 for e in edges if e.get("type") in ("CALLS", "DEPENDS_ON"))
            trigger_ratio = trigger_edges / n_edges
            service_ratio = service_edges / n_edges
            bonus = 0.75 * consistent
            if failure_intent:
                bonus += 4.0 * trigger_ratio - 1.5 * service_edges
                if not consistent and n_edges >= 3:
                    bonus -= 4.0 * (n_edges - 2)
            elif dependency_intent:
                bonus += 2.0 * service_ratio
            score = 2.0 * hits + 1.0 * int(path.get("hops", 0)) + 0.2 * weight + bonus
            candidates.append((score, path))
        candidates.sort(key=lambda item: (-item[0], -int(item[1].get("hops", 0)), item[1].get("text", "")))

        selected: list[tuple[str, ...]] = []
        seen_texts: set[str] = set()
        claims: list[str] = []
        for _score, path in candidates:
            nodes = tuple(path.get("nodes", []))
            path_text = path.get("text", "")
            if not path_text or path_text in seen_texts:
                continue
            seen_texts.add(path_text)
            if any(nodes[: len(sel)] == sel for sel in selected):
                continue  # prefix of an already chosen, longer path
            citations: list[str] = []
            seen: set[str] = set()
            for edge in path.get("edges", []):
                ev = evidence_by_id[edge["chunk_id"]]
                token = format_citation(
                    ev.source_id,
                    int(edge.get("line_start") or ev.line_start),
                    int(edge.get("line_end") or ev.line_end),
                    ev.page,
                )
                if token not in seen:
                    seen.add(token)
                    citations.append(token)
            text = path.get("text", "")
            if not text or not citations:
                continue
            selected.append(nodes)
            claims.append(f"Graph path: {text} {''.join(citations)}.")
            if len(claims) >= self.max_path_claims:
                break
        return claims

    # -- sentence claims ----------------------------------------------------
    def _sentence_candidates(
        self, retrieval: RetrievalResult, evidence_by_id: dict[str, Evidence]
    ) -> list[dict[str, Any]]:
        parsed = retrieval.parsed
        q_tokens = set(parsed.get("keywords", []))
        entities = list(parsed.get("entities", []))
        definitional = bool(_DEFINITIONAL_QUERY_RE.search(retrieval.query or ""))
        candidates: list[dict[str, Any]] = []
        for rank, ev in enumerate(retrieval.evidence):
            atomic = ev.kind == "log"
            for idx, (sentence, s_line, e_line) in enumerate(
                split_sentences_with_lines(ev.text, ev.line_start, atomic_lines=atomic)
            ):
                clean = " ".join(sentence.split()).strip()
                if len(clean) < self.min_sentence_chars:
                    continue
                if _SKIP_LINE_RE.match(clean) or _STACK_FRAME_RE.match(clean):
                    continue
                s_tokens = set(content_tokens(clean))
                overlap = (len(q_tokens & s_tokens) / len(q_tokens)) if q_tokens else 0.0
                low = clean.lower()
                ent_hits = sum(1 for ent in entities if _sentence_entity_hit(low, ent))
                ent_score = (ent_hits / len(entities)) if entities else 0.0
                score = (
                    2.5 * overlap
                    + 1.5 * ent_score
                    + 10.0 * float(ev.score)
                    + (0.4 if ev.graph_paths else 0.0)
                    + (0.05 if idx == 0 else 0.0)
                )
                # Definitional questions should be answered from documentation first,
                # and from sentences that actually mention the queried entity.
                if definitional:
                    if ev.kind == "log":
                        score *= 0.35
                    if entities and ent_hits == 0:
                        score *= 0.15
                candidates.append(
                    {
                        "score": score,
                        "chunk_id": ev.chunk_id,
                        "evidence_rank": rank,
                        "sentence": clean,
                        "s_line": s_line,
                        "e_line": e_line,
                        "tokens": s_tokens,
                    }
                )
        return candidates

    @staticmethod
    def _redundant(tokens: set[str], chosen_tokens: list[set[str]]) -> bool:
        if not tokens:
            return True
        for other in chosen_tokens:
            union = tokens | other
            if union and len(tokens & other) / len(union) >= 0.8:
                return True
        return False

    def compose(self, query: str, retrieval: RetrievalResult) -> str:
        if not retrieval.evidence:
            return ""
        evidence_by_id = {e.chunk_id: e for e in retrieval.evidence}
        claims: list[str] = self._path_claims(retrieval, evidence_by_id)

        candidates = self._sentence_candidates(retrieval, evidence_by_id)
        candidates.sort(key=lambda c: (-c["score"], c["evidence_rank"], c["s_line"]))
        per_chunk: dict[str, int] = {}
        chosen_tokens: list[set[str]] = []
        sentence_claims: list[str] = []
        for cand in candidates:
            if len(sentence_claims) >= self.max_sentences:
                break
            cid = cand["chunk_id"]
            if per_chunk.get(cid, 0) >= self.max_per_chunk:
                continue
            if self._redundant(cand["tokens"], chosen_tokens):
                continue
            ev = evidence_by_id[cid]
            body = cand["sentence"].rstrip()
            if body.endswith((".", "!", "?")):
                body = body[:-1].rstrip()
            token = format_citation(ev.source_id, cand["s_line"], cand["e_line"], ev.page)
            sentence_claims.append(f"{body} {token}.")
            per_chunk[cid] = per_chunk.get(cid, 0) + 1
            chosen_tokens.append(cand["tokens"])

        if not sentence_claims and not claims:
            # Fallback for very short chunks: cite the top chunk verbatim.
            ev = retrieval.evidence[0]
            body = truncate(" ".join(ev.text.split()), 400).rstrip(".")
            claims.append(f"{body} {format_citation(ev.source_id, ev.line_start, ev.line_end, ev.page)}.")

        return " ".join(claims + sentence_claims).strip()


class AnswerGenerator:
    """Extractive composer with optional LLM generation validated by the enforcer."""

    def __init__(
        self,
        composer: Optional[ExtractiveComposer] = None,
        llm_client: Optional[LLMClient] = None,
        min_llm_accuracy: float = 1.0,
    ) -> None:
        self.composer = composer or ExtractiveComposer()
        self.llm = llm_client
        self.min_llm_accuracy = float(min_llm_accuracy)

    @classmethod
    def from_env(cls, composer: Optional[ExtractiveComposer] = None) -> "AnswerGenerator":
        from .llm_client import LLMConfig

        cfg = LLMConfig.from_env()
        client = LLMClient(cfg) if cfg.enabled else None
        return cls(composer=composer, llm_client=client)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm is not None and self.llm.enabled)

    def _llm_answer(self, query: str, retrieval: RetrievalResult) -> tuple[Optional[str], str]:
        if not self.llm_enabled or self.llm is None:
            return None, "llm-not-configured"
        raw = self.llm.complete(query, retrieval.evidence, retrieval.graph_paths)
        if not raw:
            return None, self.llm.last_error or "empty-llm-response"
        retrieved = [e.to_dict() for e in retrieval.evidence]
        verdict = CiteEnforcer(retrieved, strict=True).enforce(raw, graph_paths=retrieval.graph_paths)
        stats = verdict["stats"]
        if stats["supported_claims"] > 0 and stats["citation_accuracy"] >= self.min_llm_accuracy:
            return verdict["answer"], "llm"
        return None, f"llm-answer-rejected (citation_accuracy={stats['citation_accuracy']})"

    def generate(
        self, query: str, retrieval: RetrievalResult, use_llm: Optional[bool] = None
    ) -> ComposedAnswer:
        if not retrieval.evidence:
            return ComposedAnswer("", "no-evidence")
        want_llm = self.llm_enabled if use_llm is None else bool(use_llm)
        notes: list[str] = []
        if want_llm:
            if not self.llm_enabled:
                notes.append("llm-not-configured: falling back to extractive composer")
            else:
                llm_text, status = self._llm_answer(query, retrieval)
                if llm_text:
                    return ComposedAnswer(llm_text, "llm", ["answer generated by llm and passed citation enforcement"])
                notes.append(f"fallback: {status}")
        text = self.composer.compose(query, retrieval)
        mode = "extractive-fallback" if want_llm and self.llm_enabled else "extractive"
        return ComposedAnswer(text, mode, notes)
