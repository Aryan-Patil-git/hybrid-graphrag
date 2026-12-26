"""Query parsing: pull exact error codes, service names and API paths out of a
natural-language question so BM25 and graph seeding get crisp anchors."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Optional

from ..ingestion.entity_extract import find_api_mentions, find_error_mentions, find_service_mentions
from ..text_utils import content_tokens, unique_preserve

_BARE_HTTP_RE = re.compile(
    r"(?<![\w./-])([45]\d{2})(?![\w%])(?!\s*(?:ms|s|sec|secs|seconds|milliseconds|mb|gb|kb|bytes|retries|requests|times|px|hz|rpm)\b)",
    re.IGNORECASE,
)
_GENERIC_ALIASES = frozenset(
    {"service", "api", "the", "data", "web", "app", "http", "core", "main", "base", "gateway", "proxy", "server", "client"}
)


@dataclass
class ParsedQuery:
    raw: str
    error_codes: list[str] = field(default_factory=list)
    services: list[str] = field(default_factory=list)
    apis: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)

    @property
    def entities(self) -> list[str]:
        return unique_preserve(self.error_codes + self.services + self.apis)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["entities"] = self.entities
        return d


def parse_query(
    query: str,
    known_services: Optional[Iterable[str]] = None,
    known_apis: Optional[Iterable[str]] = None,
) -> ParsedQuery:
    """Parse a natural-language query into exact anchors + content keywords."""
    query = query or ""
    parsed = ParsedQuery(raw=query)

    # Error codes: ERR_*, keyword errors, HTTP status codes (with or without "HTTP")
    codes: list[str] = []
    for m in find_error_mentions(query):
        codes.append(m.name)
    for m in _BARE_HTTP_RE.finditer(query):
        codes.append(f"HTTP_{m.group(1)}")
    parsed.error_codes = unique_preserve(codes)

    # Services: explicit mentions plus aliases of known graph services
    services: list[str] = [m.name for m in find_service_mentions(query)]
    lower_query = query.lower()

    def _word_in_query(word: str) -> bool:
        return re.search(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", lower_query) is not None

    known_service_list = list(known_services or [])
    for svc in known_service_list:
        name = str(svc)
        low = name.lower()
        if _word_in_query(low):
            services.append(name)
            continue
        if "-" in low:
            head = low.split("-", 1)[0]
            if len(head) >= 4 and head not in _GENERIC_ALIASES and _word_in_query(head):
                services.append(name)
    parsed.services = unique_preserve(services)

    # APIs: explicit METHOD /path or bare /path
    apis: list[str] = [m.name for m in find_api_mentions(query)]
    known_api_list = list(known_apis or [])
    paths_in_query = [a.split(" ", 1)[1] for a in apis if " " in a]
    for api in known_api_list:
        api_str = str(api)
        if " " in api_str:
            method, path = api_str.split(" ", 1)
            if api_str.lower() in lower_query or (
                method != "ANY" and path in paths_in_query and re.search(r"\b" + re.escape(method) + r"\b", query, re.IGNORECASE)
            ):
                apis.append(api_str)
    parsed.apis = unique_preserve(apis)

    parsed.keywords = unique_preserve(content_tokens(query))
    return parsed


def resolve_graph_seeds(parsed: ParsedQuery, graph: Any, max_fuzzy: int = 6) -> list[str]:
    """Map parsed entities to existing graph nodes; fall back to keyword matching."""
    seeds: list[str] = []

    def _add(node: str) -> None:
        if node not in seeds:
            seeds.append(node)

    for entity in parsed.entities:
        found = graph.find_nodes(entity)
        if not found and entity.startswith("ANY "):
            found = graph.find_nodes(entity[4:])
        if not found and " " in entity and entity.startswith(("GET ", "POST ", "PUT ", "PATCH ", "DELETE ")):
            # a query naming a concrete method should also find a bare ANY /path node
            path = entity.split(" ", 1)[1]
            found = [n for n in graph.nodes if isinstance(n, str) and n.startswith("ANY ") and n.split(" ", 1)[1] == path]
        for node in found:
            _add(node)

    if seeds:
        return seeds

    # Fallback: fuzzy keyword -> node-name matching (e.g. "redis" -> redis-cache)
    keywords = sorted(set(parsed.keywords), key=len, reverse=True)
    for kw in keywords:
        if len(kw) < 4 or kw in _GENERIC_ALIASES:
            continue
        for node in graph.nodes:
            if not isinstance(node, str) or node.startswith("doc:"):
                continue
            node_low = node.lower()
            node_parts = [p for p in re.split(r"[-_/ ]+", node_low) if p]
            if kw == node_low or kw in node_parts or (len(kw) >= 5 and kw in node_low):
                _add(node)
                if len(seeds) >= max_fuzzy:
                    return seeds
    return seeds
