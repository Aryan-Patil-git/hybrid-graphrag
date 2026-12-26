"""Generation layer: citation enforcement, extractive composer, optional LLM."""

from .cite_enforcer import (
    CITATION_RE,
    CiteEnforcer,
    enforce_citations,
    format_citation,
    parse_locator,
    split_claims,
)
from .composer import AnswerGenerator, ComposedAnswer, ExtractiveComposer
from .llm_client import LLMClient, LLMConfig

__all__ = [
    "CITATION_RE",
    "CiteEnforcer",
    "enforce_citations",
    "format_citation",
    "parse_locator",
    "split_claims",
    "AnswerGenerator",
    "ComposedAnswer",
    "ExtractiveComposer",
    "LLMClient",
    "LLMConfig",
]
