"""Strict citation parsing, acceptance, rejection and answer rebuilding."""
from __future__ import annotations

import pytest

from graphrag.generation.cite_enforcer import (
    CITATION_RE,
    CiteEnforcer,
    enforce_citations,
    format_citation,
    parse_locator,
    split_claims,
)
from graphrag.models import Chunk, Evidence

CHUNK_A = Chunk(
    chunk_id="doc-a#c000",
    source_id="doc-a",
    title="Auth Service",
    kind="doc",
    text="auth-service returns ERR_AUTH_503 when token-service times out.",
    line_start=10,
    line_end=15,
    section="Errors",
)
CHUNK_B = Chunk(
    chunk_id="log-inc#e000",
    source_id="log-inc",
    title="Incident",
    kind="log",
    text="ERROR [redis-cache] ERR_REDIS_OOM memory limit exceeded",
    line_start=1,
    line_end=3,
    section="ERROR [redis-cache]",
)
CHUNK_P = Chunk(
    chunk_id="manual#p001",
    source_id="manual",
    title="Runbook",
    kind="doc",
    text="gateway maps upstream failures to HTTP 503.",
    line_start=1,
    line_end=1,
    page=2,
)
CONTEXT = [CHUNK_A, CHUNK_B, CHUNK_P]


# ---------------------------------------------------------------------------
# Citation tokens / locators / claims
# ---------------------------------------------------------------------------


def test_citation_formatting_and_locator_parsing() -> None:
    assert format_citation("doc-a", 12, 18) == "[doc-a:L12-L18]"
    assert format_citation("doc-a", 12) == "[doc-a:L12-L12]"
    assert format_citation("doc-a", 12, 12) == "[doc-a:L12-L12]"
    assert format_citation("manual", page=3) == "[manual:p3]"
    assert format_citation("manual", 1, 9, page=3) == "[manual:p3]"  # page wins for PDFs
    assert CHUNK_A.citation() == "[doc-a:L10-L15]"
    assert CHUNK_P.citation() == "[manual:p2]"

    assert parse_locator("L12-L18") == ("lines", 12, 18)
    assert parse_locator("L12") == ("lines", 12, 12)
    assert parse_locator("L12-18") == ("lines", 12, 18)
    assert parse_locator("p3") == ("page", 3, 3)
    for bad in ("", "12-18", "L", "p", "Lx-Ly", "P3", "lines 1-2"):
        with pytest.raises(ValueError):
            parse_locator(bad)


def test_citation_regex_requires_a_locator_and_ignores_graph_notation() -> None:
    tokens = [m.group(0) for m in CITATION_RE.finditer(
        "See [doc-a:L10-L15], [doc_v2.1:p7], [log-inc:L3] and [doc-a:L1-L2]. "
        "Not citations: [TRIGGERS], [doc-a], [doc-a:12-18], -[CALLS]->, [doc-a:Lx]."
    )]
    assert tokens == ["[doc-a:L10-L15]", "[doc_v2.1:p7]", "[log-inc:L3]", "[doc-a:L1-L2]"]


def test_split_claims_handles_sentences_bullets_numbering_and_headings() -> None:
    answer = (
        "# Summary\n"
        "- First bullet [doc-a:L1-L2].\n"
        "* Second bullet with two sentences. Second sentence here.\n"
        "1. Numbered claim [doc-b:L3-L4].\n"
        "2) Another one.\n"
        "\n"
        "Plain paragraph claim one. Plain paragraph claim two [doc-c:p1].\n"
    )
    claims = split_claims(answer)
    assert claims == [
        "Summary",
        "First bullet [doc-a:L1-L2].",
        "Second bullet with two sentences.",
        "Second sentence here.",
        "Numbered claim [doc-b:L3-L4].",
        "Another one.",
        "Plain paragraph claim one.",
        "Plain paragraph claim two [doc-c:p1].",
    ]
    assert split_claims("") == [] and split_claims("   \n\n") == []


# ---------------------------------------------------------------------------
# Acceptance
# ---------------------------------------------------------------------------


def test_valid_claims_with_line_and_page_citations_are_accepted() -> None:
    answer = (
        "- auth-service returns ERR_AUTH_503 when token-service times out [doc-a:L10-L15].\n"
        "- ERR_REDIS_OOM started the cascade [log-inc:L1-L3].\n"
        "- The runbook maps gateway failures to HTTP 503 [manual:p2].\n"
    )
    paths = [{"text": "ERR_REDIS_OOM -[TRIGGERS]-> ERR_AUTH_503"}]
    result = enforce_citations(answer, CONTEXT, graph_paths=paths)

    assert result["unsupported_claims"] == []
    assert result["stats"] == {
        "total_claims": 3,
        "supported_claims": 3,
        "unsupported_claims": 0,
        "citation_accuracy": 1.0,
        "total_citations": 3,
        "valid_citations": 3,
        "invalid_citations": 0,
        "citation_validity": 1.0,
    }
    assert result["graph_paths"] == paths
    # strict mode rebuilds the answer from supported claims only, keeping citations intact
    assert result["answer"].split(". ") == [
        "auth-service returns ERR_AUTH_503 when token-service times out [doc-a:L10-L15]",
        "ERR_REDIS_OOM started the cascade [log-inc:L1-L3]",
        "The runbook maps gateway failures to HTTP 503 [manual:p2].",
    ]
    assert [c["citation"] for c in result["citations"]] == [
        "[doc-a:L10-L15]", "[log-inc:L1-L3]", "[manual:p2]",
    ]
    doc_cit, log_cit, pdf_cit = result["citations"]
    assert doc_cit["source_id"] == "doc-a" and doc_cit["locator"] == "L10-L15"
    assert (doc_cit["line_start"], doc_cit["line_end"], doc_cit["page"]) == (10, 15, None)
    assert doc_cit["chunk_id"] == "doc-a#c000" and doc_cit["title"] == "Auth Service" and doc_cit["kind"] == "doc"
    assert log_cit["kind"] == "log" and log_cit["chunk_id"] == "log-inc#e000"
    assert pdf_cit["page"] == 2 and pdf_cit["locator"] == "p2" and pdf_cit["source_id"] == "manual"
    assert pdf_cit["line_start"] == 1 and pdf_cit["line_end"] == 1
    # retrieved context is echoed back with resolved citation tokens
    assert [r["citation"] for r in result["retrieved"]] == [
        "[doc-a:L10-L15]", "[log-inc:L1-L3]", "[manual:p2]",
    ]
    assert result["claims"][0]["grounding_score"] == 1.0


def test_subranges_multiple_citations_and_single_line_tokens_are_accepted() -> None:
    enforcer = CiteEnforcer(CONTEXT)
    assert enforcer.validate_claim("Auth failures bubble up [doc-a:L12-L14].")["supported"]
    assert enforcer.validate_claim("Auth failures bubble up [doc-a:L12].")["supported"]
    assert enforcer.validate_claim("Auth failures bubble up [doc-a:L12-L12].")["supported"]
    assert enforcer.validate_claim("Boundary line [doc-a:L10-L10].")["supported"]
    assert enforcer.validate_claim("Boundary line [doc-a:L15-L15].")["supported"]

    multi = enforcer.validate_claim(
        "auth-service returns ERR_AUTH_503 [doc-a:L10-L15] because redis ran out of memory [log-inc:L1-L3]."
    )
    assert multi["supported"] is True
    assert multi["citations"] == ["[doc-a:L10-L15]", "[log-inc:L1-L3]"]
    assert multi["invalid_citations"] == []

    verdict = enforcer.enforce("Auth failures bubble up [doc-a:L12-L14].")
    cit = verdict["citations"][0]
    assert (cit["line_start"], cit["line_end"], cit["locator"]) == (12, 14, "L12-L14")
    assert verdict["stats"]["citation_accuracy"] == 1.0 and verdict["stats"]["citation_validity"] == 1.0


def test_enforcer_accepts_chunks_evidence_and_dict_context_forms() -> None:
    evidence = Evidence(
        chunk_id="doc-a#c000", source_id="doc-a", title="Auth Service", kind="doc",
        text=CHUNK_A.text, line_start=10, line_end=15, page=None, section="Errors",
        score=0.5, rrf_score=0.5,
    )
    answer = "auth-service returns ERR_AUTH_503 when token-service times out [doc-a:L10-L15]."
    for context in ([CHUNK_A], [evidence], [CHUNK_A.to_dict()], [evidence.to_dict()]):
        verdict = CiteEnforcer(context).enforce(answer)
        assert verdict["stats"]["citation_accuracy"] == 1.0
        assert verdict["citations"][0]["chunk_id"] == "doc-a#c000"
        assert verdict["answer"] == answer
    # an explicit retrieved= override is echoed verbatim in the output
    override = [{"custom": True}]
    assert CiteEnforcer([CHUNK_A]).enforce(answer, retrieved=override)["retrieved"] == override


# ---------------------------------------------------------------------------
# Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("claim", "reason"),
    [
        ("auth-service returns ERR_AUTH_503.", "no_citation"),
        ("ERR_REDIS_OOM -[TRIGGERS]-> ERR_TOKEN_TIMEOUT -[CALLS]-> token-service.", "no_citation"),
        ("auth-service returns ERR_AUTH_503 [doc-a:10-15].", "no_citation"),
        ("auth-service returns ERR_AUTH_503 [doc-a].", "no_citation"),
        ("ERR_REDIS_OOM started it [doc-unknown:L1-L3].", "unknown_source"),
        ("auth-service returns ERR_AUTH_503 [doc-a:L15-L10].", "invalid_range"),
        ("auth-service returns ERR_AUTH_503 [doc-a:L14-L20].", "line_range_not_in_context"),
        ("auth-service returns ERR_AUTH_503 [doc-a:L1-L9].", "line_range_not_in_context"),
        ("auth-service returns ERR_AUTH_503 [doc-a:L16-L18].", "line_range_not_in_context"),
        ("gateway maps failures to HTTP 503 [manual:p9].", "page_not_in_context"),
        ("gateway maps failures to HTTP 503 [doc-a:p10].", "page_not_in_context"),
        ("gateway maps failures to HTTP 503 [manual:L5-L6].", "line_range_not_in_context"),
    ],
)
def test_invalid_citations_are_rejected_with_specific_reason(claim: str, reason: str) -> None:
    result = CiteEnforcer(CONTEXT).validate_claim(claim)
    assert result["supported"] is False
    assert result["reason"] == reason
    assert result["citations"] == []
    if reason == "no_citation":
        assert result["invalid_citations"] == []
    else:
        assert result["invalid_citations"] and result["invalid_citations"][0]["reason"] == reason
        assert result["invalid_citations"][0]["token"].startswith("[")


def test_page_citation_must_match_the_pdf_chunk_page_and_cannot_cite_missing_pages() -> None:
    enforcer = CiteEnforcer([CHUNK_P])
    ok = enforcer.validate_claim("gateway maps upstream failures to HTTP 503 [manual:p2].")
    assert ok["supported"] and ok["citations"] == ["[manual:p2]"]
    bad = enforcer.validate_claim("gateway maps upstream failures to HTTP 503 [manual:p3].")
    assert not bad["supported"] and bad["reason"] == "page_not_in_context"


def test_claim_with_one_bad_citation_is_rejected_even_if_another_is_valid() -> None:
    enforcer = CiteEnforcer(CONTEXT)
    claim = "auth-service returns ERR_AUTH_503 [doc-a:L10-L15] and the cache died [doc-unknown:L1-L2]."
    res = enforcer.validate_claim(claim)
    assert res["supported"] is False
    assert res["reason"] == "unknown_source"
    # the resolving citation is still reported as syntactically valid, the bad one as invalid
    assert res["citations"] == ["[doc-a:L10-L15]"]
    assert res["invalid_citations"] == [
        {"token": "[doc-unknown:L1-L2]", "source_id": "doc-unknown", "locator": "L1-L2", "reason": "unknown_source"}
    ]


def test_strict_mode_rebuilds_answer_and_reports_metrics_for_mixed_output() -> None:
    answer = (
        "Supported claim [doc-a:L10-L15]. "
        "Unsupported claim without any citation. "
        "Partially bad [doc-unknown:L1-L2]."
    )
    result = CiteEnforcer(CONTEXT, strict=True).enforce(answer)
    assert result["answer"] == "Supported claim [doc-a:L10-L15]."
    assert [u["reason"] for u in result["unsupported_claims"]] == ["no_citation", "unknown_source"]
    assert all(u["detail"] for u in result["unsupported_claims"])
    assert len(result["claims"]) == 3
    stats = result["stats"]
    assert stats["total_claims"] == 3 and stats["supported_claims"] == 1 and stats["unsupported_claims"] == 2
    assert stats["citation_accuracy"] == pytest.approx(1 / 3, abs=1e-4)
    # 1 valid citation + 1 invalid citation across the rejected/kept claims; no-citation claim adds none
    assert stats["total_citations"] == 2 and stats["valid_citations"] == 1 and stats["invalid_citations"] == 1
    assert stats["citation_validity"] == 0.5

    # non-strict keeps the original answer while still reporting unsupported claims
    lenient = CiteEnforcer(CONTEXT, strict=False).enforce(answer)
    assert lenient["answer"] == answer
    assert lenient["stats"] == stats

    # nothing grounded -> strict answer is empty
    empty = CiteEnforcer(CONTEXT, strict=True).enforce("Totally unsupported claim.")
    assert empty["answer"] == ""
    assert empty["stats"]["citation_accuracy"] == 0.0 and empty["stats"]["citation_validity"] == 1.0
    # no claims at all -> vacuously valid metrics
    none = CiteEnforcer(CONTEXT).enforce("")
    assert none["answer"] == "" and none["stats"]["total_claims"] == 0
    assert none["stats"]["citation_accuracy"] == 1.0 and none["stats"]["citation_validity"] == 1.0


def test_min_grounding_rejects_citations_without_lexical_support() -> None:
    strict = CiteEnforcer(CONTEXT, min_grounding=0.5)
    grounded = strict.validate_claim("auth-service returns ERR_AUTH_503 when token-service times out [doc-a:L10-L15].")
    assert grounded["supported"] and grounded["grounding_score"] == 1.0
    assert grounded["reason"] is None

    unrelated = strict.validate_claim("bananas orbit jupiter quietly [doc-a:L10-L15].")
    assert unrelated["supported"] is False and unrelated["reason"] == "low_grounding"
    assert unrelated["grounding_score"] == 0.0
    assert unrelated["invalid_citations"] == []  # the citation resolves; the claim text is ungrounded

    partial = strict.validate_claim("auth-service bananas [doc-a:L10-L15].")
    assert partial["grounding_score"] == pytest.approx(0.75)
    assert partial["supported"] is True  # 0.75 >= 0.5
    high = CiteEnforcer(CONTEXT, min_grounding=0.9).validate_claim("auth-service bananas [doc-a:L10-L15].")
    assert high["supported"] is False and high["reason"] == "low_grounding"
    low = CiteEnforcer(CONTEXT, min_grounding=0.1).enforce("bananas orbit jupiter [doc-a:L10-L15].")
    assert low["answer"] == ""
    assert low["unsupported_claims"][0]["reason"] == "low_grounding"
    assert "lexical overlap" in low["unsupported_claims"][0]["detail"]

    # default min_grounding=0 disables the check entirely
    assert CiteEnforcer(CONTEXT).validate_claim("bananas orbit jupiter [doc-a:L10-L15].")["supported"] is True
