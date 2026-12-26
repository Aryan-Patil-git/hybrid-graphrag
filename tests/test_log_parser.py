"""Crash / stack-trace log parsing and metadata extraction."""
from __future__ import annotations

from pathlib import Path

from graphrag.ingestion.log_parser import (
    extract_error_codes_light,
    parse_log_entries,
    parse_log_file,
    parse_log_text,
)
from graphrag.text_utils import is_log_text

LOG_TEXT = (
    "2026-03-14T10:02:11.240Z ERROR [auth-service] request_id=req-8f21 ERR_AUTH_503 upstream timeout "
    "calling token-service: caused by token-service ERR_TOKEN_TIMEOUT\n"
    "    at AuthService.validate (auth_service/handlers.py:142)\n"
    "    at AuthController.handle (auth_service/api.py:57)\n"
    "Caused by: TIMEOUT waiting for token-service POST /v1/token/validate\n"
    "2026-03-15T14:20:06.220Z ERROR [payment-service] request_id=req-1c07 ERR_PAYMENT_TIMEOUT "
    "authorization failed: caused by bank-gateway ERR_BANK_TIMEOUT\n"
    "Traceback (most recent call last):\n"
    '  File "payment_service/charge.py", line 88, in authorize\n'
    "    return self.gateway.charge(card, amount)\n"
    '  File "payment_service/bank_client.py", line 41, in charge\n'
    "    raise PaymentTimeout(\"bank-gateway did not respond\")\n"
    "payment_service.errors.PaymentTimeout: ERR_PAYMENT_TIMEOUT\n"
    "ERROR [gateway] ERR_GATEWAY_502 upstream auth-service returned HTTP 503\n"
)


def test_log_entries_group_headers_with_continuations() -> None:
    entries = parse_log_entries(LOG_TEXT)
    assert len(entries) == 3
    first, second, third = entries
    assert (first["start_line"], first["end_line"]) == (1, 4)
    assert first["service"] == "auth-service" and first["level"] == "ERROR"
    assert first["timestamp"] == "2026-03-14T10:02:11.240Z"
    assert (second["start_line"], second["end_line"]) == (5, 11)
    assert second["service"] == "payment-service"
    assert third["start_line"] == 12 and third["service"] == "gateway"
    assert third["timestamp"] is None  # no-timestamp header is accepted


def test_parse_log_text_metadata_stack_frames_exception_and_caused_by() -> None:
    chunks = parse_log_text(LOG_TEXT, source_id="log-incident", title="Incident Log")
    assert len(chunks) == 3
    first, second, third = chunks
    assert first.chunk_id == "log-incident#e000"
    assert first.kind == "log" and first.source_id == "log-incident" and first.title == "Incident Log"
    assert first.metadata["service"] == "auth-service"
    assert first.metadata["level"] == "ERROR"
    assert first.metadata["request_id"] == "req-8f21"
    assert first.metadata["timestamp"] == "2026-03-14T10:02:11.240Z"
    assert set(first.metadata["error_codes"]) >= {"ERR_AUTH_503", "ERR_TOKEN_TIMEOUT", "TIMEOUT"}
    assert first.metadata["caused_by"] == ["TIMEOUT waiting for token-service POST /v1/token/validate"]
    frames = first.metadata["stack_frames"]
    assert len(frames) == 2
    assert frames[0] == {"function": "AuthService.validate", "file": "auth_service/handlers.py", "line": 142}
    assert frames[1]["function"] == "AuthController.handle" and frames[1]["line"] == 57
    assert first.metadata["exception"] is None
    assert first.section == "ERROR [auth-service]"
    assert first.text.splitlines()[0].startswith("2026-03-14T10:02:11.240Z")

    assert second.metadata["service"] == "payment-service"
    assert second.metadata["exception"] == "payment_service.errors.PaymentTimeout"
    tb_frames = second.metadata["stack_frames"]
    assert tb_frames[0] == {"function": "authorize", "file": "payment_service/charge.py", "line": 88}
    assert tb_frames[1] == {"function": "charge", "file": "payment_service/bank_client.py", "line": 41}
    assert second.line_start == 5 and second.line_end == 11
    assert "Traceback (most recent call last):" in second.text

    assert third.metadata["service"] == "gateway"
    assert "HTTP_503" in third.metadata["error_codes"]
    assert third.metadata["stack_frames"] == []


def test_orphan_lines_before_first_header_become_their_own_entry() -> None:
    text = "bare stack frame without header\n  File \"x.py\", line 3, in boom\n" + LOG_TEXT
    entries = parse_log_entries(text)
    assert len(entries) == 4
    assert entries[0]["orphan"] is True and entries[0]["service"] == "unknown"
    chunks = parse_log_text(text, "log-orphan")
    assert chunks[0].metadata["orphan"] is True
    assert chunks[1].metadata["orphan"] is False
    assert chunks[1].line_start == 3


def test_sample_log_files_parse_with_line_provenance(sample_data_dir: Path) -> None:
    march14 = parse_log_file(sample_data_dir / "logs" / "incident-2026-03-14.log")
    assert {c.metadata["service"] for c in march14} >= {"redis-cache", "token-service", "auth-service", "gateway", "checkout-service"}
    auth_chunk = next(c for c in march14 if c.metadata["service"] == "auth-service")
    assert "ERR_AUTH_503" in auth_chunk.metadata["error_codes"]
    assert "ERR_TOKEN_TIMEOUT" in auth_chunk.metadata["error_codes"]
    assert auth_chunk.metadata["stack_frames"][0]["function"] == "AuthService.validate"
    for chunk in march14:
        assert chunk.kind == "log"
        assert chunk.line_start <= chunk.line_end
        assert chunk.text.splitlines()[0] in (sample_data_dir / "logs" / "incident-2026-03-14.log").read_text(encoding="utf-8")

    payments = parse_log_file(sample_data_dir / "logs" / "incident-2026-03-15-payments.log")
    payment_chunk = next(c for c in payments if c.metadata["service"] == "payment-service")
    assert payment_chunk.metadata["exception"] == "payment_service.errors.PaymentTimeout"
    assert len(payment_chunk.metadata["stack_frames"]) == 2


def test_is_log_text_and_light_error_scanner() -> None:
    assert is_log_text(LOG_TEXT)
    assert not is_log_text("# Auth Service\n\nauth-service returns ERR_AUTH_503 when token-service times out.\n")
    assert "Traceback (most recent call last)" in LOG_TEXT and is_log_text("Traceback (most recent call last):\n  ...\n")
    codes = extract_error_codes_light("HTTP 503 from token-service ERR_TOKEN_TIMEOUT after a TIMEOUT with 429 requests")
    assert codes == ["ERR_TOKEN_TIMEOUT", "TIMEOUT", "HTTP_503"]
    # 429 followed by "requests" is plain prose, not an HTTP status anchor in logs
    assert "HTTP_429" not in codes
