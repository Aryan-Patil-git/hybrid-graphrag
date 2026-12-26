"""Ingestion pipeline: document/PDF parsing, log parsing, entity extraction."""

from .pdf_parser import (
    PdfDependencyMissing,
    chunk_lines,
    parse_file,
    parse_markdown_or_text,
    parse_pdf,
)
from .log_parser import parse_log_entries, parse_log_file, parse_log_text
from .entity_extract import (
    EdgeSpec,
    ExtractionResult,
    extract_apis,
    extract_chunk,
    extract_entities,
    extract_error_codes,
    extract_services,
    find_api_mentions,
    find_error_mentions,
    find_service_mentions,
)

__all__ = [
    "PdfDependencyMissing",
    "chunk_lines",
    "parse_file",
    "parse_markdown_or_text",
    "parse_pdf",
    "parse_log_entries",
    "parse_log_file",
    "parse_log_text",
    "EdgeSpec",
    "ExtractionResult",
    "extract_apis",
    "extract_chunk",
    "extract_entities",
    "extract_error_codes",
    "extract_services",
    "find_api_mentions",
    "find_error_mentions",
    "find_service_mentions",
]
