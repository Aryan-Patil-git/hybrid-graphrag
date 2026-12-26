"""Shared pytest fixtures for the Hybrid GraphRAG test-suite."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for p in (ROOT / "src", ROOT / "eval"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from graphrag.engine import GraphRAGEngine  # noqa: E402

SAMPLE_DATA = ROOT / "sample_data"


@pytest.fixture(scope="session")
def sample_data_dir() -> Path:
    return SAMPLE_DATA


@pytest.fixture(scope="session")
def sample_engine(tmp_path_factory: pytest.TempPathFactory) -> GraphRAGEngine:
    """Engine with the full synthetic corpus ingested (read-only tests)."""
    data_dir = tmp_path_factory.mktemp("graphrag_corpus") / "index"
    eng = GraphRAGEngine(data_dir=data_dir)
    result = eng.ingest_paths([SAMPLE_DATA / "docs", SAMPLE_DATA / "logs"])
    assert result["skipped"] == [], result["skipped"]
    assert len(result["ingested"]) == 11
    return eng


@pytest.fixture()
def fresh_engine(tmp_path: Path) -> GraphRAGEngine:
    return GraphRAGEngine(data_dir=tmp_path / "index")
