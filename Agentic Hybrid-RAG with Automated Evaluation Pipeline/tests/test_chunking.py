"""Unit tests for semantic/recursive chunking and metadata preservation."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from src.ingestion.chunker import SemanticRecursiveChunker


def test_markdown_chunking_preserves_headers_and_metadata() -> None:
    md = (
        "# System Overview\n"
        "Hybrid search combines dense and sparse retrieval.\n\n"
        "## Reranking\n"
        + ("Cross-encoder reranking scores top candidates. " * 20)
    )
    chunker = SemanticRecursiveChunker(chunk_size=220, chunk_overlap=40)
    chunks = chunker.chunk_markdown(md, source_file="architecture.md")

    assert len(chunks) >= 3
    assert chunks[0].source_file == "architecture.md"
    assert chunks[0].page_number is None
    assert chunks[0].section_header == "System Overview"
    assert chunks[1].section_header == "Reranking"
    assert all(len(c.chunk_id) > 8 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_chunk_id_is_deterministic() -> None:
    md = "# Title\nDeterministic content for testing."
    chunker = SemanticRecursiveChunker(chunk_size=500, chunk_overlap=50)
    first = chunker.chunk_markdown(md, source_file="doc.md")
    second = chunker.chunk_markdown(md, source_file="doc.md")
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_pdf_chunking_preserves_page_numbers_and_headers(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake")

    page1 = MagicMock()
    page1.extract_text.return_value = "1.1 Architecture\nDense vectors use BGE-base."
    page2 = MagicMock()
    page2.extract_text.return_value = "2.1 Deployment\nServices run via Docker Compose."

    mock_reader = MagicMock()
    mock_reader.pages = [page1, page2]

    with patch("src.ingestion.chunker.PdfReader", return_value=mock_reader):
        chunker = SemanticRecursiveChunker(chunk_size=400, chunk_overlap=50)
        chunks = chunker.chunk_file(pdf_path)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[0].section_header == "1.1 Architecture"
    assert chunks[0].source_file == "sample.pdf"
    assert chunks[1].page_number == 2
    assert chunks[1].section_header == "2.1 Deployment"


def test_invalid_chunker_config_raises() -> None:
    with pytest.raises(ValueError):
        SemanticRecursiveChunker(chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        SemanticRecursiveChunker(chunk_size=100, chunk_overlap=100)
