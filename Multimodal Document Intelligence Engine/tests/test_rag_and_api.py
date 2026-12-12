"""Integration tests for multimodal RAG pipeline and FastAPI /ingest + /query."""

from pathlib import Path

from fastapi.testclient import TestClient
from scripts.generate_sample_pdf import build_sample_pdf
from src.api.app import create_app
from src.config import Settings
from src.indexing.chunker import ParentChildBuilder
from src.indexing.store import InMemoryParentChildStore
from src.parser.pdf_parser import LayoutAwarePDFParser
from src.rag.pipeline import MultimodalRAGPipeline
from src.rag.synthesizer import FallbackMultimodalSynthesizer
from tests.test_indexing import _DeterministicEmbedder


def test_api_ingest_and_query_returns_tables_and_figures(tmp_path: Path) -> None:
    pdf_path = build_sample_pdf(tmp_path / "financials.pdf")
    figures_dir = tmp_path / "figures"

    pipeline = MultimodalRAGPipeline(
        parser=LayoutAwarePDFParser(figures_dir=figures_dir),
        builder=ParentChildBuilder(),
        store=InMemoryParentChildStore(embedder=_DeterministicEmbedder()),
        synthesizer=FallbackMultimodalSynthesizer(),
        child_top_k=10,
        parent_top_k=4,
    )
    app = create_app(
        pipeline=pipeline,
        settings=Settings(figures_dir=str(figures_dir)),
    )
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}

    with pdf_path.open("rb") as f:
        ingest_resp = client.post(
            "/ingest",
            files={"file": ("financials.pdf", f, "application/pdf")},
        )
    assert ingest_resp.status_code == 200
    ingest_data = ingest_resp.json()
    assert ingest_data["tables_extracted"] >= 1
    assert ingest_data["figures_extracted"] >= 1
    assert ingest_data["children_indexed"] >= 3

    query_resp = client.post(
        "/query",
        json={"question": "What was Q3 2026 Cloud Revenue and Operating Margin in the chart and table?"},
    )
    assert query_resp.status_code == 200
    body = query_resp.json()
    assert "Based on the retrieved document elements" in body["answer"]
    assert len(body["sources"]) >= 1
    assert len(body["tables"]) + len(body["figures"]) >= 1
    if body["figures"]:
        img_url = body["figures"][0]["image_url"]
        assert img_url.startswith("/figures/")
        assert client.get(img_url).status_code == 200
