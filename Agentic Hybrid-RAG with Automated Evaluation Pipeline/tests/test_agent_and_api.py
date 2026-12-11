"""Integration tests for LangGraph routing and FastAPI /ingest + /query endpoints."""

from evals.run_eval import _OfflineDenseEmbedder, _OfflineReranker, _OfflineSparseEmbedder
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from src.agent.graph import AgenticRAGWorkflow
from src.agent.llm import RuleBasedFallbackLLM
from src.agent.retriever import HybridRetriever
from src.api.app import create_app
from src.ingestion.chunker import SemanticRecursiveChunker
from src.ingestion.indexer import QdrantHybridIndexer


def _build_test_client() -> TestClient:
    qdrant = QdrantClient(":memory:")
    dense = _OfflineDenseEmbedder()
    sparse = _OfflineSparseEmbedder()
    reranker = _OfflineReranker()
    chunker = SemanticRecursiveChunker(chunk_size=400, chunk_overlap=50)

    indexer = QdrantHybridIndexer(
        client=qdrant,
        collection_name="test_collection",
        dense_embedder=dense,
        sparse_embedder=sparse,
        chunker=chunker,
    )
    retriever = HybridRetriever(
        client=qdrant,
        collection_name="test_collection",
        dense_embedder=dense,
        sparse_embedder=sparse,
        reranker=reranker,
    )
    workflow = AgenticRAGWorkflow(
        llm=RuleBasedFallbackLLM(),
        retriever=retriever,
        retrieval_top_k=10,
        rerank_top_k=3,
        min_rerank_score=0.15,
    )
    app = create_app(indexer=indexer, workflow=workflow)
    return TestClient(app)


def test_health_ingest_and_query_routes() -> None:
    client = _build_test_client()

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # Ingest a markdown file via multipart upload
    md_bytes = (
        b"# Retrieval\n"
        b"Qdrant hybrid search combines BAAI/bge-base-en-v1.5 dense vectors with BM25 sparse vectors.\n"
    )
    ingest_res = client.post(
        "/ingest",
        files=[("files", ("guide.md", md_bytes, "text/markdown"))],
    )
    assert ingest_res.status_code == 200
    assert ingest_res.json()["chunks_indexed"] >= 1
    assert ingest_res.json()["files_processed"] == ["guide.md"]

    # 1. vector_search route with citations
    q_res = client.post(
        "/query",
        json={"query": "How does Qdrant hybrid search work?", "stream": False},
    )
    assert q_res.status_code == 200
    body = q_res.json()
    assert body["route"] == "vector_search"
    assert body["refused"] is False
    assert len(body["citations"]) >= 1
    assert len(body["rewritten_queries"]) >= 2
    assert body["latency_ms"]["total_ms"] >= 0

    # 2. direct_answer route
    d_res = client.post("/query", json={"query": "Hello! Who are you?", "stream": False})
    assert d_res.status_code == 200
    assert d_res.json()["route"] == "direct_answer"
    assert d_res.json()["refused"] is False

    # 3. out_of_scope route
    o_res = client.post("/query", json={"query": "What is the weather in Paris?", "stream": False})
    assert o_res.status_code == 200
    assert o_res.json()["route"] == "out_of_scope"
    assert o_res.json()["refused"] is True


def test_query_sse_streaming() -> None:
    client = _build_test_client()
    client.post(
        "/ingest",
        files=[
            (
                "files",
                (
                    "ops.md",
                    b"# Streaming\nFastAPI /query supports Server-Sent Events streaming.\n",
                    "text/markdown",
                ),
            )
        ],
    )

    with client.stream(
        "POST",
        "/query",
        json={"query": "Does FastAPI support streaming?", "stream": True},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        raw = "".join(resp.iter_text())

    assert "event: metadata" in raw
    assert "event: token" in raw
    assert "event: done" in raw
