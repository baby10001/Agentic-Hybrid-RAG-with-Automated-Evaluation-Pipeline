"""FastAPI backend with /ingest and /query (JSON + SSE streaming) endpoints."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from qdrant_client import QdrantClient

from src.agent.graph import AgenticRAGWorkflow
from src.agent.llm import LangChainLLMClient, LLMClient, RuleBasedFallbackLLM
from src.agent.retriever import FastEmbedReranker, HybridRetriever
from src.api.schemas import HealthResponse, IngestResponse, QueryRequest, QueryResponse
from src.config import Settings, get_settings
from src.ingestion.chunker import SemanticRecursiveChunker
from src.ingestion.embedder import FastEmbedDenseEmbedder, FastEmbedSparseEmbedder
from src.ingestion.indexer import QdrantHybridIndexer


def _build_default_dependencies(
    settings: Settings,
) -> tuple[QdrantHybridIndexer, AgenticRAGWorkflow]:
    client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
    dense = FastEmbedDenseEmbedder(model_name=settings.dense_model)
    sparse = FastEmbedSparseEmbedder(model_name=settings.sparse_model)
    reranker = FastEmbedReranker(model_name=settings.reranker_model)
    chunker = SemanticRecursiveChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    indexer = QdrantHybridIndexer(
        client=client,
        collection_name=settings.qdrant_collection,
        dense_embedder=dense,
        sparse_embedder=sparse,
        chunker=chunker,
    )
    retriever = HybridRetriever(
        client=client,
        collection_name=settings.qdrant_collection,
        dense_embedder=dense,
        sparse_embedder=sparse,
        reranker=reranker,
    )
    llm: LLMClient
    if settings.openai_api_key:
        llm = LangChainLLMClient(
            api_key=settings.openai_api_key,
            model=settings.llm_model,
            base_url=settings.openai_base_url,
        )
    else:
        llm = RuleBasedFallbackLLM()

    workflow = AgenticRAGWorkflow(
        llm=llm,
        retriever=retriever,
        retrieval_top_k=settings.retrieval_top_k,
        rerank_top_k=settings.rerank_top_k,
        min_rerank_score=settings.min_rerank_score,
    )
    return indexer, workflow


def create_app(
    indexer: QdrantHybridIndexer | None = None,
    workflow: AgenticRAGWorkflow | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    if indexer is None or workflow is None:
        default_indexer, default_workflow = _build_default_dependencies(cfg)
        indexer = indexer or default_indexer
        workflow = workflow or default_workflow

    application = FastAPI(
        title="Agentic Hybrid-RAG API",
        version="0.1.0",
        description="Production-grade Agentic Hybrid-RAG with Qdrant, LangGraph, and strict citation guardrails.",
    )
    application.state.indexer = indexer
    application.state.workflow = workflow
    application.state.settings = cfg

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok", collection=cfg.qdrant_collection)

    @application.post("/ingest", response_model=IngestResponse)
    async def ingest(
        files: Annotated[list[UploadFile] | None, File()] = None,
        directory: Annotated[str | None, Form()] = None,
    ) -> IngestResponse:
        t0 = time.perf_counter()
        if not files and not directory:
            raise HTTPException(
                status_code=400,
                detail="Provide either uploaded files or a directory path.",
            )

        if files:
            with tempfile.TemporaryDirectory() as tmp_dir:
                saved_paths: list[Path] = []
                for upload in files:
                    filename = Path(upload.filename or "document.md").name
                    dest = Path(tmp_dir) / filename
                    dest.write_bytes(await upload.read())
                    saved_paths.append(dest)
                result = application.state.indexer.ingest_paths(saved_paths)
        else:
            target = Path(directory or "")
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"Directory not found: {target}")
            result = application.state.indexer.ingest_paths([target])

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return IngestResponse(
            files_processed=result.files_processed,
            chunks_indexed=result.chunks_indexed,
            collection_name=result.collection_name,
            latency_ms=latency_ms,
        )

    @application.post("/query", response_model=None)
    async def query(request: QueryRequest):
        wf: AgenticRAGWorkflow = application.state.workflow
        if request.stream:
            async def event_stream():
                async for event in wf.astream(request.query):
                    name = event["event"]
                    payload = json.dumps(event["data"])
                    yield f"event: {name}\ndata: {payload}\n\n"

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        result = wf.run(request.query)
        return QueryResponse(
            answer=result.answer,
            route=result.route,
            rewritten_queries=result.rewritten_queries,
            citations=result.citations,
            refused=result.refused,
            latency_ms=result.latency,
        )

    return application


app = create_app()
