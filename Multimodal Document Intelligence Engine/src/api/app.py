"""FastAPI application with /ingest, /query, and static figure serving."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from src.api.schemas import (
    FigureResult,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from src.config import Settings, get_settings
from src.indexing.chunker import ParentChildBuilder
from src.indexing.embedder import FastEmbedder
from src.indexing.store import PgVectorParentChildStore
from src.parser.pdf_parser import LayoutAwarePDFParser
from src.parser.vision import FallbackVisionDescriber, LiteLLMVisionDescriber, VisionDescriber
from src.rag.pipeline import MultimodalRAGPipeline
from src.rag.synthesizer import (
    FallbackMultimodalSynthesizer,
    LiteLLMMultimodalSynthesizer,
    MultimodalSynthesizer,
)


def _build_default_pipeline(settings: Settings) -> MultimodalRAGPipeline:
    embedder = FastEmbedder(model_name=settings.embedding_model, dimension=settings.embedding_dim)
    store = PgVectorParentChildStore(database_url=settings.database_url, embedder=embedder)

    vision: VisionDescriber
    synthesizer: MultimodalSynthesizer
    if settings.openai_api_key:
        vision = LiteLLMVisionDescriber(
            model=settings.vision_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        synthesizer = LiteLLMMultimodalSynthesizer(
            model=settings.synthesis_model,
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
    else:
        vision = FallbackVisionDescriber()
        synthesizer = FallbackMultimodalSynthesizer()

    parser = LayoutAwarePDFParser(figures_dir=settings.figures_dir, vision_describer=vision)
    builder = ParentChildBuilder()
    return MultimodalRAGPipeline(
        parser=parser,
        builder=builder,
        store=store,
        synthesizer=synthesizer,
        child_top_k=settings.child_top_k,
        parent_top_k=settings.parent_top_k,
    )


def create_app(
    pipeline: MultimodalRAGPipeline | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    active_pipeline = pipeline or _build_default_pipeline(cfg)

    figures_path = Path(cfg.figures_dir)
    figures_path.mkdir(parents=True, exist_ok=True)

    application = FastAPI(
        title="Multimodal Document Intelligence Engine",
        version="0.1.0",
        description="Layout-aware PDF parsing, pgvector parent-child indexing, and multimodal synthesis.",
    )
    application.state.pipeline = active_pipeline
    application.mount("/figures", StaticFiles(directory=str(figures_path)), name="figures")

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.post("/ingest", response_model=IngestResponse)
    async def ingest(
        file: Annotated[UploadFile | None, File()] = None,
        file_path: Annotated[str | None, Form()] = None,
    ) -> IngestResponse:
        if not file and not file_path:
            raise HTTPException(status_code=400, detail="Provide either a PDF upload or file_path.")

        if file:
            filename = Path(file.filename or "document.pdf").name
            if not filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail="Only PDF files are supported.")
            with tempfile.TemporaryDirectory() as tmp_dir:
                dest = Path(tmp_dir) / filename
                dest.write_bytes(await file.read())
                summary = application.state.pipeline.ingest_pdf(dest)
        else:
            target = Path(file_path or "")
            if not target.exists():
                raise HTTPException(status_code=404, detail=f"PDF not found: {target}")
            summary = application.state.pipeline.ingest_pdf(target)

        return IngestResponse(**summary)

    @application.post("/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        res = application.state.pipeline.query(request.question)
        figure_results: list[FigureResult] = []
        for fig in res.figures:
            img_url = f"/figures/{Path(fig.raw_image_path).name}" if fig.raw_image_path else None
            figure_results.append(
                FigureResult(
                    parent_id=fig.parent_id,
                    source_file=fig.source_file,
                    page_number=fig.page_number,
                    description=fig.content,
                    image_url=img_url,
                )
            )

        return QueryResponse(
            answer=res.answer,
            tables=res.tables,
            figures=figure_results,
            sources=res.sources,
            latency_ms=res.latency_ms,
        )

    return application


app = create_app()
