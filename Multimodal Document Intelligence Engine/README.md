# Multimodal Document Intelligence Engine

A production-grade **Multimodal Document Intelligence Engine** that parses complex PDFs—containing multi-column layouts, financial tables, and charts—indexes them using **parent-child hybrid retrieval** in **PostgreSQL (`pgvector` + `tsvector`)**, and synthesizes grounded answers with a **multimodal LLM** alongside rendered Markdown tables and cropped source figures.

---

## Architecture

```mermaid
flowchart TD
    PDF[Complex PDF<br/>Multi-Column + Tables + Charts] --> PARSER[LayoutAwarePDFParser<br/>PyMuPDF]

    subgraph Layout-Aware Parsing
        PARSER -->|Multi-Column Reading Order| TXT[Narrative Text]
        PARSER -->|find_tables| TBL[Markdown Tables]
        PARSER -->|Images & Vector Charts| FIG[Cropped PNG Figures]
        FIG -->|LiteLLM Vision API| CAP[Dense Searchable Captions]
    end

    subgraph Parent-Child Indexing
        TXT --> PC[ParentChildBuilder]
        TBL --> PC
        CAP --> PC
        PC -->|Small Child Chunks| PGV[(PostgreSQL + pgvector<br/>vector + tsvector GIN)]
        PC -->|Unfragmented Parent Blocks| PGP[(parent_blocks Table<br/>Full Tables + Image Paths)]
    end

    subgraph Multimodal RAG & UI
        Q[User Question] --> API[FastAPI Backend /query]
        API -->|Hybrid RRF Search| PGV
        PGV -->|Resolve parent_id| PGP
        PGP -->|Text + Tables + Cropped PNGs| SYN[Multimodal LLM<br/>LiteLLM]
        SYN --> UI[Streamlit UI<br/>Answer + Tables + Figures]
    end
```

---

## Project Structure

```text
├── data/
│   └── samples/
│       └── quarterly_financial_report.pdf  # Complex multi-column + table + bar chart PDF
├── scripts/
│   └── generate_sample_pdf.py              # Reproducible sample PDF generator
├── src/
│   ├── api/
│   │   ├── app.py                          # FastAPI /health, /ingest, /query, /figures
│   │   └── schemas.py                      # Pydantic request/response models
│   ├── indexing/
│   │   ├── chunker.py                      # ParentChildBuilder (tables, figures, text)
│   │   ├── embedder.py                     # FastEmbed wrapper (BAAI/bge-base-en-v1.5)
│   │   └── store.py                        # PgVectorParentChildStore + InMemory store
│   ├── parser/
│   │   ├── pdf_parser.py                   # Multi-column, table, and chart/figure extractor
│   │   └── vision.py                       # LiteLLM Vision describer + offline fallback
│   ├── rag/
│   │   ├── pipeline.py                     # MultimodalRAGPipeline orchestration
│   │   └── synthesizer.py                  # Multimodal LLM synthesis with image_url payloads
│   ├── config.py
│   └── models.py
├── tests/
│   ├── test_parser.py                      # Table extraction & figure cropping tests
│   ├── test_indexing.py                    # Parent-child resolution & RRF tests
│   └── test_rag_and_api.py                 # End-to-end API & static figure serving tests
├── ui/
│   └── streamlit_app.py                    # Streamlit frontend (answers, tables, figures)
├── docker-compose.yml                      # pgvector/pgvector:pg16 + FastAPI + Streamlit
├── Dockerfile
└── pyproject.toml
```

---

## Quickstart

### 1. Run with Docker Compose (`pgvector` + FastAPI + Streamlit)

```powershell
copy .env.example .env
# Add your OPENAI_API_KEY in .env for Vision + Multimodal LLM synthesis
docker compose up --build -d
```

- **Streamlit UI:** `http://localhost:8501`
- **FastAPI Docs:** `http://localhost:8000/docs`
- **PostgreSQL (`pgvector`):** `localhost:5432`

### 2. Local Development (with `uv`)

```powershell
uv venv
uv pip install -e ".[dev]"
python scripts/generate_sample_pdf.py
```

Run tests and linter:

```powershell
pytest -v
ruff check src tests ui
```
