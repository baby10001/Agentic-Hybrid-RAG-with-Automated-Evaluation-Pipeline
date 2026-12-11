# Agentic Hybrid-RAG with Automated Evaluation Pipeline

A production-grade **Agentic Hybrid-RAG** system built in Python using **LangGraph**, **Qdrant** (dense + sparse BM25 hybrid search), **FastEmbed** (`BAAI/bge-base-en-v1.5` & `BAAI/bge-reranker-base`), **FastAPI** (JSON + SSE streaming), strict **`[chunk_id]` citation enforcement**, and an automated **RAGAS** evaluation pipeline.

---

## Architecture

```mermaid
flowchart TD
    U[User Query / Document] --> API[FastAPI Backend]

    subgraph Ingestion Pipeline
        API -->|/ingest| CHK[Semantic Recursive Chunker<br/>PDF & Markdown]
        CHK --> DEN[Dense Embedder<br/>BAAI/bge-base-en-v1.5]
        CHK --> SPR[Sparse Embedder<br/>Qdrant/bm25]
        DEN --> QD[(Qdrant Vector Store<br/>Hybrid Collection)]
        SPR --> QD
    end

    subgraph Agentic LangGraph Workflow
        API -->|/query| RTR{Query Router}
        RTR -->|direct_answer| DIR[Direct Response]
        RTR -->|out_of_scope| OOS[Scope Refusal]
        RTR -->|vector_search| REW[Query Rewriter<br/>2-3 Sub-Queries]
        REW --> RET[Hybrid Retriever<br/>Top-20 RRF Fusion]
        QD --> RET
        RET --> RNK[Cross-Encoder Reranker<br/>BAAI/bge-reranker-base -> Top-5]
        RNK --> GEN[Cited Generator<br/>Strict chunk_id Guardrails]
        GEN -->|Valid Citations| OUT[JSON / SSE Response]
        GEN -->|Low Score or Uncited| REF[Explicit Refusal]
    end

    subgraph Automated Evaluation
        GD[evals/golden_dataset.json<br/>15 Q&A Pairs] --> EV[evals/run_eval.py<br/>RAGAS + Guardrail Checks]
        EV --> REP[evals/report.md]
    end
```

---

## Project Structure

```text
├── data/
│   └── sample_docs/          # Sample Markdown knowledge base
├── evals/
│   ├── golden_dataset.json   # 15 curated Q&A pairs (factual, meta, out-of-scope)
│   ├── run_eval.py           # RAGAS & offline guardrail evaluation runner
│   └── report.md             # Generated benchmark report
├── src/
│   ├── agent/
│   │   ├── citations.py      # [chunk_id] parser, validator & refusal guardrails
│   │   ├── graph.py          # LangGraph StateGraph workflow + SSE streaming
│   │   ├── llm.py            # OpenAI/LangChain client + offline fallback
│   │   └── retriever.py      # Qdrant hybrid RRF retriever + cross-encoder reranker
│   ├── api/
│   │   ├── app.py            # FastAPI /health, /ingest, /query endpoints
│   │   └── schemas.py        # Pydantic request/response models
│   ├── ingestion/
│   │   ├── chunker.py        # PDF & Markdown semantic/recursive chunker
│   │   ├── embedder.py       # Dense (BGE) & sparse (BM25) FastEmbed wrappers
│   │   └── indexer.py        # Qdrant hybrid collection & batch upserter
│   ├── config.py             # Environment-driven Settings
│   └── models.py             # Shared domain models
├── tests/                    # Pytest unit & integration suite
├── docker-compose.yml        # Qdrant + FastAPI services
├── Dockerfile
└── pyproject.toml            # Dependencies, Ruff, and Pytest config
```

---

## Quickstart

### 1. Local Development Setup (with `uv`)

```powershell
uv venv
uv pip install -e ".[dev]"
copy .env.example .env
```

### 2. Run with Docker Compose (Qdrant + API)

```powershell
docker compose up --build -d
```

The API will be available at `http://localhost:8000` (Swagger UI at `http://localhost:8000/docs`) and Qdrant at `http://localhost:6333`.

### 3. Ingest Documents & Query

**Ingest sample documents:**

```powershell
curl -X POST http://localhost:8000/ingest -F "directory=data/sample_docs"
```

**Query (Structured JSON):**

```powershell
curl -X POST http://localhost:8000/query `
  -H "Content-Type: application/json" `
  -d '{"query": "Which dense embedding model is used in Qdrant?", "stream": false}'
```

**Query (Streaming SSE):**

```powershell
curl -N -X POST http://localhost:8000/query `
  -H "Content-Type: application/json" `
  -d '{"query": "How does reranking work?", "stream": true}'
```

---

## Automated Evaluation

Run the evaluation suite against `evals/golden_dataset.json`:

```powershell
# Full RAGAS evaluation (requires OPENAI_API_KEY and running Qdrant)
python -m evals.run_eval

# Offline CI mode (in-memory Qdrant + deterministic fallback)
python -m evals.run_eval --offline
```

Results are written to `evals/report.md`.

---

## Testing & Linting

```powershell
pytest -v
ruff check src tests evals
```
