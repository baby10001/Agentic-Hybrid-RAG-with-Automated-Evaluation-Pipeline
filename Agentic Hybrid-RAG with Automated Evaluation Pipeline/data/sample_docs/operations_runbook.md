# Operations and Deployment Runbook

## Docker Compose Topology
The production stack runs two containerized services defined in `docker-compose.yml`: `qdrant` (`qdrant/qdrant:v1.12.5`) exposing ports 6333 (HTTP) and 6334 (gRPC), and `api` running FastAPI via Uvicorn on port 8000. The `api` container waits on the `qdrant` healthcheck before accepting traffic.

## API Endpoints and Streaming
The FastAPI service exposes `GET /health`, `POST /ingest`, and `POST /query`. When `stream=true` is passed to `/query`, the endpoint returns Server-Sent Events (`text/event-stream`) emitting `metadata`, `token`, and `done` events. Non-streaming requests return structured JSON containing `answer`, `route`, `rewritten_queries`, `citations`, `refused`, and a `latency_ms` breakdown (`routing_ms`, `rewriting_ms`, `retrieval_ms`, `reranking_ms`, `generation_ms`, `total_ms`).

## Evaluation and Quality Gates
Every release is benchmarked against `evals/golden_dataset.json` containing 15 curated Q&A pairs. The evaluation runner measures Faithfulness, Context Precision, and Answer Relevance using RAGAS, alongside Citation Validity and Refusal Accuracy, and writes the benchmark summary to `evals/report.md`.
