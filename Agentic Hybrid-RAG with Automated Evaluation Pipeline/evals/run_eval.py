"""Automated RAGAS & guardrail evaluation runner producing evals/report.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from qdrant_client import QdrantClient
from src.agent.citations import extract_citation_ids
from src.agent.graph import AgenticRAGWorkflow
from src.agent.llm import LangChainLLMClient, LLMClient, RuleBasedFallbackLLM
from src.agent.retriever import FastEmbedReranker, HybridRetriever
from src.config import get_settings
from src.ingestion.chunker import SemanticRecursiveChunker
from src.ingestion.embedder import (
    FastEmbedDenseEmbedder,
    FastEmbedSparseEmbedder,
    SparseVector,
)
from src.ingestion.indexer import QdrantHybridIndexer


class _OfflineDenseEmbedder:
    """Deterministic bag-of-trigrams dense embedder for offline CI evaluation."""

    dimension = 64

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dimension
        cleaned = re.sub(r"[^a-z0-9 ]", " ", text.lower())
        for token in cleaned.split():
            idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dimension
            vec[idx] += 1.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)


class _OfflineSparseEmbedder:
    """Deterministic term-hash sparse embedder for offline CI evaluation."""

    def _embed(self, text: str) -> SparseVector:
        counts: dict[int, float] = {}
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            idx = int(hashlib.md5(token.encode()).hexdigest()[:8], 16) % 10000
            counts[idx] = counts.get(idx, 0.0) + 1.0
        return SparseVector(indices=list(counts.keys()), values=list(counts.values()))

    def embed_documents(self, texts: list[str]) -> list[SparseVector]:
        return [self._embed(t) for t in texts]

    def embed_query(self, query: str) -> SparseVector:
        return self._embed(query)


class _OfflineReranker:
    """Deterministic lexical-overlap reranker for offline CI evaluation."""

    def score(self, query: str, documents: list[str]) -> list[float]:
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", query.lower()))
        scores: list[float] = []
        for doc in documents:
            d_tokens = set(re.findall(r"[a-z0-9]{3,}", doc.lower()))
            overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            scores.append(round(overlap, 4))
        return scores


@dataclass
class EvalRow:
    """Single evaluated question outcome."""

    qid: str
    question: str
    expected_route: str
    actual_route: str
    expected_refusal: bool
    actual_refusal: bool
    citation_valid: bool
    faithfulness: float
    context_precision: float
    answer_relevance: float
    latency_ms: float


def _token_overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]{3,}", a.lower()))
    tb = set(re.findall(r"[a-z0-9]{3,}", b.lower()))
    if not ta or not tb:
        return 0.0
    return round(len(ta & tb) / len(ta), 3)


def _run_ragas_metrics(
    records: list[dict],
    api_key: str,
    model_name: str,
    base_url: str,
) -> dict[str, tuple[float, float, float]]:
    """Compute Faithfulness, ContextPrecision, and AnswerRelevancy via RAGAS."""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import AnswerRelevancy, ContextPrecision, Faithfulness

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=r["contexts"],
            reference=r["ground_truth"],
        )
        for r in records
    ]
    dataset = EvaluationDataset(samples=samples)
    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(api_key=api_key, model=model_name, base_url=base_url, temperature=0.0)
    )
    evaluator_emb = OpenAIEmbeddings(api_key=api_key, base_url=base_url)

    result = evaluate(
        dataset=dataset,
        metrics=[Faithfulness(), ContextPrecision(), AnswerRelevancy()],
        llm=evaluator_llm,
        embeddings=evaluator_emb,
    )
    df = result.to_pandas()
    scores: dict[str, tuple[float, float, float]] = {}
    for idx, rec in enumerate(records):
        row = df.iloc[idx]
        scores[rec["id"]] = (
            float(row.get("faithfulness", 0.0) or 0.0),
            float(row.get("context_precision", 0.0) or 0.0),
            float(row.get("answer_relevancy", 0.0) or 0.0),
        )
    return scores


def run_evaluation(
    dataset_path: Path,
    docs_dir: Path,
    report_path: Path,
    offline: bool = False,
) -> list[EvalRow]:
    """Execute the evaluation suite and write a Markdown report."""
    settings = get_settings()
    use_offline = offline or not settings.openai_api_key

    if use_offline:
        client = QdrantClient(":memory:")
        dense = _OfflineDenseEmbedder()
        sparse = _OfflineSparseEmbedder()
        reranker = _OfflineReranker()
        llm: LLMClient = RuleBasedFallbackLLM()
    else:
        client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
        dense = FastEmbedDenseEmbedder(model_name=settings.dense_model)
        sparse = FastEmbedSparseEmbedder(model_name=settings.sparse_model)
        reranker = FastEmbedReranker(model_name=settings.reranker_model)
        llm = LangChainLLMClient(
            api_key=settings.openai_api_key,
            model=settings.llm_model,
            base_url=settings.openai_base_url,
        )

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
    indexer.ingest_paths([docs_dir])

    retriever = HybridRetriever(
        client=client,
        collection_name=settings.qdrant_collection,
        dense_embedder=dense,
        sparse_embedder=sparse,
        reranker=reranker,
    )
    workflow = AgenticRAGWorkflow(
        llm=llm,
        retriever=retriever,
        retrieval_top_k=settings.retrieval_top_k,
        rerank_top_k=settings.rerank_top_k,
        min_rerank_score=settings.min_rerank_score,
    )

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    raw_records: list[dict] = []
    rows: list[EvalRow] = []

    for item in dataset:
        res = workflow.run(item["question"])
        context_texts = [c.chunk.text for c in res.contexts]
        context_ids = {c.chunk.chunk_id for c in res.contexts}
        cited_ids = extract_citation_ids(res.answer)
        citation_valid = (
            all(cid in context_ids for cid in cited_ids)
            if res.route == "vector_search" and not res.refused
            else True
        )

        raw_records.append(
            {
                "id": item["id"],
                "question": item["question"],
                "answer": res.answer,
                "contexts": context_texts,
                "ground_truth": item["ground_truth"],
                "res": res,
                "item": item,
                "citation_valid": citation_valid,
            }
        )

    ragas_scores: dict[str, tuple[float, float, float]] = {}
    if not use_offline:
        ragas_records = [
            r for r in raw_records if r["res"].route == "vector_search" and r["contexts"]
        ]
        if ragas_records:
            ragas_scores = _run_ragas_metrics(
                ragas_records,
                api_key=settings.openai_api_key,
                model_name=settings.llm_model,
                base_url=settings.openai_base_url,
            )

    for rec in raw_records:
        item = rec["item"]
        res = rec["res"]
        if rec["id"] in ragas_scores:
            faith, ctx_prec, ans_rel = ragas_scores[rec["id"]]
        else:
            joined_ctx = " ".join(rec["contexts"])
            faith = (
                1.0
                if res.refused == item["expected_refusal"] and res.refused
                else _token_overlap(res.answer, joined_ctx or item["ground_truth"])
            )
            ctx_prec = (
                1.0
                if item["expected_refusal"] or res.route != "vector_search"
                else _token_overlap(item["ground_truth"], joined_ctx)
            )
            ans_rel = (
                1.0
                if res.refused == item["expected_refusal"] and res.refused
                else _token_overlap(item["ground_truth"], res.answer)
            )

        rows.append(
            EvalRow(
                qid=item["id"],
                question=item["question"],
                expected_route=item["expected_route"],
                actual_route=res.route,
                expected_refusal=item["expected_refusal"],
                actual_refusal=res.refused,
                citation_valid=rec["citation_valid"],
                faithfulness=round(faith, 3),
                context_precision=round(ctx_prec, 3),
                answer_relevance=round(ans_rel, 3),
                latency_ms=res.latency.total_ms,
            )
        )

    _write_markdown_report(rows, report_path, mode="offline" if use_offline else "ragas-online")
    return rows


def _write_markdown_report(rows: list[EvalRow], report_path: Path, mode: str) -> None:
    n = max(1, len(rows))
    avg_faith = sum(r.faithfulness for r in rows) / n
    avg_prec = sum(r.context_precision for r in rows) / n
    avg_rel = sum(r.answer_relevance for r in rows) / n
    route_acc = sum(1 for r in rows if r.expected_route == r.actual_route) / n
    refusal_acc = sum(1 for r in rows if r.expected_refusal == r.actual_refusal) / n
    cit_acc = sum(1 for r in rows if r.citation_valid) / n
    avg_lat = sum(r.latency_ms for r in rows) / n

    lines = [
        "# Automated Evaluation Benchmark Report",
        "",
        f"- **Generated:** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Mode:** `{mode}`",
        f"- **Dataset Size:** {len(rows)} Q&A pairs",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Score |",
        "| :--- | :--- |",
        f"| **Faithfulness** | {avg_faith:.3f} |",
        f"| **Context Precision** | {avg_prec:.3f} |",
        f"| **Answer Relevance** | {avg_rel:.3f} |",
        f"| **Route Accuracy** | {route_acc:.1%} |",
        f"| **Refusal Accuracy** | {refusal_acc:.1%} |",
        f"| **Citation Validity** | {cit_acc:.1%} |",
        f"| **Avg Latency** | {avg_lat:.2f} ms |",
        "",
        "## Per-Question Breakdown",
        "",
        "| ID | Route (Exp/Act) | Refusal (Exp/Act) | Citations | Faithfulness | Context Prec | Answer Rel | Latency (ms) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| `{r.qid}` | {r.expected_route} / {r.actual_route} | "
            f"{r.expected_refusal} / {r.actual_refusal} | {'PASS' if r.citation_valid else 'FAIL'} | "
            f"{r.faithfulness:.3f} | {r.context_precision:.3f} | {r.answer_relevance:.3f} | {r.latency_ms:.2f} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agentic Hybrid-RAG evaluation suite.")
    parser.add_argument("--dataset", type=Path, default=Path("evals/golden_dataset.json"))
    parser.add_argument("--docs", type=Path, default=Path("data/sample_docs"))
    parser.add_argument("--report", type=Path, default=Path("evals/report.md"))
    parser.add_argument("--offline", action="store_true", help="Run without external API/Qdrant.")
    args = parser.parse_args()

    rows = run_evaluation(
        dataset_path=args.dataset,
        docs_dir=args.docs,
        report_path=args.report,
        offline=args.offline,
    )
    print(f"Evaluated {len(rows)} questions. Report written to {args.report}")


if __name__ == "__main__":
    main()
