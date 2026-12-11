"""LangGraph agentic workflow: Router -> Rewriter -> Hybrid Retriever -> Reranker -> Cited Generator."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.agent.citations import REFUSAL_MESSAGE, enforce_citations
from src.agent.llm import LLMClient
from src.agent.retriever import HybridRetriever
from src.models import Citation, LatencyBreakdown, RetrievedChunk, RouteType


class AgentState(TypedDict, total=False):
    """State passed through the LangGraph RAG workflow."""

    query: str
    route: RouteType
    rewritten_queries: list[str]
    retrieved_chunks: list[RetrievedChunk]
    reranked_chunks: list[RetrievedChunk]
    raw_answer: str
    answer: str
    citations: list[Citation]
    refused: bool
    latency: dict[str, float]


@dataclass
class AgentResult:
    """Structured output returned by AgenticRAGWorkflow.run()."""

    answer: str
    route: RouteType
    rewritten_queries: list[str]
    citations: list[Citation]
    contexts: list[RetrievedChunk]
    refused: bool
    latency: LatencyBreakdown


class AgenticRAGWorkflow:
    """Compiled LangGraph workflow for routing, rewriting, hybrid retrieval, reranking, and cited generation."""

    def __init__(
        self,
        llm: LLMClient,
        retriever: HybridRetriever,
        retrieval_top_k: int = 20,
        rerank_top_k: int = 5,
        min_rerank_score: float = 0.15,
    ) -> None:
        self.llm = llm
        self.retriever = retriever
        self.retrieval_top_k = retrieval_top_k
        self.rerank_top_k = rerank_top_k
        self.min_rerank_score = min_rerank_score
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)

        builder.add_node("route_query", self._route_node)
        builder.add_node("direct_answer", self._direct_answer_node)
        builder.add_node("out_of_scope", self._out_of_scope_node)
        builder.add_node("rewrite_query", self._rewrite_node)
        builder.add_node("retrieve_hybrid", self._retrieve_node)
        builder.add_node("rerank_results", self._rerank_node)
        builder.add_node("generate_cited", self._generate_cited_node)

        builder.set_entry_point("route_query")
        builder.add_conditional_edges(
            "route_query",
            lambda state: state["route"],
            {
                "vector_search": "rewrite_query",
                "direct_answer": "direct_answer",
                "out_of_scope": "out_of_scope",
            },
        )
        builder.add_edge("direct_answer", END)
        builder.add_edge("out_of_scope", END)
        builder.add_edge("rewrite_query", "retrieve_hybrid")
        builder.add_edge("retrieve_hybrid", "rerank_results")
        builder.add_edge("rerank_results", "generate_cited")
        builder.add_edge("generate_cited", END)

        return builder.compile()

    def _route_node(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        route = self.llm.route_query(state["query"])
        elapsed = (time.perf_counter() - t0) * 1000
        latency = dict(state.get("latency", {}))
        latency["routing_ms"] = round(elapsed, 2)
        return {"route": route, "latency": latency}

    def _direct_answer_node(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        answer = self.llm.generate_direct(state["query"])
        elapsed = (time.perf_counter() - t0) * 1000
        latency = dict(state.get("latency", {}))
        latency["generation_ms"] = round(elapsed, 2)
        return {
            "answer": answer,
            "rewritten_queries": [],
            "reranked_chunks": [],
            "citations": [],
            "refused": False,
            "latency": latency,
        }

    def _out_of_scope_node(self, state: AgentState) -> AgentState:
        latency = dict(state.get("latency", {}))
        return {
            "answer": (
                "This query is outside the scope of the indexed knowledge base. "
                "Please ask a question related to the ingested documents."
            ),
            "rewritten_queries": [],
            "reranked_chunks": [],
            "citations": [],
            "refused": True,
            "latency": latency,
        }

    def _rewrite_node(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        rewritten = self.llm.rewrite_query(state["query"])
        elapsed = (time.perf_counter() - t0) * 1000
        latency = dict(state.get("latency", {}))
        latency["rewriting_ms"] = round(elapsed, 2)
        return {"rewritten_queries": rewritten, "latency": latency}

    def _retrieve_node(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        queries = state.get("rewritten_queries") or [state["query"]]
        retrieved = self.retriever.retrieve_multi(queries, top_k=self.retrieval_top_k)
        elapsed = (time.perf_counter() - t0) * 1000
        latency = dict(state.get("latency", {}))
        latency["retrieval_ms"] = round(elapsed, 2)
        return {"retrieved_chunks": retrieved, "latency": latency}

    def _rerank_node(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        candidates = state.get("retrieved_chunks", [])
        reranked = self.retriever.rerank(
            state["query"],
            candidates,
            top_k=self.rerank_top_k,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        latency = dict(state.get("latency", {}))
        latency["reranking_ms"] = round(elapsed, 2)
        return {"reranked_chunks": reranked, "latency": latency}

    def _generate_cited_node(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        reranked = state.get("reranked_chunks", [])
        raw_answer = self.llm.generate_cited(state["query"], reranked)
        validation = enforce_citations(
            raw_answer,
            reranked,
            min_rerank_score=self.min_rerank_score,
        )
        elapsed = (time.perf_counter() - t0) * 1000
        latency = dict(state.get("latency", {}))
        latency["generation_ms"] = round(elapsed, 2)
        return {
            "raw_answer": raw_answer,
            "answer": validation.answer,
            "citations": validation.citations,
            "refused": validation.refused,
            "latency": latency,
        }

    def run(self, query: str) -> AgentResult:
        """Execute the full LangGraph workflow synchronously."""
        t_start = time.perf_counter()
        final_state: AgentState = self._graph.invoke({"query": query, "latency": {}})
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)

        lat_dict = dict(final_state.get("latency", {}))
        lat_dict["total_ms"] = total_ms
        return AgentResult(
            answer=final_state.get("answer", REFUSAL_MESSAGE),
            route=final_state.get("route", "vector_search"),
            rewritten_queries=final_state.get("rewritten_queries", []),
            citations=final_state.get("citations", []),
            contexts=final_state.get("reranked_chunks", []),
            refused=bool(final_state.get("refused", False)),
            latency=LatencyBreakdown(**lat_dict),
        )

    async def astream(self, query: str) -> AsyncIterator[dict]:
        """Run routing/retrieval/reranking and stream generation events for SSE."""
        t_start = time.perf_counter()
        state: AgentState = {"query": query, "latency": {}}
        state.update(self._route_node(state))

        route = state["route"]
        if route == "direct_answer":
            state.update(self._direct_answer_node(state))
            yield {"event": "metadata", "data": {"route": route, "rewritten_queries": []}}
            yield {"event": "token", "data": {"token": state["answer"]}}
            lat = LatencyBreakdown(**state["latency"], total_ms=round((time.perf_counter() - t_start) * 1000, 2))
            yield {
                "event": "done",
                "data": {"citations": [], "refused": False, "latency_ms": lat.model_dump()},
            }
            return

        if route == "out_of_scope":
            state.update(self._out_of_scope_node(state))
            yield {"event": "metadata", "data": {"route": route, "rewritten_queries": []}}
            yield {"event": "token", "data": {"token": state["answer"]}}
            lat = LatencyBreakdown(**state["latency"], total_ms=round((time.perf_counter() - t_start) * 1000, 2))
            yield {
                "event": "done",
                "data": {"citations": [], "refused": True, "latency_ms": lat.model_dump()},
            }
            return

        state.update(self._rewrite_node(state))
        state.update(self._retrieve_node(state))
        state.update(self._rerank_node(state))

        yield {
            "event": "metadata",
            "data": {
                "route": route,
                "rewritten_queries": state.get("rewritten_queries", []),
            },
        }

        reranked = state.get("reranked_chunks", [])
        t_gen = time.perf_counter()
        tokens: list[str] = []
        async for tok in self.llm.astream_cited(query, reranked):
            tokens.append(tok)
            yield {"event": "token", "data": {"token": tok}}

        raw_answer = "".join(tokens).strip()
        validation = enforce_citations(
            raw_answer,
            reranked,
            min_rerank_score=self.min_rerank_score,
        )
        gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)
        lat_dict = dict(state.get("latency", {}))
        lat_dict["generation_ms"] = gen_ms
        lat_dict["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)

        yield {
            "event": "done",
            "data": {
                "answer": validation.answer,
                "citations": [c.model_dump() for c in validation.citations],
                "refused": validation.refused,
                "latency_ms": LatencyBreakdown(**lat_dict).model_dump(),
            },
        }
