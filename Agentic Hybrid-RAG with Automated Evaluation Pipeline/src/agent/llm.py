"""LLM client abstraction with OpenAI/LangChain implementation and offline fallback."""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.models import RetrievedChunk, RouteType


class RouteDecision(BaseModel):
    """Structured output for query routing."""

    route: RouteType = Field(..., description="Classification of the user query.")
    reason: str = Field(..., description="Brief justification for the chosen route.")


class RewrittenQueries(BaseModel):
    """Structured output for query rewriting."""

    queries: list[str] = Field(
        ...,
        min_length=2,
        max_length=3,
        description="2 to 3 focused search sub-queries.",
    )


class LLMClient(Protocol):
    """Protocol for routing, rewriting, and cited answer generation."""

    def route_query(self, query: str) -> RouteType: ...

    def rewrite_query(self, query: str) -> list[str]: ...

    def generate_direct(self, query: str) -> str: ...

    def generate_cited(self, query: str, contexts: list[RetrievedChunk]) -> str: ...

    async def astream_cited(
        self, query: str, contexts: list[RetrievedChunk]
    ) -> AsyncIterator[str]: ...


_DIRECT_PATTERNS = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank you|who are you|what can you do)\b",
    re.IGNORECASE,
)
_OOS_PATTERNS = re.compile(
    r"\b(weather|stock\s+price|bitcoin|recipe|cook|horoscope|sports\s+score|lottery)\b",
    re.IGNORECASE,
)


def _format_context_block(contexts: list[RetrievedChunk]) -> str:
    blocks = []
    for rc in contexts:
        c = rc.chunk
        meta = f"source={c.source_file}"
        if c.page_number is not None:
            meta += f", page={c.page_number}"
        if c.section_header:
            meta += f", section={c.section_header}"
        blocks.append(f"[{c.chunk_id}] ({meta})\n{c.text}")
    return "\n\n---\n\n".join(blocks)


class RuleBasedFallbackLLM:
    """Deterministic offline LLM fallback for tests and environments without an API key."""

    def route_query(self, query: str) -> RouteType:
        if _DIRECT_PATTERNS.search(query):
            return "direct_answer"
        if _OOS_PATTERNS.search(query):
            return "out_of_scope"
        return "vector_search"

    def rewrite_query(self, query: str) -> list[str]:
        cleaned = re.sub(r"[?!.]+$", "", query.strip())
        tokens = [t for t in re.split(r"\s+", cleaned) if len(t) > 2]
        keywords = " ".join(tokens[:6]) if tokens else cleaned
        return [
            cleaned,
            f"{keywords} architecture details",
            f"{keywords} configuration and implementation",
        ]

    def generate_direct(self, query: str) -> str:
        return (
            "Hello! I am the Agentic Hybrid-RAG assistant. I can answer questions about "
            "the documents ingested into Qdrant and provide exact [chunk_id] citations."
        )

    def generate_cited(self, query: str, contexts: list[RetrievedChunk]) -> str:
        if not contexts:
            return "I cannot answer this because no relevant context was retrieved."
        # Extractive grounded response citing top chunks
        top = contexts[:2]
        sentences = []
        for rc in top:
            first_sentence = rc.chunk.text.split(".")[0].strip()
            if first_sentence:
                sentences.append(f"{first_sentence} [{rc.chunk.chunk_id}].")
        return " ".join(sentences) if sentences else f"{top[0].chunk.text[:160]} [{top[0].chunk.chunk_id}]."

    async def astream_cited(
        self, query: str, contexts: list[RetrievedChunk]
    ) -> AsyncIterator[str]:
        text = self.generate_cited(query, contexts)
        for token in text.split(" "):
            yield token + " "


class LangChainLLMClient:
    """OpenAI-compatible LangChain client with structured routing and citation prompts."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
    ) -> None:
        from langchain_openai import ChatOpenAI

        self._llm = ChatOpenAI(
            api_key=api_key,
            model=model,
            base_url=base_url,
            temperature=temperature,
        )
        self._fallback = RuleBasedFallbackLLM()

    def route_query(self, query: str) -> RouteType:
        router_llm = self._llm.with_structured_output(RouteDecision)
        prompt = (
            "Classify the user query into exactly one route:\n"
            "- 'vector_search': technical, factual, or document-related questions.\n"
            "- 'direct_answer': greetings, small talk, or meta questions about the assistant.\n"
            "- 'out_of_scope': unrelated real-world topics (weather, sports, cooking, stock prices, etc.)."
        )
        result: RouteDecision = router_llm.invoke(
            [SystemMessage(content=prompt), HumanMessage(content=query)]
        )
        return result.route

    def rewrite_query(self, query: str) -> list[str]:
        rewriter_llm = self._llm.with_structured_output(RewrittenQueries)
        prompt = (
            "Rewrite and expand the user query into 2 to 3 focused search sub-queries "
            "to maximize hybrid (semantic + BM25) document retrieval recall."
        )
        result: RewrittenQueries = rewriter_llm.invoke(
            [SystemMessage(content=prompt), HumanMessage(content=query)]
        )
        return result.queries[:3]

    def generate_direct(self, query: str) -> str:
        msg = self._llm.invoke(
            [
                SystemMessage(
                    content="You are a helpful Agentic Hybrid-RAG assistant. Respond concisely to greetings or meta questions."
                ),
                HumanMessage(content=query),
            ]
        )
        return str(msg.content)

    def _citation_messages(self, query: str, contexts: list[RetrievedChunk]):
        context_block = _format_context_block(contexts)
        system = (
            "You are a strict, citation-enforced RAG assistant.\n"
            "RULES:\n"
            "1. Answer ONLY using the provided context chunks.\n"
            "2. Every factual claim MUST include an inline citation using the exact [chunk_id] tag, e.g. [arch_p1_000_a1b2c3].\n"
            "3. Never invent or alter chunk IDs.\n"
            "4. If the provided context does not contain the answer, respond with: "
            "'I cannot answer this question because the retrieved documents do not contain sufficient verified information.'"
        )
        human = f"Question: {query}\n\nRetrieved Context:\n{context_block}"
        return [SystemMessage(content=system), HumanMessage(content=human)]

    def generate_cited(self, query: str, contexts: list[RetrievedChunk]) -> str:
        if not contexts:
            return "I cannot answer this because no relevant context was retrieved."
        msg = self._llm.invoke(self._citation_messages(query, contexts))
        return str(msg.content)

    async def astream_cited(
        self, query: str, contexts: list[RetrievedChunk]
    ) -> AsyncIterator[str]:
        if not contexts:
            yield "I cannot answer this because no relevant context was retrieved."
            return
        async for chunk in self._llm.astream(self._citation_messages(query, contexts)):
            if chunk.content:
                yield str(chunk.content)
