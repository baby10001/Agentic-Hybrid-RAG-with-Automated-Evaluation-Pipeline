"""Strict citation parsing, validation, and refusal guardrails."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.models import Citation, RetrievedChunk

REFUSAL_MESSAGE = (
    "I cannot answer this question because the retrieved documents do not contain "
    "sufficient verified information to support a cited response."
)

_CITATION_PATTERN = re.compile(r"\[([a-zA-Z0-9][a-zA-Z0-9_\-]{1,63})\]")
_REFUSAL_PHRASES = (
    "i cannot answer",
    "cannot be answered from the provided",
    "do not contain sufficient",
    "not mentioned in the provided",
    "no information in the provided",
    "insufficient context",
)


@dataclass
class CitationValidationResult:
    """Outcome of strict citation enforcement on a generated answer."""

    answer: str
    citations: list[Citation] = field(default_factory=list)
    valid_citation_ids: list[str] = field(default_factory=list)
    invalid_citation_ids: list[str] = field(default_factory=list)
    refused: bool = False


def extract_citation_ids(text: str) -> list[str]:
    """Extract unique [chunk_id] references in order of first appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in _CITATION_PATTERN.finditer(text):
        cid = match.group(1)
        if cid not in seen:
            seen.add(cid)
            ordered.append(cid)
    return ordered


def _is_explicit_refusal(text: str) -> bool:
    lowered = text.lower().strip()
    return any(phrase in lowered for phrase in _REFUSAL_PHRASES)


def _strip_invalid_tags(text: str, invalid_ids: set[str]) -> str:
    if not invalid_ids:
        return text

    def _replace(match: re.Match[str]) -> str:
        return "" if match.group(1) in invalid_ids else match.group(0)

    cleaned = _CITATION_PATTERN.sub(_replace, text)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def enforce_citations(
    answer: str,
    context_chunks: list[RetrievedChunk],
    min_rerank_score: float = 0.15,
) -> CitationValidationResult:
    """Validate inline [chunk_id] citations and enforce refusal when ungrounded."""
    if not context_chunks:
        return CitationValidationResult(answer=REFUSAL_MESSAGE, refused=True)

    # Check rerank score threshold if cross-encoder scores are available
    scored = [c.rerank_score for c in context_chunks if c.rerank_score is not None]
    if scored and max(scored) < min_rerank_score:
        return CitationValidationResult(answer=REFUSAL_MESSAGE, refused=True)

    if _is_explicit_refusal(answer):
        return CitationValidationResult(answer=answer.strip(), refused=True)

    chunk_map = {c.chunk.chunk_id: c for c in context_chunks}
    found_ids = extract_citation_ids(answer)

    valid_ids = [cid for cid in found_ids if cid in chunk_map]
    invalid_ids = [cid for cid in found_ids if cid not in chunk_map]

    if not valid_ids:
        # Strict guardrail: refuse rather than emit uncited/unverified claims
        return CitationValidationResult(
            answer=REFUSAL_MESSAGE,
            invalid_citation_ids=invalid_ids,
            refused=True,
        )

    cleaned_answer = _strip_invalid_tags(answer, set(invalid_ids))
    citations: list[Citation] = []
    for cid in valid_ids:
        rc = chunk_map[cid]
        excerpt = rc.chunk.text[:220].strip()
        if len(rc.chunk.text) > 220:
            excerpt += "..."
        citations.append(
            Citation(
                chunk_id=cid,
                source_file=rc.chunk.source_file,
                page_number=rc.chunk.page_number,
                section_header=rc.chunk.section_header,
                excerpt=excerpt,
                rerank_score=rc.rerank_score,
            )
        )

    return CitationValidationResult(
        answer=cleaned_answer,
        citations=citations,
        valid_citation_ids=valid_ids,
        invalid_citation_ids=invalid_ids,
        refused=False,
    )
