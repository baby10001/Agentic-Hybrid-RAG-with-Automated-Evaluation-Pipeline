"""Multimodal LLM synthesis combining parent text, Markdown tables, and cropped chart images."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Protocol

from src.models import RetrievedParent


class MultimodalSynthesizer(Protocol):
    """Protocol for generating answers from parent text, tables, and figure images."""

    def synthesize(self, query: str, parents: list[RetrievedParent]) -> str: ...


class FallbackMultimodalSynthesizer:
    """Deterministic offline synthesizer for unit tests and no-API-key environments."""

    def synthesize(self, query: str, parents: list[RetrievedParent]) -> str:
        if not parents:
            return "No relevant document sections were found to answer this question."

        snippets: list[str] = []
        for rp in parents[:3]:
            p = rp.parent
            label = f"[{p.source_file} p.{p.page_number} | {p.element_type}]"
            first_line = p.content.splitlines()[0].strip()[:220]
            snippets.append(f"{label}: {first_line}")
        return "Based on the retrieved document elements:\n" + "\n".join(snippets)


class LiteLLMMultimodalSynthesizer:
    """Calls a multimodal LLM via LiteLLM with parent text, tables, and cropped PNG figures."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url

    def synthesize(self, query: str, parents: list[RetrievedParent]) -> str:
        if not parents:
            return "No relevant document sections were found to answer this question."

        import litellm

        content_parts: list[dict] = []
        context_lines: list[str] = []
        for idx, rp in enumerate(parents, start=1):
            p = rp.parent
            context_lines.append(
                f"--- Source {idx} ({p.source_file}, page {p.page_number}, type={p.element_type}) ---\n{p.content}"
            )

        prompt_text = (
            "Answer the user's question using ONLY the provided document sections, Markdown tables, "
            "and attached figure images. Cite page numbers and source files accurately.\n\n"
            f"Question: {query}\n\n"
            + "\n\n".join(context_lines)
        )
        content_parts.append({"type": "text", "text": prompt_text})

        # Attach cropped chart/figure images for visual reasoning
        for rp in parents:
            img_path_str = rp.parent.raw_image_path
            if img_path_str:
                img_path = Path(img_path_str)
                if img_path.exists():
                    img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                    content_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        }
                    )

        kwargs: dict = {
            "model": self.model,
            "api_key": self.api_key,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": content_parts}],
        }
        if self.base_url:
            kwargs["base_url"] = self.base_url

        response = litellm.completion(**kwargs)
        return str(response.choices[0].message.content or "").strip()
