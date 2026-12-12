"""Vision LLM integration via LiteLLM for describing cropped charts and figures."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Protocol


class VisionDescriber(Protocol):
    """Protocol for generating searchable text descriptions from cropped chart/figure images."""

    def describe_figure(self, image_path: Path, surrounding_context: str = "") -> str: ...


class FallbackVisionDescriber:
    """Offline/deterministic describer used when no Vision LLM API key is configured."""

    def describe_figure(self, image_path: Path, surrounding_context: str = "") -> str:
        ctx = surrounding_context.strip()[:240]
        if ctx:
            return f"Figure ({image_path.name}). Context: {ctx}"
        return f"Extracted visual figure or chart saved at {image_path.name}."


class LiteLLMVisionDescriber:
    """Calls an OpenAI-compatible Vision LLM via LiteLLM to describe charts and diagrams."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str = "",
        base_url: str | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url

    def describe_figure(self, image_path: Path, surrounding_context: str = "") -> str:
        import litellm

        img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        prompt = (
            "Analyze this chart, diagram, or figure extracted from a PDF. "
            "Provide a dense, factual, searchable description including title, axis labels, "
            "legend categories, key numerical values, and trends."
        )
        if surrounding_context.strip():
            prompt += f"\n\nSurrounding page context:\n{surrounding_context.strip()[:600]}"

        kwargs: dict = {
            "model": self.model,
            "api_key": self.api_key,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                    ],
                }
            ],
        }
        if self.base_url:
            kwargs["base_url"] = self.base_url

        response = litellm.completion(**kwargs)
        return str(response.choices[0].message.content or "").strip()
