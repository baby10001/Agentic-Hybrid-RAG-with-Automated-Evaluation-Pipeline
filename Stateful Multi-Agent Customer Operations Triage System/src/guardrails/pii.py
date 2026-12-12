"""Input/output PII redaction middleware with Presidio support and regex/Luhn fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)")


def _luhn_valid(number_str: str) -> bool:
    digits = [int(ch) for ch in number_str if ch.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    reverse_digits = digits[::-1]
    for idx, d in enumerate(reverse_digits):
        if idx % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


@dataclass
class RedactionResult:
    """Result of masking PII in a text payload."""

    redacted_text: str
    vault: dict[str, str] = field(default_factory=dict)
    entity_counts: dict[str, int] = field(default_factory=dict)


class PIIGuardrail:
    """Masks emails, credit cards, SSNs, and phone numbers before LLM calls."""

    def __init__(self, use_presidio: bool = True) -> None:
        self._analyzer = None
        if use_presidio:
            try:
                from presidio_analyzer import AnalyzerEngine

                self._analyzer = AnalyzerEngine()
            except Exception:
                self._analyzer = None

    def redact(self, text: str) -> RedactionResult:
        """Replace detected PII with reversible placeholders."""
        vault: dict[str, str] = {}
        counts: dict[str, int] = {}
        redacted = text

        def _mask_match(entity_type: str, value: str) -> str:
            for token, existing_val in vault.items():
                if existing_val == value:
                    return token
            idx = counts.get(entity_type, 0) + 1
            counts[entity_type] = idx
            placeholder = f"<{entity_type}_{idx}>"
            vault[placeholder] = value
            return placeholder

        # Order matters: SSN -> Credit Card -> Email -> Phone
        redacted = _SSN_RE.sub(lambda m: _mask_match("SSN", m.group(0)), redacted)
        redacted = _CARD_RE.sub(
            lambda m: _mask_match("CREDIT_CARD", m.group(0))
            if _luhn_valid(m.group(0))
            else m.group(0),
            redacted,
        )
        redacted = _EMAIL_RE.sub(lambda m: _mask_match("EMAIL", m.group(0)), redacted)
        redacted = _PHONE_RE.sub(lambda m: _mask_match("PHONE", m.group(0)), redacted)

        # Optional Presidio pass for additional NER entities (e.g., PERSON) if available
        if self._analyzer is not None:
            try:
                results = self._analyzer.analyze(
                    text=redacted,
                    entities=["CREDIT_CARD", "EMAIL_ADDRESS", "US_SSN", "PHONE_NUMBER"],
                    language="en",
                )
                for res in sorted(results, key=lambda r: r.start, reverse=True):
                    snippet = redacted[res.start : res.end]
                    if snippet.startswith("<") and snippet.endswith(">"):
                        continue
                    token = _mask_match(res.entity_type, snippet)
                    redacted = redacted[: res.start] + token + redacted[res.end :]
            except Exception:
                pass

        return RedactionResult(
            redacted_text=redacted,
            vault=vault,
            entity_counts=counts,
        )

    def rehydrate(
        self,
        text: str,
        vault: dict[str, str],
        authorized: bool = False,
    ) -> str:
        """Restore masked PII placeholders only when authorized=True."""
        if not authorized or not vault:
            return text
        restored = text
        for placeholder, original in vault.items():
            restored = restored.replace(placeholder, original)
        return restored
