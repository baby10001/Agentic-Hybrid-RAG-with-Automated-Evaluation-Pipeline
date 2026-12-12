"""Integration tests for PII redaction and authorized re-hydration."""

from src.guardrails.pii import PIIGuardrail


def test_pii_redaction_masks_email_card_and_ssn() -> None:
    guard = PIIGuardrail(use_presidio=False)
    raw = (
        "Contact alice@acme.io, card 4532-0151-1283-0366, "
        "and SSN 123-45-6789 regarding my invoice."
    )
    res = guard.redact(raw)

    assert "alice@acme.io" not in res.redacted_text
    assert "4532-0151-1283-0366" not in res.redacted_text
    assert "123-45-6789" not in res.redacted_text
    assert "<EMAIL_1>" in res.redacted_text
    assert "<CREDIT_CARD_1>" in res.redacted_text
    assert "<SSN_1>" in res.redacted_text
    assert res.entity_counts == {"SSN": 1, "CREDIT_CARD": 1, "EMAIL": 1}

    # Unauthorized re-hydration keeps PII masked
    unauth = guard.rehydrate("Sent to <EMAIL_1>.", res.vault, authorized=False)
    assert unauth == "Sent to <EMAIL_1>."

    # Authorized re-hydration restores original values
    auth = guard.rehydrate("Sent to <EMAIL_1>.", res.vault, authorized=True)
    assert auth == "Sent to alice@acme.io."
