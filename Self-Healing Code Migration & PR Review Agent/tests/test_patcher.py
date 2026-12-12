"""Unit tests for structured unified diff parsing and strict context verification."""

import pytest
from src.agent.patcher import PatchError, apply_unified_diff, make_unified_diff


def test_apply_unified_diff_updates_only_changed_hunk() -> None:
    old = "line 1\nline 2\nline 3\nline 4\n"
    new = "line 1\nline 2 updated\nline 3\nline 4\n"
    diff = make_unified_diff("sample.py", old, new)

    patched = apply_unified_diff(old, diff)
    assert patched == new


def test_apply_unified_diff_rejects_context_mismatch() -> None:
    old = "alpha\nbeta\ngamma\n"
    bad_diff = (
        "--- a/sample.py\n"
        "+++ b/sample.py\n"
        "@@ -1,3 +1,3 @@\n"
        " alpha\n"
        "-wrong_line\n"
        "+beta_new\n"
        " gamma\n"
    )
    with pytest.raises(PatchError, match="Deletion mismatch"):
        apply_unified_diff(old, bad_diff)
