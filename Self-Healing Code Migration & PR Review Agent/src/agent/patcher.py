"""Structured unified diff parsing and strict context-verified patch application."""

from __future__ import annotations

import difflib
import re

_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


class PatchError(ValueError):
    """Raised when a unified diff cannot be cleanly applied to the target text."""


def make_unified_diff(file_path: str, old_text: str, new_text: str) -> str:
    """Create a standard unified diff between old_text and new_text."""
    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    diff = difflib.unified_diff(
        old_lines,
        new_lines,
        fromfile=f"a/{file_path}",
        tofile=f"b/{file_path}",
    )
    return "".join(diff)


def apply_unified_diff(original_text: str, unified_diff: str) -> str:
    """Apply a unified diff to original_text, verifying context lines strictly."""
    if not unified_diff.strip():
        return original_text

    orig_lines = original_text.splitlines(keepends=True)
    diff_lines = unified_diff.splitlines(keepends=True)

    # Locate hunk headers
    hunks: list[tuple[int, list[str]]] = []
    idx = 0
    while idx < len(diff_lines):
        line = diff_lines[idx]
        match = _HUNK_HEADER_RE.match(line)
        if match:
            old_start = int(match.group(1))
            idx += 1
            body: list[str] = []
            while idx < len(diff_lines) and not _HUNK_HEADER_RE.match(diff_lines[idx]):
                if diff_lines[idx].startswith(("--- ", "+++ ")):
                    break
                body.append(diff_lines[idx])
                idx += 1
            hunks.append((old_start, body))
        else:
            idx += 1

    if not hunks:
        raise PatchError("No valid unified diff hunks (@@ ... @@) found.")

    result: list[str] = []
    cursor = 0  # 0-based index into orig_lines

    for old_start, body in hunks:
        target_idx = max(0, old_start - 1)
        if target_idx < cursor:
            raise PatchError(f"Overlapping hunk at line {old_start}.")
        if target_idx > len(orig_lines):
            raise PatchError(f"Hunk start line {old_start} exceeds file length {len(orig_lines)}.")

        result.extend(orig_lines[cursor:target_idx])
        cursor = target_idx

        for raw in body:
            if raw.startswith("\\ No newline at end of file"):
                continue
            prefix = raw[:1]
            content = raw[1:]
            if prefix == " ":
                if cursor >= len(orig_lines) or orig_lines[cursor].rstrip("\r\n") != content.rstrip("\r\n"):
                    actual = orig_lines[cursor].rstrip("\r\n") if cursor < len(orig_lines) else "<EOF>"
                    raise PatchError(
                        f"Context mismatch at line {cursor + 1}: expected {content.rstrip()!r}, got {actual!r}"
                    )
                result.append(orig_lines[cursor])
                cursor += 1
            elif prefix == "-":
                if cursor >= len(orig_lines) or orig_lines[cursor].rstrip("\r\n") != content.rstrip("\r\n"):
                    actual = orig_lines[cursor].rstrip("\r\n") if cursor < len(orig_lines) else "<EOF>"
                    raise PatchError(
                        f"Deletion mismatch at line {cursor + 1}: expected {content.rstrip()!r}, got {actual!r}"
                    )
                cursor += 1
            elif prefix == "+":
                result.append(content)
            else:
                raise PatchError(f"Unexpected diff line prefix: {raw!r}")

    result.extend(orig_lines[cursor:])
    return "".join(result)
