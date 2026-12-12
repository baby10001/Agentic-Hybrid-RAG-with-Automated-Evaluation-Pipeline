"""Shared domain models for AST analysis, patching, sandboxing, and agent state."""

from pydantic import BaseModel, Field


class SymbolInfo(BaseModel):
    """Extracted AST symbol (function or class)."""

    name: str
    kind: str  # "function" | "class"
    start_line: int
    end_line: int
    decorators: list[str] = Field(default_factory=list)
    bases: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)


class FileAnalysis(BaseModel):
    """AST analysis and migration-rule matches for a single Python file."""

    file_path: str
    symbols: list[SymbolInfo] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    matched_rules: list[str] = Field(default_factory=list)


class RepoAnalysis(BaseModel):
    """Repository-wide AST analysis and import dependency graph."""

    repo_path: str
    files: list[FileAnalysis] = Field(default_factory=list)
    dependency_graph: dict[str, list[str]] = Field(default_factory=dict)
    target_files: list[str] = Field(default_factory=list)


class FilePatch(BaseModel):
    """Structured unified diff targeting a single file."""

    file_path: str
    unified_diff: str
    rationale: str = ""


class SandboxResult(BaseModel):
    """Execution result from running tests and linter inside the sandbox."""

    exit_code: int
    passed: bool
    stdout: str = ""
    stderr: str = ""
    command: str = ""
