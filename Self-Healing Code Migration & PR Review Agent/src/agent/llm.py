"""Migration LLM abstraction with OpenAI/LangChain client and deterministic fallback."""

from __future__ import annotations

import re
from typing import Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.agent.patcher import make_unified_diff
from src.models import FilePatch, RepoAnalysis, SandboxResult


class MigrationPlan(BaseModel):
    """Ordered list of migration steps."""

    steps: list[str] = Field(..., description="Concrete step-by-step migration plan.")


class PatchBatch(BaseModel):
    """Structured batch of unified diff patches."""

    patches: list[FilePatch] = Field(default_factory=list)


class MigrationLLM(Protocol):
    """Protocol for planning, diff generation, and failure diagnosis."""

    def plan_migration(self, analysis: RepoAnalysis, goal: str) -> list[str]: ...

    def generate_patches(
        self,
        files: dict[str, str],
        goal: str,
        failure_feedback: str = "",
    ) -> list[FilePatch]: ...

    def analyze_failure(
        self,
        sandbox_result: SandboxResult,
        patches: list[FilePatch],
    ) -> str: ...


def _migrate_pydantic_v1_to_v2(text: str) -> str:
    """Deterministically migrate common Pydantic v1 patterns to v2."""
    updated = text

    # Update imports
    if "from pydantic import" in updated:
        updated = re.sub(
            r"from pydantic import ([^\n]+)",
            lambda m: _rewrite_pydantic_imports(m.group(1)),
            updated,
        )

    # @validator("field") -> @field_validator("field") + @classmethod
    def _replace_validator(match: re.Match[str]) -> str:
        indent = match.group(1)
        args = match.group(2)
        def_line = match.group(3)
        return f"{indent}@field_validator({args})\n{indent}@classmethod\n{def_line}"

    updated = re.sub(
        r"^([ \t]*)@validator\(([^)]+)\)[ \t]*\r?\n([ \t]*def\s+\w+\([^)]*\)(?:\s*->\s*[^:\r\n]+)?:)",
        _replace_validator,
        updated,
        flags=re.MULTILINE,
    )

    # class Config: -> model_config = ConfigDict(...)
    updated = re.sub(
        r"^([ \t]*)class\s+Config\s*:\s*\n((?:\1[ \t]+[^\n]+\n?)+)",
        _replace_config_class,
        updated,
        flags=re.MULTILINE,
    )

    # .dict(...) -> .model_dump(...) and .parse_obj(...) -> .model_validate(...)
    updated = updated.replace(".dict(", ".model_dump(")
    updated = updated.replace(".parse_obj(", ".model_validate(")
    return updated


def _rewrite_pydantic_imports(import_list: str) -> str:
    items = [p.strip() for p in import_list.split(",") if p.strip()]
    new_items: list[str] = []
    added_fv = False
    added_cd = False
    for item in items:
        if item in {"validator", "root_validator"}:
            if not added_fv:
                new_items.append("field_validator")
                added_fv = True
        else:
            new_items.append(item)
    if not added_cd and "ConfigDict" not in new_items:
        new_items.append("ConfigDict")
    return "from pydantic import " + ", ".join(new_items)


def _replace_config_class(match: re.Match[str]) -> str:
    indent = match.group(1)
    body = match.group(2)
    kv_pairs: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if "=" in stripped and not stripped.startswith("#"):
            k, v = [part.strip() for part in stripped.split("=", 1)]
            if k == "orm_mode":
                k = "from_attributes"
            elif k == "allow_population_by_field_name":
                k = "populate_by_name"
            kv_pairs.append(f"{k}={v}")
    joined = ", ".join(kv_pairs)
    return f"{indent}model_config = ConfigDict({joined})\n"


def _migrate_typing_312(text: str) -> str:
    updated = text
    updated = re.sub(r"\bList\[", "list[", updated)
    updated = re.sub(r"\bDict\[", "dict[", updated)
    updated = re.sub(r"\bTuple\[", "tuple[", updated)
    updated = re.sub(r"\bSet\[", "set[", updated)
    updated = re.sub(r"\bOptional\[([^\[\]]+)\]", r"\1 | None", updated)
    return updated


class RuleBasedMigrationLLM:
    """Deterministic offline migration engine for tests and no-API-key environments."""

    def plan_migration(self, analysis: RepoAnalysis, goal: str) -> list[str]:
        targets = ", ".join(analysis.target_files) if analysis.target_files else "all Python files"
        return [
            f"Analyze AST symbols and import dependencies for goal: {goal}",
            f"Generate unified diffs for target files: {targets}",
            "Execute pytest and ruff in isolated sandbox and self-heal on failures",
        ]

    def generate_patches(
        self,
        files: dict[str, str],
        goal: str,
        failure_feedback: str = "",
    ) -> list[FilePatch]:
        patches: list[FilePatch] = []
        goal_lower = goal.lower()

        for path, old_text in files.items():
            new_text = old_text
            if "pydantic" in goal_lower or "validator" in goal_lower:
                new_text = _migrate_pydantic_v1_to_v2(new_text)
            if "3.12" in goal_lower or "typing" in goal_lower:
                new_text = _migrate_typing_312(new_text)

            if new_text != old_text:
                diff = make_unified_diff(path, old_text, new_text)
                patches.append(
                    FilePatch(
                        file_path=path,
                        unified_diff=diff,
                        rationale=f"Applied automated migration rules for: {goal}",
                    )
                )
        return patches

    def analyze_failure(
        self,
        sandbox_result: SandboxResult,
        patches: list[FilePatch],
    ) -> str:
        combined = (sandbox_result.stdout + "\n" + sandbox_result.stderr).strip()
        tail = "\n".join(combined.splitlines()[-15:])
        return f"Sandbox failed (exit_code={sandbox_result.exit_code}). Output:\n{tail}"


class LangChainMigrationLLM:
    """OpenAI-compatible LangChain client producing structured unified diffs."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
    ) -> None:
        from langchain_openai import ChatOpenAI

        self._llm = ChatOpenAI(
            api_key=api_key,
            model=model,
            base_url=base_url,
            temperature=0.0,
        )

    def plan_migration(self, analysis: RepoAnalysis, goal: str) -> list[str]:
        planner = self._llm.with_structured_output(MigrationPlan)
        summary = "\n".join(
            f"- {f.file_path}: rules={f.matched_rules}, imports={f.imports}"
            for f in analysis.files
            if f.file_path in analysis.target_files
        )
        res: MigrationPlan = planner.invoke(
            [
                SystemMessage(content="Create a concise, ordered code migration plan."),
                HumanMessage(content=f"Goal: {goal}\n\nTarget Files:\n{summary}"),
            ]
        )
        return res.steps

    def generate_patches(
        self,
        files: dict[str, str],
        goal: str,
        failure_feedback: str = "",
    ) -> list[FilePatch]:
        patcher = self._llm.with_structured_output(PatchBatch)
        files_block = "\n\n".join(
            f"=== {path} ===\n{content}" for path, content in files.items()
        )
        prompt = (
            "Generate valid standard unified diffs (--- a/..., +++ b/..., @@ ... @@) "
            "for the files that need changes to achieve the migration goal.\n"
            f"Goal: {goal}\n"
        )
        if failure_feedback:
            prompt += f"\nPrevious attempt failed with:\n{failure_feedback}\nFix the errors."
        res: PatchBatch = patcher.invoke(
            [SystemMessage(content=prompt), HumanMessage(content=files_block)]
        )
        return res.patches

    def analyze_failure(
        self,
        sandbox_result: SandboxResult,
        patches: list[FilePatch],
    ) -> str:
        msg = self._llm.invoke(
            [
                SystemMessage(
                    content="Diagnose the test/lint failure concisely and specify the exact code fix needed."
                ),
                HumanMessage(
                    content=f"Exit code: {sandbox_result.exit_code}\nSTDOUT:\n{sandbox_result.stdout}\nSTDERR:\n{sandbox_result.stderr}"
                ),
            ]
        )
        return str(msg.content)
