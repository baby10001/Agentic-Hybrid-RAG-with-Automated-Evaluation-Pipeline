"""LangGraph self-healing migration workflow: Plan -> ApplyPatch -> RunSandboxTests -> AnalyzeFailure -> GenerateReport."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.agent.llm import MigrationLLM
from src.agent.patcher import PatchError, apply_unified_diff, make_unified_diff
from src.analyzer.ast_analyzer import TreeSitterAnalyzer
from src.models import FilePatch, RepoAnalysis, SandboxResult
from src.sandbox.runner import SandboxRunner


class MigrationState(TypedDict, total=False):
    """State passed through the LangGraph self-healing loop."""

    repo_path: str
    goal: str
    test_command: str
    max_retries: int
    attempt: int
    analysis: RepoAnalysis
    plan: list[str]
    original_files: dict[str, str]
    patches: list[FilePatch]
    sandbox_result: SandboxResult
    failure_feedback: str
    history: list[str]
    git_diff: str
    report_markdown: str
    succeeded: bool


@dataclass
class MigrationOutcome:
    """Final output returned by MigrationAgentGraph.run()."""

    succeeded: bool
    attempts: int
    git_diff: str
    report_markdown: str
    sandbox_result: SandboxResult
    plan: list[str]


class MigrationAgentGraph:
    """Compiled LangGraph state machine for autonomous, self-healing code migration."""

    def __init__(
        self,
        analyzer: TreeSitterAnalyzer,
        llm: MigrationLLM,
        sandbox: SandboxRunner,
    ) -> None:
        self.analyzer = analyzer
        self.llm = llm
        self.sandbox = sandbox
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(MigrationState)

        builder.add_node("PlanMigration", self._plan_node)
        builder.add_node("ApplyPatch", self._apply_patch_node)
        builder.add_node("RunSandboxTests", self._sandbox_node)
        builder.add_node("AnalyzeFailure", self._analyze_failure_node)
        builder.add_node("GenerateReport", self._report_node)

        builder.set_entry_point("PlanMigration")
        builder.add_edge("PlanMigration", "ApplyPatch")
        builder.add_edge("ApplyPatch", "RunSandboxTests")
        builder.add_conditional_edges(
            "RunSandboxTests",
            self._route_after_sandbox,
            {
                "pass": "GenerateReport",
                "retry": "AnalyzeFailure",
                "exhausted": "GenerateReport",
            },
        )
        builder.add_edge("AnalyzeFailure", "ApplyPatch")
        builder.add_edge("GenerateReport", END)

        return builder.compile()

    def _plan_node(self, state: MigrationState) -> MigrationState:
        repo_root = Path(state["repo_path"]).resolve()
        analysis = self.analyzer.analyze_repo(repo_root, goal=state["goal"])
        plan = self.llm.plan_migration(analysis, state["goal"])

        target_list = analysis.target_files or [f.file_path for f in analysis.files]
        original_files: dict[str, str] = {}
        for rel in target_list:
            full_path = repo_root / rel
            if full_path.exists():
                original_files[rel] = full_path.read_text(encoding="utf-8")

        return {
            "analysis": analysis,
            "plan": plan,
            "original_files": original_files,
            "attempt": 0,
            "failure_feedback": "",
            "history": [],
        }

    def _apply_patch_node(self, state: MigrationState) -> MigrationState:
        repo_root = Path(state["repo_path"]).resolve()
        attempt = state.get("attempt", 0) + 1
        history = list(state.get("history", []))

        current_files: dict[str, str] = {}
        for rel in state.get("original_files", {}):
            p = repo_root / rel
            if p.exists():
                current_files[rel] = p.read_text(encoding="utf-8")

        patches = self.llm.generate_patches(
            current_files,
            state["goal"],
            failure_feedback=state.get("failure_feedback", ""),
        )

        patch_errors: list[str] = []
        for patch in patches:
            target = repo_root / patch.file_path
            if not target.exists():
                patch_errors.append(f"Target file not found: {patch.file_path}")
                continue
            try:
                old_text = target.read_text(encoding="utf-8")
                new_text = apply_unified_diff(old_text, patch.unified_diff)
                target.write_text(new_text, encoding="utf-8")
            except PatchError as exc:
                patch_errors.append(f"{patch.file_path}: {exc}")

        history.append(f"Attempt {attempt}: generated {len(patches)} patch(es).")
        if patch_errors:
            history.append(f"Attempt {attempt} patch errors: {'; '.join(patch_errors)}")

        return {
            "attempt": attempt,
            "patches": patches,
            "failure_feedback": "\n".join(patch_errors),
            "history": history,
        }

    def _sandbox_node(self, state: MigrationState) -> MigrationState:
        repo_root = Path(state["repo_path"]).resolve()
        res = self.sandbox.run(repo_root, command=state.get("test_command", "pytest -q"))
        history = list(state.get("history", []))
        status = "PASSED" if res.passed else f"FAILED (exit={res.exit_code})"
        history.append(f"Attempt {state.get('attempt', 1)} sandbox: {status}")
        return {"sandbox_result": res, "history": history}

    def _route_after_sandbox(self, state: MigrationState) -> str:
        res = state["sandbox_result"]
        if res.passed:
            return "pass"
        if state.get("attempt", 1) < state.get("max_retries", 4):
            return "retry"
        return "exhausted"

    def _analyze_failure_node(self, state: MigrationState) -> MigrationState:
        diagnosis = self.llm.analyze_failure(
            state["sandbox_result"],
            state.get("patches", []),
        )
        history = list(state.get("history", []))
        history.append(f"Attempt {state.get('attempt', 1)} diagnosis: {diagnosis[:200]}")
        return {"failure_feedback": diagnosis, "history": history}

    def _report_node(self, state: MigrationState) -> MigrationState:
        repo_root = Path(state["repo_path"]).resolve()
        original_files = state.get("original_files", {})

        diff_chunks: list[str] = []
        changed_files: list[str] = []
        for rel, old_text in original_files.items():
            p = repo_root / rel
            if p.exists():
                new_text = p.read_text(encoding="utf-8")
                if new_text != old_text:
                    changed_files.append(rel)
                    diff_chunks.append(make_unified_diff(rel, old_text, new_text))

        git_diff = "\n".join(diff_chunks)
        sandbox_res = state["sandbox_result"]
        succeeded = sandbox_res.passed

        plan_md = "\n".join(f"1. {step}" for step in state.get("plan", []))
        history_md = "\n".join(f"- {item}" for item in state.get("history", []))
        changed_md = "\n".join(f"- `{f}`" for f in changed_files) or "- None"

        report = (
            "# Self-Healing Migration PR Summary\n\n"
            f"- **Goal:** {state['goal']}\n"
            f"- **Status:** {'PASSED' if succeeded else 'FAILED (max retries reached)'}\n"
            f"- **Attempts:** {state.get('attempt', 1)} / {state.get('max_retries', 4)}\n\n"
            "## Migration Plan\n\n"
            f"{plan_md}\n\n"
            "## Modified Files\n\n"
            f"{changed_md}\n\n"
            "## Execution Log\n\n"
            f"{history_md}\n\n"
            "## Sandbox Verification\n\n"
            f"- **Command:** `{sandbox_res.command}`\n"
            f"- **Exit Code:** `{sandbox_res.exit_code}`\n"
        )
        return {
            "git_diff": git_diff,
            "report_markdown": report,
            "succeeded": succeeded,
        }

    def run(
        self,
        repo_path: Path | str,
        goal: str,
        max_retries: int = 4,
        test_command: str = "pytest -q",
    ) -> MigrationOutcome:
        """Execute the self-healing migration workflow."""
        final_state: MigrationState = self._graph.invoke(
            {
                "repo_path": str(Path(repo_path).resolve()),
                "goal": goal,
                "max_retries": max_retries,
                "test_command": test_command,
            }
        )
        return MigrationOutcome(
            succeeded=bool(final_state.get("succeeded", False)),
            attempts=int(final_state.get("attempt", 0)),
            git_diff=final_state.get("git_diff", ""),
            report_markdown=final_state.get("report_markdown", ""),
            sandbox_result=final_state["sandbox_result"],
            plan=final_state.get("plan", []),
        )
