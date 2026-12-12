"""Typer CLI for the Self-Healing Code Migration & PR Review Agent."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.panel import Panel

from src.agent.graph import MigrationAgentGraph
from src.agent.llm import LangChainMigrationLLM, MigrationLLM, RuleBasedMigrationLLM
from src.analyzer.ast_analyzer import TreeSitterAnalyzer
from src.sandbox.runner import DockerSandboxRunner, LocalSubprocessSandbox, SandboxRunner

app = typer.Typer(
    name="migrate-agent",
    help="Autonomous self-healing code migration & PR review agent.",
    no_args_is_help=True,
)
console = Console()


@app.callback()
def main() -> None:
    """Self-Healing Code Migration & PR Review Agent CLI."""


@app.command()
def run(
    repo: Annotated[Path, typer.Option("--repo", help="Path to target repository.")],
    goal: Annotated[str, typer.Option("--goal", help="Migration objective.")],
    max_retries: Annotated[int, typer.Option("--max-retries", min=1, max=10)] = 4,
    test_command: Annotated[str, typer.Option("--test-command")] = "pytest -q",
    local_sandbox: Annotated[
        bool,
        typer.Option("--local-sandbox", help="Use local subprocess instead of Docker."),
    ] = False,
    output_diff: Annotated[
        Path | None,
        typer.Option("--output-diff", help="Write unified git diff to file."),
    ] = None,
    output_report: Annotated[
        Path | None,
        typer.Option("--output-report", help="Write Markdown PR summary to file."),
    ] = None,
) -> None:
    """Analyze a repository, apply unified-diff migrations, and self-heal in a sandbox."""
    if not repo.exists():
        console.print(f"[red]Repository path not found:[/red] {repo}")
        raise typer.Exit(code=2)

    api_key = os.getenv("OPENAI_API_KEY", "")
    llm: MigrationLLM
    if api_key:
        llm = LangChainMigrationLLM(
            api_key=api_key,
            model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
    else:
        llm = RuleBasedMigrationLLM()

    sandbox: SandboxRunner = (
        LocalSubprocessSandbox()
        if local_sandbox
        else DockerSandboxRunner(image=os.getenv("SANDBOX_IMAGE", "python:3.12-slim"))
    )

    agent = MigrationAgentGraph(
        analyzer=TreeSitterAnalyzer(),
        llm=llm,
        sandbox=sandbox,
    )
    outcome = agent.run(
        repo_path=repo,
        goal=goal,
        max_retries=max_retries,
        test_command=test_command,
    )

    if output_diff is not None:
        output_diff.write_text(outcome.git_diff, encoding="utf-8")
    if output_report is not None:
        output_report.write_text(outcome.report_markdown, encoding="utf-8")

    console.print(Panel(outcome.report_markdown, title="PR Summary", expand=False))
    if outcome.git_diff:
        console.print(Panel(outcome.git_diff, title="Unified Diff", expand=False))

    if not outcome.succeeded:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
