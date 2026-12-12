"""Unit tests for LangGraph self-healing retry termination and Docker sandbox mocking."""

from pathlib import Path
from unittest.mock import MagicMock

from src.agent.graph import MigrationAgentGraph
from src.agent.llm import RuleBasedMigrationLLM
from src.agent.patcher import make_unified_diff
from src.analyzer.ast_analyzer import TreeSitterAnalyzer
from src.models import FilePatch, SandboxResult
from src.sandbox.runner import DockerSandboxRunner


def test_docker_sandbox_runner_executes_and_cleans_up_container(tmp_path: Path) -> None:
    mock_container = MagicMock()
    mock_container.wait.return_value = {"StatusCode": 0}
    mock_container.logs.side_effect = [b"2 passed\n", b""]

    mock_client = MagicMock()
    mock_client.containers.run.return_value = mock_container

    runner = DockerSandboxRunner(image="python:3.12-slim", client=mock_client)
    res = runner.run(tmp_path, command="pytest -q && ruff check .")

    assert res.passed is True
    assert res.exit_code == 0
    assert "2 passed" in res.stdout
    mock_client.containers.run.assert_called_once()
    mock_container.remove.assert_called_once_with(force=True)


def test_agent_self_heals_on_second_attempt(tmp_path: Path) -> None:
    target = tmp_path / "models.py"
    target.write_text(
        "from pydantic import BaseModel, validator\n"
        "class Item(BaseModel):\n"
        "    x: int\n",
        encoding="utf-8",
    )

    sandbox = MagicMock()
    sandbox.run.side_effect = [
        SandboxResult(exit_code=1, passed=False, stdout="", stderr="AssertionError on attempt 1"),
        SandboxResult(exit_code=0, passed=True, stdout="1 passed", stderr=""),
    ]

    llm = MagicMock()
    llm.plan_migration.return_value = ["Step 1: migrate Item"]
    llm.analyze_failure.return_value = "Fix missing ConfigDict"

    def _gen_patches(files, goal, failure_feedback=""):
        old = files["models.py"]
        new = old + "# attempt 1\n" if not failure_feedback else old + "# attempt 2 fixed\n"
        return [FilePatch(file_path="models.py", unified_diff=make_unified_diff("models.py", old, new))]

    llm.generate_patches.side_effect = _gen_patches

    graph = MigrationAgentGraph(analyzer=TreeSitterAnalyzer(), llm=llm, sandbox=sandbox)
    outcome = graph.run(tmp_path, goal="Migrate Pydantic v1 validators to v2", max_retries=4)

    assert outcome.succeeded is True
    assert outcome.attempts == 2
    assert "# attempt 2 fixed" in target.read_text(encoding="utf-8")
    assert "Status:** PASSED" in outcome.report_markdown


def test_agent_terminates_at_max_retries(tmp_path: Path) -> None:
    target = tmp_path / "app.py"
    target.write_text("from pydantic import BaseModel, validator\n", encoding="utf-8")

    sandbox = MagicMock()
    sandbox.run.return_value = SandboxResult(exit_code=1, passed=False, stderr="Persistent failure")

    graph = MigrationAgentGraph(
        analyzer=TreeSitterAnalyzer(),
        llm=RuleBasedMigrationLLM(),
        sandbox=sandbox,
    )
    outcome = graph.run(tmp_path, goal="Migrate Pydantic v1 validators to v2", max_retries=4)

    assert outcome.succeeded is False
    assert outcome.attempts == 4
    assert sandbox.run.call_count == 4
    assert "FAILED (max retries reached)" in outcome.report_markdown
