"""End-to-end CLI test migrating a copy of examples/legacy_app using local subprocess sandbox."""

import shutil
import sys
from pathlib import Path

from src.cli import app
from typer.testing import CliRunner

runner = CliRunner()


def test_cli_migrates_legacy_app_end_to_end(tmp_path: Path) -> None:
    repo_copy = tmp_path / "legacy_repo"
    shutil.copytree("examples/legacy_app", repo_copy / "examples" / "legacy_app")
    (repo_copy / "pyproject.toml").write_text('[tool.pytest.ini_options]\npythonpath = ["."]\n', encoding="utf-8")

    diff_out = tmp_path / "migration.diff"
    report_out = tmp_path / "pr_summary.md"

    result = runner.invoke(
        app,
        [
            "run",
            "--repo",
            str(repo_copy),
            "--goal",
            "Migrate Pydantic v1 validators to v2",
            "--local-sandbox",
            "--test-command",
            f'"{sys.executable}" -m pytest -q',
            "--output-diff",
            str(diff_out),
            "--output-report",
            str(report_out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert diff_out.exists()
    assert report_out.exists()
    assert "@field_validator" in diff_out.read_text(encoding="utf-8")
    assert "model_config = ConfigDict(from_attributes=True)" in diff_out.read_text(encoding="utf-8")
    assert "PASSED" in report_out.read_text(encoding="utf-8")
