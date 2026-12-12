"""Docker SDK ephemeral container runner for isolated pytest and ruff execution."""

from __future__ import annotations

import contextlib
import subprocess
from pathlib import Path
from typing import Protocol

from src.models import SandboxResult


class SandboxRunner(Protocol):
    """Protocol for running tests and linters in an isolated environment."""

    def run(self, repo_path: Path, command: str = "pytest -q") -> SandboxResult: ...


class DockerSandboxRunner:
    """Executes tests and linters inside an ephemeral Docker container."""

    def __init__(
        self,
        image: str = "python:3.12-slim",
        timeout_seconds: int = 120,
        client=None,
    ) -> None:
        self.image = image
        self.timeout_seconds = timeout_seconds
        self._client = client

    def _get_client(self):
        if self._client is None:
            import docker

            self._client = docker.from_env()
        return self._client

    def run(self, repo_path: Path, command: str = "pytest -q && ruff check .") -> SandboxResult:
        client = self._get_client()
        abs_repo = str(Path(repo_path).resolve())
        container = None
        try:
            container = client.containers.run(
                image=self.image,
                command=["sh", "-c", command],
                working_dir="/workspace",
                volumes={abs_repo: {"bind": "/workspace", "mode": "rw"}},
                network_disabled=True,
                detach=True,
            )
            result = container.wait(timeout=self.timeout_seconds)
            exit_code = int(result.get("StatusCode", 1))
            stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
            stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
            return SandboxResult(
                exit_code=exit_code,
                passed=(exit_code == 0),
                stdout=stdout,
                stderr=stderr,
                command=command,
            )
        finally:
            if container is not None:
                with contextlib.suppress(Exception):
                    container.remove(force=True)


class LocalSubprocessSandbox:
    """Subprocess fallback runner when Docker daemon is unavailable."""

    def __init__(self, python_executable: str = "python", timeout_seconds: int = 120) -> None:
        self.python_executable = python_executable
        self.timeout_seconds = timeout_seconds

    def run(self, repo_path: Path, command: str = "pytest -q") -> SandboxResult:
        proc = subprocess.run(
            command,
            cwd=str(Path(repo_path).resolve()),
            shell=True,
            capture_output=True,
            text=True,
            timeout=self.timeout_seconds,
        )
        return SandboxResult(
            exit_code=proc.returncode,
            passed=(proc.returncode == 0),
            stdout=proc.stdout,
            stderr=proc.stderr,
            command=command,
        )
