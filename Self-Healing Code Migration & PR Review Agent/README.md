# Self-Healing Code Migration & PR Review Agent

An autonomous CLI tool and GitHub Action that parses Python repositories with **tree-sitter**, plans and applies **structured unified diffs** via **LangGraph**, executes `pytest` and `ruff` inside an **isolated Docker sandbox**, and self-heals until all checks pass.

---

## State Machine Architecture

```mermaid
stateDiagram-v2
    [*] --> PlanMigration
    PlanMigration --> ApplyPatch: AST + Import Graph + Plan
    ApplyPatch --> RunSandboxTests: Unified Diff Applied
    RunSandboxTests --> GenerateReport: exit_code == 0 (Tests & Lint Pass)
    RunSandboxTests --> AnalyzeFailure: Failed & attempt < max_retries (4)
    RunSandboxTests --> GenerateReport: Failed & attempt >= max_retries
    AnalyzeFailure --> ApplyPatch: Failure Diagnosis & Fix Plan
    GenerateReport --> [*]: git diff + Markdown PR Summary
```

---

## Project Structure

```text
├── .github/
│   └── workflows/
│       └── migrate-and-review.yml  # GitHub Action workflow
├── examples/
│   └── legacy_app/                 # Broken Pydantic v1 sample app + failing tests
├── src/
│   ├── agent/
│   │   ├── graph.py                # LangGraph state machine (max_retries=4)
│   │   ├── llm.py                  # LangChain OpenAI client + deterministic fallback
│   │   └── patcher.py              # Strict unified diff parser & applier
│   ├── analyzer/
│   │   └── ast_analyzer.py         # tree-sitter symbol, import graph & rule analyzer
│   ├── sandbox/
│   │   └── runner.py               # Docker SDK ephemeral container + local fallback
│   ├── cli.py                      # Typer CLI (migrate-agent)
│   └── models.py
├── tests/                          # Unit & CLI end-to-end tests
└── pyproject.toml
```

---

## Quickstart

### 1. Install

```powershell
uv venv
uv pip install -e ".[dev]"
```

### 2. Run Migration CLI

```powershell
# Using Docker sandbox (default)
migrate-agent run --repo ./examples/legacy_app --goal "Migrate Pydantic v1 validators to v2"

# Or using local subprocess sandbox + saving diff & PR summary
migrate-agent run --repo ./examples/legacy_app --goal "Migrate Pydantic v1 validators to v2" --local-sandbox --output-diff migration.diff --output-report pr_summary.md
```

### 3. Run Tests & Linter

```powershell
pytest -v
ruff check src tests
```
