"""Tree-sitter Python AST analyzer for symbols, import dependency graphs, and migration rules."""

from __future__ import annotations

import re
from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Node, Parser

from src.models import FileAnalysis, RepoAnalysis, SymbolInfo

_PY_LANGUAGE = Language(tspython.language())

_SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules"}

_MIGRATION_RULES: dict[str, re.Pattern[str]] = {
    "pydantic_v1_validator": re.compile(r"@(?:root_)?validator\b|\bvalidator\b"),
    "pydantic_v1_config": re.compile(r"^\s*class\s+Config\s*:", re.MULTILINE),
    "pydantic_v1_methods": re.compile(r"\.(?:dict|parse_obj|schema|copy)\("),
    "typing_legacy_generics": re.compile(
        r"from\s+typing\s+import\s+[^\n]*\b(?:List|Dict|Tuple|Set|Optional|Union)\b"
    ),
}


def _node_text(node: Node, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


class TreeSitterAnalyzer:
    """Parses Python repositories with tree-sitter to extract AST symbols and import graphs."""

    def __init__(self) -> None:
        self._parser = Parser(_PY_LANGUAGE)

    def analyze_file(self, file_path: Path, repo_root: Path | None = None) -> FileAnalysis:
        """Parse a single Python file into symbols, imports, and matched migration rules."""
        source_bytes = file_path.read_bytes()
        source_text = source_bytes.decode("utf-8", errors="replace")
        tree = self._parser.parse(source_bytes)
        root = tree.root_node

        symbols: list[SymbolInfo] = []
        imports: list[str] = []

        self._walk_top_level(root, source_bytes, symbols, imports)

        matched_rules = [
            rule_name
            for rule_name, pattern in _MIGRATION_RULES.items()
            if pattern.search(source_text)
        ]

        rel_path = (
            file_path.relative_to(repo_root).as_posix()
            if repo_root is not None
            else file_path.as_posix()
        )
        return FileAnalysis(
            file_path=rel_path,
            symbols=symbols,
            imports=sorted(set(imports)),
            matched_rules=matched_rules,
        )

    def _walk_top_level(
        self,
        root: Node,
        source_bytes: bytes,
        symbols: list[SymbolInfo],
        imports: list[str],
    ) -> None:
        for child in root.children:
            if child.type == "import_statement":
                for sub in child.children:
                    if sub.type == "dotted_name":
                        imports.append(_node_text(sub, source_bytes))
                    elif sub.type == "aliased_import":
                        name_node = sub.child_by_field_name("name")
                        if name_node is not None:
                            imports.append(_node_text(name_node, source_bytes))
            elif child.type == "import_from_statement":
                mod_node = child.child_by_field_name("module_name")
                if mod_node is not None:
                    imports.append(_node_text(mod_node, source_bytes))
            elif child.type == "decorated_definition":
                decorators = [
                    _node_text(c, source_bytes).lstrip("@").strip()
                    for c in child.children
                    if c.type == "decorator"
                ]
                defn = child.child_by_field_name("definition")
                if defn is not None:
                    self._extract_definition(defn, source_bytes, symbols, decorators)
            elif child.type in {"function_definition", "class_definition"}:
                self._extract_definition(child, source_bytes, symbols, [])

    def _extract_definition(
        self,
        node: Node,
        source_bytes: bytes,
        symbols: list[SymbolInfo],
        decorators: list[str],
    ) -> None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return
        name = _node_text(name_node, source_bytes)
        start_line = node.start_point[0] + 1
        end_line = node.end_point[0] + 1

        if node.type == "function_definition":
            symbols.append(
                SymbolInfo(
                    name=name,
                    kind="function",
                    start_line=start_line,
                    end_line=end_line,
                    decorators=decorators,
                )
            )
            return

        if node.type == "class_definition":
            bases: list[str] = []
            methods: list[str] = []
            superclasses = node.child_by_field_name("superclasses")
            if superclasses is not None:
                for arg in superclasses.named_children:
                    bases.append(_node_text(arg, source_bytes))

            body = node.child_by_field_name("body")
            if body is not None:
                for stmt in body.children:
                    target = stmt.child_by_field_name("definition") if stmt.type == "decorated_definition" else stmt
                    if target is not None and target.type == "function_definition":
                        m_name = target.child_by_field_name("name")
                        if m_name is not None:
                            methods.append(_node_text(m_name, source_bytes))
                    elif target is not None and target.type == "class_definition":
                        nested_name = target.child_by_field_name("name")
                        if nested_name is not None:
                            methods.append(f"class:{_node_text(nested_name, source_bytes)}")

            symbols.append(
                SymbolInfo(
                    name=name,
                    kind="class",
                    start_line=start_line,
                    end_line=end_line,
                    decorators=decorators,
                    bases=bases,
                    methods=methods,
                )
            )

    def analyze_repo(self, repo_path: Path | str, goal: str = "") -> RepoAnalysis:
        """Analyze all Python files in a repository and build the import dependency graph."""
        root = Path(repo_path).resolve()
        py_files = [
            p
            for p in sorted(root.rglob("*.py"))
            if not any(part in _SKIP_DIRS for part in p.parts)
        ]

        analyses: list[FileAnalysis] = []
        dep_graph: dict[str, list[str]] = {}
        target_files: list[str] = []

        goal_lower = goal.lower()
        for py_file in py_files:
            fa = self.analyze_file(py_file, repo_root=root)
            analyses.append(fa)
            dep_graph[fa.file_path] = fa.imports

            if fa.matched_rules:
                if "pydantic" in goal_lower:
                    if any(r.startswith("pydantic") for r in fa.matched_rules):
                        target_files.append(fa.file_path)
                elif "typing" in goal_lower or "3.12" in goal_lower:
                    if any(r.startswith("typing") for r in fa.matched_rules):
                        target_files.append(fa.file_path)
                else:
                    target_files.append(fa.file_path)

        return RepoAnalysis(
            repo_path=str(root),
            files=analyses,
            dependency_graph=dep_graph,
            target_files=target_files,
        )
