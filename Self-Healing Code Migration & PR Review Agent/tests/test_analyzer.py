"""Unit tests for tree-sitter AST symbol extraction, import graphs, and rule matching."""

from pathlib import Path

from src.analyzer.ast_analyzer import TreeSitterAnalyzer


def test_tree_sitter_extracts_symbols_and_dependencies(tmp_path: Path) -> None:
    app_file = tmp_path / "models.py"
    app_file.write_text(
        "from pydantic import BaseModel, validator\n"
        "import json\n\n"
        "class User(BaseModel):\n"
        "    name: str\n"
        "    class Config:\n"
        "        orm_mode = True\n"
        "    @validator('name')\n"
        "    def check_name(cls, v):\n"
        "        return v.strip()\n\n"
        "def dump_user(u: User) -> dict:\n"
        "    return u.dict()\n",
        encoding="utf-8",
    )

    analyzer = TreeSitterAnalyzer()
    analysis = analyzer.analyze_repo(tmp_path, goal="Migrate Pydantic v1 validators to v2")

    assert "models.py" in analysis.target_files
    assert analysis.dependency_graph["models.py"] == ["json", "pydantic"]

    fa = analysis.files[0]
    class_syms = [s for s in fa.symbols if s.kind == "class"]
    func_syms = [s for s in fa.symbols if s.kind == "function"]

    assert len(class_syms) == 1
    assert class_syms[0].name == "User"
    assert class_syms[0].bases == ["BaseModel"]
    assert "check_name" in class_syms[0].methods
    assert "class:Config" in class_syms[0].methods

    assert len(func_syms) == 1
    assert func_syms[0].name == "dump_user"
    assert "pydantic_v1_validator" in fa.matched_rules
    assert "pydantic_v1_config" in fa.matched_rules
    assert "pydantic_v1_methods" in fa.matched_rules
