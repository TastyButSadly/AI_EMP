from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2] / "src" / "ai_emp"

FORBIDDEN_PREFIXES = {
    "solver": ("ai_emp.agent", "ai_emp.app", "ai_emp.cli", "ai_emp.output", "ai_emp.infra.llm"),
    "knowledge": ("ai_emp.agent", "ai_emp.app", "ai_emp.cli", "ai_emp.output", "ai_emp.infra.llm"),
}


def test_solver_and_knowledge_do_not_import_upper_layers() -> None:
    violations: list[str] = []

    for package_name, forbidden in FORBIDDEN_PREFIXES.items():
        package_root = ROOT / package_name
        for file_path in package_root.rglob("*.py"):
            tree = ast.parse(file_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    target = node.module
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        target = alias.name
                        if target.startswith(forbidden):
                            violations.append(f"{file_path}: imports {target}")
                    continue
                else:
                    continue

                if target.startswith(forbidden):
                    violations.append(f"{file_path}: imports {target}")

    assert not violations, "\n".join(violations)
