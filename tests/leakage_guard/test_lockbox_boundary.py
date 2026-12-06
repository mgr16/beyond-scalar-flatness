from __future__ import annotations

import ast
from pathlib import Path


def test_statistics_cannot_import_lockbox_or_reference_its_path() -> None:
    violations: list[str] = []
    statistics_root = Path("src/statistics")
    if not statistics_root.exists():
        return
    for path in statistics_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        if "artifacts/lockbox" in source or "evaluation.lockbox" in source:
            violations.append(str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "lockbox" in node.module:
                violations.append(f"{path}:{node.lineno}")
    assert not violations, "statistics crossed LOCKBOX boundary: " + ", ".join(violations)


# Only the future LOCKBOX evaluator may import the LOCKBOX module or name its directory.
SCRIPTS_ALLOWED_LOCKBOX = frozenset({"scripts/final_eval.py"})


def test_scripts_cannot_import_lockbox_or_reference_its_path() -> None:
    violations: list[str] = []
    for path in sorted(Path("scripts").rglob("*.py")):
        if path.as_posix() in SCRIPTS_ALLOWED_LOCKBOX:
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        if "artifacts/lockbox" in source or "evaluation.lockbox" in source:
            violations.append(str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "lockbox" in node.module:
                violations.append(f"{path}:{node.lineno}")
            if isinstance(node, ast.Import) and any(
                "lockbox" in alias.name for alias in node.names
            ):
                violations.append(f"{path}:{node.lineno}")
    assert not violations, "scripts crossed LOCKBOX boundary: " + ", ".join(violations)
