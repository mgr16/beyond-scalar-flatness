from __future__ import annotations

import ast
from pathlib import Path

ALLOWED = Path("src/evaluation/outcomes.py")


def test_only_outcomes_constructs_official_test_datasets() -> None:
    violations: list[str] = []
    for path in sorted([*Path("src").rglob("*.py"), *Path("scripts").rglob("*.py")]):
        if path == ALLOWED:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                is_test_flag = (
                    keyword.arg == "train"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is False
                )
                is_test_split = (
                    keyword.arg == "split"
                    and isinstance(keyword.value, ast.Constant)
                    and str(keyword.value.value).lower() == "test"
                )
                if is_test_flag or is_test_split:
                    violations.append(f"{path}:{node.lineno}")
    assert not violations, "official test construction outside outcomes.py: " + ", ".join(
        violations
    )
