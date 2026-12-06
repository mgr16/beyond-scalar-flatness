"""Outcome-blind boundary over every executable source (AMD-003 B7).

Only ``scripts/assemble_meta.py`` (DEV, after the FINAL T15 report is committed) and the future
``scripts/final_eval.py`` (LOCKBOX) may read ``outcomes_*`` artifacts. Every other module that
names an outcome artifact path must be listed with the reason it does so, and no executable
source may point at the immutable snapshot backups.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Iterator
from pathlib import Path

SOURCE_ROOTS = (Path("src"), Path("scripts"))
ALLOWED_READERS = frozenset({"scripts/assemble_meta.py", "scripts/final_eval.py"})
# Modules that name outcome artifact paths without opening them.
ALLOWED_PATH_MENTIONS: dict[str, str] = {
    "src/evaluation/lockbox.py": "writes outcomes_<run_id>.parquet (DEV or LOCKBOX)",
    "src/experiments/controls.py": "checks existence and size of random-label outcome artifacts",
}
READER_ATTRIBUTES = frozenset(
    {
        "read_parquet",
        "read_table",
        "ParquetFile",
        "ParquetDataset",
        "dataset",
        "read_csv",
        "read_json",
        "read_feather",
        "read_text",
        "read_bytes",
        "open",
    }
)
OUTCOME_PATH = re.compile(r"outcomes(?:_[^/'\"]*)?\.parquet|outcomes_\{")
_DOCUMENTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _sources() -> Iterator[tuple[str, ast.Module, str]]:
    for root in SOURCE_ROOTS:
        for path in sorted(root.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            yield path.as_posix(), ast.parse(text, filename=str(path)), text


def _docstrings(tree: ast.Module) -> set[int]:
    owners = [tree, *(node for node in ast.walk(tree) if isinstance(node, _DOCUMENTED))]
    return {
        id(owner.body[0].value)
        for owner in owners
        if owner.body
        and isinstance(owner.body[0], ast.Expr)
        and isinstance(owner.body[0].value, ast.Constant)
        and isinstance(owner.body[0].value.value, str)
    }


def _names_outcome_path(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return OUTCOME_PATH.search(node.value) is not None
    if isinstance(node, ast.JoinedStr):
        return OUTCOME_PATH.search(ast.unparse(node)) is not None
    return False


def _mentions_outcomes(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if _names_outcome_path(child):
            return True
        if isinstance(child, ast.Name) and "outcome" in child.id.lower():
            return True
        if isinstance(child, ast.Attribute) and "outcome" in child.attr.lower():
            return True
    return False


def _reader_inputs(call: ast.Call) -> list[ast.AST] | None:
    function = call.func
    if isinstance(function, ast.Name) and function.id == "open":
        return [*call.args, *(keyword.value for keyword in call.keywords)]
    if isinstance(function, ast.Attribute) and function.attr in READER_ATTRIBUTES:
        return [function.value, *call.args, *(keyword.value for keyword in call.keywords)]
    return None


def test_only_assemble_meta_and_final_eval_read_outcome_artifacts() -> None:
    violations: list[str] = []
    for path, tree, _ in _sources():
        if path in ALLOWED_READERS:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            inputs = _reader_inputs(node)
            if inputs and any(_mentions_outcomes(item) for item in inputs):
                violations.append(f"{path}:{node.lineno}: {ast.unparse(node)[:80]}")
    assert not violations, "outcome reads outside the allowed readers:\n" + "\n".join(violations)


def test_outcome_artifact_paths_are_named_only_by_reviewed_modules() -> None:
    unexpected: list[str] = []
    for path, tree, _ in _sources():
        if path in ALLOWED_READERS or path in ALLOWED_PATH_MENTIONS:
            continue
        docstrings = _docstrings(tree)
        lines = sorted(
            {
                node.lineno
                for node in ast.walk(tree)
                if id(node) not in docstrings and _names_outcome_path(node)
            }
        )
        unexpected.extend(f"{path}:{line}" for line in lines)
    assert not unexpected, "unreviewed outcome artifact paths: " + ", ".join(unexpected)
    present = {path for path, _, _ in _sources()}
    assert set(ALLOWED_PATH_MENTIONS) <= present


def test_no_executable_source_points_at_snapshot_backups() -> None:
    offenders = [path for path, _, text in _sources() if "artifacts/backups" in text]
    assert not offenders, "executable sources reference artifacts/backups: " + ", ".join(offenders)


def test_the_guard_detects_direct_and_indirect_outcome_reads() -> None:
    examples = {
        "pd.read_parquet('artifacts/metrics/outcomes.parquet')": True,
        "pd.read_parquet(Path('m') / f'outcomes_{run_id}.parquet')": True,
        "pd.read_parquet(args.outcomes)": True,
        "outcome_file.read_text()": True,
        "open(outcomes_path)": True,
        "pd.read_parquet(args.features)": False,
        "path.stat()": False,
    }
    for source, expected in examples.items():
        call = ast.parse(source, mode="eval").body
        assert isinstance(call, ast.Call)
        inputs = _reader_inputs(call)
        flagged = bool(inputs) and any(_mentions_outcomes(item) for item in inputs or [])
        assert flagged is expected, source
