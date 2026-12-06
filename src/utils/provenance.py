"""Git provenance guards for artifact-producing commands.

Code identity is checked by content, not by history: the Git object ids (tree hashes for
directories, blob hashes for files) of the executable paths at ``HEAD`` are compared with the
registered training code and with the outcome-blind amendments approved after it. The registry
lives outside the executable paths (``artifacts/registry/approved_code_trees.json``), so
registering a state never changes the state being registered, and the check works in any clone
that contains the code, with or without the development history.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

ESC003_FROZEN_TRAINING_SHA = "fa6231ff0ffe3b31b99ca872e1eb3343987ef82e"
ESC003_DECISION_PATH = Path("docs/escalations/ESC-003.md")
CODE_TREE_REGISTRY_PATH = Path("artifacts/registry/approved_code_trees.json")
CODE_TREE_REGISTRY_SCHEMA = "approved_code_trees/v1"
TRAINING_EXECUTABLE_PATHS: tuple[str, ...] = (
    "src",
    "scripts",
    "configs",
    "experiments",
    "pyproject.toml",
    "uv.lock",
    "Makefile",
)
_OBJECT_ID = re.compile(r"[0-9a-f]{40}")
_ENTRY_KINDS = frozenset({"training", "amendment"})

CodeTrees = dict[str, str | None]


class ProvenanceError(RuntimeError):
    """Raised when code state cannot be attributed to registered or approved code."""


@dataclass(frozen=True)
class CodeTreeEntry:
    """One registered code state: the training code or an approved amendment."""

    id: str
    kind: str
    commit: str | None
    record: str
    trees: Mapping[str, str | None]


def current_clean_code_sha(root: str | Path = ".") -> str:
    """Return HEAD only when tracked and untracked source state is clean."""

    cwd = Path(root)
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as error:
        raise ProvenanceError(
            "artifact production requires a Git worktree with a valid HEAD"
        ) from error
    if not head:
        raise ProvenanceError("artifact production requires a non-empty Git HEAD")
    if status:
        raise ProvenanceError("artifact production requires a clean Git worktree")
    return head


def code_trees(revision: str, root: str | Path = ".") -> CodeTrees | None:
    """Return the Git object id of every executable path at ``revision``.

    Absent paths map to ``None``. Returns ``None`` when the revision is not a commit available
    in this repository (for example, a development commit in a clone without that history).
    """

    cwd = Path(root)
    try:
        probe = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"],
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
        )
        if probe.returncode != 0:
            return None
        listing = subprocess.run(
            ["git", "ls-tree", "-z", probe.stdout.strip(), "--", *TRAINING_EXECUTABLE_PATHS],
            cwd=cwd,
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as error:
        raise ProvenanceError("could not execute Git provenance audit") from error
    if listing.returncode != 0:
        detail = listing.stderr.strip() or "unknown git error"
        raise ProvenanceError(f"could not list executable trees: {detail}")
    trees: CodeTrees = dict.fromkeys(TRAINING_EXECUTABLE_PATHS)
    for record in filter(None, listing.stdout.split("\0")):
        header, _, path = record.partition("\t")
        if path in trees:
            trees[path] = header.split()[2]
    return trees


def _parse_entry(raw: object, index: int) -> CodeTreeEntry:
    if not isinstance(raw, Mapping):
        raise ProvenanceError(f"code tree registry entry #{index} is not an object")
    identifier, kind, commit, record, trees = (
        raw.get("id"),
        raw.get("kind"),
        raw.get("commit"),
        raw.get("record"),
        raw.get("trees"),
    )
    if not isinstance(identifier, str) or not identifier:
        raise ProvenanceError(f"code tree registry entry #{index} lacks an id")
    if kind not in _ENTRY_KINDS:
        raise ProvenanceError(f"code tree registry entry {identifier} has invalid kind {kind!r}")
    if commit is not None and not (isinstance(commit, str) and _OBJECT_ID.fullmatch(commit)):
        raise ProvenanceError(f"code tree registry entry {identifier} has an invalid commit")
    if not isinstance(record, str) or not record:
        raise ProvenanceError(f"code tree registry entry {identifier} lacks a decision record")
    if not isinstance(trees, Mapping) or set(trees) != set(TRAINING_EXECUTABLE_PATHS):
        raise ProvenanceError(
            f"code tree registry entry {identifier} must list exactly {TRAINING_EXECUTABLE_PATHS}"
        )
    for path, value in trees.items():
        if value is not None and not (isinstance(value, str) and _OBJECT_ID.fullmatch(value)):
            raise ProvenanceError(f"code tree registry entry {identifier} has invalid {path}")
    return CodeTreeEntry(
        id=identifier,
        kind=str(kind),
        commit=commit,
        record=record,
        trees={path: trees[path] for path in TRAINING_EXECUTABLE_PATHS},
    )


def load_code_tree_registry(root: str | Path = ".") -> tuple[CodeTreeEntry, ...]:
    """Load the ordered chain: training code first, then approved amendments in order."""

    path = Path(root) / CODE_TREE_REGISTRY_PATH
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ProvenanceError(f"missing code tree registry: {CODE_TREE_REGISTRY_PATH}") from error
    except (OSError, ValueError) as error:
        raise ProvenanceError(f"unreadable code tree registry: {error}") from error
    if not isinstance(payload, Mapping) or payload.get("schema") != CODE_TREE_REGISTRY_SCHEMA:
        raise ProvenanceError(f"code tree registry must declare {CODE_TREE_REGISTRY_SCHEMA}")
    if tuple(payload.get("executable_paths", ())) != TRAINING_EXECUTABLE_PATHS:
        raise ProvenanceError("code tree registry covers different executable paths")
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ProvenanceError("code tree registry has no entries")
    entries = tuple(_parse_entry(raw, index) for index, raw in enumerate(raw_entries))
    identifiers = [entry.id for entry in entries]
    commits = [entry.commit for entry in entries if entry.commit is not None]
    if len(set(identifiers)) != len(identifiers) or len(set(commits)) != len(commits):
        raise ProvenanceError("code tree registry ids and commits must be unique")
    if entries[0].kind != "training" or any(entry.kind != "amendment" for entry in entries[1:]):
        raise ProvenanceError("code tree registry must start with training code then amendments")
    return entries


def _esc003_decision_is_resolved(*, cwd: Path) -> bool:
    try:
        text = (cwd / ESC003_DECISION_PATH).read_text(encoding="utf-8")
    except OSError:
        return False
    for line in text.splitlines():
        normalized = line.strip().removeprefix("-").strip().replace("**", "")
        label, separator, value = normalized.partition(":")
        if separator and label.strip() == "Estado" and value.strip().startswith("RESUELTA"):
            return True
    return False


def _chain_position(
    entries: tuple[CodeTreeEntry, ...], expected: str, expected_trees: CodeTrees | None
) -> int | None:
    for index, entry in enumerate(entries):
        if entry.commit == expected:
            return index
    if expected_trees is not None:
        for index, entry in enumerate(entries):
            if dict(entry.trees) == expected_trees:
                return index
    return None


def require_training_code_sha(expected: str, root: str | Path = ".") -> str:
    """Require code identical to ``expected`` or to an amendment approved after it.

    ``expected`` is the commit registered with the training artifacts. It is located in the
    registry by commit or, when available locally, by its executable trees. The clean ``HEAD``
    is accepted when its executable trees equal those of ``expected`` or of a registered entry
    at or after that position. Accepting changed code for the ESC-003 training commit also
    requires the ESC-003 decision to be resolved.
    """

    actual = current_clean_code_sha(root)
    if actual == expected:
        return actual
    cwd = Path(root)
    current = code_trees(actual, cwd)
    if current is None:
        raise ProvenanceError(f"could not read executable trees of HEAD {actual}")
    expected_trees = code_trees(expected, cwd)
    if expected_trees == current:
        return actual
    entries = load_code_tree_registry(cwd)
    start = _chain_position(entries, expected, expected_trees)
    if start is None:
        raise ProvenanceError(
            f"registered training SHA {expected} is neither available in this repository nor "
            f"listed in {CODE_TREE_REGISTRY_PATH}"
        )
    matches = [
        index for index in range(start, len(entries)) if dict(entries[index].trees) == current
    ]
    if not matches:
        raise ProvenanceError(
            f"artifact producer SHA {actual} is not source-identical to registered training SHA "
            f"{expected} nor to an approved amendment after it in {CODE_TREE_REGISTRY_PATH}"
        )
    if (
        expected == ESC003_FROZEN_TRAINING_SHA
        and matches[0] != start
        and not _esc003_decision_is_resolved(cwd=cwd)
    ):
        raise ProvenanceError(
            "changed code for the ESC-003 training SHA requires the ESC-003 decision to be resolved"
        )
    return actual


__all__ = [
    "CODE_TREE_REGISTRY_PATH",
    "CODE_TREE_REGISTRY_SCHEMA",
    "ESC003_DECISION_PATH",
    "ESC003_FROZEN_TRAINING_SHA",
    "TRAINING_EXECUTABLE_PATHS",
    "CodeTreeEntry",
    "ProvenanceError",
    "code_trees",
    "current_clean_code_sha",
    "load_code_tree_registry",
    "require_training_code_sha",
]
