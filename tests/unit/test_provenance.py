from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.utils import provenance

REPOSITORY = Path(__file__).resolve().parents[2]
FAKE_TREE = "0" * 39 + "1"


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *arguments,
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _object_id(kind: str, payload: bytes) -> str:
    return hashlib.sha1(f"{kind} {len(payload)}\0".encode() + payload).hexdigest()


def _tree_id(directory: Path, files: set[Path]) -> str | None:
    """Git tree id of ``directory`` restricted to ``files`` (no index, no object writes)."""

    entries: list[tuple[bytes, bytes, str]] = []
    children = {path.relative_to(directory).parts[0] for path in files}
    for name in children:
        child = directory / name
        nested = {path for path in files if path.is_relative_to(child) and path != child}
        if nested:
            child_id = _tree_id(child, nested)
            assert child_id is not None
            entries.append((name.encode() + b"/", b"40000", child_id))
        elif child.is_symlink():
            target = os.readlink(child).encode()
            entries.append((name.encode(), b"120000", _object_id("blob", target)))
        else:
            mode = b"100755" if os.access(child, os.X_OK) else b"100644"
            entries.append((name.encode(), mode, _object_id("blob", child.read_bytes())))
    if not entries:
        return None
    body = b"".join(
        mode + b" " + name.rstrip(b"/") + b"\0" + bytes.fromhex(object_id)
        for name, mode, object_id in sorted(entries)
    )
    return _object_id("tree", body)


def worktree_code_trees(root: Path) -> dict[str, str | None]:
    """Object ids the executable paths would have if the worktree were committed as is."""

    listed = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            "--cached",
            "--others",
            "--exclude-standard",
            "--",
            *provenance.TRAINING_EXECUTABLE_PATHS,
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    present = {root / name for name in filter(None, listed.split("\0"))}
    present = {path for path in present if path.is_symlink() or path.exists()}
    trees: dict[str, str | None] = {}
    for name in provenance.TRAINING_EXECUTABLE_PATHS:
        target = root / name
        if target in present:
            data = os.readlink(target).encode() if target.is_symlink() else target.read_bytes()
            trees[name] = _object_id("blob", data)
        else:
            inside = {path for path in present if path.is_relative_to(target)}
            trees[name] = _tree_id(target, inside) if inside else None
    return trees


def _registry(entries: list[dict[str, object]]) -> dict[str, object]:
    return {
        "schema": provenance.CODE_TREE_REGISTRY_SCHEMA,
        "executable_paths": list(provenance.TRAINING_EXECUTABLE_PATHS),
        "entries": entries,
    }


def _entry(
    identifier: str,
    trees: dict[str, str | None],
    *,
    kind: str = "amendment",
    commit: str | None = None,
    record: str = "docs/decision_log.md",
) -> dict[str, object]:
    return {"id": identifier, "kind": kind, "commit": commit, "record": record, "trees": trees}


def _code_repo(tmp_path: Path, *, resolved: bool = True) -> Path:
    root = tmp_path / "repo"
    files = {
        "src/experiments/exclusions.py": "EXCLUDED = ()\n",
        "src/training/train.py": "EPOCHS = 3\n",
        "scripts/build_profiles.py": "print('profiles')\n",
        "configs/pilot.yaml": "seed: 1\n",
        "experiments/pilot.yaml": "name: pilot\n",
        "pyproject.toml": "[project]\nname = 'demo'\n",
        "uv.lock": "version = 1\n",
        "Makefile": "test:\n\ttrue\n",
        "docs/escalations/ESC-003.md": (
            f"# ESC-003\n\n- **Estado:** **{'RESUELTA' if resolved else 'ESPERAR'}**\n"
        ),
    }
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    _git(root.parent, "init", "-q", "-b", "main", str(root))
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "code")
    return root


def _commit_registry(root: Path, registry: dict[str, object]) -> str:
    path = root / provenance.CODE_TREE_REGISTRY_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(registry), encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "register")
    return _git(root, "rev-parse", "HEAD")


def _head_trees(root: Path) -> dict[str, str | None]:
    trees = provenance.code_trees("HEAD", root)
    assert trees is not None
    return trees


def _old_trees(current: dict[str, str | None]) -> dict[str, str | None]:
    return {**current, "src": FAKE_TREE}


def test_clean_code_sha_requires_clean_head(monkeypatch: pytest.MonkeyPatch) -> None:
    outputs = iter(("abc123\n", ""))

    def fake_run(*args: object, **kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(stdout=next(outputs))

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert provenance.current_clean_code_sha() == "abc123"


def test_dirty_worktree_is_rejected(tmp_path: Path) -> None:
    root = _code_repo(tmp_path)
    (root / "src/training/train.py").write_text("EPOCHS = 4\n", encoding="utf-8")
    with pytest.raises(provenance.ProvenanceError, match="clean Git worktree"):
        provenance.require_training_code_sha("0" * 40, root)


def test_identical_training_code_is_accepted_without_its_history(tmp_path: Path) -> None:
    root = _code_repo(tmp_path)
    trees = _head_trees(root)
    head = _commit_registry(
        root,
        _registry(
            [
                _entry(
                    "P1-training",
                    trees,
                    kind="training",
                    commit=provenance.ESC003_FROZEN_TRAINING_SHA,
                    record="docs/escalations/ESC-003.md",
                )
            ]
        ),
    )
    assert provenance.require_training_code_sha(provenance.ESC003_FROZEN_TRAINING_SHA, root) == head


def test_approved_amendment_is_accepted_without_training_history(tmp_path: Path) -> None:
    root = _code_repo(tmp_path)
    current = _head_trees(root)
    head = _commit_registry(
        root,
        _registry(
            [
                _entry(
                    "P1-training",
                    _old_trees(current),
                    kind="training",
                    commit=provenance.ESC003_FROZEN_TRAINING_SHA,
                    record="docs/escalations/ESC-003.md",
                ),
                _entry("AMD-003", current),
            ]
        ),
    )
    assert provenance.require_training_code_sha(provenance.ESC003_FROZEN_TRAINING_SHA, root) == head


def test_amendment_for_esc003_training_requires_resolved_decision(tmp_path: Path) -> None:
    root = _code_repo(tmp_path, resolved=False)
    current = _head_trees(root)
    _commit_registry(
        root,
        _registry(
            [
                _entry(
                    "P1-training",
                    _old_trees(current),
                    kind="training",
                    commit=provenance.ESC003_FROZEN_TRAINING_SHA,
                ),
                _entry("AMD-003", current),
            ]
        ),
    )
    with pytest.raises(provenance.ProvenanceError, match="ESC-003 decision"):
        provenance.require_training_code_sha(provenance.ESC003_FROZEN_TRAINING_SHA, root)


def test_content_change_in_a_previously_allowed_path_is_rejected(tmp_path: Path) -> None:
    root = _code_repo(tmp_path)
    current = _head_trees(root)
    _commit_registry(
        root,
        _registry(
            [
                _entry(
                    "P1-training",
                    _old_trees(current),
                    kind="training",
                    commit=provenance.ESC003_FROZEN_TRAINING_SHA,
                ),
                _entry("AMD-003", current),
            ]
        ),
    )
    (root / "src/experiments/exclusions.py").write_text("EXCLUDED = ('x',)\n", encoding="utf-8")
    _git(root, "commit", "-q", "-am", "unapproved change")
    with pytest.raises(provenance.ProvenanceError, match="not source-identical"):
        provenance.require_training_code_sha(provenance.ESC003_FROZEN_TRAINING_SHA, root)


def test_amendment_registered_before_the_training_code_is_not_accepted(tmp_path: Path) -> None:
    root = _code_repo(tmp_path)
    current = _head_trees(root)
    _commit_registry(
        root,
        _registry(
            [
                _entry("P1-training", _old_trees(current), kind="training", commit="a" * 40),
                _entry("ESC-003", current),
                _entry("AMD-002", {**current, "scripts": FAKE_TREE}, commit="b" * 40),
            ]
        ),
    )
    with pytest.raises(provenance.ProvenanceError, match="not source-identical"):
        provenance.require_training_code_sha("b" * 40, root)


def test_local_producer_commit_is_located_by_its_trees(tmp_path: Path) -> None:
    root = _code_repo(tmp_path)
    producer = _git(root, "rev-parse", "HEAD")
    producer_trees = _head_trees(root)
    (root / "src/experiments/exclusions.py").write_text("EXCLUDED = ('x',)\n", encoding="utf-8")
    _git(root, "commit", "-q", "-am", "amendment")
    amended = _head_trees(root)
    head = _commit_registry(
        root,
        _registry(
            [
                _entry("P1-training", producer_trees, kind="training", commit="a" * 40),
                _entry("AMD-003", amended),
            ]
        ),
    )
    assert provenance.require_training_code_sha(producer, root) == head


def test_unknown_training_sha_is_rejected(tmp_path: Path) -> None:
    root = _code_repo(tmp_path)
    current = _head_trees(root)
    _commit_registry(
        root, _registry([_entry("P1-training", current, kind="training", commit="a" * 40)])
    )
    with pytest.raises(provenance.ProvenanceError, match="neither available"):
        provenance.require_training_code_sha("c" * 40, root)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda data: data.update(schema="other"), "must declare"),
        (lambda data: data.update(executable_paths=["src"]), "different executable paths"),
        (lambda data: data.update(entries=[]), "no entries"),
        (lambda data: data["entries"][0].update(kind="amendment"), "must start with training"),
        (lambda data: data["entries"][1].update(id="P1-training"), "must be unique"),
        (lambda data: data["entries"][1]["trees"].pop("Makefile"), "must list exactly"),
        (lambda data: data["entries"][1]["trees"].update(src="xyz"), "invalid src"),
        (lambda data: data["entries"][1].update(commit="abc"), "invalid commit"),
    ],
)
def test_malformed_registry_is_rejected(tmp_path: Path, mutate: object, message: str) -> None:
    current = dict.fromkeys(provenance.TRAINING_EXECUTABLE_PATHS, FAKE_TREE)
    data = _registry(
        [
            _entry("P1-training", dict(current), kind="training", commit="a" * 40),
            _entry("AMD-003", dict(current)),
        ]
    )
    assert callable(mutate)
    mutate(data)
    path = tmp_path / provenance.CODE_TREE_REGISTRY_PATH
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(provenance.ProvenanceError, match=message):
        provenance.load_code_tree_registry(tmp_path)


def test_worktree_tree_ids_match_git(tmp_path: Path) -> None:
    root = _code_repo(tmp_path)
    for name in ("src/a.b", "src/a-b", "src/a/c.py", "scripts/run.sh"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(name, encoding="utf-8")
    (root / "scripts/run.sh").chmod(0o755)
    (root / "src/link.py").symlink_to("a/c.py")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "layout")
    assert worktree_code_trees(root) == _head_trees(root)


def test_current_executable_code_is_the_latest_registered_state() -> None:
    """The code as it stands must be the last registered (approved or open) amendment."""

    entries = provenance.load_code_tree_registry(REPOSITORY)
    current = worktree_code_trees(REPOSITORY)
    assert dict(entries[-1].trees) == current, (
        f"register these trees as an amendment in {provenance.CODE_TREE_REGISTRY_PATH}: "
        f"{json.dumps(current, indent=2)}"
    )


def test_registry_chain_is_documented_and_starts_at_the_frozen_training_code() -> None:
    entries = provenance.load_code_tree_registry(REPOSITORY)
    assert entries[0].commit == provenance.ESC003_FROZEN_TRAINING_SHA
    for entry in entries:
        record = (REPOSITORY / entry.record).read_text(encoding="utf-8")
        if entry.kind == "training":
            assert entry.commit is not None and entry.commit in record, entry.id
        else:
            headings = [line for line in record.splitlines() if line.startswith("#")]
            assert any(entry.id in heading for heading in headings), entry.id


def test_registered_commits_have_their_trees_when_history_is_available() -> None:
    entries = provenance.load_code_tree_registry(REPOSITORY)
    checked = 0
    for entry in entries:
        if entry.commit is None:
            continue
        trees = provenance.code_trees(entry.commit, REPOSITORY)
        if trees is None:
            continue
        assert trees == dict(entry.trees), entry.id
        checked += 1
    if checked == 0:
        pytest.skip("the commits of the registered chain are not in this clone")
