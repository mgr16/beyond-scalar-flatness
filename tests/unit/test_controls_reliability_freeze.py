from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest

import src.experiments.controls as controls_module
from src.experiments.controls import (
    CONTROLS_SCHEMA_VERSION,
    ControlArtifactError,
    ControlOrchestrator,
    _load_frozen_reliability_table,
    _require_final_reliability_evidence,
    build_reliability_table,
    load_control_settings,
)
from src.loss_profiles.features_v1 import FROZEN_FAMILY_SIGMAS, load_feature_spec
from src.statistics.power_sim import ReliabilityEvidence, load_reliability_evidence
from src.utils.config import canonical_json, config_hash
from src.utils.registry import RunRecord, RunStatus


def _profile(
    run_id: str,
    *,
    config_hash_value: str,
    code_sha: str,
    directions: int = 64,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for replicate_id in (0, 1, 2):
        for family, sigmas in FROZEN_FAMILY_SIGMAS.items():
            for sigma in sigmas:
                for delta_idx in range(directions):
                    scale = (1.0 + replicate_id * 0.03) * sigma * (delta_idx + 1)
                    rows.append(
                        {
                            "run_id": run_id,
                            "family": family,
                            "sigma": sigma,
                            "delta_idx": delta_idx,
                            "replicate_id": replicate_id,
                            "delta_loss": scale**2,
                            "jsd": scale / (1.0 + scale),
                            "l2_logits": scale,
                            "cos": scale**1.5,
                            "dmargin": np.log1p(scale),
                            "disagree": min(scale, 1.0),
                            "kl_sym": scale**0.5,
                            "config_hash": config_hash_value,
                            "code_sha": code_sha,
                        }
                    )
    return pd.DataFrame.from_records(rows)


def _record(run_id: str, *, stratum: str, target: int, profile: Path) -> RunRecord:
    architecture = "mlp" if stratum.endswith("mlp") else "cnn_small"
    config = {
        "experiment": "pilot",
        "population_role": "canonical",
        "architecture": architecture,
        "optimizer": "sgd",
        "lr": 0.03,
        "weight_decay": 0.0,
        "batch_size": 64,
        "label_smoothing": 0.0,
        "label_noise": 0.0,
        "n_train": 5000,
        "dataset": {"name": "fmnist", "root": "artifacts/data"},
    }
    return RunRecord(
        run_id=run_id,
        config_hash=config_hash(config),
        code_sha="training-code",
        seed=target,
        status=RunStatus.DONE,
        cell_id=f"{stratum}-cell-{target}",
        stratum=stratum,
        config_json=canonical_json(config),
        artifact_paths={"profile": str(profile)},
        created_at="2026-07-17T00:00:00Z",
        updated_at="2026-07-17T00:00:00Z",
        finished_at="2026-07-17T00:00:00Z",
    )


def _fixture_reliability_evidence(path: Path) -> ReliabilityEvidence:
    frame = pd.read_parquet(path)
    strata = ("fmnist-mlp", "fmnist-cnn_small")
    by_stratum = tuple(
        (
            stratum,
            float(np.median(frame.loc[frame["stratum"].astype(str) == stratum, "icc"])),
        )
        for stratum in strata
    )
    return ReliabilityEvidence(
        status="FINAL",
        mode="measured_artifact",
        by_stratum=by_stratum,
        source_path=str(path),
        artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        lineage_sha256="1" * 64,
        n_feature_rows=len(frame),
        n_directions=(64,),
        description="small deterministic reliability fixture",
    )


def _final_marker(evidence: ReliabilityEvidence) -> dict[str, object]:
    return {
        "schema": "BSF_POWER_REPORT_V2",
        "status": "FINAL",
        "reliability_mode": "measured_artifact",
        "reliability_artifact": evidence.source_path,
        "reliability_artifact_sha256": evidence.artifact_sha256,
        "reliability_lineage_sha256": evidence.lineage_sha256,
        "reliability_by_stratum": dict(evidence.by_stratum),
        "simulation_config_sha256": "2" * 64,
        "master_seed": 20_260_716,
        "analysis_id": "t15-power-v2",
        "derived_seed_count": 1,
        "derived_seeds_sha256": "3" * 64,
    }


def _write_power_marker(path: Path, marker: dict[str, object]) -> None:
    rendered = json.dumps(marker, sort_keys=True, separators=(",", ":"))
    path.write_text(
        f"<!-- BSF_POWER_REPORT_EVIDENCE {rendered} -->\n",
        encoding="utf-8",
    )


def _frozen_fixture(tmp_path: Path) -> tuple[Any, list[RunRecord]]:
    base = load_control_settings()
    settings = base.model_copy(
        update={
            "profile_dir": tmp_path / "profiles",
            "selection": base.selection.model_copy(update={"reliability_models_per_stratum": 2}),
            "profiles": base.profiles.model_copy(update={"n_directions": 64}),
            "reliability": base.reliability.model_copy(update={"n_bootstrap": 0}),
            "outputs": base.outputs.model_copy(
                update={
                    "controls": tmp_path / "controls.parquet",
                    "reliability": tmp_path / "reliability.parquet",
                    "report": tmp_path / "controls_report.md",
                    "random_label_plan": tmp_path / "random_label_plan.json",
                }
            ),
        }
    )
    settings.profile_dir.mkdir(parents=True)
    records: list[RunRecord] = []
    for stratum_index, stratum in enumerate(("fmnist-cnn_small", "fmnist-mlp")):
        for target in range(2):
            run_id = f"reliability-{stratum_index}-{target}"
            profile_path = settings.profile_dir / f"raw_{run_id}.parquet"
            record = _record(run_id, stratum=stratum, target=target, profile=profile_path)
            profile = _profile(
                run_id,
                config_hash_value=record.config_hash,
                code_sha=record.code_sha,
            )
            factor = 1.0 + target * 0.4 + stratum_index * 0.2
            for column in ("delta_loss", "jsd", "l2_logits", "cos", "dmargin", "kl_sym"):
                profile[column] = profile[column] * factor
            profile.to_parquet(profile_path, index=False)
            records.append(record)
    reliability = build_reliability_table(
        records,
        settings,
        spec=load_feature_spec(),
        control_code_sha="pre-t15-code",
    )
    reliability.to_parquet(settings.outputs.reliability, index=False)
    _write_power_marker(
        settings.outputs.reliability.with_name("power_report.md"),
        _final_marker(_fixture_reliability_evidence(settings.outputs.reliability)),
    )
    return settings, records


def _power_evidence_fixture(tmp_path: Path) -> tuple[Any, ReliabilityEvidence]:
    base = load_control_settings()
    reliability_path = tmp_path / "metrics" / "reliability.parquet"
    settings = base.model_copy(
        update={
            "outputs": base.outputs.model_copy(
                update={
                    "controls": tmp_path / "metrics" / "controls.parquet",
                    "reliability": reliability_path,
                    "report": tmp_path / "metrics" / "controls_report.md",
                    "random_label_plan": tmp_path / "registry" / "random_label_plan.json",
                }
            )
        }
    )
    spec = load_feature_spec()
    rows = []
    for index, (stratum, icc) in enumerate((("fmnist-mlp", 0.91), ("fmnist-cnn_small", 0.92))):
        rows.append(
            {
                "reliability_schema_version": CONTROLS_SCHEMA_VERSION,
                "reliability_complete": True,
                "scope": "DEV",
                "stratum": stratum,
                "feature": "feature_joint__b__sigma_0p03__si",
                "icc": icc,
                "is_degenerate": False,
                "n_targets": 30,
                "n_raters": 3,
                "replicate_ids": "0,1,2",
                "n_directions": 64,
                "features_version": spec.version,
                "features_spec_hash": spec.spec_hash,
                "source_run_ids_hash": str(index + 1) * 64,
                "source_config_hashes_hash": str(index + 3) * 64,
                "source_code_shas_hash": str(index + 5) * 64,
                "control_code_sha": "pre-t15-code",
                "master_seed": 20_260_716,
                "seed_purpose": "feature-direction-bootstrap",
                "derived_seeds_json": canonical_json({f"{stratum}-run": index + 1}),
            }
        )
    reliability_path.parent.mkdir(parents=True)
    pd.DataFrame.from_records(rows).to_parquet(reliability_path, index=False)
    evidence = load_reliability_evidence(reliability_path)
    _write_power_marker(
        reliability_path.with_name("power_report.md"),
        _final_marker(evidence),
    )
    return settings, evidence


@pytest.mark.parquet
def test_final_t15_marker_matches_recomputed_reliability_evidence(tmp_path: Path) -> None:
    settings, evidence = _power_evidence_fixture(tmp_path)

    lineage = _require_final_reliability_evidence(settings)

    assert lineage.reliability_artifact_sha256 == evidence.artifact_sha256
    assert lineage.reliability_lineage_sha256 == evidence.lineage_sha256
    assert lineage.reliability_by_stratum == dict(evidence.by_stratum)


@pytest.mark.parquet
@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    (
        ("reliability_lineage_sha256", "f" * 64, "lineage SHA"),
        (
            "reliability_by_stratum",
            {"fmnist-mlp": 0.51, "fmnist-cnn_small": 0.52},
            "by-stratum",
        ),
    ),
)
def test_final_t15_rejects_marker_drift_from_recomputed_evidence(
    tmp_path: Path,
    field: str,
    replacement: object,
    message: str,
) -> None:
    settings, evidence = _power_evidence_fixture(tmp_path)
    marker = _final_marker(evidence)
    marker[field] = replacement
    _write_power_marker(settings.outputs.reliability.with_name("power_report.md"), marker)

    with pytest.raises(ControlArtifactError, match=message):
        _require_final_reliability_evidence(settings)


@pytest.mark.parquet
def test_full_t17_reuses_pre_t15_reliability_without_changing_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, records = _frozen_fixture(tmp_path)
    before = settings.outputs.reliability.read_bytes()
    evidence_loads: list[Path] = []

    def load_fixture_evidence(path: str | Path) -> ReliabilityEvidence:
        resolved = Path(path)
        evidence_loads.append(resolved)
        return _fixture_reliability_evidence(resolved)

    monkeypatch.setattr(controls_module, "load_reliability_evidence", load_fixture_evidence)

    orchestrator = object.__new__(ControlOrchestrator)
    orchestrator.settings = settings
    orchestrator.control_code_sha = "post-t15-code"
    orchestrator.registry = cast(Any, object())
    orchestrator.records = records
    orchestrator.canonical = records
    orchestrator.spec = load_feature_spec()
    orchestrator._features = {}
    orchestrator._dataset = None

    monkeypatch.setattr(
        controls_module,
        "build_random_label_plan",
        lambda _records, _settings: {
            "control_plan_id": "plan",
            "protocol": "iid_uniform_10",
            "entries": [],
        },
    )
    monkeypatch.setattr(controls_module, "require_random_label_records", lambda *_args: [])
    monkeypatch.setattr(orchestrator, "_source_features", lambda _record: {})
    control_row = {
        "controls_schema_version": CONTROLS_SCHEMA_VERSION,
        "controls_complete": True,
        "scope": "DEV",
        "control_type": "test_control",
        "attack": "test",
        "run_id": records[0].run_id,
        "replicate_id": 0,
        "source_run_id": records[0].run_id,
        "control_run_id": "test-control",
        "cell_id": records[0].cell_id,
        "stratum": records[0].stratum,
        "family": "B0",
        "feature": "test_feature",
        "config_hash": records[0].config_hash,
        "code_sha": records[0].code_sha,
    }
    monkeypatch.setattr(orchestrator, "_shuffle_rows", lambda: [control_row])
    preflights: list[bool] = []
    monkeypatch.setattr(orchestrator, "preflight_budget", lambda: preflights.append(True))
    for method in (
        "_probe_rows",
        "_symmetry_rows",
        "_nonconverged_rows",
        "_b0_rows",
        "_cost_rows",
    ):
        monkeypatch.setattr(orchestrator, method, lambda: [])
    monkeypatch.setattr(orchestrator, "_random_label_rows", lambda *_args: [])
    monkeypatch.setattr(orchestrator, "_render_report", lambda *_args: "complete\n")

    _, reliability_path, _ = orchestrator.run()

    assert reliability_path == settings.outputs.reliability
    assert reliability_path.read_bytes() == before
    assert set(pd.read_parquet(reliability_path)["control_code_sha"]) == {"pre-t15-code"}
    assert evidence_loads == [settings.outputs.reliability, settings.outputs.reliability]
    assert preflights == [True]


@pytest.mark.parquet
def test_frozen_reliability_rejects_source_lineage_drift(tmp_path: Path) -> None:
    settings, records = _frozen_fixture(tmp_path)
    corrupt = pd.read_parquet(settings.outputs.reliability)
    corrupt.loc[0, "source_run_ids_hash"] = "0" * 64
    corrupt.to_parquet(settings.outputs.reliability, index=False)

    with pytest.raises(ControlArtifactError, match="source_run_ids_hash"):
        _load_frozen_reliability_table(records, settings, spec=load_feature_spec())


@pytest.mark.parquet
def test_full_t17_rejects_reliability_bytes_that_differ_from_final_t15(tmp_path: Path) -> None:
    settings, records = _frozen_fixture(tmp_path)
    changed = pd.read_parquet(settings.outputs.reliability)
    changed["control_code_sha"] = "semantically-valid-but-post-t15"
    changed.to_parquet(settings.outputs.reliability, index=False)

    orchestrator = object.__new__(ControlOrchestrator)
    orchestrator.settings = settings
    orchestrator.canonical = records

    with pytest.raises(ControlArtifactError, match="FINAL T15 report"):
        orchestrator.run()


@pytest.mark.parquet
def test_reliability_only_never_regenerates_missing_bytes_after_final_t15(tmp_path: Path) -> None:
    settings, records = _frozen_fixture(tmp_path)
    settings.outputs.reliability.unlink()

    orchestrator = object.__new__(ControlOrchestrator)
    orchestrator.settings = settings
    orchestrator.canonical = records
    orchestrator.spec = load_feature_spec()
    orchestrator.control_code_sha = "post-t15-code"

    with pytest.raises(ControlArtifactError, match="FINAL T15 report"):
        orchestrator.run_reliability_only()
    assert not settings.outputs.reliability.exists()


@pytest.mark.parquet
def test_reliability_only_allows_provisional_report_before_measured_icc(tmp_path: Path) -> None:
    settings, records = _frozen_fixture(tmp_path)
    fixture_evidence = _fixture_reliability_evidence(settings.outputs.reliability)
    settings.outputs.reliability.unlink()
    provisional = {
        **_final_marker(fixture_evidence),
        "status": "PROVISIONAL",
        "reliability_mode": "explicit_value",
        "reliability_artifact": None,
        "reliability_artifact_sha256": None,
        "reliability_lineage_sha256": None,
        "reliability_by_stratum": {
            "fmnist-mlp": 0.9,
            "fmnist-cnn_small": 0.9,
        },
    }
    _write_power_marker(
        settings.outputs.reliability.with_name("power_report.md"),
        provisional,
    )
    orchestrator = object.__new__(ControlOrchestrator)
    orchestrator.settings = settings
    orchestrator.canonical = records
    orchestrator.spec = load_feature_spec()
    orchestrator.control_code_sha = "post-t15-code"

    path = orchestrator.run_reliability_only()

    assert path.is_file()
    assert set(pd.read_parquet(path)["control_code_sha"]) == {"post-t15-code"}


@pytest.mark.parquet
def test_reliability_only_rejects_legacy_report_with_archive_instruction(tmp_path: Path) -> None:
    settings, records = _frozen_fixture(tmp_path)
    before = settings.outputs.reliability.read_bytes()
    settings.outputs.reliability.with_name("power_report.md").write_text(
        "legacy synthetic report without a V2 marker\n",
        encoding="utf-8",
    )
    orchestrator = object.__new__(ControlOrchestrator)
    orchestrator.settings = settings
    orchestrator.canonical = records
    orchestrator.spec = load_feature_spec()
    orchestrator.control_code_sha = "post-t15-code"

    with pytest.raises(ControlArtifactError, match=r"legacy.*archive.*canonical path"):
        orchestrator.run_reliability_only()

    assert settings.outputs.reliability.read_bytes() == before


@pytest.mark.parquet
def test_frozen_reliability_rejects_profile_content_drift(tmp_path: Path) -> None:
    settings, records = _frozen_fixture(tmp_path)
    profile_path = Path(records[0].artifact_paths["profile"])
    profile = pd.read_parquet(profile_path)
    profile.loc[0, "delta_loss"] = float(profile.loc[0, "delta_loss"]) + 1.0
    profile.to_parquet(profile_path, index=False)

    with pytest.raises(ControlArtifactError, match=r"no longer match.*source profiles"):
        _load_frozen_reliability_table(records, settings, spec=load_feature_spec())
