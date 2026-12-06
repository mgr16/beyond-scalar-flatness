# Beyond Scalar Flatness (BSF)

> **Nota sobre los commits citados.** Los identificadores de commit de este documento (`b33b941`) se
> refieren al repositorio de desarrollo del proyecto, que no es público. Tienen un árbol de código
> idéntico al publicado: `b33b941` (huellas de git: `src`
> `bc3ac19318b717a2733f3084e6839b07bc5a4bad`, `scripts` `9eeca3db9f4dfb1e2b175c06d54ed89155d1c6b3`,
> `configs` `84559421cdbfc09e71a1b8eb3f7b9844373f2e6c`, `experiments`
> `1e7881e3e226aefeac0cc8d9507ba893e971a434`, `pyproject.toml`
> `fbf1d28fd652dbf461df15c8b89bef93fb24c785`, `uv.lock` `bf3b42574df8d3b28b40bca6c08f2fce3c061be1`,
> `Makefile` `44d80b635e0dfb300590f553e6b20c5f79fb5a3a`). La procedencia del código publicado se
> verifica por huella de git (tree hash) de las rutas ejecutables; ver
> `artifacts/registry/approved_code_trees.json`.

BSF is the reproducible implementation of the frozen research plan in
[`RESEARCH_PLAN.md`](RESEARCH_PLAN.md). It measures multiscale joint profiles of loss change
and functional change under parameter perturbations, then audits their reliability,
incremental predictive value, transfer, and sensitivity to reparameterization.

The scientific specification is controlled by `RESEARCH_PLAN.md`; the executable phases,
budgets, gates, and authority boundaries live in `execution_manifest.yaml`. Implementations
must not silently alter any `FROZEN-*` decision.

## Environment

The project requires Python 3.11 or newer and uses `uv` for dependency locking. The canonical
CUDA environment is PyTorch 2.8.0 with torchvision 0.23.0 and the CUDA 12.8 wheel variant on
Linux; macOS resolves the matching framework versions from PyPI and uses MPS or CPU.

```bash
make setup
make test
make lint
```

`make test-light` excludes tests marked as requiring PyTorch or PyArrow and is useful while
bootstrapping a CPU-only development environment. The committed root `uv.lock` records the
resolved dependency graph used by `uv sync`.

## Repository layout

- `configs/` contains composable YAML configuration fragments.
- `src/` is the importable top-level package and mirrors the semantic modules frozen in the
  plan (`src.data`, `src.models`, `src.utils`, and so on).
- `scripts/` contains executable orchestration commands.
- `tests/` contains unit, integration, phase-0, leakage, and symmetry checks.
- `artifacts/` contains generated results; only directory sentinels are versioned by default.
- `docs/` contains decisions, deviations, escalations, preregistration, and release audits.
- `environment/` contains per-run environment captures. Project metadata and the uv lock stay
  at repository root so standard `uv` commands work without path flags (DEC-001).

## Execution

The first milestone is:

```bash
make setup
make test
make smoke
make phase0
```

Later phase targets are declared in the `Makefile`, but their commands become operational only
after the corresponding ordered tickets in the research plan are implemented and their gates
are satisfied.

The tier-2 pilot requires a CUDA consumer GPU; it was executed on a single on-demand RTX 4090
with the pinned PyTorch 2.8 / CUDA 12.8 runtime (ESC-001, DEC-011). No heavy pilot work should
be launched on a local MPS or CPU machine.

## Current status

- **P0 (phase 0, GNG-0):** complete.
- **P1 (Fashion-MNIST pilot):** training and loss profiles are complete. Of the 208 frozen runs,
  207 are eligible: one run diverged deterministically and is excluded by a frozen rule
  (ESC-003). The profiles have 350,208 rows, and 19.27 of the 36 budgeted GPU-hours were used.
- **Amendment AMD-003:** outcome-blind, recorded in DEC-017 and DEC-018 and in the amendments
  table of [`docs/prereg_v1.md`](docs/prereg_v1.md). It redefines the GNG-1 gates that failed by
  construction, adds FEATURES_V1 v1.1.0 with per-stratum constants, and anchors code provenance
  to git tree hashes. Its values were recomputed from profiles, registry and runtime ledgers
  only, in [`artifacts/metrics/gng1_preflight.md`](artifacts/metrics/gng1_preflight.md).
- **Amendment AMD-004:** outcome-blind, recorded in DEC-020 and sealed at `b33b941` (external
  seal deferred, DEC-019). Following the 2026-12-06 novelty recheck, it adds the two-factor
  baselines of Cheng et al. (arXiv:2606.29043) and a scalar logit-change baseline at sigma_mid
  to the battery, plus two secondary head-to-head contrasts against the multiscale profile
  features.
- **Paused:** the remaining pilot phases (baselines, GPU controls, reliability freeze, final
  power analysis and GNG-1) wait until GPU compute is available again (DEC-019). No outcome has
  been read.

## Governance and reproducibility

Every implementation decision is recorded in `docs/decision_log.md`, every difference between
specification and execution in `docs/deviations.md`, and critical escalations under
`docs/escalations/`. Generated rows and artifacts must retain `run_id`, `config_hash`, and
`code_sha` provenance. External tracking services are intentionally not used.

## Use of AI tools

Large language model-based tools were used as assistants throughout this project, for research
planning, implementation, code review and auditing, and documentation. The author takes full
responsibility for the content of this repository.

## License

The code (source, scripts, tests, and configuration files) is released under the MIT License; see
[`LICENSE`](LICENSE). The documentation, including this README, `RESEARCH_PLAN.md`, the files under
`docs/`, and the manuscript sources under `paper/`, is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
