# GNG-1 machine-readable input schema

`scripts/analyze.py --phase pilot` reads only the assembled DEV meta-dataset and
outcome-blind/negative-control summaries. It never discovers individual outcome
files. The hard T15 guard runs before `meta.parquet` is opened.

Required artifacts:

- `artifacts/metrics/power_report.md`: status `FINAL`, backed by the measured outcome-blind ICC
  artifact and its SHA256 lineage; force-added and committed in an ancestor of `HEAD`, with no
  later worktree modification. A `PROVISIONAL` report based on an explicit reliability assumption
  is design-only and cannot unlock T18.
- `artifacts/metrics/meta.parquet`: one unique row per pilot run, `meta_scope=DEV`,
  both architecture strata, `experiment=pilot` (directly or in `config_json`),
  frozen outcomes/baselines, and all `FEATURES_V1` blocks. G6 additionally needs
  either `profile_training_cost_ratio`, or `profile_seconds` plus
  `training_seconds`; `gpu_hours` may replace `training_seconds`.
  `population_role` (directly or in `config_json`) separates the 192 canonical
  runs from the 16 `matched_loss` controls; only canonical runs enter E1/E2.
- `artifacts/metrics/reliability.parquet`: either summary-long rows with
  `feature` (or `feature_name`) and `icc` (or `icc_2_1`), optionally `stratum`
  and `n_directions`; or replicate-wide rows with `run_id`, `replicate_id`, and
  `feature_*` columns, optionally `stratum` and `n_directions`.

Optional T17 artifact:

- `artifacts/metrics/controls.parquet`: for G4, rows should have `family=B`, a
  `relative_drift` column, and preferably `control_type` plus
  `is_top_feature`. Aliases `feature_relative_drift`/`drift_relative`,
  `control`/`attack`, and `perturbation_family` are accepted. Without this file,
  G4 is reported as `NOT AVAILABLE`; it cannot contribute to the required two
  optional gates. Other negative-control rows are retained and counted in the
  report even when they do not feed a gate.

All relative drifts and cost ratios are non-negative fractions, not percentages.
G6 requires every observed canonical model ratio to be at most `0.30`.
The default chain runs ridge as primary and a depth-at-most-3 GBM sensitivity.
P2 reports observed, attenuation-corrected, and SIMEX coefficients whenever
the corresponding feature-by-stratum ICC is available. Confirmatory p-values
come from 1,000 whole-cell block permutations within stratum and BH is applied
to the four SI/PD × gap/ECE tests per stratum; only observed rho/q values feed
the frozen gate. P3 compares the complete family-B sigma grid with a single
sigma chosen exclusively in each outer fold's inner group CV; the report
includes all outer-fold selection counts.
Any path containing `lockbox` is rejected for T18.
