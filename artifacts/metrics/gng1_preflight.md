# GNG-1 outcome-blind pre-evaluation (AMD-003, B11)

Scope **DEV**, outcome-blind: no `meta.parquet`, outcome or LOCKBOX artifact was read. This is
not the GNG-1 report: G3, G4 and G5 need outcomes or T17 controls and are evaluated by T18.

## Inputs

- features: `artifacts/metrics/preflight/features_v11.parquet sha256=d5b0bbc70e9f77dbebcb32e577e15648081164f3875ea2c300e54afba5d09024`
- reliability: `artifacts/metrics/preflight/reliability_preview.parquet sha256=23cb18ab4f3bca7621c91daf0d6d448f78ad6ca2fd996f82adec3a33e6f94411`
- profile runtime ledger: `artifacts/metrics/profile_runtime.jsonl sha256=3e213b8379e5d3eacea3cb0a6dedff5f4e696fa4b148255e5883deeb5a3eb6e4`
- FEATURES_V1: `1.1.0 spec_hash=a76b3abda3ce2ec18c6a3475785b6d6f64898909819755fe604c5dc1c28845e5`

Population: fmnist-cnn_small=95, fmnist-mlp=96 canonical runs.

## Stratum constants (ESC-004 D3/D4)

| stratum | sigma_mid | tau_d | sens_epsilon | sens_tau | knee_sigma | destruction_sigmas | ordinary_sigmas |
|---|---|---|---|---|---|---|---|
| fmnist-cnn_small | 0.1 | 0.003929 | 0.01596 | 0.005829 | 0.3 | 1 | 0.001,0.003,0.01,0.03,0.1,0.3,0.5 |
| fmnist-mlp | 0.5 | 0.01246 | 0.06103 | 0.01572 | 1 | none | 0.001,0.003,0.01,0.03,0.1,0.3,0.5,1 |

## G1 and D6 exclusions

- G1 (non-degenerate entries, D6.3): median ICC=0.9911; share ICC>=0.8=
  0.8302 -> **PASS**.
- Literal (all entries): median=0.9962; share=
  0.8790.
- Degenerate entries: 453.

| stratum | excluded (degenerate or ICC<0.70) | after exclusion median ICC | after exclusion share >=0.8 | joint block median ICC | joint block median ICC, v1.0 features |
|---|---|---|---|---|---|
| fmnist-cnn_small | 269 | 0.9907 | 0.9449 | 0.9284 | 0.9137 |
| fmnist-mlp | 311 | 0.9951 | 0.9313 | 0.9426 | 0.9118 |

Named features:

| stratum | feature | icc | is_degenerate |
|---|---|---|---|
| fmnist-cnn_small | feature_joint__b__strat__pd_q | 0.9979 | False |
| fmnist-mlp | feature_joint__b__strat__pd_q | 0.9983 | False |
| fmnist-cnn_small | feature_joint__b__strat__rho_jsd | 0.8404 | False |
| fmnist-mlp | feature_joint__b__strat__rho_jsd | 0.7772 | False |
| fmnist-cnn_small | feature_joint__b__strat__si_q | 0.998 | False |
| fmnist-mlp | feature_joint__b__strat__si_q | 0.9906 | False |

## G2 (joint non-degenerate block, ordinary scales; ESC-004 D2)

| scope | non-redundant pairs | pairs |
|---|---|---|
| fmnist-cnn_small | 18 | 21 |
| fmnist-mlp | 21 | 28 |
| pooled | 22 | 28 |

Gate (pooled, >= 2 pairs): **PASS**. Other filters:

| feature_filter | pooled non-redundant pairs |
|---|---|
| all_literal | 2/15 |
| joint_nondegenerate | 22/28 |
| marginal | 0/28 |

## G6-piloto (ESC-004 D1)

- Max A+B profile seconds per model: 163.9 (limit
  180 s).
- Family-B aggregate sum(profile_B)/sum(training) by stratum: fmnist-cnn_small=0.284, fmnist-mlp=0.205 (limit
  0.30); family-B seconds source: `half_of_canonical_ab_rows`.
- Gate: **PASS**. Literal per-model A+B ratio <= 0.30:
  **FAIL** (reported only); median=0.620,
  p90=2.442, max=3.077.
- P2 projection (432 A+B profiles at the pilot median): fmnist-cnn_small=10.7 h, fmnist-mlp=7.3 h.

| stratum | n_train | n | median | p90 | max | fraction_above_0_30 |
|---|---|---|---|---|---|---|
| fmnist-cnn_small | 5000 | 50 | 2.282 | 2.658 | 3.077 | 1 |
| fmnist-cnn_small | 5e+04 | 45 | 0.2957 | 0.372 | 0.6197 | 0.4667 |
| fmnist-mlp | 5000 | 45 | 1.783 | 2.378 | 2.479 | 1 |
| fmnist-mlp | 5e+04 | 51 | 0.2342 | 0.3194 | 0.3671 | 0.2745 |

## PD_Q alignment

| stratum | reference | n_runs | spearman | passed |
|---|---|---|---|---|
| fmnist-cnn_small | feature_marginal__b__sigma_0p1__jsd__q10 | 95 | 0.9989 | True |
| fmnist-mlp | feature_marginal__b__sigma_0p5__jsd__q10 | 96 | 0.9983 | True |

## Concordance with the ESC-004 pre-evaluation

| check | esc004 | recomputed | tolerance | within |
|---|---|---|---|---|
| sigma_mid fmnist-cnn_small | 0.1 | 0.1 | exact | True |
| destruction anchors fmnist-cnn_small | 1 | 1 | exact | True |
| knee_sigma fmnist-cnn_small | 0.3 | 0.3 | exact | True |
| sigma_mid fmnist-mlp | 0.5 | 0.5 | exact | True |
| destruction anchors fmnist-mlp | none | none | exact | True |
| knee_sigma fmnist-mlp | 1 | 1 | exact | True |
| G1 median ICC (non-degenerate) | 0.991 | 0.9911 | +-0.01 | True |
| G1 share ICC>=0.8 (non-degenerate) | 0.829 | 0.8302 | +-0.01 | True |
| after exclusion median ICC fmnist-cnn_small | 0.991 | 0.9907 | +-0.01 | True |
| after exclusion share >=0.8 fmnist-cnn_small | 0.947 | 0.9449 | +-0.01 | True |
| after exclusion median ICC fmnist-mlp | 0.995 | 0.9951 | +-0.01 | True |
| after exclusion share >=0.8 fmnist-mlp | 0.931 | 0.9313 | +-0.01 | True |
| joint block median ICC, v1.0 features fmnist-cnn_small | 0.914 | 0.9137 | +-0.01 | True |
| joint block median ICC, v1.0 features fmnist-mlp | 0.912 | 0.9118 | +-0.01 | True |
| G2 pairs fmnist-cnn_small | 18/21 | 18/21 | +-2 pairs | True |
| G2 pairs fmnist-mlp | 21/28 | 21/28 | +-2 pairs | True |
| G6 max A+B profile seconds | 163.9 | 163.9 | <= 180 s (gate) | True |
| G6 family-B aggregate fmnist-cnn_small | 0.285 | 0.284 | +-0.01 | True |
| G6 family-B aggregate fmnist-mlp | 0.208 | 0.205 | +-0.01 | True |
| Spearman(PD_Q, q10 JSD at sigma_mid) fmnist-cnn_small | >= 0.99 | 0.9989 | - | True |
| Spearman(PD_Q, q10 JSD at sigma_mid) fmnist-mlp | >= 0.99 | 0.9983 | - | True |

All checks within tolerance: **yes**.
