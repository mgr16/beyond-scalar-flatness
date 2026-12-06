# Statistical inference implementation

This note records the executable interpretation of the frozen analysis plan in
§5. It does not change an endpoint, threshold, or population.

## P2 randomization inference

Each SI/PD × gap/ECE test uses 1,000 two-sided permutations. The complete
feature block of a hyperparameter cell is exchanged with another cell only
inside the same dataset × architecture stratum. Repeated-seed rows move as a
block and are aligned by their registry seed. This preserves within-cell
dependence while breaking the signature–outcome pairing. The randomization
p-value uses the plus-one correction; Benjamini–Hochberg is then applied to the
four confirmatory p-values separately in every stratum. Seeds are derived by
SHA-256 from the master analysis seed and the endpoint identity.

Cluster-bootstrap intervals (2,000 cell resamples) describe coefficient
uncertainty. They do not replace the permutation p-values.

## Clustered regression

The Gaussian identity-link mean model is fitted with GEE and an exchangeable
within-cell working correlation. Coefficients and cluster-sandwich standard
errors therefore come from the same estimating equation. An exchangeable
Gaussian covariance is the marginal covariance structure induced by a random
intercept, so this retains the planned fixed-effect mean specification and
cell clustering without the invalid combination of conditional MixedLM
coefficients and marginal GEE standard errors. The historical
`fit_mixedlm(...)` name remains only as an API-compatibility entry point; every
result identifies its estimator as `gaussian_exchangeable_gee`.

## P3 nested scale selection

Every outer group fold performs the following operations using only its outer
training partition:

1. create five inner group folds;
2. tune a predictor separately for every frozen family-B sigma;
3. choose the sigma with the best inner-CV mean squared error and refit it on
   the full outer training partition;
4. independently tune the full-grid predictor on those same inner folds; and
5. evaluate both predictors once on the untouched outer fold.

The paired endpoint is Kendall tau-b(full grid) minus Kendall tau-b(best
single scale), with a 2,000-resample cell bootstrap interval. Full-grid-only
features are the frozen family-B multiscale summaries; no outer-fold outcome
is used for sigma selection.
