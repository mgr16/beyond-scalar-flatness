"""Clustered Gaussian regression and preregistered interaction diagnostics.

The frozen mean specification is fitted as a Gaussian GEE with exchangeable
within-cell correlation.  Coefficients and cluster-sandwich uncertainty come
from that *same* estimator.  In particular, this module never combines
conditional MixedLM coefficients with marginal GEE standard errors, which do
not in general form a valid coefficient/covariance pair.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Gaussian
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.stats.outliers_influence import variance_inflation_factor


@dataclass(frozen=True)
class MixedModelResult:
    """Population-average effects with internally consistent robust inference.

    The historical class name is retained as a compatibility surface for the
    preregistered ``fit_mixedlm`` entry point.  ``estimator`` records the exact
    model actually fitted.
    """

    formula: str
    params: pd.Series
    standard_errors: pd.Series
    pvalues: pd.Series
    confidence_intervals: pd.DataFrame
    vif: pd.DataFrame
    converged: bool
    n_obs: int
    n_groups: int
    estimator: str
    covariance_type: str
    model_result: Any = field(repr=False, compare=False)

    def coefficient(self, term: str) -> float:
        """Return a fixed-effect coefficient by its exact formula term."""

        if term not in self.params:
            raise KeyError(f"term is not in the fitted model: {term}")
        return float(self.params[term])

    @property
    def table(self) -> pd.DataFrame:
        """Tidy fixed-effect table used by reports."""

        return pd.DataFrame(
            {
                "coefficient": self.params,
                "cluster_robust_se": self.standard_errors,
                "pvalue": self.pvalues,
                "ci_lower": self.confidence_intervals[0],
                "ci_upper": self.confidence_intervals[1],
            }
        )


def standardize_within_strata(
    data: pd.DataFrame,
    columns: Sequence[str],
    *,
    stratum_col: str | None = None,
) -> pd.DataFrame:
    """Z-score numeric analysis columns globally or within each stratum."""

    output = data.copy()
    missing = [column for column in columns if column not in output.columns]
    if missing:
        raise KeyError(f"missing standardization columns: {missing}")
    if stratum_col is not None and stratum_col not in output:
        raise KeyError(f"missing stratum column: {stratum_col}")
    for column in dict.fromkeys(columns):
        if not pd.api.types.is_numeric_dtype(output[column]):
            continue
        values = pd.to_numeric(output[column], errors="coerce")
        if stratum_col is None:
            mean = float(values.mean())
            standard_deviation = float(values.std(ddof=0))
            output[column] = (
                0.0 if standard_deviation == 0.0 else (values - mean) / standard_deviation
            )
        else:
            grouped = values.groupby(output[stratum_col], observed=True)
            means = grouped.transform("mean")
            standard_deviations = grouped.transform(lambda series: series.std(ddof=0)).replace(
                0.0, 1.0
            )
            output[column] = (values - means) / standard_deviations
    return output


def _normalize_interactions(
    interactions: Sequence[tuple[str, str]] | Mapping[str, Sequence[str]],
) -> list[tuple[str, str]]:
    if isinstance(interactions, Mapping):
        return [
            (feature, moderator)
            for feature, moderators in interactions.items()
            for moderator in moderators
        ]
    return list(interactions)


def _quote(column: str) -> str:
    if column.isidentifier():
        return column
    escaped = column.replace("\\", "\\\\").replace('"', '\\"')
    return f'Q("{escaped}")'


def _term(data: pd.DataFrame, column: str) -> str:
    quoted = _quote(column)
    return quoted if pd.api.types.is_numeric_dtype(data[column]) else f"C({quoted})"


def _vif_table(exog: np.ndarray[Any, np.dtype[np.float64]], names: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for index, name in enumerate(names):
        if name.lower() in {"intercept", "const"}:
            continue
        try:
            vif = float(variance_inflation_factor(exog, index))
        except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
            vif = float("inf")
        rows.append({"term": name, "vif": vif})
    return pd.DataFrame(rows, columns=["term", "vif"])


def fit_mixedlm(
    data: pd.DataFrame,
    outcome: str,
    predictors: Sequence[str],
    *,
    group_col: str = "cell_id",
    stratum_col: str | None = "stratum",
    interactions: Sequence[tuple[str, str]] | Mapping[str, Sequence[str]] = (),
    standardize: bool = True,
    confidence_level: float = 0.95,
    reml: bool = False,
) -> MixedModelResult:
    """Fit the frozen mean model with exchangeable Gaussian GEE.

    For an identity-link Gaussian response, an exchangeable working
    correlation is the marginal covariance structure induced by a random
    intercept.  GEE supplies population-average coefficients and a
    cluster-sandwich covariance from one coherent estimating equation.  The
    function name remains for compatibility with the preregistration, while
    :attr:`MixedModelResult.estimator` makes the implementation explicit.
    """

    predictor_columns = list(dict.fromkeys(predictors))
    if not predictor_columns:
        raise ValueError("predictors must not be empty")
    interaction_pairs = _normalize_interactions(interactions)
    interaction_columns = [column for pair in interaction_pairs for column in pair]
    required = [outcome, group_col, *predictor_columns, *interaction_columns]
    if stratum_col is not None:
        required.append(stratum_col)
    missing = [column for column in dict.fromkeys(required) if column not in data.columns]
    if missing:
        raise KeyError(f"missing mixed-model columns: {missing}")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")

    analysis = data.loc[:, list(dict.fromkeys(required))].dropna().copy()
    if analysis.empty:
        raise ValueError("no complete rows are available for clustered regression")
    if analysis[group_col].nunique() < 2:
        raise ValueError("clustered regression requires at least two groups")
    numeric_to_scale = [outcome, *predictor_columns, *interaction_columns]
    if standardize:
        analysis = standardize_within_strata(
            analysis,
            numeric_to_scale,
            stratum_col=stratum_col,
        )

    main_columns = list(dict.fromkeys([*predictor_columns, *interaction_columns]))
    terms = [_term(analysis, column) for column in main_columns]
    terms.extend(
        f"{_term(analysis, feature)}:{_term(analysis, moderator)}"
        for feature, moderator in interaction_pairs
    )
    if stratum_col is not None:
        terms.append(f"C({_quote(stratum_col)})")
    formula = f"{_quote(outcome)} ~ {' + '.join(dict.fromkeys(terms))}"

    # ``reml`` is accepted by the compatibility API but has no analogue for
    # GEE.  Rejecting ``True`` avoids silently promising a likelihood fit.
    if reml:
        raise ValueError("REML is not defined for the Gaussian GEE estimator")
    model = GEE.from_formula(
        formula,
        groups=group_col,
        data=analysis,
        family=Gaussian(),
        cov_struct=Exchangeable(),
    )
    fitted = model.fit(cov_type="robust")
    fixed_names = list(model.exog_names)
    params = pd.Series(fitted.params, dtype=np.float64).reindex(fixed_names)
    robust_bse = pd.Series(fitted.bse, dtype=np.float64).reindex(fixed_names)
    pvalues = pd.Series(fitted.pvalues, dtype=np.float64).reindex(fixed_names)
    intervals = pd.DataFrame(fitted.conf_int(alpha=1.0 - confidence_level), dtype=np.float64)
    intervals.index = fixed_names
    intervals.columns = [0, 1]
    if params.isna().any() or robust_bse.isna().any() or pvalues.isna().any():
        raise RuntimeError("Gaussian GEE returned incomplete coefficient inference")
    exog = np.asarray(model.exog, dtype=np.float64)
    vif = _vif_table(exog, fixed_names)
    return MixedModelResult(
        formula=formula,
        params=params,
        standard_errors=robust_bse,
        pvalues=pvalues,
        confidence_intervals=intervals,
        vif=vif,
        converged=bool(fitted.converged),
        n_obs=len(analysis),
        n_groups=int(analysis[group_col].nunique()),
        estimator="gaussian_exchangeable_gee",
        covariance_type="cluster_sandwich_robust",
        model_result=fitted,
    )


def fit_preregistered_mixedlm(
    data: pd.DataFrame,
    *,
    outcome: str = "gap_std",
    feature_columns: Sequence[str] = ("SI_mid", "PD_mid"),
    covariates: Sequence[str] = ("trainloss", "margin", "logL2"),
    moderators: Sequence[str] = ("n_train", "label_noise", "arch", "loss"),
    group_col: str = "cell_id",
    stratum_col: str | None = "stratum",
    standardize: bool = True,
) -> MixedModelResult:
    """Convenience wrapper for the frozen H3 interaction specification."""

    predictors = list(dict.fromkeys([*feature_columns, *covariates, *moderators]))
    interactions = [(feature, moderator) for feature in feature_columns for moderator in moderators]
    return fit_mixedlm(
        data,
        outcome,
        predictors,
        group_col=group_col,
        stratum_col=stratum_col,
        interactions=interactions,
        standardize=standardize,
    )


fit_mixed_model = fit_mixedlm


__all__ = [
    "MixedModelResult",
    "fit_mixed_model",
    "fit_mixedlm",
    "fit_preregistered_mixedlm",
    "standardize_within_strata",
]
