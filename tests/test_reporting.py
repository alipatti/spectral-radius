import numpy as np
import pytest

from polarization.estimands import estimands
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.two_stage import fit_walk
from polarization.estimators.walk import HyperparameterPosterior
from polarization.reporting import (
    estimand_quantiles,
    hyperparameter_summary,
    yearly_quantiles,
)


def test_weighted_hyperparameter_summaries() -> None:
    """Report Means, Spreads, and Quantiles on the Natural Scale."""
    values = np.array([[2, 9], [6, 3], [10, 15]])
    posterior = HyperparameterPosterior(np.log(values), np.array([0.25, 0.75, 0.0]))
    result = hyperparameter_summary(posterior)
    assert result["parameter"].to_list() == ["omega", "psi"]
    np.testing.assert_allclose(
        result.drop("parameter", "ess"),
        [[5, np.sqrt(3), 2, 6, 6], [4.5, np.sqrt(6.75), 3, 3, 9]],
    )
    assert posterior.ess == pytest.approx(1.6)


def test_yearly_quantiles_pool_unequal_batches() -> None:
    """Pool All Draws Before Taking Quantiles."""
    paths = np.log([[1.0], [3.0], [8.0]])
    kernels = np.ones((3, 1, 1))
    table = yearly_quantiles(
        2000,
        [
            estimands(paths[:1], kernels[:1]),
            estimands(paths[1:], kernels[1:]),
        ],
    )
    np.testing.assert_allclose(
        table.filter(estimand="trace").select("p05", "p50", "p95"), [[1.2, 3.0, 7.5]]
    )


def test_scale_split_matches_draws(first_stage: FirstStage) -> None:
    """Match the Identifying Submatrix and Paired Fixed-Binary Variance Calculation."""
    fit = fit_walk(first_stage, np.random.default_rng(1), hyper_draws=128)
    size = 100
    report = estimand_quantiles(fit, np.random.default_rng(2), size)
    rng = np.random.default_rng(2)
    paths = fit.posterior.draw(rng, size)
    assert first_stage.items == ("a", "b", "c")

    for t, year in enumerate(first_stage.years):
        kernels = first_stage.kernels[t].draw(rng, size)
        variances = np.exp(paths[:, t])
        terms = variances[:, :, None] * kernels * variances[:, None, :]
        identifying = terms[:, :2, :2].sum(axis=(1, 2))
        fixed = variances.copy()
        fixed[:, 2] = np.exp(np.median(paths[:, t, 2]))
        fixed_norm = (fixed[:, :, None] * kernels * fixed[:, None, :]).sum(axis=(1, 2))
        share = 1 - fixed_norm.var() / terms.sum(axis=(1, 2)).var()
        subset = report.filter(year=year, estimand="identifying_squared_norm")
        np.testing.assert_allclose(
            subset.select("p05", "p50", "p95").row(0),
            np.quantile(identifying, [0.05, 0.5, 0.95]),
        )
        full = report.filter(year=year, estimand="squared_norm")
        assert full["binary_scale_variance_share"].item() == pytest.approx(share)
