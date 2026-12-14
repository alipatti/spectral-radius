import numpy as np
import polars as pl
import pytest

from polarization.estimators.first_stage import FirstStage
from polarization.estimators.two_stage import fit_walk
from polarization.estimators.walk import HyperparameterPosterior
from polarization.reporting import (
    changes,
    decomposition,
    estimand_draws,
    estimand_quantiles,
    growth_summary,
    hyperparameter_summary,
    yearly_summary,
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


def test_yearly_summary_pools_draws() -> None:
    """Take Quantiles Over All Draws Within a Year and Estimand."""
    draws = pl.DataFrame(
        {
            "year": [2000] * 3,
            "estimand": ["trace"] * 3,
            "draw": [0, 1, 2],
            "value": [1.0, 3.0, 8.0],
        }
    )
    np.testing.assert_allclose(
        yearly_summary(draws).select("p05", "p50", "p95"), [[1.2, 3.0, 7.5]]
    )


def test_changes_use_log_ratios_or_differences() -> None:
    """Measure Multiplicative Estimands in Logs and Additive Ones in Levels."""
    draws = pl.DataFrame(
        {
            "year": [2002, 2000, 2002, 2000],
            "estimand": ["trace", "trace", "concentration", "concentration"],
            "draw": [0, 0, 0, 0],
            "value": [6.0, 2.0, 0.5, 0.2],
        }
    )
    result = changes(draws).filter(year=2002).sort("estimand")
    np.testing.assert_allclose(result["value"], [0.3, np.log(3)])
    growth = growth_summary(draws).sort("estimand")
    assert growth["year"].to_list() == [2002, 2002]
    np.testing.assert_allclose(growth["p50"], [0.3, np.log(3)])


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


def test_estimand_draws_shape(first_stage: FirstStage) -> None:
    """Return One Row per Year, Functional, and Draw."""
    fit = fit_walk(first_stage, np.random.default_rng(1), hyper_draws=128)
    draws = estimand_draws(fit, np.random.default_rng(2), 30)
    counts = draws.group_by("year", "estimand").len()
    assert counts.height == len(first_stage.years) * draws["estimand"].n_unique()
    assert (counts["len"] == 30).all()
    assert {"squared_norm", "mean_log_variance"} <= set(draws["estimand"])


def test_decomposition_factors_add_up(first_stage: FirstStage) -> None:
    """Make Each Draw's Scale, Concentration, and Reinforcement Sum to Its Norm."""
    fit = fit_walk(first_stage, np.random.default_rng(1), hyper_draws=128)
    parts = decomposition(estimand_draws(fit, np.random.default_rng(2), 30))
    wide = parts.pivot("estimand", index=["year", "draw"], values="value")
    total = wide["trace"] + wide["concentration"] + wide["reinforcement"]
    np.testing.assert_allclose(total, wide["squared_norm"], atol=1e-10)
    first = wide.filter(year=wide["year"].min()).drop("year", "draw")
    np.testing.assert_allclose(first.to_numpy(), 0)
