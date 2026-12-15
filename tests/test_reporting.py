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
    """Report the Identifying Norm and Fixed-Binary Variance Share of the Draws."""
    fit = fit_walk(first_stage, np.random.default_rng(1), hyper_draws=128)
    size = 100
    report = estimand_quantiles(fit, np.random.default_rng(2), size)
    draws = estimand_draws(fit, np.random.default_rng(2), size)
    assert first_stage.items == ("a", "b", "c")

    for year in first_stage.years:
        values = {
            name: draws.filter(year=year, estimand=name)["value"].to_numpy()
            for name in (
                "identifying_squared_norm",
                "squared_norm",
                "fixed_binary_squared_norm",
            )
        }
        fixed, full = (
            values[name].var(ddof=1)
            for name in ("fixed_binary_squared_norm", "squared_norm")
        )
        share = 1 - fixed / full
        subset = report.filter(year=year, estimand="identifying_squared_norm")
        np.testing.assert_allclose(
            subset.select("p05", "p50", "p95").row(0),
            np.quantile(values["identifying_squared_norm"], [0.05, 0.5, 0.95]),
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
