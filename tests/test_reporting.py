import numpy as np
import polars as pl
import pytest

from polarization.estimands import estimands, group_covariance, split
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.two_stage import fit_walk
from polarization.estimators.walk import HyperparameterPosterior
from polarization.reporting import (
    GROUP_TERMS,
    changes,
    decomposition,
    estimand_draws,
    estimand_quantiles,
    group_decomposition,
    group_statistics,
    growth_summary,
    hyperparameter_summary,
    kernel_statistics,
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


@pytest.fixture
def moments() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Draw Log Variances, a Correlation Matrix, Group Shares, and Group Means."""
    rng = np.random.default_rng(0)
    factors = rng.standard_normal((4, 6))
    covariance = factors @ factors.T
    sd = np.sqrt(np.diag(covariance))
    shares = np.array([0.5, 0.3, 0.2])
    return (
        rng.normal(size=4),
        covariance / np.outer(sd, sd),
        shares,
        rng.normal(scale=0.3, size=(3, 4)),
    )


def test_kernel_statistics_match_estimands(moments) -> None:
    """Evaluate the Headline Functionals as `estimands` Does From the Matrix."""
    log_variances, correlation, _, _ = moments
    upper = np.triu_indices(4, 1)
    values = kernel_statistics(
        log_variances,
        correlation[upper],
        upper=upper,
        identifying=np.ones(4, dtype=bool),
        median_scales=np.ones(4),
    )
    expected = estimands(log_variances, correlation**2)

    for name in ("squared_norm", "trace", "concentration"):
        assert values[name] == pytest.approx(getattr(expected, name))


def test_group_statistics_match_split(moments) -> None:
    """Split the Norm From Pair Entries as `split` Does From the Matrices."""
    log_variances, correlation, shares, means = moments
    upper = np.triu_indices(4, 1)
    included = np.array([True, True, False])
    values = group_statistics(
        log_variances,
        correlation[upper],
        shares,
        means,
        upper=upper,
        included=included,
    )
    scales = np.exp(log_variances / 2)
    scaling = np.outer(scales, scales)
    between = group_covariance(np.where(included, shares, 0), means)
    expected = vars(split(correlation * scaling, between * scaling))

    for name, value in expected.items():
        assert values[name] == pytest.approx(value)

    terms = sum(values[name] for name in GROUP_TERMS)
    norm = estimands(log_variances, correlation**2).squared_norm
    assert terms == pytest.approx(norm)
    assert values["within_term"] == pytest.approx(expected["within_share"] * norm)


def test_group_terms_add_up_to_growth() -> None:
    """Express Each Term's Change as a Share of the Base Year's Squared Norm."""
    draws = pl.DataFrame(
        {
            "year": [2000] * 3 + [2010] * 3,
            "estimand": list(GROUP_TERMS) * 2,
            "draw": [0] * 6,
            "value": [3.0, 0.5, 0.5, 5.0, 1.0, 2.0],
        }
    )
    wide = (
        group_decomposition(draws)
        .filter(year=2010)
        .pivot("estimand", index="draw", values="value")
    )
    assert wide.row(0, named=True) == pytest.approx(
        {
            "draw": 0,
            "within_term": 0.5,
            "between_term": 0.125,
            "cross_term": 0.375,
            "squared_norm": 1.0,
        }
    )
