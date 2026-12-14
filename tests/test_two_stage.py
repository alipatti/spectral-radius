from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from polarization.data.simulated import SimulationConfig, simulate
from polarization.data.survey import Survey
from polarization.estimators.first_stage import fit_first_stage
from polarization.estimators.two_stage import fit_two_stage, fit_walk


def test_estimand_summaries() -> None:
    """Return Ordered Posterior Summaries for Every Year and Estimand."""
    survey, truth = simulate(
        SimulationConfig(
            years=(2000, 2002, 2005, 2006),
            items={"c": 2, "a": 3, "b": 4},
            respondents_per_year=400,
            missing_rate=0.1,
            clustered=True,
        )
    )
    first = fit_first_stage(survey)
    fit = fit_walk(first, np.random.default_rng(1988))
    assert fit.first_stage is first
    hyper = fit.hyperparameters
    assert hyper.draws.shape == (len(hyper.weights), 2)
    assert hyper.weights.sum() == pytest.approx(1)
    assert hyper.ess == pytest.approx(1 / np.sum(hyper.weights**2))
    assert hyper.summaries()["mean"].to_list() == pytest.approx(
        hyper.weights @ np.exp(hyper.draws)
    )
    frame = fit.summaries(np.random.default_rng(42), 200, components=20)
    assert frame.columns == ["year", "estimand", "p05", "p50", "p95"]
    assert set(frame.select("year", "estimand").iter_rows()) == {
        (year, name)
        for year in truth.years
        for name in ("squared_norm", "trace", "concentration", "reinforcement")
    }
    assert len(frame) == 4 * len(truth.years)
    assert np.isfinite(frame.select(pl.selectors.float()).to_numpy()).all()
    assert frame.select(
        ((pl.col("p05") <= pl.col("p50")) & (pl.col("p50") <= pl.col("p95"))).all()
    ).item()
    base = frame.filter(year=truth.years[0])
    fixed = base.filter(estimand="trace")
    assert fixed["p05"].item() == fixed["p95"].item() == len(truth.items)
    uncertain = base.filter(pl.col("estimand").is_in(["squared_norm", "concentration"]))
    assert (uncertain["p05"] < uncertain["p95"]).all()


def test_joint_kernel_draws() -> None:
    """Use Shared Cluster Multipliers and Center Each Squared Pair at Its Kernel."""
    survey, _ = simulate(
        SimulationConfig((1, 2), {"a": 2, "b": 3, "c": 4}, 240, clustered=True)
    )
    stage = fit_first_stage(survey)
    year = 1
    a, b = np.triu_indices(3, 1)
    z = stage.cluster_influences[year]
    rho = stage.correlations[year, a, b]
    variance = (z**2).sum(axis=0)
    assert np.allclose(stage.kernels[year, a, b], rho**2 - variance)
    multipliers = np.random.default_rng(13).standard_normal((24, len(z)))
    reordered = replace(stage, pairs=stage.pairs.reverse())
    draws = reordered.draw_kernels(year, np.random.default_rng(13), 24)
    expected = (rho + multipliers @ z) ** 2 - 2 * variance
    assert np.allclose(draws[:, a, b], expected)
    assert np.array_equal(draws, draws.transpose(0, 2, 1))
    assert (draws.diagonal(axis1=1, axis2=2) == 1).all()


def test_null_correlation_stops_fit() -> None:
    """Identify Disjoint Response Sets Before Fitting the Walk."""
    survey, _ = simulate(
        SimulationConfig(
            years=(2000, 2002),
            items={"a": 3, "b": 2},
            respondents_per_year=100,
        )
    )
    responses = survey.responses.filter(
        (pl.col("year") == 2000)
        | ((pl.col("item") == "a") == (pl.col("respondent_id") < 50))
    )

    with pytest.raises(
        ValueError, match=r"1 Pairs Without Joint Respondents.*\(2002, 'a', 'b'\)"
    ):
        fit_two_stage(Survey(survey.respondents, survey.items, responses))


def test_unfielded_item_stops_fit() -> None:
    """Identify a Missing Item-Year Before Fitting Its Margins."""
    survey, _ = simulate(
        SimulationConfig((2000, 2001, 2002), {"a": 2, "b": 3, "c": 4}, 100)
    )
    keep = (pl.col("year") != 2002) | (pl.col("item") != "b")
    unbalanced = Survey(
        survey.respondents, survey.items.filter(keep), survey.responses.filter(keep)
    )

    with pytest.raises(ValueError, match=r"1 Missing Item-Year Keys.*\(2002, 'b'\)"):
        fit_first_stage(unbalanced)


@pytest.fixture(scope="module")
def replications() -> pl.DataFrame:
    years = (1988, 1989, 1991, 1994, 1995, 1997, 2000, 2001, 2003, 2006, 2007, 2009)
    items = {f"item_{j:02d}": 2 if j % 2 == 0 else 3 + j % 3 for j in range(16)}
    rows = []

    for seed in range(32):
        survey, truth = simulate(
            SimulationConfig(
                years=years,
                items=items,
                respondents_per_year=2500,
                omega=0.08,
                psi=0.08 * np.sqrt(0.7),
                seed=seed,
            )
        )
        rng = np.random.default_rng(1000 + seed)
        fit = fit_two_stage(survey, rng)
        lower, upper = np.quantile(
            fit.posterior.draw(rng, 2000)[:, 1:], [0.05, 0.95], axis=0
        )
        binary = [items[name] == 2 for name in truth.items]
        covered = (lower <= truth.s[1:]) & (truth.s[1:] <= upper)
        summary = fit.summaries(rng, 2000)
        means = fit.hyperparameters.summaries()["mean"]
        intervals = summary.filter(pl.col("estimand") == "squared_norm")
        scale = np.exp(truth.s / 2)
        sigma = scale[:, :, None] * truth.R * scale[:, None, :]
        norm = (sigma**2).sum(axis=(1, 2))
        hits = (intervals["p05"].to_numpy() <= norm) & (
            norm <= intervals["p95"].to_numpy()
        )
        rows.append(
            (
                means[0] - truth.omega,
                means[1] - truth.psi,
                covered[:, binary].mean(),
                hits[1:].mean(),
                hits[0],
            )
        )

    return pl.DataFrame(
        rows, schema=["omega_bias", "psi_bias", "binary", "norm", "base"], orient="row"
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("parameter", "tolerance"),
    # express the original upper tolerance for eta in psi units at the generating omega
    [("omega_bias", 0.016), ("psi_bias", 0.08 * (np.sqrt(1.05) - np.sqrt(0.7)))],
)
def test_posterior_mean_recovery(
    replications: pl.DataFrame, parameter: str, tolerance: float
) -> None:
    """Recover the Generating Walk Dispersion Across Replications."""
    errors = replications[parameter].to_numpy()
    print(
        f"{parameter} n={len(errors)} bias={errors.mean():.6f} sd={errors.std(ddof=1):.6f}"
    )
    assert abs(errors.mean()) < tolerance


@pytest.mark.slow
@pytest.mark.parametrize("target", ["binary", "norm", "base"])
def test_interval_coverage(replications: pl.DataFrame, target: str) -> None:
    """Cover Simulated Truth With Approximately Nominal Frequency."""
    rates = replications[target].to_numpy()
    print(
        f"{target} n={len(rates)} coverage={rates.mean():.6f} mcse={rates.std(ddof=1) / np.sqrt(len(rates)):.6f}"
    )

    assert 0.80 <= rates.mean() <= 0.98
