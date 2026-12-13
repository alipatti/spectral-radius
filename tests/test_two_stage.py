import numpy as np
import polars as pl
import pytest

from polarization.data.simulated import SimulationConfig, simulate
from polarization.data.survey import Survey
from polarization.estimators.two_stage import NullCorrelations, fit_two_stage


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
    fit = fit_two_stage(survey)
    hyper = fit.hyperparameters
    assert hyper.draws.shape == (len(hyper.weights), 2)
    assert hyper.weights.sum() == pytest.approx(1)
    assert hyper.ess == pytest.approx(1 / np.sum(hyper.weights**2))
    assert hyper.summaries()["mean"].to_list() == pytest.approx(
        hyper.weights @ np.exp(hyper.draws)
    )
    frame = fit.summaries(np.random.default_rng(42), 200)
    assert frame.columns == ["year", "estimand", "mean", "sd", "p05", "p50", "p95"]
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
    fixed = frame.filter(
        (pl.col("year") == truth.years[0]) | (pl.col("estimand") == "concentration")
    )
    assert (fixed["sd"] == 0).all()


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

    with pytest.raises(NullCorrelations) as error:
        fit_two_stage(Survey(survey.respondents, survey.items, responses))

    assert error.value.pairs.select("year", "item_a", "item_b", "n").rows() == [
        (2002, "a", "b", 0)
    ]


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
                eta=0.7,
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
                means[1] - truth.eta,
                covered[:, binary].mean(),
                hits[1:].mean(),
                hits[0],
            )
        )

    return pl.DataFrame(
        rows, schema=["omega_bias", "eta_bias", "binary", "norm", "base"], orient="row"
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("parameter", "tolerance"), [("omega_bias", 0.016), ("eta_bias", 0.35)]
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
@pytest.mark.parametrize("target", ["binary", "norm"])
def test_post_base_coverage(replications: pl.DataFrame, target: str) -> None:
    """Cover Post-Base Truth With Approximately Nominal Frequency."""
    rates = replications[target].to_numpy()
    print(
        f"{target} n={len(rates)} coverage={rates.mean():.6f} mcse={rates.std(ddof=1) / np.sqrt(len(rates)):.6f}"
    )

    if target == "norm":
        print(f"base norm coverage={replications['base'].mean()}")

    assert 0.80 <= rates.mean() <= 0.98
