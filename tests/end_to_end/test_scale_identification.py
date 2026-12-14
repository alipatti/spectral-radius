import numpy as np
import polars as pl
import pytest

from polarization.data.simulated import SimulationConfig, simulate
from polarization.data.survey import Survey
from polarization.estimands import squared_norm
from polarization.estimators.two_stage import fit_two_stage

pytestmark = pytest.mark.slow
SUBSETS = (12, 6, 3, 1)


@pytest.fixture(scope="module")
def trend_intervals() -> pl.DataFrame:
    """Fit Nested Panels to the Same Respondents and Latent Paths."""
    binary = [f"binary_{j:02}" for j in range(12)]
    ordered = [f"ordered_{j:02}" for j in range(12)]
    items = dict.fromkeys(binary, 2) | dict.fromkeys(ordered, 4)
    rows = []

    for seed in range(40):
        survey, truth = simulate(
            SimulationConfig(
                years=tuple(range(2000, 2016, 2)),
                items=items,
                respondents_per_year=800,
                omega=0.08,
                psi=0.05,
                seed=seed,
            )
        )

        for count in SUBSETS if seed < 6 else (3,):
            names = binary + ordered[:count]
            keep = pl.col("item").is_in(names)
            panel = Survey(
                survey.respondents,
                survey.items.filter(keep),
                survey.responses.filter(keep),
            )
            rng = np.random.default_rng([2026, seed, count])
            fit = fit_two_stage(panel, rng, hyper_draws=1024)
            paths = fit.posterior.draw(rng, 1024)
            norms = []
            actual = []

            idx = [truth.items.index(name) for name in fit.first_stage.items]

            for t in (0, -1):
                kernel = fit.first_stage.kernels[t].draw(rng, len(paths))
                norms.append(squared_norm(np.exp(paths[:, t]), kernel))
                actual.append(
                    squared_norm(
                        np.exp(truth.s[t, idx]), truth.R[t][np.ix_(idx, idx)] ** 2
                    )
                )

            low, high = np.quantile(norms[1] / norms[0], [0.05, 0.95])
            rows.append(
                (seed, count, high - low, bool(low <= actual[1] / actual[0] <= high))
            )

    return pl.DataFrame(
        rows, schema=["seed", "count", "width", "covered"], orient="row"
    )


def test_fewer_identifying_items_widen_trend_interval(
    trend_intervals: pl.DataFrame,
) -> None:
    """Widen the Mean Paired Trend Interval as Identifying Items Drop Out."""
    widths = (
        trend_intervals.filter(pl.col("seed") < 6)
        .group_by("count")
        .agg(pl.col("width").mean())
        .sort("count", descending=True)
    )
    print(widths)
    assert (np.diff(widths["width"]) > 0).all(), widths


def test_three_identifying_items_cover_trend(trend_intervals: pl.DataFrame) -> None:
    """Cover the True Three-Item-Plus-Binary Trend at Roughly the Nominal Rate."""
    hits = trend_intervals.filter(count=3)["covered"]
    print(f"Three identifying items: {hits.sum()}/{len(hits)} covered")
    assert 0.80 <= np.mean(hits.to_numpy()) <= 0.98
