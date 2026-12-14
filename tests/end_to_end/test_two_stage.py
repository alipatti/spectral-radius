from dataclasses import replace

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from polarization.estimands import estimands
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.two_stage import fit_walk


def test_estimand_summaries(first_stage: FirstStage) -> None:
    """Report the Quantiles of Each Year's Joint Kernel and Scale Draws."""
    fit = fit_walk(first_stage, np.random.default_rng(1988), hyper_draws=128)
    size = 150
    frame = fit.summaries(np.random.default_rng(42), size, components=10)

    rng = np.random.default_rng(42)
    paths = fit.posterior.draw(rng, size, components=10)
    rows = []

    for t, year in enumerate(first_stage.years):
        kernels = first_stage.draw_kernels(t, rng, size)
        draws = estimands(paths[:, t], kernels)

        for name in ("squared_norm", "trace", "concentration", "reinforcement"):
            quantiles = np.quantile(getattr(draws, name), [0.05, 0.50, 0.95])
            rows.append((year, name, *quantiles))

    expected = pl.DataFrame(
        rows, schema=["year", "estimand", "p05", "p50", "p95"], orient="row"
    ).sort("year", "estimand")
    assert_frame_equal(frame, expected)


def test_walk_uses_labeled_scale_observations(first_stage: FirstStage) -> None:
    """Anchor Nearly Exact Scale Estimates at Their Labeled Year and Item."""
    rows = first_stage.scales.reverse().filter(
        (pl.col("year") != first_stage.years[-2])
        | (pl.col("item") != first_stage.items[0])
    )
    precise = replace(first_stage, scales=rows, covariance=1e-10 * np.eye(rows.height))
    fit = fit_walk(precise, np.random.default_rng(41), hyper_draws=64)
    conditional = fit.posterior.model.conditional(np.log([0.1, 0.2]))
    means = conditional.mean.reshape(-1, len(precise.items))
    years = precise.years[1:].tolist()

    for year, item, observed in rows.select("year", "item", "s").iter_rows():
        np.testing.assert_allclose(
            means[years.index(year), precise.items.index(item)], observed, atol=1e-7
        )
