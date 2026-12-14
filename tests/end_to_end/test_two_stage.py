from dataclasses import replace

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from polarization.estimands import estimands
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.two_stage import fit_walk
from polarization.reporting import estimand_quantiles, yearly_quantiles


def test_estimand_summaries(first_stage: FirstStage) -> None:
    """Report the Quantiles of Each Year's Joint Kernel and Scale Draws."""
    fit = fit_walk(first_stage, np.random.default_rng(1988), hyper_draws=128)
    size = 150
    frame = estimand_quantiles(fit, np.random.default_rng(42), size, components=10)

    rng = np.random.default_rng(42)
    paths = fit.posterior.draw(rng, size, components=10)
    rows = []

    for t, year in enumerate(first_stage.years):
        kernels = first_stage.kernels[t].draw(rng, size)
        draws = estimands(paths[:, t], kernels)

        for name in ("squared_norm", "trace", "concentration", "reinforcement"):
            quantiles = np.quantile(getattr(draws, name), [0.05, 0.50, 0.95])
            rows.append((year, name, *quantiles))

    expected = pl.DataFrame(
        rows, schema=["year", "estimand", "p05", "p50", "p95"], orient="row"
    ).sort("year", "estimand")
    assert_frame_equal(frame, expected)


def test_walk_uses_labeled_scale_observations(first_stage: FirstStage) -> None:
    """Preserve Conditioning When Observations and Covariance Axes Move Together."""
    observations = first_stage.scales
    covariance = observations.covariance
    assert np.any(np.triu(covariance, 1) != 0)
    order = np.random.default_rng(41).permutation(len(covariance))
    permuted = replace(
        observations,
        values=observations.values[order],
        year_index=observations.year_index[order],
        item_index=observations.item_index[order],
        covariance=covariance[np.ix_(order, order)],
    )

    def conditional(stage: FirstStage):
        fit = fit_walk(stage, np.random.default_rng(41), hyper_draws=64)
        return fit.posterior.model.conditional(np.log([0.1, 0.2]))

    expected = conditional(first_stage)
    actual = conditional(replace(first_stage, scales=permuted))
    np.testing.assert_allclose(actual.mean, expected.mean)
    np.testing.assert_allclose(actual.covariance, expected.covariance)


def test_yearly_quantiles_pool_unequal_batches() -> None:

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
