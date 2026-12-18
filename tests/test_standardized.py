from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from polarization.data.simulated import SimulationConfig, simulate
from polarization.data.survey import Survey
from polarization.estimators.correction import Correction
from polarization.estimators.first_stage import fit_first_stage
from polarization.estimators.two_stage import fit_walk
from polarization.latent import LatentFit
from polarization.reporting import estimand_draws, estimand_quantiles


@pytest.fixture(scope="module")
def binary_panel() -> Survey:
    """Simulate a Panel With No Scale Observations."""
    config = SimulationConfig(
        years=(2018, 2020),
        items={"a": 2, "b": 2, "c": 2},
        respondents_per_year=500,
    )
    return simulate(config)[0]


def test_binary_concentration(binary_panel: Survey) -> None:
    """Center Draws on the Corrected Mean Squared Correlation."""
    stage = fit_first_stage(binary_panel)
    assert stage.scales.values.size == 0
    rng = np.random.default_rng(8)
    draws = estimand_draws(fit_walk(stage, rng), rng, 4000).filter(
        estimand="concentration"
    )

    for year, kernel in zip(stage.years, stage.kernels, strict=True):
        values = draws.filter(year=year)["value"]
        assert values.to_numpy().std() > 0
        assert values.mean() == pytest.approx(
            kernel.corrected("iterated").mean(), abs=0.001
        )


@pytest.mark.parametrize("correction", ["iterated", "jackknife"])
def test_census_concentration(binary_panel: Survey, correction: Correction) -> None:
    """Return the Same Concentration in Every Draw of a Census."""
    rng = np.random.default_rng(8)
    stage = fit_first_stage(replace(binary_panel, census=True), correction=correction)
    draws = estimand_draws(fit_walk(stage, rng), rng, 32).filter(
        estimand="concentration"
    )

    for year, kernel in zip(stage.years, stage.kernels, strict=True):
        value = kernel.corrected(correction).mean()
        np.testing.assert_allclose(draws.filter(year=year)["value"], value)


@pytest.mark.parametrize("years", [2, 3, 4])
def test_ordered_panel(years: int) -> None:
    """Fit Concentration Alone Until Three Post-Base Years Identify Dispersion."""
    config = SimulationConfig(
        years=tuple(range(2000, 2000 + years)),
        items={"a": 3, "b": 4},
        respondents_per_year=500,
    )
    rng = np.random.default_rng(8)
    stage = fit_first_stage(simulate(config)[0])
    assert stage.scales.values.size == 2 * (years - 1)
    fit = fit_walk(stage, rng, hyper_draws=128)
    assert (fit.posterior is not None) == (years == 4)
    report = estimand_quantiles(fit, rng, 32)

    if years < 4:
        assert (
            report.drop_nulls("p50")["estimand"].to_list() == ["concentration"] * years
        )
        assert report["binary_scale_variance_share"].null_count() == report.height


def test_unidentified_scales(binary_panel: Survey, simulated_survey: Survey) -> None:
    """Keep Correlations but Return Null for Scale-Dependent Results."""
    rng = np.random.default_rng(5)
    fit = fit_walk(fit_first_stage(binary_panel), rng)
    assert fit.posterior is None
    draws = estimand_draws(fit, rng, 128)
    scaled = estimand_draws(fit_walk(fit_first_stage(simulated_survey), rng), rng, 2)
    assert set(draws["estimand"]) == set(scaled["estimand"])
    missing = draws.filter(pl.col("estimand") != "concentration")
    assert missing.height and missing["value"].null_count() == missing.height
    report = estimand_quantiles(fit, rng, 128)
    assert report.drop_nulls("p50")["estimand"].unique().to_list() == ["concentration"]
    latent = LatentFit.from_fit(fit, binary_panel, {}, rng)
    assert np.isfinite(latent.correlation(2018, fit.first_stage.kernels[0].items)).all()
    assert np.isnan(latent.covariance(2018, fit.first_stage.kernels[0].items)).all()


def test_latent_without_groups(simulated_survey: Survey) -> None:
    """Allow a Country Without a US Party Cut."""
    rng = np.random.default_rng(7)
    fit = fit_walk(fit_first_stage(simulated_survey), rng, hyper_draws=128)
    latent = LatentFit.from_fit(fit, simulated_survey, {}, rng)
    assert latent.between.is_empty()
    assert latent.group_means.is_empty()
    assert not latent.correlations.is_empty()
