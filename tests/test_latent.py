from pathlib import Path

import numpy as np
import pytest
from polars.testing import assert_frame_equal
from scipy.stats import norm

from polarization.data.survey import Survey
from polarization.ellipses import Pair, contour, covariance_panels, group_panels
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.groups import fit_groups
from polarization.estimators.two_stage import fit_walk
from polarization.latent import FILES, LatentFit

YEAR = 2005
PAIR = ("b", "a")


@pytest.fixture(scope="module")
def latent(simulated_survey: Survey, first_stage: FirstStage) -> LatentFit:
    """Tabulate the Shared Simulated Fit and Its Party Means."""
    rng = np.random.default_rng(3)
    fit = fit_walk(first_stage, rng, hyper_draws=128)
    groups = {"party": fit_groups(simulated_survey, first_stage, "party")}
    return LatentFit.from_fit(fit, simulated_survey, groups, rng)


def test_tables_round_trip(latent: LatentFit, tmp_path: Path) -> None:
    """Load Exactly the Tables That Were Saved."""
    latent.save(tmp_path)
    loaded = LatentFit.load(tmp_path)

    for name in FILES:
        assert_frame_equal(getattr(loaded, name), getattr(latent, name))


@pytest.mark.parametrize("item", ["a", "b", "c"])
def test_category_positions_average_to_zero(latent: LatentFit, item: str) -> None:
    """Center Cell Means on the Year's Mean Under the Item's Own Cuts."""
    cuts = latent.cuts.filter(year=YEAR, item=item).sort("cut")["a"].to_numpy()
    mass = np.diff(norm.cdf(np.r_[-np.inf, cuts, np.inf]))
    assert mass @ latent.positions(YEAR, item) == pytest.approx(0, abs=1e-12)


def test_estimands_describe_covariance(latent: LatentFit) -> None:
    """Evaluate the Headline Norm on the Pair's Own Covariance."""
    covariance = latent.covariance(YEAR, PAIR)
    values = latent.estimands(YEAR, PAIR)
    assert values.squared_norm == pytest.approx(np.linalg.norm(covariance) ** 2)
    assert values.trace == pytest.approx(np.trace(covariance))


def test_cells_follow_item_order(latent: LatentFit) -> None:
    """Swap Cell Coordinates When the Items Are Swapped."""
    forward = latent.cells(YEAR, PAIR)
    backward = latent.cells(YEAR, PAIR[::-1])
    swapped = backward.select(x="y", y="x", share="share")
    assert_frame_equal(forward, swapped)
    assert forward["share"].sum() == pytest.approx(1)


def test_between_matches_group_fit(
    latent: LatentFit,
    simulated_survey: Survey,
    first_stage: FirstStage,
) -> None:
    """Scale the Estimator's Plug-In Between Covariance Into Base-Year Units."""
    fit = next(
        fit
        for fit in fit_groups(simulated_survey, first_stage, "party")
        if fit.year == YEAR
    )
    index = [first_stage.items.index(item) for item in PAIR]
    scales = latent.scales(YEAR, PAIR)
    between = fit.between(fit.shares, fit.means)
    expected = between[np.ix_(index, index)] * np.outer(scales, scales)
    np.testing.assert_allclose(latent.groups(YEAR, PAIR, "party").between, expected)


def test_contour_has_unit_mahalanobis_length() -> None:
    """Trace Points One Standard Deviation From the Center."""
    covariance = np.array([[2.0, 0.6], [0.6, 0.5]])
    center = np.array([1.0, -1.0])
    points = contour(covariance, center).select("x", "y").to_numpy() - center
    np.testing.assert_allclose(
        np.einsum("nj,jk,nk->n", points, np.linalg.inv(covariance), points), 1
    )


def test_panels_render(latent: LatentFit, tmp_path: Path) -> None:
    """Render Both Ellipse Figures From the Tables."""
    pairs = [Pair("First", PAIR), Pair("Second", ("a", "c"))]

    for name, figure in {
        "covariance": covariance_panels(latent, pairs, YEAR),
        "groups": group_panels(latent, pairs, "party", YEAR),
    }.items():
        path = tmp_path / f"{name}.png"
        figure.save(path, dpi=30, verbose=False)
        assert path.stat().st_size
