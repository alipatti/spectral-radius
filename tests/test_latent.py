from dataclasses import fields, replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from polars.testing import assert_frame_equal
from scipy.stats import norm

from polarization.data.survey import Survey
from polarization.ellipses import (
    Layout,
    Pair,
    colors,
    contour,
    covariance_layers,
    group_layers,
    panels,
)
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.groups import GroupFit, fit_groups
from polarization.estimators.two_stage import fit_walk
from polarization.latent import LatentFit
from polarization.reporting import between_table

YEAR = 2005
PAIR = ("b", "a")


@pytest.fixture(scope="module")
def groups(simulated_survey: Survey, first_stage: FirstStage) -> tuple[GroupFit, ...]:
    return fit_groups(simulated_survey, first_stage, "party")


@pytest.fixture(scope="module")
def year_groups(groups: tuple[GroupFit, ...]) -> GroupFit:
    return next(fit for fit in groups if fit.year == YEAR)


@pytest.fixture(scope="module")
def latent(
    simulated_survey: Survey,
    first_stage: FirstStage,
    groups: tuple[GroupFit, ...],
) -> LatentFit:
    """Tabulate the Shared Simulated Fit and Its Party Means."""
    rng = np.random.default_rng(3)
    fit = fit_walk(first_stage, rng, hyper_draws=128)
    return LatentFit.from_fit(fit, simulated_survey, {"party": groups}, rng)


def _between(
    stage: FirstStage,
    groups: tuple[GroupFit, ...],
) -> dict[tuple[str, str], float]:
    """Tabulate the Year's Between Covariance by Item Pair."""
    table = between_table(stage, {"party": groups}, np.random.default_rng(0))
    rows = table.filter(year=YEAR).select("item_a", "item_b", "between").iter_rows()
    return {(a, b): value for a, b, value in rows}


def test_tables_round_trip(latent: LatentFit, tmp_path: Path) -> None:
    """Load Exactly the Tables That Were Saved."""
    latent.save(tmp_path)
    loaded = LatentFit.load(tmp_path)

    for table in fields(LatentFit):
        assert_frame_equal(getattr(loaded, table.name), getattr(latent, table.name))


@pytest.mark.parametrize("item", ["a", "b", "c"])
def test_category_positions_average_to_zero(latent: LatentFit, item: str) -> None:
    """Center Cell Means on the Year's Mean Under the Item's Own Cuts."""
    cuts = latent.cuts.filter(year=YEAR, item=item).sort("cut")["a"].to_numpy()
    mass = np.diff(norm.cdf(np.r_[-np.inf, cuts, np.inf]))
    assert mass @ latent.positions(YEAR, item) == pytest.approx(0, abs=1e-12)


def test_cells_follow_item_order(latent: LatentFit) -> None:
    """Swap Cell Coordinates When the Items Are Swapped."""
    forward = latent.cells(YEAR, PAIR)
    backward = latent.cells(YEAR, PAIR[::-1])
    swapped = backward.select(x="y", y="x", share="share")
    assert_frame_equal(forward, swapped)
    assert forward["share"].sum() == pytest.approx(1)


def test_estimands_describe_covariance(latent: LatentFit) -> None:
    """Evaluate the Headline Norm on the Pair's Own Covariance."""
    covariance = latent.covariance(YEAR, PAIR)
    values = latent.estimands(YEAR, PAIR)
    assert values.squared_norm == pytest.approx(np.linalg.norm(covariance) ** 2)
    assert values.trace == pytest.approx(np.trace(covariance))


def test_group_means_follow_item_order(
    latent: LatentFit,
    year_groups: GroupFit,
    first_stage: FirstStage,
) -> None:
    """Scale the Included Groups' Means Into Base-Year Units in the Given Order."""
    fit = year_groups
    positions = [
        first_stage.kernels[first_stage.years.tolist().index(YEAR)].items.index(item)
        for item in PAIR
    ]
    expected = fit.means[fit.included][:, positions] * latent.scales(YEAR, PAIR)
    result = latent.groups(YEAR, PAIR, "party")
    assert result.labels == tuple(np.array(fit.groups)[fit.included])
    np.testing.assert_allclose(result.means, expected)


def test_uncorrected_between_is_plug_in(
    groups: tuple[GroupFit, ...],
    year_groups: GroupFit,
    first_stage: FirstStage,
) -> None:
    """Leave the Plug-In Between Covariance Unchanged Without a Correction."""
    between = _between(replace(first_stage, correction="none"), groups)
    plug_in = year_groups.between(year_groups.shares, year_groups.means)
    items = first_stage.kernels[first_stage.years.tolist().index(YEAR)].items

    for (a, b), value in between.items():
        assert value == pytest.approx(plug_in[items.index(a), items.index(b)])


def test_corrected_between_removes_noise(
    groups: tuple[GroupFit, ...],
    year_groups: GroupFit,
    first_stage: FirstStage,
) -> None:
    """Subtract About the Means' Weighted Sampling Variance From the Diagonal."""
    fit = year_groups
    between = _between(first_stage, groups)
    weights = np.where(fit.included, fit.shares, 0)
    noise = weights @ np.einsum("gjgj->gj", fit.covariance)
    expected = np.diag(fit.between(fit.shares, fit.means)) - noise
    result = [
        between[item, item]
        for item in first_stage.kernels[first_stage.years.tolist().index(YEAR)].items
    ]
    np.testing.assert_allclose(result, expected, rtol=0.1)


def test_contour_has_unit_mahalanobis_length() -> None:
    """Trace Points One Standard Deviation From the Center."""
    covariance = np.array([[2.0, 0.6], [0.6, 0.5]])
    center = np.array([1.0, -1.0])
    points = contour(covariance, center).select("x", "y").to_numpy() - center
    np.testing.assert_allclose(
        np.einsum("nj,jk,nk->n", points, np.linalg.inv(covariance), points), 1
    )


def test_unpinned_paths_take_unused_colors() -> None:
    """Keep Pinned Colors and Give Other Paths Colors No Pinned Path Uses."""
    result = colors(["Republican", "Other", "Another"])
    assert len(set(result.values())) == 3
    assert result["Republican"] == colors(["Republican"])["Republican"]


@pytest.mark.parametrize(
    "layers",
    [
        covariance_layers,
        partial(covariance_layers, cells=True),
        partial(group_layers, grouping="party"),
    ],
    ids=["covariance", "cells", "groups"],
)
def test_panels_render(latent: LatentFit, layers: Layout, tmp_path: Path) -> None:
    """Render Each Ellipse Figure From the Tables."""
    index = latent.years.index(YEAR)
    pairs = [Pair("First", PAIR, index), Pair("", ("a", "c"), 0)]
    path = tmp_path / "figure.png"
    panels(latent, pairs, layers).save(path, dpi=30, verbose=False)
    assert path.stat().st_size
