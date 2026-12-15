import numpy as np
import pytest

from polarization.data.design import (
    GROUPS,
    Replicates,
    SurveyYear,
    jackknife_bias,
    jackknife_replicates,
    prepare_years,
)
from polarization.data.simulated import (
    INDEPENDENT,
    WEIGHTED,
    Design,
    SimulationConfig,
    simulate,
)

type Replicated = tuple[tuple[SurveyYear, ...], Replicates]

DESIGNS = {
    "paired strata": Design(cluster_size=10, psus_per_stratum=2),
    "unstratified psus": Design(cluster_size=10, weight_dispersion=0.35),
    "weighted": WEIGHTED,
    "independent": INDEPENDENT,
}


@pytest.fixture(scope="module", params=list(DESIGNS))
def replicated(request: pytest.FixtureRequest) -> Replicated:
    """Build Replicates for Two Years of 600 Respondents Under One Design."""
    survey, _ = simulate(
        SimulationConfig(
            years=(2000, 2004),
            items={"a": 2},
            respondents_per_year=600,
            design=DESIGNS[request.param],
        )
    )
    designs = prepare_years(survey)
    return designs, jackknife_replicates(designs)


def test_replicate_count_and_coefficients(replicated: Replicated) -> None:
    """Build One Replicate per Group With Coefficient (K - 1) / K."""
    _, replicates = replicated
    assert len(replicates) == GROUPS
    np.testing.assert_allclose(replicates.coefficients, (GROUPS - 1) / GROUPS)


def test_each_cluster_dropped_once(replicated: Replicated) -> None:
    """Drop Every Respondent in Exactly One Replicate, Whole Clusters at a Time."""
    designs, replicates = replicated

    for design, factors in zip(designs, replicates.factors, strict=True):
        assert ((factors == 0).sum(axis=0) == 1).all()
        assert set(np.unique(factors)) <= {0, GROUPS / (GROUPS - 1)}

        for cluster in np.unique(design.clusters)[:20]:
            members = factors[:, design.clusters == cluster]
            assert (members == members[:, :1]).all()


def test_groups_are_balanced(replicated: Replicated) -> None:
    """Split Each Year's Clusters Into Groups Whose Sizes Differ by at Most One."""
    designs, replicates = replicated

    for design, factors in zip(designs, replicates.factors, strict=True):
        dropped = np.zeros((GROUPS, len(design.strata)))
        dropped[:, design.clusters] = factors == 0
        sizes = dropped.sum(axis=1)
        assert sizes.max() - sizes.min() <= 1


def test_linear_totals_have_no_bias(replicated: Replicated) -> None:
    """Estimate Exactly Zero Bias for a Weighted Total."""
    designs, replicates = replicated
    rng = np.random.default_rng(0)

    for design, factors in zip(designs, replicates.factors, strict=True):
        values = design.weights * rng.standard_normal(len(design.weights))
        bias = jackknife_bias(factors @ values, values.sum(), replicates.coefficients)
        assert bias == pytest.approx(0, abs=1e-10)


def test_seeded() -> None:
    """Assign the Same Groups for the Same Seed."""
    survey, _ = simulate(SimulationConfig(years=(2000,), items={"a": 2}))
    designs = prepare_years(survey)
    first, second = jackknife_replicates(designs), jackknife_replicates(designs)
    np.testing.assert_array_equal(first.factors[0], second.factors[0])
