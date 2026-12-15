"""Check That the Grouped Jackknife Recovers the Targets in Two Designs.

The full recovery suite runs every scenario under the default iterated
bootstrap correction. This reduced check fits the first replications of one
unclustered and one stratified, clustered scenario with the jackknife, enough
to show that its estimates center on the truth and pseudo-truth and agree with
the iterated bootstrap's.
"""

import polars as pl
import pytest
from recovery import recovery, summarize

from polarization.data.simulated import GROUP_ESTIMANDS

pytestmark = pytest.mark.slow

SCENARIOS = ("independent", "realistic")
REPLICATIONS = 12

# a bias of a quarter posterior sd or more must not be demonstrable
TOLERANCE = 0.25

# the walk's common scale level biases these in the realistic population, as
# the full suite records, whatever the first-stage correction
WALK_BIASED = frozenset({("realistic", "squared_norm"), ("realistic", "trace")})

TARGETS = [
    *((estimand, "pseudo") for estimand in GROUP_ESTIMANDS),
    *(
        (estimand, "truth")
        for estimand in ("squared_norm", "trace", "concentration", "reinforcement")
    ),
]


@pytest.fixture(scope="module")
def by_scenario() -> pl.DataFrame:
    return summarize(recovery(SCENARIOS, REPLICATIONS, "jackknife")[0], by="scenario")


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize(("estimand", "target"), TARGETS)
def test_jackknife_recovers_target(
    by_scenario: pl.DataFrame, scenario: str, estimand: str, target: str
) -> None:
    """Keep Each Estimand's Bias From Being Demonstrably a Quarter SD or More."""
    if (scenario, estimand) in WALK_BIASED:
        pytest.skip("Walk Scale Bias Recorded in the Full Suite")

    row = by_scenario.filter(scenario=scenario, estimand=estimand, target=target).row(
        0, named=True
    )
    assert abs(row["standardized_bias"]) - 2 * row["standardized_bias_se"] < TOLERANCE


# the two corrections share the plug-in and the multiplier noise, so their
# medians differ only by their bias estimates
AGREEMENT = 0.1


@pytest.fixture(scope="module")
def paired() -> pl.DataFrame:
    """Line Up Each Seed-Year's Iterated Bootstrap and Jackknife Medians."""
    keys = ["scenario", "seed", "year", "estimand", "target"]
    estimands = {
        correction: recovery(SCENARIOS, REPLICATIONS, correction)[0]
        .filter(pl.col("estimand").is_in(GROUP_ESTIMANDS), target="pseudo")
        .select(*keys, "p50", "sd")
        for correction in ("iterated", "jackknife")
    }
    return estimands["iterated"].join(
        estimands["jackknife"], on=keys, suffix="_jackknife", validate="1:1"
    )


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize("estimand", GROUP_ESTIMANDS)
def test_corrections_agree(paired: pl.DataFrame, scenario: str, estimand: str) -> None:
    """Keep the Two Corrections' Group Estimates Within a Tenth of a Posterior SD."""
    difference = (pl.col("p50_jackknife") - pl.col("p50")) / pl.col("sd")
    mean = (
        paired.filter(scenario=scenario, estimand=estimand)
        .filter(pl.col("sd") > 0)
        .select(difference.mean())
        .item()
    )
    assert abs(mean) < AGREEMENT
