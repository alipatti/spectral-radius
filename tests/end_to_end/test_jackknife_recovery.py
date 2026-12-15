"""Check That the Grouped Jackknife Recovers the Targets in Two Designs.

The full recovery suite runs every scenario under the default bootstrap
correction. This reduced check fits the first replications of one unclustered
and one stratified, clustered scenario with the jackknife, enough to show that
its estimates center on the truth and pseudo-truth.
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

