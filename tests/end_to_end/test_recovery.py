import polars as pl
import pytest
from recovery import SCENARIOS

from polarization.data.simulated import GROUP_ESTIMANDS

pytestmark = pytest.mark.slow

ESTIMANDS = (
    "squared_norm",
    "trace",
    "concentration",
    "reinforcement",
    *GROUP_ESTIMANDS,
)
TARGETS = [
    (estimand, target)
    for estimand in ESTIMANDS
    for target in ("truth", "pseudo")
    if target == "truth" or estimand in GROUP_ESTIMANDS
]

type Band = tuple[float, float]

# expected standardized bias of the posterior median, pooled over a
# population's weighted scenarios, as (low, high). the estimate plus or minus
# two monte carlo ses must sit inside the band. an unlisted estimand gets its
# population's default, so in the base pool it must show a bias under a
# quarter sd. a listed band records the bias measured when it was set, with
# room for monte carlo error. bands that exclude zero are known biases: a
# correction that removes one fails here, so move its band toward zero, and
# drop the entry once the default holds. group estimands are judged against
# the pseudo-truth for finite-sample bias, and the truth rows add the
# misspecification of the common within-group spread
UNBIASED: dict[str, Band] = {
    "base": (-0.25, 0.25),
    # single scenarios with 24 replications have ses of 0.08 to 0.17
    "high signal": (-0.45, 0.45),
    "realistic": (-0.45, 0.45),
}
BIAS: dict[tuple[str, str, str], Band] = {
    # base, 120 replications under the bootstrap correction: between share
    # -0.26 (pseudo) and -0.38 (truth), trace share -0.16 and -0.26, within
    # share +0.15 and +0.21, and cross share -0.12 and -0.17. scoring the draw
    # mean instead leaves between share at -0.19 and trace share at -0.12. the
    # bootstrap moved within share up and cross share down by 0.06 to 0.08
    # against the earlier analytic correction, against both targets and for
    # the mean too, since it also corrects the covariance of correlations and
    # group means. it removed the alignment bias (+0.29 and +0.34), and the
    # 1/n correlation penalty halved the concentration bias (-0.18 to -0.11).
    # the iterated bootstrap moves no pooled bias by more than 0.04 from the
    # one-step's in any population, since the quartic term it adds matters
    # only near a zero between norm, so these bands stand. with no correction,
    # between share sits at -0.10 and -0.22, trace share at +0.13 and +0.02,
    # and concentration at +0.33 (+0.57 in the realistic population)
    ("base", "between_share", "pseudo"): (-0.45, -0.1),
    ("base", "between_share", "truth"): (-0.55, -0.2),
    ("base", "cross_share", "truth"): (-0.4, 0.05),
    ("base", "trace_share", "pseudo"): (-0.35, 0.0),
    ("base", "trace_share", "truth"): (-0.45, -0.1),
    ("base", "within_share", "pseudo"): (-0.05, 0.35),
    ("base", "within_share", "truth"): (0.0, 0.4),
    # the common scale level dominates these, so their se is 0.08
    ("base", "squared_norm", "truth"): (-0.45, 0.25),
    ("base", "trace", "truth"): (-0.4, 0.25),
    # high signal: between share -0.31 and -0.51, trace share -0.25 and -0.44,
    # within share +0.22 and +0.31, and cross share -0.18 and -0.21
    ("high signal", "between_share", "pseudo"): (-0.6, -0.05),
    ("high signal", "between_share", "truth"): (-0.8, -0.2),
    ("high signal", "cross_share", "truth"): (-0.6, 0.2),
    ("high signal", "trace_share", "pseudo"): (-0.55, 0.0),
    ("high signal", "trace_share", "truth"): (-0.75, -0.15),
    ("high signal", "within_share", "truth"): (-0.05, 0.6),
    # realistic: between share -0.33 and -0.39, trace share -0.22 against the
    # truth, within share +0.23 and cross share -0.19 against the truth, and
    # squared norm and trace -0.29 and -0.33, which a second seed block
    # reproduced
    ("realistic", "between_share", "pseudo"): (-0.6, -0.05),
    ("realistic", "between_share", "truth"): (-0.7, -0.1),
    ("realistic", "cross_share", "truth"): (-0.6, 0.2),
    ("realistic", "trace_share", "truth"): (-0.55, 0.15),
    ("realistic", "within_share", "truth"): (-0.1, 0.6),
    ("realistic", "squared_norm", "truth"): (-0.75, 0.1),
    ("realistic", "trace", "truth"): (-0.8, 0.1),
}

# expected coverage of nominal 90% intervals, pooled the same way, as (floor,
# ceiling). the estimate plus two ses must clear the floor, and the estimate
# itself must stay under the ceiling
NOMINAL: Band = (0.88, 0.97)
COVERAGE: dict[tuple[str, str, str], Band] = {
    # 0.86 in every design: the first stage understates how scale errors
    # covary across items, so sums over items get intervals that are too narrow
    ("base", "squared_norm", "truth"): (0.8, 0.89),
    ("base", "trace", "truth"): (0.8, 0.89),
}


def pooled_row(pooled: pl.DataFrame, estimand: str, target: str) -> dict[str, float]:
    return pooled.filter(estimand=estimand, target=target).row(0, named=True)


@pytest.mark.parametrize(("estimand", "target"), TARGETS)
def test_estimand_bias(
    pooled: pl.DataFrame, population: str, estimand: str, target: str
) -> None:
    """Keep the Pooled Median Bias Demonstrably Inside Its Expected Band."""
    row = pooled_row(pooled, estimand, target)
    low, high = BIAS.get((population, estimand, target), UNBIASED[population])
    bias, se = row["standardized_bias"], row["standardized_bias_se"]
    assert low <= bias - 2 * se
    assert bias + 2 * se <= high


@pytest.mark.parametrize(("estimand", "target"), TARGETS)
def test_estimand_coverage(
    pooled: pl.DataFrame, population: str, estimand: str, target: str
) -> None:
    """Cover the Target Near the Nominal Rate, Pooled Over Shared Populations."""
    row = pooled_row(pooled, estimand, target)
    floor, ceiling = COVERAGE.get((population, estimand, target), NOMINAL)
    assert row["coverage"] + 2 * row["coverage_se"] >= floor
    assert row["coverage"] <= ceiling


@pytest.mark.parametrize(
    ("check", "low", "high"),
    [
        ("omega_error", -0.016, 0.016),
        ("psi_error", -0.016, 0.016),
        ("binary_coverage", 0.8, 0.98),
    ],
)
def test_walk_recovery(
    population_recovery: tuple[pl.DataFrame, pl.DataFrame],
    check: str,
    low: float,
    high: float,
) -> None:
    """Recover the Walk Dispersions and Cover Binary Scales Across Replications."""
    walk = population_recovery[1]
    per_seed = walk.group_by("seed").agg(pl.col(check).mean())[check]
    assert low <= per_seed.to_numpy().mean() <= high


WEIGHTED_SCENARIOS = [name for name, scenario in SCENARIOS.items() if scenario.weighted]

# a design whose variance estimate is wrong shows up here even when pooling
# with the other designs hides it
SCENARIO_COVERAGE_FLOOR = 0.75


@pytest.mark.parametrize("scenario", WEIGHTED_SCENARIOS)
@pytest.mark.parametrize(("estimand", "target"), TARGETS)
def test_scenario_coverage(
    by_scenario: pl.DataFrame, scenario: str, estimand: str, target: str
) -> None:
    """Keep Every Design's Coverage From Falling Far Below Nominal."""
    row = by_scenario.filter(scenario=scenario, estimand=estimand, target=target).row(
        0, named=True
    )
    assert row["coverage"] + 2 * row["coverage_se"] >= SCENARIO_COVERAGE_FLOOR


@pytest.mark.parametrize("estimand", ["between_share", "trace_share", "cross_share"])
def test_informative_selection_needs_weights(
    by_scenario: pl.DataFrame, estimand: str
) -> None:
    """Bias Group Estimands Under Selection on Party Only When Weights Are Ignored.

    Relative bias compares the fits because the two have different posterior sds.
    """
    bias = (
        by_scenario.filter(estimand=estimand, target="pseudo")
        .select("scenario", "relative_bias")
        .rows_by_key("scenario", unique=True)
    )
    assert bias["informative unweighted"][0] < -0.2
    assert abs(bias["informative"][0]) < 0.1
