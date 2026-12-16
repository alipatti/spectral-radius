import polars as pl
import pytest
from recovery import GAUSSIAN_SCENARIOS, SCENARIOS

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
    # base, 120 replications under the iterated bootstrap, with positive
    # estimands scored on the log scale (see LOG_SCALE in recovery.py), which
    # took the squared norm (-0.15 to -0.08) and trace (-0.10 to -0.06) inside
    # the default. between share -0.15 (pseudo) and -0.26 (truth), trace share
    # -0.10 and -0.20, within share +0.16 and +0.23, cross share -0.12 and
    # -0.17 on the raw scale, and concentration -0.10, all with ses near 0.04.
    # the median runs 2% low on the between share against the pseudo-truth
    # (se 0.7%), since the correction removes the plug-in's mean bias and the
    # corrected draws are right-skewed. the bootstrap removed the alignment
    # bias (+0.29 and +0.34). the one-step bootstrap moves no pooled bias by
    # more than 0.04 from the iterated one in any population. with no
    # correction, between share sits at 0.00 and -0.11, trace share at +0.18
    # and +0.07, and concentration at +0.34 (+0.58 in the realistic population)
    ("base", "between_share", "pseudo"): (-0.35, 0.0),
    ("base", "between_share", "truth"): (-0.45, -0.1),
    ("base", "cross_share", "truth"): (-0.4, 0.05),
    ("base", "trace_share", "pseudo"): (-0.3, 0.0),
    ("base", "trace_share", "truth"): (-0.4, -0.05),
    ("base", "within_share", "pseudo"): (0.0, 0.35),
    ("base", "within_share", "truth"): (0.0, 0.4),
    # high signal: between share -0.24 and -0.43, trace share -0.21 and -0.39,
    # within share +0.33 against the truth, and cross share -0.21, with ses
    # near 0.09
    ("high signal", "between_share", "pseudo"): (-0.5, 0.0),
    ("high signal", "between_share", "truth"): (-0.75, -0.15),
    ("high signal", "cross_share", "truth"): (-0.6, 0.2),
    ("high signal", "trace_share", "pseudo"): (-0.5, 0.0),
    ("high signal", "trace_share", "truth"): (-0.7, -0.1),
    ("high signal", "within_share", "truth"): (0.0, 0.6),
    # realistic: between share -0.19 and -0.24, within share +0.21 and +0.25
    # (se 0.12), whose upper edge the log scale pushed just past the default,
    # cross share -0.19 against the truth, and squared norm
    # and trace -0.23 and -0.30 (se 0.13 and 0.15), which a second seed block
    # reproduced on the raw scale. the trace share against the truth (-0.16,
    # se 0.09) now fits the default
    ("realistic", "between_share", "pseudo"): (-0.5, 0.0),
    ("realistic", "between_share", "truth"): (-0.55, 0.0),
    ("realistic", "cross_share", "truth"): (-0.6, 0.2),
    ("realistic", "within_share", "pseudo"): (-0.1, 0.55),
    ("realistic", "within_share", "truth"): (0.0, 0.6),
    ("realistic", "squared_norm", "truth"): (-0.6, 0.1),
    ("realistic", "trace", "truth"): (-0.75, 0.1),
}

# expected coverage of nominal 90% intervals, pooled the same way, as (floor,
# ceiling). the estimate plus two ses must clear the floor, and the estimate
# itself must stay under the ceiling
NOMINAL: Band = (0.88, 0.97)
# the base pool covers the squared norm and trace at 0.87 and 0.86 (se 0.02).
# the shortfall belongs to its 120 seeds' truths, not the estimator: the scale
# posterior's trace coverage on those seeds stays near 0.86 even with the true
# kernel, the true walk dispersions, and exactly gaussian scale observations,
# and reaches 0.91 (se 0.01) on 352 other seeds. a monte carlo of the first
# stage at a fixed truth matches the sandwich for sums over items and years
COVERAGE: dict[tuple[str, str, str], Band] = {}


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


WEIGHTED_SCENARIOS = [name for name in GAUSSIAN_SCENARIOS if SCENARIOS[name].weighted]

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
