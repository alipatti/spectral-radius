import numpy as np
import polars as pl
import pytest

from polarization.reporting import ADDITIVE

pytestmark = pytest.mark.slow

# largest tolerated mean error of the posterior median, in posterior sds
STANDARDIZED_BIAS = 0.25
NOMINAL = 0.9

ESTIMANDS = (
    "squared_norm",
    "trace",
    "concentration",
    "reinforcement",
    "between_share",
    "within_share",
    "cross_share",
    "trace_share",
    "alignment",
)


@pytest.mark.parametrize(
    ("parameter", "tolerance"),
    [("omega_bias", 0.016), ("psi_bias", 0.08 * (np.sqrt(1.05) - np.sqrt(0.7)))],
)
def test_posterior_mean_recovery(
    replications: pl.DataFrame, parameter: str, tolerance: float
) -> None:
    """Recover the Generating Walk Dispersion Across Replications."""
    errors = replications[parameter].to_numpy()
    assert abs(errors.mean()) < tolerance


@pytest.mark.parametrize("target", ["binary", "norm", "base"])
def test_interval_coverage(replications: pl.DataFrame, target: str) -> None:
    """Cover Simulated Truth With Approximately Nominal Frequency."""
    rates = replications[target].to_numpy()

    assert 0.80 <= rates.mean() <= 0.98


def recovery_summary(recovery: pl.DataFrame, estimand: str) -> dict[str, float]:
    """Summarize Bias and Coverage Over Replications With Monte Carlo SEs.

    Bias is a log ratio for scale estimands and a difference otherwise. Each
    statistic is averaged over a replication's years first, since errors in
    one replication move together, and the SEs are across replications. Years
    whose value normalization fixes are left out.
    """
    median, truth = pl.col("p50"), pl.col("truth")
    error = median - truth if estimand in ADDITIVE else (median / truth).log()
    per_replication = (
        recovery.filter(pl.col("estimand") == estimand, pl.col("p95") > pl.col("p05"))
        .group_by("seed")
        .agg(
            bias=error.mean(),
            standardized_bias=((median - truth) / pl.col("sd")).mean(),
            coverage=truth.is_between("p05", "p95").mean(),
        )
        .drop("seed")
    )
    means = per_replication.mean().row(0, named=True)
    errors = (per_replication.std() / np.sqrt(per_replication.height)).row(0)
    return means | {f"{name}_se": se for name, se in zip(means, errors, strict=True)}


# biases found over 200 replications of the independent design. at the
# population limit, the common within-group spread assumption accounts for
# about half the between share bias and a fifth of the alignment bias
KNOWN_BIAS = {
    "between_share": "Posterior Median Is Low by 0.33 SD (-4% of the Truth)",
    "alignment": "Posterior Median Is High by 0.33 SD (+0.009)",
}
CHECKED = [
    pytest.param(
        estimand,
        marks=pytest.mark.xfail(
            estimand in KNOWN_BIAS, reason=KNOWN_BIAS.get(estimand, "")
        ),
    )
    for estimand in ESTIMANDS
]


@pytest.mark.parametrize("estimand", CHECKED)
def test_estimand_bias(estimand_recovery: pl.DataFrame, estimand: str) -> None:
    """Keep Median Bias Under a Fraction of a Posterior SD Up to Monte Carlo Error."""
    summary = recovery_summary(estimand_recovery, estimand)
    excess = abs(summary["standardized_bias"]) - 2 * summary["standardized_bias_se"]
    assert excess < STANDARDIZED_BIAS


@pytest.mark.parametrize("estimand", ESTIMANDS)
def test_estimand_coverage(estimand_recovery: pl.DataFrame, estimand: str) -> None:
    """Cover the Truth at the Nominal Rate Up to Monte Carlo Error."""
    summary = recovery_summary(estimand_recovery, estimand)
    assert abs(summary["coverage"] - NOMINAL) < 3 * summary["coverage_se"]
