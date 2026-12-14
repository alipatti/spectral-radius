import numpy as np
import polars as pl
import pytest

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    ("parameter", "tolerance"),
    # express the original upper tolerance for eta in psi units at the generating omega
    [("omega_bias", 0.016), ("psi_bias", 0.08 * (np.sqrt(1.05) - np.sqrt(0.7)))],
)
def test_posterior_mean_recovery(
    replications: pl.DataFrame, parameter: str, tolerance: float
) -> None:
    """Recover the Generating Walk Dispersion Across Replications."""
    errors = replications[parameter].to_numpy()
    print(
        f"{parameter} n={len(errors)} bias={errors.mean():.6f} sd={errors.std(ddof=1):.6f}"
    )
    assert abs(errors.mean()) < tolerance


@pytest.mark.parametrize("target", ["binary", "norm", "base"])
def test_interval_coverage(replications: pl.DataFrame, target: str) -> None:
    """Cover Simulated Truth With Approximately Nominal Frequency."""
    rates = replications[target].to_numpy()
    print(
        f"{target} n={len(rates)} coverage={rates.mean():.6f} mcse={rates.std(ddof=1) / np.sqrt(len(rates)):.6f}"
    )

    assert 0.80 <= rates.mean() <= 0.98
