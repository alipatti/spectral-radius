import numpy as np
import polars as pl
import pytest

pytestmark = pytest.mark.slow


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
