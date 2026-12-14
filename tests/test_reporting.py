import numpy as np
import pytest

from polarization.estimands import estimands
from polarization.estimators.walk import HyperparameterPosterior
from polarization.reporting import hyperparameter_summary, yearly_quantiles


def test_weighted_hyperparameter_summaries() -> None:
    """Report Means, Spreads, and Quantiles on the Natural Scale."""
    values = np.array([[2, 9], [6, 3], [10, 15]])
    posterior = HyperparameterPosterior(np.log(values), np.array([0.25, 0.75, 0.0]))
    result = hyperparameter_summary(posterior)
    assert result["parameter"].to_list() == ["omega", "psi"]
    np.testing.assert_allclose(
        result.drop("parameter", "ess"),
        [[5, np.sqrt(3), 2, 6, 6], [4.5, np.sqrt(6.75), 3, 3, 9]],
    )
    assert posterior.ess == pytest.approx(1.6)


def test_yearly_quantiles_pool_unequal_batches() -> None:
    """Pool All Draws Before Taking Quantiles."""
    paths = np.log([[1.0], [3.0], [8.0]])
    kernels = np.ones((3, 1, 1))
    table = yearly_quantiles(
        2000,
        [
            estimands(paths[:1], kernels[:1]),
            estimands(paths[1:], kernels[1:]),
        ],
    )
    np.testing.assert_allclose(
        table.filter(estimand="trace").select("p05", "p50", "p95"), [[1.2, 3.0, 7.5]]
    )
