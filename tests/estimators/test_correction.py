import numpy as np
import pytest

from polarization.estimators.correction import Estimate, corrected_draws, variance
from polarization.estimators.sampling import KernelFit

RHO = np.array([0.2, 0.3, -0.1])
FACTORS = np.array([[0.1, 0.2, 0.0], [-0.02, 0.01, 0.15], [0.05, -0.04, 0.02]])
REPLICATES = RHO + np.array([[0.05, -0.02, 0.01], [-0.03, 0.04, 0.02]])
COEFFICIENTS = np.array([0.5, 0.5])
SCALES = np.zeros((40000, 1))


def _squares(log_scales: np.ndarray, pairs: np.ndarray) -> dict[str, np.ndarray]:
    return {
        f"pair_{k}": np.exp(log_scales[..., 0]) * pairs[..., k] ** 2 for k in range(3)
    }


def _stack(draws: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([draws[f"pair_{k}"] for k in range(3)])


def test_bootstrap_removes_variance_from_squares() -> None:
    """Correct Squares by Their Sampling Variance With the Bootstrap's Spread."""
    estimate = Estimate(RHO, FACTORS, np.empty((0, 3)))
    draws = _stack(
        corrected_draws(_squares, SCALES, (estimate,), None, np.random.default_rng(1))
    )
    covariance = FACTORS.T @ FACTORS
    np.testing.assert_allclose(
        draws.mean(axis=0), RHO**2 - variance(FACTORS), atol=1e-3
    )
    np.testing.assert_allclose(
        np.cov(draws.T),
        2 * covariance**2 + 4 * np.outer(RHO, RHO) * covariance,
        atol=5e-4,
    )


def test_jackknife_shifts_by_its_bias() -> None:
    """Center Draws on the Plug-In Less the Jackknife Bias."""
    estimate = Estimate(RHO, FACTORS, REPLICATES)
    draws = _stack(
        corrected_draws(
            _squares, SCALES, (estimate,), COEFFICIENTS, np.random.default_rng(1)
        )
    )
    bias = COEFFICIENTS @ (REPLICATES**2 - RHO**2)
    np.testing.assert_allclose(draws.mean(axis=0), RHO**2 - bias)


def test_bias_is_averaged_over_scale_draws() -> None:
    """Shift Every Scale Draw by One Bias, Averaged Over the Scale Draws."""
    scales = np.log(np.repeat([[1.0], [3.0]], 1000, axis=0))
    estimate = Estimate(RHO, FACTORS, REPLICATES)
    draws = _stack(
        corrected_draws(
            _squares, scales, (estimate,), COEFFICIENTS, np.random.default_rng(1)
        )
    )
    bias = 2 * COEFFICIENTS @ (REPLICATES**2 - RHO**2)
    np.testing.assert_allclose(draws.mean(axis=0), 2 * RHO**2 - bias)


def test_shared_multipliers_perturb_estimates_jointly() -> None:
    """Perturb Estimates on Shared Rows With Their Joint Covariance."""
    other = Estimate(np.zeros(1), np.array([[0.3], [-0.1], [0.0]]), np.empty((0, 1)))
    estimate = Estimate(RHO, FACTORS, np.empty((0, 3)))
    multipliers = np.random.default_rng(3).standard_normal((100000, 3))
    joint = np.hstack((estimate.perturb(multipliers), other.perturb(multipliers)))
    stacked = np.hstack((FACTORS, other.influences))
    np.testing.assert_allclose(np.cov(joint.T), stacked.T @ stacked, atol=1e-3)


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
def test_nan_evaluations_raise() -> None:
    """Refuse to Correct a Statistic With NaN Evaluations."""

    def statistic(log_scales: np.ndarray, pairs: np.ndarray) -> dict[str, np.ndarray]:
        return {"root": np.sqrt(pairs[..., 2]) + 0 * log_scales[..., 0]}

    estimate = Estimate(RHO, FACTORS, np.empty((0, 3)))

    with pytest.raises(ValueError, match="Evaluations of 'root' Are NaN"):
        corrected_draws(
            statistic, SCALES[:10], (estimate,), None, np.random.default_rng(0)
        )


@pytest.mark.parametrize(
    ("replicates", "coefficients", "bias"),
    [
        (np.empty((0, 3)), None, variance(FACTORS)),
        (REPLICATES, COEFFICIENTS, COEFFICIENTS @ (REPLICATES**2 - RHO**2)),
    ],
)
def test_kernel_correction(
    replicates: np.ndarray, coefficients: np.ndarray | None, bias: np.ndarray
) -> None:
    """Correct Squared Correlations Off the Unit Diagonal Under Either Correction."""
    a, b = np.triu_indices(3, 1)
    corrected = KernelFit(a, b, RHO, FACTORS, 3, replicates, coefficients).corrected
    np.testing.assert_allclose(corrected[a, b], RHO**2 - bias)
    np.testing.assert_array_equal(corrected, corrected.T)
    np.testing.assert_array_equal(corrected.diagonal(), 1)
