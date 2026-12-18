import numpy as np
import pytest

from polarization.estimators.correction import (
    Correction,
    Estimate,
    corrected_draws,
    variance,
)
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
        corrected_draws(
            _squares, SCALES, (estimate,), np.random.default_rng(1), "bootstrap"
        )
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
            _squares,
            SCALES,
            (estimate,),
            np.random.default_rng(1),
            "jackknife",
            COEFFICIENTS,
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
            _squares,
            scales,
            (estimate,),
            np.random.default_rng(1),
            "jackknife",
            COEFFICIENTS,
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
        corrected_draws(statistic, SCALES[:10], (estimate,), np.random.default_rng(0))


@pytest.mark.parametrize(
    ("correction", "replicates", "coefficients", "bias"),
    [
        ("iterated", np.empty((0, 3)), None, variance(FACTORS)),
        ("bootstrap", np.empty((0, 3)), None, variance(FACTORS)),
        ("none", np.empty((0, 3)), None, np.zeros(3)),
        (
            "jackknife",
            REPLICATES,
            COEFFICIENTS,
            COEFFICIENTS @ (REPLICATES**2 - RHO**2),
        ),
    ],
)
def test_kernel_correction(
    correction: Correction,
    replicates: np.ndarray,
    coefficients: np.ndarray | None,
    bias: np.ndarray,
) -> None:
    """Correct Squared Correlations Off the Unit Diagonal Under Each Correction."""
    a, b = np.triu_indices(3, 1)
    kernel = KernelFit(
        a,
        b,
        RHO,
        FACTORS,
        ("a", "b", "c"),
        replicates,
        coefficients,
    )
    corrected = kernel.corrected(correction)
    np.testing.assert_allclose(corrected[a, b], RHO**2 - bias)
    np.testing.assert_array_equal(corrected, corrected.T)
    np.testing.assert_array_equal(corrected.diagonal(), 1)


# equally weighted points whose moments match a standard normal's through
# order five, in each of two independent coordinates
_POINTS = np.array([np.sqrt(3), -np.sqrt(3), 0, 0, 0, 0])
GAUSSIAN = np.stack(np.meshgrid(_POINTS, _POINTS), axis=-1).reshape(-1, 2)
TRUTH = np.array([0.0, 0.4])
SD = np.array([0.3, 0.2])
V = SD**2


class GaussianMoments(np.random.Generator):
    """Draw Multipliers as Points That Match the Gaussian's Low Moments Exactly."""

    def standard_normal(self, *args, **kwargs) -> np.ndarray:  # ty: ignore[incompatible-method-override]
        return GAUSSIAN


def _quartics(
    log_scales: np.ndarray, d: np.ndarray, e: np.ndarray
) -> dict[str, np.ndarray]:
    return {"d4": d[..., 0] ** 4, "d2e2": d[..., 0] ** 2 * e[..., 0] ** 2}


def _expected_estimate(correction: Correction) -> dict[str, float]:
    """Average the Corrected Estimate Over Gaussian Estimation Error Exactly."""
    rng = GaussianMoments(np.random.PCG64(0))
    totals = {"d4": 0.0, "d2e2": 0.0}

    for error in GAUSSIAN:
        estimate = TRUTH + SD * error
        estimates = [
            Estimate(estimate[k : k + 1], np.diag(SD)[:, k : k + 1], np.empty((0, 1)))
            for k in range(2)
        ]
        draws = corrected_draws(
            _quartics, np.zeros((len(GAUSSIAN), 1)), estimates, rng, correction
        )

        for name, value in draws.items():
            totals[name] += value.mean() / len(GAUSSIAN)

    return totals


@pytest.mark.parametrize(
    ("correction", "bias"),
    [
        ("iterated", {"d4": 0.0, "d2e2": 0.0}),
        ("bootstrap", {"d4": -6 * V[0] ** 2, "d2e2": -2 * V[0] * V[1]}),
        (
            "none",
            {
                "d4": 6 * TRUTH[0] ** 2 * V[0] + 3 * V[0] ** 2,
                "d2e2": V[0] * TRUTH[1] ** 2 + V[1] * TRUTH[0] ** 2 + V[0] * V[1],
            },
        ),
    ],
)
def test_quartic_bias(correction: Correction, bias: dict[str, float]) -> None:
    """Remove Quartic Bias Exactly Only With the Iterated Bootstrap."""
    truth = {"d4": TRUTH[0] ** 4, "d2e2": TRUTH[0] ** 2 * TRUTH[1] ** 2}
    expected = _expected_estimate(correction)

    for name, value in truth.items():
        np.testing.assert_allclose(expected[name], value + bias[name], atol=1e-12)
