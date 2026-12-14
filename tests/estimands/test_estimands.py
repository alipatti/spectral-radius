import numpy as np

from polarization.estimands import estimands


def test_functionals_factor_dense_norm() -> None:
    """Recover the Dense Covariance Norm and Its Factors for Each Draw."""
    rng = np.random.default_rng(41)
    log_scales = rng.normal(size=(30, 2, 3))
    correlations = np.array([[1, 0.8, -0.4], [0.8, 1, 0.1], [-0.4, 0.1, 1]])
    correlations = np.stack((correlations, np.eye(3)))
    scales = np.exp(log_scales / 2)
    covariance = scales[..., :, None] * correlations * scales[..., None, :]
    result = estimands(log_scales, correlations**2)
    assert np.allclose(result.trace, np.trace(covariance, axis1=-2, axis2=-1))
    assert np.allclose(
        result.concentration,
        np.trace(correlations @ correlations, axis1=-2, axis2=-1) / 9,
    )
    assert np.allclose(
        result.squared_norm, np.linalg.norm(covariance, axis=(-2, -1)) ** 2
    )
    assert np.allclose(
        result.squared_norm,
        result.trace**2 * result.concentration * result.reinforcement,
    )
