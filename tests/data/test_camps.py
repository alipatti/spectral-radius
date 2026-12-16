import numpy as np
import pytest
from scipy.special import ndtr

from polarization.data.simulated import SimulationConfig, Truth, draw_parameters
from polarization.data.simulated.camps import Latent
from polarization.estimators.correlations import _fit_batch
from polarization.estimators.measurement import MIN_CUTS, pad_to

YEARS = (1988, 2000, 2018)
ITEMS = {"a": 4, "b": 5, "c": 2, "d": 3}
LATENTS = {
    "copula": Latent((0.6, 0.6), normal_margins=True),
    "thinning": Latent((0.3, 0.8)),
    "sorting": Latent((0.3, 0.8), fixed_variance=False),
}


def _truth(latent: Latent) -> Truth:
    return draw_parameters(
        SimulationConfig(years=YEARS, items=ITEMS, seed=3, latent=latent)
    )


def _draws(truth: Truth, t: int, n: int = 400_000) -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, len(truth.items))) @ np.linalg.cholesky(truth.R[t]).T
    return truth.camps(x, t, rng)


def test_gaussian_latent_leaves_draws_and_stream() -> None:
    """Return Gaussian Draws Untouched Without Advancing the Generator."""
    truth = _truth(Latent())
    rng = np.random.default_rng(0)
    draws = np.ones((3, 4))
    state = rng.bit_generator.state
    assert truth.camps(draws, 1, rng) is draws
    assert rng.bit_generator.state == state
    np.testing.assert_allclose(
        truth.sigma,
        np.exp(truth.s / 2)[..., None] * truth.R * np.exp(truth.s / 2)[..., None, :],
    )


@pytest.mark.parametrize("name", LATENTS)
@pytest.mark.parametrize("t", [0, 2])
def test_covariance_matches_draws(name: str, t: int) -> None:
    """Match Each Year's Standardized Covariance to a Large Sample."""
    truth = _truth(LATENTS[name])
    sample = np.cov(_draws(truth, t).T)
    np.testing.assert_allclose(sample, truth.standardized_covariance[t], atol=0.01)


@pytest.mark.parametrize(("name", "grows"), [("thinning", False), ("sorting", True)])
def test_variance_path(name: str, grows: bool) -> None:
    """Hold Variances at One When the Spread Shrinks, and Grow Them Otherwise."""
    variances = np.diagonal(_truth(LATENTS[name]).standardized_covariance, 0, 1, 2)
    np.testing.assert_allclose(variances[0], 1)
    assert np.all(variances[-1] > 1) == grows
    assert np.allclose(variances[-1], 1) != grows


def test_normal_margins() -> None:
    """Keep Each Item's Margin Standard Normal Under the Copula Latent."""
    draws = _draws(_truth(LATENTS["copula"]), 2)
    shares = (draws[:, :, None] <= np.array([-1.0, 0.0, 1.0])).mean(axis=0)
    np.testing.assert_allclose(
        shares, np.broadcast_to(ndtr([-1.0, 0.0, 1.0]), shares.shape), atol=0.003
    )


def test_pseudo_correlation_matches_large_sample_fit() -> None:
    """Reach the Pairwise Gaussian Fit's Limit From a Large Sample's Tables."""
    truth = _truth(LATENTS["copula"])
    t = 2
    sd = np.exp(truth.s[t] / 2)
    cuts = [
        (truth.tau[item] - truth.mu[t, j]) / sd[j] for j, item in enumerate(truth.items)
    ]
    width = max(MIN_CUTS, *(len(c) for c in cuts))
    answers = np.column_stack(
        [
            np.searchsorted(c, column)
            for c, column in zip(cuts, _draws(truth, t).T, strict=True)
        ]
    )
    left, right = np.triu_indices(len(cuts), 1)
    tables = np.zeros((len(left), width + 1, width + 1))

    for k, (j, m) in enumerate(zip(left, right, strict=True)):
        np.add.at(tables[k], (answers[:, j], answers[:, m]), 1)

    padded = np.stack([pad_to(c, (width,), np.inf) for c in cuts])
    rho = _fit_batch(tables, padded[left], padded[right])
    np.testing.assert_allclose(rho, truth.pseudo_correlation[t][left, right], atol=0.01)
