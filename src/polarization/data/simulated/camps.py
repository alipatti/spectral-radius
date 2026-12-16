"""Split Opinion Into Two Camps to Break the Gaussian Latent.

Standardized opinions are v = S_t x + a_t c d, with x ~ N(0, R_t), a camp sign
c = +-1 shared by all items, camp loadings d_j = +-1 on the side of each item's
party loading, and S_t = diag(sqrt(1 - b_t^2)). Each margin is an equal mixture
of N(+-a_t, 1 - b_t^2), which is bimodal once a_t > 1 / sqrt(2).

Camps reach every item because the copula misfit in the GSS does. Camps along
the party direction alone leave most pairs gaussian, and no separation brings
their median RMSEA near the GSS's 0.03.
"""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri

from polarization.estimators.correlations import _fit_batch
from polarization.estimators.measurement import MIN_CUTS, pad_to, pair_logp

type FloatArray = NDArray[np.float64]

# probabilists' gauss-hermite nodes for expectations over a bivariate normal
HERMITE_NODES, HERMITE_WEIGHTS = np.polynomial.hermite_e.hermegauss(48)
HERMITE_WEIGHTS = HERMITE_WEIGHTS / HERMITE_WEIGHTS.sum()

# scales exact cell shares into counts for the population polychoric fit
POPULATION = 1e6


@dataclass(frozen=True)
class Latent:
    """Choose How Far the Latent Departs From a Gaussian, Year by Year."""

    separation: tuple[float, float] = (0.0, 0.0)
    """Camp separation a_t in the first and last year, linear in calendar time
    between them. Zero in both years keeps the latent Gaussian."""
    fixed_variance: bool = True
    """Shrink the spread as the camps separate (b_t = a_t), so variances stay
    one, or hold the first year's spread (b_t = a_1), so variances grow."""
    normal_margins: bool = False
    """Map each item back to a normal margin, so only the dependence departs
    from the Gaussian."""

    def __post_init__(self) -> None:
        if not all(0 <= a < 1 for a in self.separation):
            raise ValueError("Camp Separation Must Be in [0, 1)")

    @property
    def gaussian(self) -> bool:
        return not any(self.separation)

    def separations(self, years: tuple[int, ...]) -> FloatArray:
        """Interpolate the Camp Separation Over Calendar Years."""
        first, last = self.separation
        span = years[-1] - years[0]
        return first + (last - first) * np.subtract(years, years[0]) / (span or 1)

    def spreads(self, years: tuple[int, ...], loadings: FloatArray) -> FloatArray:
        """Within-Camp Standard Deviations by Year and Item."""
        separation = self.separations(years)
        shrink = (
            separation
            if self.fixed_variance
            else np.full_like(separation, separation[0])
        )
        return np.sqrt(1 - np.square(shrink[:, None] * loadings))


def mixture_cdf(
    v: FloatArray, means: FloatArray | float, spread: FloatArray | float
) -> FloatArray:
    """CDF of the Equal Mixture of N(+-means, spread^2)."""
    return (ndtr((v - means) / spread) + ndtr((v + means) / spread)) / 2


def normal_scores(
    v: FloatArray, means: FloatArray | float, spread: FloatArray | float
) -> FloatArray:
    """Map Mixture Draws to Standard Normal Margins Without Losing the Upper Tail."""
    lower = mixture_cdf(v, means, spread)
    upper = mixture_cdf(-v, means, spread)
    return np.where(lower < 0.5, ndtri(lower), -ndtri(upper))


def _mixture_quantile(
    p: FloatArray, means: FloatArray, spread: FloatArray
) -> FloatArray:
    """Invert the Mixture CDF by Bisection, Keeping Infinite Cuts Infinite."""
    low, high = np.full_like(p, -20.0), np.full_like(p, 20.0)

    for _ in range(80):
        middle = (low + high) / 2
        below = mixture_cdf(middle, means, spread) < p
        low, high = np.where(below, middle, low), np.where(below, high, middle)

    return np.where(p <= 0, -np.inf, np.where(p >= 1, np.inf, (low + high) / 2))


def score_correlation(
    R: FloatArray, separation: float, spread: FloatArray, loadings: FloatArray
) -> FloatArray:
    """Correlation of the Normal Scores of One Year's Camp Mixture."""
    x, y = np.meshgrid(HERMITE_NODES, HERMITE_NODES, indexing="ij")
    weights = np.outer(HERMITE_WEIGHTS, HERMITE_WEIGHTS)
    means = separation * loadings
    r = R[..., None, None]
    s_j, s_k = spread[:, None, None, None], spread[None, :, None, None]
    m_j, m_k = means[:, None, None, None], means[None, :, None, None]
    moment = 0.0

    for sign in (-1.0, 1.0):
        v_j = sign * m_j + s_j * x
        v_k = sign * m_k + s_k * (r * x + np.sqrt(1 - r * r) * y)
        scores = normal_scores(v_j, m_j, s_j) * normal_scores(v_k, m_k, s_k)
        moment = moment + (scores * weights).sum(axis=(-2, -1)) / 2

    np.fill_diagonal(moment, 1.0)
    return moment


def standardized_covariance(
    latent: Latent,
    R: FloatArray,
    separation: float,
    spread: FloatArray,
    loadings: FloatArray,
) -> FloatArray:
    """Covariance of One Year's Opinions Before Scaling.

    Under normal margins this is the correlation of the normal scores.
    """
    if latent.normal_margins and not latent.gaussian:
        return score_correlation(R, separation, spread, loadings)

    return spread[:, None] * R * spread[None, :] + separation**2 * np.outer(
        loadings, loadings
    )


def polychoric_limit(
    R: FloatArray,
    separation: float,
    spread: FloatArray,
    loadings: FloatArray,
    cuts: list[FloatArray],
) -> FloatArray:
    """Correlations a Gaussian Fit Reaches From One Year's Exact Cell Shares.

    `cuts` are the standardized cuts on the normal-score scale, which the first
    stage recovers exactly because the margins are normal.
    """
    q = len(cuts)
    width = max(MIN_CUTS, *(len(c) for c in cuts))
    means = separation * loadings
    scored = np.stack([pad_to(c, (width,), np.inf) for c in cuts])
    raw = _mixture_quantile(ndtr(scored), means[:, None], spread[:, None])
    left, right = np.triu_indices(q, 1)
    masses = 0.0

    for sign in (-1.0, 1.0):
        standardized = (raw - sign * means[:, None]) / spread[:, None]
        logp = pair_logp(
            *map(
                jnp.asarray, (R[left, right], standardized[left], standardized[right])
            ),
            True,
        )
        masses = masses + np.exp(np.asarray(logp)) / 2

    rho = _fit_batch(POPULATION * masses, scored[left], scored[right])
    result = np.eye(q)
    result[left, right] = result[right, left] = rho
    return result
