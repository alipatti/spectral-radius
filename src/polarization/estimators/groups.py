"""Estimate Standardized Group Means for the Between-Within Decomposition.

For each year and item, respondents in group g have latent opinion with mean
d_g and a common spread s, in units of the year's latent standard deviation:

    P(x <= k | g) = Phi((kappa_k - d_g) / s),

where kappa are the year's standardized cuts from the first stage. The group
means are centered (sum_g p_g d_g = 0) and the mixture has unit variance
(s^2 + sum_g p_g d_g^2 = 1), which identifies them for binary items too.

The between covariance in standardized units is sum_g p_g d_g d_g'. Sampling
noise in the means inflates it, so `GroupFit` subtracts the design-based
sampling covariance of the means, as `KernelFit` does for squared correlations.
The cuts and group shares are treated as known.
"""

from dataclasses import dataclass
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl
from jax import Array
from jax.scipy.stats import norm
from scipy.optimize import minimize

from polarization.data.design import SurveyYear, prepare_years
from polarization.data.groups import CUTS
from polarization.data.survey import Survey
from polarization.estimators.first_stage import FirstStage

MISSING = "Missing"

# stands in for infinite cuts so derivatives stay finite
BOUND = 40.0

# groups smaller than this in any year are fit and reported but left out of
# the between covariance in every year, since a few respondents give unstable
# means, and a group that enters only in some years would shift the trend
MIN_RESPONDENTS = 50


@dataclass(frozen=True)
class GroupFit:
    """Store One Year's Group Shares, Standardized Means, and Cluster Influences."""

    year: int
    groups: tuple[str, ...]
    shares: np.ndarray
    respondents: np.ndarray
    included: np.ndarray
    means: np.ndarray
    influences: np.ndarray

    @cached_property
    def weights(self) -> np.ndarray:
        """Group Shares, Zeroed for Groups Left Out of the Between Covariance."""
        return np.where(self.included, self.shares, 0)

    @cached_property
    def covariance(self) -> np.ndarray:
        """Joint Sampling Covariance of the Means, Shaped (G, q, G, q)."""
        shape = self.means.shape
        return (self.influences.T @ self.influences).reshape(*shape, *shape)

    @cached_property
    def noise(self) -> np.ndarray:
        """Expected Inflation of the Plug-In Between Covariance."""
        own = np.einsum("gjgk->gjk", self.covariance)
        return np.einsum("g,gjk->jk", self.weights, own)

    @property
    def between(self) -> np.ndarray:
        """Bias-Corrected Between Covariance in Standardized Units."""
        return self.plug_in(self.means) - self.noise

    def plug_in(self, means: np.ndarray) -> np.ndarray:
        return np.einsum("g,...gj,...gk->...jk", self.weights, means, means)

    @cached_property
    def between_variance(self) -> np.ndarray:
        """Delta-Method Sampling Variance of Each Between Entry."""
        p, d, v = self.weights, self.means, self.covariance
        terms = (
            ("gk,hk,gjhj", "gk,hj,gjhk"),
            ("gj,hk,gkhj", "gj,hj,gkhk"),
        )
        return sum(
            np.einsum(f"g,h,{term}->jk", p, p, d, d, v)
            for pair in terms
            for term in pair
        )

    def draw(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw Between Covariances Whose Spread Matches the Corrected Estimate's.

        Each draw perturbs the means by multiplier draws of the cluster scores,
        so subtracting twice the noise centers the draws on `between`.
        """
        delta = rng.standard_normal((size, len(self.influences))) @ self.influences
        means = self.means + delta.reshape(size, *self.means.shape)
        return self.plug_in(means) - 2 * self.noise


def _basis(shares: np.ndarray) -> np.ndarray:
    """Map Free Means to Centered Means, Solving for the Largest Group."""
    reference = int(np.argmax(shares))
    free = [g for g in range(len(shares)) if g != reference]
    basis = np.zeros((len(shares), len(free)))
    basis[free, np.arange(len(free))] = 1
    basis[reference] = -shares[free] / shares[reference]
    return basis


def _cell_logp(free: Array, cuts: Array, shares: Array, basis: Array) -> Array:
    """Log Mass of Each Group-Category Cell."""
    means = basis @ free
    spread = jnp.sqrt(1 - shares @ means**2)
    bounds = jnp.concatenate([jnp.array([-BOUND]), cuts, jnp.array([BOUND])])
    cdf = norm.cdf((bounds[None, :] - means[:, None]) / spread)
    return jnp.log(jnp.clip(jnp.diff(cdf, axis=1), 1e-300))


@jax.jit
def _loss(free: Array, cuts: Array, shares: Array, basis: Array, counts: Array):
    return -jnp.sum(counts * _cell_logp(free, cuts, shares, basis))


_gradient = jax.jit(jax.grad(_loss))
_hessian = jax.jit(jax.hessian(_loss))
_scores = jax.jit(jax.jacobian(_cell_logp))


def fit_item_means(
    cuts: np.ndarray,
    counts: np.ndarray,
    shares: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit Centered Group Means for One Item-Year.

    Returns the means and the map from a respondent's (group, category) cell to
    their influence on the means, shaped (G, K, G).
    """
    basis = _basis(shares)
    cuts = np.clip(cuts, -BOUND, BOUND)
    arguments = (cuts, shares, basis, counts)
    result = minimize(
        lambda x: float(_loss(x, *arguments)),
        np.zeros(basis.shape[1]),
        jac=lambda x: np.asarray(_gradient(x, *arguments)),
        hess=lambda x: np.asarray(_hessian(x, *arguments)),
        method="trust-exact",
    )
    free = result.x
    information = np.asarray(_hessian(free, *arguments))
    scores = np.asarray(_scores(free, cuts, shares, basis))
    influence = np.einsum("gkp,qp->gkq", scores, np.linalg.inv(information))
    return basis @ free, influence @ basis.T


def _labels(survey: Survey, grouping: str, design: SurveyYear) -> pl.Series:
    """Align One Year's Group Labels With the Design's Respondent Order."""
    return (
        survey.groups.filter(
            pl.col("grouping") == grouping, pl.col("year") == design.year
        )
        .sort("respondent_id")["group"]
        .fill_null(MISSING)
    )


def fit_year_groups(
    survey: Survey,
    design: SurveyYear,
    stage: FirstStage,
    grouping: str,
    included: frozenset[str],
) -> GroupFit:
    """Fit Every Item's Group Means in One Year With Joint Cluster Influences."""
    labels = _labels(survey, grouping, design)
    order = [*CUTS[grouping].categories, MISSING]
    groups = tuple(g for g in order if g in set(labels))
    index = np.array([groups.index(g) for g in labels])
    weights = design.weights
    shares = np.bincount(index, weights, len(groups)) / weights.sum()
    respondents = np.bincount(index, minlength=len(groups))

    means = np.zeros((len(groups), len(design.items)))
    scores = np.zeros((len(weights), len(groups), len(design.items)))

    for j, item in enumerate(design.items):
        answers = design.answers[j]
        answered = answers >= 0
        counts = np.zeros((len(groups), design.categories[j]))
        np.add.at(counts, (index[answered], answers[answered]), weights[answered])
        fit = stage.thresholds[item]
        cuts = fit.a[np.flatnonzero(fit.years == design.year)[0]]
        means[:, j], influence = fit_item_means(cuts, counts, shares)
        scores[answered, :, j] = influence[index[answered], answers[answered]]

    totals = design.cluster_totals(scores.reshape(len(weights), -1))
    return GroupFit(
        design.year,
        groups,
        shares,
        respondents,
        np.array([g in included for g in groups]),
        means,
        totals,
    )


def fit_groups(
    survey: Survey,
    stage: FirstStage,
    grouping: str,
) -> tuple[GroupFit, ...]:
    """Fit Group Means for Every Year of a Prepared Survey."""
    if grouping not in survey.groupings:
        raise ValueError(f"Survey Has No {grouping!r} Cut")

    sizes = (
        survey.groups.filter(grouping=grouping)
        .group_by("year", pl.col("group").fill_null(MISSING))
        .len()
    )
    years = sizes["year"].n_unique()
    included = frozenset(
        sizes.filter(pl.col("len") >= MIN_RESPONDENTS)
        .group_by("group")
        .len()
        .filter(pl.col("len") == years)["group"]
    )
    return tuple(
        fit_year_groups(survey, design, stage, grouping, included)
        for design in prepare_years(survey)
    )
