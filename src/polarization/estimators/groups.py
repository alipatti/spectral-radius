"""Estimate Standardized Group Means for the Between-Within Decomposition.

For each year and item, respondents in group g have latent opinion with mean
d_g and a common spread s, in units of the year's latent standard deviation:

    P(x <= k | g) = Phi((kappa_k - d_g) / s),

where kappa are the year's standardized cuts from the first stage. The group
means are centered (sum_g p_g d_g = 0) and the mixture has unit variance
(s^2 + sum_g p_g d_g^2 = 1), which identifies them for binary items too.

The between covariance in standardized units is sum_g p_g d_g d_g'. Sampling
noise inflates it, and reporting corrects that bias as it does for squared
correlations. The influence of the means includes the noise in the estimated
cuts and group shares, so the means and shares share multiplier rows with the
year's pair correlations.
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
from polarization.estimands import group_covariance
from polarization.estimators.correction import Estimate
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.sampling import CutProjection
from polarization.estimators.thresholds import ItemFit

MISSING = "Missing"

# stands in for infinite cuts so derivatives stay finite
BOUND = 40.0

# groups smaller than this in any year are fit and reported but left out of
# the between covariance in every year, since a few respondents give unstable
# means, and a group that enters only in some years would shift the trend
MIN_RESPONDENTS = 50


class SeparatedGroupError(ValueError):
    """An Included Group Answers an Item in One Category, So Its Mean Is Unbounded."""


@dataclass(frozen=True)
class GroupFit:
    """Store One Year's Group Shares and Standardized Means With Their Influences.

    Influence rows line up with the year's `KernelFit`, and replicates with
    its jackknife refits.
    """

    year: int
    groups: tuple[str, ...]
    shares: np.ndarray
    respondents: np.ndarray
    included: np.ndarray
    means: np.ndarray
    influences: np.ndarray
    share_influences: np.ndarray
    replicate_shares: np.ndarray
    replicate_means: np.ndarray

    @cached_property
    def covariance(self) -> np.ndarray:
        """Joint Sampling Covariance of the Means, Shaped (G, q, G, q)."""
        shape = self.means.shape
        return (self.influences.T @ self.influences).reshape(*shape, *shape)

    @property
    def estimates(self) -> tuple[Estimate, Estimate]:
        """Shares and Means for the Plug-In Between Covariance."""
        return (
            Estimate(self.shares, self.share_influences, self.replicate_shares),
            Estimate(self.means, self.influences, self.replicate_means),
        )

    def between(self, shares: np.ndarray, means: np.ndarray) -> np.ndarray:
        """Plug-In Between Covariance sum_g p_g d_g d_g' in Standardized Units.

        Groups left out of the between covariance get zero weight.
        """
        return group_covariance(np.where(self.included, shares, 0), means)


# each cut's fits, one per year
type GroupFits = dict[str, tuple[GroupFit, ...]]


def _basis(shares: Array | np.ndarray, reference: Array | int) -> Array:
    """Map Free Means to Centered Means, Solving for the Reference Group."""
    free = jnp.arange(len(shares) - 1)
    free = free + (free >= reference)
    basis = jnp.zeros((len(shares), len(free))).at[free, jnp.arange(len(free))].set(1)
    return basis.at[reference].set(-shares[free] / shares[reference])


def _means(
    free: Array | np.ndarray, shares: Array | np.ndarray, reference: Array | int
) -> Array:
    return _basis(shares, reference) @ free


def _cell_logp(free: Array, cuts: Array, shares: Array, reference: Array) -> Array:
    """Log Mass of Each Group-Category Cell."""
    means = _means(free, shares, reference)
    spread = jnp.sqrt(1 - shares @ means**2)
    bounds = jnp.concatenate([jnp.array([-BOUND]), cuts, jnp.array([BOUND])])
    cdf = norm.cdf((bounds[None, :] - means[:, None]) / spread)
    return jnp.log(jnp.clip(jnp.diff(cdf, axis=1), 1e-300))


@jax.jit
def _loss(free: Array, cuts: Array, shares: Array, reference: Array, counts: Array):
    return -jnp.sum(counts * _cell_logp(free, cuts, shares, reference))


_gradient = jax.jit(jax.grad(_loss))
_hessian = jax.jit(jax.hessian(_loss))
_mixed = jax.jit(jax.jacobian(_gradient, argnums=(1, 2)))
_scores = jax.jit(jax.jacobian(_cell_logp))
_means_by_shares = jax.jit(jax.jacobian(_means, argnums=1))


@dataclass(frozen=True)
class ItemMeans:
    """One Item-Year's Centered Group Means and Their Linearization."""

    means: np.ndarray
    cells: np.ndarray
    """Influence of a respondent's (group, category) cell, shaped (G, K, G)."""
    cuts: np.ndarray
    """Derivative of the means in the cuts, shaped (G, K - 1)."""
    shares: np.ndarray
    """Derivative of the means in the group shares, shaped (G, G)."""


def fit_item_means(
    cuts: np.ndarray,
    counts: np.ndarray,
    shares: np.ndarray,
    start: np.ndarray | None = None,
) -> ItemMeans:
    """Fit Centered Group Means for One Item-Year, Starting From `start` If Given.

    Cuts beyond the bound, such as the infinite cuts of unobserved categories,
    have no influence on the means.
    """
    reference = int(np.argmax(shares))
    finite = np.abs(cuts) < BOUND
    cuts = np.clip(cuts, -BOUND, BOUND)
    arguments = (cuts, shares, reference, counts)
    free = np.ones(len(shares), dtype=bool)
    free[reference] = False
    result = minimize(
        lambda x: float(_loss(x, *arguments)),
        np.zeros(len(shares) - 1) if start is None else start[free],
        jac=lambda x: np.asarray(_gradient(x, *arguments)),
        hess=lambda x: np.asarray(_hessian(x, *arguments)),
        method="trust-exact",
    )
    solution = result.x
    inverse = np.linalg.inv(np.asarray(_hessian(solution, *arguments)))
    basis = np.asarray(_basis(shares, reference))
    scores = np.asarray(_scores(solution, cuts, shares, reference))
    by_cuts, by_shares = (np.asarray(x) for x in _mixed(solution, *arguments))
    return ItemMeans(
        basis @ solution,
        np.einsum("gkp,qp->gkq", scores, inverse) @ basis.T,
        -basis @ inverse @ by_cuts * finite,
        np.asarray(_means_by_shares(solution, shares, reference))
        - basis @ inverse @ by_shares,
    )


def _labels(survey: Survey, grouping: str, design: SurveyYear) -> pl.Series:
    """Align One Year's Group Labels With the Design's Respondent Order."""
    return (
        survey.groups.filter(
            pl.col("grouping") == grouping, pl.col("year") == design.year
        )
        .sort("respondent_id")["group"]
        .fill_null(MISSING)
    )


def _fit_means(
    design: SurveyYear,
    thresholds: dict[str, ItemFit],
    index: np.ndarray,
    included: np.ndarray,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, list[ItemMeans]]:
    """Fit Shares and Every Item's Means at the Design's Weights."""
    weights = design.weights
    n_groups = len(included)
    shares = np.bincount(index, weights, n_groups) / weights.sum()
    fits = []

    for j, item in enumerate(design.items):
        answers = design.answers[j]
        answered = answers >= 0
        counts = np.zeros((n_groups, design.categories[j]))
        np.add.at(counts, (index[answered], answers[answered]), weights[answered])

        if ((counts[included] > 0).sum(axis=1) == 1).any():
            raise SeparatedGroupError(
                f"An Included Group Answers {item!r} in One Category in {design.year}"
            )

        fit = thresholds[item]
        cuts = fit.a[np.flatnonzero(fit.years == design.year)[0]]
        fits.append(
            fit_item_means(cuts, counts, shares, None if start is None else start[:, j])
        )

    return shares, fits


def _influences(
    design: SurveyYear,
    projection: CutProjection,
    index: np.ndarray,
    shares: np.ndarray,
    fits: list[ItemMeans],
) -> tuple[np.ndarray, np.ndarray]:
    """Combine Cell, Share, and Cut Influences on the Shares and Means.

    Returns influence rows for the shares, shaped (rows, G), and for the means,
    shaped (rows, G q) in the means' row-major order.
    """
    n_groups, n_items = len(shares), len(fits)

    members = np.eye(n_groups)[index]
    share_scores = (members - shares) / design.weights.sum()
    share_totals = design.cluster_totals(share_scores)
    scores = np.zeros((len(index), n_groups, n_items))
    by_cuts = np.zeros((projection.offsets[-1], n_groups, n_items))

    for j, fit in enumerate(fits):
        answers = design.answers[j]
        answered = answers >= 0
        scores[answered, :, j] = fit.cells[index[answered], answers[answered]]
        scores[:, :, j] += share_scores @ fit.shares.T
        by_cuts[projection.offsets[j] : projection.offsets[j + 1], :, j] = fit.cuts.T

    totals = design.cluster_totals(scores.reshape(len(index), -1))
    return (
        projection.rows(share_totals, np.zeros((projection.offsets[-1], n_groups))),
        projection.rows(totals, by_cuts.reshape(len(by_cuts), -1)),
    )


def fit_year_groups(
    survey: Survey,
    design: SurveyYear,
    stage: FirstStage,
    grouping: str,
    included: frozenset[str],
) -> GroupFit:
    """Fit Every Item's Group Means in One Year, and Refit Them per Replicate."""
    labels = _labels(survey, grouping, design)
    order = [*CUTS[grouping].categories, MISSING]
    groups = tuple(g for g in order if g in set(labels))
    index = np.array([groups.index(g) for g in labels])
    kept = np.array([g in included for g in groups])
    shares, fits = _fit_means(design, stage.thresholds, index, kept)
    means = np.column_stack([fit.means for fit in fits])
    t = int(np.flatnonzero(stage.years == design.year)[0])
    share_influences, influences = _influences(
        design, stage.projections[t], index, shares, fits
    )
    replicates = [
        _fit_means(design.reweighted(factors), thresholds, index, kept, means)
        for factors, thresholds in zip(
            stage.replicates.factors[t] if stage.replicates else (),
            stage.replicate_thresholds,
            strict=True,
        )
    ]
    return GroupFit(
        design.year,
        groups,
        shares,
        np.bincount(index, minlength=len(groups)),
        kept,
        means,
        influences,
        share_influences,
        np.array([s for s, _ in replicates]).reshape(-1, len(groups)),
        np.array(
            [np.column_stack([fit.means for fit in f]) for _, f in replicates]
        ).reshape(-1, *means.shape),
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
