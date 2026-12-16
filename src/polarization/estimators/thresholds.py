from collections.abc import Collection
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, ndtri

from polarization.data.design import SurveyYear
from polarization.estimators.measurement import (
    Link,
    configure_cache,
    empirical_influence,
    fit_item_parameters,
    inverse_margin,
    item_system,
)


@dataclass(frozen=True)
class CutInfluence:
    """Map Source Cluster Scores to One Item-Year's Fitted Cuts."""

    rows: slice
    scores: np.ndarray
    jacobian: np.ndarray


@dataclass(frozen=True)
class ItemFit:
    """Retain the Reduced Support and Parameters of an Invariant Fit."""

    years: np.ndarray
    counts: np.ndarray
    categories: np.ndarray
    regular: np.ndarray
    a: np.ndarray
    """Normal scores for the Gaussian copula, regardless of the marginal link."""
    link: Link
    tau: np.ndarray
    """Invariant cuts on the marginal link's scale."""
    location: np.ndarray
    log_scale: np.ndarray

    def anchored_parameters(self) -> np.ndarray:
        """Express Identified Locations and Log Scales Relative to the Base Year."""
        parameters = np.full((len(self.years), 2), np.nan)
        parameters[0] = 0

        if len(self.regular) and self.regular[0] == 0:
            parameters[self.regular] = np.column_stack((self.location, self.log_scale))

        return parameters

    def linearize(
        self, adjusted: list[np.ndarray], rows: list[slice], n: int
    ) -> tuple[dict[int, CutInfluence], dict[int, np.ndarray]]:
        cuts = {}
        scales = {}
        width = len(self.categories) - 1
        for t, margin in enumerate(self.counts):
            if width <= 2 or t not in self.regular:
                cuts[t] = CutInfluence(
                    rows[t], adjusted[t], empirical_influence(self.a[t], margin)
                )

        if not len(self.regular):
            return cuts, scales

        local, info, jac = item_system(
            self.tau,
            self.location,
            self.log_scale,
            self.counts[np.ix_(self.regular, self.categories)],
            self.link,
        )

        if self.link == "logit" and width > 2:
            # derivative of the normal quantile of the logistic cdf
            z = self.a[np.ix_(self.regular, self.categories[:-1])]
            x = (self.tau - self.location[:, None]) * np.exp(
                -self.log_scale[:, None] / 2
            )
            density = np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
            jac *= (expit(x) * expit(-x) / density)[..., None]

        scores = np.zeros((n, len(info)))
        for k, t in enumerate(self.regular):
            scores[rows[t]] = adjusted[t][:, self.categories] @ local[k]
        influence = np.linalg.solve(info, scores.T).T
        mapping = np.searchsorted(
            self.categories, np.arange(self.a.shape[1]), side="right"
        )
        for k, t in enumerate(self.regular):
            if width > 2:
                gradient = np.pad(jac[k].T, ((0, 0), (1, 1)))[:, mapping]
                cuts[t] = CutInfluence(slice(None), influence, gradient)
            if k and self.regular[0] == 0:
                scales[t] = influence[:, width + 2 * k - 1]
        return cuts, scales


def _fit_item(
    counts: np.ndarray,
    years: np.ndarray,
    *,
    free: bool = False,
    link: Link = "probit",
) -> ItemFit:
    """Fit Location and Log Variance With the Selected Marginal Link.

    Keep the Gaussian copula by mapping fitted cumulative probabilities to
    normal quantiles for pair likelihoods. Free and binary margins already
    have empirical normal scores. The walk uses log variance ratios, so the
    logistic distribution's constant variance factor cancels.
    """
    regular = np.arange(0 if free else len(counts))
    categories = np.arange(counts.shape[1])
    a = inverse_margin(counts)
    tau = location = log_scale = np.empty(0)

    while len(regular):
        observed = counts[np.ix_(regular, categories)] > 0
        active = observed.any(axis=0)
        observed = observed[:, active]
        categories = categories[active]
        n = observed.sum(axis=1)
        keep = n > 2

        if len(categories) > 2:
            adjacent = (observed[:, :-1] & observed[:, 1:]).any(axis=1)
            keep |= (n == 2) & ~adjacent & ~(observed[:, 0] & observed[:, -1])

        if keep.all():
            reduced = counts[np.ix_(regular, categories)]
            fitted, location, log_scale = fit_item_parameters(reduced, link)
            tau = fitted[0]

            if link == "logit":
                fitted = np.where(
                    fitted < 0, ndtri(expit(fitted)), -ndtri(expit(-fitted))
                )

            extended = np.pad(
                fitted, ((0, 0), (1, 1)), constant_values=(-np.inf, np.inf)
            )
            a[regular] = extended[
                :, np.searchsorted(categories, np.arange(a.shape[1]), side="right")
            ]
            break
        regular = regular[keep]

    return ItemFit(
        years,
        counts,
        categories,
        regular,
        a,
        link,
        tau,
        location,
        log_scale,
    )


def fit_thresholds(
    years: tuple[SurveyYear, ...],
    free_items: Collection[str] = (),
    *,
    link: Link = "probit",
) -> dict[str, ItemFit]:
    """Fit Invariant Margins Using Available Responses in Each Fielded Year.

    Items in `free_items` get year-specific cuts and no identified scale, as if
    binary, so they inform the correlations but not the scale walk.
    """
    configure_cache()
    cells = {}
    for design in years:
        counts = design.indicators.T @ design.weights
        for j, item in enumerate(design.items):
            cells.setdefault(item, {})[design.year] = counts[
                design.offsets[j] : design.offsets[j + 1]
            ]
    return {
        item: _fit_item(
            np.stack(list(margins.values())),
            np.array(list(margins)),
            free=item in free_items,
            link=link,
        )
        for item, margins in sorted(cells.items())
    }
