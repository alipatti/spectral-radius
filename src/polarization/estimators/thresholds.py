from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import xlogy

from polarization.data.design import SurveyYear, prepare_years
from polarization.data.survey import Survey
from polarization.estimators.measurement import (
    MIN_CUTS,
    MIN_YEARS,
    configure_cache,
    empirical_influence,
    inverse_margin,
    item_objective,
    item_system,
    margin_parameters,
    standardized_cuts,
    unpack,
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
    location: np.ndarray
    log_scale: np.ndarray
    deviance: float
    df: int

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

        tau = self.a[self.regular[0], self.categories[:-1]]
        local, info, jac = item_system(
            tau,
            self.location,
            self.log_scale,
            self.counts[np.ix_(self.regular, self.categories)],
        )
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


@dataclass(frozen=True)
class ThresholdFit:
    """Store Fitted Cuts, Margins, and Diagnostics."""

    items: dict[str, ItemFit]
    standardized: pl.DataFrame
    scales: pl.DataFrame
    invariance: pl.DataFrame


def _regular_fit(
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    cuts = counts.shape[1] - 1

    if cuts == 2 or len(counts) == 1:
        return *margin_parameters(counts), 0.0

    initial, mu, s = margin_parameters(counts + 0.5)
    tau = initial[0]
    years = len(counts)
    extra = max(0, MIN_CUTS - cuts)
    padding = max(0, MIN_YEARS - years)

    def pack(tau: np.ndarray, mu: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.r_[
            tau[0],
            np.log(np.diff(tau)),
            np.zeros(extra),
            np.column_stack((mu[1:], s[1:])).ravel(),
            np.zeros(2 * padding),
        ]

    args = (np.pad(counts / counts.sum(), ((0, padding), (0, extra))), cuts)
    result = minimize(
        item_objective,
        pack(tau, mu, s),
        args=args,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 3000, "maxls": 50},
    )

    tau, mu, s = map(np.asarray, unpack(result.x, cuts + extra))
    tau, mu, s = tau[:cuts], mu[:years].copy(), s[:years].copy()
    cells, information, _ = item_system(tau, mu, s, counts)
    step = np.linalg.solve(information, np.einsum("tc,tcp->p", counts, cells))
    tau = tau + step[:cuts]
    mu[1:] += step[cuts::2]
    s[1:] += step[cuts + 1 :: 2]
    value, score = item_objective(pack(tau, mu, s), *args)

    if not np.max(np.abs(score)) < 1e-9:
        raise RuntimeError(f"Invariance Score Did Not Converge: {result.message}")

    sat = xlogy(counts, counts / counts.sum(axis=1, keepdims=True)).sum()
    deviance = max(0.0, 2 * (sat + float(value) * counts.sum()))
    return np.asarray(standardized_cuts(tau, mu[:, None], s[:, None])), mu, s, deviance


def _fit_item(counts: np.ndarray, years: np.ndarray) -> ItemFit:
    regular = np.arange(len(counts))
    categories = np.arange(counts.shape[1])
    a = inverse_margin(counts)
    location = log_scale = np.empty(0)
    deviance, df = 0.0, 0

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
            fitted, location, log_scale, deviance = _regular_fit(reduced)
            df = (len(regular) - 1) * (len(categories) - 3)
            extended = np.pad(
                fitted, ((0, 0), (1, 1)), constant_values=(-np.inf, np.inf)
            )
            a[regular] = extended[
                :, np.searchsorted(categories, np.arange(a.shape[1]), side="right")
            ]
            break
        regular = regular[keep]

    return ItemFit(
        years, counts, categories, regular, a, location, log_scale, deviance, df
    )


def fit_thresholds(survey: Survey | dict[int, SurveyYear]) -> ThresholdFit:
    """Fit Invariant Margins Using Available Responses in Each Fielded Year."""
    configure_cache()
    cells = {}
    for year, design in prepare_years(survey).items():
        counts = design.indicators.T @ design.weights
        for j, item in enumerate(design.items):
            cells.setdefault(item, {})[year] = counts[
                design.offsets[j] : design.offsets[j + 1]
            ]
    fits = {}
    cuts, scales, diagnostics = [], [], []

    for item, margins in sorted(cells.items()):
        years = np.array(sorted(margins))
        counts = np.stack([margins[y] for y in years])
        categories = counts.shape[1]
        fit = fits[item] = _fit_item(counts, years)
        cuts.extend(
            (int(year), item, k, x)
            for year, row in zip(years, fit.a, strict=True)
            for k, x in enumerate(row, 1)
        )

        if categories > 2:
            scales.extend(
                (int(year), item, m, v)
                for year, (m, v) in zip(years, fit.anchored_parameters(), strict=True)
            )

        if categories > 3:
            diagnostics.append((item, fit.deviance, fit.df))

    key = {"year": pl.Int64, "item": pl.String}
    table = (
        pl.DataFrame(
            cuts,
            schema={
                **key,
                "cut": pl.Int64,
                "a": pl.Float64,
            },
            orient="row",
        )
        .fill_nan(None)
        .sort("year", "item", "cut")
    )
    return ThresholdFit(
        fits,
        table,
        pl.DataFrame(
            scales, schema={**key, "mu": pl.Float64, "s": pl.Float64}, orient="row"
        )
        .fill_nan(None)
        .sort("year", "item"),
        pl.DataFrame(
            diagnostics,
            schema={"item": pl.String, "deviance": pl.Float64, "df": pl.Int64},
            orient="row",
        ),
    )
