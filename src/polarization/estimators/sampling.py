from dataclasses import dataclass
from functools import cached_property

import numpy as np

from polarization.data.design import SurveyYear
from polarization.estimators.correlations import fitted_pairs
from polarization.estimators.thresholds import CutInfluence, ItemFit
from polarization.estimators.walk import ScaleObservations


@dataclass(frozen=True)
class KernelFit:
    """Store Pair Estimates and Joint Multiplier Factors for One Year."""

    left: np.ndarray
    right: np.ndarray
    rho: np.ndarray
    influences: np.ndarray
    n_items: int

    @cached_property
    def variance(self) -> np.ndarray:
        return np.einsum("cp,cp->p", self.influences, self.influences)

    def matrix(self, pairs: np.ndarray) -> np.ndarray:
        matrix = np.broadcast_to(
            np.eye(self.n_items), (*pairs.shape[:-1], self.n_items, self.n_items)
        ).copy()
        matrix[..., self.left, self.right] = matrix[..., self.right, self.left] = pairs
        return matrix

    @property
    def corrected(self) -> np.ndarray:
        return self.matrix(self.rho**2 - self.variance)

    @cached_property
    def multiplier_factor(self) -> np.ndarray:
        if self.influences.shape[0] > self.influences.shape[1]:
            return np.linalg.qr(self.influences, mode="r")
        return self.influences

    def draw_pairs(self, rng: np.random.Generator, size: int) -> np.ndarray:
        """Draw Signed Pair Correlations From the Clustered Multipliers."""
        delta = (
            rng.standard_normal((size, len(self.multiplier_factor)))
            @ self.multiplier_factor
        )
        return self.rho + delta

    def squared(self, pairs: np.ndarray) -> np.ndarray:
        """Map Pair Draws to Squared Correlations Centered on `corrected`."""
        return self.matrix(pairs**2 - 2 * self.variance)

    def draw(self, rng: np.random.Generator, size: int) -> np.ndarray:
        return self.squared(self.draw_pairs(rng, size))


def fit_year_kernel(
    cluster: SurveyYear,
    fits: dict[str, ItemFit],
    cuts: dict[tuple[int, str], CutInfluence],
    cluster_rows: dict[int, slice],
) -> KernelFit:
    """Estimate and Linearize the Annual Upper Triangle."""
    items = cluster.items
    first, second = np.triu_indices(len(items), 1)
    pairs, estimates, cell, da, db = fitted_pairs(cluster, fits, first, second)
    rho = np.full(len(first), np.nan)
    rho[pairs] = estimates
    widths = cluster.categories - 1
    padded = np.zeros((len(items), da.shape[1], len(first)))
    padded[first[pairs], :, pairs] = da
    padded[second[pairs], :, pairs] = db
    sensitivity = padded[np.arange(da.shape[1]) < widths[:, None]]
    offsets_by_item = np.r_[0, np.cumsum(widths)]

    # bound the respondent-by-pair score matrix
    totals = np.zeros((len(cluster.strata), len(first)))
    for start in range(0, len(pairs), 128):
        chunk = slice(start, start + 128)
        index = pairs[chunk]
        a, b = cluster.answers[first[index]], cluster.answers[second[index]]
        scores = cell[chunk][np.arange(len(index))[:, None], a, b]
        totals[:, index] = cluster.cluster_totals(
            np.where((a >= 0) & (b >= 0), scores, 0).T
        )

    projected = np.zeros(
        (max(r.stop for r in cluster_rows.values()), offsets_by_item[-1])
    )
    for i, item in enumerate(items):
        cut = cuts[cluster.year, item]
        projected[cut.rows, offsets_by_item[i] : offsets_by_item[i + 1]] = (
            cut.scores @ cut.jacobian
        )
    own = cluster_rows[cluster.year]
    totals += projected[own] @ sensitivity
    outside = np.vstack((projected[: own.start], projected[own.stop :]))
    active = np.any(outside != 0, axis=0)

    if active.any():
        # compress the independent Gaussian multipliers from other survey years
        shared = outside[:, active]
        eigenvalues, basis = np.linalg.eigh(shared.T @ shared)
        factor = (basis * np.sqrt(eigenvalues.clip(min=0))) @ basis.T
        totals = np.vstack((totals, factor @ sensitivity[active]))

    return KernelFit(first, second, rho, totals, len(items))


def cluster_rows(years: tuple[SurveyYear, ...]) -> dict[int, slice]:
    ends = np.r_[0, np.cumsum([len(year.strata) for year in years])]
    return {year.year: slice(ends[i], ends[i + 1]) for i, year in enumerate(years)}


def sampling_covariance(
    fits: dict[str, ItemFit], years: tuple[SurveyYear, ...], rows: dict[int, slice]
) -> tuple[ScaleObservations, dict[tuple[int, str], CutInfluence]]:
    """Align Identified Post-Base Values and Their Cluster Influences."""
    counts = {}
    for design in years:
        adjusted = design.cluster_totals(design.indicators)
        for k, item in enumerate(design.items):
            counts[design.year, item] = adjusted[
                :, design.offsets[k] : design.offsets[k + 1]
            ]

    n = sum(len(year.strata) for year in years)
    year_index = {year.year: t for t, year in enumerate(years)}
    observations = []
    cuts = {}
    for j, (item, fit) in enumerate(fits.items()):
        adjusted = [counts[y, item] for y in fit.years]
        cut, scale = fit.linearize(adjusted, [rows[y] for y in fit.years], n)
        cuts.update({(fit.years[t], item): influence for t, influence in cut.items()})
        parameters = fit.anchored_parameters()
        for t, influence in scale.items():
            observations.append(
                (year_index[fit.years[t]], j, parameters[t, 1], influence)
            )

    observations.sort(key=lambda entry: entry[:2])
    t, j, values = (
        np.array([row[k] for row in observations], dtype=dtype)
        for k, dtype in enumerate((int, int, float))
    )
    factors = np.array([row[3] for row in observations]).reshape(len(values), n)
    return ScaleObservations(values, t, j, factors @ factors.T), cuts
