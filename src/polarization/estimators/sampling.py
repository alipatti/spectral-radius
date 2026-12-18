from dataclasses import dataclass

import numpy as np

from polarization.data.design import SurveyYear, jackknife_bias
from polarization.estimators.correction import Correction, Estimate, variance
from polarization.estimators.correlations import fitted_pairs, pair_correlations
from polarization.estimators.thresholds import CutInfluence, ItemFit
from polarization.estimators.walk import ScaleObservations


@dataclass(frozen=True)
class CutProjection:
    """Map One Year's Cut Parameters to the Influence Rows Its Estimates Share.

    Columns are the cut parameters of the year's items in item order. `own`
    holds the year's cluster rows. Thresholds pool years, so cuts also move
    with other years' clusters, and `shared` compresses those rows without
    changing their covariance. Every estimate of the year projects through the
    same rows, so their multiplier draws stay joint.
    """

    own: np.ndarray
    shared: np.ndarray
    offsets: np.ndarray
    """Column offsets of each item's cuts."""

    def rows(self, totals: np.ndarray, sensitivity: np.ndarray) -> np.ndarray:
        """Add Cut Noise to an Estimate's Own Cluster Totals.

        `sensitivity` maps cut parameters to the estimate, shaped (cuts, entries).
        """
        return np.vstack((totals + self.own @ sensitivity, self.shared @ sensitivity))


def cut_projection(
    cluster: SurveyYear,
    cuts: dict[tuple[int, str], CutInfluence],
    cluster_rows: dict[int, slice],
) -> CutProjection:
    """Project Every Item's Cut Influence Onto the Year's Shared Rows."""
    widths = cluster.categories - 1
    offsets = np.r_[0, np.cumsum(widths)]
    projected = np.zeros((max(r.stop for r in cluster_rows.values()), offsets[-1]))

    for i, item in enumerate(cluster.items):
        cut = cuts[cluster.year, item]
        projected[cut.rows, offsets[i] : offsets[i + 1]] = cut.scores @ cut.jacobian

    own = cluster_rows[cluster.year]
    outside = np.vstack((projected[: own.start], projected[own.stop :]))
    active = np.any(outside != 0, axis=0)
    shared = np.zeros((active.sum(), offsets[-1]))

    if active.any():
        eigenvalues, basis = np.linalg.eigh(outside[:, active].T @ outside[:, active])
        shared[:, active] = (basis * np.sqrt(eigenvalues.clip(min=0))) @ basis.T

    return CutProjection(projected[own], shared, offsets)


@dataclass(frozen=True)
class KernelFit:
    """Store One Year's Signed Pair Correlations, Influences, and Jackknife Refits.

    Rows of `influences` are the year's clusters, in the order of the year's
    design, followed by the rows of its `CutProjection`.
    """

    left: np.ndarray
    right: np.ndarray
    rho: np.ndarray
    influences: np.ndarray
    items: tuple[str, ...]
    replicates: np.ndarray
    """Pair correlations refit under each jackknife replicate, if any."""
    coefficients: np.ndarray | None
    """Jackknife bias coefficients, None under other corrections."""

    @property
    def n_items(self) -> int:
        return len(self.items)

    @property
    def variance(self) -> np.ndarray:
        return variance(self.influences)

    @property
    def estimate(self) -> Estimate:
        return Estimate(self.rho, self.influences, self.replicates)

    def matrix(self, pairs: np.ndarray) -> np.ndarray:
        """Fill Pair Values Into Matrices With a Unit Diagonal."""
        matrix = np.broadcast_to(
            np.eye(self.n_items), (*pairs.shape[:-1], self.n_items, self.n_items)
        ).copy()
        matrix[..., self.left, self.right] = matrix[..., self.right, self.left] = pairs
        return matrix

    def corrected(self, correction: Correction) -> np.ndarray:
        """Bias-Corrected Squared Correlations.

        The mean square of the multiplier draws exceeds the plug-in square by
        exactly the sampling variance. A square is quadratic, so both bootstrap
        corrections subtract just this variance.
        """
        squared = self.rho**2

        match correction:
            case "iterated" | "bootstrap":
                bias = self.variance
            case "jackknife":
                assert self.coefficients is not None
                bias = jackknife_bias(self.replicates**2, squared, self.coefficients)
            case "none":
                bias = 0

        return self.matrix(squared - bias)


def fit_year_kernel(
    cluster: SurveyYear,
    projection: CutProjection,
    fits: dict[str, ItemFit],
) -> KernelFit:
    """Estimate and Linearize the Annual Upper Triangle."""
    items = tuple(cluster.items)
    first, second = (index.astype(np.int32) for index in np.triu_indices(len(items), 1))

    # skip the cuts-by-pairs sensitivity matrix when there are no sampling rows
    if cluster.n_clusters == 0:
        rho = pair_correlations(cluster, fits)
        empty = np.empty((0, len(rho)))
        return KernelFit(
            first,
            second,
            rho,
            empty,
            items,
            empty,
            None,
        )

    pairs, estimates, cell, da, db = fitted_pairs(cluster, fits, first, second)
    rho = np.full(len(first), np.nan)
    rho[pairs] = estimates
    widths = cluster.categories - 1
    padded = np.zeros((len(items), da.shape[1], len(first)))
    padded[first[pairs], :, pairs] = da
    padded[second[pairs], :, pairs] = db
    sensitivity = padded[np.arange(da.shape[1]) < widths[:, None]]

    # bound the respondent-by-pair score matrix
    totals = np.zeros((cluster.n_clusters, len(first)))
    for start in range(0, len(pairs), 128):
        chunk = slice(start, start + 128)
        index = pairs[chunk]
        a, b = cluster.answers[first[index]], cluster.answers[second[index]]
        scores = cell[chunk][np.arange(len(index))[:, None], a, b]
        totals[:, index] = cluster.cluster_totals(
            np.where((a >= 0) & (b >= 0), scores, 0).T
        )

    return KernelFit(
        first,
        second,
        rho,
        projection.rows(totals, sensitivity),
        items,
        np.empty((0, len(rho))),
        None,
    )


def cluster_rows(years: tuple[SurveyYear, ...]) -> dict[int, slice]:
    ends = np.r_[0, np.cumsum([year.n_clusters for year in years])]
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

    n = sum(year.n_clusters for year in years)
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
    return ScaleObservations(
        values,
        t,
        j,
        factors @ factors.T,
        common_items=all(len(fit.years) == len(years) for fit in fits.values()),
    ), cuts
