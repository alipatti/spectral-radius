from dataclasses import dataclass
from functools import cached_property

import numpy as np
import polars as pl

from polarization.data.design import SurveyYear
from polarization.estimators.correlations import PairBlock
from polarization.estimators.thresholds import CutInfluence, ThresholdFit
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

    def draw(self, rng: np.random.Generator, size: int) -> np.ndarray:
        delta = (
            rng.standard_normal((size, len(self.multiplier_factor)))
            @ self.multiplier_factor
        )
        return self.matrix((self.rho + delta) ** 2 - 2 * self.variance)


def fit_kernels(
    clusters: dict[int, SurveyYear],
    cuts: dict[tuple[int, str], CutInfluence],
    blocks: list[PairBlock],
) -> tuple[KernelFit, ...]:
    """Aggregate Pair Influences in Upper-Triangle Order Within Each Year."""
    results = []
    cluster_rows = _cluster_rows(clusters)
    for year, cluster in clusters.items():
        items = cluster.items
        first, second = np.triu_indices(len(items), 1)
        pair_index = np.zeros((len(items), len(items)), dtype=np.intp)
        pair_index[first, second] = np.arange(len(first))
        rho = np.full(len(first), np.nan)
        totals = np.zeros((len(cluster.strata), len(first)))
        widths = cluster.categories - 1
        offsets_by_item = np.r_[0, np.cumsum(widths)]
        sensitivity = np.zeros((offsets_by_item[-1], len(first)))
        for block in blocks:
            if block.year != year:
                continue
            left, right = block.left, block.right
            indices = pair_index[left, right]
            rho[indices] = block.rho
            for row, (i, j, col) in enumerate(zip(left, right, indices, strict=True)):
                sensitivity[offsets_by_item[i] : offsets_by_item[i + 1], col] = (
                    block.da[row, : widths[i]]
                )
                sensitivity[offsets_by_item[j] : offsets_by_item[j + 1], col] = (
                    block.db[row, : widths[j]]
                )
            a, b = cluster.answers[left], cluster.answers[right]
            scores = block.cell[np.arange(len(left))[:, None], a, b]
            totals[:, indices] = cluster.cluster_totals(
                np.where((a >= 0) & (b >= 0), scores, 0).T
            )

        projected = np.zeros(
            (max(r.stop for r in cluster_rows.values()), offsets_by_item[-1])
        )
        for i, item in enumerate(items):
            cut = cuts[year, item]
            projected[cut.rows, offsets_by_item[i] : offsets_by_item[i + 1]] = (
                cut.scores @ cut.jacobian
            )
        own = cluster_rows[year]
        totals += projected[own] @ sensitivity
        outside = np.vstack((projected[: own.start], projected[own.stop :]))
        active = np.any(outside != 0, axis=0)

        if active.any():
            # compress the independent Gaussian multipliers from other survey years
            shared = outside[:, active]
            eigenvalues, basis = np.linalg.eigh(shared.T @ shared)
            factor = (basis * np.sqrt(eigenvalues.clip(min=0))) @ basis.T
            totals = np.vstack((totals, factor @ sensitivity[active]))

        results.append(KernelFit(first, second, rho, totals, len(items)))

    return tuple(results)


def _cluster_rows(clusters: dict[int, SurveyYear]) -> dict[int, slice]:
    ends = np.r_[0, np.cumsum([len(clusters[y].strata) for y in sorted(clusters)])]
    return {y: slice(ends[i], ends[i + 1]) for i, y in enumerate(sorted(clusters))}


def sampling_covariance(
    thresholds: ThresholdFit, clusters: dict[int, SurveyYear]
) -> tuple[ScaleObservations, dict[tuple[int, str], CutInfluence]]:
    """Project Clustered Category Counts Onto Fitted Scales and Standardized Cuts."""
    index = thresholds.scales.filter(
        pl.col("year") != pl.col("year").min().over("item")
    ).drop_nulls("s")
    positions = {
        key: i for i, key in enumerate(index.select("year", "item").iter_rows())
    }
    counts = {}
    for year, design in clusters.items():
        adjusted = design.cluster_totals(design.indicators)
        for k, item in enumerate(design.items):
            counts[year, item] = adjusted[:, design.offsets[k] : design.offsets[k + 1]]
    rows = _cluster_rows(clusters)
    n = sum(len(c.strata) for c in clusters.values())
    scales = np.zeros((n, len(index)))
    cuts = {}

    for item, fit in thresholds.items.items():
        years = fit.years
        adjusted = [counts[y, item] for y in years]
        cut, scale = fit.linearize(adjusted, [rows[y] for y in years], n)
        for t, year in enumerate(years):
            cuts[year, item] = cut[t]
            if (year, item) in positions:
                scales[:, positions[year, item]] = scale[t]

    return ScaleObservations(
        index["s"].to_numpy(),
        np.searchsorted(sorted(clusters), index["year"]),
        np.searchsorted(sorted(thresholds.items), index["item"]),
        scales.T @ scales,
    ), cuts
