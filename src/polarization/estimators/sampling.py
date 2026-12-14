from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import coo_array, csr_array

from polarization.data.survey import Survey
from polarization.estimators.measurement import (
    empirical_influence,
    item_system,
    location_scale,
)
from polarization.estimators.thresholds import ThresholdFit


@dataclass(frozen=True)
class CutInfluence:
    """Map Source Cluster Scores to One Item-Year's Fitted Cuts."""

    rows: slice
    scores: np.ndarray
    jacobian: np.ndarray


@dataclass(frozen=True)
class SamplingCovariance:
    """Index the Sandwich Covariance by Year and Item."""

    index: pl.DataFrame
    covariance: np.ndarray
    cuts: dict[tuple[int, str], CutInfluence]


def cluster_membership(survey: Survey) -> pl.DataFrame:
    """Index Sampling Clusters Within Each Year."""
    cluster = pl.struct(
        "stratum",
        "psu",
        pl.when(pl.col("psu").is_null())
        .then(pl.col("respondent_id"))
        .alias("singleton"),
    )
    return survey.normalized_respondents().select(
        "stratum",
        "year",
        "respondent_id",
        "weight",
        (cluster.rank("dense").over("year") - 1).alias("cluster"),
    )


def stratified_totals(totals: np.ndarray, strata: np.ndarray) -> np.ndarray:
    """Center and Rescale Cluster Rows Within Each Sampling Stratum."""
    groups: dict[str | None, list[int]] = {}

    for row, stratum in enumerate(strata):
        groups.setdefault(stratum, []).append(row)

    adjusted = totals.astype(float, copy=True)

    for rows in groups.values():
        size = len(rows)

        if size > 1:
            group = totals[rows]
            adjusted[rows] = (group - group.mean(axis=0)) * np.sqrt(size / (size - 1))

    return adjusted


@dataclass(frozen=True)
class AnnualClusters:
    """Align Respondent IDs, Weighted Cluster Membership, and Cluster Strata."""

    respondent_ids: np.ndarray
    weights: csr_array
    strata: np.ndarray


def annual_clusters(people: pl.DataFrame) -> dict[int, AnnualClusters]:
    """Prepare Each Year's Sampling Design in Respondent Order."""
    clusters = {}

    for (year,), group in (
        people.sort("respondent_id").partition_by("year", as_dict=True).items()
    ):
        strata = group.unique("cluster").sort("cluster")["stratum"].to_numpy()
        weights = coo_array(
            (
                group["weight"].to_numpy(),
                (group["cluster"].to_numpy(), np.arange(len(group))),
            ),
            shape=(len(strata), len(group)),
        ).tocsr()
        clusters[year] = AnnualClusters(
            group["respondent_id"].to_numpy(), weights, strata
        )

    return clusters


def correlation_influences(
    survey: Survey,
    clusters: dict[int, AnnualClusters],
    cuts: dict[tuple[int, str], CutInfluence],
    pairs: pl.DataFrame,
    items: tuple[str, ...],
    years: list[int],
) -> tuple[np.ndarray, ...]:
    """Aggregate Pair Influences in Upper-Triangle Order Within Each Year."""
    responses = survey.responses.partition_by("year", as_dict=True)
    yearly_pairs = pairs.partition_by("year", as_dict=True)
    first, second = np.triu_indices(len(items), 1)
    item_index = {name: index for index, name in enumerate(items)}
    pair_index = np.empty((len(items), len(items)), dtype=np.intp)
    pair_index[first, second] = pair_index[second, first] = np.arange(len(first))
    results = []
    cluster_rows = _cluster_rows(clusters)

    for year in years:
        cluster = clusters[year]
        totals = np.zeros((len(cluster.strata), len(first)))

        widths = [cuts[year, item].jacobian.shape[1] for item in items]
        offsets_by_item = np.r_[0, np.cumsum(widths)]
        sensitivity = np.zeros((offsets_by_item[-1], len(first)))

        if len(first):
            answers = responses[(year,)]
            rows = np.searchsorted(cluster.respondent_ids, answers["respondent_id"])
            columns = (
                answers["item"]
                .replace_strict(item_index, return_dtype=pl.Int64)
                .to_numpy()
            )
            response = np.full(
                (len(items), len(cluster.respondent_ids)), -1, dtype=np.int32
            )
            response[columns, rows] = answers["response"].to_numpy() - 1

            for batch in yearly_pairs[(year,)].iter_slices(64):
                left, right = (
                    [item_index[name] for name in batch[key]]
                    for key in ("item_a", "item_b")
                )
                indices = pair_index[left, right]
                for i, j, col, partial in zip(
                    left, right, indices, batch["sensitivity"].to_list(), strict=True
                ):
                    sensitivity[offsets_by_item[i] : offsets_by_item[i + 1], col] = (
                        partial[: widths[i]]
                    )
                    sensitivity[offsets_by_item[j] : offsets_by_item[j + 1], col] = (
                        partial[widths[i] :]
                    )
                a, b = response[left], response[right]
                width = batch["width"].to_numpy()[:, None]
                lengths = batch["influence"].list.len().to_numpy().astype(np.intp)
                offsets = 1 + np.r_[0, np.cumsum(lengths[:-1])]
                cells = np.where(
                    (a >= 0) & (b >= 0), offsets[:, None] + a * width + b, 0
                )
                lookup = np.r_[
                    0.0, batch["influence"].explode(empty_as_null=False).to_numpy()
                ]
                totals[:, indices] = cluster.weights @ lookup[cells].T

        totals = stratified_totals(totals, cluster.strata)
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

        results.append(totals)

    return tuple(results)


def _cluster_rows(clusters: dict[int, AnnualClusters]) -> dict[int, slice]:
    ends = np.r_[0, np.cumsum([len(clusters[y].strata) for y in sorted(clusters)])]
    return {y: slice(ends[i], ends[i + 1]) for i, y in enumerate(sorted(clusters))}


def _cluster_counts(
    survey: Survey, fits: pl.DataFrame, clusters: dict[int, AnnualClusters]
) -> dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]:
    cells = fits.select(
        "year",
        "item",
        pl.int_ranges(1, pl.col("a").list.len() + 2, dtype=pl.Int64).alias("response"),
    ).explode("response", empty_as_null=False)
    cells = cells.with_columns(pl.int_range(pl.len()).over("year").alias("column"))
    responses = (
        survey.responses.lazy()
        .join(cells.lazy(), on=["year", "item", "response"], validate="m:1")
        .select("year", "respondent_id", "column")
        .collect()
    )
    # each column is an item-category indicator and each row is a sampling cluster
    observations = responses.partition_by("year", as_dict=True)
    counts = {}

    for (year,), group in cells.partition_by("year", as_dict=True).items():
        obs = observations.get((year,), responses.clear())
        cluster = clusters[year]
        rows = np.searchsorted(cluster.respondent_ids, obs["respondent_id"])
        indicators = coo_array(
            (np.ones(len(obs)), (rows, obs["column"].to_numpy())),
            shape=(len(cluster.respondent_ids), len(group)),
        ).tocsr()
        design = (cluster.weights @ indicators).toarray()
        adjusted = stratified_totals(design, cluster.strata)
        margin = design.sum(axis=0)
        for (item,), cells in group.partition_by("item", as_dict=True).items():
            cols = cells["column"].to_numpy()
            counts[year, item] = margin[cols], adjusted[:, cols]

    return counts


def sampling_covariance(
    survey: Survey, thresholds: ThresholdFit, clusters: dict[int, AnnualClusters]
) -> SamplingCovariance:
    """Project Clustered Category Counts Onto Fitted Scales and Standardized Cuts."""
    index = thresholds.scales.filter(
        pl.col("year") != pl.col("year").min().over("item")
    ).select("year", "item")
    positions = {key: i for i, key in enumerate(index.iter_rows())}
    fits = (
        thresholds.standardized.sort("cut")
        .group_by("year", "item")
        .agg("a")
        .sort("item", "year")
    )
    counts = _cluster_counts(survey, fits, clusters)
    rows = _cluster_rows(clusters)
    n = sum(len(c.strata) for c in clusters.values())
    scales = np.zeros((n, len(index)))
    cuts = {}

    for (item,), group in fits.partition_by("item", as_dict=True).items():
        years = group["year"].to_list()
        a = [np.asarray(v, dtype=float) for v in group["a"]]
        distinct = [np.unique(v[np.isfinite(v)]) for v in a]
        regular = [t for t, v in enumerate(distinct) if len(v) >= 2]

        for t, year in enumerate(years):
            key = year, item
            if len(distinct[t]) <= 2:
                margin, adjusted = counts[key]
                cuts[key] = CutInfluence(
                    rows[year], adjusted, empirical_influence(a[t], margin)
                )
            if key in positions and (
                not regular or regular[0] != 0 or t not in regular
            ):
                scales[:, positions[key]] = np.nan

        if not regular:
            continue

        base = distinct[regular[0]]
        mu, s = location_scale(np.stack([distinct[t] for t in regular]))
        categories = [
            np.searchsorted(distinct[t], np.r_[-np.inf, a[t]], side="right")
            for t in regular
        ]
        margins = np.stack(
            [
                np.bincount(
                    cat, weights=counts[years[t], item][0], minlength=len(base) + 1
                )
                for t, cat in zip(regular, categories, strict=True)
            ]
        )
        local, information, jac = item_system(base, mu, s, margins)
        scores = np.zeros((n, len(information)))
        for k, (t, cat) in enumerate(zip(regular, categories, strict=True)):
            scores[rows[years[t]]] = counts[years[t], item][1] @ local[k, cat]

        influence = np.linalg.solve(information, scores.T).T
        for k, t in enumerate(regular):
            key = years[t], item
            if len(base) > 2:
                finite = np.isfinite(a[t])
                gradient = np.zeros((len(information), len(a[t])))
                gradient[:, finite] = jac[
                    k, np.searchsorted(distinct[t], a[t][finite])
                ].T
                cuts[key] = CutInfluence(slice(None), influence, gradient)
            if k and regular[0] == 0:
                scales[:, positions[key]] = influence[:, len(base) + 2 * k - 1]

    return SamplingCovariance(index, scales.T @ scales, cuts)
