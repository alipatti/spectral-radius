from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.sparse import block_diag, coo_array, csr_array

from polarization.data.survey import Survey
from polarization.estimators.thresholds import ThresholdFit, _probabilities


@dataclass(frozen=True)
class SamplingCovariance:
    """Index the Sandwich Covariance by Year and Item."""

    index: pl.DataFrame
    covariance: np.ndarray


def _cell_derivatives(
    a: np.ndarray, s: float, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    # work in natural cut, location, and log-variance coordinates
    cuts = len(a)
    precision = np.exp(-s / 2)
    da = np.column_stack((precision * np.eye(cuts), np.full(cuts, -precision), -a / 2))
    density = np.exp(-a * a / 2) / np.sqrt(2 * np.pi)
    p = _probabilities(a[None, :])[0]
    dp = np.diff(np.pad(density[:, None] * da, ((1, 1), (0, 0))), axis=0)
    scores = dp / p[:, None]
    h = scores.T @ (counts[:, None] * scores)
    curvature = -np.diff(counts / p) * density
    h += da.T @ ((curvature * a)[:, None] * da)
    cross = curvature @ da[:, :-1] / 2
    h[-1, :-1] += cross
    h[:-1, -1] += cross
    h[-1, -1] -= curvature @ (a / 4)
    return scores, h


type _Counts = dict[tuple[int, str, int], float]
type _Influences = dict[tuple[int, str], tuple[np.ndarray, np.ndarray]]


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
    people: pl.DataFrame | dict[int, AnnualClusters],
    pairs: pl.DataFrame,
    items: tuple[str, ...],
    years: list[int],
) -> tuple[np.ndarray, ...]:
    """Aggregate Pair Influences in Upper-Triangle Order Within Each Year."""
    responses = survey.responses.partition_by("year", as_dict=True)
    clusters = annual_clusters(people) if isinstance(people, pl.DataFrame) else people
    yearly_pairs = pairs.partition_by("year", as_dict=True)
    first, second = np.triu_indices(len(items), 1)
    item_index = {name: index for index, name in enumerate(items)}
    pair_index = np.empty((len(items), len(items)), dtype=np.intp)
    pair_index[first, second] = pair_index[second, first] = np.arange(len(first))
    results = []

    for year in years:
        cluster = clusters[year]
        totals = np.zeros((len(cluster.strata), len(first)))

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
                totals[:, pair_index[left, right]] = cluster.weights @ lookup[cells].T

        results.append(stratified_totals(totals, cluster.strata))

    return tuple(results)


def _cluster_products(
    survey: Survey, fits: pl.DataFrame, clusters: dict[int, AnnualClusters]
) -> tuple[dict[int, np.ndarray], _Counts]:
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
    grams = {}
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
        grams[year] = adjusted.T @ adjusted
        counts.update(
            zip(
                group.select("year", "item", "response").iter_rows(),
                design.sum(axis=0),
                strict=True,
            )
        )

    return grams, counts


def _item_influences(
    item: str,
    group: pl.DataFrame,
    positions: dict[tuple[int, str], int],
    counts: _Counts,
) -> tuple[_Influences, list[int]]:
    years = group["year"].to_list()
    tau = np.asarray(group["a"][0])
    # pool globally empty categories that share a boundary
    distinct = np.unique(tau[np.isfinite(tau)])
    category = np.searchsorted(distinct, np.r_[-np.inf, tau], side="right")
    valid = [i for i, s in enumerate(group["s"]) if s is not None]
    slots = np.array([positions[(years[i], item)] for i in valid[1:]], dtype=int)
    missing = [
        positions[(year, item)] for i, year in enumerate(years[1:], 1) if i not in valid
    ]

    if not slots.size:
        return {}, missing

    cuts_n = len(distinct)
    size = cuts_n + 2 * len(slots)
    hessian = np.zeros((size, size))
    rows = []

    for t, i in enumerate(valid):
        year = years[i]
        a = (distinct - group["mu"][i]) * np.exp(-group["s"][i] / 2)
        n = [counts[year, item, k] for k in range(1, len(tau) + 2)]
        local, h = _cell_derivatives(
            a, group["s"][i], np.bincount(category, weights=n, minlength=cuts_n + 1)
        )
        cols = list(range(cuts_n))

        if t:
            cols.extend((cuts_n + 2 * t - 2, cuts_n + 2 * t - 1))

        width = len(cols)
        hessian[np.ix_(cols, cols)] += h[:width, :width]
        rows.append((year, cols, local[category, :width]))

    targets = np.arange(cuts_n + 1, size, 2)
    inverse = np.linalg.solve(hessian, np.eye(size)[:, targets])

    influences = {
        (year, item): (slots, local @ inverse[cols]) for year, cols, local in rows
    }
    return influences, missing


def sampling_covariance(
    survey: Survey,
    thresholds: ThresholdFit,
    people: pl.DataFrame | dict[int, AnnualClusters] | None = None,
) -> SamplingCovariance:
    """Project Clustered Weighted Scores Through Each Item's Observed Hessian."""
    scales = thresholds.scales.sort("year", "item")
    index = scales.filter(pl.col("year") != pl.col("year").min().over("item")).select(
        "year", "item"
    )
    positions = {key: i for i, key in enumerate(index.iter_rows())}
    result = np.zeros((len(index), len(index)))
    cuts = thresholds.standardized.sort("cut").group_by("year", "item").agg("a")
    fits = scales.join(cuts, on=["year", "item"], validate="1:1").sort("year", "item")
    if people is None:
        people = cluster_membership(survey)

    clusters = annual_clusters(people) if isinstance(people, pl.DataFrame) else people
    grams, counts = _cluster_products(survey, fits, clusters)
    influences = {}
    missing = []

    for (item,), group in fits.partition_by("item", as_dict=True).items():
        scores, unidentified = _item_influences(item, group, positions, counts)
        influences.update(scores)
        missing.extend(unidentified)

    # project each year's category cross-products onto the full log-scale index
    for (year,), group in fits.partition_by("year", as_dict=True).items():
        blocks, columns = [], []

        for item, a in group.select("item", "a").iter_rows():
            slots, block = influences.get((year, item), ([], np.empty((len(a) + 1, 0))))
            blocks.append(coo_array(block))
            columns.extend(slots)

        if columns:
            projection = block_diag(blocks, format="csr")
            gram = grams[year]
            projected = projection.T @ gram
            result[np.ix_(columns, columns)] += (projection.T @ projected.T).T

    result[missing, :] = result[:, missing] = np.nan
    return SamplingCovariance(index, result)
