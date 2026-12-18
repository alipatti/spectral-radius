from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from typing import Self

import numpy as np
import polars as pl
from scipy.sparse import csr_array, issparse

from polarization.data.survey import Survey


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
class SurveyYear:
    """Align Fielded Items, Respondents, and Sampling Clusters Within a Year."""

    year: int
    items: np.ndarray
    categories: np.ndarray
    answers: np.ndarray
    weights: np.ndarray
    clusters: np.ndarray
    """Cluster index of each respondent."""
    strata: np.ndarray
    """Stratum of each cluster, None when unstratified."""

    census: bool = False

    @property
    def n_clusters(self) -> int:
        """Count Independent Sampling Units Contributing Sampling Variation."""
        return 0 if self.census else len(self.strata)

    @cached_property
    def membership(self) -> csr_array:
        """Map Respondents to Their Clusters, Scaled by Their Weights."""
        return csr_array(
            (self.weights, (self.clusters, np.arange(len(self.weights)))),
            shape=(len(self.strata), len(self.weights)),
        )

    def reweighted(self, factors: np.ndarray) -> Self:
        """Scale Each Respondent's Weight, as a Replicate Does."""
        return replace(self, weights=self.weights * factors)

    @cached_property
    def offsets(self) -> np.ndarray:
        return np.r_[0, self.categories.cumsum()]

    @cached_property
    def indicators(self) -> csr_array:
        item, person = np.nonzero(self.answers >= 0)
        cells = self.offsets[item] + self.answers[item, person]
        return csr_array(
            (np.ones(len(item)), (person, cells)),
            shape=(len(self.weights), self.offsets[-1]),
        )

    def cluster_totals(self, scores: np.ndarray | csr_array) -> np.ndarray:
        """Aggregate Weighted Scores and Adjust Within Strata."""
        # membership still maps respondents to their original clusters
        if self.n_clusters == 0:
            return np.empty((0, *scores.shape[1:]))

        totals = self.membership @ scores
        return stratified_totals(
            totals.toarray() if issparse(totals) else totals, self.strata
        )


def prepare_years(survey: Survey) -> tuple[SurveyYear, ...]:
    """Align Every Fielded Year."""
    people = cluster_membership(survey).sort("respondent_id")
    groups = people.partition_by("year", as_dict=True)
    responses = survey.responses.partition_by("year", as_dict=True)
    items = survey.items.sort("item").partition_by("year", as_dict=True)
    result = []
    for key in sorted(groups.keys() | items.keys()):
        group = groups.get(key, people.clear())
        fields = items.get(key, survey.items.clear())
        obs = responses.get(key, survey.responses.clear())
        ids = group["respondent_id"].to_numpy()
        names = fields["item"].to_numpy()
        answers = np.full((len(names), len(ids)), -1, dtype=np.int32)
        answers[
            np.searchsorted(names, obs["item"]),
            np.searchsorted(ids, obs["respondent_id"]),
        ] = obs["response"].to_numpy() - 1
        strata = group.unique("cluster").sort("cluster")["stratum"].to_numpy()
        result.append(
            SurveyYear(
                key[0],
                names,
                fields["n_categories"].to_numpy(),
                answers,
                group["weight"].to_numpy(),
                group["cluster"].to_numpy(),
                strata,
                census=survey.census,
            )
        )
    return tuple(result)


# random groups of clusters per year, one deleted in each replicate
GROUPS = 15


@dataclass(frozen=True)
class Replicates:
    """Store Jackknife Replicate Weight Factors for Every Year.

    Replicate r multiplies year t's weights by `factors[t][r]`, and
    `jackknife_bias` combines a statistic's replicates with `coefficients`.
    """

    factors: tuple[np.ndarray, ...]
    """Weight factors shaped (replicates, respondents), by year."""
    coefficients: np.ndarray

    def __len__(self) -> int:
        return len(self.coefficients)

    def reweighted(
        self, designs: tuple[SurveyYear, ...]
    ) -> Iterator[tuple[SurveyYear, ...]]:
        """Reweight Every Year's Design, One Replicate at a Time."""
        for r in range(len(self)):
            yield tuple(
                design.reweighted(factors[r])
                for design, factors in zip(designs, self.factors, strict=True)
            )


def jackknife_bias(
    replicated: np.ndarray, estimate: np.ndarray, coefficients: np.ndarray
) -> np.ndarray:
    """Estimate Bias as sum_r c_r (f_r - f), With Replicates on the First Axis."""
    return np.tensordot(coefficients, replicated - estimate, axes=1)


def jackknife_replicates(
    designs: tuple[SurveyYear, ...],
    groups: int = GROUPS,
    seed: int = 0,
) -> Replicates:
    """Build Grouped Jackknife Replicates for Any Design.

    Each year's clusters, PSUs or else single respondents, go at random into
    `groups` groups of near-equal size. Replicate r deletes group r in every
    year at once, since years are independent samples, and scales the rest of
    the year by K / (K - 1). The bias estimate is (K - 1) times the mean
    replicate less the full-sample estimate, so each coefficient is
    (K - 1) / K.
    """
    rng = np.random.default_rng(seed)
    factors = []

    # there are no clusters to delete or index by respondent
    if all(design.n_clusters == 0 for design in designs):
        return Replicates(
            tuple(np.empty((0, len(d.weights))) for d in designs), np.empty(0)
        )

    for design in designs:
        n_clusters = design.n_clusters
        group = rng.permutation(n_clusters) % groups
        factor = np.full((groups, n_clusters), groups / (groups - 1))
        factor[group, np.arange(n_clusters)] = 0
        factors.append(factor[:, design.clusters])

    return Replicates(tuple(factors), np.full(groups, (groups - 1) / groups))
