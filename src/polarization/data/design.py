from dataclasses import dataclass
from functools import cached_property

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
    respondent_ids: np.ndarray
    answers: np.ndarray
    weights: np.ndarray
    membership: csr_array
    strata: np.ndarray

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
        totals = self.membership @ scores
        return stratified_totals(
            totals.toarray() if issparse(totals) else totals, self.strata
        )


def prepare_years(survey: Survey | dict[int, SurveyYear]) -> dict[int, SurveyYear]:
    """Align Every Fielded Year or Reuse an Already Prepared Design."""
    if isinstance(survey, dict):
        return survey

    people = cluster_membership(survey).sort("respondent_id")
    groups = people.partition_by("year", as_dict=True)
    responses = survey.responses.partition_by("year", as_dict=True)
    items = survey.items.sort("item").partition_by("year", as_dict=True)
    result = {}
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
        weights = group["weight"].to_numpy()
        membership = csr_array(
            (weights, (group["cluster"].to_numpy(), np.arange(len(ids)))),
            shape=(len(strata), len(ids)),
        )
        result[key[0]] = SurveyYear(
            key[0],
            names,
            fields["n_categories"].to_numpy(),
            ids,
            answers,
            weights,
            membership,
            strata,
        )
    return result
