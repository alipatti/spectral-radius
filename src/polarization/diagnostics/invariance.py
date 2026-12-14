"""Check Threshold Invariance Through the Spacing of Linked Cumulative Margins.

Under invariant thresholds and a location-scale latent margin, each year's
linked cumulative proportions are an increasing affine function of the common
cuts, so the normalized spacings

    h_tk = (a_tk - a_t1) / (a_tK - a_t1),    a_tk = link(P(x_t <= k)),

are equal across years. Items with c >= 4 categories give (T - 1)(c - 3)
restrictions. Affine threshold drift is observationally equivalent to a change
in the latent mean and scale, so this check detects only non-affine drift, and
a rejection can also reflect a change in the shape of the latent margin.
"""

from collections import defaultdict
from typing import Literal

import numpy as np
import polars as pl
from scipy.special import logit, ndtri
from scipy.stats import chi2, norm

from polarization.data.design import SurveyYear, prepare_years
from polarization.data.survey import Survey

type Link = Literal["probit", "logit"]

MIN_CATEGORIES = 4


def _linked(p: np.ndarray, link: Link) -> tuple[np.ndarray, np.ndarray]:
    """Return Linked Cumulative Proportions and Their Derivatives."""
    if link == "probit":
        a = ndtri(p)
        return a, 1 / norm.pdf(a)

    return logit(p), 1 / (p * (1 - p))


def _spacing(
    design: SurveyYear,
    row: int,
    link: Link,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Estimate One Item-Year's Normalized Spacings and Their Design Covariance."""
    x = design.answers[row]
    answered = x >= 0
    total = design.weights[answered].sum()
    below = (x[:, None] <= np.arange(design.categories[row] - 1)) & answered[:, None]
    p = design.weights @ below / total

    # an empty category makes two cuts coincide or one infinite
    if not (0 < p[0] and p[-1] < 1 and (np.diff(p) > 0).all()):
        return None

    a, slope = _linked(p, link)
    influence = design.cluster_totals((below - answered[:, None] * p) / total) * slope

    width = a[-1] - a[0]
    h = (a[1:-1] - a[0]) / width
    jacobian = np.zeros((len(h), len(a)))
    jacobian[:, 0] = (h - 1) / width
    jacobian[:, -1] = -h / width
    jacobian[:, 1:-1] = np.eye(len(h)) / width
    spread = influence @ jacobian.T
    covariance = spread.T @ spread

    # too few clusters leave some spacing contrast without sampling variance
    if np.linalg.matrix_rank(covariance) < len(h):
        return None

    return h, covariance


def _homogeneity(spacings: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Wald Statistic for Equal Spacings Around Their Precision-Weighted Mean."""
    precisions = [np.linalg.inv(covariance) for _, covariance in spacings]
    pooled = np.linalg.solve(
        sum(precisions),
        sum(precision @ h for precision, (h, _) in zip(precisions, spacings)),
    )
    return float(
        sum(
            (h - pooled) @ precision @ (h - pooled)
            for precision, (h, _) in zip(precisions, spacings)
        )
    )


def invariance_checks(survey: Survey, link: Link = "probit") -> pl.DataFrame:
    """Test Equal Normalized Cut Spacings Across Years for Every Eligible Item.

    Item-years with an empty category or a singular design covariance carry no
    spacing and are listed in `dropped`, so each test covers only the retained
    `years`. Items with fewer than two retained years are omitted.
    """
    spacings: defaultdict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = defaultdict(
        dict
    )
    dropped: defaultdict[str, list[int]] = defaultdict(list)

    for design in prepare_years(survey):
        for row in np.flatnonzero(design.categories >= MIN_CATEGORIES):
            item = str(design.items[row])
            estimate = _spacing(design, int(row), link)

            if estimate is None:
                dropped[item].append(design.year)
            else:
                spacings[item][design.year] = estimate

    rows = [
        (
            item,
            link,
            list(years),
            dropped[item],
            statistic := _homogeneity(list(years.values())),
            df := (len(years) - 1) * len(next(iter(years.values()))[0]),
            chi2.sf(statistic, df),
        )
        for item, years in sorted(spacings.items())
        if len(years) > 1
    ]
    return pl.DataFrame(
        rows,
        schema={
            "item": pl.String,
            "link": pl.String,
            "years": pl.List(pl.Int64),
            "dropped": pl.List(pl.Int64),
            "statistic": pl.Float64,
            "df": pl.Int64,
            "p_value": pl.Float64,
        },
        orient="row",
    )
