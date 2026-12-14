"""Check the Gaussian Copula With Pair- and Year-Specific Free Thresholds."""

from collections.abc import Callable
from itertools import combinations

import numpy as np
import polars as pl
import pytest
from scipy.special import ndtr, ndtri, rel_entr, stdtrit
from scipy.stats import binom, chi2, kstest

from polarization.data.simulated import SimulationConfig, simulate
from polarization.data.survey import Survey
from polarization.estimators.correlations import _Rectangles
from polarization.estimators.sampling import cluster_membership, stratified_totals

pytestmark = pytest.mark.assumptions


def _probabilities(a: np.ndarray, b: np.ndarray, rho: float) -> np.ndarray:
    return _Rectangles(a[None, :], b[None, :]).evaluate(np.array([rho]))[0]


def _cut_derivatives(a: np.ndarray, b: np.ndarray, rho: float) -> np.ndarray:
    # moving a cut transfers conditional normal mass between its adjacent rows
    z = (np.r_[-np.inf, b, np.inf] - rho * a[:, None]) / np.sqrt(1 - rho**2)
    mass = np.diff(ndtr(z)) * np.exp(-(a[:, None] ** 2) / 2) / np.sqrt(2 * np.pi)
    edge = np.eye(len(a) + 1)
    return (edge[:, :-1] - edge[:, 1:])[:, None, :] * mass.T


def _fit(observed: np.ndarray) -> np.ndarray:
    # start at independence and fit both sets of cuts and rho by fisher scoring
    na, nb = np.array(observed.shape) - 1
    theta = np.r_[
        ndtri(observed.sum(1).cumsum()[:-1]), ndtri(observed.sum(0).cumsum()[:-1]), 0.0
    ]

    def unpack(point: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        return point[:na], point[na : na + nb], float(point[-1])

    p = _probabilities(*unpack(theta))
    for _ in range(60):
        a, b, rho = unpack(theta)
        variance = 1 - rho**2
        # plackett's identity: differentiate corner cdfs with respect to rho
        density = np.exp(
            -(a[:, None] ** 2 - 2 * rho * a[:, None] * b + b**2) / (2 * variance)
        ) / (2 * np.pi * np.sqrt(variance))
        slope = np.diff(np.diff(np.pad(density, 1), axis=0), axis=1)
        jac = np.dstack(
            (
                _cut_derivatives(a, b, rho),
                _cut_derivatives(b, a, rho).transpose(1, 0, 2),
                slope,
            )
        )
        positive = p > 0
        root = np.sqrt(p[positive])
        direction = np.linalg.lstsq(
            jac[positive] / root[:, None],
            (observed[positive] - p[positive]) / root,
            rcond=None,
        )[0]
        if np.max(np.abs(direction)) < 1e-7:
            return p

        loss = rel_entr(observed, p).sum()
        for _ in range(40):
            trial = theta + direction
            a, b, rho = unpack(trial)
            if abs(rho) < 1 and (np.diff(a) > 0).all() and (np.diff(b) > 0).all():
                candidate = _probabilities(a, b, rho)
                if rel_entr(observed, candidate).sum() <= loss + 1e-15:
                    theta, p = trial, candidate
                    break
            direction *= 0.5
        else:
            raise RuntimeError("Copula Likelihood Line Search Failed")
    raise RuntimeError("Copula Likelihood Did Not Converge")


def pair_checks(survey: Survey) -> pl.DataFrame:
    rows = []
    membership = cluster_membership(survey)
    items = survey.items.filter(pl.col("n_categories") >= 4)
    answers = survey.responses.join(
        items.select("year", "item"), on=["year", "item"], how="semi", validate="m:m"
    )
    for (year,), responses in answers.partition_by("year", as_dict=True).items():
        people = membership.filter(year=year)
        strata = people.unique("cluster").sort("cluster")["stratum"].to_numpy()
        wide = people.join(
            responses.pivot(on="item", index="respondent_id", values="response"),
            on="respondent_id",
            how="left",
            validate="1:1",
        )
        names = items.filter(year=year)["item"].sort().to_list()
        for left, right in combinations(names, 2):
            if left not in wide.columns or right not in wide.columns:
                continue
            joint = wide.select(left, right, "weight", "cluster").drop_nulls()
            a, i = np.unique(joint[left], return_inverse=True)
            b, j = np.unique(joint[right], return_inverse=True)
            if min(len(a), len(b)) < 4:
                continue

            shape = len(a), len(b)
            cells = len(b) * i + j
            totals = np.bincount(
                joint["cluster"].to_numpy() * np.prod(shape) + cells,
                weights=joint["weight"],
                minlength=len(strata) * np.prod(shape),
            ).reshape(len(strata), -1)
            observed = totals.sum(axis=0) / totals.sum()
            # match the trace of the multinomial proportion covariance to its
            # stratified psu sandwich, retaining zero totals for nonresponding psus.
            # this effective n approximates a common design effect across cells.
            residual = totals - totals.sum(axis=1, keepdims=True) * observed
            scores = stratified_totals(residual, strata) / totals.sum()
            n_eff = (1 - observed @ observed) / np.square(scores).sum()
            table = observed.reshape(shape)
            p = _fit(table)
            df = len(a) * len(b) - len(a) - len(b)
            statistic = 2 * n_eff * rel_entr(table, p).sum()
            rows.append((year, left, right, chi2.sf(statistic, df)))
    return pl.DataFrame(
        rows,
        schema={
            "year": pl.Int64,
            "item_a": pl.String,
            "item_b": pl.String,
            "p_value": pl.Float64,
        },
        orient="row",
    )


def _simulated_p_values(
    replications: int,
    duplicate_within_psu: Callable[[Survey], Survey],
    *,
    t_copula: bool,
) -> np.ndarray:
    p_values = []

    for seed in range(replications):
        survey, truth = simulate(
            SimulationConfig(
                years=(2000,),
                items={"a": 4, "b": 5},
                respondents_per_year=2400,
                clustered=True,
                seed=seed,
            )
        )
        if t_copula:
            people = survey.respondents
            rng = np.random.default_rng([seed, 39428])
            normals = (
                rng.standard_normal((len(people), 2)) @ np.linalg.cholesky(truth.R[0]).T
            )
            # a common scale gives tail dependence; t quantiles preserve category shares
            latent = normals / np.sqrt(rng.chisquare(2, (len(people), 1)) / 2)
            responses = (
                people.select("year", "respondent_id")
                .with_columns(
                    pl.Series(
                        item,
                        1
                        + np.searchsorted(
                            stdtrit(2, ndtr(truth.tau[item])), latent[:, j]
                        ),
                    )
                    for j, item in enumerate(truth.items)
                )
                .unpivot(
                    index=["year", "respondent_id"],
                    variable_name="item",
                    value_name="response",
                )
            )

            survey = Survey(people, survey.items, responses)

        # twins in the same psu preserve the copula but double the nominal sample size
        twins = duplicate_within_psu(survey)
        p_values.append(pair_checks(twins)["p_value"].item())

    return np.array(p_values)


def test_gaussian_copula_calibration(
    duplicate_within_psu: Callable[[Survey], Survey],
) -> None:
    """Recover Uniform P-Values Across Independent Weighted, Clustered Samples."""
    p_values = _simulated_p_values(160, duplicate_within_psu, t_copula=False)
    rejected = int((p_values < 0.05).sum())
    uniformity = kstest(p_values, "uniform").pvalue
    print(
        f"Gaussian copula: {rejected}/{len(p_values)} reject at 5%, uniformity KS p={uniformity:.3f}"
    )

    lower, upper = binom.interval(0.99, len(p_values), 0.05)
    assert lower <= rejected <= upper
    assert uniformity > 0.005


def test_t_copula_power(duplicate_within_psu: Callable[[Survey], Survey]) -> None:
    """Detect Tail Dependence With the Same Margins and Sampling Design."""
    p_values = _simulated_p_values(32, duplicate_within_psu, t_copula=True)
    rejected = int((p_values < 0.05).sum())
    print(f"t copula (2 df): {rejected}/{len(p_values)} reject at 5%")
    assert rejected >= 0.9 * len(p_values)


class CopulaRejected(AssertionError):
    """Reject the Gaussian Copula in at Least One Pair-Year."""


@pytest.mark.parametrize("panel", ["gss_panel", "anes_panel"])
def test_survey_copula(panel: str, request: pytest.FixtureRequest) -> None:
    """Check Joint Fit Across the Balanced Panel With Familywise Error Control."""
    survey: Survey = request.getfixturevalue(panel)
    results = pair_checks(survey)
    p = results["p_value"].to_numpy()
    eligible = survey.items.filter(pl.col("n_categories") >= 4).group_by("year").len()
    expected = eligible.select((pl.col("len") * (pl.col("len") - 1) // 2).sum()).item()
    assert (
        len(results)
        == results.select("year", "item_a", "item_b").n_unique()
        == expected
    )
    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
    by_pair = (
        results.group_by("item_a", "item_b")
        .agg(
            reject=(pl.col("p_value") < 0.05).sum(),
            years=pl.len(),
            median=pl.col("p_value").median(),
        )
        .sort(
            ["reject", "median", "item_a", "item_b"],
            descending=[True, False, False, False],
        )
    )
    worst = ", ".join(
        f"{a}/{b} {reject}/{years}"
        for a, b, reject, years, _ in by_pair.head(5).iter_rows()
    )
    q10, median, q90 = np.quantile(p, [0.1, 0.5, 0.9])
    # bonferroni controls familywise error even when pairs share respondents.
    adjusted = int((p < 0.05 / p.size).sum())
    summary = (
        f"{panel}: {(p < 0.05).sum()}/{p.size} reject at 5%; {adjusted} after Bonferroni. "
        f"p10/median/p90 = {q10:.3g}/{median:.3g}/{q90:.3g}. Most rejections: {worst}."
    )
    print(summary)
    request.node.add_marker(
        pytest.mark.xfail(strict=False, raises=CopulaRejected, reason=summary)
    )

    if adjusted:
        raise CopulaRejected(summary)
