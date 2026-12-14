from dataclasses import dataclass
from functools import cache

import numpy as np
import polars as pl
import pytest

from polarization.data.simulated import (
    INDEPENDENT,
    WEIGHTED,
    Design,
    SimulationConfig,
    Truth,
    simulate,
)
from polarization.data.survey import Survey
from polarization.estimators.groups import fit_groups
from polarization.estimators.two_stage import TwoStageFit, fit_two_stage
from polarization.reporting import (
    estimand_draws,
    estimand_quantiles,
    group_draws,
    hyperparameter_summary,
)

YEARS = (1988, 1989, 1991, 1994, 1995, 1997, 2000, 2001, 2003, 2006, 2007, 2009)
ITEMS = {f"item_{j:02d}": 2 if j % 2 == 0 else 3 + j % 3 for j in range(16)}
REPLICATIONS = 32
DRAWS = 2000

DESIGNS = {
    "paired strata": Design(
        cluster_size=25,
        psus_per_stratum=2,
        weight_dispersion=0.35,
        intracluster_correlation=0.05,
    ),
    "unstratified psus": Design(
        cluster_size=25,
        weight_dispersion=0.35,
        intracluster_correlation=0.05,
    ),
    "weighted": WEIGHTED,
    "independent": INDEPENDENT,
}


@dataclass(frozen=True)
class Replication:
    seed: int
    survey: Survey
    truth: Truth
    fit: TwoStageFit


@cache
def replicate(design: str) -> tuple[Replication, ...]:
    """Fit the Two-Stage Model to Independent Surveys Under One Design."""
    replications = []

    for seed in range(REPLICATIONS):
        survey, truth = simulate(
            SimulationConfig(
                years=YEARS,
                items=ITEMS,
                respondents_per_year=2500,
                omega=0.08,
                psi=0.08 * np.sqrt(0.7),
                seed=seed,
                design=DESIGNS[design],
            )
        )
        fit = fit_two_stage(survey, np.random.default_rng(1000 + seed))
        replications.append(Replication(seed, survey, truth, fit))

    return tuple(replications)


@pytest.fixture(scope="module")
def replications() -> pl.DataFrame:
    rows = []

    for replication in replicate("independent"):
        truth, fit = replication.truth, replication.fit
        rng = np.random.default_rng(2000 + replication.seed)
        lower, upper = np.quantile(
            fit.posterior.draw(rng, DRAWS)[:, 1:], [0.05, 0.95], axis=0
        )
        binary = [ITEMS[name] == 2 for name in truth.items]
        covered = (lower <= truth.s[1:]) & (truth.s[1:] <= upper)
        summary = estimand_quantiles(fit, rng, DRAWS)
        means = hyperparameter_summary(fit.posterior.hyperparameters)["mean"]
        intervals = summary.filter(pl.col("estimand") == "squared_norm")
        norm = (truth.sigma**2).sum(axis=(1, 2))
        hits = (intervals["p05"].to_numpy() <= norm) & (
            norm <= intervals["p95"].to_numpy()
        )
        rows.append(
            (
                means[0] - truth.omega,
                means[1] - truth.psi,
                covered[:, binary].mean(),
                hits[1:].mean(),
                hits[0],
            )
        )

    return pl.DataFrame(
        rows, schema=["omega_bias", "psi_bias", "binary", "norm", "base"], orient="row"
    )


@pytest.fixture(scope="session", params=list(DESIGNS))
def design(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(scope="session")
def estimand_recovery(design: str) -> pl.DataFrame:
    """Summarize Each Replication's Posterior Draws Next to the True Values.

    Rows are keyed by seed, year, and estimand, for every estimand with a true
    value. Years where normalization fixes an estimand, such as the base-year
    trace, have zero-width intervals.
    """
    value = pl.col("value")
    frames = []

    for replication in replicate(design):
        survey, fit = replication.survey, replication.fit
        rng = np.random.default_rng(3000 + replication.seed)
        groups = {"party": fit_groups(survey, fit.first_stage, "party")}
        draws = pl.concat(
            [
                estimand_draws(fit, rng, DRAWS),
                group_draws(fit, groups, rng, DRAWS).drop("grouping"),
            ]
        )
        frames.append(
            draws.group_by("year", "estimand")
            .agg(
                p05=value.quantile(0.05, "linear"),
                p50=value.median(),
                p95=value.quantile(0.95, "linear"),
                sd=value.std(),
            )
            .join(
                replication.truth.estimands().rename({"value": "truth"}),
                on=["year", "estimand"],
                validate="1:1",
            )
            .with_columns(seed=pl.lit(replication.seed))
        )

    return pl.concat(frames)
