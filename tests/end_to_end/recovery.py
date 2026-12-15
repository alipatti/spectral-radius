"""Simulate, Fit, and Score Replications for the Recovery Suite.

A scenario pairs a population, which turns each seed into a truth, with a
sampling design and fielding. Each scenario owns a block of seeds, so pooling
the scenarios of a population averages over independent truths, and the
replications of two versions of the estimator pair up seed by seed. Print the
recovery table for the current checkout with

    uv run python tests/end_to_end/recovery.py [scenario ...]
"""

import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cache

import numpy as np
import polars as pl

from polarization.data.simulated import (
    INDEPENDENT,
    WEIGHTED,
    Design,
    Fielding,
    SimulationConfig,
    draw_parameters,
    simulate,
)
from polarization.data.survey import Survey
from polarization.estimators.correction import Correction
from polarization.estimators.groups import fit_groups
from polarization.estimators.two_stage import TwoStageFit, fit_two_stage
from polarization.reporting import estimand_draws, group_draws

YEARS = (1988, 1989, 1991, 1994, 1995, 1997, 2000, 2001, 2003, 2006, 2007, 2009)
ITEMS = {f"item_{j:02d}": 2 if j % 2 == 0 else 3 + j % 3 for j in range(16)}
REPLICATIONS = 24
DRAWS = 1000

# items the realistic fielding leaves out of some years, so balancing drops them
PARTIAL_ITEMS = {"item_16": 3, "item_17": 2}
UNFIELDED = frozenset({("item_16", 1994), ("item_16", 2001), ("item_17", 2009)})

CLUSTERED = Design(
    cluster_size=25,
    weight_dispersion=0.35,
    intracluster_correlation=0.05,
    party_intracluster_correlation=0.1,
)
STRATIFIED = Design(
    cluster_size=25,
    psus_per_stratum=2,
    weight_dispersion=0.35,
    intracluster_correlation=0.05,
    party_intracluster_correlation=0.1,
    stratification=0.7,
)


@dataclass(frozen=True)
class Population:
    """Fix the Parameters That Each Seed's Truth Is Drawn From."""

    items: Mapping[str, int] = field(default_factory=lambda: ITEMS)
    party_correlation: tuple[float, float] = (0.4, 0.8)
    party_missing_rate: float = 0.0

    def config(self, seed: int) -> SimulationConfig:
        return SimulationConfig(
            years=YEARS,
            items=dict(self.items),
            omega=0.08,
            psi=0.08 * np.sqrt(0.7),
            seed=seed,
            party_correlation=self.party_correlation,
            party_missing_rate=self.party_missing_rate,
        )


POPULATIONS = {
    "base": Population(),
    "high signal": Population(party_correlation=(0.6, 0.9)),
    "realistic": Population(items=ITEMS | PARTIAL_ITEMS, party_missing_rate=0.05),
}


@dataclass(frozen=True)
class Scenario:
    """Draw Surveys From a Population Under One Design and Fielding."""

    population: str
    design: Design = INDEPENDENT
    fielding: Fielding = field(default_factory=Fielding)
    respondents_per_year: int | tuple[int, ...] = 2500
    weighted: bool = True
    """Whether the fit uses the design weights."""
    first_seed: int = 0
    replications: int = REPLICATIONS

    @property
    def seeds(self) -> range:
        return range(self.first_seed, self.first_seed + self.replications)

    def config(self, seed: int) -> SimulationConfig:
        return replace(
            POPULATIONS[self.population].config(seed),
            design=self.design,
            fielding=self.fielding,
            respondents_per_year=self.respondents_per_year,
        )


INFORMATIVE = Design(selection=1.5)

# the unweighted fit reuses the informative design's first seeds, so the two
# pair up
SCENARIOS = {
    "independent": Scenario("base"),
    "weighted": Scenario("base", WEIGHTED, first_seed=100),
    "stratified psus": Scenario("base", STRATIFIED, first_seed=200),
    "unstratified psus": Scenario("base", CLUSTERED, first_seed=300),
    "informative": Scenario("base", INFORMATIVE, first_seed=400),
    "informative unweighted": Scenario(
        "base", INFORMATIVE, weighted=False, first_seed=400, replications=8
    ),
    "high signal": Scenario("high signal", first_seed=500),
    "realistic": Scenario(
        "realistic",
        STRATIFIED,
        Fielding(short_form_share=0.5, short_form_skips=4, unfielded=UNFIELDED),
        respondents_per_year=(1600, 2400, 1800, 3000, 2000, 2600) * 2,
        first_seed=600,
    ),
}


def posterior_summary(
    survey: Survey, seed: int, correction: Correction = "iterated"
) -> tuple[pl.DataFrame, TwoStageFit]:
    """Fit Both Stages and the Party Means, Then Summarize Each Estimand's Draws.

    Bias corrections enter here, so that every scenario and test picks them up.
    """
    fit = fit_two_stage(
        survey, np.random.default_rng(1000 + seed), correction=correction
    )
    rng = np.random.default_rng(3000 + seed)
    groups = {"party": fit_groups(survey, fit.first_stage, "party")}
    draws = pl.concat(
        [
            estimand_draws(fit, rng, DRAWS),
            group_draws(fit, groups, rng, DRAWS).drop("grouping"),
        ]
    )
    value = pl.col("value")
    summary = draws.group_by("year", "estimand").agg(
        p05=value.quantile(0.05, "linear"),
        p50=value.median(),
        p95=value.quantile(0.95, "linear"),
        sd=value.std(),
        # the bias correction can push a few draws of a share near zero below
        # it, so the log-scale spread drops them
        log_sd=value.filter(value > 0).log().std(),
    )
    return summary, fit


@cache
def targets(population: str, seed: int, items: tuple[str, ...]) -> pl.DataFrame:
    """List True and Pseudo-True Values of Every Estimand for One Seed."""
    truth = draw_parameters(POPULATIONS[population].config(seed))
    return truth.restricted(items).estimands()


@dataclass(frozen=True)
class Replication:
    """Hold One Fit's Estimand Summaries and Walk Checks Keyed by Scenario and Seed."""

    estimands: pl.DataFrame
    walk: pl.DataFrame


@cache
def run_replication(
    name: str, seed: int, correction: Correction = "iterated"
) -> Replication:
    """Simulate One Survey, Fit It, and Line Its Summaries Up With the Targets."""
    scenario = SCENARIOS[name]
    survey, truth = simulate(scenario.config(seed))
    survey = survey.balanced(YEARS[0])

    if not scenario.weighted:
        survey = Survey(
            survey.respondents.with_columns(weight=pl.lit(1.0)),
            survey.items,
            survey.responses,
            survey.groups,
        )

    items = tuple(survey.items["item"].unique().sort())
    truth = truth.restricted(items)
    summary, fit = posterior_summary(survey, seed, correction)
    keys = {
        "scenario": name,
        "population": scenario.population,
        "seed": seed,
        "correction": correction,
    }
    estimands = summary.join(
        targets(scenario.population, seed, items),
        on=["year", "estimand"],
        validate="1:m",
    ).with_columns(**{key: pl.lit(value) for key, value in keys.items()})

    rng = np.random.default_rng(2000 + seed)
    lower, upper = np.quantile(
        fit.posterior.draw(rng, DRAWS)[:, 1:], [0.05, 0.95], axis=0
    )
    covered = (lower <= truth.s[1:]) & (truth.s[1:] <= upper)
    binary = np.array([len(truth.tau[item]) == 1 for item in truth.items])
    hyperparameters = fit.posterior.hyperparameters
    means = hyperparameters.weights @ np.exp(hyperparameters.draws)
    walk = pl.DataFrame(
        {
            **keys,
            "omega_error": means[0] - truth.omega,
            "psi_error": means[1] - truth.psi,
            "binary_coverage": covered[:, binary].mean(),
            "ordered_coverage": covered[:, ~binary].mean(),
        }
    )
    return Replication(estimands, walk)


def replicate(
    name: str, replications: int, correction: Correction = "iterated"
) -> tuple[Replication, ...]:
    """Run the First Replications of a Scenario on Its Own Seeds.

    Replications are cached by seed, so a shorter run reuses a longer one's.
    """
    seeds = SCENARIOS[name].seeds[:replications]
    return tuple(run_replication(name, seed, correction) for seed in seeds)


def recovery(
    names: Iterable[str],
    replications: int | None = None,
    correction: Correction = "iterated",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stack the Estimand Summaries and Walk Checks of Several Scenarios.

    Each scenario runs its own replication count unless `replications` overrides it.
    """
    runs = [
        run
        for name in names
        for run in replicate(
            name, replications or SCENARIOS[name].replications, correction
        )
    ]
    return (
        pl.concat(run.estimands for run in runs),
        pl.concat(run.walk for run in runs),
    )


# standardize the bias of these positive estimands on the log scale. their
# posteriors are right-skewed with a spread that grows with their level, so a
# seed whose estimate runs low also gets a small sd, and the raw score
# (p50 - target) / sd leans negative even for an unbiased estimator. against
# the base pool's pseudo-truth the log scale moves the between share from
# -0.26 to -0.15 sd, the trace share from -0.16 to -0.10, and against the truth
# the squared norm from -0.15 to -0.08 (se 0.04, 0.04, and 0.07)
LOG_SCALE = frozenset(
    {
        "squared_norm",
        "trace",
        "concentration",
        "reinforcement",
        "between_share",
        "within_share",
        "trace_share",
    }
)

# score the posterior median, which the paper reports. quantiles commute with
# the log, so coverage needs no log-scale version
MEDIAN, TARGET = pl.col("p50"), pl.col("value")
STATISTICS = {
    "standardized_bias": pl.when(pl.col("estimand").is_in(LOG_SCALE))
    .then((MEDIAN.log() - TARGET.log()) / pl.col("log_sd"))
    .otherwise((MEDIAN - TARGET) / pl.col("sd")),
    "relative_bias": MEDIAN / TARGET - 1,
    "coverage": TARGET.is_between("p05", "p95"),
}


def summarize(estimands: pl.DataFrame, by: str = "scenario") -> pl.DataFrame:
    """Average Errors Within Each Seed, Then Across Seeds With Monte Carlo SEs.

    Errors within a seed move together across years and across scenarios that
    share its truth, so seeds are the independent units. Years whose value
    normalization fixes are left out.
    """
    keys = [by, "estimand", "target"]
    statistic = pl.col(*STATISTICS)
    return (
        estimands.filter(pl.col("p95") > pl.col("p05"))
        .group_by(*keys, "seed")
        .agg(**{name: value.mean() for name, value in STATISTICS.items()})
        .group_by(keys)
        .agg(
            pl.len().alias("replications"),
            statistic.mean(),
            (statistic.std() / pl.len().sqrt()).name.suffix("_se"),
        )
        .select(
            *keys,
            "replications",
            *(f"{name}{suffix}" for name in STATISTICS for suffix in ("", "_se")),
        )
        .sort(keys)
    )


def recovery_table(
    names: Iterable[str] = SCENARIOS,
    replications: int | None = None,
    by: str = "scenario",
) -> pl.DataFrame:
    """Tabulate Bias and Coverage of Each Estimand Against Each Target."""
    return summarize(recovery(names, replications)[0], by)


def pooled_scenarios(population: str) -> list[str]:
    """List a Population's Weighted Scenarios, Whose Fits Should Agree."""
    return [
        name
        for name, scenario in SCENARIOS.items()
        if scenario.population == population and scenario.weighted
    ]


if __name__ == "__main__":
    pl.Config.set_tbl_rows(-1)
    pl.Config.set_tbl_cols(-1)
    pl.Config.set_float_precision(3)
    names = sys.argv[1:] or list(SCENARIOS)
    estimands, walk = recovery(names)
    pooled = [name for name in names if SCENARIOS[name].weighted]
    print(summarize(estimands, "scenario"))
    print(summarize(estimands.filter(pl.col("scenario").is_in(pooled)), "population"))
    print(walk.drop("seed", "population").group_by("scenario").mean())
