from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import ndtri

from polarization.data.survey import Survey

type FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SimulationConfig:
    years: tuple[int, ...]
    items: dict[str, int]
    respondents_per_year: int | tuple[int, ...] = 2000
    delta_bar: float = 0.0
    omega: float = 0.05
    psi: float = 0.05
    seed: int = 0
    missing_rate: float = 0.0
    clustered: bool = False

    def __post_init__(self) -> None:
        if not self.years or any(b <= a for a, b in pairwise(self.years)):
            raise ValueError("Years Must Be Nonempty and Increasing")

        if not self.items or min(self.items.values()) < 2:
            raise ValueError("Provide Items With at Least Two Categories")

        if len(self.sample_sizes) != len(self.years) or min(self.sample_sizes) < 1:
            raise ValueError("Provide a Positive Sample Size for Each Year")

        if not 0 <= self.missing_rate <= 1:
            raise ValueError("Missing Rate Must Be Between Zero and One")

        if self.omega < 0 or self.psi < 0:
            raise ValueError("Walk Dispersions Must Be Nonnegative")

    @property
    def sample_sizes(self) -> tuple[int, ...]:
        if isinstance(self.respondents_per_year, int):
            return (self.respondents_per_year,) * len(self.years)

        return self.respondents_per_year


@dataclass(frozen=True)
class Truth:
    """Index Arrays by Year Then Item, With Delta Indexed by Departure Year."""

    years: tuple[int, ...]
    items: tuple[str, ...]
    tau: dict[str, FloatArray]
    mu: FloatArray
    s: FloatArray
    R: FloatArray
    delta: FloatArray
    delta_bar: float
    omega: float
    psi: float


def draw_parameters(config: SimulationConfig) -> Truth:
    """Draw Invariant Cutpoints, Gaussian Margins, Correlations, and Walk."""
    rng = np.random.default_rng(np.random.SeedSequence(config.seed).spawn(2)[0])
    items = tuple(sorted(config.items))
    q = len(items)
    n_years = len(config.years)
    tau = {
        item: ndtri(rng.dirichlet(np.full(config.items[item], 20.0)).cumsum()[:-1])
        for item in items
    }
    mu = np.zeros((n_years, q))
    s = np.zeros_like(mu)
    R = np.empty((n_years, q, q))
    delta = np.empty(n_years - 1)
    loadings = rng.normal(0, 0.5, size=(q, min(3, q)))

    for t in range(n_years):
        if t:
            h = config.years[t] - config.years[t - 1]
            loadings += rng.normal(0, 0.04 * np.sqrt(h), size=loadings.shape)
            mu[t] = mu[t - 1] + rng.normal(0, 0.07 * np.sqrt(h), size=q)
            delta[t - 1] = rng.normal(config.delta_bar, config.psi / np.sqrt(h))
            innovation = np.linalg.cholesky(R[t - 1] ** 2) @ rng.standard_normal(q)
            s[t] = s[t - 1] + h * delta[t - 1] + np.sqrt(h) * config.omega * innovation

        covariance = loadings @ loadings.T + np.eye(q)
        scale = np.sqrt(np.diag(covariance))
        R[t] = covariance / np.outer(scale, scale)
        np.fill_diagonal(R[t], 1.0)

    return Truth(
        years=config.years,
        items=items,
        tau=tau,
        mu=mu,
        s=s,
        R=R,
        delta=delta,
        delta_bar=config.delta_bar,
        omega=config.omega,
        psi=config.psi,
    )


def simulate(config: SimulationConfig) -> tuple[Survey, Truth]:
    """Draw Independent Cross-Sections From the Ordered Probit Model."""
    truth = draw_parameters(config)
    rng = np.random.default_rng(np.random.SeedSequence(config.seed).spawn(2)[1])
    return simulate_responses(truth, config, rng), truth


def simulate_responses(
    truth: Truth, config: SimulationConfig, rng: np.random.Generator
) -> Survey:
    """Draw a Survey From Fixed Parameters Using the Configured Sampling Design."""
    if config.years != truth.years or config.items != {
        item: len(truth.tau[item]) + 1 for item in truth.items
    }:
        raise ValueError("Simulation Years and Items Must Match the Truth")

    respondents = []
    responses = []
    q = len(truth.items)
    names = pl.Series("item", truth.items)
    items = (
        pl.DataFrame({"year": config.years})
        .join(
            pl.DataFrame(
                {"item": names, "n_categories": [config.items[j] for j in truth.items]}
            ),
            how="cross",
            validate="m:m",
        )
        .with_columns(
            pl.lit(None, pl.String).alias(col) for col in ("label", "text", "topic")
        )
    )

    for t, (year, n) in enumerate(zip(config.years, config.sample_sizes, strict=True)):
        ids = np.arange(n)
        z = rng.standard_normal((n, q)) @ np.linalg.cholesky(truth.R[t]).T
        z = truth.mu[t] + np.exp(truth.s[t] / 2) * z
        x = np.column_stack(
            [
                np.searchsorted(truth.tau[item], z[:, j]) + 1
                for j, item in enumerate(truth.items)
            ]
        )
        person, item = np.nonzero(rng.random((n, q)) >= config.missing_rate)
        responses.append(
            pl.DataFrame(
                {
                    "respondent_id": person,
                    "item": names.gather(item),
                    "response": x[person, item],
                }
            )
            .with_columns(year=pl.lit(year, pl.Int64))
            .select("year", "respondent_id", "item", "response")
        )

        people = pl.DataFrame(
            {
                "respondent_id": ids,
                "weight": rng.lognormal(0, 0.35, n) if config.clustered else np.ones(n),
            }
        ).with_columns(
            year=pl.lit(year, pl.Int64),
            psu=pl.Series(rng.permutation(ids) // 20).cast(pl.String)
            if config.clustered
            else pl.lit(None, pl.String),
            form=pl.lit(None, pl.String),
        )
        people = people.with_columns(
            stratum=(pl.col("psu").cast(pl.Int64) // 3).cast(pl.String)
        )
        respondents.append(
            people.select("year", "respondent_id", "weight", "stratum", "psu", "form")
        )

    return Survey(pl.concat(respondents), items, pl.concat(responses))
