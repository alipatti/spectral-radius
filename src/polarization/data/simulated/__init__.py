"""Simulate Repeated Cross-Sections From the Ordered Probit Model.

Each year also draws a standard normal party leaning p, jointly normal with
opinion z ~ N(mu_t, Sigma_t), and cuts it into Democrat, Independent, and
Republican. With c_t = cov(z_t, p), the group means are
E(z - mu_t | g) = c_t lambda_g, where lambda_g is the mean of a standard normal
truncated to the group's interval, so the between covariance is
B_t = c_t c_t' sum_g pi_g lambda_g^2.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import ndtri
from scipy.stats import norm

from polarization.data.groups import GROUPING
from polarization.data.survey import Survey
from polarization.estimands import estimands

type FloatArray = NDArray[np.float64]

PARTIES = ("Democrat", "Independent", "Republican")
PARTY_SHARES = np.array([0.35, 0.3, 0.35])
PARTY_CUTS = ndtri(PARTY_SHARES.cumsum()[:-1])


@dataclass(frozen=True)
class Sample:
    """One Year's Weights and PSU Indices, Null Without Clustering."""

    weights: FloatArray
    psu: NDArray[np.int64] | None


@dataclass(frozen=True)
class Design:
    """Decide How Respondents Fall Into Strata and PSUs and How They Are Weighted."""

    cluster_size: int | None = None
    """Respondents per PSU, or None for independent respondents."""
    psus_per_stratum: int | None = None
    """PSUs per stratum, or None to leave strata null."""
    weight_dispersion: float = 0.0
    """Standard deviation of log weights, unrelated to opinion."""
    intracluster_correlation: float = 0.0
    """Share of each opinion's variance from an effect shared within the PSU."""

    def __post_init__(self) -> None:
        if (self.cluster_size or 1) < 1 or (self.psus_per_stratum or 1) < 1:
            raise ValueError("Cluster and Stratum Sizes Must Be Positive")

        if self.cluster_size is None and (
            self.psus_per_stratum or self.intracluster_correlation
        ):
            raise ValueError("Strata and Intracluster Correlation Need PSUs")

        if not 0 <= self.intracluster_correlation <= 1:
            raise ValueError("Intracluster Correlation Must Be Between Zero and One")

        if self.weight_dispersion < 0:
            raise ValueError("Weight Dispersion Must Be Nonnegative")

    def draw(self, rng: np.random.Generator, n: int) -> Sample:
        """Draw Weights and Assign Respondents to PSUs at Random."""
        weights = (
            rng.lognormal(0, self.weight_dispersion, n)
            if self.weight_dispersion
            else np.ones(n)
        )
        psu = rng.permutation(n) // self.cluster_size if self.cluster_size else None
        return Sample(weights, psu)

    def columns(self, sample: Sample) -> dict[str, pl.Expr | pl.Series]:
        """Label a Sample's Weights, Strata, and PSUs."""
        psu, size = sample.psu, self.psus_per_stratum
        return {
            "weight": pl.Series(sample.weights),
            "stratum": pl.Series(psu // size).cast(pl.String)
            if psu is not None and size
            else pl.lit(None, pl.String),
            "psu": pl.Series(psu).cast(pl.String)
            if psu is not None
            else pl.lit(None, pl.String),
        }


INDEPENDENT = Design()
WEIGHTED = Design(weight_dispersion=0.35)
CLUSTERED = Design(cluster_size=20, psus_per_stratum=3, weight_dispersion=0.35)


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
    design: Design = INDEPENDENT
    party_correlation: tuple[float, float] = (0.4, 0.8)
    """Multiple correlation of party leaning with opinion in the first and last
    year, linear in calendar time between them."""
    party_missing_rate: float = 0.0

    def __post_init__(self) -> None:
        if not self.years or any(b <= a for a, b in pairwise(self.years)):
            raise ValueError("Years Must Be Nonempty and Increasing")

        if not self.items or min(self.items.values()) < 2:
            raise ValueError("Provide Items With at Least Two Categories")

        if len(self.sample_sizes) != len(self.years) or min(self.sample_sizes) < 1:
            raise ValueError("Provide a Positive Sample Size for Each Year")

        if not 0 <= self.missing_rate <= 1 or not 0 <= self.party_missing_rate <= 1:
            raise ValueError("Missing Rate Must Be Between Zero and One")

        if not all(0 <= rho <= 1 for rho in self.party_correlation):
            raise ValueError("Party Correlation Must Be Between Zero and One")

        if self.omega < 0 or self.psi < 0:
            raise ValueError("Walk Dispersions Must Be Nonnegative")

    @property
    def sample_sizes(self) -> tuple[int, ...]:
        if isinstance(self.respondents_per_year, int):
            return (self.respondents_per_year,) * len(self.years)

        return self.respondents_per_year


def scaled_covariance(log_variances: FloatArray, R: FloatArray) -> FloatArray:
    """Scale Correlation Matrices by Their Standard Deviations."""
    scale = np.exp(log_variances / 2)
    return scale[..., :, None] * R * scale[..., None, :]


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
    party_covariance: FloatArray
    """Covariance of each year's opinions with the standard normal party leaning."""
    party_missing_rate: float

    @cached_property
    def sigma(self) -> FloatArray:
        """Latent Opinion Covariance by Year."""
        return scaled_covariance(self.s, self.R)

    @cached_property
    def between(self) -> FloatArray:
        """Covariance of Group Means, With Missing Labels as a Group at the Mean.

        Missing labels are independent of opinion, so that group's mean is zero.
        """
        bounds = np.r_[-np.inf, PARTY_CUTS, np.inf]
        lam = (norm.pdf(bounds[:-1]) - norm.pdf(bounds[1:])) / PARTY_SHARES
        spread = (1 - self.party_missing_rate) * PARTY_SHARES @ lam**2
        c = self.party_covariance
        return spread * c[:, :, None] * c[:, None, :]

    @property
    def within(self) -> FloatArray:
        """Mean Covariance Within Groups."""
        return self.sigma - self.between

    def estimands(self) -> pl.DataFrame:
        """List Every Reported Estimand's True Value by Year in Long Form."""
        sigma, between, within = self.sigma, self.between, self.within
        total, squared_between, squared_within = (
            (m**2).sum(axis=(1, 2)) for m in (sigma, between, within)
        )
        cross = np.einsum("tjk,tjk->t", within, between)
        product = squared_within * squared_between
        values = {
            **vars(estimands(self.s, self.R**2)),
            "between_share": squared_between / total,
            "within_share": squared_within / total,
            "cross_share": 2 * cross / total,
            "trace_share": np.trace(between, axis1=1, axis2=2)
            / np.trace(sigma, axis1=1, axis2=2),
            "alignment": np.divide(
                cross,
                np.sqrt(product),
                out=np.full_like(cross, np.nan),
                where=product > 0,
            ),
        }
        return pl.concat(
            pl.DataFrame({"year": self.years, "estimand": name, "value": value})
            for name, value in values.items()
        )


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
    # party leaning lines up with the base year's first opinion factor
    party_loading = loadings[:, 0].copy()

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

    # c_t = rho_t Sigma_t a / sqrt(a' Sigma_t a), so c_t' Sigma_t^-1 c_t = rho_t^2
    direction = scaled_covariance(s, R) @ party_loading
    first, last = config.party_correlation
    span = config.years[-1] - config.years[0]
    elapsed = np.subtract(config.years, config.years[0]) / (span or 1)
    rho = first + (last - first) * elapsed
    length = np.sqrt(direction @ party_loading)
    party_covariance = (rho / length)[:, None] * direction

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
        party_covariance=party_covariance,
        party_missing_rate=config.party_missing_rate,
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
    deviations = []
    design = config.design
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
        standard = rng.standard_normal((n, q))
        person, item = np.nonzero(rng.random((n, q)) >= config.missing_rate)
        sample = design.draw(rng, n)

        if sample.psu is not None and design.intracluster_correlation:
            # mixing in a shared standard normal keeps each opinion's margin
            shared = rng.standard_normal((sample.psu.max() + 1, q))[sample.psu]
            icc = design.intracluster_correlation
            standard = np.sqrt(1 - icc) * standard + np.sqrt(icc) * shared

        deviation = standard @ np.linalg.cholesky(truth.R[t]).T
        deviation *= np.exp(truth.s[t] / 2)
        deviations.append(deviation)
        z = truth.mu[t] + deviation
        x = np.column_stack(
            [
                np.searchsorted(truth.tau[item], z[:, j]) + 1
                for j, item in enumerate(truth.items)
            ]
        )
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

        respondents.append(
            pl.DataFrame({"respondent_id": np.arange(n)}).select(
                year=pl.lit(year, pl.Int64),
                respondent_id="respondent_id",
                **design.columns(sample),
                form=pl.lit(None, pl.String),
            )
        )

    groups = pl.concat(
        party_groups(truth, year, deviation, rng)
        for year, deviation in zip(config.years, deviations, strict=True)
    )
    return Survey(pl.concat(respondents), items, pl.concat(responses), groups)


def party_groups(
    truth: Truth,
    year: int,
    deviation: FloatArray,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Draw Party Leanings Given Opinions and Cut Them Into Labeled Groups.

    Drawing p from its regression on z keeps the opinions' own draws unchanged.
    """
    t = truth.years.index(year)
    slope = np.linalg.solve(truth.sigma[t], truth.party_covariance[t])
    explained = slope @ truth.party_covariance[t]
    n = len(deviation)
    noise = np.sqrt(max(1 - explained, 0)) * rng.standard_normal(n)
    party = np.array(PARTIES)[np.searchsorted(PARTY_CUTS, deviation @ slope + noise)]
    answered = pl.Series(rng.random(n) >= truth.party_missing_rate)
    return pl.DataFrame({"respondent_id": np.arange(n), "party": party}).select(
        year=pl.lit(year, pl.Int64),
        respondent_id="respondent_id",
        grouping=pl.lit("party", GROUPING),
        group=pl.when(answered).then("party"),
    )
