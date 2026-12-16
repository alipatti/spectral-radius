"""Simulate Repeated Cross-Sections From the Ordered Probit Model.

Each year also draws a standard normal party leaning p, jointly normal with
opinion z ~ N(mu_t, Sigma_t), and cuts it into Democrat, Independent, and
Republican. With c_t = cov(z_t, p), the group means are
E(z - mu_t | g) = c_t lambda_g, where lambda_g is the mean of a standard normal
truncated to the group's interval, so the between covariance is
B_t = c_t c_t' sum_g pi_g lambda_g^2.

Sampling designs change who is drawn and how they cluster, never the target
population: shared PSU effects are mixed in so that every margin stays exact,
strata cut a standard normal stratifier into bins sized like the sample, and
selection that depends on p is undone exactly by inverse-probability weights.
"""

from collections.abc import Collection
from dataclasses import dataclass, field, replace
from functools import cached_property
from itertools import pairwise
from typing import Self

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import expit, ndtr, ndtri
from scipy.stats import norm

from polarization.data.groups import GROUPING
from polarization.data.simulated.camps import (
    Latent,
    normal_scores,
    polychoric_limit,
    standardized_covariance,
)
from polarization.data.survey import Survey
from polarization.estimands import estimands, group_covariance, split
from polarization.estimators.groups import fit_item_means

type FloatArray = NDArray[np.float64]
type IntArray = NDArray[np.int64]
type BoolArray = NDArray[np.bool_]

PARTIES = ("Democrat", "Independent", "Republican")
PARTY_SHARES = np.array([0.35, 0.3, 0.35])
PARTY_CUTS = ndtri(PARTY_SHARES.cumsum()[:-1])

# respondents drawn per sampled one under informative selection, whose
# selection probability averages one half since p is symmetric about zero
POOL_FACTOR = 4

# gauss-legendre nodes per party interval for bivariate normal cell masses
QUADRATURE_NODES = 64

# party leanings beyond this many sds carry negligible mass
TAIL = 9.0

# scales expected cell shares into counts so the group fit's tolerances bind
POPULATION = 1e6

GROUP_ESTIMANDS = (
    "between_share",
    "within_share",
    "cross_share",
    "trace_share",
    "alignment",
)


@dataclass(frozen=True)
class Pool:
    """One Year's Opinion Deviations, Weights, and Design Labels Before Selection."""

    deviation: FloatArray
    weights: FloatArray
    psu: IntArray | None
    stratum: IntArray | None


@dataclass(frozen=True)
class Sample(Pool):
    """One Year's Selected Respondents With Their Party Leanings."""

    party: FloatArray


@dataclass(frozen=True)
class Fielding:
    """Decide Which Items Each Year's Respondents Are Asked.

    The long form asks every item fielded that year, so every pair has joint
    respondents. The short form leaves out a block of items that rotates by
    year.
    """

    short_form_share: float = 0.0
    """Share of respondents given the short form."""
    short_form_skips: int = 0
    """Items the short form leaves out."""
    unfielded: frozenset[tuple[str, int]] = frozenset()
    """Item-years nobody is asked."""

    def __post_init__(self) -> None:
        if not 0 <= self.short_form_share < 1:
            raise ValueError("Short Form Share Must Be in [0, 1)")

        if self.short_form_skips < 0 or bool(self.short_form_skips) != bool(
            self.short_form_share
        ):
            raise ValueError("Give a Short Form Both a Share and Skipped Items")

    def fielded(self, year: int, items: tuple[str, ...]) -> BoolArray:
        return np.array([(item, year) not in self.unfielded for item in items])

    def asked(
        self,
        t: int,
        year: int,
        items: tuple[str, ...],
        n: int,
        rng: np.random.Generator,
    ) -> tuple[BoolArray, pl.Series | pl.Expr]:
        """Mark the Items Each Respondent Is Asked and Label Their Forms."""
        fielded = self.fielded(year, items)

        if not self.short_form_share:
            return np.broadcast_to(fielded, (n, len(items))), pl.lit(None, pl.String)

        k = self.short_form_skips
        skipped = np.isin(np.arange(len(items)), (t * k + np.arange(k)) % len(items))
        short = rng.random(n) < self.short_form_share
        form = pl.Series(np.where(short, "short", "long"))
        return fielded & ~(short[:, None] & skipped), form


def scaled_covariance(log_variances: FloatArray, R: FloatArray) -> FloatArray:
    """Scale Correlation Matrices by Their Standard Deviations."""
    scale = np.exp(log_variances / 2)
    return scale[..., :, None] * R * scale[..., None, :]


def cell_probabilities(
    cuts: FloatArray,
    correlation: float,
    missing_rate: float,
) -> FloatArray:
    """Mass of Each Party-Category Cell for a Standardized Item.

    The item and party leaning are standard bivariate normal, so integrating
    the item's conditional cell masses against the party density within each
    party's interval gives the rectangle probabilities. Missing labels form a
    last group, independent of the item.
    """
    bounds = np.r_[-TAIL, PARTY_CUTS, TAIL]
    nodes, weights = np.polynomial.legendre.leggauss(QUADRATURE_NODES)
    half = np.diff(bounds)[:, None] / 2
    party = bounds[:-1, None] + half * (nodes + 1)
    spread = np.sqrt(1 - correlation**2)
    edges = np.r_[-np.inf, cuts, np.inf]
    conditional = np.diff(ndtr((edges - correlation * party[..., None]) / spread))
    density = half * weights * norm.pdf(party)
    parties = (1 - missing_rate) * np.einsum("gn,gnk->gk", density, conditional)
    return np.vstack([parties, missing_rate * np.diff(ndtr(edges))])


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
    camp_loadings: FloatArray
    """Side of the camps each item takes, +-1 with its party loading."""
    latent: Latent = field(default_factory=Latent)

    @cached_property
    def separation(self) -> FloatArray:
        """Camp Separation by Year."""
        return self.latent.separations(self.years)

    @cached_property
    def spread(self) -> FloatArray:
        """Within-Camp Standard Deviation of Standardized Opinions."""
        return self.latent.spreads(self.years, self.camp_loadings)

    @cached_property
    def standardized_covariance(self) -> FloatArray:
        """Covariance of Opinions Before Scaling by exp(s / 2)."""
        return np.stack(
            [
                standardized_covariance(
                    self.latent, self.R[t], a, self.spread[t], self.camp_loadings
                )
                for t, a in enumerate(self.separation.tolist())
            ]
        )

    @cached_property
    def sigma(self) -> FloatArray:
        """Latent Opinion Covariance by Year."""
        scale = np.exp(self.s / 2)
        return scale[..., :, None] * self.standardized_covariance * scale[..., None, :]

    def camps(
        self,
        deviation: FloatArray,
        t: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Split Correlated Standard Normal Draws Into the Year's Two Camps.

        A Gaussian latent returns the draws untouched, without using `rng`.
        """
        if self.latent.gaussian:
            return deviation

        spread = self.spread[t]
        means = self.separation[t] * self.camp_loadings
        sign = rng.choice([-1.0, 1.0], (len(deviation), 1))
        v = spread * deviation + sign * means
        return normal_scores(v, means, spread) if self.latent.normal_margins else v

    @cached_property
    def party_slope(self) -> FloatArray:
        """Regression Coefficients of Party Leaning on Opinion Deviations."""
        return np.linalg.solve(self.sigma, self.party_covariance[..., None])[..., 0]

    @cached_property
    def party_residual(self) -> FloatArray:
        """Standard Deviation of Party Leaning Given Opinion."""
        explained = np.einsum("tj,tj->t", self.party_slope, self.party_covariance)
        return np.sqrt(np.clip(1 - explained, 0, None))

    @cached_property
    def party_index(self) -> FloatArray:
        """Unit Direction of Standardized Draws Along Which Opinion Predicts Party.

        The first item's direction stands in when opinion is unrelated to party.
        """
        sd = np.exp(self.s / 2)
        roots = np.linalg.cholesky(self.R)
        direction = np.einsum("tjk,tj->tk", roots, sd * self.party_slope)
        direction[np.all(direction == 0, axis=1), 0] = 1
        return direction / np.linalg.norm(direction, axis=1, keepdims=True)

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

    @cached_property
    def pseudo_between(self) -> FloatArray:
        """Population Limit of the Group Estimator's Between Covariance.

        The estimator assumes a common within-group spread, which a truncated
        party leaning breaks. Fitting it to each item-year's exact cell masses,
        with the true cuts, gives the value it converges to.
        """
        m = self.party_missing_rate
        shares = np.r_[(1 - m) * PARTY_SHARES, m]
        groups = slice(None) if m else slice(-1)
        sd = np.exp(self.s / 2)
        result = np.empty_like(self.sigma)

        for t in range(len(self.years)):
            means = np.column_stack(
                [
                    fit_item_means(
                        cuts := (self.tau[item] - self.mu[t, j]) / sd[t, j],
                        POPULATION
                        * cell_probabilities(
                            cuts, self.party_covariance[t, j] / sd[t, j], m
                        )[groups],
                        shares[groups],
                    ).means
                    for j, item in enumerate(self.items)
                ]
            )
            standardized = group_covariance(shares[groups], means)
            result[t] = standardized * np.outer(sd[t], sd[t])

        return result

    @property
    def within(self) -> FloatArray:
        """Mean Covariance Within Groups."""
        return self.sigma - self.between

    def estimands(self, *, pseudo: bool = True) -> pl.DataFrame:
        """List Every Reported Estimand's Target Value by Year in Long Form.

        Rows with target "truth" hold the population values. Rows with target
        "pseudo" hold estimands at a misspecified estimator's population limit,
        so their gap from the truth is the misspecification: the group
        estimands under a Gaussian latent, and the covariance estimands of the
        pairwise Gaussian fit when camps break only the dependence. Group
        estimands assume a Gaussian latent, so camps leave them out.
        """
        gaussian = self.latent.gaussian
        variances = np.diagonal(self.sigma, axis1=-2, axis2=-1)
        correlation = self.sigma / np.sqrt(
            variances[..., :, None] * variances[..., None, :]
        )
        truth = vars(estimands(np.log(variances), correlation**2))
        pseudos = {}

        if gaussian:
            truth |= vars(split(self.sigma, self.between))

        if pseudo and gaussian:
            pseudos = vars(split(self.sigma, self.pseudo_between))

        if pseudo and self.latent.normal_margins and not gaussian:
            pseudos = vars(estimands(self.s, self.pseudo_correlation**2))

        targets = {"truth": truth, **({"pseudo": pseudos} if pseudos else {})}
        return pl.concat(
            pl.DataFrame(
                {"year": self.years, "estimand": name, "target": target, "value": value}
            )
            for target, values in targets.items()
            for name, value in values.items()
        )

    @cached_property
    def pseudo_correlation(self) -> FloatArray:
        """Population Limit of the Pairwise Gaussian Fit Under Normal Margins.

        The fit sees each year's exact cell shares at the true standardized cuts,
        which normal margins let the first stage recover exactly.
        """
        sd = np.exp(self.s / 2)
        return np.stack(
            [
                polychoric_limit(
                    self.R[t],
                    a,
                    self.spread[t],
                    self.camp_loadings,
                    [
                        (self.tau[item] - self.mu[t, j]) / sd[t, j]
                        for j, item in enumerate(self.items)
                    ],
                )
                for t, a in enumerate(self.separation.tolist())
            ]
        )

    def restricted(self, items: Collection[str]) -> Self:
        """Keep Only Some Items, as When a Survey Is Balanced."""
        kept = sorted(items)
        index = np.array([self.items.index(item) for item in kept])
        return replace(
            self,
            items=tuple(kept),
            tau={item: self.tau[item] for item in kept},
            mu=self.mu[:, index],
            s=self.s[:, index],
            R=self.R[:, index][:, :, index],
            party_covariance=self.party_covariance[:, index],
            camp_loadings=self.camp_loadings[index],
        )


def shared_effect(
    draws: FloatArray,
    units: IntArray | None,
    share: float,
    rng: np.random.Generator,
) -> FloatArray:
    """Mix in a Standard Normal Effect Shared Within Units, Keeping Margins."""
    if units is None or not share:
        return draws

    shared = rng.standard_normal((units.max() + 1, draws.shape[1]))[units]
    return np.sqrt(1 - share) * draws + np.sqrt(share) * shared


@dataclass(frozen=True)
class Design:
    """Decide How Respondents Are Selected, Clustered, Stratified, and Weighted.

    A year is drawn in two steps, opinions and then party leanings, so that a
    survey's opinions for every year come before any party draws.
    """

    cluster_size: int | None = None
    """Respondents per PSU, or None for independent respondents."""
    psus_per_stratum: int | None = None
    """PSUs per stratum, or None to leave strata null."""
    weight_dispersion: float = 0.0
    """Standard deviation of log weights, unrelated to opinion."""
    intracluster_correlation: float = 0.0
    """Share of each opinion's variance from an effect shared within the PSU."""
    party_intracluster_correlation: float = 0.0
    """Share of party leaning's residual variance from an effect shared within
    the PSU."""
    stratification: float = 0.0
    """Correlation of the stratifier with the opinion index that best predicts
    party, or zero for strata that are random labels."""
    selection: float = 0.0
    """Slope in party leaning of the log odds of selection, undone by weighting
    each respondent by their inverse selection probability."""

    def __post_init__(self) -> None:
        if (self.cluster_size is not None and self.cluster_size < 1) or (
            self.psus_per_stratum is not None and self.psus_per_stratum < 1
        ):
            raise ValueError("Cluster and Stratum Sizes Must Be Positive")

        if self.cluster_size is None and (
            self.psus_per_stratum
            or self.intracluster_correlation
            or self.party_intracluster_correlation
        ):
            raise ValueError("Strata and Intracluster Correlation Need PSUs")

        if self.stratification and self.psus_per_stratum is None:
            raise ValueError("Stratification Needs Strata")

        if self.selection and self.cluster_size is not None:
            raise ValueError("Informative Selection Needs Independent Respondents")

        shares = (
            self.intracluster_correlation,
            self.party_intracluster_correlation,
            self.stratification,
        )

        if not all(0 <= share <= 1 for share in shares):
            raise ValueError("Correlations Must Be Between Zero and One")

        if self.weight_dispersion < 0:
            raise ValueError("Weight Dispersion Must Be Nonnegative")

    def pool(self, n: int) -> int:
        """Count the Respondents Drawn Before Selection."""
        return POOL_FACTOR * n if self.selection else n

    def draw_opinions(
        self,
        standard: FloatArray,
        truth: Truth,
        t: int,
        rng: np.random.Generator,
    ) -> Pool:
        """Weight, Cluster, and Stratify a Pool and Scale Its Standard Draws."""
        n = len(standard)
        weights = (
            rng.lognormal(0, self.weight_dispersion, n)
            if self.weight_dispersion
            else np.ones(n)
        )
        psu = rng.permutation(n) // self.cluster_size if self.cluster_size else None
        stratum = (
            psu // self.psus_per_stratum
            if psu is not None and self.psus_per_stratum
            else None
        )

        if stratum is not None and self.stratification:
            standard = self._stratify(standard, stratum, truth.party_index[t], rng)

        standard = shared_effect(standard, psu, self.intracluster_correlation, rng)
        deviation = truth.camps(standard @ np.linalg.cholesky(truth.R[t]).T, t, rng)
        return Pool(deviation * np.exp(truth.s[t] / 2), weights, psu, stratum)

    def draw_party(
        self,
        pool: Pool,
        truth: Truth,
        t: int,
        n: int,
        rng: np.random.Generator,
    ) -> tuple[Sample, IntArray]:
        """Draw Party Leanings, Then Select n Respondents and Weight Them.

        Drawing p from its regression on z keeps the opinions' draws unchanged.
        Returns the selected sample and its rows in the pool.
        """
        noise = shared_effect(
            rng.standard_normal((len(pool.weights), 1)),
            pool.psu,
            self.party_intracluster_correlation,
            rng,
        )[:, 0]
        party = pool.deviation @ truth.party_slope[t] + truth.party_residual[t] * noise
        kept, probability = self._select(party, n, rng)
        psu, stratum = (
            None if labels is None else labels[kept]
            for labels in (pool.psu, pool.stratum)
        )
        selected = Sample(
            pool.deviation[kept],
            pool.weights[kept] / probability,
            psu,
            stratum,
            party[kept],
        )
        return selected, kept

    def draw(self, truth: Truth, t: int, n: int, rng: np.random.Generator) -> Sample:
        """Draw One Year's Respondents From the Population."""
        standard = rng.standard_normal((self.pool(n), len(truth.items)))
        return self.draw_party(
            self.draw_opinions(standard, truth, t, rng), truth, t, n, rng
        )[0]

    def _stratify(
        self,
        standard: FloatArray,
        stratum: IntArray,
        direction: FloatArray,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Set the Index Along a Unit Direction From a Stratified Stratifier.

        Each stratum covers the stratifier's quantiles in proportion to its
        sample size, so the strata together sample a standard normal and the
        draws stay standard normal.
        """
        n = len(stratum)
        sizes = np.bincount(stratum)
        starts = np.r_[0, sizes.cumsum()[:-1]][stratum]
        stratifier = ndtri((starts + rng.random(n) * sizes[stratum]) / n)
        r = self.stratification
        index = r * stratifier + np.sqrt(1 - r**2) * rng.standard_normal(n)
        return standard + np.outer(index - standard @ direction, direction)

    def _select(
        self,
        party: FloatArray,
        n: int,
        rng: np.random.Generator,
    ) -> tuple[IntArray, FloatArray]:
        """Keep the First n of the Pool to Pass Selection, With Their Probabilities."""
        if not self.selection:
            return np.arange(n), np.ones(n)

        probability = expit(self.selection * party)
        kept = np.flatnonzero(rng.random(len(party)) < probability)[:n]

        if len(kept) < n:
            raise RuntimeError("Too Few Respondents Selected From the Pool")

        return kept, probability[kept]

    def columns(self, sample: Sample) -> dict[str, pl.Expr | pl.Series]:
        """Label a Sample's Weights, Strata, and PSUs."""
        return {
            "weight": pl.Series(sample.weights),
            **{
                name: pl.lit(None, pl.String)
                if labels is None
                else pl.Series(labels).cast(pl.String)
                for name, labels in (("stratum", sample.stratum), ("psu", sample.psu))
            },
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
    fielding: Fielding = field(default_factory=Fielding)
    party_correlation: tuple[float, float] = (0.4, 0.8)
    """Multiple correlation of party leaning with opinion in the first and last
    year, linear in calendar time between them."""
    party_missing_rate: float = 0.0
    latent: Latent = field(default_factory=Latent)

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
    camp_loadings = np.sign(party_loading)
    separations = config.latent.separations(config.years)
    spreads = config.latent.spreads(config.years, camp_loadings)

    for t in range(n_years):
        if t:
            h = config.years[t] - config.years[t - 1]
            loadings += rng.normal(0, 0.04 * np.sqrt(h), size=loadings.shape)
            mu[t] = mu[t - 1] + rng.normal(0, 0.07 * np.sqrt(h), size=q)
            delta[t - 1] = rng.normal(config.delta_bar, config.psi / np.sqrt(h))
            # scale observations covary through the latent's own correlations,
            # which camps change
            previous = standardized_covariance(
                config.latent,
                R[t - 1],
                separations[t - 1],
                spreads[t - 1],
                camp_loadings,
            )
            sd = np.sqrt(np.diag(previous))
            kernel = (previous / np.outer(sd, sd)) ** 2
            innovation = np.linalg.cholesky(kernel) @ rng.standard_normal(q)
            s[t] = s[t - 1] + h * delta[t - 1] + np.sqrt(h) * config.omega * innovation

        covariance = loadings @ loadings.T + np.eye(q)
        scale = np.sqrt(np.diag(covariance))
        R[t] = covariance / np.outer(scale, scale)
        np.fill_diagonal(R[t], 1.0)

    # c_t = rho_t Sigma_t a / sqrt(a' Sigma_t a), so c_t' Sigma_t^-1 c_t = rho_t^2,
    # with Sigma_t the latent's own covariance, camps included
    standardized = np.stack(
        [
            standardized_covariance(
                config.latent, R[t], separations[t], spreads[t], camp_loadings
            )
            for t in range(n_years)
        ]
    )
    direction = scaled_covariance(s, standardized) @ party_loading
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
        camp_loadings=camp_loadings,
        latent=config.latent,
    )


def simulate(config: SimulationConfig) -> tuple[Survey, Truth]:
    """Draw Independent Cross-Sections From the Ordered Probit Model."""
    truth = draw_parameters(config)
    rng = np.random.default_rng(np.random.SeedSequence(config.seed).spawn(2)[1])
    return simulate_responses(truth, config, rng), truth


def simulate_responses(
    truth: Truth, config: SimulationConfig, rng: np.random.Generator
) -> Survey:
    """Draw a Survey From Fixed Parameters Using the Configured Design and Fielding."""
    if config.years != truth.years or config.items != {
        item: len(truth.tau[item]) + 1 for item in truth.items
    }:
        raise ValueError("Simulation Years and Items Must Match the Truth")

    design, q = config.design, len(truth.items)
    names = pl.Series("item", truth.items)
    pools = []

    for t, n in enumerate(config.sample_sizes):
        standard = rng.standard_normal((design.pool(n), q))
        answered = rng.random(standard.shape) >= config.missing_rate
        pools.append((design.draw_opinions(standard, truth, t, rng), answered))

    respondents, responses, groups = [], [], []

    for t, (year, n, (pool, answered)) in enumerate(
        zip(config.years, config.sample_sizes, pools, strict=True)
    ):
        sample, kept = design.draw_party(pool, truth, t, n, rng)
        groups.append(party_groups(year, sample.party, truth.party_missing_rate, rng))
        asked, form = config.fielding.asked(t, year, truth.items, n, rng)
        person, item = np.nonzero(asked & answered[kept])
        z = truth.mu[t] + sample.deviation
        x = np.column_stack(
            [
                np.searchsorted(truth.tau[name], z[:, j]) + 1
                for j, name in enumerate(truth.items)
            ]
        )
        responses.append(
            pl.DataFrame(
                {
                    "respondent_id": person,
                    "item": names.gather(item),
                    "response": x[person, item],
                }
            ).select(
                year=pl.lit(year, pl.Int64),
                respondent_id="respondent_id",
                item="item",
                response="response",
            )
        )
        respondents.append(
            pl.DataFrame({"respondent_id": np.arange(n)}).select(
                year=pl.lit(year, pl.Int64),
                respondent_id="respondent_id",
                **design.columns(sample),
                form=form,
            )
        )

    unfielded = pl.DataFrame(
        list(config.fielding.unfielded),
        schema={"item": pl.String, "year": pl.Int64},
        orient="row",
    )
    items = (
        pl.DataFrame({"year": config.years}, schema={"year": pl.Int64})
        .join(
            pl.DataFrame(
                {"item": names, "n_categories": [config.items[j] for j in truth.items]}
            ),
            how="cross",
        )
        .join(unfielded, on=["year", "item"], how="anti")
        .with_columns(
            pl.lit(None, pl.String).alias(col) for col in ("label", "text", "topic")
        )
    )
    return Survey(
        pl.concat(respondents),
        items,
        pl.concat(responses),
        pl.concat(groups),
    )


def party_groups(
    year: int,
    party: FloatArray,
    missing_rate: float,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Cut Party Leanings Into Labeled Groups, Dropping Labels at Random."""
    n = len(party)
    labels = np.array(PARTIES)[np.searchsorted(PARTY_CUTS, party)]
    answered = pl.Series(rng.random(n) >= missing_rate)
    return pl.DataFrame({"respondent_id": np.arange(n), "party": labels}).select(
        year=pl.lit(year, pl.Int64),
        respondent_id="respondent_id",
        grouping=pl.lit("party", GROUPING),
        group=pl.when(answered).then("party"),
    )
