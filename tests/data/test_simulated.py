from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from scipy.special import ndtr
from scipy.stats import norm

from polarization.data.simulated import (
    CLUSTERED,
    INDEPENDENT,
    PARTIES,
    PARTY_CUTS,
    PARTY_SHARES,
    WEIGHTED,
    Design,
    SimulationConfig,
    draw_parameters,
    party_groups,
    simulate,
)


@pytest.fixture(scope="module")
def config() -> SimulationConfig:
    return SimulationConfig(
        years=(1990, 1991, 1994),
        items={"c": 4, "a": 2, "b": 3},
        respondents_per_year=12000,
        delta_bar=0.03,
        omega=0.1,
        psi=0.07,
        seed=17,
    )


def test_parameter_normalization(config: SimulationConfig) -> None:
    """Fix Base-Year Means and Log Scales at Zero."""
    truth = draw_parameters(config)
    assert np.all(truth.mu[0] == 0)
    assert np.all(truth.s[0] == 0)


def test_true_correlations(config: SimulationConfig) -> None:
    """Generate Valid Drifting Correlation Matrices."""
    R = draw_parameters(config).R
    assert np.allclose(R, R.transpose(0, 2, 1))
    assert np.all(np.diagonal(R, axis1=1, axis2=2) == 1)
    assert np.all(np.linalg.eigvalsh(R) > 0)
    assert not np.array_equal(R[0], R[1])


def test_walk_uses_elapsed_years(config: SimulationConfig) -> None:
    """Recover the Gap-Scaled Drift Exactly at Zero Dispersion."""
    truth = draw_parameters(replace(config, omega=0, psi=0))
    elapsed = np.subtract(truth.years, truth.years[0])[:, None]
    assert np.allclose(truth.s, elapsed * config.delta_bar)


def test_simulated_probabilities(config: SimulationConfig) -> None:
    """Match Each Year's Ordered Probit Margins."""
    survey, truth = simulate(config)
    counts = survey.responses.group_by("year", "item", "response").len(name="n")

    for t, year in enumerate(truth.years):
        for j, item in enumerate(truth.items):
            cells = counts.filter(year=year, item=item).sort("response")
            z = (truth.tau[item] - truth.mu[t, j]) / np.exp(truth.s[t, j] / 2)
            p = np.diff(np.r_[0, ndtr(z), 1])
            n = config.sample_sizes[t]
            assert np.all(
                np.abs(cells["n"].to_numpy() / n - p) < 5 * np.sqrt(p * (1 - p) / n)
            )


def test_simulated_design(config: SimulationConfig) -> None:
    """Assign Repeated PSU Labels and Unequal Weights Under Clustering."""
    survey, _ = simulate(
        replace(config, respondents_per_year=(40, 60, 80), design=CLUSTERED)
    )
    people = survey.respondents
    assert people["psu"].null_count() == 0
    assert people.filter(year=1990)["psu"].n_unique() == 2
    assert people["weight"].n_unique() > 1


@pytest.mark.parametrize(
    ("design", "stratified", "clustered", "weighted"),
    [
        (Design(cluster_size=20, psus_per_stratum=2), True, True, False),
        (Design(cluster_size=20, weight_dispersion=0.35), False, True, True),
        (WEIGHTED, False, False, True),
        (INDEPENDENT, False, False, False),
    ],
)
def test_design_columns(
    config: SimulationConfig,
    design: Design,
    stratified: bool,
    clustered: bool,
    weighted: bool,
) -> None:
    """Fill Strata, PSUs, and Weights Only When the Design Has Them."""
    sample = replace(config, respondents_per_year=200, design=design)
    people = simulate(sample)[0].respondents
    psus = people.group_by("year", "stratum").agg(pl.col("psu").n_unique())["psu"]
    assert people["stratum"].is_not_null().all() == stratified
    assert people["psu"].is_not_null().all() == clustered
    assert (people["weight"].n_unique() > 1) == weighted
    assert not stratified or psus.max() == 2


def test_intracluster_correlation(config: SimulationConfig) -> None:
    """Correlate Answers Within PSUs Only Under Intracluster Correlation."""
    ratios = []

    for icc in (0.0, 0.3):
        design = Design(cluster_size=50, intracluster_correlation=icc)
        survey, _ = simulate(replace(config, design=design))
        answers = survey.responses.filter(year=1990, item="c").join(
            survey.respondents, on=["year", "respondent_id"], validate="1:1"
        )
        response = pl.col("response")
        psu_means = answers.group_by("psu").agg(response.mean())
        ratios.append(
            50
            * psu_means["response"].to_numpy().var()
            / answers["response"].to_numpy().var()
        )

    # the variance ratio of psu means estimates the design effect, 1 + 49 icc
    assert ratios[0] < 1.5
    assert ratios[1] > 5


def test_missing_answers_keep_fielded_items(config: SimulationConfig) -> None:
    """Preserve the Fielding and Respondent Rosters Under Complete Missingness."""
    survey, _ = simulate(replace(config, respondents_per_year=10, missing_rate=1))
    assert survey.respondents.height == 30
    assert survey.items.height == 9
    assert survey.responses.is_empty()


def test_party_groups(config: SimulationConfig) -> None:
    """Label Every Respondent With Configured Party Shares and Missingness."""
    survey, _ = simulate(replace(config, party_missing_rate=0.1))
    groups = survey.groups
    n = groups.height
    observed = groups["group"].value_counts(normalize=True).sort("group")
    expected = np.r_[0.1, 0.9 * PARTY_SHARES]
    proportions = observed["proportion"].to_numpy()
    assert groups.select("year", "respondent_id").equals(
        survey.respondents.select("year", "respondent_id")
    )
    assert observed["group"].to_list() == [None, *PARTIES]
    assert np.all(np.abs(proportions - expected) < 4 * np.sqrt(expected / n))


def test_party_covariance(config: SimulationConfig) -> None:
    """Explain the Configured Share of Party Leaning Variance by Year."""
    truth = draw_parameters(config)
    c = truth.party_covariance
    explained = np.einsum(
        "tj,tj->t", c, np.linalg.solve(truth.sigma, c[..., None])[..., 0]
    )
    np.testing.assert_allclose(np.sqrt(explained), [0.4, 0.5, 0.8])
    assert np.all(np.linalg.eigvalsh(truth.within) > 0)


def test_between_matches_group_means(config: SimulationConfig) -> None:
    """Match Each Party's Mean Latent Opinion to the Truncated Normal Formula."""
    truth = draw_parameters(config)
    rng = np.random.default_rng(3)
    n = 200_000
    t = 2
    deviation = rng.multivariate_normal(np.zeros(3), truth.sigma[t], n)
    labels = party_groups(truth, truth.years[t], deviation, rng)["group"].to_numpy()
    bounds = np.r_[-np.inf, PARTY_CUTS, np.inf]
    lam = (norm.pdf(bounds[:-1]) - norm.pdf(bounds[1:])) / PARTY_SHARES
    means = np.array([deviation[labels == g].mean(axis=0) for g in PARTIES])
    errors = np.array(
        [
            deviation[labels == g].std(axis=0) / np.sqrt(np.sum(labels == g))
            for g in PARTIES
        ]
    )
    assert np.all(np.abs(means - lam[:, None] * truth.party_covariance[t]) < 4 * errors)


def test_true_shares_add_up(config: SimulationConfig) -> None:
    """Split the True Squared Norm Into Shares That Sum to One."""
    values = (
        draw_parameters(config)
        .estimands()
        .pivot("estimand", index="year", values="value")
    )
    total = values["between_share"] + values["within_share"] + values["cross_share"]
    np.testing.assert_allclose(total, 1)
    assert values["between_share"].is_sorted()


def test_unrelated_party_has_no_between(config: SimulationConfig) -> None:
    """Give Zero Between Covariance and Undefined Alignment at Zero Correlation."""
    truth = draw_parameters(replace(config, party_correlation=(0.0, 0.0)))
    values = truth.estimands().pivot("estimand", index="year", values="value")
    assert np.all(truth.between == 0)
    assert (values["between_share"] == 0).all()
    assert values["alignment"].is_nan().all()


def test_standardized_walk_innovations(config: SimulationConfig) -> None:
    """Recover Independent Unit Innovations From the True Departure-Year Kernel."""
    config = replace(config, years=tuple(range(1900, 2400, 2)), omega=0.03)
    truth = draw_parameters(config)
    h = np.diff(truth.years)
    centered = np.diff(truth.s, axis=0) - h[:, None] * truth.delta[:, None]
    residual = centered / (config.omega * np.sqrt(h[:, None]))
    kernel = np.linalg.cholesky(truth.R[:-1] ** 2)
    whitened = np.linalg.solve(kernel, residual[:, :, None]).squeeze(-1)
    common = (truth.delta - truth.delta_bar) * np.sqrt(h) / truth.psi
    innovations = np.column_stack([whitened, common])
    assert np.max(np.abs(innovations.mean(axis=0))) < 0.22
    assert np.allclose(np.cov(innovations.T), np.eye(innovations.shape[1]), atol=0.30)
