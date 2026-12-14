import numpy as np
import polars as pl
import pytest
from scipy.integrate import quad
from scipy.optimize import approx_fprime, minimize_scalar
from scipy.special import ndtr
from scipy.stats import multivariate_normal

from polarization.data.margins import pairwise_margins, univariate_margins
from polarization.data.simulated import (
    SimulationConfig,
    Truth,
    draw_parameters,
    simulate,
    simulate_responses,
)
from polarization.data.survey import Survey
from polarization.estimators.correlations import (
    _cell_influences,
    _fit_batch,
    _Rectangles,
    correlation_array,
    fit_correlations,
)
from polarization.estimators.first_stage import fit_first_stage
from polarization.estimators.sampling import (
    cluster_membership,
    correlation_influences,
    sampling_covariance,
    stratified_totals,
)
from polarization.estimators.thresholds import (
    ThresholdFit,
    _fit_item,
    _objective,
    _probabilities,
    fit_thresholds,
)


def test_gradient() -> None:
    """Differentiate the Weighted Log Likelihood Including Zero Cells."""
    theta = np.array([-0.7, -0.3, 0.2, 0.3, -0.1, -0.1, 0.4])
    counts = np.array(
        [[12.0, 19.0, 31.0, 17.0], [0.0, 21.5, 28.0, 32.0], [9.0, 23.0, 29.0, 12.0]]
    )
    _, grad = _objective(theta, counts)
    numeric = approx_fprime(theta, lambda x: _objective(x, counts)[0], 1e-7)
    assert np.allclose(grad, numeric, atol=2e-5)


@pytest.mark.parametrize("rho", [-0.999, -0.98, -0.45, 0.0, 0.37, 0.97, 0.999])
def test_rectangle_probabilities(rho: float) -> None:
    """Match SciPy Rectangle Probabilities Across Finite and Infinite Edges."""
    a, b = np.array([-0.8, 0.4]), np.array([-0.7999, 0.1, 0.8])
    p = _Rectangles(a[None, :], b[None, :]).evaluate(np.array([rho]))
    x, y = np.r_[-np.inf, a, np.inf], np.r_[-np.inf, b, np.inf]
    lower = np.stack(np.meshgrid(x[:-1], y[:-1], indexing="ij"), axis=-1)
    upper = np.stack(np.meshgrid(x[1:], y[1:], indexing="ij"), axis=-1)
    expected = multivariate_normal.cdf(
        upper,
        cov=[[1, rho], [rho, 1]],
        lower_limit=lower,
        abseps=1e-8,
        rng=np.random.default_rng(11),
    )
    assert np.allclose(p[0], expected, atol=2e-6)


@pytest.fixture(scope="module")
def recovery() -> tuple[Survey, Truth, ThresholdFit]:
    """Fit Weighted Incomplete Surveys With Mixed Category Counts."""
    survey, truth = simulate(
        SimulationConfig(
            (1, 3, 6),
            {"a": 2, "b": 3, "c": 5},
            25000,
            clustered=True,
            missing_rate=0.15,
            seed=19,
        )
    )
    return survey, truth, fit_thresholds(survey)


def test_recover_tau(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Recover Base-Year Cutpoints."""
    _, truth, fit = recovery

    for (item,), group in fit.tau.partition_by("item", as_dict=True).items():
        assert np.allclose(group["tau"], truth.tau[item], atol=0.045)


@pytest.mark.parametrize("parameter", ["mu", "sigma"])
def test_recover_location_scale(
    recovery: tuple[Survey, Truth, ThresholdFit], parameter: str
) -> None:
    """Recover Each Identified Location or Standard Deviation."""
    _, truth, fit = recovery
    observed = fit.scales["mu" if parameter == "mu" else "s"].to_numpy().reshape(3, 2)
    expected = truth.mu[:, 1:] if parameter == "mu" else np.exp(truth.s[:, 1:] / 2)

    if parameter == "sigma":
        observed = np.exp(observed / 2)

    assert np.allclose(observed, expected, atol=0.045)


def test_recover_correlations(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Recover Polychoric Correlations With Arbitrary Item Order."""
    survey, truth, fit = recovery
    frame = fit_correlations(pairwise_margins(survey), fit)
    assert np.allclose(
        correlation_array(
            frame.select("n", "rho", "item_b", "year", "item_a"), truth.items[::-1]
        ),
        truth.R[:, ::-1, ::-1],
        atol=0.04,
    )


def test_missing_pair(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Keep a Null Estimate for an Unobserved Pair."""
    survey, _, fit = recovery
    margins = pairwise_margins(survey).filter(
        ~((pl.col("year") == 3) & (pl.col("item_b") == "c"))
    )
    frame = fit_correlations(margins, fit)
    assert frame["rho"].null_count() == 2
    assert frame.filter(pl.col("rho").is_null())["n"].to_list() == [0, 0]
    assert np.isnan(correlation_array(frame, ["c", "a"])[1, 0, 1])


def test_pair_counts(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Count Joint Respondents Across the Occupied Cells."""
    survey, _, fit = recovery
    margins = pairwise_margins(survey)
    keys = ["year", "item_a", "item_b"]
    frame = fit_correlations(margins, fit)
    expected = margins.group_by(keys).agg(pl.col("n").sum()).sort(keys)
    assert frame.select(*keys, "n").equals(expected)


def test_invariance_effective_dimensions(
    recovery: tuple[Survey, Truth, ThresholdFit],
) -> None:
    """Exclude Empty Years and Globally Empty Categories From Restrictions."""
    survey, _, _ = recovery
    responses = survey.responses.filter(
        (pl.col("item") != "c") | ((pl.col("year") != 3) & (pl.col("response") != 2))
    )
    fit = fit_thresholds(Survey(survey.respondents, survey.items, responses))
    assert fit.invariance.filter(item="c")["df"].item() == 1


def test_empty_category() -> None:
    """Pool an Empty Intermediate Category Across Years Under Invariance."""
    counts = np.array([[15.0, 18.0, 12.0, 10.0], [21.0, 0.0, 14.0, 13.0]])
    a, mu, s, _ = _fit_item(counts)
    assert np.all(np.diff(a, axis=1) > 0)
    assert np.allclose(a, (a[0] - mu[:, None]) * np.exp(-s[:, None] / 2))


def test_boundary_year() -> None:
    """Retain Empirical Cuts and Surface an Unidentified Ternary Scale."""
    a, _, s, _ = _fit_item(np.array([[10.0, 20.0, 10.0], [20.0, 0.0, 20.0]]))
    assert np.array_equal(a[1], [0.0, 0.0])
    assert np.isnan(s[1])


def test_invariance_deviance(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Compare the Restricted and Saturated Weighted Log Likelihoods."""
    survey, _, fit = recovery

    n = (
        univariate_margins(survey)
        .filter(item="c")
        .sort("year", "response")["weight"]
        .to_numpy()
        .reshape(3, 5)
    )
    a = fit.standardized.filter(item="c")["a"].to_numpy().reshape(3, 4)
    expected = (
        2 * (n * np.log((n / n.sum(axis=1, keepdims=True)) / _probabilities(a))).sum()
    )
    assert fit.invariance.select("deviance", "df").row(0) == pytest.approx(
        (expected, 4)
    )


def _duplicate_within_psu(sample: Survey) -> Survey:
    offset = sample.respondents["respondent_id"].to_numpy().max() + 1

    def twins(frame: pl.DataFrame) -> pl.DataFrame:
        return pl.concat([frame, frame.with_columns(pl.col("respondent_id") + offset)])

    return Survey(twins(sample.respondents), sample.items, twins(sample.responses))


@pytest.fixture(scope="module")
def monte_carlo() -> tuple[np.ndarray, np.ndarray]:
    """Draw Independent Clustered Samples at Fixed Parameters."""
    n = 1200
    config = SimulationConfig(
        (1, 2, 4),
        {"a": 3, "b": 4},
        n,
        missing_rate=0.1,
        clustered=True,
        seed=33,
    )
    truth = draw_parameters(config)
    rng = np.random.default_rng(33)
    errors, variances = [], []

    for _ in range(300):
        sample = simulate_responses(truth, config, rng)
        survey = _duplicate_within_psu(sample)
        fit = fit_thresholds(survey)
        sampling = sampling_covariance(survey, fit)
        scales = sampling.index.join(
            fit.scales, on=["year", "item"], validate="1:1", maintain_order="left"
        )["s"]
        errors.append(scales.to_numpy() - truth.s[1:].ravel())
        variances.append(sampling.covariance)

    return np.stack(errors), np.stack(variances)


@pytest.mark.slow
def test_sampling_covariance(monte_carlo: tuple[np.ndarray, np.ndarray]) -> None:
    """Recover the Joint Monte Carlo Covariance Including Shared Base-Year Noise."""
    errors, variances = monte_carlo
    empirical = np.cov(errors.T)
    expected = variances.mean(axis=0)
    # empirical standard error of each covariance entry, robust to heavy tails
    centered = errors - errors.mean(axis=0)
    products = centered[:, :, None] * centered[:, None, :]
    mc_se = products.std(axis=0, ddof=1) / np.sqrt(len(errors))
    assert np.all(abs(empirical - expected) < 3.5 * mc_se)


@pytest.mark.slow
def test_sampling_coverage(monte_carlo: tuple[np.ndarray, np.ndarray]) -> None:
    """Cover True Log Scales at the Nominal Gaussian Rate."""
    errors, variances = monte_carlo
    z = errors / np.sqrt(variances.diagonal(axis1=1, axis2=2))
    assert np.all(abs((abs(z) < 1.96).mean(axis=0) - 0.95) < 0.045)


def test_boundary_correlation() -> None:
    """Keep a Binary Pair With an Empty Cell Inside the Boundary."""
    counts = np.array([[[12.0, 6.0], [0.0, 18.0]]])
    rho = _fit_batch(counts, np.array([[0.0]]), np.array([[-0.43]]))[0]
    assert 0 < rho < 0.999


def test_discordant_tail_mass() -> None:
    """Resolve a Discordant Cell Far Below Machine Epsilon."""
    rectangles = _Rectangles(np.array([[2.0]]), np.array([[-2.0]]))
    mass = rectangles.evaluate(np.array([0.95]))
    assert mass[0, 1, 0] == pytest.approx(5.64e-39, rel=0.001, abs=0)


@pytest.mark.parametrize(
    ("a", "b", "counts"),
    [
        (
            [-1.23220771, 0.19778079],
            [0.64091045, 1.03685742],
            [[0, 0, 1], [0, 0, 0], [0, 50, 39]],
        ),
        (
            [-0.05995355, 0.08763860],
            [0.25110141, 1.21270059],
            [[0, 0, 0], [45, 17, 0], [0, 0, 0]],
        ),
        # tripling the weights makes the lower grid peak win after refinement
        (
            [-0.05995355, 0.08763860],
            [0.25110141, 1.21270059],
            [[0, 0, 0], [135, 51, 0], [0, 0, 0]],
        ),
    ],
)
def test_sparse_polychoric_mode(
    a: list[float], b: list[float], counts: list[list[int]]
) -> None:
    """Match the Global Penalized Mode From Conditional-Normal Integration."""
    table = np.array(counts)
    x = np.r_[-np.inf, a, np.inf]
    y = np.r_[-np.inf, b, np.inf]

    def objective(rho: float) -> float:
        sd = np.sqrt(1 - rho**2)
        score = np.log1p(-(rho**2))

        def integrand(z: float, j: int) -> float:
            lo, hi = (y[j : j + 2] - rho * z) / sd

            if lo > 0:
                lo, hi = -hi, -lo

            return np.exp(-(z**2) / 2) * (ndtr(hi) - ndtr(lo)) / np.sqrt(2 * np.pi)

        for i, j in zip(*np.nonzero(table), strict=True):
            mass = quad(
                integrand, x[i], x[i + 1], args=(j,), epsabs=1e-80, epsrel=1e-10
            )[0]

            if mass == 0:
                return np.inf

            score += table[i, j] * np.log(mass)

        return -score

    grid = np.linspace(-0.9999, 0.9999, 101)
    values = np.array([objective(r) for r in grid])
    minima = 1 + np.flatnonzero(
        (values[1:-1] < values[:-2]) & (values[1:-1] < values[2:])
    )
    modes = [
        minimize_scalar(objective, bounds=(grid[k - 1], grid[k + 1]), method="bounded")
        for k in minima
    ]
    expected = min(modes, key=lambda mode: mode.fun).x
    rho = _fit_batch(table[None], np.array([a]), np.array([b]))[0]
    assert rho == pytest.approx(expected, abs=3e-6)


def test_uninformative_correlation() -> None:
    """Mark a Constant Item's Correlation as Unidentified."""
    counts = np.array([[[12.0, 17.0], [0.0, 0.0]]])
    assert np.isnan(_fit_batch(counts, np.array([[np.inf]]), np.array([[0.2]]))[0])


def test_singleton_strata() -> None:
    """Keep Uncentered Products for Singleton Strata."""
    totals = np.array([[1.0, 2.0], [3.0, 4.0]])
    adjusted = stratified_totals(totals, np.arange(2))
    assert np.array_equal(adjusted.T @ adjusted, totals.T @ totals)


def test_stratum_shift() -> None:
    """Remove Stratum Shifts and Apply the Finite-Sample Factor."""
    totals = np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 1.0]])
    strata = np.array([None, None, "singleton"])
    expected = np.vstack(
        ((totals[:2] - totals[:2].mean(axis=0)) * np.sqrt(2), totals[2])
    )
    totals[:2] += [4, 9]
    order = [1, 2, 0]
    assert np.allclose(stratified_totals(totals[order], strata[order]), expected[order])


@pytest.mark.slow
def test_correlation_variance_calibration() -> None:
    """Recover Pair Sampling Variance and Reduce Squared-Correlation Bias."""
    config = SimulationConfig(
        (1, 2, 4),
        {"a": 2, "b": 3, "c": 4},
        (800, 1200, 1800),
        missing_rate=0.15,
        clustered=True,
        seed=33,
    )
    truth = draw_parameters(config)
    rng = np.random.default_rng(133)
    a, b = np.triu_indices(3, 1)
    rho, variance, covariance, kernels = [], [], [], []

    for _ in range(160):
        sample = simulate_responses(truth, config, rng)
        stage = fit_first_stage(_duplicate_within_psu(sample))
        rho.append(stage.correlations[:, a, b])
        variance.append(
            stage.pairs["variance"].to_numpy().reshape(len(config.years), -1)
        )
        covariance.append([z[:, 0] @ z[:, 1] for z in stage.cluster_influences])
        kernels.append(stage.kernels[:, a, b])

    centered = rho - np.mean(rho, axis=0)
    correction = len(rho) / (len(rho) - 1)
    variance_errors = variance - correction * centered**2
    covariance_errors = covariance - correction * centered[:, :, 0] * centered[:, :, 1]

    for errors in (variance_errors, covariance_errors):
        mc_se = errors.std(axis=0, ddof=1) / np.sqrt(len(rho))
        assert np.all(abs(errors.mean(axis=0)) < 3.5 * mc_se)

    target = truth.R[:, a, b] ** 2
    raw_bias = (np.square(rho) - target).mean()
    corrected_bias = (kernels - target).mean()
    assert abs(corrected_bias) < abs(raw_bias)


def test_binary_cell_influences() -> None:
    """Include the Correlation Prior Only in the Observed Information."""
    counts = np.array([[[10.0, 20.0], [15.0, 25.0]]])
    rho = np.array([0.75])
    signs = np.array([[1.0, -1.0], [-1.0, 1.0]])
    masses = 0.25 + signs * np.arcsin(rho[0]) / (2 * np.pi)
    score = signs / (2 * np.pi * np.sqrt(1 - rho[0] ** 2) * masses)
    curvature = score**2 - rho[0] / (1 - rho[0] ** 2) * score
    information = (counts * curvature).sum() + 2 * (1 + rho[0] ** 2) / (
        1 - rho[0] ** 2
    ) ** 2
    cut = np.zeros((1, 1))
    assert np.allclose(_cell_influences(counts, cut, cut, rho)[0], score / information)


def test_quadrature_switch_influences() -> None:
    """Recover Binary Cell Influences at the Quadrature Switch."""
    counts = np.array([[[689.3212, 0.5201], [121.8278, 246.3099]]])
    a, b = np.array([[0.1]]), np.array([[0.5]])
    rho = _fit_batch(counts, a, b)
    # conditional-normal integration and the analytic binary score at 0.97999866
    expected = [[9.83900935e-6, -8.16001001e-3], [-3.48358905e-5, 1.72302415e-5]]
    assert rho[0] == pytest.approx(0.97999866, abs=1e-7)
    np.testing.assert_allclose(
        _cell_influences(counts, a, b, rho)[0], expected, rtol=1e-5
    )


def test_underflow_cell_influence() -> None:
    """Recover a Score Contribution When the Occupied Cell Mass Underflows."""
    counts = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    cut = np.array([[2.0]])
    influence = _cell_influences(counts, cut, -cut, np.array([0.995]))
    # conditional-normal integration scaled by the finite corner density
    assert influence[0, 1, 0] == pytest.approx(-0.00250077810528, rel=1e-7)


def test_pair_influence_alignment() -> None:
    """Preserve Pair Identity With Permuted Items and an Omitted Pair."""
    survey, _ = simulate(
        SimulationConfig((1, 2), {"a": 2, "b": 3, "c": 4}, 200, clustered=True)
    )
    pairs = fit_correlations(
        pairwise_margins(survey), fit_thresholds(survey), influences=True
    )
    people = cluster_membership(survey)
    full = correlation_influences(survey, people, pairs, ("a", "b", "c"), [1])
    subset = pairs.filter(pl.col("item_b") == "c").reverse()
    reordered = correlation_influences(survey, people, subset, ("c", "a", "b"), [1])
    np.testing.assert_allclose(reordered[0][:, :2], full[0][:, [1, 2]])
