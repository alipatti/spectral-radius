import jax
import numpy as np
import polars as pl
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr
from scipy.stats import multivariate_normal

from polarization.data.design import prepare_years
from polarization.data.margins import pairwise_margins
from polarization.data.simulated import Truth
from polarization.data.survey import Survey
from polarization.estimators.correlations import (
    _fit_batch,
    fit_correlations,
    pair_influences,
)
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.measurement import (
    _blocks,
    pair_derivatives,
    pair_likelihood,
    pair_logp,
)
from polarization.estimators.sampling import fit_kernels, sampling_covariance
from polarization.estimators.thresholds import ThresholdFit


def _log_masses(rho: float, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    shape = len(a) + 1, len(b) + 1
    cells = shape[0] * shape[1]
    values = pair_likelihood(
        np.full(cells, rho),
        np.tile(a, (cells, 1)),
        np.tile(b, (cells, 1)),
        np.eye(cells).reshape(cells, *shape),
    )
    return values.reshape(shape)


@pytest.mark.parametrize("rho", [-0.999, -0.98, -0.45, 0.0, 0.37, 0.97, 0.999])
def test_rectangle_probabilities(rho: float) -> None:
    """Match SciPy Rectangle Probabilities Across Finite and Infinite Edges."""
    a, b = np.array([-0.8, 0.4]), np.array([-0.7999, 0.1, 0.8])
    p = np.exp(_log_masses(rho, a, b))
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
    assert np.allclose(p, expected, atol=2e-6)


@pytest.mark.slow
def test_recover_correlations(recovery: tuple[Survey, Truth, ThresholdFit]) -> None:
    """Recover Polychoric Correlations With Arbitrary Item Order."""
    survey, truth, fit = recovery
    blocks = fit_correlations(pairwise_margins(survey).reverse(), fit)
    for block in blocks:
        t = list(truth.years).index(block.year)
        assert np.allclose(block.rho, truth.R[t, block.left, block.right], atol=0.04)


@pytest.mark.parametrize(
    ("rho", "expected"), [(0.95, -88.0701939021), (0.9999, -40017.38626808)]
)
def test_discordant_tail_mass(rho: float, expected: float) -> None:
    """Resolve Discordant Log Masses Even When the Probability Underflows."""
    cut = np.array([2.0])
    actual = _log_masses(rho, cut, -cut)
    assert float(actual[1, 0]) == pytest.approx(expected, abs=2e-7, rel=0)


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


@pytest.mark.parametrize(
    ("rho", "a", "b"),
    [(0.0, 0.0, -5.1), (0.99, 0.99, 1.0), (0.99999, 0.0, 0.0), (-0.99999, 0.0, 0.0)],
)
def test_binary_derivatives(rho: float, a: float, b: float) -> None:
    """Match Analytic Binary Scores and Curvature in Both Item Orders."""
    signs = np.array([[1.0, -1.0], [-1.0, 1.0]])
    mass00 = quad(
        lambda x: (
            np.exp(-x * x / 2)
            / np.sqrt(2 * np.pi)
            * ndtr((b - rho * x) / np.sqrt(1 - rho * rho))
        ),
        -np.inf,
        a,
        epsabs=1e-15,
    )[0]
    mass = np.array(
        [[mass00, ndtr(a) - mass00], [ndtr(b) - mass00, 1 - ndtr(a) - ndtr(b) + mass00]]
    )
    density = np.exp(-((a - b) ** 2 / (1 - rho) + (a + b) ** 2 / (1 + rho)) / 4) / (
        2 * np.pi * np.sqrt(1 - rho * rho)
    )
    score = signs * density / mass
    curvature = score * (
        rho / (1 - rho * rho)
        - (a - b) ** 2 / (4 * (1 - rho) ** 2)
        + (a + b) ** 2 / (4 * (1 + rho) ** 2)
        - score
    )
    counts = np.array([[[2000.0, 1.0], [1.0, 2000.0]]])
    information = (
        -(counts * curvature).sum() + 2 * (1 + rho * rho) / (1 - rho * rho) ** 2
    )
    prior = 2 * (1 + rho * rho) / (1 - rho * rho) ** 2
    for left, right, transpose in ((a, b, False), (b, a, True)):
        # each one-cell table isolates that cell's curvature in the information
        tables = np.concatenate((np.eye(4).reshape(4, 2, 2), counts))
        inputs = next(
            _blocks(
                np.full(5, rho), np.full((5, 1), left), np.full((5, 1), right), tables
            )
        )[1]
        with jax.enable_x64():
            observed, info, da, _ = map(np.asarray, pair_derivatives(*inputs))
        expected = score.T if transpose else score
        cdf = ndtr((right - rho * left) / np.sqrt(1 - rho * rho))
        density_at_cut = np.exp(-(left**2) / 2) / np.sqrt(2 * np.pi)
        boundary = density_at_cut * np.array([[cdf, 1 - cdf], [-cdf, cdf - 1]])
        mixed = expected * (
            (rho * right - left) / (1 - rho * rho)
            - boundary / (mass.T if transpose else mass)
        )
        np.testing.assert_allclose(da[:4, 0], mixed.ravel(), rtol=2e-5, atol=1e-8)
        np.testing.assert_allclose(observed[4, :2, :2], expected, rtol=2e-6)
        np.testing.assert_allclose(
            info[:4],
            -(curvature.T if transpose else curvature).ravel(),
            rtol=2e-6,
        )
        np.testing.assert_allclose(
            observed[4, :2, :2] / (info[4] + prior), expected / information, rtol=2e-6
        )


@pytest.mark.parametrize("n", [4000, 40000])
def test_concordant_boundary_mode(n: int) -> None:
    """Resolve the Boundary Gap of the Penalized Binary Mode."""

    def score(angle: float) -> float:
        return n / (np.pi / 2 + angle) - 2 * np.tan(angle)

    expected = np.sin(brentq(score, 0, np.pi / 2))
    cuts = np.zeros((1, 1))
    rho = _fit_batch(np.array([np.eye(2) * n / 2]), cuts, cuts)[0]
    assert 1 - rho == pytest.approx(1 - expected, rel=2e-4, abs=0)


def test_quadrature_switch_influences() -> None:
    """Recover Binary Cell Influences at the Quadrature Switch."""
    counts = np.array([[[689.3212, 0.5201], [121.8278, 246.3099]]])
    a, b = np.array([[0.1]]), np.array([[0.5]])
    rho = _fit_batch(counts, a, b)
    # conditional-normal integration and the analytic binary score at 0.97999866
    expected = [[9.83900935e-6, -8.16001001e-3], [-3.48358905e-5, 1.72302415e-5]]
    assert rho[0] == pytest.approx(0.97999866, abs=1e-7)
    np.testing.assert_allclose(
        pair_influences(rho, a, b, counts)[0][0], expected, rtol=1e-5
    )


def test_underflow_cell_influence() -> None:
    """Recover a Score Contribution When the Occupied Cell Mass Underflows."""
    counts = np.array([[[0.0, 0.0], [1.0, 0.0]]])
    cut = np.array([[2.0]])
    influence = pair_influences(np.array([0.995]), cut, -cut, counts)
    # conditional-normal integration scaled by the finite corner density
    assert influence[0][0, 1, 0] == pytest.approx(-0.00250077810528, rel=1e-7)


@jax.enable_x64()
def test_reverse_gradient_of_tail_log_mass() -> None:
    """Match Forward and Reverse Gradients in a Padded Discordant Tail."""

    def objective(r, a, b):
        return pair_logp(r, a, b, True)[0, 1, 0]

    cut = np.array([[2.0, np.inf]])
    args = np.array([0.995]), cut, np.array([[-2.0, np.inf]])
    for actual, expected in zip(
        jax.jit(jax.grad(objective, (0, 1, 2)))(*args),
        jax.jit(jax.jacfwd(objective, (0, 1, 2)))(*args),
        strict=True,
    ):
        np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_missing_pair(simulated_survey: Survey, first_stage: FirstStage) -> None:
    """Keep Unobserved Pair Coordinates When Fitting a Subset of the Margins."""
    designs = prepare_years(simulated_survey)
    margins = pairwise_margins(designs).filter(
        ~((pl.col("year") == 2002) & (pl.col("item_b") == "c"))
    )
    blocks = fit_correlations(margins, first_stage.thresholds)
    _, cuts = sampling_covariance(first_stage.thresholds, designs)
    kernel = fit_kernels(designs, cuts, list(reversed(blocks)))[1]
    assert np.isnan(kernel.rho).tolist() == [False, True, True]
    np.testing.assert_allclose(
        kernel.influences[:, 0], first_stage.kernels[1].influences[:, 0]
    )
    assert np.all(kernel.influences[:, 1:] == 0)
