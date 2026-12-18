from itertools import pairwise

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr
from scipy.stats import multivariate_normal

from polarization.data.simulated import Truth
from polarization.estimators.correlations import (
    _fit_batch,
    _newton_step,
    pair_influences,
)
from polarization.estimators.first_stage import FirstStage
from polarization.estimators.measurement import pair_derivatives, pair_likelihood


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
def test_recover_correlations(recovery: tuple[FirstStage, Truth]) -> None:
    """Recover Polychoric Correlations With Arbitrary Item Order."""
    stage, truth = recovery
    for t, kernel in enumerate(stage.kernels):
        assert np.allclose(kernel.rho, truth.R[t, kernel.left, kernel.right], atol=0.04)


@pytest.mark.parametrize(
    ("rho", "expected"), [(0.95, -88.0701939021), (0.9999, -40017.38626808)]
)
def test_discordant_tail_mass(rho: float, expected: float) -> None:
    """Resolve Discordant Log Masses Even When the Probability Underflows."""
    cut = np.array([2.0])
    actual = _log_masses(rho, cut, -cut)
    assert float(actual[1, 0]) == pytest.approx(expected, abs=2e-7, rel=0)


@pytest.mark.parametrize(
    ("a", "b", "counts", "expected"),
    [
        (
            [-1.23220771, 0.19778079],
            [0.64091045, 1.03685742],
            [[0, 0, 1], [0, 0, 0], [0, 50, 39]],
            0.8714441258,
        ),
        # both tables have peaks near -0.91 and 0.92, and the upper one wins
        (
            [-0.05995355, 0.08763860],
            [0.25110141, 1.21270059],
            [[0, 0, 0], [45, 17, 0], [0, 0, 0]],
            0.9249876882,
        ),
        (
            [-0.05995355, 0.08763860],
            [0.25110141, 1.21270059],
            [[0, 0, 0], [135, 51, 0], [0, 0, 0]],
            0.9252426264,
        ),
    ],
)
def test_sparse_polychoric_mode(
    a: list[float], b: list[float], counts: list[list[int]], expected: float
) -> None:
    """Match the Global Penalized Mode From Conditional-Normal Integration."""
    table = np.array(counts)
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
        observed, info, da, _ = pair_derivatives(
            np.full(5, rho), np.full((5, 1), left), np.full((5, 1), right), tables
        )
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


# the gap 1 - rho falls like 1 / n^4, so larger tables sit at float resolution
@pytest.mark.parametrize("n", [4, 40])
def test_concordant_boundary_mode(n: int) -> None:
    """Resolve the Boundary Gap of the Penalized Binary Mode."""

    def score(angle: float) -> float:
        return n / (np.pi / 2 + angle) - 2 / n * np.tan(angle)

    expected = np.sin(brentq(score, 0, np.pi / 2))
    cuts = np.zeros((1, 1))
    rho = _fit_batch(np.array([np.eye(2) * n / 2]), cuts, cuts)[0]
    assert 1 - rho == pytest.approx(1 - expected, rel=2e-4, abs=0)


def test_penalty_vanishes_on_interior_table() -> None:
    """Match the Unpenalized Maximum Likelihood Estimate on an Interior Table."""
    counts = np.array(
        [[[310.0, 95.0, 40.0], [120.0, 160.0, 75.0], [30.0, 70.0, 100.0]]]
    )
    a, b = np.array([[-0.2, 0.7]]), np.array([[-0.4, 0.6]])
    mle = minimize_scalar(
        lambda z: -pair_likelihood(np.tanh([z]), a, b, counts)[0],
        bounds=(-3, 3),
        method="bounded",
        options={"xatol": 1e-10},
    )
    rho = _fit_batch(counts, a, b)[0]
    assert rho == pytest.approx(np.tanh(mle.x), abs=1e-4)


def test_penalty_keeps_empty_cell_table_interior() -> None:
    """Keep a 2x2 Table With an Empty Cell Off the Boundary.

    With the first cut below the second, the empty cell has no mass at r = 1,
    so the likelihood alone rises all the way to the boundary.
    """
    counts = np.array([[[60.0, 0.0], [25.0, 40.0]]])
    rho = _fit_batch(counts, np.array([[-0.05]]), np.array([[0.47]]))[0]
    assert 0.9 < rho < 1


def test_quadrature_switch_influences() -> None:
    """Recover Binary Cell Influences at the Quadrature Switch."""
    counts = np.array([[[689.3212, 0.5201], [121.8278, 246.3099]]])
    a, b = np.array([[0.1]]), np.array([[0.5]])
    rho = np.array([0.97999866])
    # conditional-normal integration and the analytic binary score and
    # curvature, with the penalty curvature over the table's total
    expected = [[1.12844202e-5, -9.35876554e-3], [-3.99534965e-5, 1.97614697e-5]]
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


@pytest.mark.parametrize("rho", [0.99, -0.999999, 1 - 1e-10])
def test_large_cells_skip_conditional_integration(rho: float) -> None:
    """Keep Differenced Corner Masses Accurate at Extreme Correlations."""
    a, b = np.array([0.0, 0.31]), np.array([-0.4, 0.0, 0.3])
    sd = np.sqrt((1 - rho) * (1 + rho))

    def cdf(x: float, y: float) -> float:
        # split at the conditional transition, which is narrow at these correlations
        center = y / rho
        edges = [-12.0, *(center + k * sd for k in (-10, -3, 0, 3, 10)), x]
        edges = [-12.0, *sorted(e for e in edges if -12 < e < x), x]
        return sum(
            quad(
                lambda t: (
                    np.exp(-t * t / 2)
                    / np.sqrt(2 * np.pi)
                    * ndtr(
                        ((y - t) + (1 - rho) * t) / sd
                        if rho > 0
                        else (y - rho * t) / sd
                    )
                ),
                low,
                high,
                epsabs=1e-16,
            )[0]
            for low, high in pairwise(edges)
        )

    x, y = np.r_[-12.0, a, 12.0], np.r_[-12.0, b, 12.0]
    joint = np.array([[cdf(u, v) for v in y] for u in x])
    expected = np.diff(np.diff(joint, axis=0), axis=1)
    large = expected > 1e-6
    actual = np.exp(_log_masses(rho, a, b))
    np.testing.assert_allclose(actual[large], expected[large], rtol=0, atol=1e-13)


def test_mode_solves_score_equation() -> None:
    """Leave No Newton Step at Interior and Near-Boundary Modes."""
    counts = np.array([[[310.0, 95.0], [120.0, 160.0]], [[217.0, 1.0], [0.0, 216.0]]])
    a, b = np.array([[-0.2], [0.01]]), np.array([[-0.4], [0.0]])
    rho = _fit_batch(counts, a, b)
    assert np.abs(_newton_step(rho, a, b, counts) / (1 - rho * rho)).max() < 1e-10


def test_empty_batch() -> None:
    """Return Empty Fits and Influences When No Pair Is Occupied."""
    counts, cuts = np.empty((0, 2, 2)), np.empty((0, 1))
    rho = _fit_batch(counts, cuts, cuts)
    assert rho.shape == (0,)
    assert [v.shape for v in pair_influences(rho, cuts, cuts, counts)] == [
        (0, 2, 2),
        (0, 1),
        (0, 1),
    ]
