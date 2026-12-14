"""Ordered-Probit Measurement Functions Shared by Fitting and Inference."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.scipy.special as sp
import numpy as np
from jax import Array, lax

__all__ = ["item_logp", "pair_logp"]


type _Kernel = Callable[[Array, Array, Array, Array], Array]
type _Batch = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]

# use one compiled shape for the short item margins common in survey panels
MIN_CUTS = 6
MIN_YEARS = 32


def pad_to(x: np.ndarray, shape: tuple[int, ...], fill: float = 0) -> np.ndarray:
    x = x.astype(float, copy=False)

    if x.shape == shape:
        return x

    return np.pad(
        x,
        [(0, size - old) for size, old in zip(shape, x.shape, strict=True)],
        constant_values=fill,
    )


def _interval(low: Array, high: Array) -> Array:
    # reflect the positive tail and differentiate unbounded intervals at finite points
    valid = low < high
    lo, hi = jnp.where(valid, low, -1), jnp.where(valid, high, 1)
    x, y = jnp.where(lo > 0, -hi, lo), jnp.where(lo > 0, -lo, hi)

    def logcdf(z: Array) -> Array:
        finite = jnp.isfinite(z)
        return jnp.where(
            finite, sp.log_ndtr(jnp.where(finite, z, 0)), jnp.minimum(z, 0)
        )

    upper = logcdf(y)
    return jnp.where(valid, upper + jnp.log(-jnp.expm1(logcdf(x) - upper)), -jnp.inf)


def item_logp(cuts: Array, mu: Array | float = 0.0, s: Array | float = 0.0) -> Array:
    """Map Invariant Cuts, Location, and Log Variance to Category Log Masses."""
    finite = jnp.isfinite(cuts)
    a = (jnp.where(finite, cuts, 0) - mu) * jnp.exp(-s / 2)
    edges = jnp.r_[-jnp.inf, jnp.where(finite, a, cuts), jnp.inf]
    return _interval(edges[:-1], edges[1:])


@jax.jit(static_argnums=1)
def unpack(theta: Array, cuts: int) -> tuple[Array, Array, Array]:
    tau = theta[0] + jnp.r_[0.0, jnp.cumsum(jnp.exp(theta[1:cuts]))]
    mu, s = theta[cuts:].reshape(-1, 2).T
    return tau, jnp.r_[0.0, mu], jnp.r_[0.0, s]


def _loss(theta: Array, counts: Array, ncuts: int) -> Array:
    tau, mu, s = unpack(theta, counts.shape[1] - 1)
    tau = jnp.where(jnp.arange(len(tau)) < ncuts, tau, jnp.inf)
    logp = jax.vmap(item_logp, (None, 0, 0))(tau, mu, s)
    return -jnp.sum(counts * jnp.where(counts > 0, logp, 0))


item_objective = jax.jit(jax.value_and_grad(_loss))


def _local(theta: Array) -> Array:
    return item_logp(theta[:-2], theta[-2], theta[-1])


@jax.jit
def item_derivatives(theta: Array, counts: Array) -> tuple[Array, Array]:
    def loss(point: Array) -> Array:
        return -jnp.dot(counts, jnp.where(counts > 0, _local(point), 0))

    return jax.jacfwd(_local)(theta), jax.hessian(loss)(theta)


# gauss-legendre nodes for corner corrections and tanh-sinh nodes for rare cells
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)
_GRID = np.arange(-64, 65) * 0.05
_RIGHT = 1 / (1 + np.exp(np.pi * np.sinh(_GRID)))
_LEFT = _RIGHT[::-1].copy()
_LOG_WEIGHT = np.log(0.05 * np.pi * np.cosh(_GRID) * _LEFT * _RIGHT)


def _corner_logp(r: Array, a: Array, b: Array) -> Array:
    x, y = a[:, None, None], b[None, :, None]
    finite = jnp.isfinite(x) & jnp.isfinite(y)
    x, y = jnp.where(finite, x, 0), jnp.where(finite, y, 0)
    angle = jnp.arcsin(r) / 2
    sine = jnp.sin((1 + _NODES) * angle)
    minus, plus = 0.25 / (1 - sine), 0.25 / (1 + sine)
    density = jnp.exp(-((x - y) ** 2) * minus - (x + y) ** 2 * plus)
    corners = angle * (density @ _WEIGHTS) / (2 * np.pi)
    corners = jnp.pad(jnp.where(finite[:, :, 0], corners, 0), 1)
    base = jnp.exp(item_logp(a)[:, None] + item_logp(b)[None, :])
    mass = base + jnp.diff(jnp.diff(corners, axis=0), axis=1)
    return jnp.where(mass > 0, jnp.log(jnp.where(mass > 0, mass, 1)), -jnp.inf)


def _conditional_logp(r: Array, bounds: Array) -> Array:
    finite = jnp.isfinite(bounds)
    edges = jnp.where(finite, bounds, 0)
    radius = jnp.max(jnp.abs(edges)) + 14
    low = jnp.where(finite[0], bounds[0], -radius)
    high = jnp.where(finite[1], bounds[1], radius)
    # split at conditional changes of category and constrained density modes
    cross = edges[2:] / jnp.where(jnp.abs(r) > 1e-12, r, 1)
    breaks = jnp.sort(jnp.clip(jnp.r_[low, high, cross, r * edges[2:]], low, high))
    width = jnp.diff(breaks)[:, None]
    x = _RIGHT * breaks[:-1, None] + _LEFT * breaks[1:, None]
    sd = jnp.sqrt((1 - r) * (1 + r))
    lower, u = (edges[2] - r * x) / sd, (edges[3] - r * x) / sd
    logp = _interval(
        jnp.where(finite[2], lower, -jnp.inf), jnp.where(finite[3], u, jnp.inf)
    )
    logs = logp - x * x / 2 - np.log(2 * np.pi) / 2 + _LOG_WEIGHT
    return sp.logsumexp(
        jnp.where(width > 0, logs + jnp.log(jnp.where(width > 0, width, 1)), -jnp.inf)
    )


def pair_logp(r: Array, a: Array, b: Array, occupied: Array | bool = True) -> Array:
    """Evaluate Joint Log Masses for a Batch of Correlations and Fixed Margins.

    Replace the item and pair log masses together to change the response model.
    """
    logp = jax.vmap(_corner_logp)(r, a, b)
    x, y = (
        jnp.pad(c, ((0, 0), (1, 1)), constant_values=(-jnp.inf, jnp.inf))
        for c in (a, b)
    )
    valid = (
        occupied
        & (x[:, 1:] > x[:, :-1])[:, :, None]
        & (y[:, 1:] > y[:, :-1])[:, None, :]
    )
    direct = valid & ((logp < np.log(1e-7)) | (abs(r) > 0.98)[:, None, None])

    def refine(values: Array) -> Array:
        block = 16
        index = jnp.flatnonzero(
            direct, size=direct.size + block, fill_value=direct.size
        )

        def update(k: Array, output: Array) -> Array:
            cells = lax.dynamic_slice_in_dim(index, k * block, block)
            t, i, j = jnp.unravel_index(cells, direct.shape)
            bounds = jnp.stack((x[t, i], x[t, i + 1], y[t, j], y[t, j + 1]), axis=1)
            fixed = jax.vmap(_conditional_logp)(r[t], bounds)
            return output.at[cells].set(fixed, mode="drop")

        return lax.fori_loop(
            0, (direct.sum() + block - 1) // block, update, values.ravel()
        ).reshape(values.shape)

    return jnp.where(valid, lax.cond(direct.any(), refine, lambda v: v, logp), -jnp.inf)


def _posterior(r: Array, a: Array, b: Array, counts: Array) -> Array:
    occupied = counts > 0
    logp = pair_logp(r, a, b, occupied)
    return jnp.sum(counts * jnp.where(occupied, logp, 0), axis=(1, 2)) + jnp.log1p(
        -r * r
    )


def _derivative(function: _Kernel) -> _Kernel:
    # each output table depends only on its own correlation
    def first(r: Array, *args: Array) -> Array:
        return jax.jvp(lambda x: function(x, *args), (r,), (jnp.ones_like(r),))[1]

    return first


def _influence(r: Array, a: Array, b: Array, counts: Array) -> Array:
    score = _derivative(pair_logp)(r, a, b, counts > 0)
    information = -_derivative(_derivative(_posterior))(r, a, b, counts)
    return jnp.where(counts > 0, score / information[:, None, None], 0)


def _batched(function: _Kernel) -> _Batch:
    compiled = jax.jit(function)

    def call(
        r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
    ) -> np.ndarray:
        n, left, right = counts.shape
        width = max(MIN_CUTS + 1, left, right)
        batch = 512
        rows = max(batch, ((n + batch - 1) // batch) * batch)

        args = (
            pad_to(r, (rows,)),
            pad_to(a, (rows, width - 1), np.inf),
            pad_to(b, (rows, width - 1), np.inf),
            pad_to(counts, (rows, width, width)),
        )
        blocks = [
            compiled(*(x[i : i + batch] for x in args)) for i in range(0, rows, batch)
        ]
        result = np.concatenate(blocks)[:n]
        return result if result.ndim == 1 else result[:, :left, :right]

    return call


log_margins = jax.jit(jax.vmap(item_logp, (0, None, None)))
pair_posterior = _batched(_posterior)
pair_influences = _batched(_influence)
