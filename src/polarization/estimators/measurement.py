"""Ordinal Measurement Functions Shared by Fitting and Inference."""

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import jax.scipy.special as sp
import numpy as np
from jax import Array, lax
from scipy.optimize import minimize
from scipy.special import logit, ndtri

type Link = Literal["probit", "logit"]

__all__ = ["item_logp", "pair_logp"]


def configure_cache() -> None:
    """Use the User Cache Unless the Caller Selected a JAX Cache."""
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)

    if jax.config.jax_compilation_cache_dir is None:
        root = Path(os.environ.get("XDG_CACHE_HOME", ""))
        if not root.is_absolute():
            root = Path.home() / ".cache"

        jax.config.update(
            "jax_compilation_cache_dir", str(root / "polarization" / "jax")
        )


# use one compiled shape for the short item margins common in survey panels
MIN_CUTS = 6
MIN_YEARS = 32
# evaluate pairs in one batch shape: fewer traces and compiles beat tighter tails
BATCH = 512


def pad_to(x: np.ndarray, shape: tuple[int, ...], fill: float = 0) -> np.ndarray:
    x = x.astype(float, copy=False)

    if x.shape == shape:
        return x

    return np.pad(
        x,
        [(0, size - old) for size, old in zip(shape, x.shape, strict=True)],
        constant_values=fill,
    )


def _finite_width(low: Array, high: Array) -> Array:
    finite = jnp.isfinite(low) & jnp.isfinite(high)
    return jnp.where(finite, high, 0) - jnp.where(finite, low, 0)


def _interval(low: Array, high: Array, width: Array) -> Array:
    # reflect the positive tail and differentiate unbounded intervals at finite points
    valid = (low < high) | (width > 0)
    lo, hi = jnp.where(valid, low, -1), jnp.where(valid, high, 1)
    x, y = jnp.where(lo > 0, -hi, lo), jnp.where(lo > 0, -lo, hi)

    def logcdf(z: Array) -> Array:
        finite = jnp.isfinite(z)
        return jnp.where(
            finite, sp.log_ndtr(jnp.where(finite, z, 0)), jnp.minimum(z, 0)
        )

    # form the width before translating the bounds: even their difference
    # can disappear when a narrow interval is far from the fitted location.
    mid = jnp.where(jnp.isfinite(x), x, 0) + width / 2
    narrow = (width > 0) & (width * (1 + abs(mid)) < 1e-5)
    local = jnp.log(jnp.where(narrow, width, 1)) - mid**2 / 2 - np.log(2 * np.pi) / 2
    x, y = jnp.where(narrow, -1, x), jnp.where(narrow, 1, y)
    upper = logcdf(y)
    return jnp.where(
        valid,
        jnp.where(narrow, local, upper + jnp.log(-jnp.expm1(logcdf(x) - upper))),
        -jnp.inf,
    )


def inverse_margin(counts: np.ndarray, link: Link = "probit") -> np.ndarray:
    quantile = ndtri if link == "probit" else logit
    totals = counts.sum(axis=1, keepdims=True)
    cumulative = counts.cumsum(axis=1)[:, :-1]
    # use the smaller tail to retain exact infinities for empty end categories
    upper = counts[:, ::-1].cumsum(axis=1)[:, -2::-1]
    with np.errstate(invalid="ignore"):
        return np.where(
            cumulative < upper, quantile(cumulative / totals), -quantile(upper / totals)
        )


def location_scale(cuts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sigma = np.ptp(cuts[0]) / np.ptp(cuts, axis=1)
    return cuts[0].mean() - sigma * cuts.mean(axis=1), 2 * np.log(sigma)


def margin_parameters(
    counts: np.ndarray, link: Link = "probit"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert the Margins and Align Their Locations and Scales to the Base Year."""
    cuts = inverse_margin(counts, link)
    return cuts, *location_scale(cuts)


@jax.jit
def standardized_cuts(cuts: Array, mu: Array | float, s: Array | float) -> Array:
    cuts = jnp.asarray(cuts, dtype=jnp.float64)
    finite = jnp.isfinite(cuts)
    return jnp.where(
        finite,
        (jnp.where(finite, cuts, 0) - mu)
        * jnp.exp(-jnp.asarray(s, dtype=jnp.float64) / 2),
        cuts,
    )


def empirical_influence(cuts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Differentiate Finite Empirical Cuts With Respect to Category Counts."""
    result = np.zeros((len(counts), len(cuts)))
    finite = np.isfinite(cuts)
    if finite.any():
        lower = counts.cumsum()[:-1][finite]
        upper = counts[::-1].cumsum()[-2::-1][finite]
        below = np.arange(len(counts))[:, None] <= np.flatnonzero(finite)
        result[:, finite] = (
            np.where(below, upper, -lower)
            * np.sqrt(2 * np.pi)
            * np.exp(cuts[finite] ** 2 / 2)
            / counts.sum() ** 2
        )
    return result


def item_logp(
    cuts: Array,
    mu: Array | float = 0.0,
    s: Array | float = 0.0,
    link: Link = "probit",
) -> Array:
    """Map Invariant Cuts, Location, and Log Variance to Category Log Masses."""
    edges = jnp.r_[-jnp.inf, jnp.asarray(cuts, dtype=jnp.float64), jnp.inf]
    a = standardized_cuts(edges, mu, s)
    width = _finite_width(edges[:-1], edges[1:]) * jnp.exp(
        -jnp.asarray(s, dtype=jnp.float64) / 2
    )

    if link == "logit":
        # factor F(high) - F(low) into F(high) F(-low) (1 - exp(-width))
        low, high = a[:-1], a[1:]
        gap = jnp.where(width > 0, width, jnp.inf)
        mass = (
            jax.nn.log_sigmoid(high)
            + jax.nn.log_sigmoid(-low)
            + jnp.log(-jnp.expm1(-gap))
        )
        return jnp.where(high > low, mass, -jnp.inf)

    return _interval(a[:-1], a[1:], width)


@jax.jit(static_argnums=1)
def unpack(theta: Array, cuts: int) -> tuple[Array, Array, Array]:
    tau = theta[0] + jnp.r_[0.0, jnp.cumsum(jnp.exp(theta[1:cuts]))]
    mu, s = theta[cuts:].reshape(-1, 2).T
    return tau, jnp.r_[0.0, mu], jnp.r_[0.0, s]


def _loss(
    theta: Array,
    counts: Array,
    ncuts: int,
    link: Link = "probit",
) -> Array:
    tau, mu, s = unpack(theta, counts.shape[1] - 1)
    tau = jnp.where(jnp.arange(len(tau)) < ncuts, tau, jnp.inf)
    logp = jax.vmap(lambda m, v: item_logp(tau, m, v, link=link))(mu, s)
    return -jnp.sum(counts * jnp.where(counts > 0, logp, 0))


item_objective = jax.jit(jax.value_and_grad(_loss), static_argnames="link")


@jax.jit(static_argnames="link")
def item_derivatives(
    theta: Array, counts: Array, link: Link = "probit"
) -> tuple[Array, Array, Array]:
    def local(point: Array) -> Array:
        return item_logp(
            point[:-2],
            point[-2],
            point[-1],
            link=link,
        )

    def loss(point: Array) -> Array:
        return -jnp.dot(counts, jnp.where(counts > 0, local(point), 0))

    jac = jax.jacfwd(lambda x: standardized_cuts(x[:-2], x[-2], x[-1]))(theta)
    return jax.jacfwd(local)(theta), jax.hessian(loss)(theta), jac


def item_system(
    tau: np.ndarray,
    mu: np.ndarray,
    s: np.ndarray,
    counts: np.ndarray,
    link: Link = "probit",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble Cell Scores, Observed Information, and Cut Jacobians Across Years."""
    years, categories = counts.shape
    cuts = len(tau)
    width = max(MIN_CUTS, cuts)
    size = cuts + 2 * (years - 1)
    scores = np.zeros((years, categories, size))
    jacobian = np.zeros((years, cuts, size))
    information = np.zeros((size, size))
    padded = pad_to(tau, (width,), np.inf)
    for t, margin in enumerate(counts):
        active = np.r_[:cuts, width : width + 2] if t else np.arange(cuts)
        cols = np.r_[:cuts, cuts + 2 * t - 2 : cuts + 2 * t] if t else active
        score, hessian, jac = map(
            np.asarray,
            item_derivatives(
                np.r_[padded, mu[t], s[t]], pad_to(margin, (width + 1,)), link
            ),
        )
        scores[t][:, cols] = score[:categories, active]
        jacobian[t][:, cols] = jac[:cuts, active]
        information[np.ix_(cols, cols)] += hessian[np.ix_(active, active)]
    return scores, information, jacobian


# gauss-legendre quadrature for owen's t and the conditional intervals
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)
_LEFT = (_NODES + 1) / 2
_RIGHT = _LEFT[::-1].copy()
_LOG_WEIGHT = np.log(_WEIGHTS / 2)


def _owens_t(h: Array, slope: Array) -> Array:
    """Integrate Owen's T for a Nonnegative Height and a Slope in the Unit Interval."""
    t = slope[..., None] * _LEFT
    integrand = jnp.exp(-(h[..., None] ** 2) * (1 + t * t) / 2) / (1 + t * t)
    return slope * (integrand @ _WEIGHTS) / (4 * np.pi)


def _conditional_bound(h: Array, k: Array, r: Array) -> Array:
    # form k - r h from exact differences so that it survives |r| near one
    offset = jnp.where(r > 0, (k - h) + (1 - r) * h, (k + h) - (1 + r) * h)
    return offset / jnp.sqrt((1 - r) * (1 + r))


@jax.custom_jvp
def _dependence(x: Array, y: Array, r: Array) -> Array:
    """Subtract the Independent Mass From the Bivariate Normal CDF at Finite Cuts.

    Owen's decomposition keeps both integrands analytic on the unit interval,
    so one quadrature rule holds its absolute accuracy at every correlation.
    """

    def half(h: Array, k: Array) -> Array:
        u = _conditional_bound(h, k, r)
        p, q = abs(h), abs(u)
        low, high = jnp.minimum(p, q), jnp.maximum(p, q)
        t = _owens_t(high, low / jnp.where(high > 0, high, 1))
        # reflect slopes above one onto the unit interval
        cp, cq = sp.ndtr(p), sp.ndtr(q)
        t = jnp.where(q > p, (cp + cq) / 2 - cp * cq - t, t)
        return sp.ndtr(h) / 2 - jnp.where((u < 0) ^ (h < 0), -t, t)

    joint = half(x, y) + half(y, x) - ((x < 0) ^ (y < 0)) / 2
    # the decomposition has no limit at the origin, where the orthant mass is exact
    origin = (x == 0) & (y == 0)
    joint = jnp.where(origin, 0.25 + jnp.arcsin(r) / (2 * np.pi), joint)
    return joint - sp.ndtr(x) * sp.ndtr(y)


@_dependence.defjvp
def _dependence_jvp(
    primals: tuple[Array, Array, Array], tangents: tuple[Array, Array, Array]
) -> tuple[Array, Array]:
    """Differentiate in Closed Form: Conditional CDFs in the Cuts, Density in Rho."""
    x, y, r = primals
    dx, dy, dr = tangents

    def partial(h: Array, k: Array) -> Array:
        conditional = sp.ndtr(_conditional_bound(h, k, r)) - sp.ndtr(k)
        return jnp.exp(-h * h / 2) / np.sqrt(2 * np.pi) * conditional

    density = jnp.exp(-((x - y) ** 2 / (1 - r) + (x + y) ** 2 / (1 + r)) / 4) / (
        2 * np.pi * jnp.sqrt((1 - r) * (1 + r))
    )
    return _dependence(x, y, r), partial(x, y) * dx + partial(y, x) * dy + density * dr


def _corner_logp(r: Array, a: Array, b: Array) -> Array:
    x, y = a[:, None], b[None, :]
    finite = jnp.isfinite(x) & jnp.isfinite(y)
    corners = _dependence(jnp.where(finite, x, 0), jnp.where(finite, y, 0), r)
    corners = jnp.pad(jnp.where(finite, corners, 0), 1)
    base = jnp.exp(item_logp(a)[:, None] + item_logp(b)[None, :])
    mass = base + jnp.diff(jnp.diff(corners, axis=0), axis=1)
    return jnp.where(mass > 0, jnp.log(jnp.where(mass > 0, mass, 1)), -jnp.inf)


def _conditional_logp(r: Array, bounds: Array) -> Array:
    finite = jnp.isfinite(bounds)
    edges = jnp.where(finite, bounds, 0)
    radius = lax.stop_gradient(jnp.max(jnp.abs(edges)) + 14)
    low = jnp.where(finite[0], bounds[0], -radius)
    high = jnp.where(finite[1], bounds[1], radius)
    # split at conditional changes of category and constrained density modes
    cross = edges[2:] / jnp.where(jnp.abs(r) > 1e-12, r, 1)
    sd = jnp.sqrt((1 - r) * (1 + r))
    transition = 8 * sd / jnp.maximum(abs(r), 1e-12)

    # extremely discordant rectangles concentrate at their nearest corner
    def corner_width(x: Array) -> Array:
        nearest = jnp.clip(r * x, bounds[2], bounds[3])
        distance = abs(x - r * nearest)
        return 36 * sd**2 / jnp.maximum(sd, distance)

    interior = lax.stop_gradient(
        jnp.r_[
            cross,
            cross - transition,
            cross + transition,
            r * edges[2:],
            low + corner_width(low),
            high - corner_width(high),
        ]
    )
    interior = jnp.where(
        interior <= low, low, jnp.where(interior >= high, high, interior)
    )
    breaks = jnp.sort(jnp.r_[low, high, interior])
    width = jnp.diff(breaks)[:, None]
    x = _RIGHT * breaks[:-1, None] + _LEFT * breaks[1:, None]
    lower, u = (edges[2] - r * x) / sd, (edges[3] - r * x) / sd
    logp = _interval(
        jnp.where(finite[2], lower, -jnp.inf),
        jnp.where(finite[3], u, jnp.inf),
        _finite_width(bounds[2], bounds[3]) / sd,
    )
    logs = logp - x * x / 2 - np.log(2 * np.pi) / 2 + _LOG_WEIGHT
    return sp.logsumexp(
        jnp.where(width > 0, logs + jnp.log(jnp.where(width > 0, width, 1)), -jnp.inf)
    )


def pair_logp(r: Array, a: Array, b: Array, occupied: Array | bool) -> Array:
    """Evaluate Joint Log Masses for a Batch of Correlations and Fixed Margins.

    The inverse margins and location-scale coordinates above define the item inputs.
    """
    r, a, b = (jnp.asarray(v, dtype=jnp.float64) for v in (r, a, b))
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
    # differenced corners lose relative accuracy only in small cells
    direct = valid & (logp < np.log(1e-7))

    def refine(values: Array) -> Array:
        block = 16
        size = ((direct.size + block - 1) // block) * block
        index = jnp.flatnonzero(direct, size=size, fill_value=direct.size)

        def integrate(cells: Array) -> Array:
            t, i, j = jnp.unravel_index(cells, direct.shape)
            bounds = jnp.stack((x[t, i], x[t, i + 1], y[t, j], y[t, j + 1]), axis=1)
            return jax.vmap(_conditional_logp)(r[t], bounds)

        def evaluate(cells: Array) -> Array:
            return lax.cond(
                cells[0] < direct.size, integrate, lambda _: jnp.zeros(block), cells
            )

        fixed = lax.map(evaluate, index.reshape(-1, block))
        return (
            values.ravel()
            .at[index]
            .set(fixed.ravel(), mode="drop")
            .reshape(values.shape)
        )

    return jnp.where(valid, lax.cond(direct.any(), refine, lambda v: v, logp), -jnp.inf)


@jax.jit(compiler_options={"xla_backend_optimization_level": 1})
def _likelihood(r: Array, a: Array, b: Array, counts: Array) -> Array:
    occupied = counts > 0
    logp = pair_logp(r, a, b, occupied)
    return jnp.sum(counts * jnp.where(occupied, logp, 0), axis=(1, 2))


@jax.jit(compiler_options={"xla_backend_optimization_level": 1})
def _pair_derivatives(
    r: Array, a: Array, b: Array, counts: Array
) -> tuple[Array, Array, Array, Array]:
    """Differentiate Cell Scores in Rho and Both Sets of Cutpoints."""

    def scores(r: Array, a: Array, b: Array) -> Array:
        return jax.jvp(
            lambda x: pair_logp(x, a, b, counts > 0), (r,), (jnp.ones_like(r),)
        )[1]

    # alternating cuts affect opposite edges of each cell, so two directions
    # per axis suffice for all mixed partials. the fifth gives rho curvature.
    def direction(k: Array) -> tuple[Array, Array]:
        da = jnp.isfinite(a) & (jnp.arange(a.shape[1]) % 2 == k)
        db = jnp.isfinite(b) & (jnp.arange(b.shape[1]) % 2 == k - 2)
        return jax.jvp(
            scores,
            (r, a, b),
            (jnp.full_like(r, k == 4), da.astype(a.dtype), db.astype(b.dtype)),
        )

    score, derivative = jax.vmap(direction, out_axes=(None, 0))(jnp.arange(5))

    def mixed(axis: int, width: int) -> Array:
        partial = derivative[2 * axis : 2 * axis + 2] * counts
        summed = partial.sum(axis=3 - axis)
        idx = jnp.arange(width)
        return (summed[idx % 2, :, idx] + summed[idx % 2, :, idx + 1]).T

    information = -(counts * derivative[4]).sum(axis=(1, 2))
    return score, information, mixed(0, a.shape[1]), mixed(1, b.shape[1])


def _blocks(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> Iterator[tuple[int, tuple[np.ndarray, ...]]]:
    n, left, right = counts.shape
    dims = left, right
    # evaluate one padded block even without pairs so that outputs keep their shape
    for start in range(0, max(n, 1), BATCH):
        stop = min(start + BATCH, n)
        yield (
            stop - start,
            (
                pad_to(r[start:stop], (BATCH,)),
                pad_to(a[start:stop], (BATCH, dims[0] - 1), np.inf),
                pad_to(b[start:stop], (BATCH, dims[1] - 1), np.inf),
                pad_to(counts[start:stop], (BATCH, *dims)),
            ),
        )


def pair_likelihood(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    blocks = [(n, _likelihood(*args)) for n, args in _blocks(r, a, b, counts)]
    return np.concatenate([np.asarray(value)[:n] for n, value in blocks])


def pair_derivatives(
    r: np.ndarray, a: np.ndarray, b: np.ndarray, counts: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return Cell Scores, Information, and Mixed Cut Derivatives."""
    blocks = [(n, _pair_derivatives(*args)) for n, args in _blocks(r, a, b, counts)]
    score, information, left, right = (
        np.concatenate([np.asarray(outputs[k])[:n] for n, outputs in blocks])
        for k in range(4)
    )
    return (
        score[:, : a.shape[1] + 1, : b.shape[1] + 1],
        information,
        left[:, : a.shape[1]],
        right[:, : b.shape[1]],
    )


def fit_item_parameters(
    counts: np.ndarray,
    link: Link = "probit",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cuts = counts.shape[1] - 1

    if cuts == 2 or len(counts) == 1:
        return margin_parameters(counts, link)

    initial, mu, s = margin_parameters(counts + 0.5, link)
    tau = initial[0]
    years = len(counts)
    extra = max(0, MIN_CUTS - cuts)
    padding = max(0, MIN_YEARS - years)

    def pack(tau: np.ndarray, mu: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.r_[
            tau[0],
            np.log(np.diff(tau)),
            np.zeros(extra),
            np.column_stack((mu[1:], s[1:])).ravel(),
            np.zeros(2 * padding),
        ]

    args = (np.pad(counts / counts.sum(), ((0, padding), (0, extra))), cuts, link)
    result = minimize(
        item_objective,
        pack(tau, mu, s),
        args=args,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 3000, "maxls": 50},
    )

    tau, mu, s = map(np.asarray, unpack(result.x, cuts + extra))
    tau, mu, s = tau[:cuts], mu[:years].copy(), s[:years].copy()
    cells, information, _ = item_system(
        tau,
        mu,
        s,
        counts,
        link,
    )
    step = np.linalg.solve(information, np.einsum("tc,tcp->p", counts, cells))
    tau = tau + step[:cuts]
    mu[1:] += step[cuts::2]
    s[1:] += step[cuts + 1 :: 2]
    _, score = item_objective(pack(tau, mu, s), *args)

    if not np.max(np.abs(score)) < 1e-9:
        raise RuntimeError(f"Invariance Score Did Not Converge: {result.message}")

    return np.asarray(standardized_cuts(tau, mu[:, None], s[:, None])), mu, s
