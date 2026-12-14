import numpy as np
import polars as pl
import pytest

from polarization.data.simulated import SimulationConfig, simulate
from polarization.estimators.two_stage import fit_two_stage
from polarization.reporting import estimand_quantiles, hyperparameter_summary


@pytest.fixture(scope="module")
def replications() -> pl.DataFrame:
    years = (1988, 1989, 1991, 1994, 1995, 1997, 2000, 2001, 2003, 2006, 2007, 2009)
    items = {f"item_{j:02d}": 2 if j % 2 == 0 else 3 + j % 3 for j in range(16)}
    rows = []

    for seed in range(32):
        survey, truth = simulate(
            SimulationConfig(
                years=years,
                items=items,
                respondents_per_year=2500,
                omega=0.08,
                psi=0.08 * np.sqrt(0.7),
                seed=seed,
            )
        )
        rng = np.random.default_rng(1000 + seed)
        fit = fit_two_stage(survey, rng)
        lower, upper = np.quantile(
            fit.posterior.draw(rng, 2000)[:, 1:], [0.05, 0.95], axis=0
        )
        binary = [items[name] == 2 for name in truth.items]
        covered = (lower <= truth.s[1:]) & (truth.s[1:] <= upper)
        summary = estimand_quantiles(fit, rng, 2000)
        means = hyperparameter_summary(fit.posterior.hyperparameters)["mean"]
        intervals = summary.filter(pl.col("estimand") == "squared_norm")
        scale = np.exp(truth.s / 2)
        sigma = scale[:, :, None] * truth.R * scale[:, None, :]
        norm = (sigma**2).sum(axis=(1, 2))
        hits = (intervals["p05"].to_numpy() <= norm) & (
            norm <= intervals["p95"].to_numpy()
        )
        rows.append(
            (
                means[0] - truth.omega,
                means[1] - truth.psi,
                covered[:, binary].mean(),
                hits[1:].mean(),
                hits[0],
            )
        )

    return pl.DataFrame(
        rows, schema=["omega_bias", "psi_bias", "binary", "norm", "base"], orient="row"
    )
