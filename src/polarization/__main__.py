from pathlib import Path

import numpy as np
import polars as pl

from polarization.data.gss import load_gss
from polarization.estimators.two_stage import NullCorrelations, fit_two_stage, timed


def write_timings(output: Path, seconds: dict[str, float]) -> None:
    pl.DataFrame({"step": list(seconds), "seconds": list(seconds.values())}).write_csv(
        output / "timing.csv"
    )


def main() -> None:
    """Fit the Balanced GSS Since 1988 and Write Posterior Summaries."""
    seconds = {}

    with timed(seconds, "load_gss"):
        survey = load_gss()

    with timed(seconds, "balance"):
        survey = survey.balanced(1988)

    output = Path("output")
    output.mkdir(exist_ok=True)

    rng = np.random.default_rng(1988)

    try:
        fit = fit_two_stage(survey, rng)
    except NullCorrelations as exc:
        exc.pairs.write_csv(output / "null_correlations.csv")
        exc.invariance.write_csv(output / "invariance.csv")
        seconds.update(exc.seconds)
        write_timings(output, seconds)
        minimum = [
            float(np.linalg.eigvalsh(r**2)[0]) if np.isfinite(r).all() else None
            for r in exc.correlations[:-1]
        ]
        pl.DataFrame(
            {"departure_year": exc.years[:-1], "minimum_eigenvalue": minimum}
        ).write_csv(output / "kernels.csv")
        raise

    seconds.update(fit.seconds)

    with timed(seconds, "summaries"):
        summaries = fit.summaries(rng)

    summaries.write_csv(output / "estimands.csv")
    fit.thresholds.invariance.write_csv(output / "invariance.csv")
    pl.DataFrame(
        {"departure_year": fit.years[:-1], "minimum_eigenvalue": fit.min_eigenvalues}
    ).write_csv(output / "kernels.csv")
    hyper = fit.hyperparameters
    pl.DataFrame(
        {
            "log_omega": hyper.draws[:, 0],
            "log_eta": hyper.draws[:, 1],
            "weight": hyper.weights,
        }
    ).write_csv(output / "hyperparameter_draws.csv")
    hyper.summaries().with_columns(ess=pl.lit(hyper.ess)).write_csv(
        output / "hyperparameters.csv"
    )
    write_timings(output, seconds)


if __name__ == "__main__":
    main()
