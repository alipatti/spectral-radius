from pathlib import Path

import numpy as np
import polars as pl

from polarization.data.gss import load_gss
from polarization.estimators.two_stage import fit_two_stage


def main() -> None:
    """Fit the Balanced 1988–2018 GSS and Write Posterior Summaries."""
    rng = np.random.default_rng(1988)
    fit = fit_two_stage(load_gss().balanced(1988, 2018), rng)
    stage = fit.first_stage
    output = Path("output")
    output.mkdir(exist_ok=True)
    fit.summaries(rng).write_csv(output / "estimands.csv")
    stage.thresholds.invariance.write_csv(output / "invariance.csv")
    stage.thresholds.scales.write_csv(output / "scales.csv")
    pl.DataFrame(
        {
            "year": stage.years,
            "minimum_eigenvalue": fit.min_eigenvalues,
            "projection_distance": fit.projection_distances,
        }
    ).write_csv(output / "kernels.csv")
    hyper = fit.hyperparameters
    hyper.summaries().with_columns(ess=pl.lit(hyper.ess)).write_csv(
        output / "hyperparameters.csv"
    )


if __name__ == "__main__":
    main()
