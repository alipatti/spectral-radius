from pathlib import Path

import numpy as np

from polarization.data.gss import load_gss
from polarization.estimators.two_stage import fit_two_stage
from polarization.reporting import (
    estimand_quantiles,
    hyperparameter_summary,
    invariance_table,
    kernel_diagnostics,
    scale_table,
)


def main() -> None:
    """Fit the Balanced 1988–2018 GSS and Write Posterior Summaries."""
    rng = np.random.default_rng(1988)
    fit = fit_two_stage(load_gss().balanced(1988, 2018), rng)
    stage = fit.first_stage
    output = Path("output")
    output.mkdir(exist_ok=True)
    estimand_quantiles(fit, rng).write_csv(output / "estimands.csv")
    invariance_table(stage.thresholds).write_csv(output / "invariance.csv")
    scale_table(stage.thresholds).write_csv(output / "scales.csv")
    kernel_diagnostics(fit).write_csv(output / "kernels.csv")
    hyperparameter_summary(fit.posterior.hyperparameters).write_csv(
        output / "hyperparameters.csv"
    )


if __name__ == "__main__":
    main()
