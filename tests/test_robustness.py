from dataclasses import replace

import polars as pl

from polarization.data.survey import Survey
from polarization.robustness import invariance_specs, run
from polarization.specification import BASELINE

SIMULATED = replace(BASELINE, start=2000, end=None)


def test_run_labels_common_draws(simulated_survey: Survey) -> None:
    """Return One Block of Draws per Spec With Ordered Spec Labels."""
    specs = [SIMULATED, replace(SIMULATED, name="drop", label="Drop", drop=("c",))]
    draws = run(simulated_survey, specs, size=20)
    assert draws["spec"].dtype == pl.Enum(["baseline", "drop"])
    counts = draws.group_by("spec", "estimand", "year").len()
    assert (counts["len"] == 20).all()
    assert counts.height == 2 * 4 * draws["estimand"].n_unique()


def test_invariance_specs_start_at_baseline(simulated_survey: Survey) -> None:
    """Lead With the Baseline and Never Repeat an Item Set."""
    specs = invariance_specs(simulated_survey, SIMULATED)
    assert specs[0] == SIMULATED
    assert len({(spec.free, spec.drop) for spec in specs}) == len(specs)
