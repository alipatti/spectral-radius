from dataclasses import replace

import numpy as np
import polars as pl

from polarization.data.survey import Survey
from polarization.robustness import invariance_specs, link_specs, run, scale_specs
from polarization.specification import BASELINE, fit

SIMULATED = replace(BASELINE, start=2000, end=None)


def test_run_labels_common_draws(simulated_survey: Survey) -> None:
    """Return One Block of Draws per Spec With Ordered Spec Labels."""
    specs = [SIMULATED, replace(SIMULATED, name="drop", label="Drop", drop=("c",))]
    draws = run(simulated_survey, specs, size=20)
    assert draws["spec"].dtype == pl.Enum(["baseline", "drop"])
    counts = draws.group_by("spec", "estimand", "year").len()
    assert (counts["len"] == 20).all()
    assert counts.height == 2 * 4 * draws["estimand"].n_unique()


def test_invariance_specs_skip_baseline(simulated_survey: Survey) -> None:
    """Leave Out the Baseline's Item Set and Never Repeat One."""
    specs = invariance_specs(simulated_survey, SIMULATED)
    item_sets = {(spec.free, spec.drop) for spec in specs}
    assert (SIMULATED.free, SIMULATED.drop) not in item_sets
    assert len(item_sets) == len(specs)


def test_scale_specs(simulated_survey: Survey) -> None:
    """Free the Complement of Each Identifying Item Set and Drop Binary Items."""
    three, more, binary = scale_specs(simulated_survey, SIMULATED)
    assert three.free == ("b",)
    assert more.free == ("a",)
    assert binary.drop == ("c",)


def test_link_specs(simulated_survey: Survey) -> None:
    """Pass the Logit Link Through Both Stages."""
    (logit,) = link_specs(SIMULATED)
    fitted = fit(
        simulated_survey,
        logit,
        np.random.default_rng(42),
        hyper_draws=64,
    )
    stage = fitted.first_stage
    assert stage.thresholds["b"].link == "logit"
    assert np.isfinite(stage.scales.covariance).all()
    assert all(np.isfinite(kernel.influences).all() for kernel in stage.kernels)
