from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl

from polarization.cache import cached_fit, fingerprint
from polarization.data.survey import Survey
from polarization.specification import Spec

SPEC = Spec(start=0, end=None)


def test_fingerprint_tracks_design(simulated_survey: Survey) -> None:
    """Distinguish a Census From a Sample With the Same Observations."""
    census = replace(simulated_survey, census=True)
    assert fingerprint(census, SPEC) != fingerprint(simulated_survey, SPEC)


def test_cached_fit_reloads_with_generator_state(
    simulated_survey: Survey, tmp_path: Path
) -> None:
    """Reload a Stored Fit and Leave the Generator Where a Fresh Fit Would."""
    fresh = np.random.default_rng(0)
    first, _ = cached_fit("sim", simulated_survey, SPEC, fresh, tmp_path)
    loaded = np.random.default_rng(0)
    second, groups = cached_fit("sim", simulated_survey, SPEC, loaded, tmp_path)

    assert len(list(tmp_path.iterdir())) == 1
    assert set(groups) == set(simulated_survey.groupings)
    np.testing.assert_array_equal(
        first.first_stage.kernels[0].rho, second.first_stage.kernels[0].rho
    )
    assert fresh.random() == loaded.random()


def test_fingerprint_tracks_data(simulated_survey: Survey) -> None:
    """Change the Key When a Response Changes."""
    responses = simulated_survey.responses.with_columns(
        response=pl.when(pl.int_range(pl.len()) == 0)
        .then(pl.col("response").replace_strict({1: 2, 2: 1}, default=1))
        .otherwise("response")
    )
    changed = Survey(
        simulated_survey.respondents,
        simulated_survey.items,
        responses,
        simulated_survey.groups,
    )
    assert fingerprint(changed, SPEC) != fingerprint(simulated_survey, SPEC)
    assert fingerprint(simulated_survey, SPEC) == fingerprint(simulated_survey, SPEC)
