from dataclasses import replace

import numpy as np
import pytest

from polarization.data.survey import Survey
from polarization.estimators.first_stage import fit_first_stage
from polarization.specification import BASELINE, fit, prepare

SIMULATED = replace(BASELINE, start=2000, end=None)


def test_prepare_drops_items(simulated_survey: Survey) -> None:
    """Keep the Window and Remove Dropped Items."""
    survey = prepare(simulated_survey, replace(SIMULATED, drop=("c",)))
    assert sorted(survey.items["item"].unique()) == ["a", "b"]


def test_free_items_lose_scale_observations(simulated_survey: Survey) -> None:
    """Exclude a Freed Item From the Scale Observations but Keep Its Kernel Row."""
    spec = replace(SIMULATED, free=("b",))
    stage = fit_first_stage(prepare(simulated_survey, spec), free_items=spec.free)
    assert stage.kernels[0].items == ("a", "b", "c")
    assert set(stage.scales.item_index) == {0}
    assert stage.kernels[0].corrected(stage.correction).shape == (3, 3)


def test_unknown_free_item(simulated_survey: Survey) -> None:
    """Reject Freeing an Item the Survey Does Not Have."""
    with pytest.raises(ValueError, match="Free Items Not in Survey"):
        fit(simulated_survey, replace(SIMULATED, free=("z",)), np.random.default_rng(0))
