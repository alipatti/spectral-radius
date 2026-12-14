from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest

from polarization.data.anes import load_anes
from polarization.data.anes.download import DIGESTS
from polarization.data.gss import load_gss
from polarization.data.gss.download import REQUIRED_COLUMNS
from polarization.data.simulated import CLUSTERED, SimulationConfig, simulate
from polarization.data.survey import Survey
from polarization.estimators.first_stage import FirstStage, fit_first_stage


@pytest.fixture(scope="session")
def simulated_survey() -> Survey:
    """Mix Binary and Ordered Items Over Unequally Spaced, Clustered Samples."""
    config = SimulationConfig(
        years=(2000, 2002, 2005, 2006),
        items={"c": 2, "a": 3, "b": 4},
        respondents_per_year=400,
        missing_rate=0.1,
        design=CLUSTERED,
        party_missing_rate=0.02,
    )
    return simulate(config)[0]


@pytest.fixture(scope="session")
def first_stage(simulated_survey: Survey) -> FirstStage:
    """Fit the Shared Clustered Survey Once."""
    return fit_first_stage(simulated_survey)


@pytest.fixture(scope="session")
def gss_panel() -> Survey:
    """Use the Cached GSS Panel Without Downloading or Rebuilding an Extract."""
    cache = Path("data/gss")
    extract = cache / "gss7224_r3a_opinions.parquet"

    if not extract.is_file():
        pytest.skip("GSS Column Extract Is Not Cached")

    assert set(REQUIRED_COLUMNS) <= pl.read_parquet_schema(extract).keys()
    return load_gss(cache).balanced(1988, 2018)


@pytest.fixture(scope="session")
def anes_cross_sections() -> Survey:
    """Use the Cached ANES Cross-Sections With Their Survey Designs."""
    cache = Path("data/anes")

    if not all((cache / name).is_file() for name in DIGESTS):
        pytest.skip("ANES Subsets Are Not Cached")

    return load_anes(cache)


@pytest.fixture(scope="session")
def anes_panel(anes_cross_sections: Survey) -> Survey:
    """Balance the ANES Cross-Sections From 2004 Onward."""
    return anes_cross_sections.balanced(2004)


@pytest.fixture(scope="session")
def duplicate_within_psu() -> Callable[[Survey], Survey]:
    """Give Each Respondent a Twin With the Same PSU and Responses."""

    def _duplicate_within_psu(sample: Survey) -> Survey:
        offset = sample.respondents["respondent_id"].to_numpy().max() + 1

        def twins(frame: pl.DataFrame) -> pl.DataFrame:
            return pl.concat(
                [frame, frame.with_columns(pl.col("respondent_id") + offset)]
            )

        return Survey(twins(sample.respondents), sample.items, twins(sample.responses))

    return _duplicate_within_psu
