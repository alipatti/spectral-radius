import polars as pl
import pytest
from recovery import POPULATIONS, SCENARIOS, pooled_scenarios, recovery, summarize


@pytest.fixture(scope="session", params=list(POPULATIONS))
def population(request: pytest.FixtureRequest) -> str:
    return request.param


@pytest.fixture(scope="session")
def population_recovery(population: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Stack Estimand Summaries and Walk Checks Over a Population's Scenarios."""
    return recovery(pooled_scenarios(population))


@pytest.fixture(scope="session")
def pooled(population_recovery: tuple[pl.DataFrame, pl.DataFrame]) -> pl.DataFrame:
    """Summarize Recovery Over a Population's Scenarios, With Seeds as Units."""
    return summarize(population_recovery[0], by="population")


@pytest.fixture(scope="session")
def by_scenario() -> pl.DataFrame:
    """Summarize Recovery Separately for Every Scenario."""
    return summarize(recovery(SCENARIOS)[0], by="scenario")
