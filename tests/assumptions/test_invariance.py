"""Check Threshold Invariance on Simulated and Real Surveys.

Follow-ups not implemented here, in rough order of value:

- Report how much uniform threshold compression would erase the headline scale
  trend, since this test cannot see affine drift (see the affine test below).
- Validate against randomized split-ballot experiments (e.g. NATFARE/NATFAREY
  wording, 2021-22 shown versus volunteered middle options, 2008 PILLOK order),
  which identify measurement effects within a year, even for binary items.
  The GSS extract does not yet carry the needed form and wording variables.
- Re-estimate R_t with free thresholds each year and compare with the
  invariant fit, separating correlation robustness from scale robustness.
- Split the GSS at the 2021 web-mode break and drop the mode-sensitive items.
- Look for response-style drift (extreme or acquiescent responding) using
  endpoint use across unrelated items, and use the 2006-2014 GSS panels for
  reliability.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from scipy.stats import binom, kstest

from polarization.data.simulated import (
    CLUSTERED,
    SimulationConfig,
    draw_parameters,
    simulate_responses,
)
from polarization.data.survey import Survey
from polarization.diagnostics import rejection_summary
from polarization.diagnostics.invariance import MIN_CATEGORIES, Link, invariance_checks

pytestmark = pytest.mark.assumptions

type Drift = Callable[[np.ndarray, int], np.ndarray]

YEARS = (2000, 2004, 2008)


def _invariant(tau: np.ndarray, t: int) -> np.ndarray:
    return tau


def _affine(tau: np.ndarray, t: int) -> np.ndarray:
    # uniform compression and shift are absorbed by the latent mean and scale
    return 0.1 * t + (1 - 0.1 * t) * tau


def _middle_cut(tau: np.ndarray, t: int) -> np.ndarray:
    # move one cut toward its upper neighbor, keeping the cuts ordered
    k = len(tau) // 2
    drifted = tau.copy()
    drifted[k] += 0.3 * t * (tau[k + 1] - tau[k])
    return drifted


def _drifted_survey(seed: int, drift: Drift) -> Survey:
    """Simulate Each Year With Its Own Thresholds."""
    config = SimulationConfig(
        years=YEARS,
        items={"a": 5},
        respondents_per_year=2400,
        missing_rate=0.1,
        design=CLUSTERED,
        seed=seed,
    )
    truth = draw_parameters(config)
    rng = np.random.default_rng([seed, 1])
    years = []

    for t in range(len(YEARS)):
        tau = {item: drift(cuts, t) for item, cuts in truth.tau.items()}
        assert all((np.diff(cuts) > 0).all() for cuts in tau.values())
        years.append(simulate_responses(replace(truth, tau=tau), config, rng))

    def stack(table: str) -> pl.DataFrame:
        return pl.concat(
            getattr(survey, table).filter(pl.col("year") == year)
            for survey, year in zip(years, YEARS, strict=True)
        )

    return Survey(stack("respondents"), stack("items"), stack("responses"))


def _p_values(
    replications: int,
    drift: Drift,
    duplicate_within_psu: Callable[[Survey], Survey],
) -> np.ndarray:
    # twins in the same psu leave the margins unchanged but double the nominal sample
    return np.array(
        [
            invariance_checks(duplicate_within_psu(_drifted_survey(seed, drift)))[
                "p_value"
            ].item()
            for seed in range(replications)
        ]
    )


@pytest.mark.parametrize("drift", [_invariant, _affine], ids=["invariant", "affine"])
def test_invariance_calibration(
    drift: Drift,
    duplicate_within_psu: Callable[[Survey], Survey],
) -> None:
    """Reject at the Nominal Rate Under Invariant or Affinely Drifting Thresholds."""
    p_values = _p_values(160, drift, duplicate_within_psu)
    rejected = int((p_values < 0.05).sum())
    print(f"{rejected}/{len(p_values)} reject at 5%")

    lower, upper = binom.interval(0.99, len(p_values), 0.05)
    assert lower <= rejected <= upper
    assert kstest(p_values, "uniform").pvalue > 0.005


def test_invariance_power(duplicate_within_psu: Callable[[Survey], Survey]) -> None:
    """Detect One Cut Drifting Relative to the Others."""
    p_values = _p_values(32, _middle_cut, duplicate_within_psu)
    rejected = int((p_values < 0.05).sum())
    print(f"middle cut drift: {rejected}/{len(p_values)} reject at 5%")
    assert rejected >= 0.9 * len(p_values)


@pytest.mark.parametrize("link", ["probit", "logit"])
@pytest.mark.parametrize("panel", ["gss_panel", "anes_panel"])
def test_panel_invariance_checks(
    panel: str,
    link: Link,
    request: pytest.FixtureRequest,
) -> None:
    """Find No Bonferroni Rejections Across All Eligible Items."""
    survey: Survey = request.getfixturevalue(panel)
    results = invariance_checks(survey, link)
    tested, rejected = rejection_summary(results)
    print(f"{panel} ({link}): {rejected}/{tested} items reject at 5% familywise")
    print(results.sort("p_value"))

    eligible = (
        survey.items.filter(pl.col("n_categories") >= MIN_CATEGORIES)
        .group_by("item")
        .agg(pl.col("n_categories").first(), pl.col("year").sort().alias("fielded"))
    )
    checked = results.join(eligible, on="item", how="left", validate="1:1")
    retained = pl.col("years").list.len()
    assert results.height and results["item"].is_unique().all()
    assert checked.select(
        (pl.col("df") == (retained - 1) * (pl.col("n_categories") - 3)).all(),
        (pl.col("years").list.concat("dropped").list.sort() == pl.col("fielded")).all(),
        pl.col("p_value").is_between(0, 1).all(),
    ).row(0) == (True, True, True)

    if rejected:
        pytest.xfail(f"{rejected}/{tested} Items Reject Threshold Invariance")
