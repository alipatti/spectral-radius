"""Name the Choices Behind a Fit So That Checks Can Vary Them One at a Time.

A `Spec` holds only the choices that some check varies, and its defaults are
the headline fit. A check changes one with `dataclasses.replace(BASELINE, ...)`.
The survey stays outside the spec, so every spec runs on any data source.

`fit` unpacks the spec into keyword arguments, so estimators never see it.
If threading options through gets painful (e.g. deep walk settings), we can
pass the spec itself further down instead.
"""

from dataclasses import dataclass

import numpy as np

from polarization.data.survey import Survey
from polarization.estimators.correction import Correction
from polarization.estimators.first_stage import fit_first_stage
from polarization.estimators.measurement import Link
from polarization.estimators.two_stage import TwoStageFit, fit_walk


@dataclass(frozen=True)
class Spec:
    """Describe One Fit Relative to the Headline."""

    name: str = "baseline"
    """Identifier used in file names and data frames."""
    label: str = "Baseline"
    """Display name for legends and tables, in typst markup."""
    start: int | None = None
    end: int | None = None
    """Inclusive window of the survey, open-ended when None."""
    balanced: bool = True
    """Keep only items fielded in every year of the window."""
    drop: tuple[str, ...] = ()
    """Items removed from the survey."""
    free: tuple[str, ...] = ()
    """Items kept with year-specific cuts and no scale observation."""
    link: Link = "probit"
    """Link for the item margins under a Gaussian copula."""
    correction: Correction = "iterated"
    """Estimate of first-stage bias: the iterated multiplier bootstrap or, as a
    robustness check, the grouped jackknife. The one-step bootstrap and no
    correction serve as comparisons."""


BASELINE = Spec()


def prepare(survey: Survey, spec: Spec) -> Survey:
    """Restrict a Survey to the Spec's Window and Items."""
    select = survey.balanced if spec.balanced else survey.window
    panel = select(spec.start, spec.end)
    return panel.without(spec.drop) if spec.drop else panel


def fit(
    survey: Survey,
    spec: Spec,
    rng: np.random.Generator,
    *,
    hyper_draws: int = 4096,
) -> TwoStageFit:
    """Fit Both Stages Under a Spec."""
    first_stage = fit_first_stage(
        prepare(survey, spec),
        free_items=spec.free,
        correction=spec.correction,
        link=spec.link,
    )
    return fit_walk(first_stage, rng, hyper_draws=hyper_draws)
