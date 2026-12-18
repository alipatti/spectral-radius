"""Resolve Each Survey's Sample, Output Name, and Analysis Window Together."""

from dataclasses import dataclass
from typing import Literal

from polarization.data.anes import load_anes
from polarization.data.ces import load as load_ces
from polarization.data.ess import load as load_ess
from polarization.data.gss import load_gss
from polarization.data.survey import Survey
from polarization.specification import BASELINE, Spec

type Source = Literal["gss", "anes", "ces", "ess"]


@dataclass(frozen=True)
class Sample:
    name: str
    survey: Survey
    baseline: Spec = BASELINE


def load_source(source: Source, country: str | None = None) -> Sample:
    """Resolve One Repeated Survey, Keeping Each ESS Country Separate."""
    if source != "ess" and country is not None:
        raise ValueError("Only ESS Accepts --country")

    match source:
        case "gss":
            return Sample(source, load_gss(), Spec(start=1988, end=2018))
        case "anes":
            return Sample(source, load_anes(), Spec(start=2004))
        case "ces":
            # the 2018 environmental battery was on the post-election survey
            return Sample(
                source, load_ces(post_years=(2018,)), Spec(start=2014, end=2024)
            )
        case "ess":
            if not country:
                raise ValueError("Specify an ESS Country Code With --country, e.g. DE")

            code = country.strip().upper()
            return Sample(f"ess-{code}", load_ess(code))
