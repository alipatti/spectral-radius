"""Resolve Lazy Samples and Their Paper Specifications."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import partial

from polarization.data import anes, ces, ess, gss, voteview
from polarization.data.survey import Survey
from polarization.ellipses import (
    Layout,
    Pair,
    covariance_layers,
    group_layers,
    model_layers,
)
from polarization.robustness import Check
from polarization.specification import BASELINE, Spec


@dataclass(frozen=True)
class Sample:
    name: str
    label: str
    series: str
    load: Callable[[], Survey]
    baseline: Spec = BASELINE
    extra_specs: Mapping[Check, tuple[Spec, ...]] = field(default_factory=dict)
    ellipses: Mapping[str, tuple[Layout, tuple[Pair, ...]]] = field(
        default_factory=dict
    )


def _fixed(sample: Sample, *args: str) -> Sample:
    if args:
        raise ValueError(f"{sample.label} Takes No Arguments")

    return sample


def _gss() -> Sample:
    baseline = Spec(start=1988, end=2018)
    drop_sex = replace(
        baseline,
        name="drop_sex",
        label="Drop `homosex` and `premarsx`",
        drop=("homosex", "premarsx"),
    )
    endpoints = tuple(Pair("", ("premarsx", "homosex"), index) for index in (0, -1))
    # screening every pair on the same estimates slightly overstates each feature
    return Sample(
        name="gss",
        label="GSS",
        series="GSS",
        load=gss.load,
        baseline=baseline,
        extra_specs={"scale": (drop_sex,)},
        ellipses={
            "factor": (
                covariance_layers,
                (
                    Pair("Scale", ("nateduc", "homosex")),
                    Pair("Concentration", ("helppoor", "eqwlth")),
                    Pair("Reinforcement", ("nateduc", "natspac")),
                ),
            ),
            "party": (
                partial(group_layers, grouping="party"),
                (
                    Pair("Within", ("natcrime", "natdrug")),
                    Pair("Cross-Cutting", ("cappun", "abhlth")),
                    Pair("Aligned", ("helppoor", "helpsick")),
                ),
            ),
            "model": (model_layers, endpoints),
            "endpoint": (partial(covariance_layers, cells=True), endpoints),
        },
    )


def _ess(*args: str) -> Sample:
    if len(args) != 1:
        raise ValueError("ESS Requires One Country Code")

    code = args[0].strip().upper()

    if len(code) != 2 or not code.isascii() or not code.isalpha():
        raise ValueError("Expected a Two-Letter ESS Country Code")

    label = f"ESS ({'Germany' if code == 'DE' else code})"
    return Sample(
        name=f"ess-{code}",
        label=label,
        series=label,
        load=partial(ess.load, code),
    )


def _voteview(*args: str) -> Sample:
    if len(args) != 2:
        raise ValueError("Voteview Requires a Chamber and a Congress Number")

    chamber, number = args

    if chamber not in ("House", "Senate") or not number.isdecimal() or int(number) < 1:
        raise ValueError("Expected House or Senate and a Positive Congress Number")

    congress = int(number)
    return Sample(
        name=f"voteview-{chamber}-{congress}",
        label=f"{chamber} (Congress {congress})",
        series=chamber,
        load=partial(voteview.load, chamber, congress),
    )


SOURCES: dict[str, Callable[..., Sample]] = {
    "gss": partial(_fixed, _gss()),
    "anes": partial(
        _fixed,
        Sample(
            name="anes",
            label="ANES",
            series="ANES",
            load=anes.load,
            baseline=Spec(start=2004),
        ),
    ),
    "ces": partial(
        _fixed,
        Sample(
            name="ces",
            label="CES",
            series="CES",
            # the 2018 environmental battery ran after the election
            load=partial(ces.load, post_years=(2018,)),
            baseline=Spec(start=2014, end=2024),
        ),
    ),
    "ess": _ess,
    "voteview": _voteview,
}


def resolve(source: str, *args: str) -> Sample:
    """Validate a Sample Request Without Loading Data."""
    if source not in SOURCES:
        raise ValueError(f"Unknown Source {source!r}. Choose From {', '.join(SOURCES)}")

    return SOURCES[source](*args)


PAPER = (
    resolve("gss"),
    resolve("anes"),
    resolve("ces"),
    resolve("ess", "DE"),
    *(
        resolve("voteview", chamber, str(congress))
        for chamber in ("House", "Senate")
        for congress in range(101, 119)
    ),
)
