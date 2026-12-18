import json
from pathlib import Path

import pytest

from polarization.__main__ import _fit, figures, other_surveys
from polarization.data.simulated import SimulationConfig, simulate
from polarization.sources import PAPER, Sample, resolve


@pytest.mark.parametrize(
    ("args", "name", "label"),
    [
        (("gss",), "gss", "GSS"),
        (("anes",), "anes", "ANES"),
        (("ces",), "ces", "CES"),
        (("ess", " de "), "ess-DE", "ESS (Germany)"),
        (("ess", "GB"), "ess-GB", "ESS (GB)"),
        (("voteview", "House", "101", "118"), "voteview-House-101-118", "House"),
        (("voteview", "Senate", "001", "1"), "voteview-Senate-1-1", "Senate"),
    ],
)
def test_resolve(args: tuple[str, ...], name: str, label: str) -> None:
    """Name a Sample Without Loading Its Survey."""
    sample = resolve(*args)
    assert sample.name == name
    assert sample.label == label
    assert callable(sample.load)


@pytest.mark.parametrize(
    "args",
    [
        ("unknown",),
        ("gss", "DE"),
        ("anes", "DE"),
        ("ces", "DE"),
        ("ess",),
        ("ess", "DE", "GB"),
        ("ess", "../"),
        ("ess", "1A"),
        ("ess", "éé"),
        ("voteview",),
        ("voteview", "House"),
        ("voteview", "House", "118", "1"),
        ("voteview", "House", "118"),
        ("voteview", "Both", "101", "118"),
        ("voteview", "House", "0", "118"),
        ("voteview", "House", "-1", "118"),
        ("voteview", "Senate", "abc", "118"),
    ],
)
def test_invalid_arguments(args: tuple[str, ...]) -> None:
    """Reject Unknown Sources and Invalid Arguments Before Loading."""
    with pytest.raises(ValueError):
        resolve(*args)


def test_gss_specs() -> None:
    """Keep the GSS Exclusion in the Headline Window."""
    sample = resolve("gss")
    (spec,) = sample.extra_specs["scale"]
    assert spec.name == "drop_sex"
    assert spec.drop == ("homosex", "premarsx")
    assert (spec.start, spec.end) == (1988, 2018)
    assert set(sample.ellipses) == {"factor", "party", "model", "endpoint"}


def test_missing_draws(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Name Every Missing Sample Before Reading Any Draws."""
    monkeypatch.chdir(tmp_path)
    directory = Path("output") / PAPER[0].name
    directory.mkdir(parents=True)
    (directory / "draws.parquet").touch()

    with pytest.raises(FileNotFoundError) as error:
        other_surveys()

    assert PAPER[0].name not in str(error.value)
    assert all(sample.name in str(error.value) for sample in PAPER[1:])


def test_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Render Only the Headline and Omit Unidentified Scale Outputs."""
    monkeypatch.chdir(tmp_path)
    config = SimulationConfig(
        years=(2000, 2002),
        items={"a": 2, "b": 2, "c": 2},
        respondents_per_year=300,
    )
    survey, _ = simulate(config)
    sample = Sample(
        name="sample-with-hyphens",
        label="Sample",
        load=lambda: survey,
    )
    directory = Path("output") / sample.name
    _fit(sample)
    _fit(sample, "none")
    assert json.loads((directory / "fit.json").read_text()) == {
        "name": sample.name,
        "label": sample.label,
        "correction": "iterated",
        "scale_model": False,
        "groupings": survey.groupings,
    }
    alternative = directory / "corrections" / "none"
    assert (alternative / "draws.parquet").is_file()
    assert not (alternative / "fit.json").exists()
    assert not (directory / "hyperparameters.csv").exists()
    assert not (directory / "groups.parquet").exists()
    orphan = Path("output/orphan")
    orphan.mkdir()
    (orphan / "draws.parquet").touch()
    figures()
    assert [path.stem for path in Path("output/figures").glob("*.pdf")] == [
        f"{sample.name}-concentration"
    ]


def test_paper_samples() -> None:
    """Use One Sample per Row of the Cross-Survey Figure."""
    assert [sample.label for sample in PAPER] == [
        "GSS",
        "ANES",
        "CES",
        "ESS (Germany)",
        "House",
        "Senate",
    ]
    assert [sample.name for sample in PAPER[-2:]] == [
        "voteview-House-101-118",
        "voteview-Senate-101-118",
    ]
    assert all(not sample.baseline.balanced for sample in PAPER[-2:])
