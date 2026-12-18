from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from polarization.__main__ import rollcall_history, rollcalls
from polarization.data.voteview import Chamber, history, load
from polarization.estimators.first_stage import MissingPairsError, fit_first_stage


@pytest.fixture(params=["House", "Senate"])
def chamber(request: pytest.FixtureRequest, tmp_path: Path) -> Chamber:
    """Include Every Cast Code and a Presidential Position on a Unanimous Roll."""
    name = request.param
    prefix = f"{name[0]}118"
    base = f"118,{name},"
    (tmp_path / f"{prefix}_members.csv").write_text(
        "congress,chamber,icpsr,party_code\n"
        + "".join(
            f"{base}{i},{party}\n"
            for i, party in enumerate([100, 200, 328, 1, "", *([100] * 5)], start=1)
        )
        + "118,President,11,100\n"
    )
    (tmp_path / f"{prefix}_votes.csv").write_text(
        "congress,chamber,rollnumber,icpsr,cast_code\n"
        + "".join(
            f"{base}1,{i},{code}\n"
            for i, code in enumerate([1, 6, 0, 2, 3, 4, 5, 7, 8, 9], start=1)
        )
        + f"{base}2,1,1\n{base}2,2,1\n{base}2,11,6\n"
        + f"{base}3,3,6\n{base}3,4,6\n{base}3,5,1\n"
    )
    (tmp_path / f"{prefix}_rollcalls.csv").write_text(
        "congress,chamber,rollnumber,date,bill_number,vote_question,vote_desc,dtl_desc\n"
        + f"{base}1,2023-01-04,HR1,On Passage,First,\n"
        + f"{base}2,2023-01-05,,On Passage,Second,\n"
        + f"{base}3,2024-03-11,,On Passage,,Third\n"
    )
    return name


def test_actual_votes(chamber: Chamber, tmp_path: Path) -> None:
    """Keep Only Members Who Cast a Yea or Nay on a Contested Roll."""
    survey = load(chamber, 118, cache_dir=tmp_path)
    assert survey.census
    prefix = f"{chamber[0]}118"
    assert survey.items["item"].to_list() == [f"{prefix}_1", f"{prefix}_3"]
    assert survey.items["text"].to_list() == ["First", "Third"]
    assert survey.items["label"][0] == "2023-01-04 — HR1 — On Passage"
    assert survey.responses.sort("respondent_id").rows() == [
        (2023, 1, f"{prefix}_1", 1),
        (2023, 2, f"{prefix}_1", 2),
        (2023, 3, f"{prefix}_3", 2),
        (2023, 4, f"{prefix}_3", 2),
        (2023, 5, f"{prefix}_3", 1),
    ]
    assert survey.respondents["weight"].to_list() == [1.0] * 5
    assert survey.groupings == ["party"]
    assert survey.groups["group"].to_list() == [
        "Democrat",
        "Republican",
        "Independent",
        "Other",
        None,
    ]


def test_selection(chamber: Chamber, tmp_path: Path) -> None:
    """Restrict the Sample to Members Voting on Selected Contested Rolls."""
    survey = load(chamber, 118, roll_numbers=[2, 3], cache_dir=tmp_path)
    assert survey.items["item"].to_list() == [f"{chamber[0]}118_3"]
    assert survey.respondents["respondent_id"].to_list() == [3, 4, 5]


@pytest.mark.parametrize(("roll", "message"), [(2, "No Contested"), (4, "Unknown")])
def test_invalid_selection(
    chamber: Chamber,
    tmp_path: Path,
    roll: int,
    message: str,
) -> None:
    """Reject Unknown Rolls and Selections With No Contested Rolls."""
    with pytest.raises(ValueError, match=message):
        load(chamber, 118, roll_numbers=[roll], cache_dir=tmp_path)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("chamber", "members", "items", "responses", "yeas", "nays"),
    [
        ("House", 451, 1190, 498134, 212, 222),
        ("Senate", 105, 678, 64522, 60, 35),
    ],
)
def test_cached_congress(
    chamber: Chamber,
    members: int,
    items: int,
    responses: int,
    yeas: int,
    nays: int,
) -> None:
    """Check the Full 118th Congress and the First Roll's Vote Totals."""
    prefix = f"{chamber[0]}118"
    cache = Path("data/voteview")

    if not all(
        (cache / f"{prefix}_{kind}.csv").is_file()
        for kind in ("members", "votes", "rollcalls")
    ):
        pytest.skip("Voteview Files Are Not Cached")

    survey = load(chamber, 118)
    assert survey.respondents.height == members
    assert survey.items.height == items
    assert survey.responses.height == responses
    first = survey.responses.filter(item=f"{prefix}_1")
    assert first.filter(response=1).height == yeas
    assert first.filter(response=2).height == nays


def test_archive(chamber: Chamber, tmp_path: Path) -> None:
    """Use the same recoding for the archive and individual downloads."""
    for path in tmp_path.glob("*.csv"):
        path.rename(tmp_path / path.name.replace(f"{chamber[0]}118", "HSall"))
    ((name, congress, survey),) = history(tmp_path)
    assert (name, congress) == (chamber, 118)
    assert survey.responses.equals(load(chamber, 118, cache_dir=tmp_path).responses)

    with pytest.raises(MissingPairsError):
        fit_first_stage(survey)


def test_rollcall_commands(
    chamber: Chamber, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Match the Selected Rolls and Archive and Preserve Unidentified Years."""
    monkeypatch.chdir(tmp_path)
    cache = Path("data/voteview")
    cache.mkdir(parents=True)

    for path in tmp_path.glob("*.csv"):
        path.rename(cache / path.name.replace(f"{chamber[0]}118", "HSall"))

    output = Path("output/voteview")
    rollcall_history()
    assert pl.read_parquet(output / "history.parquet")["concentration"].item() is None

    with (cache / "HSall_votes.csv").open("a") as votes:
        votes.write(f"118,{chamber},3,1,1\n118,{chamber},3,2,6\n")

    rollcall_history()
    rollcalls(chamber, 118, (1, 3))
    archive = pl.read_parquet(output / "history.parquet")
    selected = pl.read_csv(output / f"{chamber}-118/1-3/estimands.csv")
    assert archive["concentration"].item() == pytest.approx(selected["value"].item())


@pytest.mark.slow
@pytest.mark.parametrize("chamber", ["House", "Senate"])
def test_archive_concentration(chamber: Chamber) -> None:
    """Change Only Sampling Variation When the Same Votes Form a Census."""
    if not Path("data/voteview/HSall_votes.csv").exists():
        pytest.skip("Voteview archive is not cached")
    survey = load(chamber, 118, roll_numbers=[20, 24, 30, 35])
    stage = fit_first_stage(survey)
    sample = fit_first_stage(replace(survey, census=False))
    assert stage.concentration[0] == pytest.approx(
        sample.kernels[0].corrected("none").mean()
    )
    assert stage.concentration[0] > sample.concentration[0]
