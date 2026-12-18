from pathlib import Path

import polars as pl
import pytest

from polarization.data.ces import _recode, cumulative_policy, load
from polarization.data.ces.download import FILES, POLICY
from polarization.data.ces.items import split_versions


@pytest.fixture
def common() -> pl.LazyFrame:
    """Reuse Case IDs Across Years and Include Both Waves in 2018."""
    return pl.LazyFrame(
        {
            "year": [2006, 2013, 2018, 2018, 2024, 2024, 2024, 2024],
            "case_id": [1, 1, 1, 2, 1, 2, 3, 4],
            "weight": [1.0, 0.5, 1.0, 1.0, 2.0, 1.0, 1.0, 0.0],
            "tookpost": [0, None, 1, 0, 1, 0, 1, 1],
            "weight_post": [None, None, 1.5, None, 0.8, None, 1.1, 0.0],
            "pid7": [1, 3, 4, 7, 5, 8, 9, 2],
        }
    )


@pytest.fixture
def policy(common: pl.LazyFrame) -> pl.LazyFrame:
    """Include Unfielded Years, Residual Responses, and Reversed Row Order."""
    return common.select(
        "year",
        "case_id",
        guns_permits=pl.Series([None, 2, 1, 2, None, 9, 1, 2]),
        guns_scale=pl.Series([None, None, None, None, 1, 2, 3, None]),
        spending_vs_tax=pl.Series([0, 100, 998, 101, None, None, None, None]),
        gaymarriage_scale=pl.Series([5, None, None, None, None, None, None, None]),
    ).reverse()


def test_weights(policy: pl.LazyFrame, common: pl.LazyFrame) -> None:
    """Restrict Only the Requested Years to Reinterviews."""
    survey = _recode(policy, common, post_years=(2018,))
    assert survey.respondents.sort("year", "respondent_id").select(
        "year", "respondent_id", "weight"
    ).rows() == [
        (2006, 1, 1.0),
        (2013, 1, 0.5),
        (2018, 1, 1.5),
        (2024, 1, 2.0),
        (2024, 2, 1.0),
        (2024, 3, 1.0),
    ]


def test_responses(policy: pl.LazyFrame, common: pl.LazyFrame) -> None:
    """Preserve the Full Window and Order the Middle Gun Category Correctly."""
    survey = _recode(policy, common)
    answers = survey.responses.sort("year", "respondent_id")
    assert answers.filter(item="guns_permits").select("year", "response").rows() == [
        (2013, 2),
        (2018, 1),
        (2018, 2),
        (2024, 1),
    ]
    assert answers.filter(item="guns_scale")["response"].to_list() == [1, 3, 2]
    assert answers.filter(item="spending_vs_tax")["response"].to_list() == [1, 101]
    assert answers.filter(item="gaymarriage_scale").is_empty()
    assert survey.items.filter(item="gaymarriage_scale")["year"].to_list() == [2006]
    assert survey.items.filter(item="guns_permits")["year"].to_list() == [
        2013,
        2018,
        2024,
    ]


def test_versions() -> None:
    """Separate Changed Scale Lengths and the Lowering Proposal."""
    data = pl.LazyFrame(
        {
            "year": [2009, 2010, 2018, 2020],
            "enviro_scale": [4, 5, None, None],
            "enviro_mpg_raise": [None, None, 1, 2],
        }
    )
    versions = split_versions(data).collect()
    assert versions["enviro_scale_4"].to_list() == [4, None, None, None]
    assert versions["enviro_scale"].to_list() == [None, 5, None, None]
    assert versions["enviro_mpg_lower"].to_list() == [None, None, 1, None]
    assert versions["enviro_mpg_raise"].to_list() == [None, None, None, 2]


def test_party(policy: pl.LazyFrame, common: pl.LazyFrame) -> None:
    """Include Leaners and Leave Uncertain Answers Unassigned."""
    survey = _recode(policy, common)
    assert survey.groupings == ["party"]
    assert survey.groups.sort("year", "respondent_id")["group"].to_list() == [
        "Democrat",
        "Democrat",
        "Independent",
        "Republican",
        "Republican",
        None,
        None,
    ]


def test_corrupt_cache(tmp_path: Path) -> None:
    """Reject a Changed Release Before Parsing."""
    (tmp_path / POLICY).write_bytes(b"truncated")

    with pytest.raises(ValueError, match="Unexpected CES Checksum"):
        load(tmp_path)


@pytest.mark.parametrize("side", ["common", "policy"])
def test_unmatched_respondent(
    policy: pl.LazyFrame, common: pl.LazyFrame, side: str
) -> None:
    """Reject Unexpected Missing Keys in Either Release."""
    if side == "common":
        common = common.filter(pl.col("year") != 2013)
    else:
        policy = policy.filter(pl.col("year") != 2013)

    with pytest.raises(ValueError, match="Unmatched CES.*2013"):
        _recode(policy, common)


@pytest.mark.slow
def test_cached_release() -> None:
    """Check the Unbalanced Inventory and the Balanced Panel Separately."""
    cache = Path("data/ces")

    if not all((cache / name).is_file() for name in FILES):
        pytest.skip("CES Releases Are Not Cached")

    assert {"spending_cuts_least", "spending_cuts_most"} <= set(
        cumulative_policy().collect_schema()
    )
    survey = load(post_years=(2018,))
    assert survey.items["year"].unique().sort().to_list() == list(range(2006, 2025))
    assert survey.items.height == 414
    assert survey.items["item"].n_unique() == 56
    assert survey.items.filter(n_categories=2)["item"].n_unique() == 41
    assert survey.respondents.filter(year=2018).height == 51_808
    assert survey.items.filter(year=2024, item="enviro_renewable").is_empty()
    panel = survey.balanced(2014, 2024)
    assert set(panel.items["item"]) == {
        "abortion_always",
        "abortion_conditional",
        "enviro_airwateracts",
        "enviro_carbon",
        "guns_assaultban",
        "guns_permits",
        "healthcare_aca",
    }
    assert panel.respondents.height == 454_258
    assert panel.items.height == 7 * 11
    assert panel.items["n_categories"].unique().to_list() == [2]
    support = panel.responses.filter(item="enviro_carbon", response=1)
    assert support.group_by("year").len().sort("year")["len"].to_list() == [
        38_653,
        8_982,
        43_932,
        12_309,
        33_678,
        12_135,
        42_643,
        16_866,
        41_291,
        15_593,
        39_685,
    ]
