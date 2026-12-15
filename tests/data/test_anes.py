from pathlib import Path

import polars as pl
import pytest

from polarization.data.anes import recode_anes
from polarization.data.anes.download import cached_subset
from polarization.data.anes.items import MODERN, item_metadata
from polarization.data.survey import Survey


@pytest.fixture(scope="module")
def raw() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "VCF0004": [1992, 1992, 1992, 2020, 2020, 2024, 2024],
            "VCF0006": [1, 2, 3, 1, 2, 1, 2],
            "VCF0016": [0, 1, 0, None, None, None, None],
            "VCF0012": [1, None, None, None, None, None, None],
            "VCF0017": [0, 0, 2, 4, 4, 0, 0],
            "VCF0009z": [2.0] * 7,
            "VCF0806": [9, 1, 0, -9, 4, 6, 7],
            "VCF0878": [5, 1, 9, 1, 5, 2, 1],
            "VCF0301": [3, 7, 0, 1, 4, 5, None],
        }
    )


@pytest.fixture(scope="module")
def modern() -> dict[int, pl.DataFrame]:
    return {
        2020: pl.DataFrame(
            [(1, 3, 2, 1.0, 1, 2), (2, 3, 4, 3.0, 1, 2)],
            schema=MODERN[2020][1],
            orient="row",
        ),
        2024: pl.DataFrame(
            [(1, 2, 1, 3, 4.0, 2, 3), (2, 2, 2, 1, 1.0, 1, 2)],
            schema=MODERN[2024][1],
            orient="row",
        ),
    }


@pytest.fixture(scope="module")
def recoded(raw: pl.DataFrame, modern: dict[int, pl.DataFrame]) -> Survey:
    ddi = b"""<dataDscr><var name="VCF0806"><labl>Insurance Scale</labl>
    <catgry missing="N"><catValu>1</catValu></catgry>
    <catgry missing="N"><catValu>7</catValu></catgry>
    <catgry missing="N"><catValu>9</catValu><labl>9. DK; no opinion</labl></catgry>
    </var><var name="VCF0878"><labl>Adoption</labl>
    <catgry missing="N"><catValu>1</catValu></catgry>
    <catgry missing="N"><catValu>5</catValu></catgry>
    </var></dataDscr>"""
    return recode_anes(raw, modern, item_metadata(ddi))


def test_cross_sections(recoded: Survey) -> None:
    """Retain Only Fresh Cases With the Matching Design."""
    assert recoded.respondents.sort("year", "respondent_id").rows() == [
        (1992, 1, 2.0, None, None, "mode=0|form=1"),
        (1992, 3, 2.0, None, None, "mode=2"),
        (2020, 2, 3.0, "2", "1", "sample=4|pre=3"),
        (2024, 1, 4.0, "3", "2", "sample=3|pre=2|post=1"),
    ]


def test_fielding(recoded: Survey) -> None:
    """Keep Fielded Items With No Substantive Answers."""
    health = (pl.col("year") == 1992) & (pl.col("item") == "VCF0806")
    assert recoded.items.filter(health).height == 1
    assert recoded.responses.filter(health).is_empty()


def test_adoption_codes(recoded: Survey) -> None:
    """Map Both Release-Specific Codes for Opposition to Adoption."""
    responses = recoded.responses
    assert responses.filter(pl.col("item") == "VCF0878").sort("year").select(
        "year", "response"
    ).rows() == [(1992, 2), (2020, 2), (2024, 2)]


def test_party_groups(recoded: Survey) -> None:
    """Count Leaners as Partisans and Keep Missing Answers as Null Groups."""
    assert recoded.groupings == ["party"]
    assert recoded.groups.sort("year", "respondent_id")["group"].to_list() == [
        "Democrat",
        None,
        "Independent",
        "Republican",
    ]


def test_corrupt_cache(tmp_path: Path) -> None:
    """Reject a Cached Extract From Another Release."""
    (tmp_path / "anes2024full.csv").write_bytes(b"unexpected")

    with pytest.raises(ValueError, match="Checksum"):
        cached_subset(tmp_path, "anes2024full")


@pytest.mark.slow
def test_cached_release(anes_panel: Survey) -> None:
    """Load the Modern Fresh Cross-Sections and Balanced Item Panel."""
    assert anes_panel.respondents.filter(year=2020).height == 5441
    assert anes_panel.respondents.filter(year=2024).height == 3350
    assert anes_panel.items["item"].n_unique() == 24
    assert anes_panel.groupings == ["party"]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("year", "cases", "strata", "units"),
    [
        (1996, 398, 30, 60),
        (2000, 1807, 66, 132),
        (2004, 1212, 26, 52),
        (2008, 2322, 0, 94),
        (2012, 5914, 10, 3984),
        (2016, 4270, 132, 265),
    ],
)
def test_historical_variance_units(
    anes_cross_sections: Survey, year: int, cases: int, strata: int, units: int
) -> None:
    """Recover Each Retained Case and Its Documented Variance Unit."""
    people = anes_cross_sections.respondents.filter(year=year)
    assert people.select(
        pl.col("respondent_id").n_unique(),
        pl.col("stratum").drop_nulls().n_unique(),
        pl.struct("stratum", "psu").n_unique().alias("units"),
        pl.col("psu").null_count(),
    ).row(0) == (cases, strata, units, 0)
