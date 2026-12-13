from pathlib import Path

import polars as pl
import pytest

from polarization.data.anes import load_anes, recode_anes
from polarization.data.anes.download import COLUMNS, cached_subset
from polarization.data.anes.items import MODERN


@pytest.fixture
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
        }
    )


@pytest.fixture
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


def test_cross_sections(raw: pl.DataFrame, modern: dict[int, pl.DataFrame]) -> None:
    """Retain Only Fresh Cases With the Matching Design."""
    assert recode_anes(raw, modern).respondents.sort(
        "year", "respondent_id"
    ).rows() == [
        (1992, 1, 2.0, None, None, "mode=0|form=1"),
        (1992, 3, 2.0, None, None, "mode=2"),
        (2020, 2, 3.0, "2", "1", "sample=4|pre=3"),
        (2024, 1, 4.0, "3", "2", "sample=3|pre=2|post=1"),
    ]


def test_fielding(raw: pl.DataFrame, modern: dict[int, pl.DataFrame]) -> None:
    """Keep Fielded Items With No Substantive Answers."""
    survey = recode_anes(raw, modern)
    health = (pl.col("year") == 1992) & (pl.col("item") == "VCF0806")
    assert survey.items.filter(health).height == 1
    assert survey.responses.filter(health).is_empty()


def test_adoption_codes(raw: pl.DataFrame, modern: dict[int, pl.DataFrame]) -> None:
    """Map Both Release-Specific Codes for Opposition to Adoption."""
    responses = recode_anes(raw, modern).responses
    assert responses.filter(pl.col("item") == "VCF0878").sort("year").select(
        "year", "response"
    ).rows() == [(1992, 2), (2020, 2), (2024, 2)]


def test_corrupt_cache(tmp_path: Path) -> None:
    """Reject a Cached Extract From Another Release."""
    (tmp_path / "anes2024full.csv").write_bytes(b"unexpected")

    with pytest.raises(ValueError, match="Checksum"):
        cached_subset(tmp_path, "anes2024full")


@pytest.mark.slow
def test_cached_release() -> None:
    """Load the Complete Cached Release Without Network Access."""
    cache = Path("data/anes")

    if not all((cache / f"{study}.csv").is_file() for study in COLUMNS):
        pytest.skip("ANES Subsets Are Not Cached")

    survey = load_anes(cache)
    assert survey.respondents.filter(pl.col("year") == 2020).height == 5441
    assert survey.respondents.filter(pl.col("year") == 2024).height == 3350
    assert survey.balanced(2004).items["item"].n_unique() == 24
