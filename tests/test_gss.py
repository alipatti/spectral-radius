from pathlib import Path

import polars as pl
import pytest

from polarization.data.gss import load_gss, recode_gss


@pytest.fixture
def raw() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "year": [1974, 1974, 1975],
            "id": [1, 2, 1],
            "vstrat": [None, None, 10],
            "vpsu": [None, None, 2],
            "wtssps": [3.0, None, 4.0],
            "wtssall": [1.0, 2.0, 5.0],
            "courts": [3, 2, 1],
            "sexeduc": [3, None, 1],
            "homosex": [5, 4, None],
        }
    )


def test_ordered_responses(raw: pl.DataFrame) -> None:
    """Keep Only Ordered Responses and Reorder the Courts Midpoint."""
    assert sorted(recode_gss(raw).responses.rows()) == [
        (1974, 1, "courts", 2),
        (1974, 2, "courts", 3),
        (1974, 2, "homosex", 4),
        (1975, 1, "courts", 1),
        (1975, 1, "sexeduc", 1),
    ]


def test_fielding(raw: pl.DataFrame) -> None:
    """Preserve Fielded Items Even When Every Sampled Answer Is Missing."""
    items = recode_gss(raw).items
    assert sorted(items.filter(pl.col("item") == "sexeduc")["year"]) == [1974, 1975]
    assert items.filter(pl.col("item") == "homosex")["year"].to_list() == [1974]


def test_weight_fallback(raw: pl.DataFrame) -> None:
    """Select One Complete Weight Series per Year."""
    assert recode_gss(raw).respondents["weight"].to_list() == [1.0, 2.0, 4.0]


@pytest.mark.slow
def test_cached_gss() -> None:
    """Validate the Full Cached Cumulative Release."""
    cache = Path("data/gss")

    if not any(
        (cache / name).exists()
        for name in ("GSS_stata.zip", "gss7224_r3a_opinions.parquet")
    ):
        pytest.skip("GSS Release Is Not Cached")

    survey = load_gss(cache)
    assert survey.respondents.height == 75699
    assert survey.items["item"].n_unique() == 64
