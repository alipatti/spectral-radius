from collections.abc import Generator
from contextlib import contextmanager
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import httpx
import polars as pl
import polars_readstat as prs
import pytest

from polarization.data.gss import load_gss, recode_gss
from polarization.data.gss.items import CODES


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


def test_instrument_versions(raw: pl.DataFrame) -> None:
    """Distinguish Two Forms on One Ballot and Keep Known Components."""
    survey = recode_gss(
        raw.with_columns(
            ballot=pl.Series(["A", "A", None]), form=pl.Series(["X", "Y", "X"])
        )
    )
    assert survey.respondents["form"].to_list() == [
        "ballot=A|form=X",
        "ballot=A|form=Y",
        "form=X",
    ]


@pytest.fixture
def archive(raw: pl.DataFrame, tmp_path: Path) -> bytes:
    """Build a Small Stata Release With All Required Columns."""
    frame = raw.with_columns(
        wtssnr=pl.lit(1.0),
        ballot=pl.lit(1),
        form=pl.lit(2),
        **{name: pl.lit(None, pl.Int32) for name in CODES if name not in raw.columns},
    )
    stata = tmp_path / "gss7224_r3a.dta"
    prs.write_readstat(frame, stata)
    buffer = BytesIO()

    with ZipFile(buffer, "w") as zipped:
        zipped.write(stata, "GSS_stata/gss7224_r3a.dta")

    return buffer.getvalue()


def test_stale_columns(archive: bytes, tmp_path: Path) -> None:
    """Restore Missing Item Columns From the Cached Archive."""
    (tmp_path / "GSS_stata.zip").write_bytes(archive)
    parquet = tmp_path / "gss7224_r3a_opinions.parquet"
    load_gss(tmp_path)
    pl.read_parquet(parquet).drop("courts").write_parquet(parquet)
    survey = load_gss(tmp_path)
    assert survey.responses.filter(item="courts").sort("year", "respondent_id")[
        "response"
    ].to_list() == [2, 3, 1]


def test_retry_corrupt_download(
    archive: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry When the Zip Directory Opens but Its Stata Member Fails Extraction."""
    damaged = bytearray(archive)
    with ZipFile(BytesIO(archive)) as zipped:
        content = zipped.read("GSS_stata/gss7224_r3a.dta")
    damaged[archive.index(content)] ^= 1
    downloads = iter([bytes(damaged), archive])

    @contextmanager
    def stream(method: str, url: str, **kwargs: object) -> Generator[httpx.Response]:
        yield httpx.Response(
            200, request=httpx.Request(method, url), content=next(downloads)
        )

    monkeypatch.setattr(httpx, "stream", stream)

    with pytest.raises(BadZipFile, match="CRC"):
        load_gss(tmp_path)

    assert not (tmp_path / "GSS_stata.zip").exists()
    assert load_gss(tmp_path).respondents.height == 3
    assert (tmp_path / "GSS_stata.zip").read_bytes() == archive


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
    assert survey.balanced(1988, 2018).items["item"].n_unique() == 56
