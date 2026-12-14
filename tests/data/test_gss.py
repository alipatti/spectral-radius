from collections.abc import Generator
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import httpx
import polars as pl
import polars_readstat as prs
import pytest

from polarization.data.gss import load_gss, recode_gss
from polarization.data.gss.download import CUT_COLUMNS, EXTRAS, REQUIRED_COLUMNS
from polarization.data.gss.items import QUESTIONNAIRE, item_metadata
from polarization.data.survey import Survey


@pytest.fixture(scope="module")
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
            "partyid": [1, 7, None],
        }
    )


@pytest.fixture(scope="module")
def metadata() -> pl.DataFrame:
    variables = pl.DataFrame(
        {
            "name": ["courts", "sexeduc", "homosex", "helpblk"],
            "label": ["Courts", "Sex education", "Sex", "Aid"],
            "value_label_codes": [
                ["1", "2", "3"],
                ["1", "2", "3"],
                ["1", "5"],
                ["1", "3", "5", "2147483630"],
            ],
        }
    )
    return item_metadata(variables)


@pytest.fixture(scope="module")
def recoded(raw: pl.DataFrame, metadata: pl.DataFrame) -> Survey:
    return recode_gss(raw, metadata)


def test_unlabeled_scale_points(metadata: pl.DataFrame) -> None:
    """Keep Intermediate Scale Points and Drop Extended Missing Codes."""
    assert metadata.filter(item="helpblk").select("codes").row(0)[0] == [1, 2, 3, 4, 5]


def test_ordered_responses(recoded: Survey) -> None:
    """Keep Only Ordered Responses and Reorder the Courts Midpoint."""
    assert sorted(recoded.responses.rows()) == [
        (1974, 1, "courts", 2),
        (1974, 2, "courts", 3),
        (1974, 2, "homosex", 4),
        (1975, 1, "courts", 1),
        (1975, 1, "sexeduc", 1),
    ]


def test_fielding(recoded: Survey) -> None:
    """Preserve Fielded Items Even When Every Sampled Answer Is Missing."""
    items = recoded.items
    assert sorted(items.filter(pl.col("item") == "sexeduc")["year"]) == [1974, 1975]
    assert items.filter(pl.col("item") == "homosex")["year"].to_list() == [1974]


def test_weight_fallback(recoded: Survey) -> None:
    """Select One Complete Weight Series per Year."""
    assert recoded.respondents["weight"].to_list() == [1.0, 2.0, 4.0]


def test_party_groups(recoded: Survey) -> None:
    """Count Leaners as Partisans and Keep Missing Answers as Null Groups."""
    assert recoded.groupings == ["party"]
    assert recoded.groups.sort("year", "respondent_id")["group"].to_list() == [
        "Democrat",
        "Other",
        None,
    ]


def test_instrument_versions(raw: pl.DataFrame, metadata: pl.DataFrame) -> None:
    """Distinguish Two Forms on One Ballot and Keep Known Components."""
    survey = recode_gss(
        raw.with_columns(
            ballot=pl.Series(["A", "A", None]), form=pl.Series(["X", "Y", "X"])
        ),
        metadata,
    )
    assert survey.respondents["form"].to_list() == [
        "ballot=A|form=X",
        "ballot=A|form=Y",
        "form=X",
    ]


@pytest.fixture(scope="module")
def release(raw: pl.DataFrame, tmp_path_factory: pytest.TempPathFactory) -> bytes:
    """Build a Small Stata Release With All Required Columns."""
    frame = raw.with_columns(
        wtssnr=pl.lit(1.0),
        ballot=pl.lit(1),
        form=pl.lit(2),
        **{
            name: pl.lit(None, pl.Int32)
            for name in (*QUESTIONNAIRE, *EXTRAS, *CUT_COLUMNS)
            if name not in raw.columns
        },
    )
    stata = tmp_path_factory.mktemp("release") / "gss7224_r3a.dta"
    prs.write_readstat(
        frame,
        stata,
        value_labels={name: {1: "First", 5: "Last"} for name in QUESTIONNAIRE},
    )
    buffer = BytesIO()

    with ZipFile(buffer, "w") as zipped:
        zipped.write(stata, "GSS_stata/gss7224_r3a.dta")

    return buffer.getvalue()


@pytest.fixture
def archive(release: bytes, monkeypatch: pytest.MonkeyPatch) -> bytes:
    monkeypatch.setattr(
        "polarization.data.gss.download.DIGEST", sha256(release).hexdigest()
    )
    return release


def test_stale_columns(archive: bytes, tmp_path: Path) -> None:
    """Restore Missing Item Columns From the Cached Archive."""
    (tmp_path / "GSS_stata.zip").write_bytes(archive)
    parquet = tmp_path / "gss7224_r3a_opinions.parquet"
    stale = {name: pl.Int32 for name in REQUIRED_COLUMNS if name != "courts"}
    pl.DataFrame(schema=stale).write_parquet(
        parquet, metadata={"stata_release": sha256(archive).hexdigest()}
    )
    survey = load_gss(tmp_path)
    assert survey.responses.filter(item="courts").sort("year", "respondent_id")[
        "response"
    ].to_list() == [2, 3, 1]


def test_raw_extras_stay_in_cache(archive: bytes, tmp_path: Path) -> None:
    """Rebuild a Pre-Extras Cache and Keep Instrument Variants Out of the Survey."""
    (tmp_path / "GSS_stata.zip").write_bytes(archive)
    parquet = tmp_path / "gss7224_r3a_opinions.parquet"
    pl.DataFrame(
        schema={k: pl.Int32 for k in REQUIRED_COLUMNS if k not in EXTRAS}
    ).write_parquet(parquet, metadata={"stata_release": sha256(archive).hexdigest()})
    survey = load_gss(tmp_path)
    assert set(EXTRAS) <= pl.read_parquet_schema(parquet).keys()
    assert set(EXTRAS).isdisjoint(survey.items["item"])
    assert set(EXTRAS).isdisjoint(survey.respondents.columns)


def test_retry_corrupt_download(
    archive: bytes, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retry a Download That Fails Release Verification."""
    downloads = iter([b"bad", archive])

    @contextmanager
    def stream(method: str, url: str, **kwargs: object) -> Generator[httpx.Response]:
        yield httpx.Response(
            200, request=httpx.Request(method, url), content=next(downloads)
        )

    monkeypatch.setattr(httpx, "stream", stream)

    with pytest.raises(ValueError, match="Checksum"):
        load_gss(tmp_path)

    assert not (tmp_path / "GSS_stata.zip").exists()
    assert load_gss(tmp_path).respondents.height == 3
    assert (tmp_path / "GSS_stata.zip").read_bytes() == archive


@pytest.mark.slow
def test_cached_gss(gss_panel: Survey) -> None:
    """Load All Balanced GSS Item-Years."""
    assert gss_panel.items.height == 56 * 18
    assert gss_panel.items["item"].n_unique() == 56
    assert gss_panel.respondents["year"].min() == 1988
    assert gss_panel.respondents["year"].max() == 2018
