from io import BytesIO
from pathlib import Path

import httpx
import polars as pl
import pytest

from polarization.data.ess import load
from polarization.data.ess.download import RELEASES


def _sample(number: int) -> pl.DataFrame:
    frame = pl.DataFrame(
        {
            "essround": number,
            "cntry": ["GB", "GB", "GB", "GB", "DE" if number != 10 else "FR"],
            "idno": [1, 2, 3, 4, 1],
            "pspwght": [0.5, 1.5, None, 0.0, 2.0],
            "gincdif": [1, 5, 3, 3, 4],
            "freehms": [None, None, 3, 3, 4],
            "imsmetn": [1, 4, 3, 3, 2],
            "imdfetn": [8, 2, 3, 3, 2],
            "impcntr": [None, 3, 3, 3, 2],
            "imbgeco": [0, 10, 3, 3, 2],
            "imueclt": [7, 77, 3, 3, 2],
            "imwbcnt": [88, 99, 3, 3, 2],
        }
    )

    if number >= 9:
        return frame.with_columns(stratum=pl.lit(12), psu=pl.lit(24))

    return frame


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ESS_USER_ID", raising=False)
    directory = tmp_path / "data/ess"
    directory.mkdir(parents=True)

    for number, release in enumerate(RELEASES.values(), start=1):
        _sample(number).write_parquet(directory / f"{release}.parquet")

    return directory


def test_country(cache: Path) -> None:
    """Keep Only Participating Rounds and One Country Despite Shared IDs."""
    survey = load(" de ")
    assert survey.respondents["year"].sort().to_list() == [*range(2002, 2020, 2), 2023]
    assert survey.respondents["weight"].unique().to_list() == [2.0]
    assert survey.items.height == 80


def test_weight_and_design(cache: Path) -> None:
    """Keep Positive Weights and Design Identifiers Where Available."""
    people = load("GB").respondents.sort("year", "respondent_id")
    assert people.height == 22
    assert people.row(0) == (2002, 1, 0.5, None, None, None)
    assert people.row(-1) == (2023, 2, 1.5, "12", "24", None)


def test_codes(cache: Path) -> None:
    """Keep Fielded Questions but Exclude Residual Answers From Responses."""
    survey = load("GB")
    first = pl.col("year") == 2002
    items = survey.items.filter(first).select("item", "n_categories")
    assert dict(items.iter_rows()) == {
        "gincdif": 5,
        "freehms": 5,
        "imsmetn": 4,
        "imdfetn": 4,
        "impcntr": 4,
        "imbgeco": 11,
        "imueclt": 11,
        "imwbcnt": 11,
    }
    assert survey.responses.filter(first).drop("year").sort(
        "respondent_id", "item"
    ).rows() == [
        (1, "gincdif", 1),
        (1, "imbgeco", 1),
        (1, "imsmetn", 1),
        (1, "imueclt", 8),
        (2, "gincdif", 5),
        (2, "imbgeco", 11),
        (2, "imdfetn", 2),
        (2, "impcntr", 3),
        (2, "imsmetn", 4),
    ]


@pytest.mark.parametrize("country", ["United Kingdom", "ZZ"])
def test_invalid_country(cache: Path, country: str) -> None:
    """Reject Malformed or Unrepresented Countries."""
    with pytest.raises(ValueError, match="ESS"):
        load(country)


def test_missing_id(cache: Path) -> None:
    """Explain How to Obtain the Required ESS User ID."""
    (cache / "ess1e06_7.parquet").unlink()

    with pytest.raises(RuntimeError, match="ESS_USER_ID"):
        load("GB")


def test_download(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Follow the ESS Redirect and Reuse the Download Across Countries."""
    path = cache / "ess1e06_7.parquet"
    path.unlink()
    monkeypatch.setenv("ESS_USER_ID", "test-id")

    def handle(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.ess.sikt.no":
            assert request.url.path == "/v1/data/dataFile/10.21338/ess1e06_7"
            assert request.url.params["userId"] == "test-id"
            assert request.url.params["fileFormat"] == "parquet"
            assert "recodeMissingValues" in request.url.params
            return httpx.Response(307, headers={"Location": "https://example.org/file"})

        data = BytesIO()
        _sample(1).write_parquet(data)
        return httpx.Response(200, content=data.getvalue())

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    load("GB")
    monkeypatch.delenv("ESS_USER_ID")
    assert load("DE").respondents["year"].min() == 2002


@pytest.mark.slow
def test_cached_releases() -> None:
    """Validate the Repeated British Battery Against the Cached ESS Editions."""
    if not all(
        (Path("data/ess") / f"{release}.parquet").exists()
        for release in RELEASES.values()
    ):
        pytest.skip("Download ESS Integrated Files First")

    survey = load("GB")
    assert survey.respondents["year"].n_unique() == 11
    assert survey.balanced(2002).items.height == 88
