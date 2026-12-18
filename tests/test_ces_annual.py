"""Check Annual CES Policy Crosswalks Against the Released Surveys."""

from hashlib import file_digest
from pathlib import Path

import polars as pl
import pytest

from polarization.data.ces.annual import _ITEMS, _NAMES, FILES, annual, post_weights
from polarization.data.ces.download import COMMON


def test_annual_codes(tmp_path: Path) -> None:
    """Preserve Response Order and Scientific IDs and Null Missing Codes."""
    paths = {name: tmp_path / name for name in FILES}

    for year, name in _NAMES.items():
        fields = {f"CC{year % 100}_{code}": ["2", "1"] for code in _ITEMS[year]}
        frame = pl.DataFrame({"caseid": ["1", "2"], **fields})

        if year == 2023:
            frame = frame.with_columns(
                caseid=pl.Series(["1.336616386E9", "1.336616387E9"]),
                CC23_321a=pl.Series(["8.0", "9.0"]),
            )
        elif year == 2022:
            frame = frame.with_columns(CC22_443_1=pl.Series(["5", "NA"]))

        frame.write_csv(paths[name], separator="\t" if year == 2023 else ",")

    data = annual(paths).collect()
    assert set(data.dtypes) == {pl.Int64}
    assert data["case_id"].to_list() == [1, 2, 1336616386, 1336616387, 1, 2]
    assert data["guns_assaultban"].to_list() == [2, 1, None, None, 2, 1]
    assert data["spending_welfare"].to_list() == [5, None, None, None, 2, 1]


@pytest.fixture(scope="module")
def paths() -> dict[str, Path]:
    """Verify Cached Annual Releases Before Parsing."""
    cached = {name: Path("data/ces") / name for name in (*FILES, COMMON)}

    if not all(path.is_file() for path in cached.values()):
        pytest.skip("Annual CES Releases Are Not Cached")

    for name, (_, digest) in FILES.items():
        with cached[name].open("rb") as source:
            assert file_digest(source, "sha256").hexdigest() == digest

    return cached


@pytest.mark.slow
def test_support_counts(paths: dict[str, Path]) -> None:
    """Match Support Counts in the Guides and 2023 Dataverse Metadata."""
    expected = {
        "abortion_always": [38209, 15094, 39048],
        "abortion_conditional": [29537, 12669, 29102],
        "abortion_20weeks": [30397, 0, 0],
        "abortion_prohibition": [8840, 4539, 6304],
        "enviro_carbon": [41291, 15593, 39685],
        "enviro_renewable": [38253, 14046, 0],
        "enviro_renewable_20pct": [0, 0, 41630],
        "guns_assaultban": [38221, 15481, 38128],
        "guns_permits": [22912, 9890, 21217],
        "guns_bgchecks": [0, 22264, 56085],
        "healthcare_aca": [25732, 10891, 21081],
        "military_oil": [11598, 0, 9641],
        "spending_welfare": [8905, 0, 7419],
    }
    counts = (
        annual(paths)
        .group_by("year")
        .agg((pl.col(list(expected)) == 1).sum())
        .sort("year")
        .drop("year")
        .collect()
    )
    assert counts.to_dict(as_series=False) == expected


@pytest.mark.slow
@pytest.mark.filterwarnings("ignore:Extension type 'arrow.r.vctrs'")
def test_common_linkage(paths: dict[str, Path]) -> None:
    """Match Every Annual Key and Use Post Weights Only for Reinterviews."""
    keys = ["year", "case_id"]
    common = (
        pl.scan_ipc(paths[COMMON])
        .filter(pl.col("year").is_between(2022, 2024))
        .select(pl.col(keys).cast(pl.Int64), "tookpost")
        .collect()
    )
    data = annual(paths).collect()
    matched = data.join(common, on=keys, validate="1:1")
    assert matched.height == data.height == common.height == 144_500

    post = matched.join(post_weights(paths).collect(), on=keys, validate="1:1")
    assert post.height == 120_000
    assert post["weight_post"].count() == 50_981 + 49_432
    assert (post["weight_post"].is_not_null() == (post["tookpost"] == 1)).all()
    assert (post["military_oil"].is_not_null() == (post["tookpost"] == 1)).all()
    assert (post["weight_post"].drop_nulls() > 0).all()
