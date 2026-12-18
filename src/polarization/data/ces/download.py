"""Cache Pinned Harvard Dataverse Files and Verify Their SHA-256 Digests."""

from pathlib import Path

from polarization.data.download import fetch, sha256

from .annual import ANNUAL

POLICY = "cumulative_ces_policy_preferences.tab"
COMMON = "cumulative_2006-2025.feather"
FILES = {
    ANNUAL[2022]: (
        10140882,
        "dcdaeba631e0bdf50f3d7dcf4dcde7cc980e4281ff5dab87efcaa7353ca089bc",
    ),
    ANNUAL[2023]: (
        10164312,
        "2960f7e89954139797d4903448a5742c8f06cbd364490c17a469432534a9a0a8",
    ),
    ANNUAL[2024]: (
        12050325,
        "8a5e9fbc982961ad910bad9aed8d521fa0a85e85cded43fb308cce0ab22ba5d9",
    ),
    POLICY: (
        6898233,
        "6f26e0ca719383b9f5de1a86df4f2164a2b65cba9060f5e1ce8640204efc6dfd",
    ),
    COMMON: (
        14076522,
        "543838b1116aa97e2e3e8976b9c5bf0224253233fa38757805b1cbff43db46ec",
    ),
}


def _verify(path: Path) -> None:
    _, digest = FILES[path.name]

    if sha256(path) != digest:
        raise ValueError(f"Unexpected CES Checksum for {path.name}")


def cached_file(cache_dir: Path, name: str) -> Path:
    """Download a Missing File and Verify It Before Publishing to the Cache."""
    file_id, _ = FILES[name]
    path = cache_dir / name

    if path.is_file():
        _verify(path)
    else:
        url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}"
        fetch(url, path, _verify)

    return path
