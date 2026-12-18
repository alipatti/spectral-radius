"""Cache Pinned Harvard Dataverse Files and Verify Their SHA-256 Digests."""

from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from .annual import FILES as ANNUAL_FILES

POLICY = "cumulative_ces_policy_preferences.tab"
COMMON = "cumulative_2006-2025.feather"
FILES = {
    **ANNUAL_FILES,
    POLICY: (
        6898233,
        "6f26e0ca719383b9f5de1a86df4f2164a2b65cba9060f5e1ce8640204efc6dfd",
    ),
    COMMON: (
        14076522,
        "543838b1116aa97e2e3e8976b9c5bf0224253233fa38757805b1cbff43db46ec",
    ),
}


def _verify(path: Path, digest: str) -> None:
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected CES Checksum for {path.name}")


def cached_file(cache_dir: Path, name: str) -> Path:
    """Download a Missing File and Verify It Before Publishing to the Cache."""
    file_id, digest = FILES[name]
    path = cache_dir / name

    if path.is_file():
        _verify(path, digest)
        return path

    cache_dir.mkdir(parents=True, exist_ok=True)
    url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}"

    with TemporaryDirectory(dir=cache_dir) as work:
        temp = Path(work) / name

        with httpx.stream(
            "GET",
            url,
            follow_redirects=True,
            timeout=120,
        ) as response:
            response.raise_for_status()

            with temp.open("wb") as output:
                for chunk in response.iter_bytes():
                    output.write(chunk)

        _verify(temp, digest)
        temp.replace(path)

    return path
