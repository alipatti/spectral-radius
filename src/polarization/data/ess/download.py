"""Cache ESS ERIC Integrated Files From https://api.ess.sikt.no/docs."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import polars as pl

# data file dois under 10.21338, in round order
RELEASES = {
    2002: "ess1e06_7",
    2004: "ess2e03_6",
    2006: "ess3e03_7",
    2008: "ess4e04_6",
    2010: "ess5e03_6",
    2012: "ess6e02_7",
    2014: "ess7e02_3",
    2016: "ess8e02_3",
    2018: "ess9e03_3",
    2020: "ess10e03_3",
    2023: "ess11e04_3",
}


def _download(client: httpx.Client, path: Path, number: int) -> None:
    user_id = os.getenv("ESS_USER_ID")

    if not user_id:
        raise RuntimeError("Set ESS_USER_ID From https://ess.sikt.no/en/api")

    url = f"https://api.ess.sikt.no/v1/data/dataFile/10.21338/{path.stem}"
    params = {"userId": user_id, "fileFormat": "parquet", "recodeMissingValues": ""}

    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / path.name

        with client.stream("GET", url, params=params) as response:
            response.raise_for_status()

            with pending.open("wb") as out:
                for chunk in response.iter_bytes(1024**2):
                    out.write(chunk)

        rounds = pl.read_parquet(pending, columns=["essround"])["essround"]

        if rounds.unique().to_list() != [number]:
            raise ValueError(f"Unexpected ESS Round in {path.name}")

        pending.replace(path)


def cached_rounds(directory: Path) -> dict[int, Path]:
    """Fetch Each Missing Edition Once Across Countries."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        year: directory / f"{release}.parquet" for year, release in RELEASES.items()
    }

    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for number, path in enumerate(paths.values(), start=1):
            if not path.exists():
                _download(client, path, number)

    return paths
