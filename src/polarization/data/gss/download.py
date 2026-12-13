from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx
import polars as pl
import polars_readstat as prs

from .items import CODES

URL = "https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/GSS_stata.zip"
DESIGN = (
    "year",
    "id",
    "vstrat",
    "vpsu",
    "wtssps",
    "wtssall",
    "wtssnr",
    "ballot",
    "form",
)
REQUIRED_COLUMNS = (*DESIGN, *CODES)


def cached_columns(cache_dir: Path) -> Path:
    """Cache the Audited Stata Release and Its Selected Columns."""
    parquet = cache_dir / "gss7224_r3a_opinions.parquet"

    if (
        parquet.exists()
        and set(REQUIRED_COLUMNS) <= pl.read_parquet_schema(parquet).keys()
    ):
        return parquet

    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "GSS_stata.zip"

    with TemporaryDirectory(dir=cache_dir) as directory:
        work = Path(directory)

        source = archive if archive.exists() else work / archive.name

        if source != archive:
            with httpx.stream("GET", URL, follow_redirects=True, timeout=120) as r:
                r.raise_for_status()
                with source.open("wb") as out:
                    for chunk in r.iter_bytes(1024**2):
                        out.write(chunk)

        with ZipFile(source) as zipped:
            member = "GSS_stata/gss7224_r3a.dta"
            dta = work / Path(member).name
            with zipped.open(member) as src, dta.open("wb") as dst:
                copyfileobj(src, dst)

        reader = prs.ScanReadstat(str(dta))
        reader.df.select(*REQUIRED_COLUMNS).sink_parquet(work / parquet.name)

        if source != archive:
            source.replace(archive)

        (work / parquet.name).replace(parquet)

    return parquet
