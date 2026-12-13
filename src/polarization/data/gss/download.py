from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import httpx
import polars_readstat as prs

from .items import CODES

URL = "https://gss.norc.org/content/dam/gss/get-the-data/documents/stata/GSS_stata.zip"
DESIGN = ("year", "id", "vstrat", "vpsu", "wtssps", "wtssall", "wtssnr")


def cached_columns(cache_dir: Path) -> Path:
    """Cache the Audited Stata Release and Its Selected Columns."""
    parquet = cache_dir / "gss7224_r3a_opinions.parquet"

    if parquet.exists():
        return parquet

    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "GSS_stata.zip"

    with TemporaryDirectory(dir=cache_dir) as directory:
        work = Path(directory)

        if not archive.exists():
            partial = work / archive.name
            with httpx.stream("GET", URL, follow_redirects=True, timeout=120) as r:
                r.raise_for_status()
                with partial.open("wb") as out:
                    for chunk in r.iter_bytes(1024**2):
                        out.write(chunk)

            with ZipFile(partial) as zipped:
                zipped.getinfo("GSS_stata/gss7224_r3a.dta")

            partial.replace(archive)

        with ZipFile(archive) as zipped:
            member = "GSS_stata/gss7224_r3a.dta"
            dta = work / Path(member).name
            with zipped.open(member) as src, dta.open("wb") as dst:
                copyfileobj(src, dst)

        reader = prs.ScanReadstat(str(dta))
        optional = [name for name in ("ballot",) if name in reader.schema]
        reader.df.select(*DESIGN, *optional, *CODES).sink_parquet(work / parquet.name)
        (work / parquet.name).replace(parquet)

    return parquet
