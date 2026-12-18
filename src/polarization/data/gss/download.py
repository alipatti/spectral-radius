from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import polars as pl
import polars_readstat as prs

from polarization.data.download import fetch, sha256

from .items import QUESTIONNAIRE

DIGEST = "d4fd4e5057d53d6023e55d5114685430321c3ab00ef2bc11099c2358efc65dfe"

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
# raw instrument variants in the audited stata release, including truncated names.
EXTRAS = (
    "mode",
    "spaneng",
    "intid",
    "natspacy",
    "natenviy",
    "nathealy",
    "natcityy",
    "natcrimy",
    "natdrugy",
    "nateducy",
    "natracey",
    "natarmsy",
    "nataidy",
    "natfarey",
    "natspacz",
    "natenviz",
    "nathealz",
    "natcityz",
    "natcrimz",
    "natdrugz",
    "nateducz",
    "natracez",
    "natarmsz",
    "nataidz",
    "natfarez",
    "natroadz",
    "natsocz",
    "natmassz",
    "natparkz",
    "courtsy",
    "courtsv",
    "courtsnv",
    "eqwlthy",
    "conjudgy",
    "pilloky",
    "spkathy",
    "libathy",
    "spkracy",
    "libracy",
    "spkmily",
    "libmily",
    "spkhomoy",
    "libhomoy",
    "spkmslmy",
    "libmslmy",
    "polhitoy",
    "polhitoky",
    "polabusey",
    "polattaky",
    "abdefectg",
    "abnomoreg",
    "abhlthg",
    "abpoorg",
    "abrapeg",
    "absingleg",
    "abanyg",
    "abdefct1",
    "abpoor1",
    "abdefctw",
    "abpoorw",
    "racdif1x",
    "racdif2x",
    "racdif3x",
    "racdif4x",
    "wrkwayup_next",
    "teensex1",
    "premars1",
    "xmarsex1",
    "homosex1",
    "cappun2",
)
# raw variables behind the respondent cuts in load.CUT_CODES
CUT_COLUMNS = ("partyid",)
REQUIRED_COLUMNS = (*DESIGN, *QUESTIONNAIRE, *EXTRAS, *CUT_COLUMNS)


def _verify(path: Path) -> None:
    if sha256(path) != DIGEST:
        raise ValueError("Unexpected GSS Release Checksum")


def cached_columns(cache_dir: Path) -> Path:
    """Cache the Audited Stata Release and Its Selected Columns."""
    parquet = cache_dir / "gss7224_r3a_opinions.parquet"

    if (
        parquet.exists()
        and pl.read_parquet_metadata(parquet).get("stata_release") == DIGEST
        and set(REQUIRED_COLUMNS) <= pl.read_parquet_schema(parquet).keys()
    ):
        return parquet

    archive = cache_dir / "GSS_stata.zip"

    if archive.exists():
        _verify(archive)
    else:
        fetch(URL, archive, _verify)

    with TemporaryDirectory(dir=cache_dir) as directory:
        work = Path(directory)

        with ZipFile(archive) as zipped:
            member = "GSS_stata/gss7224_r3a.dta"
            dta = work / Path(member).name
            with zipped.open(member) as src, dta.open("wb") as dst:
                copyfileobj(src, dst)

        reader = prs.ScanReadstat(str(dta))
        variables = reader.metadata_df.filter(
            pl.col("name").is_in(QUESTIONNAIRE.keys())
        ).select("name", "label", "value_label_codes")
        reader.df.select(*REQUIRED_COLUMNS).sink_parquet(
            work / parquet.name,
            metadata={"stata_release": DIGEST, "variables": variables.write_json()},
        )

        (work / parquet.name).replace(parquet)

    return parquet
