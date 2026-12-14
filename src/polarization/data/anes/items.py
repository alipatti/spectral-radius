import json
import re
from pathlib import Path
from xml.etree import ElementTree

import polars as pl

DESIGN = ("VCF0004", "VCF0006", "VCF0012", "VCF0016", "VCF0009z", "VCF0017")
HISTORICAL: dict[int, tuple[str, tuple[str, ...]]] = {
    1996: ("nes1996", ("v960001", "v960122")),
    2000: ("nes2000", ("v1", "v97a", "v97b")),
    2004: ("nes2004", ("v1", "v103")),
    2008: ("nes2008", ("v080001", "v081206", "v081205")),
    2012: ("nes2012", ("CASEID", "MODE", "STRATA_FULL", "SAMPLE_FTFPSU")),
    2016: ("nes2016", ("v160001", "v160201", "v160202", "v160101")),
}
# each modern study supplies the first-interview sample, its pre-election weight,
# matched variance unit and stratum, and actual interview mode(s).
MODERN = {
    2020: (
        "nes2020full",
        ("V200001", "V200002", "V200003", "V200015a", "V200015c", "V200015d"),
    ),
    2024: (
        "anes2024full",
        (
            "V240001",
            "V240002a",
            "V240002b",
            "V240003",
            "V240105a",
            "V240105c",
            "V240105d",
        ),
    ),
}
FRESH = {2020: (3, 4, 5, 6), 2024: (2, 3)}


# curation excludes ideological identity, party identification, and feeling
# thermometers. the 2012 web ideology question omitted the no-opinion option.
CURATION = {
    row.pop("item"): row
    for row in map(
        json.loads, Path(__file__).with_name("items.jsonl").read_text().splitlines()
    )
}


def item_metadata(ddi: bytes) -> pl.DataFrame:
    """Read Ordered Categories and Variable Labels From the SDA Codebook."""
    rows = []

    for variable in ElementTree.fromstring(ddi).findall("var"):
        name = variable.attrib["name"]

        if name not in CURATION:
            continue

        info = CURATION[name]
        label = variable.findtext("labl", "").strip()
        # sda flags some don't-know answers as valid categories.
        codes = sorted(
            int(category.findtext("catValu", "").strip())
            for category in variable.findall("catgry[@missing='N']")
            if not re.match(r"\s*\d+\.\s*DK\b", category.findtext("labl", ""))
        )

        if label.endswith(" Scale"):
            codes = list(range(codes[0], codes[-1] + 1))

        rows.append((name, codes, label, info["topic"]))

    return pl.DataFrame(
        rows, schema=["item", "codes", "label", "topic"], orient="row"
    ).with_columns(text=pl.lit(None, pl.String))
