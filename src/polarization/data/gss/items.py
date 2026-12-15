import json
from pathlib import Path

import polars as pl

# retain data explorer wording and topic memberships alongside recoding decisions.
# a `label` here replaces the stata label where that one leans on a battery's stem.
QUESTIONNAIRE = {
    row["item"]: row
    for row in map(
        json.loads,
        Path(__file__).with_name("questionnaire.jsonl").read_text().splitlines(),
    )
}


def item_metadata(stata: pl.DataFrame) -> pl.DataFrame:
    """Recover Scale Endpoints and Variable Labels From Stata Metadata."""
    rows = []

    labels = {
        name: (label, values)
        for name, label, values in stata.select(
            "name", "label", "value_label_codes"
        ).iter_rows()
    }

    for name, info in QUESTIONNAIRE.items():
        if name not in labels:
            continue

        label, values = labels[name]
        endpoints = [code for value in values if (code := int(value)) <= 2147483620]
        codes = info.get("order") or [
            code
            for code in range(min(endpoints), max(endpoints) + 1)
            if code not in info.get("exclude", ())
        ]
        rows.append(
            (name, codes, info.get("label", label), info["text"], info["topic"])
        )

    return pl.DataFrame(
        rows,
        schema={
            "item": pl.String,
            "codes": pl.List(pl.Int64),
            "label": pl.String,
            "text": pl.String,
            "topic": pl.String,
        },
        orient="row",
    )
