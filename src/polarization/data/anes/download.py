"""Download Pinned CSV Subsets Through Berkeley SDA's Public Subset Form."""

import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import httpx
import polars as pl

from .items import DESIGN, ITEMS, MODERN

URL = "https://sda.berkeley.edu/sdaweb/analysis/"
CDF = "anes2024cumulative"
COLUMNS = {CDF: (*DESIGN, *ITEMS), **dict(MODERN.values())}
DIGESTS = {
    CDF: "3c9753ee5dda29eae829d5af9fd4c8864c3d50e90f2082c0584f0b9b02bfabae",
    "nes2020full": "6c982609d3adfbaeca80ab4e85520ccf200702ebd0ea89306fd41cf8fa0634d1",
    "anes2024full": "4049460952bb24f18eb7c88af689471b588aa2986597effc4c151b15c000bf88",
}


def _field(html: str, pattern: str) -> str:
    match = re.search(pattern, html)

    if match is None:
        raise ValueError("Berkeley SDA Subset Form Changed")

    return match[1]


def _download(study: str) -> bytes:
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        page = client.get(URL, params={"dataset": study}).raise_for_status().text
        state = _field(page, r'name="javax.faces.ViewState"[^>]*value="([^"]+)"')

        def submit(form: str, source: str, fields: dict[str, str]) -> str:
            nonlocal state
            response = client.post(
                URL + "index.jsf",
                headers={"Faces-Request": "partial/ajax"},
                data={
                    form: form,
                    "javax.faces.ViewState": state,
                    "javax.faces.source": source,
                    "javax.faces.partial.ajax": "true",
                    **fields,
                },
            ).raise_for_status()
            parts = ElementTree.fromstring(response.content).findall("./changes/update")
            html = []

            for part in parts:
                if "javax.faces.ViewState" in part.attrib["id"]:
                    state = part.text or ""
                else:
                    html.append(part.text or "")

            return "".join(html)

        execute = "javax.faces.partial.execute"
        render = "javax.faces.partial.render"
        source = "top-form:cb-subset"
        html = submit(
            "top-form",
            source,
            {
                source: source,
                execute: "@all",
                render: "top-form mainPanel vsf:varselectpanel",
            },
        )
        form = "subsetWizardForm"
        tab = form + ":subsetTabview"
        radio = _field(html, r'<input type="radio"[^>]*name="([^"]+)"[^>]*value="CSV"')
        fields = {radio: "CSV", tab + ":varTextarea": " ".join(COLUMNS[study])}

        for field, value in fields.items():
            submit(
                form,
                field,
                {
                    field: value,
                    execute: field,
                    "javax.faces.behavior.event": "valueChange",
                    "javax.faces.partial.event": "change",
                },
            )

        fields[tab + "_activeIndex"] = "3"
        html = submit(
            form,
            tab,
            {
                **fields,
                execute: tab,
                render: tab + ":createfilespanel",
                "javax.faces.behavior.event": "tabChange",
                "javax.faces.partial.event": "tabChange",
                tab + "_currentTab": tab + ":createfiles",
                tab + "_tabindex": "3",
            },
        )
        create = _field(html, r'<button id="([^"]+)"[^>]*><span[^>]*>Create Files')
        html = submit(
            form,
            create,
            {
                **fields,
                create: create,
                execute: "@all",
                render: tab + ":fileLinksPanel",
            },
        )
        download = _field(
            html, r'<button id="([^"]+)"[^>]*><span[^>]*></span><span[^>]*>Data file'
        )
        return (
            client.post(
                URL + "index.jsf",
                data={
                    form: form,
                    download: download,
                    "javax.faces.ViewState": state,
                    **fields,
                },
            )
            .raise_for_status()
            .content
        )


def cached_subset(cache_dir: Path, study: str) -> pl.DataFrame:
    """Verify the Release Before Reading or Publishing Its Cache."""
    path = cache_dir / f"{study}.csv"
    cached = path.is_file()
    data = path.read_bytes() if cached else _download(study)

    if sha256(data).hexdigest() != DIGESTS[study]:
        raise ValueError(f"Unexpected ANES Subset Checksum for {path.name}")

    if not cached:
        cache_dir.mkdir(parents=True, exist_ok=True)

        with TemporaryDirectory(dir=cache_dir) as work:
            temp = Path(work) / path.name
            temp.write_bytes(data)
            temp.replace(path)

    weight = {"VCF0009z", "V200015a", "V240105a"}
    return pl.read_csv(data, infer_schema=False).select(
        pl.col(col)
        .str.strip_chars()
        .replace("", None)
        .cast(pl.Float64 if col in weight else pl.Int64)
        for col in COLUMNS[study]
    )
