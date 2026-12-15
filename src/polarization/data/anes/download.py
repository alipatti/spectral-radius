"""Download Pinned Data and DDI Metadata Through Berkeley SDA's Public Subset Form."""

import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import httpx
import polars as pl

from .items import CURATION, DESIGN, HISTORICAL, MODERN

URL = "https://sda.berkeley.edu/sdaweb/analysis/"
CDF = "anes2024cumulative"
# raw variables behind the respondent cuts in load.CUT_CODES
CUT_COLUMNS = ("VCF0301",)
COLUMNS = {
    CDF: (*DESIGN, *CURATION, *CUT_COLUMNS),
    **dict(HISTORICAL.values()),
    **dict(MODERN.values()),
}
DIGESTS = {
    f"{CDF}.xml": "a82f2371cb8d6bccbbb28eadd382f007418ffd94b63afa66753ad3ef2b41009e",
    f"{CDF}.csv": "d6ce7eecf18dfdba67a0f0fbd68f273c63751fda23884e3db3a763cf5819a922",
    "nes1996.csv": "42cdd28df7ff8816eb00823406e1d828fc0a67e482aa57b3976cbeac763d147e",
    "nes2000.csv": "867528ab54268e305402e34f66cb81d66bdbc7ab7402d61aa6f415aa10bf8181",
    "nes2004.csv": "5626fa82aab31c3433b28fe5c4b5d67cbf3b988cc838d5ca263de23a1edb14fa",
    "nes2008.csv": "aa10cc85a256e6e4149f45dbdfc26a1fbebb91eab69a89033f5661e376b8147e",
    "nes2012.csv": "3e54ac2e2df7cebe522a813e3b8f5d8b55294ef6a33a2bff8d520a2beae7ae0d",
    "nes2016.csv": "cef9810b8874c02567486abc6ae274b41f142116f04e325f8c28315de9797a0a",
    "nes2020full.csv": "6c982609d3adfbaeca80ab4e85520ccf200702ebd0ea89306fd41cf8fa0634d1",
    "anes2024full.csv": "4049460952bb24f18eb7c88af689471b588aa2986597effc4c151b15c000bf88",
}


def _field(html: str, pattern: str) -> str:
    match = re.search(pattern, html)

    if match is None:
        raise ValueError("Berkeley SDA Subset Form Changed")

    return match[1]


def _download(study: str, *, ddi: bool = False) -> bytes:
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

        if ddi:
            fields[tab + ":ddiFile"] = "on"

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
        link = "DDI file" if ddi else "Data file"
        download = _field(
            html, r'<button id="([^"]+)"[^>]*><span[^>]*></span><span[^>]*>' + link
        )
        content = (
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

        if ddi:
            # sda generates a timestamp and temporary filename outside the variable metadata.
            variables = ElementTree.fromstring(content).find("dataDscr")

            if variables is None:
                raise ValueError("Missing SDA Variable Metadata")

            return ElementTree.tostring(variables).strip() + b"\n"

        return content


def _cached(cache_dir: Path, study: str, *, ddi: bool = False) -> bytes:
    path = cache_dir / f"{study}.{'xml' if ddi else 'csv'}"
    cached = path.is_file()
    data = path.read_bytes() if cached else _download(study, ddi=ddi)

    if sha256(data).hexdigest() != DIGESTS[path.name]:
        raise ValueError(f"Unexpected ANES Subset Checksum for {path.name}")

    if not cached:
        cache_dir.mkdir(parents=True, exist_ok=True)

        with TemporaryDirectory(dir=cache_dir) as work:
            temp = Path(work) / path.name
            temp.write_bytes(data)
            temp.replace(path)

    return data


def cached_ddi(cache_dir: Path) -> bytes:
    """Verify the Cumulative Extract's Variable Metadata."""
    return _cached(cache_dir, CDF, ddi=True)


def cached_subset(cache_dir: Path, study: str) -> pl.DataFrame:
    """Verify and Read the Selected Study Columns."""
    data = _cached(cache_dir, study)
    weight = {"VCF0009z", "V200015a", "V240105a", "v160101"}
    return pl.read_csv(data, infer_schema=False).select(
        pl.col(col)
        .str.strip_chars()
        .replace("", None)
        .cast(pl.Float64 if col in weight else pl.Int64)
        for col in COLUMNS[study]
    )
