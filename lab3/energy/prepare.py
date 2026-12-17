"""Срез Our World in Data: Германия, Франция и Польша, 2010–2023."""

import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen

from energy.config import DATA_CSV, SOURCE_PATH

CSV_URL = "https://owid-public.owid.io/data/energy/owid-energy-data.csv"
CODEBOOK_URL = "https://github.com/owid/energy-data/blob/master/owid-energy-codebook.csv"
REPOSITORY = "https://github.com/owid/energy-data"

KEEP = (
    "country",
    "iso_code",
    "year",
    "electricity_generation",
    "coal_share_elec",
    "gas_share_elec",
    "nuclear_share_elec",
    "renewables_share_elec",
    "solar_share_elec",
    "wind_share_elec",
    "hydro_share_elec",
    "oil_share_elec",
    "biofuel_share_elec",
    "low_carbon_share_elec",
)
COUNTRIES = ("DEU", "FRA", "POL")
YEAR_FROM = 2010
YEAR_TO = 2023

UNITS = {
    "electricity_generation": "ТВт·ч",
    "coal_share_elec": "% выработки",
    "gas_share_elec": "% выработки",
    "nuclear_share_elec": "% выработки",
    "renewables_share_elec": "% выработки",
    "solar_share_elec": "% выработки",
    "wind_share_elec": "% выработки",
    "hydro_share_elec": "% выработки",
    "oil_share_elec": "% выработки",
    "biofuel_share_elec": "% выработки",
    "low_carbon_share_elec": "% выработки",
}


def prepare(fetched: str, source: Path | None = None) -> dict:
    raw = _download() if source is None else Path(source).read_bytes()
    rows = _slice(raw)
    DATA_CSV.parent.mkdir(parents=True, exist_ok=True)
    with DATA_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(KEEP))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "title": "Our World in Data — Energy, исторический набор",
        "csv_url": CSV_URL,
        "codebook_url": CODEBOOK_URL,
        "repository": REPOSITORY,
        "fetched": fetched,
        "period": [YEAR_FROM, YEAR_TO],
        "countries": [
            {"country": "Germany", "iso_code": "DEU"},
            {"country": "France", "iso_code": "FRA"},
            {"country": "Poland", "iso_code": "POL"},
        ],
        "units": UNITS,
        "rows": len(rows),
    }
    SOURCE_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def _download() -> bytes:
    request = Request(CSV_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=120) as response:
        return response.read()


def _slice(raw: bytes) -> list[dict]:
    text = raw.decode("utf-8")
    rows = []
    for row in csv.DictReader(text.splitlines()):
        if row.get("iso_code") not in COUNTRIES:
            continue
        year = int(row["year"])
        if year < YEAR_FROM or year > YEAR_TO:
            continue
        rows.append({key: row.get(key, "") for key in KEEP})
    rows.sort(key=lambda item: (item["iso_code"], int(item["year"])))
    if len(rows) != len(COUNTRIES) * (YEAR_TO - YEAR_FROM + 1):
        raise RuntimeError(f"Ожидалось {len(COUNTRIES) * 14} строк, получено {len(rows)}")
    return rows
