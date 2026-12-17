"""Чтение таблицы. Страны и годы берутся из файла, а не из фиксированного списка."""

import math
from pathlib import Path

import pandas as pd

from energy.config import DATA_CSV, LAB_ROOT
from energy.prepare import UNITS

MEASURES = tuple(UNITS)


def load_table(path: str | Path | None = None) -> pd.DataFrame:
    source = resolve_data(path)
    frame = pd.read_csv(source)
    if "year" not in frame.columns:
        raise ValueError("В таблице нет столбца year")
    frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
    for column in frame.columns:
        if column in {"country", "iso_code"}:
            continue
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def resolve_data(path: str | Path | None) -> Path:
    candidate = DATA_CSV if path in (None, "") else Path(path)
    if not candidate.is_absolute():
        candidate = LAB_ROOT / candidate
    resolved = candidate.resolve()
    root = LAB_ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise ValueError("Файл вне каталога лабораторной")
    if resolved.suffix.lower() != ".csv":
        raise ValueError("Нужен CSV")
    if not resolved.is_file():
        raise ValueError("Файла нет")
    return resolved


def describe(frame: pd.DataFrame) -> dict:
    columns = []
    for name in frame.columns:
        missing = int(frame[name].isna().sum())
        columns.append({"name": name, "dtype": str(frame[name].dtype), "missing": missing, "unit": UNITS.get(name, "")})
    countries = []
    if "country" in frame.columns and "iso_code" in frame.columns:
        pairs = frame[["country", "iso_code"]].drop_duplicates().sort_values("iso_code")
        countries = pairs.to_dict(orient="records")
    years = []
    if frame["year"].notna().any():
        years = [int(frame["year"].min()), int(frame["year"].max())]
    preview = frame.head(3).where(frame.head(3).notna(), None).to_dict(orient="records")
    return {"rows": int(len(frame)), "columns": columns, "countries": countries, "years": years, "preview": _clean(preview)}


def select_countries(frame: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    if not names:
        return frame
    mask = False
    for name in names:
        token = name.strip().lower()
        if not token:
            continue
        country = frame["country"].astype(str).str.lower() == token if "country" in frame.columns else False
        code = frame["iso_code"].astype(str).str.lower() == token if "iso_code" in frame.columns else False
        mask = mask | country | code
    chosen = frame[mask]
    if chosen.empty:
        known = sorted(frame["country"].dropna().astype(str).unique()) if "country" in frame.columns else []
        raise ValueError("Таких стран нет в файле: " + ", ".join(names) + ". Есть: " + ", ".join(known))
    return chosen


def select_years(frame: pd.DataFrame, year_from: int | None, year_to: int | None) -> pd.DataFrame:
    chosen = frame
    if year_from is not None:
        chosen = chosen[chosen["year"] >= year_from]
    if year_to is not None:
        chosen = chosen[chosen["year"] <= year_to]
    if chosen.empty:
        raise ValueError("В этом интервале лет строк нет")
    return chosen


def number(value) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric):
        return None
    return round(numeric, 1)


def _clean(rows: list[dict]) -> list[dict]:
    cleaned = []
    for row in rows:
        item = {}
        for key, value in row.items():
            if isinstance(value, float) and math.isnan(value):
                item[key] = None
            elif hasattr(value, "item"):
                item[key] = value.item()
            else:
                item[key] = value
        cleaned.append(item)
    return cleaned
