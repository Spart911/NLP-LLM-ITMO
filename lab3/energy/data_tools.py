"""Расчеты и графики. Числа считает программа, модель их только читает."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from energy.dataset import MEASURES, describe, load_table, number, select_countries, select_years
from energy.prepare import UNITS

LABELS = {
    "electricity_generation": "Выработка, ТВт·ч",
    "coal_share_elec": "Уголь, %",
    "gas_share_elec": "Газ, %",
    "nuclear_share_elec": "Атомная генерация, %",
    "renewables_share_elec": "ВИЭ, %",
    "solar_share_elec": "Солнце, %",
    "wind_share_elec": "Ветер, %",
    "hydro_share_elec": "Гидро, %",
    "oil_share_elec": "Нефть, %",
    "biofuel_share_elec": "Биотопливо, %",
    "low_carbon_share_elec": "Низкоуглеродная генерация, %",
}


class AnalystBoard:
    def __init__(self, csv_path: Path, chart_dir: Path) -> None:
        self.csv_path = csv_path
        self.chart_dir = chart_dir
        self.metrics: list[dict] = []
        self.charts: list[dict] = []
        self.calculations = 0
        self.frame = load_table(csv_path)

    def describe(self) -> dict:
        return {"ok": True, **describe(self.frame)}

    def aggregate(self, countries: list[str], year_from: int, year_to: int, columns: list[str], operation: str) -> dict:
        self.calculations += 1
        operation = operation if operation in {"mean", "min", "max"} else "mean"
        columns = _measures(columns)
        frame = select_years(select_countries(self.frame, countries), year_from, year_to)
        grouped = frame.groupby("country", dropna=False)[columns].agg(operation)
        records = []
        for country, row in grouped.iterrows():
            values = {column: number(row[column]) for column in columns}
            records.append({"country": country, **values})
            for column, value in values.items():
                if not (operation == "mean" and year_from == year_to):
                    self._metric(
                        f"{LABELS.get(column, column)}, {operation}",
                        value,
                        UNITS.get(column, ""),
                        f"{year_from}–{year_to}",
                        str(country),
                    )
        return {"ok": True, "operation": operation, "rows": records}

    def compare_years(self, countries: list[str], year_a: int, year_b: int, columns: list[str]) -> dict:
        self.calculations += 1
        columns = _measures(columns)
        frame = select_countries(self.frame, countries)
        rows = []
        for country, group in frame.groupby("country"):
            item = {"country": country}
            for column in columns:
                first = _at(group, year_a, column)
                second = _at(group, year_b, column)
                delta = None if first is None or second is None else round(second - first, 1)
                item[f"{column}_{year_a}"] = first
                item[f"{column}_{year_b}"] = second
                item[f"{column}_delta"] = delta
                self._metric(LABELS.get(column, column), first, UNITS.get(column, ""), str(year_a), str(country))
                self._metric(LABELS.get(column, column), second, UNITS.get(column, ""), str(year_b), str(country))
                self._metric(f"Изменение: {LABELS.get(column, column)}", delta, "п.п." if column.endswith("_share_elec") else UNITS.get(column, ""), f"{year_a}–{year_b}", str(country))
            rows.append(item)
        return {"ok": True, "rows": rows}

    def changes(self, countries: list[str], column: str, year_from: int, year_to: int) -> dict:
        self.calculations += 1
        column = _measures([column])[0]
        frame = select_years(select_countries(self.frame, countries), year_from, year_to).sort_values("year")
        rows = []
        for country, group in frame.groupby("country"):
            valid = group.dropna(subset=[column])
            if valid.empty:
                rows.append({"country": country, "error": "нет значений"})
                continue
            start = valid.iloc[0]
            end = valid.iloc[-1]
            start_value = number(start[column])
            end_value = number(end[column])
            delta = None if start_value is None or end_value is None else round(end_value - start_value, 1)
            jumps = valid.assign(step=valid[column].diff().abs())
            peak = jumps.dropna(subset=["step"]).sort_values("step").tail(1)
            peak_year = int(peak.iloc[0]["year"]) if not peak.empty else None
            peak_step = number(peak.iloc[0]["step"]) if not peak.empty else None
            rows.append(
                {
                    "country": country,
                    "from_year": int(start["year"]),
                    "to_year": int(end["year"]),
                    "from_value": start_value,
                    "to_value": end_value,
                    "delta": delta,
                    "largest_step_year": peak_year,
                    "largest_step": peak_step,
                }
            )
            self._metric(LABELS.get(column, column), start_value, UNITS.get(column, ""), str(int(start["year"])), str(country))
            self._metric(LABELS.get(column, column), end_value, UNITS.get(column, ""), str(int(end["year"])), str(country))
            self._metric(f"Изменение: {LABELS.get(column, column)}", delta, "п.п." if column.endswith("_share_elec") else UNITS.get(column, ""), f"{int(start['year'])}–{int(end['year'])}", str(country))
        return {"ok": True, "column": column, "rows": rows}

    def plot_line(self, countries: list[str], column: str, year_from: int, year_to: int, title: str) -> dict:
        if any(chart["kind"] == "line" for chart in self.charts):
            return {"ok": False, "error": "Линейный график уже есть. Построй столбчатую диаграмму или верни JSON."}
        column = _measures([column])[0]
        frame = select_years(select_countries(self.frame, countries), year_from, year_to).sort_values("year")
        caption = f"{LABELS.get(column, column)}, {int(year_from)}–{int(year_to)}"
        figure, axis = plt.subplots(figsize=(8, 4.5))
        for country, group in frame.groupby("country"):
            axis.plot(group["year"], group[column], marker="o", label=str(country))
        axis.set_title(caption)
        axis.set_xlabel("Год")
        axis.set_ylabel(LABELS.get(column, column))
        axis.legend()
        axis.grid(True, axis="y", alpha=0.3)
        path = self._save(figure, "line")
        chart = {"path": str(path), "title": caption, "kind": "line", "explanation": caption, "series": [LABELS.get(column, column)]}
        self.charts.append(chart)
        return {"ok": True, "chart": chart}

    def plot_bar(self, countries: list[str], columns: list[str], years: list[int], title: str) -> dict:
        if any(chart["kind"] == "bar" for chart in self.charts):
            return {"ok": False, "error": "Столбчатая диаграмма уже есть. Посчитай показатели или верни JSON."}
        columns = _measures(columns)
        years = sorted({int(year) for year in years})
        if not years:
            raise ValueError("Нужен хотя бы один год")
        if len(columns) > 1 and len(years) > 2:
            years = [years[0], years[-1]]
        else:
            years = years[:4]
        labels = [LABELS.get(column, column) for column in columns]
        frame = select_countries(self.frame, countries)
        frame = frame[frame["year"].isin(years)]
        figure, axis = plt.subplots(figsize=(10, 4.8) if len(years) > 1 and len(columns) > 1 else (8, 4.5))
        pivot = _bar_pivot(frame, columns, years)
        if len(columns) == 1:
            pivot.plot(kind="bar", ax=axis)
            axis.set_ylabel(labels[0])
        else:
            pivot.columns = [LABELS.get(column, column) for column in pivot.columns]
            pivot.plot(kind="bar", ax=axis)
        shares = all(column.endswith("_share_elec") for column in columns)
        if len(columns) > 1:
            axis.set_ylabel("Доля, %" if shares else "Значение")
        caption = f"{', '.join(labels)}. Годы: {_year_text(years)}."
        axis.set_title(caption)
        axis.set_xlabel("Страна")
        axis.legend()
        axis.grid(True, axis="y", alpha=0.3)
        axis.tick_params(axis="x", labelrotation=25)
        figure.tight_layout()
        path = self._save(figure, "bar")
        chart = {"path": str(path), "title": caption, "kind": "bar", "explanation": caption, "series": labels}
        self.charts.append(chart)
        return {"ok": True, "chart": chart}

    def _metric(self, label: str, value, unit: str, period: str, group: str) -> None:
        self.metrics.append(
            {
                "id": f"m{len(self.metrics) + 1}",
                "label": label,
                "value": value,
                "unit": unit,
                "period": period,
                "group": group,
            }
        )

    def _save(self, figure, kind: str) -> Path:
        self.chart_dir.mkdir(parents=True, exist_ok=True)
        figure.tight_layout()
        path = self.chart_dir / f"{kind}-{len(self.charts) + 1}.png"
        figure.savefig(path, dpi=120)
        plt.close(figure)
        return path


def _bar_pivot(frame: pd.DataFrame, columns: list[str], years: list[int]) -> pd.DataFrame:
    frame = frame[frame["year"].isin(years)]
    if len(columns) == 1:
        pivot = frame.pivot_table(index="country", columns="year", values=columns[0], aggfunc="mean")
        return pivot.reindex(columns=[year for year in years if year in pivot.columns])
    if len(years) == 1:
        pivot = frame.pivot_table(index="country", values=columns, aggfunc="mean")
    else:
        indexed = frame.copy()
        indexed["group"] = indexed["country"].astype(str) + " " + indexed["year"].astype(int).astype(str)
        order = [f"{country} {year}" for country in indexed["country"].drop_duplicates() for year in years]
        pivot = indexed.pivot_table(index="group", values=columns, aggfunc="mean")
        pivot = pivot.reindex([item for item in order if item in pivot.index])
    present = [column for column in columns if column in pivot.columns]
    return pivot.reindex(columns=present)


def _year_text(years: list[int]) -> str:
    labels = [str(year) for year in years]
    if len(labels) <= 2:
        return " и ".join(labels)
    return ", ".join(labels[:-1]) + " и " + labels[-1]


def _measures(columns: list[str]) -> list[str]:
    chosen = [column for column in columns if column in MEASURES]
    if not chosen:
        raise ValueError("Нет известных показателей: " + ", ".join(columns))
    return chosen


def _at(group: pd.DataFrame, year: int, column: str) -> float | None:
    matched = group[group["year"] == year]
    if matched.empty:
        return None
    return number(matched.iloc[0][column])
