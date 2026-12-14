"""Load, align, validate, and calibrate the supplied course spreadsheets.

The loader reads each full representative year before slicing a study window.
This matters: wind and solar capacities are calibrated from annual shares and
annual capacity factors, never from a short window chosen for illustration.
"""

from __future__ import annotations

from dataclasses import dataclass
import csv
from hashlib import sha256
from pathlib import Path
from typing import Iterable

import numpy as np
from openpyxl import load_workbook

from .config import COUNTRY_CODES, Experiment


EXPECTED_HOURS = 8760
H2_COLUMN = {"Germany": 1, "Norway": 2}


@dataclass(frozen=True)
class SourceFile:
    name: str
    path: str
    sha256: str
    rows: int
    columns: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "name": self.name, "path": self.path, "sha256": self.sha256,
            "rows": self.rows, "columns": self.columns,
        }


@dataclass(frozen=True)
class PreparedData:
    countries: tuple[str, str]
    year: int
    start_hour: int
    hours: np.ndarray
    demand_mwh: np.ndarray
    solar_cf: np.ndarray
    wind_cf: np.ndarray
    solar_generation_mwh: np.ndarray
    wind_generation_mwh: np.ndarray
    hydrogen_demand_mwh: np.ndarray
    solar_capacity_mw: np.ndarray
    wind_capacity_mw: np.ndarray
    backup_capacity_mw: np.ndarray
    electrolyser_capacity_mw: np.ndarray
    hydrogen_storage_capacity_mwh: np.ndarray
    annual_hydrogen_demand_mwh: np.ndarray
    annual_electricity_demand_mwh: np.ndarray
    source_solar_share: np.ndarray
    source_wind_share: np.ndarray
    sources: tuple[SourceFile, ...]

    @property
    def n_hours(self) -> int:
        return int(self.hours.size)

    @property
    def renewable_generation_mwh(self) -> np.ndarray:
        return self.solar_generation_mwh + self.wind_generation_mwh

    @property
    def electric_residual_before_hydrogen_mwh(self) -> np.ndarray:
        return self.demand_mwh - self.renewable_generation_mwh

    def validate(self) -> None:
        if len(self.countries) != 2:
            raise ValueError("prepared data must have two countries")
        n = self.n_hours
        hourly = (
            self.demand_mwh, self.solar_cf, self.wind_cf,
            self.solar_generation_mwh, self.wind_generation_mwh,
            self.hydrogen_demand_mwh,
        )
        if any(a.shape != (2, n) for a in hourly):
            raise ValueError("hourly arrays must have shape (2, hours)")
        if any(not np.all(np.isfinite(a)) for a in hourly):
            raise ValueError("hourly arrays contain nonfinite entries")
        if np.any(self.demand_mwh < 0) or np.any(self.hydrogen_demand_mwh < 0):
            raise ValueError("electricity and H2 demand must be nonnegative")
        if np.any(self.solar_cf < 0) or np.any(self.solar_cf > 1):
            raise ValueError("solar capacity factor must be within [0, 1]")
        if np.any(self.wind_cf < 0) or np.any(self.wind_cf > 1):
            raise ValueError("wind capacity factor must be within [0, 1]")
        for vector in (
            self.solar_capacity_mw, self.wind_capacity_mw,
            self.backup_capacity_mw, self.electrolyser_capacity_mw,
            self.hydrogen_storage_capacity_mwh,
        ):
            if vector.shape != (2,) or not np.all(np.isfinite(vector)):
                raise ValueError("capacity vector shape or finite-value error")
            if np.any(vector < 0):
                raise ValueError("capacities must be nonnegative")


def _digest(path: Path) -> str:
    hasher = sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _source(path: Path, rows: int, columns: int) -> SourceFile:
    return SourceFile(path.name, str(path.resolve()), _digest(path), rows, columns)


def _workbook_rows(path: Path) -> list[tuple]:
    if not path.exists():
        raise FileNotFoundError(f"missing input workbook: {path}")
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        if len(book.worksheets) != 1:
            raise ValueError(f"expected one worksheet in {path}")
        return list(book.active.values)
    finally:
        book.close()


def _check_hour_index(rows: list[tuple], path: Path) -> None:
    if len(rows) != EXPECTED_HOURS + 1:
        raise ValueError(f"{path.name}: expected 8760 data rows, got {len(rows)-1}")
    for expected, row in enumerate(rows[1:]):
        if row[0] != expected:
            raise ValueError(f"{path.name}: hour index mismatch at row {expected+2}")


def _read_hourly(
    path: Path,
    countries: tuple[str, str],
    *,
    coded_headers: bool,
) -> tuple[np.ndarray, SourceFile]:
    rows = _workbook_rows(path)
    _check_hour_index(rows, path)
    header = rows[0]
    wanted = tuple(COUNTRY_CODES[c] if coded_headers else c for c in countries)
    try:
        positions = tuple(header.index(h) for h in wanted)
    except ValueError as exc:
        raise ValueError(f"{path.name}: missing one of {wanted}") from exc
    if len(set(positions)) != 2:
        raise ValueError(f"{path.name}: duplicate country column")
    values = np.empty((2, EXPECTED_HOURS), dtype=float)
    for t, row in enumerate(rows[1:]):
        for c, position in enumerate(positions):
            cell = row[position]
            if not isinstance(cell, (float, int)) or isinstance(cell, bool):
                raise ValueError(f"{path.name}: nonnumeric cell at hour {t}, {wanted[c]}")
            values[c, t] = float(cell)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{path.name}: nonfinite values")
    return values, _source(path, len(rows), len(header))


def _read_ratio(
    path: Path, countries: tuple[str, str]
) -> tuple[np.ndarray, np.ndarray, SourceFile]:
    rows = _workbook_rows(path)
    header = rows[0]
    try:
        country_col = header.index("Country")
        solar_col = header.index("solar")
        wind_col = header.index("wind")
    except ValueError as exc:
        raise ValueError(f"{path.name}: missing share columns") from exc
    found: dict[str, tuple[float, float]] = {}
    for row in rows[1:]:
        name = row[country_col]
        if name not in countries:
            continue
        if name in found:
            raise ValueError(f"{path.name}: repeated country {name}")
        solar, wind = row[solar_col], row[wind_col]
        if not isinstance(solar, (float, int)) or not isinstance(wind, (float, int)):
            raise ValueError(f"{path.name}: nonnumeric share for {name}")
        found[name] = (float(solar), float(wind))
    if set(found) != set(countries):
        raise ValueError(f"{path.name}: missing share for {set(countries)-set(found)}")
    solar = np.array([found[c][0] for c in countries])
    wind = np.array([found[c][1] for c in countries])
    if np.any(solar < 0) or np.any(wind < 0) or np.any(solar + wind > 1.00001):
        raise ValueError(f"{path.name}: invalid generation shares")
    return solar, wind, _source(path, len(rows), len(header))


def _read_hydrogen(
    path: Path, year: int, countries: tuple[str, str]
) -> tuple[np.ndarray, SourceFile]:
    rows = _workbook_rows(path)
    selected = [row for row in rows[1:] if row[0] == year]
    if len(selected) != 1:
        raise ValueError(f"{path.name}: expected exactly one row for {year}")
    result = np.array([float(selected[0][H2_COLUMN[c]]) for c in countries])
    if not np.all(np.isfinite(result)) or np.any(result < 0):
        raise ValueError(f"{path.name}: invalid H2 demand for {year}")
    return result, _source(path, len(rows), len(rows[0]))


def _read_cost_reference(path: Path) -> SourceFile:
    """Validate the local electrolysis reference and include its provenance."""
    if not path.is_file():
        raise FileNotFoundError(f"missing technology cost CSV: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        required = {"technology", "parameter", "value", "unit"}
        if not required.issubset(header):
            raise ValueError(f"{path.name}: missing cost columns {required-set(header)}")
        rows = list(reader)
    matches = [
        row for row in rows
        if row["technology"] == "electrolysis" and row["parameter"] == "efficiency"
    ]
    if len(matches) != 1:
        raise ValueError(f"{path.name}: expected one electrolysis efficiency entry")
    efficiency = float(matches[0]["value"])
    if not 0 < efficiency <= 1:
        raise ValueError(f"{path.name}: invalid electrolysis efficiency")
    return _source(path, len(rows) + 1, len(header))


def find_reference_dir(project_dir: str | Path | None = None) -> Path:
    """Find data after the project was flattened; retain legacy layout support."""
    if project_dir is None:
        project_dir = Path(__file__).resolve().parents[1]
    root = Path(project_dir).resolve()
    for candidate in (root / "data", root.parent / "第一次作业参考"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"reference data directory not found under {root}")


def load_data(config: Experiment, reference_dir: str | Path | None = None) -> PreparedData:
    """Read the exact selected year and derive illustrative capacities.

The ratio_sw workbook contains annual generation shares. Capacity is chosen
so annual wind and solar energy equal those shares of annual electricity
demand. This is a calibration assumption, not observed installed capacity.
"""
    config.validate()
    base = find_reference_dir() if reference_dir is None else Path(reference_dir)
    wind, wind_source = _read_hourly(
        base / "data_风光" / f"CFw_{config.year}.xlsx",
        config.countries, coded_headers=True,
    )
    solar, solar_source = _read_hourly(
        base / "data_风光" / f"CFs_{config.year}.xlsx",
        config.countries, coded_headers=True,
    )
    demand, demand_source = _read_hourly(
        base / "data_风光" / f"demand0_{config.year}.xlsx",
        config.countries, coded_headers=False,
    )
    shares_s, shares_w, share_source = _read_ratio(
        base / "data_风光" / f"ratio_sw_{config.year}.xlsx", config.countries
    )
    annual_h2, hydrogen_source = _read_hydrogen(
        base / "data_H2_demand" / "氢气需求预测2025-2100.xlsx",
        config.year, config.countries,
    )
    cost_source = _read_cost_reference(base / "data_cost" / "costs_2025.csv")
    sources = (
        wind_source, solar_source, demand_source,
        share_source, hydrogen_source, cost_source,
    )
    if np.any(wind < 0) or np.any(wind > 1):
        raise ValueError("wind CF outside [0, 1]")
    if np.any(solar < 0) or np.any(solar > 1):
        raise ValueError("solar CF outside [0, 1]")
    if np.any(demand < 0):
        raise ValueError("negative electricity demand")
    annual_load = demand.sum(axis=1)
    target_s = shares_s.copy()
    target_w = shares_w.copy()
    if config.solar_share_override is not None:
        target_s[:] = config.solar_share_override
    if config.wind_share_override is not None:
        target_w[:] = config.wind_share_override
    if np.any(target_s + target_w > 1.00001):
        raise ValueError("selected wind and solar annual shares sum above one")
    sum_s = solar.sum(axis=1)
    sum_w = wind.sum(axis=1)
    if np.any((sum_s == 0) & (target_s > 0)):
        raise ValueError("solar target is positive but annual CF sum is zero")
    if np.any((sum_w == 0) & (target_w > 0)):
        raise ValueError("wind target is positive but annual CF sum is zero")
    solar_capacity = np.divide(
        annual_load * target_s, sum_s,
        out=np.zeros(2), where=sum_s > 0,
    ) * config.infrastructure.renewable_capacity_scale
    wind_capacity = np.divide(
        annual_load * target_w, sum_w,
        out=np.zeros(2), where=sum_w > 0,
    ) * config.infrastructure.renewable_capacity_scale
    backup_capacity = demand.max(axis=1) * config.infrastructure.backup_fraction_of_peak_load
    hourly_h2 = annual_h2 / EXPECTED_HOURS
    electrolyser_capacity = (
        hourly_h2 / config.technology.electrolyser_efficiency
        * config.technology.electrolyser_oversize
    )
    hydrogen_storage_capacity = hourly_h2 * config.technology.hydrogen_storage_hours
    sl = slice(config.start_hour, config.start_hour + config.hours)
    prepared = PreparedData(
        countries=config.countries,
        year=config.year,
        start_hour=config.start_hour,
        hours=np.arange(config.start_hour, config.start_hour + config.hours),
        demand_mwh=demand[:, sl],
        solar_cf=solar[:, sl],
        wind_cf=wind[:, sl],
        solar_generation_mwh=solar[:, sl] * solar_capacity[:, None],
        wind_generation_mwh=wind[:, sl] * wind_capacity[:, None],
        hydrogen_demand_mwh=np.broadcast_to(hourly_h2[:, None], (2, config.hours)).copy(),
        solar_capacity_mw=solar_capacity,
        wind_capacity_mw=wind_capacity,
        backup_capacity_mw=backup_capacity,
        electrolyser_capacity_mw=electrolyser_capacity,
        hydrogen_storage_capacity_mwh=hydrogen_storage_capacity,
        annual_hydrogen_demand_mwh=annual_h2,
        annual_electricity_demand_mwh=annual_load,
        source_solar_share=shares_s,
        source_wind_share=shares_w,
        sources=sources,
    )
    prepared.validate()
    return prepared


def file_inventory(reference_dir: str | Path | None = None) -> list[dict[str, object]]:
    """Inventory input availability for the command line audit command."""
    base = find_reference_dir() if reference_dir is None else Path(reference_dir)
    output: list[dict[str, object]] = []
    for year in range(2025, 2101, 5):
        for stem in ("CFs", "CFw", "demand0", "ratio_sw"):
            path = base / "data_风光" / f"{stem}_{year}.xlsx"
            output.append({"year": year, "kind": stem, "exists": path.is_file(), "path": str(path)})
    h2 = base / "data_H2_demand" / "氢气需求预测2025-2100.xlsx"
    output.append({"year": "all", "kind": "hydrogen demand", "exists": h2.is_file(), "path": str(h2)})
    cost = base / "data_cost" / "costs_2025.csv"
    output.append({"year": 2025, "kind": "technology costs", "exists": cost.is_file(), "path": str(cost)})
    return output


def assert_all_present(inventory: Iterable[dict[str, object]]) -> None:
    missing = [item["path"] for item in inventory if not item["exists"]]
    if missing:
        raise FileNotFoundError("missing reference files:\n" + "\n".join(map(str, missing)))
