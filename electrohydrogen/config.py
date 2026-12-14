"""Typed settings and an audit trail for every model assumption.

One simulation step is one hour. Electricity and hydrogen energy use MWh;
power and link ratings use MW. Hydrogen MWh follow the source workbook basis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


COUNTRY_CODES = {"Germany": "DEU", "Norway": "NOR"}
SUPPORTED_YEARS = tuple(range(2025, 2101, 5))


@dataclass(frozen=True)
class Technology:
    electrolyser_efficiency: float = 0.5874
    electrolyser_oversize: float = 2.0
    hydrogen_storage_hours: float = 72.0
    hydrogen_storage_initial_fraction: float = 0.5
    hydrogen_storage_hourly_loss: float = 0.0

    def validate(self) -> None:
        if not 0 < self.electrolyser_efficiency <= 1:
            raise ValueError("electrolyser efficiency must be in (0, 1]")
        if self.electrolyser_oversize < 1:
            raise ValueError("electrolyser oversize must be at least 1")
        if self.hydrogen_storage_hours < 0:
            raise ValueError("storage hours cannot be negative")
        if not 0 <= self.hydrogen_storage_initial_fraction <= 1:
            raise ValueError("initial storage fraction must be in [0, 1]")
        if not 0 <= self.hydrogen_storage_hourly_loss < 1:
            raise ValueError("hourly hydrogen loss must be in [0, 1)")


@dataclass(frozen=True)
class Infrastructure:
    electricity_link_mw: float = 1400.0
    hydrogen_link_mw_h2: float = 0.0
    electricity_link_efficiency: float = 0.97
    hydrogen_link_efficiency: float = 0.99
    backup_fraction_of_peak_load: float = 0.9
    renewable_capacity_scale: float = 1.0

    def validate(self) -> None:
        for key in (
            "electricity_link_mw", "hydrogen_link_mw_h2",
            "backup_fraction_of_peak_load", "renewable_capacity_scale",
        ):
            if getattr(self, key) < 0:
                raise ValueError(f"{key} cannot be negative")
        for key in ("electricity_link_efficiency", "hydrogen_link_efficiency"):
            if not 0 < getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in (0, 1]")


@dataclass(frozen=True)
class Policy:
    mode: str = "flexible"
    forecast_hours: int = 48

    def validate(self) -> None:
        if self.mode not in {"fixed", "flexible"}:
            raise ValueError("policy mode must be fixed or flexible")
        if self.forecast_hours < 1:
            raise ValueError("forecast hours must be positive")


@dataclass(frozen=True)
class Economic:
    backup_eur_per_mwh: float = 100.0
    unserved_electricity_eur_per_mwh: float = 10000.0
    unserved_hydrogen_eur_per_mwh: float = 15000.0
    electricity_transfer_eur_per_mwh: float = 2.0
    hydrogen_transfer_eur_per_mwh: float = 2.0

    def validate(self) -> None:
        for key, value in asdict(self).items():
            if value < 0:
                raise ValueError(f"{key} cannot be negative")


@dataclass(frozen=True)
class Experiment:
    year: int = 2050
    start_hour: int = 0
    hours: int = 336
    countries: tuple[str, str] = ("Germany", "Norway")
    hydrogen_profile: str = "uniform"
    solar_share_override: float | None = None
    wind_share_override: float | None = None
    technology: Technology = field(default_factory=Technology)
    infrastructure: Infrastructure = field(default_factory=Infrastructure)
    policy: Policy = field(default_factory=Policy)
    economic: Economic = field(default_factory=Economic)

    def validate(self) -> None:
        if self.year not in SUPPORTED_YEARS:
            raise ValueError(f"unsupported year: {self.year}")
        if self.start_hour < 0 or self.start_hour >= 8760:
            raise ValueError("start_hour must be in [0, 8759]")
        if self.hours < 1 or self.start_hour + self.hours > 8760:
            raise ValueError("selected hours must fit within the year")
        if len(self.countries) != 2 or len(set(self.countries)) != 2:
            raise ValueError("two distinct countries are required")
        if any(c not in COUNTRY_CODES for c in self.countries):
            raise ValueError("this demonstration supports Germany and Norway")
        if self.hydrogen_profile != "uniform":
            raise ValueError("only uniform hourly H2 demand is implemented")
        for key in ("solar_share_override", "wind_share_override"):
            value = getattr(self, key)
            if value is not None and not 0 <= value <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        if (self.solar_share_override is not None
                and self.wind_share_override is not None
                and self.solar_share_override + self.wind_share_override > 1):
            raise ValueError("solar and wind share sum cannot exceed 1")
        self.technology.validate()
        self.infrastructure.validate()
        self.policy.validate()
        self.economic.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def with_updates(self, **updates: Any) -> "Experiment":
        raw = self.to_dict()
        for key, value in updates.items():
            if key in {"technology", "infrastructure", "policy", "economic"}:
                if not isinstance(value, dict):
                    raise TypeError(f"{key} update must be a dictionary")
                raw[key].update(value)
            else:
                raw[key] = value
        return experiment_from_dict(raw)


def experiment_from_dict(raw: dict[str, Any]) -> Experiment:
    unknown = set(raw) - set(Experiment.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown experiment keys: {sorted(unknown)}")
    values = dict(raw)
    classes = {
        "technology": Technology, "infrastructure": Infrastructure,
        "policy": Policy, "economic": Economic,
    }
    for name, cls in classes.items():
        if name not in values:
            continue
        section = values[name]
        if not isinstance(section, dict):
            raise TypeError(f"{name} must be a JSON object")
        unknown_section = set(section) - set(cls.__dataclass_fields__)
        if unknown_section:
            raise ValueError(f"unknown {name} keys: {sorted(unknown_section)}")
        values[name] = cls(**section)
    if "countries" in values:
        values["countries"] = tuple(values["countries"])
    config = Experiment(**values)
    config.validate()
    return config


def read_config(path: str | Path | None = None) -> Experiment:
    if path is None:
        config = Experiment()
        config.validate()
        return config
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise TypeError("configuration must be a JSON object")
    return experiment_from_dict(raw)


def write_config(config: Experiment, path: str | Path) -> None:
    config.validate()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(config.to_dict(), handle, indent=2, ensure_ascii=False)
        handle.write("\n")
