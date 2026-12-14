"""Interpretable indicators, event detection, and result comparison.

"Shortage" here means demand not served within the simplified model's
renewable, dispatchable, storage, and link capacity assumptions. It is never
presented as an observed or predicted national blackout.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Iterable

import numpy as np

from .config import Experiment
from .data import PreparedData
from .dispatch import DispatchResult


@dataclass(frozen=True)
class ShortageEvent:
    country: str
    first_model_hour: int
    last_model_hour: int
    duration_hours: int
    total_unserved_mwh: float
    peak_unserved_mw: float
    mean_unserved_mw: float

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


@dataclass(frozen=True)
class CountrySummary:
    country: str
    mode: str
    hours: int
    base_electricity_demand_mwh: float
    electrolysis_electricity_mwh: float
    hydrogen_demand_mwh: float
    hydrogen_production_mwh: float
    hydrogen_unserved_mwh: float
    renewable_generation_mwh: float
    renewable_curtailment_mwh: float
    backup_generation_mwh: float
    electricity_unserved_mwh: float
    unserved_hours: int
    largest_shortage_event_hours: int
    shortage_event_count: int
    peak_unserved_electricity_mw: float
    maximum_residual_load_mw: float
    p95_residual_load_mw: float
    max_hydrogen_inventory_mwh: float
    final_hydrogen_inventory_mwh: float
    electricity_import_mwh_received: float
    electricity_export_mwh_sent: float
    hydrogen_import_mwh_received: float
    hydrogen_export_mwh_sent: float
    operating_cost_proxy_eur: float

    def to_dict(self) -> dict[str, str | int | float]:
        return asdict(self)


def consecutive_events(
    values: np.ndarray,
    country: str,
    absolute_hours: np.ndarray,
    threshold_mw: float = 1e-6,
) -> list[ShortageEvent]:
    """Find maximal consecutive runs above a strictly positive threshold."""
    values = np.asarray(values, dtype=float)
    absolute_hours = np.asarray(absolute_hours, dtype=int)
    if values.ndim != 1 or absolute_hours.ndim != 1 or values.size != absolute_hours.size:
        raise ValueError("event values and hours must be equal-length vectors")
    if threshold_mw < 0:
        raise ValueError("event threshold cannot be negative")
    if np.any(values < -1e-6) or not np.all(np.isfinite(values)):
        raise ValueError("event values must be finite and nonnegative")
    mask = values > threshold_mw
    result: list[ShortageEvent] = []
    start: int | None = None
    for index in range(values.size + 1):
        active = bool(mask[index]) if index < values.size else False
        if active and start is None:
            start = index
        elif not active and start is not None:
            segment = values[start:index]
            result.append(ShortageEvent(
                country=country,
                first_model_hour=int(absolute_hours[start]),
                last_model_hour=int(absolute_hours[index - 1]),
                duration_hours=int(index - start),
                total_unserved_mwh=float(segment.sum()),
                peak_unserved_mw=float(segment.max()),
                mean_unserved_mw=float(segment.mean()),
            ))
            start = None
    return result


def residual_load(data: PreparedData, result: DispatchResult) -> np.ndarray:
    """Positive values need backup, exchange, storage, or load shedding."""
    return data.demand_mwh + result.electrolyser_power_mwh - data.renewable_generation_mwh


def _flow_vectors(
    result: DispatchResult, config: Experiment, carrier: str
) -> tuple[np.ndarray, np.ndarray]:
    if carrier == "electricity":
        zero_to_one = result.electricity_flow_0_to_1_mwh
        one_to_zero = result.electricity_flow_1_to_0_mwh
        efficiency = config.infrastructure.electricity_link_efficiency
    elif carrier == "hydrogen":
        zero_to_one = result.hydrogen_flow_0_to_1_mwh
        one_to_zero = result.hydrogen_flow_1_to_0_mwh
        efficiency = config.infrastructure.hydrogen_link_efficiency
    else:
        raise ValueError("carrier must be electricity or hydrogen")
    imports = np.vstack((one_to_zero, zero_to_one)) * efficiency
    exports = np.vstack((zero_to_one, one_to_zero))
    return imports, exports


def country_summaries(
    data: PreparedData, result: DispatchResult, config: Experiment
) -> tuple[CountrySummary, CountrySummary]:
    result.assert_balanced()
    if result.countries != data.countries:
        raise ValueError("result and data country order differs")
    residual = residual_load(data, result)
    e_import, e_export = _flow_vectors(result, config, "electricity")
    h_import, h_export = _flow_vectors(result, config, "hydrogen")
    answer: list[CountrySummary] = []
    for c, country in enumerate(data.countries):
        events = consecutive_events(result.electricity_unserved_mwh[c], country, data.hours)
        backup = float(result.backup_generation_mwh[c].sum())
        e_short = float(result.electricity_unserved_mwh[c].sum())
        h_short = float(result.hydrogen_unserved_mwh[c].sum())
        cost = (
            backup * config.economic.backup_eur_per_mwh
            + e_short * config.economic.unserved_electricity_eur_per_mwh
            + h_short * config.economic.unserved_hydrogen_eur_per_mwh
            + float(e_export[c].sum()) * config.economic.electricity_transfer_eur_per_mwh
            + float(h_export[c].sum()) * config.economic.hydrogen_transfer_eur_per_mwh
        )
        answer.append(CountrySummary(
            country=country,
            mode=result.mode,
            hours=result.n_hours,
            base_electricity_demand_mwh=float(data.demand_mwh[c].sum()),
            electrolysis_electricity_mwh=float(result.electrolyser_power_mwh[c].sum()),
            hydrogen_demand_mwh=float(data.hydrogen_demand_mwh[c].sum()),
            hydrogen_production_mwh=float(result.hydrogen_produced_mwh[c].sum()),
            hydrogen_unserved_mwh=h_short,
            renewable_generation_mwh=float(data.renewable_generation_mwh[c].sum()),
            renewable_curtailment_mwh=float(result.renewable_curtailment_mwh[c].sum()),
            backup_generation_mwh=backup,
            electricity_unserved_mwh=e_short,
            unserved_hours=int(np.count_nonzero(result.electricity_unserved_mwh[c] > 1e-6)),
            largest_shortage_event_hours=max((e.duration_hours for e in events), default=0),
            shortage_event_count=len(events),
            peak_unserved_electricity_mw=float(result.electricity_unserved_mwh[c].max()),
            maximum_residual_load_mw=float(residual[c].max()),
            p95_residual_load_mw=float(np.quantile(residual[c], 0.95)),
            max_hydrogen_inventory_mwh=float(result.hydrogen_inventory_end_mwh[c].max()),
            final_hydrogen_inventory_mwh=float(result.hydrogen_inventory_end_mwh[c, -1]),
            electricity_import_mwh_received=float(e_import[c].sum()),
            electricity_export_mwh_sent=float(e_export[c].sum()),
            hydrogen_import_mwh_received=float(h_import[c].sum()),
            hydrogen_export_mwh_sent=float(h_export[c].sum()),
            operating_cost_proxy_eur=float(cost),
        ))
    return answer[0], answer[1]


def aggregate_summary(summaries: Iterable[CountrySummary]) -> dict[str, float | int | str]:
    rows = list(summaries)
    if len(rows) != 2:
        raise ValueError("aggregate requires exactly two countries")
    additive_fields = (
        "base_electricity_demand_mwh", "electrolysis_electricity_mwh",
        "hydrogen_demand_mwh", "hydrogen_production_mwh",
        "hydrogen_unserved_mwh", "renewable_generation_mwh",
        "renewable_curtailment_mwh", "backup_generation_mwh",
        "electricity_unserved_mwh", "unserved_hours",
        "shortage_event_count", "operating_cost_proxy_eur",
    )
    output: dict[str, float | int | str] = {"mode": rows[0].mode, "hours": rows[0].hours}
    for field in additive_fields:
        output[field] = sum(getattr(row, field) for row in rows)
    output["peak_country_shortage_mw"] = max(row.peak_unserved_electricity_mw for row in rows)
    output["longest_country_shortage_hours"] = max(
        row.largest_shortage_event_hours for row in rows
    )
    return output


def compare_summaries(
    fixed: dict[str, float | int | str],
    flexible: dict[str, float | int | str],
) -> dict[str, float]:
    """Positive improvement means fixed case exceeded flexible case."""
    common = (
        "electricity_unserved_mwh", "hydrogen_unserved_mwh",
        "backup_generation_mwh", "renewable_curtailment_mwh",
        "operating_cost_proxy_eur", "peak_country_shortage_mw",
        "longest_country_shortage_hours", "unserved_hours",
    )
    output: dict[str, float] = {}
    for key in common:
        output[f"{key}_reduction"] = float(fixed[key]) - float(flexible[key])
    electricity_baseline = float(fixed["electricity_unserved_mwh"])
    output["electricity_unserved_reduction_percent"] = (
        100.0 * output["electricity_unserved_mwh_reduction"] / electricity_baseline
        if electricity_baseline > 0 else 0.0
    )
    return output


def audit_result(
    data: PreparedData, result: DispatchResult, config: Experiment
) -> dict[str, float | bool]:
    """Independent numerical gate used by commands and tests."""
    eta = config.technology.electrolyser_efficiency
    rating_h = data.hydrogen_storage_capacity_mwh[:, None]
    rating_e = data.electrolyser_capacity_mw[:, None]
    rating_b = data.backup_capacity_mw[:, None]
    checks: dict[str, float | bool] = {
        "max_electricity_balance_error_mwh": float(
            np.max(np.abs(result.electricity_balance_residual_mwh))
        ),
        "max_hydrogen_balance_error_mwh": float(
            np.max(np.abs(result.hydrogen_balance_residual_mwh))
        ),
        "max_conversion_error_mwh": float(
            np.max(np.abs(result.hydrogen_produced_mwh - eta * result.electrolyser_power_mwh))
        ),
        "max_electrolyser_capacity_excess_mw": float(
            np.max(np.maximum(0.0, result.electrolyser_power_mwh - rating_e))
        ),
        "max_backup_capacity_excess_mw": float(
            np.max(np.maximum(0.0, result.backup_generation_mwh - rating_b))
        ),
        "max_storage_capacity_excess_mwh": float(
            np.max(np.maximum(0.0, result.hydrogen_inventory_end_mwh - rating_h))
        ),
        "max_electricity_link_excess_mw": float(max(
            np.max(result.electricity_flow_0_to_1_mwh),
            np.max(result.electricity_flow_1_to_0_mwh),
        ) - config.infrastructure.electricity_link_mw),
        "max_hydrogen_link_excess_mw": float(max(
            np.max(result.hydrogen_flow_0_to_1_mwh),
            np.max(result.hydrogen_flow_1_to_0_mwh),
        ) - config.infrastructure.hydrogen_link_mw_h2),
    }
    checks["passed"] = all(
        value <= 1e-5 for key, value in checks.items()
        if key != "passed" and isinstance(value, float)
    )
    return checks
