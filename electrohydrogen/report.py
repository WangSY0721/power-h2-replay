"""Stable CSV, JSON, Markdown, and SVG outputs for reproducible review."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .config import Experiment, write_config
from .data import PreparedData
from .dispatch import DispatchResult
from .metrics import (
    aggregate_summary, audit_result, compare_summaries,
    consecutive_events, country_summaries,
)


def _write_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def hourly_rows(
    data: PreparedData, result: DispatchResult, config: Experiment
) -> tuple[list[str], list[list[object]]]:
    header = [
        "year", "model_hour", "country", "mode", "base_electricity_demand_mwh",
        "solar_generation_mwh", "wind_generation_mwh", "electrolyser_power_mwh",
        "hydrogen_demand_mwh", "hydrogen_produced_mwh", "hydrogen_inventory_start_mwh",
        "hydrogen_inventory_end_mwh", "hydrogen_unserved_mwh",
        "backup_generation_mwh", "electricity_unserved_mwh",
        "renewable_curtailment_mwh", "electricity_export_mwh",
        "electricity_import_received_mwh", "hydrogen_export_mwh",
        "hydrogen_import_received_mwh", "electricity_balance_error_mwh",
        "hydrogen_balance_error_mwh",
    ]
    rows: list[list[object]] = []
    for t, absolute_hour in enumerate(result.hours):
        for c, country in enumerate(data.countries):
            e_export = (
                result.electricity_flow_0_to_1_mwh[t] if c == 0
                else result.electricity_flow_1_to_0_mwh[t]
            )
            e_import_sent = (
                result.electricity_flow_1_to_0_mwh[t] if c == 0
                else result.electricity_flow_0_to_1_mwh[t]
            )
            h_export = (
                result.hydrogen_flow_0_to_1_mwh[t] if c == 0
                else result.hydrogen_flow_1_to_0_mwh[t]
            )
            h_import_sent = (
                result.hydrogen_flow_1_to_0_mwh[t] if c == 0
                else result.hydrogen_flow_0_to_1_mwh[t]
            )
            rows.append([
                data.year, int(absolute_hour), country, result.mode,
                float(data.demand_mwh[c, t]),
                float(data.solar_generation_mwh[c, t]),
                float(data.wind_generation_mwh[c, t]),
                float(result.electrolyser_power_mwh[c, t]),
                float(data.hydrogen_demand_mwh[c, t]),
                float(result.hydrogen_produced_mwh[c, t]),
                float(result.hydrogen_inventory_start_mwh[c, t]),
                float(result.hydrogen_inventory_end_mwh[c, t]),
                float(result.hydrogen_unserved_mwh[c, t]),
                float(result.backup_generation_mwh[c, t]),
                float(result.electricity_unserved_mwh[c, t]),
                float(result.renewable_curtailment_mwh[c, t]),
                float(e_export),
                float(e_import_sent * config.infrastructure.electricity_link_efficiency),
                float(h_export),
                float(h_import_sent * config.infrastructure.hydrogen_link_efficiency),
                float(result.electricity_balance_residual_mwh[c, t]),
                float(result.hydrogen_balance_residual_mwh[c, t]),
            ])
    return header, rows


def _line_path(values: np.ndarray, width: int, height: int, maximum: float) -> str:
    if values.size == 0:
        return ""
    dx = width / max(1, values.size - 1)
    points = []
    for index, value in enumerate(values):
        x = index * dx
        y = height - max(0.0, float(value)) * height / maximum
        points.append(f"{x:.2f},{y:.2f}")
    return " ".join(points)


def write_svg_chart(
    path: Path, data: PreparedData, results: dict[str, DispatchResult]
) -> None:
    """Plot 2-country hourly unserved load without a plotting dependency."""
    fixed = results["fixed"].electricity_unserved_mwh.sum(axis=0)
    flexible = results["flexible"].electricity_unserved_mwh.sum(axis=0)
    maximum = max(1.0, float(fixed.max()), float(flexible.max())) * 1.05
    width, height = 1000, 340
    left, top = 80, 70
    fixed_points = _line_path(fixed, width, height, maximum)
    flexible_points = _line_path(flexible, width, height, maximum)
    title = escape(f"Germany + Norway modeled electricity shortage, {data.year}")
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="510" viewBox="0 0 1160 510">
<rect width="1160" height="510" fill="white"/>
<text x="80" y="34" font-family="Arial,sans-serif" font-size="22" fill="#202124">{title}</text>
<text x="80" y="55" font-family="Arial,sans-serif" font-size="12" fill="#555">Scenario result, not observed blackout; sum of two countries</text>
<g transform="translate({left},{top})">
<line x1="0" y1="{height}" x2="{width}" y2="{height}" stroke="#555"/>
<line x1="0" y1="0" x2="0" y2="{height}" stroke="#555"/>
<line x1="0" y1="{height/2}" x2="{width}" y2="{height/2}" stroke="#ddd" stroke-dasharray="4 4"/>
<polyline fill="none" stroke="#c4522b" stroke-width="2" points="{fixed_points}"/>
<polyline fill="none" stroke="#12689d" stroke-width="2" points="{flexible_points}"/>
<text x="-10" y="3" text-anchor="end" font-family="Arial,sans-serif" font-size="12">{maximum:.0f}</text>
<text x="-10" y="{height+3}" text-anchor="end" font-family="Arial,sans-serif" font-size="12">0</text>
<text x="0" y="{height+22}" font-family="Arial,sans-serif" font-size="12">hour {int(data.hours[0])}</text>
<text x="{width}" y="{height+22}" text-anchor="end" font-family="Arial,sans-serif" font-size="12">hour {int(data.hours[-1])}</text>
</g>
<text x="25" y="240" transform="rotate(-90 25 240)" font-family="Arial,sans-serif" font-size="13">Unserved electricity (MW)</text>
<line x1="80" y1="470" x2="112" y2="470" stroke="#c4522b" stroke-width="3"/>
<text x="120" y="475" font-family="Arial,sans-serif" font-size="13">Fixed electrolysis</text>
<line x1="310" y1="470" x2="342" y2="470" stroke="#12689d" stroke-width="3"/>
<text x="350" y="475" font-family="Arial,sans-serif" font-size="13">Flexible electrolysis</text>
</svg>'''
    path.write_text(svg, encoding="utf-8")


def export_run(
    output_dir: str | Path,
    data: PreparedData,
    config: Experiment,
    results: dict[str, DispatchResult],
    *,
    prefix: str = "",
) -> dict[str, object]:
    """Export every input assumption, source hash, hourly output, and gate."""
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    write_config(config, destination / f"{prefix}resolved_config.json")
    summaries: dict[str, dict[str, object]] = {}
    all_events: list[list[object]] = []
    audit: dict[str, dict[str, float | bool]] = {}
    for name in ("fixed", "flexible"):
        result = results[name]
        result.assert_balanced()
        header, rows = hourly_rows(data, result, config)
        _write_csv(destination / f"{prefix}{name}_hourly.csv", header, rows)
        countries = country_summaries(data, result, config)
        summaries[name] = {
            "countries": [row.to_dict() for row in countries],
            "system": aggregate_summary(countries),
        }
        audit[name] = audit_result(data, result, config)
        if not audit[name]["passed"]:
            raise AssertionError(f"{name} scenario failed numerical audit")
        for c, country in enumerate(data.countries):
            events = consecutive_events(
                result.electricity_unserved_mwh[c], country, data.hours
            )
            for event in events:
                all_events.append([name, *event.to_dict().values()])
    event_header = [
        "mode", "country", "first_model_hour", "last_model_hour",
        "duration_hours", "total_unserved_mwh", "peak_unserved_mw",
        "mean_unserved_mw",
    ]
    _write_csv(destination / f"{prefix}shortage_events.csv", event_header, all_events)
    comparison = compare_summaries(
        summaries["fixed"]["system"], summaries["flexible"]["system"]
    )
    manifest: dict[str, object] = {
        "interpretation": "stylized scenario, not an observed or forecast blackout",
        "algorithm": "deterministic feasible heuristic; no optimality claim",
        "source_files": [item.to_dict() for item in data.sources],
        "capacity_calibration": {
            country: {
                "solar_mw": float(data.solar_capacity_mw[c]),
                "wind_mw": float(data.wind_capacity_mw[c]),
                "backup_mw": float(data.backup_capacity_mw[c]),
                "electrolyser_mw": float(data.electrolyser_capacity_mw[c]),
                "hydrogen_storage_mwh": float(data.hydrogen_storage_capacity_mwh[c]),
                "annual_electricity_demand_mwh": float(data.annual_electricity_demand_mwh[c]),
                "annual_hydrogen_demand_mwh": float(data.annual_hydrogen_demand_mwh[c]),
                "source_solar_generation_share": float(data.source_solar_share[c]),
                "source_wind_generation_share": float(data.source_wind_share[c]),
            }
            for c, country in enumerate(data.countries)
        },
        "summaries": summaries,
        "comparison": comparison,
        "audit": audit,
    }
    _write_json(destination / f"{prefix}results.json", manifest)
    write_svg_chart(destination / f"{prefix}shortage_comparison.svg", data, results)
    _write_markdown(destination / f"{prefix}report.md", data, config, manifest, prefix)
    return manifest


def _write_markdown(path: Path, data: PreparedData, config: Experiment, report: dict, prefix: str) -> None:
    fixed = report["summaries"]["fixed"]["system"]
    flexible = report["summaries"]["flexible"]["system"]
    comparison = report["comparison"]
    lines = [
        f"# Germany–Norway electricity and hydrogen demo, {data.year}", "",
        "This is a teaching scenario. Modelled unserved demand is not an observed blackout.",
        "The dispatch is a feasible heuristic, not a cost optimum.", "",
        "## Window and assumptions", "",
        f"- Hours: {int(data.hours[0])}–{int(data.hours[-1])} ({data.n_hours} hours)",
        f"- Hydrogen demand: annual workbook values divided uniformly by 8760",
        f"- Electrolyser efficiency: {config.technology.electrolyser_efficiency:.4f}",
        f"- H2 storage: {config.technology.hydrogen_storage_hours:g} hours of average H2 demand",
        f"- Electricity link: {config.infrastructure.electricity_link_mw:g} MW",
        f"- Hypothetical hydrogen link: {config.infrastructure.hydrogen_link_mw_h2:g} MW_H2",
        "- Wind and solar capacities: calibrated from annual generation shares and capacity factors",
        "- Dispatchable backup: an explicit illustrative fraction of each country's peak load",
        "- H2 storage starts and ends at the same level in both policies", "",
        "## System comparison", "",
        "| Indicator | Fixed | Flexible |", "|---|---:|---:|",
        f"| Unserved electricity (MWh) | {fixed['electricity_unserved_mwh']:,.0f} | {flexible['electricity_unserved_mwh']:,.0f} |",
        f"| Unserved H2 (MWh_H2) | {fixed['hydrogen_unserved_mwh']:,.0f} | {flexible['hydrogen_unserved_mwh']:,.0f} |",
        f"| Backup generation (MWh) | {fixed['backup_generation_mwh']:,.0f} | {flexible['backup_generation_mwh']:,.0f} |",
        f"| Renewable curtailment (MWh) | {fixed['renewable_curtailment_mwh']:,.0f} | {flexible['renewable_curtailment_mwh']:,.0f} |",
        f"| Longest country shortage (h) | {fixed['longest_country_shortage_hours']} | {flexible['longest_country_shortage_hours']} |",
        "",
        f"Unserved electricity reduction: {comparison['electricity_unserved_reduction_percent']:.2f}%.",
        "A negative reduction would mean the flexible policy performed worse.", "",
        f"![Shortage comparison]({prefix}shortage_comparison.svg)", "",
        "## Interpretation limits", "",
        "- The course inputs are representative-year projections, without documented scenario metadata.",
        "- Annual H2 demand has no measured hourly profile; a uniform profile is assumed.",
        "- Cross-border H2 capacity is a hypothetical scenario, not existing infrastructure.",
        "- Hydropower is not dispatched because hourly inflows and storage constraints are absent.",
        "- Flexible scheduling sees the complete weather and demand block in advance.",
        "- A short window cannot use hydrogen inventories outside its boundaries.",
        "- The supplied Norway supply mix should not be treated as a validated real-world mix.",
        "- Changing the dispatchable backup or renewable calibration changes shortage levels.",
        "- Operating cost is a proxy using user-visible penalties, not a calibrated system cost.",
        "", f"See `{prefix}results.json` for source hashes, configuration, country summaries, and audits.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
