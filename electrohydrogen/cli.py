"""Command line interface for audits, reproducible runs, and sensitivities."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from .config import Experiment, read_config, write_config
from .data import assert_all_present, file_inventory, load_data
from .dispatch import compare_policies
from .lp import build_lp, heuristic_vector, write_lp
from .report import export_run
from .window import select_stress_window


def _base_config(args: argparse.Namespace) -> Experiment:
    config = read_config(getattr(args, "config", None))
    updates: dict[str, object] = {}
    for key in ("year", "start_hour", "hours"):
        value = getattr(args, key, None)
        if value is not None:
            updates[key] = value
    infrastructure: dict[str, float] = {}
    technology: dict[str, float] = {}
    if getattr(args, "electricity_link", None) is not None:
        infrastructure["electricity_link_mw"] = args.electricity_link
    if getattr(args, "hydrogen_link", None) is not None:
        infrastructure["hydrogen_link_mw_h2"] = args.hydrogen_link
    if getattr(args, "backup_fraction", None) is not None:
        infrastructure["backup_fraction_of_peak_load"] = args.backup_fraction
    if getattr(args, "renewable_scale", None) is not None:
        infrastructure["renewable_capacity_scale"] = args.renewable_scale
    if getattr(args, "storage_hours", None) is not None:
        technology["hydrogen_storage_hours"] = args.storage_hours
    if getattr(args, "electrolyser_oversize", None) is not None:
        technology["electrolyser_oversize"] = args.electrolyser_oversize
    if infrastructure:
        updates["infrastructure"] = infrastructure
    if technology:
        updates["technology"] = technology
    return config.with_updates(**updates) if updates else config


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, help="optional JSON configuration")
    parser.add_argument("--year", type=int, help="representative year, 2025–2100 by five")
    parser.add_argument("--start-hour", type=int, help="zero-based first model hour")
    parser.add_argument("--hours", type=int, help="number of consecutive hours")
    parser.add_argument("--electricity-link", type=float, help="power exchange rating, MW")
    parser.add_argument("--hydrogen-link", type=float, help="hypothetical H2 link rating, MW_H2")
    parser.add_argument("--backup-fraction", type=float, help="dispatchable MW / peak demand MW")
    parser.add_argument("--renewable-scale", type=float, help="multiplier on calibrated wind+solar MW")
    parser.add_argument("--storage-hours", type=float, help="H2 inventory in mean-demand hours")
    parser.add_argument("--electrolyser-oversize", type=float, help="rating / flat-demand rating")
    parser.add_argument("--stress-window", action="store_true", help="select max fixed-case pre-exchange gap window")


def _selected_config(args: argparse.Namespace) -> Experiment:
    config = _base_config(args)
    if getattr(args, "stress_window", False):
        selection = select_stress_window(config)
        config = config.with_updates(start_hour=selection.start_hour)
        print(
            f"Selected stress window {selection.start_hour}–{selection.end_hour_inclusive}; "
            f"screening score {selection.score_mwh:,.1f} MWh"
        )
    return config


def _command_run(args: argparse.Namespace) -> int:
    config = _selected_config(args)
    data = load_data(config)
    results = compare_policies(data, config)
    output = args.output or Path("results")
    prefix = "" if args.output else f"baseline_{config.year}_h{config.start_hour}_{config.hours}_"
    manifest = export_run(output, data, config, results, prefix=prefix)
    comparison = manifest["comparison"]
    fixed = manifest["summaries"]["fixed"]["system"]
    flexible = manifest["summaries"]["flexible"]["system"]
    print(f"Output: {Path(output).resolve()}")
    print(f"Year {config.year}, hours {config.start_hour}–{config.start_hour+config.hours-1}")
    print(f"Fixed unserved electricity: {fixed['electricity_unserved_mwh']:,.1f} MWh")
    print(f"Flexible unserved electricity: {flexible['electricity_unserved_mwh']:,.1f} MWh")
    print(f"Reduction: {comparison['electricity_unserved_reduction_percent']:.2f}%")
    print("Method: deterministic feasible heuristic; no optimality claim")
    return 0


def _command_audit(args: argparse.Namespace) -> int:
    inventory = file_inventory(args.reference_dir)
    absent = [item for item in inventory if not item["exists"]]
    by_kind: dict[str, int] = {}
    for item in inventory:
        if item["exists"]:
            by_kind[item["kind"]] = by_kind.get(item["kind"], 0) + 1
    print(json.dumps({"present_by_kind": by_kind, "missing": absent}, indent=2, ensure_ascii=False))
    if args.strict:
        assert_all_present(inventory)
    return 1 if absent else 0


def _command_init_config(args: argparse.Namespace) -> int:
    destination = args.output or Path("results/config.json")
    if destination.exists() and not args.force:
        raise FileExistsError(f"{destination} exists; use --force to overwrite")
    write_config(Experiment(), destination)
    print(f"Wrote {destination.resolve()}")
    return 0


def _command_sweep(args: argparse.Namespace) -> int:
    """Run a small, auditable matrix instead of hiding assumptions in code."""
    base = _selected_config(args)
    output = args.output or Path("results")
    prefix = f"sweep_{base.year}_h{base.start_hour}_{base.hours}_"
    output.mkdir(parents=True, exist_ok=True)
    storage_choices = args.storage_values or [0.0, 24.0, 72.0, 168.0]
    pipe_choices = args.hydrogen_values or [0.0, 5000.0]
    rows: list[dict[str, float | int]] = []
    for storage in storage_choices:
        for pipe in pipe_choices:
            config = base.with_updates(
                technology={"hydrogen_storage_hours": storage},
                infrastructure={"hydrogen_link_mw_h2": pipe},
            )
            data = load_data(config)
            results = compare_policies(data, config)
            case_prefix = f"{prefix}storage_{storage:g}_pipe_{pipe:g}_"
            manifest = export_run(output, data, config, results, prefix=case_prefix)
            fixed = manifest["summaries"]["fixed"]["system"]
            flexible = manifest["summaries"]["flexible"]["system"]
            comparison = manifest["comparison"]
            row = {
                "year": config.year,
                "start_hour": config.start_hour,
                "hours": config.hours,
                "storage_hours": storage,
                "hydrogen_link_mw_h2": pipe,
                "electricity_link_mw": config.infrastructure.electricity_link_mw,
                "fixed_unserved_electricity_mwh": fixed["electricity_unserved_mwh"],
                "flexible_unserved_electricity_mwh": flexible["electricity_unserved_mwh"],
                "reduction_percent": comparison["electricity_unserved_reduction_percent"],
                "fixed_unserved_hydrogen_mwh": fixed["hydrogen_unserved_mwh"],
                "flexible_unserved_hydrogen_mwh": flexible["hydrogen_unserved_mwh"],
            }
            rows.append(row)
            print(
                f"H2 storage {storage:g} h, pipe {pipe:g} MW: "
                f"electricity shortage reduction {row['reduction_percent']:.2f}%"
            )
    with (output / f"{prefix}summary.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Sweep output: {output.resolve()}")
    return 0


def _command_export_lp(args: argparse.Namespace) -> int:
    config = _selected_config(args).with_updates(policy={"mode": args.mode})
    data = load_data(config)
    model = build_lp(data, config)
    destination = args.output or Path("results") / f"model_{config.year}_{args.mode}.lp"
    write_lp(model, destination)
    baseline = compare_policies(data, config)[args.mode]
    audit = model.validate_vector(heuristic_vector(model, baseline))
    if not audit["feasible"]:
        raise AssertionError("generated LP disagrees with the verified baseline")
    print(f"LP export: {destination.resolve()}")
    print(f"Variables: {model.n_variables}; equality constraints: {model.n_constraints}")
    print("Baseline vector satisfies the exported LP balances and bounds")
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="electrohydrogen",
        description="Two-country electricity–hydrogen teaching scenario",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="compare fixed and flexible electrolysis")
    _add_common(run)
    run.add_argument("--output", type=Path, help="output directory")
    run.set_defaults(handler=_command_run)
    audit = sub.add_parser("audit-data", help="check reference file availability")
    audit.add_argument("--reference-dir", type=Path)
    audit.add_argument("--strict", action="store_true")
    audit.set_defaults(handler=_command_audit)
    init = sub.add_parser("init-config", help="write a complete editable JSON configuration")
    init.add_argument("--output", type=Path)
    init.add_argument("--force", action="store_true")
    init.set_defaults(handler=_command_init_config)
    sweep = sub.add_parser("sweep", help="vary hydrogen storage and hypothetical pipe")
    _add_common(sweep)
    sweep.add_argument("--output", type=Path)
    sweep.add_argument("--storage-values", type=float, nargs="+")
    sweep.add_argument("--hydrogen-values", type=float, nargs="+")
    sweep.set_defaults(handler=_command_sweep)
    lp = sub.add_parser("export-lp", help="write a solver-neutral LP file for COPT/MindOpt")
    _add_common(lp)
    lp.add_argument("--mode", choices=("fixed", "flexible"), default="flexible")
    lp.add_argument("--output", type=Path)
    lp.set_defaults(handler=_command_export_lp)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ValueError, FileNotFoundError, FileExistsError, AssertionError, TypeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
