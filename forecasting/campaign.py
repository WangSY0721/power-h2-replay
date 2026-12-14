"""Run planned paired dispatch comparisons and summarize their window-level results."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from . import dispatch
from .artifacts import artifact, load_years, read_artifact


CORE_METHODS = ("fixed", "persistence", "median", "independent", "temporal",
                "cross_channel", "joint", "persistence_joint")
SENSITIVITY_METHODS = ("fixed", "independent", "temporal", "joint")
COMPARISONS = (("joint", "independent"), ("temporal", "independent"),
               ("cross_channel", "independent"), ("joint", "median"),
               ("joint", "fixed"), ("joint", "persistence_joint"),
               ("persistence_joint", "persistence"))


def choose_windows(test, cache, config):
    hours = config["hours"]
    starts = sorted(config["ordinary_starts"])
    if hours < 1 or not starts or any(b - a < hours for a, b in zip(starts, starts[1:])):
        raise ValueError("Ordinary windows must be positive, nonempty and nonoverlapping")
    years = test["years"].tolist()
    result = []
    for series, actual in enumerate(load_years(cache, years)):
        year = years[series]
        origins = test["origin"][test["series"] == series]
        for start in starts:
            dispatch.select_window(test, year, start, hours)
            result.append(dict(year=year, start=start, hours=hours, kind="ordinary"))
        # Evaluate calendar-aligned weeks, using actual wind only to label a
        # retrospective stress case. It is never made available to the policy.
        wind = actual[:, 2:4].mean(axis=1)
        origin_set = set(origins.tolist())
        candidates = [start for start in range(0, len(actual) - hours + 1, hours)
                      if start >= 24 and all(t in origin_set for t in range(start, start + hours))
                      and all(start + hours <= other or start >= other + hours for other in starts)]
        if not candidates:
            raise ValueError(f"No nonoverlapping complete stress window for {year}")
        stress = min(candidates, key=lambda start: wind[start:start + hours].mean())
        result.append(dict(year=year, start=stress, hours=hours, kind="low_wind",
                           mean_wind_cf=float(wind[stress:stress + hours].mean())))
    return result


def planned_cases(windows, config):
    cases = []
    storage = config["storage_hours"]
    if not storage or len(set(storage)) != len(storage) or min(storage) < 0:
        raise ValueError("Storage capacities must be unique and nonnegative")
    for window in windows:
        variants = [(config["model"], "main", h, config["shortfall_cost"]) for h in storage]
        if window["kind"] == "low_wind":
            variants.append((config["model"], "lower_penalty", max(storage),
                             config["sensitivity_shortfall_cost"]))
            if config["comparison_model"]:
                variants.append((config["comparison_model"], "comparison_model", max(storage),
                                 config["shortfall_cost"]))
        for model, design, hours, shortfall_cost in variants:
            key = f"{design}_{model}_{window['year']}_start{window['start']}_storage{hours:g}"
            cases.append(dict(window, model=model, design=design, storage=hours,
                              shortfall_cost=shortfall_cost, key=key))
    return cases


def paired_rows(case, summaries, inventory_values, comparisons=COMPARISONS):
    for treatment, control in comparisons:
        if treatment not in summaries or control not in summaries:
            continue
        left, right = summaries[treatment], summaries[control]
        cost_delta = left["cost_eur"] - right["cost_eur"]
        inventory_delta = sum(left["inventory_change_mwh"]) - sum(right["inventory_change_mwh"])
        for value in inventory_values:
            yield {**case, "treatment": treatment, "control": control, "inventory_value": value,
                   "cost_delta_eur": cost_delta, "inventory_delta_mwh_h2": inventory_delta,
                   "adjusted_cost_delta_eur": cost_delta - value * inventory_delta,
                   **{f"{name}_delta": left[name] - right[name] for name in (
                       "backup_cost_eur", "electricity_unserved_mwh", "hydrogen_unserved_mwh",
                       "electrolysis_shortfall_mwh", "electrolysis_shortfall_cost_eur")}}


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            columns = list(dict.fromkeys(key for row in rows for key in row))
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)


def summarize_groups(rows):
    groups = {}
    keys = ("design", "model", "kind", "storage", "treatment", "control", "inventory_value")
    for row in rows:
        key = tuple(row[name] for name in keys)
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        deltas = [row["adjusted_cost_delta_eur"] for row in group]
        yield {**dict(zip(keys, key)), "n_windows": len(group),
               "wins": sum(delta < -0.01 for delta in deltas),
               "ties": sum(abs(delta) <= 0.01 for delta in deltas),
               "losses": sum(delta > 0.01 for delta in deltas),
               "median_adjusted_cost_delta_eur": median(deltas),
               "median_hydrogen_unserved_delta_mwh": median(
                   row["hydrogen_unserved_mwh_delta"] for row in group),
               "median_plan_shortfall_delta_mwh": median(
                   row["electrolysis_shortfall_mwh_delta"] for row in group)}


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_plan(path, plan):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError(f"Existing results use a different plan or input: {path}")
    else:
        pending = path.with_suffix(".pending")
        pending.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        pending.replace(path)


def run_case(prefix, case, config, results, data, calibration_year, methods):
    summary = artifact(prefix, "summary.json")
    hourly = artifact(prefix, "hourly.csv")
    if not (summary.exists() and hourly.exists()):
        print(f"Replay: {prefix.name}", flush=True)
        with TemporaryDirectory(dir=prefix.parent) as temp:
            staged = Path(temp) / prefix.name
            dispatch.main([
                "--run", str(results / case["model"]), "--cache", str(results / "prepared.npz"),
                "--data", str(data), "--calibration-year", str(calibration_year),
                "--test-year", str(case["year"]), "--start-hour", str(case["start"]),
                "--hours", str(case["hours"]), "--storage-hours", str(case["storage"]),
                "--scenarios", str(config["scenarios"]), "--alpha", str(config["alpha"]),
                "--seed", str(config["seed"]), "--electrolysis-shortfall-cost",
                str(case["shortfall_cost"]), "--output", str(staged), "--methods", *methods,
            ])
            staged_summary = artifact(staged, "summary.json")
            payload = json.loads(staged_summary.read_text(encoding="utf-8"))
            payload["args"]["output"] = str(prefix)
            staged_summary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            artifact(staged, "hourly.csv").replace(hourly)
            staged_summary.replace(summary)
    payload = json.loads(summary.read_text(encoding="utf-8"))
    if set(payload["summary"]) != set(methods):
        raise ValueError(f"Unexpected method set in {summary}")
    return payload


def run_campaign(config, results=Path("results"), data=Path("data"), calibration_year=2050):
    cache = results / "prepared.npz"
    output = results / "campaign"
    if not config["inventory_values"]:
        raise ValueError("At least one inventory valuation is required")
    paths = [cache]
    for model in filter(None, [config["model"], config["comparison_model"]]):
        paths.extend(read_artifact(results / model, name) for name in
                     ("results.json", "val_forecasts.npz", "test_forecasts.npz"))
    with np.load(read_artifact(results / config["model"], "test_forecasts.npz")) as archive:
        windows = choose_windows(archive, cache, config)
    cases = planned_cases(windows, config)
    # Fingerprints make a resumed run refuse to mix outputs across input changes.
    fingerprints = {path.name: file_sha256(path) for path in paths}
    plan = dict(config=config, calibration_year=calibration_year, inputs_sha256=fingerprints,
                selection="Fixed calendar weeks plus lowest mean two-region wind CF among nonoverlapping complete weeks in each year.",
                cases=cases)
    output.mkdir(parents=True, exist_ok=True)
    ensure_plan(output / "plan.json", plan)
    rows = []
    for case in cases:
        prefix = output / case["key"]
        methods = SENSITIVITY_METHODS if case["design"] == "lower_penalty" else CORE_METHODS
        payload = run_case(prefix, case, config, results, data, calibration_year, methods)
        rows.extend(paired_rows(case, payload["summary"], config["inventory_values"]))
    write_csv(output / "paired_deltas.csv", rows)
    write_csv(output / "paired_overview.csv", list(summarize_groups(rows)))
    (output / "COMPLETED").write_text("success\n", encoding="utf-8")


if __name__ == "__main__":
    run_campaign(json.loads(Path("configs/campaign.json").read_text(encoding="utf-8")))
