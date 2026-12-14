"""Complete model comparisons on the existing campaign and test their robustness."""

import json
from collections import defaultdict
from itertools import chain
from pathlib import Path

from electrohydrogen.config import Experiment
from electrohydrogen.data import load_data
from electrohydrogen.lp import build_lp, solve_with_scipy
from . import dispatch
from .artifacts import artifact, load_years
from .calibration import DEPENDENCE_MODES
from .campaign import (COMPARISONS, ensure_plan, file_sha256, paired_rows,
                       run_case, summarize_groups, write_csv)


MODEL_METHODS = ("median", *DEPENDENCE_MODES)
BASELINES = ("fixed", "persistence", *(f"persistence_{mode}" for mode in DEPENDENCE_MODES))
PAIRS = (("independent", "median"), ("independent", "fixed"),
         ("persistence_joint", "persistence_independent"),
         ("persistence_temporal", "persistence_independent"),
         ("persistence_cross_channel", "persistence_independent"),
         *((mode, f"persistence_{mode}") for mode in DEPENDENCE_MODES),
         *COMPARISONS)
PAIRS = tuple(dict.fromkeys(PAIRS))
CROSS_MODEL_PAIRS = tuple((f"level_{m}", f"single_{m}") for m in MODEL_METHODS)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_case(results, case, config, calibration_year):
    prefix = results / "campaign" / case["key"]
    hourly = artifact(prefix, "hourly.csv")
    summary = artifact(prefix, "summary.json")
    payload = read_json(summary)
    expected = dict(scenarios=config["scenarios"], alpha=config["alpha"], seed=config["seed"],
                    storage_hours=case["storage"], hours=case["hours"], calibration_year=calibration_year,
                    electrolysis_shortfall_cost=case["shortfall_cost"], hydrogen_link_mw=5000.,
                    transfer_shortfall_cost=10., risk=0.1, shared_hours=1, legacy=False)
    period = dict(year=case["year"], start_hour=case["start"], end_hour=case["start"] + case["hours"] - 1)
    if (payload["evaluation"] != period
            or any(payload["args"].get(k) != v for k, v in expected.items())
            or not hourly.is_file()):
        raise ValueError(f"Prior replay does not match its planned settings: {summary}")
    return payload["summary"], hourly


def terminal_recovery(base, actual, case, start_inventory, target, hours, config):
    start = case["start"] + case["hours"]
    segment = actual[start:start + hours]
    if len(segment) != hours:
        raise ValueError(f"Insufficient realized recovery data for {case['key']}")
    data = dispatch.window(base, segment[:, :4], segment[:, 4:])
    lp = build_lp(data, config.with_updates(hours=hours, policy={"mode": "flexible"}),
                  initial_inventory=start_inventory, terminal_inventory=target,
                  electrolysis_shortfall_cost=case["shortfall_cost"])
    solution = solve_with_scipy(lp)
    return dict(recovery_cost_eur=float(lp.objective @ solution),
                recovery_electricity_unserved_mwh=sum(float(x) for name, x in zip(lp.variable_names, solution)
                                                     if name.startswith("shed_electricity_")),
                recovery_hydrogen_unserved_mwh=sum(float(x) for name, x in zip(lp.variable_names, solution)
                                                  if name.startswith("shed_hydrogen_")))


def stability_rows(samples):
    for (model, year, start, storage), deltas in samples.items():
        wins = sum(value < -.01 for _, value in deltas)
        losses = sum(value > .01 for _, value in deltas)
        yield dict(model=model, year=year, start=start, storage=storage, n_seeds=len(deltas),
                   wins=wins, ties=len(deltas) - wins - losses, losses=losses,
                   min_cost_delta_eur=min(value for _, value in deltas),
                   max_cost_delta_eur=max(value for _, value in deltas),
                   ranking_reversed=bool(wins and losses))


def recovery_pairs(rows):
    groups = defaultdict(dict)
    keys = ("model", "kind", "year", "start", "storage")
    for row in rows:
        groups[tuple(row[k] for k in keys)][row["method"]] = row
    for key, group in groups.items():
        for treatment, control in PAIRS:
            left, right = group[treatment], group[control]
            yield {**dict(zip(keys, key)), "treatment": treatment, "control": control,
                   **{f"{name}_delta": left[name] - right[name] for name in (
                       "window_cost_eur", "recovery_cost_eur", "common_inventory_cost_eur",
                       "common_inventory_hydrogen_unserved_mwh")}}


def run_extension(settings, results=Path("results"), data=Path("data")):
    previous = results / "campaign"
    source_plan = previous / "plan.json"
    if not (previous / "COMPLETED").exists():
        raise ValueError("Complete the original campaign before running the extension")
    prior = read_json(source_plan)
    config = prior["config"]
    if (config["model"], config["comparison_model"]) != ("single_level", "single"):
        raise ValueError("The extension expects single_level and single in the source campaign")
    extra_seeds = settings["extra_seeds"]
    recovery_hours = settings["recovery_hours"]
    if (recovery_hours < 1 or not extra_seeds or min(extra_seeds) < 0
            or len(set([config["seed"], *extra_seeds])) != 1 + len(extra_seeds)):
        raise ValueError("Recovery hours and distinct additional scenario seeds are required")
    for name, fingerprint in prior["inputs_sha256"].items():
        if file_sha256(results / name) != fingerprint:
            raise ValueError(f"Campaign forecast input no longer matches: {name}")
    core = [case for case in prior["cases"] if case["design"] == "main"]
    prior_single = {(case["year"], case["start"], case["storage"]): case
                    for case in prior["cases"] if case["design"] == "comparison_model"}
    valuation = config["inventory_values"]
    calibration_year = prior["calibration_year"]
    storage = max(config["storage_hours"])
    core_sources = {case["key"]: source_case(results, case, config, calibration_year)
                    for case in chain(core, prior_single.values())}
    output = results / "extension"
    output.mkdir(exist_ok=True)
    ensure_plan(output / "plan.json", dict(
        settings=settings, campaign_plan_sha256=file_sha256(source_plan),
        summary_sha256={key: file_sha256(previous / f"{key}_summary.json") for key in core_sources},
        recovery="Common flexible LP with realized continuation and identical terminal inventory.",
        seed_selection="Higher storage only, all low-wind weeks and one fixed ordinary start per year."))
    if (output / "COMPLETED").is_file():
        print("Extension already completed", flush=True)
        return

    system = Experiment(year=calibration_year).with_updates(
        technology={"hydrogen_storage_hours": storage}, infrastructure={"hydrogen_link_mw_h2": 5000.})
    base = load_data(system, data)
    target = base.hydrogen_storage_capacity_mwh * system.technology.hydrogen_storage_initial_fraction
    cache = results / "prepared.npz"
    years = sorted({case["year"] for case in core})
    actual = dict(zip(years, load_years(cache, years)))
    outcomes, pairs, recovery, seed_pairs = [], [], [], []
    samples = defaultdict(list)

    def replay(case, key, methods, seed=None):
        prefix = output / key
        run_config = config if seed is None else {**config, "seed": seed}
        payload = run_case(prefix, case, run_config, results, data, calibration_year, methods)
        return payload["summary"], artifact(prefix, "hourly.csv")

    for case in core:
        key = case["key"]
        previous_level, level_csv = core_sources[key]
        missing_persistence = tuple(m for m in BASELINES if m not in previous_level)
        new_base, base_csv = replay(case, f"baseline_{key}", missing_persistence) if missing_persistence else ({}, level_csv)
        baseline = {m: (previous_level[m], level_csv) if m in previous_level else (new_base[m], base_csv)
                    for m in BASELINES}
        match = (case["year"], case["start"], case["storage"])
        if match in prior_single:
            single, single_csv = core_sources[prior_single[match]["key"]]
        else:
            single, single_csv = replay(dict(case, model="single"), f"single_{key}", MODEL_METHODS)
        model_data = {"single_level": (previous_level, level_csv), "single": (single, single_csv)}
        cross_model = {name: {} for name in ("single_level", "single")}
        recovery_cache = {}
        for model, (raw, hourly) in model_data.items():
            methods = {m: (raw[m], hourly) for m in MODEL_METHODS}
            methods.update(baseline)
            complete = {m: pair[0] for m, pair in methods.items()}
            by_model = dict(case, model=model)
            pairs.extend(paired_rows(by_model, complete, valuation, PAIRS))
            cross_model[model] = complete
            for method, (summary, source) in methods.items():
                outcomes.append({**by_model, "method": method, "hourly_source": source.relative_to(results).as_posix(),
                                 **{k: v for k, v in summary.items() if not isinstance(v, list)},
                                 "end_inventory_de_mwh_h2": summary["final_inventory_mwh"][0],
                                 "end_inventory_no_mwh_h2": summary["final_inventory_mwh"][1]})
                if case["storage"] == storage:
                    start_inventory = tuple(summary["final_inventory_mwh"])
                    if start_inventory not in recovery_cache:
                        recovery_cache[start_inventory] = terminal_recovery(
                            base, actual[case["year"]], case, start_inventory, target, recovery_hours, system)
                    restored = recovery_cache[start_inventory]
                    recovery.append({**by_model, "method": method, "window_cost_eur": summary["cost_eur"],
                                     **restored, "common_inventory_cost_eur": summary["cost_eur"] + restored["recovery_cost_eur"],
                                     "common_inventory_hydrogen_unserved_mwh": summary["hydrogen_unserved_mwh"] + restored["recovery_hydrogen_unserved_mwh"],
                                     "target_inventory_de_mwh_h2": target[0], "target_inventory_no_mwh_h2": target[1]})
            if case["storage"] == storage and (case["kind"] == "low_wind" or case["start"] == settings["seed_ordinary_start"]):
                sample_key = (model, case["year"], case["start"], case["storage"])
                for seed in [config["seed"], *extra_seeds]:
                    methods = ("joint", "independent")
                    evaluation = complete
                    if seed != config["seed"]:
                        evaluation, _ = replay(by_model, f"seed{seed}_{model}_{key}", methods, seed)
                    seed_case = dict(by_model, design=f"seed{seed}", seed=seed)
                    seed_pairs.extend(paired_rows(seed_case, evaluation, valuation, (methods,)))
                    samples[sample_key].append((seed, evaluation["joint"]["cost_eur"] - evaluation["independent"]["cost_eur"]))
        direct = {f"{prefix}_{m}": cross_model[model][m] for prefix, model in
                  (("level", "single_level"), ("single", "single")) for m in MODEL_METHODS}
        pairs.extend(paired_rows(dict(case, design="model_comparison", model="level_vs_single"),
                                 direct, valuation, CROSS_MODEL_PAIRS))
    write_csv(output / "outcomes.csv", outcomes)
    write_csv(output / "paired_deltas.csv", pairs)
    write_csv(output / "paired_overview.csv", list(summarize_groups(pairs)))
    write_csv(output / "seed_deltas.csv", seed_pairs)
    write_csv(output / "seed_stability.csv", list(stability_rows(samples)))
    write_csv(output / "common_inventory.csv", recovery)
    write_csv(output / "common_inventory_pairs.csv", list(recovery_pairs(recovery)))
    (output / "COMPLETED").write_text("success\n", encoding="utf-8")


if __name__ == "__main__":
    run_extension(read_json(Path("configs/extension.json")))
