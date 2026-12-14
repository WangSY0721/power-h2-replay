"""Risk-aware rolling dispatch and out-of-sample electricity/H2 replay."""
import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import block_diag, coo_matrix, hstack, vstack
from electrohydrogen.config import Experiment
from electrohydrogen.data import load_data
from electrohydrogen.lp import build_lp
from .artifacts import artifact, load_years, read_artifact
from .calibration import DEPENDENCE_MODES, ResidualCalibration, forecast_location_scale


POINT_METHODS = ("fixed", "persistence", "median")
SCENARIO_METHODS = DEPENDENCE_MODES + tuple(f"persistence_{mode}" for mode in DEPENDENCE_MODES)


def matrix(model):
    return coo_matrix((model.coefficients, (model.row_index, model.column_index)),
                      shape=(model.n_constraints, model.n_variables)).tocsr()


def first_stage(models, risk=0.0, alpha=0.95, shared_hours=1):
    if risk < 0 or not 0 < alpha < 1:
        raise ValueError('Invalid risk parameters')
    count, width = len(models), models[0].n_variables
    names = models[0].variable_names
    electrolysis = 'planned_electrolysis_' if 'planned_electrolysis_c0_t0' in names else 'electrolysis_'
    decisions = [i for i, name in enumerate(names)
                 if name.startswith((electrolysis, 'hydrogen_0_', 'hydrogen_1_'))
                 and int(name.rsplit('_t', 1)[-1]) < shared_hours]
    rows, cols, values = [], [], []
    for s in range(1, count):
        for i in decisions:
            r = len(rows)//2
            rows.extend([r, r]); cols.extend([i, s*width+i]); values.extend([1., -1.])
    shared = coo_matrix((values, (rows, cols)), shape=((count-1)*len(decisions), count*width)).tocsr()
    eq = vstack([block_diag([matrix(m) for m in models]), shared], format='csr')
    rhs = np.concatenate([*[m.rhs for m in models], np.zeros(shared.shape[0])])
    costs = np.concatenate([m.objective/count for m in models])
    bounds = [(float(lo), float(hi)) for m in models for lo, hi in zip(m.lower_bounds, m.upper_bounds)]
    ub, ub_rhs = None, None
    if risk > 0:
        eq = hstack([eq, coo_matrix((eq.shape[0], count+1))], format='csr')
        costs = np.r_[costs, risk, np.full(count, risk/(count*(1-alpha)))]
        bounds.extend([(None, None)] + [(0, None)]*count)
        r, c, v = [], [], []
        for s, model in enumerate(models):
            for i in np.flatnonzero(model.objective):
                r.append(s); c.append(s*width+i); v.append(model.objective[i])
            r.extend([s, s]); c.extend([count*width, count*width+1+s]); v.extend([-1., -1.])
        ub = coo_matrix((v, (r, c)), shape=(count, len(costs))).tocsr()
        ub_rhs = np.zeros(count)
    result = linprog(costs, A_eq=eq, b_eq=rhs, A_ub=ub, b_ub=ub_rhs, bounds=bounds, method='highs')
    if not result.success:
        raise RuntimeError(result.message)
    if np.max(np.abs(eq @ result.x-rhs)) > 1e-4:
        raise AssertionError('Scenario LP balance failure')
    return {names[i]: float(result.x[i]) for i in decisions if names[i].endswith('_t0')}


def scenarios(pred, residuals, quantiles, count, rng, independent=False):
    """Validation-only standardized residual trajectory bootstrap, not exact copula calibration."""
    median = list(quantiles).index(0.5)
    spread = np.maximum(pred[..., -1]-pred[..., 0], 0.02)
    if independent:
        idx = rng.integers(len(residuals), size=(count, *spread.shape))
        h, c = np.indices(spread.shape)
        errors = residuals[idx, h[None], c[None]]
    else:
        errors = residuals[rng.integers(len(residuals), size=count)]
    return np.clip(pred[None, ..., median] + spread[None]*errors, 0, 1)


def window(base, cf, demand):
    n = len(cf)
    return replace(base, hours=np.arange(n), start_hour=0,
                   solar_cf=cf[:, :2].T, wind_cf=cf[:, 2:].T,
                   solar_generation_mwh=cf[:, :2].T*base.solar_capacity_mw[:, None],
                   wind_generation_mwh=cf[:, 2:].T*base.wind_capacity_mw[:, None],
                   demand_mwh=demand.T,
                   hydrogen_demand_mwh=np.repeat(base.hydrogen_demand_mwh[:, :1], n, axis=1))


def select_window(test, year, start, hours):
    if year not in test['years']:
        raise ValueError(f'Test year {year} is absent from the forecast archive')
    series = test['years'].tolist().index(year)
    indices = np.flatnonzero(test['series'] == series)
    if not len(indices) or hours < 1:
        raise ValueError('A positive evaluation window with available forecasts is required')
    origins = test['origin'][indices]
    if start is None:
        start = int(origins[0])
    selected = indices[(origins >= start) & (origins < start + hours)]
    if start < 24 or not np.array_equal(test['origin'][selected], np.arange(start, start + hours)):
        raise ValueError(f'Contiguous hourly forecasts required for {year} at hours {start}–{start+hours-1}')
    return selected


def check_forecast_truth(cache, archive):
    horizon = archive['truth'].shape[1]
    years = archive['years'].tolist()
    for series, actual in enumerate(load_years(cache, years)):
        mask = archive['series'] == series
        indices = archive['origin'][mask, None] + np.arange(horizon)
        if (np.any(indices < 0) or np.any(indices >= len(actual))
                or not np.allclose(actual[indices, :4], archive['truth'][mask], rtol=1e-6, atol=1e-7)):
            raise ValueError(f'Forecast truth does not match cached series for {years[series]}')


def execute_hour(data, config, inventory, action, shortfall_cost, transfer_shortfall_cost=10.):
    execution = build_lp(data, config, initial_inventory=inventory, cyclic=False,
                         electrolysis_shortfall_cost=shortfall_cost)
    transfer_penalty_offset = 0.
    for name, value in action.items():
        i = execution.variable_names.index(name)
        value = np.clip(value, execution.lower_bounds[i], execution.upper_bounds[i])
        execution.upper_bounds[i] = value
        if shortfall_cost is None or name.startswith('planned_electrolysis_'):
            execution.lower_bounds[i] = value
        else:
            execution.objective[i] -= transfer_shortfall_cost
            transfer_penalty_offset += value * transfer_shortfall_cost
    solved = linprog(execution.objective, A_eq=matrix(execution), b_eq=execution.rhs,
                     bounds=list(zip(execution.lower_bounds, execution.upper_bounds)), method='highs')
    if not solved.success:
        raise RuntimeError(solved.message)
    if not execution.validate_vector(solved.x)['feasible']:
        raise AssertionError('Realized electricity/H2 balance failed')
    cost = execution.objective @ solved.x + transfer_penalty_offset
    return dict(zip(execution.variable_names, solved.x)), float(cost)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--cache', default='results/prepared.npz')
    p.add_argument('--data', default='data')
    p.add_argument('--hours', type=int, default=168)
    p.add_argument('--scenarios', type=int, default=12)
    p.add_argument('--risk', type=float, default=0.1)
    p.add_argument('--alpha', type=float, default=0.95)
    p.add_argument('--storage-hours', type=float, default=72)
    p.add_argument('--hydrogen-link-mw', type=float, default=5000.)
    p.add_argument('--inventory-value', type=float, default=0., help='EUR per MWh_H2 of ending inventory change')
    p.add_argument('--electrolysis-shortfall-cost', type=float, default=1000., help='EUR per MWh of unfulfilled electrolysis plan')
    p.add_argument('--transfer-shortfall-cost', type=float, default=10., help='EUR per MWh_H2 of unfulfilled transfer plan during replay')
    p.add_argument('--calibration-year', type=int, default=2050)
    p.add_argument('--test-year', type=int)
    p.add_argument('--start-hour', type=int, help='Zero-based first evaluation hour in the test year')
    p.add_argument('--shared-hours', type=int, default=1, help='Hours sharing planned actions across all scenarios')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--methods', nargs='+', choices=POINT_METHODS + SCENARIO_METHODS)
    p.add_argument('--legacy', action='store_true', help='Reproduce the original five-method dispatch convention')
    p.add_argument('--output', help='Optional unique evaluation filename prefix')
    args = p.parse_args(argv)
    root = Path(args.run)
    report = json.loads(read_artifact(root, 'results.json').read_text(encoding='utf-8'))
    if report['smoke_only']:
        raise ValueError('Synthetic smoke forecasts cannot be used for research dispatch')
    if args.calibration_year not in report['config']['train_years']:
        raise ValueError('Capacity calibration must use a training scenario year')
    with np.load(read_artifact(root, 'val_forecasts.npz')) as archive:
        val = dict(archive)
    with np.load(read_artifact(root, 'test_forecasts.npz')) as archive:
        test = dict(archive)
    if not np.array_equal(val['quantiles'], test['quantiles']) or val['truth'].shape[1:] != test['truth'].shape[1:]:
        raise ValueError('Validation and test archives use different forecast layouts')
    for name, archive in (('val', val), ('test', test)):
        if archive['years'].tolist() != report['config'][f'{name}_years']:
            raise ValueError(f'{name} archive years differ from the model report')
        check_forecast_truth(args.cache, archive)
    if (args.scenarios < 1 or args.seed < 0 or not 0 < args.alpha < 1
            or not 1 <= args.shared_hours <= test['truth'].shape[1]
            or not np.isfinite([args.risk, args.inventory_value, args.hydrogen_link_mw,
                                args.storage_hours, args.electrolysis_shortfall_cost, args.transfer_shortfall_cost]).all()
            or min(args.risk, args.inventory_value, args.hydrogen_link_mw, args.storage_hours) < 0
            or min(args.electrolysis_shortfall_cost, args.transfer_shortfall_cost) <= 0):
        p.error('Invalid scenario, inventory, capacity or risk settings')
    q = val['quantiles'].tolist()
    locations = {source: forecast_location_scale(test, source) for source in ('model', 'persistence')}
    legacy_modes = POINT_METHODS + ('independent', 'joint')
    methods = tuple(dict.fromkeys(args.methods or (legacy_modes if args.legacy else POINT_METHODS + SCENARIO_METHODS)))
    if args.legacy:
        if set(methods) - set(legacy_modes):
            p.error('--legacy supports fixed, persistence, median, independent and joint')
        median, spread = forecast_location_scale(val, 'model')
        residuals = (val['truth'] - median) / spread
        calibrations = {}
    else:
        levels = (np.arange(args.scenarios) + 0.5) / args.scenarios
        calibrations = {source: ResidualCalibration(val, source, levels)
                        for source in locations if any(
                            (method.startswith('persistence_') == (source == 'persistence'))
                            and method in SCENARIO_METHODS for method in methods)}
    year = int(test['years'][0]) if args.test_year is None else args.test_year
    selection = select_window(test, year, args.start_hour, args.hours)
    start = int(test['origin'][selection[0]])
    actual, = load_years(args.cache, [year])
    case = (f'dispatch_{year}_start{start}_h{args.hours}_storage{args.storage_hours:g}'
            f'_pipe{args.hydrogen_link_mw:g}_s{args.scenarios}_risk{args.risk:g}_seed{args.seed}')
    output = Path(args.output) if args.output else Path('results') / f'{root.name}_{case}'
    hourly = artifact(output, 'hourly.csv')
    summary = artifact(output, 'summary.json')
    if hourly.exists() or summary.exists():
        raise FileExistsError(f'Evaluation already exists for {output}; choose another prefix')
    config = Experiment(year=args.calibration_year).with_updates(
        technology={'hydrogen_storage_hours': args.storage_hours},
        infrastructure={'hydrogen_link_mw_h2': args.hydrogen_link_mw})
    base = load_data(config, args.data)
    target = base.hydrogen_storage_capacity_mwh*config.technology.hydrogen_storage_initial_fraction
    result_rows, summaries = [], {}
    shortfall_cost = None if args.legacy else args.electrolysis_shortfall_cost
    for method in methods:
        inventory = target.copy()
        rng = np.random.default_rng(args.seed)
        totals = {}
        stochastic = method in SCENARIO_METHODS
        source = 'persistence' if method.startswith('persistence') else 'model'
        mode = method.removeprefix('persistence_')
        location, scale = locations[source]
        for index in selection:
            origin = int(test['origin'][index])
            horizon = location.shape[1]
            # Same load forecast for every method. It uses only the last 24 hours.
            load = actual[origin-24:origin, 4:][np.arange(horizon)%24]
            if stochastic and args.legacy:
                paths = scenarios(test['prediction'][index], residuals, q, args.scenarios, rng, mode == 'independent')
            elif stochastic:
                paths = calibrations[source].paths(location[index], scale[index], origin, args.seed, mode)
            else:
                paths = location[index][None]
            cfg = config.with_updates(hours=horizon, start_hour=0, policy={'mode': 'fixed' if method=='fixed' else 'flexible'})
            models = [build_lp(window(base, cf, load), cfg,
                               initial_inventory=inventory, terminal_inventory=target,
                               electrolysis_shortfall_cost=shortfall_cost) for cf in paths]
            action = first_stage(models, args.risk if stochastic else 0., args.alpha, args.shared_hours)
            execution_cfg = cfg.with_updates(hours=1)
            execution_data = window(base, actual[origin:origin+1, :4], actual[origin:origin+1, 4:])
            values, cost = execute_hour(execution_data, execution_cfg, inventory, action,
                                        shortfall_cost, args.transfer_shortfall_cost)
            inventory = np.clip(np.array([values[f'hydrogen_inventory_c{c}_t0'] for c in range(2)]),
                                0, base.hydrogen_storage_capacity_mwh)
            electricity = sum(values[f'shed_electricity_c{c}_t0'] for c in range(2))
            hydrogen = sum(values[f'shed_hydrogen_c{c}_t0'] for c in range(2))
            backup = sum(values[f'backup_c{c}_t0'] for c in range(2))
            measures = dict(cost_eur=cost, electricity_unserved_mwh=electricity,
                            hydrogen_unserved_mwh=hydrogen, backup_mwh=backup,
                            backup_cost_eur=backup * config.economic.backup_eur_per_mwh,
                            electricity_shortage_cost_eur=electricity * config.economic.unserved_electricity_eur_per_mwh,
                            hydrogen_shortage_cost_eur=hydrogen * config.economic.unserved_hydrogen_eur_per_mwh)
            if not args.legacy:
                delivered = sum(values[f'electrolysis_c{c}_t0'] for c in range(2))
                shortfall = sum(values[f'electrolysis_shortfall_c{c}_t0'] for c in range(2))
                transfer_shortfall = sum(max(0., action[name] - values[name])
                                         for name in ('hydrogen_0_to_1_t0', 'hydrogen_1_to_0_t0'))
                measures.update(planned_electrolysis_mwh=delivered + shortfall,
                                actual_electrolysis_mwh=delivered, electrolysis_shortfall_mwh=shortfall,
                                hydrogen_produced_mwh=delivered * config.technology.electrolyser_efficiency,
                                electrolysis_shortfall_cost_eur=shortfall * shortfall_cost,
                                hydrogen_transfer_shortfall_mwh=transfer_shortfall,
                                transfer_shortfall_cost_eur=transfer_shortfall * args.transfer_shortfall_cost)
            row = dict(method=method, origin=origin, **measures,
                       inventory_de=float(inventory[0]), inventory_no=float(inventory[1]),
                       hydrogen_de_to_no_mwh=values['hydrogen_0_to_1_t0'],
                       hydrogen_no_to_de_mwh=values['hydrogen_1_to_0_t0'],
                       electricity_de_to_no_mwh=values['electricity_0_to_1_t0'],
                       electricity_no_to_de_mwh=values['electricity_1_to_0_t0'])
            for c, region in enumerate(('de', 'no')):
                row[f'wind_{region}_mwh'] = float(execution_data.wind_generation_mwh[c, 0])
                row[f'solar_{region}_mwh'] = float(execution_data.solar_generation_mwh[c, 0])
                row[f'load_{region}_mwh'] = float(execution_data.demand_mwh[c, 0])
                if not args.legacy:
                    row[f'planned_electrolysis_{region}_mwh'] = values[f'planned_electrolysis_c{c}_t0']
                    row[f'actual_electrolysis_{region}_mwh'] = values[f'electrolysis_c{c}_t0']
                    row[f'electricity_unserved_{region}_mwh'] = values[f'shed_electricity_c{c}_t0']
                    row[f'hydrogen_unserved_{region}_mwh'] = values[f'shed_hydrogen_c{c}_t0']
            result_rows.append(row)
            for key, value in measures.items():
                totals[key] = totals.get(key, 0.) + value
        change = inventory - target
        summaries[method] = {**totals, 'final_inventory_mwh': inventory.tolist(),
                             'inventory_change_mwh': change.tolist(),
                             'inventory_adjusted_cost_eur': totals['cost_eur'] - args.inventory_value * float(change.sum())}
        print(json.dumps({method: summaries[method]}), flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with hourly.open('x', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=list(result_rows[0])); writer.writeheader(); writer.writerows(result_rows)
    summary.write_text(json.dumps({'args': vars(args), 'summary': summaries,
        'evaluation': {'year': year, 'start_hour': start, 'end_hour': start + args.hours - 1},
        'calibration': {source: {'hour_sample_counts': fitted.hour_sample_counts,
                                 'pooled_hours': fitted.pooled_hours}
                        for source, fitted in calibrations.items()},
        'initial_inventory_mwh': target.tolist(),
        'limitations': ['Illustrative capacities and cost proxy; recourse beyond the shared hours sees the full path.',
                        'Fixed terminal target in each lookahead; no forced final reset in realized evaluation.',
                        'Empirical scenarios require held-out verification of calibration and dependence.',
                        'Calibration-year capacities, H2 demand and cost assumptions held fixed across methods.']}, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
