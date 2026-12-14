"""Exact linear formulation and a solver-neutral CPLEX LP export.

Use this file to audit the heuristic against the same balances, or hand the
problem to COPT, MindOpt, HiGHS, or another LP-capable solver. An optional
SciPy adapter is provided when scipy is installed. The default runnable demo
still uses the transparent heuristic because no solver license is required.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import Experiment
from .data import PreparedData
from .dispatch import DispatchResult


VARIABLES = (
    "electrolysis", "backup", "shed_electricity", "curtailment",
    "hydrogen_inventory", "shed_hydrogen", "electricity_0_to_1",
    "electricity_1_to_0", "hydrogen_0_to_1", "hydrogen_1_to_0",
)


@dataclass(frozen=True)
class LinearModel:
    variable_names: tuple[str, ...]
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    objective: np.ndarray
    row_names: tuple[str, ...]
    rhs: np.ndarray
    row_index: np.ndarray
    column_index: np.ndarray
    coefficients: np.ndarray
    n_hours: int

    @property
    def n_variables(self) -> int:
        return len(self.variable_names)

    @property
    def n_constraints(self) -> int:
        return len(self.row_names)

    def residuals(self, solution: np.ndarray) -> np.ndarray:
        if solution.shape != (self.n_variables,):
            raise ValueError("solution vector length differs from model")
        lhs = np.bincount(
            self.row_index,
            weights=self.coefficients * solution[self.column_index],
            minlength=self.n_constraints,
        )
        return lhs - self.rhs

    def validate_vector(self, solution: np.ndarray, tolerance: float = 1e-5) -> dict[str, float | bool]:
        if not np.all(np.isfinite(solution)):
            raise ValueError("solution contains nonfinite values")
        eq = float(np.max(np.abs(self.residuals(solution))))
        below = float(np.max(np.maximum(0.0, self.lower_bounds - solution)))
        above = float(np.max(np.maximum(0.0, solution - self.upper_bounds)))
        return {
            "maximum_equality_residual": eq,
            "maximum_below_lower_bound": below,
            "maximum_above_upper_bound": above,
            "objective_eur": float(self.objective @ solution),
            "feasible": eq <= tolerance and below <= tolerance and above <= tolerance,
        }


class _Builder:
    def __init__(self, n_hours: int) -> None:
        self.n_hours = n_hours
        self.names: list[str] = []
        self.lower: list[float] = []
        self.upper: list[float] = []
        self.cost: list[float] = []
        self.row_names: list[str] = []
        self.rhs: list[float] = []
        self.rows: list[int] = []
        self.columns: list[int] = []
        self.values: list[float] = []

    def variable(self, name: str, lo: float, hi: float, cost: float) -> int:
        if lo < -1e-8 or hi < lo - 1e-8 or cost < 0:
            raise ValueError(f"invalid bounds or cost for {name}")
        index = len(self.names)
        self.names.append(name)
        self.lower.append(float(lo))
        self.upper.append(float(hi))
        self.cost.append(float(cost))
        return index

    def equation(self, name: str, rhs: float, terms: Sequence[tuple[int, float]]) -> None:
        row = len(self.row_names)
        self.row_names.append(name)
        self.rhs.append(float(rhs))
        for column, coefficient in terms:
            if coefficient == 0:
                continue
            self.rows.append(row)
            self.columns.append(column)
            self.values.append(float(coefficient))

    def finish(self) -> LinearModel:
        return LinearModel(
            variable_names=tuple(self.names),
            lower_bounds=np.array(self.lower),
            upper_bounds=np.array(self.upper),
            objective=np.array(self.cost),
            row_names=tuple(self.row_names),
            rhs=np.array(self.rhs),
            row_index=np.array(self.rows, dtype=int),
            column_index=np.array(self.columns, dtype=int),
            coefficients=np.array(self.values),
            n_hours=self.n_hours,
        )


def _key(name: str, country: int | None, hour: int) -> str:
    if country is None:
        return f"{name}_t{hour}"
    return f"{name}_c{country}_t{hour}"


def build_lp(data: PreparedData, config: Experiment, *, initial_inventory=None,
             cyclic: bool = True, terminal_inventory=None,
             electrolysis_shortfall_cost=None) -> LinearModel:
    """Write exact hourly electricity/H2 balances and cyclic H2 inventory.

The two electricity and two H2 flow variables are directed nonnegative
flows. Their positive operating costs make simultaneous opposing flows
unattractive in an optimum. Capacities and efficiencies are identical to
those used by the heuristic comparison.
    """
    data.validate()
    config.validate()
    if data.n_hours != config.hours or data.countries != config.countries:
        raise ValueError("data and configuration mismatch")
    if config.technology.hydrogen_storage_hourly_loss != 0:
        raise ValueError("LP currently supports zero H2 standing loss")
    n = data.n_hours
    physical = electrolysis_shortfall_cost is not None
    if physical and (not np.isfinite(electrolysis_shortfall_cost) or electrolysis_shortfall_cost <= 0):
        raise ValueError("Electrolysis shortfall cost must be finite and positive")
    eta = config.technology.electrolyser_efficiency
    e_eff = config.infrastructure.electricity_link_efficiency
    h_eff = config.infrastructure.hydrogen_link_efficiency
    b = _Builder(n)
    ids: dict[tuple[str, int | None, int], int] = {}
    initial = (
        data.hydrogen_storage_capacity_mwh
        * config.technology.hydrogen_storage_initial_fraction
    )
    if initial_inventory is not None:
        initial = np.asarray(initial_inventory, dtype=float)
    terminal = initial if terminal_inventory is None else np.asarray(terminal_inventory, dtype=float)
    for inventory in (initial, terminal):
        if inventory.shape != (2,) or np.any(~np.isfinite(inventory)) or np.any(inventory < 0) or np.any(inventory > data.hydrogen_storage_capacity_mwh):
            raise ValueError('Inventory outside physical bounds')
    for t in range(n):
        for c in range(2):
            baseline_e = float(data.hydrogen_demand_mwh[c, t] / eta)
            e_lo = baseline_e if config.policy.mode == "fixed" else 0.0
            e_hi = baseline_e if config.policy.mode == "fixed" else float(data.electrolyser_capacity_mw[c])
            entries = (
                ("electrolysis", 0.0 if physical else e_lo, e_hi, 0.0),
                ("backup", 0.0, float(data.backup_capacity_mw[c]), config.economic.backup_eur_per_mwh),
                ("shed_electricity", 0.0, float(data.demand_mwh[c, t]) + (0.0 if physical else e_hi),
                 config.economic.unserved_electricity_eur_per_mwh),
                ("curtailment", 0.0, float(data.renewable_generation_mwh[c, t]), 0.0),
                ("hydrogen_inventory", float(terminal[c]) if cyclic and t == n-1 else 0.0,
                 float(terminal[c]) if cyclic and t == n-1 else float(data.hydrogen_storage_capacity_mwh[c]), 0.0),
                ("shed_hydrogen", 0.0, float(data.hydrogen_demand_mwh[c, t]), config.economic.unserved_hydrogen_eur_per_mwh),
            )
            for name, lo, hi, cost in entries:
                ids[name, c, t] = b.variable(_key(name, c, t), lo, hi, cost)
            if physical:
                planned = b.variable(_key("planned_electrolysis", c, t), e_lo, e_hi, 0.0)
                shortfall = b.variable(_key("electrolysis_shortfall", c, t), 0.0, e_hi,
                                       electrolysis_shortfall_cost)
                b.equation(_key("electrolysis_delivery", c, t), 0.0,
                           [(planned, 1.0), (ids["electrolysis", c, t], -1.0), (shortfall, -1.0)])
        flows = (
            ("electricity_0_to_1", config.infrastructure.electricity_link_mw, config.economic.electricity_transfer_eur_per_mwh),
            ("electricity_1_to_0", config.infrastructure.electricity_link_mw, config.economic.electricity_transfer_eur_per_mwh),
            ("hydrogen_0_to_1", config.infrastructure.hydrogen_link_mw_h2, config.economic.hydrogen_transfer_eur_per_mwh),
            ("hydrogen_1_to_0", config.infrastructure.hydrogen_link_mw_h2, config.economic.hydrogen_transfer_eur_per_mwh),
        )
        for name, hi, cost in flows:
            ids[name, None, t] = b.variable(_key(name, None, t), 0.0, hi, cost)
    for t in range(n):
        for c in range(2):
            export_e = "electricity_0_to_1" if c == 0 else "electricity_1_to_0"
            import_e = "electricity_1_to_0" if c == 0 else "electricity_0_to_1"
            export_h = "hydrogen_0_to_1" if c == 0 else "hydrogen_1_to_0"
            import_h = "hydrogen_1_to_0" if c == 0 else "hydrogen_0_to_1"
            e_terms = (
                (ids["electrolysis", c, t], 1.0),
                (ids["curtailment", c, t], 1.0),
                (ids["backup", c, t], -1.0),
                (ids["shed_electricity", c, t], -1.0),
                (ids[export_e, None, t], 1.0),
                (ids[import_e, None, t], -e_eff),
            )
            b.equation(
                f"electricity_c{c}_t{t}",
                float(data.renewable_generation_mwh[c, t] - data.demand_mwh[c, t]),
                e_terms,
            )
            h_terms = [
                (ids["hydrogen_inventory", c, t], 1.0),
                (ids["electrolysis", c, t], -eta),
                (ids[export_h, None, t], 1.0),
                (ids[import_h, None, t], -h_eff),
                (ids["shed_hydrogen", c, t], -1.0),
            ]
            if t > 0:
                h_terms.append((ids["hydrogen_inventory", c, t - 1], -1.0))
                rhs_h = -float(data.hydrogen_demand_mwh[c, t])
            else:
                rhs_h = float(initial[c] - data.hydrogen_demand_mwh[c, t])
            b.equation(f"hydrogen_c{c}_t{t}", rhs_h, h_terms)
    return b.finish()


def heuristic_vector(model: LinearModel, result: DispatchResult) -> np.ndarray:
    """Project a dispatch result into LP variable order for an independent gate."""
    arrays = {
        "electrolysis": result.electrolyser_power_mwh,
        "backup": result.backup_generation_mwh,
        "shed_electricity": result.electricity_unserved_mwh,
        "curtailment": result.renewable_curtailment_mwh,
        "hydrogen_inventory": result.hydrogen_inventory_end_mwh,
        "shed_hydrogen": result.hydrogen_unserved_mwh,
        "electricity_0_to_1": result.electricity_flow_0_to_1_mwh,
        "electricity_1_to_0": result.electricity_flow_1_to_0_mwh,
        "hydrogen_0_to_1": result.hydrogen_flow_0_to_1_mwh,
        "hydrogen_1_to_0": result.hydrogen_flow_1_to_0_mwh,
    }
    values = np.zeros(model.n_variables)
    for index, name in enumerate(model.variable_names):
        base, suffix = name.rsplit("_t", 1)
        t = int(suffix)
        if "_c" in base:
            stem, country = base.rsplit("_c", 1)
            values[index] = arrays[stem][int(country), t]
        else:
            values[index] = arrays[base][t]
    return values


def _format_expression(terms: list[tuple[str, float]]) -> str:
    if not terms:
        return " 0"
    parts = []
    for name, coefficient in terms:
        sign = "+" if coefficient >= 0 else "-"
        parts.append(f" {sign} {abs(coefficient):.12g} {name}")
    return "".join(parts)


def write_lp(model: LinearModel, path: str | Path) -> None:
    """Export standard CPLEX LP syntax for COPT, MindOpt, or another solver."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    row_terms: list[list[tuple[str, float]]] = [[] for _ in range(model.n_constraints)]
    for row, col, coefficient in zip(
        model.row_index, model.column_index, model.coefficients
    ):
        row_terms[int(row)].append((model.variable_names[int(col)], float(coefficient)))
    objective_terms = [
        (name, float(cost)) for name, cost in zip(model.variable_names, model.objective)
        if cost != 0
    ]
    with destination.open("w", encoding="utf-8") as handle:
        handle.write("\\ Two-country electricity and hydrogen teaching scenario\n")
        handle.write("Minimize\n obj:")
        handle.write(_format_expression(objective_terms) + "\n")
        handle.write("Subject To\n")
        for name, terms, rhs in zip(model.row_names, row_terms, model.rhs):
            handle.write(f" {name}:{_format_expression(terms)} = {rhs:.12g}\n")
        handle.write("Bounds\n")
        for name, lo, hi in zip(
            model.variable_names, model.lower_bounds, model.upper_bounds
        ):
            handle.write(f" {lo:.12g} <= {name} <= {hi:.12g}\n")
        handle.write("End\n")


def solve_with_scipy(model: LinearModel) -> np.ndarray:
    """Optional exact LP solve; keep SciPy outside the required dependencies."""
    try:
        from scipy.optimize import linprog
        from scipy.sparse import coo_matrix
    except ImportError as exc:
        raise RuntimeError("SciPy is not installed; use the LP export with COPT/MindOpt") from exc
    matrix = coo_matrix(
        (model.coefficients, (model.row_index, model.column_index)),
        shape=(model.n_constraints, model.n_variables),
    ).tocsr()
    bounds = list(zip(model.lower_bounds, model.upper_bounds))
    solution = linprog(model.objective, A_eq=matrix, b_eq=model.rhs, bounds=bounds, method="highs")
    if not solution.success:
        raise RuntimeError(f"LP solver failed: {solution.message}")
    vector = np.asarray(solution.x, dtype=float)
    audit = model.validate_vector(vector)
    if not audit["feasible"]:
        raise AssertionError(f"LP returned an infeasible solution: {audit}")
    return vector
