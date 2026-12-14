"""Transparent chronological heuristic for a two-node coupled system.

This backend is deterministic and requires no licensed solver. It is not a
cost optimum. Every hour explicitly balances electricity and hydrogen. The
comparison uses identical capacities and data in fixed and flexible cases.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .config import Experiment
from .data import PreparedData
from .scheduler import plan_hydrogen_exchange, plan_local_electrolysis


@dataclass(frozen=True)
class DispatchResult:
    mode: str
    solver: str
    countries: tuple[str, str]
    hours: np.ndarray
    electrolyser_power_mwh: np.ndarray
    hydrogen_produced_mwh: np.ndarray
    hydrogen_demand_mwh: np.ndarray
    hydrogen_inventory_start_mwh: np.ndarray
    hydrogen_inventory_end_mwh: np.ndarray
    hydrogen_unserved_mwh: np.ndarray
    backup_generation_mwh: np.ndarray
    electricity_unserved_mwh: np.ndarray
    renewable_curtailment_mwh: np.ndarray
    electricity_flow_0_to_1_mwh: np.ndarray
    electricity_flow_1_to_0_mwh: np.ndarray
    hydrogen_flow_0_to_1_mwh: np.ndarray
    hydrogen_flow_1_to_0_mwh: np.ndarray
    total_electricity_demand_mwh: np.ndarray
    renewable_generation_mwh: np.ndarray
    electricity_balance_residual_mwh: np.ndarray
    hydrogen_balance_residual_mwh: np.ndarray

    @property
    def n_hours(self) -> int:
        return int(self.hours.size)

    def assert_balanced(self, tolerance: float = 1e-5) -> None:
        if self.electricity_balance_residual_mwh.shape != (2, self.n_hours):
            raise AssertionError("electricity residual array has wrong shape")
        if self.hydrogen_balance_residual_mwh.shape != (2, self.n_hours):
            raise AssertionError("hydrogen residual array has wrong shape")
        error_e = float(np.max(np.abs(self.electricity_balance_residual_mwh)))
        error_h = float(np.max(np.abs(self.hydrogen_balance_residual_mwh)))
        if error_e > tolerance or error_h > tolerance:
            raise AssertionError(f"unbalanced simulation: electricity={error_e}, H2={error_h}")
        for name in (
            "electrolyser_power_mwh", "hydrogen_produced_mwh",
            "hydrogen_inventory_start_mwh", "hydrogen_inventory_end_mwh",
            "hydrogen_unserved_mwh", "backup_generation_mwh",
            "electricity_unserved_mwh", "renewable_curtailment_mwh",
            "electricity_flow_0_to_1_mwh", "electricity_flow_1_to_0_mwh",
            "hydrogen_flow_0_to_1_mwh", "hydrogen_flow_1_to_0_mwh",
        ):
            array = getattr(self, name)
            if np.any(array < -tolerance) or not np.all(np.isfinite(array)):
                raise AssertionError(f"negative or nonfinite result: {name}")


def _transfer_electricity(
    net_before_exchange: np.ndarray,
    config: Experiment,
) -> tuple[float, float]:
    """Net renewable surplus against load and electrolysis across the link."""
    rating = config.infrastructure.electricity_link_mw
    efficiency = config.infrastructure.electricity_link_efficiency
    surplus = np.maximum(0.0, net_before_exchange)
    deficit = np.maximum(0.0, -net_before_exchange)
    zero_to_one = min(rating, surplus[0], deficit[1] / efficiency)
    one_to_zero = min(rating, surplus[1], deficit[0] / efficiency)
    if zero_to_one > 0 and one_to_zero > 0:
        raise AssertionError("electricity cannot flow both ways simultaneously")
    return float(zero_to_one), float(one_to_zero)


def _finish_hydrogen_hour(
    hour: int,
    available: np.ndarray,
    power: np.ndarray,
    data: PreparedData,
    config: Experiment,
    flow_0_to_1: float,
    flow_1_to_0: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Emergency local production, then hydrogen shortage if physically necessary."""
    efficiency = config.technology.electrolyser_efficiency
    pipe_eff = config.infrastructure.hydrogen_link_efficiency
    available[0] += pipe_eff * flow_1_to_0 - flow_0_to_1
    available[1] += pipe_eff * flow_0_to_1 - flow_1_to_0
    demand = data.hydrogen_demand_mwh[:, hour]
    missing = np.maximum(0.0, demand - available)
    headroom = np.maximum(0.0, data.electrolyser_capacity_mw - power)
    extra_power = np.minimum(headroom, missing / efficiency)
    power += extra_power
    available += efficiency * extra_power
    unserved = np.maximum(0.0, demand - available)
    end_inventory = np.maximum(0.0, available - demand)
    if np.any(end_inventory > data.hydrogen_storage_capacity_mwh + 1e-7):
        raise AssertionError("hydrogen storage overflow")
    return power, end_inventory, unserved


def _finish_electricity_hour(
    hour: int,
    power: np.ndarray,
    data: PreparedData,
    config: Experiment,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    renewable = data.renewable_generation_mwh[:, hour]
    load = data.demand_mwh[:, hour] + power
    net = renewable - load
    flow_0_to_1, flow_1_to_0 = _transfer_electricity(net, config)
    efficiency = config.infrastructure.electricity_link_efficiency
    net[0] += efficiency * flow_1_to_0 - flow_0_to_1
    net[1] += efficiency * flow_0_to_1 - flow_1_to_0
    backup = np.minimum(np.maximum(0.0, -net), data.backup_capacity_mw)
    remaining = net + backup
    unserved = np.maximum(0.0, -remaining)
    curtailment = np.maximum(0.0, remaining)
    return flow_0_to_1, flow_1_to_0, backup, unserved, curtailment


def simulate(data: PreparedData, config: Experiment) -> DispatchResult:
    """Run one chronological scenario and assert exact hourly balances."""
    config.validate()
    data.validate()
    if data.year != config.year or data.n_hours != config.hours:
        raise ValueError("data and experiment disagree on year or hour count")
    if data.countries != config.countries:
        raise ValueError("data and experiment country order differs")
    if config.technology.hydrogen_storage_hourly_loss != 0:
        raise ValueError("cyclic heuristic currently requires zero hourly storage loss")
    n = data.n_hours
    eta = config.technology.electrolyser_efficiency
    h_loss = config.technology.hydrogen_storage_hourly_loss
    e_eff = config.infrastructure.electricity_link_efficiency
    h_eff = config.infrastructure.hydrogen_link_efficiency
    planned_power = plan_local_electrolysis(data, config)
    planned_power, planned_h01, planned_h10 = plan_hydrogen_exchange(
        planned_power, data, config
    )
    power = np.zeros((2, n))
    produced = np.zeros((2, n))
    inventory_start = np.zeros((2, n))
    inventory_end = np.zeros((2, n))
    h_unserved = np.zeros((2, n))
    backup = np.zeros((2, n))
    e_unserved = np.zeros((2, n))
    curtailed = np.zeros((2, n))
    e01 = np.zeros(n)
    e10 = np.zeros(n)
    h01 = np.zeros(n)
    h10 = np.zeros(n)
    initial = data.hydrogen_storage_capacity_mwh * config.technology.hydrogen_storage_initial_fraction
    inventory = initial.copy()
    for t in range(n):
        inventory_start[:, t] = inventory
        available = inventory * (1 - h_loss)
        provisional = planned_power[:, t].copy()
        available += eta * provisional
        h01[t], h10[t] = planned_h01[t], planned_h10[t]
        current_power, inventory, h_short = _finish_hydrogen_hour(
            t, available, provisional, data, config, h01[t], h10[t]
        )
        power[:, t] = current_power
        produced[:, t] = eta * current_power
        inventory_end[:, t] = inventory
        h_unserved[:, t] = h_short
        (
            e01[t], e10[t], backup[:, t], e_unserved[:, t], curtailed[:, t]
        ) = _finish_electricity_hour(t, current_power, data, config)
    electricity_import = np.vstack((e10 * e_eff, e01 * e_eff))
    electricity_export = np.vstack((e01, e10))
    hydrogen_import = np.vstack((h10 * h_eff, h01 * h_eff))
    hydrogen_export = np.vstack((h01, h10))
    residual_e = (
        data.renewable_generation_mwh - curtailed + backup
        + electricity_import - electricity_export + e_unserved
        - data.demand_mwh - power
    )
    residual_h = (
        inventory_start * (1 - h_loss) + produced
        + hydrogen_import - hydrogen_export + h_unserved
        - data.hydrogen_demand_mwh - inventory_end
    )
    result = DispatchResult(
        mode=config.policy.mode,
        solver="deterministic_heuristic_not_optimal",
        countries=data.countries,
        hours=data.hours.copy(),
        electrolyser_power_mwh=power,
        hydrogen_produced_mwh=produced,
        hydrogen_demand_mwh=data.hydrogen_demand_mwh.copy(),
        hydrogen_inventory_start_mwh=inventory_start,
        hydrogen_inventory_end_mwh=inventory_end,
        hydrogen_unserved_mwh=h_unserved,
        backup_generation_mwh=backup,
        electricity_unserved_mwh=e_unserved,
        renewable_curtailment_mwh=curtailed,
        electricity_flow_0_to_1_mwh=e01,
        electricity_flow_1_to_0_mwh=e10,
        hydrogen_flow_0_to_1_mwh=h01,
        hydrogen_flow_1_to_0_mwh=h10,
        total_electricity_demand_mwh=data.demand_mwh + power,
        renewable_generation_mwh=data.renewable_generation_mwh.copy(),
        electricity_balance_residual_mwh=residual_e,
        hydrogen_balance_residual_mwh=residual_h,
    )
    result.assert_balanced()
    if np.any(power > data.electrolyser_capacity_mw[:, None] + 1e-7):
        raise AssertionError("electrolyser rating exceeded")
    if np.any(backup > data.backup_capacity_mw[:, None] + 1e-7):
        raise AssertionError("dispatchable rating exceeded")
    if np.any(inventory_end > data.hydrogen_storage_capacity_mwh[:, None] + 1e-7):
        raise AssertionError("hydrogen storage rating exceeded")
    if np.max(np.abs(inventory_end[:, -1] - initial)) > 1e-4:
        raise AssertionError("hydrogen end inventory differs from initial inventory")
    return result


def compare_policies(data: PreparedData, config: Experiment) -> dict[str, DispatchResult]:
    """Evaluate fixed and flexible policies under strictly equal capacities."""
    fixed = config.with_updates(policy={"mode": "fixed"})
    flexible = config.with_updates(policy={"mode": "flexible"})
    return {"fixed": simulate(data, fixed), "flexible": simulate(data, flexible)}
