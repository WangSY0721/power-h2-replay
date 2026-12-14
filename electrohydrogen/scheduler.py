"""Feasible load shifting with a strict hydrogen terminal condition.

The schedule starts from uniform hydrogen production. Each accepted swap
decreases production in one hour and increases it in another. Hydrogen
inventory changes only between the two hours. Hence every block retains
exactly the baseline hydrogen output and its initial/final inventory.
The algorithm is a greedy comparison baseline, not a global optimum.
"""

from __future__ import annotations

import numpy as np

from .config import Experiment
from .data import PreparedData


def _marginal_tier(net_load: float, backup_capacity: float) -> int:
    """0: renewable surplus; 1: backup; 2: modeled electricity shortfall."""
    if net_load <= -1e-8:
        return 0
    if net_load < backup_capacity - 1e-8:
        return 1
    return 2


def _headroom_to_tier_boundary(net_load: float, backup_capacity: float) -> float:
    if net_load < 0:
        return -net_load
    if net_load < backup_capacity:
        return backup_capacity - net_load
    return float("inf")


def _reduction_to_tier_boundary(net_load: float, backup_capacity: float) -> float:
    if net_load > backup_capacity:
        return net_load - backup_capacity
    if net_load > 0:
        return net_load
    return float("inf")


def _shift_one_country(
    baseline_power: np.ndarray,
    residual_without_h2: np.ndarray,
    electrolyser_capacity: float,
    storage_capacity: float,
    backup_capacity: float,
    efficiency: float,
    block_hours: int,
    initial_fraction: float,
) -> np.ndarray:
    n = baseline_power.size
    power = baseline_power.copy()
    if storage_capacity <= 1e-9 or electrolyser_capacity <= baseline_power.max() + 1e-9:
        return power
    initial_inventory = initial_fraction * storage_capacity
    inventory = np.full(n, initial_inventory)
    for block_start in range(0, n, block_hours):
        block_end = min(n, block_start + block_hours)
        indices = np.arange(block_start, block_end)
        # Repeated passes permit a donor to move from surplus to backup tier.
        for _ in range(3):
            net = residual_without_h2[indices] + power[indices]
            high_order = sorted(
                indices,
                key=lambda t: (
                    _marginal_tier(float(residual_without_h2[t] + power[t]), backup_capacity),
                    float(residual_without_h2[t] + power[t]),
                ),
                reverse=True,
            )
            low_order = sorted(
                indices,
                key=lambda t: (
                    _marginal_tier(float(residual_without_h2[t] + power[t]), backup_capacity),
                    float(residual_without_h2[t] + power[t]),
                ),
            )
            moved_this_pass = 0.0
            for expensive in high_order:
                for cheap in low_order:
                    if expensive == cheap:
                        continue
                    high_net = float(residual_without_h2[expensive] + power[expensive])
                    low_net = float(residual_without_h2[cheap] + power[cheap])
                    high_tier = _marginal_tier(high_net, backup_capacity)
                    low_tier = _marginal_tier(low_net, backup_capacity)
                    if high_tier <= low_tier:
                        break
                    if cheap < expensive:
                        interval = slice(cheap, expensive)
                        storage_slack = storage_capacity - float(np.max(inventory[interval]))
                    else:
                        interval = slice(expensive, cheap)
                        storage_slack = float(np.min(inventory[interval]))
                    quantity = min(
                        float(power[expensive]),
                        float(electrolyser_capacity - power[cheap]),
                        max(0.0, storage_slack / efficiency),
                        _reduction_to_tier_boundary(high_net, backup_capacity),
                        _headroom_to_tier_boundary(low_net, backup_capacity),
                    )
                    if quantity <= 1e-7:
                        continue
                    power[expensive] -= quantity
                    power[cheap] += quantity
                    direction = 1 if cheap < expensive else -1
                    inventory[interval] += direction * quantity * efficiency
                    moved_this_pass += quantity
            if moved_this_pass <= 1e-7:
                break
    if np.min(inventory) < -1e-5 or np.max(inventory) > storage_capacity + 1e-5:
        raise AssertionError("shifting violated H2 storage bounds")
    if not np.isclose(power.sum(), baseline_power.sum(), atol=1e-4):
        raise AssertionError("shifting violated terminal hydrogen balance")
    return power


def plan_local_electrolysis(data: PreparedData, config: Experiment) -> np.ndarray:
    """Return an energy-conserving, cyclic local production schedule."""
    efficiency = config.technology.electrolyser_efficiency
    baseline = data.hydrogen_demand_mwh / efficiency
    if config.policy.mode == "fixed":
        return baseline.copy()
    output = np.empty_like(baseline)
    residual = data.electric_residual_before_hydrogen_mwh
    for c in range(2):
        output[c] = _shift_one_country(
            baseline_power=baseline[c],
            residual_without_h2=residual[c],
            electrolyser_capacity=float(data.electrolyser_capacity_mw[c]),
            storage_capacity=float(data.hydrogen_storage_capacity_mwh[c]),
            backup_capacity=float(data.backup_capacity_mw[c]),
            efficiency=efficiency,
            block_hours=max(24, min(336, config.policy.forecast_hours * 2)),
            initial_fraction=config.technology.hydrogen_storage_initial_fraction,
        )
    return output


def plan_hydrogen_exchange(
    power: np.ndarray, data: PreparedData, config: Experiment
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Swap same-hour H2 production across countries when scarcity differs.

    Shipping is in MWh_H2 at the sender. The recipient gets less after the
    link loss. The extra donor production exactly covers shipped hydrogen;
    recipient production drops by the delivered quantity. Thus the storage
    trajectory in each country is unchanged by this trade.
    """
    power = power.copy()
    n = data.n_hours
    flow01 = np.zeros(n)
    flow10 = np.zeros(n)
    if config.policy.mode == "fixed" or config.infrastructure.hydrogen_link_mw_h2 <= 0:
        return power, flow01, flow10
    eta = config.technology.electrolyser_efficiency
    link_eff = config.infrastructure.hydrogen_link_efficiency
    rating = config.infrastructure.hydrogen_link_mw_h2
    residual = data.electric_residual_before_hydrogen_mwh
    for t in range(n):
        net = residual[:, t] + power[:, t]
        tier = [
            _marginal_tier(float(net[c]), float(data.backup_capacity_mw[c]))
            for c in range(2)
        ]
        if tier[0] == tier[1]:
            continue
        donor = 0 if tier[0] < tier[1] else 1
        recipient = 1 - donor
        donor_net = float(net[donor])
        recipient_net = float(net[recipient])
        donor_headroom = float(data.electrolyser_capacity_mw[donor] - power[donor, t])
        recipient_reducible = float(power[recipient, t])
        flow = min(
            rating,
            max(0.0, donor_headroom) * eta,
            max(0.0, recipient_reducible) * eta / link_eff,
            _headroom_to_tier_boundary(donor_net, float(data.backup_capacity_mw[donor])) * eta,
            _reduction_to_tier_boundary(
                recipient_net, float(data.backup_capacity_mw[recipient])
            ) * eta / link_eff,
        )
        if flow <= 1e-7:
            continue
        power[donor, t] += flow / eta
        power[recipient, t] -= flow * link_eff / eta
        if donor == 0:
            flow01[t] = flow
        else:
            flow10[t] = flow
    if np.any(power < -1e-6) or np.any(power > data.electrolyser_capacity_mw[:, None] + 1e-6):
        raise AssertionError("exchange violated electrolyser capacity")
    return power, flow01, flow10
