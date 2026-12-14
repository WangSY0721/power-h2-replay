"""Deterministic selection of an illustrative high-stress time window."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Experiment
from .data import load_data


@dataclass(frozen=True)
class WindowSelection:
    year: int
    start_hour: int
    end_hour_inclusive: int
    hours: int
    score_mwh: float
    criterion: str


def select_stress_window(config: Experiment) -> WindowSelection:
    """Maximize fixed-case unserved energy before exchange over a full year.

The score is the sum of positive demand plus flat electrolysis minus wind,
solar and the illustrative backup rating, across both countries. It ignores
cross-border exchange and storage, so is a transparent screening indicator,
not the answer from the model. Ties resolve to the earliest hour.
    """
    config.validate()
    full = config.with_updates(start_hour=0, hours=8760)
    data = load_data(full)
    eta = config.technology.electrolyser_efficiency
    flat_electrolysis = data.hydrogen_demand_mwh / eta
    pre_exchange_gap = np.maximum(
        0.0,
        data.demand_mwh + flat_electrolysis
        - data.renewable_generation_mwh - data.backup_capacity_mw[:, None],
    ).sum(axis=0)
    prefix = np.concatenate(([0.0], np.cumsum(pre_exchange_gap)))
    scores = prefix[config.hours:] - prefix[:-config.hours]
    start = int(np.argmax(scores))
    return WindowSelection(
        year=config.year,
        start_hour=start,
        end_hour_inclusive=start + config.hours - 1,
        hours=config.hours,
        score_mwh=float(scores[start]),
        criterion="maximum rolling fixed-production pre-exchange modeled shortfall",
    )
