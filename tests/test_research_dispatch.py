"""Regression checks for matched scenarios and physically realized hydrogen."""

import unittest
from dataclasses import replace

import numpy as np

from electrohydrogen.config import Experiment
from forecasting.calibration import DEPENDENCE_MODES, ResidualCalibration
from forecasting.campaign import choose_windows, paired_rows, summarize_groups
from forecasting.dispatch import execute_hour, select_window, window
from test_model import synthetic_data


class ResearchDispatchTests(unittest.TestCase):
    def test_stress_window_skips_ordinary_and_unavailable_hours(self):
        from unittest.mock import patch

        forecast = {"years": np.array([2090]), "series": np.zeros(20, dtype=int),
                    "origin": np.arange(24, 44)}
        series = np.ones((50, 6))
        series[24:28, 2:4] = 0.
        series[36:40, 2:4] = 0.1
        series[44:, 2:4] = 0.
        with patch("forecasting.campaign.load_years", return_value=[series]):
            windows = choose_windows(forecast, "unused", {"hours": 4, "ordinary_starts": [24]})
        self.assertEqual([(w["start"], w["kind"]) for w in windows], [(24, "ordinary"), (36, "low_wind")])

    def test_inventory_valuation_can_reverse_paired_ranking(self):
        measures = dict(backup_cost_eur=0., electricity_unserved_mwh=0.,
                        hydrogen_unserved_mwh=0., electrolysis_shortfall_mwh=0.,
                        electrolysis_shortfall_cost_eur=0.)
        summaries = {"joint": dict(measures, cost_eur=90., inventory_change_mwh=[-2., 0.]),
                     "independent": dict(measures, cost_eur=100., inventory_change_mwh=[0., 0.])}
        case = dict(design="main", model="single_level", kind="ordinary", storage=24)
        rows = list(paired_rows(case, summaries, [0, 10]))
        self.assertEqual([row["adjusted_cost_delta_eur"] for row in rows], [-10., 10.])
        self.assertEqual([(row["wins"], row["losses"]) for row in summarize_groups(rows)], [(1, 0), (0, 1)])

    def test_dependence_comparisons_keep_identical_marginals(self):
        rng = np.random.default_rng(12)
        shape = (72, 4, 4)
        point = np.full(shape, 0.4)
        validation = {"persistence": point, "truth": point + rng.normal(0, 0.1, shape),
                      "origin": np.arange(72)}
        fit = ResidualCalibration(validation, "persistence", (np.arange(16) + 0.5) / 16)
        args = (point[0], np.ones_like(point[0]), 72, 42)
        paths = {mode: fit.paths(*args, mode) for mode in DEPENDENCE_MODES}
        joint = paths["joint"]
        for values in paths.values():
            np.testing.assert_array_equal(np.sort(values, axis=0), np.sort(joint, axis=0))
        for channel in range(shape[2]):
            self.assertEqual(sorted(map(tuple, paths["temporal"][:, :, channel])),
                             sorted(map(tuple, joint[:, :, channel])))
        for hour in range(shape[1]):
            self.assertEqual(sorted(map(tuple, paths["cross_channel"][:, hour])),
                             sorted(map(tuple, joint[:, hour])))
        self.assertFalse(np.array_equal(paths["independent"], joint))

    def test_evaluation_requires_requested_hours_without_gaps(self):
        forecast = {"years": np.array([2090, 2095]), "series": np.array([0, 0, 0, 1]),
                    "origin": np.array([168, 169, 171, 168])}
        np.testing.assert_array_equal(select_window(forecast, 2090, 169, 1), [1])
        with self.assertRaisesRegex(ValueError, "Contiguous"):
            select_window(forecast, 2090, 169, 2)

    def test_unpowered_electrolyser_cannot_supply_hydrogen(self):
        config = Experiment(hours=4).with_updates(
            technology={"electrolyser_efficiency": 0.5}, policy={"mode": "fixed"})
        base = replace(synthetic_data(config), backup_capacity_mw=np.zeros(2))
        data = window(base, np.zeros((1, 4)), np.zeros((1, 2)))
        values, _ = execute_hour(data, config.with_updates(hours=1), np.zeros(2),
                                 {"planned_electrolysis_c0_t0": 4., "planned_electrolysis_c1_t0": 4.},
                                 shortfall_cost=1.)
        for country in range(2):
            self.assertAlmostEqual(values[f"shed_electricity_c{country}_t0"], 0.)
            self.assertAlmostEqual(values[f"electrolysis_c{country}_t0"], 0.)
            self.assertAlmostEqual(values[f"electrolysis_shortfall_c{country}_t0"], 4.)
            self.assertAlmostEqual(values[f"shed_hydrogen_c{country}_t0"], 2.)

    def test_realized_dispatch_uses_available_backup_to_honor_plan(self):
        config = Experiment(hours=4).with_updates(
            technology={"electrolyser_efficiency": 0.5}, policy={"mode": "fixed"})
        base = replace(synthetic_data(config), backup_capacity_mw=np.full(2, 8.))
        data = window(base, np.zeros((1, 4)), np.zeros((1, 2)))
        values, _ = execute_hour(data, config.with_updates(hours=1), np.full(2, 4.),
                                 {"planned_electrolysis_c0_t0": 4., "planned_electrolysis_c1_t0": 4.},
                                 shortfall_cost=1000.)
        for country in range(2):
            self.assertAlmostEqual(values[f"backup_c{country}_t0"], 4.)
            self.assertAlmostEqual(values[f"electrolysis_c{country}_t0"], 4.)
            self.assertAlmostEqual(values[f"electrolysis_shortfall_c{country}_t0"], 0.)
