"""Focused tests for conservation, cyclic H2 inventory, and policy controls.

Run with `python -m unittest discover -s tests -v` from the project root.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from electrohydrogen.config import Experiment, experiment_from_dict, write_config, read_config
from electrohydrogen.data import PreparedData, load_data
from electrohydrogen.dispatch import compare_policies, simulate
from electrohydrogen.metrics import audit_result, compare_summaries, consecutive_events
from electrohydrogen.lp import build_lp, heuristic_vector, write_lp
from electrohydrogen.report import export_run
from electrohydrogen.scheduler import plan_local_electrolysis


TEST_TEMP_PARENT = Path(__file__).resolve().parents[1]


def synthetic_data(config: Experiment) -> PreparedData:
    n = config.hours
    base_demand = np.array([[10, 10, 10, 10], [10, 10, 10, 10]], dtype=float)
    wind = np.array([[14, 3, 14, 3], [3, 14, 3, 14]], dtype=float)
    h_demand = np.full((2, 4), 2.0)
    return PreparedData(
        countries=config.countries,
        year=config.year,
        start_hour=0,
        hours=np.arange(4),
        demand_mwh=base_demand,
        solar_cf=np.zeros((2, 4)),
        wind_cf=np.ones((2, 4)) * 0.5,
        solar_generation_mwh=np.zeros((2, 4)),
        wind_generation_mwh=wind,
        hydrogen_demand_mwh=h_demand,
        solar_capacity_mw=np.zeros(2),
        wind_capacity_mw=np.array([28.0, 28.0]),
        backup_capacity_mw=np.array([2.0, 2.0]),
        electrolyser_capacity_mw=np.array([8.0, 8.0]),
        hydrogen_storage_capacity_mwh=np.array([8.0, 8.0]),
        annual_hydrogen_demand_mwh=np.array([8.0, 8.0]),
        annual_electricity_demand_mwh=np.array([40.0, 40.0]),
        source_solar_share=np.zeros(2),
        source_wind_share=np.ones(2),
        sources=(),
    )


class ConfigTests(unittest.TestCase):
    def test_json_roundtrip(self) -> None:
        config = Experiment(hours=4)
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_PARENT) as folder:
            path = Path(folder) / "config.json"
            write_config(config, path)
            restored = read_config(path)
            self.assertEqual(config, restored)

    def test_reject_unknown_parameter(self) -> None:
        with self.assertRaises(ValueError):
            experiment_from_dict({"technology": {"fictional_efficiency": 0.8}})

    def test_reject_impossible_hour_window(self) -> None:
        with self.assertRaises(ValueError):
            Experiment(start_hour=8759, hours=2).validate()

    def test_reject_invalid_efficiency(self) -> None:
        with self.assertRaises(ValueError):
            Experiment().with_updates(technology={"electrolyser_efficiency": 1.2})


class DispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = Experiment(hours=4).with_updates(
            technology={"electrolyser_efficiency": 0.5},
            infrastructure={"electricity_link_mw": 3.0, "hydrogen_link_mw_h2": 2.0},
            policy={"forecast_hours": 2},
        )
        self.data = synthetic_data(self.config)

    def test_both_carriers_balance_every_hour(self) -> None:
        for result in compare_policies(self.data, self.config).values():
            result.assert_balanced()
            self.assertTrue(audit_result(self.data, result, self.config)["passed"])

    def test_hydrogen_starts_and_ends_same(self) -> None:
        initial = (
            self.data.hydrogen_storage_capacity_mwh
            * self.config.technology.hydrogen_storage_initial_fraction
        )
        for result in compare_policies(self.data, self.config).values():
            np.testing.assert_allclose(result.hydrogen_inventory_end_mwh[:, -1], initial)

    def test_fixed_production_is_uniform(self) -> None:
        fixed = simulate(self.data, self.config.with_updates(policy={"mode": "fixed"}))
        np.testing.assert_allclose(
            fixed.electrolyser_power_mwh,
            self.data.hydrogen_demand_mwh / self.config.technology.electrolyser_efficiency,
        )

    def test_zero_storage_removes_local_shift(self) -> None:
        config = self.config.with_updates(technology={"hydrogen_storage_hours": 0})
        data = synthetic_data(config)
        data = PreparedData(**{
            **data.__dict__, "hydrogen_storage_capacity_mwh": np.zeros(2)
        })
        schedule = plan_local_electrolysis(data, config)
        np.testing.assert_allclose(
            schedule, data.hydrogen_demand_mwh / config.technology.electrolyser_efficiency
        )

    def test_electricity_link_capacity(self) -> None:
        result = simulate(self.data, self.config)
        self.assertLessEqual(result.electricity_flow_0_to_1_mwh.max(), 3.0 + 1e-8)
        self.assertLessEqual(result.electricity_flow_1_to_0_mwh.max(), 3.0 + 1e-8)

    def test_export_contains_all_provenance(self) -> None:
        results = compare_policies(self.data, self.config)
        with tempfile.TemporaryDirectory(dir=TEST_TEMP_PARENT) as folder:
            manifest = export_run(folder, self.data, self.config, results)
            self.assertIn("comparison", manifest)
            self.assertTrue((Path(folder) / "fixed_hourly.csv").exists())
            self.assertTrue((Path(folder) / "flexible_hourly.csv").exists())
            self.assertTrue((Path(folder) / "results.json").exists())
            self.assertTrue((Path(folder) / "shortage_comparison.svg").exists())
            self.assertTrue(manifest["audit"]["fixed"]["passed"])

    def test_heuristic_satisfies_independent_lp_formulation(self) -> None:
        for mode in ("fixed", "flexible"):
            config = self.config.with_updates(policy={"mode": mode})
            result = simulate(self.data, config)
            model = build_lp(self.data, config)
            vector = heuristic_vector(model, result)
            self.assertTrue(model.validate_vector(vector)["feasible"])
            with tempfile.TemporaryDirectory(dir=TEST_TEMP_PARENT) as folder:
                path = Path(folder) / "model.lp"
                write_lp(model, path)
                self.assertIn("Subject To", path.read_text(encoding="utf-8"))


class EventTests(unittest.TestCase):
    def test_events_split_at_zero(self) -> None:
        events = consecutive_events(
            np.array([0.0, 2.0, 3.0, 0.0, 4.0]),
            "Germany", np.arange(10, 15),
        )
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].duration_hours, 2)
        self.assertEqual(events[0].first_model_hour, 11)
        self.assertEqual(events[0].total_unserved_mwh, 5.0)
        self.assertEqual(events[1].first_model_hour, 14)

    def test_comparison_sign_is_explicit(self) -> None:
        fixed = {"electricity_unserved_mwh": 100.0}
        flexible = {"electricity_unserved_mwh": 120.0}
        for field in (
            "hydrogen_unserved_mwh", "backup_generation_mwh",
            "renewable_curtailment_mwh", "operating_cost_proxy_eur",
            "peak_country_shortage_mw", "longest_country_shortage_hours",
            "unserved_hours",
        ):
            fixed[field] = 0.0
            flexible[field] = 0.0
        result = compare_summaries(fixed, flexible)
        self.assertEqual(result["electricity_unserved_reduction_percent"], -20.0)


class RealDataIntegrationTests(unittest.TestCase):
    def test_supplied_2050_year_loads(self) -> None:
        config = Experiment(year=2050, hours=24)
        data = load_data(config)
        self.assertEqual(data.demand_mwh.shape, (2, 24))
        self.assertAlmostEqual(data.annual_hydrogen_demand_mwh[0], 289661946.0)
        self.assertAlmostEqual(data.annual_hydrogen_demand_mwh[1], 54787801.0)
        self.assertGreater(data.solar_capacity_mw[0], 0)
        self.assertGreater(data.wind_capacity_mw[1], 0)


if __name__ == "__main__":
    unittest.main()
