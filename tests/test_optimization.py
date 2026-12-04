import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from school_energy.config import Battery, Config
from school_energy.data import generate_demo, read_buildings, read_community, validate, write_community
from school_energy.scenarios import SolverOptions, solve_scenarios


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EXACT = SolverOptions(time_limit=30, mip_gap=0)


class InputsTest(unittest.TestCase):
    def test_round_trip_csv_with_building_parameters(self):
        buildings = read_buildings(EXAMPLES / "buildings.csv")
        data = generate_demo(2, 48, 42, 1, buildings)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "inputs"
            write_community(data, path)
            reloaded = read_community(path)
        self.assertEqual(reloaded.hours, 48)
        self.assertEqual(reloaded.schools.loc["S01", "data_source"], "supplied_building_parameters")
        building = buildings.loc["S01"]
        volume = building["students"] * 8 * 3.5
        expected_co2_rate = building["co2_m3_s_w"] * 100 * 3600 * 1_000_000 / volume
        self.assertAlmostEqual(reloaded.profiles.loc[("S01", 0), "co2_rate_ppm_h_student"], expected_co2_rate)
        self.assertEqual(reloaded.profiles.loc[("S01", 9), "occupancy"], reloaded.profiles.loc[("S01", 33), "occupancy"])
        self.assertGreater(reloaded.profiles.loc[("S01", 36), "pv_kw"], 0)

    def test_rejects_missing_hour(self):
        data = generate_demo(2, 24, 42, 1)
        profiles = data.profiles.drop(("S02", 7))
        with self.assertRaisesRegex(ValueError, "S02 requires one row per hour"):
            validate(data.schools.reset_index(), profiles.reset_index())


class OptimizationTest(unittest.TestCase):
    def schedule(self, load, pv, tariff="G21"):
        data = generate_demo(1, len(load), 42, int(tariff == "G21"))
        for field in ("hvac_kw", "lighting_kw", "fan_kw"):
            data.schools[field] = 0.0
        data.profiles["base_kw"] = load
        data.profiles["pv_kw"] = pv
        data.profiles["outdoor_temp_c"] = data.profiles["setpoint_c"] = 18.0
        data.profiles["heat_loss_kw_c"] = 0.0
        data.profiles["dam_eur_kwh"] = 0.0
        return data

    def test_battery_dispatch_accounts_for_first_and_last_hour(self):
        data = self.schedule([0.0, 0.0, 10.0], [10.0, 0.0, 0.0])
        base = Config()
        config = replace(
            base, battery=Battery(0, 20, 0, 20, 0.9, 0.8),
            operation=replace(base.operation, community_peak_weight=0),
        )
        runs, _ = solve_scenarios(data, config, EXACT)
        output = runs["EC_cost"].community
        self.assertAlmostEqual(output.loc[0, "battery_charge_kw"], 10)
        self.assertAlmostEqual(output.loc[0, "battery_soc_end_kwh"], 9)
        self.assertAlmostEqual(output.loc[2, "battery_discharge_kw"], 7.2)
        self.assertAlmostEqual(output.loc[2, "battery_soc_end_kwh"], 0)
        self.assertAlmostEqual(output["grid_import_kw"].sum(), 2.8)
        self.assertAlmostEqual(runs["EC_nobatt"].community["grid_import_kw"].sum(), 10)

    def test_tariff_surcharge_matches_model_on_both_sides_of_threshold(self):
        config = replace(Config(), battery=Battery(0, 0, 0, 0))
        for second_hour, surcharge in ((1.0, 2), (2.0, 1), (3.0, 1)):
            with self.subTest(second_hour=second_hour):
                data = self.schedule([10, second_hour, 0, 0, 0, 0], np.zeros(6), tariff="G22")
                runs, _ = solve_scenarios(data, config, EXACT)
                result = runs["EC_cost"]
                expected_fee = config.tariff.g22_demand_eur_kw_month * 10 * 6 / 720 * surcharge
                self.assertAlmostEqual(result.kpis["demand_eur"], expected_fee)
                self.assertAlmostEqual(result.kpis["objective_value"], result.kpis["cost_objective_score"])
                self.assertAlmostEqual(result.bills["total_eur"].sum(), result.kpis["bill_eur"])

    def test_one_hour_without_g22(self):
        data = self.schedule([10], [0])
        runs, _ = solve_scenarios(data, Config(), EXACT)
        self.assertEqual(runs["EC_cost"].kpis["demand_eur"], 0)
        self.assertAlmostEqual(runs["EC_cost"].kpis["grid_import_kwh"], 10)
        self.assertEqual(runs["EC_nobatt"].kpis["battery_end_kwh"], 0)

    def test_sweep_endpoints_match_reference_objectives(self):
        data = generate_demo(2, 24, 42, 1)
        results, sweep = solve_scenarios(data, Config(), EXACT, pareto_points=2)
        self.assertAlmostEqual(sweep[0]["cost_objective_score"], results["EC_cost"].kpis["cost_objective_score"], places=5)
        self.assertAlmostEqual(sweep[1]["co2_objective_score"], results["EC_co2"].kpis["co2_objective_score"], places=5)


if __name__ == "__main__":
    unittest.main()
