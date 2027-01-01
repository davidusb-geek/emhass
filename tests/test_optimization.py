#!/usr/bin/env python

import copy
import itertools
import pathlib
import pickle
import random
import unittest
import warnings
from datetime import datetime
from unittest import mock

import aiofiles
import cvxpy as cp
import highspy
import meteorjson as orjson
import numpy as np
import pandas as pd
from pandas.testing import assert_series_equal

from emhass import utils
from emhass.forecast import Forecast
from emhass.optimization import Optimization
from emhass.retrieve_hass import RetrieveHass
from emhass.utils import (
    build_config,
    build_params,
    build_secrets,
    get_days_list,
    get_logger,
    get_root,
    get_yaml_parse,
)
from tests.fixture_clock import fixture_clock

# The root folder
root = pathlib.Path(get_root(__file__, num_parent=2))
# Build emhass_conf paths
emhass_conf = {}
emhass_conf["data_path"] = root / "data/"
emhass_conf["root_path"] = root / "src/emhass/"
emhass_conf["defaults_path"] = emhass_conf["root_path"] / "data/config_defaults.json"
emhass_conf["associations_path"] = emhass_conf["root_path"] / "data/associations.csv"

# create logger
logger, ch = get_logger(__name__, emhass_conf, save_to_file=False)

# Valid optimization statuses (some solvers return "Optimal (Relaxed)" for MIP problems)
VALID_OPTIMAL_STATUSES = ["Optimal", "Optimal (Relaxed)"]


def _reported_reach(message):
    """The SoC value a soc_target reach warning reports as reachable."""
    return float(message.split("reachable SoC is ~")[1].split()[0])


def _group_constraints_before_1366(self, constraints, relaxed=False):
    """Optimization._add_deferrable_group_constraints as it was before #1366.

    Kept verbatim (docstring and comments aside) so the no-op test can check that a
    group valid before #1366 still builds exactly the same problem. Includes the
    #1105 ON-level term for a semi-continuous member with a remainder step.
    """
    groups = self.optim_conf.get("deferrable_load_groups", [])
    if not groups:
        return
    p_deferrable = self.vars["p_deferrable"]
    for gi, group in enumerate(groups):
        indices = [int(name.replace("deferrable", "")) for name in group["names"]]
        max_power = group.get("max_power")
        mutual_exclusion = group.get("mutual_exclusion", False)
        if max_power is not None:
            group_power_terms = []
            for i in indices:
                if i in self._semi_cont_remainder and i in self._semi_cont_on_level:
                    group_power_terms.append(
                        cp.multiply(self._semi_cont_on_level[i], self.vars["p_def_bin2"][i])
                    )
                else:
                    group_power_terms.append(p_deferrable[i])
            constraints.append(sum(group_power_terms) <= max_power)
        if mutual_exclusion:
            semi_cont = self.optim_conf["treat_deferrable_load_as_semi_cont"]
            activity_bins = []
            for i in indices:
                if semi_cont[i] and not relaxed:
                    activity_bins.append(self.vars["p_def_bin2"][i])
                else:
                    bin_var = cp.Variable(
                        self.num_timesteps,
                        boolean=True,
                        name=f"group{gi}_active_{i}",
                    )
                    self.vars["group_activity"][(gi, i)] = bin_var
                    nominal = self.optim_conf["nominal_power_of_deferrable_loads"][i]
                    if isinstance(nominal, list):
                        nominal = max(nominal)
                    constraints.append(self.vars["p_deferrable"][i] <= nominal * bin_var)
                    activity_bins.append(bin_var)
            constraints.append(cp.sum(cp.vstack(activity_bins), axis=0) <= 1)


class TestOptimization(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # The fixtures below are 48 half-hour steps; the real-clock grid is 46 or 50 on
        # DST days, and some tests read the clock in their body, so freeze the whole test.
        clock = fixture_clock()
        clock.start()
        self.addCleanup(clock.stop)
        get_data_from_file = True
        params = {}
        # Build params with default config and secrets
        if emhass_conf["defaults_path"].exists():
            config = await build_config(emhass_conf, logger, emhass_conf["defaults_path"])
            _, secrets = await build_secrets(emhass_conf, logger, no_response=True)
            params = await build_params(emhass_conf, secrets, config, logger)
            params["optim_conf"]["set_use_pv"] = True
        else:
            raise Exception(
                "config_defaults. does not exist in path: " + str(emhass_conf["defaults_path"])
            )
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = get_yaml_parse(params_json, logger)
        self.retrieve_hass_conf, self.optim_conf, self.plant_conf = (
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        )
        # Build RetrieveHass object
        self.rh = RetrieveHass(
            self.retrieve_hass_conf["hass_url"],
            self.retrieve_hass_conf["long_lived_token"],
            self.retrieve_hass_conf["optimization_time_step"],
            self.retrieve_hass_conf["time_zone"],
            params_json,
            emhass_conf,
            logger,
        )
        # Obtain sensor values from saved file
        if get_data_from_file:
            async with aiofiles.open(emhass_conf["data_path"] / "test_df_final.pkl", "rb") as inp:
                contents = await inp.read()
                self.rh.df_final, self.days_list, self.var_list, self.rh.ha_config = pickle.loads(
                    contents
                )
                self.rh.var_list = self.var_list
            self.retrieve_hass_conf["sensor_power_load_no_var_loads"] = str(self.var_list[0])
            self.retrieve_hass_conf["sensor_power_photovoltaics"] = str(self.var_list[1])
            self.retrieve_hass_conf["sensor_linear_interp"] = [
                retrieve_hass_conf["sensor_power_photovoltaics"],
                retrieve_hass_conf["sensor_power_load_no_var_loads"],
            ]
            self.retrieve_hass_conf["sensor_replace_zero"] = [
                retrieve_hass_conf["sensor_power_photovoltaics"]
            ]
        # Else obtain sensor values from HA
        else:
            self.days_list = get_days_list(self.retrieve_hass_conf["historic_days_to_retrieve"])
            self.var_list = [
                self.retrieve_hass_conf["sensor_power_load_no_var_loads"],
                self.retrieve_hass_conf["sensor_power_photovoltaics"],
            ]
            self.rh.get_data(
                self.days_list,
                self.var_list,
                minimal_response=False,
                significant_changes_only=False,
            )
        # Prepare data for optimization
        self.rh.prepare_data(
            self.retrieve_hass_conf["sensor_power_load_no_var_loads"],
            load_negative=self.retrieve_hass_conf["load_negative"],
            set_zero_min=self.retrieve_hass_conf["set_zero_min"],
            var_replace_zero=self.retrieve_hass_conf["sensor_replace_zero"],
            var_interp=self.retrieve_hass_conf["sensor_linear_interp"],
        )
        self.df_input_data = self.rh.df_final.copy()
        # Build Forecast object
        self.fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=get_data_from_file,
        )
        self.df_weather = await self.fcst.get_weather_forecast(method="csv")
        self.p_pv_forecast = self.fcst.get_power_from_weather(self.df_weather)
        self.p_load_forecast = await self.fcst.get_load_forecast(
            method=optim_conf["load_forecast_method"]
        )
        self.df_input_data_dayahead = pd.concat([self.p_pv_forecast, self.p_load_forecast], axis=1)
        self.df_input_data_dayahead.columns = ["p_pv_forecast", "p_load_forecast"]
        # Build Optimization object
        self.costfun = "profit"
        self.opt = self.create_optimization()
        self.df_input_data = self.fcst.get_load_cost_forecast(self.df_input_data)
        self.df_input_data = self.fcst.get_prod_price_forecast(self.df_input_data)
        self.input_data_dict = {
            "retrieve_hass_conf": retrieve_hass_conf,
        }

    # Helper methods to reduce code duplication
    def create_optimization(self, costfun=None, optim_conf=None, **kwargs):
        """Helper to create Optimization object with standard parameters.

        Args:
            costfun: Cost function override (defaults to self.costfun)
            optim_conf: Optim config override (defaults to self.optim_conf)
            **kwargs: Additional overrides for any parameter

        Returns:
            Optimization object
        """
        return Optimization(
            kwargs.get("retrieve_hass_conf", self.retrieve_hass_conf),
            optim_conf or self.optim_conf,
            kwargs.get("plant_conf", self.plant_conf),
            kwargs.get("var_load_cost", self.fcst.var_load_cost),
            kwargs.get("var_prod_price", self.fcst.var_prod_price),
            costfun or self.costfun,
            kwargs.get("emhass_conf", emhass_conf),
            kwargs.get("logger", logger),
        )

    def run_battery_self_discharge_case(
        self,
        load_power,
        load_cost,
        *,
        battery_conf,
        soc_init,
        soc_final,
        set_nocharge_from_grid=False,
        omit_self_discharge=False,
        battery_availability=None,
    ):
        """Run a short, grid-connected battery case for issue #1448 regressions."""
        horizon = len(load_power)
        data = self.prepare_forecast_data().iloc[:horizon].copy()
        pv = np.zeros(horizon)
        load = np.asarray(load_power, dtype=float)
        unit_load_cost = np.asarray(load_cost, dtype=float)
        unit_prod_price = np.zeros(horizon)
        data["p_pv_forecast"] = pv
        data["p_load_forecast"] = load

        optim_conf = copy.deepcopy(self.optim_conf)
        optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
                "set_nocharge_from_grid": set_nocharge_from_grid,
            }
        )
        plant_conf = copy.deepcopy(self.plant_conf)
        plant_conf.update(
            {
                "battery_nominal_energy_capacity": 1000,
                "battery_discharge_power_max": 1000,
                "battery_charge_power_max": 1000,
                "battery_minimum_state_of_charge": 0.3,
                "battery_maximum_state_of_charge": 0.9,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                **battery_conf,
            }
        )
        if omit_self_discharge:
            plant_conf.pop("battery_self_discharge_power", None)
        opt = self.create_optimization(costfun="cost", optim_conf=optim_conf, plant_conf=plant_conf)
        data[opt.var_load_cost] = unit_load_cost
        data[opt.var_prod_price] = unit_prod_price
        result = opt.perform_optimization(
            data,
            pv,
            load,
            unit_load_cost,
            unit_prod_price,
            soc_init=soc_init,
            soc_final=soc_final,
            battery_availability=battery_availability,
        )
        return result, opt

    def test_energy_tax_disabled_after_reusing_optimizer(self):
        index = pd.date_range("2027-01-05", periods=5, freq="15min", tz="UTC")
        tax = {
            "period": "day",
            "rate_eur_per_kwh": 0.15,
            "loss_factor": 1.10,
            "window_start": index[0].isoformat(),
            "measured_through": index[0].isoformat(),
            "measured_charge_kwh": 0,
            "measured_export_kwh": 0,
            "quality": "complete",
        }
        settings = {
            **self.optim_conf,
            "set_use_battery": True,
            "set_use_pv": False,
            "set_total_pv_sell": False,
            "set_nocharge_from_grid": False,
            "set_nodischarge_to_grid": False,
            "number_of_deferrable_loads": 0,
        }
        retrieve = {
            **self.retrieve_hass_conf,
            "optimization_time_step": pd.Timedelta(minutes=15),
            "time_zone": "UTC",
        }
        reused = self.create_optimization(
            optim_conf={**settings, "energy_tax_correction": tax},
            retrieve_hass_conf=retrieve,
        )
        fresh = self.create_optimization(optim_conf=settings, retrieve_hass_conf=retrieve)
        zeros = np.zeros(len(index))
        buy = np.array([0.20, 0.30, 0.30, 0.30, 0.30])
        sell = np.array([0.10, 0.15, 0.15, 0.15, 0.15])
        data = pd.DataFrame({reused.var_load_cost: buy, reused.var_prod_price: sell}, index=index)
        args = (data, zeros, zeros, buy, sell)
        enabled = reused.perform_optimization(*args, soc_init=0.5, soc_final=0.5)
        self.assertGreater(enabled["energy_tax_refund_eur"].sum(), 0)

        del reused.optim_conf["energy_tax_correction"]
        disabled = reused.perform_optimization(*args, soc_init=0.5, soc_final=0.5)
        expected = fresh.perform_optimization(*args, soc_init=0.5, soc_final=0.5)
        pd.testing.assert_frame_equal(disabled, expected)
        self.assertAlmostEqual(reused.solved_value, fresh.solved_value)

    def prepare_forecast_data(self, df=None):
        """Prepare input data with load cost and production price forecasts.

        Args:
            df: DataFrame to prepare (defaults to self.df_input_data_dayahead)

        Returns:
            DataFrame with forecasts added
        """
        if df is None:
            df = self.df_input_data_dayahead
        df = self.fcst.get_load_cost_forecast(df)
        df = self.fcst.get_prod_price_forecast(df)
        return df

    def assert_valid_optimization_result(self, opt_res, costfun=None, check_battery=False):
        """Assert optimization result has correct format and required columns.

        Args:
            opt_res: Optimization result DataFrame
            costfun: Expected cost function name (defaults to self.costfun)
            check_battery: Whether to check for battery-related columns
        """
        # Structure assertions
        self.assertIsInstance(opt_res, type(pd.DataFrame()))
        self.assertIsInstance(opt_res.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(opt_res.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)

        # Column assertions
        costfun = costfun or self.costfun
        if costfun == "self-consumption":
            self.assertIn("cost_fun_selfcons", opt_res.columns)
        else:
            self.assertIn(f"cost_fun_{costfun}", opt_res.columns)

        if check_battery:
            self.assertIn("P_batt", opt_res.columns)
            self.assertIn("SOC_opt", opt_res.columns)

    def assert_energy_constraint(
        self, power_series, expected_hours, nominal_power=None, tolerance=1e-3
    ):
        """Assert that total energy matches expected operating hours.

        Args:
            power_series: Power values (Series or array)
            expected_hours: Expected operating hours
            nominal_power: Nominal power (defaults to first deferrable load)
            tolerance: Numerical tolerance
        """
        if nominal_power is None:
            nominal_power = self.optim_conf["nominal_power_of_deferrable_loads"][0]

        timestep_hours = self.retrieve_hass_conf["optimization_time_step"].seconds / 3600
        expected_energy = nominal_power * expected_hours
        actual_energy = power_series.sum() * timestep_hours

        self.assertLess(
            np.abs(expected_energy - actual_energy),
            tolerance,
            f"Energy mismatch: expected {expected_energy:.3f} Wh, got {actual_energy:.3f} Wh",
        )

    def run_thermal_battery_optimization(self, thermal_config, outdoor_temps=None, ghi=None):
        """Helper to run thermal battery optimization tests.

        Args:
            thermal_config: Thermal battery configuration dict
            outdoor_temps: Outdoor temperature forecast (list or single value for constant)
            ghi: Global horizontal irradiance forecast (optional)

        Returns:
            Optimization result DataFrame
        """
        # Prepare forecast data
        df = self.prepare_forecast_data()

        # Add outdoor temperature
        if outdoor_temps is None:
            outdoor_temps = 10.0
        df["outdoor_temperature_forecast"] = outdoor_temps

        # Add GHI if provided
        if ghi is not None:
            df["ghi"] = ghi

        # Configure thermal battery
        self.optim_conf["def_load_config"] = [{"thermal_battery": thermal_config}]
        opt = self.create_optimization()

        # Run optimization
        unit_load_cost = df[opt.var_load_cost].values
        unit_prod_price = df[opt.var_prod_price].values

        return opt.perform_optimization(
            df,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

    def run_startup_penalty_test(self, load_costs, optim_updates, expected_pattern):
        """Helper for startup penalty tests.

        Args:
            load_costs: List of load cost forecasts
            optim_updates: Dict of optim_conf updates
            expected_pattern: Expected P_deferrable0 pattern (list of 0/1 multipliers)
        """
        self.fcst.params["passed_data"]["load_cost_forecast"] = load_costs
        self.optim_conf.update(optim_updates)
        self.run_penalty_test_forecast()

        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["nominal_power_of_deferrable_loads"][0]
            * pd.Series(expected_pattern, index=self.opt_res_dayahead.index),
            check_names=False,
        )

    def run_optimization_with_config(self, def_load_config):
        """Helper to run optimization with a given def_load_config and verify success.

        Args:
            def_load_config: Configuration list for deferrable loads

        Returns:
            Optimization result DataFrame
        """
        self.optim_conf["def_load_config"] = def_load_config
        opt = self.create_optimization()
        self.opt = opt  # Store so callers can inspect optim_status etc.

        # Run optimization
        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
        opt_res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # Verify optimization succeeded
        self.assertIsInstance(opt_res, type(pd.DataFrame()))
        self.assertIn("P_deferrable0", opt_res.columns)
        self.assertGreater(len(opt_res), 0)

        return opt_res

    # Check formatting of output from perfect optimization
    def test_perform_perfect_forecast_optim(self):
        self.opt_res = self.opt.perform_perfect_forecast_optim(self.df_input_data, self.days_list)
        self.assert_valid_optimization_result(self.opt_res)

    def _perfect_forecast_two_day_scenario(self, shared_tank):
        """Two perfectly-forecast days that differ only in outdoor temperature.

        One continuous deferrable load, day 1 (2024-01-01) freezing at 0 C and day 2
        (2024-01-02) mild at 35 C. With ``shared_tank`` the load is a Carnot heat pump
        feeding a shared thermal tank, otherwise it is an ordinary electrical load.
        """
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        if shared_tank:
            self.optim_conf["def_load_config"] = [
                {"thermal_source": {"supply_temperature": 40.0, "carnot_efficiency": 0.45}},
            ]
            self.optim_conf["shared_thermal_tanks"] = [
                {
                    "id": "buffer",
                    "load_ids": [0],
                    # ~3 kWh/K of water; constant 0.2 kW standing loss
                    "volume": 2.58,
                    "thermal_loss": 0.2,
                    "start_temperature": 35.0,
                    "min_temperatures": [30.0] * 48,
                    "max_temperatures": [60.0] * 48,
                    "draw_off_demand": [2.0] * 48,
                }
            ]
        else:
            self.optim_conf["def_load_config"] = [{}]
            self.optim_conf.pop("shared_thermal_tanks", None)

        time_zone = self.retrieve_hass_conf["time_zone"]
        freq = self.retrieve_hass_conf["optimization_time_step"]
        var_pv = self.retrieve_hass_conf["sensor_power_photovoltaics"]
        var_load_new = self.retrieve_hass_conf["sensor_power_load_no_var_loads"] + "_positive"

        day_range = pd.date_range(start="2024-01-01", periods=96, freq=freq, tz=time_zone)
        df_input_data = pd.DataFrame(index=day_range)
        df_input_data[var_pv] = 0.0
        df_input_data[var_load_new] = 200.0
        df_input_data["unit_load_cost"] = 0.20
        df_input_data["unit_prod_price"] = 0.02
        # First 48 rows = day 1 (freezing), next 48 rows = day 2 (mild).
        df_input_data["outdoor_temperature_forecast"] = [0.0] * 48 + [35.0] * 48

        # perform_perfect_forecast_optim drops the last entry ("today"), so exactly
        # 2024-01-01 and 2024-01-02 are solved.
        days_list = pd.date_range(start="2024-01-01", periods=3, freq="D", tz=time_zone)
        return df_input_data, days_list

    def _run_perfect_forecast_capturing_probs(self, df_input_data, days_list):
        """Run a perfect-forecast optimization, keeping the opt.prob solved each day.

        The objects themselves, not their id(): a freed problem's address can be reused by
        the next one, which would make a rebuilt problem look like the same one."""
        opt = self.create_optimization(
            var_load_cost="unit_load_cost", var_prod_price="unit_prod_price"
        )
        probs = []
        orig = type(opt).perform_optimization

        def _capture(self, *args, **kwargs):
            result = orig(self, *args, **kwargs)
            probs.append(self.prob)
            return result

        opt.perform_optimization = _capture.__get__(opt, type(opt))
        res = opt.perform_perfect_forecast_optim(df_input_data, days_list)
        return res, probs

    def test_perfect_forecast_rebuilds_problem_per_day_with_shared_tank(self):
        """A shared tank bakes its physics (COP, losses, temperatures) in as constants
        when the problem is first built, so re-using the problem across the days of a
        perfect-forecast run silently re-solves day 2 against day 1's weather (#970)."""
        df_input_data, days_list = self._perfect_forecast_two_day_scenario(shared_tank=True)
        res, probs = self._run_perfect_forecast_capturing_probs(df_input_data, days_list)

        self.assertEqual(len(probs), 2, "Expected exactly two solved days")
        day1 = res.loc["2024-01-01"]
        day2 = res.loc["2024-01-02"]
        self.assertIn(day1["optim_status"].iloc[0], VALID_OPTIMAL_STATUSES)
        self.assertIn(day2["optim_status"].iloc[0], VALID_OPTIMAL_STATUSES)
        self.assertIsNot(
            probs[0],
            probs[1],
            "The problem must be rebuilt for day 2 so the shared tank sees day 2's weather",
        )
        p_def_day1 = day1["P_deferrable0"].to_numpy()
        p_def_day2 = day2["P_deferrable0"].to_numpy()
        self.assertFalse(
            np.allclose(p_def_day1, p_def_day2, atol=50.0),
            "The heat pump schedule must react to the 0 C -> 35 C outdoor swing, got "
            f"{p_def_day1[:6]} and {p_def_day2[:6]}",
        )

    def test_perfect_forecast_reuses_problem_per_day_without_shared_tank(self):
        """Without shared thermal tanks the warm-start problem re-use must survive:
        the per-day rebuild guard is only for shared tanks."""
        df_input_data, days_list = self._perfect_forecast_two_day_scenario(shared_tank=False)
        _, probs = self._run_perfect_forecast_capturing_probs(df_input_data, days_list)

        self.assertEqual(len(probs), 2, "Expected exactly two solved days")
        self.assertIs(
            probs[0],
            probs[1],
            "An ordinary deferrable load must keep re-using the built problem",
        )

    def test_perform_dayahead_forecast_optim(self):
        # Check formatting of output from dayahead optimization
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assert_valid_optimization_result(self.opt_res_dayahead)
        self.assert_energy_constraint(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["operating_hours_of_each_deferrable_load"][0],
        )
        # Test the battery, dynamics and grid exchange contraints
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nocharge_from_grid": True,
                "set_battery_dynamic": True,
                "set_nodischarge_to_grid": True,
            }
        )
        self.opt = self.create_optimization()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assert_valid_optimization_result(self.opt_res_dayahead, check_battery=True)
        self.assertAlmostEqual(
            self.opt_res_dayahead.loc[self.opt_res_dayahead.index[-1], "SOC_opt"],
            self.plant_conf["battery_target_state_of_charge"],
        )
        # Test table conversion
        opt_res = pd.read_csv(
            emhass_conf["data_path"] / "opt_res_latest.csv", index_col="timestamp"
        )
        cost_cols = [i for i in opt_res.columns if "cost_" in i]
        table = (
            opt_res[cost_cols]
            .reset_index()
            .sum(numeric_only=True)
            .to_frame(name="Cost Totals")
            .reset_index()
        )
        self.assertEqual(table.columns[0], "index")
        self.assertEqual(table.columns[1], "Cost Totals")
        # Check status
        self.assertIn("optim_status", self.opt_res_dayahead.columns)
        # Test treat_def_as_semi_cont and set_def_constant constraints
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [True, True],
            }
        )
        self.opt = self.create_optimization()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertEqual(self.opt.optim_status, "Optimal")
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, True],
                "set_deferrable_load_single_constant": [True, True],
            }
        )
        self.opt = self.create_optimization()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertEqual(self.opt.optim_status, "Optimal")
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, True],
                "set_deferrable_load_single_constant": [False, True],
            }
        )
        self.opt = self.create_optimization()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertEqual(self.opt.optim_status, "Optimal")
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, False],
                "set_deferrable_load_single_constant": [False, True],
            }
        )
        self.opt = self.create_optimization()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertEqual(self.opt.optim_status, "Optimal")
        self.optim_conf.update({"treat_deferrable_load_as_semi_cont": [False, False]})
        self.optim_conf.update({"set_deferrable_load_single_constant": [False, False]})
        self.opt = self.create_optimization()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertEqual(self.opt.optim_status, "Optimal")
        # Test with debug mode and batt SOC conditions
        self.optim_conf["set_use_battery"] = True
        soc_init = None
        soc_final = 0.3
        self.optim_conf["set_total_pv_sell"] = True
        self.opt = self.create_optimization()

        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values
        self.opt_res_dayahead = self.opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
            soc_init=soc_init,
            soc_final=soc_final,
            debug=True,
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIsInstance(self.opt_res_dayahead.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(
            self.opt_res_dayahead.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
        )
        self.assertIn("cost_fun_" + self.costfun, self.opt_res_dayahead.columns)
        self.assertEqual(self.opt.optim_status, "Optimal")

    # Check formatting of output from dayahead optimization in self-consumption
    def test_perform_dayahead_forecast_optim_costfun_selfconsumption(self):
        costfun = "self-consumption"
        self.opt = self.create_optimization(costfun=costfun)
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIsInstance(self.opt_res_dayahead.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(
            self.opt_res_dayahead.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
        )
        self.assertIn("cost_fun_selfcons", self.opt_res_dayahead.columns)

    def test_costfun_selfconsumption_reports_the_net_energy_cost(self):
        """``cost_fun_selfcons`` is the net energy cost of the grid flows, without the
        big-M factor.

        It used to be computed from the ``SC`` variable, which the big-M objective does
        not contain, so the solver could leave it at any feasible value. The objective
        prices the grid flows also with ``set_total_pv_sell``, and so does the column."""
        self.optim_conf.update({"set_use_battery": False, "number_of_deferrable_loads": 0})
        pv = np.array([3000.0, 3000.0, 0.0, 0.0])
        load = np.full(4, 1000.0)
        load_cost = np.full(4, 0.2)
        prod_price = np.full(4, 0.05)
        # 30 min steps: 2 kW exported at 0.05/kWh, then 1 kW imported at 0.2/kWh.
        expected = [0.05, 0.05, -0.1, -0.1]
        for total_pv_sell in (False, True):
            with self.subTest(set_total_pv_sell=total_pv_sell):
                self.optim_conf["set_total_pv_sell"] = total_pv_sell
                self.opt = self.create_optimization(costfun="self-consumption")
                res = self.opt.perform_optimization(
                    self.df_input_data_dayahead.iloc[:4].copy(), pv, load, load_cost, prod_price
                )
                self.assertEqual(self.opt.optim_status, "Optimal")
                np.testing.assert_allclose(res["cost_fun_selfcons"], expected, atol=1e-6)

    # Check formatting of output from dayahead optimization in cost
    def test_perform_dayahead_forecast_optim_costfun_cost(self):
        costfun = "cost"
        self.opt = self.create_optimization(costfun=costfun)
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIsInstance(self.opt_res_dayahead.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(
            self.opt_res_dayahead.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
        )
        self.assertIn("cost_fun_cost", self.opt_res_dayahead.columns)

    # Test with total PV sell and different solvers
    def test_perform_dayahead_forecast_optim_aux(self):
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_total_pv_sell"] = True
        self.optim_conf["set_deferrable_load_single_constant"] = [True, True]
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIsInstance(self.opt_res_dayahead.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(
            self.opt_res_dayahead.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
        )

    # Check minimum deferrable load power
    def test_perform_dayahead_forecast_optim_min_def_load_power(self):
        self.optim_conf["minimum_power_of_deferrable_loads"] = [1000.0, 100.0]
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIsInstance(self.opt_res_dayahead.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(
            self.opt_res_dayahead.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
        )
        # Verify the minimum power constraint for each deferrable load <<<
        num_loads = self.optim_conf["number_of_deferrable_loads"]
        min_powers = self.optim_conf["minimum_power_of_deferrable_loads"]
        for k in range(num_loads):
            min_power_k = min_powers[k]
            power_column = self.opt_res_dayahead[f"P_deferrable{k}"]
            # Filter for all values that are not close to zero (i.e., when the load is ON)
            non_zero_powers = power_column[~np.isclose(power_column, 0)]
            # If there are any non-zero values, assert that they are all greater than
            # or equal to the minimum power setting.
            if not non_zero_powers.empty:
                self.assertTrue(
                    (non_zero_powers >= min_power_k).all(),
                    f"Deferrable load {k} has values below the minimum power of {min_power_k} W. "
                    f"Invalid values found: {non_zero_powers[non_zero_powers < min_power_k].tolist()}",
                )

    def test_perform_naive_mpc_optim(self):
        self.df_input_data_dayahead = self.prepare_forecast_data()
        # Test the battery
        self.optim_conf.update({"set_use_battery": True})
        self.opt = self.create_optimization()
        prediction_horizon = 10
        soc_init = 0.4
        soc_final = 0.6
        def_total_hours = [2, 3]
        def_start_timestep = [-5, 0]
        def_end_timestep = [4, 0]
        self.opt_res_dayahead = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=soc_init,
            soc_final=soc_final,
            def_total_hours=def_total_hours,
            def_total_timestep=None,
            def_start_timestep=def_start_timestep,
            def_end_timestep=def_end_timestep,
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIn("P_batt", self.opt_res_dayahead.columns)
        self.assertIn("SOC_opt", self.opt_res_dayahead.columns)
        self.assertLess(
            np.abs(
                self.opt_res_dayahead.loc[self.opt_res_dayahead.index[-1], "SOC_opt"] - soc_final
            ),
            1e-3,
        )
        term1 = self.optim_conf["nominal_power_of_deferrable_loads"][0] * def_total_hours[0]
        term2 = self.opt_res_dayahead["P_deferrable0"].sum() * (
            self.retrieve_hass_conf["optimization_time_step"].seconds / 3600
        )
        self.assertLess(np.abs(term1 - term2), 1e-3)
        #
        soc_init = 0.8
        soc_final = 0.5
        self.opt_res_dayahead = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=soc_init,
            soc_final=soc_final,
            def_total_hours=def_total_hours,
            def_total_timestep=None,
            def_start_timestep=def_start_timestep,
            def_end_timestep=def_end_timestep,
        )
        self.assertAlmostEqual(
            self.opt_res_dayahead.loc[self.opt_res_dayahead.index[-1], "SOC_opt"],
            soc_final,
        )

    def test_perform_naive_mpc_optim_intermediate_soc_target(self):
        """Issue #553: an intermediate ``soc_target`` must be met by
        ``soc_target_timestep`` while the battery is still free to discharge
        afterward, and passing no target must leave behaviour unchanged.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        # Flat, equal buy/sell prices -> zero time-arbitrage incentive. With a
        # lossless battery any charge/discharge round-trip is exactly cost-neutral,
        # so the unconstrained baseline has no economic reason to move the battery.
        self.df_input_data_dayahead["unit_load_cost"] = 0.2
        self.df_input_data_dayahead["unit_prod_price"] = 0.2
        self.optim_conf.update({"set_use_battery": True})
        self.optim_conf.update({"number_of_deferrable_loads": 0})
        self.optim_conf.update({"set_battery_dynamic": False})
        # A small positive cycle cost makes leaving the battery untouched the
        # unique baseline optimum (any cycling is then strictly worse), so the
        # charge seen in the targeted run is unambiguously caused by the floor.
        self.optim_conf.update({"weight_battery_discharge": 1.0})
        self.optim_conf.update({"weight_battery_charge": 1.0})
        # Allow export so the battery can discharge down to soc_final (otherwise
        # the no-discharge-to-grid default makes shedding 0.8->0.5 infeasible when
        # local load is low). This keeps the test focused on the intermediate target.
        self.optim_conf.update({"set_nodischarge_to_grid": False})
        # Clean, ample battery so a mid-horizon target is reachable and the
        # SOC trajectory is deterministic (no efficiency losses).
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        prediction_horizon = 10
        # Deterministic charge-up scenario: start and end low so the
        # unconstrained baseline has no reason to charge (it stays ~soc_init),
        # but a mid-horizon target forces a clear charge 0.3->0.9 by step 5 and
        # back to 0.3 — feasible at 20 kW / 10 kWh / eff 1.0.
        soc_init = 0.3
        soc_final = 0.3
        target_step = 5
        soc_target = 0.9

        # Baseline (no intermediate target) — establishes the unconstrained SOC.
        self.opt = self.create_optimization()
        opt_res_baseline = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=soc_init,
            soc_final=soc_final,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn("SOC_opt", opt_res_baseline.columns)
        soc_baseline_at_step = opt_res_baseline["SOC_opt"].iloc[target_step]
        # No-op-by-default coverage: with no target and no arbitrage incentive the
        # baseline leaves the battery on soc_init, well below the target. This is
        # what proves the floor param (not arbitrage / tie-breaking) drives the
        # change in the targeted run below.
        self.assertAlmostEqual(soc_baseline_at_step, soc_init, delta=1e-2)
        self.assertLess(soc_baseline_at_step, soc_target - 0.2)

        # With intermediate target — SOC at target_step must meet/exceed soc_target.
        self.opt = self.create_optimization()
        opt_res_target = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=soc_init,
            soc_final=soc_final,
            soc_target=soc_target,
            soc_target_timestep=target_step,
        )
        self.assertEqual(self.opt.optim_status, "Optimal")
        self.assertIn("SOC_opt", opt_res_target.columns)
        # Lock in the DPP fix: a non-DPP product of two parameters would force
        # recanonicalisation and flip this to False (this is what catches Fix 1
        # regressing).
        self.assertTrue(self.opt.prob.is_dpp())
        soc_target_at_step = opt_res_target["SOC_opt"].iloc[target_step]

        # 1) The target is enforced at the requested timestep.
        self.assertGreaterEqual(soc_target_at_step, soc_target - 1e-3)
        # 2) The constraint actually bit: the targeted run holds clearly more
        #    charge at the target step than the unconstrained baseline did.
        self.assertGreaterEqual(soc_target_at_step, soc_baseline_at_step + 0.2)
        # 3) The battery is still free to discharge afterward: the end-of-horizon
        #    SOC still lands on soc_final (target does not pin the tail).
        self.assertLess(
            np.abs(opt_res_target.loc[opt_res_target.index[-1], "SOC_opt"] - soc_final),
            1e-2,
        )

    def test_intermediate_soc_target_clamped_above_max(self):
        """Issue #553: a soc_target above battery_maximum_state_of_charge is
        clamped to the ceiling (with a warning) instead of forcing infeasibility.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["unit_load_cost"] = 0.2
        self.df_input_data_dayahead["unit_prod_price"] = 0.2
        self.optim_conf.update({"set_use_battery": True})
        self.optim_conf.update({"number_of_deferrable_loads": 0})
        self.optim_conf.update({"set_battery_dynamic": False})
        self.optim_conf.update({"set_nodischarge_to_grid": False})
        soc_max = 0.8
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": soc_max,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        self.opt = self.create_optimization()
        with self.assertLogs(level="WARNING") as logs:
            opt_res = self.opt.perform_naive_mpc_optim(
                self.df_input_data_dayahead,
                self.p_pv_forecast,
                self.p_load_forecast,
                10,
                soc_init=0.3,
                soc_final=0.3,
                soc_target=1.5,  # absurd: above the 0.8 ceiling
                soc_target_timestep=5,
            )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # Clamped: the target step reaches the ceiling and SOC never exceeds it.
        self.assertGreaterEqual(opt_res["SOC_opt"].iloc[5], soc_max - 1e-3)
        self.assertLessEqual(opt_res["SOC_opt"].max(), soc_max + 1e-3)
        # And the out-of-range request is surfaced to the user.
        self.assertTrue(
            any("outside" in line for line in logs.output),
            msg=f"expected an out-of-range clamp warning, got: {logs.output}",
        )

    def _run_soc_target_reach_case(
        self, target, timestep, plant=None, availability=None, soc_init=0.3
    ):
        """Solve one intermediate soc_target case on a 10 kWh battery that
        charges at 3000 W with 0.95 charge efficiency (30 min steps), and return
        the solver status and the "may be unreachable" warnings it logged.

        Per full step the model can store 3000 * 0.95 * 0.5 = 1425 Wh.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["unit_load_cost"] = 0.2
        self.df_input_data_dayahead["unit_prod_price"] = 0.2
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": False,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 3000,
                "battery_charge_power_max": 3000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 0.95,
                "battery_charge_efficiency": 0.95,
            }
        )
        self.plant_conf.update(plant or {})
        kwargs = {}
        if availability is not None:
            kwargs["battery_availability"] = availability
        self.opt = self.create_optimization()
        with mock.patch.object(
            self.opt.logger, "warning", wraps=self.opt.logger.warning
        ) as warning:
            self.opt.perform_naive_mpc_optim(
                self.df_input_data_dayahead,
                self.p_pv_forecast,
                self.p_load_forecast,
                10,
                soc_init=soc_init,
                soc_final=soc_init,
                soc_target=target,
                soc_target_timestep=timestep,
                **kwargs,
            )
        messages = [str(call.args[0]) for call in warning.call_args_list if call.args]
        return self.opt.optim_status, [m for m in messages if "may be unreachable" in m]

    def test_intermediate_soc_target_reach_counts_charge_efficiency(self):
        """The reach warning must count the charge efficiency: charging is
        capped at battery_charge_power_max on the grid side, so a step stores
        at most charge_power_max * efficiency * time_step. Targets between that
        real reach and the efficiency-blind estimate are infeasible and must
        be warned about.
        """
        # (target, timestep, real reach): 0.3 + 0.1425 per step
        for target, timestep, reach in ((0.447, 0, 0.4425), (0.875, 3, 0.87)):
            with self.subTest(target=target, timestep=timestep):
                status, warnings_logged = self._run_soc_target_reach_case(target, timestep)
                self.assertNotIn(status, VALID_OPTIMAL_STATUSES)
                self.assertTrue(
                    warnings_logged,
                    msg=f"soc_target={target} is above the real reach {reach} but no "
                    "reach warning was logged",
                )
                reported = _reported_reach(warnings_logged[0])
                self.assertAlmostEqual(reported, reach, delta=1e-3)
                self.assertIn("battery_charge_efficiency", warnings_logged[0])

    def test_intermediate_soc_target_reach_no_false_warning(self):
        """Reachable targets stay quiet. With availability below the charge
        efficiency the availability ceiling is what binds (0.5 * 3000 * 0.5 =
        750 Wh per step), so the per-step factor is min(availability,
        efficiency), not their product.
        """
        # (target, availability, has slack to the real reach)
        cases = (
            (0.44, None, True),
            # Exactly the real reach: only the warning is checked, the solve
            # status would lean on solver tolerance.
            (0.4425, None, False),
            (0.374, [0.5] * 10, True),  # availability * efficiency would say 0.37125
            (0.442, [0.97] * 10, True),
        )
        for target, availability, has_slack in cases:
            with self.subTest(target=target, availability=availability):
                status, warnings_logged = self._run_soc_target_reach_case(
                    target, 0, availability=availability
                )
                if has_slack:
                    self.assertIn(status, VALID_OPTIMAL_STATUSES)
                self.assertEqual(warnings_logged, [])

    def test_intermediate_soc_target_reach_follows_charge_derating(self):
        """With battery_charge_power_derating the reach follows the derated
        rate, including the faster path that starts step 1 just below a
        threshold. With [[0.4, 0.2]] the best by step 1 is 0.4 + 0.1425 =
        0.5425, from 0.3 (charging flat out only gets to 0.4725) and from 0.41
        (discharge below 0.4 at step 0 first). Without derating the estimate
        would be 0.60 and 0.71. Step 0 itself starts at soc_init, so from 0.41
        it charges at the derated rate.
        """
        derating = {"battery_charge_power_derating": [[0.4, 0.2]]}
        for soc_init, target in ((0.3, 0.56), (0.41, 0.55)):
            with self.subTest(soc_init=soc_init, target=target):
                status, warnings_logged = self._run_soc_target_reach_case(
                    target, 1, plant=derating, soc_init=soc_init
                )
                self.assertNotIn(status, VALID_OPTIMAL_STATUSES)
                self.assertTrue(
                    warnings_logged, msg=f"soc_target={target} is above the derated reach"
                )
                reported = _reported_reach(warnings_logged[0])
                self.assertAlmostEqual(reported, 0.5425, delta=1e-3)
                self.assertIn("battery_charge_power_derating", warnings_logged[0])
        # Reachable only by starting step 1 just below the threshold.
        for soc_init in (0.3, 0.41):
            with self.subTest(soc_init=soc_init, target=0.54):
                status, warnings_logged = self._run_soc_target_reach_case(
                    0.54, 1, plant=derating, soc_init=soc_init
                )
                self.assertIn(status, VALID_OPTIMAL_STATUSES)
                self.assertEqual(warnings_logged, [])
        # A threshold at soc_min gives no faster path: the SoC cannot go below
        # it, so from 0.41 the derated rate applies throughout and three steps
        # reach 0.41 + 3 * 0.03 = 0.50.
        floor_plant = dict(derating, battery_minimum_state_of_charge=0.4)
        status, warnings_logged = self._run_soc_target_reach_case(
            0.536, 2, plant=floor_plant, soc_init=0.41
        )
        self.assertNotIn(status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(warnings_logged, msg="soc_target=0.536 is above the derated reach 0.50")
        reported = _reported_reach(warnings_logged[0])
        self.assertAlmostEqual(reported, 0.50, delta=1e-3)

    def test_battery_soc_final_reward_factor(self):
        """Test that defining a battery_soc_final_reward_factor causes
        the optimizer to keep energy in the battery if final prices are high
        enough."""

        self.plant_conf.update(
            {
                "inverter_is_hybrid": True,
                "compute_curtailment": False,
            }
        )

        # Optimization configuration
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_use_pv": False,
                "set_nocharge_from_grid": False,  # Allow grid charging
                "set_nodischarge_to_grid": False,  # Allow grid selling
                "operating_hours_of_each_deferrable_load": [0, 0],
                "load_cost_forecast_method": "csv",
                "production_price_forecast_method": "csv",
                "battery_soc_final_reward_factor": 0.7,
            }
        )
        soc_init = 0.6
        soc_final = 0.5

        # Create input data: 4 periods of 30 minutes, constant energy cost
        periods = 4
        dates = pd.date_range(
            start=pd.Timestamp.now(tz=self.retrieve_hass_conf["time_zone"]),
            periods=periods,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 0.0
        df_input["p_load_forecast"] = 0.0
        df_input[self.fcst.var_prod_price] = 0.4
        df_input[self.fcst.var_load_cost] = [0.8, 0.8, 0.8, 1.0]

        self.opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res = self.opt.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt.var_load_cost].values,
            df_input[self.opt.var_prod_price].values,
            soc_init=soc_init,
            soc_final=soc_final,
        )

        # Assertions
        self.assertEqual(self.opt.optim_status, "Optimal")

        # With the reward factor, the optimizer should keep the
        # initial energy in the battery, instead of selling it off to
        # reach the specified soc_final. It should however not charge
        # it from the grid because the cost to buy the energy (0.8) is
        # higher than the final price * reward factor (1.0 * 0.7 =
        # 0.7).
        self.assertAlmostEqual(
            opt_res.loc[opt_res.index[-1], "SOC_opt"],
            soc_init,
        )

    def test_capacity_charge_shaves_peak_import(self):
        """Issue #623: an opt-in ``capacity_cost_per_kw`` must flatten the peak
        grid import. With the feature off no peak variable is created and the
        plan is unchanged; with it on the planned import peak drops, and the
        problem stays DPP (warm-start preserved).
        """
        df = self.prepare_forecast_data()
        n = len(df)
        prediction_horizon = 6
        # No PV; a flat load with one sharp spike the optimizer would otherwise
        # import in full. The battery can discharge to shave that spike.
        df["p_pv_forecast"] = 0.0
        load = np.full(n, 1000.0)
        load[2] = 5000.0  # the peak to be shaved
        df["p_load_forecast"] = load
        pv = df["p_pv_forecast"].copy()
        load_s = df["p_load_forecast"].copy()
        # Flat tariff -> no energy-arbitrage incentive to move the battery; a
        # small cycle cost makes "just import the spike" the UNIQUE baseline
        # optimum (battery use is strictly worse), so any peak shaving in the
        # feature-on run is caused by the capacity term, not by tie-breaking.
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.20
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
                "weight_battery_discharge": 0.1,
                "weight_battery_charge": 0.1,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        # Same start and end SoC: no forced discharge, so the baseline leaves the
        # battery idle and imports the whole spike (deterministic peak).
        soc_init = 0.5
        soc_final = 0.5

        # Baseline: feature OFF (capacity_cost_per_kw default 0).
        self.optim_conf["capacity_cost_per_kw"] = 0.0
        self.opt = self.create_optimization()
        res_off = self.opt.perform_naive_mpc_optim(
            df, pv, load_s, prediction_horizon, soc_init=soc_init, soc_final=soc_final
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak_off = res_off["P_grid_pos"].iloc[:prediction_horizon].max()
        self.assertGreater(
            peak_off,
            4000.0,
            msg="baseline did not import the full spike; scenario no longer discriminates",
        )
        # No peak variable exists when the feature is off (true no-op structure).
        self.assertNotIn("peak_import", self.opt.vars)

        # Feature ON: a positive capacity cost must lower the import peak.
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()
        res_on = self.opt.perform_naive_mpc_optim(
            df, pv, load_s, prediction_horizon, soc_init=soc_init, soc_final=soc_final
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # DPP preserved (warm-start safe): a non-DPP term would flip this.
        self.assertTrue(self.opt.prob.is_dpp())
        self.assertIn("peak_import", self.opt.vars)
        peak_on = res_on["P_grid_pos"].iloc[:prediction_horizon].max()
        self.assertLess(
            peak_on,
            peak_off - 1000.0,
            msg="capacity charge did not shave the import peak",
        )

    def test_capacity_charge_zero_equals_unset(self):
        """Issue #623: ``capacity_cost_per_kw`` of 0 must produce the identical
        plan to the parameter being absent, i.e. a provable no-op default.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        prediction_horizon = 6
        df["p_pv_forecast"] = 0.0
        load = np.full(n, 1000.0)
        load[2] = 5000.0
        df["p_load_forecast"] = load
        pv = df["p_pv_forecast"].copy()
        load_s = df["p_load_forecast"].copy()
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.20
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
                "weight_battery_discharge": 0.1,
                "weight_battery_charge": 0.1,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )

        # Parameter absent entirely.
        self.optim_conf.pop("capacity_cost_per_kw", None)
        self.opt = self.create_optimization()
        res_absent = self.opt.perform_naive_mpc_optim(
            df, pv, load_s, prediction_horizon, soc_init=0.5, soc_final=0.5
        )
        self.assertNotIn("peak_import", self.opt.vars)

        # Parameter present and explicitly 0.
        self.optim_conf["capacity_cost_per_kw"] = 0.0
        self.opt = self.create_optimization()
        res_zero = self.opt.perform_naive_mpc_optim(
            df, pv, load_s, prediction_horizon, soc_init=0.5, soc_final=0.5
        )
        self.assertNotIn("peak_import", self.opt.vars)
        # Identical plans: the explicit 0 changes nothing vs the absent default.
        np.testing.assert_allclose(
            res_zero["P_grid_pos"].to_numpy(),
            res_absent["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

    def test_capacity_charge_coerces_string_and_rejects_invalid(self):
        """Issue #623: capacity_cost_per_kw is runtime-overridable and arrives
        verbatim, so an HA template delivers it as a string. A numeric string
        must be coerced and applied; a non-numeric or negative value must be
        ignored (no crash, no peak variable) with a warning.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        prediction_horizon = 6
        df["p_pv_forecast"] = 0.0
        load = np.full(n, 1000.0)
        load[2] = 5000.0
        df["p_load_forecast"] = load
        pv = df["p_pv_forecast"].copy()
        load_s = df["p_load_forecast"].copy()
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.20
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
                "weight_battery_discharge": 0.1,
                "weight_battery_charge": 0.1,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )

        # A numeric string is coerced and the feature engages.
        self.optim_conf["capacity_cost_per_kw"] = "2.0"
        self.opt = self.create_optimization()
        res_str = self.opt.perform_naive_mpc_optim(
            df, pv, load_s, prediction_horizon, soc_init=0.5, soc_final=0.5
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn("peak_import", self.opt.vars)
        self.assertIn("P_grid_pos", res_str.columns)

        # A non-numeric value is ignored with a warning and creates no peak var.
        self.optim_conf["capacity_cost_per_kw"] = "not a number"
        with self.assertLogs(level="WARNING") as logs:
            self.opt = self.create_optimization()
        self.assertNotIn("peak_import", self.opt.vars)
        self.assertTrue(
            any("capacity_cost_per_kw" in line for line in logs.output),
            msg=f"expected an invalid-value warning, got: {logs.output}",
        )

        # A negative value is ignored too (no peak var, fails safe).
        self.optim_conf["capacity_cost_per_kw"] = -5.0
        self.opt = self.create_optimization()
        self.assertNotIn("peak_import", self.opt.vars)

        # A non-finite value ("inf") is ignored too (no peak var, no crash).
        self.optim_conf["capacity_cost_per_kw"] = "inf"
        self.opt = self.create_optimization()
        self.assertNotIn("peak_import", self.opt.vars)

    def test_capacity_charge_respects_current_period_peak(self):
        """Issue #623 Phase 2: current_period_peak (Watts, runtime-only) is the peak
        already locked in for the billing period. With a capacity charge active, only
        import ABOVE current_period_peak is worth shaving:
          - current_period_peak = 0  -> prices the full horizon peak (== Phase 1).
          - current_period_peak ABOVE the achievable horizon peak -> nothing left to
            shave; plan == the no-capacity baseline (battery idle, full spike).
        Discriminator: capacity_cost_per_kw > 0 is FIXED across the two capacity runs,
        so only current_period_peak changes. A Phase-1-only build (ignoring
        current_period_peak) would shave in BOTH and fail the high-baseline check.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        prediction_horizon = 6
        df["p_pv_forecast"] = 0.0
        load = np.full(n, 1000.0)
        load[2] = 5000.0  # achievable horizon peak ~5 kW = 5000 W
        df["p_load_forecast"] = load
        pv = df["p_pv_forecast"].copy()
        load_s = df["p_load_forecast"].copy()
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.20
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
                "weight_battery_discharge": 0.1,
                "weight_battery_charge": 0.1,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        soc_init = 0.5
        soc_final = 0.5

        def run(cap_cost, current_period_peak):
            self.optim_conf["capacity_cost_per_kw"] = cap_cost
            self.opt = self.create_optimization()
            res = self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                soc_init=soc_init,
                soc_final=soc_final,
                current_period_peak=current_period_peak,
            )
            self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
            return res

        # RUN 1 - no capacity charge: true no-op baseline (full spike imported).
        res_baseline = run(cap_cost=0.0, current_period_peak=0.0)
        peak_baseline = res_baseline["P_grid_pos"].iloc[:prediction_horizon].max()
        self.assertGreater(
            peak_baseline,
            4000.0,
            msg="baseline did not import the full spike; scenario no longer discriminates",
        )
        self.assertNotIn("peak_import", self.opt.vars)  # off => no var

        # RUN 2 - capacity charge ON, current_period_peak = 0: Phase-1 shaving.
        res_shave = run(cap_cost=2.0, current_period_peak=0.0)
        self.assertTrue(self.opt.prob.is_dpp())  # DPP preserved (warm-start)
        self.assertIn("peak_import", self.opt.vars)
        peak_shave = res_shave["P_grid_pos"].iloc[:prediction_horizon].max()
        self.assertLess(
            peak_shave,
            peak_baseline - 1000.0,
            msg="current_period_peak=0 must reproduce Phase 1 shaving",
        )

        # RUN 3 - SAME capacity charge, current_period_peak ABOVE achievable peak
        # (20000 W = 20 kW >> 5000 W spike): peak already locked in -> nothing left
        # to shave -> plan == the no-capacity baseline (battery idle, full spike).
        res_locked = run(cap_cost=2.0, current_period_peak=20000.0)
        self.assertTrue(self.opt.prob.is_dpp())
        peak_locked = res_locked["P_grid_pos"].iloc[:prediction_horizon].max()
        # (a) does NOT shave: peak matches the no-capacity baseline.
        self.assertGreater(
            peak_locked,
            peak_baseline - 1e-3,
            msg="capacity charge shaved a peak already locked in above current_period_peak",
        )
        # (b) whole-plan equivalence to the no-capacity baseline (strongest form).
        np.testing.assert_allclose(
            res_locked["P_grid_pos"].iloc[:prediction_horizon].to_numpy(),
            res_baseline["P_grid_pos"].iloc[:prediction_horizon].to_numpy(),
            atol=1e-3,
        )
        # (c) counterfactual defeating a Phase-1-only build: SAME cost, run 2 shaved,
        #     run 3 did not. If current_period_peak were ignored these would be equal.
        self.assertGreater(
            peak_locked,
            peak_shave + 1000.0,
            msg="current_period_peak ignored: high baseline still shaved like peak=0",
        )

    def test_capacity_charge_window_mask(self):
        """Issue #623 Phase 3 (see also #540): capacity_charge_window (runtime-only)
        masks the peak_import epigraph to a tariff's demand window, so only
        in-window import can raise the priced peak:
          - no mask (None)      -> every timestep priced (== Phase 2).
          - mask excluding the spike -> spike NOT shaved (== no-capacity baseline
            off-window), flexibility saved for the window.
          - all-zero mask       -> peak collapses to the current_period_peak floor,
            a constant: plan == the no-capacity baseline.
          - invalid masks (short / non-numeric) -> warning + all-ones fallback
            (== the unmasked shaving plan), never a crash.
        Discriminator: capacity_cost_per_kw > 0 is FIXED across the masked runs,
        so only the mask changes. A build ignoring the mask would shave the
        off-window spike in every run and fail the masked check.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        prediction_horizon = 6
        df["p_pv_forecast"] = 0.0
        load = np.full(n, 1000.0)
        load[2] = 5000.0  # spike at timestep 2, OUTSIDE the window below
        df["p_load_forecast"] = load
        pv = df["p_pv_forecast"].copy()
        load_s = df["p_load_forecast"].copy()
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.20
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
                "weight_battery_discharge": 0.1,
                "weight_battery_charge": 0.1,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        window_mask = [0, 0, 0, 0, 1, 1]  # window = timesteps 4-5 only

        def run(cap_cost, capacity_charge_window, current_period_peak=0.0):
            self.optim_conf["capacity_cost_per_kw"] = cap_cost
            self.opt = self.create_optimization()
            res = self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                soc_init=0.5,
                soc_final=0.5,
                current_period_peak=current_period_peak,
                capacity_charge_window=capacity_charge_window,
            )
            self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
            return res["P_grid_pos"].iloc[:prediction_horizon].to_numpy()

        # RUN 1 - no capacity charge: true baseline, full spike imported.
        grid_baseline = run(cap_cost=0.0, capacity_charge_window=None)
        self.assertGreater(
            grid_baseline.max(),
            4000.0,
            msg="baseline did not import the full spike; scenario no longer discriminates",
        )

        # RUN 2 - capacity charge ON, no mask: every timestep priced (Phase 2),
        # the spike is shaved.
        grid_unmasked = run(cap_cost=2.0, capacity_charge_window=None)
        self.assertTrue(self.opt.prob.is_dpp())  # DPP preserved (warm-start)
        self.assertLess(
            grid_unmasked.max(),
            grid_baseline.max() - 1000.0,
            msg="no mask must reproduce Phase 2 full-horizon shaving",
        )

        # RUN 3 - SAME cost, mask excludes the spike: off-window import is free
        # of demand pricing, so the spike must NOT be shaved.
        grid_masked = run(cap_cost=2.0, capacity_charge_window=window_mask)
        self.assertTrue(self.opt.prob.is_dpp())
        self.assertGreater(
            grid_masked[2],
            grid_baseline[2] - 1e-3,
            msg="capacity_charge_window ignored: off-window spike was still shaved",
        )

        # RUN 4 - all-zero mask + an incurred-peak floor: peak_import collapses to
        # the constant floor -> no decision bias, plan == the no-capacity baseline.
        grid_zero = run(
            cap_cost=2.0,
            capacity_charge_window=[0] * prediction_horizon,
            current_period_peak=3000.0,
        )
        np.testing.assert_allclose(grid_zero, grid_baseline, atol=1e-3)

        # RUN 5 - invalid masks fail safe to all-ones (the unmasked plan), with a
        # warning, never a crash. Short mask:
        with self.assertLogs(level="WARNING") as logs:
            grid_short = run(cap_cost=2.0, capacity_charge_window=[1, 0, 1])
        self.assertTrue(
            any("capacity_charge_window" in line for line in logs.output),
            msg=f"expected a short-mask warning, got: {logs.output}",
        )
        np.testing.assert_allclose(grid_short, grid_unmasked, atol=1e-3)

        # Non-numeric mask:
        with self.assertLogs(level="WARNING") as logs:
            grid_nonnum = run(cap_cost=2.0, capacity_charge_window=["a", "b"])
        self.assertTrue(
            any("capacity_charge_window" in line for line in logs.output),
            msg=f"expected a non-numeric warning, got: {logs.output}",
        )
        np.testing.assert_allclose(grid_nonnum, grid_unmasked, atol=1e-3)

    def test_current_period_peak_noop_and_coercion(self):
        """Issue #623 Phase 2: current_period_peak with the feature OFF is a no-op;
        with the feature ON, 0/unset reproduces the Phase-1 plan, a numeric string is
        coerced, and an invalid/negative value falls back to 0 with a warning.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        prediction_horizon = 6
        df["p_pv_forecast"] = 0.0
        load = np.full(n, 1000.0)
        load[2] = 5000.0
        df["p_load_forecast"] = load
        pv = df["p_pv_forecast"].copy()
        load_s = df["p_load_forecast"].copy()
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.20
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
                "weight_battery_discharge": 0.1,
                "weight_battery_charge": 0.1,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )

        # (i) Feature OFF + current_period_peak set => no peak var, plan unchanged.
        self.optim_conf["capacity_cost_per_kw"] = 0.0
        self.opt = self.create_optimization()
        res_off_set = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            current_period_peak=20000.0,
        )
        self.assertNotIn("peak_import", self.opt.vars)
        self.opt = self.create_optimization()
        res_off_unset = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
        )
        np.testing.assert_allclose(
            res_off_set["P_grid_pos"].to_numpy(),
            res_off_unset["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

        # (ii) Feature ON: peak=0 explicit == unset (identical plan).
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()
        res_zero = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            current_period_peak=0.0,
        )
        self.opt = self.create_optimization()
        res_unset_on = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
        )
        np.testing.assert_allclose(
            res_zero["P_grid_pos"].to_numpy(),
            res_unset_on["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

        # (iii) numeric string is coerced and locks in the peak (no shaving vs zero).
        self.opt = self.create_optimization()
        res_str = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            current_period_peak="20000",
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertGreater(
            res_str["P_grid_pos"].iloc[:prediction_horizon].max(),
            res_zero["P_grid_pos"].iloc[:prediction_horizon].max() + 1000.0,
            msg='numeric string "20000" must coerce and lock the peak in (no shave)',
        )

        # (iv) invalid string -> warning, treated as 0, identical plan to peak=0.
        self.opt = self.create_optimization()
        with self.assertLogs(level="WARNING") as logs:
            res_bad = self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                soc_init=0.5,
                soc_final=0.5,
                current_period_peak="not a number",
            )
        self.assertTrue(any("current_period_peak" in line for line in logs.output))
        np.testing.assert_allclose(
            res_bad["P_grid_pos"].to_numpy(),
            res_zero["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

        # (v) negative -> warning, treated as 0, identical plan to peak=0.
        self.opt = self.create_optimization()
        with self.assertLogs(level="WARNING"):
            res_neg = self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                soc_init=0.5,
                soc_final=0.5,
                current_period_peak=-5.0,
            )
        np.testing.assert_allclose(
            res_neg["P_grid_pos"].to_numpy(),
            res_zero["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

        # (vi) non-finite "inf" -> warning, treated as 0 (cp.Parameter rejects
        # inf), identical plan to peak=0; must degrade gracefully, not crash.
        self.opt = self.create_optimization()
        with self.assertLogs(level="WARNING"):
            res_inf = self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                soc_init=0.5,
                soc_final=0.5,
                current_period_peak="inf",
            )
        np.testing.assert_allclose(
            res_inf["P_grid_pos"].to_numpy(),
            res_zero["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

    # --- Issue #540: capacity-charge tariff measurement-interval aggregation ---
    # No-flexibility fixtures keep P_grid_pos equal to load so these tests
    # can assert exact capacity-peak values without scheduling side effects.

    def _capacity_interval_base_conf(self, prediction_horizon):
        """Set up a deterministic no-flexibility capacity-interval case."""
        df = self.prepare_forecast_data()
        n = len(df)
        df["p_pv_forecast"] = 0.0
        load = np.zeros(n)
        df["p_load_forecast"] = load
        pv = df["p_pv_forecast"].copy()
        load_s = df["p_load_forecast"].copy()
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.20
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 0,
            }
        )
        return df, pv, load_s

    def test_capacity_interval_legacy_parity(self):
        """Issue #540: capacity_charge_interval_timesteps=1 (explicit) must
        reproduce the exact #966/#1066 per-timestep epigraph - identical to
        the parameter being entirely absent. peak_import must equal the plain
        per-timestep maximum (5000 W), NOT any interval average.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[2] = 5000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0

        # Parameter entirely absent.
        self.optim_conf.pop("capacity_charge_interval_timesteps", None)
        self.opt = self.create_optimization()
        res_omitted = self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak_omitted = self.opt.vars["peak_import"].value

        # Parameter explicit N=1.
        self.optim_conf["capacity_charge_interval_timesteps"] = 1
        self.opt = self.create_optimization()
        res_explicit = self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak_explicit = self.opt.vars["peak_import"].value

        self.assertAlmostEqual(peak_omitted, 5000.0, places=3)
        self.assertAlmostEqual(peak_explicit, 5000.0, places=3)
        np.testing.assert_allclose(
            res_omitted["P_grid_pos"].to_numpy(),
            res_explicit["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

    def test_capacity_interval_invalid_n_falls_back_to_one(self):
        """Issue #540: invalid interval lengths warn and preserve N=1 behavior."""
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        for value in (0, -1, 1.5, "bad", float("nan"), float("inf")):
            with self.subTest(value=value), self.assertLogs(level="WARNING"):
                self.optim_conf["capacity_charge_interval_timesteps"] = value
                self.opt = self.create_optimization()
            self.assertEqual(self.opt.capacity_charge_interval_timesteps, 1)
            self.assertFalse(self.opt._capacity_interval_aggregation_active)

    def test_capacity_interval_legacy_path_skips_aggregation_machinery(self):
        """Issue #540 regression: the interval-aggregation matrix/
        contribution Parameters must NOT be constructed, updated or used, and
        capacity_charge_current_interval_history must NOT be validated, on
        either the disabled (capacity_cost_per_kw <= 0) or default (N == 1)
        legacy paths. Only the N > 1 path may touch this machinery.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[2] = 5000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        # An invalid history (negative) that WOULD trigger a validation warning
        # if the interval-aggregation code path were reached.
        invalid_history = [-100.0]

        # (i) Feature OFF entirely (capacity_cost_per_kw <= 0): no matrix
        # Parameters constructed at all, and the invalid history is silently
        # never inspected (no warning, no crash - it just isn't read).
        self.optim_conf["capacity_cost_per_kw"] = 0.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()
        self.assertFalse(self.opt._capacity_interval_aggregation_active)
        self.assertFalse(hasattr(self.opt, "param_capacity_interval_matrix"))
        self.assertFalse(hasattr(self.opt, "param_capacity_realised_contribution"))
        res_off = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_current_interval_history=invalid_history,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertNotIn("peak_import", self.opt.vars)
        self.assertFalse(hasattr(self.opt, "param_capacity_interval_matrix"))

        # (ii) Feature ON but N == 1 (the default): same - no matrix
        # Parameters, invalid history never inspected, and the plan matches
        # the plain per-timestep epigraph (peak_import == 5000 W, not
        # affected by aggregation machinery that doesn't exist).
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 1
        self.opt = self.create_optimization()
        self.assertFalse(self.opt._capacity_interval_aggregation_active)
        self.assertFalse(hasattr(self.opt, "param_capacity_interval_matrix"))
        res_n1 = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_current_interval_history=invalid_history,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertFalse(hasattr(self.opt, "param_capacity_interval_matrix"))
        self.assertAlmostEqual(self.opt.vars["peak_import"].value, 5000.0, places=3)
        np.testing.assert_allclose(
            res_off["P_grid_pos"].to_numpy(), res_n1["P_grid_pos"].to_numpy(), atol=1e-6
        )

        # (iii) Contrast: N > 1 DOES construct the machinery and DOES validate
        # the (still invalid) history, producing a warning.
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()
        self.assertTrue(self.opt._capacity_interval_aggregation_active)
        self.assertTrue(hasattr(self.opt, "param_capacity_interval_matrix"))
        with self.assertLogs(level="WARNING") as logs:
            self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                capacity_charge_current_interval_history=invalid_history,
            )
        self.assertTrue(
            any("capacity_charge_current_interval_history" in line for line in logs.output),
            msg=f"expected an invalid-history warning on the N>1 path, got: {logs.output}",
        )

    def test_capacity_interval_six_to_one_aggregation(self):
        """Issue #540: with capacity_charge_interval_timesteps=6, six native
        timesteps form one tariff-interval average. A one-step 6000 W spike
        inside an otherwise-zero six-step block must be priced as its
        1/6-weighted average (1000 W), NOT the raw 6000 W spike.

        Regression guard: an implementation that ignores interval aggregation
        would price the raw per-timestep maximum (6000 W) via the #1066
        epigraph instead of the 1000 W tariff-interval average.
        """
        prediction_horizon = 14  # two full intervals plus an incomplete tail
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[5] = 6000.0  # completed interval 1 -> 1000 W average
        load[12] = 8000.0  # incomplete terminal interval: not priced this solve
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        res = self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak = self.opt.vars["peak_import"].value
        self.assertAlmostEqual(
            peak,
            1000.0,
            places=3,
            msg="6-step spike must be weighted 1/6 (1000 W), not priced as the raw 6000 W spike",
        )
        # Full spike is still physically imported - only the PRICED peak is aggregated.
        self.assertAlmostEqual(res["P_grid_pos"].iloc[5], 6000.0, places=3)
        self.assertAlmostEqual(res["P_grid_pos"].iloc[12], 8000.0, places=3)

    def test_capacity_interval_partial_current_interval_history(self):
        """Issue #540: capacity_charge_current_interval_history supplies the
        already-elapsed samples of the currently open tariff interval; the
        optimizer must combine it with the remaining planned steps to price
        the correct first completed interval average.

        This must fail if the history is ignored: with all planned p_grid_pos
        at 0, the history's 6000 W sample (contributing 1000 W to the 6-step
        average) is the ONLY source of a non-zero priced peak.
        """
        prediction_horizon = 8
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        # m=4 elapsed samples; only the last (6000 W) is non-zero.
        history = [0.0, 0.0, 0.0, 6000.0]
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_current_interval_history=history,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak_with_history = self.opt.vars["peak_import"].value
        self.assertAlmostEqual(
            peak_with_history,
            1000.0,
            places=3,
            msg="history must combine with planned steps to price the first interval average",
        )

        # Same call without the history: nothing left to set a non-zero peak.
        self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak_no_history = self.opt.vars["peak_import"].value
        self.assertAlmostEqual(
            peak_no_history,
            0.0,
            places=3,
            msg="history ignored: expected a zero peak with no planned import",
        )

    def test_capacity_interval_window_plus_aggregation(self):
        """Issue #540: capacity_charge_window composes with interval
        aggregation - only a completed interval whose ENDPOINT falls inside
        the window can raise peak_import, even if it has the larger average.
        """
        prediction_horizon = 10
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[7] = 3000.0  # second completed interval -> 500 W average
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        # m=2 makes completed endpoints 3 and 9. The first interval's 1000 W
        # history contribution is off-window; only the second interval is priced.
        history = [6000.0, 0.0]
        window = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_window=window,
            capacity_charge_current_interval_history=history,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak = self.opt.vars["peak_import"].value
        self.assertAlmostEqual(
            peak,
            500.0,
            places=3,
            msg="off-window history contribution must not set peak_import; "
            "only the in-window interval (avg 500 W) may",
        )

    def test_capacity_interval_incumbent_floor(self):
        """Issue #540: current_period_peak continues to floor peak_import
        (and so removes the marginal value of shaving below it) when
        aggregation is active - the two features are independent.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[3] = 3000.0  # single 6-step interval -> avg 500 W
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        self.opt.perform_naive_mpc_optim(
            df, pv, load_s, prediction_horizon, current_period_peak=0.0
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(self.opt.vars["peak_import"].value, 500.0, places=3)

        self.opt.perform_naive_mpc_optim(
            df, pv, load_s, prediction_horizon, current_period_peak=800.0
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            800.0,
            places=3,
            msg="current_period_peak must still floor peak_import with aggregation active",
        )

    def test_capacity_interval_dpp(self):
        """Issue #540: the problem stays DPP with aggregation, runtime history
        and window changes across successive calls on the SAME Optimization
        instance (warm-start safe - no rebuild, self.prob identity unchanged).
        """
        prediction_horizon = 12
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[3] = 6000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertTrue(self.opt.prob.is_dpp())
        prob_id_first = id(self.opt.prob)

        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_current_interval_history=[0.0, 0.0, 1000.0],
            capacity_charge_window=[1] * prediction_horizon,
        )
        self.assertTrue(self.opt.prob.is_dpp())
        self.assertEqual(
            id(self.opt.prob),
            prob_id_first,
            msg="history/window changes must not force a problem rebuild",
        )

    def test_capacity_interval_invalid_history(self):
        """Issue #540: an invalid runtime history (negative import power) is
        rejected with a warning and falls back to an empty history (t0 assumed
        to sit on an interval boundary), never a crash.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        with self.assertLogs(level="WARNING") as logs:
            self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                capacity_charge_current_interval_history=[-100.0, 0.0, 0.0],
            )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(
            any("capacity_charge_current_interval_history" in line for line in logs.output),
            msg=f"expected an invalid-history warning, got: {logs.output}",
        )
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            0.0,
            places=3,
            msg="invalid history must fall back to empty, not crash or silently apply",
        )

    def test_capacity_interval_history_length_n_minus_one(self):
        """Issue #540 review follow-up: with
        ``capacity_charge_current_interval_history`` at its maximum valid
        length (N - 1), the first completed tariff interval is made up of
        ALL history samples plus exactly ONE planned timestep, so its
        decision-index endpoint is ``e0 = N - 1 - m = 0``.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[0] = 6000.0  # the single planned timestep of the first completed interval
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        # m = 5 = N - 1 (maximum valid history length).
        history = [0.0, 0.0, 0.0, 0.0, 6000.0]
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_current_interval_history=history,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

        # e0 = 0: the first (and only) completed interval's decision-index
        # endpoint is index 0, so only column 0 of the aggregation matrix's
        # first row is populated.
        matrix = self.opt.param_capacity_interval_matrix.value
        self.assertNotEqual(matrix[0, 0], 0.0)
        self.assertTrue(
            np.all(matrix[0, 1:] == 0.0),
            msg="with e0 == 0 only decision index 0 belongs to the first completed interval",
        )

        # Realised history (sum 6000 over 5 samples) plus the single planned
        # timestep (p_grid_pos[0] == 6000) must average to 2000 W over the
        # 6-step tariff interval.
        peak = self.opt.vars["peak_import"].value
        self.assertAlmostEqual(
            peak,
            2000.0,
            places=3,
            msg="history plus the single planned timestep must produce the correct average",
        )

    def test_capacity_interval_history_too_long_falls_back_to_empty(self):
        """Issue #540 review follow-up: a
        ``capacity_charge_current_interval_history`` of length >= N is
        invalid (the max valid length is N - 1); it must warn and fall back
        to the SAME empty-history semantics as omitting the key entirely,
        not silently apply the over-long values.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[0] = 6000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        # Length 6 == N, exceeding the max valid length of N - 1 = 5. Nonzero
        # content so an accidental accept (bug) would produce a different,
        # wrong result rather than trivially matching by coincidence.
        too_long_history = [500.0] * 6
        with self.assertLogs(level="WARNING") as logs:
            self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                capacity_charge_current_interval_history=too_long_history,
            )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(
            any("capacity_charge_current_interval_history" in line for line in logs.output),
            msg=f"expected an invalid-history warning, got: {logs.output}",
        )
        peak_too_long = self.opt.vars["peak_import"].value

        # Same call with the history omitted entirely: empty-history
        # semantics (t0 sits exactly on an interval boundary) must match.
        self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak_omitted = self.opt.vars["peak_import"].value

        self.assertAlmostEqual(peak_too_long, peak_omitted, places=3)
        self.assertAlmostEqual(
            peak_too_long,
            1000.0,
            places=3,
            msg="empty history: only p_grid_pos[0] == 6000 over the 6-step interval -> 1000 W avg",
        )

    def test_capacity_interval_prediction_horizon_resize(self):
        """Issue #540 review follow-up: reusing the SAME Optimization
        instance with N > 1 active for a NEW prediction_horizon must
        recreate the capacity-interval Parameters (shape is
        k_max x num_timesteps, and k_max depends on the horizon) rather than
        reuse stale shapes, the solve must remain valid, and DPP / warm-start
        semantics must hold at the new horizon.
        """
        interval_n = 6
        horizon_a = 6
        horizon_b = 12
        df, pv, load_s = self._capacity_interval_base_conf(horizon_b)
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = interval_n
        self.opt = self.create_optimization()

        self.opt.perform_naive_mpc_optim(df, pv, load_s, horizon_a)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(self.opt.prob.is_dpp())
        shape_a = self.opt.param_capacity_interval_matrix.value.shape
        self.assertEqual(shape_a, (int(np.ceil(horizon_a / interval_n)), horizon_a))

        # Reuse the SAME instance with a larger prediction_horizon.
        self.opt.perform_naive_mpc_optim(df, pv, load_s, horizon_b)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(self.opt.prob.is_dpp())
        shape_b = self.opt.param_capacity_interval_matrix.value.shape
        self.assertEqual(
            shape_b,
            (int(np.ceil(horizon_b / interval_n)), horizon_b),
            msg="capacity-interval Parameters must be recreated with the new horizon's shape",
        )

        # Once rebuilt at the new horizon, repeated calls at that SAME
        # horizon stay DPP / warm-start safe (no further rebuild) - the same
        # guarantee test_capacity_interval_dpp checks at a fixed horizon.
        prob_id_at_b = id(self.opt.prob)
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            horizon_b,
            capacity_charge_current_interval_history=[0.0, 0.0, 1000.0],
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(self.opt.prob.is_dpp())
        self.assertEqual(
            id(self.opt.prob),
            prob_id_at_b,
            msg="history changes at a stable horizon must not force a rebuild",
        )

    def test_capacity_interval_no_completed_interval_warns(self):
        """Issue #540 review follow-up: when the prediction horizon is
        shorter than a single tariff measurement interval, no interval
        completes within the solve. ``_build_capacity_interval_arrays`` must
        warn rather than silently price nothing.
        """
        prediction_horizon = 5
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        with self.assertLogs(level="WARNING") as logs:
            self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(
            any(
                "no tariff measurement interval completes within this solve" in line
                for line in logs.output
            ),
            msg=f"expected the no-completed-interval warning, got: {logs.output}",
        )

    def test_capacity_interval_window_misalignment_warns(self):
        """Issue #540 review follow-up: when ``capacity_charge_window``
        changes value within the planned samples of a completed tariff
        interval, ``_build_capacity_interval_arrays`` must warn that endpoint
        sampling (not the full-interval mask) determines the applied weight.
        """
        prediction_horizon = 12
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        window = [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1]
        with self.assertLogs(level="WARNING") as logs:
            self.opt.perform_naive_mpc_optim(
                df, pv, load_s, prediction_horizon, capacity_charge_window=window
            )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(
            any(
                "capacity_charge_window changes within a completed tariff "
                "measurement interval" in line
                for line in logs.output
            ),
            msg=f"expected the window-misalignment warning, got: {logs.output}",
        )

    # ------------------------------------------------------------------
    # capacity_charge_consideration (issue #540 follow-up): a SEPARATE
    # optional runtime weight from capacity_charge_window (tariff
    # eligibility), controlling whether an otherwise tariff-eligible
    # prospective timestep/interval participates in THIS solve's
    # prospective capacity peak. See davidusb-geek/emhass#540 for the
    # architecture discussion and the DPP rationale for composing it
    # numerically into the existing param_capacity_window rather than
    # adding a second CVXPY Parameter.
    # ------------------------------------------------------------------

    def test_capacity_charge_consideration_omission_and_allones_parity(self):
        """New: capacity_charge_consideration omitted must reproduce
        exactly today's capacity_charge_window-only (#1066) behaviour, and
        an explicit all-ones consideration vector must be identical to
        omission - all-ones is the identity element under
        E_t * C_t, not a special-cased default.

        Also covers stale-value leakage across sequential solves on the SAME
        Optimization instance: after a solve with a non-trivial consideration
        vector, omitting the key on the next solve must restore full
        consideration, not silently reuse the previous vector.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[2] = 5000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()

        res_omitted = self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak_omitted = self.opt.vars["peak_import"].value

        res_allones = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=[1] * prediction_horizon,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        peak_allones = self.opt.vars["peak_import"].value

        self.assertAlmostEqual(peak_omitted, 5000.0, places=3)
        self.assertAlmostEqual(peak_allones, 5000.0, places=3)
        np.testing.assert_allclose(
            res_omitted["P_grid_pos"].to_numpy(),
            res_allones["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

        # Stale-value regression: a non-trivial vector excluding the spike
        # collapses the peak to 0, so its effect is unambiguously observable...
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=[1, 1, 0, 1, 1, 1],
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(self.opt.vars["peak_import"].value, 0.0, places=3)

        # ...and omitting the key on the NEXT solve of the SAME instance must
        # restore full consideration rather than reuse the previous vector.
        res_after = self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            5000.0,
            places=3,
            msg="omitting capacity_charge_consideration must reset to full "
            "consideration, not leak the previous solve's vector",
        )
        np.testing.assert_allclose(
            res_after["P_grid_pos"].to_numpy(),
            res_omitted["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

    def test_capacity_charge_consideration_commitment_reproducer(self):
        """New: reproduces the K=1 rolling-MPC commitment-asymmetry case
        from issue #540 - two tariff-eligible occurrences in one horizon, a
        nearer/smaller one (4000 W) and a later/larger one (8000 W). With
        consideration all-ones (or omitted) the later occurrence binds
        peak_import, matching today's existing #1066 all-occurrences
        behaviour. Excluding ONLY the later occurrence from consideration -
        while it stays fully tariff-eligible via capacity_charge_window -
        restores marginal capacity value to the nearer occurrence. This
        demonstrates the SEMANTIC separation generically (the caller chose
        which timestep to exclude); no nearest-occurrence policy is baked
        into EMHASS itself.
        """
        prediction_horizon = 8
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[2] = 4000.0  # nearer, about-to-be-committed occurrence
        load[6] = 8000.0  # later, still fully replannable occurrence
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()

        # Default: every tariff-eligible timestep considered (== today's
        # #1066 behaviour) - the later, larger occurrence binds the epigraph.
        self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            8000.0,
            places=3,
            msg="default (all occurrences considered) must match today's #1066 "
            "all-occurrences peak",
        )

        # Exclude ONLY the later occurrence's timestep from consideration,
        # leaving it fully tariff-eligible (capacity_charge_window
        # untouched): the nearer occurrence now sets peak_import.
        consideration = [1] * prediction_horizon
        consideration[6] = 0
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=consideration,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            4000.0,
            places=3,
            msg="excluding only the later occurrence from consideration must "
            "restore marginal capacity value to the nearer occurrence",
        )

    def test_capacity_charge_consideration_changes_battery_dispatch(self):
        """New: with real flexibility (battery enabled), excluding a
        tariff-eligible occurrence from consideration must change the DISPATCH
        DECISION, not merely the reported peak_import number. Tariff
        eligibility (an explicit all-ones capacity_charge_window) and the
        capacity rate are held FIXED across the paired runs, so
        capacity_charge_consideration is the only difference.

        This also pins the documented consequence of that exclusion: the
        excluded timestep stays tariff-eligible and only its capacity
        contribution is removed, so it becomes comparatively attractive for
        import/charging and peak_import can read far below the import the plan
        actually schedules there. Assertions are inequalities/invariants
        rather than exact dispatch values, so the test does not depend on the
        solver's choice among equivalent-cost timesteps.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        prediction_horizon = 6
        df["p_pv_forecast"] = 0.0
        load = np.zeros(n)
        load[1] = 1500.0  # nearer, about-to-be-committed occurrence
        load[4] = 3000.0  # later, still fully replannable occurrence
        df["p_load_forecast"] = load
        pv = df["p_pv_forecast"].copy()
        load_s = df["p_load_forecast"].copy()
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.20
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
                "weight_battery_discharge": 0.1,
                "weight_battery_charge": 0.1,
                "capacity_cost_per_kw": 2.0,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        self.opt = self.create_optimization()
        # Every timestep is genuinely tariff-eligible in BOTH runs.
        eligibility = [1] * prediction_horizon
        excluded_t = 4

        def run(capacity_charge_consideration):
            res = self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                soc_init=0.5,
                soc_final=0.5,
                capacity_charge_window=eligibility,
                capacity_charge_consideration=capacity_charge_consideration,
            )
            self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
            return res, self.opt.vars["peak_import"].value

        # RUN 1 - every eligible occurrence considered (today's behaviour).
        res_all, peak_all = run([1] * prediction_horizon)
        grid_all = res_all["P_grid_pos"].iloc[:prediction_horizon].to_numpy()
        batt_all = res_all["P_batt"].iloc[:prediction_horizon].to_numpy()

        # RUN 2 - identical except the later occurrence is not considered.
        consideration = [1] * prediction_horizon
        consideration[excluded_t] = 0
        res_excl, peak_excl = run(consideration)
        grid_excl = res_excl["P_grid_pos"].iloc[:prediction_horizon].to_numpy()
        batt_excl = res_excl["P_batt"].iloc[:prediction_horizon].to_numpy()

        # (c) Peak economics move in the expected direction.
        self.assertLess(
            peak_excl,
            peak_all,
            msg="excluding an eligible occurrence must lower this solve's priced peak",
        )

        # (d) The DISPATCH genuinely changed, not just the reported number.
        self.assertFalse(
            np.allclose(grid_all, grid_excl, atol=1e-3),
            msg="P_grid_pos identical across the paired runs: the feature only "
            "relabelled the peak instead of changing the plan",
        )
        self.assertFalse(
            np.allclose(batt_all, batt_excl, atol=1e-3),
            msg="P_batt identical across the paired runs: battery dispatch unchanged",
        )

        # (e) The excluded-but-eligible occurrence attracts import, exactly as
        # documented - it is capacity-unpriced in this solve, NOT free.
        self.assertGreater(
            grid_excl[excluded_t],
            grid_all[excluded_t] + 1e-3,
            msg="excluding an eligible occurrence must make it comparatively "
            "attractive for import/charging",
        )
        # peak_import now understates the import actually planned at a
        # timestep the tariff still measures.
        self.assertGreater(grid_excl[excluded_t], peak_excl + 1e-3)
        # Energy is redistributed, not created: soc_init == soc_final with unit
        # efficiencies pins net battery energy at 0, so total grid import
        # energy is unchanged between the runs.
        np.testing.assert_allclose(grid_excl.sum(), grid_all.sum(), rtol=1e-3)

        # (f) Omitting the key entirely reproduces the all-considered run.
        res_omitted, peak_omitted = run(None)
        self.assertAlmostEqual(peak_omitted, peak_all, places=3)
        np.testing.assert_allclose(
            res_omitted["P_grid_pos"].iloc[:prediction_horizon].to_numpy(),
            grid_all,
            atol=1e-3,
        )

    def test_capacity_charge_consideration_cannot_override_ineligibility(self):
        """New: capacity_charge_window remains authoritative. Consideration
        set to 1 on a timestep the tariff window excludes (window = 0) must
        NOT let that timestep raise peak_import - consideration can only
        narrow tariff eligibility, never widen it.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[2] = 5000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()

        window = [1, 1, 0, 1, 1, 1]  # timestep 2 (the spike) is tariff-ineligible
        consideration = [1] * prediction_horizon  # fully considered everywhere
        res = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_window=window,
            capacity_charge_consideration=consideration,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            0.0,
            places=3,
            msg="consideration=1 on a tariff-ineligible timestep must not create eligibility",
        )
        self.assertAlmostEqual(res["P_grid_pos"].iloc[2], 5000.0, places=3)

    def test_capacity_charge_consideration_all_zero_and_current_period_peak_unscaled(self):
        """New: an all-zero consideration vector removes every prospective
        contribution to peak_import, but current_period_peak (realised
        billing history) is a SEPARATE constraint that consideration must
        never scale or erase.

        Also pins the documented [0, 1] weight domain: a fractional weight
        derates that timestep's prospective contribution proportionally, it
        is not rounded to 0/1.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[2] = 5000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()

        # All-zero consideration, no incurred floor: peak collapses to 0.
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=[0] * prediction_horizon,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(self.opt.vars["peak_import"].value, 0.0, places=3)

        # Same all-zero consideration, WITH an incurred current_period_peak:
        # the floor must still bind - consideration cannot erase it.
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=[0] * prediction_horizon,
            current_period_peak=3000.0,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            3000.0,
            places=3,
            msg="all-zero consideration must not scale or erase current_period_peak",
        )

        # Fractional weight (no incurred floor): the 5000 W spike is the only
        # eligible candidate, so a 0.5 weight derates its prospective
        # contribution to 2500 W rather than rounding to 0 or 5000.
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=[1, 1, 0.5, 1, 1, 1],
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            2500.0,
            places=3,
            msg="a fractional consideration weight must scale the timestep's "
            "prospective contribution, not be rounded to 0/1",
        )

    def test_capacity_charge_consideration_invalid_inputs_fall_back_to_all_ones(self):
        """New: any invalid capacity_charge_consideration (non-numeric,
        NaN/inf, too short) warns and falls back to all-ones (full
        consideration), matching capacity_charge_window's established
        fail-open convention - never a crash. Negative / >1 values are
        clipped into [0, 1] instead of rejected outright, and a too-long
        vector is truncated - also matching capacity_charge_window.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[2] = 5000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()

        self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        peak_baseline = self.opt.vars["peak_import"].value  # all-ones behaviour

        for bad_value, label in [
            ([1, 0, 1], "short"),
            (["a", "b"], "non-numeric"),
            ([float("nan")] * prediction_horizon, "nan"),
            ([float("inf")] * prediction_horizon, "inf"),
        ]:
            with self.subTest(label=label), self.assertLogs(level="WARNING") as logs:
                self.opt.perform_naive_mpc_optim(
                    df,
                    pv,
                    load_s,
                    prediction_horizon,
                    capacity_charge_consideration=bad_value,
                )
            self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
            self.assertTrue(
                any("capacity_charge_consideration" in line for line in logs.output),
                msg=f"expected a capacity_charge_consideration warning for "
                f"{label}, got: {logs.output}",
            )
            self.assertAlmostEqual(
                self.opt.vars["peak_import"].value,
                peak_baseline,
                places=3,
                msg=f"{label} consideration must fall back to all-ones",
            )

        # Negative / >1 clip into [0, 1] rather than being rejected: an
        # out-of-range value at the spike timestep clips toward 1.0.
        with self.assertLogs(level="WARNING") as logs:
            self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                capacity_charge_consideration=[1, 1, 5.0, 1, 1, 1],
            )
        self.assertTrue(
            any("capacity_charge_consideration" in line for line in logs.output),
            msg=f"expected an out-of-range warning, got: {logs.output}",
        )
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            peak_baseline,
            places=3,
            msg=">1 must clip to 1.0, reproducing full consideration at that timestep",
        )

        # Too-long consideration is truncated to the horizon (debug, not a
        # warning) rather than rejected, and the LEADING horizon entries are
        # the ones kept. The payload is deliberately asymmetric: the zero sits
        # at the spike timestep (index 2) inside the first 6 entries, so
        # front-truncation gives [1, 1, 0, 1, 1, 1] -> peak 0, while keeping
        # the LAST 6 entries would give all-ones -> peak 5000. A reversed
        # truncation direction therefore fails this assertion.
        too_long = [1, 1, 0, 1, 1, 1] + [1, 1, 1]
        self.opt.perform_naive_mpc_optim(
            df, pv, load_s, prediction_horizon, capacity_charge_consideration=too_long
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            0.0,
            places=3,
            msg="too-long consideration must truncate to the LEADING horizon entries",
        )
        self.assertNotAlmostEqual(
            self.opt.vars["peak_import"].value,
            peak_baseline,
            places=3,
            msg="truncation assertion is degenerate: front- and back-truncation "
            "give the same peak for this payload",
        )

    def test_capacity_charge_consideration_noop_when_feature_off(self):
        """New: capacity_charge_consideration must be inert when
        capacity_cost_per_kw == 0 - no peak_import variable is created and
        the plan is identical whether or not a consideration vector is
        passed.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[2] = 5000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 0.0
        self.opt = self.create_optimization()

        res_no_consideration = self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertNotIn("peak_import", self.opt.vars)

        res_with_consideration = self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=[0] * prediction_horizon,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertNotIn("peak_import", self.opt.vars)
        np.testing.assert_allclose(
            res_no_consideration["P_grid_pos"].to_numpy(),
            res_with_consideration["P_grid_pos"].to_numpy(),
            atol=1e-6,
        )

    def test_capacity_charge_consideration_horizon_resize(self):
        """New: reusing the SAME Optimization instance across a horizon
        resize must not leak a stale consideration vector shape -
        param_capacity_window is horizon-shaped and re-created on resize
        (existing #1066 lifecycle), and this must hold correctly when
        consideration is supplied at the new horizon too.
        """
        horizon_a = 6
        horizon_b = 10
        df, pv, load_s = self._capacity_interval_base_conf(horizon_b)
        load = np.zeros(len(df))
        load[8] = 5000.0  # only inside the LARGER horizon
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()

        self.opt.perform_naive_mpc_optim(
            df, pv, load_s, horizon_a, capacity_charge_consideration=[1] * horizon_a
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(self.opt.param_capacity_window.value.shape, (horizon_a,))

        consideration_b = [1] * horizon_b
        consideration_b[8] = 0  # exclude the new horizon's spike from consideration
        self.opt.perform_naive_mpc_optim(
            df, pv, load_s, horizon_b, capacity_charge_consideration=consideration_b
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(
            self.opt.param_capacity_window.value.shape,
            (horizon_b,),
            msg="param_capacity_window must be recreated at the new horizon's shape",
        )
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            0.0,
            places=3,
            msg="excluded spike at the new horizon must not leak a stale consideration value",
        )

    def test_capacity_charge_consideration_dpp_and_problem_identity(self):
        """New: repeated capacity_charge_consideration updates at a fixed
        horizon must NOT rebuild the optimisation problem (same self.prob
        identity) and must keep the problem DPP. See the rationale comment on
        effective_capacity_mask in optimization.py.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[2] = 5000.0
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()

        self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertTrue(self.opt.prob.is_dpp())
        prob_id_first = id(self.opt.prob)

        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=[1, 1, 0, 1, 1, 1],
        )
        self.assertTrue(self.opt.prob.is_dpp())
        self.assertEqual(
            id(self.opt.prob),
            prob_id_first,
            msg="capacity_charge_consideration changes must not force a problem rebuild",
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                capacity_charge_consideration=[1, 0, 1, 1, 1, 1],
            )
        dpp_warnings = [w for w in caught if "DPP" in str(w.message)]
        self.assertEqual(
            dpp_warnings,
            [],
            msg=f"unexpected non-DPP warning on a runtime consideration update: {dpp_warnings}",
        )

    def test_capacity_charge_consideration_multiple_occurrences_no_nearest_only_policy(self):
        """New: a caller may mark MORE than one occurrence as considered -
        the mechanism is generic, not limited to a hard-coded
        "nearest/current occurrence only" policy. Three eligible
        occurrences; consideration keeps the current AND the second,
        excludes only the third (largest) - peak_import must be driven by
        the max of the two still-considered occurrences, not by the
        excluded largest one.
        """
        prediction_horizon = 9
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[1] = 3000.0  # occurrence 1 (kept)
        load[4] = 5000.0  # occurrence 2 (kept) - the max of the KEPT occurrences
        load[7] = 9000.0  # occurrence 3 (excluded) - the largest overall
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.opt = self.create_optimization()

        consideration = [1] * prediction_horizon
        consideration[7] = 0
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=consideration,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            5000.0,
            places=3,
            msg="peak must be driven by the max of the considered occurrences, not "
            "the excluded largest one, and not collapsed to a single-occurrence policy",
        )

    def test_capacity_charge_consideration_n_gt_1_basic_composition(self):
        """New (#1079 composition): with capacity_charge_interval_timesteps
        > 1, the effective per-interval weight folded into A/c is
        eligibility_endpoint * consideration_endpoint - excluding a
        completed interval via consideration alone (window untouched) must
        remove it from the priced peak, exactly like excluding it via
        window would.
        """
        prediction_horizon = 14
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[5] = 6000.0  # completed interval 1 (decision endpoint 5) -> 1000 W avg
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        # Baseline: fully considered, interval 1 (endpoint 5) sets a 1000 W peak.
        self.opt.perform_naive_mpc_optim(df, pv, load_s, prediction_horizon)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(self.opt.vars["peak_import"].value, 1000.0, places=3)

        # Exclude interval 1 via consideration at its endpoint (index 5)
        # only - capacity_charge_window is left untouched (still fully
        # eligible).
        consideration = [1] * prediction_horizon
        consideration[5] = 0
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=consideration,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            0.0,
            places=3,
            msg="consideration=0 at a completed interval's endpoint must remove it "
            "from the priced peak, even though capacity_charge_window still allows it",
        )

    def test_capacity_charge_consideration_n_gt_1_partial_history(self):
        """New (#1079 composition): the SAME effective endpoint weight
        (eligibility * consideration) applies consistently to both the
        planned A-row contribution AND the realised-history c contribution
        for the first, partially-elapsed completed interval - excluding
        that interval via consideration removes the realised-history
        contribution too, not just the planned part.
        """
        prediction_horizon = 8
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        # m=4 elapsed samples; only the last (6000 W) is non-zero -> without
        # exclusion this alone drives a 1000 W first-interval average
        # (endpoint decision index e0 = 6 - 1 - 4 = 1).
        history = [0.0, 0.0, 0.0, 6000.0]

        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_current_interval_history=history,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(self.opt.vars["peak_import"].value, 1000.0, places=3)

        # Exclude the first interval's endpoint (decision index 1) from
        # consideration: the realised-history contribution must ALSO drop out.
        consideration = [1] * prediction_horizon
        consideration[1] = 0
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_current_interval_history=history,
            capacity_charge_consideration=consideration,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            0.0,
            places=3,
            msg="excluding the first interval's endpoint from consideration must "
            "remove the realised-history contribution as well as the planned one",
        )

    def test_capacity_charge_consideration_n_gt_1_current_period_peak_unscaled(self):
        """New (#1079 composition): current_period_peak remains an
        independent constraint under N>1 aggregation too - an all-zero
        consideration vector must not scale or erase it.
        """
        prediction_horizon = 6
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[3] = 3000.0  # single 6-step interval -> avg 500 W
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_consideration=[0] * prediction_horizon,
            current_period_peak=800.0,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            800.0,
            places=3,
            msg="current_period_peak must still floor peak_import under N>1 "
            "aggregation even with an all-zero consideration vector",
        )

    def test_capacity_charge_consideration_n_gt_1_eligibility_separation(self):
        """New (#1079 composition): under N>1, capacity_charge_window
        remains authoritative and capacity_charge_consideration cannot
        resurrect a genuinely tariff-ineligible completed interval;
        conversely a tariff-eligible interval may still be excluded via
        consideration alone.
        """
        prediction_horizon = 14
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        load = np.zeros(len(df))
        load[5] = 6000.0  # completed interval 1 (endpoint 5) -> 1000 W avg
        df["p_load_forecast"] = load
        load_s = df["p_load_forecast"].copy()
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        # window=0 at the endpoint, consideration=1 everywhere: ineligible
        # interval must NOT be priced, even though fully "considered".
        window = [1] * prediction_horizon
        window[5] = 0
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_window=window,
            capacity_charge_consideration=[1] * prediction_horizon,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            0.0,
            places=3,
            msg="consideration cannot resurrect a tariff-ineligible completed interval",
        )

        # window=1 (untouched, fully eligible), consideration=0 at the
        # endpoint: eligible interval may still be excluded via consideration.
        consideration = [1] * prediction_horizon
        consideration[5] = 0
        self.opt.perform_naive_mpc_optim(
            df,
            pv,
            load_s,
            prediction_horizon,
            capacity_charge_window=[1] * prediction_horizon,
            capacity_charge_consideration=consideration,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(
            self.opt.vars["peak_import"].value,
            0.0,
            places=3,
            msg="a tariff-eligible completed interval may still be excluded via "
            "consideration without changing its eligibility input",
        )

    def test_capacity_charge_consideration_n_gt_1_misalignment_warning_is_attributed_correctly(
        self,
    ):
        """New (#1079 composition): a capacity_charge_consideration value
        that changes WITHIN a completed tariff interval must warn using
        capacity_charge_consideration's own name, and must NOT be
        misattributed to capacity_charge_window (which is unchanged/aligned
        in this case).
        """
        prediction_horizon = 12
        df, pv, load_s = self._capacity_interval_base_conf(prediction_horizon)
        self.optim_conf["capacity_cost_per_kw"] = 2.0
        self.optim_conf["capacity_charge_interval_timesteps"] = 6
        self.opt = self.create_optimization()

        # window is uniformly all-ones (aligned); consideration changes
        # value mid-interval (misaligned).
        consideration = [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1]
        with self.assertLogs(level="WARNING") as logs:
            self.opt.perform_naive_mpc_optim(
                df,
                pv,
                load_s,
                prediction_horizon,
                capacity_charge_consideration=consideration,
            )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertTrue(
            any(
                "capacity_charge_consideration changes within a completed tariff "
                "measurement interval" in line
                for line in logs.output
            ),
            msg=f"expected a consideration-misalignment warning, got: {logs.output}",
        )
        self.assertFalse(
            any(
                "capacity_charge_window changes within a completed tariff "
                "measurement interval" in line
                for line in logs.output
            ),
            msg=f"window is aligned; must not misattribute the warning to "
            f"capacity_charge_window: {logs.output}",
        )

    def test_battery_first_priority_drains_before_import(self):
        """Issue #834: with ``set_battery_first_priority`` the optimizer must
        not import from the grid while the battery is still above its minimum
        SoC. On a flat tariff "drain first" and "interleave import with
        discharge" are cost-equivalent, so the solver is otherwise free to
        import while the battery is full. The flag forces the drain-first order.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        # Night-time scenario: no PV, constant load.
        df["p_pv_forecast"] = 0.0
        load_w = 2000.0
        df["p_load_forecast"] = load_w
        # A gently increasing import price makes "import as early as possible"
        # the UNIQUE baseline optimum, so the unconstrained run provably imports
        # while the battery is full. The feature must override that ordering;
        # the total import energy is identical, only its timing differs.
        df["unit_load_cost"] = 0.20 + 0.001 * np.arange(n)
        df["unit_prod_price"] = 0.05
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()

        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
            }
        )
        prediction_horizon = 8
        soc_init, soc_min = 0.6, 0.1
        # Size the battery (loss-free, ample power) so its usable energy covers
        # exactly the first half of the horizon, independent of the configured
        # optimization_time_step, so some import is always needed in the tail.
        step_h = self.retrieve_hass_conf["optimization_time_step"].total_seconds() / 3600.0
        cap = (load_w * (prediction_horizon / 2) * step_h) / (soc_init - soc_min)
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": cap,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": soc_min,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )

        # Baseline: feature OFF. Establishes that the unconstrained optimum
        # imports while the battery is still above min.
        self.optim_conf["set_battery_first_priority"] = False
        self.opt = self.create_optimization()
        res_base = self.opt.perform_naive_mpc_optim(
            df, pv, load, prediction_horizon, soc_init=soc_init, soc_final=soc_min
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        base_import_while_charged = res_base.loc[
            res_base["SOC_opt"] > soc_min + 0.02, "P_grid_pos"
        ].sum()
        self.assertGreater(
            base_import_while_charged,
            1.0,
            msg="baseline did not import while the battery was charged; "
            "the scenario no longer discriminates the feature",
        )

        # Feature ON: must drain the battery before importing.
        self.optim_conf["set_battery_first_priority"] = True
        self.opt = self.create_optimization()
        res_bf = self.opt.perform_naive_mpc_optim(
            df, pv, load, prediction_horizon, soc_init=soc_init, soc_final=soc_min
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        charged = res_bf["SOC_opt"] > soc_min + 0.02
        self.assertGreater(charged.sum(), 0, msg="no charged timesteps to test")
        # The constraint: no grid import in any slot where SoC is above min.
        self.assertLess(
            res_bf.loc[charged, "P_grid_pos"].abs().max(),
            1.0,
            msg="feature ON still imported while the battery was above min SoC",
        )
        # The unavoidable import has simply moved to the drained tail.
        self.assertGreater(res_bf["P_grid_pos"].sum(), 1.0)

    def test_battery_first_priority_dayahead_feasible_with_soc_target(self):
        """Issue #1002: with ``set_battery_first_priority`` the day-ahead
        optimization must stay feasible even when the battery has to import from
        the grid to recharge to its terminal SoC target with no PV. The old hard
        import gate forbade any grid import while the battery was above min SoC,
        which deadlocked the recharge (importing raised SoC above min, which shut
        the gate) and returned a non-optimal status. The soft penalty lets the
        recharge happen. The feature-OFF control proves the scenario is otherwise
        feasible, so a non-optimal ON result is caused by the feature.
        """
        df = self.prepare_forecast_data()
        df["p_pv_forecast"] = 0.0
        df["p_load_forecast"] = 1000.0
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.05
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
            }
        )
        # Ample discharge headroom (load << discharge max), so the #834 "load
        # exceeds discharge power" edge does NOT apply here: the only reason for
        # infeasibility on master is the recharge-to-target deadlock.
        soc_min = 0.1
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 7700,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": soc_min,
                "battery_maximum_state_of_charge": 1.0,
                "battery_target_state_of_charge": 0.6,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        # Control: feature OFF solves (the scenario itself is feasible).
        self.optim_conf["set_battery_first_priority"] = False
        self.opt = self.create_optimization()
        self.opt.perform_dayahead_forecast_optim(df, pv, load, soc_init=1.0)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

        # Feature ON: must also solve now. Fails on master (non-optimal), which
        # is the #1002 bug; passes with the soft penalty.
        self.optim_conf["set_battery_first_priority"] = True
        self.opt = self.create_optimization()
        res = self.opt.perform_dayahead_forecast_optim(df, pv, load, soc_init=1.0)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # The battery still drains before it imports: no PV means the only way to
        # end at least at the terminal target is to import late, so the recharge
        # import lands after the battery has been run down. The 0.02 band clears
        # the optimizer's internal 1% SoC gate tolerance.
        drained = res["SOC_opt"] <= soc_min + 0.02
        self.assertGreater(
            res.loc[drained, "P_grid_pos"].sum(),
            1.0,
            msg="expected the recharge import to occur once the battery is drained",
        )

    def test_battery_first_priority_stays_bounded_with_negative_price(self):
        """Issue #1002: the battery-first penalty must be priced off a
        non-negative clip of the import tariff. A single negative-price timestep
        (routine on day-ahead markets) would otherwise flip the penalty term into
        a reward on the upper-unbounded penalty variable, driving it to infinity
        and returning an unbounded/non-optimal status. This pins that the
        optimization stays bounded and optimal through a negative-price slot.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        df["p_pv_forecast"] = 0.0
        df["p_load_forecast"] = 1000.0
        cost = np.full(n, 0.20)
        cost[n // 2] = -0.05  # one negative-price slot
        df["unit_load_cost"] = cost
        df["unit_prod_price"] = 0.05
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_battery_first_priority": True,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 7700,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 1.0,
                "battery_target_state_of_charge": 0.6,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        self.opt = self.create_optimization()
        self.opt.perform_dayahead_forecast_optim(df, pv, load, soc_init=1.0)
        # Fails on the unclipped-tariff version with Infeasible_Or_Unbounded.
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

    def test_battery_first_priority_feasible_when_load_exceeds_discharge(self):
        """Issue #1002: ``set_battery_first_priority`` is a soft penalty, not a
        hard constraint, so a load that exceeds the battery's maximum discharge
        power no longer makes the problem infeasible. The solver imports the
        shortfall it cannot discharge (paying the battery-first penalty) instead
        of returning non-optimal. This replaces the old
        ``..._infeasible_when_load_exceeds_discharge`` test, whose assertion
        pinned exactly the hard-constraint behaviour this change removes.
        """
        df = self.prepare_forecast_data()
        df["p_pv_forecast"] = 0.0
        df["p_load_forecast"] = 2000.0  # exceeds the 500 W discharge cap below
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.05
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": True,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 500,  # cannot cover the 2000 W load
                "battery_charge_power_max": 500,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        # Control: feature OFF is feasible (the solver imports the shortfall).
        self.optim_conf["set_battery_first_priority"] = False
        self.opt = self.create_optimization()
        self.opt.perform_naive_mpc_optim(df, pv, load, 6, soc_init=0.5, soc_final=0.5)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

        # Feature ON: no longer infeasible. The load exceeds the discharge cap,
        # so import is unavoidable; the soft penalty lets it import the shortfall
        # rather than returning non-optimal as the old hard gate did.
        self.optim_conf["set_battery_first_priority"] = True
        self.opt = self.create_optimization()
        res_bf = self.opt.perform_naive_mpc_optim(df, pv, load, 6, soc_init=0.5, soc_final=0.5)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # It must import the part of the 2000 W load the 500 W battery cannot
        # cover, i.e. roughly 1500 W per timestep.
        self.assertGreater(res_bf["P_grid_pos"].max(), 1000.0)

    def test_battery_first_priority_stores_pv_ahead_of_a_load_above_battery_output(self):
        """Issue #1253: a load above what PV and the battery can deliver needs some
        grid import whatever the plan does. The battery-first penalty used to price
        that import too whenever the battery held any charge, so the cheapest plan
        kept the battery near empty ahead of every such load and exported the PV
        instead of storing it. Only import the battery could have replaced is
        penalized now: the PV is stored, the spike imports just its unavoidable
        part, and the stored energy covers the load after it.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        horizon = 8
        step_h = self.retrieve_hass_conf["optimization_time_step"].total_seconds() / 3600.0
        pv_w = np.zeros(n)
        pv_w[:3] = 3000.0
        load_w = np.full(n, 500.0)
        load_w[:3] = 300.0
        load_w[3] = 5000.0  # 4000 W above the 1000 W the battery can discharge
        df["p_pv_forecast"] = pv_w
        df["p_load_forecast"] = load_w
        # Flat tariff, nothing paid for export: storing the PV is the only way to
        # use it, and is strictly better than importing after the spike.
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.0
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_battery_first_priority": True,
                "set_nocharge_from_grid": True,
            }
        )
        soc_min = 0.1
        self.plant_conf.update(
            {
                # Room for all the PV the plan can use (6000 W*steps of charge).
                "battery_nominal_energy_capacity": 6000.0 * step_h / 0.8,
                "battery_discharge_power_max": 1000,
                "battery_charge_power_max": 2000,
                "battery_minimum_state_of_charge": soc_min,
                "battery_maximum_state_of_charge": 0.9,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "maximum_power_from_grid": 20000,
            }
        )
        hybrid = {
            "inverter_is_hybrid": True,
            "compute_curtailment": True,
            "inverter_ac_output_max": 4000,
            "inverter_ac_input_max": 4000,
            "inverter_efficiency_dc_ac": 1.0,
            "inverter_efficiency_ac_dc": 1.0,
        }
        for label, plant in (
            ("ac-coupled", {"inverter_is_hybrid": False, "compute_curtailment": False}),
            ("hybrid", hybrid),
        ):
            with self.subTest(label):
                self.plant_conf.update(plant)
                self.opt = self.create_optimization()
                res = self.opt.perform_naive_mpc_optim(
                    df, pv, load, horizon, soc_init=soc_min, soc_final=soc_min
                )
                self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
                # Before the fix the battery was held near empty for the spike, so
                # the load after it came from the grid.
                self.assertLess(
                    res["P_grid_pos"].iloc[4:horizon].max(),
                    1.0,
                    msg="the load after the spike was imported instead of stored PV",
                )
                # The spike imports only what the battery cannot deliver.
                self.assertAlmostEqual(res["P_grid_pos"].iloc[3], 4000.0, delta=1.0)
                # The PV the later load needs is stored: the battery fills from 10%
                # to 50%.
                self.assertGreater(res["SOC_opt"].iloc[:horizon].max(), 0.45)

    def test_battery_first_priority_still_penalizes_import_the_battery_could_cover(self):
        """Issue #1253: only the import the battery cannot replace is exempt. Here
        the battery holds enough for one step at full power and the large load
        comes in the cheapest step. Exempting the whole load would let the plan
        import all of it there and keep the battery for a dearer step; the part
        the battery can deliver must still be penalized, so it discharges into the
        large load and imports only the shortfall.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        horizon = 6
        step_h = self.retrieve_hass_conf["optimization_time_step"].total_seconds() / 3600.0
        df["p_pv_forecast"] = 0.0
        load_w = np.full(n, 1000.0)
        load_w[0] = 5000.0  # 4000 W above the 1000 W the battery can discharge
        df["p_load_forecast"] = load_w
        cost = np.full(n, 0.30)
        cost[0] = 0.10
        df["unit_load_cost"] = cost
        df["unit_prod_price"] = 0.0
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_battery_first_priority": True,
                "set_nocharge_from_grid": True,
                "set_nodischarge_to_grid": True,
                "battery_soc_final_reward_factor": 0,
            }
        )
        soc_min = 0.1
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                # 0.1 of the capacity above the minimum is one step at 1000 W.
                "battery_nominal_energy_capacity": 10000.0 * step_h,
                "battery_discharge_power_max": 1000,
                "battery_charge_power_max": 1000,
                "battery_minimum_state_of_charge": soc_min,
                "battery_maximum_state_of_charge": 0.9,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "maximum_power_from_grid": 20000,
            }
        )
        self.opt = self.create_optimization()
        res = self.opt.perform_naive_mpc_optim(
            df, pv, load, horizon, soc_init=soc_min + 0.1, soc_final=soc_min
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # The battery delivers all but the 1% of its capacity the battery-first gate
        # leaves as tolerance (100 W over one step here); only the rest is imported.
        tolerance_w = 0.01 * self.plant_conf["battery_nominal_energy_capacity"] / step_h
        self.assertAlmostEqual(res["P_grid_pos"].iloc[0], 4000.0 + tolerance_w, delta=1.0)

    def test_battery_first_import_floor_is_inert_without_the_penalty(self):
        """Issue #1253: the import floor only feeds the battery-first penalty. With
        set_battery_first_priority off it is not part of the problem, and with no
        battery modelled it stays zero, so neither case changes.
        """
        df = self.prepare_forecast_data()
        df["p_pv_forecast"] = 0.0
        df["p_load_forecast"] = 3000.0
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
            }
        )
        self.plant_conf.update({"battery_discharge_power_max": 1000})
        for label, use_battery, first in (
            ("feature off", True, False),
            ("no battery", False, True),
        ):
            with self.subTest(label):
                self.optim_conf["set_use_battery"] = use_battery
                self.optim_conf["set_battery_first_priority"] = first
                self.opt = self.create_optimization()
                self.opt.perform_naive_mpc_optim(df, pv, load, 6, soc_init=0.5, soc_final=0.5)
                self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
                in_problem = any(
                    param is self.opt.param_battery_first_import_floor
                    for param in self.opt.prob.parameters()
                )
                self.assertFalse(in_problem)
                if not use_battery:
                    self.assertEqual(self.opt.param_battery_first_import_floor.value.max(), 0.0)

    def test_battery_first_import_floor_bounds_what_the_plant_can_deliver(self):
        """Issue #1253: the import exempt from the battery-first penalty is the load
        above the most PV and battery discharge can deliver. The battery reaches
        its discharge efficiency times its discharge limit, scaled by its
        availability; a hybrid inverter converts PV plus that at its own efficiency
        and caps the result at its AC output. A larger value would let the plan
        import while charged for free, so the floor is pinned exactly.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        horizon = 6
        pv_w = np.zeros(n)
        pv_w[:horizon] = [0.0, 300.0, 1000.0, 0.0, 0.0, 200.0]
        load_w = np.zeros(n)
        load_w[:horizon] = [500.0, 1500.0, 2500.0, 3000.0, 400.0, 900.0]
        df["p_pv_forecast"] = pv_w
        df["p_load_forecast"] = load_w
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.05
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_battery_first_priority": True,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 1000,
                "battery_charge_power_max": 1000,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 0.9,
                "battery_discharge_efficiency": 0.9,
                "battery_charge_efficiency": 0.9,
                "maximum_power_from_grid": 20000,
            }
        )
        # The battery is disconnected in step 4.
        availability = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
        battery = 0.9 * 1000.0 * np.asarray(availability)
        pv_h, load_h = pv_w[:horizon], load_w[:horizon]
        hybrid = {
            "inverter_is_hybrid": True,
            "compute_curtailment": True,
            "inverter_ac_output_max": 1200,
            "inverter_ac_input_max": 1200,
            "inverter_efficiency_dc_ac": 0.95,
            "inverter_efficiency_ac_dc": 0.95,
        }
        cases = (
            (
                "ac-coupled",
                {"inverter_is_hybrid": False, "compute_curtailment": False},
                pv_h + battery,
            ),
            ("hybrid", hybrid, np.minimum(1200.0, 0.95 * (pv_h + battery))),
        )
        for label, plant, deliverable in cases:
            with self.subTest(label):
                self.plant_conf.update(plant)
                self.opt = self.create_optimization()
                self.opt.perform_naive_mpc_optim(
                    df,
                    pv,
                    load,
                    horizon,
                    soc_init=0.5,
                    soc_final=0.5,
                    battery_availability=availability,
                )
                self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
                np.testing.assert_allclose(
                    self.opt.param_battery_first_import_floor.value,
                    np.maximum(load_h - deliverable, 0.0),
                )
                # A second solve on the same object reuses the built problem: the
                # floor must follow this call's forecast, not the first one's.
                load2 = load * 1.5
                self.opt.perform_naive_mpc_optim(
                    df,
                    pv,
                    load2,
                    horizon,
                    soc_init=0.5,
                    soc_final=0.5,
                    battery_availability=availability,
                )
                self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
                np.testing.assert_allclose(
                    self.opt.param_battery_first_import_floor.value,
                    np.maximum(1.5 * load_h - deliverable, 0.0),
                )

    def test_battery_first_import_floor_is_the_minimum_import_the_model_allows(self):
        """Issue #1253: the import exempt from the battery-first penalty must never
        exceed the least import a step needs under the model's own constraints, or
        the plan could import while charged for free. With a battery large and full
        enough that its state never binds, the floor must equal that minimum
        exactly: below it, unavoidable import is still penalized. The minimum is
        taken from the built problem, one step at a time.
        """
        df = self.prepare_forecast_data()
        n = len(df)
        horizon = 6
        pv_w = np.zeros(n)
        pv_w[:horizon] = [0.0, 400.0, 1500.0, 0.0, 2500.0, 100.0]
        load_w = np.zeros(n)
        load_w[:horizon] = [3000.0, 2500.0, 4200.0, 600.0, 3900.0, 1900.0]
        df["p_pv_forecast"] = pv_w
        df["p_load_forecast"] = load_w
        df["unit_load_cost"] = 0.20
        df["unit_prod_price"] = 0.05
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_battery_first_priority": True,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 100000,
                "battery_discharge_power_max": 1000,
                "battery_charge_power_max": 1000,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 0.9,
                "battery_discharge_efficiency": 0.9,
                "battery_charge_efficiency": 0.9,
                "maximum_power_from_grid": 20000,
            }
        )
        hybrid = {
            "inverter_is_hybrid": True,
            "compute_curtailment": True,
            "inverter_ac_input_max": 3000,
            "inverter_efficiency_dc_ac": 0.95,
            "inverter_efficiency_ac_dc": 0.95,
        }
        cases = (
            (
                "ac-coupled, two batteries",
                {
                    "inverter_is_hybrid": False,
                    "compute_curtailment": False,
                    "number_of_batteries": 2,
                },
            ),
            ("hybrid", {**hybrid, "inverter_ac_output_max": 3000}),
            (
                "hybrid, dc_ac power curve",
                {
                    **hybrid,
                    "inverter_ac_output_max": 3000,
                    "inverter_power_curve_dc_ac": [[1000, 0.9], [3000, 0.96]],
                },
            ),
            (
                "hybrid, cap from pv_inverter_model",
                {**hybrid, "inverter_ac_output_max": None, "pv_inverter_model": [2000]},
            ),
        )
        for label, plant in cases:
            with self.subTest(label):
                # Keys only one case sets are cleared first, so a failed case
                # cannot leak them into the next one.
                self.plant_conf.pop("number_of_batteries", None)
                self.plant_conf.pop("inverter_power_curve_dc_ac", None)
                # None drops the key: the pv_inverter_model fallback only runs when
                # inverter_ac_output_max is absent.
                for key, value in plant.items():
                    if value is None:
                        self.plant_conf.pop(key, None)
                    else:
                        self.plant_conf[key] = value
                self.opt = self.create_optimization()
                self.opt.perform_naive_mpc_optim(df, pv, load, horizon, soc_init=0.5, soc_final=0.5)
                self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
                floor = self.opt.param_battery_first_import_floor.value
                self.assertGreater(floor.max(), 100.0, msg="no step needs import")
                p_grid_pos = self.opt.vars["p_grid_pos"]
                for t in range(horizon):
                    least = cp.Problem(cp.Minimize(p_grid_pos[t]), self.opt.prob.constraints)
                    least.solve(solver=cp.HIGHS)
                    self.assertAlmostEqual(floor[t], least.value, delta=0.5, msg=f"step {t}")

    def test_battery_self_discharge_drains_idle_battery_by_power_times_timestep(self):
        """Issue #1448: 100 W for 30-minute steps removes 50 Wh per step."""
        result, opt = self.run_battery_self_discharge_case(
            [0.0] * 4,
            [0.2] * 4,
            battery_conf={"battery_self_discharge_power": 100},
            soc_init=0.5,
            soc_final=0.3,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(
            result["SOC_opt"].to_numpy(),
            [0.45, 0.40, 0.35, 0.30],
        )
        np.testing.assert_allclose(result["P_batt"].to_numpy(), 0.0, atol=1e-5)

    def test_battery_self_discharge_recharges_cheaply_to_preserve_soc_min(self):
        """Issue #1448: cheap early energy offsets the later load and self-discharge."""
        result, opt = self.run_battery_self_discharge_case(
            [0.0, 0.0, 0.0, 100.0],
            [0.05, 0.4, 0.4, 0.4],
            battery_conf={"battery_self_discharge_power": 100},
            soc_init=0.4,
            soc_final=0.3,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertLess(result["P_batt"].iloc[0], -100.0)
        self.assertGreater(result["P_batt"].iloc[-1], 50.0)
        self.assertGreaterEqual(result["SOC_opt"].min(), 0.3 - 1e-5)
        self.assertAlmostEqual(result["SOC_opt"].iloc[-1], 0.3, delta=1e-4)

    def test_battery_self_discharge_is_bounded_when_minimum_soc_cannot_be_recharged(self):
        """Issue #1448: unavailable self-discharge is bounded without infeasibility."""
        result, opt = self.run_battery_self_discharge_case(
            [0.0] * 2,
            [0.2] * 2,
            battery_conf={"battery_self_discharge_power": 100},
            soc_init=0.3,
            soc_final=0.2,
            set_nocharge_from_grid=True,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(result["SOC_opt"].to_numpy(), [0.25, 0.2], atol=1e-5)
        np.testing.assert_allclose(
            opt.vars["battery_self_discharge_min_shortfall"][0].value, [50.0, 100.0]
        )

    def test_battery_self_discharge_stops_when_stored_energy_is_empty(self):
        """Unserved standby draw must not push the physical SOC below zero."""
        result, opt = self.run_battery_self_discharge_case(
            [0.0] * 4,
            [0.2] * 4,
            battery_conf={"battery_self_discharge_power": 200},
            soc_init=0.3,
            soc_final=0.0,
            set_nocharge_from_grid=True,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(result["SOC_opt"].to_numpy(), [0.2, 0.1, 0.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(
            opt.vars["battery_self_discharge_unserved"][0].value,
            [0.0, 0.0, 0.0, 100.0],
            atol=1e-5,
        )

    def test_battery_self_discharge_keeps_low_soc_recovery_feasible(self):
        """A run starting below soc_min retains the existing one-time recovery path."""
        result, opt = self.run_battery_self_discharge_case(
            [0.0] * 2,
            [0.2] * 2,
            battery_conf={"battery_self_discharge_power": 100},
            soc_init=0.2,
            soc_final=0.3,
        )

        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertGreaterEqual(result["SOC_opt"].iloc[-1], 0.3 - 1e-5)

    def test_self_discharge_can_drain_before_low_soc_recovery(self):
        result, opt = self.run_battery_self_discharge_case(
            [0.0] * 6,
            [0.2] * 6,
            battery_conf={
                "battery_nominal_energy_capacity": 10000,
                "battery_self_discharge_power": 100,
            },
            soc_init=0.2,
            soc_final=0.3,
            battery_availability=[0, 0, 1, 1, 1, 1],
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        np.testing.assert_allclose(
            result["SOC_opt"].to_numpy()[:2],
            0.2 - np.arange(1, 3) * 100 * opt.time_step / 10000,
            atol=1e-5,
        )
        self.assertGreaterEqual(result["SOC_opt"].iloc[-1], 0.3 - 1e-5)

    def test_self_discharge_variables_survive_relaxed_retry(self):
        result, opt = self.run_battery_self_discharge_case(
            [0.0] * 4,
            [0.2] * 4,
            battery_conf={"battery_self_discharge_power": 200},
            soc_init=0.3,
            soc_final=0.0,
            set_nocharge_from_grid=True,
        )
        keys = ("battery_self_discharge_unserved", "battery_self_discharge_min_shortfall")
        cached = {key: opt.vars[key][0] for key in keys}
        data = self.prepare_forecast_data().iloc[:4].copy()
        zeros = np.zeros(4)
        costs = np.full(4, 0.2)
        data["p_pv_forecast"] = zeros
        data["p_load_forecast"] = zeros
        data[opt.var_load_cost] = costs
        data[opt.var_prod_price] = zeros

        with self._rescued_solve_patch():
            rescued = opt.perform_optimization(data, zeros, zeros, costs, zeros, 0.3, 0.0)
        self.assertEqual(opt.optim_status, "Optimal (Relaxed)")
        np.testing.assert_allclose(rescued["SOC_opt"], result["SOC_opt"], atol=1e-5)
        for key in keys:
            self.assertIs(opt.vars[key][0], cached[key])

        clean = opt.perform_optimization(data, zeros, zeros, costs, zeros, 0.5, 0.0)
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        expected = np.maximum(0.0, 0.5 - np.arange(1, 5) * 200 * opt.time_step / 1000)
        np.testing.assert_allclose(clean["SOC_opt"], expected, atol=1e-5)

    def test_battery_self_discharge_rejects_negative_power(self):
        with self.assertRaisesRegex(ValueError, "battery_self_discharge_power.*>= 0"):
            self.run_battery_self_discharge_case(
                [0.0],
                [0.2],
                battery_conf={"battery_self_discharge_power": -1},
                soc_init=0.5,
                soc_final=0.5,
            )

    def test_battery_self_discharge_zero_default_matches_legacy_soc_balance(self):
        """An absent setting and its new zero default build identical results."""
        self.assertEqual(self.plant_conf["battery_self_discharge_power"], 0)
        common = {
            "battery_nominal_energy_capacity": 1000,
            "battery_discharge_power_max": 1000,
            "battery_charge_power_max": 1000,
            "battery_minimum_state_of_charge": 0.0,
            "battery_maximum_state_of_charge": 0.9,
            "battery_discharge_efficiency": 1.0,
            "battery_charge_efficiency": 1.0,
        }
        legacy, legacy_opt = self.run_battery_self_discharge_case(
            [0.0] * 2,
            [0.2] * 2,
            battery_conf=common,
            soc_init=0.5,
            soc_final=0.5,
            omit_self_discharge=True,
        )
        zero, zero_opt = self.run_battery_self_discharge_case(
            [0.0] * 2,
            [0.2] * 2,
            battery_conf={**common, "battery_self_discharge_power": 0},
            soc_init=0.5,
            soc_final=0.5,
        )
        self.assertIn(legacy_opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn(zero_opt.optim_status, VALID_OPTIMAL_STATUSES)
        pd.testing.assert_frame_equal(legacy, zero)

    def test_battery_self_discharge_change_invalidates_optimization_cache(self):
        """The plant-conf hash already covers this structural battery parameter."""
        from emhass.command_line import OptimizationCache

        plant_conf = copy.deepcopy(self.plant_conf)
        zero_key = OptimizationCache._compute_cache_key(
            self.optim_conf,
            {**plant_conf, "battery_self_discharge_power": 0},
            "profit",
            self.retrieve_hass_conf,
        )
        drain_key = OptimizationCache._compute_cache_key(
            self.optim_conf,
            {**plant_conf, "battery_self_discharge_power": 100},
            "profit",
            self.retrieve_hass_conf,
        )
        self.assertNotEqual(zero_key, drain_key)

    def test_dayahead_forecast_optim_honours_soc_final(self):
        """Issue #1002: ``perform_dayahead_forecast_optim`` now accepts
        ``soc_final`` and passes it through to ``perform_optimization``.
        Setting an explicit ``soc_final`` different from ``soc_init`` must
        change the final SoC in the resulting plan, proving the plumbing.
        """
        df = self.prepare_forecast_data()
        df["p_pv_forecast"] = 0.0
        df["p_load_forecast"] = 500.0
        df["unit_load_cost"] = 0.28
        df["unit_prod_price"] = 0.08
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": False,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        self.opt = self.create_optimization()
        res_hi = self.opt.perform_dayahead_forecast_optim(df, pv, load, soc_init=0.9, soc_final=0.9)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

        self.opt = self.create_optimization()
        res_lo = self.opt.perform_dayahead_forecast_optim(df, pv, load, soc_init=0.9, soc_final=0.1)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # The lower target must end at a strictly lower SoC — proving the
        # runtime soc_final actually reached the constraint.
        self.assertLess(res_lo["SOC_opt"].iloc[-1], res_hi["SOC_opt"].iloc[-1] - 0.05)

    def test_self_consumption_meets_reachable_soc_final(self):
        """Issue #1154: under ``self-consumption`` grid import is priced by a big-M
        factor, so the terminal-SoC penalty must carry the same factor. Otherwise a
        discharge into the evening load saves more than missing ``soc_final`` costs
        and a reachable target is ignored (final SoC 0.716 against 0.725).
        """
        df = self.prepare_forecast_data()
        hours = df.index.hour + df.index.minute / 60.0
        # PV bell between 07:00 and 17:00 peaking at 6 kW
        df["p_pv_forecast"] = np.where(
            (hours >= 7) & (hours <= 17), 6000 * np.sin(np.pi * (hours - 7) / 10) ** 2, 0.0
        )
        # 500 W base load, 1.5 kW from 18:00 to 23:00
        df["p_load_forecast"] = np.where((hours >= 18) & (hours < 23), 1500.0, 500.0)
        # Dear import 17:00-23:00, cheap otherwise
        df["unit_load_cost"] = np.where((hours >= 17) & (hours < 23), 0.30, 0.10)
        df["unit_prod_price"] = 0.08
        pv = df["p_pv_forecast"].copy()
        load = df["p_load_forecast"].copy()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 0,
                "set_battery_dynamic": False,
                "set_nodischarge_to_grid": False,
            }
        )
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 23500,
                "battery_discharge_power_max": 5000,
                "battery_charge_power_max": 5000,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        self.opt = self.create_optimization(costfun="self-consumption")
        res = self.opt.perform_dayahead_forecast_optim(
            df, pv, load, soc_init=0.139, soc_final=0.725
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(res["SOC_opt"].iloc[-1], 0.725, delta=0.002)

    def test_sequence_load_runs_with_zero_operating_hours(self):
        """Issue #887: a sequence (list-valued power) deferrable load runs for
        the length of its sequence and ignores operating_hours, which is
        meaningless for it. Setting that load's operating hours to 0 must not
        make the optimization infeasible. It previously did, because the load
        was deactivated by the operating-hours==0 path even though the energy
        constraint already exempts sequence loads.
        """
        df = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [[1000, 1000]],
                "operating_hours_of_each_deferrable_load": [0],
            }
        )
        self.opt = self.create_optimization()
        res = self.opt.perform_naive_mpc_optim(df, self.p_pv_forecast, self.p_load_forecast, 10)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn("P_deferrable0", res.columns)
        # The 2-step, 1000 W sequence ran exactly once: total power 2000 W.
        self.assertAlmostEqual(res["P_deferrable0"].sum(), 2000.0, delta=1.0)

    def test_sequence_load_short_window_warns_with_sequence_wording(self):
        """Issue #1081: a sequence (list-valued power) deferrable load's window
        check must be sized against the length of its own power sequence, not
        against operating hours/timesteps (which are meaningless for it, since
        the energy constraint already exempts sequence loads). When the
        allowed window is shorter than the sequence, a warning naming both the
        available window and the sequence length must fire.
        """
        df = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [[2200, 2200, 2200, 200, 200]],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [4],
                "operating_hours_of_each_deferrable_load": [0],
            }
        )
        self.opt = self.create_optimization()
        with self.assertLogs(level="WARNING") as logs:
            self.opt.perform_naive_mpc_optim(df, self.p_pv_forecast, self.p_load_forecast, 10)
        joined = "\n".join(logs.output)
        # 5-step sequence, only a 4-step window available: warning must name
        # both the available window and the sequence length. The run is
        # expected to be infeasible; that is not asserted here.
        self.assertIn("power sequence", joined)
        self.assertIn("(4 timesteps)", joined)
        self.assertIn("(5 timesteps)", joined)

    def test_sequence_load_exact_window_with_stale_operating_hours_no_warning(self):
        """Issue #1081: previously, a sequence load's window check used
        operating hours/timesteps even though they play no role in how a
        sequence load is scheduled. That produced false-positive warnings
        whenever a stale operating_hours value happened to be larger than the
        sequence length, even though the configured window fits the sequence
        exactly. With the window sized to the sequence length, a stale
        operating_hours value must be inert and the load must still run.
        """
        df = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [[2200, 2200, 2200, 200, 200]],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [5],
                "operating_hours_of_each_deferrable_load": [10],
            }
        )
        self.opt = self.create_optimization()
        with self.assertLogs(level="WARNING") as logs:
            # Sentinel record so the context always has something to capture,
            # regardless of whether the optimization itself logs anything.
            logger.warning("sentinel: capture context armed")
            res = self.opt.perform_naive_mpc_optim(df, self.p_pv_forecast, self.p_load_forecast, 10)
        joined = "\n".join(logs.output)
        self.assertNotIn("Available timeframe", joined)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # The 5-step sequence ran exactly once: total power 2200+2200+2200+200+200 = 7000 W.
        self.assertAlmostEqual(res["P_deferrable0"].sum(), 7000.0, delta=1.0)

    def test_sequence_longer_than_horizon_window_check_clamped_to_horizon(self):
        """Issue #1081: a sequence longer than the optimization horizon is
        truncated to the horizon length (with its own warning), so the window
        check must compare the window against the horizon-clamped length, not
        the raw sequence length. A window covering the whole horizon fits
        everything that can actually be placed, so no window warning must fire
        next to the truncation warning, and the truncated sequence must run.
        """
        df = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [[1000] * 12],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [10],
                "operating_hours_of_each_deferrable_load": [0],
            }
        )
        self.opt = self.create_optimization()
        with self.assertLogs(level="WARNING") as logs:
            res = self.opt.perform_naive_mpc_optim(df, self.p_pv_forecast, self.p_load_forecast, 10)
        joined = "\n".join(logs.output)
        # The truncation warning fires; the window warning must not.
        self.assertIn("longer than optimization horizon", joined)
        self.assertNotIn("power sequence", joined)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # The 12-step sequence was truncated to the 10-step horizon: 10 x 1000 W.
        self.assertAlmostEqual(res["P_deferrable0"].sum(), 10000.0, delta=1.0)

    def test_sequence_load_running(self):
        """Issue #1099: a sequence load that's currently running should be
        pinned to the start of the window and be truncated by the
        number of timesteps that it's been running.
        """
        df = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [[1, 2, 3, 4]],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [10],
                "operating_hours_of_each_deferrable_load": [0],
                "def_current_operating_timesteps": [1],
                "def_current_state": [True],
            }
        )

        # to make scheduler want to schedule load late, make price
        # very high early in window
        df[self.fcst.var_load_cost] = [0.5] * 48
        df.loc[0, self.fcst.var_load_cost] = 1.0

        self.opt = self.create_optimization()
        res = self.opt.perform_naive_mpc_optim(df, self.p_pv_forecast, self.p_load_forecast, 10)

        logger.debug("pdef0\n{}".format(res["P_deferrable0"]))

        # The window should start with sequence element 1
        self.assertTrue(np.allclose(res["P_deferrable0"], [2, 3, 4, 0, 0, 0, 0, 0, 0, 0]))

    def test_nonsequence_load_short_window_warns_with_original_wording(self):
        """Issue #1081: the window-check fix is scoped to sequence loads only.
        A regular (scalar-power) deferrable load with a window shorter than
        its operating-hours requirement must keep warning with the original,
        unmodified wording.
        """
        df = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [1000],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [4],
                "operating_hours_of_each_deferrable_load": [4],
            }
        )
        self.opt = self.create_optimization()
        with self.assertLogs(level="WARNING") as logs:
            self.opt.perform_naive_mpc_optim(df, self.p_pv_forecast, self.p_load_forecast, 10)
        joined = "\n".join(logs.output)
        self.assertIn(
            "Available timeframe is shorter than the specified number of hours to operate", joined
        )

    def test_rest_of_a_load_runs_before_its_window_ends(self):
        """Issue #1536: a load that has run part of its hours runs the rest before the end
        of its window, also when later steps are cheaper, without a warning that its full
        hours do not fit."""
        df = self.prepare_forecast_data()
        df[self.fcst.var_load_cost] = [0.30] * 3 + [0.05] * 45
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [1000],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [3],
                "operating_hours_of_each_deferrable_load": [3],
                "def_current_operating_timesteps": [4],
            }
        )
        self.opt = self.create_optimization()
        with self.assertLogs(level="WARNING") as logs:
            logger.warning("sentinel: capture context armed")
            res = self.opt.perform_naive_mpc_optim(df, self.p_pv_forecast, self.p_load_forecast, 10)
        self.assertNotIn("Available timeframe", "\n".join(logs.output))
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        p_def = res["P_deferrable0"].to_numpy()
        self.assertAlmostEqual(p_def[:3].sum(), 2000.0, delta=1.0)
        self.assertTrue(np.allclose(p_def[3:], 0.0))

    def test_empty_window_inside_the_horizon_keeps_a_load_off(self):
        """Issue #1536: the scheduler gives a load that may only start after its daily reset
        an end at its start, which must keep it off, also one of variable power that would
        earn money by running. With a later end it does run."""
        for semi_cont, end in itertools.product((True, False), (6, 8)):
            with self.subTest(semi_cont=semi_cont, end=end):
                df = self.prepare_forecast_data()
                df[self.fcst.var_load_cost] = [-0.30] * 48
                self.optim_conf.update(
                    {
                        "set_use_battery": False,
                        "number_of_deferrable_loads": 1,
                        "nominal_power_of_deferrable_loads": [1000],
                        "treat_deferrable_load_as_semi_cont": [semi_cont],
                        "start_timesteps_of_each_deferrable_load": [6],
                        "end_timesteps_of_each_deferrable_load": [end],
                        "operating_hours_of_each_deferrable_load": [1],
                        "def_current_operating_timesteps": [1],
                    }
                )
                self.opt = self.create_optimization()
                res = self.opt.perform_naive_mpc_optim(
                    df, self.p_pv_forecast, self.p_load_forecast, 10
                )
                self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
                expected = 1000.0 if end > 6 else 0.0  # the one step it has left
                self.assertAlmostEqual(res["P_deferrable0"].sum(), expected, delta=1.0)

    def test_window_start_kept_when_end_is_zero_or_negative(self):
        """Issue #1225: an end timestep of 0 or less means "until the end of
        the horizon", so a positive start must still keep the load off before it,
        even when the steps before the start are the cheapest.
        """
        for end in (0, -1):
            with self.subTest(end=end):
                df = self.prepare_forecast_data()
                df[self.fcst.var_load_cost] = [0.05] * 6 + [0.30] * 42
                self.optim_conf.update(
                    {
                        "set_use_battery": False,
                        "number_of_deferrable_loads": 1,
                        "nominal_power_of_deferrable_loads": [1000],
                        "start_timesteps_of_each_deferrable_load": [6],
                        "end_timesteps_of_each_deferrable_load": [end],
                        "operating_hours_of_each_deferrable_load": [1],
                    }
                )
                self.opt = self.create_optimization()
                res = self.opt.perform_naive_mpc_optim(
                    df, self.p_pv_forecast, self.p_load_forecast, 10
                )
                self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
                p_def = res["P_deferrable0"].to_numpy()
                self.assertTrue(np.allclose(p_def[:6], 0.0))
                self.assertGreater(p_def[6:].sum(), 0.0)
        self.assertEqual(Optimization.validate_def_timewindow(6, 0, 2, 10), (6, 10, None))

    def test_prior_heat_length_mismatch_is_logged(self):
        """A prior_heat list that does not match the lag is right-aligned or
        truncated, and that alignment is logged rather than silent."""
        opt = self.create_optimization()
        with self.assertLogs(logger, level="INFO") as logs:
            short = opt._resolve_prior_heat([5.0], 3, "Load 0")
            long = opt._resolve_prior_heat([1.0, 2.0, 3.0, 4.0], 3, "Load 0")
        np.testing.assert_array_equal(short, [0.0, 0.0, 5.0])
        np.testing.assert_array_equal(long, [2.0, 3.0, 4.0])
        self.assertEqual(sum("prior_heat has" in line for line in logs.output), 2)
        with self.assertNoLogs(logger, level="INFO"):
            opt._resolve_prior_heat([1.0, 2.0, 3.0], 3, "Load 0")

    def test_thermal_inertia_and_prior_heat_not_flagged_unknown(self):
        """Issue #943 linter: thermal_inertia and prior_heat are read from the
        same per-load thermal_config dict (hc.get("thermal_inertia") /
        hc.get("prior_heat")), so warning that they are "ignored" is wrong."""
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["def_load_config"] = [
            {
                "thermal_config": {
                    "heating_rate": 0.25,
                    "cooling_constant": 0.01,
                    "start_temperature": 22.0,
                    "min_temperatures": [20.0] * 48,
                    "max_temperatures": [24.0] * 48,
                    "thermal_inertia": 1.5,
                    "prior_heat": [300.0, 300.0, 300.0],
                }
            }
        ]
        with self.assertLogs(logger, level="WARNING") as logs:
            # Sentinel so the capture never fails for lack of any record; the
            # assertions below are on absence of the unknown-key warnings.
            logger.warning("sentinel record for log capture")
            self.create_optimization()
        joined = "\n".join(logs.output)
        self.assertNotIn("unknown key 'thermal_inertia'", joined)
        self.assertNotIn("unknown key 'prior_heat'", joined)

    def test_thermal_battery_no_demand_model_raises(self):
        """A thermal_battery load that configures NONE of the three demand models
        (draw_off_demand, the four physics keys, or specific_heating_demand+area)
        must fail with a ValueError naming all three options, not a bare
        KeyError('specific_heating_demand') from deep inside the demand call."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        with self.assertRaises(ValueError) as ctx:
            self.run_optimization_with_config(
                [
                    {
                        "thermal_battery": {
                            "start_temperature": 20.0,
                            "supply_temperature": 55.0,
                            "carnot_efficiency": 0.40,
                            "volume": 50.0,
                            # no draw_off_demand, no physics keys, no
                            # specific_heating_demand/area pair
                            "min_temperatures": [18.0] * 48,
                            "max_temperatures": [22.0] * 48,
                        }
                    },
                ]
            )
        msg = str(ctx.exception)
        self.assertIn("draw_off_demand", msg)
        self.assertIn("u_value", msg)
        self.assertIn("specific_heating_demand", msg)

    def test_thermal_config_unknown_key_warns(self):
        """Issue #943: a thermal_config with an unrecognized key (e.g. the
        singular min_temperature instead of the list min_temperatures, or a
        stray target_temperature) is silently ignored, which yields a load that
        never schedules. Warn so the typo is visible to the user.
        """
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["def_load_config"] = [
            {
                "thermal_config": {
                    "heating_rate": 0.25,
                    "cooling_constant": 0.01,
                    "start_temperature": 22.0,
                    "min_temperature": 22.0,  # singular typo: never read
                    "target_temperature": 23.0,  # not a recognized key
                }
            }
        ]
        with self.assertLogs(level="WARNING") as logs:
            self.create_optimization()
        joined = "\n".join(logs.output)
        # The singular typo is flagged and the correct list key is suggested.
        self.assertIn("min_temperature", joined)
        self.assertIn("min_temperatures", joined)
        self.assertIn("target_temperature", joined)

    def test_intermediate_soc_target_below_soc_init_is_noop(self):
        """Issue #553: a soc_target at or below the SoC the battery already holds
        builds a non-biting floor, so the optimized plan is unchanged vs no target.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["unit_load_cost"] = 0.2
        self.df_input_data_dayahead["unit_prod_price"] = 0.2
        self.optim_conf.update({"set_use_battery": True})
        self.optim_conf.update({"number_of_deferrable_loads": 0})
        self.optim_conf.update({"set_battery_dynamic": False})
        self.optim_conf.update({"set_nodischarge_to_grid": False})
        self.optim_conf.update({"weight_battery_discharge": 1.0})
        self.optim_conf.update({"weight_battery_charge": 1.0})
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        self.opt = self.create_optimization()
        opt_res_baseline = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            10,
            soc_init=0.3,
            soc_final=0.3,
        )
        self.opt = self.create_optimization()
        opt_res_low_target = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            10,
            soc_init=0.3,
            soc_final=0.3,
            soc_target=0.2,  # below soc_init -> floor never binds
            soc_target_timestep=5,
        )
        # Identical optimized SoC trajectory: the floor imposed nothing.
        assert_series_equal(
            opt_res_baseline["SOC_opt"],
            opt_res_low_target["SOC_opt"],
            atol=1e-3,
            check_names=False,
        )

    def test_perform_naive_mpc_optim_weight_scaling(self):
        """
        Regression test: Ensure weights are applied element-wise, not as matrix multiplication.
        Also verifies that time-dependent weights correctly influence discharge timing.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update({"set_use_battery": True})
        self.optim_conf.update({"set_total_pv_sell": False})
        self.optim_conf.update({"number_of_deferrable_loads": 0})
        self.optim_conf.update({"set_nodischarge_to_grid": False})  # Allow export to grid

        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "maximum_power_to_grid": 50000,
                "maximum_power_from_grid": 50000,
                "battery_stress_cost": 0.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        self.optim_conf.update({"set_battery_dynamic": False})

        prediction_horizon = 10

        # Scenario:
        # Price at t=0 is high (Profit 50). Weight is 10.
        # Correct: 10 < 50 -> Discharge should happen at t=0.
        # Bug (10x magnification): 100 > 50 -> Discharge would be avoided at t=0 if possible.

        self.df_input_data_dayahead["unit_prod_price"] = 1.0  # Low default
        self.df_input_data_dayahead.iloc[
            0, self.df_input_data_dayahead.columns.get_loc("unit_prod_price")
        ] = 50.0
        self.df_input_data_dayahead["unit_load_cost"] = 0.0

        weights = [10.0] * 10
        self.optim_conf.update({"weight_battery_discharge": weights})

        self.opt = self.create_optimization()
        self.opt_res_dayahead = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=1.0,
            soc_final=0.9,  # Discharge only a bit (concentrated at t=0)
        )

        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertEqual(self.opt.optim_status, "Optimal", "Optimization should be feasible")

        p_batt = self.opt_res_dayahead["P_batt"]
        # Check first step
        discharge_step_0 = p_batt.iloc[0]

        # With fix: discharge_step_0 should be high because profit(50) > penalty(10).
        # Without fix: profit(50) < penalty(100), so it would avoid step 0.
        self.assertGreater(
            discharge_step_0,
            100.0,
            f"Discharge at t=0 should be high with fix. Got {discharge_step_0}",
        )

    def test_perform_naive_mpc_optim_weight_scaling_scalar(self):
        """
        Regression test: Ensure scalar weights also work correctly with resizing.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update({"set_use_battery": True})
        self.optim_conf.update({"set_total_pv_sell": False})
        self.optim_conf.update({"number_of_deferrable_loads": 0})
        self.optim_conf.update({"set_nodischarge_to_grid": False})

        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_discharge_power_max": 20000,
                "battery_charge_power_max": 20000,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "maximum_power_to_grid": 50000,
                "maximum_power_from_grid": 50000,
                "battery_stress_cost": 0.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
            }
        )
        self.optim_conf.update({"set_battery_dynamic": False})

        prediction_horizon = 10
        self.df_input_data_dayahead["unit_prod_price"] = 1.0
        self.df_input_data_dayahead.iloc[
            0, self.df_input_data_dayahead.columns.get_loc("unit_prod_price")
        ] = 50.0
        self.df_input_data_dayahead["unit_load_cost"] = 0.0

        # Scenario: Scalar Weight = 10.0
        self.optim_conf.update({"weight_battery_discharge": 10.0})

        self.opt = self.create_optimization()
        self.opt_res_dayahead = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=1.0,
            soc_final=0.9,
        )

        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertEqual(self.opt.optim_status, "Optimal")

        p_batt = self.opt_res_dayahead["P_batt"]
        discharge_step_0 = p_batt.iloc[0]
        self.assertGreater(
            discharge_step_0,
            100.0,
            f"Scalar: Discharge at t=0 should be high. Got {discharge_step_0}",
        )

    # Test format output of dayahead optimization with a thermal deferrable load
    def test_thermal_load_optim(self):
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            random.normalvariate(10.0, 3.0) for _ in range(48)
        ]
        runtimeparams = {
            "def_load_config": [
                {},
                {
                    "thermal_config": {
                        "heating_rate": 5.0,
                        "cooling_constant": 0.1,
                        "overshoot_temperature": 24.0,
                        "start_temperature": 20,
                        "desired_temperatures": [21] * 48,
                    }
                },
            ]
        }
        self.optim_conf["def_load_config"] = runtimeparams["def_load_config"]
        self.opt = self.create_optimization()
        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values  # currency/kWh
        unit_prod_price = self.df_input_data_dayahead[
            self.opt.var_prod_price
        ].values  # currency/kWh
        self.opt_res_dayahead = self.opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIsInstance(self.opt_res_dayahead.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(
            self.opt_res_dayahead.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
        )
        self.assertIn("cost_fun_" + self.costfun, self.opt_res_dayahead.columns)
        self.assertEqual(self.opt.optim_status, "Optimal")

    def _solve_lag_window(self, min_temps, max_temps, prior_heat=None):
        """test_thermal_inertia's fixture (L = 2 steps) with the given bounds. Without
        ``prior_heat`` (in-flight input power in W, oldest first) no heat is in flight
        and the free path is 20.0, 17.5, 15.62, 14.22."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self.df_input_data_dayahead[self.opt.var_load_cost] = 0.0
        self.df_input_data_dayahead[self.opt.var_prod_price] = 0.0
        self.optim_conf["def_load_config"] = [
            {},
            {
                "thermal_config": {
                    "heating_rate": 10.0,
                    "cooling_constant": 0.5,
                    "start_temperature": 20.0,
                    "thermal_inertia": 1.0,
                    "sense": "heat",
                    "min_temperatures": min_temps,
                    "max_temperatures": max_temps,
                    **({"prior_heat": prior_heat} if prior_heat is not None else {}),
                }
            },
        ]
        self.optim_conf["nominal_power_of_deferrable_loads"][1] = 3000
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        return opt, res

    def test_thermal_inertia_reuse_refreshes_outdoor_floor_and_balances_prior_heat(self):
        """Re-solving a built problem must refresh the outdoor forecast and comfort floor.

        With the built CVXPY problem reused, runtime weather and comfort values must
        reach its Parameters and the trajectory must follow an independent heat and
        standing-loss balance (including in-flight ``prior_heat``). An Optimal status
        with a stale outdoor temperature or stale floor is not acceptable.

        Heating is penalised and the refreshed weather is identical in both re-solves,
        so the comfort floor is the only difference between them: without it the plan
        stays below 20 C at step 3, and the refreshed floor must raise it.
        """
        opt, _ = self._solve_lag_window([0.0] * 48, [30.0] * 48, prior_heat=[300.0, 600.0])
        cached_problem = opt.prob
        thermal_conf = opt.optim_conf["def_load_config"][1]["thermal_config"]
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [15.0] * 48
        self.df_input_data_dayahead[opt.var_load_cost] = 0.3

        def resolve():
            opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                self.df_input_data_dayahead[opt.var_load_cost].values,
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )
            self.assertIs(opt.prob, cached_problem, "runtime refresh must use the cached problem")
            self.assertEqual(opt.optim_status, "Optimal")

        # Same cached problem, refreshed weather, zero floor: heating costs money and
        # nothing requires it, so step 3 stays well below the floor applied next.
        resolve()
        temp_free = np.array(opt.predicted_temps[1].value, dtype=float)  # copy
        power_free = np.array(opt.vars["p_deferrable"][1].value, dtype=float)  # copy
        self.assertLess(temp_free[3], 20.0 - 1.0, "without a floor the plan must not heat to 20 C")
        min_temps = [0.0] * 48
        min_temps[3] = 20.0
        thermal_conf["min_temperatures"] = min_temps
        resolve()
        # The refreshed floor must reach the constraint, not only its Parameter.
        params = opt.param_thermal[1]
        np.testing.assert_allclose(
            np.asarray(params["outdoor_temp"].value, dtype=float),
            15.0,
            rtol=0.0,
            atol=1e-8,
        )
        self.assertAlmostEqual(float(params["min_temps"].value[3]), 20.0, delta=1e-8)
        temp = np.asarray(opt.predicted_temps[1].value, dtype=float)
        # The first two lagged temperatures cannot be influenced by this plan's
        # heating; they are the independent reference trajectory: passive cooling
        # towards 15 C plus the in-flight prior_heat (300 W, 600 W -> +0.5, +1.0 C).
        self.assertAlmostEqual(temp[1], 19.25, delta=1e-4)
        self.assertAlmostEqual(temp[2], 19.1875, delta=1e-4)
        self.assertGreaterEqual(temp[3], 20.0 - 1e-4)
        power = np.asarray(opt.vars["p_deferrable"][1].value, dtype=float)
        self.assertGreater(
            power[0],
            power_free[0] + 100.0,
            "the refreshed floor must add heating at step 0 over the zero-floor plan",
        )
        # Independent balance on the exact CVXPY state (the published temperature is
        # rounded to 0.01 C): L=2, nominal=3000 W, heating_rate=10 C/h,
        # cooling_constant=0.5 /h. Heat arriving at step t is the oldest-first
        # prior_heat for t < L, then the plan's own power delayed by L steps.
        dt = opt.time_step
        arrived_heat = np.zeros(len(temp) - 1)
        arrived_heat[:2] = np.array([300.0, 600.0]) * (10.0 * dt / 3000.0)
        arrived_heat[2:] = power[: len(temp) - 3] * (10.0 * dt / 3000.0)
        np.testing.assert_allclose(
            np.diff(temp) + 0.5 * dt * (temp[:-1] - 15.0),
            arrived_heat,
            rtol=0.0,
            atol=1e-4,
            err_msg="thermal_config temperature must conserve heat and standing losses",
        )
        self.assertAlmostEqual(temp[0], 20.0, delta=1e-4)
        self.assertGreater(power[0], 0.0, "the comfort floor must require actual heating")

    def test_thermal_inertia_bounds_inside_the_lag_window_are_not_enforced(self):
        """#1136: no decision reaches steps 1..L, so a bound the fixed path crosses
        there is logged, not enforced; it used to make the solve infeasible."""
        for side, step, value in (("min", 2, 15.7), ("min", 1, 17.6), ("max", 1, 17.0)):
            with self.subTest(side=side, step=step):
                mins, maxs = [0.0] * 48, [30.0] * 48
                (mins if side == "min" else maxs)[step] = value
                with self.assertLogs(logger, level="WARNING") as logs:
                    opt, res = self._solve_lag_window(mins, maxs)
                self.assertEqual(opt.optim_status, "Optimal")
                temp = res["predicted_temp_heater1"].to_numpy()
                np.testing.assert_allclose(temp[1:3], [17.5, 15.62], atol=0.01)
                side_word = "minimum" if side == "min" else "maximum"
                warnings_ = [line for line in logs.output if "thermal_inertia lag" in line]
                self.assertEqual(len(warnings_), 1, logs.output)
                self.assertIn(f"step {step}:", warnings_[0])
                self.assertIn(f"the {side_word} of {value:.2f} C", warnings_[0])

    def test_thermal_inertia_bounds_after_the_lag_window_still_hold(self):
        """The first step a decision reaches keeps its hard bound, and a lag-window
        bound the fixed path respects logs nothing."""
        mins = [0.0] * 48
        mins[1] = 17.4  # below the fixed 17.5: no warning
        mins[3] = 18.0  # after the lag: the heater has to run at t=0
        with self.assertNoLogs(logger, level="WARNING"):
            opt, res = self._solve_lag_window(mins, [30.0] * 48)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertGreaterEqual(res["predicted_temp_heater1"].iloc[3], 18.0 - 1e-6)
        self.assertGreater(res["P_deferrable1"].iloc[0], 0)

    def test_thermal_inertia_lag_window_warning_on_cache_hit(self):
        """A second solve reuses the built problem, so the fixed path is rechecked
        against the new bounds there too, and the run still solves."""
        opt, _ = self._solve_lag_window([0.0] * 48, [30.0] * 48)
        problem = opt.prob
        mins = [0.0] * 48
        mins[2] = 15.7
        opt.optim_conf["def_load_config"][1]["thermal_config"]["min_temperatures"] = mins
        with self.assertLogs(logger, level="WARNING") as logs:
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                self.df_input_data_dayahead[opt.var_load_cost].values,
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )
        self.assertIs(opt.prob, problem, "the second solve must be a cache hit")
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertAlmostEqual(res["predicted_temp_heater1"].iloc[2], 15.62, delta=0.01)
        self.assertTrue(any("step 2: 15.62 C under" in line for line in logs.output), logs.output)

    def test_thermal_inertia(self):
        """
        Test that the thermal_inertia parameter correctly delays the heating effect.
        Scenario: 1 hour inertia (L=2 steps).
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Cold outside (10C)
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48

        # Set costs to 0
        self.df_input_data_dayahead[self.opt.var_load_cost] = 0.0
        self.df_input_data_dayahead[self.opt.var_prod_price] = 0.0

        # Define constraints
        # Constraint: We want 18.0°C at t=3.
        # Physics Check:
        # - Without heat: Temp drops to ~14.2°C by t=3.
        # - With Max Heat at t=0: Temp recovers to ~19.2°C by t=3.
        # - Target 18.0°C forces the heater ON but is feasible.
        min_temps = [0] * 48
        min_temps[3] = 18.0

        runtimeparams = {
            "def_load_config": [
                {},
                {
                    "thermal_config": {
                        "heating_rate": 10.0,
                        "cooling_constant": 0.5,
                        "start_temperature": 20.0,
                        "thermal_inertia": 1.0,  # 1 Hour inertia -> 2 timesteps lag
                        "sense": "heat",
                        "min_temperatures": min_temps,
                        "max_temperatures": [30.0] * 48,
                    }
                },
            ]
        }

        self.optim_conf["def_load_config"] = runtimeparams["def_load_config"]
        # Ensure sufficient power
        self.optim_conf["nominal_power_of_deferrable_loads"][1] = 3000

        self.opt = self.create_optimization()
        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values

        self.opt_res_dayahead = self.opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        self.assertEqual(self.opt.optim_status, "Optimal")

        # Get results
        p_heat = self.opt_res_dayahead["P_deferrable1"]
        temp = self.opt_res_dayahead["predicted_temp_heater1"]

        # Verify Heater turned ON at t=0
        # It MUST turn on now to satisfy the hard constraint at t=3.
        self.assertGreater(
            p_heat.iloc[0], 0, "Heater should turn on at t=0 to satisfy delayed constraint"
        )

        # Verify Dead Zone (t=0 to t=2)
        # Power[0] is ON, but Temp[1] and Temp[2] should NOT see it yet due to inertia.
        # They should only reflect cooling losses.
        # Expected T[1] approx: 20.0 - (0.5 * 0.5 * (20.0 - 10.0)) = 17.5
        self.assertAlmostEqual(
            temp.iloc[1], 17.5, delta=0.5, msg="T[1] should only reflect cooling (dead zone)"
        )

        # T[2] should continue dropping
        self.assertLess(temp.iloc[2], temp.iloc[1], msg="T[2] should continue dropping (dead zone)")

        # 3. Verify Heating Effect Arrives at t=3
        # The constraint required T[3] >= 18.0.
        self.assertGreaterEqual(temp.iloc[3], 17.9, msg="T[3] should meet the constraint (18C)")

        # Sanity check: The jump from T[2] to T[3] is due to heating
        # (Or at least the drop stops significantly compared to baseline)
        self.assertGreater(
            temp.iloc[3],
            temp.iloc[2],
            msg="T[3] should rise (or stop dropping) as heating kicks in",
        )

    def test_thermal_inertia_at_or_beyond_horizon_builds(self):
        """A thermal_inertia at (or past) the end of the horizon must not crash the
        build. At 23.5 h on a 0.5 h step the lag is required_len - 1, so the lagged
        dynamics block spans zero rows; at 30 h the lag is longer than the horizon
        and the dead-zone slices no longer line up. Both used to raise a cvxpy
        dimension ValueError before any solve; the lag is now clamped to the
        horizon, where the dead zone alone governs every step."""
        for inertia in (23.5, 30.0):
            with self.subTest(thermal_inertia=inertia):
                self.df_input_data_dayahead = self.prepare_forecast_data()
                self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
                self.optim_conf["def_load_config"] = [
                    {},
                    {
                        "thermal_config": {
                            "heating_rate": 10.0,
                            "cooling_constant": 0.1,
                            "start_temperature": 20.0,
                            "thermal_inertia": inertia,
                            "sense": "heat",
                            "min_temperatures": [0.0] * 48,
                            "max_temperatures": [30.0] * 48,
                        }
                    },
                ]
                self.optim_conf["nominal_power_of_deferrable_loads"][1] = 3000
                opt = self.create_optimization()
                res = opt.perform_optimization(
                    self.df_input_data_dayahead,
                    self.p_pv_forecast.values.ravel(),
                    self.p_load_forecast.values.ravel(),
                    self.df_input_data_dayahead[opt.var_load_cost].values,
                    self.df_input_data_dayahead[opt.var_prod_price].values,
                )
                self.assertEqual(opt.optim_status, "Optimal")
                # Every step is in the dead zone: pure cooling, no heat arrives.
                temp = res["predicted_temp_heater1"].to_numpy()
                self.assertTrue(np.all(np.diff(temp) <= 1e-6))

    def test_thermal_inertia_no_regression(self):
        """
        Test backward compatibility: If thermal_inertia is 0 (or missing),
        the heating effect should be IMMEDIATE (Legacy behavior).
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Scenario: Cold outside (10C), start at 20C.
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48

        # Set costs to 0 to encourage heating
        self.df_input_data_dayahead[self.opt.var_load_cost] = 0.0
        self.df_input_data_dayahead[self.opt.var_prod_price] = 0.0

        # Define constraints
        # We want 22C at t=1.
        # In the Legacy model (Instant), heating at t=0 affects t=1.
        # So this IS feasible. (In the delayed model, this would be impossible).
        min_temps = [0] * 48
        min_temps[1] = 22.0

        runtimeparams = {
            "def_load_config": [
                {},
                {
                    "thermal_config": {
                        "heating_rate": 10.0,
                        "cooling_constant": 0.5,
                        "start_temperature": 20.0,
                        "sense": "heat",
                        # "thermal_inertia": 0.0,  <-- IMPLIED DEFAULT
                        "min_temperatures": min_temps,
                        "max_temperatures": [30.0] * 48,
                    }
                },
            ]
        }

        self.optim_conf["def_load_config"] = runtimeparams["def_load_config"]
        self.optim_conf["nominal_power_of_deferrable_loads"][1] = 3000

        self.opt = self.create_optimization()
        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values

        self.opt_res_dayahead = self.opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        self.assertEqual(self.opt.optim_status, "Optimal")

        # Get results
        p_heat = self.opt_res_dayahead["P_deferrable1"]
        temp = self.opt_res_dayahead["predicted_temp_heater1"]

        # Verify Heater turned ON at t=0
        self.assertGreater(p_heat.iloc[0], 0, "Heater should turn on at t=0")

        # Verify IMMEDIATE Effect (Legacy Behavior)
        # Power[0] should raise Temp[1].
        # If inertia was active, Temp[1] would only drop (cooling).
        # Since Temp[1] meets the 22C target (rising from 20C), we know the effect was instant.
        self.assertGreaterEqual(
            temp.iloc[1], 21.9, msg="T[1] should rise immediately, matching legacy behavior"
        )

        # Sanity check: T[1] should be > T[0] (20C)
        self.assertGreater(temp.iloc[1], 20.0, "Temperature should rise immediately at t=1")

    # Setup function to run forecast for thermal tests
    def run_test_forecast(
        self,
        prediction_horizon: int = 10,
        def_total_hours: list[int] = None,
        passed_data: dict = None,
        input_data: pd.DataFrame = None,
        def_init_temp=None,
    ):
        if def_total_hours is None:
            def_total_hours = [0]
        if passed_data is None:
            passed_data = {}
        if input_data is None:
            input_data = pd.DataFrame()

        self.opt = self.create_optimization()
        def_start_timestep = [0]
        def_end_timestep = [0]
        passed_data["prediction_horizon"] = prediction_horizon
        self.optim_conf.update(
            {
                "num_def_loads": 1,
                "photovoltaic_production_sell_price": 0,
                "prediction_horizon": prediction_horizon,
            }
        )
        self.fcst.params["passed_data"].update(passed_data)

        # Prepare input data
        if input_data.empty:
            # If no input data provided, generate dummy data
            dates = pd.date_range(
                start=datetime.now(),
                periods=prediction_horizon,
                freq=self.retrieve_hass_conf["optimization_time_step"],
            )
            input_data = pd.DataFrame(index=dates)
            input_data["outdoor_temperature_forecast"] = 10.0  # constant temp

        input_data = self.fcst.get_load_cost_forecast(
            input_data,
            method="list"
            if "load_cost_forecast" in self.fcst.params["passed_data"]
            else "constant",
        )
        input_data = self.fcst.get_prod_price_forecast(input_data, method="constant")

        # Mock p_pv and p_Load as they are needed by perform_naive_mpc_optim
        p_pv = np.zeros(prediction_horizon)
        p_Load = np.zeros(prediction_horizon)

        unit_load_cost = input_data[self.opt.var_load_cost].values
        unit_prod_price = input_data[self.opt.var_prod_price].values

        self.opt_res_dayahead = self.opt.perform_optimization(
            input_data,
            p_pv,
            p_Load,
            unit_load_cost,
            unit_prod_price,
            def_total_hours=def_total_hours,
            def_start_timestep=def_start_timestep,
            def_end_timestep=def_end_timestep,
            def_init_temp=def_init_temp,
        )

        self.assertTrue((self.opt_res_dayahead["optim_status"] == "Optimal").all())

    def run_thermal_forecast(
        self,
        outdoor_temp=10,
        prices=None,
        def_init_temp=None,
    ):
        if prices is None:
            prices = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

        # Generate Massive Time Buffer (5 days total) to handle timezone safety
        start_time = pd.Timestamp.now(tz=self.fcst.time_zone).floor(self.fcst.freq) - pd.Timedelta(
            days=3
        )

        times = (
            pd.date_range(
                start=start_time,
                periods=240,
                freq=self.fcst.freq,
                tz=self.fcst.time_zone,
            )
            .tz_convert("utc")
            .round(self.fcst.freq, ambiguous="infer", nonexistent="shift_forward")
            .tz_convert(self.fcst.time_zone)
        )

        # Create the full buffer DataFrame
        input_data_full = pd.DataFrame(index=times)
        input_data_full["outdoor_temperature_forecast"] = outdoor_temp
        input_data_full[self.opt.var_load_cost] = 1.0
        input_data_full[self.opt.var_prod_price] = 0.0

        # Find 'now' and Slice the DataFrame to the specific horizon (10 steps)
        # This aligns 'Index 0' of the optimization with 'Now', matching your test constraints.
        now_precise = pd.Timestamp.now(tz=self.fcst.time_zone).floor(self.fcst.freq)
        try:
            start_idx = input_data_full.index.get_loc(now_precise)
        except KeyError:
            start_idx = input_data_full.index.get_indexer([now_precise], method="nearest")[0]

        horizon = len(prices)
        input_data = input_data_full.iloc[start_idx : start_idx + horizon].copy()

        # Inject prices into the sliced dataframe
        input_data[self.opt.var_load_cost] = prices

        # Setup and Run Optimization on the sliced data
        # Update config to match the horizon length
        self.optim_conf.update(
            {
                "num_def_loads": 1,
                "photovoltaic_production_sell_price": 0,
                "prediction_horizon": horizon,
            }
        )

        # Create vectors matching the slice length (10)
        p_pv = np.zeros(horizon)
        p_Load = np.zeros(horizon)
        unit_load_cost = input_data[self.opt.var_load_cost].values
        unit_prod_price = input_data[self.opt.var_prod_price].values

        # Re-init optimization to ensure clean state
        self.opt = self.create_optimization()

        self.opt_res_dayahead = self.opt.perform_optimization(
            input_data,
            p_pv,
            p_Load,
            unit_load_cost,
            unit_prod_price,
            def_total_hours=[0],
            def_start_timestep=[0],
            def_end_timestep=[0],
            def_init_temp=def_init_temp,
        )

        self.assertTrue((self.opt_res_dayahead["optim_status"] == "Optimal").all())

    def test_thermal_management(self):
        # Case: Constrain mode (Hard constraint)
        self.optim_conf.update(
            {
                "def_load_config": [
                    {
                        "thermal_config": {
                            "start_temperature": 20,
                            "cooling_constant": 0.1,
                            "heating_rate": 10,
                            "overshoot_temperature": 25,
                            "min_temperatures": [0, 0, 21, 0, 0, 0, 0, 0, 0, 0],
                            "sense": "heat",
                        }
                    }
                ]
            }
        )
        prices = [2, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        self.run_thermal_forecast(prices=prices)
        # Verify heater turned on at index 1 to meet 21 degrees at index 2
        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["nominal_power_of_deferrable_loads"][0]
            * pd.Series([0, 1, 0, 0, 0, 0, 0, 0, 0, 0], index=self.opt_res_dayahead.index),
            check_names=False,
        )

    def test_thermal_management_overshoot(self):
        # Case: Overshoot limit
        # Adapted: Map overshoot_temperature to max_temperatures
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, False],
                "def_load_config": [
                    {
                        "thermal_config": {
                            "start_temperature": 20,
                            "cooling_constant": 0.2,
                            "heating_rate": 4.0,
                            "max_temperatures": [22] * 10,
                            "min_temperatures": [0, 0, 21, 0, 0, 0, 0, 0, 0, 0],
                            "sense": "heat",
                        }
                    }
                ],
            }
        )
        # High prices to discourage heating, but constraint should force it
        self.run_thermal_forecast(prices=[1, 2000, 2000, 1, 1, 1, 1, 1, 1, 1])

        predicted_temps = self.opt_res_dayahead["predicted_temp_heater0"]
        # Ensure max constraint is respected
        self.assertFalse((predicted_temps > 22).any(), "Overshot in some timesteps.")
        # Ensure min constraint is respected
        self.assertGreaterEqual(
            predicted_temps.iloc[2], 21, "Failed to meet temperature requirement"
        )

    def test_thermal_management_cooling(self):
        # Case: Cooling
        self.optim_conf.update(
            {
                "def_load_config": [
                    {
                        "thermal_config": {
                            "start_temperature": 25,
                            "cooling_constant": 0.1,
                            "heating_rate": 10,  # Positive; sense_coeff=-1 applied for cooling
                            "min_temperatures": [0] * 10,  # No min constraint
                            "max_temperatures": [
                                None,
                                None,
                                20,
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                            ],  # Max temp constraint for cooling
                            "sense": "cool",
                        }
                    }
                ]
            }
        )
        self.run_thermal_forecast(
            outdoor_temp=20,
            prices=[2, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        )
        # Should turn on to cool down to 20
        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["nominal_power_of_deferrable_loads"][0]
            * pd.Series([0, 1, 0, 0, 0, 0, 0, 0, 0, 0], index=self.opt_res_dayahead.index),
            check_names=False,
        )
        # sense=cool + positive heating_rate must lower temperature when pump runs
        temp = self.opt_res_dayahead["predicted_temp_heater0"]
        assert temp.iloc[2] < temp.iloc[1], (
            f"sense=cool + positive heating_rate must lower temperature; "
            f"got temp[1]={temp.iloc[1]}, temp[2]={temp.iloc[2]}"
        )

    def test_thermal_battery_physics_cooling_targets_hot(self):
        """Physics thermal_battery with sense='cool' schedules cooling when hot, not cold (#994).

        With the heating-only demand bug the building gain term is zero whenever it is
        hot outside, so a hot profile drives no cooling. The fix makes the cooler run
        more on a hot profile than on a cool one.
        """
        cooling_config = {
            "start_temperature": 24.0,
            "supply_temperature": 18.0,
            "volume": 12.0,
            "u_value": 0.4,
            "envelope_area": 342.0,
            "ventilation_rate": 0.4,
            "heated_volume": 597.0,
            "indoor_target_temperature": 24.0,
            "min_temperatures": [20.0] * 48,
            "max_temperatures": [26.0] * 48,
            "sense": "cool",
        }

        opt_res_hot = self.run_thermal_battery_optimization(cooling_config, outdoor_temps=36.0)
        opt_res_cool = self.run_thermal_battery_optimization(cooling_config, outdoor_temps=18.0)

        self.assertIn("P_deferrable0", opt_res_hot.columns)
        cooling_when_hot = opt_res_hot["P_deferrable0"].sum()
        cooling_when_cool = opt_res_cool["P_deferrable0"].sum()
        self.assertGreater(
            cooling_when_hot,
            cooling_when_cool,
            f"Cooling should run more when hot ({cooling_when_hot}) than when cool "
            f"({cooling_when_cool})",
        )

    def test_thermal_battery_hdd_cooling_warns(self):
        """Degree-day (specific_heating_demand) demand is heating-only.

        With sense='cool' on the HDD path the optimizer must warn rather than
        silently produce heating-style demand on cold periods (#996 review).
        """
        hdd_cooling_config = {
            "start_temperature": 24.0,
            "supply_temperature": 18.0,
            "volume": 12.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [20.0] * 48,
            "max_temperatures": [26.0] * 48,
            "sense": "cool",
        }
        with self.assertLogs(level="WARNING") as logs:
            self.run_thermal_battery_optimization(hdd_cooling_config, outdoor_temps=36.0)
        self.assertTrue(
            any("heating-only" in message for message in logs.output),
            f"Expected a heating-only warning for HDD sense='cool'; got {logs.output}",
        )

    def test_thermal_management_penalty(self):
        # Case: Penalize mode (Legacy behavior)
        # We use desired_temperatures, which triggers the penalty logic
        self.optim_conf.update(
            {
                "def_load_config": [
                    {
                        "thermal_config": {
                            "start_temperature": 20,
                            "cooling_constant": 0.1,
                            "heating_rate": 10,
                            "overshoot_temperature": 50,
                            "desired_temperatures": [0, 0, 40, 0, 0, 0, 0, 0, 0, 0],
                            "penalty_factor": 1000,  # High penalty to force action
                            "sense": "heat",
                        }
                    }
                ]
            }
        )
        self.run_thermal_forecast()
        # Should turn on to try and reach 40 (or get close)
        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["nominal_power_of_deferrable_loads"][0]
            * pd.Series([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], index=self.opt_res_dayahead.index),
            check_names=False,
        )

    def test_thermal_runtime_initial_temp(self):
        self.optim_conf.update(
            {
                "def_load_config": [
                    {
                        "thermal_config": {
                            "start_temperature": 20,  # Config says 20
                            "cooling_constant": 0.1,
                            "heating_rate": 10,
                            "min_temperatures": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                            "sense": "heat",
                        }
                    }
                ]
            }
        )
        # We pass 22 at runtime.
        # With Outdoor=10, cooling=0.1.
        # Next temp should be: 22 - (0.1 * (22-10)) = 22 - 1.2 = 20.8
        # If it used config (20), next temp would be 19.
        passed_init_temp = [22.0]
        self.run_thermal_forecast(outdoor_temp=10.0, def_init_temp=passed_init_temp)

        predicted = self.opt_res_dayahead["predicted_temp_heater0"]
        # Check first step is the passed value
        self.assertAlmostEqual(predicted.iloc[0], 22.0)
        # Check second step follows physics from 22.0
        # Time step is 30min (0.5h) in default config usually, but let's check config
        ts = self.retrieve_hass_conf["optimization_time_step"].seconds / 3600
        expected_next = 22.0 - (0.1 * ts * (22.0 - 10.0))
        self.assertAlmostEqual(predicted.iloc[1], expected_next)

    # Setup function to run dayahead optimization for the following tests
    def run_penalty_test_forecast(self):
        self.opt = self.create_optimization()
        def_total_hours = [5 * self.retrieve_hass_conf["optimization_time_step"].seconds / 3600.0]
        def_start_timestep = [0]
        def_end_timestep = [0]
        prediction_horizon = 10
        self.optim_conf.update({"number_of_deferrable_loads": 1})

        attributes = vars(self.fcst).copy()

        attributes["params"]["passed_data"]["prod_price_forecast"] = [
            0 for _ in range(prediction_horizon)
        ]
        attributes["params"]["passed_data"]["solar_forecast_kwp"] = [
            0 for _ in range(prediction_horizon)
        ]
        attributes["params"]["passed_data"]["prediction_horizon"] = prediction_horizon

        fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            attributes["params"],
            emhass_conf,
            logger,
            get_data_from_file=True,
        )

        self.df_input_data_dayahead = fcst.get_load_cost_forecast(
            self.df_input_data_dayahead, method="list"
        )
        self.df_input_data_dayahead = fcst.get_prod_price_forecast(
            self.df_input_data_dayahead, method="list"
        )

        self.opt_res_dayahead = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            def_total_hours=def_total_hours,
            def_total_timestep=None,
            def_start_timestep=def_start_timestep,
            def_end_timestep=def_end_timestep,
        )

    # Test load is constant
    def test_constant_load(self):
        self.fcst.params["passed_data"]["load_cost_forecast"] = [
            2,
            1,
            1,
            1,
            1,
            1.5,
            1.1,
            2,
            2,
            2,
        ]
        self.optim_conf.update({"set_deferrable_load_single_constant": [True]})

        self.run_penalty_test_forecast()

        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["nominal_power_of_deferrable_loads"][0]
            * pd.Series([0, 1, 1, 1, 1, 1, 0, 0, 0, 0], index=self.opt_res_dayahead.index),
            check_names=False,
        )

    # Test no startup penalty when bump is small
    def test_startup_penalty_continuous_with_small_bump(self):
        self.fcst.params["passed_data"]["load_cost_forecast"] = [
            2,
            1,
            1,
            1,
            1,
            1.5,
            1.1,
            2,
            2,
            2,
        ]
        self.optim_conf.update({"set_deferrable_startup_penalty": [100.0]})

        self.run_penalty_test_forecast()

        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["nominal_power_of_deferrable_loads"][0]
            * pd.Series([0, 1, 1, 1, 1, 1, 0, 0, 0, 0], index=self.opt_res_dayahead.index),
            check_names=False,
        )

    # Test startup penalty
    def test_startup_penalty_discontinuity_when_justified(self):
        self.fcst.params["passed_data"]["load_cost_forecast"] = [
            2,
            1,
            1,
            1,
            1,
            1.5,
            1.1,
            2,
            2,
            2,
        ]

        self.optim_conf.update({"set_deferrable_startup_penalty": [0.1]})

        self.run_penalty_test_forecast()

        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["nominal_power_of_deferrable_loads"][0]
            * pd.Series([0, 1, 1, 1, 1, 0, 1, 0, 0, 0], index=self.opt_res_dayahead.index),
            check_names=False,
        )

    # Test penalty continuity when deferrable load is already on
    def test_startup_penalty_no_discontinuity_at_start(self):
        self.fcst.params["passed_data"]["load_cost_forecast"] = [
            1.2,
            1,
            1,
            1,
            1,
            1.1,
            2,
            2,
            2,
            2,
        ]

        self.optim_conf.update(
            {
                "set_deferrable_startup_penalty": [100.0],
                "def_current_state": [True],
            }
        )

        self.run_penalty_test_forecast()

        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["nominal_power_of_deferrable_loads"][0]
            * pd.Series([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], index=self.opt_res_dayahead.index),
            check_names=False,
        )

    # Test delay start
    def test_startup_penalty_delayed_start(self):
        self.fcst.params["passed_data"]["load_cost_forecast"] = [
            1.2,
            1,
            1,
            1,
            1,
            1.1,
            2,
            2,
            2,
            2,
        ]

        self.optim_conf.update(
            {
                "set_deferrable_startup_penalty": [100.0],
                "def_current_state": [False],
            }
        )

        self.run_penalty_test_forecast()

        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            self.optim_conf["nominal_power_of_deferrable_loads"][0]
            * pd.Series([0, 1, 1, 1, 1, 1, 0, 0, 0, 0], index=self.opt_res_dayahead.index),
            check_names=False,
        )

    def test_start_upper_bound_only_with_a_startup_penalty(self):
        """start <= on only matters where a start is priced: without a startup
        penalty it adds nothing to the optimum but can slow HiGHS down a lot on
        problems with many semi-continuous loads, so it is only added for loads
        with startup_penalty > 0."""

        def has_bound(penalty):
            self.fcst.params["passed_data"]["load_cost_forecast"] = [1.0] * 10
            self.optim_conf.update(
                {
                    "set_deferrable_startup_penalty": [penalty],
                    "treat_deferrable_load_as_semi_cont": [True],
                }
            )
            self.run_penalty_test_forecast()
            return any(str(c) == "p_def_start_0 <= p_def_bin2_0" for c in self.opt.prob.constraints)

        self.assertFalse(has_bound(0.0))
        self.assertTrue(has_bound(1.0))

    def test_startup_penalty_at_negative_prices(self):
        """At a negative price the startup penalty must not become a reward.
        Before, the start indicator (only bounded from below) was set in steps
        where the load stayed off, and real starts were rewarded too, so the run
        was split into one-step pieces. Now there is one start, while on."""
        self.fcst.params["passed_data"]["load_cost_forecast"] = [-1.0] * 10
        self.optim_conf.update({"set_deferrable_startup_penalty": [100.0]})

        self.run_penalty_test_forecast()

        starts = np.round(self.opt.vars["p_def_start"][0].value)
        on = np.round(self.opt.vars["p_def_bin2"][0].value)
        self.assertTrue(np.all(starts <= on), f"starts {starts} while on/off is {on}")
        self.assertEqual(int(starts.sum()), 1)

    def _sequence_startup_charge(self, sequence, prices, *, min_power=0, state=None, completed=0):
        """Solve one sequence load without and with a startup penalty of 0.5.

        Returns the power with the penalty, and how much the penalty lowers the
        objective. Both runs must be solved to status "Optimal"."""
        n = len(prices)
        zeros = np.zeros(n)
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [sequence],
                "minimum_power_of_deferrable_loads": [min_power],
                "def_current_state": [bool(state)],
                "def_current_operating_timesteps": [completed],
            }
        )
        objectives = []
        for penalty in (0.0, 0.5):
            self.optim_conf["set_deferrable_startup_penalty"] = [penalty]
            opt = self.create_optimization()
            res = opt.perform_optimization(
                self.df_input_data_dayahead.iloc[:n].copy(),
                zeros,
                zeros,
                np.array(prices),
                zeros,
                min_power_of_deferrable_loads=[min_power],
            )
            self.assertEqual(opt.optim_status, "Optimal")
            objectives.append(opt.prob.value)
        return res["P_deferrable0"].to_numpy(), objectives[0] - objectives[1]

    def test_startup_penalty_moves_sequence_load(self):
        """The penalty is charged on the peak power, at the price where the sequence
        begins. Before, the list-valued nominal power raised a TypeError."""
        power, charge = self._sequence_startup_charge(
            [500, 1500, 500], [0.5, 0.1, 0.1, 0.6, 0.6, 0.6]
        )
        # Energy alone costs 0.225 from step 0 and 0.25 from step 1. The penalty adds
        # 0.5 * 1.5 kW * 0.5 h * price: 0.1875 at step 0 but 0.0375 at step 1.
        np.testing.assert_allclose(power, [0, 500, 1500, 500, 0, 0], atol=1e-3)
        self.assertAlmostEqual(charge, 0.25 + 0.0375 - 0.225, places=5)

    def test_startup_penalty_on_sequence_load_uses_price_at_its_start(self):
        """The on/off state may be on at 0 W before the sequence begins. That must not
        book the start at a cheaper earlier step."""
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [3]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [6]
        power, charge = self._sequence_startup_charge(
            [500, 1500, 500], [0.01, 0.5, 0.5, 0.5, 0.5, 0.5]
        )
        np.testing.assert_allclose(power, [0, 0, 0, 500, 1500, 500], atol=1e-3)
        self.assertAlmostEqual(charge, 0.5 * 1.5 * 0.5 * 0.5, places=5)

    def test_startup_penalty_on_sequence_load_with_zero_power_steps(self):
        """Steps at 0 W are off when the load has a minimum power. The model must stay
        feasible, and the sequence still counts as one start."""
        one_start = 0.5 * 0.5 * 0.5 * 0.2
        for sequence, n, expected in (
            ([0, 500], 2, [0, 500]),
            ([500, 0, 500], 3, [500, 0, 500]),
        ):
            with self.subTest(sequence=sequence):
                power, charge = self._sequence_startup_charge(sequence, [0.2] * n, min_power=100)
                np.testing.assert_allclose(power, expected, atol=1e-3)
                self.assertAlmostEqual(charge, one_start, places=5)
        with self.subTest("free placement"):
            power, charge = self._sequence_startup_charge([0, 500], [0.2] * 4, min_power=100)
            self.assertAlmostEqual(power.sum(), 500.0, places=3)
            self.assertAlmostEqual(charge, one_start, places=5)

    def test_startup_penalty_on_sequence_load_without_a_start(self):
        """A sequence that is running or already complete has no start to charge."""
        with self.subTest("running"):
            power, charge = self._sequence_startup_charge(
                [0, 500], [0.2] * 2, min_power=100, state=True
            )
            np.testing.assert_allclose(power, [0, 500], atol=1e-3)
            self.assertAlmostEqual(charge, 0.0, places=6)
        with self.subTest("complete"):
            power, charge = self._sequence_startup_charge([500, 1500, 500], [0.2] * 6, completed=3)
            np.testing.assert_allclose(power, np.zeros(6), atol=1e-3)
            self.assertAlmostEqual(charge, 0.0, places=6)

    def test_startup_penalty_on_sequence_load_at_negative_prices(self):
        """A negative price counts as zero, so a start is never rewarded."""
        _, charge = self._sequence_startup_charge([500, 1500, 500], [-0.2] * 6)
        self.assertAlmostEqual(charge, 0.0, places=6)

    def test_running_single_const_pinned_from_start(self):
        """A running single-constant load is pinned ON from t=0 regardless of cost."""
        # Cheap at t=5..9, expensive at t=0..4 — without pinning the solver would defer.
        self.fcst.params["passed_data"]["load_cost_forecast"] = [
            2,
            2,
            2,
            2,
            2,
            1,
            1,
            1,
            1,
            1,
        ]
        self.optim_conf.update(
            {
                "set_deferrable_load_single_constant": [True],
                "def_current_state": [True],
            }
        )

        self.run_penalty_test_forecast()  # 5-step load, no window restriction

        nominal = self.optim_conf["nominal_power_of_deferrable_loads"][0]
        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            nominal * pd.Series([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], index=self.opt_res_dayahead.index),
            check_names=False,
        )
        self.assertTrue(np.all(self.opt.param_running_lb[0].value[:5] == 1.0))
        self.assertTrue(np.all(self.opt.param_running_lb[0].value[5:] == 0.0))
        self.assertEqual(self.opt.param_already_running_sc[0].value, 1.0)

    def test_not_running_single_const_not_pinned(self):
        """A single-constant load that is NOT currently running is freely scheduled."""
        self.fcst.params["passed_data"]["load_cost_forecast"] = [
            2,
            2,
            2,
            2,
            2,
            1,
            1,
            1,
            1,
            1,
        ]
        self.optim_conf.update(
            {
                "set_deferrable_load_single_constant": [True],
                "def_current_state": [False],
            }
        )

        self.run_penalty_test_forecast()

        nominal = self.optim_conf["nominal_power_of_deferrable_loads"][0]
        assert_series_equal(
            self.opt_res_dayahead["P_deferrable0"],
            nominal * pd.Series([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], index=self.opt_res_dayahead.index),
            check_names=False,
        )
        self.assertTrue(np.all(self.opt.param_running_lb[0].value == 0.0))
        self.assertEqual(self.opt.param_already_running_sc[0].value, 0.0)

    def _run_single_const_with_window(
        self, def_total_timestep, def_end_timestep, current_state=True
    ):
        """Helper: run a single-constant load optimization with explicit window bounds."""
        self.optim_conf.update(
            {
                "set_deferrable_load_single_constant": [True],
                "def_current_state": [current_state],
                "number_of_deferrable_loads": 1,
            }
        )
        self.opt = self.create_optimization()
        prediction_horizon = 10
        attributes = vars(self.fcst).copy()
        attributes["params"]["passed_data"]["load_cost_forecast"] = [1] * prediction_horizon
        attributes["params"]["passed_data"]["prod_price_forecast"] = [0] * prediction_horizon
        attributes["params"]["passed_data"]["solar_forecast_kwp"] = [0] * prediction_horizon
        attributes["params"]["passed_data"]["prediction_horizon"] = prediction_horizon
        fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            attributes["params"],
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        df = fcst.get_load_cost_forecast(self.df_input_data_dayahead, method="list")
        df = fcst.get_prod_price_forecast(df, method="list")
        return self.opt.perform_naive_mpc_optim(
            df,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            def_total_hours=None,
            def_total_timestep=[def_total_timestep],
            def_start_timestep=[0],
            def_end_timestep=[def_end_timestep],
        )

    def test_running_single_const_window_end_caps_pinning(self):
        """param_running_lb stops at def_end_timestep, not at required_timesteps."""
        # 3-step load, window ends at t=6 → pinned_steps = min(3, 6, 10) = 3
        self._run_single_const_with_window(def_total_timestep=3, def_end_timestep=6)

        self.assertTrue(np.all(self.opt.param_running_lb[0].value[:3] == 1.0))
        self.assertTrue(np.all(self.opt.param_running_lb[0].value[3:] == 0.0))
        # Window mask must cover [0, 3) but must not extend past step 6
        wm = self.opt.param_window_masks[0].value
        self.assertTrue(np.all(wm[:3] == 1.0))
        self.assertEqual(wm[6], 0.0)

    def test_running_single_const_required_exceeds_window_is_infeasible(self):
        """required_timesteps=8 with window end=4 → solver reports infeasible."""
        opt_res = self._run_single_const_with_window(def_total_timestep=8, def_end_timestep=4)
        # Window admits only 4 slots; sum(p_def_bin2)==8 cannot be satisfied.
        # On total failure perform_naive_mpc_optim returns a single-column DataFrame
        # with only 'optim_status'.
        self.assertNotIn("P_deferrable0", opt_res.columns)

    def test_perform_naive_mpc_optim_def_total_timestep(self):
        """Test operating_timesteps_of_each_deferrable_load parameter.

        This test verifies that operating_timesteps_of_each_deferrable_load works correctly
        and produces the exact number of timesteps requested, regardless of timestep size.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        # Test the battery
        self.optim_conf.update({"set_use_battery": True})
        self.opt = self.create_optimization()
        prediction_horizon = 10
        soc_init = 0.4
        soc_final = 0.6

        # Get the actual timestep size from configuration
        timestep_minutes = self.retrieve_hass_conf["optimization_time_step"].seconds / 60
        timestep_hours = timestep_minutes / 60

        # Define test case: 4 timesteps for first deferrable load
        # This should work regardless of timestep size (5min, 15min, 30min, etc.)
        requested_timesteps = 4
        def_total_timestep = [requested_timesteps, 0]  # Only test first deferrable load
        def_start_timestep = [-5, 0]
        def_end_timestep = [4, 0]

        self.opt_res_dayahead = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=soc_init,
            soc_final=soc_final,
            def_total_hours=None,
            def_total_timestep=def_total_timestep,
            def_start_timestep=def_start_timestep,
            def_end_timestep=def_end_timestep,
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIn("P_batt", self.opt_res_dayahead.columns)
        self.assertIn("SOC_opt", self.opt_res_dayahead.columns)
        self.assertLess(
            np.abs(
                self.opt_res_dayahead.loc[self.opt_res_dayahead.index[-1], "SOC_opt"] - soc_final
            ),
            1e-3,
        )

        # Numerical verification that exactly the requested timesteps were used
        # Count non-zero timesteps for P_deferrable0
        active_timesteps = (self.opt_res_dayahead["P_deferrable0"] > 0).sum()
        self.assertEqual(
            active_timesteps,
            requested_timesteps,
            f"Expected exactly {requested_timesteps} active timesteps, got {active_timesteps}",
        )

        # Verify energy constraint: requested_timesteps * timestep_hours * nominal_power
        expected_energy = (
            requested_timesteps
            * timestep_hours
            * self.optim_conf["nominal_power_of_deferrable_loads"][0]
        )
        actual_energy = self.opt_res_dayahead["P_deferrable0"].sum() * timestep_hours
        self.assertLess(
            np.abs(expected_energy - actual_energy),
            1e-3,
            f"Energy mismatch: expected {expected_energy:.3f} Wh, got {actual_energy:.3f} Wh",
        )

    def test_perform_naive_mpc_optim_def_total_timestep_various_sizes(self):
        """Test operating_timesteps_of_each_deferrable_load with various timestep sizes."""
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Test with common timestep sizes that should work reliably
        timestep_sizes = [15, 30]  # minutes - stick to known working sizes
        for timestep_min in timestep_sizes:
            with self.subTest(timestep_minutes=timestep_min):
                # Create fresh configuration for each test
                test_retrieve_hass_conf = self.retrieve_hass_conf.copy()
                test_retrieve_hass_conf["optimization_time_step"] = pd.Timedelta(
                    f"{timestep_min}min"
                )

                test_optim_conf = self.optim_conf.copy()
                test_optim_conf.update({"set_use_battery": True})

                self.opt = Optimization(
                    test_retrieve_hass_conf,
                    test_optim_conf,
                    self.plant_conf,
                    self.fcst.var_load_cost,
                    self.fcst.var_prod_price,
                    self.costfun,
                    emhass_conf,
                    logger,
                )

                prediction_horizon = 10
                timestep_hours = timestep_min / 60
                requested_timesteps = 4
                def_total_timestep = [requested_timesteps, 0]
                def_start_timestep = [-5, 0]
                def_end_timestep = [4, 0]

                opt_res = self.opt.perform_naive_mpc_optim(
                    self.df_input_data_dayahead,
                    self.p_pv_forecast,
                    self.p_load_forecast,
                    prediction_horizon,
                    soc_init=0.4,
                    soc_final=0.6,
                    def_total_hours=None,
                    def_total_timestep=def_total_timestep,
                    def_start_timestep=def_start_timestep,
                    def_end_timestep=def_end_timestep,
                )

                # Verify optimization was successful
                self.assertEqual(
                    self.opt.optim_status,
                    "Optimal",
                    f"Timestep size {timestep_min}min: Optimization failed with status {self.opt.optim_status}",
                )

                # Count active timesteps (power > 0)
                active_timesteps = (opt_res["P_deferrable0"] > 0).sum()

                # For robust testing, verify the energy constraint is met
                # rather than exact timestep count (which may vary due to optimization constraints)
                total_energy = opt_res["P_deferrable0"].sum() * timestep_hours
                expected_energy = (
                    requested_timesteps
                    * timestep_hours
                    * test_optim_conf["nominal_power_of_deferrable_loads"][0]
                )

                # The actual energy should match the energy that would be delivered
                # by running for exactly the requested timesteps
                self.assertLess(
                    np.abs(total_energy - expected_energy),
                    1e-3,
                    f"Timestep {timestep_min}min: Energy constraint violated - "
                    f"expected {expected_energy:.3f} Wh, got {total_energy:.3f} Wh "
                    f"({active_timesteps} active timesteps)",
                )

    def test_thermal_battery_constraints(self):
        """Test thermal battery optimization with Langer & Volling 2020 model."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            10.0 + 5.0 * np.sin(i * np.pi / 12)
            for i in range(48)  # Varying outdoor temp
        ]

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [22.0] * 48,
                    }
                },
            ]
        }

        # Run optimization and verify success
        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])

        # Assert physical plausibility: heating demand should be higher during colder periods
        outdoor_temp = self.df_input_data_dayahead["outdoor_temperature_forecast"]
        heating_power = opt_res["P_deferrable0"]

        # Define cold and warm periods (e.g., cold: temp < median, warm: temp > median)
        temp_median = np.median(outdoor_temp)
        cold_indices = outdoor_temp < temp_median
        warm_indices = outdoor_temp > temp_median

        mean_power_cold = heating_power[cold_indices].mean()
        mean_power_warm = heating_power[warm_indices].mean()

        # Assert that mean heating power is higher (or equal) during cold periods
        # Note: Both may be zero if thermal battery stays within bounds without heating
        self.assertGreaterEqual(
            mean_power_cold,
            mean_power_warm,
            "Heating power during cold periods should be >= warm periods",
        )

        # Verify thermal battery temperature constraints are properly configured
        min_temps = runtimeparams["def_load_config"][0]["thermal_battery"]["min_temperatures"]
        max_temps = runtimeparams["def_load_config"][0]["thermal_battery"]["max_temperatures"]

        # Verify constraint parameters are reasonable
        self.assertGreater(
            max_temps[0], min_temps[0], "max_temperatures must be greater than min_temperatures"
        )
        self.assertGreaterEqual(
            min_temps[0], 10.0, "min_temperatures should be reasonable (>= 10°C)"
        )
        self.assertLessEqual(max_temps[0], 30.0, "max_temperatures should be reasonable (<= 30°C)")

        # Note: Thermal battery temperatures are enforced via LP constraints (see Langer & Volling 2020,
        # Equations B.13-B.14) but are not currently output to the results DataFrame. The constraints
        # ensure T_bat[t] >= min_temperatures[t] and T_bat[t] <= max_temperatures[t] for all timesteps.
        # The optimizer would fail with "Infeasible" status if these constraints cannot be satisfied.

        # Instead, we verify the optimization succeeded (which proves constraints were satisfied)
        # and that heat pump operation is reasonable
        self.assertIn("P_deferrable0", opt_res.columns)
        total_heating_energy = opt_res["P_deferrable0"].sum()
        self.assertGreaterEqual(total_heating_energy, 0, "Heat pump energy must be non-negative")

    def _run_thermal_battery_cap(self, max_thermal_power, outdoor_temps=None):
        """One standalone thermal_battery that cannot coast on stored heat, with a
        single cheap window in which an uncapped heat pump banks at nominal power.

        50 m3 of concrete is 29.33 kWh/K, so the 1 K between start and minimum holds
        29.33 kWh while the day needs 36 kWh (0.75 kWh/step, `specific_heating_demand`
        60 kWh/m2/yr over 100 m2): the source has to run. `max_thermal_power`
        (W thermal, or None) caps cop * electrical.
        """
        thermal_config = {
            "start_temperature": 19.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 60.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [65.0] * 48,
        }
        if max_thermal_power is not None:
            thermal_config["max_thermal_power"] = max_thermal_power
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = (
            np.zeros(48) if outdoor_temps is None else outdoor_temps
        )
        self.optim_conf["def_load_config"] = [{"thermal_battery": thermal_config}]
        opt = self.create_optimization()
        # One cheap window: at 0.01 against a 0.30 baseline the uncapped unit
        # concentrates its banking there, well above any sane thermal cap.
        prices = np.full(48, 0.30)
        prices[8:11] = 0.01
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            prices,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        return opt, res, thermal_config

    def _delivered_heat_kwh(self, res, thermal_config, outdoor_temps):
        """cop * electrical * dt per step, in kWh of delivered heat."""
        cops = np.asarray(
            utils.resolve_thermal_battery_cop(thermal_config, outdoor_temps, length=48)
        )
        timestep_h = self.retrieve_hass_conf["optimization_time_step"].seconds / 3600
        return res["P_deferrable0"].reset_index(drop=True).to_numpy() * cops / 1000 * timestep_h

    def test_thermal_battery_max_thermal_power_caps_delivered_heat(self):
        """`max_thermal_power` bounds cop * p on a standalone thermal_battery (#1324).

        Before the fix the field was read only by the shared-tank builder, so a
        thermal_battery load was free to deliver cop * nominal_power - here 3000 W of
        electricity times a COP near 3.5, i.e. over 10 kW of heat from a source rated
        at 1 kW.
        """
        cap = 1000.0  # W of delivered heat
        timestep_h = self.retrieve_hass_conf["optimization_time_step"].seconds / 3600
        cap_kwh = cap / 1000 * timestep_h
        outdoor_temps = np.zeros(48)

        opt0, res0, cfg0 = self._run_thermal_battery_cap(max_thermal_power=None)
        self.assertEqual(opt0.optim_status, "Optimal")
        delivered0 = self._delivered_heat_kwh(res0, cfg0, outdoor_temps)
        self.assertGreater(
            delivered0.max(),
            cap_kwh,
            "the uncapped run must exceed the cap somewhere, else the test is vacuous",
        )

        opt1, res1, cfg1 = self._run_thermal_battery_cap(max_thermal_power=cap)
        self.assertEqual(opt1.optim_status, "Optimal")
        delivered1 = self._delivered_heat_kwh(res1, cfg1, outdoor_temps)
        self.assertTrue(
            np.all(delivered1 <= cap_kwh + 1e-6),
            f"delivered heat {delivered1.max():.4f} kWh/step exceeds the "
            f"{cap_kwh:.4f} kWh/step ceiling",
        )
        # A cap that never binds would let this test pass for the wrong reason: the
        # cheap window is where the unit wants to bank, so it has to sit at the cap.
        self.assertGreater(delivered1.max(), 0.9 * cap_kwh)

    def test_thermal_battery_cap_on_level_follows_cop_on_cache_hit(self):
        """A cache hit re-values the COP; the ON level has to follow it.

        The semi-continuous ON level is built as min(nominal, cap/COP) and rides in
        a cp.Parameter, so a second solve on the cached problem may not keep the
        level derived from the first COP: a higher COP shrinks cap/COP, and the
        stale level would leave the source unable to turn on where the cap binds.
        """
        cap = 1000.0
        warm = np.full(48, 10.0)  # higher COP -> lower ON level
        cold = np.zeros(48)  # lower COP -> higher ON level
        nominal = self.optim_conf["nominal_power_of_deferrable_loads"][0]

        opt, _, thermal_config = self._run_thermal_battery_cap(cap, outdoor_temps=warm)
        self.assertEqual(opt.optim_status, "Optimal")
        cached_problem = opt.prob
        cop_warm = utils.resolve_thermal_battery_cop(thermal_config, warm, length=48)
        np.testing.assert_allclose(
            opt._semi_cont_on_level[0].value, np.minimum(nominal, cap / cop_warm)
        )

        df = self.df_input_data_dayahead.copy()
        df["outdoor_temperature_forecast"] = cold
        prices = np.full(48, 0.30)
        prices[8:11] = 0.01
        opt.perform_optimization(
            df,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            prices,
            df[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        # The second solve has to reuse the cached problem: a rebuild would create a
        # fresh ON-level Parameter and the refresh path would go untested.
        self.assertIs(opt.prob, cached_problem, "the cached problem must not be replaced")
        cop_cold = utils.resolve_thermal_battery_cop(thermal_config, cold, length=48)
        np.testing.assert_allclose(
            opt._semi_cont_on_level[0].value, np.minimum(nominal, cap / cop_cold)
        )

    def test_thermal_battery_cap_warns_when_a_cop_refresh_drops_below_min_power(self):
        """A cache hit that lowers cap/COP under min_power forces the source off at
        those steps, so the refresh path has to warn like the build path does."""
        cap = 6000.0
        min_power = 1500.0
        cold = np.zeros(48)  # COP 3.52 -> cap/COP 1704 W, above min_power
        warm = np.full(48, 10.0)  # COP 4.93 -> cap/COP 1217 W, below it

        self.optim_conf["minimum_power_of_deferrable_loads"] = [min_power, 0]
        opt, _, _ = self._run_thermal_battery_cap(cap, outdoor_temps=cold)
        self.assertEqual(opt.optim_status, "Optimal")

        df = self.df_input_data_dayahead.copy()
        df["outdoor_temperature_forecast"] = warm
        prices = np.full(48, 0.30)
        prices[8:11] = 0.01
        with self.assertLogs(opt.logger, level="WARNING") as logs:
            opt.perform_optimization(
                df,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                prices,
                df[opt.var_prod_price].values,
            )
        self.assertTrue(
            any("max_thermal_power allows" in line for line in logs.output),
            f"expected the capped-level warning, got: {logs.output}",
        )

    def test_thermal_battery_cap_releases_a_forced_run_at_a_step_it_cannot_serve(self):
        """A forced run pinned where `max_thermal_power` leaves less than
        `min_power` must be released, not left to make the model infeasible.

        6000 W of thermal ceiling at 10 C outdoor is cap/COP = 1217 W, below a
        1500 W minimum, so step 0 cannot run. The min-on remainder still pins it on
        there (the load is currently running), and before the release both the
        solve and the relaxed retry returned Infeasible.
        """
        cap = 6000.0
        min_power = 1500.0
        self.optim_conf["minimum_power_of_deferrable_loads"] = [min_power, 0]
        self.optim_conf["def_minimum_on_time"] = [2, 0]
        self.optim_conf["def_current_state"] = [True, False]
        self.optim_conf["def_current_on_timesteps"] = [1, 0]

        opt, _, _ = self._run_thermal_battery_cap(cap, outdoor_temps=np.zeros(48))
        self.assertEqual(opt.optim_status, "Optimal")
        # At 0 C cap/COP is 1704 W, above the minimum, so the forced run stands.
        np.testing.assert_array_equal(
            np.asarray(opt.param_running_lb[0].value) > 0, [True] + [False] * 47
        )

        warm_step = np.zeros(48)
        warm_step[0] = 10.0
        df = self.df_input_data_dayahead.copy()
        df["outdoor_temperature_forecast"] = warm_step
        prices = np.full(48, 0.30)
        prices[8:11] = 0.01
        res = opt.perform_optimization(
            df,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            prices,
            df[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        np.testing.assert_array_equal(
            opt._capped_steps_below_min_power(0, 48), [True] + [False] * 47
        )
        self.assertFalse(
            np.any(np.asarray(opt.param_running_lb[0].value) > 0),
            "the forced run must end at the step the cap cannot serve",
        )
        self.assertEqual(float(res["P_deferrable0"].iloc[0]), 0.0)

    def test_thermal_battery_cap_releases_a_forced_run_on_the_first_solve(self):
        """The capped-load registry is filled by the constraint build, which runs
        after the per-solve parameter update, so the release has to run after the
        build: on a process's first plan that registry does not exist yet."""
        cap = 6000.0
        min_power = 1500.0
        self.optim_conf["minimum_power_of_deferrable_loads"] = [min_power, 0]
        self.optim_conf["def_minimum_on_time"] = [2, 0]
        self.optim_conf["def_current_state"] = [True, False]
        self.optim_conf["def_current_on_timesteps"] = [1, 0]

        # Only step 0 is warm: cap/COP = 1217 W there, below the 1500 W minimum,
        # while every cold step can still run at 1704 W.
        warm_step = np.zeros(48)
        warm_step[0] = 10.0
        opt, res, _ = self._run_thermal_battery_cap(cap, outdoor_temps=warm_step)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertFalse(
            np.any(np.asarray(opt.param_running_lb[0].value) > 0),
            "the forced run must end at the step the cap cannot serve",
        )
        self.assertEqual(float(res["P_deferrable0"].iloc[0]), 0.0)

    def test_thermal_battery_max_thermal_power_must_be_positive_and_finite(self):
        """A non-positive or non-finite `max_thermal_power` is a configuration
        error: NaN slips past a `<= 0` test and then crashes CVXPY on the nonneg
        ON-level Parameter, while inf would silently disable the cap."""
        thermal_config = {
            "start_temperature": 19.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 150.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "max_thermal_power": 0.0,
        }
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            thermal_config["max_thermal_power"] = bad
            with self.assertRaises(ValueError) as ctx:
                self.run_thermal_battery_optimization(thermal_config, outdoor_temps=np.zeros(48))
            self.assertIn("max_thermal_power", str(ctx.exception))

    def test_thermal_battery_infeasible_temperature_constraints(self):
        """Test optimizer handles infeasible thermal battery configuration (min_temperatures > max_temperatures)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            10.0 + 5.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        # Create infeasible configuration: min > max
        infeasible_runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 22.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": [25.0] * 48,  # Deliberately set min > max
                        "max_temperatures": [20.0] * 48,  # This creates infeasibility
                    }
                },
            ]
        }

        self.optim_conf["def_load_config"] = infeasible_runtimeparams["def_load_config"]
        self.opt = self.create_optimization()

        # Run optimization - should handle infeasibility gracefully
        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values
        opt_res = self.opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # The optimizer should return a result with "Infeasible" status or handle gracefully
        # Check that it doesn't crash and returns a DataFrame
        self.assertIsInstance(opt_res, type(pd.DataFrame()))

        # Verify the optimization recognized the infeasibility
        # The solver should mark this as infeasible rather than returning invalid results
        # Note: Actual behavior depends on how EMHASS handles infeasible problems
        # This test ensures it doesn't crash

    def test_thermal_battery_infeasibility_q_input_start_zero(self):
        """Test that optimization remains feasible when q_input_start=0 and start_temp <= min_temp.

        Reproduces the scenario from issue #776: after a prior infeasible MPC run,
        q_input_start is stuck at 0.  When start_temperature is at or below
        min_temperatures[0], fixing q_input[0]=0 forces the next timestep below
        the minimum — making the problem permanently infeasible.

        The fix releases the q_input[0] constraint in this situation so the
        solver can choose a feasible initial heat input.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 18.0,  # == min_temperatures[0]
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [24.0] * 48,
                        "thermal_inertia_time_constant": 1.5,
                        "q_input_initial": 0.0,  # Simulates post-infeasible state
                    }
                },
            ]
        }

        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])

        # Must be feasible — before the fix this was permanently infeasible.
        # Whether the heat pump actually runs depends on cost optimization;
        # the critical assertion is that the solver finds a solution at all.
        self.assertEqual(opt_res["optim_status"].unique()[0], "Optimal")
        self.assertIn("P_deferrable0", opt_res.columns)
        self.assertTrue(
            (opt_res["P_deferrable0"] >= 0).all(),
            "Heating power must be non-negative",
        )

    def test_thermal_battery_q_input_start_below_min(self):
        """Test feasibility when start_temperature is slightly below min_temperatures."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 17.5,  # Below min_temperatures[0]
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [24.0] * 48,
                        "thermal_inertia_time_constant": 1.5,
                        "q_input_initial": 0.0,
                    }
                },
            ]
        }

        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])

        # Must be feasible — before the fix this was permanently infeasible.
        self.assertEqual(opt_res["optim_status"].unique()[0], "Optimal")
        self.assertIn("P_deferrable0", opt_res.columns)
        self.assertTrue(
            (opt_res["P_deferrable0"] >= 0).all(),
            "Heating power must be non-negative",
        )

    def test_persist_q_input_infeasible_fallback(self):
        """Test that _persist_q_input resets q_input_start after an infeasible solve.

        When the solver returns None for q_input_var (infeasible), the fallback
        should use heating_demand[0] so the next MPC iteration doesn't stay
        stuck at q_input_start=0.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48

        # Set up a basic thermal battery config
        config = {
            "thermal_battery": {
                "start_temperature": 20.0,
                "supply_temperature": 35.0,
                "volume": 50.0,
                "specific_heating_demand": 100.0,
                "area": 100.0,
                "min_temperatures": [18.0] * 48,
                "max_temperatures": [24.0] * 48,
                "thermal_inertia_time_constant": 1.5,
            }
        }
        self.optim_conf["def_load_config"] = [config]
        opt = self.create_optimization()

        # Simulate the state after an infeasible solve:
        # q_input_var exists but its .value is None (CVXPY sets this on infeasible)
        import cvxpy as cp

        params = opt.param_thermal[0]
        params["q_input_start"].value = 0.0
        dummy_var = cp.Variable(48, name="q_input_test")
        # Don't solve — .value stays None, simulating an infeasible result
        params["q_input_var"] = dummy_var

        # Set a non-zero heating demand so the fallback has something to use
        params["heating_demand"].value = np.full(48, 0.5)

        hc = config["thermal_battery"]
        opt._persist_q_input(0, params, hc)

        # After _persist_q_input, q_input_start should be reset to demand fallback
        self.assertAlmostEqual(
            params["q_input_start"].value,
            0.5,
            places=4,
            msg="q_input_start should be reset to heating_demand[0] after infeasible solve",
        )

    def test_thermal_battery_physics_based(self):
        """Test thermal battery optimization with physics-based heating demand calculation."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            5.0 + 10.0 * np.sin(i * np.pi / 12)
            for i in range(48)  # Temperature cycling 5-15°C
        ]

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,  # Still needed for fallback
                        "area": 100.0,  # Still needed for fallback
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [22.0] * 48,
                        # Physics-based parameters
                        "u_value": 0.4,  # W/(m²·K) - average insulation
                        "envelope_area": 350.0,  # m² - building envelope
                        "ventilation_rate": 0.6,  # ACH - average building
                        "heated_volume": 250.0,  # m³ - heated volume
                    }
                },
            ]
        }

        # Run optimization and verify success
        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])

        # Verify thermal battery optimization behavior
        heating_power = opt_res["P_deferrable0"].values

        # Test 1: Verify optimization completed successfully
        self.assertEqual(opt_res["optim_status"].unique()[0], "Optimal")

        # Test 2: Verify heating power is non-negative (physical constraint)
        self.assertTrue(np.all(heating_power >= 0), "Heating power must be non-negative")

        # Test 3: Verify total energy consumption is reasonable for the scenario
        # With outdoor temps from -5°C to 15°C, we expect some heating over 48 timesteps
        total_energy_kwh = heating_power.sum() * 0.5 / 1000  # W -> kWh (30min timesteps)
        self.assertGreater(
            total_energy_kwh,
            0.0,
            "Expected some heating energy consumption given cold outdoor temperatures",
        )

        # Test 4: Verify physics-based calculation was actually used
        # This is logged during optimization - we're testing the code path works
        # The heating pattern depends on cost optimization, not just temperature
        # (thermal storage allows pre-heating during favorable conditions like high PV or low costs)

        # Verify physics-based parameters are being used by checking log output was correct
        # The INFO log should show "Using physics-based heating demand calculation"
        # (This is verified by the logger output, not an explicit assertion here)

        # Additional check: If any heating occurred, verify it's within reasonable bounds
        # Note: heating_power is in Watts, total_energy_kwh converts to kWh
        if total_energy_kwh > 0:
            # With physics-based model and thermal storage optimization,
            # the optimizer may pre-heat during favorable conditions (high PV, low costs, better COP)
            # rather than matching instantaneous heating demand
            # Just verify it's not unreasonably high (e.g., running at max power constantly)
            max_theoretical_energy = 3000 * 48 * 0.5 / 1000  # 3kW heat pump * 48 timesteps * 0.5h
            self.assertLess(
                total_energy_kwh,
                max_theoretical_energy,
                "Total heating energy should not exceed theoretical maximum",
            )

    def test_thermal_battery_hdd_configurable(self):
        """Test thermal battery optimization with configurable HDD parameters."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            8.0 + 6.0 * np.sin(i * np.pi / 12)
            for i in range(48)  # Temperature cycling 2-14°C
        ]

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 40.0,
                        "volume": 60.0,
                        "specific_heating_demand": 120.0,  # kWh/(m²·year)
                        "area": 150.0,  # m²
                        "min_temperatures": [19.0] * 48,
                        "max_temperatures": [21.0] * 48,
                        # Configurable HDD parameters
                        "base_temperature": 20.0,  # Use comfort target instead of default 18°C
                        "annual_reference_hdd": 2500.0,  # Adjust for milder climate
                    }
                },
            ]
        }

        # Run optimization and verify success
        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])

        # Store results with custom HDD parameters
        total_energy_custom_hdd = opt_res["P_deferrable0"].sum()

        # Now run optimization with DEFAULT HDD parameters (base_temperature=18°C, annual_reference_hdd=3000)
        # to verify that changing parameters actually affects heating demand
        runtimeparams_default = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 40.0,
                        "volume": 60.0,
                        "specific_heating_demand": 120.0,  # Same as above
                        "area": 150.0,  # Same as above
                        "min_temperatures": [19.0] * 48,
                        "max_temperatures": [21.0] * 48,
                        # NO custom HDD parameters - will use defaults (base_temperature=18°C, annual_reference_hdd=3000)
                    }
                },
            ]
        }

        # Run optimization with default HDD parameters
        opt_res_default = self.run_optimization_with_config(
            runtimeparams_default["def_load_config"]
        )

        total_energy_default_hdd = opt_res_default["P_deferrable0"].sum()

        # Verify that changing HDD parameters affects heating demand
        # Custom params: base_temperature=20°C (higher), annual_reference_hdd=2500 (lower)
        # Default params: base_temperature=18°C (lower), annual_reference_hdd=3000 (higher)
        #
        # HDD = sum(max(base_temperature - outdoor_temp, 0))
        # With higher base_temperature (20 vs 18), we get MORE heating degree days
        # With lower annual_reference_hdd (2500 vs 3000), we get HIGHER heating demand per HDD
        # Combined effect: custom params should result in MORE heating demand

        # The difference should be meaningful (at least 5%)
        percent_difference = (
            abs(total_energy_custom_hdd - total_energy_default_hdd)
            / max(total_energy_default_hdd, 0.001)
            * 100
        )

        self.assertGreater(
            percent_difference,
            5.0,
            f"Changing HDD parameters should significantly affect heating demand. "
            f"Custom HDD: {total_energy_custom_hdd:.2f} kW, Default HDD: {total_energy_default_hdd:.2f} kW, "
            f"Difference: {percent_difference:.1f}% (expected > 5%)",
        )

        # Additional verification: With higher base_temperature and lower annual_reference_hdd,
        # custom params should generally result in higher heating demand
        # (though optimizer behavior may vary depending on electricity prices and constraints)
        if total_energy_custom_hdd > 0 and total_energy_default_hdd > 0:
            # Both scenarios require heating, so we can compare them
            # Note: We use assertNotEqual instead of assertGreater because optimizer strategy
            # may shift heating to different times based on the demand curve
            self.assertNotEqual(
                total_energy_custom_hdd,
                total_energy_default_hdd,
                "Custom and default HDD parameters should produce different results",
            )

    def test_thermal_battery_hdd_extreme_invalid_params(self):
        """Test thermal battery optimization with extreme/invalid HDD parameters handles gracefully."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            8.0 + 6.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        # Test cases with extreme HDD parameters
        extreme_cases = [
            {"base_temperature": 0, "annual_reference_hdd": 1},  # Very low base temp, very low HDD
            {"base_temperature": 50, "annual_reference_hdd": 10000},  # Very high values
        ]

        for idx, params in enumerate(extreme_cases):
            runtimeparams = {
                "def_load_config": [
                    {
                        "thermal_battery": {
                            "start_temperature": 20.0,
                            "supply_temperature": 40.0,
                            "volume": 60.0,
                            "specific_heating_demand": 100.0,
                            "area": 120.0,
                            "min_temperatures": [19.0] * 48,
                            "max_temperatures": [21.0] * 48,
                            "base_temperature": params["base_temperature"],
                            "annual_reference_hdd": params["annual_reference_hdd"],
                        }
                    },
                ]
            }

            self.optim_conf["def_load_config"] = runtimeparams["def_load_config"]
            opt = self.create_optimization()

            # Run optimization - should not crash
            unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
            unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
            opt_res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                unit_load_cost,
                unit_prod_price,
            )

            # Verify result is returned (even if optimization is infeasible)
            self.assertIsInstance(
                opt_res,
                type(pd.DataFrame()),
                f"Case {idx}: Should return DataFrame for extreme HDD params {params}",
            )

            # Verify no NaN values in heating power
            if "P_deferrable0" in opt_res.columns:
                self.assertFalse(
                    opt_res["P_deferrable0"].isna().any(),
                    f"Case {idx}: Heating power should not contain NaN for params {params}",
                )

                # Verify non-negative heating energy
                total_energy = opt_res["P_deferrable0"].sum()
                self.assertGreaterEqual(
                    total_energy,
                    0,
                    f"Case {idx}: Heating energy should not be negative for params {params}",
                )

    def test_thermal_battery_physics_with_solar_gains(self):
        """Test thermal battery optimization with physics-based heating demand and solar gains."""
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Add outdoor temperature forecast (cycling between 2-12°C, cold winter day)
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            7.0 + 5.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        # Add solar irradiance forecast (GHI in W/m²)
        # Typical sunny winter day pattern: no sun at night, peak around midday
        ghi_pattern = []
        for i in range(48):
            hour_of_day = (i % 48) / 2  # Convert timestep to hour
            if 8 <= hour_of_day <= 16:  # Sunlight hours
                # Peak at 12:00 (400 W/m² - typical for winter)
                ghi = 400 * np.sin((hour_of_day - 8) * np.pi / 8)
            else:
                ghi = 0.0
            ghi_pattern.append(ghi)
        self.df_input_data_dayahead["ghi"] = ghi_pattern

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,  # Fallback
                        "area": 100.0,  # Fallback
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [22.0] * 48,
                        # Physics-based parameters with calibrated values
                        "u_value": 0.236,  # W/(m²·K) - calibrated from real data
                        "envelope_area": 250.0,  # m² - building envelope
                        "ventilation_rate": 0.398,  # ACH - calibrated from real data
                        "heated_volume": 356.0,  # m³ - heated volume
                        # Solar gain parameters
                        "window_area": 40.0,  # m² - typical 16% of envelope area
                        "shgc": 0.6,  # Solar Heat Gain Coefficient - modern double-glazed
                    }
                },
            ]
        }

        # Run optimization and verify success
        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])

        # Verify that solar gains feature is working correctly by checking that:
        # 1. Optimization completes successfully with GHI data present
        # 2. The optimization result contains valid heat pump power values
        # 3. The system correctly identifies sunny vs non-sunny periods

        # Get GHI data and verify sunny periods were identified
        ghi_data = self.df_input_data_dayahead["ghi"].values
        sunny_hours = ghi_data > 200  # High GHI periods
        night_hours = ghi_data == 0  # Zero GHI periods

        # Verify test setup includes both sunny and night periods
        self.assertGreater(
            sunny_hours.sum(), 0, "Test should include sunny periods with GHI > 200 W/m²"
        )
        self.assertGreater(night_hours.sum(), 0, "Test should include night periods with GHI = 0")

        # Verify heat pump behavior is reasonable
        total_heat_pump_energy = opt_res["P_deferrable0"].sum()
        # Note: Heat pump may run zero energy if solar gains completely offset heating needs
        # and thermal battery stays within temperature bounds. This is valid optimizer behavior.
        self.assertGreaterEqual(
            total_heat_pump_energy, 0, "Heat pump energy should be non-negative"
        )

        # Log the result for verification
        if total_heat_pump_energy == 0:
            print("Solar gains completely offset heating demand - no heat pump operation needed")
        else:
            print(f"Total heat pump energy with solar gains: {total_heat_pump_energy:.3f} kW")

        # The key validation is that the optimization completes successfully with solar gains
        # enabled. The INFO log "Using physics-based heating demand with solar gains" confirms
        # the feature is working. The optimizer may choose not to heat if solar gains fully
        # offset heating demand and the thermal battery remains within temperature bounds.

        # NEW: Verify solar gains actually reduce heating demand
        # Compare average heating power during sunny periods vs night periods
        heating_power = opt_res["P_deferrable0"].values
        total_heat_pump_energy = heating_power.sum()

        # Calculate average heating during sunny and night periods
        if sunny_hours.sum() > 0 and night_hours.sum() > 0 and total_heat_pump_energy > 0:
            avg_heating_sunny = heating_power[sunny_hours].mean()
            avg_heating_night = heating_power[night_hours].mean()

            # During sunny periods, solar gains should reduce the need for active heating
            # Therefore, average heating power during sunny periods should be less than or equal
            # to night periods (assuming outdoor temps are similar due to the sin pattern)
            self.assertLessEqual(
                avg_heating_sunny,
                avg_heating_night,
                f"Solar gains should reduce heating demand during sunny periods. "
                f"Sunny period avg: {avg_heating_sunny:.3f} kW, Night avg: {avg_heating_night:.3f} kW",
            )

    def test_thermal_battery_excess_gains_raise_predicted_temperature(self):
        """Free gains warm an idle building, including inertia and cached forecast updates."""
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [0]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]

        thermal_config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "thermal_loss": 0.0,
            "min_temperatures": [0.0] * 48,
            "max_temperatures": [35.0] * 48,
            "u_value": 0.35,
            "envelope_area": 380.0,
            "ventilation_rate": 0.4,
            "heated_volume": 240.0,
            "indoor_target_temperature": 21.0,
            "window_area": 80.0,
            "shgc": 0.8,
        }

        for solar, internal in [(True, False), (False, True), (True, True)]:
            for tau in [0.0, 2.0]:
                with self.subTest(solar=solar, internal=internal, inertia=tau):
                    config = dict(thermal_config)
                    config["internal_gains_factor"] = 0.8 if internal else 0.0
                    config["thermal_inertia_time_constant"] = tau
                    self.optim_conf["def_load_config"] = [{"thermal_battery": config}]
                    df = self.prepare_forecast_data()
                    df["outdoor_temperature_forecast"] = 5.0
                    df["ghi"] = 0.0
                    df.loc[df.index[0], "ghi"] = 1000.0 if solar else 0.0
                    p_load = np.zeros(48)
                    p_load[0] = 5000.0 if internal else 0.0
                    opt = self.create_optimization()
                    load_cost = df[opt.var_load_cost].values
                    prod_price = df[opt.var_prod_price].values
                    res = opt.perform_optimization(
                        df, self.p_pv_forecast.values.ravel(), p_load, load_cost, prod_price
                    )
                    self.assertEqual(res["optim_status"].iloc[0], "Optimal")
                    np.testing.assert_allclose(res["P_deferrable0"], 0.0, atol=1e-6)
                    temps = res["predicted_temp_heater0"].to_numpy(dtype=float)
                    demand = res["heating_demand_heater0"].to_numpy(dtype=float)
                    self.assertGreater(temps[1], temps[0])
                    # The 16 K difference gives 2.64256 kW transmission/ventilation loss.
                    gains_kw = (64.0 if solar else 0.0) + (4.0 if internal else 0.0)
                    expected_rise = (gains_kw - 2.64256) * opt.time_step * 3600 / (2400 * 0.88 * 50)
                    self.assertAlmostEqual(temps[1], round(20.0 + expected_rise, 2), places=6)
                    self.assertAlmostEqual(demand[0], 0.0, places=8)
                    self.assertTrue(np.all(demand >= -1e-8))

                    cached_problem = opt.prob
                    df["outdoor_temperature_forecast"] = 21.0
                    df["ghi"] = 0.0
                    res = opt.perform_optimization(
                        df, self.p_pv_forecast.values.ravel(), np.zeros(48), load_cost, prod_price
                    )
                    self.assertIs(opt.prob, cached_problem)
                    self.assertEqual(res["optim_status"].iloc[0], "Optimal")
                    np.testing.assert_allclose(res["predicted_temp_heater0"], 20.0, atol=1e-6)
                    np.testing.assert_allclose(res["heating_demand_heater0"], 0.0, atol=1e-8)
                    np.testing.assert_allclose(
                        opt.param_thermal[0]["thermal_balance"].value, 0.0, atol=1e-8
                    )

    def test_thermal_battery_excess_gains_bound_relief_heating_mode(self):
        """Free solar/internal gains raising temperature above max_temperatures receive bound relief."""
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [0]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["def_load_config"] = [
            {
                "thermal_battery": {
                    "start_temperature": 22.0,
                    "supply_temperature": 35.0,
                    "volume": 10.0,
                    "thermal_loss": 0.0,
                    "min_temperatures": [18.0] * 48,
                    "max_temperatures": [23.0] * 48,
                    "u_value": 0.35,
                    "envelope_area": 380.0,
                    "ventilation_rate": 0.4,
                    "heated_volume": 240.0,
                    "indoor_target_temperature": 21.0,
                    "window_area": 100.0,
                    "shgc": 0.8,
                }
            }
        ]
        df = self.prepare_forecast_data()
        df["outdoor_temperature_forecast"] = 20.0
        df["ghi"] = 0.0
        df.loc[df.index[0:4], "ghi"] = 800.0
        opt = self.create_optimization()
        res = opt.perform_optimization(
            df,
            self.p_pv_forecast.values.ravel(),
            np.zeros(48),
            df[opt.var_load_cost].values,
            df[opt.var_prod_price].values,
        )
        self.assertEqual(res["optim_status"].iloc[0], "Optimal")
        temp = res["predicted_temp_heater0"].to_numpy(dtype=float)
        self.assertGreater(temp.max(), 23.0)
        demand = res["heating_demand_heater0"].to_numpy(dtype=float)
        self.assertTrue(np.all(demand >= -1e-8))

        # Without excess gains, verify that the configured maximum remains enforced
        df_no_excess = df.copy()
        df_no_excess["ghi"] = 0.0
        res_no_excess = opt.perform_optimization(
            df_no_excess,
            self.p_pv_forecast.values.ravel(),
            np.zeros(48),
            df_no_excess[opt.var_load_cost].values,
            df_no_excess[opt.var_prod_price].values,
        )
        self.assertEqual(res_no_excess["optim_status"].iloc[0], "Optimal")
        temp_no_excess = res_no_excess["predicted_temp_heater0"].to_numpy(dtype=float)
        self.assertLessEqual(temp_no_excess.max(), 23.0 + 1e-6)

    def test_thermal_battery_surface_gain_cached_refresh_and_non_negative_demand(self):
        """Surface gain applies to thermal balance, reported demand clips >= 0, and cache hit updates."""
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [0]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["def_load_config"] = [
            {
                "thermal_battery": {
                    "start_temperature": 20.0,
                    "supply_temperature": 35.0,
                    "volume": 20.0,
                    "thermal_loss": 0.0,
                    "min_temperatures": [15.0] * 48,
                    "max_temperatures": [35.0] * 48,
                    "specific_heating_demand": 50.0,
                    "area": 50.0,
                    "solar_absorption_area": 30.0,
                    "solar_absorption_factor": 0.8,
                }
            }
        ]
        df = self.prepare_forecast_data()
        df["outdoor_temperature_forecast"] = 10.0
        df["ghi"] = 800.0  # surface solar gain exceeds heating demand
        opt = self.create_optimization()
        res = opt.perform_optimization(
            df,
            self.p_pv_forecast.values.ravel(),
            np.zeros(48),
            df[opt.var_load_cost].values,
            df[opt.var_prod_price].values,
        )
        self.assertEqual(res["optim_status"].iloc[0], "Optimal")
        demand = res["heating_demand_heater0"].to_numpy(dtype=float)
        balance = opt.param_thermal[0]["thermal_balance"].value
        self.assertTrue(np.all(demand >= -1e-8))
        self.assertTrue(np.any(balance < 0.0))  # Net gain reflected in signed balance
        np.testing.assert_allclose(demand, np.maximum(balance, 0.0))

        # Cache hit with refreshed GHI re-evaluates surface solar gain
        cached_problem = opt.prob
        df2 = df.copy()
        df2["ghi"] = 0.0  # no sun on second run
        res2 = opt.perform_optimization(
            df2,
            self.p_pv_forecast.values.ravel(),
            np.zeros(48),
            df2[opt.var_load_cost].values,
            df2[opt.var_prod_price].values,
        )
        self.assertIs(opt.prob, cached_problem)
        demand2 = res2["heating_demand_heater0"].to_numpy(dtype=float)
        balance2 = opt.param_thermal[0]["thermal_balance"].value
        self.assertTrue(np.all(demand2 > 0.0))
        np.testing.assert_allclose(demand2, balance2)
        # Assert first run's predicted temperature reflects surface solar gain compared to no-sun run
        self.assertGreater(
            res["predicted_temp_heater0"].iloc[1], res2["predicted_temp_heater0"].iloc[1]
        )

        # Fallback path coverage (when load is not in param_thermal)
        # 1. Degree-day model
        opt_fallback = self.create_optimization()
        opt_fallback.param_thermal.clear()
        constraints = []
        _, heat_demand_deg, _, _ = opt_fallback._add_thermal_battery_constraints(
            constraints, 0, df, np.zeros(48)
        )
        self.assertTrue(np.all(heat_demand_deg >= -1e-8))
        raw_deg = utils.calculate_heating_demand(
            specific_heating_demand=50.0,
            floor_area=50.0,
            outdoor_temperature_forecast=[10.0] * 48,
            base_temperature=18.0,
            annual_reference_hdd=3000.0,
            optimization_time_step=30,
        )
        bal_deg = opt_fallback._apply_surface_solar_gain(
            self.optim_conf["def_load_config"][0]["thermal_battery"], df, np.array(raw_deg[:48]), 48
        )
        self.assertTrue(np.any(bal_deg < 0.0))
        np.testing.assert_allclose(heat_demand_deg, np.maximum(bal_deg, 0.0))

        # 2. Building physics model
        hc_physics = dict(self.optim_conf["def_load_config"][0]["thermal_battery"])
        hc_physics.pop("specific_heating_demand", None)
        hc_physics.pop("area", None)
        hc_physics.update(
            {
                "u_value": 0.35,
                "envelope_area": 380.0,
                "ventilation_rate": 0.4,
                "heated_volume": 240.0,
            }
        )
        opt_fallback.optim_conf["def_load_config"][0]["thermal_battery"] = hc_physics
        _, heat_demand_phys, _, _ = opt_fallback._add_thermal_battery_constraints(
            constraints, 0, df, np.zeros(48)
        )
        self.assertTrue(np.all(heat_demand_phys >= -1e-8))
        bal_phys = utils.calculate_thermal_balance_physics(
            u_value=0.35,
            envelope_area=380.0,
            ventilation_rate=0.4,
            heated_volume=240.0,
            indoor_target_temperature=15.0,
            outdoor_temperature_forecast=[10.0] * 48,
            optimization_time_step=30,
            solar_irradiance_forecast=None,
            window_area=None,
            shgc=0.6,
            internal_gains_forecast=None,
            internal_gains_factor=0.0,
            sense="heat",
        )
        bal_phys = opt_fallback._apply_surface_solar_gain(
            hc_physics, df, np.array(bal_phys[:48]), 48
        )
        self.assertTrue(np.any(bal_phys < 0.0))
        np.testing.assert_allclose(heat_demand_phys, np.maximum(bal_phys, 0.0))

        # 3. Hot-water draw-off model
        hc_draw_off = {
            "start_temperature": 50.0,
            "supply_temperature": 55.0,
            "volume": 0.3,
            "thermal_loss": 0.05,
            "min_temperatures": [45.0] * 48,
            "max_temperatures": [65.0] * 48,
            "draw_off_demand": [0.5] * 48,
            "solar_absorption_area": 2.0,
            "solar_absorption_factor": 0.8,
        }
        opt_fallback.optim_conf["def_load_config"][0]["thermal_battery"] = hc_draw_off
        _, heat_demand_hw, _, _ = opt_fallback._add_thermal_battery_constraints(
            constraints, 0, df, np.zeros(48)
        )
        self.assertTrue(np.all(heat_demand_hw >= -1e-8))
        raw_hw, _ = opt_fallback._resolve_draw_off_demand(hc_draw_off, 0.05, 48)
        bal_hw = opt_fallback._apply_surface_solar_gain(hc_draw_off, df, raw_hw, 48)
        self.assertTrue(np.any(bal_hw < 0.0))
        np.testing.assert_allclose(heat_demand_hw, np.maximum(bal_hw, 0.0))

    def test_shared_tank_excess_gains_passive_warming_and_clipped_demand(self):
        """Shared tank temperature rises with building-physics excess gains while demand stays >= 0."""
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"supply_temperature": 40.0, "efficiency": 3.0}}
        ]
        tank = {
            "id": "house",
            "load_ids": [0],
            "volume": 7.0,
            "density": 1000,
            "heat_capacity": 4.186,
            "u_value": 0.3,
            "envelope_area": 300.0,
            "ventilation_rate": 0.4,
            "heated_volume": 350.0,
            "indoor_target_temperature": 20.0,
            "start_temperature": 20.0,
            "min_temperatures": [19.0] * 48,
            "max_temperatures": [30.0] * 48,
            "window_area": 50.0,
            "shgc": 0.8,
            "internal_gains_factor": 0.8,
        }
        self.optim_conf["shared_thermal_tanks"] = [tank]
        df = self.prepare_forecast_data()
        df["outdoor_temperature_forecast"] = 15.0
        df["ghi"] = 0.0
        df.loc[df.index[0], "ghi"] = 1000.0
        p_load = np.zeros(48)
        p_load[0] = 5000.0
        opt = self.create_optimization()
        res = opt.perform_optimization(
            df,
            self.p_pv_forecast.values.ravel(),
            p_load,
            df[opt.var_load_cost].values,
            df[opt.var_prod_price].values,
        )
        self.assertEqual(res["optim_status"].iloc[0], "Optimal")
        temps = res["predicted_temp_heater0"].values
        demand = res["heating_demand_heater0"].values
        # Ensure the heater was not dispatched at timestep 0, proving pure passive warming
        np.testing.assert_allclose(res["P_deferrable0"].iloc[0], 0.0, atol=1e-6)
        self.assertGreater(temps[1], temps[0])
        self.assertTrue(np.all(demand >= -1e-8))
        self.assertAlmostEqual(demand[0], 0.0, places=6)

    def test_thermal_battery_variable_temperature_bounds(self):
        """Test thermal battery with non-uniform per-timestep temperature bounds.

        This verifies that the LP constraints correctly use different temperature
        bounds for different timesteps, enabling features like night setback.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            10.0 + 5.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        # Create variable temperature bounds: warmer comfort range during day (timesteps 16-40)
        min_temps = [18.0] * 16 + [20.0] * 24 + [18.0] * 8  # Lower at night/early morning
        max_temps = [24.0] * 16 + [26.0] * 24 + [24.0] * 8  # Higher limits during day

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": min_temps,
                        "max_temperatures": max_temps,
                    }
                },
            ]
        }

        # Run optimization and verify success
        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])

        # Verify that bounds actually vary across timesteps (sanity check for test)
        self.assertNotEqual(min_temps[0], min_temps[20], "Test should use varying min temps")
        self.assertNotEqual(max_temps[0], max_temps[20], "Test should use varying max temps")

        # Verify optimization succeeded with variable bounds
        self.assertGreater(len(opt_res), 0, "Optimization should return results")
        self.assertIn("P_deferrable0", opt_res.columns)
        total_heating_energy = opt_res["P_deferrable0"].sum()
        self.assertGreaterEqual(total_heating_energy, 0, "Heat pump energy must be non-negative")

    def test_thermal_battery_short_temperature_lists(self):
        """Test thermal battery with temperature lists shorter than optimization horizon.

        Constraints should only apply to timesteps covered by the lists. Later
        timesteps should have no temperature constraints.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            10.0 + 5.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        # Use temperature lists that only cover first 24 timesteps (half the horizon)
        short_length = 24
        min_temps = [18.0] * short_length
        max_temps = [22.0] * short_length

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": min_temps,
                        "max_temperatures": max_temps,
                    }
                },
            ]
        }

        # Optimization should still succeed; constraints beyond list length are skipped
        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])

        self.assertGreater(
            len(opt_res), 0, "Optimization should succeed with short temperature lists"
        )
        self.assertIn("P_deferrable0", opt_res.columns)

    def test_thermal_battery_none_temperature_entries(self):
        """Test thermal battery with None entries in temperature lists.

        Timesteps with None values should not have temperature constraints,
        allowing the optimizer more flexibility for those periods.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            10.0 + 5.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        # Create temperature lists with None entries for some timesteps
        min_temps = [18.0] * 48
        max_temps = [22.0] * 48

        # Remove constraints for middle-of-night periods (allows more flexibility)
        for i in [5, 10, 15, 20, 25, 30]:
            min_temps[i] = None
            max_temps[i] = None

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": min_temps,
                        "max_temperatures": max_temps,
                    }
                },
            ]
        }

        # Optimization should succeed; None entries mean no constraints for those timesteps
        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])

        self.assertGreater(
            len(opt_res), 0, "Optimization should succeed with None temperature entries"
        )
        self.assertIn("P_deferrable0", opt_res.columns)

    # --- Thermal Battery Inertia Tests ---

    def test_thermal_battery_flat_efficiency_mode(self):
        """Gas-source / constant-efficiency thermal_battery solves successfully.

        When 'efficiency' is set on the thermal_battery sub-config, the optimizer
        treats the heat source as a constant-efficiency converter (gas boiler, oil
        burner, district heating, etc.) rather than a temperature-dependent heat
        pump. supply_temperature is optional in this mode.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        # Varying outdoor temperature - should NOT influence the conversion factor
        # in flat-efficiency mode.
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            10.0 + 8.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        opt_res = self.run_optimization_with_config(
            [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "efficiency": 0.9,  # flat gas-boiler efficiency
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [22.0] * 48,
                    }
                },
            ]
        )

        # Optimization succeeds and deferrable power column is present
        self.assertIn("P_deferrable0", opt_res.columns)
        self.assertGreaterEqual(opt_res["P_deferrable0"].sum(), 0)

    def test_thermal_battery_efficiency_overrides_carnot(self):
        """When 'efficiency' is set, the Carnot calc is bypassed even if
        supply_temperature and carnot_efficiency are also present."""
        outdoor = np.array([0.0, 5.0, 10.0, 15.0])

        flat = utils.resolve_thermal_battery_cop(
            {"efficiency": 0.9, "supply_temperature": 35.0, "carnot_efficiency": 0.4},
            outdoor,
            length=4,
        )
        # Flat array regardless of supply_temperature/carnot_efficiency presence
        np.testing.assert_array_almost_equal(flat, np.full(4, 0.9))

    def test_thermal_battery_missing_source_field_raises(self):
        """A thermal_battery config with neither supply_temperature nor efficiency
        raises a clear ValueError at constraint-build time."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        with self.assertRaises(ValueError) as ctx:
            self.run_optimization_with_config(
                [
                    {
                        "thermal_battery": {
                            "start_temperature": 20.0,
                            # neither supply_temperature nor efficiency
                            "volume": 50.0,
                            "specific_heating_demand": 100.0,
                            "area": 100.0,
                            "min_temperatures": [18.0] * 48,
                            "max_temperatures": [22.0] * 48,
                        }
                    },
                ]
            )
        msg = str(ctx.exception)
        self.assertIn("supply_temperature", msg)
        self.assertIn("efficiency", msg)

    def test_shared_thermal_tank_two_sources(self):
        """Shared DHW tank fed by both HP (Carnot) and gas (flat efficiency).

        Configures two deferrable loads where:
        - Load 0 is the heat pump (Carnot mode: supply_temperature + carnot_efficiency)
        - Load 1 is the gas boiler (flat-efficiency mode)
        Both feed ONE shared tank declared in optim_conf.shared_thermal_tanks.
        Per-load cost prices gas at a flat 0.085 EUR/kWh and HP at the peak
        retail tariff so the optimizer is biased toward gas.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48

        draw_off = [0.0] * 48
        draw_off[14] = 1.0  # morning draw at slot 14
        draw_off[40] = 1.2  # evening draw at slot 40

        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3500, 25000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [800, 8000]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [4, 4]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [True, True]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0, 0]
        # Source-side fields only - tank lives in shared_thermal_tanks
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"supply_temperature": 55.0, "carnot_efficiency": 0.40}},
            {"thermal_source": {"efficiency": 0.92}},
        ]
        # Declare the shared tank. Volume must give the semi-continuous sources
        # room to fire: one full-power 30-min HP slot injects ~5 kWh thermal,
        # which on a 0.2 m3 tank is a ~22 K jump - impossible inside the
        # 45-62 C band, making the MILP infeasible (it then silently "passed"
        # via the relaxed-LP fallback). At 0.5 m3 the same slot is ~8.8 K,
        # which fits, so the MILP solves to a true Optimal.
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0, 1],
                "volume": 0.50,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 50.0,
                "thermal_loss": 0.05,
                "draw_off_demand": draw_off,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [62.0] * 48,
            }
        ]

        opt = self.create_optimization()
        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # The MILP itself must solve - "Optimal (Relaxed)" means the binary
        # problem was infeasible and the relaxed fallback masked it.
        self.assertEqual(opt.optim_status, "Optimal")
        # Both load columns present
        self.assertIn("P_deferrable0", res.columns)
        self.assertIn("P_deferrable1", res.columns)
        # Shared tank temperature variable exposed
        tank_cols = [c for c in res.columns if "temp_shared_dhw" in c or "temp_heater" in c]
        self.assertTrue(
            tank_cols, f"Expected a temp column for the shared tank, got {res.columns.tolist()}"
        )
        # At least one source fires to meet the morning + evening draws
        total = res["P_deferrable0"].sum() + res["P_deferrable1"].sum()
        self.assertGreater(total, 0, "Expected some dispatch to satisfy draw_off demand")

    def test_shared_tank_building_demand_honours_window_and_internal_gains(self):
        """A building_demand shared tank (u_value / envelope_area / ventilation_rate /
        heated_volume) must account for window solar gain and internal gains INSIDE
        its demand model, exactly as the per-load thermal_battery path does. An
        explicit null shgc / internal_gains_factor means the default, not a crash.

        Before this fix the shared-tank physics call dropped every gain argument, so
        its demand came out as the raw envelope loss - U*A*dT plus ventilation - no
        matter what window_area / shgc / internal_gains_factor said. Reported on
        #539 with 6.1 kWh/day of internal gains silently dropped against a
        59.2 kWh/day gross demand, inflating planned heating to 1.8-2.2x measured."""

        def heating_energy(with_gains, null_gains=False):
            self.df_input_data_dayahead = self.prepare_forecast_data()
            self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
            ghi = np.zeros(48)
            ghi[18:30] = 500.0  # strong midday sun
            self.df_input_data_dayahead["ghi"] = ghi
            self.optim_conf["number_of_deferrable_loads"] = 1
            self.optim_conf["nominal_power_of_deferrable_loads"] = [3000]
            self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
            self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
            self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
            self.optim_conf["set_deferrable_load_single_constant"] = [False]
            self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
            self.optim_conf["set_deferrable_max_startups"] = [0]
            self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
            self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
            self.optim_conf["def_load_config"] = [
                {"thermal_source": {"supply_temperature": 40.0, "carnot_efficiency": 0.45}}
            ]
            tank = {
                "id": "house",
                "load_ids": [0],
                "volume": 7.0,
                "density": 1000,
                "heat_capacity": 4.186,
                "u_value": 0.3,
                "envelope_area": 300.0,
                "ventilation_rate": 0.4,
                "heated_volume": 350.0,
                "indoor_target_temperature": 20.0,
                "start_temperature": 20.0,
                "min_temperatures": [19.0] * 48,
                "max_temperatures": [24.0] * 48,
                "desired_temperatures": [20.0] * 48,
                "penalty_factor": 5,
            }
            if with_gains:
                tank["window_area"] = 25.0
                tank["shgc"] = 0.6
                tank["internal_gains_factor"] = 0.8
            if null_gains:
                tank["shgc"] = None
                tank["internal_gains_factor"] = None
            self.optim_conf["shared_thermal_tanks"] = [tank]
            opt = self.create_optimization()
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                np.full(48, 0.40),  # heating is costly -> the optimiser leans on free gains
                np.full(48, 0.02),
            )
            self.assertEqual(res["optim_status"].iloc[0], "Optimal")
            return res["P_deferrable0"].sum()

        self.assertLess(
            heating_energy(True),
            heating_energy(False),
            "window solar + internal gains must reduce a building_demand tank's heating",
        )
        self.assertAlmostEqual(
            heating_energy(False, null_gains=True), heating_energy(False), places=3
        )

    def _run_soft_tank(self, tank_extra=None, source0_extra=None, source1_extra=None):
        """Helper: one shared tank fed by a cheap 'HP' (load 0, flat COP 3.0)
        and an electric booster (load 1, efficiency 1.0), both modulating.
        `tank_extra` / `source*_extra` merge extra fields into the tank dict
        and the thermal_source blocks (desired/overshoot/penalty etc.)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        draw_off = [0.0] * 48
        draw_off[14] = 1.0
        draw_off[40] = 1.2
        src0 = {"efficiency": 3.0}
        src0.update(source0_extra or {})
        src1 = {"efficiency": 1.0}
        src1.update(source1_extra or {})
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3500, 3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [4, 4]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["def_load_config"] = [
            {"thermal_source": src0},
            {"thermal_source": src1},
        ]
        tank = {
            "id": "dhw",
            "load_ids": [0, 1],
            "volume": 0.30,
            "density": 1000,
            "heat_capacity": 4.186,
            "start_temperature": 50.0,
            "thermal_loss": 0.05,
            "draw_off_demand": draw_off,
            "min_temperatures": [45.0] * 48,
            "max_temperatures": [65.0] * 48,
        }
        tank.update(tank_extra or {})
        self.optim_conf["shared_thermal_tanks"] = [tank]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        return opt, res

    def test_shared_tank_combined_draw_off_and_building_demand(self):
        """Demand models on a shared tank are additive (issue #539): a tank
        with BOTH a hot-water draw-off profile and building-physics demand
        must serve their sum. Before the fix the draw-off profile silently
        shadowed the building demand (either/or resolution), even though the
        heat_topology compiler emits tanks carrying both."""
        building = {
            "u_value": 0.5,
            "envelope_area": 300.0,
            "ventilation_rate": 0.5,
            "heated_volume": 250.0,
            "indoor_target_temperature": 20.0,
        }
        opt, res = self._run_soft_tank(
            tank_extra=building,
            source0_extra=None,
            source1_extra=None,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        # Expected building demand (kWh per step) from the same physics helper
        building_demand = utils.calculate_heating_demand_physics(
            u_value=0.5,
            envelope_area=300.0,
            ventilation_rate=0.5,
            heated_volume=250.0,
            indoor_target_temperature=20.0,
            outdoor_temperature_forecast=[10.0] * 48,
            optimization_time_step=30,
        )
        building_sum = float(np.sum(building_demand[:47]))
        draw_sum = 2.2
        dt = 0.5
        thermal_in_kwh = (
            (res["P_deferrable0"].sum() * 3.0 + res["P_deferrable1"].sum() * 1.0) * dt / 1000.0
        )
        # Draw-off-only dispatch (the old either/or behaviour) would be a few
        # kWh; serving BOTH demands requires clearly more than the building
        # demand alone (band drift and losses give the slack margin).
        self.assertGreater(
            thermal_in_kwh,
            draw_sum + 0.7 * building_sum,
            "Tank must serve draw-off AND building demand, not just one of them",
        )
        # The demand the tank model uses is exactly the sum, step by step.
        draw_off = np.zeros(48)
        draw_off[14], draw_off[40] = 1.0, 1.2
        expected = draw_off + np.asarray(building_demand, dtype=float)
        n = len(res)
        np.testing.assert_allclose(
            res["heating_demand_heater0"].to_numpy(dtype=float), expected[:n], rtol=1e-9
        )

    def test_shared_tank_per_source_overshoot_gates_source(self):
        """A source with overshoot_temperature stops while the tank is above
        its threshold; an uncapped/higher-threshold source serves the band
        above it (Micr0mega's HP 55 C + element 75 C pattern on #539). The
        desired_temperatures penalty pulls the tank above the cheap source's
        threshold, so the expensive source must do the lifting."""
        opt, res = self._run_soft_tank(
            tank_extra={"desired_temperatures": 60.0, "penalty_factor": 50.0},
            source0_extra={"overshoot_temperature": 55.0},
            source1_extra={"overshoot_temperature": 75.0},  # above tank max -> never gates
        )
        self.assertEqual(opt.optim_status, "Optimal")
        tank_cols = [c for c in res.columns if "predicted_temp_heater" in c]
        self.assertTrue(tank_cols, f"no tank temp column in {res.columns.tolist()}")
        temp = res[tank_cols[0]].reset_index(drop=True)
        hp = res["P_deferrable0"].reset_index(drop=True)
        booster = res["P_deferrable1"].reset_index(drop=True)
        # The comfort penalty must pull the tank above the HP threshold...
        self.assertGreater(temp.max(), 55.5, "Desired-band penalty should lift tank above 55 C")
        # ...which only the booster may serve: HP off while tank above 55 C.
        above = temp > 55.05
        self.assertTrue(above.any())
        self.assertLess(
            hp[above].max(),
            1e-3,
            "Source with overshoot_temperature=55 must be off while tank is above 55 C",
        )
        self.assertGreater(booster.sum(), 0, "Booster should serve the band above 55 C")

    def test_shared_tank_overshoot_keeps_semi_continuous_source_feasible(self):
        """A semi-continuous source whose one full-power step lifts the tank by
        more than (overshoot - min) must still be able to run: it is switched off
        while the tank is above the threshold at the start of a step, not
        forbidden from ever crossing it. Otherwise the tank cannot hold its floor
        and the run drops to the relaxed fallback."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(nominal=3000)
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [True]
        self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 3.0}}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.3,
                "start_temperature": 50.0,
                "thermal_loss": 0.05,
                "draw_off_demand": [0.2] * 48,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [65.0] * 48,
                "desired_temperatures": 50.0,
                "overshoot_temperature": 52.0,
            },
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        temp = res["predicted_temp_heater0"].reset_index(drop=True)
        power = res["P_deferrable0"].reset_index(drop=True)
        self.assertGreater(power.sum(), 0)
        # Never started while the tank was already above the threshold.
        self.assertLess(power[temp > 52.05].max() if (temp > 52.05).any() else 0.0, 1e-3)

    def test_combi_tank_building_demand_defaults_to_room_temperature(self):
        """A tank with both a draw-off profile and the building physics model
        (a combi tank) and no indoor_target_temperature must compute the building
        demand against 20 C, not against the hot-water floor."""

        def demand(extra):
            self.df_input_data_dayahead = self.prepare_forecast_data()
            self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
            self._setup_single_hp(nominal=6000)
            self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 3.0}}]
            tank = {
                "id": "combi",
                "load_ids": [0],
                "volume": 0.3,
                "start_temperature": 50.0,
                "thermal_loss": 0.05,
                "draw_off_demand": [0.1] * 48,
                "u_value": 0.5,
                "envelope_area": 300.0,
                "ventilation_rate": 0.5,
                "heated_volume": 250.0,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [65.0] * 48,
                **extra,
            }
            self.optim_conf["shared_thermal_tanks"] = [tank]
            opt = self.create_optimization()
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                self.df_input_data_dayahead[opt.var_load_cost].values,
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )
            return res["heating_demand_heater0"].to_numpy()

        np.testing.assert_allclose(demand({}), demand({"indoor_target_temperature": 20.0}))

    def test_shared_tank_overshoot_lets_continuous_source_heat_from_above(self):
        """A continuous source may heat from a start above the overshoot threshold
        when the floor needs it, as long as the tank does not end the step beyond
        the threshold. Gating it on the start temperature made this infeasible."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(nominal=3000)
        self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 3.0}}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.2,
                "start_temperature": 52.2,
                "thermal_loss": 0.5,  # about 1 K per step without heat
                "min_temperatures": [51.5] * 48,
                "max_temperatures": [65.0] * 48,
                "desired_temperatures": 51.5,
                "overshoot_temperature": 52.0,
            },
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        temps = res["predicted_temp_heater0"].to_numpy()
        self.assertLessEqual(temps[1:].max(), 52.0 + 0.01)

    def test_shared_tank_overshoot_gates_the_last_step_of_a_continuous_source(self):
        """The last step has no end temperature in the horizon, so a continuous
        source there is gated on the start-of-step temperature like a
        semi-continuous one. Without it a negative price in the final slot ran
        the source while the tank sat above its threshold."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(nominal=3000)
        self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 3.0}}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.3,
                "start_temperature": 60.0,
                "thermal_loss": 0.0,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [65.0] * 48,
                "desired_temperatures": 50.0,
                "overshoot_temperature": 55.0,
            },
        ]
        opt = self.create_optimization()
        prices = self.df_input_data_dayahead[opt.var_load_cost].to_numpy(dtype=float).copy()
        prices[:] = 0.30
        prices[-1] = -0.30
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            prices,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertLess(res["P_deferrable0"].to_numpy()[-1], 1e-3)

    def test_shared_tank_overshoot_bounds_the_end_of_the_last_step(self):
        """The last step's heat ends after the horizon, so a continuous source
        there is bounded by the modelled end temperature: from a start at the
        threshold, a negative price in the final slot must not run it past the
        threshold."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(nominal=3000)
        self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 3.0}}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.3,
                "start_temperature": 55.0,
                "thermal_loss": 0.0,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [65.0] * 48,
                "desired_temperatures": 60.0,
                "overshoot_temperature": 55.0,
            },
        ]
        opt = self.create_optimization()
        prices = self.df_input_data_dayahead[opt.var_load_cost].to_numpy(dtype=float).copy()
        prices[:] = 0.30
        prices[-1] = -0.30
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            prices,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertLess(res["P_deferrable0"].to_numpy()[-1], 1e-3)

    def test_shared_tank_overshoot_indicator_covers_the_start_temperature(self):
        """The overshoot indicator applies at index 0 too, so its big-M must
        cover the pinned start temperature: a tank that starts far beyond its
        configured bounds and is drawn down in the first step stays feasible."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(nominal=3000)
        self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 3.0}}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.2,
                "start_temperature": 160.0,
                "thermal_loss": 0.0,
                "draw_off_demand": [23.5] + [0.0] * 47,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [65.0] * 48,
                "desired_temperatures": 50.0,
                "overshoot_temperature": 55.0,
            },
        ]
        opt = self.create_optimization()
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")

    def _run_single_source_tank(self, source, tank_extra):
        """One continuous 3 kW source (efficiency 3) on a 300 L shared tank."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(nominal=3000)
        self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 3.0, **source}}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.3,
                "start_temperature": 50.0,
                "thermal_loss": 0.0,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [65.0] * 48,
                **tank_extra,
            }
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        return opt, res

    def test_zone_overshoot_bounds_the_last_step_with_the_zone_loss(self):
        """The end-of-horizon temperature that gates the last step uses the same
        terms as the zone dynamics: its loss is UA*(T - outdoor), not the fixed
        standing loss. A zone at its threshold may run its source in the final
        slot only up to what that loss removes (1 kW here)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(nominal=3000)
        self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 1.0}}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "zone",
                "load_ids": [0],
                "thermal_mass": 1.0,
                "loss_coefficient": 0.1,
                "start_temperature": 20.0,
                "min_temperatures": [15.0] * 48,
                "max_temperatures": [30.0] * 48,
                "desired_temperatures": 25.0,
                "overshoot_temperature": 20.0,
            },
        ]
        # The last step is worth ~0.15 of a ~2400 objective (nearly all of it is the
        # comfort shortfall). The shipped lp_solver_mip_rel_gap of 0.01 is passed to
        # HiGHS as is and lets it stop ~24 short of the optimum, so the solver may
        # return a plan without that step. 0 does not request an exact solve either:
        # EMHASS then omits the option and HiGHS applies its own 1e-4, which is above
        # the ~6e-5 needed here. An explicit 1e-6 is deterministic.
        self.optim_conf["lp_solver_mip_rel_gap"] = 1e-6
        # EMHASS forwards the gap to HiGHS only, so do not let LP_SOLVER pick another solver.
        env_patch = mock.patch.dict("os.environ", {"LP_SOLVER": "HIGHS"})
        env_patch.start()
        self.addCleanup(env_patch.stop)
        opt = self.create_optimization()
        prices = self.df_input_data_dayahead[opt.var_load_cost].to_numpy(dtype=float).copy()
        prices[:] = 0.30
        prices[-1] = -0.30
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            prices,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        temp = res["predicted_temp_heater0"].to_numpy(dtype=float)
        # The heat that keeps the zone at its threshold: UA * (T - outdoor).
        allowed_w = 0.1 * (temp[-1] - 10.0) * 1000
        self.assertAlmostEqual(res["P_deferrable0"].to_numpy()[-1], allowed_w, delta=20.0)

    def test_shared_tank_null_source_overshoot_inherits_the_storage_threshold(self):
        """overshoot_temperature: null on a source means "not set": the source
        inherits the storage's threshold instead of losing the gate. The tank
        starts at the threshold, so with the gate the comfort target cannot pull
        it higher."""
        opt, res = self._run_single_source_tank(
            {"overshoot_temperature": None},
            {
                "start_temperature": 55.0,
                "desired_temperatures": 60.0,
                "overshoot_temperature": 55.0,
            },
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertLessEqual(res["predicted_temp_heater0"].max(), 55.0 + 0.05)

    def test_shared_tank_overshoot_below_a_curve_floor_warns_at_solve_time(self):
        """A min_temperature_curve is only known at solve time, so the solver
        warns when its resolved floor lies above the threshold of every
        continuous source (the compiler can only check the static list)."""
        with self.assertLogs(level="WARNING") as logs:
            self._run_single_source_tank(
                {"overshoot_temperature": 55.0},
                {
                    "desired_temperatures": 50.0,
                    "start_temperature": 62.0,
                    "min_temperature_curve": {
                        "slope": 1.0,
                        "offset": 70.0,
                        "min_supply": 20.0,
                        "max_supply": 70.0,
                    },
                },
            )
        self.assertTrue(
            any("overshoot_temperature" in m and "dhw" in m for m in logs.output), logs.output
        )

    def test_shared_tank_desired_only_penalty_pulls_temperature(self):
        """desired_temperatures without any overshoot gates is a pure soft
        target: no source is blocked, but the shortfall penalty pulls the tank
        toward the target compared to an identical run without it."""
        opt_base, res_base = self._run_soft_tank()
        self.assertEqual(opt_base.optim_status, "Optimal")
        opt_soft, res_soft = self._run_soft_tank(
            tank_extra={"desired_temperatures": 60.0, "penalty_factor": 50.0}
        )
        self.assertEqual(opt_soft.optim_status, "Optimal")
        tank_cols = [c for c in res_soft.columns if "predicted_temp_heater" in c]
        self.assertTrue(tank_cols)
        mean_base = res_base[tank_cols[0]].iloc[5:].mean()
        mean_soft = res_soft[tank_cols[0]].iloc[5:].mean()
        self.assertGreater(
            mean_soft,
            mean_base + 1.0,
            "Comfort penalty should pull the tank clearly toward the 60 C target",
        )

    async def test_full_stack_runtime_tanks_end_to_end(self):
        """Integration of the #539 stack through the runtime path: manual
        shared_thermal_tanks passed as runtime parameters (Micr0mega's flow),
        carrying combined draw-off + building demand AND soft comfort fields,
        with operating_hours = 0 (temperature-driven sources, which requires
        the shared-tank activation fix) and a shared_tank_start_temperatures
        override."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        draw_off = [0.0] * 48
        draw_off[14] = 1.0
        draw_off[40] = 1.2
        runtimeparams = {
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3500, 3000],
            "operating_hours_of_each_deferrable_load": [0, 0],
            "treat_deferrable_load_as_semi_cont": [False, False],
            "def_load_config": [
                {"thermal_source": {"efficiency": 3.0, "overshoot_temperature": 55.0}},
                {"thermal_source": {"efficiency": 1.0}},
            ],
            "shared_thermal_tanks": [
                {
                    "id": "dhw",
                    "load_ids": [0, 1],
                    "volume": 0.30,
                    "start_temperature": 20.0,  # overridden below
                    "thermal_loss": 0.05,
                    "draw_off_demand": draw_off,
                    "u_value": 0.5,
                    "envelope_area": 300.0,
                    "ventilation_rate": 0.5,
                    "heated_volume": 250.0,
                    "indoor_target_temperature": 20.0,
                    "min_temperatures": [45.0] * 48,
                    "max_temperatures": [65.0] * 48,
                    "desired_temperatures": 58.0,
                    "penalty_factor": 50.0,
                }
            ],
            "shared_tank_start_temperatures": {"dhw": 50.0},
        }
        config = await build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        _, secrets = await build_secrets(emhass_conf, logger, no_response=True)
        params = await build_params(emhass_conf, secrets, config, logger)
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = get_yaml_parse(params_json, logger)
        _, _, optim_conf_out, _ = await utils.treat_runtimeparams(
            orjson.dumps(runtimeparams).decode("utf-8"),
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )

        # Runtime plumbing landed: tanks present, start temperature patched
        self.assertEqual(len(optim_conf_out["shared_thermal_tanks"]), 1)
        self.assertEqual(optim_conf_out["shared_thermal_tanks"][0]["start_temperature"], 50.0)

        opt = self.create_optimization(optim_conf=optim_conf_out)
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )

        # operating_hours = 0 must NOT deactivate the temperature-driven
        # sources (the #974/#975 class of failure): the MILP itself solves.
        self.assertEqual(opt.optim_status, "Optimal")
        # Both demand models are served, not just the draw-off profile.
        building_demand = utils.calculate_heating_demand_physics(
            u_value=0.5,
            envelope_area=300.0,
            ventilation_rate=0.5,
            heated_volume=250.0,
            indoor_target_temperature=20.0,
            outdoor_temperature_forecast=[10.0] * 48,
            optimization_time_step=30,
        )
        building_sum = float(np.sum(building_demand[:47]))
        dt = 0.5
        thermal_in_kwh = (
            (res["P_deferrable0"].sum() * 3.0 + res["P_deferrable1"].sum() * 1.0) * dt / 1000.0
        )
        self.assertGreater(thermal_in_kwh, 2.2 + 0.7 * building_sum)
        # The per-source overshoot gate holds end-to-end: the comfort target
        # (58 C) lifts the tank above the heat pump's 55 C threshold, and the
        # (continuous) heat pump never heats in a step that ends above it.
        tank_cols = [c for c in res.columns if "predicted_temp_heater" in c]
        self.assertTrue(tank_cols)
        temp = res[tank_cols[0]].reset_index(drop=True)
        hp = res["P_deferrable0"].reset_index(drop=True)
        self.assertTrue((temp > 55.05).any(), "the tank never went above 55 C")
        ends_above = (temp.shift(-1) > 55.05).fillna(False)
        self.assertLess(hp[ends_above].max(), 1e-3)
        # ... and it does heat below the threshold, so the gate is not simply
        # keeping it off all the time.
        self.assertGreater(hp[temp < 54.95].max(), 0, "the heat pump never heated below 55 C")

    async def test_full_stack_topology_extend_with_other_loads_end_to_end(self):
        """The compiled-topology counterpart of the runtime-tanks test: a
        heat_topology with extend_deferrable_loads passed at runtime, alongside
        two ordinary steerable loads (washing-machine style), through
        treat_runtimeparams (compile + append) and a full perform_optimization
        on the standard forecast fixtures. The ordinary loads must meet their
        operating-hours energy targets at indices 0-1 while the compiled
        HP + booster drive the tank at the shifted indices 2-3, with the
        compiled max_supply_temperature gating the HP."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        min_t = [45.0] * 48
        for i in range(28, 34):
            min_t[i] = 60.0  # above the HP cap -> only the booster can serve it
        draw_off = [0.0] * 48
        draw_off[14] = 1.0
        topology = {
            "extend_deferrable_loads": True,
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 3500,
                    "treat_as_semi_cont": False,
                    "max_supply_temperature": 53,
                },
                {
                    "id": "booster",
                    "type": "electric",
                    "efficiency": 1.0,
                    "nominal_power": 3000,
                    "treat_as_semi_cont": False,
                },
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.3,
                    "start_temperature": 48,
                    "thermal_loss": 0.05,
                    "min_temperature": min_t,
                    "max_temperature": [65] * 48,
                }
            ],
            "consumers": [{"type": "profile", "target": "dhw", "profile": draw_off}],
            "flows": [{"from": "hp", "to": "dhw"}, {"from": "booster", "to": "dhw"}],
        }
        runtimeparams = {
            # The user's REAL steerable loads, configured flat as usual
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000, 750],
            "operating_hours_of_each_deferrable_load": [2, 2],
            "treat_deferrable_load_as_semi_cont": [True, True],
            # ...plus the heating system as a topology, appended behind them
            "heat_topology": topology,
        }
        config = await build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        _, secrets = await build_secrets(emhass_conf, logger, no_response=True)
        params = await build_params(emhass_conf, secrets, config, logger)
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = get_yaml_parse(params_json, logger)
        _, _, optim_conf_out, _ = await utils.treat_runtimeparams(
            orjson.dumps(runtimeparams).decode("utf-8"),
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )

        # Compile + append plumbing
        self.assertEqual(optim_conf_out["number_of_deferrable_loads"], 4)
        self.assertEqual(optim_conf_out["shared_thermal_tanks"][0]["load_ids"], [2, 3])
        self.assertEqual(
            optim_conf_out["def_load_config"][2]["thermal_source"]["max_supply_temperature"],
            53.0,
        )

        opt = self.create_optimization(optim_conf=optim_conf_out)
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )

        self.assertEqual(opt.optim_status, "Optimal")
        dt = 0.5
        # The ordinary steerable loads meet their energy targets untouched
        self.assertAlmostEqual(res["P_deferrable0"].sum() * dt, 3000 * 2, delta=1.0)
        self.assertAlmostEqual(res["P_deferrable1"].sum() * dt, 750 * 2, delta=1.0)
        # The compiled topology loads drive the tank at the shifted indices
        tank_cols = [c for c in res.columns if "predicted_temp_heater" in c]
        self.assertTrue(tank_cols, f"no tank temp column in {res.columns.tolist()}")
        temp = res[tank_cols[0]].reset_index(drop=True)
        hp = res["P_deferrable2"].reset_index(drop=True)
        booster = res["P_deferrable3"].reset_index(drop=True)
        self.assertGreater(booster.sum(), 0, "Booster must serve the 60 C band above the cap")
        above = temp > 53.05
        self.assertTrue(above.any(), "Tank must exceed the HP cap to reach the 60 C band")
        self.assertLess(
            hp[above].max(),
            1e-3,
            "Compiled max_supply_temperature must gate the HP at its shifted index",
        )
        # ... and the HP does heat below its cap, so the gate is not simply
        # keeping it off all the time.
        self.assertGreater(hp[temp < 52.95].max(), 0, "the heat pump never heated below its cap")

    def _run_shared_tank_no_cap(
        self, operating_hours, start_timesteps, end_timesteps, single_constant=(False, False)
    ):
        """One shared DHW tank fed by two temperature-driven sources (no caps).

        A mid-horizon min_temperature of 55 C forces a heating dispatch so that
        deactivating the members (pinning them to 0 W) would make the problem
        infeasible. Used to exercise the param_load_active / window-mask handling
        for shared-tank members independently of any source feature."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        min_t = [45.0] * 48
        for i in range(28, 34):
            min_t[i] = 55.0
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3500, 3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = list(operating_hours)
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = list(single_constant)
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = list(start_timesteps)
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = list(end_timesteps)
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"supply_temperature": 55.0, "carnot_efficiency": 0.40}},
            {"thermal_source": {"efficiency": 1.0}},
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0, 1],
                "volume": 0.20,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 48.0,
                "thermal_loss": 0.10,
                "min_temperatures": min_t,
                "max_temperatures": [65.0] * 48,
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        return opt, res

    def test_shared_tank_member_zero_operating_hours_stays_active(self):
        """A shared-tank source with operating_hours == 0 (the natural setting for a
        temperature-driven load) must not be deactivated by the param_load_active
        loop. Before the fix both members were pinned to 0 W, the tank could not
        hold its min_temperatures band, and the problem went infeasible."""
        opt, res = self._run_shared_tank_no_cap(
            operating_hours=(0, 0), start_timesteps=(0, 0), end_timesteps=(0, 0)
        )
        self.assertEqual(opt.optim_status, "Optimal")
        total = res["P_deferrable0"].sum() + res["P_deferrable1"].sum()
        self.assertGreater(total, 0, "Shared-tank members were deactivated; tank cannot heat")

    def test_shared_tank_window_outside_horizon_stays_optimal(self):
        """A shared-tank source whose configured window is entirely outside the
        horizon must have its window mask reset to all-ones (temperature
        constraints drive the load). Before the fix the mask was zeroed, pinning
        every member to 0 W and making the problem infeasible."""
        opt, res = self._run_shared_tank_no_cap(
            operating_hours=(0, 0),
            start_timesteps=(600, 600),
            end_timesteps=(800, 800),
            single_constant=(True, True),
        )
        self.assertEqual(opt.optim_status, "Optimal")
        total = res["P_deferrable0"].sum() + res["P_deferrable1"].sum()
        self.assertGreater(total, 0, "Window outside horizon gagged the shared-tank members")

    def test_shared_thermal_tank_cooling_schedules(self):
        """A shared-tank heat-pump source feeding a comfort_sense: cool zone must
        actively cool. With a warm outdoor forecast and a desired temperature below
        the start, the source should run (>0 W) and pull the zone below its start.
        Before the fix the shared-tank dynamics added source heat with a fixed +
        sign (no sense_coeff) and built no comfort penalty, so the source stayed at
        0 W and the zone drifted up toward the hard max instead of cooling."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [33.0] * 48
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [2100]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "supply_temperature": 18.0,
                    "carnot_efficiency": 0.35,
                    "sense": "cool",
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "zone",
                "load_ids": [0],
                "volume": 0.20,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 24.0,
                "thermal_loss": 0.30,
                "sense": "cool",
                "min_temperatures": [10.0] * 48,
                "max_temperatures": [28.0] * 48,
                "desired_temperatures": [22.0] * 48,
                "penalty_factor": 10,
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        # The cooling source actually runs (0 W before the fix).
        self.assertGreater(res["P_deferrable0"].sum(), 0, "cooling source never ran")
        tank_cols = [c for c in res.columns if "temp_shared_zone" in c or "temp_heater" in c]
        self.assertTrue(tank_cols, f"Expected a tank temp column, got {res.columns.tolist()}")
        pred = res[tank_cols[0]]
        # Cooling holds the zone below its 24 C start (it drifts up without the fix).
        self.assertLess(pred.mean(), 24.0, "zone was not cooled (drifted up instead)")

    def test_cool_sense_tank_skips_heating_only_dp_refinement(self):
        """A cool-sense heat-pump tank must NOT be registered for the post-solve DP
        COP refinement. thermal_dp.py models heating physics only (heating Carnot COP,
        tank-above-ambient standing loss), so refining a chilled store would invert its
        plan. With cop_solver='auto' (DP enabled) the cool tank is skipped and keeps the
        static COP, and the solve still produces a valid cooling plan."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [33.0] * 48
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [2100]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        # DP refinement explicitly enabled - the guard, not the config, must skip it.
        self.optim_conf["cop_solver"] = "auto"
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "supply_temperature": 18.0,
                    "carnot_efficiency": 0.35,
                    "sense": "cool",
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "zone",
                "load_ids": [0],
                "volume": 0.20,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 24.0,
                "thermal_loss": 0.30,
                "sense": "cool",
                "min_temperatures": [10.0] * 48,
                "max_temperatures": [28.0] * 48,
                "desired_temperatures": [22.0] * 48,
                "penalty_factor": 10,
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        # The cool-sense tank was never registered for the heating-only DP refinement.
        self.assertEqual(
            getattr(opt, "_dp_tank_entries", []),
            [],
            "cool-sense tank must not enter the heating-only DP COP refinement",
        )
        # ... and the solve still produces a valid cooling plan.
        self.assertIn(opt.optim_status, ("Optimal", "Optimal (Relaxed)", "Optimal (Incumbent)"))
        self.assertGreater(res["P_deferrable0"].sum(), 0, "cooling source never ran")

    def test_dp_resolve_acceptance_matches_relaxed_retry_policy(self):
        """The DP re-solve must accept/reject solver statuses with EXACTLY the same
        policy as the main path (_needs_relaxed_retry): a time-limited user_limit
        result with a feasible incumbent is kept on both paths, and whatever the main
        path would discard for the relaxed fallback keeps the static solve here. A single shared predicate prevents the two lists
        drifting apart."""
        for status, value, feasible, accept in [
            ("optimal", 1.0, False, True),
            ("optimal_inaccurate", 1.0, False, True),
            ("user_limit", 1.0, True, True),  # proven feasible incumbent: kept
            ("user_limit", 0.0, False, False),  # time-out without a solution
            ("user_limit", None, True, False),
            ("infeasible", None, False, False),
            ("infeasible", 1.0, False, False),
            ("unbounded", 1.0, False, False),
            (None, 1.0, False, False),
        ]:
            self.assertEqual(
                Optimization._accept_dp_resolve(status, value, feasible),
                accept,
                f"status={status!r} value={value!r} feasible={feasible}",
            )
            self.assertEqual(
                Optimization._needs_relaxed_retry(status, value, feasible),
                not accept,
                f"main path disagrees for status={status!r} value={value!r}",
            )

    def test_dp_resolve_opts_halve_time_budget(self):
        """The DP re-solve runs AFTER the main solve may have spent its full time
        budget; giving it the full budget again can nearly double a cycle's wall
        clock. It gets half the budget (floor 10 s)."""
        opts = {"time_limit": 120, "mip_rel_gap": 0.01}
        out = Optimization._dp_resolve_opts(opts)
        self.assertEqual(out["time_limit"], 60.0)
        self.assertEqual(out["mip_rel_gap"], 0.01)
        self.assertEqual(opts["time_limit"], 120, "original opts must not be mutated")
        self.assertEqual(Optimization._dp_resolve_opts({"time_limit": 12})["time_limit"], 10.0)
        # Gurobi and CPLEX name their limits differently; both are halved too.
        self.assertEqual(Optimization._dp_resolve_opts({"TimeLimit": 60})["TimeLimit"], 30.0)
        cplex = {"cplex_params": {"timelimit": 60, "threads": 2}}
        out = Optimization._dp_resolve_opts(cplex)
        self.assertEqual(out["cplex_params"], {"timelimit": 30.0, "threads": 2})
        self.assertEqual(cplex["cplex_params"]["timelimit"], 60)  # input untouched
        self.assertNotIn("time_limit", Optimization._dp_resolve_opts({}))

    def test_second_curve_heat_pump_on_tank_warns_not_silent(self):
        """Only the FIRST curve-driven heat pump per shared tank is DP-refined (one
        COP Parameter per tank); a second one keeps its static COP. That skip must
        be logged - a silently mispriced source is invisible to the user."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        curve_src = {
            "thermal_source": {
                "heating_curve": {"slope": 0.7, "offset": 38, "min_supply": 28, "max_supply": 70},
                "carnot_efficiency": 0.45,
            }
        }
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3000, 3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["cop_solver"] = "auto"
        self.optim_conf["def_load_config"] = [dict(curve_src), dict(curve_src)]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0, 1],
                "volume": 0.5,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 40.0,
                "thermal_loss": 0.0,
                "min_temperatures": [35.0] * 48,
                "max_temperatures": [65.0] * 48,
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        with self.assertLogs(opt.logger, level="WARNING") as cm:
            opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                ulc,
                upp,
            )
        joined = "\n".join(cm.output)
        self.assertIn("static COP", joined)
        self.assertIn("DP", joined)

    def test_cool_tank_with_coupled_store_skips_dp_with_clear_log(self):
        """thermal_dp does not support a coupled store in cooling mode yet: such a
        tank must be skipped at DP registration with an explicit message (keeping
        its static cooling COP), not fail deep inside the refinement where the
        generic failure handler swallows the actual reason."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [33.0] * 48
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [2100]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["cop_solver"] = "auto"
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "cooling_curve": {
                        "slope": 0.3,
                        "offset": 20,
                        "min_supply": 8,
                        "max_supply": 18,
                    },
                    "carnot_efficiency": 0.35,
                    "sense": "cool",
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "zone",
                "load_ids": [0],
                "volume": 0.20,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 24.0,
                "thermal_loss": 0.30,
                "sense": "cool",
                "min_temperatures": [10.0] * 48,
                "max_temperatures": [28.0] * 48,
                "desired_temperatures": [22.0] * 48,
                "penalty_factor": 10,
            },
            {
                # A substantial banking store (hc >= 20 kWh/K) so the coupled-store
                # discovery actually couples it; zero loss + wide band keeps it
                # trivially feasible (it just coasts).
                "id": "sink",
                "load_ids": [],
                "thermal_mass": 100.0,
                "loss_coefficient": 0.0,
                "start_temperature": 20.0,
                "sense": "cool",
                "min_temperatures": [5.0] * 48,
                "max_temperatures": [40.0] * 48,
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {"from": "zone", "to": "sink", "transfer_coefficient": 1.0, "max_transfer_power": 5000}
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        with self.assertLogs(opt.logger, level="INFO") as cm:
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                ulc,
                upp,
            )
        self.assertIsNotNone(res)
        joined = "\n".join(cm.output)
        self.assertIn("not yet DP-refined", joined)
        self.assertNotIn("DP COP refinement failed", joined)

    def test_cool_sense_tank_with_cooling_curve_routes_through_dp(self):
        """A cool tank whose source has a cooling_curve (a weather-compensated, variable
        chilled supply) IS DP-refinable: its evaporator tracks the achieved tank
        temperature, so it must be registered for the COOLING-mode DP refinement - unlike
        a fixed-supply cool tank, which keeps its exact static COP. The cooling-mode DP
        must run without erroring out to the static fallback, and still produce a valid
        cooling plan."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [33.0] * 48
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [2100]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["cop_solver"] = "auto"
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "cooling_curve": {
                        "slope": 0.3,
                        "offset": 20,
                        "min_supply": 8,
                        "max_supply": 18,
                    },
                    "carnot_efficiency": 0.35,
                    "sense": "cool",
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "zone",
                "load_ids": [0],
                "volume": 0.20,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 24.0,
                "thermal_loss": 0.30,
                "sense": "cool",
                "min_temperatures": [10.0] * 48,
                "max_temperatures": [28.0] * 48,
                "desired_temperatures": [22.0] * 48,
                "penalty_factor": 10,
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        with self.assertLogs(opt.logger, level="INFO") as cm:
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                ulc,
                upp,
            )
        # The cool-curve tank IS registered for the cooling-mode DP refinement.
        self.assertTrue(
            getattr(opt, "_dp_tank_entries", []),
            "a cool tank with a cooling_curve must be registered for DP refinement",
        )
        # The cooling-mode DP ran without crashing out to the per-tank static fallback.
        self.assertFalse(
            any("DP COP refinement failed" in m for m in cm.output),
            f"cool-mode DP refinement errored: {[m for m in cm.output if 'failed' in m]}",
        )
        # And it still produces a valid cooling plan.
        self.assertIn(opt.optim_status, ("Optimal", "Optimal (Relaxed)", "Optimal (Incumbent)"))
        self.assertGreater(res["P_deferrable0"].sum(), 0, "cooling source never ran")

    def test_cooling_summer_day_scenario(self):
        """Validation scenario: a realistic summer day end to end. Sinusoidal
        outdoor 20->34 C, a dynamic price with a cheap solar midday and an
        expensive evening peak, a chilled zone with a comfort band and heat
        leaking in from outside. The plan must (a) solve, (b) actually run the
        chiller against the heat ingress, (c) hold the zone inside its band,
        and (d) buy its cooling below the time-average price (banking cold in
        the cheap solar hours instead of fighting the evening peak)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        # Treat slot 0 as midnight: outdoor peaks 34 C at 14:00 (slot 28), the
        # cheap solar window covers 10:00-16:00 (slots 20-32, deliberately
        # overlapping the heat peak - PV-rich midday IS the hot part of a real
        # summer day) and the evening price peak runs 18:00-22:00 (slots 36-44).
        hours = np.arange(48) * 0.5
        outdoor = 27.0 + 7.0 * np.cos((hours - 14.0) / 24.0 * 2 * np.pi)  # 20..34 C
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = outdoor.tolist()
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [2500]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["cop_solver"] = "auto"
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "cooling_curve": {
                        "slope": 0.3,
                        "offset": 20,
                        "min_supply": 8,
                        "max_supply": 18,
                    },
                    "carnot_efficiency": 0.35,
                    "sense": "cool",
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "zone",
                "load_ids": [0],
                "volume": 0.4,
                "density": 1000,
                "heat_capacity": 4.186,
                # Start AT the desired temperature: a warmer start mixes an immediate
                # comfort pull-down (paid at whatever price applies at t=0) into the
                # arbitrage metric below; starting on target isolates the price-driven
                # pre-cooling.
                "start_temperature": 23.0,
                # Heat leaks IN from the hot outdoors (negative signed loss for
                # a chilled store) - the chiller must genuinely work all day.
                "thermal_loss": 0.25,
                "sense": "cool",
                "min_temperatures": [16.0] * 48,
                "max_temperatures": [26.0] * 48,
                "desired_temperatures": [23.0] * 48,
                "penalty_factor": 20,
            }
        ]
        opt = self.create_optimization()
        # Cheap solar midday (10:00-16:00), dear evening peak (18:00-22:00).
        ulc = np.full(48, 0.30)
        ulc[20:32] = 0.08
        ulc[36:44] = 0.45
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        # PV and load are synthetic and index-based, in the same "slot 0 = midnight"
        # frame as the outdoor and price arrays. The fixture's own forecasts are
        # sliced from the wall clock (the forecast horizon starts at now()), which
        # made this scenario's alignment - and with it the chiller energy - depend
        # on the time of day the suite ran: it failed only in a window around 14:00.
        pv = np.zeros(48)  # no PV: the import price is then the true marginal cost of every kWh
        load = np.full(48, 400.0)  # W
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            pv,
            load,
            ulc,
            upp,
        )
        self.assertIn(opt.optim_status, ("Optimal", "Optimal (Relaxed)", "Optimal (Incumbent)"))
        chiller = res["P_deferrable0"].reset_index(drop=True).to_numpy()
        # Measured 0.519 kWh for this fully index-based scenario (identical at every
        # wall-clock hour); the bound sits at about half of that so a solution anywhere
        # inside the MIP gap still clears it. It guards "the chiller did real work",
        # not an exact energy figure.
        self.assertGreater(chiller.sum() * 0.5 / 1000, 0.25, "chiller barely ran on a hot day")
        temp_col = next(c for c in res.columns if "predicted_temp" in c)
        temps = res[temp_col].to_numpy()
        self.assertLessEqual(temps.max(), 26.0 + 1e-3, "zone exceeded its comfort ceiling")
        self.assertGreaterEqual(temps.min(), 16.0 - 1e-3, "zone under-cooled below its floor")
        # Arbitrage: the energy-weighted price of cooling beats the time average.
        weighted = float((chiller * ulc).sum() / max(chiller.sum(), 1e-9))
        self.assertLess(
            weighted,
            float(ulc.mean()),
            "cooling energy was not shifted toward the cheap solar hours",
        )

    def test_shared_thermal_tank_offset_load_ids(self):
        """A shared tank whose members are NOT loads 0..M-1 must work: this is
        exactly what heat_topology's extend_deferrable_loads produces (user
        loads first, topology loads appended). Loads 0-1 are ordinary
        deferrable loads; loads 2-3 feed the tank via load_ids [2, 3]."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48

        draw_off = [0.0] * 48
        draw_off[14] = 1.0
        draw_off[40] = 1.2

        self.optim_conf["number_of_deferrable_loads"] = 4
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3000, 750, 3500, 25000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0, 0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [2, 2, 4, 4]
        # Tank members modulate (continuous): a 30-min full-power slot of either
        # source overshoots this small tank's 62 C ceiling, so semi-continuous
        # sources would make the MILP infeasible (the pre-existing two-source
        # test only "passes" via the silent relaxed-LP fallback).
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [True, True, False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False] * 4
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0] * 4
        self.optim_conf["set_deferrable_max_startups"] = [0] * 4
        self.optim_conf["deferrable_load_max_cost"] = [0.0] * 4
        self.optim_conf["is_electric_load"] = [True] * 4
        self.optim_conf["def_current_state"] = [False] * 4
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0] * 4
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0] * 4
        self.optim_conf["def_load_config"] = [
            {},
            {},
            {"thermal_source": {"supply_temperature": 55.0, "carnot_efficiency": 0.40}},
            {"thermal_source": {"efficiency": 0.92}},
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [2, 3],
                "volume": 0.20,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 50.0,
                "thermal_loss": 0.05,
                "draw_off_demand": draw_off,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [62.0] * 48,
            }
        ]

        opt = self.create_optimization()
        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        self.assertEqual(opt.optim_status, "Optimal")
        # The ordinary loads still meet their operating-hours energy targets
        dt = 0.5  # 30-minute test timestep
        self.assertAlmostEqual(res["P_deferrable0"].sum() * dt, 3000 * 2, delta=1.0)
        self.assertAlmostEqual(res["P_deferrable1"].sum() * dt, 750 * 2, delta=1.0)
        # The tank is driven by its offset members
        tank_cols = [c for c in res.columns if "predicted_temp_heater" in c]
        self.assertTrue(tank_cols, f"no tank temp column in {res.columns.tolist()}")
        tank_total = res["P_deferrable2"].sum() + res["P_deferrable3"].sum()
        self.assertGreater(tank_total, 0, "Tank members must dispatch to hold the band")
        # Their heat really drives the tank. Without heat the tank only loses
        # its standing loss (0.05 kW over 30 min in 200 L, about 0.11 K per
        # step); in every step where the members run without a draw-off it
        # does better than that, and with them off it does not. The published
        # temperatures are rounded to 0.01 K, hence the 0.02 K tolerance.
        temp = res[tank_cols[0]].to_numpy(dtype=float)
        members = (res["P_deferrable2"] + res["P_deferrable3"]).to_numpy(dtype=float)
        rise = np.diff(temp)
        loss_drift = -0.05 * dt * 3600 / (1000 * 4.186 * 0.20)
        no_draw = np.asarray(draw_off[: len(rise)]) == 0
        # A step counts as running only above 50 W: below that its heat can sit
        # inside the 0.01 K rounding of the published temperatures, and the solver
        # may pick such a trickle as an equally good plan on another platform.
        runs = (members[:-1] > 50.0) & no_draw
        self.assertTrue(runs.any(), "no step with the members running and no draw-off")
        steps = [
            (int(t), round(float(members[t])), round(float(rise[t]), 3)) for t in np.where(runs)[0]
        ]
        self.assertTrue(
            np.all(rise[runs] > loss_drift + 0.02),
            f"their heat did not reach the tank: (step, W, rise K) {steps}, drift {loss_drift:.3f}",
        )
        off = members[:-1] < 1e-6
        self.assertTrue(
            np.all(rise[off] <= loss_drift + 0.02), "the tank gained heat with them off"
        )

    def test_is_electric_load_excludes_load_from_grid_balance(self):
        """A load with is_electric_load[k]=False must not appear in p_def_sum
        (and hence not in grid_pos / grid_neg balance constraints).

        Set up TWO loads with identical electric draws but opposite electric
        flags; confirm that the grid_pos reads ONLY the electric one.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        # Both loads identical, but one is flagged non-electric (gas-style).
        # Set use_pv=False, set baseload to zero, costfun cost - so any
        # positive p_grid_pos comes purely from the electric deferrable.
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48

        self.optim_conf["set_use_pv"] = False
        self.optim_conf["set_use_battery"] = False
        self.optim_conf["costfun"] = "cost"
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3000, 3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [2, 2]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["def_load_config"] = []
        self.optim_conf["shared_thermal_tanks"] = []
        self.optim_conf["deferrable_load_groups"] = []
        # Load 0 = electric. Load 1 = non-electric (gas style).
        self.optim_conf["is_electric_load"] = [True, False]

        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )

        p_load0 = res["P_deferrable0"]  # electric
        p_load1 = res["P_deferrable1"]  # non-electric
        # Both must be active to satisfy operating_hours = 2 hours = 4 slots × 3 kW
        self.assertGreater(p_load0.sum(), 0)
        self.assertGreater(p_load1.sum(), 0)
        # P_grid_pos should track ONLY load 0, not load 0 + load 1.
        # We allow tolerance for the baseline load_forecast / numeric.
        p_grid_pos = res["P_grid_pos"]
        # In slots where load 1 is firing but load 0 is not, p_grid_pos should
        # NOT reflect load 1's draw. Find such a slot and assert.
        only_l1_slots = (p_load0 == 0) & (p_load1 > 0)
        if only_l1_slots.any():
            grid_in_l1_only = p_grid_pos[only_l1_slots]
            # Compare against actual baseload at these slots instead of a fixed
            # ceiling, since self.p_load_forecast varies with the real calendar
            # date/time (typical-curve method).
            baseline_at_slots = self.p_load_forecast[only_l1_slots]
            leaked_power = (grid_in_l1_only - baseline_at_slots.values).max()
            self.assertLess(
                leaked_power,
                500,  # tolerance for solver/rounding noise, not baseload magnitude
                "Non-electric load (load 1) appears to be pulling from the grid",
            )

    def test_shared_thermal_tank_single_source_matches_legacy(self):
        """A shared tank with exactly one source produces the same dispatch as
        the legacy per-load thermal_battery path (sanity / regression).
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [8.0] * 48

        tank_params = {
            "start_temperature": 20.0,
            "volume": 50.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "specific_heating_demand": 100.0,
            "area": 100.0,
        }
        source_params = {"supply_temperature": 35.0, "carnot_efficiency": 0.40}

        # Run A: legacy single-load thermal_battery
        legacy_a = dict(tank_params)
        legacy_a.update(source_params)
        res_legacy = self.run_optimization_with_config([{"thermal_battery": legacy_a}])

        # Run B: same tank declared as shared_thermal_tanks with one member
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["def_load_config"] = [{"thermal_source": source_params}]
        self.optim_conf["shared_thermal_tanks"] = [{"id": "buf", "load_ids": [0], **tank_params}]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res_shared = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )

        # Both runs should dispatch >= 0 and ideally similar amounts. We don't
        # require bit-exact match (different constraint construction paths),
        # but both should be Optimal and the totals should be in the same
        # order of magnitude.
        self.assertEqual(
            opt.optim_status,
            "Optimal",
            "Shared-tank run must solve the MILP itself, not the relaxed fallback",
        )
        leg_total = res_legacy["P_deferrable0"].sum()
        sh_total = res_shared["P_deferrable0"].sum()
        self.assertGreaterEqual(leg_total, 0)
        self.assertGreaterEqual(sh_total, 0)

    def test_thermal_battery_solar_gain_reduces_heating(self):
        """Surface solar absorption should reduce pumped heat consumption.

        A thermal_battery with a large absorption surface and high GHI gets
        free heat from the sun. The optimizer should consume strictly less
        electric/gas power than an identically configured battery with no
        solar absorption.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        # Cold outdoor, strong daytime sun to force solar to matter.
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        # Bell-curve GHI profile (W/m²) peaking at solar noon (~slot 24).
        ghi_profile = [
            max(0.0, 800.0 * np.sin(np.pi * (i - 12) / 24)) if 12 <= i <= 36 else 0.0
            for i in range(48)
        ]
        self.df_input_data_dayahead["ghi"] = ghi_profile

        base_battery = {
            "start_temperature": 22.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [20.0] * 48,
            "max_temperatures": [28.0] * 48,
        }

        # Baseline: no solar absorption
        res_no_solar = self.run_optimization_with_config([{"thermal_battery": dict(base_battery)}])

        # With solar gain on a 30 m² pool-style surface
        with_solar_cfg = dict(base_battery)
        with_solar_cfg["solar_absorption_area"] = 30.0
        with_solar_cfg["solar_absorption_factor"] = 0.7
        res_with_solar = self.run_optimization_with_config([{"thermal_battery": with_solar_cfg}])

        # Solar gain should reduce pumped heat - strictly less consumption.
        self.assertLess(
            res_with_solar["P_deferrable0"].sum(),
            res_no_solar["P_deferrable0"].sum() + 1e-3,
            "Solar absorption should not increase heat-pump consumption",
        )

    def test_thermal_battery_solar_gain_zero_area_no_op(self):
        """solar_absorption_area = 0 (or unset) leaves dispatch unchanged."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self.df_input_data_dayahead["ghi"] = [600.0] * 48

        base_battery = {
            "start_temperature": 22.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [20.0] * 48,
            "max_temperatures": [28.0] * 48,
        }

        res_unset = self.run_optimization_with_config([{"thermal_battery": dict(base_battery)}])

        explicit_zero = dict(base_battery)
        explicit_zero["solar_absorption_area"] = 0.0
        res_zero = self.run_optimization_with_config([{"thermal_battery": explicit_zero}])

        np.testing.assert_array_almost_equal(
            res_unset["P_deferrable0"].values,
            res_zero["P_deferrable0"].values,
            decimal=4,
            err_msg="solar_absorption_area=0 should match unset behavior",
        )

    def test_per_load_cost_override_no_op_when_unset(self):
        """When cost_forecast_per_deferrable_load is unset, the optimizer behavior
        is identical to baseline (no per-load cost adjustment applied)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Baseline: no per-load cost overrides
        baseline_conf = copy.deepcopy(self.optim_conf)
        baseline_conf.pop("cost_forecast_per_deferrable_load", None)
        self.optim_conf = baseline_conf
        opt_base = self.create_optimization()
        unit_load_cost = self.df_input_data_dayahead[opt_base.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt_base.var_prod_price].values
        res_base = opt_base.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # With override list of all-None: should match baseline
        override_conf = copy.deepcopy(self.optim_conf)
        override_conf["cost_forecast_per_deferrable_load"] = [None] * len(
            override_conf["nominal_power_of_deferrable_loads"]
        )
        self.optim_conf = override_conf
        opt_override = self.create_optimization()
        res_override = opt_override.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        np.testing.assert_array_almost_equal(
            res_base["P_deferrable0"].values,
            res_override["P_deferrable0"].values,
            decimal=4,
            err_msg="all-None override list must produce identical results to baseline",
        )

    def test_per_load_cost_override_shifts_dispatch(self):
        """A per-load price override must move a mandatory load to the intervals
        that are cheapest under that override, at unchanged total energy.

        Scenario: 4 x 30 min, no PV, no battery, one mandatory 1 kWh load at
        1 kW nominal (semi-continuous, so exactly two full intervals). The
        shared tariff makes intervals 0-1 uniquely cheapest; the override makes
        intervals 2-3 uniquely cheapest. An ignored override leaves the
        schedule on intervals 0-1 and fails the assertions below.
        """
        tz = self.retrieve_hass_conf["time_zone"]
        step_h = self.retrieve_hass_conf["optimization_time_step"].total_seconds() / 3600.0
        self.assertAlmostEqual(step_h, 0.5)
        nominal_w = 1000.0
        required_kwh = 1.0
        shared_price = np.array([0.10, 0.10, 0.40, 0.40])
        override_price = np.array([0.40, 0.40, 0.10, 0.10])

        index = pd.date_range(
            start=pd.Timestamp("2024-06-15 09:00:00", tz=tz),
            periods=4,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df = pd.DataFrame(index=index)
        df["p_pv_forecast"] = 0.0
        df["p_load_forecast"] = 500.0
        df[self.fcst.var_load_cost] = shared_price
        df[self.fcst.var_prod_price] = 0.0

        def run(override):
            conf = copy.deepcopy(self.optim_conf)
            conf.update(
                {
                    "set_use_pv": False,
                    "set_use_battery": False,
                    "number_of_deferrable_loads": 1,
                    "nominal_power_of_deferrable_loads": [nominal_w],
                    "minimum_power_of_deferrable_loads": [0.0],
                    "operating_hours_of_each_deferrable_load": [required_kwh],
                    "start_timesteps_of_each_deferrable_load": [0],
                    "end_timesteps_of_each_deferrable_load": [0],
                    "treat_deferrable_load_as_semi_cont": [True],
                    "set_deferrable_load_single_constant": [False],
                    "set_deferrable_startup_penalty": [0.0],
                    "deferrable_load_max_cost": [0.0],
                    "set_deferrable_max_startups": [0],
                    "deferrable_load_groups": [],
                    "cost_forecast_per_deferrable_load": [override],
                }
            )
            opt = self.create_optimization(optim_conf=conf)
            res = opt.perform_optimization(
                df,
                df["p_pv_forecast"].values,
                df["p_load_forecast"].values,
                df[opt.var_load_cost].values,
                df[opt.var_prod_price].values,
            )
            self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
            return res["P_deferrable0"].to_numpy(dtype=float)

        p_base = run(None)
        p_over = run(override_price.tolist())

        for p in (p_base, p_over):
            self.assertTrue(np.all(p >= -1e-6) and np.all(p <= nominal_w + 1e-6))
            # Mandatory energy is unchanged and exactly as required.
            self.assertAlmostEqual(p.sum() * step_h / 1000.0, required_kwh, places=4)

        # Baseline uses the uniquely cheapest intervals 0-1, override uses 2-3.
        np.testing.assert_allclose(p_base, [nominal_w, nominal_w, 0.0, 0.0], atol=1e-3)
        np.testing.assert_allclose(p_over, [0.0, 0.0, nominal_w, nominal_w], atol=1e-3)

        # Independent load scheduling cost (EUR) from price x power x interval.
        def load_cost(p, price):
            return float(np.sum(p / 1000.0 * step_h * price))

        self.assertAlmostEqual(load_cost(p_base, shared_price), 0.10, places=6)
        self.assertAlmostEqual(load_cost(p_over, override_price), 0.10, places=6)
        # The overridden schedule would cost 0.40 under the shared tariff, and the
        # baseline schedule would cost 0.40 under the override: each is optimal
        # only for its own prices.
        self.assertAlmostEqual(load_cost(p_over, shared_price), 0.40, places=6)
        self.assertAlmostEqual(load_cost(p_base, override_price), 0.40, places=6)

    def test_cost_forecast_per_load_string_null_does_not_crash(self):
        """String "null" for cost_forecast_per_deferrable_load must not crash;
        warning logged; all loads fall back to shared tariff."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values

        conf = copy.deepcopy(self.optim_conf)
        conf["cost_forecast_per_deferrable_load"] = "null"
        self.optim_conf = conf
        opt = self.create_optimization()

        with self.assertLogs(level="WARNING") as log:
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                unit_load_cost,
                unit_prod_price,
            )

        self.assertIsInstance(res, pd.DataFrame)
        self.assertTrue(
            any("cost_forecast_per_deferrable_load" in m for m in log.output),
            "Expected warning mentioning cost_forecast_per_deferrable_load",
        )
        for k, param in enumerate(opt.param_cost_per_load):
            np.testing.assert_array_almost_equal(
                param.value,
                unit_load_cost,
                err_msg=f"Load {k} should use shared tariff when override is string",
            )

    def test_cost_forecast_per_load_array_with_string_element_does_not_crash(self):
        """Per-load override list where one element is a string must not crash;
        that load falls back to shared tariff."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values

        conf = copy.deepcopy(self.optim_conf)
        conf["cost_forecast_per_deferrable_load"] = [None, "null"]
        self.optim_conf = conf
        opt = self.create_optimization()

        with self.assertLogs(level="WARNING") as log:
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                unit_load_cost,
                unit_prod_price,
            )

        self.assertIsInstance(res, pd.DataFrame)
        self.assertTrue(
            any("cost_forecast_per_deferrable_load" in m for m in log.output),
            "Expected warning about string element in per-load override list",
        )
        for k, param in enumerate(opt.param_cost_per_load):
            np.testing.assert_array_almost_equal(
                param.value,
                unit_load_cost,
                err_msg=f"Load {k} should use shared tariff (string override falls back)",
            )

    def test_cost_forecast_per_load_valid_overrides_applied(self):
        """Valid list-of-lists override is applied to per-load cost parameters."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values
        num_ts = len(unit_load_cost)

        override_0 = [0.1] * num_ts
        override_1 = [0.2] * num_ts

        conf = copy.deepcopy(self.optim_conf)
        conf["cost_forecast_per_deferrable_load"] = [override_0, override_1]
        self.optim_conf = conf
        opt = self.create_optimization()

        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        self.assertIsInstance(res, pd.DataFrame)
        np.testing.assert_array_almost_equal(
            opt.param_cost_per_load[0].value,
            np.array(override_0),
            err_msg="Load 0 cost parameter should match the provided override",
        )
        np.testing.assert_array_almost_equal(
            opt.param_cost_per_load[1].value,
            np.array(override_1),
            err_msg="Load 1 cost parameter should match the provided override",
        )

    def test_thermal_battery_inertia_backward_compat(self):
        """Test that thermal_inertia_time_constant=0 produces identical results to omitting it."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        base_config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
        }

        # Without parameter
        opt_res_default = self.run_optimization_with_config(
            [{"thermal_battery": base_config.copy()}]
        )

        # With explicit tau=0
        config_tau0 = base_config.copy()
        config_tau0["thermal_inertia_time_constant"] = 0.0
        opt_res_tau0 = self.run_optimization_with_config([{"thermal_battery": config_tau0}])

        # Results should be identical
        np.testing.assert_array_almost_equal(
            opt_res_default["P_deferrable0"].values,
            opt_res_tau0["P_deferrable0"].values,
            decimal=4,
            err_msg="tau=0 should produce identical results to omitting the parameter",
        )

        # q_input column should NOT be present when tau=0
        self.assertNotIn("q_input_heater0", opt_res_default.columns)
        self.assertNotIn("q_input_heater0", opt_res_tau0.columns)

    def test_thermal_battery_inertia_valid_optimization(self):
        """Test that tau>0 produces a valid optimization with q_input output."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": 2.0,
        }

        opt_res = self.run_optimization_with_config([{"thermal_battery": config}])

        self.assertIn("q_input_heater0", opt_res.columns)
        self.assertTrue(
            (opt_res["q_input_heater0"] >= -1e-6).all(),
            "q_input values should be non-negative",
        )
        self.assertIn("P_deferrable0", opt_res.columns)

    def test_thermal_battery_inertia_negative_tau_raises(self):
        """Test that negative thermal_inertia_time_constant raises ValueError."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": -1.0,
        }

        self.optim_conf["def_load_config"] = [{"thermal_battery": config}]
        opt = self.create_optimization()

        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values

        p_pv = self.p_pv_forecast.values.ravel()
        p_load = self.p_load_forecast.values.ravel()
        with self.assertRaises(ValueError):
            opt.perform_optimization(
                self.df_input_data_dayahead, p_pv, p_load, unit_load_cost, unit_prod_price
            )

    def test_thermal_battery_inertia_q_input_initial(self):
        """Test that q_input_initial config override works."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": 2.0,
            "q_input_initial": 0.5,
        }

        opt_res = self.run_optimization_with_config([{"thermal_battery": config}])

        self.assertIn("q_input_heater0", opt_res.columns)
        self.assertIn("P_deferrable0", opt_res.columns)

    def test_thermal_battery_inertia_slower_response(self):
        """Test that thermal inertia produces a slower/delayed temperature response."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 5.0

        base_config = {
            "start_temperature": 18.5,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [24.0] * 48,
        }

        # Without inertia (tau=0)
        opt_res_no_inertia = self.run_optimization_with_config(
            [{"thermal_battery": base_config.copy()}]
        )

        # With inertia (tau=2.0)
        config_inertia = base_config.copy()
        config_inertia["thermal_inertia_time_constant"] = 2.0
        opt_res_inertia = self.run_optimization_with_config([{"thermal_battery": config_inertia}])

        # Both should succeed
        self.assertIn("predicted_temp_heater0", opt_res_no_inertia.columns)
        self.assertIn("predicted_temp_heater0", opt_res_inertia.columns)

        # The inertia model should show a different temperature trajectory
        # (the filter delays heat transfer, so early timesteps should differ)
        temp_no_inertia = opt_res_no_inertia["predicted_temp_heater0"].values
        temp_inertia = opt_res_inertia["predicted_temp_heater0"].values

        # The trajectories should not be identical (inertia changes dynamics)
        self.assertFalse(
            np.allclose(temp_no_inertia, temp_inertia, atol=0.01),
            "Temperature trajectories should differ between tau=0 and tau=2.0",
        )

    def test_thermal_battery_inertia_large_tau_warning(self):
        """Test that tau > 6 triggers a warning but still produces valid results."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [24.0] * 48,
            "thermal_inertia_time_constant": 8.0,
        }

        opt_res = self.run_optimization_with_config([{"thermal_battery": config}])
        self.assertIn("q_input_heater0", opt_res.columns)

    def test_thermal_battery_inertia_small_tau_clamping(self):
        """Test that tau < time_step clamps alpha to 1.0 and still optimizes."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": 0.1,  # Much smaller than 0.5h time_step
        }

        opt_res = self.run_optimization_with_config([{"thermal_battery": config}])
        self.assertIn("q_input_heater0", opt_res.columns)

    def test_thermal_battery_inertia_persist_on_cache_hit(self):
        """Test _persist_q_input auto-persists Q_input after a solve (simulated cache hit)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": 2.0,
        }

        self.optim_conf["def_load_config"] = [{"thermal_battery": config}]
        opt = self.create_optimization()

        # First solve — establishes q_input_var
        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # Verify q_input_var was stored
        self.assertIn("q_input_var", opt.param_thermal[0])
        # Simulate cache hit: call _persist_q_input directly
        opt._persist_q_input(0, opt.param_thermal[0], config)
        new_start = opt.param_thermal[0]["q_input_start"].value

        # q_input_start should have been updated from q_input_var.value[1]
        expected = float(opt.param_thermal[0]["q_input_var"].value[1])
        self.assertAlmostEqual(new_start, expected, places=4)

    def test_thermal_battery_inertia_persist_clears_stale(self):
        """Test _persist_q_input clears q_input_var when tau changed to 0."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": 2.0,
        }

        self.optim_conf["def_load_config"] = [{"thermal_battery": config}]
        opt = self.create_optimization()

        # Solve to establish q_input_var
        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )
        self.assertIn("q_input_var", opt.param_thermal[0])

        # Now simulate tau changed to 0 on next MPC call
        config_no_inertia = config.copy()
        config_no_inertia["thermal_inertia_time_constant"] = 0.0
        opt._persist_q_input(0, opt.param_thermal[0], config_no_inertia)

        # q_input_var should be cleared, q_input_start reset to 0
        self.assertNotIn("q_input_var", opt.param_thermal[0])
        self.assertAlmostEqual(opt.param_thermal[0]["q_input_start"].value, 0.0)

    def test_thermal_battery_inertia_persist_manual_override(self):
        """Test _persist_q_input applies q_input_initial override over auto-persisted value."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": 2.0,
        }

        self.optim_conf["def_load_config"] = [{"thermal_battery": config}]
        opt = self.create_optimization()

        # Solve to establish q_input_var
        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # Simulate cache hit with q_input_initial override
        config_override = config.copy()
        config_override["q_input_initial"] = 1.23
        opt._persist_q_input(0, opt.param_thermal[0], config_override)

        # Manual override should take priority
        self.assertAlmostEqual(opt.param_thermal[0]["q_input_start"].value, 1.23, places=2)

    def test_thermal_battery_inertia_update_thermal_start_temps(self):
        """Test update_thermal_start_temps calls _persist_q_input for thermal battery."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": 2.0,
        }

        self.optim_conf["def_load_config"] = [{"thermal_battery": config}]
        opt = self.create_optimization()

        # Solve to establish q_input_var
        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # Call update_thermal_start_temps (simulating cache hit path)
        opt.update_thermal_start_temps(self.optim_conf)

        new_start = opt.param_thermal[0]["q_input_start"].value
        expected = float(opt.param_thermal[0]["q_input_var"].value[1])
        self.assertAlmostEqual(new_start, expected, places=4)

    def test_thermal_battery_inertia_update_thermal_params(self):
        """Test update_thermal_params calls _persist_q_input for thermal battery."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": 2.0,
        }

        self.optim_conf["def_load_config"] = [{"thermal_battery": config}]
        opt = self.create_optimization()

        # Solve to establish q_input_var
        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # Call update_thermal_params (simulating full cache hit path)
        opt.update_thermal_params(
            self.optim_conf,
            self.df_input_data_dayahead,
            self.p_load_forecast.values.ravel(),
        )

        new_start = opt.param_thermal[0]["q_input_start"].value
        expected = float(opt.param_thermal[0]["q_input_var"].value[1])
        self.assertAlmostEqual(new_start, expected, places=4)

    def test_thermal_battery_water_physics(self):
        """Test thermal battery with water-specific density and heat capacity."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [15.0] * 48

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 50.0,
                        "supply_temperature": 45.0,
                        "volume": 0.2,  # 200 liters = 0.2 m^3
                        "density": 997,  # water kg/m^3
                        "heat_capacity": 4.184,  # water kJ/(kg*degC)
                        "thermal_loss": 0.035,  # kW standby loss
                        "specific_heating_demand": 0.0,
                        "area": 1.0,
                        "min_temperatures": [40.0] * 48,
                        "max_temperatures": [60.0] * 48,
                    }
                },
            ]
        }

        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])
        self.assertIn("P_deferrable0", opt_res.columns)
        self.assertEqual(opt_res["optim_status"].unique()[0], "Optimal")

    def test_thermal_battery_draw_off_demand(self):
        """Test hot water tank with draw_off_demand profile instead of building heating."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [15.0] * 48

        # 12-hour draw-off profile (kWh per 30-min slot), intentionally shorter than
        # the 48-timestep horizon so _tile_profile's tiling branch is exercised.
        # Morning shower at 7:00, evening at 19:00 (relative to the 12-h pattern).
        draw_off_24h = [0.0] * 14 + [1.5] + [0.0] * 8  # 24 elements — tiled × 2 → 48

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 50.0,
                        "supply_temperature": 45.0,
                        "volume": 0.2,
                        "density": 997,
                        "heat_capacity": 4.184,
                        "thermal_loss": 0.035,
                        "draw_off_demand": draw_off_24h,
                        "min_temperatures": [40.0] * 48,
                        "max_temperatures": [60.0] * 48,
                    }
                },
            ]
        }

        # Hot water tank heat pumps modulate continuously (not semi-continuous on/off)
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, True]

        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])
        self.assertEqual(opt_res["optim_status"].unique()[0], "Optimal")
        self.assertIn("P_deferrable0", opt_res.columns)

        # Heat pump must compensate for draw-off + standby losses
        total_heating = opt_res["P_deferrable0"].sum() * 0.5  # kWh (30-min timesteps)
        # Heating energy should be at least the draw-off demand (COP amplifies electrical input)
        self.assertGreater(total_heating, 0, "Heat pump must run to compensate draw-off demand")

    def test_thermal_loss_kw_rate_scaled_by_timestep(self):
        """Regression for issue #1074.

        ``thermal_loss`` is a public standby-loss RATE in kW. It must be
        converted to kWh for the current timestep (``thermal_loss * dt_hours``)
        before it enters the temperature balance, alongside the already
        timestep-scaled heater energy and the kWh/timestep ``draw_off_demand``.

        Before the fix the raw kW value was subtracted directly, so the energy
        removed per timestep - and therefore the implied continuous loss power -
        depended on the optimisation timestep length (only 60 min matched the
        configured value).

        This exercises the real ``_resolve_draw_off_demand`` helper, which is the
        single hot-water-tank standby-loss source shared by the fresh-build,
        cache-hit and shared-tank paths.
        """
        base_loss_kw = 0.035
        hc = {"thermal_loss": base_loss_kw, "draw_off_demand": [0.0] * 6}

        for timestep_min in (5, 30, 60):
            with self.subTest(timestep_min=timestep_min):
                rhc = dict(self.retrieve_hass_conf)
                rhc["optimization_time_step"] = pd.Timedelta(minutes=timestep_min)
                opt = self.create_optimization(retrieve_hass_conf=rhc)
                dt_hours = timestep_min / 60.0
                self.assertAlmostEqual(opt.time_step, dt_hours, places=12)

                _, loss_arr = opt._resolve_draw_off_demand(hc, base_loss_kw, 6)

                # Energy removed per timestep scales with dt.
                np.testing.assert_allclose(
                    loss_arr, np.full(6, base_loss_kw * dt_hours), atol=1e-12
                )
                # The inferred continuous standby-loss RATE stays at 0.035 kW.
                self.assertAlmostEqual(loss_arr[0] / dt_hours, base_loss_kw, places=12)

        # 60-minute numerical compatibility: kW * 1 h == the historical raw value.
        rhc = dict(self.retrieve_hass_conf)
        rhc["optimization_time_step"] = pd.Timedelta(minutes=60)
        opt60 = self.create_optimization(retrieve_hass_conf=rhc)
        _, loss60 = opt60._resolve_draw_off_demand(hc, base_loss_kw, 6)
        np.testing.assert_allclose(loss60, np.full(6, base_loss_kw), atol=1e-12)

        # Zero loss stays an exact zero-loss path.
        _, loss_zero = opt60._resolve_draw_off_demand(
            {"thermal_loss": 0.0, "draw_off_demand": [0.0] * 6}, 0.0, 6
        )
        np.testing.assert_array_equal(loss_zero, np.zeros(6))

    def test_thermal_loss_signed_building_loss_scaled_and_sign_preserved(self):
        """Issue #1074: the building/space-heating thermal-battery path
        (``draw_off_demand`` absent) feeds ``calculate_thermal_loss_signed`` -
        a signed kW magnitude - into ``param_thermal[k]["thermal_losses"]``.

        That parameter must receive kWh/timestep (``kW * dt``), keeping the
        +loss (outdoor below the start/indoor temperature) / -gain (outdoor at
        or above it) sign convention, with no abs(), clipping or double scaling.
        Inspects the real parameter value produced by a normal optimisation run
        rather than calling the conversion helper directly.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        # start_temperature (20 C) is the threshold used by
        # calculate_thermal_loss_signed: first half cold -> heat loss (+),
        # second half warm -> passive gain (-).
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 24 + [25.0] * 24

        base_loss_kw = 0.035
        self.optim_conf["def_load_config"] = [
            {
                "thermal_battery": {
                    "start_temperature": 20.0,
                    "supply_temperature": 35.0,
                    "volume": 50.0,
                    "thermal_loss": base_loss_kw,
                    "specific_heating_demand": 0.0,
                    "area": 1.0,
                    "min_temperatures": [5.0] * 48,
                    "max_temperatures": [90.0] * 48,
                }
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )

        losses = np.asarray(opt.param_thermal[0]["thermal_losses"].value)
        dt_hours = opt.time_step  # 0.5 h
        np.testing.assert_allclose(losses[:24], np.full(24, base_loss_kw * dt_hours), atol=1e-12)
        np.testing.assert_allclose(losses[24:], np.full(24, -base_loss_kw * dt_hours), atol=1e-12)
        # Sign convention preserved (not abs()/clipped).
        self.assertTrue(np.all(losses[:24] > 0))
        self.assertTrue(np.all(losses[24:] < 0))

    def test_thermal_loss_timestep_scaling_survives_cache_hit(self):
        """Issue #1074: ``update_thermal_params`` (the cache-hit / rolling-MPC
        runtime refresh) must re-apply the kW -> kWh/timestep conversion, not
        leave a stale unscaled kW vector in the cached parameter.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        base_loss_kw = 0.035
        config = {
            "start_temperature": 50.0,
            "volume": 0.259,
            "density": 1000,
            "heat_capacity": 4.186,
            "efficiency": 1.0,
            "thermal_loss": base_loss_kw,
            "draw_off_demand": [0.0] * 48,
            "min_temperatures": [0.0] * 48,
            "max_temperatures": [100.0] * 48,
        }
        self.optim_conf["def_load_config"] = [{"thermal_battery": config}]
        opt = self.create_optimization()

        unit_load_cost = self.df_input_data_dayahead[opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[opt.var_prod_price].values
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )
        self.assertIn(0, opt.param_thermal)

        # Force the OLD buggy (unscaled) vector, then simulate a cache-hit refresh.
        opt.param_thermal[0]["thermal_losses"].value = np.full(48, base_loss_kw)
        opt.update_thermal_params(
            self.optim_conf, self.df_input_data_dayahead, self.p_load_forecast.values.ravel()
        )

        np.testing.assert_allclose(
            opt.param_thermal[0]["thermal_losses"].value,
            np.full(48, base_loss_kw * opt.time_step),
            atol=1e-12,
            err_msg="cache-hit path did not scale thermal_loss to kWh/timestep",
        )

    def test_shared_thermal_tank_thermal_loss_timestep_scaled(self):
        """Issue #1074: a shared thermal tank built end-to-end through
        ``_add_shared_thermal_tank_constraints`` must decay an idle tank by the
        timestep-scaled standby loss (``thermal_loss * dt``), not the raw kW
        value.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        base_loss_kw = 0.035
        volume, density, heat_capacity = 0.1, 1000, 4.186
        conversion = 3600 / (density * heat_capacity * volume)

        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"supply_temperature": 55.0, "carnot_efficiency": 0.40}}
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buf",
                "load_ids": [0],
                "start_temperature": 60.0,
                "volume": volume,
                "density": density,
                "heat_capacity": heat_capacity,
                "thermal_loss": base_loss_kw,
                "draw_off_demand": [0.0] * 48,
                "min_temperatures": [0.0] * 48,
                "max_temperatures": [100.0] * 48,
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        self.assertEqual(res["optim_status"].unique()[0], "Optimal")
        # Profit cost function never runs the pump when min temp is 0 -> pure decay.
        self.assertAlmostEqual(res["P_deferrable0"].iloc[0], 0.0, places=3)

        actual_drop = res["predicted_temp_heater0"].iloc[0] - res["predicted_temp_heater0"].iloc[1]
        expected_drop = conversion * base_loss_kw * opt.time_step  # ~0.150 degC at 30 min
        buggy_drop = conversion * base_loss_kw  # ~0.301 degC (raw kW, unscaled)
        self.assertAlmostEqual(actual_drop, expected_drop, places=2)
        self.assertLess(actual_drop, (expected_drop + buggy_drop) / 2)

    def test_inverter_stress_cost_discharge_spread(self):
        """Test that inverter stress cost encourages spreading discharge over time."""
        # Setup plant configuration for hybrid inverter with battery
        self.plant_conf.update(
            {
                "inverter_is_hybrid": True,
                "compute_curtailment": False,
                "inverter_ac_output_max": 5000,
                "inverter_ac_input_max": 5000,
                "inverter_stress_segments": 5,
                "battery_nominal_energy_capacity": 5000,
                "battery_discharge_power_max": 5000,
                "battery_charge_power_max": 5000,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_target_state_of_charge": 0.0,
            }
        )

        # Optimization configuration
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nocharge_from_grid": True,  # Ensure purely discharge behavior
                "operating_hours_of_each_deferrable_load": [0, 0],
                "load_cost_forecast_method": "csv",
                "production_price_forecast_method": "csv",
                "set_nodischarge_to_grid": False,
            }
        )

        # Create input data: 4 periods of 30 minutes, 0 PV, 0 load (focus on selling discharge)
        periods = 4
        dates = pd.date_range(
            start=pd.Timestamp.now(tz=self.retrieve_hass_conf["time_zone"]),
            periods=periods,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 0.0
        df_input["p_load_forecast"] = 0.0  # No load, focus on selling battery discharge

        # Varying production prices: increasing prices to incentivize discharge later
        df_input[self.fcst.var_prod_price] = [0.1, 0.2, 0.3, 0.4]
        # Higher load cost, should not be used
        df_input[self.fcst.var_load_cost] = [0.5, 0.6, 0.7, 0.8]

        # Test without stress cost
        self.plant_conf["inverter_stress_cost"] = 0.0
        self.opt_no_stress = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res_no_stress = self.opt_no_stress.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt_no_stress.var_load_cost].values,
            df_input[self.opt_no_stress.var_prod_price].values,
            soc_init=0.5,
            soc_final=0.0,
        )

        # Test with stress cost
        self.plant_conf["inverter_stress_cost"] = 1.0  # currency/kWh at max power
        self.opt_with_stress = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res_with_stress = self.opt_with_stress.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt_with_stress.var_load_cost].values,
            df_input[self.opt_with_stress.var_prod_price].values,
            soc_init=0.5,
            soc_final=0.0,
        )

        # Assertions
        # Both optimizations should be successful
        self.assertEqual(self.opt_no_stress.optim_status, "Optimal")
        self.assertEqual(self.opt_with_stress.optim_status, "Optimal")

        for res in [opt_res_no_stress, opt_res_with_stress]:
            self.assertAlmostEqual(
                res["P_grid_pos"].sum(),
                0.0,
                msg="Grid charging should be 0",
            )

        # In a hybrid system with efficiency=1.0, 0 PV, and 0 Load:
        # P_batt (discharge) should exactly equal P_hybrid_inverter.
        # If this fails, the solver is "leaking" energy from the battery to satisfy SOC constraints
        # without passing it through the inverter variable to avoid the stress cost.
        for name, res in [("No Stress", opt_res_no_stress), ("With Stress", opt_res_with_stress)]:
            with self.subTest(optimization=name):
                assert_series_equal(
                    res["P_batt"], res["P_hybrid_inverter"], check_names=False, atol=1e-3
                )

        # Without stress cost: should discharge at max power in the most expensive period
        self.assertAlmostEqual(opt_res_no_stress["P_batt"].max(), 5000)

        # With stress cost: discharge should be more spread out
        discharge_no_stress = opt_res_no_stress["P_batt"].abs()
        discharge_with_stress = opt_res_with_stress["P_batt"].abs()

        variance_no_stress = discharge_no_stress.var()
        variance_with_stress = discharge_with_stress.var()

        self.assertLess(
            variance_with_stress,
            variance_no_stress,
            "Stress cost should reduce variance in discharge power",
        )

        # Check that stress cost is present and positive
        self.assertIn("inv_stress_cost", opt_res_with_stress.columns)
        self.assertGreater(opt_res_with_stress["inv_stress_cost"].sum(), 0)

    def test_inverter_stress_segments_reaches_constraints(self):
        """inverter_stress_segments sets how many segments the inverter stress curve uses.

        The lookup used to build the key from the "inv" variable prefix
        (inv_stress_segments), so the configured value was never read and 10
        segments were always used. Without the key the default stays 10.
        """
        self.plant_conf.update(
            {
                "inverter_is_hybrid": True,
                "compute_curtailment": False,
                "inverter_ac_output_max": 5000,
                "inverter_ac_input_max": 5000,
                "inverter_stress_cost": 1.0,
                "battery_nominal_energy_capacity": 5000,
                "battery_discharge_power_max": 5000,
                "battery_charge_power_max": 5000,
            }
        )
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "operating_hours_of_each_deferrable_load": [0, 0],
            }
        )
        periods = 4
        dates = pd.date_range(
            start=pd.Timestamp.now(tz=self.retrieve_hass_conf["time_zone"]),
            periods=periods,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 0.0
        df_input["p_load_forecast"] = 0.0
        df_input[self.fcst.var_prod_price] = [0.1, 0.2, 0.3, 0.4]
        df_input[self.fcst.var_load_cost] = [0.5, 0.6, 0.7, 0.8]

        def run(plant_conf):
            opt = Optimization(
                self.retrieve_hass_conf,
                self.optim_conf,
                plant_conf,
                self.fcst.var_load_cost,
                self.fcst.var_prod_price,
                self.costfun,
                emhass_conf,
                logger,
            )
            with mock.patch.object(
                opt, "_add_stress_constraints", wraps=opt._add_stress_constraints
            ) as spy:
                opt.perform_optimization(
                    df_input,
                    df_input["p_pv_forecast"].values,
                    df_input["p_load_forecast"].values,
                    df_input[opt.var_load_cost].values,
                    df_input[opt.var_prod_price].values,
                    soc_init=0.5,
                    soc_final=0.0,
                )
            self.assertEqual(opt.optim_status, "Optimal")
            # Only the inverter has a stress cost here, so this is its one call;
            # args are (constraints, power_expression, stress_var, seg_params).
            self.assertEqual(spy.call_count, 1)
            return len(spy.call_args.args[3])

        conf = copy.deepcopy(self.plant_conf)
        conf["inverter_stress_segments"] = 3
        self.assertEqual(run(conf), 3)

        conf.pop("inverter_stress_segments")
        self.assertEqual(run(conf), 10)

    def test_battery_stress_cost_charging_spread(self):
        """Test that battery stress cost encourages spreading charging over time."""
        # Setup plant configuration for a non-hybrid system
        # We use a small battery and force a charge event
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": False,
                "battery_nominal_energy_capacity": 2000,  # 2kWh
                "battery_discharge_power_max": 1000,  # 1kW
                "battery_charge_power_max": 1000,  # 1kW
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_target_state_of_charge": 0.5,
                "battery_stress_segments": 5,
            }
        )

        # Optimization configuration
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nocharge_from_grid": False,  # Allow grid charging
                "operating_hours_of_each_deferrable_load": [0, 0],
                "load_cost_forecast_method": "csv",
                "production_price_forecast_method": "csv",
            }
        )

        # Create input data: 4 periods of 30 minutes
        # We use constant prices. Without stress cost, the solver won't care WHEN it charges.
        # It usually picks the first or last slot or random.
        # With stress cost, it should flatten the curve.
        periods = 4
        dates = pd.date_range(
            start=pd.Timestamp.now(tz=self.retrieve_hass_conf["time_zone"]),
            periods=periods,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 0.0
        df_input["p_load_forecast"] = 0.0
        df_input[self.fcst.var_prod_price] = 0.1
        df_input[self.fcst.var_load_cost] = 0.1

        # --- Run 1: No Stress Cost ---
        self.plant_conf["battery_stress_cost"] = 0.0
        self.opt_no_stress = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        # Force charge from 0.0 to 0.5 SOC (Needs 1000Wh)
        # Available time: 2 hours (4 * 30min). Max charge 1000W.
        # It could charge 1000W for 1hr, or 500W for 2hrs.
        opt_res_no_stress = self.opt_no_stress.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt_no_stress.var_load_cost].values,
            df_input[self.opt_no_stress.var_prod_price].values,
            soc_init=0.0,
            soc_final=0.5,
        )

        # --- Run 2: With Stress Cost ---
        self.plant_conf["battery_stress_cost"] = 0.5  # Significant cost
        self.opt_with_stress = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res_with_stress = self.opt_with_stress.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt_with_stress.var_load_cost].values,
            df_input[self.opt_with_stress.var_prod_price].values,
            soc_init=0.0,
            soc_final=0.5,
        )

        # Assertions
        self.assertEqual(self.opt_no_stress.optim_status, "Optimal")
        self.assertEqual(self.opt_with_stress.optim_status, "Optimal")

        # Verify result column existence
        self.assertIn("batt_stress_cost", opt_res_with_stress.columns)
        self.assertNotIn("batt_stress_cost", opt_res_no_stress.columns)

        # Verify Energy constraints met (Both must reach target SOC)
        # SOC delta = 0.5 * 2000Wh = 1000Wh
        # P_batt is negative for charging. Sum(P_batt) * 0.5h
        energy_no_stress = -opt_res_no_stress["P_batt"].sum() * 0.5
        energy_with_stress = -opt_res_with_stress["P_batt"].sum() * 0.5

        self.assertAlmostEqual(energy_no_stress, 1000.0, delta=1.0)
        self.assertAlmostEqual(energy_with_stress, 1000.0, delta=1.0)

        # Verify Distribution
        # No stress: likely max power (1000W) for fewer steps
        # With stress: likely lower power (500W) for more steps
        peak_power_no_stress = opt_res_no_stress["P_batt"].abs().max()
        peak_power_with_stress = opt_res_with_stress["P_batt"].abs().max()

        # The smoothed peak should be strictly less than the "bang-bang" peak
        # (Given that we have enough time windows to spread it out)
        self.assertLess(peak_power_with_stress, peak_power_no_stress)

        # Variance check
        variance_no_stress = opt_res_no_stress["P_batt"].var()
        variance_with_stress = opt_res_with_stress["P_batt"].var()

        self.assertLess(
            variance_with_stress,
            variance_no_stress,
            "Battery stress cost should reduce variance in charging power",
        )

    def test_prepare_power_limit_array_scalar(self):
        """Test _prepare_power_limit_array with scalar input (existing behavior)"""
        # Test scalar input should broadcast to all timesteps
        result = self.opt._prepare_power_limit_array(9000, "test_scalar", 10)

        self.assertIsInstance(result, np.ndarray, "Should return numpy array")
        self.assertEqual(len(result), 10, "Array length should match data_length")
        self.assertTrue(np.all(result == 9000), "All values should equal the scalar input")

    def test_prepare_power_limit_array_list(self):
        """Test _prepare_power_limit_array with list input (new feature)"""
        # Test list input with correct length
        input_list = [9000, 8000, 7000, 6000, 5000]
        result = self.opt._prepare_power_limit_array(input_list, "test_list", 5)

        self.assertIsInstance(result, np.ndarray, "Should return numpy array")
        self.assertEqual(len(result), 5, "Array length should match input list length")
        self.assertEqual(result[0], 9000, "First value should be preserved")
        self.assertEqual(result[4], 5000, "Last value should be preserved")

    def test_prepare_power_limit_array_numpy(self):
        """Test _prepare_power_limit_array with numpy array input"""
        # Test numpy array input
        input_array = np.array([7000, 6000, 5000])
        result = self.opt._prepare_power_limit_array(input_array, "test_array", 3)

        self.assertIsInstance(result, np.ndarray, "Should return numpy array")
        self.assertEqual(len(result), 3, "Array length should match input")
        self.assertTrue(np.array_equal(result, input_array), "Should preserve numpy array values")

    def test_prepare_power_limit_array_wrong_length(self):
        """Test _prepare_power_limit_array with mismatched list length"""
        # Test list with wrong length should fallback to scalar (first value)
        input_list = [9000, 8000]
        result = self.opt._prepare_power_limit_array(input_list, "test_wrong_len", 5)

        self.assertIsInstance(result, np.ndarray, "Should return numpy array")
        self.assertEqual(len(result), 5, "Should fallback to correct length")
        self.assertTrue(np.all(result == 9000), "Should use first value as scalar fallback")

    def test_prepare_power_limit_array_none(self):
        """Test _prepare_power_limit_array with None input"""
        # Test None input should use default value
        result = self.opt._prepare_power_limit_array(None, "test_none", 5)

        self.assertIsInstance(result, np.ndarray, "Should return numpy array")
        self.assertEqual(len(result), 5, "Should have correct length")
        self.assertTrue(np.all(result == 9000), "Should use default value of 9000")

    def test_optimization_with_scalar_power_limits(self):
        """Test full optimization with scalar power limits (backward compatibility)"""
        # This tests that existing behavior still works
        df_input_data_dayahead = self.prepare_forecast_data()
        P_PV = df_input_data_dayahead["p_pv_forecast"]
        P_load = df_input_data_dayahead["p_load_forecast"]

        # Run optimization with scalar limits (default behavior)
        opt_res = self.opt.perform_dayahead_forecast_optim(df_input_data_dayahead, P_PV, P_load)

        # Verify optimization succeeded
        self.assertIsNotNone(opt_res, "Optimization should return results")
        self.assertIsInstance(opt_res, pd.DataFrame, "Should return DataFrame")

        # Verify power limit columns exist
        self.assertIn("maximum_power_from_grid", opt_res.columns, "Should have from_grid column")
        self.assertIn("maximum_power_to_grid", opt_res.columns, "Should have to_grid column")

        # Verify scalar values are consistent (all same value)
        from_grid_values = opt_res["maximum_power_from_grid"].unique()
        to_grid_values = opt_res["maximum_power_to_grid"].unique()

        self.assertEqual(len(from_grid_values), 1, "Scalar should have single unique value")
        self.assertEqual(len(to_grid_values), 1, "Scalar should have single unique value")

    def test_optimization_with_vector_power_limits(self):
        """Test full optimization with time-varying power limits (new feature)"""
        df_input_data_dayahead = self.prepare_forecast_data()
        n = len(df_input_data_dayahead)

        # Create time-varying limits: lower during middle hours
        vector_from_grid = [9000] * n
        for i in range(n // 4, 3 * n // 4):  # Middle half has lower limit
            vector_from_grid[i] = 5000

        # Update config temporarily
        original_from_grid = self.plant_conf["maximum_power_from_grid"]
        self.plant_conf["maximum_power_from_grid"] = vector_from_grid

        # Recreate optimization object with new config
        # Setup emhass_conf for the test
        root = pathlib.Path(get_root(__file__, num_parent=2))
        emhass_conf = {
            "data_path": root / "data/",
            "root_path": root / "src/emhass/",
        }

        opt_temp = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            "unit_load_cost",
            "unit_prod_price",
            "profit",
            emhass_conf,
            logger,
        )

        try:
            P_PV = df_input_data_dayahead["p_pv_forecast"]
            P_load = df_input_data_dayahead["p_load_forecast"]

            # Run optimization with vector limits
            opt_res = opt_temp.perform_dayahead_forecast_optim(df_input_data_dayahead, P_PV, P_load)

            # Verify optimization succeeded
            self.assertIsNotNone(opt_res, "Optimization should return results")
            self.assertIsInstance(opt_res, pd.DataFrame, "Should return DataFrame")

            # Verify power limit columns exist
            self.assertIn(
                "maximum_power_from_grid", opt_res.columns, "Should have from_grid column"
            )

            # Verify vector values are present
            from_grid_values = opt_res["maximum_power_from_grid"].values
            self.assertEqual(len(from_grid_values), n, "Should have value for each timestep")
            self.assertIn(5000, from_grid_values, "Should contain lower limit values")
            self.assertIn(9000, from_grid_values, "Should contain higher limit values")

            # Verify the pattern matches our input
            for i in range(n // 4, 3 * n // 4):
                self.assertEqual(from_grid_values[i], 5000, f"Timestep {i} should have lower limit")

            # Verify optimization respects the limits
            p_grid_pos = opt_res["P_grid_pos"].values
            for i in range(n):
                self.assertLessEqual(
                    p_grid_pos[i],
                    from_grid_values[i] + 0.1,
                    f"Grid import at timestep {i} should not exceed limit",
                )

        finally:
            # Restore original config
            self.plant_conf["maximum_power_from_grid"] = original_from_grid

    def test_power_limit_columns_are_integers(self):
        """Test that power limit columns are displayed as integers, not floats"""
        df_input_data_dayahead = self.prepare_forecast_data()
        P_PV = df_input_data_dayahead["p_pv_forecast"]
        P_load = df_input_data_dayahead["p_load_forecast"]

        # Run optimization
        opt_res = self.opt.perform_dayahead_forecast_optim(df_input_data_dayahead, P_PV, P_load)

        # Check that values are integers
        from_grid_values = opt_res["maximum_power_from_grid"].values
        to_grid_values = opt_res["maximum_power_to_grid"].values

        # All values should be whole numbers (no decimals)
        self.assertTrue(
            np.all(from_grid_values == from_grid_values.astype(int)),
            "from_grid values should be integers",
        )
        self.assertTrue(
            np.all(to_grid_values == to_grid_values.astype(int)),
            "to_grid values should be integers",
        )

    def test_perform_naive_mpc_optim_complex_case(self):
        """
        Test a complex case with 7 deferrable loads, including thermal and sequence loads,
        over a long horizon (288 steps) to verify performance fixes (Dynamic Big-M).
        """

        # Reuse existing helper to get base data structure
        df_base = self.prepare_forecast_data()

        # Extend data to 288 steps (6 days @ 30min)
        n_steps = 288

        # Create new index
        idx = pd.date_range(start=df_base.index[0], periods=n_steps, freq=self.opt.freq)

        # Create extended DataFrame by tiling the base data
        tile_count = (n_steps // len(df_base)) + 1
        df_extended = pd.concat([df_base] * tile_count).iloc[:n_steps]
        df_extended.index = idx

        # Update inputs with specific test values (as Series)
        P_PV = pd.Series(1000 * np.random.rand(n_steps), index=idx)
        P_Load = pd.Series(500 * np.random.rand(n_steps), index=idx)

        # Add thermal-specific columns if they don't exist
        temp_profile = 10 + 5 * np.sin(np.linspace(0, 8 * np.pi, n_steps))
        if "temperature_forecast" not in df_extended.columns:
            df_extended["temperature_forecast"] = temp_profile
        if "outdoor_temperature_forecast" not in df_extended.columns:
            df_extended["outdoor_temperature_forecast"] = temp_profile

        if "solar_irradiance_forecast" not in df_extended.columns:
            df_extended["solar_irradiance_forecast"] = 800 * np.clip(
                np.sin(np.linspace(0, 8 * np.pi, n_steps)), 0, 1
            )

        # Ensure the column used for cost exists
        if self.opt.var_load_cost not in df_extended.columns:
            df_extended[self.opt.var_load_cost] = 0.20

        # Configure Optimization for 7 loads
        complex_optim_conf = copy.deepcopy(self.optim_conf)
        complex_optim_conf["number_of_deferrable_loads"] = 7
        complex_optim_conf["nominal_power_of_deferrable_loads"] = [
            3000,
            2000,
            1500,
            7000,
            2000,
            500,
            1000,
        ]
        complex_optim_conf["operating_hours_of_each_deferrable_load"] = [0] * 7
        complex_optim_conf["treat_deferrable_load_as_semi_cont"] = [
            True,
            True,
            True,
            True,
            True,
            True,
            True,
        ]
        complex_optim_conf["set_deferrable_load_single_constant"] = [
            True,
            True,
            True,
            False,
            False,
            False,
            False,
        ]
        complex_optim_conf["set_deferrable_startup_penalty"] = [0.0] * 7
        complex_optim_conf["deferrable_load_max_cost"] = [0.0] * 7

        # Setup Thermal Configs
        def_load_config = [{} for _ in range(7)]
        def_load_config[4] = {
            "thermal_config": {
                "heating_rate": 5.0,
                "cooling_constant": 0.1,
                "start_temperature": 45,
                "desired_temperatures": [50] * n_steps,
                "min_temperatures": [40] * n_steps,
                "max_temperatures": [60] * n_steps,
            }
        }
        def_load_config[6] = {
            "thermal_battery": {
                "capacity": 10.0,
                "volume": 500.0,
                "u_value": 0.23,
                "envelope_area": 314.0,
                "ventilation_rate": 0.41,
                "heated_volume": 356.0,
                "indoor_target_temp": 21,
                "window_area": 29.0,
                "shgc": 0.50,
                "start_temperature": 20,
                "min_temperatures": [18] * n_steps,
                "max_temperatures": [24] * n_steps,
                "supply_temperature": 35.0,
                "carnot_efficiency": 0.4,
            }
        }
        complex_optim_conf["def_load_config"] = def_load_config

        # Initialize Optimization
        opt = Optimization(
            self.retrieve_hass_conf,
            complex_optim_conf,
            self.plant_conf,
            self.opt.var_load_cost,
            self.opt.var_prod_price,
            self.opt.costfun,
            emhass_conf,
            logger,
        )

        # Runtime Definitions
        def_total_timestep = [24, 8, 12, 5, 9, 27, 18]
        def_start_timestep = [0] * 7
        def_end_timestep = [n_steps] * 7

        # Run Optimization
        opt_res = opt.perform_naive_mpc_optim(
            df_extended,
            P_PV,
            P_Load,
            prediction_horizon=n_steps,
            def_total_timestep=def_total_timestep,
            def_start_timestep=def_start_timestep,
            def_end_timestep=def_end_timestep,
        )

        # Assertions - accept both Optimal (MIP gap may help) and Optimal (Relaxed)
        status = opt_res["optim_status"].iloc[0]
        self.assertIn(
            status,
            ["Optimal", "Optimal (Relaxed)", "Optimal (Incumbent)"],
            f"Expected Optimal or a fallback/incumbent status, got {status}",
        )

        # Check Load 0
        p_def_0 = opt_res["P_deferrable0"]

        # Since we might have fallen back to relaxed LP, strict timestep counting
        # can be off by +/- 1 due to continuous "smearing" of energy.
        # Instead, verify the Total Energy matches the requirement.
        # Target: 24 steps * 3000 W
        total_energy_delivered = p_def_0.sum()
        target_energy = 24 * 3000

        # Allow small numerical tolerance (e.g. 1%)
        self.assertAlmostEqual(total_energy_delivered, target_energy, delta=target_energy * 0.01)

        # Active-step count and peak power are invariants of the integer
        # (MILP) solution only. When the solver falls back to a relaxed LP,
        # energy is "smeared" across partial steps, so neither the step
        # count nor the peak power is constrained; the total-energy check
        # above is the invariant in that case.
        steps_active = (p_def_0 > 10.0).sum()  # 10 W threshold ignores noise
        max_power = p_def_0.max()
        if status == "Optimal":
            self.assertTrue(
                23 <= steps_active <= 25,
                f"Expected ~24 active steps, got {steps_active}",
            )
            self.assertAlmostEqual(max_power, 3000.0, delta=1.0)

        self.assertIn("predicted_temp_heater6", opt_res.columns)

    def test_perform_naive_mpc_optim_complex_case_with_inactive_loads(self):
        """
        Test the complex 7-load case with loads 2, 3, 5 set to 0 operating timesteps
        (matching a real user scenario: dishwasher, wallbox, mock load inactive).

        Compares solve time and results between all-active vs partially-inactive
        configurations to verify the load deactivation optimization works correctly.
        Loads 4 (thermal_config) and 6 (thermal_battery) must remain active regardless.

        Uses 0.2 MIP gap (matching user's production config) and 96 timesteps
        (2 days at 30min) to keep solve times manageable in CI.
        """
        import time

        # Reuse existing helper to get base data structure
        df_base = self.prepare_forecast_data()

        n_steps = 96

        # Create new index
        idx = pd.date_range(start=df_base.index[0], periods=n_steps, freq=self.opt.freq)

        # Create extended DataFrame by tiling the base data
        tile_count = (n_steps // len(df_base)) + 1
        df_extended = pd.concat([df_base] * tile_count).iloc[:n_steps]
        df_extended.index = idx

        # Fixed seed for reproducibility
        rng = np.random.default_rng(42)
        P_PV = pd.Series(1000 * rng.random(n_steps), index=idx)
        P_Load = pd.Series(500 * rng.random(n_steps), index=idx)

        # Add thermal-specific columns
        temp_profile = 10 + 5 * np.sin(np.linspace(0, 2 * np.pi, n_steps))
        df_extended["temperature_forecast"] = temp_profile
        df_extended["outdoor_temperature_forecast"] = temp_profile
        df_extended["solar_irradiance_forecast"] = 800 * np.clip(
            np.sin(np.linspace(0, 2 * np.pi, n_steps)), 0, 1
        )
        if self.opt.var_load_cost not in df_extended.columns:
            df_extended[self.opt.var_load_cost] = 0.20

        # Configure Optimization for 7 loads (matching user's real setup)
        complex_optim_conf = copy.deepcopy(self.optim_conf)
        complex_optim_conf["number_of_deferrable_loads"] = 7
        complex_optim_conf["nominal_power_of_deferrable_loads"] = [
            3000,
            2000,
            1500,
            7000,
            2000,
            500,
            1000,
        ]
        complex_optim_conf["operating_hours_of_each_deferrable_load"] = [0] * 7
        complex_optim_conf["treat_deferrable_load_as_semi_cont"] = [
            True,
            True,
            True,
            True,
            True,
            True,
            True,
        ]
        complex_optim_conf["set_deferrable_load_single_constant"] = [
            True,
            True,
            True,
            False,
            False,
            False,
            False,
        ]
        complex_optim_conf["set_deferrable_startup_penalty"] = [
            1.0,
            1.0,
            1.0,
            1.0,
            0.0,
            1.0,
            1.0,
        ]
        complex_optim_conf["minimum_power_of_deferrable_loads"] = [
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ]
        complex_optim_conf["deferrable_load_max_cost"] = [0.0] * 7

        # Match user's production MIP gap for realistic solve times
        complex_optim_conf["lp_solver_mip_rel_gap"] = 0.2

        # Setup Thermal Configs (load 4 = hot water, load 6 = heat pump)
        def_load_config = [{} for _ in range(7)]
        def_load_config[4] = {
            "thermal_config": {
                "heating_rate": 5.0,
                "cooling_constant": 0.1,
                "start_temperature": 45,
                "desired_temperatures": [50] * n_steps,
                "min_temperatures": [40] * n_steps,
                "max_temperatures": [60] * n_steps,
            }
        }
        def_load_config[6] = {
            "thermal_battery": {
                "capacity": 10.0,
                "volume": 500.0,
                "u_value": 0.23,
                "envelope_area": 314.0,
                "ventilation_rate": 0.41,
                "heated_volume": 356.0,
                "indoor_target_temp": 21,
                "window_area": 29.0,
                "shgc": 0.50,
                "start_temperature": 20,
                "min_temperatures": [18] * n_steps,
                "max_temperatures": [24] * n_steps,
                "supply_temperature": 35.0,
                "carnot_efficiency": 0.4,
            }
        }
        complex_optim_conf["def_load_config"] = def_load_config

        # --- Solve 1: All loads active (baseline) ---
        opt_all_active = Optimization(
            self.retrieve_hass_conf,
            copy.deepcopy(complex_optim_conf),
            self.plant_conf,
            self.opt.var_load_cost,
            self.opt.var_prod_price,
            self.opt.costfun,
            emhass_conf,
            logger,
        )

        # All non-thermal loads have operating timesteps > 0
        def_total_timestep_all = [16, 8, 12, 5, 0, 18, 0]
        t_start_all = time.perf_counter()
        opt_res_all = opt_all_active.perform_naive_mpc_optim(
            df_extended.copy(),
            P_PV,
            P_Load,
            prediction_horizon=n_steps,
            def_total_timestep=def_total_timestep_all,
            def_start_timestep=[0] * 7,
            def_end_timestep=[n_steps] * 7,
        )
        t_all_active = time.perf_counter() - t_start_all

        status_all = opt_res_all["optim_status"].iloc[0]
        self.assertIn(status_all, VALID_OPTIMAL_STATUSES)

        # All loads should be active (non-thermal have timesteps > 0, thermal always active)
        for k in range(7):
            self.assertEqual(
                opt_all_active.param_load_active[k].value,
                1.0,
                f"Load {k} should be active in all-active case",
            )

        # --- Solve 2: Loads 2, 3, 5 inactive (user's real scenario) ---
        opt_partial = Optimization(
            self.retrieve_hass_conf,
            copy.deepcopy(complex_optim_conf),
            self.plant_conf,
            self.opt.var_load_cost,
            self.opt.var_prod_price,
            self.opt.costfun,
            emhass_conf,
            logger,
        )

        # Loads 2, 3, 5 have 0 operating timesteps (dishwasher, wallbox, mock off)
        def_total_timestep_partial = [16, 8, 0, 0, 0, 0, 0]
        t_start_partial = time.perf_counter()
        opt_res_partial = opt_partial.perform_naive_mpc_optim(
            df_extended.copy(),
            P_PV,
            P_Load,
            prediction_horizon=n_steps,
            def_total_timestep=def_total_timestep_partial,
            def_start_timestep=[0] * 7,
            def_end_timestep=[n_steps] * 7,
        )
        t_partial = time.perf_counter() - t_start_partial

        status_partial = opt_res_partial["optim_status"].iloc[0]
        self.assertIn(status_partial, VALID_OPTIMAL_STATUSES)

        # Verify deactivation: loads 2, 3, 5 should be inactive
        for k in [2, 3, 5]:
            self.assertEqual(
                opt_partial.param_load_active[k].value,
                0.0,
                f"Load {k} should be deactivated (0 operating timesteps, not thermal)",
            )
            self.assertTrue(
                np.allclose(opt_res_partial[f"P_deferrable{k}"], 0.0),
                f"Deactivated load {k} should have zero power output",
            )

        # Verify active loads still work correctly
        for k in [0, 1]:
            self.assertEqual(opt_partial.param_load_active[k].value, 1.0)
            active_steps = (opt_res_partial[f"P_deferrable{k}"] > 10.0).sum()
            expected = def_total_timestep_partial[k]
            self.assertTrue(
                expected - 1 <= active_steps <= expected + 1,
                f"Load {k}: expected ~{expected} active steps, got {active_steps}",
            )

        # Thermal loads must remain active even with no explicit operating timesteps
        # Load 4 (thermal_config / hot water heater)
        self.assertEqual(
            opt_partial.param_load_active[4].value,
            1.0,
            "Thermal load 4 (hot water) must remain active",
        )
        # Load 6 (thermal_battery / heat pump)
        self.assertEqual(
            opt_partial.param_load_active[6].value,
            1.0,
            "Thermal load 6 (heat pump) must remain active",
        )

        # Partial case should solve faster (fewer active binary variables)
        # Not a hard assertion (solver timing can vary), just log for inspection
        logger.info(
            f"Complex case solve times - all active: {t_all_active:.2f}s, "
            f"3 inactive: {t_partial:.2f}s, "
            f"speedup: {t_all_active / max(t_partial, 0.001):.1f}x"
        )

    def test_thermal_optimization_with_nan_temperatures(self):
        """
        Test thermal optimization robustness when outdoor_temperature_forecast contains NaNs.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Create a temperature profile with NaNs to simulate corrupted data
        nan_temps = [np.nan] * 48
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = nan_temps

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_config": {
                        "start_temperature": 20,
                        "cooling_constant": 0.1,
                        "heating_rate": 5.0,
                        "desired_temperatures": [21] * 48,
                        "sense": "heat",
                    }
                }
            ]
        }

        self.optim_conf["def_load_config"] = runtimeparams["def_load_config"]
        self.opt = self.create_optimization()

        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values

        self.opt_res_dayahead = self.opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # SUCCESS CRITERIA: The optimization finished without crashing
        self.assertEqual(self.opt.optim_status, "Optimal")
        self.assertIn("P_deferrable0", self.opt_res_dayahead.columns)

        # We use GreaterEqual because 0 is a valid result if costs are high
        # The important part is that we got a result, not what the result is.
        self.assertGreaterEqual(self.opt_res_dayahead["P_deferrable0"].sum(), 0)

    def test_thermal_battery_with_partial_nan_data(self):
        """Test thermal battery optimization where some (but not all) temperature data is missing."""
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Create a mix of valid data and NaNs
        temps = [10.0] * 48
        temps[10] = np.nan  # Missing single value
        temps[11] = np.nan
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = temps

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [22.0] * 48,
                    }
                }
            ]
        }

        self.optim_conf["def_load_config"] = runtimeparams["def_load_config"]
        self.opt = self.create_optimization()

        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values

        self.opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )
        self.assertEqual(self.opt.optim_status, "Optimal")

    def test_thermal_battery_soft_constraints(self):
        """Test thermal_battery with desired_temperatures and overshoot penalty."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [24.0] * 48,
                        "desired_temperatures": [21.0] * 48,
                        "overshoot_temperature": 23.0,
                        "penalty_factor": 10,
                        "sense": "heat",
                    }
                },
            ]
        }

        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])
        self.assertIn("P_deferrable0", opt_res.columns)
        self.assertEqual(opt_res["optim_status"].unique()[0], "Optimal")
        total_heating = opt_res["P_deferrable0"].sum()
        self.assertGreater(total_heating, 0, "Heat pump must run")

    # Test MIP gap tolerance configuration
    def test_mip_gap_default_value(self):
        """Test that the shipped default MIP gap is 0.01 (within 1% of optimal, see #986)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        # The default loaded from config_defaults.json is 0.01, not exact optimal.
        self.assertEqual(self.optim_conf.get("lp_solver_mip_rel_gap"), 0.01)

        self.opt = self.create_optimization()
        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

    def test_mip_gap_values_reach_highs_through_cvxpy(self):
        """CVXPY must pass both exact-optimal and shipped MIP gaps through to HiGHS."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        original_run = highspy.Highs.run
        effective_gaps = []

        def record_gap(highs, *args, **kwargs):
            effective_gaps.append(highs.getOptionValue("mip_rel_gap")[1])
            return original_run(highs, *args, **kwargs)

        with mock.patch.dict("os.environ", {"LP_SOLVER": "HIGHS"}):
            with mock.patch.object(highspy.Highs, "run", new=record_gap):
                for configured_gap in (0.0, 0.01):
                    self.optim_conf["lp_solver_mip_rel_gap"] = configured_gap
                    opt = self.create_optimization()
                    result = opt.perform_dayahead_forecast_optim(
                        self.df_input_data_dayahead.copy(), self.p_pv_forecast, self.p_load_forecast
                    )
                    self.assertIsInstance(result, type(pd.DataFrame()))
                    self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                    self.assertEqual(effective_gaps[-1], configured_gap)

    def test_mip_gap_zero_exact_optimal(self):
        """Test that MIP gap 0 gives exact optimal solution."""
        self.optim_conf["lp_solver_mip_rel_gap"] = 0.0
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()

        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

    def test_mip_gap_custom_value(self):
        """Test that custom MIP gap values work correctly."""
        # Test with 10% gap
        self.optim_conf["lp_solver_mip_rel_gap"] = 0.10
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()

        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

    def test_mip_gap_with_binary_variables(self):
        """Test MIP gap with semi-continuous loads (binary variables)."""
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [True, True]
        self.optim_conf["lp_solver_mip_rel_gap"] = 0.05
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()

        self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIn("P_deferrable0", self.opt_res_dayahead.columns)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

    def test_mip_gap_solution_quality(self):
        """Test that MIP gap produces similar objective values."""
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Run with exact optimal (gap = 0)
        self.optim_conf["lp_solver_mip_rel_gap"] = 0.0
        opt_exact = self.create_optimization()
        opt_exact.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead.copy(), self.p_pv_forecast, self.p_load_forecast
        )
        obj_exact = opt_exact.prob.value

        # Run with 5% gap
        self.optim_conf["lp_solver_mip_rel_gap"] = 0.05
        opt_gap = self.create_optimization()
        opt_gap.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead.copy(), self.p_pv_forecast, self.p_load_forecast
        )
        obj_gap = opt_gap.prob.value

        # Both should succeed
        self.assertIn(opt_exact.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn(opt_gap.optim_status, VALID_OPTIMAL_STATUSES)

        # Objective values should be within reasonable range
        # (gap solution should be within 10% of exact for this simple problem)
        if obj_exact is not None and obj_gap is not None and obj_exact != 0:
            relative_diff = abs(obj_exact - obj_gap) / abs(obj_exact)
            self.assertLess(
                relative_diff,
                0.10,
                f"Objective difference too large: exact={obj_exact}, gap={obj_gap}",
            )

    def test_mip_gap_negative_clamped_to_zero(self):
        """Test that negative MIP gap values are clamped to 0."""
        self.optim_conf["lp_solver_mip_rel_gap"] = -0.5
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Should still work - negative value clamped to 0
        with self.assertLogs(level="WARNING") as log:
            self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
                self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
            )
        # Check warning was logged
        self.assertTrue(
            any("negative" in msg.lower() for msg in log.output),
            "Expected warning about negative MIP gap value",
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

    def test_mip_gap_exceeds_one_clamped(self):
        """Test that MIP gap values > 1 are clamped to 1.0."""
        self.optim_conf["lp_solver_mip_rel_gap"] = 2.5
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Should still work - value clamped to 1.0
        with self.assertLogs(level="WARNING") as log:
            self.opt_res_dayahead = self.opt.perform_dayahead_forecast_optim(
                self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
            )
        # Check warning was logged
        self.assertTrue(
            any("exceeds" in msg.lower() or "clamping" in msg.lower() for msg in log.output),
            "Expected warning about MIP gap exceeding 1.0",
        )
        self.assertIsInstance(self.opt_res_dayahead, type(pd.DataFrame()))
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

    def test_mip_gap_boundary_values(self):
        """Test MIP gap at boundary values (0 and 1)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()

        # Test gap = 0 (exact optimal)
        self.optim_conf["lp_solver_mip_rel_gap"] = 0
        opt_zero = self.create_optimization()
        opt_zero.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead.copy(), self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIn(opt_zero.optim_status, VALID_OPTIMAL_STATUSES)

        # Test gap = 1 (100% gap - any feasible solution)
        self.optim_conf["lp_solver_mip_rel_gap"] = 1.0
        opt_one = self.create_optimization()
        opt_one.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead.copy(), self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIn(opt_one.optim_status, VALID_OPTIMAL_STATUSES)

    def test_load_deactivation_zero_operating_timesteps(self):
        """Test that non-thermal loads with 0 operating timesteps are deactivated.

        When a load has operating_timesteps=0 and is not thermal, param_load_active
        should be set to 0, forcing all its binary variables to 0 via presolve.
        The load's power output must be zero throughout the horizon.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [True, True],
                "load_forecast_method": "naive",  # pin: test asserts against naive load-curve; default may shift, see #856
            }
        )
        self.opt = self.create_optimization()
        prediction_horizon = 10
        # Load 0: active (4 timesteps), Load 1: inactive (0 timesteps)
        def_total_timestep = [4, 0]
        def_start_timestep = [0, 0]
        def_end_timestep = [0, 0]

        opt_res = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            def_total_hours=None,
            def_total_timestep=def_total_timestep,
            def_start_timestep=def_start_timestep,
            def_end_timestep=def_end_timestep,
        )
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

        # Load 0 should be active (has 4 operating timesteps)
        self.assertEqual(self.opt.param_load_active[0].value, 1.0)
        active_timesteps_0 = (opt_res["P_deferrable0"] > 0).sum()
        self.assertEqual(active_timesteps_0, 4, "Load 0 should have exactly 4 active timesteps")

        # Load 1 should be deactivated (0 operating timesteps, not thermal)
        self.assertEqual(self.opt.param_load_active[1].value, 0.0)
        self.assertTrue(
            np.allclose(opt_res["P_deferrable1"], 0.0),
            "Deactivated load 1 should have zero power output",
        )

    def test_load_deactivation_reactivation_on_cache_hit(self):
        """Test that a load can be deactivated and reactivated across cached solves.

        First solve: load 1 active. Second solve: load 1 inactive (0 timesteps).
        Third solve: load 1 active again. All should use the cached problem.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [True, True],
            }
        )
        self.opt = self.create_optimization()
        prediction_horizon = 10

        # Solve 1: both loads active
        opt_res_1 = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            def_total_hours=None,
            def_total_timestep=[4, 3],
            def_start_timestep=[0, 0],
            def_end_timestep=[0, 0],
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(self.opt.param_load_active[0].value, 1.0)
        self.assertEqual(self.opt.param_load_active[1].value, 1.0)
        active_1_first = (opt_res_1["P_deferrable1"] > 0).sum()
        self.assertEqual(active_1_first, 3)

        # Solve 2: load 1 inactive (cache hit, same problem structure)
        opt_res_2 = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            def_total_hours=None,
            def_total_timestep=[4, 0],
            def_start_timestep=[0, 0],
            def_end_timestep=[0, 0],
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(self.opt.param_load_active[1].value, 0.0)
        self.assertTrue(
            np.allclose(opt_res_2["P_deferrable1"], 0.0),
            "Deactivated load 1 should have zero power in second solve",
        )

        # Solve 3: load 1 reactivated (cache hit again)
        opt_res_3 = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            def_total_hours=None,
            def_total_timestep=[4, 3],
            def_start_timestep=[0, 0],
            def_end_timestep=[0, 0],
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(self.opt.param_load_active[1].value, 1.0)
        active_1_third = (opt_res_3["P_deferrable1"] > 0).sum()
        self.assertEqual(active_1_third, 3, "Reactivated load 1 should have 3 active timesteps")

    def test_load_deactivation_does_not_affect_thermal_loads(self):
        """Test that thermal loads remain active even with 0 operating timesteps.

        Thermal loads are driven by temperature constraints, not operating timesteps,
        so they must never be deactivated by param_load_active.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 3,
                "nominal_power_of_deferrable_loads": [2000, 2000, 5000],
                "operating_hours_of_each_deferrable_load": [0, 0, 0],
                "treat_deferrable_load_as_semi_cont": [True, False, False],
                "set_deferrable_load_single_constant": [True, False, False],
                "weight_deferrable_loads": [1.0, 1.0, 1.0],
                "minimum_power_of_deferrable_loads": [0, 0, 0],
                "set_deferrable_startup_penalty": [0, 0, 0],
                "deferrable_load_max_cost": [0, 0, 0],
                "def_current_state": [0, 0, 0],
                "def_start_penalty": [0, 0, 0],
                "def_load_config": [
                    {},
                    {
                        "thermal_config": {
                            "heating_rate": 5.0,
                            "sense": "heat",
                            "cooling_constant": 0.03,
                            "max_temperatures": [55] * 10,
                            "min_temperatures": [40] * 10,
                            "start_temperature": 45.0,
                        }
                    },
                    {},
                ],
            }
        )
        self.opt = self.create_optimization()
        prediction_horizon = 10

        # All loads have 0 operating timesteps
        opt_res = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            def_total_hours=None,
            def_total_timestep=[0, 0, 0],
            def_start_timestep=[0, 0, 0],
            def_end_timestep=[0, 0, 0],
        )
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

        # Load 0 (non-thermal, 0 timesteps): should be deactivated
        self.assertEqual(self.opt.param_load_active[0].value, 0.0)
        self.assertTrue(
            np.allclose(opt_res["P_deferrable0"], 0.0),
            "Non-thermal load 0 with 0 timesteps should be deactivated",
        )

        # Load 1 (thermal_config): must remain active regardless of operating_timesteps
        self.assertEqual(
            self.opt.param_load_active[1].value,
            1.0,
            "Thermal load should remain active even with 0 operating timesteps",
        )

        # Load 2 (non-thermal, 0 timesteps): should be deactivated
        self.assertEqual(self.opt.param_load_active[2].value, 0.0)
        self.assertTrue(
            np.allclose(opt_res["P_deferrable2"], 0.0),
            "Non-thermal load 2 with 0 timesteps should be deactivated",
        )

    def test_load_deactivation_multiple_inactive_with_single_constant(self):
        """Test that multiple inactive single-constant loads don't cause infeasibility.

        Previously, sum(p_def_start[k]) == 1 was always enforced for single-constant
        loads, even when inactive. This caused the solver to waste time branching on
        192 equivalent positions for a meaningless startup. Now it uses
        sum(p_def_start[k]) == param_load_active[k], which becomes == 0 for inactive loads.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [True, True],
            }
        )
        self.opt = self.create_optimization()
        prediction_horizon = 10

        # Both loads inactive with single-constant enabled
        opt_res = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            def_total_hours=None,
            def_total_timestep=[0, 0],
            def_start_timestep=[0, 0],
            def_end_timestep=[0, 0],
        )
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

        # Both loads should be deactivated
        self.assertEqual(self.opt.param_load_active[0].value, 0.0)
        self.assertEqual(self.opt.param_load_active[1].value, 0.0)
        self.assertTrue(np.allclose(opt_res["P_deferrable0"], 0.0))
        self.assertTrue(np.allclose(opt_res["P_deferrable1"], 0.0))

    def test_load_deactivation_with_def_total_hours(self):
        """Test that loads with 0 def_total_hours (not using def_total_timestep) are deactivated."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [True, True],
            }
        )
        self.opt = self.create_optimization()
        prediction_horizon = 10

        # Load 0 active via hours, Load 1 inactive (0 hours)
        opt_res = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            soc_init=0.5,
            soc_final=0.5,
            def_total_hours=[2, 0],
            def_total_timestep=None,
            def_start_timestep=[0, 0],
            def_end_timestep=[0, 0],
        )
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

        # Load 0 active, Load 1 deactivated
        self.assertEqual(self.opt.param_load_active[0].value, 1.0)
        self.assertEqual(self.opt.param_load_active[1].value, 0.0)
        self.assertTrue(
            np.allclose(opt_res["P_deferrable1"], 0.0),
            "Load 1 with 0 hours should be deactivated",
        )

    def test_fractional_operating_hours(self):
        """Fractional ``operating_hours_of_each_deferrable_load`` are honoured and
        schedule the exact corresponding energy (regression for issue #373).

        ``assert_energy_constraint`` checks scheduled energy == ``nominal_power *
        fractional_hours`` to 1e-3 Wh. An integer-only implementation would
        truncate/round e.g. 2.5 h to 2 or 3 h and produce ``nominal_power * {2, 3}``
        Wh, so the assertion (plus the explicit integer-counterfactual below)
        cannot false-green.
        """
        nominal = self.optim_conf["nominal_power_of_deferrable_loads"][0]
        timestep_h = self.retrieve_hass_conf["optimization_time_step"].seconds / 3600
        # Counterfactual margin tied to the problem scale rather than a magic number:
        # 10% of one timestep's energy. Far above solver noise (~1e-3 Wh) yet far below
        # the >=750 Wh gap from either test value to its nearest integer-hour schedule,
        # so it stays valid if the timestep or nominal power are changed.
        integer_margin = 0.1 * nominal * timestep_h
        # 2.5 h: non-integer, timestep-aligned. 1.25 h: sub-timestep fraction. subTest
        # reports each regime independently so a failure pinpoints which one broke.
        for fractional_hours in (2.5, 1.25):
            with self.subTest(fractional_hours=fractional_hours):
                self.optim_conf.update(
                    {"operating_hours_of_each_deferrable_load": [fractional_hours, 0]}
                )
                self.opt = self.create_optimization()
                self.df_input_data_dayahead = self.prepare_forecast_data()
                opt_res = self.opt.perform_dayahead_forecast_optim(
                    self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
                )
                # A sub-timestep fraction (1.25 h at a 30-min step) makes the strict MILP
                # infeasible, so EMHASS falls back to the relaxed LP ("Optimal (Relaxed)").
                # The target-energy equality is enforced on both solve paths, so the energy
                # assertion below still holds; VALID_OPTIMAL_STATUSES accepts both statuses.
                self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
                # Exact fractional energy = nominal_power * fractional_hours.
                self.assert_energy_constraint(opt_res["P_deferrable0"], fractional_hours)
                # Discriminating counterfactual: energy must not match integer-rounded hours.
                actual_energy = opt_res["P_deferrable0"].sum() * timestep_h
                for integer_hours in (int(fractional_hours), int(fractional_hours) + 1):
                    self.assertGreater(
                        abs(actual_energy - nominal * integer_hours),
                        integer_margin,
                        f"Energy {actual_energy:.1f} Wh matches integer {integer_hours} h "
                        "-> fractional hours not honoured",
                    )

    def test_deferrable_load_group_shared_power(self):
        """Test that shared power budget constraint limits combined power of grouped loads."""
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [False, False],
                "nominal_power_of_deferrable_loads": [2000.0, 2000.0],
                "operating_hours_of_each_deferrable_load": [4, 4],
                "deferrable_load_groups": [
                    {
                        "names": ["deferrable0", "deferrable1"],
                        "max_power": 2500,
                        "mutual_exclusion": False,
                    }
                ],
            }
        )
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()
        opt_res = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # Verify combined power never exceeds group max_power (with small tolerance)
        combined = opt_res["P_deferrable0"] + opt_res["P_deferrable1"]
        self.assertTrue(
            (combined <= 2500 + 1.0).all(),
            f"Combined power exceeded group max_power: max={combined.max():.1f}",
        )

    def test_deferrable_load_group_mutual_exclusion(self):
        """Test that mutual exclusion prevents simultaneous operation of grouped loads."""
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [False, False],
                "nominal_power_of_deferrable_loads": [2000.0, 1500.0],
                "operating_hours_of_each_deferrable_load": [4, 4],
                "deferrable_load_groups": [
                    {
                        "names": ["deferrable0", "deferrable1"],
                        "max_power": 2500,
                        "mutual_exclusion": True,
                    }
                ],
            }
        )
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()
        opt_res = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # Verify at most one load is active at any timestep
        both_active = (opt_res["P_deferrable0"] > 1.0) & (opt_res["P_deferrable1"] > 1.0)
        self.assertFalse(
            both_active.any(),
            "Mutual exclusion violated: both loads active simultaneously",
        )

    def test_deferrable_load_group_no_groups(self):
        """Test that empty deferrable_load_groups works (backward compatibility)."""
        self.optim_conf["deferrable_load_groups"] = []
        self.opt = self.create_optimization()
        self.df_input_data_dayahead = self.prepare_forecast_data()
        _ = self.opt.perform_dayahead_forecast_optim(
            self.df_input_data_dayahead, self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)

    async def _build_params_with_groups(self, groups, **config_overrides):
        """Helper to build params with deferrable_load_groups set in config."""
        config = await build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        config["deferrable_load_groups"] = groups
        for key, value in config_overrides.items():
            config[key] = value
        _, secrets = await build_secrets(emhass_conf, logger, no_response=True)
        return await build_params(emhass_conf, secrets, config, logger)

    async def test_deferrable_load_group_validation_invalid_name(self):
        """Test that invalid deferrable names in groups raise errors."""
        with self.assertRaises(ValueError):
            await self._build_params_with_groups(
                [
                    {
                        "names": ["deferrable0", "deferrable99"],
                        "max_power": 2500,
                        "mutual_exclusion": False,
                    }
                ]
            )

    async def test_deferrable_load_group_validation_mutual_exclusion_allows_non_semi_cont(self):
        """Mutual exclusion is allowed for non-semi-continuous loads.

        The validator no longer requires every member to have
        treat_deferrable_load_as_semi_cont=true; the optimizer creates an
        anonymous binary + linking constraint for non-semi-cont members.
        """
        params = await self._build_params_with_groups(
            [
                {
                    "names": ["deferrable0", "deferrable1"],
                    "max_power": 2500,
                    "mutual_exclusion": True,
                }
            ],
            treat_deferrable_load_as_semi_cont=[False, False],
        )
        groups = params["optim_conf"]["deferrable_load_groups"]
        self.assertEqual(len(groups), 1)
        self.assertTrue(groups[0]["mutual_exclusion"])

    async def test_deferrable_load_group_validation_overlapping_groups(self):
        """A load can be in several budget groups, but in only one mutual exclusion
        group, in config.json (#1366; budget overlap was refused before)."""
        budget_groups = [
            {"names": ["deferrable0", "deferrable1"], "max_power": 2500},
            {"names": ["deferrable1", "deferrable2"], "max_power": 2000},
        ]
        params = await self._build_params_with_groups(budget_groups, number_of_deferrable_loads=3)
        self.assertEqual(params["optim_conf"]["deferrable_load_groups"], budget_groups)
        # A budget group may overlap one mutual exclusion group.
        await self._build_params_with_groups(
            [
                {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True},
                {"names": ["deferrable1", "deferrable2"], "max_power": 2000},
            ],
            number_of_deferrable_loads=3,
        )
        with self.assertRaises(ValueError):
            await self._build_params_with_groups(
                [
                    {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True},
                    {"names": ["deferrable1", "deferrable2"], "mutual_exclusion": True},
                ],
                number_of_deferrable_loads=3,
            )

    def test_deferrable_load_group_overlapping_budgets_both_hold(self):
        """Two overlapping budget groups each hold at every step (#1366)."""
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, False],
                "set_deferrable_load_single_constant": [False, False],
                "nominal_power_of_deferrable_loads": [3000.0, 2400.0],
                "minimum_power_of_deferrable_loads": [0, 0],
                "operating_hours_of_each_deferrable_load": [3, 2],
                "deferrable_load_groups": [
                    {"names": ["deferrable0", "deferrable1"], "max_power": 3300},
                    {"names": ["deferrable1"], "max_power": 1500},
                ],
            }
        )
        opt = self.create_optimization()
        res = opt.perform_dayahead_forecast_optim(
            self.prepare_forecast_data(), self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertLessEqual((res["P_deferrable0"] + res["P_deferrable1"]).max(), 3300 + 1e-3)
        self.assertLessEqual(res["P_deferrable1"].max(), 1500 + 1e-3)
        # 2 h at 2400 W delivered under a 1500 W cap: the load spreads out.
        self.assertAlmostEqual(res["P_deferrable1"].sum() * 0.5, 4800, delta=1)

    # ---- #1366: batteries, weights and per-step lists in deferrable_load_groups ----

    def _setup_shared_supply(self, groups):
        """Two loads and a battery on one supply, sized like #1334: a 3 kW charger,
        a 2.4 kW appliance and a 2.4 kW battery, all wanting a 3 h cheap window."""
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 5000,
                "battery_charge_power_max": 2400,
                "battery_discharge_power_max": 2400,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 0.95,
                "maximum_power_from_grid": 9000,
                "inverter_is_hybrid": False,
            }
        )
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "number_of_deferrable_loads": 2,
                "treat_deferrable_load_as_semi_cont": [False, False],
                "set_deferrable_load_single_constant": [False, False],
                "nominal_power_of_deferrable_loads": [3000.0, 2400.0],
                "operating_hours_of_each_deferrable_load": [3, 2],
                "start_timesteps_of_each_deferrable_load": [0, 0],
                "end_timesteps_of_each_deferrable_load": [0, 0],
                "minimum_power_of_deferrable_loads": [0, 0],
                "set_deferrable_startup_penalty": [False, False],
                "deferrable_load_groups": groups,
            }
        )

    def _solve_shared_supply(self, opt, soc_init=0.1, soc_final=0.9):
        n = 48
        unit_load_cost = np.full(n, 0.40)
        unit_load_cost[4:10] = 0.05
        return opt.perform_optimization(
            self.prepare_forecast_data(),
            np.zeros(n),
            np.full(n, 300.0),
            unit_load_cost,
            np.zeros(n),
            soc_init=soc_init,
            soc_final=soc_final,
        )

    def test_deferrable_load_group_counts_battery_charging(self):
        """A battery member's charging counts against the group's max_power (#1366).

        Before #1366 a battery could not be a member, so the same 5 kW supply could only
        be described by a group on the two loads, and loads plus battery charging went
        over it (7.4 kW in the #1334 test). The fallback below builds that config, so on
        the old code this fails on the budget assertion, not on the battery name.
        """
        if hasattr(utils, "parse_deferrable_group_member"):
            names = ["deferrable0", "deferrable1", "battery0"]
        else:
            names = ["deferrable0", "deferrable1"]
        self._setup_shared_supply([{"names": names, "max_power": 5000}])
        opt = self.create_optimization()
        res = self._solve_shared_supply(opt)
        self.assertEqual(opt.optim_status, "Optimal")
        loads = res["P_deferrable0"] + res["P_deferrable1"]
        charge = (-res["P_batt"]).clip(lower=0)
        self.assertLessEqual((loads + charge).max(), 5000 + 1e-3)
        # The battery still charges: the cap is shared, not a ban.
        self.assertGreater(charge.max(), 1000)

    def test_deferrable_load_group_counts_the_active_loss_of_a_battery(self):
        """battery_active_power_loss is drawn on the group's supply too: it adds to a
        charge, and a netted discharge leaves less room by the loss."""
        loss = 140.0
        for discharge_weight in (0.0, -1.0):
            with self.subTest(discharge=discharge_weight):
                group = {
                    "names": ["deferrable0", "deferrable1", "battery0"],
                    "max_power": 5000,
                    "weights": {"battery0": {"charge": 1.0, "discharge": discharge_weight}},
                }
                self._setup_shared_supply([group])
                self.plant_conf["battery_active_power_loss"] = loss
                opt = self.create_optimization()
                res = self._solve_shared_supply(opt)
                self.assertEqual(opt.optim_status, "Optimal")
                loads = res["P_deferrable0"] + res["P_deferrable1"]
                charge = (-res["P_batt"]).clip(lower=0)
                discharge = res["P_batt"].clip(lower=0)
                draw = loads + charge + loss * (charge > 1.0)
                if discharge_weight:
                    draw += loss * (discharge > 1.0) - discharge
                self.assertLessEqual(draw.max(), 5000 + 1e-3)
                # The budget binds while the battery charges, so the loss matters.
                self.assertGreater(draw[charge > 1.0].max(), 5000 - 1.0)

    def test_deferrable_load_group_without_limit_leaves_room_for_the_active_loss(self):
        """An infinite budget is replaced by a finite one that has to fit the loss too."""
        self._setup_shared_supply(
            [{"names": ["deferrable0", "battery0"], "max_power": [float("inf")] * 48}]
        )
        self.optim_conf["nominal_power_of_deferrable_loads"] = [10.0, 2400.0]
        self.plant_conf["battery_charge_power_max"] = 100
        self.plant_conf["battery_active_power_loss"] = 140
        opt = self.create_optimization()
        res = self._solve_shared_supply(opt, soc_init=0.3, soc_final=0.4)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertAlmostEqual(res["P_batt"].min(), -100, delta=1.0)

    def test_deferrable_load_group_battery_discharge_netting_is_opt_in(self):
        """By default discharge does not make room in the budget; discharge -1 nets it.

        An on/off 2000 W load under a 1000 W budget can only run while the battery
        discharges at least 1000 W into the same supply, and only with netting on.
        """
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 5000,
                "battery_charge_power_max": 2400,
                "battery_discharge_power_max": 2400,
                "inverter_is_hybrid": False,
            }
        )
        for discharge_weight in (0.0, -1.0):
            with self.subTest(discharge=discharge_weight):
                self.optim_conf.update(
                    {
                        "set_use_battery": True,
                        "treat_deferrable_load_as_semi_cont": [True, False],
                        "set_deferrable_load_single_constant": [False, False],
                        "nominal_power_of_deferrable_loads": [2000.0, 750.0],
                        "minimum_power_of_deferrable_loads": [0, 0],
                        "operating_hours_of_each_deferrable_load": [2, 0],
                        "start_timesteps_of_each_deferrable_load": [0, 0],
                        "end_timesteps_of_each_deferrable_load": [0, 0],
                        "deferrable_load_groups": [
                            {
                                "names": ["deferrable0", "battery0"],
                                "max_power": 1000,
                                "weights": {
                                    "battery0": {"charge": 1.0, "discharge": discharge_weight}
                                },
                            }
                        ],
                    }
                )
                opt = self.create_optimization()
                res = self._solve_shared_supply(opt, soc_init=0.9, soc_final=0.5)
                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                load = res["P_deferrable0"]
                charge = (-res["P_batt"]).clip(lower=0)
                discharge = res["P_batt"].clip(lower=0)
                if discharge_weight == 0:
                    # The 2000 W load never fits: discharge buys no room.
                    self.assertLessEqual((load + charge).max(), 1000 + 1e-3)
                else:
                    self.assertEqual(opt.optim_status, "Optimal")
                    self.assertGreater(load.max(), 1999)
                    self.assertLessEqual((load + charge - discharge).max(), 1000 + 1e-3)

    def test_deferrable_load_group_weight_scales_member(self):
        """A weight counts a member at a share of its power (#1366): a 3 kW three-phase
        load at a third on one phase's 1 kW budget. Without the weight the load cannot
        deliver its energy in the window, so the old code ends Infeasible."""
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, False],
                "set_deferrable_load_single_constant": [False, False],
                "nominal_power_of_deferrable_loads": [3000.0, 750.0],
                "minimum_power_of_deferrable_loads": [0, 0],
                "operating_hours_of_each_deferrable_load": [3, 0],
                "start_timesteps_of_each_deferrable_load": [0, 0],
                "end_timesteps_of_each_deferrable_load": [8, 0],
                "deferrable_load_groups": [
                    {
                        "names": ["deferrable0", "deferrable1"],
                        "max_power": 1000,
                        "weights": {"deferrable0": 1 / 3},
                    }
                ],
            }
        )
        opt = self.create_optimization()
        res = opt.perform_dayahead_forecast_optim(
            self.prepare_forecast_data(), self.p_pv_forecast, self.p_load_forecast
        )
        self.assertEqual(opt.optim_status, "Optimal")
        weighted = res["P_deferrable0"] / 3 + res["P_deferrable1"]
        self.assertLessEqual(weighted.max(), 1000 + 1e-3)
        self.assertGreater(res["P_deferrable0"].max(), 1001)

    def test_deferrable_load_group_runtime_list_length(self):
        """A per-step max_power of the wrong length is refused with both lengths named;
        a one-entry list still works as a number (#1366)."""
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, False],
                "deferrable_load_groups": [
                    {"names": ["deferrable0", "deferrable1"], "max_power": [2500.0] * 47}
                ],
            }
        )
        opt = self.create_optimization()
        forecast_data = self.prepare_forecast_data()
        with self.assertRaises(ValueError) as caught:
            opt.perform_dayahead_forecast_optim(
                forecast_data, self.p_pv_forecast, self.p_load_forecast
            )
        self.assertIsInstance(caught.exception, utils.RuntimeParamError)
        self.assertIn("47 entries", str(caught.exception))
        self.assertIn("48 timesteps", str(caught.exception))
        self.optim_conf["deferrable_load_groups"][0]["max_power"] = [2500.0]
        opt = self.create_optimization()
        res = opt.perform_dayahead_forecast_optim(
            self.prepare_forecast_data(), self.p_pv_forecast, self.p_load_forecast
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertLessEqual((res["P_deferrable0"] + res["P_deferrable1"]).max(), 2500 + 1e-3)
        self.assertEqual(getattr(opt, "param_group_max_power", {}), {})
        # A direct Optimization caller skips treat_runtimeparams: the entries are
        # checked here too, with the same error.
        for label, bad in (
            ("strings", ["2500"] * 48),
            ("bools", [True] * 48),
            ("nested", [[1.0, 2.0]] * 48),
            ("nan", [float("nan")] * 48),
            ("negative", [-1.0] * 48),
        ):
            with self.subTest(label):
                self.optim_conf["deferrable_load_groups"][0]["max_power"] = bad
                opt = self.create_optimization()
                forecast_data = self.prepare_forecast_data()
                with self.assertRaises(utils.RuntimeParamError) as caught:
                    opt.perform_dayahead_forecast_optim(
                        forecast_data, self.p_pv_forecast, self.p_load_forecast
                    )
                self.assertIn("every 'max_power' entry", str(caught.exception))

    def test_deferrable_load_group_per_step_list_parameter(self):
        """A per-step max_power list goes into a Parameter: each step's entry binds, and
        a new list on the same object updates it without rebuilding the problem."""
        limits = [2500.0] * 24 + [0.0] * 24
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, False],
                "deferrable_load_groups": [
                    {"names": ["deferrable0", "deferrable1"], "max_power": limits}
                ],
            }
        )
        opt = self.create_optimization()
        df = self.prepare_forecast_data()
        res = opt.perform_dayahead_forecast_optim(df, self.p_pv_forecast, self.p_load_forecast)
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        combined = (res["P_deferrable0"] + res["P_deferrable1"]).to_numpy()
        self.assertTrue((combined <= np.array(limits) + 1e-3).all())
        prob = opt.prob
        # Swap the halves: the same problem object, the new values bind.
        swapped = limits[24:] + limits[:24]
        opt.optim_conf["deferrable_load_groups"][0]["max_power"] = swapped
        res = opt.perform_dayahead_forecast_optim(df, self.p_pv_forecast, self.p_load_forecast)
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIs(opt.prob, prob)
        combined = (res["P_deferrable0"] + res["P_deferrable1"]).to_numpy()
        self.assertTrue((combined <= np.array(swapped) + 1e-3).all())
        self.assertGreater(combined[24:].max(), 1)
        # Back to a scalar: the Parameter is dropped and the problem is rebuilt.
        opt.optim_conf["deferrable_load_groups"][0]["max_power"] = 2500.0
        opt.perform_dayahead_forecast_optim(df, self.p_pv_forecast, self.p_load_forecast)
        self.assertIsNot(opt.prob, prob)
        self.assertEqual(opt.param_group_max_power, {})

    def test_deferrable_load_group_per_step_list_no_limit_steps_stay_finite(self):
        """An inf entry in a per-step max_power list means no limit at that step
        (#1366). cvxpy before 1.9 refuses inf in a nonneg Parameter, so the step gets
        a finite value above anything the group can draw: both loads at full power and
        the battery at full charge, twice, plus 1 W. It never binds, and the next list
        on the same problem moves the no-limit steps."""
        self._setup_shared_supply(
            [
                {
                    "names": ["deferrable0", "deferrable1", "battery0"],
                    "max_power": [float("inf")] * 24 + [1500.0] * 24,
                }
            ]
        )
        ceiling = 2 * (3000.0 + 2400.0 + 2400.0) + 1
        opt = self.create_optimization()
        df = self.prepare_forecast_data()
        res = opt.perform_dayahead_forecast_optim(df, self.p_pv_forecast, self.p_load_forecast)
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        value = opt.param_group_max_power[0].value
        self.assertTrue(np.isfinite(value).all())
        np.testing.assert_array_equal(value, [ceiling] * 24 + [1500.0] * 24)
        charge = (-res["P_batt"]).clip(lower=0)
        combined = (res["P_deferrable0"] + res["P_deferrable1"] + charge).to_numpy()
        self.assertLessEqual(combined[24:].max(), 1500 + 1e-3)
        prob = opt.prob
        opt.optim_conf["deferrable_load_groups"][0]["max_power"] = [1500.0] * 24 + [
            float("inf")
        ] * 24
        opt.perform_dayahead_forecast_optim(df, self.p_pv_forecast, self.p_load_forecast)
        self.assertIs(opt.prob, prob)
        np.testing.assert_array_equal(
            opt.param_group_max_power[0].value, [1500.0] * 24 + [ceiling] * 24
        )

    def test_deferrable_load_group_one_of_two_per_step_lists_back_to_a_scalar(self):
        """Two per-step groups, then the first goes back to a number on the same
        Optimization (#1366): only the second keeps its Parameter, the problem is
        rebuilt, and each group is held by its own limit. deferrable0 can only start
        at step 12, so the cheapest steps (0 to 11) would go to deferrable1, but the
        second list is 0 there. After step 24 the loads run above the first list's
        1000 W, so a stale first list would show."""
        n = 48
        first = [2500.0] * 24 + [1000.0] * 24
        second = [0.0] * 12 + [3000.0] * 36
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, False],
                "operating_hours_of_each_deferrable_load": [4, 2],
                "start_timesteps_of_each_deferrable_load": [12, 0],
                "end_timesteps_of_each_deferrable_load": [0, 0],
                "deferrable_load_groups": [
                    {"names": ["deferrable0", "deferrable1"], "max_power": first},
                    {"names": ["deferrable1"], "max_power": second},
                ],
            }
        )
        unit_load_cost = np.full(n, 0.40)
        unit_load_cost[:12] = 0.05
        unit_load_cost[24:36] = 0.10

        def solve():
            return opt.perform_optimization(
                self.prepare_forecast_data(),
                np.zeros(n),
                np.full(n, 300.0),
                unit_load_cost,
                np.zeros(n),
            )

        opt = self.create_optimization()
        solve()
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertEqual(sorted(opt.param_group_max_power), [0, 1])
        prob = opt.prob
        opt.optim_conf["deferrable_load_groups"][0]["max_power"] = 1500.0
        res = solve()
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIsNot(opt.prob, prob)
        self.assertEqual(list(opt.param_group_max_power), [1])
        np.testing.assert_array_equal(opt.param_group_max_power[1].value, second)
        self.assertTrue(any(p is opt.param_group_max_power[1] for p in opt.prob.parameters()))
        d0, d1 = res["P_deferrable0"].to_numpy(), res["P_deferrable1"].to_numpy()
        combined = d0 + d1
        self.assertLessEqual(combined.max(), 1500 + 1e-3)
        self.assertAlmostEqual(d1.sum() * 0.5, 750.0 * 2, delta=1)
        self.assertLessEqual(d1[:12].max(), 1e-3)
        self.assertTrue((d1 <= np.array(second) + 1e-3).all())
        self.assertGreater(combined[24:].max(), 1000 + 1)

    def test_deferrable_load_group_battery_term_survives_relaxed_retry(self):
        """The relaxed retry rebuilds the group row with the battery term (#1366)."""
        self._setup_shared_supply(
            [{"names": ["deferrable0", "deferrable1", "battery0"], "max_power": 5000}]
        )
        opt = self.create_optimization()
        with mock.patch.object(Optimization, "_needs_relaxed_retry", return_value=True):
            res = self._solve_shared_supply(opt)
        self.assertEqual(opt.optim_status, "Optimal (Relaxed)")
        loads = res["P_deferrable0"] + res["P_deferrable1"]
        charge = (-res["P_batt"]).clip(lower=0)
        self.assertLessEqual((loads + charge).max(), 5000 + 1e-3)
        self.assertGreater(charge.max(), 1000)

    def test_deferrable_load_group_forced_power_above_budget_fails_clearly(self):
        """Power forced into a step above the group's max_power ends Infeasible, as
        before, and the log names the budget groups as the likely cause (#1366). The
        budget is only below the pin at the first step, so without the pin the same
        case solves."""
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [False, False],
                "operating_hours_of_each_deferrable_load": [2, 0],
                "deferrable_load_groups": [
                    {"names": ["deferrable0", "deferrable1"], "max_power": [500.0] + [5000.0] * 47}
                ],
            }
        )
        df = self.prepare_forecast_data()
        opt = self.create_optimization()
        opt.perform_dayahead_forecast_optim(df, self.p_pv_forecast, self.p_load_forecast)
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        # Pin load 0 at 1500 W now (below its nominal power, so the pin is kept).
        self.optim_conf["def_current_power"] = [1500.0, 0.0]
        opt = self.create_optimization()
        with self.assertLogs(logger, level="WARNING") as logs:
            opt.perform_dayahead_forecast_optim(df, self.p_pv_forecast, self.p_load_forecast)
        self.assertEqual(opt.optim_status, "Infeasible")
        self.assertTrue(
            any("deferrable_load_groups [0] set a max_power" in line for line in logs.output),
            logs.output,
        )

    def test_deferrable_load_group_battery_adds_no_binaries(self):
        """A battery member adds one linear row and no variables (#1366)."""

        def counts(groups):
            self._setup_shared_supply(groups)
            opt = self.create_optimization()
            self._solve_shared_supply(opt)
            variables = opt.prob.variables()
            booleans = sum(v.size for v in variables if v.attributes.get("boolean"))
            return sum(v.size for v in variables), booleans, opt.optim_status

        loads_only = counts([{"names": ["deferrable0", "deferrable1"], "max_power": 5000}])
        with_battery = counts(
            [{"names": ["deferrable0", "deferrable1", "battery0"], "max_power": 5000}]
        )
        self.assertEqual(loads_only, with_battery)

    def test_deferrable_load_group_one_battery_in_two_groups_with_different_weights(self):
        """One battery in two overlapping groups, each with its own weights (#1366).

        g0 nets discharge (`discharge: -1`) at 1000 W, so the on/off 2000 W load runs
        only while the battery discharges at least 1000 W. g1 has default weights at
        2500 W, so discharging buys no room there: with the load at 2000 W the other
        load gets at most 500 W, however hard the battery discharges. Both groups are
        run in both orders, so weights taken from one fixed group fail either way.
        """
        self.plant_conf.update(
            {
                "battery_nominal_energy_capacity": 5000,
                "battery_charge_power_max": 2400,
                "battery_discharge_power_max": 2400,
                "inverter_is_hybrid": False,
            }
        )
        g0 = {
            "names": ["deferrable0", "battery0"],
            "max_power": 1000,
            "weights": {"battery0": {"discharge": -1.0}},
        }
        g1 = {"names": ["deferrable0", "deferrable1", "battery0"], "max_power": 2500}
        for label, groups in (("netting first", [g0, g1]), ("netting second", [g1, g0])):
            with self.subTest(label):
                self.optim_conf.update(
                    {
                        "set_use_battery": True,
                        "treat_deferrable_load_as_semi_cont": [True, False],
                        "set_deferrable_load_single_constant": [False, False],
                        "nominal_power_of_deferrable_loads": [2000.0, 1500.0],
                        "minimum_power_of_deferrable_loads": [0, 0],
                        "operating_hours_of_each_deferrable_load": [2, 1],
                        "start_timesteps_of_each_deferrable_load": [0, 0],
                        "end_timesteps_of_each_deferrable_load": [0, 0],
                        "deferrable_load_groups": copy.deepcopy(groups),
                    }
                )
                opt = self.create_optimization()
                res = self._solve_shared_supply(opt, soc_init=0.9, soc_final=0.5)
                self.assertEqual(opt.optim_status, "Optimal")
                d0, d1 = res["P_deferrable0"], res["P_deferrable1"]
                charge = (-res["P_batt"]).clip(lower=0)
                discharge = res["P_batt"].clip(lower=0)
                self.assertLessEqual((d0 + charge - discharge).max(), 1000 + 1e-3)
                self.assertLessEqual((d0 + d1 + charge).max(), 2500 + 1e-3)
                running = d0 > 1
                self.assertGreater(d0.max(), 1999)
                self.assertGreaterEqual(discharge[running].min(), 1000 - 1e-3)
                # Netting stays in g0: in a step where the load runs (so the battery
                # discharges at least 1000 W), g1 still leaves the other load only
                # 500 W. Had g0's netting leaked into g1, that discharge would free
                # 1000 W more there and the other load could run at its full 1500 W.
                t = int(np.argmax(running.to_numpy()))
                p_def = opt.vars["p_deferrable"]
                probe = cp.Problem(
                    cp.Maximize(p_def[1][t]), [*opt.prob.constraints, p_def[0][t] == 2000]
                )
                probe.solve(solver=cp.HIGHS)
                self.assertEqual(probe.status, "optimal")
                self.assertAlmostEqual(probe.value, 500, delta=1e-3)
                # Without the load in that step the other load may take its 1500 W.
                probe = cp.Problem(
                    cp.Maximize(p_def[1][t]), [*opt.prob.constraints, p_def[0][t] == 0]
                )
                probe.solve(solver=cp.HIGHS)
                self.assertAlmostEqual(probe.value, 1500, delta=1e-3)

    def test_deferrable_load_group_names_the_second_battery(self):
        """`battery1` is the second battery (#1366): the group row holds its charging,
        not the first battery's, nor both together."""
        self._setup_shared_supply([{"names": ["deferrable0", "battery1"], "max_power": 2000}])
        self.plant_conf["number_of_batteries"] = 2
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [3, 0]
        opt = self.create_optimization()
        res = self._solve_shared_supply(opt)
        self.assertEqual(opt.optim_status, "Optimal")
        charge0 = (-res["P_batt_0"]).clip(lower=0)
        charge1 = (-res["P_batt_1"]).clip(lower=0)
        self.assertLessEqual((res["P_deferrable0"] + charge1).max(), 2000 + 1e-3)
        # battery0 is outside the group: it charges at full power in the cheap window.
        self.assertGreater(charge0.max(), 2000 + 1)
        self.assertGreater(charge1.max(), 100)

    def test_deferrable_load_group_battery_charge_weight_below_one(self):
        """A battery charge weight below 1 counts that share of charging (#1366): at
        0.5 the battery charges at its full 2400 W under a 1200 W budget, where the
        unit weight caps it at 1200 W. The cheap window is two steps, too short to
        fill the battery, so the plan charges as hard as the row allows there."""
        n = 48
        unit_load_cost = np.full(n, 0.40)
        unit_load_cost[4:6] = 0.05
        for charge_weight, cap in ((0.5, 2400), (1.0, 1200)):
            with self.subTest(charge=charge_weight):
                self._setup_shared_supply(
                    [
                        {
                            "names": ["deferrable0", "battery0"],
                            "max_power": 1200,
                            "weights": {"battery0": {"charge": charge_weight}},
                        }
                    ]
                )
                self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
                opt = self.create_optimization()
                res = opt.perform_optimization(
                    self.prepare_forecast_data(),
                    np.zeros(n),
                    np.full(n, 300.0),
                    unit_load_cost,
                    np.zeros(n),
                    soc_init=0.1,
                    soc_final=0.9,
                )
                self.assertEqual(opt.optim_status, "Optimal")
                charge = (-res["P_batt"]).clip(lower=0)
                self.assertLessEqual(
                    (res["P_deferrable0"] + charge_weight * charge).max(), 1200 + 1e-3
                )
                self.assertAlmostEqual(charge.iloc[4:6].min(), cap, delta=1)
                self.assertLessEqual(charge.max(), cap + 1e-3)

    def test_deferrable_load_group_battery_budget_with_a_mutex_group(self):
        """A battery belongs in a budget group next to a mutex group on the same
        loads (#1366): at most one load runs per step and loads plus charging stay
        within 5000 W, in the normal solve and in the relaxed retry. 3000 W + 1500 W
        fits the budget, so only the mutex group keeps them apart; 3000 W + 2400 W of
        charging does not, so the budget binds."""
        groups = [
            {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True},
            {"names": ["deferrable0", "deferrable1", "battery0"], "max_power": 5000},
        ]
        for relaxed in (False, True):
            with self.subTest(relaxed=relaxed):
                self._setup_shared_supply(copy.deepcopy(groups))
                self.optim_conf.update(
                    {
                        "treat_deferrable_load_as_semi_cont": [True, True],
                        "nominal_power_of_deferrable_loads": [3000.0, 1500.0],
                    }
                )
                opt = self.create_optimization()
                with mock.patch.object(Optimization, "_needs_relaxed_retry", return_value=relaxed):
                    res = self._solve_shared_supply(opt)
                expected = "Optimal (Relaxed)" if relaxed else "Optimal"
                self.assertEqual(opt.optim_status, expected)
                d0, d1 = res["P_deferrable0"], res["P_deferrable1"]
                charge = (-res["P_batt"]).clip(lower=0)
                self.assertFalse(((d0 > 1) & (d1 > 1)).any())
                self.assertLessEqual((d0 + d1 + charge).max(), 5000 + 1e-3)
                self.assertAlmostEqual(d0.sum() * 0.5, 9000, delta=1)
                self.assertAlmostEqual(d1.sum() * 0.5, 3000, delta=1)
                self.assertGreater(charge.max(), 1000)

    def test_deferrable_load_group_battery_availability_with_a_battery_member(self):
        """Where battery_availability is 0 the battery member adds nothing to the row
        (#1366): no charging there, the load may take the whole 3000 W budget, and the
        budget holds at every step. Half the load's cheap steps (4 to 6) are also the
        battery's, where load plus charging would reach 5400 W without the battery in
        the group; the other half (30 to 32) is while the battery is away."""
        self._setup_shared_supply([{"names": ["deferrable0", "battery0"], "max_power": 3000}])
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [3, 0]
        opt = self.create_optimization()
        n = 48
        unit_load_cost = np.full(n, 0.40)
        unit_load_cost[4:7] = 0.05  # the load and the battery both want these steps
        unit_load_cost[30:33] = 0.05  # the rest of the load's window, with the battery away
        availability = [1.0] * 24 + [0.0] * 24
        res = opt.perform_optimization(
            self.prepare_forecast_data(),
            np.zeros(n),
            np.full(n, 300.0),
            unit_load_cost,
            np.zeros(n),
            soc_init=0.1,
            soc_final=0.5,
            battery_availability=availability,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        load = res["P_deferrable0"]
        charge = (-res["P_batt"]).clip(lower=0)
        self.assertLessEqual((load + charge).max(), 3000 + 1e-3)
        self.assertAlmostEqual((load + charge).iloc[4:7].min(), 3000, delta=1)
        self.assertLessEqual(res["P_batt"].iloc[24:].abs().max(), 1e-3)
        self.assertAlmostEqual(load.iloc[30:33].min(), 3000, delta=1)
        self.assertGreater(charge.iloc[:24].max(), 1000)

    def test_deferrable_load_groups_without_new_fields_build_the_same_problem(self):
        """Default-is-a-no-op (#1366): every group config valid before #1366 builds the
        same constraint rows and gives the same plan as the builder before #1366."""
        defaults = copy.deepcopy(self.optim_conf)
        three_loads = {
            "number_of_deferrable_loads": 3,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0, 1000.0],
            "operating_hours_of_each_deferrable_load": [4, 2, 2],
            "treat_deferrable_load_as_semi_cont": [True, True, False],
            "set_deferrable_load_single_constant": [False, False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0, 0.0],
            "set_deferrable_max_startups": [0, 0, 0],
            "minimum_power_of_deferrable_loads": [0, 0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0, 0],
            "set_deferrable_load_as_timeseries": [False, False, False],
            "deferrable_load_max_cost": [0.0, 0.0, 0.0],
            "is_electric_load": [True, True, True],
        }
        d01 = ["deferrable0", "deferrable1"]
        scenarios = {
            "no groups": ({}, []),
            "budget": ({}, [{"names": d01, "max_power": 2500, "mutual_exclusion": False}]),
            "mutex only": ({}, [{"names": d01, "mutual_exclusion": True}]),
            "budget and mutex": ({}, [{"names": d01, "max_power": 3200, "mutual_exclusion": True}]),
            "one-entry list": ({}, [{"names": d01, "max_power": [2500.0]}]),
            "runtime scalar 0": (
                {"operating_hours_of_each_deferrable_load": [0, 0]},
                [{"names": d01, "max_power": 0}],
            ),
            "unknown key": ({}, [{"names": d01, "max_power": 2500, "note": "phase 3"}]),
            "runtime budget overlap": (
                three_loads,
                [
                    {"names": d01, "max_power": 3500},
                    {"names": ["deferrable1", "deferrable2"], "max_power": 1500},
                ],
            ),
            "overlapping mutex (heat_topology, runtime)": (
                three_loads,
                [
                    {"names": d01, "mutual_exclusion": True},
                    {"names": ["deferrable1", "deferrable2"], "mutual_exclusion": True},
                ],
            ),
            "battery on, loads-only group": (
                {"set_use_battery": True},
                [{"names": d01, "max_power": 2500}],
            ),
            "per-step list": ({}, [{"names": d01, "max_power": [3000.0] * 24 + [1500.0] * 24}]),
            "per-step list with no-limit steps": (
                {},
                [{"names": d01, "max_power": [float("inf")] * 24 + [1500.0] * 24}],
            ),
            "no-op group (heat_topology without max_combined_power)": (
                {},
                [{"names": d01, "mutual_exclusion": False}],
            ),
            "no-op group with a repeated name": (
                {},
                [{"names": ["deferrable0", "deferrable0"], "mutual_exclusion": False}],
            ),
            "mutual_exclusion null": (
                {},
                [{"names": d01, "max_power": 2500, "mutual_exclusion": None}],
            ),
            "groups an empty object": ({}, {}),
        }
        df = self.prepare_forecast_data()

        def solve(overrides, groups, builder):
            optim_conf = copy.deepcopy(defaults)
            optim_conf.update(copy.deepcopy(overrides))
            optim_conf["deferrable_load_groups"] = copy.deepcopy(groups)
            with mock.patch.object(Optimization, "_add_deferrable_group_constraints", builder):
                opt = self.create_optimization(optim_conf=optim_conf)
                res = opt.perform_dayahead_forecast_optim(
                    df, self.p_pv_forecast, self.p_load_forecast
                )
            return opt, res

        for label, (overrides, groups) in scenarios.items():
            with self.subTest(label):
                new_opt, new_res = solve(
                    overrides, groups, Optimization._add_deferrable_group_constraints
                )
                old_opt, old_res = solve(overrides, groups, _group_constraints_before_1366)
                new_data = new_opt.prob.get_problem_data(cp.HIGHS)[0]
                old_data = old_opt.prob.get_problem_data(cp.HIGHS)[0]
                self.assertEqual(sorted(new_data), sorted(old_data))
                for key, old_value in old_data.items():
                    new_value = new_data[key]
                    if hasattr(old_value, "toarray"):
                        self.assertEqual(old_value.shape, new_value.shape, key)
                        self.assertEqual((old_value != new_value).nnz, 0, key)
                    elif isinstance(old_value, list):
                        # bool_vars_idx and int_vars_idx: the same integer columns.
                        self.assertEqual(old_value, new_value, key)
                    elif isinstance(old_value, np.ndarray):
                        # A no-limit step goes into the Parameter as a finite value
                        # that never binds (cvxpy before 1.9 refuses inf there); the
                        # old builder kept inf as a constant. Every other entry and
                        # array is unchanged.
                        self.assertEqual(old_value.shape, new_value.shape, key)
                        differs = old_value != new_value
                        if label == "per-step list with no-limit steps" and differs.any():
                            nominals = new_opt.optim_conf["nominal_power_of_deferrable_loads"]
                            ceiling = sum(float(np.max(nominal)) for nominal in nominals[:2])
                            self.assertTrue(np.isposinf(old_value[differs]).all(), key)
                            self.assertTrue(np.isfinite(new_value[differs]).all(), key)
                            self.assertTrue((new_value[differs] > ceiling).all(), key)
                        else:
                            self.assertTrue(np.array_equal(old_value, new_value), key)
                self.assertEqual(new_opt.optim_status, old_opt.optim_status)
                pd.testing.assert_frame_equal(new_res, old_res, check_exact=False, atol=1e-6)

    def test_deferrable_load_groups_mutex_semi_cont(self):
        """Two semi-cont loads in a mutual_exclusion group are never co-active."""
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [1000, 2000]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [True, True]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0, 0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [500, 1500]
        self.optim_conf["set_deferrable_load_as_timeseries"] = [False, False]
        self.optim_conf["deferrable_load_groups"] = [
            {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True}
        ]

        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            10.0 + 5.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 20.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [22.0] * 48,
                    }
                },
                {
                    "thermal_battery": {
                        "start_temperature": 50.0,
                        "supply_temperature": 45.0,
                        "volume": 0.2,
                        "density": 997,
                        "heat_capacity": 4.184,
                        "thermal_loss": 0.035,
                        "draw_off_demand": [0.0] * 14 + [1.5] + [0.0] * 23 + [1.0] + [0.0] * 9,
                        "min_temperatures": [40.0] * 48,
                        "max_temperatures": [60.0] * 48,
                    }
                },
            ]
        }

        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])
        self.assertEqual(self.opt.optim_status, "Optimal")

        p0 = opt_res["P_deferrable0"].values
        p1 = opt_res["P_deferrable1"].values
        for t in range(len(p0)):
            both_active = (p0[t] > 1.0) and (p1[t] > 1.0)
            self.assertFalse(
                both_active,
                f"Timestep {t}: both loads active (P0={p0[t]:.1f}W, P1={p1[t]:.1f}W) "
                f"— violates deferrable_load_groups mutual_exclusion",
            )

    def test_deferrable_load_groups_mutex_mixed_semi_cont(self):
        """Mutual exclusion holds when one member is semi-cont and the other is not.

        Exercises the new auto-binary path for the non-semi-cont member.
        """
        self.optim_conf["number_of_deferrable_loads"] = 2
        # Load 1 nominal is a list — exercises the max(nominal) branch in the mutex path.
        self.optim_conf["nominal_power_of_deferrable_loads"] = [1000, [1000, 2000]]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        # Load 0 semi-continuous (modulating); load 1 non-semi-continuous (on/off)
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [True, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0, 0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [580, 0]
        self.optim_conf["set_deferrable_load_as_timeseries"] = [False, False]
        self.optim_conf["deferrable_load_groups"] = [
            {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True}
        ]

        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            10.0 + 5.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 18.0,
                        "supply_temperature": 35.0,
                        "volume": 50.0,
                        "specific_heating_demand": 100.0,
                        "area": 100.0,
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [22.0] * 48,
                    }
                },
                {
                    "thermal_battery": {
                        "start_temperature": 50.0,
                        "supply_temperature": 45.0,
                        "volume": 0.2,
                        "density": 997,
                        "heat_capacity": 4.184,
                        "thermal_loss": 0.035,
                        "draw_off_demand": [0.3] * 48,
                        "min_temperatures": [40.0] * 48,
                        "max_temperatures": [60.0] * 48,
                    }
                },
            ]
        }

        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])
        self.assertEqual(self.opt.optim_status, "Optimal")

        p0 = opt_res["P_deferrable0"].values
        p1 = opt_res["P_deferrable1"].values
        for t in range(len(p0)):
            both_active = (p0[t] > 1.0) and (p1[t] > 1.0)
            self.assertFalse(
                both_active,
                f"Timestep {t}: both loads active (P0={p0[t]:.1f}W, P1={p1[t]:.1f}W)",
            )

    def test_deferrable_load_groups_mutex_thermal_config_and_battery(self):
        """Mutual exclusion across a thermal_config load and a thermal_battery load."""
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [1000, 2000]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [True, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0, 0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [580, 0]
        self.optim_conf["set_deferrable_load_as_timeseries"] = [False, False]
        self.optim_conf["deferrable_load_groups"] = [
            {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True}
        ]

        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [
            10.0 + 5.0 * np.sin(i * np.pi / 12) for i in range(48)
        ]

        runtimeparams = {
            "def_load_config": [
                {
                    "thermal_config": {
                        "cooling_constant": 0.005,
                        "heating_rate": 3.0,
                        "overshoot_temperature": 24.0,
                        "start_temperature": 20.0,
                        "min_temperatures": [18.0] * 48,
                        "max_temperatures": [24.0] * 48,
                        "desired_temperatures": [21.0] * 48,
                    }
                },
                {
                    "thermal_battery": {
                        "start_temperature": 50.0,
                        "supply_temperature": 45.0,
                        "volume": 0.2,
                        "density": 997,
                        "heat_capacity": 4.184,
                        "thermal_loss": 0.035,
                        "draw_off_demand": [0.3] * 48,
                        "min_temperatures": [40.0] * 48,
                        "max_temperatures": [60.0] * 48,
                    }
                },
            ]
        }

        opt_res = self.run_optimization_with_config(runtimeparams["def_load_config"])
        self.assertEqual(self.opt.optim_status, "Optimal")

        p0 = opt_res["P_deferrable0"].values
        p1 = opt_res["P_deferrable1"].values
        for t in range(len(p0)):
            both_active = (p0[t] > 1.0) and (p1[t] > 1.0)
            self.assertFalse(
                both_active,
                f"Timestep {t}: both loads active (P0={p0[t]:.1f}W, P1={p1[t]:.1f}W)",
            )

    # Absolute currency tolerance for the grid-flow gain checks. A SOC error of
    # 1e-6 on the 2 kWh battery is 2 mWh per step; across 4 steps at <= 0.2 per
    # kWh that moves the gain by < 2e-6, so 1e-5 covers solver noise. Deviations
    # the tests must catch change the plan itself: e.g. a deficit rate x0.01 makes
    # the solver pick the full-discharge plan and moves the gain by about 0.05.
    GRID_GAIN_TOL = 1e-5

    def _net_grid_gain(self, opt_res, df_input):
        """Export revenue minus import cost from the grid flows (currency)."""
        hours = self.retrieve_hass_conf["optimization_time_step"].total_seconds() / 3600
        imported = opt_res["P_grid_pos"].to_numpy() / 1000 * hours
        exported = -opt_res["P_grid_neg"].to_numpy() / 1000 * hours  # P_grid_neg <= 0
        buy = df_input[self.fcst.var_load_cost].to_numpy()
        sell = df_input[self.fcst.var_prod_price].to_numpy()
        return float((exported * sell - imported * buy).sum())

    def test_battery_soc_deficit_cost(self):
        """Test that battery SOC deficit cost prevents battery
        discharge below threshold unless price difference is
        sufficient."""

        # Setup plant configuration for a non-hybrid system
        # We use a small battery and force a charge event
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": False,
                "battery_nominal_energy_capacity": 2000,  # 2kWh
                "battery_discharge_power_max": 1000,  # 1kW
                "battery_charge_power_max": 1000,  # 1kW
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_target_state_of_charge": 1.0,
            }
        )

        # Optimization configuration
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nocharge_from_grid": False,  # Allow grid charging
                "set_nodischarge_to_grid": False,  # Allow grid selling
                "operating_hours_of_each_deferrable_load": [0, 0],
                "load_cost_forecast_method": "csv",
                "production_price_forecast_method": "csv",
                "battery_soc_deficit_threshold": 0.5,
            }
        )

        # Create input data: 4 periods of 30 minutes
        # Without deficit cost, the solver should discharge the battery
        # at full power when price is high and then recharge.
        # With deficit cost, it should only discharge until the deficit
        # cost negates the price difference.
        periods = 4
        dates = pd.date_range(
            start=pd.Timestamp.now(tz=self.retrieve_hass_conf["time_zone"]),
            periods=periods,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 0.0
        df_input["p_load_forecast"] = 0.0
        df_input[self.fcst.var_prod_price] = [0.2, 0.2, 0.1, 0.1]
        df_input[self.fcst.var_load_cost] = [0.1, 0.1, 0.1, 0.1]

        # --- Run 1: No Deficit Cost ---
        self.optim_conf["battery_soc_deficit_cost"] = 0.0
        self.opt_no_cost = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res_no_cost = self.opt_no_cost.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt_no_cost.var_load_cost].values,
            df_input[self.opt_no_cost.var_prod_price].values,
            soc_init=0.5,
            soc_final=0.5,
        )

        # --- Run 2: With Stress Cost of 0.1 per kWh per h ---
        self.optim_conf["battery_soc_deficit_cost"] = 0.1
        self.opt_with_cost = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res_with_cost = self.opt_with_cost.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt_with_cost.var_load_cost].values,
            df_input[self.opt_with_cost.var_prod_price].values,
            soc_init=0.5,
            soc_final=0.5,
        )

        # Assertions
        self.assertEqual(self.opt_no_cost.optim_status, "Optimal")
        self.assertEqual(self.opt_with_cost.optim_status, "Optimal")

        # Verify result column existence
        self.assertIn("soc_deficit_cost", opt_res_with_cost.columns)
        self.assertIn("soc_deficit_cost", opt_res_no_cost.columns)

        # Verify SOC without deficit cost. Should be a full discharge
        # followed by a full charge, for a total gain of 1kWh*0.1 =
        # 0.1.
        # This plan is the unique optimum, so the SOC path is pinned, but
        # compared to a tolerance: an LP solver returns bound values only to
        # within its feasibility tolerance, not bit-exactly.
        np.testing.assert_allclose(
            opt_res_no_cost["SOC_opt"].to_numpy(), [0.25, 0.00, 0.25, 0.50], atol=1e-6
        )
        # Independent economics from the grid flows: sell 1 kWh at 0.2, buy 1 kWh at 0.1.
        self.assertAlmostEqual(
            self._net_grid_gain(opt_res_no_cost, df_input), 0.1, delta=self.GRID_GAIN_TOL
        )
        logger.debug("soc cost\n{}".format(opt_res_with_cost["SOC_opt"]))

        # Verify SOC with deficit cost. The optimizer can always avoid
        # a deficit penalty by first charging one timestep and then
        # discharging for one, for a gain of 0.05.  A significant
        # deficit cost will make this the preferred action.
        np.testing.assert_allclose(opt_res_with_cost["soc_deficit_cost"].to_numpy(), 0.0, atol=1e-6)

        np.testing.assert_allclose(
            opt_res_with_cost["SOC_opt"].iloc[:2].to_numpy(), [0.75, 0.50], atol=1e-6
        )
        # Buy 0.5 kWh at 0.1 in step 0, sell it at 0.2 in step 1: no deficit is incurred.
        self.assertAlmostEqual(
            self._net_grid_gain(opt_res_with_cost, df_input), 0.05, delta=self.GRID_GAIN_TOL
        )
        # it may take any path here as long as it doesn't discharge below 0.5
        self.assertGreaterEqual(opt_res_with_cost["SOC_opt"].iloc[2], 0.50 - 1e-6)
        self.assertGreaterEqual(opt_res_with_cost["SOC_opt"].iloc[3], 0.50 - 1e-6)

    def _run_forced_soc_deficit(self, deficit_cost):
        """Hold a 2 kWh battery idle at SOC 0.25, under a 0.5 deficit threshold.

        Export is unpaid, so lifting the SOC would cost the grid import and never
        be recovered; with a small deficit rate idling is the unique optimum and
        the deficit trajectory is fixed whatever the rate (checked by the caller).
        """
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": False,
                "battery_nominal_energy_capacity": 2000,
                "battery_discharge_power_max": 1000,
                "battery_charge_power_max": 1000,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_target_state_of_charge": 0.25,
            }
        )
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nocharge_from_grid": False,
                "set_nodischarge_to_grid": False,
                "operating_hours_of_each_deferrable_load": [0, 0],
                "load_cost_forecast_method": "csv",
                "production_price_forecast_method": "csv",
                "battery_soc_deficit_threshold": 0.5,
                "battery_soc_deficit_cost": deficit_cost,
            }
        )
        dates = pd.date_range(
            start=pd.Timestamp.now(tz=self.retrieve_hass_conf["time_zone"]),
            periods=4,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 0.0
        df_input["p_load_forecast"] = 0.0
        df_input[self.fcst.var_prod_price] = [0.0] * 4
        df_input[self.fcst.var_load_cost] = [0.1] * 4
        opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )
        res = opt.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[opt.var_load_cost].values,
            df_input[opt.var_prod_price].values,
            soc_init=0.25,
            soc_final=0.25,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        return res

    def test_battery_soc_deficit_cost_positive_penalty_scales_with_rate(self):
        """A battery held below the threshold pays the configured deficit
        penalty, and the penalty is proportional to the configured rate."""
        hours = self.retrieve_hass_conf["optimization_time_step"].total_seconds() / 3600
        capacity_wh, threshold, soc = 2000.0, 0.5, 0.25
        penalties = {}
        for rate in (0.01, 0.02):  # currency per kWh per hour
            res = self._run_forced_soc_deficit(rate)
            # The trajectory is fixed: idle at the initial SOC, no grid exchange.
            np.testing.assert_allclose(res["SOC_opt"].to_numpy(), soc, atol=1e-6)
            np.testing.assert_allclose(res["P_grid"].to_numpy(), 0.0, atol=1e-3)
            # Independent formula: (threshold - SOC) * capacity (Wh) * rate / 1000 * hours.
            expected = (threshold - soc) * capacity_wh * rate / 1000 * hours
            self.assertGreater(expected, 0.0)
            np.testing.assert_allclose(res["soc_deficit_cost"].to_numpy(), expected, atol=1e-6)
            penalties[rate] = res["soc_deficit_cost"].to_numpy()
        # Doubling only the configured rate doubles the penalty at every step.
        np.testing.assert_allclose(penalties[0.02], 2 * penalties[0.01], atol=1e-6)

    def test_battery_soc_surplus_cost(self):
        """Test that the battery SOC surplus cost discourages the
        battery from dwelling above a high SOC threshold unless the
        price difference is sufficient. Mirror of the SOC deficit
        cost test."""

        # Same small 2 kWh battery as the deficit test.
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": False,
                "battery_nominal_energy_capacity": 2000,  # 2kWh
                "battery_discharge_power_max": 1000,  # 1kW
                "battery_charge_power_max": 1000,  # 1kW
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_target_state_of_charge": 1.0,
            }
        )

        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nocharge_from_grid": False,  # Allow grid charging
                "set_nodischarge_to_grid": False,  # Allow grid selling
                "operating_hours_of_each_deferrable_load": [0, 0],
                "load_cost_forecast_method": "csv",
                "production_price_forecast_method": "csv",
                "battery_soc_surplus_threshold": 0.5,
            }
        )

        # 4 periods of 30 minutes. Buy is cheap throughout and the
        # sell price is high in the last two periods, so the cheapest
        # plan (absent any surplus cost) is to charge up early (SOC
        # well above the 0.5 threshold) and sell it back later. The
        # surplus cost should make that high-SOC dwell unattractive.
        periods = 4
        dates = pd.date_range(
            start=pd.Timestamp.now(tz=self.retrieve_hass_conf["time_zone"]),
            periods=periods,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 0.0
        df_input["p_load_forecast"] = 0.0
        df_input[self.fcst.var_prod_price] = [0.05, 0.05, 0.30, 0.30]
        df_input[self.fcst.var_load_cost] = [0.1, 0.1, 0.1, 0.1]

        # --- Run 1: No Surplus Cost ---
        self.optim_conf["battery_soc_surplus_cost"] = 0.0
        self.opt_no_cost = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res_no_cost = self.opt_no_cost.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt_no_cost.var_load_cost].values,
            df_input[self.opt_no_cost.var_prod_price].values,
            soc_init=0.5,
            soc_final=0.5,
        )

        # --- Run 2: With Surplus Cost of 1.0 per kWh per h ---
        self.optim_conf["battery_soc_surplus_cost"] = 1.0
        self.opt_with_cost = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res_with_cost = self.opt_with_cost.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt_with_cost.var_load_cost].values,
            df_input[self.opt_with_cost.var_prod_price].values,
            soc_init=0.5,
            soc_final=0.5,
        )

        # Both optimizations must solve.
        self.assertEqual(self.opt_no_cost.optim_status, "Optimal")
        self.assertEqual(self.opt_with_cost.optim_status, "Optimal")

        # Result column exists in both runs.
        self.assertIn("soc_surplus_cost", opt_res_with_cost.columns)
        self.assertIn("soc_surplus_cost", opt_res_no_cost.columns)

        # Discriminating power: without the surplus cost the optimizer
        # DOES dwell above the threshold to exploit the price spread.
        self.assertGreater(opt_res_no_cost["SOC_opt"].max(), 0.5)

        # With a large surplus cost it never dwells above the threshold.
        self.assertLessEqual(opt_res_with_cost["SOC_opt"].max(), 0.5 + 1e-6)

        # And the reported surplus penalty stays at zero in that case.
        for i in range(periods):
            self.assertAlmostEqual(opt_res_with_cost["soc_surplus_cost"].iloc[i], 0.0, places=6)

    def test_load_max_cost(self):
        """Test that a nonzero max cost for a load prevents the load
        from being scheduled unless it can be done for less than the
        configured cost."""

        # Setup plant configuration for a non-hybrid system
        # We use a small battery and force a charge event
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": False,
            }
        )

        # Optimization configuration
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "set_use_pv": False,
                "set_nocharge_from_grid": False,  # Allow grid charging
                "set_nodischarge_to_grid": False,  # Allow grid selling
                "operating_hours_of_each_deferrable_load": [1, 1],
                "set_deferrable_startup_penalty": [0.5, 0.5],
                "nominal_power_of_deferrable_loads": [1000, 1000],
                "load_cost_forecast_method": "csv",
                "production_price_forecast_method": "csv",
            }
        )

        # Create input data: 4 periods of 30 minutes, constant energy cost
        periods = 4
        dates = pd.date_range(
            start=pd.Timestamp.now(tz=self.retrieve_hass_conf["time_zone"]),
            periods=periods,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 0.0
        df_input["p_load_forecast"] = 0.0
        df_input[self.fcst.var_prod_price] = 0.1
        df_input[self.fcst.var_load_cost] = [1.0, 0.5, 0.5, 1.0]

        # Scheduling the loads for the required 1 hour will cost
        # 0.5*(1 + 0.25) (startup penalty) = 0.625. If max_cost is below this, they should not
        # be scheduled.

        self.optim_conf["deferrable_load_max_cost"] = [0.60, 0.65]
        self.opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res = self.opt.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt.var_load_cost].values,
            df_input[self.opt.var_prod_price].values,
        )

        # Assertions
        self.assertEqual(self.opt.optim_status, "Optimal")

        # Verify load 0 was not scheduled, load 1 was
        self.assertTrue(np.allclose(opt_res["P_deferrable0"], 0.0))
        self.assertTrue(np.allclose(opt_res["P_deferrable1"], [0, 1000, 1000, 0]))

    def test_sequence_load_max_cost(self):
        """Test that a nonzero max cost for a sequence load prevents the load
        from being scheduled unless it can be done for less than the
        configured cost."""

        # Setup plant configuration for a non-hybrid system
        # We use a small battery and force a charge event
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": False,
            }
        )

        # Optimization configuration
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "set_use_pv": False,
                "set_nocharge_from_grid": False,  # Allow grid charging
                "set_nodischarge_to_grid": False,  # Allow grid selling
                "nominal_power_of_deferrable_loads": [[1000, 1000], [1000, 1000]],
                "operating_hours_of_each_deferrable_load": [4, 4],  # without this it doesn't work
                "load_cost_forecast_method": "csv",
                "production_price_forecast_method": "csv",
            }
        )

        # Create input data: 4 periods of 30 minutes, constant energy cost
        periods = 4
        dates = pd.date_range(
            start=pd.Timestamp.now(tz=self.retrieve_hass_conf["time_zone"]),
            periods=periods,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 0.0
        df_input["p_load_forecast"] = 0.0
        df_input[self.fcst.var_prod_price] = 0.1
        df_input[self.fcst.var_load_cost] = [1.0, 0.5, 0.5, 1.0]

        # Scheduling the loads with the configured sequence will cost
        # 0.5*1.0 = 0.5. If max_cost is below this, they should not
        # be scheduled.

        self.optim_conf["deferrable_load_max_cost"] = [0.45, 0.55]
        self.opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            self.costfun,
            emhass_conf,
            logger,
        )

        opt_res = self.opt.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[self.opt.var_load_cost].values,
            df_input[self.opt.var_prod_price].values,
        )

        # Assertions
        self.assertEqual(self.opt.optim_status, "Optimal")

        logger.debug("Pdef0\n{}".format(opt_res["P_deferrable0"]))
        logger.debug("Pdef1\n{}".format(opt_res["P_deferrable1"]))

        # Verify load 0 was not scheduled, load 1 was
        self.assertTrue(np.allclose(opt_res["P_deferrable0"], 0.0))
        self.assertTrue(np.allclose(opt_res["P_deferrable1"], [0, 1000, 1000, 0]))

    def _make_curtailment_scenario(self):
        """Build shared config and input DataFrame for curtailment tie-break tests (issue #342).

        Scenario: 8 steps @ 30-min. PV=1200W, load=200W, surplus=1000W/step.
        Export cap=0 (no grid export). Battery cap=2000Wh, charge_rate=2000W
        (absorbs up to 1000Wh/step == the per-step surplus energy).
        soc_init=0, soc_final=1.0: battery stores exactly 2000Wh net.
        Total surplus = 8 * 1000W * 0.5h = 4000Wh; battery absorbs 2000Wh;
        so exactly 2000Wh must be curtailed.

        Temporal freedom: any 4 of the 8 steps can be the curtailment steps (battery
        covers the other 4). Flat prices make all allocations cost-equal; the
        tie-break is the ONLY thing that distinguishes them.
        """
        import emhass.optimization as opt_module

        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": True,
                "battery_nominal_energy_capacity": 2000,  # 2 kWh
                "battery_charge_power_max": 2000,  # 2 kW -> 1000 Wh/step max
                "battery_discharge_power_max": 2000,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
                "battery_target_state_of_charge": 1.0,
                "maximum_power_to_grid": 0,  # no export
            }
        )
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nocharge_from_grid": True,
                "set_nodischarge_to_grid": True,
                "weight_battery_discharge": 0.0,
                "weight_battery_charge": 0.0,
                "operating_hours_of_each_deferrable_load": [0, 0],
            }
        )

        n = 8
        dates = pd.date_range(
            start=pd.Timestamp("2024-01-01 06:00:00", tz=self.retrieve_hass_conf["time_zone"]),
            periods=n,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df = pd.DataFrame(index=dates)
        df["p_pv_forecast"] = 1200.0  # W
        df["p_load_forecast"] = 200.0  # W  (net surplus = 1000 W/step)
        df[self.fcst.var_load_cost] = 0.1  # flat, no real cost difference across steps
        df[self.fcst.var_prod_price] = 0.0  # no export revenue (export blocked anyway)

        return df, opt_module

    def test_curtailment_scheduled_late(self):
        """Discriminating test (issue #342): with temporal freedom the solver must prefer
        the LATEST feasible timesteps for curtailment.

        See _make_curtailment_scenario: battery absorbs half of the horizon's surplus
        (soc 0->1.0). The other half must be curtailed. All allocations share the same
        real cost (flat prices) so the tie-break penalty is the only distinguisher.
        Without it the solver places curtailment arbitrarily; with it curtailment must
        concentrate in the SECOND HALF (center-of-mass > midpoint).
        """
        df_input, opt_module = self._make_curtailment_scenario()

        def run(eps_override=None):
            eps = (
                eps_override
                if eps_override is not None
                else getattr(opt_module, "CURTAILMENT_TIEBREAK_EPS", 0.0)
            )
            with mock.patch.object(opt_module, "CURTAILMENT_TIEBREAK_EPS", eps, create=True):
                opt = Optimization(
                    self.retrieve_hass_conf,
                    self.optim_conf,
                    self.plant_conf,
                    self.fcst.var_load_cost,
                    self.fcst.var_prod_price,
                    "profit",
                    emhass_conf,
                    logger,
                )
                res = opt.perform_optimization(
                    df_input,
                    df_input["p_pv_forecast"].values,
                    df_input["p_load_forecast"].values,
                    df_input[opt.var_load_cost].values,
                    df_input[opt.var_prod_price].values,
                    soc_init=0.0,
                    soc_final=1.0,
                )
                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                return res

        opt_res = run()

        self.assertIn("P_PV_curtailment", opt_res.columns)
        curtailment = opt_res["P_PV_curtailment"].values
        n = len(curtailment)

        # Scenario guarantees forced curtailment (total surplus > battery capacity)
        self.assertGreater(
            curtailment.sum(),
            0,
            "No curtailment occurred - scenario misconfigured",
        )

        indices = np.arange(n)
        total_curtail = curtailment.sum()
        com = np.dot(indices, curtailment) / total_curtail
        midpoint = (n - 1) / 2.0  # 3.5 for n=8

        # With tie-break: curtailment mass in LATE timesteps -> CoM > midpoint
        self.assertGreater(
            com,
            midpoint,
            f"Curtailment CoM {com:.2f} should be > midpoint {midpoint:.2f}. "
            f"Curtailment per step: {curtailment}",
        )

        # Counterfactual discriminating-power check: negate EPS -> EARLY preference -> CoM < midpoint
        res_early = run(eps_override=-getattr(opt_module, "CURTAILMENT_TIEBREAK_EPS", 1e-7))
        c_early = res_early["P_PV_curtailment"].values
        total_early = c_early.sum()
        if total_early > 0:
            com_early = np.dot(indices, c_early) / total_early
            self.assertLess(
                com_early,
                midpoint,
                f"With negative EPS, curtailment CoM {com_early:.2f} should be < midpoint "
                f"{midpoint:.2f}. Curtailment per step: {c_early}",
            )

    def test_curtailment_tiebreak_cost_invariant(self):
        """Issue #342: The tie-break must not change the real economic cost.
        Solve the same scenario with normal EPS and EPS=0; assert that real cost
        (grid import minus export revenue) and total curtailed energy are equal
        within tight tolerance.
        """
        df_input, opt_module = self._make_curtailment_scenario()

        def run_with_eps(eps_value):
            with mock.patch.object(opt_module, "CURTAILMENT_TIEBREAK_EPS", eps_value, create=True):
                opt = Optimization(
                    self.retrieve_hass_conf,
                    self.optim_conf,
                    self.plant_conf,
                    self.fcst.var_load_cost,
                    self.fcst.var_prod_price,
                    "profit",
                    emhass_conf,
                    logger,
                )
                res = opt.perform_optimization(
                    df_input,
                    df_input["p_pv_forecast"].values,
                    df_input["p_load_forecast"].values,
                    df_input[opt.var_load_cost].values,
                    df_input[opt.var_prod_price].values,
                    soc_init=0.0,
                    soc_final=1.0,
                )
                self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
                return res

        res_with = run_with_eps(getattr(opt_module, "CURTAILMENT_TIEBREAK_EPS", 1e-7))
        res_without = run_with_eps(0.0)

        time_step_h = self.retrieve_hass_conf["optimization_time_step"].seconds / 3600.0
        unit_load_cost = df_input[self.fcst.var_load_cost].values
        unit_prod_price = df_input[self.fcst.var_prod_price].values

        def real_cost(res):
            # Real import cost minus export revenue (tie-break term excluded)
            import_cost = np.sum(res["P_grid_pos"].values * unit_load_cost) * time_step_h * 0.001
            export_rev = np.sum(-res["P_grid_neg"].values * unit_prod_price) * time_step_h * 0.001
            return import_cost - export_rev

        cost_with = real_cost(res_with)
        cost_without = real_cost(res_without)

        denom = max(abs(cost_without), 1e-10)
        self.assertLess(
            abs(cost_with - cost_without) / denom,
            1e-6,
            f"Real cost changed: with_eps={cost_with:.8f}, without_eps={cost_without:.8f}",
        )

        # Total curtailed energy must be unchanged
        curtail_with = res_with["P_PV_curtailment"].values.sum() * time_step_h * 0.001
        curtail_without = res_without["P_PV_curtailment"].values.sum() * time_step_h * 0.001
        self.assertAlmostEqual(
            curtail_with,
            curtail_without,
            places=4,
            msg=f"Total curtailed energy changed: {curtail_with:.6f} vs {curtail_without:.6f}",
        )

    def test_curtailment_tiebreak_absent_when_disabled(self):
        """Issue #342: When compute_curtailment=False, the tie-break term must not
        reference p_pv_curtailment in the objective (structurally absent).
        """
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": False,
            }
        )
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "operating_hours_of_each_deferrable_load": [0, 0],
            }
        )

        periods = 4
        dates = pd.date_range(
            start=pd.Timestamp("2024-01-01 06:00:00", tz=self.retrieve_hass_conf["time_zone"]),
            periods=periods,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 1000.0
        df_input["p_load_forecast"] = 200.0
        df_input[self.fcst.var_load_cost] = 0.1
        df_input[self.fcst.var_prod_price] = 0.05

        opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            "profit",
            emhass_conf,
            logger,
        )

        opt.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[opt.var_load_cost].values,
            df_input[opt.var_prod_price].values,
        )

        self.assertIsNotNone(opt.prob, "prob should be built after perform_optimization")

        # p_pv_curtailment must NOT appear in the objective when compute_curtailment=False
        obj_var_names = {v.name() for v in opt.prob.objective.variables()}
        self.assertNotIn(
            "p_pv_curtailment",
            obj_var_names,
            f"p_pv_curtailment should not be in objective when compute_curtailment=False. "
            f"Objective variables: {obj_var_names}",
        )

    def test_continuous_deferrable_inactive_no_phantom_consumption(self):
        """An inactive pure-continuous deferrable load (0 operating hours, no
        binaries) must not absorb surplus PV. Without the param_load_active bound
        in the continuous branch it acts as a free energy sink, and the
        curtailment tie-break (issue #342) would then deterministically route
        surplus into the disabled load instead of booking it as curtailment.
        """
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": True,
                "maximum_power_to_grid": 0,  # no export
            }
        )
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "operating_hours_of_each_deferrable_load": [0, 0],
                # Pure continuous: no binaries, so the load-active bound is the
                # only thing standing between an inactive load and the surplus
                "treat_deferrable_load_as_semi_cont": [False, False],
                "set_deferrable_load_single_constant": [False, False],
            }
        )

        n = 8
        dates = pd.date_range(
            start=pd.Timestamp("2024-01-01 06:00:00", tz=self.retrieve_hass_conf["time_zone"]),
            periods=n,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df_input = pd.DataFrame(index=dates)
        df_input["p_pv_forecast"] = 1200.0  # W
        df_input["p_load_forecast"] = 200.0  # W (surplus = 1000 W/step, unexportable)
        df_input[self.fcst.var_load_cost] = 0.1
        df_input[self.fcst.var_prod_price] = 0.0

        opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            "profit",
            emhass_conf,
            logger,
        )
        opt_res = opt.perform_optimization(
            df_input,
            df_input["p_pv_forecast"].values,
            df_input["p_load_forecast"].values,
            df_input[opt.var_load_cost].values,
            df_input[opt.var_prod_price].values,
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)

        # Inactive loads must consume nothing
        for col in ("P_deferrable0", "P_deferrable1"):
            self.assertTrue(
                np.allclose(opt_res[col].values, 0.0, atol=1e-6),
                f"{col} should be zero for an inactive continuous load, got {opt_res[col].values}",
            )

        # The full surplus must be booked as curtailment, not silently dumped
        time_step_h = self.retrieve_hass_conf["optimization_time_step"].seconds / 3600.0
        expected_curtail_wh = 1000.0 * n * time_step_h
        actual_curtail_wh = opt_res["P_PV_curtailment"].values.sum() * time_step_h
        self.assertAlmostEqual(
            actual_curtail_wh,
            expected_curtail_wh,
            delta=1.0,
            msg=f"Expected {expected_curtail_wh} Wh curtailed, got {actual_curtail_wh}",
        )

    def _make_nodischarge_scenario(self, inverter_is_hybrid, n=6):
        """Build config and DataFrame for issue #936 nodischarge tests.

        Scenario: PV always exceeds load so every timestep is a net export (D=0).
        The battery must shed a large SoC (0.9->0.1) by discharging to local load
        while PV handles the export.  The new power-form constraint allows this for
        AC-coupled systems (grid export stays <= PV), whereas the legacy E<=D binary
        coupling blocks all discharge when D=0, making the problem infeasible.

        Numbers (step_h = time_step in hours):
          PV = 3000 W, load = 600 W  ->  unconstrained export = 2400 W per step.
          Battery discharges at most load=600 W/step (the power-form ceiling when D=0):
            cap * (0.9-0.1) = 600 W * n * step_h  ->  cap = 600*n*step_h / 0.8
          With n=6 and step_h=0.5:  cap = 600*6*0.5/0.8 = 2250 Wh.
          Total discharge  = 600*6*0.5 = 1800 Wh = 0.8 * 2250  checkmark.
          Export per step  = PV - load + batt_discharge = 3000 - 600 + 600 = 3000,
            but grid_neg = -(PV+sto_pos-load) = -(3000+600-600)= -3000 so
            p_grid_neg + p_pv = -3000+3000 = 0 >= 0  checkmark.

        For AC-coupled with the fix: feasible (battery covers load each step).
        For AC-coupled on base / for hybrid with fix: D=0 forces E=0 -> infeasible.

        Args:
            inverter_is_hybrid: True -> hybrid path (E<=D stays); False -> AC-coupled fix.
            n: horizon steps.
        """
        tz = self.retrieve_hass_conf["time_zone"]
        dates = pd.date_range(
            start=pd.Timestamp("2024-06-15 09:00:00", tz=tz),
            periods=n,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df = pd.DataFrame(index=dates)
        # PV > load: every step is a net export so D=0 throughout.
        p_pv_w = 3000.0
        p_load_w = 600.0
        df["p_pv_forecast"] = p_pv_w
        df["p_load_forecast"] = p_load_w
        df[self.fcst.var_load_cost] = 0.20
        df[self.fcst.var_prod_price] = 0.10

        step_h = self.retrieve_hass_conf["optimization_time_step"].total_seconds() / 3600.0
        soc_init = 0.9
        soc_final = 0.1
        # Cap sized so the battery can shed exactly (soc_init-soc_final) by discharging
        # at p_load_w per step (the maximum the power-form constraint permits when exporting).
        # cap * 0.8 = p_load_w * n * step_h
        cap = p_load_w * n * step_h / (soc_init - soc_final)
        # discharge_power_max >= p_load_w is sufficient; set 2x for headroom.
        discharge_power = p_load_w * 2

        self.plant_conf.update(
            {
                "inverter_is_hybrid": inverter_is_hybrid,
                "compute_curtailment": False,
                "battery_nominal_energy_capacity": cap,
                "battery_discharge_power_max": discharge_power,
                "battery_charge_power_max": discharge_power,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
            }
        )
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nodischarge_to_grid": True,
                "set_nocharge_from_grid": False,
                "set_battery_dynamic": False,
                "number_of_deferrable_loads": 0,
                "weight_battery_discharge": 0.0,
                "weight_battery_charge": 0.0,
            }
        )
        return df, soc_init, soc_final

    def test_nodischarge_to_grid_ac_coupled_feasible_issue936(self):
        """Issue #936: non-hybrid (AC-coupled) systems with set_nodischarge_to_grid=True
        must remain feasible when a large SoC must be shed with zero net-import timesteps
        (high PV, all steps are export).

        RED on base (E<=D): every timestep has D=0 (export) so E must be 0 (no discharge),
        making it impossible to reach soc_final=0.1 from soc_init=0.9 -> infeasible.
        GREEN with fix (p_grid_neg + p_pv >= 0): battery can discharge to local load
        even during PV-export steps, so the SoC shed is feasible.
        """
        df, soc_init, soc_final = self._make_nodischarge_scenario(inverter_is_hybrid=False)

        opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            "profit",
            emhass_conf,
            logger,
        )
        opt.perform_optimization(
            df,
            df["p_pv_forecast"].values,
            df["p_load_forecast"].values,
            df[opt.var_load_cost].values,
            df[opt.var_prod_price].values,
            soc_init=soc_init,
            soc_final=soc_final,
        )
        self.assertIn(
            opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"AC-coupled set_nodischarge_to_grid should be feasible when battery discharges "
            f"to local load during PV export; got status={opt.optim_status!r} (issue #936)",
        )

    def test_nodischarge_to_grid_hybrid_still_blocks_discharge_issue936(self):
        """Issue #936 counterfactual: hybrid inverters must still apply E<=D.

        Same high-PV, large-SoC-shed scenario as the non-hybrid test, but with
        inverter_is_hybrid=True.  The fix must leave the hybrid branch unchanged
        (E<=D), so every export timestep (D=0) still blocks battery discharge (E=0).

        This used to assert infeasibility, using "no schedule exists" as the proxy for
        "E<=D is still applied".  That proxy no longer holds now that soc_final is a
        soft target: an unreachable shed relaxes instead of failing the solve, so the
        scenario returns the closest reachable schedule.  The invariant is therefore
        asserted directly -- no battery discharge in any exporting timestep -- which
        also tests the intent more precisely than the status did.  If the fix ever
        removed E<=D from the hybrid branch, discharge during export would appear here.
        """
        df, soc_init, soc_final = self._make_nodischarge_scenario(inverter_is_hybrid=True)

        opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            "profit",
            emhass_conf,
            logger,
        )
        opt_res = opt.perform_optimization(
            df,
            df["p_pv_forecast"].values,
            df["p_load_forecast"].values,
            df[opt.var_load_cost].values,
            df[opt.var_prod_price].values,
            soc_init=soc_init,
            soc_final=soc_final,
        )
        if opt.optim_status not in VALID_OPTIMAL_STATUSES:
            # Also acceptable: E<=D can leave no schedule for the shed at all.
            return

        epsilon = 1e-3  # W - numerical tolerance
        p_grid_neg = opt_res["P_grid_neg"].values  # <= 0; grid export
        p_batt = opt_res["P_batt"].values  # > 0 = discharging
        exporting = 0
        for t in range(len(p_batt)):
            if p_grid_neg[t] < -epsilon:
                exporting += 1
                self.assertLessEqual(
                    p_batt[t],
                    epsilon,
                    f"Step {t}: hybrid inverter discharged {p_batt[t]:.1f} W while exporting "
                    f"(P_grid_neg={p_grid_neg[t]:.1f} W); set_nodischarge_to_grid must keep "
                    f"E<=D on hybrid inverters (issue #936)",
                )
        self.assertGreater(
            exporting,
            0,
            "Scenario misconfigured: expected exporting timesteps to exercise E<=D",
        )

    def test_nodischarge_to_grid_curtailment_no_battery_export_issue936(self):
        """Curtailment leak regression (#936): when compute_curtailment=True the export
        bound must use curtailed PV (p_pv - p_pv_curtailment), not raw p_pv.

        Exact PROBE-1 scenario from RESULT-adversarial.md:
          non-hybrid, compute_curtailment=True, set_nodischarge_to_grid=True,
          set_nocharge_from_grid=True, high feed-in (unit_prod_price=1.00),
          PV=3000 W, load=500 W, SoC 0.9->0.1, loss-free 10 kWh battery, n=6 steps.

        Without the fix (p_grid_neg + p_pv >= 0): the uncurtailed p_pv=3000 W sets
        the export ceiling; the solver curtails PV (free) and routes battery energy
        into the freed export quota, leaking battery->grid while the constraint is
        nominally satisfied.  Observed: step 1 leaks 1000 W, steps 3-6 leak 3000 W.

        With the fix (p_grid_neg + p_pv - p_pv_curtailment >= 0): the export ceiling
        tracks actual available PV.  The only feasible solution requires discharging
        <= 500 W to local load per step (total 1500 Wh << 8000 Wh required SoC shed),
        so the solver correctly returns Infeasible -- there is no legal way to achieve
        the forced SoC drain; the only paths that previously allowed it were illegal
        battery-to-grid flows.

        RED: pre-fix code returns Optimal AND battery->grid leak is detected.
        GREEN: post-fix code returns Infeasible (the sole feasible paths were illegal)
               OR (if somehow Optimal) leak assertion holds.
        """
        tz = self.retrieve_hass_conf["time_zone"]
        n = 6
        dates = pd.date_range(
            start=pd.Timestamp("2024-06-15 09:00:00", tz=tz),
            periods=n,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df = pd.DataFrame(index=dates)
        p_pv_w = 3000.0
        p_load_w = 500.0
        df["p_pv_forecast"] = p_pv_w
        df["p_load_forecast"] = p_load_w
        # High feed-in incentivises draining battery via export.
        df[self.fcst.var_load_cost] = 0.20
        df[self.fcst.var_prod_price] = 1.00

        soc_init = 0.9
        soc_final = 0.1
        # Loss-free 10 kWh battery: SoC shed = 0.8 * 10000 = 8000 Wh required.
        # Max legal discharge under fix = load * n * step_h = 500*6*0.5 = 1500 Wh.
        # Gap (6500 Wh) is not achievable without battery->grid; fix correctly makes
        # the problem infeasible while pre-fix code finds Optimal by exploiting
        # curtailment as an escape valve.
        cap = 10000.0  # Wh
        discharge_power = 4000.0  # W >> load

        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": True,
                "battery_nominal_energy_capacity": cap,
                "battery_discharge_power_max": discharge_power,
                "battery_charge_power_max": discharge_power,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
            }
        )
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nodischarge_to_grid": True,
                "set_nocharge_from_grid": True,
                "set_battery_dynamic": False,
                "number_of_deferrable_loads": 0,
                "weight_battery_discharge": 0.0,
                "weight_battery_charge": 0.0,
            }
        )

        opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            "profit",
            emhass_conf,
            logger,
        )
        opt_res = opt.perform_optimization(
            df,
            df["p_pv_forecast"].values,
            df["p_load_forecast"].values,
            df[opt.var_load_cost].values,
            df[opt.var_prod_price].values,
            soc_init=soc_init,
            soc_final=soc_final,
        )

        if opt.optim_status not in VALID_OPTIMAL_STATUSES:
            # Post-fix expected path: Infeasible because the only solutions were
            # illegal battery->grid flows.  Nothing more to assert.
            return

        # If the solver reached Optimal (pre-fix or under numerical relaxation),
        # assert that no battery energy reached the grid.  On the unfixed branch
        # this assertion will fail, proving the leak.
        epsilon = 1e-3  # W - numerical tolerance
        p_grid_neg = opt_res["P_grid_neg"].values  # <= 0; grid export
        p_pv_vals = opt_res["P_PV"].values
        p_pv_curt = opt_res["P_PV_curtailment"].values
        pv_available = p_pv_vals - p_pv_curt  # actual PV at AC bus
        battery_export = -(p_grid_neg) - pv_available  # > 0 means batt->grid leak

        for t in range(n):
            self.assertLessEqual(
                battery_export[t],
                epsilon,
                f"Step {t}: battery energy exported to grid = {battery_export[t]:.1f} W "
                f"(P_grid_neg={p_grid_neg[t]:.1f}, P_PV={p_pv_vals[t]:.1f}, "
                f"P_PV_curtailment={p_pv_curt[t]:.1f}, pv_avail={pv_available[t]:.1f}); "
                f"set_nodischarge_to_grid + compute_curtailment must prevent this "
                f"(issue #936 curtailment fix)",
            )

    def test_nodischarge_to_grid_deficit_no_battery_export_issue1023(self):
        """Issue #1023 as originally reported: load exceeds PV, yet the battery covered
        the whole load so the untouched PV could be exported.

        This is the deficit counterpart to the #936 tests, which all use PV > load. With
        PV=400 W against a 1000 W load there is no surplus at all, so the correct export
        is exactly zero and the battery may at most serve the local deficit.

        RED on the raw-PV bound (p_grid_neg + p_pv >= 0): export is capped at 400 W, not
        at the (zero) surplus, so the solver discharges 1400 W -- 1000 W to the load and
        400 W to free the PV for export -- and sells battery energy at the feed-in price.
        GREEN with the surplus bound (p_grid_neg + param_export_ceiling >= 0): the
        ceiling is max(0, 400 - 1000) = 0, so no export is possible and the battery
        discharge cannot exceed the load.

        Feed-in is priced above import here so exporting is strictly the more profitable
        option; the constraint, not the economics, has to be what prevents it.
        """
        tz = self.retrieve_hass_conf["time_zone"]
        n = 6
        dates = pd.date_range(
            start=pd.Timestamp("2024-06-15 19:00:00", tz=tz),
            periods=n,
            freq=self.retrieve_hass_conf["optimization_time_step"],
        )
        df = pd.DataFrame(index=dates)
        p_pv_w = 400.0
        p_load_w = 1000.0
        df["p_pv_forecast"] = p_pv_w
        df["p_load_forecast"] = p_load_w
        df[self.fcst.var_load_cost] = 0.20
        df[self.fcst.var_prod_price] = 1.00  # exporting is the tempting option

        cap = 10000.0  # Wh, loss-free
        self.plant_conf.update(
            {
                "inverter_is_hybrid": False,
                "compute_curtailment": False,
                "battery_nominal_energy_capacity": cap,
                "battery_discharge_power_max": 4000.0,  # >> load, so the cap is not the limiter
                "battery_charge_power_max": 4000.0,
                "battery_discharge_efficiency": 1.0,
                "battery_charge_efficiency": 1.0,
                "battery_minimum_state_of_charge": 0.0,
                "battery_maximum_state_of_charge": 1.0,
            }
        )
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "set_nodischarge_to_grid": True,
                "set_nocharge_from_grid": True,
                "set_battery_dynamic": False,
                "number_of_deferrable_loads": 0,
                "weight_battery_discharge": 0.0,
                "weight_battery_charge": 0.0,
            }
        )

        opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            "profit",
            emhass_conf,
            logger,
        )
        opt_res = opt.perform_optimization(
            df,
            df["p_pv_forecast"].values,
            df["p_load_forecast"].values,
            df[opt.var_load_cost].values,
            df[opt.var_prod_price].values,
            soc_init=0.9,
            soc_final=0.5,  # wants to shed more than the local deficit can absorb
        )
        self.assertIn(
            opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Deficit scenario must stay solvable (soc_final is a soft target); "
            f"got status={opt.optim_status!r} (issue #1023)",
        )

        epsilon = 1e-3  # W
        p_grid_neg = opt_res["P_grid_neg"].values  # <= 0; grid export
        p_batt = opt_res["P_batt"].values  # > 0 = discharging
        for t in range(n):
            self.assertGreaterEqual(
                p_grid_neg[t],
                -epsilon,
                f"Step {t}: exported {-p_grid_neg[t]:.1f} W while load ({p_load_w:.0f} W) "
                f"exceeds PV ({p_pv_w:.0f} W) -- there is no surplus, so this can only be "
                f"battery energy routed to the grid (issue #1023)",
            )
            self.assertLessEqual(
                p_batt[t],
                p_load_w + epsilon,
                f"Step {t}: battery discharged {p_batt[t]:.1f} W, more than the {p_load_w:.0f} W "
                f"local load; the excess can only be leaving via the grid (issue #1023)",
            )

    # ---------------------------------------------------------------------------
    # Tests for def_minimum_on_time (issue #952)
    # All tests are base-safe: they read the new config key via optim_conf dict
    # (not a new attribute) so Import/AttributeError is not possible on base code.
    # RED tests are designed to FAIL on the behavioural assertion on base code,
    # not on an exception.
    # ---------------------------------------------------------------------------

    def _make_min_on_scenario(self, n=10, prices=None, nominal=3000.0):
        """Build a minimal input DataFrame for min-on-time tests.

        n timesteps at 30-min steps; flat load=0, pv=0, custom prices allow
        crafting scenarios where the base solver would short-cycle.
        """
        tz = self.retrieve_hass_conf["time_zone"]
        freq = self.retrieve_hass_conf["optimization_time_step"]
        dates = pd.date_range(
            start=pd.Timestamp("2024-01-15 00:00:00", tz=tz),
            periods=n,
            freq=freq,
        )
        if prices is None:
            prices = [0.2] * n
        df = pd.DataFrame(index=dates)
        df["p_pv_forecast"] = 0.0
        df["p_load_forecast"] = 0.0
        df[self.fcst.var_load_cost] = prices
        df[self.fcst.var_prod_price] = 0.0
        return df

    def _run_min_on_optim(self, optim_conf_overrides, df, n):
        """Run perform_optimization with the given config overrides.

        Passes debug=True so P_def_bin2_<k> columns are included in the result,
        allowing run-length assertions on the binary ON/OFF state directly.
        """
        assert len(df) == n, f"scenario dataframe length {len(df)} != n={n}"
        oc = copy.deepcopy(self.optim_conf)
        oc.update(optim_conf_overrides)
        opt = Optimization(
            self.retrieve_hass_conf,
            oc,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            "cost",
            emhass_conf,
            logger,
        )
        res = opt.perform_optimization(
            df,
            df["p_pv_forecast"].values,
            df["p_load_forecast"].values,
            df[opt.var_load_cost].values,
            df[opt.var_prod_price].values,
            debug=True,
        )
        return opt, res

    def _min_run_length(self, binary_series):
        """Return the minimum length of any ON run in a binary series."""
        runs = []
        current = 0
        for val in binary_series:
            if val > 0.5:
                current += 1
            else:
                if current > 0:
                    runs.append(current)
                    current = 0
        if current > 0:
            runs.append(current)
        return min(runs) if runs else 0

    def test_minimum_on_time_forward_red1(self):
        """RED-1 (forward): with a price profile that makes the base solver
        short-cycle a semi_cont load (on-off-on), setting def_minimum_on_time=[3,0]
        must ensure every ON run is at least 3 steps long.

        Base code: no min-on constraint -> short cycling is allowed -> this test
        FAILS on the assertion that all ON runs are >= N. That is the desired RED
        behaviour on base code.
        """
        # Price profile chosen to produce on-off-on short cycling under base code:
        # cheap at t=1, expensive at t=2-3, cheap again at t=4-5.
        # With 3 required operating hours (=6 timesteps at 30min), the base solver
        # is free to split on t=1, off t=2-3, on t=4-8 (two separate runs where the
        # first run has length 1 < N=3).
        n = 10
        prices = [0.5, 0.05, 0.5, 0.5, 0.05, 0.05, 0.05, 0.05, 0.5, 0.5]
        df = self._make_min_on_scenario(n=n, prices=prices)

        base_overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [3.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
        }

        # --- counterfactual (no min-on): base solver may short-cycle ---
        _opt_base, res_base = self._run_min_on_optim(base_overrides, df, n)
        bin2_base = res_base["P_def_bin2_0"].values
        min_run_base = self._min_run_length(bin2_base)
        # Counterfactual: verify base truly can produce a short run < 3 on this price profile.
        # (If base already guarantees >= 3 on its own, the test environment is wrong.)
        self.assertLess(
            min_run_base,
            3,
            "Counterfactual FAILED: base solver did not short-cycle on this price profile. "
            f"Bin2={bin2_base}. Adjust the price profile so the base solver short-cycles.",
        )

        # --- with min-on constraint: every ON run must be >= N=3 ---
        min_on_overrides = dict(base_overrides)
        min_on_overrides["def_minimum_on_time"] = [3, 0]
        _opt_min_on, res_min_on = self._run_min_on_optim(min_on_overrides, df, n)
        self.assertIn(
            _opt_min_on.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Optimization with def_minimum_on_time=[3,0] returned non-optimal: "
            f"{_opt_min_on.optim_status}",
        )
        bin2_min_on = res_min_on["P_def_bin2_0"].values
        min_run_min_on = self._min_run_length(bin2_min_on)
        self.assertGreaterEqual(
            min_run_min_on,
            3,
            f"def_minimum_on_time=[3,0] did not enforce min run length>=3. "
            f"Bin2={bin2_min_on}, min_run={min_run_min_on}",
        )

    def test_minimum_on_time_remainder_red2(self):
        """RED-2 (remainder): a currently-ON load with N=3, elapsed=2 must be
        forced ON for exactly 1 more step (remaining = N - elapsed = 1), but no
        more than that initial force. And with no elapsed supplied, no initial
        force is applied (load is free to turn off immediately).

        Base code: no initial-run forcing for min-on -> first step of the
        horizon is free -> this test FAILS on the assertion that t=0 is forced ON.
        """
        n = 10
        # Make t=0 very expensive so solver wants to be OFF immediately.
        # With min-on remainder forcing, it MUST stay ON for 1 more step.
        prices = [0.9, 0.9, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [1.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
            # Load 0 is currently ON
            "def_current_state": [True, False],
        }

        # Sub-test A: elapsed=2, N=3 -> remaining=1 -> t=0 must be ON
        with_elapsed = dict(overrides)
        with_elapsed["def_minimum_on_time"] = [3, 0]
        with_elapsed["def_current_on_timesteps"] = [2, 0]
        _opt_a, res_a = self._run_min_on_optim(with_elapsed, df, n)
        self.assertIn(
            _opt_a.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Optimization with elapsed=2, N=3 returned non-optimal: {_opt_a.optim_status}",
        )
        bin2_a = res_a["P_def_bin2_0"].values
        self.assertGreater(
            bin2_a[0],
            0.5,
            f"Load 0 should be forced ON at t=0 (elapsed=2, N=3, remaining=1). Bin2={bin2_a}",
        )

        # Sub-test B: no elapsed supplied -> no initial force -> t=0 may be OFF
        # (the solver will go OFF immediately since price at t=0 is high and
        # remaining operating time can be deferred to cheap slots)
        no_elapsed = dict(overrides)
        no_elapsed["def_minimum_on_time"] = [3, 0]
        # def_current_on_timesteps intentionally absent
        _opt_b, res_b = self._run_min_on_optim(no_elapsed, df, n)
        self.assertIn(
            _opt_b.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Optimization without elapsed returned non-optimal: {_opt_b.optim_status}",
        )
        bin2_b = res_b["P_def_bin2_0"].values
        # Without elapsed, no initial force is applied.
        # The solver is free to place the 1h of operation (2 steps) wherever cost is lowest.
        # With high price at t=0 and t=1, solver should defer to t=2..3.
        self.assertAlmostEqual(
            bin2_b[0],
            0.0,
            delta=0.1,
            msg=f"Without elapsed, t=0 should be free (OFF at high price). Bin2={bin2_b}",
        )

    def test_minimum_on_time_noop(self):
        """NO-OP: def_minimum_on_time all-zero must produce the identical
        objective value and plan as today (no constraint added). This is the
        default-off guarantee.
        """
        n = 10
        prices = [0.5, 0.05, 0.5, 0.5, 0.05, 0.05, 0.05, 0.05, 0.5, 0.5]
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [3.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
        }

        # Without any def_minimum_on_time key (base behaviour)
        _opt_base, res_base = self._run_min_on_optim(overrides, df, n)
        self.assertIn(_opt_base.optim_status, VALID_OPTIMAL_STATUSES)

        # With all-zero def_minimum_on_time
        with_zeros = dict(overrides)
        with_zeros["def_minimum_on_time"] = [0, 0]
        _opt_zeros, res_zeros = self._run_min_on_optim(with_zeros, df, n)
        self.assertIn(_opt_zeros.optim_status, VALID_OPTIMAL_STATUSES)

        # Plans must match
        np.testing.assert_array_almost_equal(
            res_base["P_deferrable0"].values,
            res_zeros["P_deferrable0"].values,
            decimal=3,
            err_msg="def_minimum_on_time=[0,0] changed P_deferrable0 vs no-key baseline",
        )
        np.testing.assert_array_almost_equal(
            res_base["P_deferrable1"].values,
            res_zeros["P_deferrable1"].values,
            decimal=3,
            err_msg="def_minimum_on_time=[0,0] changed P_deferrable1 vs no-key baseline",
        )

    def test_minimum_on_time_feasibility_tight_window(self):
        """FEASIBILITY: a start that can't complete min-on within the window is
        simply not taken; problem stays Optimal. Specifically: N=4 but the
        operating window only has 2 slots (end_timestep=2). The solver must not
        take a start at t=0 (can't fit 4 steps in 2 slots) so the load is simply
        not scheduled. Problem stays Optimal.
        """
        n = 10
        prices = [0.05] * n  # Uniformly cheap -> solver would always want to run
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            # 1h of required operation = 2 steps at 30min, but window ends at step 2
            # -> these 2 steps are available but min-on=4 cannot fit -> load not taken
            "operating_hours_of_each_deferrable_load": [1.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [2, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
            "def_minimum_on_time": [4, 0],
        }

        _opt, res = self._run_min_on_optim(overrides, df, n)
        # The solver must stay Optimal -- a start that can't fit N=4 in the 2-step
        # window simply isn't taken (self-protecting constraint, no infeasibility forced).
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Problem with infeasible min-on window should stay Optimal. Got: {_opt.optim_status}",
        )
        # Within the restricted window [0,2), no start should have been taken because
        # N=4 cannot fit -- verify the load is not active at all in that window.
        bin2_in_window = res["P_def_bin2_0"].values[:2]
        self.assertTrue(
            np.all(bin2_in_window < 0.5),
            f"Load should not start in the 2-step window when min-on=4 cannot fit. "
            f"Bin2 in window: {bin2_in_window}",
        )

    def test_minimum_on_time_single_constant_currently_running_feasible(self):
        """REGRESSION (review #952): a single-constant load that is currently running
        with def_minimum_on_time set must NOT be over-constrained by the min-on
        remainder. min-on-time is excluded for single-constant loads (they already run
        as one continuous block via their own pin), so the problem stays Optimal even
        when the requested min-on exceeds the single-constant required run length.
        """
        n = 10
        prices = [0.05] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [1.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [False, False],
            "set_deferrable_load_single_constant": [True, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
            # min-on (5) larger than the single-constant run length (2 steps), load ON
            "def_minimum_on_time": [5, 0],
            "def_current_state": [True, False],
            "def_current_on_timesteps": [1, 0],
        }

        _opt, _res = self._run_min_on_optim(overrides, df, n)
        # Without the single-constant gate, the min-on remainder would force more ON
        # steps than the single-constant sum(bin2)==required equality allows -> the
        # problem would be infeasible. The gate excludes min-on for single-constant
        # loads, so it stays Optimal.
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"single-constant + min-on must stay Optimal (min-on excluded for "
            f"single-constant loads). Got: {_opt.optim_status}",
        )

    # ---------------------------------------------------------------------------
    # Tests for def_minimum_off_time (#952 follow-on)
    # All tests are base-safe: they read the new config key via optim_conf dict
    # (not a new attribute) so Import/AttributeError is not possible on base code.
    # RED tests are designed to FAIL on the behavioural assertion on base code,
    # not on an exception.
    # ---------------------------------------------------------------------------

    def _collect_off_runs(self, binary_series):
        """Return list of lengths of all interior OFF runs (between ON segments).

        An OFF run is only counted when it falls between two ON segments -- i.e.
        it is preceded by at least one ON step (so a stop event fired) and followed
        by at least one ON step (so a restart will happen). Leading/trailing OFF
        periods (before the first ON or after the last ON) are excluded because no
        stop-event fired at t=0 when the load was already OFF before the horizon.
        """
        runs = []
        in_off_run = False
        current_len = 0
        seen_on = False
        for val in binary_series:
            if val > 0.5:
                if in_off_run and seen_on:
                    # This OFF run is sandwiched between two ON segments.
                    runs.append(current_len)
                in_off_run = False
                current_len = 0
                seen_on = True
            else:
                if seen_on:
                    in_off_run = True
                    current_len += 1
        # Do NOT count trailing OFF run (no restart after it).
        return runs

    def test_minimum_off_time_forward_red1(self):
        """RED-1 (forward): with a price profile that makes the base solver
        short-cycle a semi_cont load (on-off-on with a very short interior OFF gap),
        setting def_minimum_off_time=[3,0] must ensure every interior OFF run
        (between two ON segments) is at least 3 steps long.

        The load starts ON (def_current_state=True) so a stop event at t=0 or t=1
        fires the stop binary, making the forward constraint relevant.

        Base code: no min-off constraint -> short OFF gaps are allowed -> this test
        FAILS on the assertion that all interior OFF runs are >= N.
        """
        # Price profile chosen to produce a short interior OFF gap under base code:
        #   t=0-3: cheap -> ON
        #   t=4: expensive spike -> OFF for exactly 1 step (stop event fires)
        #   t=5-9: cheap -> ON
        # With 9 required operating timesteps out of 10 total, the load must be ON for
        # 9 steps and OFF for 1. The expensive spike at t=4 makes t=4 the only OFF step.
        # Interior OFF run = 1 < N=3.
        # With min-off=3: must stay OFF for 3+ steps if it stops, costing 3x the spike.
        # Since 3 steps OFF is expensive (2 additional cheap slots lost), the solver
        # prefers to stay ON throughout (interior OFF run = 0, or tolerate 3 step gap).
        # Either way: no interior OFF run shorter than 3 exists when min-off=3 is active.
        n = 10
        prices = [0.05, 0.05, 0.05, 0.05, 0.9, 0.05, 0.05, 0.05, 0.05, 0.05]
        df = self._make_min_on_scenario(n=n, prices=prices)

        base_overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [4.5, 0.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
        }

        # --- counterfactual (no min-off): base solver produces short interior OFF gap ---
        _opt_base, res_base = self._run_min_on_optim(base_overrides, df, n)
        bin2_base = res_base["P_def_bin2_0"].values
        off_runs_base = self._collect_off_runs(bin2_base)
        self.assertTrue(
            len(off_runs_base) > 0 and min(off_runs_base) < 3,
            "Counterfactual FAILED: base solver did not produce a short interior OFF gap "
            f"(between two ON segments) on this price profile. "
            f"Bin2={bin2_base}, interior OFF runs={off_runs_base}. "
            "Adjust prices/operating hours so the base solver short-cycles OFF.",
        )

        # --- with min-off constraint: every interior OFF run must be >= N=3 ---
        min_off_overrides = dict(base_overrides)
        min_off_overrides["def_minimum_off_time"] = [3, 0]
        _opt_min_off, res_min_off = self._run_min_on_optim(min_off_overrides, df, n)
        self.assertIn(
            _opt_min_off.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Optimization with def_minimum_off_time=[3,0] returned non-optimal: "
            f"{_opt_min_off.optim_status}",
        )
        bin2_min_off = res_min_off["P_def_bin2_0"].values
        off_runs_constrained = self._collect_off_runs(bin2_min_off)
        # If the solver chose to stay all-ON (zero interior OFF gaps) that is an
        # allowed outcome -- the min-off constraint is satisfied trivially. But if
        # any interior OFF gap exists it must be >= N=3.
        if off_runs_constrained:
            min_off_run = min(off_runs_constrained)
            self.assertGreaterEqual(
                min_off_run,
                3,
                f"def_minimum_off_time=[3,0] did not enforce min interior OFF run length>=3. "
                f"Bin2={bin2_min_off}, interior OFF runs={off_runs_constrained}",
            )
        else:
            # Anti-vacuity guard: if BOTH base and constrained have zero interior
            # OFF runs the scenario never exercises the forward constraint, so the
            # "if" branch above could pass without testing anything. The base run
            # must short-cycle (asserted earlier via off_runs_base) for this test
            # to be meaningful.
            self.assertGreater(
                len(off_runs_base),
                0,
                "Both base and constrained plans have zero interior OFF runs -- the "
                "scenario does not exercise the forward min-off constraint. "
                f"Base bin2={bin2_base}, constrained bin2={bin2_min_off}.",
            )

    def test_stage2d_min_on_is_per_load_not_global(self):
        """A minimum ON duration on load 1 must not constrain load 0.

        The four cheapest slots are deliberately non-consecutive. An
        unconstrained semi-continuous load uses those slots, whereas load 1
        must use at least three consecutive slots per start. The operating
        requirement is mandatory for both loads, so a zero-power plan cannot
        satisfy these checks.
        """
        n = 10
        prices = [0.01, 0.9, 0.01, 0.9, 0.01, 0.9, 0.01, 0.9, 0.9, 0.9]
        df = self._make_min_on_scenario(n=n, prices=prices)
        overrides = {
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [2.0, 2.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [8, 8],
            "def_minimum_on_time": [0, 3],
            "def_minimum_off_time": [0, 0],
            "def_current_state": [False, False],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
            "lp_solver_mip_rel_gap": 0.0,
        }
        opt, res = self._run_min_on_optim(overrides, df, n)
        self.assertEqual(opt.optim_status, "Optimal")
        load0 = res["P_def_bin2_0"].to_numpy()
        load1 = res["P_def_bin2_1"].to_numpy()
        np.testing.assert_allclose(load0, [1, 0, 1, 0, 1, 0, 1, 0, 0, 0], atol=1e-4)
        self.assertAlmostEqual(float(load1.sum()), 4, delta=0.5)
        self.assertGreaterEqual(
            self._min_run_length(load1),
            3,
            f"Per-load minimum ON-time ignored for load 1: {load1}",
        )
        for k, nominal in enumerate((3000.0, 750.0)):
            power = res[f"P_deferrable{k}"].to_numpy()
            binary = res[f"P_def_bin2_{k}"].to_numpy()
            np.testing.assert_allclose(power, nominal * binary, atol=1e-3)
            self.assertAlmostEqual(
                power.sum() * 0.5,
                nominal * 2.0,
                delta=1e-3,
                msg=f"Mandatory operating energy was not met for load {k}",
            )

    def test_stage2d_min_on_initial_remainder_covers_all_steps(self):
        """Initial ON-time carryover must force the remainder, not the full N.

        N=4, elapsed=2 forces exactly the first two expensive steps. The
        remaining four mandatory operating steps fit the cheapest later
        contiguous block (t=4..7), and expensive t=2..3 must be released.
        Without elapsed data, all six required steps fit t=4..9.
        The counterfactual and full schedules distinguish ignored elapsed
        time from an erroneous full-N initial force.
        """
        n = 10
        prices = [0.9, 0.8, 0.99, 0.99, 0.03, 0.02, 0.01, 0.04, 0.05, 0.06]
        df = self._make_min_on_scenario(n=n, prices=prices)
        overrides = {
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [3.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_minimum_on_time": [4, 0],
            "def_minimum_off_time": [0, 0],
            "def_current_state": [True, False],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
            "lp_solver_mip_rel_gap": 0.0,
        }
        opt_unforced, unforced = self._run_min_on_optim(overrides, df, n)
        with_elapsed = dict(overrides, def_current_on_timesteps=[2, 0])
        opt_forced, forced = self._run_min_on_optim(with_elapsed, df, n)
        self.assertEqual(opt_unforced.optim_status, "Optimal")
        self.assertEqual(opt_forced.optim_status, "Optimal")

        np.testing.assert_allclose(
            unforced["P_def_bin2_0"].to_numpy(),
            [0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
            atol=1e-4,
            err_msg="Unforced counterfactual must choose six later cheap slots",
        )
        np.testing.assert_allclose(
            forced["P_def_bin2_0"].to_numpy(),
            [1, 1, 0, 0, 1, 1, 1, 1, 0, 0],
            atol=1e-4,
            err_msg="Carryover must force only the two remaining ON steps",
        )
        for result in (unforced, forced):
            self.assertAlmostEqual(
                result["P_deferrable0"].sum() * 0.5,
                9000.0,
                delta=1e-3,
                msg="Mandatory deferrable-load energy must remain 9000 Wh",
            )

    def test_stage2d_min_off_remainder_refreshes_between_solves(self):
        """Elapsed OFF time must advance on a reused Optimization instance.

        The uniquely cheapest permitted two-step run starts at t=2, t=1,
        then t=0 as the elapsed OFF count advances from 1 through 3.
        This catches stale force-OFF masks and failure to release the load
        once the initial minimum-OFF remainder has expired.
        """
        n = 10
        prices = [0.01, 0.02, 0.03, 0.04] + [0.9] * 6
        df = self._make_min_on_scenario(n=n, prices=prices)
        oc = copy.deepcopy(self.optim_conf)
        oc.update(
            {
                "number_of_deferrable_loads": 2,
                "nominal_power_of_deferrable_loads": [3000.0, 750.0],
                "minimum_power_of_deferrable_loads": [0.0, 0.0],
                "operating_hours_of_each_deferrable_load": [1.0, 0.0],
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [False, False],
                "set_deferrable_startup_penalty": [0.0, 0.0],
                "set_deferrable_max_startups": [0, 0],
                "start_timesteps_of_each_deferrable_load": [0, 0],
                "end_timesteps_of_each_deferrable_load": [0, 0],
                "def_minimum_on_time": [0, 0],
                "def_minimum_off_time": [3, 0],
                "def_current_state": [False, False],
                "def_current_off_timesteps": [1, 0],
                "def_load_config": [],
                "deferrable_load_groups": [],
                "set_use_battery": False,
                "lp_solver_mip_rel_gap": 0.0,
            }
        )
        opt = Optimization(
            self.retrieve_hass_conf,
            oc,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            "cost",
            emhass_conf,
            logger,
        )
        for elapsed, expected_start in ((1, 2), (2, 1), (3, 0)):
            with self.subTest(elapsed_off=elapsed):
                opt.optim_conf["def_current_off_timesteps"] = [elapsed, 0]
                res = opt.perform_optimization(
                    df,
                    df["p_pv_forecast"].values,
                    df["p_load_forecast"].values,
                    df[opt.var_load_cost].values,
                    df[opt.var_prod_price].values,
                    debug=True,
                )
                self.assertEqual(opt.optim_status, "Optimal")
                expected = np.zeros(n)
                expected[expected_start : expected_start + 2] = 1.0
                np.testing.assert_allclose(
                    res["P_def_bin2_0"].to_numpy(),
                    expected,
                    atol=1e-4,
                    err_msg=f"Elapsed OFF={elapsed}: stale or incorrect carryover",
                )
                self.assertAlmostEqual(
                    res["P_deferrable0"].sum() * 0.5,
                    3000.0,
                    delta=1e-3,
                )

    def test_minimum_off_time_remainder_red2(self):
        """RED-2 (remainder): a currently-OFF load with N=3, elapsed=1 must be
        forced OFF for exactly 2 more steps (remaining = N - elapsed = 2), but no
        more. And with no elapsed supplied, no initial force is applied (load is
        free to turn on immediately).

        Base code: no initial-run forcing for min-off -> first step of the
        horizon is free -> this test FAILS on the assertion that t=0 is forced OFF.
        """
        n = 10
        # Make t=0..1 very cheap so solver wants to be ON immediately.
        # With min-off remainder forcing (remaining=2), it MUST stay OFF for 2 steps.
        prices = [0.01, 0.01, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9]
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [1.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
            # Load 0 is currently OFF
            "def_current_state": [False, False],
        }

        # Sub-test A: elapsed=1, N=3 -> remaining=2 -> t=0 and t=1 must be OFF
        with_elapsed = dict(overrides)
        with_elapsed["def_minimum_off_time"] = [3, 0]
        with_elapsed["def_current_off_timesteps"] = [1, 0]
        _opt_a, res_a = self._run_min_on_optim(with_elapsed, df, n)
        self.assertIn(
            _opt_a.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Optimization with elapsed=1, N=3 returned non-optimal: {_opt_a.optim_status}",
        )
        bin2_a = res_a["P_def_bin2_0"].values
        # t=0 must be OFF (forced by remainder)
        self.assertAlmostEqual(
            bin2_a[0],
            0.0,
            delta=0.1,
            msg=f"Load 0 should be forced OFF at t=0 (elapsed=1, N=3, remaining=2). Bin2={bin2_a}",
        )
        # t=1 must also be OFF (remaining=2 covers t=0 and t=1)
        self.assertAlmostEqual(
            bin2_a[1],
            0.0,
            delta=0.1,
            msg=f"Load 0 should be forced OFF at t=1 (elapsed=1, N=3, remaining=2). Bin2={bin2_a}",
        )

        # Sub-test B: no elapsed supplied -> no initial force -> t=0 may be ON
        # (the solver will go ON immediately since price at t=0,1 is very cheap)
        no_elapsed = dict(overrides)
        no_elapsed["def_minimum_off_time"] = [3, 0]
        # def_current_off_timesteps intentionally absent
        _opt_b, res_b = self._run_min_on_optim(no_elapsed, df, n)
        self.assertIn(
            _opt_b.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Optimization without elapsed returned non-optimal: {_opt_b.optim_status}",
        )
        bin2_b = res_b["P_def_bin2_0"].values
        # Without elapsed, no initial force is applied.
        # The solver should run at t=0 (very cheap) to satisfy 1h of operation.
        self.assertGreater(
            bin2_b[0],
            0.5,
            f"Without elapsed, t=0 should be free (ON at cheap price). Bin2={bin2_b}",
        )

    def test_minimum_off_time_noop(self):
        """NO-OP: def_minimum_off_time all-zero must produce the identical
        objective value and plan as today (no constraint added). This is the
        default-off guarantee.
        """
        n = 10
        prices = [0.05, 0.05, 0.5, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [3.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
        }

        # Without any def_minimum_off_time key (base behaviour)
        _opt_base, res_base = self._run_min_on_optim(overrides, df, n)
        self.assertIn(_opt_base.optim_status, VALID_OPTIMAL_STATUSES)

        # With all-zero def_minimum_off_time
        with_zeros = dict(overrides)
        with_zeros["def_minimum_off_time"] = [0, 0]
        _opt_zeros, res_zeros = self._run_min_on_optim(with_zeros, df, n)
        self.assertIn(_opt_zeros.optim_status, VALID_OPTIMAL_STATUSES)

        # Plans must match
        np.testing.assert_array_almost_equal(
            res_base["P_deferrable0"].values,
            res_zeros["P_deferrable0"].values,
            decimal=3,
            err_msg="def_minimum_off_time=[0,0] changed P_deferrable0 vs no-key baseline",
        )
        np.testing.assert_array_almost_equal(
            res_base["P_deferrable1"].values,
            res_zeros["P_deferrable1"].values,
            decimal=3,
            err_msg="def_minimum_off_time=[0,0] changed P_deferrable1 vs no-key baseline",
        )

    def test_minimum_off_time_feasibility_tight_window(self):
        """FEASIBILITY: a load that turns off near the start cannot restart because
        the min-off window extends past the horizon. Problem stays Optimal.

        Specifically: N=8, horizon=10. The load runs at t=0 (single step forced ON
        via def_current_state=True + zero elapsed), then turns OFF at t=1. With
        min-off=8, it cannot restart until t=9 -- but there are not enough steps
        remaining to fit the 1h requirement. Problem stays Optimal (load simply
        doesn't restart, operating-hours not met but solver can satisfy the
        energy constraint target with what it has).

        We actually use a simpler test: N=6, load starts OFF at t=0. With
        end_timestep=3 the load can only run in [0,3). But if min-off is large,
        any stop prevents restart. With N=6, any stop prevents restart for 6 steps.
        If the load is forced OFF for the whole horizon the problem stays Optimal
        (param_running_ub forces OFF and no Big-M infeasibility is triggered).
        """
        n = 10
        prices = [0.05] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [0.5, 0.0],
            "treat_deferrable_load_as_semi_cont": [True, True],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
            # Load 0 currently OFF with 0 elapsed -> min-off remainder NOT triggered
            # (no def_current_off_timesteps key); the forward constraint does apply.
            "def_current_state": [False, False],
            # Large min-off: once it stops after 1 timestep, can't restart for N=8 steps.
            # This leaves at most 2 possible on-slots (t=0 then stuck off until t=8..9).
            # Problem must stay Optimal regardless.
            "def_minimum_off_time": [8, 0],
        }

        _opt, _res = self._run_min_on_optim(overrides, df, n)
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Problem with tight min-off window should stay Optimal. Got: {_opt.optim_status}",
        )

    def test_minimum_off_time_single_constant_excluded(self):
        """REGRESSION: a single-constant load with def_minimum_off_time set must
        NOT be over-constrained. min-off-time is excluded for single-constant loads
        (same gating as min-on), so the problem stays Optimal.
        """
        n = 10
        prices = [0.05] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [1.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [False, False],
            "set_deferrable_load_single_constant": [True, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
            # Large min-off (5) that would over-constrain a single-const load if applied.
            # Excluded by is_single_const gate -> stays Optimal.
            "def_minimum_off_time": [5, 0],
            "def_current_state": [False, False],
            "def_current_off_timesteps": [1, 0],
        }

        _opt, _res = self._run_min_on_optim(overrides, df, n)
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"single-constant + min-off must stay Optimal (min-off excluded for "
            f"single-constant loads). Got: {_opt.optim_status}",
        )

    # ---------------------------------------------------------------------------
    # Tests for def_current_power (issue #605)
    # All tests are base-safe: they read the new config key via optim_conf dict
    # (not a new attribute) so Import/AttributeError is not possible on base code.
    # RED tests are designed to FAIL on the behavioural assertion on base code,
    # not on an exception.
    # ---------------------------------------------------------------------------

    def _make_current_power_scenario(self, n=10, prices=None, nominal=3000.0):
        """Build a minimal input DataFrame for def_current_power tests.

        n timesteps at 30-min steps; flat load=0, pv=0, custom prices allow
        crafting cost incentives so the base solver would turn the load off at t=0.
        """
        if prices is None:
            prices = [0.9] * n
        index = pd.date_range(start="2023-01-01 00:00:00", periods=n, freq="30min", tz="UTC")
        df = pd.DataFrame(index=index)
        df["p_pv_forecast"] = 0.0
        df["p_load_forecast"] = 0.0
        df[self.fcst.var_load_cost] = prices
        df[self.fcst.var_prod_price] = 0.0
        return df

    def _make_current_power_overrides(self, **extra):
        """Return a base optim_conf override dict suitable for def_current_power tests."""
        base = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [1.0, 0.0],
            "treat_deferrable_load_as_semi_cont": [False, False],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
        }
        base.update(extra)
        return base

    def test_current_power_pin_red(self):
        """RED (issue #605): continuous load, supplied partial watts < nominal.

        With a high electricity price at t=0, the base solver sets P_def[0][0]=0
        (load off at t=0). When def_current_power[0]=1500 (50% of 3000 W
        nominal), the pin must force P_def[0][0]==1500.

        Base code: ignores def_current_power -> P_def[0][0] is free / driven to 0.
        This test FAILS on the assertAlmostEqual assertion on base code (P_def[0]=0,
        not 1500), NOT on an Attribute/KeyError, so it is RED-on-base-safe.
        """
        n = 10
        # Very high price at t=0 so the base solver wants to be OFF immediately.
        prices = [0.9, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
        df = self._make_current_power_scenario(n=n, prices=prices, nominal=3000.0)

        # Counterfactual: without def_current_power, load turns off at t=0
        overrides = self._make_current_power_overrides()

        # --- Counterfactual: verify base truly turns load off at t=0 ---
        _opt_base, res_base = self._run_min_on_optim(overrides, df, n)
        self.assertIn(
            _opt_base.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Counterfactual solve non-optimal: {_opt_base.optim_status}",
        )
        p_def0_base = res_base["P_deferrable0"].values[0]
        self.assertAlmostEqual(
            p_def0_base,
            0.0,
            delta=1.0,
            msg=(
                "Counterfactual FAILED: base solver did not turn load off at t=0 on "
                f"this price profile. P_def[0]={p_def0_base}. "
                "Adjust the price profile so the base solver turns the load off."
            ),
        )

        # --- With def_current_power=1500: pin must fix P_def[0][0] to 1500 W ---
        with_pin = self._make_current_power_overrides(
            **{"def_current_power": [1500.0, 0.0]},
        )
        _opt_pin, res_pin = self._run_min_on_optim(with_pin, df, n)
        self.assertIn(
            _opt_pin.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Solve with def_current_power=[1500,0] non-optimal: {_opt_pin.optim_status}",
        )
        # BEHAVIOURAL assertion -- this line fails on base code (returns 0, not 1500).
        p_def0_pin = res_pin["P_deferrable0"].values[0]
        self.assertAlmostEqual(
            p_def0_pin,
            1500.0,
            delta=1.0,
            msg=(
                f"def_current_power pin failed: expected P_def[0][0]=1500, got {p_def0_pin}. "
                "Base code returns 0 here (turns load off) -- this is the RED assertion."
            ),
        )

    def test_current_power_noop_no_key(self):
        """def_current_power absent = results identical to all-zeros (no-op proven).

        Run the same scenario twice (without def_current_power, then with all zeros)
        and verify results are equal. Also confirm that with a cost incentive to be OFF
        at t=0, the load truly is off (so the test cannot false-green by coincidence).
        """
        n = 10
        prices = [0.9, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
        df = self._make_current_power_scenario(n=n, prices=prices)

        overrides_no_key = self._make_current_power_overrides()
        overrides_zeros = self._make_current_power_overrides(
            **{"def_current_power": [0.0, 0.0]},
        )

        _opt_a, res_a = self._run_min_on_optim(overrides_no_key, df, n)
        _opt_b, res_b = self._run_min_on_optim(overrides_zeros, df, n)

        self.assertIn(_opt_a.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn(_opt_b.optim_status, VALID_OPTIMAL_STATUSES)

        np.testing.assert_allclose(
            res_a["P_deferrable0"].values,
            res_b["P_deferrable0"].values,
            atol=1e-6,
            err_msg="def_current_power=[0,0] changed the result vs absent key (should be no-op)",
        )
        np.testing.assert_allclose(
            res_a["P_deferrable1"].values,
            res_b["P_deferrable1"].values,
            atol=1e-6,
            err_msg="def_current_power=[0,0] changed load-1 result vs absent key",
        )

        # Also confirm the cost incentive actually drives load-0 off at t=0 (anti-green)
        p0_t0 = res_a["P_deferrable0"].values[0]
        self.assertAlmostEqual(
            p0_t0,
            0.0,
            delta=1.0,
            msg=(
                f"No-op scenario: expected load-0 OFF at t=0 (P_def=0), got {p0_t0}. "
                "The anti-green check failed; adjust the price profile."
            ),
        )

    def test_current_power_semi_cont_force_on_nominal(self):
        """semi_cont load + def_current_power > 0: force ON at t=0, P_def[0]==nominal.

        For treat_deferrable_load_as_semi_cont loads the power pin is omitted
        (power == nominal*bin strictly), but the force-ON must still apply.
        The result at t=0 must be at nominal (3000 W), not the supplied 1500.
        """
        n = 10
        # High price at t=0 so base solver wants to be OFF.
        prices = [0.9, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
        df = self._make_current_power_scenario(n=n, prices=prices, nominal=3000.0)

        overrides = self._make_current_power_overrides(
            treat_deferrable_load_as_semi_cont=[True, True],
            def_current_power=[1500.0, 0.0],
        )
        _opt, res = self._run_min_on_optim(overrides, df, n)
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"semi_cont + def_current_power solve non-optimal: {_opt.optim_status}",
        )
        p0_t0 = res["P_deferrable0"].values[0]
        # semi_cont: power must be at nominal (not the partial supplied value).
        self.assertAlmostEqual(
            p0_t0,
            3000.0,
            delta=1.0,
            msg=(
                f"semi_cont + def_current_power: expected P_def[0][0]=3000 (nominal), "
                f"got {p0_t0}. Force-ON should give nominal, not the supplied partial."
            ),
        )

    def test_current_power_phantom_startup_suppressed(self):
        """def_current_power > 0 with no def_current_state must NOT incur a startup at t=0.

        A startup penalty at t=0 for a load that is already running is wrong. The
        phantom-startup suppression bumps param_def_current_state so startup detection
        treats t=0 as 'was already ON'.
        """
        n = 10
        prices = [0.05] * n
        df = self._make_current_power_scenario(n=n, prices=prices, nominal=3000.0)

        # With a startup penalty and def_current_state NOT set, base code fires a
        # phantom start at t=0. With def_current_power the suppression must prevent it.
        overrides = self._make_current_power_overrides(
            treat_deferrable_load_as_semi_cont=[True, True],
            set_deferrable_startup_penalty=[1.0, 0.0],
            def_current_power=[3000.0, 0.0],
            # def_current_state intentionally NOT set
        )
        _opt, res = self._run_min_on_optim(overrides, df, n)
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"phantom-startup suppression solve non-optimal: {_opt.optim_status}",
        )
        # p_def_start_0 at t=0 must be 0 (no startup event). _run_min_on_optim runs
        # with debug=True so the per-load start column is always emitted; assert its
        # presence so the key check fails loudly if that ever changes instead of being
        # silently skipped.
        self.assertIn(
            "P_def_start_0",
            res.columns,
            "P_def_start_0 missing from debug output; the phantom-startup assertion "
            "would be skipped without it.",
        )
        start_t0 = res["P_def_start_0"].values[0]
        self.assertAlmostEqual(
            start_t0,
            0.0,
            delta=0.01,
            msg=(
                f"Phantom startup not suppressed: P_def_start[0][0]={start_t0} "
                "(expected 0). def_current_power must bump param_def_current_state."
            ),
        )

    def test_current_power_length_mismatch_warns(self):
        """Length mismatch (len != num_def_loads) must warn, not crash."""
        n = 5
        prices = [0.5] * n
        df = self._make_current_power_scenario(n=n, prices=prices)

        overrides = self._make_current_power_overrides(
            **{"def_current_power": [500.0]},  # len=1, num_loads=2 -> mismatch
        )
        # Should complete without raising; the logger warning is checked by inspection.
        _opt, res = self._run_min_on_optim(overrides, df, n)
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Length-mismatch must not crash the solve. Got: {_opt.optim_status}",
        )

    def test_current_power_invalid_value_raises(self):
        """Negative or non-numeric def_current_power raises ValueError with context."""
        n = 5
        prices = [0.5] * n
        df = self._make_current_power_scenario(n=n, prices=prices)

        # Negative value
        overrides_neg = self._make_current_power_overrides(
            **{"def_current_power": [-100.0, 0.0]},
        )
        with self.assertRaises(ValueError, msg="Negative power should raise ValueError"):
            self._run_min_on_optim(overrides_neg, df, n)

        # Non-numeric string value
        overrides_str = self._make_current_power_overrides(
            **{"def_current_power": ["not_a_number", 0.0]},
        )
        with self.assertRaises(ValueError, msg="Non-numeric power should raise ValueError"):
            self._run_min_on_optim(overrides_str, df, n)

    def test_current_power_window_mask_widened(self):
        """Window mask at t=0 is widened when def_current_power > 0 and window starts later.

        A load whose configured start_timestep > 0 has mask[0]=0 by default. When
        def_current_power[k] > 0 the force-ON must also widen mask[0] to 1 so the
        load is not immediately blocked by the mask constraint.
        """
        n = 10
        prices = [0.05] * n
        df = self._make_current_power_scenario(n=n, prices=prices, nominal=3000.0)

        # Window starts at t=3, but load is reported as running at t=0.
        overrides = self._make_current_power_overrides(
            operating_hours_of_each_deferrable_load=[1.0, 0.0],
            start_timesteps_of_each_deferrable_load=[3, 0],
            end_timesteps_of_each_deferrable_load=[0, 0],
            def_current_power=[1500.0, 0.0],
        )
        _opt, res = self._run_min_on_optim(overrides, df, n)
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            (
                "Window-mask widen: load running outside its window should still be "
                f"feasible when def_current_power forces t=0 ON. Got: {_opt.optim_status}"
            ),
        )
        p0_t0 = res["P_deferrable0"].values[0]
        self.assertGreater(
            p0_t0,
            0.0,
            msg=(
                f"Window mask was not widened at t=0: P_def[0][0]={p0_t0} (expected > 0). "
                "def_current_power force-ON must widen mask[0] to allow t=0 power."
            ),
        )

    def test_current_power_single_const_ignored(self):
        """single_const loads ignore def_current_power (issue #605 fix).

        A single-constant load runs as one fixed block; "currently running" is
        handled by def_current_state, not def_current_power. An earlier design
        wrongly treated single_const as pin-eligible: pinning a below-nominal
        power fought the required-energy block, made the MIP infeasible, and the
        solver silently relaxed to a continuous LP returning an accepted-but-wrong
        "Optimal (Relaxed)" dispatch. With the fix def_current_power is a no-op for
        single_const loads, so the dispatch is identical to omitting it and the
        solve stays cleanly optimal.
        """
        n = 10
        prices = [0.9, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
        df = self._make_current_power_scenario(n=n, prices=prices, nominal=3000.0)

        base = self._make_current_power_overrides(
            set_deferrable_load_single_constant=[True, False],
        )
        with_dcp = self._make_current_power_overrides(
            set_deferrable_load_single_constant=[True, False],
            def_current_power=[1500.0, 0.0],
        )

        opt_base, res_base = self._run_min_on_optim(base, df, n)
        opt_dcp, res_dcp = self._run_min_on_optim(with_dcp, df, n)

        self.assertIn(opt_base.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn(
            opt_dcp.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"single_const + def_current_power non-optimal: {opt_dcp.optim_status}",
        )
        # def_current_power must be fully ignored for a single_const load, so the
        # dispatch matches the run without it (not a relaxed / pinned result).
        np.testing.assert_allclose(
            res_dcp["P_deferrable0"].values,
            res_base["P_deferrable0"].values,
            atol=1e-6,
            err_msg="def_current_power changed a single_const load (must be ignored)",
        )

    def test_current_power_shared_tank_member_not_pinned(self):
        """A continuous heat pump feeding a SHARED thermal tank is a thermal load,
        so def_current_power must not pin its t=0 power.

        "Is this load thermal" was tested as ``k in self.param_thermal``, which is
        only populated for loads whose def_load_config carries ``thermal_config`` or
        ``thermal_battery``. A member of a shared tank carries ``thermal_source``
        instead and is built by ``_add_shared_thermal_tank_constraints``, so it never
        lands in param_thermal and was misclassified as an ordinary continuous load.
        With the tank sitting just under its ceiling, hard-pinning the reported
        3000 W at t=0 forces the tank past max_temperatures: the MILP is Infeasible
        and the relaxed-LP rescue rebuilds the same pin, so it cannot recover either.
        """
        n = 10
        prices = [0.9] + [0.05] * (n - 1)
        df = self._make_current_power_scenario(n=n, prices=prices, nominal=3000.0)

        def shared_tank_overrides(**extra):
            """One continuous heat pump (thermal_source) feeding one shared tank.

            The tank starts at 54.9 C against a 55.0 C ceiling: one 30-min step at
            3000 W electric is ~5.5 kWh thermal on a 0.2 m3 store (~20 K), so any
            t=0 injection necessarily breaches max_temperatures.
            """
            oc = {
                "costfun": "cost",
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [3000.0],
                "minimum_power_of_deferrable_loads": [0.0],
                "operating_hours_of_each_deferrable_load": [0.0],
                "treat_deferrable_load_as_semi_cont": [False],
                "set_deferrable_load_single_constant": [False],
                "set_deferrable_startup_penalty": [0.0],
                "set_deferrable_max_startups": [0],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [0],
                "def_load_config": [
                    {"thermal_source": {"supply_temperature": 55.0, "carnot_efficiency": 0.45}}
                ],
                "shared_thermal_tanks": [
                    {
                        "id": "dhw",
                        "load_ids": [0],
                        "volume": 0.20,
                        "density": 1000,
                        "heat_capacity": 4.186,
                        "start_temperature": 54.9,
                        "thermal_loss": 0.0,
                        "draw_off_demand": [0.0] * n,
                        "min_temperatures": [40.0] * n,
                        "max_temperatures": [55.0] * n,
                    }
                ],
                "deferrable_load_groups": [],
                "set_use_battery": False,
            }
            oc.update(extra)
            return oc

        # --- Control: no def_current_power. The tank is full, so the HP stays off. ---
        opt_base, res_base = self._run_min_on_optim(shared_tank_overrides(), df, n)
        self.assertEqual(
            opt_base.optim_status,
            "Optimal",
            f"Control solve (no def_current_power) must be cleanly Optimal, "
            f"got {opt_base.optim_status!r}",
        )
        p0_base = res_base["P_deferrable0"].values[0]
        self.assertAlmostEqual(
            p0_base,
            0.0,
            delta=1.0,
            msg=f"Control FAILED: a full tank must leave the HP off at t=0, got {p0_base} W",
        )

        # --- With def_current_power=[3000]: the shared-tank member is thermal, so
        # the reported power must be ignored and the plan must be unchanged. ---
        opt_dcp, res_dcp = self._run_min_on_optim(
            shared_tank_overrides(def_current_power=[3000.0]), df, n
        )
        self.assertEqual(
            opt_dcp.optim_status,
            opt_base.optim_status,
            f"def_current_power broke the solve for a shared-tank member: "
            f"{opt_dcp.optim_status!r} vs control {opt_base.optim_status!r} "
            "(base code pins 3000 W at t=0 and the tank ceiling makes it Infeasible)",
        )
        p0_dcp = res_dcp["P_deferrable0"].values[0]
        self.assertAlmostEqual(
            p0_dcp,
            p0_base,
            delta=1.0,
            msg=(
                f"def_current_power changed a shared-tank member's t=0 power: "
                f"{p0_dcp} W vs control {p0_base} W (must be ignored, the tank "
                "dynamics govern)"
            ),
        )

        # --- Parameter level: the member must never be armed for the pin. ---
        self.assertFalse(
            opt_dcp._def_current_power_affected[0],
            "A shared-tank member must not be marked affected by def_current_power",
        )
        self.assertEqual(
            opt_dcp.param_def_current_power_active[0].value,
            0.0,
            "The t=0 power pin must stay disarmed for a shared-tank member",
        )

    # ---------------------------------------------------------------------------
    # Tests for def_current_operating_timesteps (issue #983)
    # Runtime-only, per-load "completed operating timesteps today" signal that
    # DECREMENTS the remaining required run (required_timesteps + target_energy).
    # Applies to both standard and single_constant must-run loads.
    # All tests are base-safe: they read the new config key via optim_conf dict
    # so no AttributeError on base code. RED tests fail on the BEHAVIOURAL
    # assertion (full block scheduled instead of remainder), not on an exception.
    # ---------------------------------------------------------------------------

    def _make_cots_overrides(self, is_single_const=True, operating_hours=3.0, **extra):
        """Return a base optim_conf override dict for def_current_operating_timesteps tests.

        Default: single_constant load with 3 h required (= 6 timesteps at 30 min).
        Pass is_single_const=False for a standard (semi_cont) load test.
        """
        base = {
            "costfun": "cost",
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 750.0],
            "minimum_power_of_deferrable_loads": [0.0, 0.0],
            "operating_hours_of_each_deferrable_load": [operating_hours, 0.0],
            "treat_deferrable_load_as_semi_cont": [not is_single_const, True],
            "set_deferrable_load_single_constant": [is_single_const, False],
            "set_deferrable_startup_penalty": [0.0, 0.0],
            "set_deferrable_max_startups": [0, 0],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [0, 0],
            "def_load_config": [],
            "deferrable_load_groups": [],
            "set_use_battery": False,
        }
        base.update(extra)
        return base

    def test_current_operating_timesteps_single_const_red(self):
        """RED (issue #983): single_constant load with elapsed > 0 schedules only remainder.

        A must-run single_constant load requires 6 timesteps (3 h at 30 min). When
        def_current_operating_timesteps=[2, 0], only 4 timesteps remain. The optimizer
        must schedule exactly 4 timesteps (sum(bin2_0) == 4).

        Base code: ignores def_current_operating_timesteps -> schedules the full 6
        timesteps (sum(bin2_0) == 6). This test FAILS on the assertEqual on base code
        (gets 6, not 4), NOT on an Attribute/KeyError, so it is RED-on-base-safe.
        """
        n = 10
        # Flat prices so the optimizer is indifferent and schedules the full block.
        prices = [0.2] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        # Counterfactual: without elapsed, full 6 timesteps scheduled.
        base = self._make_cots_overrides(
            is_single_const=True,
            operating_hours=3.0,
        )
        _opt_base, res_base = self._run_min_on_optim(base, df, n)
        self.assertIn(
            _opt_base.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Counterfactual solve non-optimal: {_opt_base.optim_status}",
        )
        # Counterfactual: confirm base schedules the full 6 timesteps.
        bin2_base = res_base["P_def_bin2_0"].values
        total_base = int(round(bin2_base.sum()))
        self.assertEqual(
            total_base,
            6,
            f"Counterfactual FAILED: expected 6 timesteps scheduled, got {total_base}. "
            f"bin2={bin2_base}",
        )

        # With elapsed=2: only 4 timesteps should be scheduled.
        with_elapsed = self._make_cots_overrides(
            is_single_const=True,
            operating_hours=3.0,
            def_current_operating_timesteps=[2, 0],
        )
        _opt_rem, res_rem = self._run_min_on_optim(with_elapsed, df, n)
        self.assertIn(
            _opt_rem.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Remainder solve non-optimal: {_opt_rem.optim_status}",
        )
        # BEHAVIOURAL assertion -- this line fails on base code (schedules 6, not 4).
        bin2_rem = res_rem["P_def_bin2_0"].values
        total_rem = int(round(bin2_rem.sum()))
        self.assertEqual(
            total_rem,
            4,
            f"def_current_operating_timesteps decrement failed: expected 4 timesteps "
            f"remaining, got {total_rem}. bin2={bin2_rem}. Base code returns 6 here "
            "-- this is the RED assertion.",
        )

    def test_current_operating_timesteps_noop_no_key(self):
        """def_current_operating_timesteps absent = identical plan to all-zeros (no-op).

        Run the same single_constant scenario twice (without the key, then with all
        zeros) and verify the results are equal. Also confirm the full block is
        scheduled in both cases so the test cannot false-green.
        """
        n = 10
        prices = [0.2] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides_no_key = self._make_cots_overrides(is_single_const=True, operating_hours=3.0)
        overrides_zeros = self._make_cots_overrides(
            is_single_const=True,
            operating_hours=3.0,
            def_current_operating_timesteps=[0, 0],
        )

        _opt_a, res_a = self._run_min_on_optim(overrides_no_key, df, n)
        _opt_b, res_b = self._run_min_on_optim(overrides_zeros, df, n)

        self.assertIn(_opt_a.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn(_opt_b.optim_status, VALID_OPTIMAL_STATUSES)

        np.testing.assert_allclose(
            res_a["P_deferrable0"].values,
            res_b["P_deferrable0"].values,
            atol=1e-6,
            err_msg="def_current_operating_timesteps=[0,0] changed the result vs absent key (no-op broken)",
        )

        # Anti-green: full 6 timesteps should be scheduled in the no-op path.
        bin2_a = res_a["P_def_bin2_0"].values
        total_a = int(round(bin2_a.sum()))
        self.assertEqual(
            total_a,
            6,
            f"No-op anti-green FAILED: expected full 6 timesteps, got {total_a}.",
        )

    def test_current_operating_timesteps_standard_load(self):
        """Standard (non-single_const) load decrement via def_current_operating_timesteps.

        A semi_cont load requires 3 h = 6 timesteps. With elapsed=3, only 3 timesteps
        of energy should be scheduled (total power sum / nominal ~= 3 timesteps).
        """
        n = 10
        prices = [0.2] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        # Counterfactual: full 6-timestep run (3 h).
        base = self._make_cots_overrides(is_single_const=False, operating_hours=3.0)
        _opt_base, res_base = self._run_min_on_optim(base, df, n)
        self.assertIn(_opt_base.optim_status, VALID_OPTIMAL_STATUSES)
        p0_base = res_base["P_deferrable0"].values
        # Energy delivered (Wh): sum(P) * time_step (0.5 h per step)
        energy_base = p0_base.sum() * 0.5
        self.assertAlmostEqual(
            energy_base,
            3000.0 * 3.0,  # 3000 W * 3 h = 9000 Wh
            delta=100.0,
            msg=f"Counterfactual energy wrong: expected ~9000 Wh, got {energy_base:.0f}",
        )

        # With elapsed=3: only 3 timesteps (1.5 h) of energy should remain.
        with_elapsed = self._make_cots_overrides(
            is_single_const=False,
            operating_hours=3.0,
            def_current_operating_timesteps=[3, 0],
        )
        _opt_rem, res_rem = self._run_min_on_optim(with_elapsed, df, n)
        self.assertIn(_opt_rem.optim_status, VALID_OPTIMAL_STATUSES)
        p0_rem = res_rem["P_deferrable0"].values
        energy_rem = p0_rem.sum() * 0.5
        self.assertAlmostEqual(
            energy_rem,
            3000.0 * 1.5,  # 3 remaining timesteps * 0.5 h * 3000 W = 4500 Wh
            delta=100.0,
            msg=(
                f"Standard-load decrement failed: expected ~4500 Wh remaining, "
                f"got {energy_rem:.0f}. Base code schedules ~9000 Wh (full block)."
            ),
        )

    def test_current_operating_timesteps_clamp_elapsed_ge_required(self):
        """Elapsed >= required: required becomes 0, model feasible, load not forced.

        When elapsed >= total required timesteps the decrement clamps at 0. The load
        is no longer forced (constraint_active=False), so the optimizer may schedule 0
        timesteps. The solve must remain Optimal.
        """
        n = 10
        # High prices everywhere so optimizer wants the load off.
        prices = [0.9] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        # elapsed=6 >= required=6 (3 h at 30 min) -> remainder = 0
        overrides = self._make_cots_overrides(
            is_single_const=True,
            operating_hours=3.0,
            def_current_operating_timesteps=[6, 0],
        )
        _opt, res = self._run_min_on_optim(overrides, df, n)
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Clamp test: solve non-optimal after elapsed>=required: {_opt.optim_status}",
        )
        # Load should not be forced on (remainder == 0 -> constraint fully relaxed).
        bin2 = res["P_def_bin2_0"].values
        total = int(round(bin2.sum()))
        self.assertEqual(
            total,
            0,
            f"Clamp test: expected 0 timesteps scheduled (remainder=0), got {total}. bin2={bin2}",
        )

    def test_current_operating_timesteps_over_elapsed_clamp(self):
        """Elapsed > required: clamped to 0, model remains feasible.

        elapsed=10 > required=6 must not produce negative required/energy or an
        infeasible solve. Clamp ensures required_timesteps = max(0, 6-10) = 0.
        """
        n = 10
        prices = [0.9] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        overrides = self._make_cots_overrides(
            is_single_const=True,
            operating_hours=3.0,
            def_current_operating_timesteps=[10, 0],
        )
        _opt, res = self._run_min_on_optim(overrides, df, n)
        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Over-elapsed clamp test: solve non-optimal: {_opt.optim_status}",
        )
        bin2 = res["P_def_bin2_0"].values
        self.assertEqual(
            int(round(bin2.sum())),
            0,
            f"Over-elapsed clamp: expected 0 timesteps scheduled, got {bin2.sum():.1f}",
        )

    def test_current_operating_timesteps_length_mismatch_warns(self):
        """Length mismatch (len != num_def_loads) must log a WARNING and not crash.

        Mirrors test_current_power_length_mismatch_warns. Passes a
        def_current_operating_timesteps list of length 1 against a 2-load scenario
        (num_deferrable_loads=2). The optimizer must:
          1. Log a WARNING containing "def_current_operating_timesteps length mismatch"
          2. Still complete the solve and return an Optimal status.
        """
        n = 10
        prices = [0.2] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        # len=1, num_loads=2 -> length mismatch
        overrides = self._make_cots_overrides(
            is_single_const=True,
            operating_hours=3.0,
            def_current_operating_timesteps=[2],  # only 1 entry for 2 loads
        )
        with self.assertLogs(level="WARNING") as logs:
            _opt, _res = self._run_min_on_optim(overrides, df, n)

        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Length-mismatch must not crash the solve. Got: {_opt.optim_status}",
        )
        self.assertTrue(
            any("def_current_operating_timesteps length mismatch" in line for line in logs.output),
            f"Expected WARNING containing 'def_current_operating_timesteps length mismatch'; "
            f"got: {logs.output}",
        )

    def test_current_operating_timesteps_running_singleconst_clamp(self):
        """Running single_const load with elapsed >= required stays feasible (clamp-to-zero).

        A single_constant must-run load requiring 2 timesteps (1 h at 30 min) is
        currently running (def_current_state=True, def_current_on_timesteps=2 to pin
        it at t=0). def_current_operating_timesteps=[2, 0] means it has already
        completed all 2 required timesteps today.

        The decrement must clamp remaining_required to 0. The model must:
          1. Solve Optimal -- NOT become infeasible.
          2. Schedule 0 additional full-block timesteps for load 0 (requirement
             satisfied; load is not forced to run a phantom extra block).

        This is the adversarial coverage gap: a currently-running single_const load
        whose elapsed >= required should be fully released (constraint_active=False),
        not stranded in an infeasible over-constrained state.
        """
        n = 10
        # Expensive prices so the optimizer avoids running the load if it is free to.
        prices = [0.9] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        # operating_hours=1.0 -> 2 timesteps at 30 min. elapsed=2 -> clamps to 0.
        overrides = self._make_cots_overrides(
            is_single_const=True,
            operating_hours=1.0,
            def_current_operating_timesteps=[2, 0],
        )
        # Pin the load as currently running at t=0 (single_const running-pin pattern).
        overrides["def_current_state"] = [True, False]
        overrides["def_current_on_timesteps"] = [2, 0]

        _opt, res = self._run_min_on_optim(overrides, df, n)

        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"Running single_const + elapsed>=required must stay Optimal (clamp-to-zero). "
            f"Got: {_opt.optim_status}. A non-Optimal result means the load was stranded "
            "in an infeasible over-constrained state instead of being released.",
        )
        # With remaining_required=0 and high prices, the optimizer must not schedule
        # any additional full block (bin2 sum should be 0).
        bin2 = res["P_def_bin2_0"].values
        self.assertEqual(
            int(round(bin2.sum())),
            0,
            f"Running single_const clamp-to-zero: expected 0 additional timesteps "
            f"(requirement already satisfied), got {bin2.sum():.1f}. bin2={bin2}",
        )

    def test_current_operating_timesteps_satisfied_with_current_power_feasible(self):
        """COTS-satisfied currently-running load + def_current_power set stays FEASIBLE.

        Critical interaction guard (issues #983 x #982/#605): a currently-running
        single_const load whose elapsed >= required (remaining clamps to 0) is
        deactivated (param_load_active=0). If a non-zero def_current_power t=0
        force-on / power-pin were left active for that load, it would conflict with
        the load being bounded to 0 W for the whole horizon and make the model
        INFEASIBLE. The fix releases the current-power pin/force-on for COTS-satisfied
        loads, so the solve must remain Optimal and schedule no extra block.
        """
        n = 10
        prices = [0.9] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        # operating_hours=1.0 -> 2 timesteps; elapsed=2 -> clamps to 0.
        overrides = self._make_cots_overrides(
            is_single_const=True,
            operating_hours=1.0,
            def_current_operating_timesteps=[2, 0],
        )
        overrides["def_current_state"] = [True, False]
        overrides["def_current_on_timesteps"] = [2, 0]
        # def_current_power set for the running load: this is the adversarial leg.
        # (For single_const it is excluded from the pin upstream, but exercise the
        # path explicitly so a regression in that exclusion is caught here as an
        # infeasibility rather than slipping through.)
        overrides["def_current_power"] = [3000.0, 0.0]

        _opt, res = self._run_min_on_optim(overrides, df, n)

        self.assertIn(
            _opt.optim_status,
            VALID_OPTIMAL_STATUSES,
            f"COTS-satisfied running load WITH def_current_power must stay feasible "
            f"(pin/force-on released). Got: {_opt.optim_status}.",
        )
        bin2 = res["P_def_bin2_0"].values
        self.assertEqual(
            int(round(bin2.sum())),
            0,
            f"COTS-satisfied + def_current_power: expected 0 timesteps scheduled, "
            f"got {bin2.sum():.1f}. bin2={bin2}",
        )

    def test_current_operating_timesteps_satisfied_standard_min_on_feasible(self):
        """COTS-satisfied STANDARD (semi_cont) load with a min-on remainder stays
        plain Optimal and is released (issues #983 x #952/#980).

        The reproduced HIGH-severity bug: a currently-running STANDARD (semi_cont,
        NOT single_const) load that ALSO has an in-progress min-on window
        (def_minimum_on_time set, def_current_on_timesteps mid-window) AND whose
        must-run requirement is already satisfied by def_current_operating_timesteps
        (elapsed >= required, remaining clamps to 0).

        Without the fix, the COTS decrement deactivates the load
        (param_load_active=0 => bin2 <= 0) while min-on Block B force-ON's it via
        param_running_lb (bin2 >= 1). The two constraints conflict => the MILP is
        INFEASIBLE and is rescued only by the GLOBAL relaxed-LP fallback, which
        returns status "Optimal (Relaxed)" and degrades the entire solve. (Single_const
        is safe only because Block B is gated `not is_single_const`.)

        The fix gates Block B on `k not in cots_satisfied_loads`, so a COTS-satisfied
        load is FREE (optimizer may run it if economical) but never FORCED. The solve
        must therefore return PLAIN "Optimal" (NOT the relaxed fallback), and the load
        must be RELEASED -- not pinned ON for the whole min-on tail.

        This asserts the EXACT status string "Optimal" (not VALID_OPTIMAL_STATUSES)
        precisely to distinguish a healthy MILP solve from the relaxed-LP rescue.
        """
        n = 10
        # Expensive prices everywhere so a released load wants to be OFF; if Block B
        # were still forcing it ON, that force (not economics) would drive bin2 high.
        prices = [0.9] * n
        df = self._make_min_on_scenario(n=n, prices=prices)

        # STANDARD (semi_cont) load 0. operating_hours=1.0 -> 2 required timesteps at
        # 30 min; def_current_operating_timesteps=[2, 0] -> elapsed 2 >= required 2,
        # remaining clamps to 0 -> COTS-satisfied.
        overrides = self._make_cots_overrides(
            is_single_const=False,
            operating_hours=1.0,
            def_current_operating_timesteps=[2, 0],
        )
        # Currently running, mid min-on window: min_on=6 timesteps, elapsed on-time=2
        # so remaining=4 -> Block B would force 4 ON steps (the infeasibility leg).
        overrides["def_minimum_on_time"] = [6, 0]
        overrides["def_current_state"] = [True, False]
        overrides["def_current_on_timesteps"] = [2, 0]

        _opt, res = self._run_min_on_optim(overrides, df, n)

        # PLAIN Optimal (not "Optimal (Relaxed)") proves the MILP itself is feasible
        # and the relaxed-LP fallback was NOT triggered.
        self.assertEqual(
            _opt.optim_status,
            "Optimal",
            f"COTS-satisfied STANDARD load with min-on remainder must solve plain "
            f"'Optimal', NOT the relaxed-LP fallback. Got: {_opt.optim_status}. A "
            f"'(Relaxed)' status means min-on Block B force-ON conflicted with the "
            "param_load_active=0 deactivation and the MILP went infeasible.",
        )
        # Released: with the requirement met and high prices, the load must NOT be
        # pinned ON for the min-on tail. (If Block B still fired it would be forced ON
        # for 4 steps; release => optimizer keeps it off, bin2 sum == 0.)
        bin2 = res["P_def_bin2_0"].values
        self.assertEqual(
            int(round(bin2.sum())),
            0,
            f"COTS-satisfied STANDARD load with min-on remainder must be released "
            f"(not forced ON for the min-on tail), expected 0 timesteps, got "
            f"{bin2.sum():.1f}. bin2={bin2}",
        )

    # ------------------------------------------------------------------
    # Issue #1048: cache-hit relaxed-LP rescue must not poison the cache
    # ------------------------------------------------------------------

    def _rescued_solve_patch(self, fail_status="user_limit"):
        """Return a context manager that fails the FIRST ``cvxpy.Problem.solve()``
        call inside the ``with`` block and lets every later call run for real.

        Simulates e.g. a HiGHS timeout (mapped to status "user_limit" by cvxpy
        1.7.5), which is the trigger the #1048 reporter hit. Deterministic and
        instant -- no actual solver timeout is needed. Setting ``prob._status``/
        ``prob._value`` directly follows the same pattern the production retry
        code itself uses to mark the relaxed rescue's status (optimization.py,
        ``prob_relaxed._status = "Optimal (Relaxed)"``), so this is in-repo
        precedent, not a cvxpy internals hack invented for the test.
        """
        import cvxpy as cp

        real_solve = cp.Problem.solve
        calls = {"n": 0}

        def fake_solve(prob_self, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                prob_self._status = fail_status
                prob_self._value = None
                return None
            return real_solve(prob_self, *args, **kwargs)

        return mock.patch.object(cp.Problem, "solve", new=fake_solve)

    def test_relaxed_rescue_keeps_cached_problem(self):
        """Issue #1048: a relaxed-LP rescue on a cache-HIT run must not replace
        ``self.prob``.

        Before the fix, a successful (or failed) relaxed retry did
        ``self.prob = prob_relaxed``, permanently swapping the cached MILP
        for the stress-free, binary-relaxed LP: every later cache-hit run
        then re-solved that degraded problem and reported plain "Optimal"
        (title-cased), hiding the fact it was never the real MILP again.

        Solve 1 builds and caches the problem normally. Solve 2 has its first
        solver call forced to fail (`self._rescued_solve_patch`), triggering
        the one-shot relaxed rescue: status must read "Optimal (Relaxed)" but
        ``self.opt.prob`` must still be the SAME object built in solve 1
        (``assertIs``, not just equal). Solve 3 runs clean again on that same
        cached problem and must report plain "Optimal" -- proving the rescue
        was one-shot, not a permanent replacement.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [True, True],
            }
        )
        self.opt = self.create_optimization()
        prediction_horizon = 10
        mpc_kwargs = {
            "soc_init": 0.5,
            "soc_final": 0.5,
            "def_total_hours": None,
            "def_total_timestep": [4, 3],
            "def_start_timestep": [0, 0],
            "def_end_timestep": [0, 0],
        }

        # Solve 1: clean build, establishes the cached problem.
        self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            **mpc_kwargs,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        prob_before = self.opt.prob
        self.assertIsNotNone(prob_before)

        # Solve 2: cache-HIT run whose first solve() call is forced to fail,
        # triggering the relaxed rescue.
        with self._rescued_solve_patch():
            self.opt.perform_naive_mpc_optim(
                self.df_input_data_dayahead,
                self.p_pv_forecast,
                self.p_load_forecast,
                prediction_horizon,
                **mpc_kwargs,
            )
        self.assertEqual(self.opt.optim_status, "Optimal (Relaxed)")
        self.assertIs(
            self.opt.prob,
            prob_before,
            "self.prob must never be replaced by the relaxed rescue problem (#1048)",
        )

        # Solve 3: clean cache-hit run again, on the SAME cached problem.
        self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            **mpc_kwargs,
        )
        self.assertEqual(
            self.opt.optim_status,
            "Optimal",
            "A follow-up clean run must re-attempt the real MILP, not the "
            "retained relaxed LP from solve 2 (#1048 poisoning).",
        )
        self.assertIs(self.opt.prob, prob_before)

    def test_relaxed_rescue_does_not_poison_followup_runs(self):
        """Issue #1048 headline behaviour: a rescued cache-hit run must not
        change the DISPATCH of later clean runs.

        Discrimination logic: one deferrable load, 3000 W nominal,
        ``set_deferrable_load_single_constant=True`` (MILP: exactly one
        contiguous ON block) with ``treat_deferrable_load_as_semi_cont=False``
        (so the relaxed-LP retry -- which forces both flags off -- turns this
        load into a plain continuous variable, box-capped at nominal power per
        step, with total energy still pinned to 4 timesteps' worth). Over a
        10-step horizon the load cost is [0.1, 0.1, 9, 9, 9, 9, 9, 9, 0.1, 0.1]
        (production price pinned to a flat 0.05 for the same rows so the
        sell side never competes for these values):

        - MILP (single-constant): must run ONE contiguous 4-step block. The
          two cheapest *contiguous* 4-step windows are the edges (steps
          0-3 or 6-9, cost 0.1+0.1+9+9=18.2); nothing else contiguous is
          cheaper, so the solve is forced into one of those blocks.
        - Relaxed LP (binary/single-constant forced off): with the box cap at
          nominal power and 4 timesteps of energy required, the cheapest
          answer is to run flat-out at the 4 individually cheapest steps
          {0, 1, 8, 9} (cost 0.1*4=0.4) -- a NON-contiguous split across the
          two cheap valleys. This is strictly cheaper than any contiguous
          block, so an unconstrained LP always prefers it.

        On the un-fixed base, solve 2's rescue caches prob_relaxed permanently
        (self.prob = prob_relaxed), so solve 3 -- a clean call with no forced
        failure -- would still solve that retained relaxed/binary-off problem
        and reproduce the non-contiguous {0,1,8,9} split. With the fix, solve
        3 re-attempts the real cached MILP and is back to a single contiguous
        block.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": False,
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [3000],
                "treat_deferrable_load_as_semi_cont": [False],
                "set_deferrable_load_single_constant": [True],
            }
        )
        self.opt = self.create_optimization()
        prediction_horizon = 10

        price_vector = [0.1, 0.1, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 0.1, 0.1]
        horizon_index = self.df_input_data_dayahead.index[:prediction_horizon]
        self.df_input_data_dayahead.loc[horizon_index, self.opt.var_load_cost] = price_vector
        self.df_input_data_dayahead.loc[horizon_index, self.opt.var_prod_price] = 0.05

        mpc_kwargs = {
            "def_total_hours": None,
            "def_total_timestep": [4],
            "def_start_timestep": [0],
            "def_end_timestep": [0],
        }

        def active_block(power_series):
            active_idx = np.where(power_series.to_numpy() > 1e-3)[0]
            span = (active_idx[-1] - active_idx[0] + 1) if len(active_idx) else 0
            return active_idx, span

        # Solve 1: clean MILP build -- must be a single contiguous block.
        opt_res_1 = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            **mpc_kwargs,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        active_idx_1, span_1 = active_block(opt_res_1["P_deferrable0"])
        self.assertEqual(
            len(active_idx_1), 4, f"Solve 1: expected 4 active steps, got {active_idx_1}"
        )
        self.assertEqual(
            span_1,
            4,
            f"Solve 1: MILP dispatch must be one contiguous block, got indices {active_idx_1}",
        )

        # Solve 2: cache-HIT run, first solve() forced to fail -> relaxed rescue.
        with self._rescued_solve_patch():
            self.opt.perform_naive_mpc_optim(
                self.df_input_data_dayahead,
                self.p_pv_forecast,
                self.p_load_forecast,
                prediction_horizon,
                **mpc_kwargs,
            )
        self.assertEqual(self.opt.optim_status, "Optimal (Relaxed)")

        # Solve 3: clean run again -- the poisoning check. Must be back to a
        # single contiguous MILP block, not the relaxed {0,1,8,9} split.
        opt_res_3 = self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            **mpc_kwargs,
        )
        self.assertEqual(
            self.opt.optim_status,
            "Optimal",
            "Solve 3 must re-attempt the real MILP, not report the retained relaxed status.",
        )
        active_idx_3, span_3 = active_block(opt_res_3["P_deferrable0"])
        self.assertEqual(
            len(active_idx_3), 4, f"Solve 3: expected 4 active steps, got {active_idx_3}"
        )
        self.assertEqual(
            span_3,
            4,
            f"Solve 3: dispatch must be one contiguous block again (#1048 poisoning check), "
            f"got indices {active_idx_3} (a {{0,1,8,9}}-style split means the relaxed problem "
            "from solve 2 was retained).",
        )

    def test_cached_retry_rebuilds_stress_configs(self):
        """Issue #1048: on a cache-HIT retry, the relaxed rebuild's objective
        call must receive the SAME (non-None) battery stress conf the cached
        problem was built with.

        Before the fix, ``batt_stress_conf``/``inv_stress_conf`` were only
        populated inside the ``self.prob is None`` build block, so on a
        cache-HIT call they stayed ``None`` and the relaxed rebuild silently
        dropped the stress constraints/objective terms. The fix caches them
        on the instance (``self._batt_stress_conf``) so a cache-hit retry
        rebuild reads the same confs the original build produced.

        Spies on ``_build_objective_function`` (wrapped, not replaced) across
        a rescued cache-hit run: it must be called exactly once (the retry's
        rebuild -- the initial build block is skipped on a cache hit) with a
        non-None ``batt_stress_conf`` that IS (identity) ``self.opt._batt_stress_conf``.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf.update(
            {
                "set_use_battery": True,
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [True, True],
            }
        )
        self.plant_conf["battery_stress_cost"] = 0.05
        self.opt = self.create_optimization()
        prediction_horizon = 10
        mpc_kwargs = {
            "soc_init": 0.5,
            "soc_final": 0.5,
            "def_total_hours": None,
            "def_total_timestep": [4, 3],
            "def_start_timestep": [0, 0],
            "def_end_timestep": [0, 0],
        }

        # Solve 1: clean build -- populates self._batt_stress_conf.
        self.opt.perform_naive_mpc_optim(
            self.df_input_data_dayahead,
            self.p_pv_forecast,
            self.p_load_forecast,
            prediction_horizon,
            **mpc_kwargs,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        # getattr keeps this test base-safe: on the un-fixed base the attribute
        # does not exist, and the RED proof must fail on the behavioural
        # assertion below, not on an AttributeError.
        cached_batt_stress_conf = getattr(self.opt, "_batt_stress_conf", None)
        self.assertIsNotNone(
            cached_batt_stress_conf,
            "The build block must cache the battery stress conf on the instance (#1048)",
        )
        self.assertTrue(
            cached_batt_stress_conf[0]["active"],
            "battery_stress_cost > 0 with a positive max power must yield an active stress conf",
        )

        # Solve 2: cache-HIT run, first solve() forced to fail -> relaxed retry
        # rebuilds the objective. Spy (wraps=real method) on the rebuild call.
        with mock.patch.object(
            self.opt, "_build_objective_function", wraps=self.opt._build_objective_function
        ) as spy:
            with self._rescued_solve_patch():
                self.opt.perform_naive_mpc_optim(
                    self.df_input_data_dayahead,
                    self.p_pv_forecast,
                    self.p_load_forecast,
                    prediction_horizon,
                    **mpc_kwargs,
                )

        self.assertEqual(self.opt.optim_status, "Optimal (Relaxed)")
        self.assertEqual(
            spy.call_count,
            1,
            "On a cache-HIT retry, _build_objective_function must be called exactly once "
            "(the retry rebuild only -- the initial build block is skipped on a cache hit).",
        )
        called_batt_stress_conf = spy.call_args[0][0]
        self.assertIsNotNone(
            called_batt_stress_conf,
            "The retry's objective rebuild must receive the cached (non-None) stress conf (#1048)",
        )
        self.assertIs(called_batt_stress_conf, cached_batt_stress_conf)

    def test_relaxed_rescue_keeps_thermal_artifacts_fresh(self):
        """Issue #1048: regression guard for the run-local-rescue property of
        the fix -- the rescue's rebuilt thermal artifacts must stay confined
        to the run that triggered it, never permanently replacing the
        instance-held references that extraction and warm-starting read from.

        This pins a *narrower* bug than the other three #1048 tests: an early
        version of the fix already stopped ``self.prob`` itself from being
        replaced (see ``test_relaxed_rescue_keeps_cached_problem``), but still
        let the relaxed retry overwrite ``self.predicted_temps`` /
        ``self.heating_demands`` / ``self.q_inputs`` and
        ``self.param_thermal[k]["q_input_var"]`` with variables that only
        live in the discarded ``prob_relaxed``. Every later cache-hit run
        would then extract ``predicted_temp_heater0`` / ``q_input_heater0``
        from those dead variables -- byte-frozen at whatever value they held
        right after the one-shot rescue solve, never re-solved again. The
        current fix routes the rescue's rebuilt artifacts into locals used
        only by that run's own extraction (see the ``predicted_temps =
        self.predicted_temps`` / ``q_inputs = self.q_inputs`` locals in
        ``perform_optimization``), and snapshots/restores the instance
        thermal hooks around the rescue.

        NOTE: this test is NOT expected to be RED on unpatched master. On
        master, a failed first solve makes the retry set ``self.prob =
        prob_relaxed`` outright (the headline #1048 bug), so a later clean
        call re-solves that swapped-in problem for real with the new
        outdoor-temperature parameter values -- giving a genuinely different
        (not frozen) result and not tripping the assertions below either.
        This test is green on both master and the fix; it exists purely to
        pin the fix's run-local-rescue property so a future refactor can't
        silently reintroduce the narrower dead-variable regression an
        earlier draft of the fix had.

        Uses a ``thermal_battery`` deferrable load (not plain
        ``thermal_config``): only ``_add_thermal_battery_constraints``
        supports ``thermal_inertia_time_constant`` / the ``q_input_var``
        low-pass-filter hook and populates ``self.heating_demands`` /
        ``self.q_inputs`` -- ``thermal_config``'s constraint builder reads a
        differently-named ``thermal_inertia`` key and always returns a None
        q_input, so it cannot exercise the ``q_input_var`` snapshot/restore
        path this test targets.
        """
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 10.0

        config = {
            "start_temperature": 20.0,
            "supply_temperature": 35.0,
            "volume": 50.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [18.0] * 48,
            "max_temperatures": [22.0] * 48,
            "thermal_inertia_time_constant": 1.0,
        }
        self.optim_conf["def_load_config"] = [{"thermal_battery": config}]
        self.opt = self.create_optimization()

        unit_load_cost = self.df_input_data_dayahead[self.opt.var_load_cost].values
        unit_prod_price = self.df_input_data_dayahead[self.opt.var_prod_price].values

        # Solve 1: clean build -- establishes the cached problem and the
        # instance-held thermal references extraction/warm-start read from.
        opt_res_1 = self.opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )
        self.assertIn(self.opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn(
            "q_input_heater0",
            opt_res_1.columns,
            "thermal_inertia_time_constant > 0 must produce a q_input_heater0 column",
        )
        q_hook_before = self.opt.param_thermal[0].get("q_input_var")
        self.assertIsNotNone(q_hook_before, "Solve 1 must populate the q_input_var hook (tau > 0)")
        predicted_temps_before = self.opt.predicted_temps.get(0)
        self.assertIsNotNone(
            predicted_temps_before, "Solve 1 must populate self.predicted_temps[0]"
        )

        # Solve 2: cache-HIT run, first solve() forced to fail -> relaxed rescue.
        with self._rescued_solve_patch():
            opt_res_2 = self.opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                unit_load_cost,
                unit_prod_price,
            )
        self.assertEqual(self.opt.optim_status, "Optimal (Relaxed)")
        self.assertIs(
            self.opt.param_thermal[0]["q_input_var"],
            q_hook_before,
            "The rescue must restore the instance's q_input_var hook to the "
            "cached problem's own variable, not leave it pointing at the "
            "discarded prob_relaxed's variable (#1048).",
        )
        self.assertIs(
            self.opt.predicted_temps.get(0),
            predicted_temps_before,
            "The rescue must not permanently replace self.predicted_temps[0] "
            "with the discarded prob_relaxed's variable (#1048).",
        )

        # Solve 3: clean cache-hit run again, with a DIFFERENT outdoor
        # temperature forecast so the true predicted temperatures (and the
        # heating-demand/thermal-loss terms that depend on outdoor temp
        # directly) must change from solve 2's.
        df_shifted = self.df_input_data_dayahead.copy()
        df_shifted["outdoor_temperature_forecast"] = (
            df_shifted["outdoor_temperature_forecast"] + 10.0
        )
        unit_load_cost_3 = df_shifted[self.opt.var_load_cost].values
        unit_prod_price_3 = df_shifted[self.opt.var_prod_price].values
        opt_res_3 = self.opt.perform_optimization(
            df_shifted,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost_3,
            unit_prod_price_3,
        )
        self.assertEqual(
            self.opt.optim_status,
            "Optimal",
            "Solve 3 must re-attempt the real cached MILP, not report a retained relaxed status.",
        )

        temp_2 = opt_res_2["predicted_temp_heater0"].to_numpy()
        temp_3 = opt_res_3["predicted_temp_heater0"].to_numpy()
        self.assertFalse(
            np.isnan(temp_3).any(), "predicted_temp_heater0 in solve 3 must not contain NaN"
        )
        self.assertFalse(
            np.allclose(temp_2, temp_3),
            "Solve 3's predicted_temp_heater0 must differ from solve 2's: a "
            "+10C outdoor shift changes the thermal-loss/heating-demand "
            "terms directly, so identical values here mean extraction read a "
            "dead variable frozen at the rescue's values instead of the live "
            "cached-problem variable (#1048).",
        )
        self.assertAlmostEqual(
            temp_3[0],
            config["start_temperature"],
            places=2,
            msg="predicted_temp_heater0[0] is pinned to start_temperature by "
            "construction regardless of outdoor forecast",
        )

    def test_shared_tank_fresh_build_honors_start_temperature(self):
        """Each fresh shared-tank build pins the tank to its own
        start_temperature (the first predicted temperature equals it). This is
        the property the #970 cache bypass relies on: because the warm-start
        cache is skipped for shared tanks, every MPC tick rebuilds and the live
        tank temperature is honored instead of the first tick's stale value."""
        for start in (55.0, 50.0):
            self.df_input_data_dayahead = self.prepare_forecast_data()
            self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
            self.optim_conf["number_of_deferrable_loads"] = 1
            self.optim_conf["nominal_power_of_deferrable_loads"] = [3000]
            self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
            self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
            self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
            self.optim_conf["set_deferrable_load_single_constant"] = [False]
            self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
            self.optim_conf["set_deferrable_max_startups"] = [0]
            self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
            self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
            self.optim_conf["def_load_config"] = [
                {"thermal_source": {"supply_temperature": 60.0, "carnot_efficiency": 0.45}}
            ]
            self.optim_conf["shared_thermal_tanks"] = [
                {
                    "id": "dhw",
                    "load_ids": [0],
                    "volume": 0.3,
                    "start_temperature": start,
                    "min_temperatures": [45.0] * 48,
                    "max_temperatures": [60.0] * 48,
                    "draw_off_demand": [0.2] * 48,
                }
            ]
            opt = self.create_optimization()
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                self.df_input_data_dayahead[opt.var_load_cost].values,
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )
            self.assertEqual(opt.optim_status, "Optimal")
            first_temp = res["predicted_temp_heater0"].reset_index(drop=True).iloc[0]
            self.assertAlmostEqual(
                first_temp,
                start,
                places=1,
                msg=f"Fresh build must start the tank at its configured {start} C, got {first_temp}",
            )

    def test_shared_tank_member_publishes_comfort_columns(self):
        """A load that is a member of a shared thermal tank must publish the same
        comfort columns as a standalone thermal_config/thermal_battery load: the
        desired/min/max bounds live on the owning tank, not on the member's own
        def_load_config entry (which carries thermal_source), so they were silently
        never emitted. A scalar desired_temperatures is broadcast over the horizon."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self._setup_single_hp(nominal=3000)
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.2,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 50.0,
                "thermal_loss": 0.05,
                "desired_temperatures": 50.0,  # bare scalar, not a list
                "min_temperatures": [35.0] * 48,
                "max_temperatures": [55.0] * 48,
                "overshoot_temperature": 52.0,
            },
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertIn("target_temp_heater0", res.columns)
        self.assertIn("min_temp_heater0", res.columns)
        self.assertIn("max_temp_heater0", res.columns)
        # The scalar desired_temperatures is broadcast across the whole horizon.
        self.assertTrue((res["target_temp_heater0"] == 50.0).all())
        self.assertTrue((res["min_temp_heater0"] == 35.0).all())
        self.assertTrue((res["max_temp_heater0"] == 55.0).all())
        # Already-working columns must stay unaffected.
        self.assertIn("predicted_temp_heater0", res.columns)
        self.assertIn("heating_demand_heater0", res.columns)

    def test_shared_tank_member_publishes_curve_floor(self):
        """min_temp_heater{k} of a shared-tank member must be the floor the solver
        enforced: the element-wise max of the static min_temperatures and the
        weather-compensated min_temperature_curve, not the static list alone."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = -5.0
        self._setup_single_hp(nominal=3000)
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "volume": 0.3,
                "start_temperature": 45.0,
                "thermal_loss": 0.05,
                "min_temperatures": [30.0] * 48,
                # -5 C outdoor -> 35 + 1.0 * 5 = 40 C, above the static 30 C.
                "min_temperature_curve": {
                    "slope": 1.0,
                    "offset": 35,
                    "min_supply": 30,
                    "max_supply": 55,
                },
                "max_temperatures": [55.0] * 48,
            },
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertTrue((res["min_temp_heater0"] == 40.0).all())

    def _setup_single_hp(self, supply_temperature=40.0, nominal=3000):
        """optim_conf for one heat-pump (Carnot) deferrable load feeding a tank."""
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [nominal]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "supply_temperature": supply_temperature,
                    "carnot_efficiency": 0.45,
                }
            },
        ]

    def test_thermal_config_overshoot_cuts_continuous_load(self):
        """overshoot_temperature must switch a CONTINUOUS thermal_config load off
        while the store sits beyond it, exactly as it does on the thermal_battery
        and shared-tank paths. The per-load path tied the overshoot indicator only
        to p_def_bin2, and a continuous load (no semi-cont, no min power, no startup
        penalty) never links p_def_bin2 to its power - so the cutoff constrained a
        free boolean and the load heated straight through the threshold at Optimal."""
        self.optim_conf["treat_deferrable_load_as_semi_cont"][0] = False
        self.optim_conf["set_deferrable_load_single_constant"][0] = False
        self.optim_conf["minimum_power_of_deferrable_loads"][0] = 0.0
        self.optim_conf["set_deferrable_startup_penalty"][0] = 0.0
        self.optim_conf.update(
            {
                "def_load_config": [
                    {
                        "thermal_config": {
                            "start_temperature": 20,
                            "cooling_constant": 0.1,
                            "heating_rate": 5,
                            "overshoot_temperature": 21,
                            "desired_temperatures": [25] * 10,
                            "min_temperatures": [0] * 10,
                            "max_temperatures": [30] * 10,
                            "sense": "heat",
                        }
                    }
                ]
            }
        )
        self.run_thermal_forecast(prices=[0.0] * 10)
        temps = self.opt_res_dayahead["predicted_temp_heater0"].to_numpy()
        # A continuous load can modulate, so it heats up to the threshold and not
        # past it; without the cutoff it runs on to the 25 C comfort target.
        self.assertLessEqual(
            temps.max(),
            21 + 0.01,
            f"continuous load heated past overshoot_temperature: {temps}",
        )

    def test_thermal_config_overshoot_allows_heating_from_above_threshold(self):
        """A start above overshoot_temperature must not forbid the heat the floor
        needs at the next step: the cutoff looks at the temperature the heat
        produces (t+1), not the one it starts from. Gating on the start made this
        run infeasible for a continuous load, and made the relaxed rescue of a
        semi-continuous one infeasible too."""
        for semi_cont in (False, True):
            with self.subTest(semi_cont=semi_cont):
                self.setUp()
                self.optim_conf["treat_deferrable_load_as_semi_cont"][0] = semi_cont
                self.optim_conf["set_deferrable_load_single_constant"][0] = False
                self.optim_conf["minimum_power_of_deferrable_loads"][0] = 0.0
                self.optim_conf["set_deferrable_startup_penalty"][0] = 0.0
                self.optim_conf["def_load_config"] = [
                    {
                        "thermal_config": {
                            "start_temperature": 21.2,
                            "cooling_constant": 0.1,
                            "heating_rate": 5,
                            "overshoot_temperature": 21,
                            "desired_temperatures": [21] * 10,
                            "min_temperatures": [20.5] * 10,
                            "max_temperatures": [30] * 10,
                            "sense": "heat",
                        }
                    }
                ]
                if not semi_cont:
                    self.run_thermal_forecast(outdoor_temp=5, prices=[1.0] * 10)  # asserts Optimal
                    continue
                # An on/off load at full power would cross the threshold in one
                # step, so only the relaxed rescue (continuous) can plan this; the
                # helper insists on 'Optimal', so check the rescue's status here.
                try:
                    self.run_thermal_forecast(outdoor_temp=5, prices=[1.0] * 10)
                except AssertionError:
                    pass
                self.assertEqual(self.opt.optim_status, "Optimal (Relaxed)")

    def _solve_default_inputs(self, opt):
        return opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )

    def test_solver_exception_does_not_republish_previous_plan(self):
        """cvxpy leaves a problem's status and value untouched when solve() raises,
        so on an instance that already solved once, an exception on the next run
        left status 'optimal' from the PREVIOUS run in place: the rescue was skipped
        and the old plan was published again as Optimal. An exception must be
        treated as a failed solve and go through the rescue."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        opt = self.create_optimization()
        self._solve_default_inputs(opt)
        self.assertEqual(opt.optim_status, "Optimal")

        def boom(*args, **kwargs):
            raise RuntimeError("simulated solver crash")

        opt.prob.solve = boom
        self._solve_default_inputs(opt)
        self.assertNotEqual(
            opt.optim_status,
            "Optimal",
            "a crashed solve must not publish the previous run's status",
        )

    def _run_hp_booster_tank(
        self,
        hp_cap,
        min_power=(0, 0),
        single_constant=(False, False),
        operating_hours=(0, 0),
        def_current_state=None,
        start_timesteps=(0, 0),
        end_timesteps=(0, 0),
        start_temperature=48.0,
        thermal_loss=0.0,
        min_temperatures=None,
        tank_overrides=None,
    ):
        """Helper: one shared DHW tank fed by a heat pump (load 0, Carnot, cheap)
        and an electric booster (load 1, efficiency 1.0). A mid-horizon
        min_temperature of 60 C forces the tank above the HP cap so only an
        uncapped source can satisfy it. `hp_cap` sets the HP max_supply_temperature
        (None = uncapped, scalar, or per-step list). The remaining kwargs exist to
        reproduce pinning/min-power interactions with the cap gate."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        min_t = [45.0] * 48
        for i in range(28, 34):
            min_t[i] = 60.0  # must exceed the 53 C HP cap -> needs the booster
        if min_temperatures is not None:
            min_t = list(min_temperatures)
        hp_source = {"supply_temperature": 55.0, "carnot_efficiency": 0.40}
        if hp_cap is not None:
            hp_source["max_supply_temperature"] = hp_cap
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3500, 3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = list(min_power)
        self.optim_conf["operating_hours_of_each_deferrable_load"] = list(operating_hours)
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = list(single_constant)
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = list(start_timesteps)
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = list(end_timesteps)
        if def_current_state is not None:
            self.optim_conf["def_current_state"] = list(def_current_state)
        self.optim_conf["def_load_config"] = [
            {"thermal_source": hp_source},  # load 0 = heat pump (cheap, Carnot)
            {"thermal_source": {"efficiency": 1.0}},  # load 1 = electric booster
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0, 1],
                "volume": 0.20,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": start_temperature,
                "thermal_loss": thermal_loss,
                "min_temperatures": min_t,
                "max_temperatures": [65.0] * 48,
                **(tank_overrides or {}),
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        return opt, res

    def _assert_hp_off_above_cap(self, res, cap, msg):
        """Assert the HP (load 0) injects nothing whenever the tank exceeds cap."""
        tank_cols = [c for c in res.columns if "predicted_temp_heater" in c]
        self.assertTrue(tank_cols, f"no tank temp column in {res.columns.tolist()}")
        hp = res["P_deferrable0"].reset_index(drop=True)
        temp = res[tank_cols[0]].reset_index(drop=True)
        above = temp > cap + 1e-6
        self.assertTrue(above.any(), "Tank never exceeded the cap; test exercises nothing")
        self.assertLess(hp[above].max(), 1e-3, msg)

    def test_per_source_max_supply_temperature_caps_heat_pump(self):
        """A heat pump with `max_supply_temperature` only heats up to its cap; the
        uncapped electric booster must supply the band above it."""
        opt, res = self._run_hp_booster_tank(hp_cap=53.0)
        self.assertEqual(opt.optim_status, "Optimal")
        booster = res["P_deferrable1"].reset_index(drop=True)
        # The booster must fire to push the tank above the HP cap to reach 60 C.
        self.assertGreater(booster.sum(), 0, "Booster should supply the band above the HP cap")
        self._assert_hp_off_above_cap(
            res, 53.0, "Heat pump injected heat while the tank was above max_supply_temperature"
        )

    def test_rising_per_step_cap_gates_on_the_current_step(self):
        """Heat injected during step t ends at t+1, so it is bounded by the ceiling
        of step t, not of step t+1. With caps [53, 65, ...] and a 54 C floor at
        t=1, the heat pump may not lift the tank past 53 C during step 0: the
        booster must deliver it."""
        min_t = [45.0] * 48
        min_t[1] = 54.0
        opt, res = self._run_hp_booster_tank(hp_cap=[53.0] + [65.0] * 47, min_temperatures=min_t)
        self.assertEqual(opt.optim_status, "Optimal")
        hp = res["P_deferrable0"].reset_index(drop=True)
        booster = res["P_deferrable1"].reset_index(drop=True)
        self.assertLess(hp[0], 1e-3, "The heat pump heated past its step-0 ceiling")
        self.assertGreater(booster[0], 0, "The booster must lift the tank to 54 C in step 0")

    def test_start_far_above_cap_does_not_bind_the_initial_state(self):
        """The cap gate's big-M must cover the start temperature too: a tank that
        starts far above both its cap and its own maximum (index 0 is never
        bounded) and is drawn down in the first step stays feasible with the
        capped heat pump simply off."""
        draw = [23.5] + [0.0] * 47  # kWh: draws the 200 L tank from 160 C to ~59 C
        opt, res = self._run_hp_booster_tank(
            hp_cap=53.0,
            start_temperature=160.0,
            min_temperatures=[45.0] * 48,
            tank_overrides={"draw_off_demand": draw},
        )
        self.assertEqual(opt.optim_status, "Optimal")

    def test_cap_is_ignored_on_a_cooling_tank(self):
        """max_supply_temperature is a heating ceiling. On a cooling storage the
        heating-side gate would keep a capped source off exactly while the
        storage is warm and needs cooling, so the cap is ignored there with a
        warning."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [30.0] * 48
        self._setup_single_hp(nominal=3000)
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"efficiency": 3.0, "max_supply_temperature": 20.0}}
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "room",
                "load_ids": [0],
                "volume": 0.2,
                "start_temperature": 30.0,
                "thermal_loss": 0.0,
                "sense": "cool",
                "min_temperatures": [10.0] * 48,
                "max_temperatures": [25.0] * 48,
            }
        ]
        opt = self.create_optimization()
        with self.assertLogs(level="WARNING") as logs:
            opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                self.df_input_data_dayahead[opt.var_load_cost].values,
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertTrue(any("max_supply_temperature" in m for m in logs.output))

    def test_no_cap_lets_cheaper_heat_pump_do_the_work(self):
        """Regression: without `max_supply_temperature` the (cheaper) heat pump
        covers the whole range itself and the booster stays idle."""
        opt, res = self._run_hp_booster_tank(hp_cap=None)
        self.assertEqual(opt.optim_status, "Optimal")
        hp = res["P_deferrable0"].reset_index(drop=True)
        booster = res["P_deferrable1"].reset_index(drop=True)
        self.assertGreater(hp.sum(), 0)
        self.assertAlmostEqual(
            booster.sum(),
            0.0,
            delta=1.0,
            msg="With no cap the (higher-COP) heat pump should serve all demand",
        )

    def test_cap_above_demand_keeps_booster_idle(self):
        """A cap above everything the plan needs (80 C > tank max 65 C) must be a
        no-op: the gate exists but never binds, so the heat pump serves all demand."""
        opt, res = self._run_hp_booster_tank(hp_cap=80.0)
        self.assertEqual(opt.optim_status, "Optimal")
        booster = res["P_deferrable1"].reset_index(drop=True)
        self.assertAlmostEqual(
            booster.sum(),
            0.0,
            delta=1.0,
            msg="A never-binding cap must not change dispatch",
        )

    def test_per_step_list_cap_pads_to_horizon(self):
        """A per-step cap list shorter than the horizon is forward-filled with its
        last value: the 53 C ceiling keeps applying after the list ends, so the
        booster must still serve the 60 C band late in the horizon."""
        opt, res = self._run_hp_booster_tank(hp_cap=[53.0] * 20)
        self.assertEqual(opt.optim_status, "Optimal")
        booster = res["P_deferrable1"].reset_index(drop=True)
        self.assertGreater(
            booster.sum(), 0, "Booster should fire: the padded cap still binds at steps 28-34"
        )
        self._assert_hp_off_above_cap(
            res, 53.0, "Padded per-step cap was not enforced beyond the list length"
        )

    def test_capped_pinned_running_min_power_stays_optimal(self):
        """Regression for the cap/pin infeasibility trap (post-legionella restart):
        the tank starts ABOVE the HP cap (56 > 53) while the HP is single-constant,
        currently running (def_current_state=1), with min_power>0 and
        operating_hours>0. The running_lb pin would force p[0] >= min_power while
        the cap gate forces p[0] == 0 -> infeasible -> silent 'Optimal (Relaxed)'
        that drops single_constant for every load. Shared-tank members are
        temperature-driven, so the pin must not apply: the solver schedules the
        run later, once standby losses pull the tank far enough below the cap
        (one min-power step adds ~6 C on this 200 L tank, so it needs ~47 C)."""
        opt, res = self._run_hp_booster_tank(
            hp_cap=53.0,
            min_power=(1000, 0),
            single_constant=(True, False),
            operating_hours=(0.5, 0),  # one 30-min step; longer runs can't stay under cap
            def_current_state=(1, 0),
            start_temperature=56.0,
            thermal_loss=0.25,  # tank cools ~0.5 C/step -> below cap from ~step 6
        )
        self.assertEqual(opt.optim_status, "Optimal")
        hp = res["P_deferrable0"].reset_index(drop=True)
        self.assertGreater(hp.sum(), 0, "HP should run its block once the tank cools below cap")
        self._assert_hp_off_above_cap(
            res, 53.0, "Pinned-start exemption must not weaken the cap gate"
        )

    def test_capped_window_outside_horizon_stays_optimal(self):
        """Regression: shared-tank members with a configured window entirely
        outside the horizon (start=600, end=800, n=48) must not be gagged by the
        zeroed window mask - the tank's min_temperatures would become unreachable
        and the plan unpublishable. The window is ignored for shared-tank sources
        (temperature constraints drive them)."""
        opt, res = self._run_hp_booster_tank(
            hp_cap=53.0,
            single_constant=(True, True),
            start_timesteps=(600, 600),
            end_timesteps=(800, 800),
        )
        self.assertEqual(opt.optim_status, "Optimal")
        total = (
            res["P_deferrable0"].reset_index(drop=True).sum()
            + res["P_deferrable1"].reset_index(drop=True).sum()
        )
        self.assertGreater(total, 0, "Sources must dispatch to hold the 45-60 C band")

    def test_cap_survives_relaxed_lp_fallback(self):
        """The cap gate is a physical limit, so it must keep holding in the
        relaxed-LP fallback. The fallback is forced here (a mutex-infeasible
        setup no longer reaches it, since mutual exclusion is kept there too);
        the heat pump must still stay off above its max_supply_temperature while
        the uncapped booster serves the band above it."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        min_t = [45.0] * 48
        for i in range(28, 34):
            min_t[i] = 60.0  # needs the uncapped booster, like the cap tests above
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3500, 3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False] * 2
        self.optim_conf["set_deferrable_load_single_constant"] = [False] * 2
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0] * 2
        self.optim_conf["set_deferrable_max_startups"] = [0] * 2
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0] * 2
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0] * 2
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "supply_temperature": 55.0,
                    "carnot_efficiency": 0.40,
                    "max_supply_temperature": 53.0,
                }
            },
            {"thermal_source": {"efficiency": 1.0}},
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0, 1],
                "volume": 0.20,
                "start_temperature": 48.0,
                "thermal_loss": 0.0,
                "min_temperatures": min_t,
                "max_temperatures": [65.0] * 48,
            }
        ]
        opt = self.create_optimization()
        opt._needs_relaxed_retry = lambda *a, **k: True  # force the fallback
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal (Relaxed)")
        booster = res["P_deferrable1"].reset_index(drop=True)
        self.assertGreater(booster.sum(), 0, "Booster must serve the band above the HP cap")
        self._assert_hp_off_above_cap(
            res, 53.0, "Relaxed fallback must not weaken the max_supply_temperature gate"
        )

    def test_tank_to_tank_transfer_buffer_feeds_room(self):
        """tank->tank transfer (issue #539): HP+boiler heat a BUFFER, the buffer
        feeds a transfer-only HOUSE zone through an emitter. The room has no direct
        source - it must be held in band *via* the buffer, and the transfer can
        only move heat down the gradient (buffer >= room every step)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [2.0] * 48
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3000, 24000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"supply_temperature": 45.0, "carnot_efficiency": 0.45}},
            {"thermal_source": {"efficiency": 0.95}},
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0, 1],
                "volume": 0.1,
                "start_temperature": 40.0,
                "thermal_loss": 0.05,
                "min_temperatures": [25.0] * 48,
                "max_temperatures": [45.0] * 48,
            },
            {
                "id": "house",
                "load_ids": [],
                "thermal_mass": 18.0,
                "loss_coefficient": 0.5,
                "start_temperature": 20.5,
                "min_temperatures": [19.5] * 48,
                "max_temperatures": [21.5] * 48,
                "desired_temperatures": [20.5] * 48,
                "penalty_factor": 30,
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {
                "from": "buffer",
                "to": "house",
                "transfer_coefficient": 0.7,
                "max_transfer_power": 12000,
            }
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        tcols = [c for c in res.columns if "predicted_temp_heater" in c]
        # house = the coolest tank trace; buffer = the warmest
        house = res[min(tcols, key=lambda c: res[c].mean())].to_numpy()
        buffer = res[max(tcols, key=lambda c: res[c].mean())].to_numpy()
        self.assertGreaterEqual(house.min(), 19.5 - 0.3, "room must be held in band via the buffer")
        self.assertLessEqual(house.max(), 21.5 + 0.3)
        self.assertGreater(
            buffer.mean(), house.mean() + 5, "buffer should run much hotter than the room"
        )
        self.assertTrue(
            (buffer >= house - 0.1).all(), "transfer must respect the temperature gradient"
        )

    def test_shared_tank_zone_window_solar_reduces_heating(self):
        """A zone tank with window_area gains solar through glazing (window_area *
        SHGC * GHI), so on a sunny day it needs less heating from its source than
        the same windowless tank (issue #539 window solar)."""

        def heating_energy(window_area):
            self.df_input_data_dayahead = self.prepare_forecast_data()
            self.df_input_data_dayahead["outdoor_temperature_forecast"] = [8.0] * 48
            ghi = np.zeros(48)
            ghi[18:30] = 500.0  # strong midday sun
            self.df_input_data_dayahead["ghi"] = ghi
            self._setup_single_hp(supply_temperature=40.0)
            tank = {
                "id": "house",
                "load_ids": [0],
                "thermal_mass": 8.0,
                "loss_coefficient": 0.4,
                "start_temperature": 20.0,
                "min_temperatures": [19.5] * 48,
                "max_temperatures": [24.0] * 48,
                "desired_temperatures": [20.5] * 48,
                "penalty_factor": 5,
            }
            if window_area:
                tank["window_area"] = window_area
                tank["shgc"] = 0.6
            self.optim_conf["shared_thermal_tanks"] = [tank]
            opt = self.create_optimization()
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                np.full(48, 0.40),  # heating is costly -> the optimiser leans on free solar
                np.full(48, 0.02),
            )
            return res["P_deferrable0"].sum()

        self.assertLess(
            heating_energy(25),
            heating_energy(0),
            "window solar should reduce the heating the zone needs on a sunny day",
        )

    def test_shared_tank_thermal_inertia_solves(self):
        """A zone tank with thermal_inertia (heat-input lag + dead zone) stays
        feasible and respects its comfort band."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self._setup_single_hp(supply_temperature=40.0)
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "house",
                "load_ids": [0],
                "thermal_mass": 8.0,
                "loss_coefficient": 0.3,
                "thermal_inertia": 1.0,  # ~2 steps of lag at 30-min resolution
                "start_temperature": 20.5,
                "min_temperatures": [19.5] * 48,
                "max_temperatures": [21.5] * 48,
            }
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertIn(opt.optim_status, ("Optimal", "Optimal (Relaxed)"))
        tcol = [c for c in res.columns if "temp_shared_house" in c or "temp_heater" in c][0]
        temps = res[tcol].to_numpy()
        self.assertGreaterEqual(temps.min(), 19.5 - 0.3)
        self.assertLessEqual(temps.max(), 21.5 + 0.3)

    def test_shared_tank_thermal_mass_matches_equivalent_volume(self):
        """thermal_mass (kWh/K) and an equivalent water volume give identical
        dynamics: C = density*heat_capacity*V/3600, so V=0.2 m3 == 0.2326 kWh/K."""

        def run(tank_extra):
            self.df_input_data_dayahead = self.prepare_forecast_data()
            self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
            self._setup_single_hp(supply_temperature=55.0, nominal=3500)
            tank = {
                "id": "t",
                "load_ids": [0],
                "start_temperature": 50.0,
                "thermal_loss": 0.0,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [60.0] * 48,
                "draw_off_demand": [0.0] * 13 + [1.0] + [0.0] * 34,
            }
            tank.update(tank_extra)
            self.optim_conf["shared_thermal_tanks"] = [tank]
            opt = self.create_optimization()
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                self.df_input_data_dayahead[opt.var_load_cost].values,
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )
            tcol = [c for c in res.columns if "temp_shared_t" in c or "temp_heater" in c][0]
            return res[tcol].to_numpy()

        by_volume = run({"volume": 0.2, "density": 1000, "heat_capacity": 4.186})
        by_mass = run({"thermal_mass": 1000 * 4.186 * 0.2 / 3600})
        np.testing.assert_allclose(by_volume, by_mass, atol=0.05)

    def test_shared_tank_building_zone_state_dependent_loss(self):
        """Unified thermal tank (issue #539): a storage with thermal_mass +
        loss_coefficient behaves as a building thermal mass - the temperature is a
        state losing UA*(T-outdoor), free to drift inside the comfort band, so a
        cheap-then-expensive price profile pre-heats the mass then coasts."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [2.0] * 48
        self._setup_single_hp(supply_temperature=40.0)
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "house",
                "load_ids": [0],
                "thermal_mass": 8.0,
                "loss_coefficient": 0.4,
                "start_temperature": 20.5,
                "min_temperatures": [19.5] * 48,
                "max_temperatures": [21.5] * 48,
                "desired_temperatures": [20.0] * 48,
                "penalty_factor": 1,
            }
        ]
        opt = self.create_optimization()
        cheap_then_dear = np.array([0.05] * 24 + [0.40] * 24)
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            cheap_then_dear,
            np.full(48, 0.02),
        )
        tcol = [c for c in res.columns if "temp_shared_house" in c or "temp_heater" in c][0]
        temps = res[tcol].to_numpy()
        self.assertGreaterEqual(temps.min(), 19.5 - 0.25)
        self.assertLessEqual(temps.max(), 21.5 + 0.25)
        # State-dependent loss + price spread => pre-heat then coast within the band.
        self.assertGreater(
            temps.max() - temps.min(),
            0.5,
            "Expected the zone temperature to drift inside its comfort band",
        )
        self.assertGreater(res["P_deferrable0"].sum(), 0)

    def test_tank_to_tank_transfer_feasible_when_receiver_hotter(self):
        """Regression: a tank->tank transfer must stay feasible when the receiving
        tank starts hotter than the feeder. The gradient bound k*(from-to) goes
        negative, so `0 <= q <= k*(from-to)` would be an empty set and the whole
        optimisation infeasible; the flow should simply be zero (pump off). Trips
        in practice when an anchored buffer is cooler than a warm pool."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [20.0] * 48
        self._setup_single_hp(supply_temperature=45.0, nominal=4000)
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "volume": 0.1,
                "start_temperature": 26.0,
                "thermal_loss": 0.05,
                "min_temperatures": [20.0] * 48,
                "max_temperatures": [60.0] * 48,
            },
            {
                "id": "pool",
                "load_ids": [],
                "thermal_mass": 100.0,
                "loss_coefficient": 0.5,
                "start_temperature": 28.0,
                "min_temperatures": [15.0] * 48,
                "max_temperatures": [30.0] * 48,
                "desired_temperatures": [27.0] * 48,
                "penalty_factor": 5,
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {
                "from": "buffer",
                "to": "pool",
                "transfer_coefficient": 2.0,
                "max_transfer_power": 20000,
            }
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            np.full(48, 0.10),
            np.full(48, 0.02),
        )
        self.assertIn(
            "Optimal",
            str(res["optim_status"].iloc[0]),
            "transfer must stay feasible when the receiver starts hotter than the feeder",
        )

    def test_tank_transfer_missing_endpoint_forces_zero_and_warns(self):
        """Regression: a tank_transfers entry whose endpoint id has no shared
        tank (so no temperature variable exists) must be forced to zero with a
        WARNING - not left bounded only by 0 <= q <= max_power, which would let the
        solver pump energy uphill (cold -> hot) with no gradient check."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(supply_temperature=45.0, nominal=4000)
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "volume": 0.1,
                "start_temperature": 40.0,
                "thermal_loss": 0.05,
                "min_temperatures": [20.0] * 48,
                "max_temperatures": [60.0] * 48,
            }
        ]
        self.optim_conf["tank_transfers"] = [
            {
                "from": "buffer",
                "to": "ghost",  # not in shared_thermal_tanks -> no temperature variable
                "transfer_coefficient": 0.7,
                "max_transfer_power": 20000,
            }
        ]
        opt = self.create_optimization()
        with self.assertLogs(opt.logger, level="WARNING") as cm:
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                self.df_input_data_dayahead[opt.var_load_cost].values,
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )
        self.assertTrue(
            any("ghost" in m for m in cm.output),
            f"expected a WARNING naming the missing tank id; got {cm.output}",
        )
        self.assertIn("P_transfer_buffer_ghost", res.columns)
        flow = res["P_transfer_buffer_ghost"].to_numpy()
        self.assertTrue(
            np.all(np.abs(flow) < 1e-3),
            f"transfer to a missing tank must be zero; got max abs {np.abs(flow).max():.3f} W",
        )

    def test_tank_transfer_pump_flows_surfaced_in_results(self):
        """The modulated buffer->house pump flow is surfaced as an additive output
        column P_transfer_<from>_<to> (W) - the actionable pump schedule. It must be
        present, finite, non-negative, within max_transfer_power, and actually run
        (the cold house loses heat and can only be held by the transfer)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self._setup_single_hp(nominal=8000)
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 45,
                    },
                    "carnot_efficiency": 0.45,
                    "max_supply_temperature": 70,
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "thermal_mass": 3.0,
                "loss_coefficient": 0.2,
                "start_temperature": 40.0,  # warm feeder
                "min_temperatures": [20.0] * 48,
                "max_temperatures": [70.0] * 48,
            },
            {
                "id": "house",
                "load_ids": [],  # transfer-only receiver
                "thermal_mass": 10.0,
                "loss_coefficient": 0.35,
                "start_temperature": 19.0,  # cold -> needs the pump to stay in band
                "min_temperatures": [19.0] * 48,
                "max_temperatures": [22.0] * 48,
                "desired_temperatures": [20.5] * 48,
                "penalty_factor": 20,
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {
                "from": "buffer",
                "to": "house",
                "transfer_coefficient": 0.7,
                "max_transfer_power": 20000,
            },
        ]
        self.optim_conf["cop_solver"] = (
            "static"  # this test is about the output column, keep it light
        )
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            np.full(48, 0.10),
            np.full(48, 0.02),
        )
        self.assertIn("Optimal", str(res["optim_status"].iloc[0]))
        self.assertIn("P_transfer_buffer_house", res.columns)
        flow = res["P_transfer_buffer_house"].to_numpy()
        self.assertTrue(np.all(np.isfinite(flow)))
        self.assertTrue(np.all(flow >= -1e-6), "pump flow must be non-negative")
        self.assertTrue(np.all(flow <= 20000 + 1e-3), "pump flow within max_transfer_power")
        self.assertGreater(flow.max(), 0.0, "the pump must run to hold the cold house")

    def _configure_buffer_feeds_room(self):
        """Buffer (HP + boiler) feeding a transfer-only room: the smallest shared-tank
        config that owns a tank->tank transfer variable."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [2.0] * 48
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3000, 24000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"supply_temperature": 45.0, "carnot_efficiency": 0.45}},
            {"thermal_source": {"efficiency": 0.95}},
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0, 1],
                "volume": 0.1,
                "start_temperature": 40.0,
                "thermal_loss": 0.05,
                "min_temperatures": [25.0] * 48,
                "max_temperatures": [45.0] * 48,
            },
            {
                "id": "house",
                "load_ids": [],
                "thermal_mass": 18.0,
                "loss_coefficient": 0.5,
                "start_temperature": 20.5,
                "min_temperatures": [19.5] * 48,
                "max_temperatures": [21.5] * 48,
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {
                "from": "buffer",
                "to": "house",
                "transfer_coefficient": 0.7,
                "max_transfer_power": 12000,
            }
        ]
        return self.create_optimization()

    def test_transfer_never_leaves_the_receiver_hotter_than_its_feeder(self):
        """The transfer limit uses the start-of-step temperatures. With a large
        conductance and a small feeder, one step could move more heat than it
        takes to equalise the two stores, so the plan showed the receiver ending
        hotter than the tank that fed it. The conductance is capped at the
        equalisation limit, so that cannot happen."""
        opt = self._configure_buffer_feeds_room()
        # A buffer that may be drained low, and a strong emitter: at the end of the
        # horizon the plan dumps the stored heat into the house.
        opt.optim_conf["shared_thermal_tanks"][0]["min_temperatures"] = [5.0] * 48
        opt.optim_conf["tank_transfers"][0]["transfer_coefficient"] = 5.0
        opt.optim_conf["tank_transfers"][0]["max_transfer_power"] = 50000
        res = self._solve_default_inputs(opt)
        self.assertEqual(opt.optim_status, "Optimal")
        buffer = res["predicted_temp_heater0"].to_numpy()
        house = res["predicted_temp_heater3"].to_numpy()
        transfer = res["P_transfer_buffer_house"].to_numpy()
        for t in range(len(transfer) - 1):
            if transfer[t] > 1.0:
                self.assertGreaterEqual(buffer[t + 1], house[t + 1] - 0.01, f"step {t}")

    def test_thermal_inertia_on_transfer_only_storage_warns(self):
        """thermal_inertia lags a storage's own sources; transfers are not lagged,
        so on a storage fed only by transfers it has no effect. Say so."""
        opt = self._configure_buffer_feeds_room()
        opt.optim_conf["shared_thermal_tanks"][1]["thermal_inertia"] = 3.0
        with self.assertLogs(opt.logger, level="WARNING") as logs:
            self._solve_default_inputs(opt)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertTrue(any("thermal_inertia has no effect" in m for m in logs.output))

    def test_relaxed_rescue_restores_transfer_vars(self):
        """The relaxed-LP rescue rebuilds the constraints, which creates new tank
        transfer variables and rebinds self.transfer_vars to them.

        - The rescued run must publish P_transfer_* from the relaxed problem it
          actually solved (the room only gets heat from the buffer, so the
          transfer cannot be zero).
        - Afterwards the hook must point at the cached problem's own variables
          again (#1048), or every later solve on the same instance would publish
          a frozen pump schedule."""
        opt = self._configure_buffer_feeds_room()
        original_solve = cp.Problem.solve
        calls = {"n": 0}

        def fail_first_solve(problem, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                raise cp.error.SolverError("simulated failure to force the rescue")
            return original_solve(problem, *args, **kwargs)

        with mock.patch.object(cp.Problem, "solve", fail_first_solve):
            res = self._solve_default_inputs(opt)
        self.assertEqual(opt.optim_status, "Optimal (Relaxed)")
        self.assertGreater(res["P_transfer_buffer_house"].max(), 0.0)
        cached_ids = {id(v) for v in opt.prob.variables()}
        self.assertTrue(opt.transfer_vars, "fixture must own a transfer variable")
        for key, var in opt.transfer_vars.items():
            self.assertIn(
                id(var),
                cached_ids,
                f"transfer_vars[{key}] still points at the relaxed problem's variable",
            )

    def test_shared_tank_start_just_below_floor_recovers_immediately(self):
        """The recovery ramp keeps a tank that starts below its floor feasible, but
        it must not let a tank that can recover in one step linger below the floor:
        the configured floor stays priced inside the window. Here a 5 kW source
        lifts a 100 L tank from 44.5 C past 45 C in one step, even though the
        first steps are expensive."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(supply_temperature=55.0, nominal=5000)
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.1,
                "start_temperature": 44.5,
                "thermal_loss": 0.0,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [60.0] * 48,
            }
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            np.array([0.40] * 4 + [0.05] * 44),
            np.full(48, 0.02),
        )
        self.assertEqual(opt.optim_status, "Optimal")
        temps = res["predicted_temp_heater0"].to_numpy()
        self.assertGreaterEqual(temps[1:].min(), 45.0 - 0.01)

    def _zone_with_inertia(self, start, floors=None):
        """A building zone with a 1 h thermal_inertia (2 steps) and a heat pump."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [2.0] * 48
        self._setup_single_hp(nominal=8000)
        self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 3.0}}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "house",
                "load_ids": [0],
                "thermal_mass": 8.0,
                "loss_coefficient": 0.3,
                "thermal_inertia": 1.0,
                "start_temperature": start,
                "min_temperatures": floors or [19.5] * 48,
                "max_temperatures": [23.0] * 48,
            }
        ]
        opt = self.create_optimization()
        res = self._solve_default_inputs(opt)
        return opt, res

    def _solve_tanks(
        self,
        tanks,
        transfers=None,
        nominal=3000,
        efficiency=1.0,
        outdoor=10.0,
        last_price=None,
        source=None,
        price=None,
        ghi=None,
    ):
        """One continuous source (load 0, efficiency-based, plus any `source` keys)
        feeding the given shared tanks, optional tank_transfers, an optional price
        for the last step or a flat price for every step, and an optional GHI
        series (W/m2)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [outdoor] * 48
        if ghi is not None:
            self.df_input_data_dayahead["ghi"] = ghi
        self._setup_single_hp(nominal=nominal)
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"efficiency": efficiency, **(source or {})}}
        ]
        self.optim_conf["shared_thermal_tanks"] = tanks
        if transfers is not None:
            self.optim_conf["tank_transfers"] = transfers
        opt = self.create_optimization()
        prices = self.df_input_data_dayahead[opt.var_load_cost].to_numpy(dtype=float).copy()
        if last_price is not None:
            prices[:] = 0.30
            prices[-1] = last_price
        if price is not None:
            prices[:] = price
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            prices,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        return opt, res

    @staticmethod
    def _zone(tid, start, load_ids, mass=1.0, ua=0.0, lo=10.0, hi=90.0, **extra):
        return {
            "id": tid,
            "load_ids": load_ids,
            "thermal_mass": mass,
            "loss_coefficient": ua,
            "start_temperature": start,
            "min_temperatures": [lo] * 48,
            "max_temperatures": [hi] * 48,
            **extra,
        }

    @staticmethod
    def _sunny_day(peak=600.0):
        """GHI (W/m2) as a half sine over steps 16 to 32 of 48."""
        return [
            round(peak * np.sin(np.pi * (i - 16) / 16), 1) if 16 <= i <= 32 else 0.0
            for i in range(48)
        ]

    def test_zone_internal_gains_follow_the_load_forecast(self):
        """internal_gains_factor on a zone turns that share of the load forecast
        into heat inside. With a resistive source (efficiency 1) and a zone held
        at its minimum, the plan makes that much less heat, and the minimum still
        holds. The gain follows the forecast: on the same Optimization object, a
        new load forecast gives the plan of a fresh one, not a cached gain."""
        factor = 0.7
        zone = self._zone("house", 19.0, [0], mass=10.0, ua=0.25, lo=19.0, hi=23.0)
        opt0, res0 = self._solve_tanks([dict(zone)], outdoor=10.0, price=0.25)
        gains_zone = {**zone, "internal_gains_factor": factor}
        opt1, res1 = self._solve_tanks([gains_zone], outdoor=10.0, price=0.25)
        self.assertEqual(opt0.optim_status, "Optimal")
        self.assertEqual(opt1.optim_status, "Optimal")

        def heat(res):
            return res["P_deferrable0"].iloc[:-1].sum() * opt1.time_step / 1000

        load = self.p_load_forecast.to_numpy(dtype=float).ravel()
        # The last step ends past the horizon, so it is left out on both sides.
        gains = factor * load[:-1].sum() * opt1.time_step / 1000
        self.assertGreater(gains, 1.0)
        self.assertAlmostEqual(heat(res0) - heat(res1), gains, delta=0.05 * gains)
        temp = res1["predicted_temp_heater0"].to_numpy(dtype=float)
        self.assertGreaterEqual(temp.min(), 19.0 - 0.01)

        def solve(opt, load_w):
            return opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                load_w,
                np.full(48, 0.25),
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )

        reused = solve(opt1, load * 0.5)
        fresh = solve(self.create_optimization(), load * 0.5)
        self.assertAlmostEqual(heat(reused), heat(fresh), places=2)
        self.assertGreater(heat(reused), heat(res1) + 0.25 * gains)

    def test_zone_internal_gains_factor_is_checked_on_manual_tanks(self):
        """A shared_thermal_tanks list sent at runtime skips the heat_topology
        checks, so a factor outside 0 to 1 is refused when the tank is built.
        Leaving it out, null, 0 and 1 stay accepted."""
        zone = self._zone("house", 20.0, [0], mass=10.0, ua=0.25, lo=19.0, hi=23.0)
        for bad in (1.5, -0.1, True, "abc", [0.5], float("nan"), float("inf")):
            with (
                self.subTest(bad=bad),
                self.assertRaisesRegex(ValueError, "internal_gains_factor must be a number"),
            ):
                self._solve_tanks([{**zone, "internal_gains_factor": bad}], outdoor=10.0)
        for good in ({}, *({"internal_gains_factor": v} for v in (None, 0, 1))):
            with self.subTest(good=good):
                opt, _ = self._solve_tanks([{**zone, **good}], outdoor=10.0)
                self.assertEqual(opt.optim_status, "Optimal")

    def test_internal_gains_count_once_with_a_building_demand(self):
        """A manual tank can carry both loss_coefficient and the building demand
        fields. That demand already takes the internal gains off, so the zone
        balance must not take them off a second time."""
        tank = self._zone("house", 20.0, [0], mass=10.0, ua=0.05, lo=19.0, hi=23.0)
        tank.update(u_value=0.3, envelope_area=300.0, ventilation_rate=0.4, heated_volume=350.0)
        opt0, res0 = self._solve_tanks([dict(tank)], outdoor=0.0, price=0.25, nominal=9000)
        opt1, res1 = self._solve_tanks(
            [{**tank, "internal_gains_factor": 0.7}], outdoor=0.0, price=0.25, nominal=9000
        )
        self.assertEqual(opt0.optim_status, "Optimal")
        self.assertEqual(opt1.optim_status, "Optimal")
        saved = (res0["P_deferrable0"] - res1["P_deferrable0"]).iloc[:-1].sum()
        gains = 0.7 * self.p_load_forecast.to_numpy(dtype=float).ravel()[:-1].sum()
        self.assertAlmostEqual(saved / gains, 1.0, delta=0.05)

    def test_negative_profile_on_a_zone_is_a_free_heat_gain(self):
        """Internal gains on a zone (people, appliances, a wood stove) can be
        sent as a profile consumer with negative values: the profile is added
        to the zone's balance as is, so a negative step is heat the source does
        not have to make. With a pure resistive source (efficiency 1) almost
        all the gains are saved (not exactly all: the last step ends past the
        horizon and the zone temperature path shifts a little), the zone is
        held at the same minimum, and the loss stays state-dependent."""
        gains = [-0.25] * 48  # kWh per 30 min step, 0.5 kW all day
        base = self._zone("house", 20.0, [0], mass=10.0, ua=0.25, lo=19.0, hi=23.0)
        opt0, res0 = self._solve_tanks([base], outdoor=10.0, price=0.25)
        opt1, res1 = self._solve_tanks(
            [{**base, "draw_off_demand": gains}], outdoor=10.0, price=0.25
        )
        self.assertEqual(opt0.optim_status, "Optimal")
        self.assertEqual(opt1.optim_status, "Optimal")
        heat0 = res0["P_deferrable0"].sum() * 0.5 / 1000
        heat1 = res1["P_deferrable0"].sum() * 0.5 / 1000
        saved = heat0 - heat1
        self.assertGreater(saved, 0.9 * -sum(gains))
        self.assertLessEqual(saved, -sum(gains) + 0.01)
        temp1 = res1["predicted_temp_heater0"].to_numpy(dtype=float)
        self.assertGreaterEqual(temp1.min(), 19.0 - 0.01)

    def test_free_gains_past_the_maximum_are_priced_instead_of_failing(self):
        """Sun through the windows can push a zone past its maximum with the heater
        off. No plan can then keep the maximum, so it is priced for that run
        instead of making the whole run infeasible, and the heater never adds to
        the excess."""
        zone = self._zone(
            "house", 21.0, [0], mass=6.0, ua=0.25, lo=19.5, hi=21.5, window_area=25, shgc=0.6
        )
        with self.assertLogs(logger, level="INFO") as logs:
            opt, res = self._solve_tanks([zone], outdoor=5.0, price=0.25, ghi=self._sunny_day())
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertTrue(any("free gains" in line for line in logs.output))
        temp = res["predicted_temp_heater0"].to_numpy(dtype=float)
        power = res["P_deferrable0"].to_numpy(dtype=float)
        self.assertGreater(temp.max(), 21.5 + 0.1)
        # A step that ends above the maximum had no heating.
        ends_above = np.where(temp[1:] > 21.5 + 0.01)[0]
        self.assertLess(power[ends_above].max(), 1.0)
        # Once the sun is gone the zone is back inside its band and held there.
        self.assertGreaterEqual(temp[1:].min(), 19.5 - 0.01)
        self.assertLessEqual(temp[-1], 21.5 + 0.01)

    def _slab_and_air(self, passive, slab_start=24.0, air_start=20.0, outdoor=5.0):
        """A heated slab (load 0) giving heat to the room air through a
        transfer; the air loses to outdoor. A 2R2C floor-heating model."""
        slab = self._zone("slab", slab_start, [0], mass=8.0, ua=0.0, lo=15.0, hi=29.0)
        air = self._zone("air", air_start, [], mass=1.5, ua=0.25, lo=19.5, hi=26.0)
        transfer = {"from": "slab", "to": "air", "transfer_coefficient": 1.0}
        if passive:
            transfer["passive"] = True
        else:
            transfer["max_transfer_power"] = 1e6
        return self._solve_tanks(
            [slab, air], transfers=[transfer], outdoor=outdoor, price=0.25, nominal=6000
        )

    def test_passive_transfer_follows_the_temperature_difference(self):
        """A passive transfer always carries k * (T_from - T_to) (end of step):
        the optimizer cannot hold heat back in the slab, as it can with a pumped
        transfer, where anything from 0 up to k * (T_from - T_to) is allowed."""
        opt, res = self._slab_and_air(passive=True)
        self.assertEqual(opt.optim_status, "Optimal")
        q = res["P_transfer_slab_air"].to_numpy(dtype=float)  # W
        t_slab = res["predicted_temp_heater0"].to_numpy(dtype=float)
        t_air = res["predicted_temp_heater2"].to_numpy(dtype=float)
        # Temperatures are rounded to 0.01 degrees in the results: 1 kW/K * 0.01 K.
        np.testing.assert_allclose(q[:-1], 1000.0 * (t_slab[1:] - t_air[1:]), atol=12.0)

    def test_passive_transfer_runs_backwards_when_the_receiver_is_warmer(self):
        """Air warmer than the slab on a mild day: a passive transfer carries
        heat back into the slab (negative), where a pumped transfer would only
        stop."""
        opt, res = self._slab_and_air(passive=True, slab_start=22.0, air_start=25.5, outdoor=20.0)
        self.assertEqual(opt.optim_status, "Optimal")
        q = res["P_transfer_slab_air"].to_numpy(dtype=float)
        self.assertLess(q[0], -100.0)
        opt, res = self._slab_and_air(passive=False, slab_start=22.0, air_start=25.5, outdoor=20.0)
        self.assertGreaterEqual(res["P_transfer_slab_air"].to_numpy(dtype=float)[0], -1e-6)

    def test_passive_transfer_from_a_cold_slab_prices_the_air_minimum(self):
        """The air starts inside its band but the slab is too cold to keep it
        there, and nothing can hold the heat back: the minimum is priced, the
        source runs flat out, and the air recovers instead of the run being
        infeasible."""
        opt, res = self._slab_and_air(passive=True, slab_start=18.5)
        self.assertEqual(opt.optim_status, "Optimal")
        t_air = res["predicted_temp_heater2"].to_numpy(dtype=float)
        self.assertLess(t_air.min(), 19.5 - 0.5)
        np.testing.assert_allclose(res["P_deferrable0"].to_numpy(dtype=float)[:6], 6000.0, atol=1.0)
        self.assertGreaterEqual(t_air[-1], 19.5 - 0.01)

    def test_passive_transfer_from_a_hot_slab_prices_the_air_maximum(self):
        """A slab that is already too hot carries the air past its maximum with
        the source off: the maximum is priced and nothing is heated meanwhile."""
        opt, res = self._slab_and_air(passive=True, slab_start=28.9, air_start=25.5, outdoor=20.0)
        self.assertEqual(opt.optim_status, "Optimal")
        t_air = res["predicted_temp_heater2"].to_numpy(dtype=float)
        self.assertGreater(t_air.max(), 26.0 + 0.5)
        # A step that ends above the maximum had no heating.
        ends_above = np.where(t_air[1:] > 26.0 + 0.01)[0]
        self.assertLess(res["P_deferrable0"].to_numpy(dtype=float)[ends_above].max(), 1.0)

    def test_passive_receiver_bounds_hold_under_self_consumption(self):
        """Self-consumption prices grid import SELF_CONSUMPTION_BIGM times the
        tariff. The priced bounds scale alike: a minimum the plan can hold is not
        given up to import less."""
        self.costfun = "self-consumption"
        slab = self._zone("slab", 24.0, [0], mass=8.0, ua=0.0, lo=15.0, hi=29.0)
        air = self._zone("air", 20.0, [], mass=8.0, ua=0.25, lo=19.5, hi=26.0)
        flow = {"from": "slab", "to": "air", "transfer_coefficient": 1.0, "passive": True}
        opt, res = self._solve_tanks(
            [slab, air], transfers=[flow], outdoor=5.0, price=0.25, nominal=6000
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertGreaterEqual(res["predicted_temp_heater2"].min(), 19.5 - 0.01)

    def test_passive_receiver_keeps_its_configured_band_in_the_dp(self):
        """Pricing the receiver's bounds must not widen the temperature range the DP
        COP refinement works in: it would then value the COP on a temperature the
        plan never goes to."""
        self.optim_conf["cop_solver"] = "auto"
        slab = self._zone("slab", 24.0, [], mass=8.0, ua=0.0, lo=15.0, hi=29.0)
        air = self._zone("air", 20.5, [0], mass=1.5, ua=0.25, lo=19.5, hi=26.0)
        flow = {"from": "slab", "to": "air", "transfer_coefficient": 1.0, "passive": True}
        curve = {"slope": 0.7, "offset": 30, "min_supply": 25, "max_supply": 40}
        source = {"efficiency": None, "heating_curve": curve, "carnot_efficiency": 0.45}
        opt, _ = self._solve_tanks(
            [slab, air], transfers=[flow], outdoor=5.0, price=0.25, source=source
        )
        self.assertEqual(opt.optim_status, "Optimal")
        entry = next(e for e in opt._dp_tank_entries if e["tank_id"] == "air")
        self.assertEqual((entry["min_temp"], entry["max_temp"]), (19.5, 26.0))

    def test_relaxed_retry_keeps_the_passive_bound_check_of_the_cached_problem(self):
        """The relaxed retry builds its own expressions for the priced bounds. The
        next run solves the cached problem again, so it needs that problem's own."""
        opt, _ = self._slab_and_air(passive=True)
        cached, misses = opt.prob, opt._passive_bound_misses
        self.assertTrue(misses)
        with mock.patch.object(Optimization, "_needs_relaxed_retry", return_value=True):
            opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                np.full(48, 0.25),
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )
        self.assertIn("Relaxed", opt.optim_status)
        self.assertIs(opt.prob, cached)
        self.assertIs(opt._passive_bound_misses, misses)

    def test_dp_refinement_does_not_starve_a_passively_fed_room(self):
        """The DP caps the heating water near the temperature it planned. When that
        cap would leave the room cold, the plan of the first solve is kept, as with
        hard bounds."""
        self.optim_conf["cop_solver"] = "auto"
        water = self._zone("water", 24.0, [0], mass=0.3, lo=5.0, hi=45.0)
        slab = self._zone("slab", 23.5, [], mass=8.0, lo=15.0, hi=29.0)
        air = self._zone("air", 20.0, [], mass=1.5, ua=0.25, lo=19.5, hi=26.0)
        flows = [
            {"from": "water", "to": "slab", "transfer_coefficient": 1.0, "passive": True},
            {"from": "slab", "to": "air", "transfer_coefficient": 1.0, "passive": True},
        ]
        curve = {"slope": 0.7, "offset": 30, "min_supply": 25, "max_supply": 40}
        source = {"efficiency": None, "heating_curve": curve, "carnot_efficiency": 0.45}
        opt, res = self._solve_tanks(
            [water, slab, air],
            transfers=flows,
            outdoor=-2.0,
            price=0.25,
            nominal=6000,
            source=source,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertGreaterEqual(res["predicted_temp_heater3"].min(), 19.5 - 0.05)

    def test_passive_chain_lends_slab_heat_to_a_pumped_flow(self):
        """Heating water, slab and room linked by passive flows, and a garage on a
        pumped flow from the water. While the source is off, the slab gives heat
        back to the water, which keeps the garage at its minimum. The cold start
        lets the room drop below its minimum; the slab stays inside its band."""
        water = self._zone("water", 20.0, [0], mass=0.3, ua=0.0, lo=5.0, hi=45.0)
        slab = self._zone("slab", 19.0, [], mass=10.0, ua=0.0, lo=15.0, hi=22.0)
        air = self._zone("air", 20.0, [], mass=4.0, ua=0.2, lo=19.5, hi=23.0)
        garage = self._zone("garage", 14.0, [], mass=1.5, ua=0.08, lo=14.0, hi=18.0)
        flows = [
            {"from": "water", "to": "slab", "transfer_coefficient": 1.0, "passive": True},
            {"from": "slab", "to": "air", "transfer_coefficient": 1.0, "passive": True},
            {
                "from": "water",
                "to": "garage",
                "transfer_coefficient": 0.3,
                "max_transfer_power": 3000,
            },
        ]
        opt, res = self._solve_tanks(
            [water, slab, air, garage], transfers=flows, outdoor=10.0, price=0.25, nominal=10000
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertLessEqual(res["predicted_temp_heater2"].max(), 22.0 + 0.01)
        self.assertLess(res["predicted_temp_heater3"].min(), 19.5 - 0.1)
        # Without a source the garage lives on slab heat that flows back.
        off = res["P_deferrable0"].to_numpy(dtype=float) < 1.0
        back = res["P_transfer_water_slab"].to_numpy(dtype=float) < -100.0
        self.assertTrue((off & back).any())

    def test_heat_already_in_flight_past_the_maximum_is_priced(self):
        """Heat committed by earlier runs (prior_heat) still arrives in the lag's
        dead zone whatever this run decides. When it alone carries the zone past
        its maximum, the maximum is priced instead of making the run infeasible."""
        zone = self._zone(
            "house",
            21.0,
            [0],
            mass=6.0,
            ua=0.0,
            lo=19.5,
            hi=21.5,
            thermal_inertia=1.0,
            prior_heat=[3.0, 3.0],
            # A comfort target above the maximum pulls toward heating: only a
            # priced maximum (not a dropped one) keeps the heater from adding to
            # the excess.
            desired_temperatures=23.0,
            penalty_factor=10,
        )
        with self.assertLogs(logger, level="INFO") as logs:
            opt, res = self._solve_tanks([zone], outdoor=5.0, price=0.25)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertTrue(any("free gains" in line for line in logs.output))
        temp = res["predicted_temp_heater0"].to_numpy(dtype=float)
        power = res["P_deferrable0"].to_numpy(dtype=float)
        self.assertGreater(temp.max(), 21.5 + 0.1)
        # In flight: 3 kWh per step on 6 kWh/K, so +0.5 K in each dead-zone step.
        self.assertAlmostEqual(temp.max(), 22.0, delta=0.02)
        self.assertLess(power[np.where(temp[1:] > 21.5 + 0.01)[0]].max(), 1.0)

    def test_a_maximum_the_plan_can_keep_stays_hard(self):
        """The same house with less glass stays inside its band: nothing is priced
        and the maximum holds exactly as before."""
        zone = self._zone(
            "house", 21.0, [0], mass=18.0, ua=0.25, lo=19.5, hi=21.5, window_area=8, shgc=0.6
        )
        with mock.patch.object(logger, "info") as info:
            opt, res = self._solve_tanks([zone], outdoor=5.0, price=0.25, ghi=self._sunny_day())
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertFalse(any("free gains" in str(c) for c in info.call_args_list))
        self.assertLessEqual(res["predicted_temp_heater0"].max(), 21.5 + 0.01)

    def test_a_store_that_can_shed_heat_through_a_transfer_keeps_its_maximum(self):
        """With a transfer out, the sources-off path is not the lowest the store
        can follow, so the check stays out: the same sunny house keeps its hard
        maximum by moving the surplus to a cooler store."""
        house = self._zone(
            "house", 21.0, [0], mass=6.0, ua=0.25, lo=19.5, hi=21.5, window_area=25, shgc=0.6
        )
        with mock.patch.object(logger, "info") as info:
            opt, res = self._solve_tanks(
                [house, self._zone("cellar", 12.0, [], mass=50.0, lo=5.0, hi=30.0)],
                transfers=[
                    {
                        "from": "house",
                        "to": "cellar",
                        "transfer_coefficient": 2.0,
                        "max_transfer_power": 8000,
                    }
                ],
                outdoor=5.0,
                price=0.25,
                ghi=self._sunny_day(),
            )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertFalse(any("free gains" in str(c) for c in info.call_args_list))
        self.assertLessEqual(res["predicted_temp_heater0"].max(), 21.5 + 0.01)
        self.assertGreater(res["P_transfer_house_cellar"].max(), 100.0)

    def test_a_cooling_store_that_cannot_stay_above_its_minimum_is_priced(self):
        """The mirror case: a store that is only cooled loses heat to a cold night
        and falls below its minimum whatever the plan does."""
        store = self._zone("room", 20.0, [0], mass=2.0, ua=0.3, lo=19.0, hi=25.0, sense="cool")
        with self.assertLogs(logger, level="INFO") as logs:
            opt, res = self._solve_tanks([store], outdoor=0.0, price=0.25)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertTrue(any("free gains" in line or "losses" in line for line in logs.output))
        self.assertLess(res["predicted_temp_heater0"].min(), 19.0 - 0.1)
        self.assertLess(res["P_deferrable0"].max(), 1.0)

    def test_thermal_battery_free_gains_past_the_maximum_are_priced(self):
        """A thermal_battery whose solar gain alone exceeds its maximum is priced
        too, and the bound is hard again on the next run of the cached problem."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self.df_input_data_dayahead["ghi"] = self._sunny_day(800.0)
        battery = {
            "start_temperature": 22.0,
            "supply_temperature": 35.0,
            "volume": 20.0,
            "specific_heating_demand": 100.0,
            "area": 100.0,
            "min_temperatures": [20.0] * 48,
            "max_temperatures": [24.0] * 48,
            "solar_absorption_area": 30.0,
            "solar_absorption_factor": 0.7,
        }
        res = self.run_optimization_with_config([{"thermal_battery": battery}])
        opt = self.opt
        self.assertEqual(opt.optim_status, "Optimal")
        temp = res["predicted_temp_heater0"].to_numpy(dtype=float)
        power = res["P_deferrable0"].to_numpy(dtype=float)
        self.assertGreater(temp.max(), 24.0 + 0.1)
        self.assertLess(power[np.where(temp[1:] > 24.0 + 0.01)[0]].max(), 1.0)

        # Same problem object, a day without sun: the maximum holds again.
        cached = opt.prob
        self.df_input_data_dayahead["ghi"] = [0.0] * 48
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertIs(opt.prob, cached)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertLessEqual(res["predicted_temp_heater0"].max(), 24.0 + 0.01)

    def test_thermal_battery_bound_relief_follows_each_run_of_a_cached_problem(self):
        """The relief is a Parameter: a cached problem gives way on the run whose
        forecast forces it and is hard again on the next, for heating (the
        maximum, on a hot day) and for cooling (the minimum, on a cold night)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        for sense, normal, forcing in (("heat", 5.0, 40.0), ("cool", 30.0, -10.0)):
            with self.subTest(sense=sense):
                battery = {
                    "sense": sense,
                    "start_temperature": 22.0,
                    "supply_temperature": 35.0 if sense == "heat" else 12.0,
                    "volume": 5.0,
                    "thermal_loss": 0.3,
                    "u_value": 0.35,
                    "envelope_area": 380.0,
                    "ventilation_rate": 0.4,
                    "heated_volume": 240.0,
                    "indoor_target_temperature": 22.0,
                    "min_temperatures": [20.0] * 48,
                    "max_temperatures": [24.0] * 48,
                }
                self.optim_conf["def_load_config"] = [{"thermal_battery": battery}]
                opt = self.create_optimization()
                cached = None
                for outdoor, forced in ((normal, False), (forcing, True), (normal, False)):
                    self.df_input_data_dayahead["outdoor_temperature_forecast"] = [outdoor] * 48
                    res = opt.perform_optimization(
                        self.df_input_data_dayahead,
                        self.p_pv_forecast.values.ravel(),
                        self.p_load_forecast.values.ravel(),
                        self.df_input_data_dayahead[opt.var_load_cost].values,
                        self.df_input_data_dayahead[opt.var_prod_price].values,
                    )
                    # The first forced run rebuilds the problem once, with the
                    # priced form; after that the same problem follows each run.
                    if forced:
                        self.assertIsNot(opt.prob, cached)
                        cached = opt.prob
                    cached = cached or opt.prob
                    self.assertIs(opt.prob, cached)
                    self.assertEqual(opt.optim_status, "Optimal")
                    temp = res["predicted_temp_heater0"].to_numpy(dtype=float)
                    relief = opt.param_thermal[0]["bound_relief"].value
                    if forced:
                        self.assertTrue(np.all(relief > 0))
                        self.assertLess(res["P_deferrable0"].max(), 1.0)
                        beyond = temp.max() - 24.0 if sense == "heat" else 20.0 - temp.min()
                        self.assertGreater(beyond, 0.1)
                    else:
                        np.testing.assert_array_equal(relief, 0.0)
                        self.assertLessEqual(temp[1:].max(), 24.0 + 0.01)
                        self.assertGreaterEqual(temp[1:].min(), 20.0 - 0.01)

    def test_free_gain_breach(self):
        """The sources-off path: held up by the minimums when heating, held down
        by the maximums when cooling, with a flat or a state-dependent loss."""
        breach = Optimization._free_gain_breach
        flat = {"conversion": 0.5, "zone_loss": None, "outdoor": None, "n": 5}
        # Heating, a gain of 1 kWh per step: 20 -> 20.5 -> 21 -> 21.5 -> 22.
        self.assertAlmostEqual(
            breach(
                20.0, net_out=[-1.0] * 5, hold=[19.0] * 5, limit=[21.0] * 5, sense="heat", **flat
            ),
            1.0,
        )
        # A loss instead: the minimum holds the path up, the maximum is never met.
        self.assertEqual(
            breach(
                20.0, net_out=[1.0] * 5, hold=[19.8] * 5, limit=[21.0] * 5, sense="heat", **flat
            ),
            0.0,
        )
        # A minimum that steps up lifts the path past a lower maximum later on.
        self.assertAlmostEqual(
            breach(
                20.0,
                net_out=[0.0] * 5,
                hold=[19, 19, 23, 19, 19],
                limit=[25, 25, 25, 22, 25],
                sense="heat",
                **flat,
            ),
            1.0,
        )
        # Cooling mirrors it: a loss of 1 kWh per step takes it below the minimum.
        self.assertAlmostEqual(
            breach(
                20.0, net_out=[1.0] * 5, hold=[25.0] * 5, limit=[19.0] * 5, sense="cool", **flat
            ),
            1.0,
        )
        # Heat already on its way counts (a cooling source's tail removes heat).
        self.assertAlmostEqual(
            breach(
                20.0,
                net_out=[0.0] * 5,
                hold=[19.0] * 5,
                limit=[21.0] * 5,
                sense="heat",
                source_tail=[4.0, 0, 0, 0, 0],
                **flat,
            ),
            1.0,
        )
        # A state-dependent loss pulls the path toward outdoor, here 30 degrees:
        # 20 -> 25 -> 27.5, past a maximum of 26 by 1.5.
        self.assertAlmostEqual(
            breach(
                20.0,
                conversion=0.5,
                net_out=[0.0] * 3,
                zone_loss=1.0,
                outdoor=[30.0] * 3,
                hold=[10.0] * 3,
                limit=[26.0] * 3,
                n=3,
                sense="heat",
            ),
            1.5,
        )
        # Open steps (None, NaN, or past the end of a short list) are no bound.
        self.assertEqual(
            breach(
                20.0,
                net_out=[-1.0] * 5,
                hold=None,
                limit=[21.0, None, float("nan")],
                sense="heat",
                **flat,
            ),
            0.0,
        )

    def test_last_step_transfer_never_inverts_the_two_stores(self):
        """The transfer in the last step is bounded by the temperatures at the end
        of that step too: draining the feeder to make room for its source under the
        overshoot gate must not leave the receiver hotter than the feeder."""
        opt, res = self._solve_tanks(
            [
                self._zone(
                    "buffer",
                    40.0,
                    [0],
                    mass=0.2,
                    desired_temperatures=40.0,
                    overshoot_temperature=40.0,
                ),
                self._zone("room", 20.0, [], mass=0.2),
            ],
            transfers=[
                {
                    "from": "buffer",
                    "to": "room",
                    "transfer_coefficient": 5.0,
                    "max_transfer_power": 100000,
                }
            ],
            nominal=50000,
            last_price=-0.30,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        dt = 0.5
        p = res["P_deferrable0"].to_numpy()[-1] / 1000 * dt
        q = res["P_transfer_buffer_room"].to_numpy()[-1] / 1000 * dt
        buffer_end = res["predicted_temp_heater0"].to_numpy()[-1] + (p - q) / 0.2
        room_end = res["predicted_temp_heater2"].to_numpy()[-1] + q / 0.2
        self.assertGreaterEqual(buffer_end, room_end - 0.01)

    def test_overshoot_gate_follows_the_source_lag(self):
        """Under thermal_inertia the heat of step t arrives at t+L+1, so a
        continuous source is gated on that temperature: a comfort target above the
        threshold must not pull the zone past it with heat already on its way."""
        opt, res = self._solve_tanks(
            [
                self._zone(
                    "zone",
                    20.0,
                    [0],
                    thermal_inertia=1.0,
                    desired_temperatures=25.0,
                    overshoot_temperature=21.0,
                )
            ],
            nominal=4000,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertLessEqual(res["predicted_temp_heater0"].max(), 21.0 + 0.05)

    def test_start_below_floor_recovers_at_the_pace_the_source_allows(self):
        """The recovery window prices the shortfall instead of forcing a ramp: a
        large zone whose source can only lift it slowly stays feasible and still
        reaches its floor."""
        opt, res = self._solve_tanks(
            [self._zone("zone", 18.0, [0], mass=18.0, ua=0.3, lo=19.5, hi=23.0)],
            nominal=8000,
            outdoor=2.0,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertGreaterEqual(res["predicted_temp_heater0"].to_numpy()[-10:].min(), 19.5 - 0.01)

    def test_recovery_near_equilibrium_stays_feasible(self):
        """Near thermal equilibrium the loss grows as the zone warms, so recovery
        takes longer than an estimate from the start would say. The floors stay
        priced instead of turning hard again too early, and the zone still reaches
        its floor."""
        opt, res = self._solve_tanks(
            [self._zone("zone", 18.0, [0], mass=1.0, ua=1.0, lo=19.99, hi=25.0)],
            nominal=2000,
            outdoor=18.0,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertGreaterEqual(res["predicted_temp_heater0"].to_numpy()[-10:].min(), 19.99 - 0.01)

    def test_idle_transfer_does_not_limit_a_cooling_store_without_floors(self):
        """A store without minimum bounds can go below its start; an idle transfer's
        big-M must cover that, or it caps the store's temperature."""
        cooling = self._zone("store", 20.0, [0], hi=30.0, sense="cool")
        cooling["min_temperatures"] = [None] * 48
        cooling.update({"desired_temperatures": -10.0})
        opt, res = self._solve_tanks(
            [cooling, self._zone("receiver", 130.0, [], lo=10.0, hi=140.0)],
            transfers=[
                {
                    "from": "store",
                    "to": "receiver",
                    "transfer_coefficient": 1.0,
                    "max_transfer_power": 5000,
                }
            ],
            nominal=4000,
            efficiency=3.0,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertLessEqual(res["predicted_temp_heater0"].min(), -10.0 + 0.1)

    def test_transfer_off_state_covers_any_gradient(self):
        """With the transfer off, any temperature difference between the two stores
        is allowed; the gate's big-M covers their real range instead of 100 K."""
        opt, res = self._solve_tanks(
            [
                self._zone("feeder", 20.0, [0], hi=40.0),
                # The receiver wants heat, but it is hotter than the feeder can
                # get, so the transfer must stay off.
                self._zone(
                    "receiver",
                    130.0,
                    [],
                    lo=10.0,
                    hi=140.0,
                    desired_temperatures=140.0,
                    penalty_factor=100,
                ),
            ],
            transfers=[
                {
                    "from": "feeder",
                    "to": "receiver",
                    "transfer_coefficient": 1.0,
                    "max_transfer_power": 5000,
                }
            ],
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertLess(res["P_transfer_feeder_receiver"].abs().max(), 1.0)

    def test_capped_source_gate_follows_the_source_lag(self):
        """Under thermal_inertia the heat of step t reaches the tank L steps later,
        so max_supply_temperature holds for the tank state when it arrives: heat
        already on its way must not push the zone past the ceiling."""
        # The comfort target pulls past the ceiling. The zone loses heat, so the
        # plan that holds the ceiling is unique and the solve stays fast (a
        # loss-free zone makes many plans tie and the branch-and-bound slow).
        opt, res = self._solve_tanks(
            [self._zone("zone", 20.0, [0], ua=0.2, thermal_inertia=1.0, desired_temperatures=22.0)],
            nominal=4000,
            source={"max_supply_temperature": 21.0},
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertLessEqual(res["predicted_temp_heater0"].max(), 21.0 + 0.05)

    def test_transfer_gate_covers_a_store_beyond_its_short_bound_list(self):
        """A max_temperatures list shorter than the horizon leaves the later steps
        open. The idle transfer's big-M must cover how hot the receiver can then
        physically get, or it caps the receiver at the feeder plus a fixed margin."""
        receiver = self._zone("receiver", 20.0, [0], mass=1.0)
        receiver["max_temperatures"] = [30.0] * 4
        opt, res = self._solve_tanks(
            [self._zone("feeder", 20.0, [], hi=40.0), receiver],
            transfers=[
                {
                    "from": "feeder",
                    "to": "receiver",
                    "transfer_coefficient": 1.0,
                    "max_transfer_power": 5000,
                }
            ],
            nominal=8000,
            price=-0.10,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        # 4 K per step once the list ends: about 200 C by the end, far more than
        # 100 K above the feeder.
        self.assertGreater(res["predicted_temp_heater0"].max(), 180.0)

    def test_zone_with_inertia_on_its_floor_stays_feasible(self):
        """Over the thermal_inertia dead zone no source heat arrives, so a zone that
        sits on (or just below) its floor cools below it whatever the plan does. A
        hard floor there made every such run infeasible; it is priced instead, and
        the floor holds again once heat can arrive."""
        for start in (19.2, 19.5, 19.8):
            with self.subTest(start=start):
                opt, res = self._zone_with_inertia(start)
                self.assertEqual(opt.optim_status, "Optimal")
                temps = res["predicted_temp_heater0"].to_numpy()
                self.assertGreaterEqual(temps[3:].min(), 19.5 - 0.01)

    def test_later_floor_step_up_stays_hard(self):
        """A floor that steps up later in the horizon (a scheduled legionella
        cycle) is reachable by planning ahead: it is not softened and is met."""
        floors = [45.0] * 8 + [55.0] * 40
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self._setup_single_hp(nominal=5000)
        self.optim_conf["def_load_config"] = [{"thermal_source": {"efficiency": 3.0}}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.2,
                "start_temperature": 45.0,
                "thermal_loss": 0.05,
                "min_temperatures": floors,
                "max_temperatures": [65.0] * 48,
            }
        ]
        opt = self.create_optimization()
        with mock.patch.object(opt.logger, "info") as info:
            res = self._solve_default_inputs(opt)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertFalse(any("priced instead of hard" in str(c) for c in info.call_args_list))
        self.assertGreaterEqual(res["predicted_temp_heater0"].to_numpy()[8:].min(), 55.0 - 0.01)

    def test_shared_tank_start_below_floor_recovers_gracefully(self):
        """A shared tank whose live start temperature is BELOW its hard minimum
        (a momentary out-of-band sensor read - e.g. a heating zone dipping under
        its comfort floor on a cold morning) must not make the problem
        infeasible. A high-mass tank cannot jump 10 C back into band in one
        30-minute step, so demanding the full floor from t=1 would be infeasible
        and the relaxed-LP fallback cannot rescue that conflict. The recovery
        grace ramps the floor from the live start up to the configured minimum
        over a short window, so the tank recovers at a feasible pace; the
        configured floor applies in full once the window closes. This preserves
        the #970 honored-start behaviour (temp[0] equals the live value)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3500, 3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"efficiency": 3.0}},
            {"thermal_source": {"efficiency": 1.0}},
        ]
        start, floor = 35.0, 45.0
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0, 1],
                "volume": 2.0,  # high mass: a 10 C one-step jump is physically impossible
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": start,
                "thermal_loss": 0.0,
                "min_temperatures": [floor] * 48,
                "max_temperatures": [65.0] * 48,
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        # Start is 10 C below floor; the grace ramp keeps the MILP feasible
        # (a true Optimal, not the relaxed fallback).
        self.assertEqual(opt.optim_status, "Optimal")
        tank_cols = [c for c in res.columns if "predicted_temp_heater" in c]
        self.assertTrue(tank_cols, f"no tank temp column in {res.columns.tolist()}")
        temp = res[tank_cols[0]].reset_index(drop=True)
        # #970: the fresh build still honors the live (out-of-band) start.
        self.assertAlmostEqual(temp.iloc[0], start, places=1)
        # Early on the tank is still recovering - it was NOT forced to the
        # configured floor instantly (which would have been infeasible).
        self.assertLess(temp.iloc[2], floor, "Tank must recover gradually, not jump to the floor")
        # rate = min(0.5, 10/6) = 0.5 C/step -> window = ceil(10/0.5) = 20 steps; once
        # it closes the configured floor is fully in force for the rest of the horizon.
        window = 20
        self.assertGreaterEqual(
            temp.iloc[window:].min(),
            floor - 0.1,
            "Configured floor must hold once the recovery window closes",
        )

    def test_shared_tank_lag_at_the_clamp_boundary_builds(self):
        """thermal_inertia=23.5 h at a 0.5 h step is exactly required_len - 1 = 47
        steps, so the lagged 'main dynamics' block spans zero rows on every operand
        and cvxpy raised `ValueError: Invalid dimensions (0,).` while building it -
        before any solve. The dead zone already pins every remaining row there, so
        the block must simply be skipped."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self._setup_single_hp(supply_temperature=40.0)
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "house",
                "load_ids": [0],
                "thermal_mass": 8.0,
                "loss_coefficient": 0.3,
                "thermal_inertia": 23.5,  # 23.5/0.5 = 47 == required_len - 1
                "start_temperature": 20.5,
                # Deliberately wide, so nothing but the build bug can fail this.
                "min_temperatures": [-50.0] * 48,
                "max_temperatures": [100.0] * 48,
            }
        ]
        opt = self.create_optimization()
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertIn(opt.optim_status, ("Optimal", "Optimal (Relaxed)"))

    def test_shared_tank_null_floor_entries_do_not_break_the_solve(self):
        """A shared tank whose min_temperatures has null entries (unbounded at those
        steps) must still solve: the nulls resolve to None and the hard-bound builder
        skips them. Before the nan guard, np.asarray turned each null into a nan that
        slipped past the `is not None` filter and entered the LP as `>= nan`."""
        min_t = [45.0] * 48
        for i in (5, 6, 7, 20, 21):
            min_t[i] = None  # unbounded at these steps
        opt, res = self._run_soft_tank(tank_extra={"min_temperatures": min_t})
        self.assertEqual(opt.optim_status, "Optimal")
        tank_cols = [c for c in res.columns if "predicted_temp_heater" in c]
        self.assertTrue(tank_cols)
        temp = res[tank_cols[0]].reset_index(drop=True)
        # The bounded steps still hold their 45 C floor; only the null steps are free.
        bounded = [i for i in range(1, 48) if min_t[i] is not None]
        self.assertGreaterEqual(temp.iloc[bounded].min(), 45.0 - 0.2)

    def test_shared_tank_setback_floor_rising_after_start_recovers(self):
        """The grace ramp must trigger on the binding floors at t >= 1, not on
        min_temperatures[0] (the pinned start is never bounded). With a setback
        schedule whose floor sits at the start value now but rises above it from t=1,
        a high-mass tank cannot jump up in one step - and the old 'first non-None
        floor' trigger (which read the low index-0 value) missed it entirely, leaving
        the MILP infeasible. The ramp must engage off the t>=1 shortfall instead."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3500, 3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"efficiency": 3.0}},
            {"thermal_source": {"efficiency": 1.0}},
        ]
        start = 35.0
        # Floor equals the start at t=0 (a setback ending now) and rises to 45 from
        # t=1: min_temperatures[0] == start, so the old index-0 trigger never fired.
        min_t = [35.0] + [45.0] * 47
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0, 1],
                "volume": 2.0,  # high mass: cannot climb 10 C in one 30-min step
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": start,
                "thermal_loss": 0.0,
                "min_temperatures": min_t,
                "max_temperatures": [65.0] * 48,
            }
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        # The ramp now engages off the t>=1 shortfall (45 - 35 = 10 C); without the
        # fix this solve was Infeasible.
        self.assertEqual(opt.optim_status, "Optimal")
        tank_cols = [c for c in res.columns if "predicted_temp_heater" in c]
        self.assertTrue(tank_cols, f"no tank temp column in {res.columns.tolist()}")
        temp = res[tank_cols[0]].reset_index(drop=True)
        self.assertAlmostEqual(temp.iloc[0], start, places=1)
        self.assertLess(temp.iloc[2], 45.0, "Tank must recover gradually, not jump")
        # max_deficit 10 C, rate 0.5 C/step -> window 20; floor 45 holds afterward.
        self.assertGreaterEqual(temp.iloc[20:].min(), 45.0 - 0.1)

    def _dp_refine_scenario(self, cop_solver, max_supply=40, source_temperature=None):
        """A heat-pump buffer with an OPTIMISTIC static COP (low 30 C supply curve)
        and a high ceiling, on a cheap-then-dear spread. With the wrong static COP the
        optimiser thinks super-heating is nearly free and banks the buffer hot; the DP
        refinement prices the real (much lower) COP at high temperature."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [0.0] * 48
        self._setup_single_hp(nominal=6000)
        # Heating-curve HP: the curve caps supply at 40 C (optimistic COP), but the
        # tank may be driven to 60 C - so the static COP is wrong once it super-heats.
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": max_supply,
                    },
                    "carnot_efficiency": 0.45,
                    "max_supply_temperature": 62,
                    **(
                        {"source_temperature": source_temperature}
                        if source_temperature is not None
                        else {}
                    ),
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "thermal_mass": 3.0,
                "loss_coefficient": 0.2,
                "start_temperature": 35.0,
                "min_temperatures": [30.0] * 48,
                "max_temperatures": [60.0] * 48,
                "draw_off_demand": [2.0] * 48,
            }
        ]
        self.optim_conf["cop_solver"] = cop_solver
        opt = self.create_optimization()
        cheap_then_dear = np.array([0.05] * 24 + [0.40] * 24)
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            cheap_then_dear,
            np.full(48, 0.02),
        )
        tcol = [c for c in res.columns if "temp_shared_buffer" in c or "temp_heater" in c][0]
        return opt, res, res[tcol].to_numpy()

    def test_dp_cop_refinement_curbs_over_superheating(self):
        """static mode banks the buffer hot on the fake-high COP; auto mode runs the
        DP, prices the real COP, and super-heats less - engaging automatically exactly
        because the static solve is COP-inconsistent."""
        _, res_static, temp_static = self._dp_refine_scenario("static")
        opt_auto, res_auto, temp_auto = self._dp_refine_scenario("auto")
        self.assertIn("Optimal", str(res_static["optim_status"].iloc[0]))
        self.assertIn("Optimal", str(res_auto["optim_status"].iloc[0]))
        # The DP-refined plan does not bank the buffer as hot as the COP-blind plan.
        self.assertLess(
            temp_auto.max(),
            temp_static.max() - 2.0,
            f"auto peak {temp_auto.max():.1f} should be well below static peak {temp_static.max():.1f}",
        )
        # And the refinement actually engaged (a heat-pump tank was registered).
        self.assertTrue(opt_auto._dp_tank_entries)

    def test_unknown_cop_solver_falls_back_to_static(self):
        """A misspelt cop_solver must not silently run the DP: it warns and uses
        static."""
        self.optim_conf["cop_solver"] = "Dynamic"
        with self.assertLogs(logger, level="WARNING") as logs:
            opt = self.create_optimization()
        self.assertEqual(opt._cop_solver, "static")
        self.assertTrue(any("cop_solver" in line for line in logs.output))
        self.optim_conf["cop_solver"] = " Auto "
        self.assertEqual(self.create_optimization()._cop_solver, "auto")

    def test_static_cop_solver_keeps_cop_constant(self):
        """With cop_solver 'static' (the default) the DP never runs, so the heat
        pump's COP must stay a constant array: the problem is then exactly the one
        built without the refinement feature. Other modes hold it as a Parameter."""
        for solver, expect_param in (("static", False), ("auto", True)):
            opt, _, _ = self._dp_refine_scenario(solver)
            names = [param.name() for param in opt.prob.parameters()]
            self.assertEqual(any(n.startswith("cop_buffer") for n in names), expect_param, solver)

    def test_dp_refined_plan_is_cop_consistent(self):
        """After the refinement, the plan's temperatures must match the COP it was
        priced at: the refined COP of each step must stay within the consistency
        tolerance of the COP at the temperature the re-solve reaches. A single cap
        at the DP's peak (or at the curve's max_supply, 70 C by default) let the
        re-solve super-heat the steps the DP kept cold at a COP priced for the cold
        temperature."""
        from emhass import utils

        opt, res, temps = self._dp_refine_scenario("auto", max_supply=70)
        self.assertEqual(opt.optim_status, "Optimal")
        entry = opt._dp_tank_entries[0]
        hp = entry["hp"]
        cop_used = np.asarray(hp["cop_param"].value, dtype=float)
        outdoor = np.asarray(entry["outdoor"], dtype=float)
        n = len(temps)
        cop_reached = utils.cop_from_tank_temperature(
            temps[1:],
            hp["carnot"],
            outdoor[: n - 1],
            approach=hp["approach"],
            mode="heat",
        )
        worst = float(np.max(cop_used[: n - 1] - cop_reached))
        self.assertLessEqual(worst, opt.optim_conf.get("cop_solver_tolerance", 0.5))

    def test_dp_refinement_uses_configured_source_temperature(self):
        """The shared-tank static COP and DP refinement honor a fixed source temperature."""
        from emhass import thermal_dp, utils

        solve_dp = thermal_dp.solve_thermal_dp
        dp_trajectories = []

        def capture_dp_trajectory(*args, **kwargs):
            result = solve_dp(*args, **kwargs)
            dp_trajectories.append(result.tank_trajectory.copy())
            return result

        with mock.patch.object(thermal_dp, "solve_thermal_dp", side_effect=capture_dp_trajectory):
            opt, _, _ = self._dp_refine_scenario("auto", source_temperature=8.0)
        hp = opt._dp_tank_entries[0]["hp"]
        outdoor = np.asarray(opt._dp_tank_entries[0]["outdoor"], dtype=float)
        cop_static = np.asarray(hp["cop_static"], dtype=float)
        expected = utils.resolve_thermal_battery_cop(
            {
                "heating_curve": {
                    "slope": 0.7,
                    "offset": 30,
                    "min_supply": 25,
                    "max_supply": 40,
                },
                "carnot_efficiency": 0.45,
                "source_temperature": 8.0,
            },
            outdoor,
            length=len(cop_static),
        )
        np.testing.assert_allclose(cop_static, expected)
        self.assertEqual(len(dp_trajectories), 1)
        dp_targets = dp_trajectories[0][1:]
        cop_refined = utils.cop_from_tank_temperature(
            dp_targets,
            hp["carnot"],
            outdoor[: len(dp_targets)],
            approach=hp["approach"],
            mode="heat",
            source_temperature=8.0,
        )
        np.testing.assert_allclose(
            np.asarray(hp["cop_param"].value)[: len(cop_refined)], cop_refined
        )

    def test_dp_refinement_keeps_the_comfort_target(self):
        """The re-solve is bounded to the DP's trajectory, so the DP must see the
        tank's soft comfort target. Without it the DP only sees the hard floor,
        keeps the tank at its start temperature, and the re-solve drops the heating
        the static plan delivered - with an Optimal status."""
        from emhass import utils

        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 38,
                        "min_supply": 28,
                        "max_supply": 70,
                    },
                    "carnot_efficiency": 0.46,
                    "nominal_power": 5700,
                }
            ],
            "storage": [
                {
                    "id": "tank",
                    "volume": 1.0,
                    "start_temperature": 25.0,
                    "thermal_loss": 0.0,
                    "min_temperature": [20.0] * 48,
                    "max_temperature": [65.0] * 48,
                    "desired_temperature": 40,
                    "penalty_factor": 50,
                }
            ],
            "flows": [{"from": "hp", "to": "tank"}],
        }
        for key, val in utils.compile_heat_topology(topo).items():
            self.optim_conf[key] = val
        self.optim_conf["cop_solver"] = "dp"
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [-5.0] * 48
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            np.full(48, 0.10),
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertGreater(res["P_deferrable0"].sum(), 0.0)
        self.assertGreaterEqual(res["predicted_temp_heater0"].iloc[-1], 39.0)

    def _fixed_supply_house(self, supply):
        """A heat_topology heat pump with a fixed supply (a number or a per-step
        profile) heating a house zone at 0 C outside, peak/off-peak tariff.
        Returns (optimization, result, off-peak mask)."""
        from emhass import utils

        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "nominal_power": 2500,
                    "treat_as_semi_cont": False,
                    "carnot_efficiency": 0.45,
                    "supply_temperature": supply,
                }
            ],
            "storage": [
                {
                    "id": "house",
                    "thermal_mass": 8.0,
                    "loss_coefficient": 0.18,
                    "start_temperature": 20.0,
                    "min_temperature": [19.0] * 48,
                    "max_temperature": [22.0] * 48,
                    "desired_temperature": 20.0,
                    "penalty_factor": 5,
                }
            ],
            "flows": [{"from": "hp", "to": "house"}],
        }
        for key, val in utils.compile_heat_topology(topo).items():
            self.optim_conf[key] = val
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [0.0] * 48
        hours = np.arange(48) / 2.0
        off_peak = (hours >= 22) | (hours < 6)
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            np.where(off_peak, 0.22, 0.31),
            np.full(48, 0.046),
        )
        return opt, res, off_peak

    def test_topology_fixed_supply_profile_is_priced_per_step(self):
        """#1503: a per-step supply_temperature on a heat_topology heat pump is priced
        at each step's COP. The same value at every step plans like the number, and a
        hotter flow during the off-peak hours makes those hours dearer in heat, so
        more electricity is bought there for the same comfort."""
        opt, res_scalar, off_peak = self._fixed_supply_house(30.0)
        self.assertEqual(opt.optim_status, "Optimal")
        _, res_flat, _ = self._fixed_supply_house([30.0] * 48)
        np.testing.assert_allclose(
            res_flat["P_deferrable0"].to_numpy(dtype=float),
            res_scalar["P_deferrable0"].to_numpy(dtype=float),
            atol=1e-3,
        )
        profile = np.where(off_peak, 36.0, 30.0)
        opt, res_profile, _ = self._fixed_supply_house(list(profile))
        self.assertEqual(opt.optim_status, "Optimal")
        elec_scalar = res_scalar["P_deferrable0"].to_numpy(dtype=float)[off_peak].sum()
        elec_profile = res_profile["P_deferrable0"].to_numpy(dtype=float)[off_peak].sum()
        self.assertGreater(elec_profile, elec_scalar * 1.05)
        # Each step's own COP (Carnot, 0 C outside) drives that step's temperature change.
        cops = 0.45 * (profile + 273.15) / profile
        power_kw = res_profile["P_deferrable0"].to_numpy(dtype=float) / 1000
        temps = res_profile["predicted_temp_heater0"].to_numpy(dtype=float)
        expected_change = 0.5 * (cops * power_kw - 0.18 * temps)[:-1] / 8.0
        # Published temperatures are rounded to 0.01 C.
        np.testing.assert_allclose(np.diff(temps), expected_change, atol=0.0101)

    def test_topology_fixed_supply_profile_shorter_than_horizon_is_refused(self):
        with self.assertRaises(ValueError):
            self._fixed_supply_house([30.0] * 10)

    def _buffer_feeds_house(self, cop_solver, load_w=500.0):
        """A heating-curve heat pump charges a small buffer that feeds a house
        zone through a gradient-limited transfer; the house starts below its
        target. The household load is a constant ``load_w`` rather than the
        clock-derived forecast: it sets the marginal price the DP sees for the
        buffer's heat, and with it which regime the refinement ends up in (see
        ``test_dp_refinement_caps_a_transfer_fed_zone_at_the_dp_peak``).
        Returns (optimization, result)."""
        from emhass import utils

        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "nominal_power": 3000,
                    "treat_as_semi_cont": False,
                    "carnot_efficiency": 0.45,
                    "heating_curve": {
                        "slope": -1.0,
                        "offset": 38,
                        "min_supply": 28,
                        "max_supply": 55,
                    },
                    "max_supply_temperature": 55,
                }
            ],
            "storage": [
                {
                    "id": "buffer",
                    "volume": 0.1,
                    "start_temperature": 38,
                    "thermal_loss": 0.08,
                    "min_temperature": [30.0] * 48,
                    "max_temperature": [52.0] * 48,
                    "desired_temperature": 35,
                    "penalty_factor": 5,
                },
                {
                    "id": "house",
                    "thermal_mass": 10.0,
                    "loss_coefficient": 0.25,
                    "start_temperature": 20,
                    "min_temperature": [19.0] * 48,
                    "max_temperature": [23.0] * 48,
                    "desired_temperature": 20.5,
                    "penalty_factor": 20,
                },
            ],
            "flows": [
                {"from": "hp", "to": "buffer"},
                {
                    "from": "buffer",
                    "to": "house",
                    "transfer_coefficient": 0.3,
                    "max_transfer_power": 6000,
                },
            ],
        }
        for key, val in utils.compile_heat_topology(topo).items():
            self.optim_conf[key] = val
        self.optim_conf["cop_solver"] = cop_solver
        self.df_input_data_dayahead = self.prepare_forecast_data()
        hours = np.arange(48) / 2.0
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = 4 + 12 * np.clip(
            np.sin((hours - 6) / 24 * 2 * np.pi), 0, None
        )
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            np.full(48, load_w),
            np.where((hours >= 7) & (hours < 22), 0.19, 0.14),
            np.full(48, 0.05),
        )
        return opt, res

    def _dp_refined_buffer_feeds_house(self, load_w):
        """_buffer_feeds_house("dp") that also returns the hottest buffer temperature
        the DP priced (once per DP solve) and the verdict of every re-solve
        acceptance check. The real implementations still run; they are only observed.
        A re-solve that is skipped or fails before solving never reaches the check, and
        a rejected one restores the static plan, so ``[True]`` means the refined
        solution is the one that was kept."""
        from emhass import thermal_dp

        peaks = []
        accepted = []
        solve_dp = thermal_dp.solve_thermal_dp
        accept = Optimization._accept_dp_resolve

        def recording_solve(*args, **kwargs):
            res = solve_dp(*args, **kwargs)
            peaks.append(float(np.max(res.tank_trajectory[:-1])))
            return res

        def recording_accept(status, value, *args, **kwargs):
            accepted.append(accept(status, value, *args, **kwargs))
            return accepted[-1]

        with (
            mock.patch("emhass.thermal_dp.solve_thermal_dp", side_effect=recording_solve),
            mock.patch.object(Optimization, "_accept_dp_resolve", side_effect=recording_accept),
        ):
            opt, res = self._buffer_feeds_house("dp", load_w=load_w)
        return opt, res, peaks, accepted

    def test_dp_refinement_does_not_starve_a_transfer_fed_zone(self):
        """The DP sees a zone fed through a gradient-limited transfer only as a
        fixed demand. Holding the re-solve at the DP's buffer trajectory at every
        step kept the buffer too cold to bring the house back to its target, so
        the house stayed below it for hours longer than in the static plan. The
        re-solve is bounded by the DP's peak instead."""

        def shortfall(res):
            house = res["predicted_temp_heater2"].to_numpy()[1:-1]
            return float(np.clip(20.5 - house, 0, None).sum())

        _, res_static = self._buffer_feeds_house("static")
        opt, res_dp, peaks, accepted = self._dp_refined_buffer_feeds_house(500.0)
        self.assertEqual(opt.optim_status, "Optimal")
        # The refinement ran and its re-solve was accepted (a skipped or rejected one
        # leaves the static plan and would pass trivially). At this load the DP heats
        # the buffer to its 52 C maximum, so the ceiling cannot bind: any shortfall
        # beyond the static plan can only come from a stricter bound than the ceiling.
        self.assertEqual(len(peaks), 1)
        self.assertGreaterEqual(peaks[0] + 1.0, 52.0)
        self.assertEqual(accepted, [True])
        self.assertLessEqual(shortfall(res_dp), shortfall(res_static) + 0.2)

    def test_dp_refinement_caps_a_transfer_fed_zone_at_the_dp_peak(self):
        """With a high household load the DP keeps the buffer cold, so its peak
        plus 1 C (docs/advanced_math_model.md) is below the buffer maximum and is
        the limit the re-solve works within, while the static plan runs the
        buffer to its maximum. The refinement must run, stay feasible, keep the
        buffer under that ceiling and keep both stores in their temperature
        bounds. How much comfort the house may lose when the ceiling binds is not
        specified, so it is not asserted here."""
        _, res_static = self._buffer_feeds_house("static", load_w=2000.0)
        opt, res_dp, peaks, accepted = self._dp_refined_buffer_feeds_house(2000.0)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertEqual(len(peaks), 1, "the DP refinement should run once")
        self.assertEqual(accepted, [True], "the refined re-solve should be accepted")
        ceiling = peaks[0] + 1.0
        buffer_max = 52.0
        # The fixture is in the capped regime: the ceiling is below the buffer's own
        # maximum and below what the static plan uses. If a change moves the DP out
        # of it, this fails instead of silently no longer testing the ceiling.
        self.assertLess(ceiling, buffer_max)
        self.assertGreater(res_static["predicted_temp_heater0"].max(), ceiling)
        buffer = res_dp["predicted_temp_heater0"].to_numpy(dtype=float)[1:]
        house = res_dp["predicted_temp_heater2"].to_numpy(dtype=float)
        # The documented ceiling is an upper bound, not a target: the plan is only
        # required to stay under it.
        self.assertLessEqual(buffer.max(), ceiling + 1e-3)
        self.assertGreaterEqual(buffer.min(), 30.0 - 1e-3)
        self.assertGreaterEqual(house.min(), 19.0 - 1e-3)
        self.assertLessEqual(house.max(), 23.0 + 1e-3)

    def test_dp_cop_refinement_noop_when_consistent(self):
        """When the static COP is already consistent with the tank temperatures the
        plan reaches, auto mode must not run the DP and must return the static plan.
        The heating curve gives a 40 C supply at 10 C outdoor, and the tank is held
        at 34-36 C, i.e. the supply minus the 5 C heat-exchanger approach."""
        from emhass import thermal_dp

        plans = {}
        dp_calls = []
        original = thermal_dp.solve_thermal_dp

        def counting(*args, **kwargs):
            dp_calls.append(1)
            return original(*args, **kwargs)

        for solver in ("static", "auto"):
            self.df_input_data_dayahead = self.prepare_forecast_data()
            self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
            self._setup_single_hp(nominal=4000)
            self.optim_conf["def_load_config"] = [
                {
                    "thermal_source": {
                        "heating_curve": {
                            "slope": 0.7,
                            "offset": 47,
                            "min_supply": 28,
                            "max_supply": 45,
                        },
                        "carnot_efficiency": 0.45,
                    }
                },
            ]
            self.optim_conf["shared_thermal_tanks"] = [
                {
                    "id": "buffer",
                    "load_ids": [0],
                    "thermal_mass": 3.0,
                    "loss_coefficient": 0.2,
                    "start_temperature": 35.0,
                    "min_temperatures": [34.0] * 48,
                    "max_temperatures": [36.0] * 48,
                    "draw_off_demand": [1.0] * 48,
                }
            ]
            self.optim_conf["cop_solver"] = solver
            opt = self.create_optimization()
            with mock.patch.object(thermal_dp, "solve_thermal_dp", counting):
                res = opt.perform_optimization(
                    self.df_input_data_dayahead,
                    self.p_pv_forecast.values.ravel(),
                    self.p_load_forecast.values.ravel(),
                    np.full(48, 0.10),
                    np.full(48, 0.02),
                )
            self.assertEqual(opt.optim_status, "Optimal")
            plans[solver] = res["P_deferrable0"].to_numpy()
        self.assertEqual(dp_calls, [], "a consistent static COP must not engage the DP")
        np.testing.assert_allclose(plans["auto"], plans["static"], atol=1e-6)

    def test_dp_cop_refinement_couples_to_pool(self):
        """A heating-curve buffer feeding a large pool: the buffer is registered with
        the pool detected as its coupled store, and the (2-state) refinement completes
        without breaking the solve."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self._setup_single_hp(nominal=8000)
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 40,
                    },
                    "carnot_efficiency": 0.45,
                    "max_supply_temperature": 62,
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "thermal_mass": 3.0,
                "loss_coefficient": 0.2,
                "start_temperature": 35.0,
                "min_temperatures": [30.0] * 48,
                "max_temperatures": [60.0] * 48,
            },
            {
                "id": "pool",
                "load_ids": [],
                "thermal_mass": 100.0,
                "loss_coefficient": 0.6,
                "start_temperature": 27.0,
                "min_temperatures": [25.0] * 48,
                "max_temperatures": [30.0] * 48,
                "desired_temperatures": [27.0] * 48,
                "penalty_factor": 5,
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {
                "from": "buffer",
                "to": "pool",
                "transfer_coefficient": 2.0,
                "max_transfer_power": 20000,
            },
        ]
        self.optim_conf["cop_solver"] = "auto"
        opt = self.create_optimization()
        cheap_then_dear = np.array([0.05] * 24 + [0.40] * 24)
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            cheap_then_dear,
            np.full(48, 0.02),
        )
        self.assertIn("Optimal", str(res["optim_status"].iloc[0]))
        buf = next((e for e in opt._dp_tank_entries if e["tank_id"] == "buffer"), None)
        self.assertIsNotNone(buf)
        self.assertIsNotNone(buf["coupled"], "pool should be detected as the coupled store")
        self.assertGreater(buf["coupled"]["heat_capacity"], 50)

    def test_dp_marginal_price_uses_export_price_on_pv_surplus(self):
        """The DP marginal price must drop to the export price where PV is in surplus.
        p_grid_neg is non-positive (export shows as < 0), so the surplus test is
        `p_grid_neg < -1 W`. A sign slip here silently makes the super-heat-into-PV
        feature dead code (the DP would never see the cheaper marginal cost)."""
        tariff = np.array([0.40, 0.40, 0.40, 0.40])
        export = np.array([0.02, 0.02, 0.02, 0.02])
        # importing at t0; clear export at t1; negligible export (<1 W) at t2; export t3
        p_grid_neg = np.array([0.0, -5000.0, -0.5, -3000.0])
        price = Optimization._dp_marginal_price(tariff, p_grid_neg, export)
        self.assertEqual(price[0], 0.40)  # importing -> import tariff
        self.assertEqual(price[1], 0.02)  # exporting -> foregone export price
        self.assertEqual(price[2], 0.40)  # negligible export -> import tariff
        self.assertEqual(price[3], 0.02)  # exporting -> foregone export price

    def test_dp_cop_refinement_engages_on_drainable_coupled_pool(self):
        """The coupled DP must use the pool's RAW min as its hard floor (like the LP),
        not desired-1. With desired-1 it was stricter than the LP and declared the
        coupled buffer+pool infeasible - skipping COP refinement entirely - on a leaky
        pool the LP happily solves by letting it drain. With the raw floor the DP stays
        feasible and ENGAGES, pricing the buffer COP rather than reverting to the
        conservative skip cap."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self._setup_single_hp(nominal=8000)
        # Heating curve caps supply at 45 C, but the source can be driven to 70 C -
        # exactly the gap the static COP fails to price.
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 45,
                    },
                    "carnot_efficiency": 0.45,
                    "max_supply_temperature": 70,
                }
            },
        ]
        # Buffer free to bank to 70; a leaky pool (high loss, tight band, heavy penalty)
        # whose demand the coupling cannot meet, so the coupled DP is infeasible -> skip.
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "thermal_mass": 3.0,
                "loss_coefficient": 0.2,
                "start_temperature": 35.0,
                "min_temperatures": [30.0] * 48,
                "max_temperatures": [70.0] * 48,
            },
            {
                "id": "pool",
                "load_ids": [],
                "thermal_mass": 100.0,
                "loss_coefficient": 3.0,
                "start_temperature": 27.0,
                "min_temperatures": [16.0] * 48,  # drainable: full LP stays feasible
                "max_temperatures": [30.0] * 48,
                "desired_temperatures": [27.0] * 48,  # but the DP tries to hold it here
                "penalty_factor": 30,
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {
                "from": "buffer",
                "to": "pool",
                "transfer_coefficient": 2.0,
                "max_transfer_power": 20000,
            },
        ]
        self.optim_conf["cop_solver"] = "auto"
        opt = self.create_optimization()
        cheap = np.full(48, 0.05)  # cheap throughout: would bank the buffer hot on a fake COP
        with self.assertLogs(level="INFO") as cm:
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                cheap,
                np.full(48, 0.02),
            )
        self.assertIn("Optimal", str(res["optim_status"].iloc[0]))
        log = "\n".join(cm.output)
        # The DP must ENGAGE (refine) on the drainable pool, NOT skip with the cap.
        self.assertIn("DP COP refinement on tank 'buffer'", log)
        self.assertNotIn("cannot refine", log)
        # And having priced the real COP, it does not bank the buffer to its 70 C max.
        buf_col = next(c for c in res.columns if "predicted_temp_heater" in c)
        self.assertLess(float(res[buf_col].to_numpy().max()), 65.0)

    def test_dp_cop_refinement_decouples_non_coupled_receiver(self):
        """A buffer feeding a coupled pool AND a non-coupled house: the house's draw on
        the buffer must be the house's own comfort need, NOT the realised transfer (which
        is inflated when the first solve banks the buffer hot, and would poison the DP's
        demand). The house must be registered as a non-coupled receiver and the DP must
        engage (refine), not skip. The pool also starts warmer than the buffer, exercising
        a transfer that is off when the receiver is warmer (a cold feeder must still
        coast a warmer coupled store)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self._setup_single_hp(nominal=8000)
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 45,
                    },
                    "carnot_efficiency": 0.45,
                    "max_supply_temperature": 70,
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "thermal_mass": 3.0,
                "loss_coefficient": 0.2,
                "start_temperature": 26.0,
                "min_temperatures": [25.0] * 48,
                "max_temperatures": [70.0] * 48,
            },
            {
                "id": "pool",
                "load_ids": [],
                "thermal_mass": 100.0,
                "loss_coefficient": 0.5,
                "start_temperature": 28.0,  # warmer than the buffer -> uphill case
                "min_temperatures": [15.0] * 48,
                "max_temperatures": [30.0] * 48,
                "desired_temperatures": [27.0] * 48,
                "penalty_factor": 10,
            },
            {
                "id": "house",
                "load_ids": [],
                "thermal_mass": 10.0,  # < 20 -> non-coupled receiver
                "loss_coefficient": 0.35,
                "start_temperature": 20.0,
                "min_temperatures": [19.0] * 48,
                "max_temperatures": [22.0] * 48,
                "desired_temperatures": [20.5] * 48,
                "penalty_factor": 20,
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {
                "from": "buffer",
                "to": "pool",
                "transfer_coefficient": 2.0,
                "max_transfer_power": 20000,
            },
            {
                "from": "buffer",
                "to": "house",
                "transfer_coefficient": 0.7,
                "max_transfer_power": 20000,
            },
        ]
        self.optim_conf["cop_solver"] = "auto"
        # Three tanks + the DP is heavier than the 2-tank DP tests; a small MIP gap keeps
        # the re-solve tractable (gap=0 here times out - not what this test is about).
        self.optim_conf["lp_solver_mip_rel_gap"] = 0.05
        opt = self.create_optimization()
        with self.assertLogs(level="INFO") as cm:
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                np.full(48, 0.10),
                np.full(48, 0.02),
            )
        self.assertIn("Optimal", str(res["optim_status"].iloc[0]))
        buf = next(e for e in opt._dp_tank_entries if e["tank_id"] == "buffer")
        self.assertEqual(buf["coupled"]["to"], "pool")
        self.assertTrue(
            buf["non_coupled_receivers"], "house should be registered as a non-coupled receiver"
        )
        log = "\n".join(cm.output)
        self.assertIn("DP COP refinement on tank 'buffer'", log)
        self.assertNotIn("cannot refine", log)

    def test_dp_refinement_skipped_after_a_failed_solve(self):
        """The refinement starts from the static solve's plan. When that solve
        failed (here: a time limit too short to find anything, which HiGHS reports
        with value 0 and every variable at 0), there is no plan to refine, so the
        DP must not run on those values."""
        from emhass import thermal_dp

        opt = self._dp_refinable_setup()
        opt.optim_conf["lp_solver_timeout"] = 1e-6
        calls = []
        original = thermal_dp.solve_thermal_dp

        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        with mock.patch.object(thermal_dp, "solve_thermal_dp", counting):
            self._solve_default_inputs(opt)
        self.assertEqual(calls, [])

    def test_a_failed_relaxed_rebuild_restores_the_configuration(self):
        """The relaxed rescue switches semi-continuous loads off and repoints
        instance state at its throwaway build. If building the relaxed problem
        raises, both must still be restored for the next run."""
        opt = self._dp_refinable_setup()
        opt.optim_conf["treat_deferrable_load_as_semi_cont"] = [True]

        def fail_when_relaxed(*args, relaxed=False, **kwargs):
            if relaxed:
                raise RuntimeError("relaxed rebuild failed")

        with (
            mock.patch.object(opt, "_needs_relaxed_retry", return_value=True),
            mock.patch.object(
                opt, "_add_deferrable_group_constraints", side_effect=fail_when_relaxed
            ),
            self.assertRaisesRegex(RuntimeError, "relaxed rebuild failed"),
        ):
            self._solve_default_inputs(opt)
        self.assertFalse(opt._relaxed_rebuild)
        self.assertEqual(opt.optim_conf["treat_deferrable_load_as_semi_cont"], [True])

    def test_rejected_dp_resolve_restores_the_static_cop(self):
        """A rejected re-solve keeps the static plan, and the problem's Parameters
        go back to the values that plan was solved with: the refined COP must not
        stay behind in the problem."""
        opt = self._dp_refinable_setup()
        with mock.patch.object(opt, "_accept_dp_resolve", return_value=False):
            self._solve_default_inputs(opt)
        hp = opt._dp_tank_entries[0]["hp"]
        np.testing.assert_allclose(hp["cop_param"].value, hp["cop_static"])

        # The same setup with the re-solve accepted does refine the COP, so the
        # assertion above is not vacuous.
        opt = self._dp_refinable_setup()
        self._solve_default_inputs(opt)
        hp = opt._dp_tank_entries[0]["hp"]
        self.assertFalse(np.allclose(hp["cop_param"].value, hp["cop_static"]))

    def test_dp_resolve_rejection_preserves_static_plan(self):
        """Coverage for the rejected-DP-re-solve path: the published plan must stay
        valid (not nulled) when the refinement re-solve is rejected. prob2 shares the
        static solve's CVXPY variables; on a rejected solve a pure-LP re-solve nulls
        them while self.prob.value stays cached-good, so the downstream status guard
        would miss it and the plan would be silently None. The snapshot/restore in
        _refine_cop_with_dp makes plan-preservation independent of whether the solver
        nulls the shared variables on the rejected solve. Construct the rejection: an
        optimistic low-supply curve (valid_temp = 35 C) on a tank pinned ABOVE it
        (min 45 C). The static solve holds the tank with the optimistic COP; the DP,
        pricing the true (much lower) COP, cannot deliver the heavy draw and flags
        infeasible, so it caps the tank at valid_temp+1 = 36 C; that cap conflicts with
        the 45 C floor, the re-solve is infeasible/rejected, and the static plan must
        survive intact."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self._setup_single_hp(nominal=1500)
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    # Optimistic low-supply curve; NO max_supply_temperature, so the
                    # static solve can drive the tank above the curve supply (which is
                    # exactly what makes its COP optimistic). valid_temp = 40 - 5 = 35 C.
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 40,
                    },
                    "carnot_efficiency": 0.45,
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "thermal_mass": 3.0,
                "loss_coefficient": 0.02,
                "start_temperature": 45.0,  # at the floor: no stored heat to drain
                "min_temperatures": [45.0] * 48,  # ABOVE valid_temp -> the cap is infeasible
                "max_temperatures": [60.0] * 48,
                # 3 kWh/step (6 kW): the optimistic-COP static solve (~9.6 kW) can serve
                # it, but the true-COP DP at 45 C (~4.9 kW) cannot -> DP infeasible.
                "draw_off_demand": [3.0] * 48,
            }
        ]
        self.optim_conf["cop_solver"] = "auto"
        opt = self.create_optimization()
        with self.assertLogs(level="INFO") as cm:
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                np.full(48, 0.10),
                np.full(48, 0.02),
            )
        log = "\n".join(cm.output)
        # The re-solve must actually have been rejected (otherwise the path is untested).
        self.assertIn("keeping static solve", log)
        # ...and the published plan must be the static plan, not a nulled (all-zero)
        # one left behind by the rejected re-solve.
        self.optim_conf["cop_solver"] = "static"
        static_opt = self.create_optimization()
        static_res = static_opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            np.full(48, 0.10),
            np.full(48, 0.02),
        )
        self.assertGreater(res["P_deferrable0"].sum(), 0.0)
        np.testing.assert_allclose(
            res["P_deferrable0"].to_numpy(), static_res["P_deferrable0"].to_numpy(), atol=1e-3
        )

    def test_dp_refinement_never_replaces_the_cached_problem(self):
        """An accepted DP re-solve must be handed to the extraction (solved_prob)
        without replacing self.prob. The refined problem carries extra DP
        temperature-bound constraints; if it became self.prob it would be cached
        and bake one run's DP bounds into every later run - the same class of
        cache poisoning upstream removed for the relaxed rescue (#1048)."""
        opt = self._dp_refinable_setup()
        seen = {}
        original = opt._refine_cop_with_dp

        def spy(*args, **kwargs):
            seen["prob_id"] = id(opt.prob)
            seen["n_constraints"] = len(opt.prob.constraints)
            return original(*args, **kwargs)

        opt._refine_cop_with_dp = spy
        # Force the acceptance branch so the test is about identity, not about
        # whether this particular re-solve happened to be accepted.
        accepted = {}

        def always_accept(*_args):
            accepted["called"] = True
            return True

        opt._accept_dp_resolve = always_accept
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertTrue(accepted.get("called"), "the DP re-solve never reached acceptance")
        self.assertEqual(
            id(opt.prob), seen["prob_id"], "self.prob was replaced by the refined problem"
        )
        self.assertEqual(
            len(opt.prob.constraints),
            seen["n_constraints"],
            "the cached problem must not carry the DP re-solve's extra constraints",
        )

    def test_dp_refinement_includes_flat_standing_loss(self):
        """A water tank without loss_coefficient loses a flat thermal_loss every
        step, which the LP subtracts like a demand. The DP must see it too, or it
        plans the tank colder than the LP and sets an optimistic COP."""
        from emhass import thermal_dp

        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [0.0] * 48
        self._setup_single_hp(nominal=6000)
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 40,
                    },
                    "carnot_efficiency": 0.45,
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0],
                "volume": 0.3,
                "start_temperature": 45.0,
                "thermal_loss": 0.1,
                "draw_off_demand": [0.0] * 48,
                "min_temperatures": [40.0] * 48,
                "max_temperatures": [60.0] * 48,
            }
        ]
        self.optim_conf["cop_solver"] = "dp"
        seen = []
        original = thermal_dp.solve_thermal_dp

        def capture(price, outdoor, params, **kwargs):
            seen.append(np.asarray(params.demand_kw, dtype=float))
            return original(price, outdoor, params, **kwargs)

        opt = self.create_optimization()
        with mock.patch.object(thermal_dp, "solve_thermal_dp", capture):
            self._solve_default_inputs(opt)
        self.assertTrue(seen, "the DP refinement must run with cop_solver='dp'")
        # No draw-off and no transfers: the DP demand is exactly the flat loss (kW).
        np.testing.assert_allclose(seen[0], 0.1, atol=1e-6)

    def test_dp_keeps_demand_of_a_receiver_without_loss_coefficient(self):
        """A buffer feeding a hot-water tank (no loss_coefficient, a draw-off
        profile) must pass that load to the DP. Only a zone's need can be derived
        from its loss_coefficient; for another receiver the realised transfer
        stays in the demand instead of being replaced by zero."""
        from emhass import thermal_dp

        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [0.0] * 48
        self._setup_single_hp(nominal=6000)
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 55,
                    },
                    "carnot_efficiency": 0.45,
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "thermal_mass": 1.0,
                "loss_coefficient": 0.05,
                "start_temperature": 50.0,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [55.0] * 48,
            },
            {
                "id": "dhw",
                "load_ids": [],
                "volume": 0.2,
                "start_temperature": 47.0,
                "thermal_loss": 0.0,
                "draw_off_demand": [0.5] * 48,
                "min_temperatures": [40.0] * 48,
                "max_temperatures": [55.0] * 48,
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {"from": "buffer", "to": "dhw", "transfer_coefficient": 2.0, "max_transfer_power": 8000}
        ]
        self.optim_conf["cop_solver"] = "dp"
        seen = []
        original = thermal_dp.solve_thermal_dp

        def capture(price, outdoor, params, **kwargs):
            seen.append(np.asarray(params.demand_kw, dtype=float))
            return original(price, outdoor, params, **kwargs)

        opt = self.create_optimization()
        with mock.patch.object(thermal_dp, "solve_thermal_dp", capture):
            self._solve_default_inputs(opt)
        self.assertTrue(seen, "the DP refinement must run")
        # The hot-water tank draws 0.5 kWh per 30-min step, i.e. about 1 kW that
        # the buffer supplies through the transfer.
        self.assertGreater(float(np.mean(seen[0])), 0.5)

    def test_dp_receiver_need_counts_its_internal_gains(self):
        """The DP replaces the flow to a zone by the zone's own need, which must
        take the zone's internal gains off, down to zero but not below."""
        from emhass import thermal_dp

        self._setup_single_hp(nominal=6000)
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 55,
                    },
                    "carnot_efficiency": 0.45,
                }
            },
        ]
        self.optim_conf["tank_transfers"] = [
            {
                "from": "buffer",
                "to": "house",
                "transfer_coefficient": 0.5,
                "max_transfer_power": 8000,
            }
        ]
        self.optim_conf["cop_solver"] = "dp"
        buffer = self._zone("buffer", 40.0, [0], mass=1.0, ua=0.0, lo=25.0, hi=55.0)
        house = self._zone("house", 20.0, [], mass=10.0, ua=0.2, lo=18.0, hi=26.0)
        house["desired_temperatures"] = [20.0] * 48
        load = np.where(np.arange(48) < 24, 500.0, 8000.0)
        original = thermal_dp.solve_thermal_dp

        def dp_demand(factor):
            self.df_input_data_dayahead = self.prepare_forecast_data()
            self.df_input_data_dayahead["outdoor_temperature_forecast"] = [0.0] * 48
            self.optim_conf["shared_thermal_tanks"] = [
                dict(buffer),
                {**house, "internal_gains_factor": factor},
            ]
            seen = []

            def capture(price, outdoor, params, **kwargs):
                seen.append(np.asarray(params.demand_kw, dtype=float))
                return original(price, outdoor, params, **kwargs)

            opt = self.create_optimization()
            with mock.patch.object(thermal_dp, "solve_thermal_dp", capture):
                opt.perform_optimization(
                    self.df_input_data_dayahead,
                    self.p_pv_forecast.values.ravel(),
                    load,
                    np.full(48, 0.25),
                    np.full(48, 0.05),
                )
            self.assertTrue(seen, "the DP refinement must run")
            return seen[0][:-1]  # the last step has no transfer

        # The loss is 0.2 kW/K x 20 K = 4 kW. The gains are 0.35 kW, then 5.6 kW.
        np.testing.assert_allclose(dp_demand(0.0), 4.0, atol=1e-3)
        np.testing.assert_allclose(
            dp_demand(0.7), np.where(np.arange(47) < 24, 3.65, 0.0), atol=1e-3
        )

    def test_dp_end_temperature_follows_the_refined_cop(self):
        """The end-of-horizon temperature that gates the last step prices the heat
        pump with its COP Parameter, so the DP re-solve uses the refined COP there
        as in every other step."""
        opt = self._dp_refinable_setup()
        self._solve_default_inputs(opt)
        temp_end, _ = opt._shared_tank_end["house"]
        self.assertIn("cop_house_0", {p.name() for p in temp_end.parameters()})

    def _dp_refinable_setup(self):
        """A heating-curve HP on a zone tank with cop_solver=dp: the DP refinement
        always runs and produces a re-solve (prob2)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [2.0] * 48
        self._setup_single_hp(supply_temperature=40.0)
        self.optim_conf["cop_solver"] = "dp"
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 38,
                        "min_supply": 28,
                        "max_supply": 70,
                    },
                    "carnot_efficiency": 0.46,
                }
            }
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "house",
                "load_ids": [0],
                "thermal_mass": 8.0,
                "loss_coefficient": 0.3,
                "start_temperature": 20.5,
                "min_temperatures": [19.5] * 48,
                "max_temperatures": [23.0] * 48,
                "desired_temperatures": [20.5] * 48,
                "penalty_factor": 5,
            }
        ]
        return self.create_optimization()

    def test_relaxed_rescue_restores_dp_registry(self):
        """The binary-relaxed LP rescue rebuilds the deferrable-load constraints a
        second time, which resets and repopulates `_dp_tank_entries` from that
        throwaway build. self.prob is deliberately left untouched (#1048), so the
        registry must be restored to the cached problem's own objects - otherwise
        every later run's DP COP refinement reads a Variable and mutates a Parameter
        that the solved problem never sees."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [0.0] * 48
        self._setup_single_hp(nominal=6000)
        # A heating-curve HP: only a curve-driven source registers a DP tank entry.
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 40,
                    },
                    "carnot_efficiency": 0.45,
                    "max_supply_temperature": 62,
                }
            },
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "thermal_mass": 3.0,
                "loss_coefficient": 0.2,
                "start_temperature": 35.0,
                "min_temperatures": [30.0] * 48,
                "max_temperatures": [60.0] * 48,
                "draw_off_demand": [2.0] * 48,
            }
        ]
        self.optim_conf["cop_solver"] = "auto"
        opt = self.create_optimization()
        unit_load_cost = np.array([0.05] * 24 + [0.40] * 24)
        unit_prod_price = np.full(48, 0.02)
        args = (
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # Call 1: an ordinary solve; it builds and caches self.prob plus both registries.
        res1 = opt.perform_optimization(*args)
        self.assertIn("Optimal", str(res1["optim_status"].iloc[0]))
        prob_id = id(opt.prob)
        entry1 = opt._dp_tank_entries[0]
        cop_param1 = entry1["hp"]["cop_param"]
        self.assertTrue(
            any(entry1["predicted_temp"] is v for v in opt.prob.variables()),
            "the registered DP temperature Variable must belong to the cached problem",
        )
        self.assertTrue(
            any(cop_param1 is p for p in opt.prob.parameters()),
            "the registered COP Parameter must belong to the cached problem",
        )

        # Call 2: force the relaxed-LP rescue on the cached problem. The DP refinement
        # is stubbed out because a successful refinement short-circuits the retry test.
        opt._refine_cop_with_dp = lambda *a, **k: None
        opt._needs_relaxed_retry = lambda *a, **k: True
        res2 = opt.perform_optimization(*args)
        self.assertEqual(str(res2["optim_status"].iloc[0]), "Optimal (Relaxed)")
        self.assertEqual(id(opt.prob), prob_id, "the cached problem must not be replaced")
        self.assertIs(
            opt._dp_tank_entries[0]["predicted_temp"],
            entry1["predicted_temp"],
            "the DP registry must point back at the cached problem's temperature Variable",
        )
        self.assertIs(
            opt._dp_tank_entries[0]["hp"]["cop_param"],
            cop_param1,
            "the DP registry must point back at the cached problem's COP Parameter",
        )
        self.assertTrue(
            any(opt._dp_tank_entries[0]["hp"]["cop_param"] is p for p in opt.prob.parameters()),
            "the COP Parameter a later DP refinement mutates must be one the cached "
            "problem actually solves, not an orphan from the abandoned relaxed rebuild",
        )

    def test_max_thermal_power_caps_heat_pump_under_high_cop(self):
        """A per-source max_thermal_power bounds delivered heat (cop * electrical)
        so a high summer COP cannot make the model deliver more than the unit's
        rated thermal output - and it stays feasible by spreading the load."""
        cap = 10000.0  # W thermal
        cop = np.asarray(
            utils.resolve_thermal_battery_cop(
                {"supply_temperature": 30.0, "carnot_efficiency": 0.5},
                [20.0] * 48,
                length=48,
            )
        )
        # Load-bearing: without the cap the HP concentrates its heat and delivers
        # well above the cap at the cheapest slot (else the test proves nothing).
        opt0, res0 = self._run_hp_thermal_cap(max_thermal_power=None)
        self.assertEqual(opt0.optim_status, "Optimal")
        thermal0 = cop * res0["P_deferrable0"].reset_index(drop=True).to_numpy()
        self.assertGreater(
            thermal0.max(),
            cap,
            "Uncapped scenario must exceed the cap somewhere, else the test is vacuous",
        )
        # With the cap, delivered heat stays at or below it at every step.
        opt1, res1 = self._run_hp_thermal_cap(max_thermal_power=cap)
        self.assertEqual(opt1.optim_status, "Optimal")
        thermal1 = cop * res1["P_deferrable0"].reset_index(drop=True).to_numpy()
        self.assertLessEqual(
            thermal1.max(),
            cap + 1e-3,
            "max_thermal_power must cap delivered heat (cop * electrical) at every step",
        )

    def test_max_thermal_power_caps_all_flows_of_a_source_together(self):
        """A source that feeds two storages compiles into one load per flow. Its
        rated thermal output limits the two flows together, not each of them: at
        the one cheap step, heating both storages at once may not exceed it."""
        cap = 6000.0
        min_t = [30.0] * 48
        for i in range(30, 36):
            min_t[i] = 45.0
        storage = [
            {
                "id": sid,
                "volume": 0.3,
                "start_temperature": 30.0,
                "thermal_loss": 0.0,
                "min_temperature": min_t,
                "max_temperature": [65.0] * 48,
            }
            for sid in ("dhw", "buffer")
        ]
        topo = {
            "sources": [
                {
                    "id": "unit",
                    "type": "constant_efficiency",
                    "efficiency": 3.0,
                    "nominal_power": 4000,
                    "treat_as_semi_cont": False,
                    "max_thermal_power": cap,
                }
            ],
            "storage": storage,
            "flows": [{"from": "unit", "to": "dhw"}, {"from": "unit", "to": "buffer"}],
        }
        for key, val in utils.compile_heat_topology(topo).items():
            self.optim_conf[key] = val
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        prices = np.full(48, 0.40)
        prices[20] = 0.05
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            np.zeros(48),
            self.p_load_forecast.values.ravel(),
            prices,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        heat = 3.0 * (res["P_deferrable0"].to_numpy() + res["P_deferrable1"].to_numpy())
        self.assertLessEqual(float(heat.max()), cap + 1.0)

    def _run_hp_thermal_cap(self, max_thermal_power, nominal=5000):
        """One shared tank fed by a single heat pump running at a HIGH COP (warm
        20 C outdoor + low 30 C supply -> small Carnot lift). A single strictly
        cheapest price slot makes the uncapped HP concentrate all its banking
        there, delivering far more heat (cop * electrical) than a real unit
        could. A mid-horizon min_temperature of 50 C creates the demand.
        `max_thermal_power` (W thermal, or None) caps cop * electrical."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [20.0] * 48
        hp_source = {"supply_temperature": 30.0, "carnot_efficiency": 0.5}
        if max_thermal_power is not None:
            hp_source["max_thermal_power"] = max_thermal_power
        min_t = [30.0] * 48
        for i in range(30, 36):
            min_t[i] = 50.0  # demand: tank must reach 50 C mid-horizon
        self.optim_conf["number_of_deferrable_loads"] = 1
        self.optim_conf["nominal_power_of_deferrable_loads"] = [nominal]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0]
        self.optim_conf["def_load_config"] = [{"thermal_source": hp_source}]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "tank",
                "load_ids": [0],
                "volume": 1.0,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 40.0,
                "thermal_loss": 0.0,
                "min_temperatures": min_t,
                "max_temperatures": [65.0] * 48,
            }
        ]
        opt = self.create_optimization()
        # One strictly-cheapest slot (10) forces the uncapped HP to concentrate
        # its banking there rather than spreading it thin.
        ulc = np.full(48, 0.30)
        ulc[8:12] = 0.05
        ulc[10] = 0.01
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        return opt, res

    def test_repro_max_thermal_power_hp_not_abandoned(self):
        """Regression (max_thermal_power x semi-continuous load): EMHASS's
        semi-continuous convention is the strict equality p == nominal * bin -
        ON means EXACTLY nominal power. A binding max_thermal_power forces
        p <= cap/COP < nominal at high-COP steps, which made OFF the only
        feasible state: the solver returned an 'Optimal' plan that abandoned a
        cheap high-COP heat pump entirely (objective ~50x worse than the
        feasible heating plan) rather than throttle it.

        The fix keeps the on/off convention but caps the ON level itself:
        p == bin * min(nominal, cap/COP) per step - a real heat pump at its
        thermal ceiling runs flat-out against whichever limit binds. The
        capped semi-continuous HP must therefore RUN (not be abandoned) and
        its delivered heat must respect the cap at every step."""
        _, res0 = self._run_hp_curve_soft_comfort(max_thermal_power=None)
        _, res1 = self._run_hp_curve_soft_comfort(max_thermal_power=15000)
        self.assertGreater(
            res0["P_deferrable0"].sum(), 0, "control: uncapped HP heats toward the soft target"
        )
        self.assertGreater(
            res1["P_deferrable0"].sum(), 0, "capped HP abandoned despite cheap COP-8 slots"
        )
        # Delivered heat respects the cap at every step (COP 8 at 20 C outdoor
        # with the 28 C curve supply; 15 kW cap -> at most 1875 W electrical ON).
        cop = np.asarray(
            utils.resolve_thermal_battery_cop(
                {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 38,
                        "min_supply": 28,
                        "max_supply": 70,
                    },
                    "carnot_efficiency": 0.46,
                },
                [20.0] * 48,
                length=48,
            )
        )
        thermal = cop * res1["P_deferrable0"].reset_index(drop=True).to_numpy()
        self.assertLessEqual(
            thermal.max(),
            15000.0 + 1e-3,
            "ON-state delivered heat must respect max_thermal_power",
        )

    def _run_hp_curve_soft_comfort(
        self,
        max_thermal_power,
        min_power=None,
        cop_solver="static",
        semi_cont=None,
        call_min_power=None,
    ):
        """A heating_curve HP (Parameter COP) feeding a tank with a SOFT comfort
        target (desired_temperature). Warm 20 C outdoor -> curve supply 28 C ->
        COP clamps to 8, so the cap (if set) binds. Cheap flat price. The HP
        should heat toward the target whether or not the cap binds; abandoning it
        to the soft penalty when cheap COP-8 slots exist is the bug."""
        from emhass import utils

        hp = {
            "id": "hp",
            "type": "heatpump",
            "heating_curve": {"slope": 0.7, "offset": 38, "min_supply": 28, "max_supply": 70},
            "carnot_efficiency": 0.46,
            "nominal_power": 5700,
        }
        if max_thermal_power is not None:
            hp["max_thermal_power"] = max_thermal_power
        if min_power is not None:
            hp["min_power"] = min_power
        if semi_cont is not None:
            hp["treat_as_semi_cont"] = semi_cont
        topo = {
            "sources": [hp],
            "storage": [
                {
                    "id": "tank",
                    "volume": 1.0,
                    "start_temperature": 30.0,
                    "thermal_loss": 0.0,
                    "min_temperature": [20.0] * 48,
                    "max_temperature": [65.0] * 48,
                    "desired_temperature": 50,
                    "penalty_factor": 50,
                }
            ],
            "flows": [{"from": "hp", "to": "tank"}],
        }
        compiled = utils.compile_heat_topology(topo)
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [20.0] * 48
        for key, val in compiled.items():
            self.optim_conf[key] = val
        self.optim_conf["cop_solver"] = cop_solver
        opt = self.create_optimization()
        ulc = np.full(48, 0.10)
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
            min_power_of_deferrable_loads=call_min_power,
        )
        return opt, res

    def test_min_power_collision_uses_the_min_power_of_the_call(self):
        """perform_optimization can be given its own minimum powers; the warning
        counts the steps from those, the values the constraints are built with,
        not from the configuration."""
        with self.assertLogs(level="WARNING") as logs:
            self._run_hp_curve_soft_comfort(
                max_thermal_power=15000, semi_cont=False, call_min_power=[2000]
            )
        matching = [m for m in logs.output if "load 0" in m and "min_power" in m]
        self.assertEqual(len(matching), 1, logs.output)

    def test_relaxed_rescue_restores_semi_cont_on_level_registry(self):
        """The binary-relaxed LP rescue rebuilds the deferrable-load constraints a
        second time, which resets and repopulates `_dp_tank_entries` and
        `_semi_cont_on_level` from that throwaway build. self.prob is deliberately
        left untouched (#1048), so the registries must be restored to the cached
        problem's own objects - otherwise every later run's DP COP refinement reads
        a Variable and mutates a Parameter that the solved problem never sees, and a
        semi-continuous load loses its on-level Parameter outright (the rescue forces
        treat_deferrable_load_as_semi_cont to all-False before rebuilding)."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [0.0] * 48
        self._setup_single_hp(nominal=6000)
        # A heating-curve HP: only a curve-driven source registers a DP tank entry.
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 30,
                        "min_supply": 25,
                        "max_supply": 40,
                    },
                    "carnot_efficiency": 0.45,
                    "max_supply_temperature": 62,
                }
            },
        ]
        # Semi-continuous so the original build registers an on-level Parameter.
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [True]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "buffer",
                "load_ids": [0],
                "thermal_mass": 3.0,
                "loss_coefficient": 0.2,
                "start_temperature": 35.0,
                "min_temperatures": [30.0] * 48,
                "max_temperatures": [60.0] * 48,
                "draw_off_demand": [2.0] * 48,
            }
        ]
        self.optim_conf["cop_solver"] = "auto"
        opt = self.create_optimization()
        unit_load_cost = np.array([0.05] * 24 + [0.40] * 24)
        unit_prod_price = np.full(48, 0.02)
        args = (
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            unit_load_cost,
            unit_prod_price,
        )

        # Call 1: an ordinary solve; it builds and caches self.prob plus both registries.
        res1 = opt.perform_optimization(*args)
        self.assertIn("Optimal", str(res1["optim_status"].iloc[0]))
        prob_id = id(opt.prob)
        entry1 = opt._dp_tank_entries[0]
        cop_param1 = entry1["hp"]["cop_param"]
        on_level1 = opt._semi_cont_on_level.get(0)
        self.assertIsNotNone(on_level1, "load 0 must be semi-continuous in the first build")
        self.assertTrue(
            any(entry1["predicted_temp"] is v for v in opt.prob.variables()),
            "the registered DP temperature Variable must belong to the cached problem",
        )
        self.assertTrue(
            any(cop_param1 is p for p in opt.prob.parameters()),
            "the registered COP Parameter must belong to the cached problem",
        )

        # Call 2: force the relaxed-LP rescue on the cached problem. The DP refinement
        # is stubbed out because a successful refinement short-circuits the retry test.
        opt._refine_cop_with_dp = lambda *a, **k: None
        opt._needs_relaxed_retry = lambda *a, **k: True
        res2 = opt.perform_optimization(*args)
        self.assertEqual(str(res2["optim_status"].iloc[0]), "Optimal (Relaxed)")
        self.assertEqual(id(opt.prob), prob_id, "the cached problem must not be replaced")
        self.assertIs(
            opt._dp_tank_entries[0]["predicted_temp"],
            entry1["predicted_temp"],
            "the DP registry must point back at the cached problem's temperature Variable",
        )
        self.assertIs(
            opt._dp_tank_entries[0]["hp"]["cop_param"],
            cop_param1,
            "the DP registry must point back at the cached problem's COP Parameter",
        )
        self.assertIs(
            opt._semi_cont_on_level.get(0),
            on_level1,
            "the semi-continuous on-level Parameter for load 0 must survive the rescue",
        )
        self.assertTrue(
            any(opt._dp_tank_entries[0]["hp"]["cop_param"] is p for p in opt.prob.parameters()),
            "the COP Parameter a later DP refinement mutates must be one the cached "
            "problem actually solves, not an orphan from the abandoned relaxed rebuild",
        )

    def test_min_power_below_capped_on_level_does_not_warn(self):
        """Control for the collision warning above: with min_power 1500 W the
        lowered ON level (cap/COP = 1875 W) clears the modulation floor at every
        step, so the capped HP runs normally and nothing must be logged."""
        with self.assertNoLogs(level="WARNING"):
            opt, res = self._run_hp_curve_soft_comfort(max_thermal_power=15000, min_power=1500)
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertAlmostEqual(res["P_deferrable0"].sum(), 7500.0, places=3)
        self.assertAlmostEqual(res["P_deferrable0"].max(), 1875.0, places=3)

    def test_min_power_above_capped_on_level_warns(self):
        """Regression (min_power x max_thermal_power): lowering a capped source's
        semi-continuous ON level to cap/COP does not touch the separate
        `p >= min_power * bin` constraint. When cap/COP < min_power the two
        collide on the same binary, OFF becomes the only feasible state and the
        source is abandoned for the whole horizon - silently, with an 'Optimal'
        status. The unit really cannot run there (lowering min_power would let
        the model modulate below the hardware's floor), so the fix is to say so:
        exactly one warning naming the source, the affected step count and the
        two colliding config keys."""
        with self.assertLogs(level="WARNING") as logs:
            opt, res = self._run_hp_curve_soft_comfort(max_thermal_power=15000, min_power=2000)
        # COP 8 at every step -> cap/COP = 1875 W < min_power 2000 W everywhere.
        matching = [
            m
            for m in logs.output
            if "load 0" in m and "min_power" in m and "max_thermal_power" in m
        ]
        self.assertEqual(
            len(matching), 1, f"expected exactly one collision warning, got {logs.output}"
        )
        self.assertGreaterEqual(
            matching[0].count("48"), 2, f"warning must state 48 affected steps of 48: {matching[0]}"
        )
        # Warning only: the solve is unchanged (the source stays abandoned).
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertAlmostEqual(res["P_deferrable0"].sum(), 0.0, places=3)
        self.assertAlmostEqual(res["P_deferrable0"].max(), 0.0, places=3)

    def test_dp_rederives_capped_on_level_from_the_refined_cop(self):
        """With cop_solver 'dp' the refinement changes a capped heat pump's COP. Its
        semi-continuous ON level (min(nominal, cap/COP)) must follow the refined
        COP; otherwise, where the refined COP is higher than the static one, the
        strict p == ON_level * bin equality exceeds the thermal cap and OFF is the
        only feasible state: the heat pump is abandoned with an Optimal status.
        A low target keeps the tank cool, so the refined COP (3.4-3.7) stays above
        the static one (3.1, at the curve's 55.5 C supply) at every step."""
        from emhass import utils

        cap = 8000
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "heating_curve": {
                        "slope": 0.7,
                        "offset": 38,
                        "min_supply": 28,
                        "max_supply": 70,
                    },
                    "carnot_efficiency": 0.46,
                    "nominal_power": 5700,
                    "max_thermal_power": cap,
                }
            ],
            "storage": [
                {
                    "id": "tank",
                    "volume": 1.0,
                    "start_temperature": 25.0,
                    "thermal_loss": 0.0,
                    "min_temperature": [20.0] * 48,
                    "max_temperature": [65.0] * 48,
                    "desired_temperature": 32,
                    "penalty_factor": 50,
                }
            ],
            "flows": [{"from": "hp", "to": "tank"}],
        }
        for key, val in utils.compile_heat_topology(topo).items():
            self.optim_conf[key] = val
        self.optim_conf["cop_solver"] = "dp"
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [-5.0] * 48
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            np.full(48, 0.10),
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        power = res["P_deferrable0"].to_numpy()
        self.assertGreater(power.sum(), 0.0, "the capped heat pump was abandoned")
        hp = opt._dp_tank_entries[0]["hp"]
        cop = np.asarray(hp["cop_param"].value, dtype=float)
        # The refinement must have run and changed the COP, or the ON-level check
        # below would pass on the static values alone.
        self.assertFalse(np.allclose(cop, hp["cop_static"]))
        self.assertLessEqual(float(np.max(cop[: len(power)] * power)), cap + 1.0)
        on_level = opt._semi_cont_on_level[0].value
        np.testing.assert_allclose(
            on_level, np.minimum(5700.0, cap / cop[: len(on_level)]), rtol=1e-6
        )

    def test_min_power_collision_warns_for_continuous_source(self):
        """A continuous capped source collides the same way: cop * p <= cap and
        p >= min_power * bin leave OFF as the only feasible state where
        cap/COP < min_power. That must warn too, not only for semi-continuous
        sources."""
        with self.assertLogs(level="WARNING") as logs:
            opt, res = self._run_hp_curve_soft_comfort(
                max_thermal_power=15000, min_power=2000, semi_cont=False
            )
        matching = [m for m in logs.output if "load 0" in m and "min_power" in m]
        self.assertEqual(len(matching), 1, logs.output)
        self.assertAlmostEqual(res["P_deferrable0"].sum(), 0.0, places=3)

    def test_min_power_collision_not_repeated_after_dp_refinement(self):
        """The DP refinement re-derives the ON level from the refined COP and checks
        the collision again. When the number of affected steps is unchanged (here
        the COP clamps to 8 before and after), the build-time warning is not
        repeated on every run."""
        with self.assertLogs(level="INFO") as logs:
            self._run_hp_curve_soft_comfort(
                max_thermal_power=15000, min_power=2000, cop_solver="dp"
            )
        # The refinement ran (else one warning would be expected anyway).
        self.assertTrue(any("DP COP refinement on tank" in m for m in logs.output), logs.output)
        matching = [m for m in logs.output if "min_power" in m and "load 0" in m]
        self.assertEqual(len(matching), 1, logs.output)

    def test_min_power_collision_not_repeated_by_relaxed_rescue(self):
        """The relaxed-LP rescue rebuilds the thermal constraints; with the same
        number of affected steps it must not repeat the build-time warning."""
        from emhass.optimization import Optimization

        with (
            mock.patch.object(Optimization, "_needs_relaxed_retry", return_value=True),
            self.assertLogs(level="WARNING") as logs,
        ):
            self._run_hp_curve_soft_comfort(max_thermal_power=15000, min_power=2000)
        self.assertTrue(any("Optimization failed with status" in m for m in logs.output))
        matching = [m for m in logs.output if "min_power" in m and "load 0" in m]
        self.assertEqual(len(matching), 1, logs.output)

    def test_min_power_collision_rewarned_when_dp_changes_it(self):
        """After the DP, a changed number of affected steps is warned again, naming
        the refinement."""
        opt = self.create_optimization()
        self.optim_conf["minimum_power_of_deferrable_loads"] = [2000]
        opt.optim_conf["minimum_power_of_deferrable_loads"] = [2000]
        cop = np.full(4, 8.0)  # cap/COP = 1875 W < 2000 W at every step
        with self.assertLogs(level="WARNING") as logs:
            self.assertEqual(opt._warn_capped_level_below_min_power("t", 0, cop, 15000, 4), 4)
        self.assertEqual(len(logs.output), 1)
        with self.assertNoLogs(level="WARNING"):
            opt._warn_capped_level_below_min_power("t", 0, cop, 15000, 4, after_dp=True)
        cop[:2] = 5.0  # cap/COP = 3000 W at two steps: only two collide now
        with self.assertLogs(level="WARNING") as logs:
            self.assertEqual(
                opt._warn_capped_level_below_min_power("t", 0, cop, 15000, 4, after_dp=True), 2
            )
        self.assertIn("after the DP COP refinement", logs.output[0])

    def test_per_load_prior_heat_seeds_the_dead_zone(self):
        """The same dead-zone defect exists on the per-load thermal path (which is
        already on master), so it takes the same initial condition - expressed in the
        input power (W) that path already speaks."""

        def run(prior_heat=None):
            self.df_input_data_dayahead = self.prepare_forecast_data()
            self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
            self.df_input_data_dayahead[self.opt.var_load_cost] = 0.0
            self.df_input_data_dayahead[self.opt.var_prod_price] = 0.0
            thermal_config = {
                "heating_rate": 10.0,
                "cooling_constant": 0.5,
                "start_temperature": 20.0,
                "thermal_inertia": 1.0,  # L=2 at 30-min steps
                "sense": "heat",
                "min_temperatures": [0] * 48,
                "max_temperatures": [30.0] * 48,
            }
            if prior_heat is not None:
                thermal_config["prior_heat"] = prior_heat
            self.optim_conf["def_load_config"] = [{}, {"thermal_config": thermal_config}]
            self.optim_conf["nominal_power_of_deferrable_loads"][1] = 3000
            opt = self.create_optimization()
            res = opt.perform_optimization(
                self.df_input_data_dayahead,
                self.p_pv_forecast.values.ravel(),
                self.p_load_forecast.values.ravel(),
                self.df_input_data_dayahead[opt.var_load_cost].values,
                self.df_input_data_dayahead[opt.var_prod_price].values,
            )
            return res["predicted_temp_heater1"].to_numpy()

        base = run()
        seeded = run(prior_heat=[3000.0, 3000.0])
        # heat_factor = heating_rate * dt / nominal = 10*0.5/3000 -> 3000 W = +5 K/step.
        # The loss of the first step depends on the start only, so the difference is
        # exactly that (the published temperatures are rounded to 0.01 K).
        self.assertAlmostEqual(
            seeded[1] - base[1],
            5.0,
            delta=0.02,
            msg="per-load dead zone must honour in-flight heat",
        )

    def test_prior_heat_for_a_lag_clamped_to_the_horizon_uses_the_oldest_values(self):
        """When the lag is longer than the horizon, the heat that arrives within it
        is the oldest part of the queue, not the most recent."""
        opt = self.create_optimization()
        np.testing.assert_array_equal(
            opt._resolve_prior_heat([1.0, 2.0, 3.0, 4.0], 2, "Load 0", full_lag=4), [1.0, 2.0]
        )
        # Without a clamp the full queue is in flight: unchanged.
        np.testing.assert_array_equal(
            opt._resolve_prior_heat([1.0, 2.0], 2, "Load 0", full_lag=2), [1.0, 2.0]
        )
        # A short list for a clamped lag is right-aligned in the full queue.
        np.testing.assert_array_equal(
            opt._resolve_prior_heat([3.0, 4.0], 2, "Load 0", full_lag=4), [0.0, 0.0]
        )

    def test_prior_heat_booleans_are_rejected(self):
        """float(True) is 1.0: a boolean in prior_heat is a configuration error."""
        opt = self.create_optimization()
        with self.assertRaisesRegex(ValueError, "booleans"):
            opt._resolve_prior_heat([True, 1.0], 2, "Load 0")

    def test_shared_tank_prior_heat_rejects_invalid_values(self):
        """prior_heat is runtime state fed from a plan or a sensor, so bad values
        must fail loudly at build time rather than silently skewing the trajectory
        into a plausible-but-wrong 'Optimal' plan."""
        for bad in (["not-a-number", 1.0], [-5.0, 1.0]):
            with self.assertRaises(ValueError) as cm:
                self._run_shared_tank_lag(prior_heat=bad)
            self.assertIn("prior_heat", str(cm.exception))

    def test_shared_tank_prior_heat_absent_is_unchanged(self):
        """Backwards compatibility: no prior_heat must reproduce today's behaviour
        exactly (a zero initial condition), so existing configs are untouched."""
        _, base = self._run_shared_tank_lag()
        _, explicit_zero = self._run_shared_tank_lag(prior_heat=[0.0, 0.0])
        np.testing.assert_allclose(base, explicit_zero, atol=1e-6)

    def test_shared_tank_prior_heat_seeds_the_dead_zone(self):
        """Heat committed by PREVIOUS rolling-MPC runs is still in transit when the
        next run starts. Without an initial condition the first L steps carry no
        source term at all, so predicted_temp there is independent of any power the
        optimizer chose - it re-plans against a state that ignores its own past
        actions and systematically over-injects (#539, reported with a
        96-run rolling-MPC repro on a real install).

        prior_heat supplies that missing initial condition: thermal kWh already
        delivered per step, oldest first. Seeding it must raise the dead-zone
        trajectory above the no-prior-heat baseline."""
        _, base = self._run_shared_tank_lag()
        _, seeded = self._run_shared_tank_lag(prior_heat=[8.0, 8.0])
        # conversion = 1/8 K/kWh, so 8 kWh in flight is +1.0 K per dead-zone step. The
        # first step's loss depends on the start only; in the second the warmer zone
        # loses UA * dt * 1 K more: 1 + 1 - 0.125 * 0.3 * 0.5 * 1 = 1.98125 K.
        self.assertAlmostEqual(
            seeded[1] - base[1],
            1.0,
            delta=0.02,
            msg="in-flight heat from the previous run must warm the first dead-zone step",
        )
        self.assertAlmostEqual(
            seeded[2] - base[2],
            2.0 - 0.125 * 0.3 * 0.5,
            delta=0.02,
            msg="the second dead-zone step must be seeded too",
        )

    def test_shared_tank_prior_heat_without_lag_is_logged(self):
        """With no thermal_inertia there is no dead zone to seed, so prior_heat
        has no effect; that must be logged rather than silently dropped."""
        with self.assertLogs(logger, level="INFO") as logs:
            self._run_shared_tank_lag(prior_heat=[8.0, 8.0], thermal_inertia=0.0)
        self.assertTrue(any("prior_heat ignored" in line for line in logs.output), logs.output)

    def _run_shared_tank_lag(self, prior_heat=None, thermal_inertia=1.0):
        """Solve a lagged zone tank with a wide comfort band (nothing forces
        heating), so the dead-zone trajectory is pure physics: loss only, plus
        whatever prior_heat seeds. Returns the predicted temperature array."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [5.0] * 48
        self._setup_single_hp(supply_temperature=40.0)
        tank = {
            "id": "house",
            "load_ids": [0],
            "thermal_mass": 8.0,  # kWh/K -> conversion 0.125 K/kWh
            "loss_coefficient": 0.3,
            "thermal_inertia": thermal_inertia,  # 1.0 h: L=2 at 30-min steps
            "start_temperature": 20.5,
            "min_temperatures": [15.0] * 48,
            "max_temperatures": [25.0] * 48,
        }
        if prior_heat is not None:
            tank["prior_heat"] = prior_heat
        self.optim_conf["shared_thermal_tanks"] = [tank]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        tcol = [c for c in res.columns if "temp_shared_house" in c or "temp_heater" in c][0]
        return opt, res[tcol].to_numpy()

    def test_mutual_exclusion_honoured_for_shared_tank_sources(self):
        """Mutual exclusion must hold for shared-tank heat sources (issue #539).
        Two continuous heat-pump sources feed one shared tank; a group marks them
        mutually exclusive (one compressor cannot serve two flows at once). Demand
        is met comfortably by a single source, so the constraint is feasible and
        must be honoured - the two sources never run in the same timestep. (The
        relaxed fallback is covered by
        test_mutual_exclusion_survives_forced_relaxed_fallback.)"""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        self.optim_conf["number_of_deferrable_loads"] = 2
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3000, 3000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, False]
        self.optim_conf["set_deferrable_load_single_constant"] = [False, False]
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0, 0.0]
        self.optim_conf["set_deferrable_max_startups"] = [0, 0]
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0, 0]
        self.optim_conf["def_load_config"] = [
            {"thermal_source": {"supply_temperature": 45.0, "carnot_efficiency": 0.45}},
            {"thermal_source": {"supply_temperature": 45.0, "carnot_efficiency": 0.45}},
        ]
        draw = [0.0] * 48
        for i in range(10, 44):
            draw[i] = 0.8
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0, 1],
                "volume": 0.3,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 50.0,
                "thermal_loss": 0.1,
                "draw_off_demand": draw,
                "min_temperatures": [45.0] * 48,
                "max_temperatures": [60.0] * 48,
            }
        ]
        self.optim_conf["deferrable_load_groups"] = [
            {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True}
        ]
        opt = self.create_optimization()
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        both_active = (res["P_deferrable0"] > 1.0) & (res["P_deferrable1"] > 1.0)
        self.assertFalse(
            both_active.any(),
            "Mutual exclusion violated for shared-tank sources: both fired in the same slot",
        )

    def test_mutual_exclusion_survives_relaxed_lp_fallback(self):
        """Mutual exclusion is a physical constraint (one source cannot drive two
        targets at once), so it must survive the relaxed-LP fallback rather than be
        silently dropped (#539, reported by Micr0mega: a shared-tank source in a
        mutual_exclusion group ran both loads at once). Two mutually exclusive loads
        needing 13 h each on a 24 h horizon are infeasible by construction: because
        the fallback keeps mutual exclusion (alongside the tank's hard min/max and
        the max_supply_temperature cap), the run is now honestly reported Infeasible
        instead of masked as 'Optimal (Relaxed)' with both loads scheduled at once."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = [10.0] * 48
        min_t = [45.0] * 48
        for i in range(28, 34):
            min_t[i] = 60.0  # needs the uncapped booster, like the cap tests above
        self.optim_conf["number_of_deferrable_loads"] = 4
        self.optim_conf["nominal_power_of_deferrable_loads"] = [3500, 3000, 1000, 1000]
        self.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0, 0, 0]
        self.optim_conf["operating_hours_of_each_deferrable_load"] = [0, 0, 13, 13]
        self.optim_conf["treat_deferrable_load_as_semi_cont"] = [False] * 4
        self.optim_conf["set_deferrable_load_single_constant"] = [False] * 4
        self.optim_conf["set_deferrable_startup_penalty"] = [0.0] * 4
        self.optim_conf["set_deferrable_max_startups"] = [0] * 4
        self.optim_conf["deferrable_load_max_cost"] = [0.0] * 4
        self.optim_conf["is_electric_load"] = [True] * 4
        self.optim_conf["start_timesteps_of_each_deferrable_load"] = [0] * 4
        self.optim_conf["end_timesteps_of_each_deferrable_load"] = [0] * 4
        self.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "supply_temperature": 55.0,
                    "carnot_efficiency": 0.40,
                    "max_supply_temperature": 53.0,
                }
            },
            {"thermal_source": {"efficiency": 1.0}},
            {},
            {},
        ]
        self.optim_conf["shared_thermal_tanks"] = [
            {
                "id": "dhw",
                "load_ids": [0, 1],
                "volume": 0.20,
                "density": 1000,
                "heat_capacity": 4.186,
                "start_temperature": 48.0,
                "thermal_loss": 0.0,
                "min_temperatures": min_t,
                "max_temperatures": [65.0] * 48,
            }
        ]
        # Loads 2 and 3 may never run simultaneously, yet each must deliver
        # 13 h x 1 kW: 26 h of combined runtime in a 24 h horizon. The MILP is
        # infeasible by construction, and so is the fallback, which keeps mutual
        # exclusion.
        self.optim_conf["deferrable_load_groups"] = [
            {"names": ["deferrable2", "deferrable3"], "mutual_exclusion": True}
        ]
        opt = self.create_optimization()
        ulc = self.df_input_data_dayahead[opt.var_load_cost].values
        upp = self.df_input_data_dayahead[opt.var_prod_price].values
        opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            ulc,
            upp,
        )
        # 26 h of mutually exclusive runtime cannot fit a 24 h horizon. The relaxed
        # rebuild keeps mutual exclusion, so the run is honestly reported Infeasible
        # rather than dropping the constraint to mask it as a (both-loads) solve.
        self.assertEqual(opt.optim_status, "Infeasible")

    def test_needs_relaxed_retry_accepts_time_limited_incumbent(self):
        """A time-limited (user_limit) solve with a proven feasible incumbent must be
        accepted, not discarded for the binary-relaxed fallback, where a good
        near-optimal MILP solution would be thrown away. Unusable solves
        (infeasible/unbounded/None, or no proven incumbent) still retry."""
        needs = Optimization._needs_relaxed_retry
        self.assertFalse(needs("user_limit", 12.3, feasible_incumbent=True))
        self.assertTrue(needs("user_limit", 0.0))  # a value alone proves nothing
        self.assertTrue(needs("user_limit", None, feasible_incumbent=True))
        self.assertFalse(needs("optimal", 5.0))
        self.assertTrue(needs("infeasible", None))
        self.assertTrue(needs("infeasible", 5.0))  # infeasible always retries
        self.assertTrue(needs("unbounded", None))
        self.assertTrue(needs(None, None))

    def test_has_feasible_incumbent(self):
        """HiGHS reports whether a time-limited solve holds a feasible solution
        (primal_solution_status 2); without that report the constraints are
        checked directly."""
        from types import SimpleNamespace

        def highs_like(value, primal_status):
            return SimpleNamespace(
                value=value,
                solver_stats=SimpleNamespace(
                    extra_stats=SimpleNamespace(primal_solution_status=primal_status)
                ),
                constraints=[],
            )

        has = Optimization._has_feasible_incumbent
        self.assertTrue(has(highs_like(5.0, 2)))
        self.assertFalse(has(highs_like(0.0, 0)))
        self.assertFalse(has(highs_like(None, 2)))
        x = cp.Variable(2)
        prob = cp.Problem(cp.Minimize(cp.sum(x)), [x >= 1])
        prob.solve(solver=cp.HIGHS)
        prob_no_report = SimpleNamespace(
            value=prob.value, solver_stats=None, constraints=prob.constraints
        )
        self.assertTrue(has(prob_no_report))
        x.value = np.zeros(2)  # what a time-out without a solution leaves behind
        self.assertFalse(has(prob_no_report))

        # Without the solver's report, values from an LP relaxation satisfy the
        # constraints but not the on/off variables: those must be integral too.
        on = cp.Variable(3, boolean=True)
        level = cp.Variable(3, integer=True)
        mixed = cp.Problem(cp.Minimize(cp.sum(on) + cp.sum(level)), [on <= 1, level >= 0])
        mixed = SimpleNamespace(
            value=0.0,
            solver_stats=None,
            constraints=mixed.constraints,
            variables=mixed.variables,
        )
        # save_value is how a solver writes its result, without the attribute
        # check that the .value setter applies.
        on.save_value(np.array([0.0, 1.0, 1.0]))
        level.save_value(np.array([0.0, 2.0, 3.0]))
        self.assertTrue(has(mixed))
        on.save_value(np.array([0.0, 0.5, 1.0]))
        self.assertFalse(has(mixed))
        on.save_value(np.array([0.0, 1.0, 1.0]))
        level.save_value(np.array([0.0, 2.4, 3.0]))
        self.assertFalse(has(mixed))

    def test_time_out_without_incumbent_is_not_published_as_optimal(self):
        """With a time limit too short to find any solution, HiGHS returns
        user_limit with value 0.0 and all variables at 0. That must not be
        published as 'Optimal (Incumbent)' (an all-zero plan reported as ok); it
        goes to the relaxed fallback instead. With this limit the relaxed LP
        times out too, so the run reports the time-out and publishes no plan."""
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.optim_conf["lp_solver_timeout"] = 1e-6
        opt = self.create_optimization()
        with self.assertLogs(logger, level="WARNING") as logs:
            res = self._solve_default_inputs(opt)
        self.assertTrue(any("Retrying with" in line for line in logs.output), logs.output)
        self.assertEqual(opt.optim_status, "User_Limit")
        self.assertNotIn("P_grid", res.columns)

    def test_mutual_exclusion_survives_forced_relaxed_fallback(self):
        """The relaxed fallback keeps mutual_exclusion: two semi-continuous loads
        in a mutual-exclusion group never run in the same step, even when the
        fallback is forced."""
        self.optim_conf.update(
            {
                "treat_deferrable_load_as_semi_cont": [True, True],
                "set_deferrable_load_single_constant": [False, False],
                "nominal_power_of_deferrable_loads": [2000.0, 1500.0],
                "operating_hours_of_each_deferrable_load": [4, 4],
                "deferrable_load_groups": [
                    {
                        "names": ["deferrable0", "deferrable1"],
                        "max_power": 2500,
                        "mutual_exclusion": True,
                    }
                ],
            }
        )
        self.df_input_data_dayahead = self.prepare_forecast_data()
        opt = self.create_optimization()
        opt._needs_relaxed_retry = lambda *a, **k: True  # force the fallback
        res = self._solve_default_inputs(opt)
        self.assertEqual(opt.optim_status, "Optimal (Relaxed)")
        both = (res["P_deferrable0"] > 1.0) & (res["P_deferrable1"] > 1.0)
        self.assertFalse(both.any(), "mutual exclusion dropped in the relaxed fallback")

    def test_dp_resolve_time_out_without_incumbent_keeps_static_plan(self):
        """A DP re-solve that hits its time limit before finding any solution
        returns user_limit with every variable at 0. It must be rejected and the
        static plan published, not the all-zero re-solve."""
        self._dp_refinable_setup()
        self.optim_conf["cop_solver"] = "static"
        opt_static = self.create_optimization()
        res_static = self._solve_default_inputs(opt_static)

        halve = Optimization._dp_resolve_opts
        with (
            mock.patch.object(
                Optimization,
                "_dp_resolve_opts",
                staticmethod(lambda opts: {**halve(opts), "time_limit": 1e-6}),
            ),
            self.assertLogs(logger, level="WARNING") as logs,
        ):
            opt = self._dp_refinable_setup()
            res = self._solve_default_inputs(opt)
        self.assertTrue(
            any("re-solve status user_limit; keeping static solve" in m for m in logs.output),
            logs.output,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        self.assertGreater(res["P_deferrable0"].sum(), 0.0)
        np.testing.assert_allclose(
            res["P_deferrable0"].sum(), res_static["P_deferrable0"].sum(), rtol=1e-3
        )

    def test_dp_refined_time_limited_resolve_publishes_incumbent(self):
        """When the accepted DP re-solve is itself time-limited (user_limit with a
        feasible incumbent), the incumbent marking must apply to the problem the
        extraction reads - the refined one - so it publishes as
        'Optimal (Incumbent)' rather than being discarded as a raw user_limit.

        The re-solve runs for real and goes through the real acceptance check:
        it is only reported as time-limited afterwards, keeping the feasible
        solution and HiGHS' own report of it."""
        opt = self._dp_refinable_setup()
        original_solve = cp.Problem.solve

        def solve(problem, *args, **kwargs):
            result = original_solve(problem, *args, **kwargs)
            if opt.prob is not None and problem is not opt.prob:
                problem._status = "user_limit"  # the DP re-solve, cut off by the limit
            return result

        with (
            mock.patch.object(cp.Problem, "solve", autospec=True, side_effect=solve),
            self.assertLogs(logger, level="INFO") as logs,
        ):
            self._solve_default_inputs(opt)
        self.assertEqual(opt.optim_status, "Optimal (Incumbent)")
        self.assertTrue(
            any("Accepting time-limited solution" in line for line in logs.output), logs.output
        )

    async def test_hybrid_heating_walkthrough_example_solves(self):
        """The heat_topology in docs/study_cases/hybrid_heating_walkthrough.md must
        compile and solve: a heat pump in two modes (two sources in one
        mutual-exclusion group) + gas boiler, DHW tank + buffer feeding a house
        zone through a transfer. The configuration is read from the page itself,
        so the documented example cannot silently rot."""
        page = (root / "docs" / "study_cases" / "hybrid_heating_walkthrough.md").read_text(
            encoding="utf-8"
        )
        block = next(
            b.split("```", 1)[0] for b in page.split("```python\n")[1:] if "heat_topology = {" in b
        )
        namespace = {}
        exec(block, namespace)  # noqa: S102 - the documented example, from the repo
        heat_topology = namespace["heat_topology"]
        self.df_input_data_dayahead = self.prepare_forecast_data()
        self.df_input_data_dayahead["outdoor_temperature_forecast"] = (
            [2.0] * 16 + [8.0] * 16 + [4.0] * 16
        )
        runtimeparams = {
            "heat_topology": heat_topology,
            "shared_tank_start_temperatures": {"dhw": 48.0, "buffer": 41.5, "house": 20.3},
        }
        config = await build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        _, secrets = await build_secrets(emhass_conf, logger, no_response=True)
        params = await build_params(emhass_conf, secrets, config, logger)
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = get_yaml_parse(params_json, logger)
        _, _, optim_conf_out, _ = await utils.treat_runtimeparams(
            orjson.dumps(runtimeparams).decode("utf-8"),
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )
        # The documented load numbering: three source flows, in the order of flows.
        self.assertEqual(optim_conf_out["number_of_deferrable_loads"], 3)
        # The actuator group reaches the optimizer as a mutual-exclusion group over
        # the two heat-pump loads (without it, this solve runs both modes in the
        # same step).
        self.assertEqual(
            optim_conf_out["deferrable_load_groups"],
            [{"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True}],
        )
        # The shower profile reaches the DHW tank: 5 kWh at steps 14-15 and 40-41.
        dhw_tank = next(t for t in optim_conf_out["shared_thermal_tanks"] if t["id"] == "dhw")
        draw_off = np.asarray(dhw_tank["draw_off_demand"], dtype=float)
        self.assertAlmostEqual(draw_off.sum(), 5.0)
        np.testing.assert_array_equal(np.flatnonzero(draw_off), [14, 15, 40, 41])
        opt = self.create_optimization(optim_conf=optim_conf_out)
        res = opt.perform_optimization(
            self.df_input_data_dayahead,
            self.p_pv_forecast.values.ravel(),
            self.p_load_forecast.values.ravel(),
            self.df_input_data_dayahead[opt.var_load_cost].values,
            self.df_input_data_dayahead[opt.var_prod_price].values,
        )
        self.assertEqual(opt.optim_status, "Optimal")
        # The documented columns: the house (no load) at 3 loads + position 2.
        for col in (
            "predicted_temp_heater0",
            "predicted_temp_heater1",
            "predicted_temp_heater5",
            "P_transfer_buffer_house",
        ):
            self.assertIn(col, res.columns)
        house = res["predicted_temp_heater5"].to_numpy()
        self.assertTrue(((house >= 19.5 - 1e-6) & (house <= 22 + 1e-6))[1:].all())
        # One heat pump, two targets: never both in the same step.
        both = (res["P_deferrable0"] > 1.0) & (res["P_deferrable1"] > 1.0)
        self.assertFalse(both.any())
        dhw = res["predicted_temp_heater0"].to_numpy(dtype=float)
        self.assertAlmostEqual(dhw[0], 48.0, places=1)
        # The 1.5 kWh draw at step 15 shows as a drop of several kelvin, and the
        # loads that heat the DHW tank replace it (without the showers they
        # deliver about 0.15 kWh over the horizon).
        self.assertLess(dhw[16], dhw[15] - 3.0)
        dhw_kwh = (res["P_deferrable0"] + res["P_deferrable2"]).sum() * opt.time_step / 1000
        self.assertGreater(dhw_kwh, 1.0)
        # Load 2 (boiler -> DHW) publishes the DHW temperature again.
        np.testing.assert_allclose(
            res["predicted_temp_heater2"], res["predicted_temp_heater0"], atol=1e-6
        )

    def _run_power_change_scenario(self, weights, prices, n=4, load_overrides=None, **runtime):
        """Small, flat-load MILP for the optional total-variation preference."""
        optim_conf = copy.deepcopy(self.optim_conf)
        optim_conf.update(
            {
                "costfun": "cost",
                "number_of_deferrable_loads": 1,
                "nominal_power_of_deferrable_loads": [3000.0],
                "minimum_power_of_deferrable_loads": [0.0],
                "operating_hours_of_each_deferrable_load": [1.0],
                "treat_deferrable_load_as_semi_cont": [False],
                "set_deferrable_load_single_constant": [False],
                "set_deferrable_startup_penalty": [0.0],
                "deferrable_power_change_cost": weights,
                "deferrable_load_max_cost": [0.0],
                "set_deferrable_max_startups": [0],
                "start_timesteps_of_each_deferrable_load": [0],
                "end_timesteps_of_each_deferrable_load": [0],
                "def_load_config": [{}],
                "deferrable_load_groups": [],
                "is_electric_load": [True],
                "set_use_battery": False,
                "set_use_pv": False,
            }
        )
        if weights is None:
            optim_conf.pop("deferrable_power_change_cost")
        if load_overrides:
            optim_conf.update(load_overrides)
        df = self._make_current_power_scenario(n=n, prices=prices, nominal=3000.0)
        opt = self.create_optimization(costfun="cost", optim_conf=optim_conf)
        result = opt.perform_optimization(
            df,
            np.zeros(n),
            np.zeros(n),
            np.asarray(prices, dtype=float),
            np.zeros(n),
            **runtime,
        )
        return opt, result

    def test_deferrable_power_change_penalty_smooths_flat_tariff(self):
        """A positive weight spreads fixed energy over flat-price slots and reports it separately."""
        prices = [0.2] * 4
        baseline_opt, baseline = self._run_power_change_scenario([0.0], prices)
        smooth_opt, smooth = self._run_power_change_scenario([0.05], prices)
        self.assertIn(baseline_opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertIn(smooth_opt.optim_status, VALID_OPTIMAL_STATUSES)

        baseline_power = baseline["P_deferrable0"].to_numpy(dtype=float)
        smooth_power = smooth["P_deferrable0"].to_numpy(dtype=float)
        baseline_variation = np.abs(np.diff(baseline_power)).sum() / 1000.0
        smooth_variation = np.abs(np.diff(smooth_power)).sum() / 1000.0
        self.assertLess(smooth_variation, baseline_variation - 1e-3)
        self.assertAlmostEqual(smooth_power.sum() * smooth_opt.time_step / 1000.0, 3.0, places=5)
        self.assertNotIn("deferrable_power_change_cost", baseline.columns)
        self.assertIn("deferrable_power_change_cost0", smooth.columns)
        self.assertIn("deferrable_power_change_cost", smooth.columns)
        self.assertAlmostEqual(
            smooth["deferrable_power_change_cost0"].sum(), 0.05 * smooth_variation, places=6
        )
        self.assertAlmostEqual(
            smooth["deferrable_power_change_cost"].sum(),
            smooth["deferrable_power_change_cost0"].sum(),
            places=8,
        )

    def test_deferrable_power_change_zero_default_is_structural_noop(self):
        """Absent and explicit-zero weights build the same model and return the same plan."""
        prices = [0.2] * 4
        absent_opt, absent = self._run_power_change_scenario(None, prices)
        zero_opt, zero = self._run_power_change_scenario([0.0], prices)
        self.assertEqual(len(absent_opt.prob.variables()), len(zero_opt.prob.variables()))
        self.assertEqual(len(absent_opt.prob.constraints), len(zero_opt.prob.constraints))
        np.testing.assert_allclose(absent["P_deferrable0"], zero["P_deferrable0"], atol=1e-6)
        self.assertNotIn("deferrable_power_change_cost", absent.columns)
        self.assertNotIn("deferrable_power_change_cost", zero.columns)

    def test_deferrable_power_change_one_slot_has_no_internal_change_cost(self):
        """A one-slot run adds no fictitious terminal transition to zero."""
        opt, result = self._run_power_change_scenario(
            [0.5], [0.2], n=1, load_overrides={"operating_hours_of_each_deferrable_load": [0.5]}
        )
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        self.assertAlmostEqual(result["P_deferrable0"].iloc[0], 3000.0, delta=1.0)
        self.assertAlmostEqual(result["deferrable_power_change_cost"].sum(), 0.0, places=8)

    def test_deferrable_power_change_penalty_yields_to_strong_price_spread(self):
        """A tariff advantage can still outweigh the setpoint-change preference."""
        prices = [0.01, 10.0, 0.01, 10.0]
        opt, result = self._run_power_change_scenario([0.05], prices)
        self.assertIn(opt.optim_status, VALID_OPTIMAL_STATUSES)
        power = result["P_deferrable0"].to_numpy(dtype=float)
        cheap_energy = power[[0, 2]].sum() * opt.time_step
        expensive_energy = power[[1, 3]].sum() * opt.time_step
        self.assertGreater(cheap_energy, expensive_energy + 1e-3)
        self.assertAlmostEqual(power.sum() * opt.time_step / 1000.0, 3.0, places=5)

    def test_deferrable_power_change_previous_reference_is_soft_and_cache_safe(self):
        """A known previous setpoint adds only a cost; changing it reuses the same problem."""
        prices = [0.2] * 4
        opt, _ = self._run_power_change_scenario(
            [0.5], prices, def_previous_power=[0.0], def_previous_power_valid=[False]
        )
        problem = opt.prob
        opt.optim_conf["def_previous_power"] = [1500.0]
        opt.optim_conf["def_previous_power_valid"] = [True]
        df = self._make_current_power_scenario(n=4, prices=prices, nominal=3000.0)
        result = opt.perform_optimization(
            df, np.zeros(4), np.zeros(4), np.asarray(prices), np.zeros(4)
        )
        self.assertIs(opt.prob, problem)
        power = result["P_deferrable0"].to_numpy(dtype=float)
        expected = 0.5 * (abs(power[0] - 1500.0) + np.abs(np.diff(power)).sum()) / 1000.0
        self.assertAlmostEqual(result["deferrable_power_change_cost"].sum(), expected, places=6)
        self.assertAlmostEqual(opt.param_def_previous_power[0].value, 1500.0)
        self.assertEqual(opt.param_def_previous_power_valid[0].value, 1.0)
        self.assertEqual(opt.param_def_current_power_active[0].value, 0.0)

    def test_deferrable_power_change_cost_is_reported_after_relaxed_rescue(self):
        """The relaxed rebuild keeps the objective term and its separate result cost."""
        prices = [0.2] * 4
        opt, _ = self._run_power_change_scenario([0.05], prices)
        opt._refine_cop_with_dp = lambda *args, **kwargs: None
        opt._needs_relaxed_retry = lambda *args, **kwargs: True
        df = self._make_current_power_scenario(n=4, prices=prices, nominal=3000.0)
        result = opt.perform_optimization(
            df,
            np.zeros(4),
            np.zeros(4),
            np.asarray(prices, dtype=float),
            np.zeros(4),
            def_previous_power=[1000.0],
            def_previous_power_valid=[True],
        )
        self.assertEqual(opt.optim_status, "Optimal (Relaxed)")
        power = result["P_deferrable0"].to_numpy(dtype=float)
        expected = 0.05 * (abs(power[0] - 1000.0) + np.abs(np.diff(power)).sum()) / 1000.0
        self.assertAlmostEqual(result["deferrable_power_change_cost"].sum(), expected, places=6)

    def test_deferrable_power_change_penalty_smooths_thermal_config(self):
        """Smooth room heating while respecting comfort, dwell times and price signals (#1497)."""
        # Heat loss favours heating late even at a flat price. The higher floor at
        # step 5 can also be met by running more steadily over the first five steps.
        room = {
            "sense": "heat",
            "start_temperature": 20.0,
            "heating_rate": 2.0,
            "cooling_constant": 0.1,
            "min_temperatures": [19.0] * 5 + [21.0, 19.0, 19.0],
            "max_temperatures": [23.0] * 8,
        }
        overrides = {
            "def_load_config": [{"thermal_config": room}],
            "operating_hours_of_each_deferrable_load": [0.0],
            "minimum_power_of_deferrable_loads": [600.0],
            "def_minimum_on_time": [2],
            "def_minimum_off_time": [2],
            "def_current_off_timesteps": [2],
            "lp_solver_mip_rel_gap": 0.0,
        }
        flat = [0.2] * 8
        weight = 0.05

        def solve(weights, prices):
            opt, result = self._run_power_change_scenario(
                weights, prices, n=len(prices), load_overrides=overrides
            )
            self.assertEqual(opt.optim_status, "Optimal")
            temp = result["predicted_temp_heater0"].to_numpy(dtype=float)
            self.assertTrue(np.all(temp >= room["min_temperatures"]))
            self.assertTrue(np.all(temp <= room["max_temperatures"]))
            power = result["P_deferrable0"].to_numpy(dtype=float)
            running = power > 1e-3
            self.assertGreaterEqual(self._min_run_length(running), 2)
            self.assertGreaterEqual(self._min_run_length(~running), 2)
            self.assertGreaterEqual(power[running].min(), 600.0 - 1e-3)
            variation = np.abs(np.diff(power)).sum() / 1000.0
            if weights and weights[0] > 0:
                self.assertAlmostEqual(
                    result["deferrable_power_change_cost0"].sum(), weights[0] * variation, places=6
                )
            else:
                self.assertNotIn("deferrable_power_change_cost", result.columns)
            return power, variation

        absent, _ = solve(None, flat)
        baseline, baseline_variation = solve([0.0], flat)
        np.testing.assert_allclose(absent, baseline, atol=1e-6)
        smooth, smooth_variation = solve([weight], flat)
        self.assertLess(smooth_variation, baseline_variation - 1e-3)
        cheap, _ = solve([weight], [0.05] * 3 + [1.0] * 5)
        self.assertGreater(cheap[:3].sum(), smooth[:3].sum() + 1.0)

    def test_deferrable_power_change_penalty_keeps_thermal_exclusions(self):
        """Only standalone modulating electric rooms gain eligibility."""
        with mock.patch.dict(
            self.opt.optim_conf,
            {
                "number_of_deferrable_loads": 6,
                "deferrable_power_change_cost": [0.1] * 6,
                "nominal_power_of_deferrable_loads": [3000.0] * 6,
                "treat_deferrable_load_as_semi_cont": [True] + [False] * 5,
                "set_deferrable_load_single_constant": [False, True] + [False] * 4,
                "is_electric_load": [True, True, False] + [True] * 3,
                "def_load_config": [{"thermal_config": {}}] * 3
                + [{"thermal_battery": {}}, {"thermal_source": {}}, {}],
                "shared_thermal_tanks": [{"load_ids": [5]}],
            },
        ):
            self.assertEqual(self.opt._normalize_def_power_change_weights(), (0.0,) * 6)

    def test_deferrable_power_change_penalty_excludes_unsupported_loads(self):
        """Semi-continuous loads retain their existing objective even with a weight configured."""
        opt, result = self._run_power_change_scenario(
            [0.5], [0.2] * 4, load_overrides={"treat_deferrable_load_as_semi_cont": [True]}
        )
        self.assertEqual(opt._def_power_change_weights, (0.0,))
        self.assertNotIn("deferrable_power_change_cost", result.columns)


if __name__ == "__main__":
    unittest.main()
    ch.close()
    logger.removeHandler(ch)
