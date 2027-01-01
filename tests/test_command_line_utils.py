#!/usr/bin/env python

import asyncio
import copy
import json
import os
import pathlib
import pickle
import re
import shutil
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import aiofiles
import aiohttp
import meteorjson as orjson
import numpy as np
import pandas as pd
import pytz
import time_machine

from emhass import forecast as forecast_module
from emhass import utils
from emhass.command_line import (
    OptimizationCache,
    OptimizationCacheKey,
    SetupContext,
    _apply_df_freq_horizon,
    _get_closest_index,
    _load_opt_res_latest,
    _prepare_dayahead_optim,
    _publish_and_update_freq,
    _publish_from_saved_entities,
    adjust_pv_forecast,
    continual_publish,
    dayahead_forecast_optim,
    export_influxdb_to_csv,
    forecast_model_fit,
    forecast_model_predict,
    forecast_model_tune,
    is_model_outdated,
    main,
    naive_mpc_optim,
    perfect_forecast_optim,
    prepare_forecast_and_weather_data,
    publish_data,
    publish_json,
    regressor_model_fit,
    regressor_model_predict,
    retrieve_home_assistant_data,
    set_input_data_dict,
    weather_forecast_cache,
)
from emhass.forecast import Forecast
from tests.fixture_clock import FIXTURE_NOW, fixture_clock
from tests.http_test_server import HttpTestServer

# The root folder
root = pathlib.Path(utils.get_root(__file__, num_parent=2))
# Build emhass_conf paths
emhass_conf = {}
emhass_conf["data_path"] = root / "data/"
emhass_conf["root_path"] = root / "src/emhass/"
emhass_conf["config_path"] = root / "config.json"
emhass_conf["defaults_path"] = emhass_conf["root_path"] / "data/config_defaults.json"
emhass_conf["associations_path"] = emhass_conf["root_path"] / "data/associations.csv"

# create logger
logger, ch = utils.get_logger(__name__, emhass_conf, save_to_file=False)

rng = np.random.default_rng()


class TestCommandLineAsyncUtils(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    async def get_test_params(set_use_pv=False):
        # Build params with default config and secrets
        if emhass_conf["defaults_path"].exists():
            config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
            _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
            params = await utils.build_params(emhass_conf, secrets, config, logger)
            if set_use_pv:
                params["optim_conf"]["set_use_pv"] = True
        else:
            raise Exception(
                "config_defaults. does not exist in path: " + str(emhass_conf["defaults_path"])
            )
        return params

    async def asyncSetUp(self):
        data_path = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copytree(root / "data", data_path, dirs_exist_ok=True)
        self.enterContext(patch.dict(emhass_conf, {"data_path": data_path}))
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        # Add runtime parameters for forecast lists
        runtimeparams = {
            "pv_power_forecast": [i + 1 for i in range(48)],
            "load_power_forecast": [i + 1 for i in range(48)],
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
        }
        self.runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        self.params_json = orjson.dumps(params).decode("utf-8")

    # Test input data for actions (using data from file)
    @fixture_clock()
    async def test_set_input_data_dict(self):
        costfun = "profit"
        # Test dayahead
        action = "dayahead-optim"
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            self.params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertIsInstance(input_data_dict, dict)
        self.assertIs(input_data_dict["df_input_data"], None)
        self.assertIsInstance(input_data_dict["df_input_data_dayahead"], pd.DataFrame)
        self.assertIsNot(input_data_dict["df_input_data_dayahead"].index.freq, None)
        self.assertEqual(input_data_dict["df_input_data_dayahead"].isnull().sum().sum(), 0)
        self.assertEqual(input_data_dict["fcst"].optim_conf["weather_forecast_method"], "list")
        self.assertEqual(input_data_dict["fcst"].optim_conf["load_forecast_method"], "list")
        self.assertEqual(input_data_dict["fcst"].optim_conf["load_cost_forecast_method"], "list")
        self.assertEqual(
            input_data_dict["fcst"].optim_conf["production_price_forecast_method"], "list"
        )
        # Test publish data
        action = "publish-data"
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            self.params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertIs(input_data_dict["df_input_data"], None)
        self.assertIs(input_data_dict["df_input_data_dayahead"], None)
        self.assertIs(input_data_dict["p_pv_forecast"], None)
        self.assertIs(input_data_dict["p_load_forecast"], None)
        # Test naive mpc
        action = "naive-mpc-optim"
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            self.params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertIsInstance(input_data_dict, dict)
        self.assertIsInstance(input_data_dict["df_input_data_dayahead"], pd.DataFrame)
        self.assertIsNot(input_data_dict["df_input_data_dayahead"].index.freq, None)
        self.assertEqual(input_data_dict["df_input_data_dayahead"].isnull().sum().sum(), 0)
        self.assertEqual(
            len(input_data_dict["df_input_data_dayahead"]), 10
        )  # The default value for prediction_horizon
        # Test Naive mpc with a shorter forecast =
        runtimeparams = {
            "pv_power_forecast": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "load_power_forecast": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "load_cost_forecast": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "prod_price_forecast": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "prediction_horizon": 10,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params = copy.deepcopy(orjson.loads(self.params_json))
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertIsInstance(input_data_dict, dict)
        self.assertIsInstance(input_data_dict["df_input_data_dayahead"], pd.DataFrame)
        self.assertIsNot(input_data_dict["df_input_data_dayahead"].index.freq, None)
        self.assertEqual(input_data_dict["df_input_data_dayahead"].isnull().sum().sum(), 0)
        self.assertEqual(
            len(input_data_dict["df_input_data_dayahead"]), 10
        )  # The default value for prediction_horizon
        # Test naive mpc with a shorter forecast and prediction horizon = 10
        action = "naive-mpc-optim"
        runtimeparams["prediction_horizon"] = 10
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params = copy.deepcopy(orjson.loads(self.params_json))
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertIsInstance(input_data_dict, dict)
        self.assertIsInstance(input_data_dict["df_input_data_dayahead"], pd.DataFrame)
        self.assertIsNot(input_data_dict["df_input_data_dayahead"].index.freq, None)
        self.assertEqual(input_data_dict["df_input_data_dayahead"].isnull().sum().sum(), 0)
        self.assertEqual(
            len(input_data_dict["df_input_data_dayahead"]), 10
        )  # The fixed value for prediction_horizon
        # Test passing just load cost and prod price as lists
        action = "dayahead-optim"
        params = await TestCommandLineAsyncUtils.get_test_params()
        runtimeparams = {
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertEqual(input_data_dict["fcst"].optim_conf["load_cost_forecast_method"], "list")
        self.assertEqual(
            input_data_dict["fcst"].optim_conf["production_price_forecast_method"], "list"
        )

    @staticmethod
    async def _params_with_shared_tank(start_temperature):
        """Default params plus a shared-thermal-tank config (#970 fix).

        Two modulating sources feeding one DHW tank, set in optim_conf exactly as
        a compiled heat_topology leaves them. Returns (params_json,
        runtimeparams_json) ready for set_input_data_dict.
        """
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        params["optim_conf"].update(
            {
                "number_of_deferrable_loads": 2,
                "nominal_power_of_deferrable_loads": [3000, 3000],
                "operating_hours_of_each_deferrable_load": [0, 0],
                "def_load_config": [
                    {"thermal_source": {"efficiency": 3.0}},
                    {"thermal_source": {"efficiency": 1.0}},
                ],
                "shared_thermal_tanks": [
                    {
                        "id": "dhw",
                        "load_ids": [0, 1],
                        "volume": 0.3,
                        "start_temperature": start_temperature,
                        "min_temperatures": [45.0] * 48,
                        "max_temperatures": [65.0] * 48,
                    }
                ],
            }
        )
        runtimeparams = {
            "pv_power_forecast": [i + 1 for i in range(48)],
            "load_power_forecast": [i + 1 for i in range(48)],
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
        }
        params["passed_data"] = runtimeparams
        return (
            orjson.dumps(params).decode("utf-8"),
            orjson.dumps(runtimeparams).decode("utf-8"),
        )

    async def test_set_input_data_dict_bypasses_cache_for_shared_thermal_tanks(self):
        """Shared tanks bake all forecast-dependent state (start_temperature,
        demand, COP, losses) into the problem as constants, and the cache-hit
        refresh path never updates them. So the warm-start cache must be
        bypassed when shared tanks are present, otherwise every MPC tick
        re-solves against the first tick's tank temperature (issue #970).

        Without the bypass, the first call stores the object in the cache and
        the second call returns the same cached (stale) object.
        """
        # Offline weather: the list-forecast Open-Meteo augmentation (#997) is fail-soft
        open_meteo = self.enterContext(
            patch(
                "emhass.forecast.Forecast._get_weather_open_meteo",
                new_callable=AsyncMock,
                return_value=None,
            )
        )
        OptimizationCache.clear(logger)
        params_json, runtimeparams_json = await self._params_with_shared_tank(48.0)
        idd1 = await set_input_data_dict(
            emhass_conf,
            "profit",
            params_json,
            runtimeparams_json,
            "dayahead-optim",
            logger,
            get_data_from_file=True,
        )
        # The optimization object was still built, but never stored in the cache
        self.assertIsNotNone(idd1["opt"])
        self.assertIsNone(
            OptimizationCache._instance,
            "Shared-tank problems must not be stored in the warm-start cache (#970)",
        )
        # A second tick with a NEW tank temperature gets a fresh object, not a
        # stale cached one - so the new start_temperature is honored.
        params_json2, runtimeparams_json2 = await self._params_with_shared_tank(40.0)
        idd2 = await set_input_data_dict(
            emhass_conf,
            "profit",
            params_json2,
            runtimeparams_json2,
            "dayahead-optim",
            logger,
            get_data_from_file=True,
        )
        self.assertIsNot(
            idd2["opt"], idd1["opt"], "Each shared-tank run must build a fresh problem (#970)"
        )
        self.assertEqual(
            idd2["opt"].optim_conf["shared_thermal_tanks"][0]["start_temperature"], 40.0
        )
        open_meteo.assert_awaited()

    async def test_set_input_data_dict_caches_without_shared_thermal_tanks(self):
        """Regression guard: the warm-start cache must still work for ordinary
        (non-shared-tank) configs - the bypass is scoped to shared tanks only.
        """
        OptimizationCache.clear(logger)
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        runtimeparams = {
            "pv_power_forecast": [i + 1 for i in range(48)],
            "load_power_forecast": [i + 1 for i in range(48)],
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
        }
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        idd1 = await set_input_data_dict(
            emhass_conf,
            "profit",
            params_json,
            runtimeparams_json,
            "dayahead-optim",
            logger,
            get_data_from_file=True,
        )
        # Normal config IS cached
        self.assertIsNotNone(OptimizationCache._instance)
        idd2 = await set_input_data_dict(
            emhass_conf,
            "profit",
            params_json,
            runtimeparams_json,
            "dayahead-optim",
            logger,
            get_data_from_file=True,
        )
        # Identical config -> cache hit -> same reused object
        self.assertIs(idd2["opt"], idd1["opt"], "Non-shared configs must still warm-start")

    async def test_cache_hit_plans_like_a_fresh_build(self):
        """A cache hit must return the plan a fresh build of the same inputs gives (#1364).

        B is A with the prices reversed: nothing structural changes, so B reuses A's
        cached problem. Warm-started from A's solution, HiGHS returned A's schedule
        (a run in what is now a 3.75 step) while a fresh build of B plans no run.
        """
        self.enterContext(
            patch(
                "emhass.forecast.Forecast._get_weather_open_meteo",
                new_callable=AsyncMock,
                return_value=None,
            )
        )
        params = await TestCommandLineAsyncUtils.get_test_params()
        params["optim_conf"]["costfun"] = "cost"
        params_json = orjson.dumps(params).decode("utf-8")
        n = 48
        # fmt: off
        prices = [
            2.55, 2.44, 2.44, 2.41, 2.41, 2.49, 2.49, 2.58, 2.58, 2.71, 2.71, 3.75,
            3.75, 3.86, 3.86, 3.81, 3.81, 3.52, 3.52, 2.57, 2.57, 2.5, 2.5, 2.41,
            2.41, 0.99, 0.99, 0.94, 0.94, 0.88, 0.88, 0.97, 0.97, 0.96, 0.96, 1.21,
            1.21, 1.82, 1.82, 2.3, 2.3, 2.71, 2.71, 2.82, 2.82, 2.56, 2.56, 2.35,
        ]
        outdoor = [
            44.0, 44.4, 44.9, 45.3, 45.8, 46.3, 46.8, 47.2, 47.7, 48.0, 48.4, 48.7,
            48.9, 49.0, 49.1, 49.2, 49.3, 49.3, 49.4, 49.2, 49.1, 48.9, 48.6, 48.4,
            48.2, 48.0, 47.7, 47.3, 47.0, 46.4, 45.9, 45.3, 44.7, 44.1, 43.6, 43.1,
            42.6, 42.2, 41.8, 41.4, 41.0, 40.6, 40.2, 40.1, 39.9, 39.8, 39.7, 39.6,
        ]
        # fmt: on
        # A humidifier modelled as a heater (relative humidity in place of degC)
        runtime_a = {
            "prediction_horizon": n,
            "optimization_time_step": 30,
            "load_cost_forecast": prices,
            "outdoor_temperature_forecast": outdoor,
            "prod_price_forecast": [0.0] * n,
            "pv_power_forecast": [0.0] * n,
            "load_power_forecast": [0.0] * n,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [365.0],
            "operating_hours_of_each_deferrable_load": [0],
            "treat_deferrable_load_as_semi_cont": [True],
            "def_current_state": [False],
            "def_load_config": [
                {
                    "thermal_config": {
                        "heating_rate": 5.9,
                        "cooling_constant": 0.47,
                        "start_temperature": 45.0,
                        "sense": "heat",
                        "min_temperatures": [38.0] * n,
                        "max_temperatures": [48.0] * 12
                        + [48.4, 48.6, 48.9, 49.1, 49.2, 49.4, 49.5, 49.5, 49.5]
                        + [49.5, 49.5, 49.4, 49.3, 49.2, 49.0, 48.8, 48.6, 48.3]
                        + [48.0] * 18,
                        "desired_temperatures": [48.0] * n,
                        "overshoot_temperature": 48.0,
                        "penalty_factor": 0.02326,
                    }
                }
            ],
        }
        runtime_b = copy.deepcopy(runtime_a)
        runtime_b["load_cost_forecast"].reverse()

        async def solve(runtime):
            idd = await set_input_data_dict(
                emhass_conf,
                "cost",
                params_json,
                orjson.dumps(runtime).decode("utf-8"),
                "naive-mpc-optim",
                logger,
                get_data_from_file=True,
            )
            opt_res = await naive_mpc_optim(idd, logger, debug=True)
            return idd["opt"], opt_res["P_deferrable0"].round(3).tolist()

        OptimizationCache.clear(logger)
        _, fresh_b = await solve(runtime_b)
        OptimizationCache.clear(logger)
        opt_a, _ = await solve(runtime_a)
        opt_b, cached_b = await solve(runtime_b)
        self.assertIs(opt_b, opt_a, "B must reuse A's cached problem")
        self.assertEqual(cached_b, fresh_b, "A cache hit must plan like a fresh build (#1364)")

    async def _mpc_with_group_limit(self, max_power):
        """One naive-mpc-optim run with a runtime deferrable_load_groups max_power."""
        horizon = 10
        runtimeparams = {
            "prediction_horizon": horizon,
            "pv_power_forecast": [0.0] * horizon,
            "load_power_forecast": [300.0] * horizon,
            "load_cost_forecast": [0.2] * horizon,
            "prod_price_forecast": [0.0] * horizon,
            "operating_hours_of_each_deferrable_load": [1, 0],
            "treat_deferrable_load_as_semi_cont": [False, False],
            "deferrable_load_groups": [
                {"names": ["deferrable0", "deferrable1"], "max_power": max_power}
            ],
        }
        params = copy.deepcopy(orjson.loads(self.params_json))
        params["passed_data"] = runtimeparams
        idd = await set_input_data_dict(
            emhass_conf,
            "profit",
            orjson.dumps(params).decode("utf-8"),
            orjson.dumps(runtimeparams).decode("utf-8"),
            "naive-mpc-optim",
            logger,
            get_data_from_file=True,
        )
        opt_res = await naive_mpc_optim(idd, logger)
        return idd["opt"], opt_res

    async def test_naive_mpc_per_step_group_limit_reuses_cached_problem(self):
        """A new per-step max_power list on each MPC call is a cache hit: the same
        problem object is reused and the new values bind (#1366). A scalar still keys
        by value, as before."""
        OptimizationCache.clear(logger)
        self.addCleanup(OptimizationCache.clear, logger)
        opt1, res1 = await self._mpc_with_group_limit([3000.0] * 5 + [0.0] * 5)
        self.assertIn(opt1.optim_status, ("Optimal", "Optimal (Relaxed)"))
        prob1 = opt1.prob
        combined = (res1["P_deferrable0"] + res1["P_deferrable1"]).to_numpy()
        self.assertTrue((combined[5:] <= 1e-3).all())
        opt2, res2 = await self._mpc_with_group_limit([0.0] * 5 + [3000.0] * 5)
        self.assertIs(opt2, opt1, "a new list of the same length must hit the cache")
        self.assertIs(opt2.prob, prob1, "the cached problem must not be rebuilt")
        self.assertIn(opt2.optim_status, ("Optimal", "Optimal (Relaxed)"))
        combined = (res2["P_deferrable0"] + res2["P_deferrable1"]).to_numpy()
        self.assertTrue((combined[:5] <= 1e-3).all())
        self.assertGreater(combined[5:].max(), 1)
        opt3, _ = await self._mpc_with_group_limit(3000.0)
        self.assertIsNot(opt3, opt1)
        opt4, _ = await self._mpc_with_group_limit(2500.0)
        self.assertIsNot(opt4, opt3, "a scalar max_power is still keyed by value")

    async def test_naive_mpc_overlapping_per_step_groups_swapped_on_a_cache_hit(self):
        """Two overlapping per-step budgets, one with a weighted battery (#1366). The
        second MPC call swaps the two lists: it reuses the cached problem, each group
        is held by its own new list at every step, and the plan's status and objective
        equal a fresh build of the second call (the #1364 guarantee with groups)."""
        self.enterContext(
            patch(
                "emhass.forecast.Forecast._get_weather_open_meteo",
                new_callable=AsyncMock,
                return_value=None,
            )
        )
        OptimizationCache.clear(logger)
        self.addCleanup(OptimizationCache.clear, logger)
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        config.update(
            {
                "set_use_battery": True,
                "inverter_is_hybrid": False,
                "battery_nominal_energy_capacity": 5000,
                "battery_charge_power_max": 2400,
                "battery_discharge_power_max": 2400,
            }
        )
        _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
        params = await utils.build_params(emhass_conf, secrets, config, logger)
        params["optim_conf"]["set_use_pv"] = True
        n = 48
        # A cheap first third. list_a is tight there (1500 W), list_b in the rest
        # (3500 W), so the plan depends on which group holds which list.
        prices = [0.05] * 16 + [0.40] * 32
        list_a = [1500.0] * 16 + [6000.0] * 32
        list_b = [6000.0] * 16 + [3500.0] * 32
        battery_weights = {"battery0": {"charge": 0.8, "discharge": -0.5}}

        def runtime(g0_list, g1_list):
            return {
                "prediction_horizon": n,
                "pv_power_forecast": [0.0] * n,
                "load_power_forecast": [400.0] * n,
                "load_cost_forecast": prices,
                "prod_price_forecast": [0.0] * n,
                "soc_init": 0.1,
                "soc_final": 0.9,
                "number_of_deferrable_loads": 2,
                "nominal_power_of_deferrable_loads": [3000.0, 1500.0],
                "operating_hours_of_each_deferrable_load": [3, 6],
                "treat_deferrable_load_as_semi_cont": [True, False],
                "set_deferrable_load_single_constant": [False, False],
                "deferrable_load_groups": [
                    {"names": ["deferrable0", "deferrable1"], "max_power": g0_list},
                    {
                        "names": ["deferrable0", "deferrable1", "battery0"],
                        "max_power": g1_list,
                        "weights": battery_weights,
                    },
                ],
            }

        async def solve(rt):
            p = copy.deepcopy(params)
            p["passed_data"] = rt
            idd = await set_input_data_dict(
                emhass_conf,
                "profit",
                orjson.dumps(p).decode("utf-8"),
                orjson.dumps(rt).decode("utf-8"),
                "naive-mpc-optim",
                logger,
                get_data_from_file=True,
            )
            res = await naive_mpc_optim(idd, logger)
            return idd["opt"], res

        run_1, run_2 = runtime(list_a, list_b), runtime(list_b, list_a)
        opt_fresh, _ = await solve(run_2)
        status_fresh, objective_fresh = opt_fresh.optim_status, float(opt_fresh.prob.value)
        OptimizationCache.clear(logger)
        opt_1, _ = await solve(run_1)
        self.assertEqual(opt_1.optim_status, "Optimal")
        prob_1, objective_1 = opt_1.prob, float(opt_1.prob.value)
        # The swap matters: run 1 and run 2 do not plan to the same objective.
        self.assertGreater(abs(objective_1 - objective_fresh), 1e-3)
        opt_2, res = await solve(run_2)
        self.assertIs(opt_2, opt_1, "the swapped lists must hit the cache")
        self.assertIs(opt_2.prob, prob_1, "the cached problem must not be rebuilt")
        self.assertEqual(status_fresh, "Optimal")
        self.assertEqual(opt_2.optim_status, status_fresh)
        self.assertAlmostEqual(
            float(opt_2.prob.value), objective_fresh, delta=1e-6 * max(1.0, abs(objective_fresh))
        )
        d0, d1 = res["P_deferrable0"].to_numpy(), res["P_deferrable1"].to_numpy()
        p_batt = res["P_batt"].to_numpy()
        charge, discharge = np.clip(-p_batt, 0, None), np.clip(p_batt, 0, None)
        self.assertTrue((d0 + d1 <= np.array(list_b) + 1e-3).all(), "g0 holds list_b")
        self.assertTrue(
            (d0 + d1 + 0.8 * charge - 0.5 * discharge <= np.array(list_a) + 1e-3).all(),
            "g1 holds list_a",
        )

    async def test_naive_mpc_per_step_group_limit_wrong_length(self):
        """A per-step list that does not match the horizon is a RuntimeParamError naming
        both lengths, so /action answers 400 (#1366)."""
        OptimizationCache.clear(logger)
        self.addCleanup(OptimizationCache.clear, logger)
        with self.assertRaises(utils.RuntimeParamError) as caught:
            await self._mpc_with_group_limit([3000.0] * 9)
        self.assertIn("9 entries", str(caught.exception))
        self.assertIn("10 timesteps", str(caught.exception))

    async def test_deferrable_load_groups_phase_example_end_to_end(self):
        """The #1366 example end to end (config.json -> build_params ->
        treat_runtimeparams -> optimization): a 16 A group on a charger and a roaster
        inside a 25 A phase that also feeds a plug-in battery."""
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        config.update(
            {
                "number_of_deferrable_loads": 2,
                "nominal_power_of_deferrable_loads": [3000, 2400],
                "minimum_power_of_deferrable_loads": [1400, 0],
                "treat_deferrable_load_as_semi_cont": [False, True],
                "set_deferrable_load_single_constant": [False, False],
                "operating_hours_of_each_deferrable_load": [3, 1],
                "set_use_battery": True,
                "battery_nominal_energy_capacity": 5000,
                "battery_charge_power_max": 2400,
                "battery_discharge_power_max": 2400,
                "battery_minimum_state_of_charge": 0.1,
                "inverter_is_hybrid": False,
                "deferrable_load_groups": [
                    {"names": ["deferrable0", "deferrable1"], "max_power": 3300},
                    {
                        "names": ["deferrable0", "deferrable1", "battery0"],
                        "max_power": 5000,
                        "weights": {"battery0": {"charge": 1.0, "discharge": 0.0}},
                    },
                ],
            }
        )
        _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
        params = await utils.build_params(emhass_conf, secrets, config, logger)
        params["optim_conf"]["set_use_pv"] = True
        load_cost = [0.40] * 48
        load_cost[4:10] = [0.05] * 6
        runtimeparams = {
            "pv_power_forecast": [0.0] * 48,
            "load_power_forecast": [300.0] * 48,
            "load_cost_forecast": load_cost,
            "prod_price_forecast": [0.0] * 48,
            "soc_init": 0.1,
            "soc_final": 0.9,
        }
        params["passed_data"] = runtimeparams
        idd = await set_input_data_dict(
            emhass_conf,
            "profit",
            orjson.dumps(params).decode("utf-8"),
            orjson.dumps(runtimeparams).decode("utf-8"),
            "dayahead-optim",
            logger,
            get_data_from_file=True,
        )
        res = await dayahead_forecast_optim(idd, logger)
        self.assertEqual(idd["opt"].optim_status, "Optimal")
        charger, roaster = res["P_deferrable0"], res["P_deferrable1"]
        charge = (-res["P_batt"]).clip(lower=0)
        self.assertLessEqual((charger + roaster).max(), 3300 + 1e-3)
        self.assertLessEqual((charger + roaster + charge).max(), 5000 + 1e-3)
        # 2.4 kW + 1.4 kW is over 3.3 kW, so they never share a step.
        self.assertFalse(((charger > 1) & (roaster > 1)).any())
        at_full = charger >= 3000 - 1e-3
        self.assertTrue(at_full.any())
        self.assertLessEqual(charge[at_full].max(), 2000 + 1e-3)
        self.assertGreater(charge.max(), 1000)

    # Test day-ahead optimization
    async def test_webserver_get_injection_dict(self):
        costfun = "profit"
        action = "dayahead-optim"
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            self.params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        # Create a dummy result matching the index of the input
        mock_res = pd.DataFrame(index=input_data_dict["df_input_data_dayahead"].index)
        mock_res["p_grid"] = 0.0
        mock_res["p_pv"] = 0.0
        mock_res["cost_fun_profit"] = 0.0
        mock_res["optim_status"] = "Optimal"
        input_data_dict["opt"].perform_dayahead_forecast_optim = MagicMock(return_value=mock_res)
        opt_res = await dayahead_forecast_optim(input_data_dict, logger, debug=True)
        injection_dict = utils.get_injection_dict(opt_res)
        self.assertIsInstance(injection_dict, dict)
        self.assertIsInstance(injection_dict["table1"], str)
        self.assertIsInstance(injection_dict["table2"], str)

    # Test data formatting of dayahead optimization with load cost and prod price as lists
    @fixture_clock()
    async def test_dayahead_forecast_optim(self):
        # Test dataframe output of profit dayahead optimization
        costfun = "profit"
        action = "dayahead-optim"
        params = copy.deepcopy(orjson.loads(self.params_json))
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            self.params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        mock_res = pd.DataFrame(index=input_data_dict["df_input_data_dayahead"].index)
        # We need to populate columns that might be checked or used
        mock_res["p_grid"] = 0.0
        mock_res["p_pv"] = 0.0
        input_data_dict["opt"].perform_dayahead_forecast_optim = MagicMock(return_value=mock_res)
        opt_res = await dayahead_forecast_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)
        self.assertEqual(len(opt_res), len(params["passed_data"]["pv_power_forecast"]))
        # Test dayahead output, passing just load cost and prod price as runtime lists (costfun=profit)
        action = "dayahead-optim"
        params = await TestCommandLineAsyncUtils.get_test_params()
        runtimeparams = {
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        # This specific test checks if unit_load_cost matches the passed list,
        # so we must populate it in our mock.
        mock_res_2 = pd.DataFrame(index=pd.date_range("2024-01-01", periods=48, freq="30min"))
        mock_res_2["unit_load_cost"] = runtimeparams["load_cost_forecast"]
        mock_res_2["unit_prod_price"] = runtimeparams["prod_price_forecast"]
        mock_res_2["p_grid"] = 0.0
        input_data_dict["opt"].perform_dayahead_forecast_optim = MagicMock(return_value=mock_res_2)
        opt_res = await dayahead_forecast_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)
        self.assertEqual(input_data_dict["fcst"].optim_conf["load_cost_forecast_method"], "list")
        self.assertEqual(
            input_data_dict["fcst"].optim_conf["production_price_forecast_method"], "list"
        )
        self.assertEqual(
            opt_res["unit_load_cost"].values.tolist(),
            runtimeparams["load_cost_forecast"],
        )
        self.assertEqual(
            opt_res["unit_prod_price"].values.tolist(),
            runtimeparams["prod_price_forecast"],
        )
        # Test dayahead output, using set_use_adjusted_pv = True
        params = await TestCommandLineAsyncUtils.get_test_params()
        params["optim_conf"]["set_use_adjusted_pv"] = True
        params["optim_conf"]["set_use_pv"] = True
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        # Re-use the simple mock from Pass 1 logic
        input_data_dict["opt"].perform_dayahead_forecast_optim = MagicMock(return_value=mock_res)
        opt_res = await dayahead_forecast_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)

    async def test_dayahead_forecast_optim_floors_capacity_peak(self):
        """dayahead-optim must pass current_period_peak to the solver: with a
        capacity tariff the planned import peak is floored at the peak already
        incurred this billing period, exactly as in naive-mpc-optim."""

        async def solve(current_period_peak):
            params = await TestCommandLineAsyncUtils.get_test_params()
            params["optim_conf"]["capacity_cost_per_kw"] = 5.0
            runtimeparams = {
                "load_cost_forecast": [0.1 if i % 12 < 6 else 0.4 for i in range(48)],
                "prod_price_forecast": [0.05] * 48,
                "load_power_forecast": [1500] * 48,
                "pv_power_forecast": [0] * 48,
            }
            if current_period_peak is not None:
                runtimeparams["current_period_peak"] = current_period_peak
            params["passed_data"] = runtimeparams
            input_data_dict = await set_input_data_dict(
                emhass_conf,
                "profit",
                orjson.dumps(params).decode("utf-8"),
                orjson.dumps(runtimeparams).decode("utf-8"),
                "dayahead-optim",
                logger,
                get_data_from_file=True,
            )
            await dayahead_forecast_optim(input_data_dict, logger)
            return float(input_data_dict["opt"].vars["peak_import"].value)

        without = await solve(None)
        with_peak = await solve(8000)
        self.assertLess(without, 8000)
        self.assertGreaterEqual(with_peak, 8000 - 1e-6)
        # The runtime parameter is declared as an array: a one-entry list is the
        # same single value for a one-component tariff.
        self.assertGreaterEqual(await solve([8000]), 8000 - 1e-6)
        # A value cannot add lines to the log: it is logged in its repr, so a
        # newline in a string stays escaped, and the bad value is ignored.
        with self.assertLogs(logger, level="INFO") as logs:
            forged = await solve("8000\nERROR forged entry")
        self.assertLess(forged, 8000)
        self.assertFalse(any("\nERROR" in line for line in logs.output), logs.output)

    async def test_dayahead_forecast_optim_keeps_stage_times_positional(self):
        """stage_times keeps its positional slot after soc_final; the new
        current_period_peak argument comes after it."""
        import inspect

        from emhass.optimization import Optimization

        names = list(inspect.signature(Optimization.perform_dayahead_forecast_optim).parameters)
        self.assertEqual(names.index("stage_times"), names.index("soc_final") + 1)
        self.assertGreater(names.index("current_period_peak"), names.index("stage_times"))

    # Test dataframe output of perfect forecast optimization
    async def test_perfect_forecast_optim(self):
        costfun = "profit"
        action = "perfect-optim"
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            self.params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        with self.assertLogs(logger, level="INFO") as cm:
            opt_res = await perfect_forecast_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)
        self.assertIsInstance(opt_res.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(opt_res.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertIn("cost_fun_" + input_data_dict["costfun"], opt_res.columns)
        self.assertIn(
            "Optimization completed in",
            "\n".join(cm.output),
            "Summary line missing — expected one INFO record from orchestrator",
        )

    # Test naive-mpc with prediction_horizon=72 auto-extends delta_forecast_daily to 2 days
    async def test_naive_mpc_autoextends_horizon_end_to_end(self):
        """Integration test: prediction_horizon=72 (36 h, 2 days at 30-min steps) with
        NO delta_forecast_daily override must cause set_input_data_dict to bump
        delta_forecast_daily from 1 → 2 days, give 72 forecast_dates, and let
        naive_mpc_optim return a 72-row result with no NaNs."""
        costfun = "profit"
        action = "naive-mpc-optim"
        # 72 elements: forecast lists must cover the full 72-step horizon
        runtimeparams = {
            "prediction_horizon": 72,
            "pv_power_forecast": list(range(1, 73)),
            "load_power_forecast": list(range(1, 73)),
            "load_cost_forecast": [0.15] * 72,
            "prod_price_forecast": [0.05] * 72,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params = copy.deepcopy(await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True))
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")

        idd = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertIsInstance(idd, dict)

        # THE KEY INVARIANT: delta_forecast_daily bumped to 2 days by the auto-extend logic
        self.assertEqual(
            idd["fcst"].optim_conf["delta_forecast_daily"].days,
            2,
            "delta_forecast_daily must be bumped to 2 days to cover a 72-step horizon",
        )
        # forecast_dates must cover the full 72-step window
        self.assertEqual(
            len(idd["fcst"].forecast_dates),
            72,
            f"forecast_dates must have exactly 72 entries; got {len(idd['fcst'].forecast_dates)}",
        )

        opt_res = await naive_mpc_optim(idd, logger, debug=True)
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(len(opt_res), 72, f"opt_res must have 72 rows; got {len(opt_res)}")
        self.assertEqual(
            opt_res.isnull().sum().sum(),
            0,
            "opt_res must contain no NaN values",
        )

    @patch("emhass.utils._get_now")
    async def test_naive_mpc_autoextends_dst_short_day_end_to_end(self, mock_now):
        """A 287-step MPC request crossing Sydney spring-forward must produce
        a 287-row optimization result rather than silently truncating to 276."""
        costfun = "profit"
        action = "naive-mpc-optim"
        horizon = 287
        time_zone = pytz.timezone("Australia/Sydney")
        start = time_zone.localize(datetime(2026, 10, 3, 23, 5))
        mock_now.return_value = start.astimezone(UTC)

        runtimeparams = {
            "prediction_horizon": horizon,
            "optimization_time_step": 5,
            "pv_power_forecast": list(range(1, horizon + 1)),
            "load_power_forecast": list(range(1, horizon + 1)),
            "load_cost_forecast": [0.15] * horizon,
            "prod_price_forecast": [0.05] * horizon,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params = copy.deepcopy(await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True))
        params["retrieve_hass_conf"]["time_zone"] = "Australia/Sydney"
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")

        with patch.object(pd.Timestamp, "now", return_value=pd.Timestamp(start)):
            idd = await set_input_data_dict(
                emhass_conf,
                costfun,
                params_json,
                runtimeparams_json,
                action,
                logger,
                get_data_from_file=True,
            )

        self.assertIsInstance(idd, dict)
        self.assertEqual(idd["fcst"].optim_conf["delta_forecast_daily"].days, 2)
        self.assertEqual(len(idd["fcst"].forecast_dates), horizon)

        opt_res = await naive_mpc_optim(idd, logger, debug=True)
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(len(opt_res), horizon)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)

    # Test naive mpc optimization
    async def test_naive_mpc_optim(self):
        # Test mpc optimization
        costfun = "profit"
        action = "naive-mpc-optim"
        params = copy.deepcopy(orjson.loads(self.params_json))
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            self.params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res = await naive_mpc_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)
        self.assertEqual(len(opt_res), 10)
        # Test mpc optimization with runtime parameters similar to the documentation
        runtimeparams = {
            "pv_power_forecast": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.6,
            "operating_hours_of_each_deferrable_load": [1, 3],
            "start_timesteps_of_each_deferrable_load": [-3, 0],
            "end_timesteps_of_each_deferrable_load": [8, 0],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "naive"
        params["optim_conf"]["load_cost_forecast_method"] = "hp_hc_periods"
        params["optim_conf"]["production_price_forecast_method"] = "constant"
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res = await naive_mpc_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)
        self.assertEqual(len(opt_res), 10)
        # Test publish after passing the forecast as list
        # with method_ts_round=first
        costfun = "profit"
        action = "naive-mpc-optim"
        params = copy.deepcopy(orjson.loads(self.params_json))
        params["retrieve_hass_conf"]["method_ts_round"] = "first"
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res = await naive_mpc_optim(input_data_dict, logger, debug=True)
        action = "publish-data"
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            None,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res_first = await publish_data(input_data_dict, logger, opt_res_latest=opt_res)
        self.assertEqual(len(opt_res_first), 1)
        # test mpc and publish with method_ts_round=last and set_use_battery=true
        action = "naive-mpc-optim"
        params = copy.deepcopy(orjson.loads(self.params_json))
        params["retrieve_hass_conf"]["method_ts_round"] = "last"
        params["optim_conf"]["set_use_battery"] = True
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res = await naive_mpc_optim(input_data_dict, logger, debug=True)
        action = "publish-data"
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            None,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res_last = await publish_data(input_data_dict, logger, opt_res_latest=opt_res)
        self.assertEqual(len(opt_res_last), 1)

        # Check if status is published
        from datetime import datetime

        now_precise = datetime.now(input_data_dict["retrieve_hass_conf"]["time_zone"]).replace(
            second=0, microsecond=0
        )
        idx_closest = opt_res.index.get_indexer([now_precise], method="nearest")[0]
        custom_cost_fun_id = {
            "entity_id": "sensor.optim_status",
            "unit_of_measurement": "",
            "friendly_name": "EMHASS optimization status",
        }
        publish_prefix = ""
        response, data = await input_data_dict["rh"].post_data(
            opt_res["optim_status"],
            idx_closest,
            custom_cost_fun_id["entity_id"],
            "",
            custom_cost_fun_id["unit_of_measurement"],
            custom_cost_fun_id["friendly_name"],
            type_var="optim_status",
            publish_prefix=publish_prefix,
        )
        self.assertTrue(hasattr(response, "__class__"))
        self.assertEqual(data["attributes"]["friendly_name"], "EMHASS optimization status")
        # When using set_use_adjusted_pv = True
        action = "naive-mpc-optim"
        params = copy.deepcopy(orjson.loads(self.params_json))
        params["optim_conf"]["set_use_adjusted_pv"] = True
        params["optim_conf"]["set_use_pv"] = True
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            self.runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res = await naive_mpc_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)
        self.assertEqual(len(opt_res), 10)

    async def test_forecast_model_predict_with_model_trained_on_another_sensor(self):
        # A model fitted on the stock sensor, then predicted after var_model switched to a
        # custom load sensor, gets the custom sensor's history as its last window (#1208).
        params = await TestCommandLineAsyncUtils.get_test_params()
        runtimeparams = {
            "historic_days_to_retrieve": 20,
            "model_type": "long_train_data",
            "var_model": "sensor.power_load_no_var_loads",
            "sklearn_model": "KNeighborsRegressor",
            "num_lags": 48,
            "split_date_delta": "48h",
            "perform_backtest": False,
        }
        params["optim_conf"]["load_forecast_method"] = "skforecast"
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            "profit",
            orjson.dumps(params).decode("utf-8"),
            orjson.dumps(runtimeparams).decode("utf-8"),
            "forecast-model-fit",
            logger,
            get_data_from_file=True,
        )
        idx = pd.date_range(end=pd.Timestamp.now(), periods=48 * 10, freq="30min")
        df_stock = utils.set_df_index_freq(
            pd.DataFrame({"sensor.power_load_no_var_loads": rng.random(len(idx)) * 100}, index=idx)
        )
        input_data_dict["df_input_data"] = df_stock
        _, _, mlf = await forecast_model_fit(input_data_dict, logger, debug=True)
        self.assertEqual(mlf.var_model, "sensor.power_load_no_var_loads")
        input_data_dict["params"]["passed_data"]["var_model"] = "sensor.custom_load"
        input_data_dict["df_input_data"] = df_stock.rename(
            columns={"sensor.power_load_no_var_loads": "sensor.custom_load"}
        )
        with self.assertLogs(logger, level="WARNING") as logs:
            df_pred = await forecast_model_predict(input_data_dict, logger, debug=True, mlf=mlf)
        self.assertEqual(len(df_pred), mlf.num_lags)
        self.assertTrue(any("forecast-model-fit" in m for m in logs.output))

    # Test outputs of fit, predict and tune
    async def test_forecast_model_fit_predict_tune(self):
        # Private data_path so the synthetic load_forecast.pkl never touches repository data
        tmp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(tmp_dir.cleanup)
        tmp_data_path = pathlib.Path(tmp_dir.name)
        for fixture in ("long_train_data.pkl", "test_df_final.pkl"):
            shutil.copy(emhass_conf["data_path"] / fixture, tmp_data_path / fixture)
        tmp_conf = {**emhass_conf, "data_path": tmp_data_path}
        costfun = "profit"
        action = "forecast-model-fit"
        params = await TestCommandLineAsyncUtils.get_test_params()
        runtimeparams = {
            "historic_days_to_retrieve": 20,
            "model_type": "long_train_data",
            "var_model": "sensor.power_load_no_var_loads",
            "sklearn_model": "KNeighborsRegressor",
            "num_lags": 48,
            "split_date_delta": "48h",
            "perform_backtest": False,
            "model_predict_publish": True,
            "model_predict_entity_id": "sensor.p_load_forecast_knn",
            "model_predict_unit_of_measurement": "W",
            "model_predict_friendly_name": "Load Power Forecast KNN regressor",
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["optim_conf"]["load_forecast_method"] = "skforecast"
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            tmp_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertEqual(input_data_dict["params"]["passed_data"]["model_type"], "long_train_data")
        self.assertEqual(
            input_data_dict["params"]["passed_data"]["sklearn_model"], "KNeighborsRegressor"
        )
        self.assertIs(input_data_dict["params"]["passed_data"]["perform_backtest"], False)
        default_file_path = tmp_conf["data_path"] / "load_forecast.pkl"
        created_dummy = False
        if default_file_path.exists():
            default_file_path.unlink()
        idx = pd.date_range(end=pd.Timestamp.now(), periods=60, freq="30min")
        df_dummy = pd.DataFrame({"sensor.power_load_no_var_loads": [100.0] * 60}, index=idx)
        dummy_data = (df_dummy, None, None, None)
        with default_file_path.open("wb") as f:
            pickle.dump(dummy_data, f)
        created_dummy = True
        try:
            input_data_dict = await set_input_data_dict(
                tmp_conf,
                costfun,
                self.params_json,
                self.runtimeparams_json,
                action,
                logger,
                get_data_from_file=True,
            )
        finally:
            if created_dummy and default_file_path.exists():
                default_file_path.unlink()
        self.assertEqual(input_data_dict["params"]["passed_data"]["model_type"], "load_forecast")
        self.assertIsInstance(input_data_dict["df_input_data"], pd.DataFrame)
        idx_fresh = pd.date_range(end=pd.Timestamp.now(), periods=48 * 10, freq="30min")
        df_fresh = pd.DataFrame(
            {"sensor.power_load_no_var_loads": rng.random(len(idx_fresh)) * 100},
            index=idx_fresh,
        )
        df_fresh = utils.set_df_index_freq(df_fresh)
        input_data_dict["df_input_data"] = df_fresh
        df_fit_pred, df_fit_pred_backtest, mlf = await forecast_model_fit(
            input_data_dict, logger, debug=True
        )
        self.assertIsInstance(df_fit_pred, pd.DataFrame)
        self.assertIs(df_fit_pred_backtest, None)
        injection_dict = utils.get_injection_dict_forecast_model_fit(df_fit_pred, mlf)
        self.assertIsInstance(injection_dict, dict)
        self.assertIsInstance(injection_dict["figure_0"], str)
        # Re-inject fresh data for predict
        input_data_dict["df_input_data"] = df_fresh
        df_pred = await forecast_model_predict(
            input_data_dict, logger, use_last_window=False, debug=True, mlf=mlf
        )
        self.assertIsInstance(df_pred, pd.Series)
        self.assertEqual(df_pred.isnull().sum().sum(), 0)
        df_pred = await forecast_model_predict(input_data_dict, logger, debug=True, mlf=mlf)
        self.assertIsInstance(df_pred, pd.Series)
        self.assertEqual(df_pred.isnull().sum().sum(), 0)
        df_pred_optim, mlf = await forecast_model_tune(input_data_dict, logger, debug=True, mlf=mlf)
        self.assertIsInstance(df_pred_optim, pd.DataFrame)
        self.assertIs(mlf.is_tuned, True)
        injection_dict = utils.get_injection_dict_forecast_model_tune(df_fit_pred, mlf)
        self.assertIsInstance(injection_dict, dict)
        self.assertIsInstance(injection_dict["figure_0"], str)

    # Test data formatting of regressor model fit amd predict
    async def test_regressor_model_fit_predict(self):
        costfun = "profit"
        action = "regressor-model-fit"  # fit and predict methods
        params = await TestCommandLineAsyncUtils.get_test_params()
        runtimeparams = {
            "csv_file": "heating_prediction.csv",
            "features": ["degreeday", "solar"],
            "target": "hour",
            "regression_model": "LassoRegression",
            "model_type": "heating_hours_degreeday",
            "timestamp": "timestamp",
            "date_features": ["month", "day_of_week"],
            "mlr_predict_entity_id": "sensor.predicted_hours_test",
            "mlr_predict_unit_of_measurement": "h",
            "mlr_predict_friendly_name": "Predicted hours",
            "new_values": [12.79, 4.766, 1, 2],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertEqual(
            input_data_dict["params"]["passed_data"]["model_type"],
            "heating_hours_degreeday",
        )
        self.assertEqual(
            input_data_dict["params"]["passed_data"]["regression_model"],
            "LassoRegression",
        )
        self.assertEqual(
            input_data_dict["params"]["passed_data"]["csv_file"],
            "heating_prediction.csv",
        )
        mlr = await regressor_model_fit(input_data_dict, logger, debug=True)

        # def test_regressor_model_predict(self):
        costfun = "profit"
        action = "regressor-model-predict"  # predict methods
        params = await TestCommandLineAsyncUtils.get_test_params()
        runtimeparams = {
            "csv_file": "heating_prediction.csv",
            "features": ["degreeday", "solar"],
            "target": "hour",
            "regression_model": "LassoRegression",
            "model_type": "heating_hours_degreeday",
            "timestamp": "timestamp",
            "date_features": ["month", "day_of_week"],
            "mlr_predict_entity_id": "sensor.predicted_hours_test",
            "mlr_predict_unit_of_measurement": "h",
            "mlr_predict_friendly_name": "Predicted hours",
            "new_values": [12.79, 4.766, 1, 2],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")

        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertEqual(
            input_data_dict["params"]["passed_data"]["model_type"],
            "heating_hours_degreeday",
        )
        self.assertEqual(
            input_data_dict["params"]["passed_data"]["mlr_predict_friendly_name"],
            "Predicted hours",
        )

        await regressor_model_predict(input_data_dict, logger, debug=True, mlr=mlr)

    # CLI test action that does not exist
    async def test_main_wrong_action(self):
        with patch(
            "sys.argv",
            [
                "main",
                "--action",
                "test",
                "--config",
                str(emhass_conf["config_path"]),
                "--debug",
                "True",
            ],
        ):
            opt_res = await main()
            self.assertIsNone(opt_res)

    # CLI test that "False" is not read as True for the boolean arguments
    async def test_main_false_bool_arguments(self):
        argv = ["main", "--action", "test", "--config", str(emhass_conf["config_path"])]
        with (
            patch("sys.argv", argv + ["--debug", "False", "--log2file", "False"]),
            patch(
                "emhass.command_line.utils.get_logger", return_value=(MagicMock(), MagicMock())
            ) as mock_get_logger,
            patch(
                "emhass.command_line.set_input_data_dict", new_callable=AsyncMock, return_value={}
            ) as mock_set_input_data_dict,
        ):
            await main()
        self.assertIs(mock_get_logger.call_args.kwargs["save_to_file"], False)
        # get_data_from_file is the last positional argument
        self.assertIs(mock_set_input_data_dict.call_args.args[-1], False)

    # CLI test that a boolean argument rejects a value that is not a boolean
    async def test_main_invalid_bool_argument(self):
        with patch("sys.argv", ["main", "--action", "test", "--debug", "maybe"]):
            with self.assertRaises(SystemExit):
                await main()

    # CLI test action perfect-optim action
    async def test_main_perfect_forecast_optim(self):
        test_params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        # We patch sys.argv to simulate CLI args
        # AND we patch the Optimization method to return a dummy result instantly
        with (
            patch(
                "sys.argv",
                [
                    "main",
                    "--action",
                    "perfect-optim",
                    "--config",
                    str(emhass_conf["config_path"]),
                    "--data",
                    str(emhass_conf["data_path"]),
                    "--debug",
                    "True",
                    "--params",
                    orjson.dumps(test_params).decode("utf-8"),
                ],
            ),
            patch("emhass.optimization.Optimization.perform_perfect_forecast_optim") as mock_optim,
        ):
            # Setup the mock return value to satisfy assertions
            # Create a dataframe with a timezone-aware index (required by assertions)
            idx = pd.date_range("2024-01-01", periods=48, freq="30min", tz="Europe/Paris")
            mock_df = pd.DataFrame(index=idx)
            mock_df["cost_fun_profit"] = 0.0  # Add column expected by logical checks
            mock_df["p_grid"] = 0.0
            mock_optim.return_value = mock_df
            opt_res = await main()

        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)
        self.assertIsInstance(opt_res.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(
            opt_res.index.dtype,
            pd.core.dtypes.dtypes.DatetimeTZDtype,
        )

    # CLI test dayahead forecast optimzation action
    async def test_main_dayahead_forecast_optim(self):
        # --- FIX: Mock Optimization class method using patch ---
        # Because we call main(), we can't access input_data_dict directly.
        # We must patch the class method itself.
        with (
            patch(
                "sys.argv",
                [
                    "main",
                    "--action",
                    "dayahead-optim",
                    "--config",
                    str(emhass_conf["config_path"]),
                    "--data",
                    str(emhass_conf["data_path"]),
                    "--params",
                    self.params_json,
                    "--runtimeparams",
                    self.runtimeparams_json,
                    "--debug",
                    "True",
                ],
            ),
            patch("emhass.optimization.Optimization.perform_dayahead_forecast_optim") as mock_optim,
        ):
            # Setup the mock return value
            mock_df = pd.DataFrame(index=pd.date_range("2024-01-01", periods=48, freq="30min"))
            mock_df["p_grid"] = 0.0
            mock_optim.return_value = mock_df
            opt_res = await main()
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)

    # CLI test naive mpc optimzation action
    async def test_main_naive_mpc_optim(self):
        with patch(
            "sys.argv",
            [
                "main",
                "--action",
                "naive-mpc-optim",
                "--config",
                str(emhass_conf["config_path"]),
                "--data",
                str(emhass_conf["data_path"]),
                "--params",
                self.params_json,
                "--runtimeparams",
                self.runtimeparams_json,
                "--debug",
                "True",
            ],
        ):
            opt_res = await main()
        self.assertIsInstance(opt_res, pd.DataFrame)
        self.assertEqual(opt_res.isnull().sum().sum(), 0)
        self.assertEqual(len(opt_res), 10)

    # CLI test forecast model fit action
    async def test_main_forecast_model_fit(self):
        params = copy.deepcopy(orjson.loads(self.params_json))
        runtimeparams = {
            "historic_days_to_retrieve": 20,
            "model_type": "long_train_data",
            "var_model": "sensor.power_load_no_var_loads",
            "sklearn_model": "KNeighborsRegressor",
            "num_lags": 48,
            "split_date_delta": "48h",
            "perform_backtest": False,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params["optim_conf"]["load_forecast_method"] = "skforecast"
        params_json = orjson.dumps(params).decode("utf-8")
        with patch(
            "sys.argv",
            [
                "main",
                "--action",
                "forecast-model-fit",
                "--config",
                str(emhass_conf["config_path"]),
                "--params",
                params_json,
                "--runtimeparams",
                runtimeparams_json,
                "--debug",
                "True",
            ],
        ):
            df_fit_pred, df_fit_pred_backtest, _ = await main()
        self.assertIsInstance(df_fit_pred, pd.DataFrame)
        self.assertIs(df_fit_pred_backtest, None)

    # CLI test forecast model predict action
    async def test_main_forecast_model_predict(self):
        params = copy.deepcopy(orjson.loads(self.params_json))
        runtimeparams = {
            "historic_days_to_retrieve": 20,
            "model_type": "long_train_data",
            "var_model": "sensor.power_load_no_var_loads",
            "sklearn_model": "KNeighborsRegressor",
            "num_lags": 48,
            "split_date_delta": "48h",
            "perform_backtest": False,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params["optim_conf"]["load_forecast_method"] = "skforecast"
        params_json = orjson.dumps(params).decode("utf-8")
        with patch(
            "sys.argv",
            [
                "main",
                "--action",
                "forecast-model-predict",
                "--config",
                str(emhass_conf["config_path"]),
                "--params",
                params_json,
                "--runtimeparams",
                runtimeparams_json,
                "--debug",
                "True",
            ],
        ):
            df_pred = await main()
        self.assertIsInstance(df_pred, pd.Series)
        self.assertEqual(df_pred.isnull().sum().sum(), 0)

    # CLI test forecast model tune action
    async def test_main_forecast_model_tune(self):
        params = copy.deepcopy(orjson.loads(self.params_json))
        runtimeparams = {
            "historic_days_to_retrieve": 20,
            "model_type": "long_train_data",
            "var_model": "sensor.power_load_no_var_loads",
            "sklearn_model": "KNeighborsRegressor",
            "num_lags": 48,
            "split_date_delta": "48h",
            "perform_backtest": False,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params["optim_conf"]["load_forecast_method"] = "skforecast"
        params_json = orjson.dumps(params).decode("utf-8")
        with patch(
            "sys.argv",
            [
                "main",
                "--action",
                "forecast-model-tune",
                "--config",
                str(emhass_conf["config_path"]),
                "--params",
                params_json,
                "--runtimeparams",
                runtimeparams_json,
                "--debug",
                "True",
            ],
        ):
            df_pred_optim, mlf = await main()
        self.assertIsInstance(df_pred_optim, pd.DataFrame)
        self.assertIs(mlf.is_tuned, True)

    # CLI test regressor model fit action
    async def test_main_regressor_model_fit(self):
        params = copy.deepcopy(orjson.loads(self.params_json))
        runtimeparams = {
            "csv_file": "heating_prediction.csv",
            "features": ["degreeday", "solar"],
            "target": "hour",
            "regression_model": "LassoRegression",
            "model_type": "heating_hours_degreeday",
            "timestamp": "timestamp",
            "date_features": ["month", "day_of_week"],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        with patch(
            "sys.argv",
            [
                "main",
                "--action",
                "regressor-model-fit",
                "--config",
                str(emhass_conf["config_path"]),
                "--params",
                params_json,
                "--runtimeparams",
                runtimeparams_json,
                "--debug",
                "True",
            ],
        ):
            await main()

    # CLI test regressor model predict action
    async def test_main_regressor_model_predict(self):
        params = copy.deepcopy(orjson.loads(self.params_json))
        runtimeparams = {
            "csv_file": "heating_prediction.csv",
            "features": ["degreeday", "solar"],
            "target": "hour",
            "regression_model": "LassoRegression",
            "model_type": "heating_hours_degreeday",
            "timestamp": "timestamp",
            "date_features": ["month", "day_of_week"],
            "new_values": [12.79, 4.766, 1, 2],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params["optim_conf"]["load_forecast_method"] = "skforecast"
        params_json = orjson.dumps(params).decode("utf-8")
        with patch(
            "sys.argv",
            [
                "main",
                "--action",
                "regressor-model-predict",
                "--config",
                str(emhass_conf["config_path"]),
                "--params",
                params_json,
                "--runtimeparams",
                runtimeparams_json,
                "--debug",
                "True",
            ],
        ):
            prediction = await main()
        self.assertIsInstance(prediction, np.ndarray)

    # CLI test publish data action
    async def test_main_publish_data(self):
        with patch(
            "sys.argv",
            [
                "main",
                "--action",
                "publish-data",
                "--config",
                str(emhass_conf["config_path"]),
                "--debug",
                "True",
            ],
        ):
            opt_res = await main()
            self.assertFalse(opt_res.empty)

    # Test export_influxdb_to_csv
    async def test_export_influxdb_to_csv(self):
        from unittest.mock import AsyncMock, patch

        costfun = "profit"
        action = "export-influxdb-to-csv"
        # Test Success Case
        params = copy.deepcopy(orjson.loads(self.params_json))
        runtimeparams = {
            "sensor_list": [
                "sensor.power_load_no_var_loads",
                "sensor.power_photovoltaics",
            ],
            "csv_filename": "test_export.csv",
            "start_time": "2025-11-10",
            "end_time": "2025-11-11",
            "resample_freq": "30min",
            "handle_nan": "interpolate",
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,  # Use True to avoid HA calls
        )
        # Mock rh.use_influxdb
        input_data_dict["rh"].use_influxdb = True
        # Create mock data
        index = pd.date_range(
            start="2025-11-10",
            end="2025-11-12",
            freq="10min",
            tz=input_data_dict["rh"].time_zone,
        )
        data = {
            "sensor.power_load_no_var_loads": rng.random(len(index)) * 1000,
            "sensor.power_photovoltaics": rng.random(len(index)) * 5000,
        }
        df_final_mock = pd.DataFrame(data, index=index)
        # Add some NaNs to test handle_nan
        df_final_mock.iloc[5:10, 0] = np.nan
        input_data_dict["rh"].get_data = AsyncMock(return_value=True)
        input_data_dict["rh"].df_final = df_final_mock
        # Mock the final to_csv call to avoid writing a file
        with patch("pandas.DataFrame.to_csv") as mock_to_csv:
            success = await export_influxdb_to_csv(input_data_dict, logger)
            self.assertTrue(success)
            # Check if to_csv was called
            mock_to_csv.assert_called_once()
            # Check call args
            args, kwargs = mock_to_csv.call_args
            self.assertFalse(kwargs["index"], False)
            self.assertIsInstance(args[0], pathlib.Path)
            self.assertEqual(args[0].name, "test_export.csv")
        # Test InfluxDB Disabled
        input_data_dict["rh"].use_influxdb = False
        success = await export_influxdb_to_csv(input_data_dict, logger)
        self.assertFalse(success)
        # Test Missing Params (e.g., sensor_list)
        params_no_sensors = copy.deepcopy(orjson.loads(self.params_json))
        runtimeparams_no_sensors = {
            "csv_filename": "test_export.csv",
            "start_time": "2025-11-10",
        }
        runtimeparams_no_sensors_json = orjson.dumps(runtimeparams_no_sensors).decode("utf-8")
        params_no_sensors["passed_data"] = runtimeparams_no_sensors
        params_no_sensors_json = orjson.dumps(params_no_sensors).decode("utf-8")
        input_data_dict_no_sensors = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_no_sensors_json,
            runtimeparams_no_sensors_json,
            action,
            logger,
            get_data_from_file=True,
        )
        input_data_dict_no_sensors["rh"].use_influxdb = True
        # This should fail inside export_influxdb_to_csv due to missing 'sensor_list'
        success = await export_influxdb_to_csv(input_data_dict_no_sensors, logger)
        self.assertFalse(success)
        # Test rh.get_data fails
        input_data_dict["rh"].use_influxdb = True  # Reset from test 2
        # FIX: Use AsyncMock here as well
        input_data_dict["rh"].get_data = AsyncMock(return_value=False)  # Mock get_data to fail
        input_data_dict["rh"].df_final = None
        success = await export_influxdb_to_csv(input_data_dict, logger)
        self.assertFalse(success)

    # Test that runtime costfun parameter overrides config costfun parameter
    async def test_costfun_runtime_override(self):
        """Test that runtime costfun parameter correctly overrides config costfun parameter."""
        # Build params with default config
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        # Set costfun in config to 'profit'
        params["optim_conf"]["costfun"] = "profit"
        # Add runtime parameters with costfun override
        runtimeparams = {
            "pv_power_forecast": [i + 1 for i in range(48)],
            "load_power_forecast": [i + 1 for i in range(48)],
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
            "costfun": "cost",  # Override to 'cost'
        }
        params_json = orjson.dumps(params).decode("utf-8")
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        # The costfun passed to set_input_data_dict is from the config (before runtime params)
        costfun_from_config = "profit"
        action = "dayahead-optim"
        # Call set_input_data_dict
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun_from_config,  # This is 'profit' from config
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        # Check that the costfun in input_data_dict is the runtime parameter value ('cost')
        self.assertEqual(
            input_data_dict["costfun"],
            "cost",
            "Runtime parameter 'costfun' should override config parameter",
        )
        # Also test with 'self-consumption' as another option
        runtimeparams["costfun"] = "self-consumption"
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun_from_config,  # Still 'profit' from config
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertEqual(
            input_data_dict["costfun"],
            "self-consumption",
            "Runtime parameter 'costfun' should override config parameter for self-consumption",
        )
        # Also test when costfun is NOT provided as runtime parameter
        runtimeparams_no_costfun = {
            "pv_power_forecast": [i + 1 for i in range(48)],
            "load_power_forecast": [i + 1 for i in range(48)],
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
            # No costfun parameter
        }
        runtimeparams_no_costfun_json = orjson.dumps(runtimeparams_no_costfun).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun_from_config,  # 'profit' from config
            params_json,
            runtimeparams_no_costfun_json,
            action,
            logger,
            get_data_from_file=True,
        )
        # When no runtime costfun is provided, should use config value
        self.assertEqual(
            input_data_dict["costfun"],
            "profit",
            "Should use config parameter when runtime parameter is not provided",
        )

    def test_is_model_outdated(self):
        """Test the is_model_outdated function for various scenarios."""
        # Test 1: Non-existent file should return True
        with tempfile.TemporaryDirectory() as tmpdir:
            non_existent_path = pathlib.Path(tmpdir) / "nonexistent_model.pkl"
            result = is_model_outdated(non_existent_path, 24, logger)
            self.assertTrue(result, "Should return True for non-existent file")
        # Test 2: max_age_hours = 0 should force refit (return True)
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            tmp_path = pathlib.Path(tmp.name)
        try:
            result = is_model_outdated(tmp_path, 0, logger)
            self.assertTrue(result, "Should return True when max_age_hours = 0")
        finally:
            tmp_path.unlink()
        # Test 3: Fresh model (just created) should return False
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            tmp_path = pathlib.Path(tmp.name)
        try:
            result = is_model_outdated(tmp_path, 24, logger)
            self.assertFalse(result, "Should return False for fresh model")
        finally:
            tmp_path.unlink()
        # Test 4: Old model (simulated old modification time) should return True
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            tmp_path = pathlib.Path(tmp.name)
            # Set modification time to 48 hours ago
            old_time = (datetime.now() - timedelta(hours=48)).timestamp()
            os.utime(tmp_path, (old_time, old_time))
        try:
            result = is_model_outdated(tmp_path, 24, logger)
            self.assertTrue(result, "Should return True for model older than max_age")
        finally:
            tmp_path.unlink()
        # Test 5: Model just under the threshold should return False
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            tmp_path = pathlib.Path(tmp.name)
            # Set modification time to 23 hours ago (just under 24h threshold)
            recent_time = (datetime.now() - timedelta(hours=23)).timestamp()
            os.utime(tmp_path, (recent_time, recent_time))
        try:
            result = is_model_outdated(tmp_path, 24, logger)
            self.assertFalse(result, "Should return False for model just under max_age threshold")
        finally:
            tmp_path.unlink()

    async def test_adjusted_pv_model_max_age_runtime_override(self):
        """Test that runtime adjusted_pv_model_max_age parameter overrides config parameter."""
        # Build params with default config
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        # Set adjusted_pv_model_max_age in config to 24
        params["optim_conf"]["adjusted_pv_model_max_age"] = 24
        # Add runtime parameters with adjusted_pv_model_max_age override
        runtimeparams = {
            "pv_power_forecast": [i + 1 for i in range(48)],
            "load_power_forecast": [i + 1 for i in range(48)],
            "adjusted_pv_model_max_age": 6,  # Override to 6 hours
        }
        params_json = orjson.dumps(params).decode("utf-8")
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        costfun = "profit"
        action = "dayahead-optim"
        # Call set_input_data_dict
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        # Check that adjusted_pv_model_max_age was overridden in the forecast object
        self.assertEqual(
            input_data_dict["fcst"].optim_conf["adjusted_pv_model_max_age"],
            6,
            "Runtime parameter 'adjusted_pv_model_max_age' should override config parameter",
        )
        # Test with different value
        runtimeparams["adjusted_pv_model_max_age"] = 0  # Force refit
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        self.assertEqual(
            input_data_dict["fcst"].optim_conf["adjusted_pv_model_max_age"],
            0,
            "Runtime parameter should override with value 0 (force refit)",
        )

    async def test_adjust_pv_forecast_corrupted_model_recovery(self):
        """Test that adjust_pv_forecast gracefully handles corrupted model files."""
        # Create a corrupted pickle file using tempfile for the path, then write async
        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".pkl")
        os.close(tmp_fd)  # Close the file descriptor immediately
        tmp_path = pathlib.Path(tmp_name)
        # Write corrupted data asynchronously
        async with aiofiles.open(tmp_path, "wb") as tmp:
            await tmp.write(b"This is not a valid pickle file!")
        try:
            # Setup mock objects
            fcst = MagicMock(spec=Forecast)
            p_pv_forecast = pd.Series([100, 200, 300], name="P_PV")
            test_emhass_conf = {
                "data_path": tmp_path.parent,
            }
            test_optim_conf = {
                "adjusted_pv_model_max_age": 24,
                "adjusted_pv_regression_model": "LassoRegression",
            }
            test_retrieve_hass_conf = {}
            rh = MagicMock()
            # Rename temp file to expected model name
            model_path = tmp_path.parent / "adjust_pv_regressor.pkl"
            tmp_path.rename(model_path)
            # Mock the data retrieval and fit methods
            with patch("emhass.command_line.retrieve_home_assistant_data") as mock_retrieve:
                mock_retrieve.return_value = (True, pd.DataFrame(), None)
                fcst.adjust_pv_forecast_data_prep = MagicMock()
                fcst.adjust_pv_forecast_fit = AsyncMock()
                fcst.adjust_pv_forecast_predict = MagicMock(
                    return_value=pd.DataFrame({"adjusted_forecast": [100, 200, 300]})
                )
                # Call adjust_pv_forecast - should handle corruption and re-fit
                result = await adjust_pv_forecast(
                    logger,
                    fcst,
                    p_pv_forecast,
                    True,
                    test_retrieve_hass_conf,
                    test_optim_conf,
                    rh,
                    test_emhass_conf,
                    pd.DataFrame(),
                )
                # Verify that it called re-fit after detecting corruption
                fcst.adjust_pv_forecast_fit.assert_called_once()
                self.assertIsNotNone(result, "Should return valid result after recovery")
        finally:
            # Cleanup - unlink_missing_ok handles non-existent files safely
            model_path.unlink(missing_ok=True)

    async def test_adjust_pv_forecast_stale_feature_model_refit(self):
        """A saved model trained on an older feature set fails on predict:
        adjust_pv_forecast must re-fit once and retry instead of erroring."""
        tmp_fd, tmp_name = tempfile.mkstemp(suffix=".pkl")
        os.close(tmp_fd)
        tmp_path = pathlib.Path(tmp_name)
        # A valid pickle (so the load path succeeds); predict fails later
        async with aiofiles.open(tmp_path, "wb") as tmp:
            await tmp.write(pickle.dumps({"legacy": "model"}))
        try:
            fcst = MagicMock(spec=Forecast)
            p_pv_forecast = pd.Series([100, 200, 300], name="P_PV")
            test_emhass_conf = {
                "data_path": tmp_path.parent,
            }
            test_optim_conf = {
                "adjusted_pv_model_max_age": 24,
                "adjusted_pv_regression_model": "LassoRegression",
            }
            test_retrieve_hass_conf = {}
            rh = MagicMock()
            model_path = tmp_path.parent / "adjust_pv_regressor.pkl"
            tmp_path.rename(model_path)
            with patch("emhass.command_line.retrieve_home_assistant_data") as mock_retrieve:
                mock_retrieve.return_value = (True, pd.DataFrame(), None)
                fcst.adjust_pv_forecast_data_prep = MagicMock()
                fcst.adjust_pv_forecast_fit = AsyncMock()
                # First predict raises like scikit-learn does on a feature-name
                # mismatch; after the re-fit the retry succeeds
                fcst.adjust_pv_forecast_predict = MagicMock(
                    side_effect=[
                        ValueError("The feature names should match those that were passed"),
                        pd.DataFrame({"adjusted_forecast": [100, 200, 300]}),
                    ]
                )
                result = await adjust_pv_forecast(
                    logger,
                    fcst,
                    p_pv_forecast,
                    True,
                    test_retrieve_hass_conf,
                    test_optim_conf,
                    rh,
                    test_emhass_conf,
                    pd.DataFrame(),
                )
                fcst.adjust_pv_forecast_fit.assert_called_once()
                self.assertEqual(fcst.adjust_pv_forecast_predict.call_count, 2)
                self.assertIsNotNone(result, "Should return valid result after re-fit")
        finally:
            model_path.unlink(missing_ok=True)

    async def test_adjusted_pv_model_max_age_affects_model_refit_behavior(self):
        """
        Test that adjusted_pv_model_max_age controls whether a cached model is reused
        vs. refit within adjust_pv_forecast.
        """
        # Create a temporary data_path with a synthetic PV model file
        with tempfile.TemporaryDirectory() as tmpdir:
            data_path = pathlib.Path(tmpdir)
            model_path = data_path / "adjust_pv_regressor.pkl"
            # Create a simple picklable object to represent a valid model
            # (Using a dict instead of MagicMock since MagicMock isn't picklable)
            mock_model = {"model_type": "test", "params": [1, 2, 3]}
            async with aiofiles.open(model_path, "wb") as f:
                await f.write(pickle.dumps(mock_model))
            # Setup test objects
            fcst = MagicMock(spec=Forecast)
            p_pv_forecast = pd.Series([100, 200, 300], name="P_PV")
            test_emhass_conf = {
                "data_path": data_path,
            }
            test_retrieve_hass_conf = {}
            rh = MagicMock()
            # Mock the data retrieval to avoid real I/O
            with patch("emhass.command_line.retrieve_home_assistant_data") as mock_retrieve:
                mock_retrieve.return_value = (True, pd.DataFrame(), None)
                fcst.adjust_pv_forecast_data_prep = MagicMock()
                fcst.adjust_pv_forecast_fit = AsyncMock()
                fcst.adjust_pv_forecast_predict = MagicMock(
                    return_value=pd.DataFrame({"adjusted_forecast": [100, 200, 300]})
                )
                # Test Case 1: Fresh model with large max_age -> should load existing, no refit
                test_optim_conf_fresh = {
                    "adjusted_pv_model_max_age": 24,
                    "adjusted_pv_regression_model": "LassoRegression",
                }
                fcst.adjust_pv_forecast_fit.reset_mock()
                mock_retrieve.reset_mock()
                result = await adjust_pv_forecast(
                    logger,
                    fcst,
                    p_pv_forecast.copy(),
                    True,
                    test_retrieve_hass_conf,
                    test_optim_conf_fresh,
                    rh,
                    test_emhass_conf,
                    pd.DataFrame(),
                )
                # Should NOT call fit when model is fresh
                fcst.adjust_pv_forecast_fit.assert_not_called()
                # Should NOT retrieve data when model is fresh
                mock_retrieve.assert_not_called()
                self.assertIsNotNone(result, "Should return valid result using cached model")
                # Test Case 2: max_age = 0 -> should force refit
                test_optim_conf_force = {
                    "adjusted_pv_model_max_age": 0,
                    "adjusted_pv_regression_model": "LassoRegression",
                }
                fcst.adjust_pv_forecast_fit.reset_mock()
                mock_retrieve.reset_mock()
                result = await adjust_pv_forecast(
                    logger,
                    fcst,
                    p_pv_forecast.copy(),
                    True,
                    test_retrieve_hass_conf,
                    test_optim_conf_force,
                    rh,
                    test_emhass_conf,
                    pd.DataFrame(),
                )
                # Should call fit when max_age = 0
                fcst.adjust_pv_forecast_fit.assert_called_once()
                # Should retrieve data when refitting
                mock_retrieve.assert_called_once()
                self.assertIsNotNone(result, "Should return valid result after forced refit")
                # Test Case 3: Old model (48h old) with max_age=24 -> should refit
                # Set model file modification time to 48 hours ago
                old_time = (datetime.now() - timedelta(hours=48)).timestamp()
                os.utime(model_path, (old_time, old_time))
                test_optim_conf_stale = {
                    "adjusted_pv_model_max_age": 24,
                    "adjusted_pv_regression_model": "LassoRegression",
                }
                fcst.adjust_pv_forecast_fit.reset_mock()
                mock_retrieve.reset_mock()
                result = await adjust_pv_forecast(
                    logger,
                    fcst,
                    p_pv_forecast.copy(),
                    True,
                    test_retrieve_hass_conf,
                    test_optim_conf_stale,
                    rh,
                    test_emhass_conf,
                    pd.DataFrame(),
                )
                # Should call fit when model is stale
                fcst.adjust_pv_forecast_fit.assert_called_once()
                # Should retrieve data when refitting
                mock_retrieve.assert_called_once()
                self.assertIsNotNone(
                    result, "Should return valid result after refitting stale model"
                )
                # Test Case 4: Model just under threshold (23h old, max_age=24) -> should reuse
                # Set model file modification time to 23 hours ago
                recent_time = (datetime.now() - timedelta(hours=23)).timestamp()
                os.utime(model_path, (recent_time, recent_time))
                test_optim_conf_under = {
                    "adjusted_pv_model_max_age": 24,
                    "adjusted_pv_regression_model": "LassoRegression",
                }
                fcst.adjust_pv_forecast_fit.reset_mock()
                mock_retrieve.reset_mock()
                result = await adjust_pv_forecast(
                    logger,
                    fcst,
                    p_pv_forecast.copy(),
                    True,
                    test_retrieve_hass_conf,
                    test_optim_conf_under,
                    rh,
                    test_emhass_conf,
                    pd.DataFrame(),
                )
                # Should NOT call fit when model is just under threshold
                fcst.adjust_pv_forecast_fit.assert_not_called()
                # Should NOT retrieve data when model is still fresh enough
                mock_retrieve.assert_not_called()
                self.assertIsNotNone(
                    result,
                    "Should return valid result using cached model just under threshold",
                )

    async def test_retrieve_from_hass_naive_mpc(self):
        """
        Test the _retrieve_from_hass helper specifically for the 'naive-mpc-optim' path
        to cover the days_list=1 assignment and debug logging.
        """
        # Prepare params to trigger the specific if/else blocks
        optim_conf = {"set_use_pv": True, "set_use_adjusted_pv": True}
        retrieve_hass_conf = {
            "historic_days_to_retrieve": 2,
            "sensor_power_load_no_var_loads": "sensor.load",
            "sensor_power_photovoltaics": "sensor.pv",
            "sensor_power_photovoltaics_forecast": "sensor.pv_forecast",
            "load_negative": False,
            "set_zero_min": True,
            "sensor_replace_zero": [],
            "sensor_linear_interp": [],
        }
        # Mock the RetrieveHass object
        mock_rh = Mock()
        mock_rh.get_data = AsyncMock(return_value=True)
        # Mock prepare_data so it doesn't fail if called
        mock_rh.prepare_data = Mock()
        mock_rh.df_final = pd.DataFrame()  # Ensure df_final exists for copy()
        # Mock logger to verify debug call
        mock_logger = Mock()
        # Execute
        success, days_list, _ = await retrieve_home_assistant_data(
            set_type="naive-mpc-optim",  # triggers the elif set_type == "naive-mpc-optim"
            get_data_from_file=False,  # triggers _retrieve_from_hass
            retrieve_hass_conf=retrieve_hass_conf,
            optim_conf=optim_conf,
            rh=mock_rh,
            emhass_conf={},
            test_df_literal="test.pkl",
            logger=mock_logger,
        )
        # Assertions
        self.assertTrue(success)
        # Verify the specific logger path was hit
        mock_logger.debug.assert_called()
        call_args = str(mock_logger.debug.call_args)
        self.assertIn("Variable list for data retrieval", call_args)
        # Non-battery_id retrieval must not protect any column from the
        # set_zero_min treatment (#1041)
        self.assertIsNone(mock_rh.prepare_data.call_args.kwargs.get("protected_columns"))

    async def test_retrieve_from_hass_battery_id_protected_columns(self):
        """
        battery_id retrieval must pass the battery power and SoC sensors to
        prepare_data as protected_columns, so the set_zero_min clip cannot
        destroy the discharge direction or a measured 0% SoC (#1041).
        Covers the bare-string (N=1) and list (N>1) config forms.
        """
        optim_conf = {"set_use_pv": True, "set_use_adjusted_pv": True}
        base_conf = {
            "historic_days_to_retrieve": 2,
            "sensor_power_load_no_var_loads": "sensor.load",
            "sensor_power_photovoltaics": "sensor.pv",
            "sensor_power_photovoltaics_forecast": "sensor.pv_forecast",
            "load_negative": False,
            "set_zero_min": True,
            "sensor_replace_zero": [],
            "sensor_linear_interp": [],
        }
        cases = [
            (
                "sensor.batt_power",
                "sensor.batt_soc",
                ["sensor.batt_power", "sensor.batt_soc"],
            ),
            (
                ["sensor.batt_power1", "sensor.batt_power2"],
                ["sensor.batt_soc1", "sensor.batt_soc2"],
                [
                    "sensor.batt_power1",
                    "sensor.batt_power2",
                    "sensor.batt_soc1",
                    "sensor.batt_soc2",
                ],
            ),
        ]
        for power_cfg, soc_cfg, expected in cases:
            with self.subTest(power_cfg=power_cfg, soc_cfg=soc_cfg):
                retrieve_hass_conf = dict(base_conf)
                retrieve_hass_conf["sensor_power_battery"] = power_cfg
                retrieve_hass_conf["sensor_battery_state_of_charge"] = soc_cfg
                mock_rh = Mock()
                mock_rh.get_data = AsyncMock(return_value=True)
                mock_rh.prepare_data = Mock()
                mock_rh.df_final = pd.DataFrame()
                success, _, _ = await retrieve_home_assistant_data(
                    set_type="battery_id",
                    get_data_from_file=False,
                    retrieve_hass_conf=retrieve_hass_conf,
                    optim_conf=optim_conf,
                    rh=mock_rh,
                    emhass_conf={},
                    test_df_literal="test.pkl",
                    logger=Mock(),
                )
                self.assertTrue(success)
                self.assertEqual(
                    mock_rh.prepare_data.call_args.kwargs.get("protected_columns"),
                    expected,
                )

    async def test_adjust_pv_forecast_generic_exception(self):
        """
        Test the catch-all Exception block in adjust_pv_forecast.
        This simulates a non-pickle/EOF error (like a Runtime error) during model load.
        """
        mock_logger = Mock()
        mock_fcst = Mock()
        mock_rh = Mock()
        p_pv_forecast = pd.Series([1, 2])
        # 1. Force is_model_outdated to False so it attempts to load
        # 2. Make the load (state_files.load_trusted_file, which reads and unpickles the
        #    model) raise a generic Exception (not one of the specific caught ones)
        with (
            patch("emhass.command_line.is_model_outdated", return_value=False),
            patch(
                "emhass.state_files.load_trusted_file",
                side_effect=Exception("Generic catastrophe"),
            ),
        ):
            # Execute
            result = await adjust_pv_forecast(
                logger=mock_logger,
                fcst=mock_fcst,
                p_pv_forecast=p_pv_forecast,
                get_data_from_file=False,
                retrieve_hass_conf={},
                optim_conf={"adjusted_pv_model_max_age": 1},
                rh=mock_rh,
                emhass_conf={"data_path": "."},
                test_df_literal=pd.DataFrame(),
            )
            # Assertions
            pd.testing.assert_series_equal(result, p_pv_forecast)
            mock_fcst.adjust_pv_forecast_predict.assert_not_called()

            error_logs = [str(call) for call in mock_logger.error.mock_calls]
            warning_logs = [str(call) for call in mock_logger.warning.mock_calls]
            self.assertTrue(any("Unexpected error loading" in log for log in error_logs))
            self.assertTrue(
                any("Falling back to unadjusted PV forecast" in log for log in warning_logs)
            )

    async def test_publish_thermal_loads(self):
        """
        Test _publish_thermal_loads with a configured thermal load.
        """
        # Setup thermal config in optim_conf
        params = await TestCommandLineAsyncUtils.get_test_params()
        params["optim_conf"]["def_load_config"] = [{"thermal_config": {"model_type": "ideal"}}]
        params["optim_conf"]["number_of_deferrable_loads"] = 1
        # Setup passed_data with thermal IDs
        runtimeparams = {
            "custom_predicted_temperature_id": [
                {"entity_id": "sensor.temp", "unit_of_measurement": "C", "friendly_name": "Temp"}
            ],
            "custom_heating_demand_id": [
                {"entity_id": "sensor.heat", "unit_of_measurement": "W", "friendly_name": "Heat"}
            ],
        }
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            "profit",
            params_json,
            None,
            "publish-data",
            logger,
            get_data_from_file=True,
        )
        # Mock the optimization results DataFrame to include thermal columns AND standard columns
        idx = pd.date_range(end=pd.Timestamp.now(tz="Europe/Paris"), periods=1, freq="30min")
        mock_df = pd.DataFrame(
            {
                "predicted_temp_heater0": [20.5],
                "heating_demand_heater0": [1000.0],
                "P_PV": [0.0],
                "P_Load": [0.0],
                "P_grid": [0.0],
                "optim_status": ["Optimal"],
                "unit_load_cost": [0.1],
                "unit_prod_price": [0.05],
            },
            index=idx,
        )
        # Mock rh.post_data
        input_data_dict["rh"].post_data = AsyncMock(return_value=True)
        # Patch _get_closest_index to return 0 to bypass timestamp matching issues
        with patch("emhass.command_line._get_closest_index", return_value=0):
            # Execute
            await publish_data(input_data_dict, logger, opt_res_latest=mock_df)
        # Verify calls for thermal data
        call_args_list = input_data_dict["rh"].post_data.call_args_list
        found_temp = any("sensor.temp" in str(args) for args in call_args_list)
        found_heat = any("sensor.heat" in str(args) for args in call_args_list)
        self.assertTrue(found_temp, "Should publish predicted temperature")
        self.assertTrue(found_heat, "Should publish heating demand")

    async def test_publish_thermal_loads_topology_source(self):
        """A heat_topology-compiled load is {"thermal_source": ...}; its predicted
        temperature and heating demand must publish too, exactly like thermal_config /
        thermal_battery. Regression for issue #539: the publish gate only let
        thermal_config / thermal_battery through, so custom_predicted_temperature_id
        produced nothing for a heat_topology config (the OptimizationCacheKey path was
        extended for thermal_source but this gate was not)."""
        params = await TestCommandLineAsyncUtils.get_test_params()
        params["optim_conf"]["def_load_config"] = [
            {"thermal_source": {"supply_temperature": 52, "carnot_efficiency": 0.45}}
        ]
        params["optim_conf"]["number_of_deferrable_loads"] = 1
        runtimeparams = {
            "custom_predicted_temperature_id": [
                {"entity_id": "sensor.temp", "unit_of_measurement": "C", "friendly_name": "Temp"}
            ],
            "custom_heating_demand_id": [
                {"entity_id": "sensor.heat", "unit_of_measurement": "W", "friendly_name": "Heat"}
            ],
        }
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            "profit",
            params_json,
            None,
            "publish-data",
            logger,
            get_data_from_file=True,
        )
        idx = pd.date_range(end=pd.Timestamp.now(tz="Europe/Paris"), periods=1, freq="30min")
        mock_df = pd.DataFrame(
            {
                "predicted_temp_heater0": [52.0],
                "heating_demand_heater0": [1000.0],
                "P_PV": [0.0],
                "P_Load": [0.0],
                "P_grid": [0.0],
                "optim_status": ["Optimal"],
                "unit_load_cost": [0.1],
                "unit_prod_price": [0.05],
            },
            index=idx,
        )
        input_data_dict["rh"].post_data = AsyncMock(return_value=True)
        with patch("emhass.command_line._get_closest_index", return_value=0):
            await publish_data(input_data_dict, logger, opt_res_latest=mock_df)
        call_args_list = input_data_dict["rh"].post_data.call_args_list
        self.assertTrue(
            any("sensor.temp" in str(args) for args in call_args_list),
            "Should publish predicted temperature for a thermal_source (topology) load",
        )
        self.assertTrue(
            any("sensor.heat" in str(args) for args in call_args_list),
            "Should publish heating demand for a thermal_source (topology) load",
        )

    async def test_regressor_preparation_errors(self):
        """
        Test logger error paths in _prepare_regressor_fit (missing CSV, missing columns).
        """
        # Case 1: No csv_file in params
        # Use get_test_params to ensure proper structure
        params = await TestCommandLineAsyncUtils.get_test_params()
        params["passed_data"] = {}
        params_json = orjson.dumps(params).decode("utf-8")
        # We use set_input_data_dict which calls _prepare_regressor_fit
        # This should return False (failed setup) because csv_file is missing
        res = await set_input_data_dict(
            emhass_conf,
            "profit",
            params_json,
            None,
            "regressor-model-fit",
            logger,
            get_data_from_file=True,
        )
        self.assertFalse(res, "Should fail when csv_file is missing")
        # Case 2: CSV file missing on disk
        params = await TestCommandLineAsyncUtils.get_test_params()
        params["passed_data"] = {"csv_file": "missing.csv"}
        params_json = orjson.dumps(params).decode("utf-8")
        with patch("pathlib.Path.is_file", return_value=False):
            res = await set_input_data_dict(
                emhass_conf,
                "profit",
                params_json,
                None,
                "regressor-model-fit",
                logger,
                get_data_from_file=True,
            )
            self.assertFalse(res, "Should fail when file does not exist")
        # Case 3: CSV exists but missing required columns
        params = await TestCommandLineAsyncUtils.get_test_params()
        params["passed_data"] = {
            "csv_file": "exists.csv",
            "features": ["required_col"],
            "target": "target_col",
        }
        params_json = orjson.dumps(params).decode("utf-8")
        with (
            patch("pathlib.Path.is_file", return_value=True),
            patch("pandas.read_csv", return_value=pd.DataFrame({"wrong_col": [1]})),
        ):
            res = await set_input_data_dict(
                emhass_conf,
                "profit",
                params_json,
                None,
                "regressor-model-fit",
                logger,
                get_data_from_file=True,
            )
            self.assertFalse(res, "Should fail when columns are missing")

    async def test_regressor_fit_without_timestamp(self):
        """The timestamp parameter is optional for a regressor fit."""
        params = await TestCommandLineAsyncUtils.get_test_params()
        runtimeparams = {
            "csv_file": "heating_prediction.csv",
            "features": ["degreeday", "solar"],
            "target": "hour",
            "regression_model": "LassoRegression",
            "model_type": "heating_hours_degreeday",
        }
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            "profit",
            orjson.dumps(params).decode("utf-8"),
            orjson.dumps(runtimeparams).decode("utf-8"),
            "regressor-model-fit",
            logger,
            get_data_from_file=True,
        )
        mlr = await regressor_model_fit(input_data_dict, logger, debug=True)
        prediction = await mlr.predict([12.79, 4.766])
        self.assertEqual(prediction.shape, (1,))

    async def test_prepare_forecast_and_weather_data(self):
        """
        Test the standalone prepare_forecast_and_weather_data helper method.
        Covers the padding, slicing, timezone mismatches, and GHI resolution warnings.
        """
        # Setup base DataFrames
        dayahead_idx = pd.date_range("2025-01-01", periods=10, freq="30min", tz="UTC")
        df_input_data_dayahead = pd.DataFrame({"P_PV": [0.0] * 10}, index=dayahead_idx)
        # Setup input_data_dict
        input_data_dict = {
            "fcst": MagicMock(),
            "df_input_data_dayahead": df_input_data_dayahead,
            "params": {"passed_data": {}},
            "df_weather": None,
        }
        # Mock the forecast methods to just return the passed DataFrame
        input_data_dict["fcst"].get_load_cost_forecast.return_value = df_input_data_dayahead.copy()
        input_data_dict["fcst"].get_prod_price_forecast.return_value = df_input_data_dayahead.copy()
        # Test 1: Passed outdoor temp is longer than horizon (Slice Test)
        input_data_dict["params"]["passed_data"]["outdoor_temperature_forecast"] = [
            20.0
        ] * 15  # 15 passed > 10 horizon
        res_df = prepare_forecast_and_weather_data(input_data_dict, logger)
        self.assertIsInstance(res_df, pd.DataFrame)
        self.assertEqual(
            len(res_df["outdoor_temperature_forecast"]), 10, "Should have sliced to exactly 10"
        )
        # Test 2: Passed outdoor temp is shorter than horizon (Pad Test)
        # 5 passed < 10 horizon, last value is 25.0
        input_data_dict["params"]["passed_data"]["outdoor_temperature_forecast"] = [
            18.0,
            19.0,
            20.0,
            21.0,
            25.0,
        ]
        res_df = prepare_forecast_and_weather_data(input_data_dict, logger)
        self.assertEqual(
            len(res_df["outdoor_temperature_forecast"]), 10, "Should have padded to exactly 10"
        )
        self.assertEqual(
            res_df["outdoor_temperature_forecast"].iloc[-1],
            25.0,
            "Padded values should match the last passed value",
        )
        # Test 3: Fallback to df_weather with Timezone conversion and GHI
        input_data_dict["params"]["passed_data"] = {}  # Remove passed outdoor temp
        input_data_dict["fcst"].optim_conf = {
            "load_cost_forecast_method": "list",
            "production_price_forecast_method": "list",
            "outdoor_temperature_forecast_method": "list",
        }
        # Weather index is timezone naive, dayahead is UTC
        weather_idx = pd.date_range("2025-01-01", periods=5, freq="2h")
        df_weather = pd.DataFrame(
            {"temp_air": [10.0, 11.0, 12.0, 13.0, 14.0], "ghi": [100, 200, 300, 400, 500]},
            index=weather_idx,
        )
        input_data_dict["df_weather"] = df_weather
        # We also want to test the resolution warning (warn_on_resolution=True)
        # dayahead is 30m, weather is 1h -> weather_freq > 2 * dayahead_freq will trigger the warning
        with self.assertLogs(logger, level="WARNING") as cm:
            res_df = prepare_forecast_and_weather_data(
                input_data_dict, logger, warn_on_resolution=True
            )
        # Verify timezone conversion worked and NaNs were safely filled
        self.assertIsInstance(res_df, pd.DataFrame)
        self.assertIn("temp_air", df_weather.columns)
        self.assertIn("outdoor_temperature_forecast", res_df.columns)
        self.assertIn("ghi", res_df.columns)
        self.assertEqual(
            res_df["outdoor_temperature_forecast"].isnull().sum(),
            0,
            "Forward/Backward fill should have caught all NaNs",
        )
        self.assertEqual(res_df["ghi"].isnull().sum(), 0)
        # Verify the resolution warning was actually triggered
        warning_logs = str(cm.output)
        self.assertIn(
            "much coarser than dayahead", warning_logs, "Resolution warning should have triggered"
        )

        # Test 3b: supplied-but-rejected runtime temperature must fail closed,
        # rather than using the weather fallback that is valid for omission.
        input_data_dict["params"]["passed_data"] = {
            "outdoor_temperature_forecast": None,
            "_outdoor_temperature_forecast_rejected": True,
        }
        with self.assertLogs(logger, level="ERROR") as cm:
            rejected = prepare_forecast_and_weather_data(input_data_dict, logger)
        self.assertIs(rejected, False)
        self.assertIn("was supplied but rejected", str(cm.output))

        # Restore the omitted-key case for the remaining fallback checks.
        input_data_dict["params"]["passed_data"] = {}
        # Test 4: Timezone mismatch (Dayahead Naive, Weather Aware)
        # Make dayahead naive
        input_data_dict["df_input_data_dayahead"].index = input_data_dict[
            "df_input_data_dayahead"
        ].index.tz_localize(None)
        input_data_dict["fcst"].get_load_cost_forecast.return_value = input_data_dict[
            "df_input_data_dayahead"
        ].copy()
        input_data_dict["fcst"].get_prod_price_forecast.return_value = input_data_dict[
            "df_input_data_dayahead"
        ].copy()
        # Make weather aware
        df_weather.index = df_weather.index.tz_localize("Europe/Paris")
        input_data_dict["df_weather"] = df_weather
        # Execution shouldn't crash
        res_df = prepare_forecast_and_weather_data(input_data_dict, logger)
        self.assertIsInstance(res_df, pd.DataFrame)
        # Result index should remain naive
        self.assertIsNone(res_df.index.tz)

    def test_prepare_forecast_and_weather_data_fills_weather_gap(self):
        """
        Weather samples that leave a gap wider than the 1h reindex tolerance must be
        filled by the final forward/backward safety fill, without raising on pandas 3.
        """
        dayahead_idx = pd.date_range("2025-01-01", periods=10, freq="30min", tz="UTC")
        df_input_data_dayahead = pd.DataFrame({"P_PV": [0.0] * 10}, index=dayahead_idx)
        fcst = MagicMock()
        fcst.get_load_cost_forecast.return_value = df_input_data_dayahead.copy()
        fcst.get_prod_price_forecast.return_value = df_input_data_dayahead.copy()
        fcst.optim_conf = {
            "load_cost_forecast_method": "list",
            "production_price_forecast_method": "list",
            "outdoor_temperature_forecast_method": "list",
        }
        # Samples at 02:30 and 03:00 are more than 1h away from both neighbours,
        # so the reindex leaves NaN there while the rest of the horizon is filled.
        weather_idx = pd.DatetimeIndex(
            ["2025-01-01 00:00", "2025-01-01 00:30", "2025-01-01 01:00", "2025-01-01 04:30"],
            tz="UTC",
        )
        df_weather = pd.DataFrame(
            {"temp_air": [10.0, 11.0, 12.0, 14.0], "ghi": [100, 200, 300, 500]},
            index=weather_idx,
        )
        reindexed_temp = df_weather["temp_air"].reindex(
            dayahead_idx, method="nearest", tolerance=pd.Timedelta("1h")
        )
        self.assertGreater(reindexed_temp.isnull().sum(), 0, "Test must produce a weather gap")
        self.assertLess(reindexed_temp.isnull().sum(), len(dayahead_idx))
        input_data_dict = {
            "fcst": fcst,
            "df_input_data_dayahead": df_input_data_dayahead,
            "df_weather": df_weather,
            "params": {"passed_data": {}},
        }
        res_df = prepare_forecast_and_weather_data(input_data_dict, logger)
        self.assertIsInstance(res_df, pd.DataFrame)
        self.assertEqual(res_df["outdoor_temperature_forecast"].isnull().sum(), 0)
        self.assertEqual(res_df["ghi"].isnull().sum(), 0)

    async def test_weather_forecast_methods(self):
        """
        Test logic in _get_dayahead_pv_forecast regarding weather method switching.
        """
        # Test Method = List (should skip normal weather forecast fetch)
        params = await TestCommandLineAsyncUtils.get_test_params()
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["set_use_pv"] = True
        params["optim_conf"]["delta_forecast_daily"] = pd.Timedelta(
            days=params["optim_conf"]["delta_forecast_daily"]
        )
        mock_fcst = Mock()
        mock_fcst.forecast_dates = pd.date_range("2024-01-01", periods=1)
        mock_fcst.get_weather_forecast = AsyncMock(return_value=pd.DataFrame())
        mock_fcst.get_power_from_weather = Mock(return_value=pd.Series([0]))
        mock_fcst.get_load_forecast = AsyncMock(return_value=pd.Series([0]))
        # Create SetupContext manually to bypass set_input_data_dict complexity
        ctx = SetupContext(
            retrieve_hass_conf=params["retrieve_hass_conf"],
            optim_conf=params["optim_conf"],
            plant_conf={},
            emhass_conf=emhass_conf,
            params=params,
            logger=logger,
            get_data_from_file=False,
            rh=Mock(),
            fcst=mock_fcst,
        )
        await _prepare_dayahead_optim(ctx)
        # get_weather_forecast should be called with method='list'
        mock_fcst.get_weather_forecast.assert_called_with(method="list")
        # Test Method != List (e.g. scrapper), ensuring it returns None if weather fails
        ctx.optim_conf["weather_forecast_method"] = "scrapper"
        mock_fcst.get_weather_forecast = AsyncMock(return_value=False)  # Simulate failure
        res = await _prepare_dayahead_optim(ctx)
        self.assertIsNone(res, "Should return None if weather forecast fails")

    async def test_thermal_config_runtime_overrides(self):
        """
        Test that thermal config parameters (def_load_config and heater overrides)
        are correctly processed for non-MPC actions (e.g. dayahead-optim).
        """
        # Offline weather: the list-forecast Open-Meteo augmentation (#997) is fail-soft
        open_meteo = self.enterContext(
            patch(
                "emhass.forecast.Forecast._get_weather_open_meteo",
                new_callable=AsyncMock,
                return_value=None,
            )
        )
        costfun = "profit"
        action = "dayahead-optim"
        params = await TestCommandLineAsyncUtils.get_test_params()
        # Base thermal config passed in runtime (simulating what the add-on does)
        runtime_def_load_config = [
            {
                "thermal_config": {
                    "model_type": "thermal_battery",
                    "start_temperature": 20.0,
                    "desired_temperatures": [21.0] * 48,
                }
            }
        ]
        # Overrides passed in runtime
        runtimeparams = {
            "def_load_config": runtime_def_load_config,
            "heater_start_temperatures": [25.5],
            "heater_desired_temperatures": [[22.5] * 48],
            # Required forecasts to pass validation
            "pv_power_forecast": [1] * 48,
            "load_power_forecast": [1] * 48,
            "load_cost_forecast": [1] * 48,
            "prod_price_forecast": [1] * 48,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params_json = orjson.dumps(params).decode("utf-8")
        # Execute
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        # Assertions
        optim_conf = input_data_dict["params"]["optim_conf"]
        # Verify def_load_config was copied from runtimeparams (previously ignored in dayahead)
        self.assertIn("def_load_config", optim_conf)
        self.assertEqual(len(optim_conf["def_load_config"]), 1)
        thermal_config = optim_conf["def_load_config"][0]["thermal_config"]
        # Verify start_temperature override applied (20.0 -> 25.5)
        self.assertEqual(thermal_config["start_temperature"], 25.5)
        # Verify desired_temperatures override applied (21.0 -> 22.5)
        self.assertEqual(thermal_config["desired_temperatures"], [22.5] * 48)
        open_meteo.assert_awaited()

    @patch("emhass.command_line.publish_json", new_callable=AsyncMock)
    @patch("emhass.state_files.read_regular_file")
    @patch("os.path.isfile")
    @patch("os.listdir")
    @patch("os.path.exists")
    async def test_publish_and_update_freq(
        self, mock_exists, mock_listdir, mock_isfile, mock_read, mock_publish_json
    ):
        """Test the background loop helper that checks for cached entities and updates frequency."""
        input_data_dict = {}
        entity_path = pathlib.Path("/mock/entities")
        logger = MagicMock()
        current_freq = pd.Timedelta(minutes=30)
        # Test 1: Directory does not exist
        mock_exists.return_value = False
        res = await _publish_and_update_freq(input_data_dict, entity_path, logger, current_freq)
        self.assertEqual(res, current_freq)
        # Test 2: Directory is empty
        mock_exists.return_value = True
        mock_listdir.return_value = []
        res = await _publish_and_update_freq(input_data_dict, entity_path, logger, current_freq)
        self.assertEqual(res, current_freq)
        # Test 3: Directory has files, metadata exists, new frequency returned.
        # The listing also contains an in-flight atomic-write temp file, which
        # must be skipped (publishing it would derive a bogus entity_id and
        # KeyError in publish_json).
        mock_listdir.return_value = [
            "sensor1.json",
            "metadata.json",
            "sensor1.json.1234.deadbeef.tmp",
        ]
        mock_isfile.return_value = True
        # Mock reading the metadata.json file
        # metadata.json is read in a worker thread (read_metadata_text, through
        # state_files.read_regular_file)
        mock_read.return_value = orjson.dumps({"lowest_time_step": 15})
        res = await _publish_and_update_freq(input_data_dict, entity_path, logger, current_freq)
        # publish_json should only be called for "sensor1.json", NOT
        # "metadata.json" nor the ".tmp" temp file.
        mock_publish_json.assert_called_once_with(
            "sensor1.json", input_data_dict, entity_path, logger, "continual_publish"
        )
        # Expected new frequency based on the mocked lowest_time_step
        self.assertEqual(res, pd.Timedelta(minutes=15))

    @patch("emhass.command_line.publish_json", new_callable=AsyncMock)
    async def test_publish_from_saved_entities_skips_tmp_files(self, mock_publish_json):
        """publish-data must skip in-flight atomic-write temp files, like the
        continual-publish loop already does: publishing one derives a bogus
        entity_id and KeyErrors on the metadata lookup, aborting the whole
        publish instead of skipping the stray file."""
        mock_publish_json.return_value = pd.DataFrame({"col": [1.0]})
        with tempfile.TemporaryDirectory() as td:
            data_path = pathlib.Path(td)
            entity_dir = data_path / "entities"
            entity_dir.mkdir()
            (entity_dir / "sensor1.json").write_text("{}")
            (entity_dir / "metadata.json").write_text("{}")
            (entity_dir / "sensor1.json.1234.deadbeef.tmp").write_text("{}")
            (entity_dir / "metadata.json.1234.tmp").write_text("{}")
            input_data_dict = {"emhass_conf": {"data_path": data_path}}
            params = {"passed_data": {"publish_prefix": "all"}}
            logger = MagicMock()
            res = await _publish_from_saved_entities(input_data_dict, logger, params)
        # Only the real entity file is published - not metadata, not temp files.
        mock_publish_json.assert_called_once()
        self.assertEqual(mock_publish_json.call_args[0][0], "sensor1.json")
        self.assertIsNotNone(res)
        self.assertEqual(list(res.columns), ["sensor1"])

    async def test_publish_from_saved_entities_only_temp_files_falls_back(self):
        """When the only saved files are metadata and in-flight temp files, there
        is nothing to publish: fall back to opt_res_latest (None) instead of
        failing on an empty concat."""
        with tempfile.TemporaryDirectory() as td:
            data_path = pathlib.Path(td)
            entity_dir = data_path / "entities"
            entity_dir.mkdir()
            (entity_dir / "metadata.json").write_text("{}")
            (entity_dir / "sensor.p_pv.json.12.ab.tmp").write_text("{}")
            input_data_dict = {"emhass_conf": {"data_path": data_path}}
            for prefix in ("all", "sensor.p_pv"):
                params = {"passed_data": {"publish_prefix": prefix}}
                res = await _publish_from_saved_entities(input_data_dict, MagicMock(), params)
                self.assertIsNone(res, prefix)

    @patch("emhass.command_line.pd.read_json")
    @patch("emhass.state_files.read_regular_file")
    @patch("os.path.isfile")
    @patch("emhass.command_line.datetime")
    async def test_publish_json(self, mock_datetime, mock_isfile, mock_read, mock_read_json):
        """Test the individual JSON file extraction and posting mechanism."""
        entity_path = pathlib.Path("/mock/entities")
        entity_file = "sensor_test.json"
        entity_id = "sensor_test"
        mock_rh = AsyncMock()
        input_data_dict = {
            "retrieve_hass_conf": {
                "time_zone": "UTC",
                "method_ts_round": "nearest",  # We will change this to test all branches
            },
            "rh": mock_rh,
        }
        # metadata.json is read in a worker thread (read_metadata_text, through
        # state_files.read_regular_file): there when os.path.isfile says so
        metadata_content = {}

        def read_regular_file(path, **_kwargs):
            if not mock_isfile.return_value:
                raise FileNotFoundError(path)
            return metadata_content["bytes"]

        mock_read.side_effect = read_regular_file
        # Test 1: Metadata file is missing
        mock_isfile.return_value = False
        res = await publish_json(entity_file, input_data_dict, entity_path, logger)
        self.assertFalse(res)
        # Test 2: Successful publish with 'nearest' rounding
        mock_isfile.return_value = True
        # Setup mock metadata JSON payload
        mock_metadata = {
            entity_id: {
                "name": "Test_Sensor",
                "optimization_time_step": 30,
                "unit_of_measurement": "W",
                "friendly_name": "Testing Sensor",
                "device_class": "power",
                "type_var": "custom",
            }
        }
        metadata_content["bytes"] = orjson.dumps(mock_metadata)
        # Setup mocked Pandas DataFrame representing the saved sensor data
        idx = pd.date_range("2024-01-01", periods=3, freq="30min", tz="UTC")
        mock_df = pd.DataFrame({0: [100.0, 200.0, 300.0]}, index=idx)
        mock_read_json.return_value = mock_df
        # Mock datetime.now() to match the middle index (2024-01-01 00:30:00)
        mock_now = MagicMock()
        mock_now.replace.return_value = idx[1]
        mock_datetime.now.return_value = mock_now
        # Execute nearest
        res = await publish_json(
            entity_file, input_data_dict, entity_path, logger, "continual_publish"
        )
        # Verify formatting and post_data execution
        self.assertIsInstance(res, pd.Series)
        self.assertEqual(res.name, "Test_Sensor")
        mock_rh.post_data.assert_called_once()
        # Verify post_data arguments
        call_args = mock_rh.post_data.call_args[1]
        self.assertEqual(call_args["idx"], 1)  # Middle index matched
        self.assertEqual(call_args["entity_id"], entity_id)
        self.assertEqual(
            call_args["logger_levels"], "DEBUG"
        )  # Because reference='continual_publish'
        # Test 3: Coverage for 'first' rounding
        input_data_dict["retrieve_hass_conf"]["method_ts_round"] = "first"
        mock_rh.reset_mock()
        await publish_json(entity_file, input_data_dict, entity_path, logger)
        self.assertEqual(mock_rh.post_data.call_args[1]["idx"], 1)
        self.assertEqual(mock_rh.post_data.call_args[1]["logger_levels"], "INFO")  # Blank reference
        # Test 4: Coverage for 'last' rounding
        input_data_dict["retrieve_hass_conf"]["method_ts_round"] = "last"
        mock_rh.reset_mock()
        await publish_json(entity_file, input_data_dict, entity_path, logger)
        self.assertEqual(mock_rh.post_data.call_args[1]["idx"], 1)

    @patch("emhass.command_line.asyncio.sleep", new_callable=AsyncMock)
    @patch("emhass.command_line._publish_and_update_freq")
    async def test_continual_publish_survives_cycle_exception(self, mock_update, _mock_sleep):
        """A transient failure in a single publish cycle (e.g. issue #1000's
        empty-file read raising ValueError) must not kill the background task:
        the loop logs it and continues on the next interval. RED on base, where
        the exception propagates out of continual_publish and publishing stops
        until restart."""
        input_data_dict = {
            "retrieve_hass_conf": {
                "time_zone": UTC,
                "optimization_time_step": pd.Timedelta(minutes=5),
            }
        }
        entity_path = pathlib.Path("/mock/entities")
        logger = MagicMock()

        count = 0

        async def fake_update(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 1:
                # The exact failure reported in issue #1000.
                raise ValueError("Expected object or value")
            # Break out of the otherwise-infinite loop on the second iteration.
            # CancelledError is a BaseException, so a correct ``except Exception``
            # guard does not swallow it.
            raise asyncio.CancelledError

        mock_update.side_effect = fake_update

        with self.assertRaises(asyncio.CancelledError):
            await continual_publish(input_data_dict, entity_path, logger)

        # Reaching a second iteration proves the first exception was swallowed
        # and the loop kept running.
        self.assertEqual(count, 2)
        # The transient failure is logged exactly once (its type; the frames at
        # DEBUG), and the message is pinned so a future refactor cannot silently
        # drop it.
        logger.error.assert_called_once()
        self.assertIn(
            "continual_publish cycle failed; retrying next interval",
            logger.error.call_args[0][0],
        )


class TestCommandLineTimezoneLogic(unittest.IsolatedAsyncioTestCase):
    """
    Test class to verify Timezone alignment in command_line.py.
    Uses real configuration loading to ensure all Forecast parameters are present.
    """

    @staticmethod
    async def get_test_params():
        params = {}
        if emhass_conf["defaults_path"].exists():
            config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
            _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
            params = await utils.build_params(emhass_conf, secrets, config, logger)
        else:
            raise Exception(
                "config_defaults.json does not exist in path: " + str(emhass_conf["defaults_path"])
            )
        return params

    async def asyncSetUp(self):
        # Load real parameters and configuration
        params = await self.get_test_params()
        self.params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        self.retrieve_hass_conf, self.optim_conf, self.plant_conf = (
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        )
        self.emhass_conf = emhass_conf
        self.logger = logger

    def test_prepare_forecast_and_weather_data_with_open_meteo(self):
        """
        Test that Open-Meteo weather data is correctly aligned with the Optimization Index
        even when timestamps do not match perfectly (e.g. 15s drift).
        """
        # Initialize Forecast object using the REAL loaded configurations
        fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            json.loads(self.params_json),
            self.emhass_conf,
            self.logger,
        )

        # Simulate "Dayahead" Data (Optimization Window)
        # CRITICAL FIX: Must be Timezone-Aware to pass get_load_cost_forecast validations
        tz = self.retrieve_hass_conf["time_zone"]
        now_optim = pd.Timestamp.now(tz=tz).floor("30min")
        index_optim = pd.date_range(start=now_optim, periods=48, freq="30min")

        df_input_data_dayahead = pd.DataFrame(index=index_optim)
        df_input_data_dayahead["p_load_forecast"] = 1000
        df_input_data_dayahead["p_pv_forecast"] = 0

        # Simulate "Open-Meteo" Weather Data
        # We shift it by 15 seconds to simulate the misalignment that causes NaNs
        # without the new robust reindexing logic.
        now_weather = now_optim + pd.Timedelta(seconds=15)
        index_weather = pd.date_range(start=now_weather, periods=48, freq="30min")

        df_weather = pd.DataFrame(index=index_weather)
        # Fill with a recognizable pattern (20.0, 20.5, 21.0...)
        df_weather["temp_air"] = [20 + (i * 0.5) for i in range(48)]
        # GHI is required by the function logic
        df_weather["ghi"] = 0

        # Construct Input Dictionary
        input_data_dict = {
            "fcst": fcst,
            "df_input_data_dayahead": df_input_data_dayahead,
            "df_weather": df_weather,
            "params": {
                "passed_data": {}
            },  # No explicit outdoor_temp passed, forcing fallback logic
        }

        # Execute the function under test
        df_result = prepare_forecast_and_weather_data(
            input_data_dict, self.logger, warn_on_resolution=False
        )

        # 6. Assertions
        # A. Function should not return False
        self.assertFalse(isinstance(df_result, bool) and not df_result)

        # B. Check column existence
        self.assertIn("outdoor_temperature_forecast", df_result.columns)

        # C. Check for NaNs (The Critical Fix Verification)
        nan_count = df_result["outdoor_temperature_forecast"].isna().sum()
        self.assertEqual(
            nan_count,
            0,
            f"Found {nan_count} NaNs. The alignment fix in command_line.py is not working.",
        )

        # D. Check Data Integrity
        # Since we offset by 15s (very small vs 30min step), the interpolated value
        # should be extremely close to the source value (20.0).
        first_val = df_result["outdoor_temperature_forecast"].iloc[0]
        self.assertAlmostEqual(
            first_val,
            20.0,
            delta=0.5,
            msg="Mapped temperature value diverged significantly from source.",
        )


class TestSchemaVersion(unittest.IsolatedAsyncioTestCase):
    """Cover EMHASS_SCHEMA_VERSION constant and the publish_data early-return attach."""

    def test_constant_value(self):
        from emhass.command_line import EMHASS_SCHEMA_VERSION

        self.assertEqual(EMHASS_SCHEMA_VERSION, "1.2")

    async def test_publish_data_attaches_schema_version_on_saved_entities_path(self):
        from emhass.command_line import EMHASS_SCHEMA_VERSION

        mock_df = pd.DataFrame({"P_grid": [0.0]})
        with (
            patch(
                "emhass.command_line._get_params",
                return_value={"passed_data": {"publish_prefix": "test_"}},
            ),
            patch(
                "emhass.command_line._publish_from_saved_entities",
                new=AsyncMock(return_value=mock_df),
            ),
        ):
            result = await publish_data({}, logger)
        self.assertEqual(result.attrs["emhass_schema_version"], EMHASS_SCHEMA_VERSION)


class TestPublishInfeasibleGuard(unittest.IsolatedAsyncioTestCase):
    """Regression test for #875.

    When the optimization comes back infeasible, perform_optimization returns a
    frame containing only the optim_status column. publish_data used to crash with
    KeyError: 'P_Load' (reported by g1za and ztega). It should now log and return
    None instead.
    """

    async def test_publish_data_infeasible_returns_none(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="30min", tz="UTC")
        infeasible_res = pd.DataFrame({"optim_status": ["Infeasible"] * 3}, index=idx)
        with patch(
            "emhass.command_line._get_params",
            return_value={"passed_data": {"publish_prefix": ""}},
        ):
            result = await publish_data({}, logger, opt_res_latest=infeasible_res)
        self.assertIsNone(result)

    async def test_shortened_plan_not_published_outside_effective_horizon(self):
        idx = pd.date_range("2026-02-01T12:00:00Z", periods=2, freq="5min")
        plan = pd.DataFrame(
            {
                "P_Load": [500, 600],
                "step_duration_seconds": [240, 300],
                "step_effective_start": [idx[0] + pd.Timedelta(minutes=1), idx[1]],
            },
            index=idx,
        )
        for now in (idx[0] - pd.Timedelta(seconds=1), idx[-1] + pd.Timedelta(minutes=5)):
            with (
                patch("emhass.command_line._get_params", return_value={"passed_data": {}}),
                patch("emhass.utils._get_now", return_value=now),
            ):
                self.assertIsNone(await publish_data({}, logger, opt_res_latest=plan))

    async def test_shortened_plan_publishes_the_running_interval(self):
        """Row 0 is publishable ahead of its 60 s effective start, and "nearest"
        rounding never moves on to row 1 before the native boundary."""
        idx = pd.date_range("2026-02-01T12:00:00Z", periods=5, freq="30min")
        plan = pd.DataFrame(
            {"P_Load": 500.0, "step_duration_seconds": [1740.0] + [1800.0] * 4}, index=idx
        )
        idd = {"retrieve_hass_conf": {"method_ts_round": "nearest"}}
        for seconds, row in ((40, 0), (90, 0), (1700, 0), (1800, 1)):
            with (
                patch("emhass.utils._get_now", return_value=idx[0] + pd.Timedelta(seconds=seconds)),
                patch("emhass.command_line._get_params", return_value={"passed_data": {}}),
                patch(
                    "emhass.command_line._forecast_and_setpoint_posts", side_effect=LookupError
                ) as first,
                self.assertRaises(LookupError),
            ):
                await publish_data(idd, logger, opt_res_latest=plan)
            self.assertEqual(first.call_args.args[0].idx, row)

    async def test_shortened_plan_publishes_across_a_spring_forward(self):
        """Europe/Paris skips 02:00-03:00 on 2026-03-29: the rows stay 30 elapsed
        minutes apart and the running one is selected by instant."""
        idx = pd.date_range("2026-03-29T00:30:00Z", periods=3, freq="30min").tz_convert(
            "Europe/Paris"
        )
        self.assertEqual([t.hour for t in idx], [1, 3, 3])
        plan = pd.DataFrame(
            {"P_Load": 500.0, "step_duration_seconds": [1740.0, 1800.0, 1800.0]}, index=idx
        )
        for seconds, row in ((1799, 0), (1800, 1), (3600, 2)):
            now = idx[0] + pd.Timedelta(seconds=seconds)
            with (
                patch("emhass.utils._get_now", return_value=now.tz_convert("UTC")),
                patch("emhass.command_line._get_params", return_value={"passed_data": {}}),
                patch(
                    "emhass.command_line._forecast_and_setpoint_posts", side_effect=LookupError
                ) as first,
                self.assertRaises(LookupError),
            ):
                await publish_data({"retrieve_hass_conf": {}}, logger, opt_res_latest=plan)
            self.assertEqual(first.call_args.args[0].idx, row)


class TestOptimizationCache(unittest.TestCase):
    """Unit tests for the OptimizationCache warm-starting functionality."""

    def setUp(self):
        """Clear the cache before each test."""
        OptimizationCache.clear()
        self.logger = logger

        # Base configuration for testing
        self.optim_conf = {
            "number_of_deferrable_loads": 2,
            "set_use_battery": True,
            "set_use_pv": True,
            "treat_deferrable_load_as_semi_cont": [False, False],
            "set_deferrable_load_single_constant": [False, False],
            "set_deferrable_startup_penalty": [0, 0],
            "set_deferrable_load_as_timeseries": [False, False],
            "delta_forecast_daily": pd.Timedelta(days=1),
            # Deferrable load constraint parameters
            "nominal_power_of_deferrable_loads": [1000, 2000],
            "operating_hours_of_each_deferrable_load": [3, 5],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [48, 48],
        }
        self.plant_conf = {
            "battery_capacity": 10.0,
            "inverter_is_hybrid": False,
            "compute_curtailment": False,
        }
        self.retrieve_hass_conf = {
            "optimization_time_step": pd.Timedelta(minutes=30),
        }
        self.costfun = "profit"

    def tearDown(self):
        """Clear the cache after each test."""
        OptimizationCache.clear()

    def test_cache_miss_empty(self):
        """Test that an empty cache returns None."""
        result = OptimizationCache.get(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )
        self.assertIsNone(result)

    def test_cache_hit_same_config(self):
        """Test that the same config returns the cached object."""
        # Create a mock Optimization object
        mock_opt = MagicMock()
        mock_opt.name = "test_optimization"

        # Store in cache
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Retrieve from cache
        result = OptimizationCache.get(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        self.assertIsNotNone(result)
        self.assertIs(result, mock_opt)
        self.assertEqual(result.name, "test_optimization")

    def test_cache_miss_config_changed(self):
        """Test that changing config invalidates the cache."""
        # Store with original config
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Modify config - change number of deferrable loads
        modified_optim_conf = self.optim_conf.copy()
        modified_optim_conf["number_of_deferrable_loads"] = 5

        # Should return None (cache miss due to config change)
        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        self.assertIsNone(result)

    def test_cache_miss_battery_config_changed(self):
        """Test that changing battery config invalidates the cache."""
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Modify plant config - change battery capacity
        modified_plant_conf = self.plant_conf.copy()
        modified_plant_conf["battery_capacity"] = 20.0

        result = OptimizationCache.get(
            self.optim_conf,
            modified_plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        self.assertIsNone(result)

    def test_cache_miss_costfun_changed(self):
        """Test that changing cost function invalidates the cache."""
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Change cost function
        result = OptimizationCache.get(
            self.optim_conf,
            self.plant_conf,
            "self-consumption",  # Different costfun
            self.retrieve_hass_conf,
            self.logger,
        )

        self.assertIsNone(result)

    def test_cache_miss_time_step_changed(self):
        """Test that changing optimization time step invalidates the cache."""
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Modify time step
        modified_retrieve_conf = self.retrieve_hass_conf.copy()
        modified_retrieve_conf["optimization_time_step"] = pd.Timedelta(minutes=15)

        result = OptimizationCache.get(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            modified_retrieve_conf,
            self.logger,
        )

        self.assertIsNone(result)

    def test_cache_miss_nominal_power_changed(self):
        """Test that changing nominal power of deferrable loads invalidates the cache."""
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Modify nominal power for load 0
        modified_optim_conf = copy.deepcopy(self.optim_conf)
        modified_optim_conf["nominal_power_of_deferrable_loads"] = [
            1500,
            2000,
        ]  # Changed from [1000, 2000]

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        self.assertIsNone(result)

    def test_cache_hit_operating_hours_changed(self):
        """Test that changing operating hours does NOT invalidate the cache.

        Operating hours are now parameterized via Big-M energy constraints, so the
        cached problem can be reused even when operating hours change. The actual
        operating hours are passed as parameter values before solving.
        """
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Modify operating hours for load 1
        modified_optim_conf = copy.deepcopy(self.optim_conf)
        modified_optim_conf["operating_hours_of_each_deferrable_load"] = [
            3,
            8,
        ]  # Changed from [3, 5]

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Should still return cached object since operating hours are parameterized
        self.assertEqual(result, mock_opt)

    def test_cache_hit_operating_timesteps_changed(self):
        """Test that changing operating timesteps does NOT invalidate the cache.

        operating_timesteps_of_each_deferrable_load is parameterised via
        param_target_energy and param_required_timesteps (see optimization.py
        ~line 2980-3007). Small tick-to-tick shifts in the operating-time
        requirement (e.g. hot-water-hours-needed translating to 37 vs 38
        timesteps) should NOT trigger a problem rebuild. This is a regression
        test for the fix that added operating_timesteps to
        optim_conf_runtime_keys.
        """
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Modify operating timesteps for load 1
        modified_optim_conf = copy.deepcopy(self.optim_conf)
        modified_optim_conf["operating_timesteps_of_each_deferrable_load"] = [
            6,
            16,
        ]  # was implicit/None before, now varies

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Should still return cached object since operating timesteps are parameterized
        self.assertEqual(result, mock_opt)

    def test_cache_hit_start_timestep_changed(self):
        """Test that changing start timesteps does NOT invalidate the cache.

        Start/end timesteps are now parameterized via window masks, so the
        problem structure doesn't change when they change. This enables
        warm-starting for MPC where time windows shift each iteration.
        """
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Modify start timestep for load 0 - should still hit cache
        modified_optim_conf = copy.deepcopy(self.optim_conf)
        modified_optim_conf["start_timesteps_of_each_deferrable_load"] = [
            10,
            0,
        ]  # Changed from [0, 0]

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Cache should HIT because start_timesteps are now parameterized
        self.assertIsNotNone(result)
        self.assertIs(result, mock_opt)

    def test_cache_hit_end_timestep_changed(self):
        """Test that changing end timesteps does NOT invalidate the cache.

        Start/end timesteps are now parameterized via window masks, so the
        problem structure doesn't change when they change. This enables
        warm-starting for MPC where time windows shift each iteration.
        """
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Modify end timestep for load 1 - should still hit cache
        modified_optim_conf = copy.deepcopy(self.optim_conf)
        modified_optim_conf["end_timesteps_of_each_deferrable_load"] = [
            48,
            24,
        ]  # Changed from [48, 48]

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Cache should HIT because end_timesteps are now parameterized
        self.assertIsNotNone(result)
        self.assertIs(result, mock_opt)

    def test_cache_key_deterministic(self):
        """Test that the same config produces the same cache key."""
        key1 = OptimizationCache._compute_cache_key(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
        )
        key2 = OptimizationCache._compute_cache_key(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
        )

        self.assertEqual(key1, key2)
        # Key should be an OptimizationCacheKey dataclass instance
        self.assertIsInstance(key1, OptimizationCacheKey)

    def test_cache_key_passive_transfer_flag(self):
        """A passive transfer is an equality instead of a gated bound: a different
        problem, so the flag must change the cache key."""

        def key(extra):
            optim_conf = copy.deepcopy(self.optim_conf)
            optim_conf["tank_transfers"] = [
                {"from": "slab", "to": "air", "transfer_coefficient": 1.0, **extra}
            ]
            return OptimizationCache._compute_cache_key(
                optim_conf, self.plant_conf, self.costfun, self.retrieve_hass_conf, num_timesteps=48
            )

        self.assertNotEqual(key({}), key({"passive": True}))

    def _key_with_groups(self, groups):
        optim_conf = copy.deepcopy(self.optim_conf)
        optim_conf["deferrable_load_groups"] = groups
        return OptimizationCache._compute_cache_key(
            optim_conf, self.plant_conf, self.costfun, self.retrieve_hass_conf, num_timesteps=48
        )

    def test_cache_key_deferrable_load_groups_shape_not_values(self):
        """#1366: a per-step max_power list is keyed on its length, not its values, so a
        new list each MPC call does not rebuild; what the row bakes in still misses."""
        names = ["deferrable0", "deferrable1"]
        per_step = {"names": names, "max_power": [5000.0] * 48}
        key = self._key_with_groups([per_step])
        self.assertEqual(key, self._key_with_groups([{**per_step, "max_power": [4900.0] * 48}]))
        self.assertEqual(key, self._key_with_groups([{**per_step, "note": "phase 3"}]))
        self.assertNotEqual(key, self._key_with_groups([{**per_step, "max_power": [5000.0] * 47}]))
        self.assertNotEqual(
            key, self._key_with_groups([{**per_step, "weights": {"deferrable0": 0.5}}])
        )
        self.assertNotEqual(
            self._key_with_groups([{**per_step, "weights": {"deferrable0": 0.5}}]),
            self._key_with_groups([{**per_step, "weights": {"deferrable0": 0.4}}]),
        )
        scalar = self._key_with_groups([{"names": names, "max_power": 5000.0}])
        self.assertNotEqual(scalar, key)
        self.assertNotEqual(scalar, self._key_with_groups([{"names": names, "max_power": 4900.0}]))
        self.assertNotEqual(
            self._key_with_groups([{"names": names, "max_power": [5000.0]}]),
            self._key_with_groups([{"names": names, "max_power": [4900.0]}]),
        )
        self.assertNotEqual(
            key, self._key_with_groups([{**per_step, "names": [*names, "battery0"]}])
        )
        self.assertNotEqual(key, self._key_with_groups([{**per_step, "mutual_exclusion": True}]))

    def test_cache_key_deferrable_load_groups_battery_weights(self):
        """#1366: battery weights are constants in the row, so a change to either the
        charge or the discharge weight misses the cache; key order inside the weight
        object does not."""
        names = ["deferrable0", "battery0"]

        def key(battery_weight):
            group = {"names": names, "max_power": 3000.0}
            if battery_weight is not None:
                group["weights"] = {"battery0": battery_weight}
            return self._key_with_groups([group])

        no_netting = key({"charge": 1, "discharge": 0})
        self.assertNotEqual(no_netting, key({"charge": 1, "discharge": -1}))
        self.assertNotEqual(no_netting, key({"charge": 0.5, "discharge": 0}))
        self.assertNotEqual(key({"charge": 1}), key({"charge": 0.5}))
        self.assertNotEqual(key({"discharge": -0.5}), key({"discharge": -1}))
        self.assertNotEqual(key(None), key({"discharge": -1}))
        self.assertEqual(no_netting, key({"discharge": 0, "charge": 1}))

    def test_cache_key_deferrable_load_groups_empty_values_mean_no_groups(self):
        """#1366: every false value the group check reads as no groups keys like no
        groups. Before, 0 and false raised a TypeError in the key."""
        no_groups = self._key_with_groups([])
        for groups in (None, "", {}, 0, False):
            with self.subTest(groups=groups):
                self.assertEqual(self._key_with_groups(groups), no_groups)

    def test_cache_key_deferrable_load_groups_odd_shapes_do_not_raise(self):
        """Unvalidated groups (a direct API caller) are keyed, never raise (#1366)."""
        for groups in (
            "not a list",
            [None],
            [{"names": "deferrable0", "max_power": {"a": 1}}],
            [
                {
                    "names": ["deferrable0"],
                    "max_power": 1,
                    "weights": {"deferrable0": {1: 2, "a": 3}},
                }
            ],
        ):
            with self.subTest(groups=groups):
                self.assertIsInstance(self._key_with_groups(groups), OptimizationCacheKey)

    def test_cache_key_accepts_nominal_powers_as_array(self):
        """A numpy array of nominal powers must not be truth-tested when building the key."""
        optim_conf = copy.deepcopy(self.optim_conf)
        optim_conf["nominal_power_of_deferrable_loads"] = np.array(
            optim_conf["nominal_power_of_deferrable_loads"], dtype=float
        )
        key = OptimizationCache._compute_cache_key(
            optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
        )
        self.assertIsInstance(key, OptimizationCacheKey)

    def test_cache_key_different_for_different_config(self):
        """Test that different configs produce different cache keys."""
        key1 = OptimizationCache._compute_cache_key(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
        )

        modified_optim_conf = self.optim_conf.copy()
        modified_optim_conf["set_use_battery"] = False

        key2 = OptimizationCache._compute_cache_key(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
        )

        self.assertNotEqual(key1, key2)

    def test_power_change_weight_is_structural_but_previous_reference_is_runtime(self):
        """Issue #1195: weights rebuild the objective; MPC references update its Parameters."""
        base = copy.deepcopy(self.optim_conf)
        base["deferrable_power_change_cost"] = [0.0, 0.0]
        key = OptimizationCache._compute_cache_key(
            base, self.plant_conf, self.costfun, self.retrieve_hass_conf
        )
        changed_weight = copy.deepcopy(base)
        changed_weight["deferrable_power_change_cost"] = [0.1, 0.0]
        self.assertNotEqual(
            key,
            OptimizationCache._compute_cache_key(
                changed_weight, self.plant_conf, self.costfun, self.retrieve_hass_conf
            ),
        )
        changed_reference = copy.deepcopy(base)
        changed_reference["def_previous_power"] = [1500.0, 0.0]
        changed_reference["def_previous_power_valid"] = [True, False]
        self.assertEqual(
            key,
            OptimizationCache._compute_cache_key(
                changed_reference, self.plant_conf, self.costfun, self.retrieve_hass_conf
            ),
        )

    def test_cache_key_different_for_capacity_charge_interval_timesteps(self):
        """Issue #540: capacity_charge_interval_timesteps is structural (it
        changes the shape of the capacity-charge epigraph matrix), so a change
        must produce a different cache key and force a rebuild. It is a plain
        optim_conf key with no special-case handling in _compute_cache_key -
        this pins that the generic optim_conf_structural_hash actually covers
        it (i.e. it was never added to the runtime-keys exclusion set).
        """
        key1 = OptimizationCache._compute_cache_key(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
        )

        modified_optim_conf = self.optim_conf.copy()
        modified_optim_conf["capacity_charge_interval_timesteps"] = 6

        key2 = OptimizationCache._compute_cache_key(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
        )

        self.assertNotEqual(key1, key2)

    def test_cache_key_tracks_thermal_source_block(self):
        """A thermal_source block (shared-tank source) must be hashed into the
        cache key: its fields (max_supply_temperature, COP parameters) are baked
        into the problem at build time, so any change must force a rebuild."""

        def key_for(thermal_source):
            conf = self.optim_conf.copy()
            conf["def_load_config"] = [
                {"thermal_source": thermal_source},
                {"thermal_source": {"efficiency": 1.0}},
            ]
            return OptimizationCache._compute_cache_key(
                conf, self.plant_conf, self.costfun, self.retrieve_hass_conf
            )

        base = {"supply_temperature": 55.0, "carnot_efficiency": 0.40}
        key_no_cap = key_for(dict(base))
        key_cap_53 = key_for({**base, "max_supply_temperature": 53.0})
        key_cap_46 = key_for({**base, "max_supply_temperature": 46.0})
        key_cap_list = key_for({**base, "max_supply_temperature": [53.0, 53.0, 46.0, 46.0]})

        # Adding, changing (scalar) or changing (per-step list) the cap must all
        # produce distinct keys; identical config must reproduce the same key.
        self.assertNotEqual(key_no_cap, key_cap_53)
        self.assertNotEqual(key_cap_53, key_cap_46)
        self.assertNotEqual(key_cap_53, key_cap_list)
        self.assertEqual(key_cap_53, key_for({**base, "max_supply_temperature": 53.0}))
        # COP parameters are baked in too - changing them must also miss the cache.
        self.assertNotEqual(key_no_cap, key_for({**base, "carnot_efficiency": 0.35}))
        self.assertNotEqual(key_no_cap, key_for({**base, "source_temperature": 10.0}))

    def test_cache_key_different_for_multi_component_capacity_charge(self):
        """Issue #540 Part B: capacity_cost_per_kw as a LIST (K independent
        capacity/demand components) changes the mathematical structure - K
        peak_import epigraphs instead of one - so scalar-vs-list and a change
        in K must each produce a different cache key. Like the scalar case this
        rides entirely on the generic optim_conf_structural_hash (the key was
        never added to the runtime-keys exclusion set)."""
        base = self.optim_conf.copy()
        base["capacity_cost_per_kw"] = 2.0
        key_scalar = OptimizationCache._compute_cache_key(
            base, self.plant_conf, self.costfun, self.retrieve_hass_conf
        )

        k2 = self.optim_conf.copy()
        k2["capacity_cost_per_kw"] = [2.0, 5.0]
        key_k2 = OptimizationCache._compute_cache_key(
            k2, self.plant_conf, self.costfun, self.retrieve_hass_conf
        )

        k3 = self.optim_conf.copy()
        k3["capacity_cost_per_kw"] = [2.0, 5.0, 1.0]
        key_k3 = OptimizationCache._compute_cache_key(
            k3, self.plant_conf, self.costfun, self.retrieve_hass_conf
        )

        self.assertNotEqual(key_scalar, key_k2)
        self.assertNotEqual(key_k2, key_k3)

    def test_cache_key_same_for_runtime_only_multi_component_masks(self):
        """The per-component runtime masks (current_period_peak,
        capacity_charge_window/consideration/current_interval_history lists)
        are passed_data, never optim_conf, so they must not appear in the cache
        key - a change between MPC ticks is a warm-start HIT, not a rebuild."""
        k2 = self.optim_conf.copy()
        k2["capacity_cost_per_kw"] = [2.0, 5.0]
        key_a = OptimizationCache._compute_cache_key(
            k2, self.plant_conf, self.costfun, self.retrieve_hass_conf
        )
        key_b = OptimizationCache._compute_cache_key(
            k2.copy(), self.plant_conf, self.costfun, self.retrieve_hass_conf
        )
        self.assertEqual(key_a, key_b)

    def test_cache_clear(self):
        """Test that clear() empties the cache."""
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Verify it's cached
        result = OptimizationCache.get(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )
        self.assertIsNotNone(result)

        # Clear the cache
        OptimizationCache.clear(self.logger)

        # Verify cache is empty
        result = OptimizationCache.get(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )
        self.assertIsNone(result)

    def test_cache_get_stats(self):
        """Test that get_stats() returns correct information."""
        # Empty cache stats
        stats = OptimizationCache.get_stats()
        self.assertFalse(stats["has_instance"])
        self.assertIsNone(stats["cache_key"])
        self.assertIsNone(stats["last_used"])

        # After storing
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        stats = OptimizationCache.get_stats()
        self.assertTrue(stats["has_instance"])
        self.assertIsNotNone(stats["cache_key"])
        self.assertIsNotNone(stats["last_used"])

    def test_cache_last_used_updated_on_hit(self):
        """Test that last_used timestamp is updated on cache hit."""
        from datetime import datetime, timedelta

        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Set _last_used to a known earlier time (1 hour ago) to avoid timing issues
        past_time = datetime.now() - timedelta(hours=1)
        OptimizationCache._last_used = past_time

        # Access cache (hit) - this should update _last_used to current time
        OptimizationCache.get(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        second_used = OptimizationCache._last_used

        # second_used should be much more recent than our artificially set past_time
        self.assertGreater(second_used, past_time)
        # And it should be within the last few seconds (not the 1 hour ago we set)
        self.assertLess((datetime.now() - second_used).total_seconds(), 5)

    def test_cache_handles_none_values_in_config(self):
        """Test that cache handles None values in configuration gracefully."""
        optim_conf_with_none = self.optim_conf.copy()
        optim_conf_with_none["delta_forecast_daily"] = None

        retrieve_conf_with_none = self.retrieve_hass_conf.copy()
        retrieve_conf_with_none["optimization_time_step"] = None

        # Should not raise an exception
        key = OptimizationCache._compute_cache_key(
            optim_conf_with_none,
            self.plant_conf,
            self.costfun,
            retrieve_conf_with_none,
        )
        self.assertIsNotNone(key)
        # Key should be an OptimizationCacheKey dataclass instance
        self.assertIsInstance(key, OptimizationCacheKey)

    def test_cache_miss_def_load_config_changed(self):
        """Test that changing def_load_config structure invalidates the cache.

        def_load_config determines which constraint branches are taken
        (standard vs thermal_config vs thermal_battery), so changes to it
        require rebuilding the optimization problem.
        """
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Add a thermal_config to a load - this changes constraint structure
        modified_optim_conf = copy.deepcopy(self.optim_conf)
        modified_optim_conf["def_load_config"] = [
            {"thermal_config": {"heating_rate": 5.0}},  # Changed: now has thermal_config
            {},  # Standard load
        ]

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Should be cache MISS because def_load_config structure changed
        self.assertIsNone(result)

    def test_cache_miss_def_load_config_thermal_battery_added(self):
        """Test that adding thermal_battery to def_load_config invalidates the cache."""
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Add a thermal_battery to a load - this changes constraint structure
        modified_optim_conf = copy.deepcopy(self.optim_conf)
        modified_optim_conf["def_load_config"] = [
            {},  # Standard load
            {"thermal_battery": {"volume": 10.0}},  # Changed: now has thermal_battery
        ]

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Should be cache MISS because def_load_config structure changed
        self.assertIsNone(result)

    def test_cache_hit_thermal_start_temperature_changed(self):
        """Test that changing start_temperature does NOT invalidate cache.

        start_temperature is a runtime parameter that changes between MPC
        iterations. It should not cause a cache miss - instead, the cached
        object's optim_conf should be updated with the new value.
        """
        mock_opt = MagicMock()
        # Set up a thermal_config with initial start_temperature
        optim_conf_with_thermal = copy.deepcopy(self.optim_conf)
        optim_conf_with_thermal["def_load_config"] = [
            {
                "thermal_config": {
                    "heating_rate": 5.0,
                    "cooling_constant": 0.1,
                    "start_temperature": 45.0,  # Initial temperature
                    "desired_temperatures": [50.0] * 10,
                }
            },
        ]

        OptimizationCache.put(
            mock_opt,
            optim_conf_with_thermal,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Change only the runtime parameters (start_temperature, desired_temperatures)
        modified_optim_conf = copy.deepcopy(optim_conf_with_thermal)
        modified_optim_conf["def_load_config"][0]["thermal_config"]["start_temperature"] = (
            42.5  # Different temperature
        )
        modified_optim_conf["def_load_config"][0]["thermal_config"]["desired_temperatures"] = [
            55.0
        ] * 10  # Different desired temps

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Should be cache HIT - runtime params don't affect structure
        self.assertIsNotNone(result)
        self.assertIs(result, mock_opt)

    def test_cache_miss_thermal_structural_param_changed(self):
        """Test that changing structural thermal params DOES invalidate cache.

        Parameters like heating_rate, cooling_constant affect the constraint
        structure and should cause a cache miss when changed.
        """
        mock_opt = MagicMock()
        # Set up a thermal_config
        optim_conf_with_thermal = copy.deepcopy(self.optim_conf)
        optim_conf_with_thermal["def_load_config"] = [
            {
                "thermal_config": {
                    "heating_rate": 5.0,
                    "cooling_constant": 0.1,
                    "start_temperature": 45.0,
                }
            },
        ]

        OptimizationCache.put(
            mock_opt,
            optim_conf_with_thermal,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Change a structural parameter (heating_rate)
        modified_optim_conf = copy.deepcopy(optim_conf_with_thermal)
        modified_optim_conf["def_load_config"][0]["thermal_config"]["heating_rate"] = (
            10.0  # Different heating rate
        )

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Should be cache MISS - structural param changed
        self.assertIsNone(result)

    def test_cache_key_has_no_battery_capacity_field(self):
        """Test that OptimizationCacheKey no longer has a battery_capacity field."""
        self.assertNotIn("battery_capacity", OptimizationCacheKey.__dataclass_fields__)

    def test_cache_miss_on_optim_conf_structural_change(self):
        """Test that changing structural optim_conf params causes cache MISS."""
        mock_opt = MagicMock()
        optim_conf = copy.deepcopy(self.optim_conf)
        optim_conf["set_nocharge_from_grid"] = False

        OptimizationCache.put(
            mock_opt,
            optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Change structural param
        modified_optim_conf = copy.deepcopy(optim_conf)
        modified_optim_conf["set_nocharge_from_grid"] = True

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )
        self.assertIsNone(result)

    def test_cache_hit_on_optim_conf_runtime_change(self):
        """Test that changing runtime-only optim_conf params still gives cache HIT."""
        mock_opt = MagicMock()
        optim_conf = copy.deepcopy(self.optim_conf)
        optim_conf["lp_solver_timeout"] = 30

        OptimizationCache.put(
            mock_opt,
            optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )

        # Change runtime param only
        modified_optim_conf = copy.deepcopy(optim_conf)
        modified_optim_conf["lp_solver_timeout"] = 60

        result = OptimizationCache.get(
            modified_optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
        )
        self.assertIsNotNone(result)
        self.assertIs(result, mock_opt)

    def test_cache_miss_when_num_timesteps_changes(self):
        """Test that changing num_timesteps causes a cache miss.

        When the forecast crosses a DST boundary the number of timesteps in the
        optimisation window can differ from a normal day (e.g. 668 vs 672 for a
        7-day 15-min forecast crossing spring-forward).  Passing a different
        num_timesteps must invalidate the cached problem so the optimizer is
        rebuilt with the correct horizon.
        """
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
            num_timesteps=672,  # normal (non-DST) horizon
        )

        # DST spring-forward shrinks the window by one hour (4 slots at 15 min)
        result = OptimizationCache.get(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
            num_timesteps=668,  # DST-adjusted horizon
        )

        self.assertIsNone(result)

    def test_cache_hit_same_num_timesteps(self):
        """Test that the same num_timesteps still produces a cache hit."""
        mock_opt = MagicMock()
        OptimizationCache.put(
            mock_opt,
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
            num_timesteps=668,
        )

        result = OptimizationCache.get(
            self.optim_conf,
            self.plant_conf,
            self.costfun,
            self.retrieve_hass_conf,
            self.logger,
            num_timesteps=668,
        )

        self.assertIsNotNone(result)
        self.assertIs(result, mock_opt)


class TestDstFixes(unittest.TestCase):
    """Unit tests for DST-boundary fixes in _apply_df_freq_horizon and _load_opt_res_latest."""

    def setUp(self):
        self.retrieve_hass_conf = {
            "optimization_time_step": pd.Timedelta(minutes=15),
            "time_zone": "Europe/Paris",
        }

    def _make_df(self, n: int) -> pd.DataFrame:
        """Build a simple DataFrame with a 15-min UTC index of length n."""
        idx = pd.date_range("2025-03-30 00:00", periods=n, freq="15min", tz="UTC")
        return pd.DataFrame({"P_pv": range(n), "P_load": range(n)}, index=idx)

    def test_apply_df_freq_horizon_clamps_to_df_length(self):
        """_apply_df_freq_horizon must not raise IndexError when prediction_horizon > len(df).

        Root cause: across a spring-forward DST boundary a 7-day 15-min forecast
        produces 668 rows (not 672).  The MPC caller may still pass horizon=672
        (the non-DST default).  The fix clamps the slice to min(horizon, len(df)).
        """
        df = self._make_df(668)  # DST-shortened horizon

        # Must not raise an IndexError
        result = _apply_df_freq_horizon(df, self.retrieve_hass_conf, prediction_horizon=672)

        self.assertEqual(len(result), 668)
        self.assertEqual(result.index[0], df.index[0])
        self.assertEqual(result.index[-1], df.index[-1])

    def test_apply_df_freq_horizon_normal_day(self):
        """On a normal day _apply_df_freq_horizon slices exactly to the horizon."""
        df = self._make_df(672)

        result = _apply_df_freq_horizon(df, self.retrieve_hass_conf, prediction_horizon=672)

        self.assertEqual(len(result), 672)

    def test_apply_df_freq_horizon_none_horizon_returns_full_df(self):
        """When prediction_horizon is None the full DataFrame is returned."""
        df = self._make_df(668)

        result = _apply_df_freq_horizon(df, self.retrieve_hass_conf, prediction_horizon=None)

        self.assertEqual(len(result), 668)

    def test_load_opt_res_latest_handles_mixed_tz_csv(self):
        """_load_opt_res_latest must parse a CSV whose index has mixed UTC offsets.

        Across a spring-forward DST transition timestamps written with +01:00 and
        +02:00 offsets appear in the same CSV.  The old code raised
        'ValueError: Mixed timezones detected'.  The fix uses
        pd.to_datetime(..., utc=True).tz_convert(tz) which handles mixed offsets.
        """
        import pytz

        paris_tz = pytz.timezone("Europe/Paris")

        # Simulate the production case: 8 timestamps that are exactly 15 min apart
        # in UTC, straddling the spring-forward DST boundary (2025-03-30 02:00 Paris
        # = 01:00 UTC).  After tz_convert(Paris) the first 4 show +01:00 and the
        # last 4 show +02:00, giving a mixed-offset index when serialised to CSV.
        idx_utc = pd.date_range("2025-03-30 00:00", periods=8, freq="15min", tz="UTC")
        idx_paris = idx_utc.tz_convert("Europe/Paris")
        # Verify the test assumption: both offsets must be present
        assert "+01:00" in str(idx_paris[0])
        assert "+02:00" in str(idx_paris[-1])

        df = pd.DataFrame({"P_pv": range(8), "P_load": range(8)}, index=idx_paris)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = pathlib.Path(tmpdir)
            # _load_opt_res_latest(..., save_data_to_file=False) looks for default_csv_filename
            csv_path = tmp_path / "opt_res_latest.csv"
            df.index.name = "timestamp"
            df.to_csv(csv_path)

            # Build a minimal input_data_dict
            input_data_dict = {
                "emhass_conf": {"data_path": tmp_path},
                "retrieve_hass_conf": {
                    "time_zone": paris_tz,
                    "optimization_time_step": pd.Timedelta(minutes=15),
                },
            }

            result = _load_opt_res_latest(input_data_dict, logger, save_data_to_file=False)

        # If _load_opt_res_latest returned None it means the mixed-TZ ValueError was
        # raised (or file not found).  The fix makes it return a valid DataFrame.
        self.assertIsNotNone(result, "_load_opt_res_latest returned None; mixed-TZ parse failed")
        self.assertEqual(len(result), 8)
        # After tz_convert all timestamps must be in Europe/Paris.
        # pytz returns different DstTzInfo objects for CET/CEST, so compare by zone name.
        zones = {getattr(ts.tzinfo, "zone", str(ts.tzinfo)) for ts in result.index}
        self.assertEqual(zones, {"Europe/Paris"}, f"Unexpected timezone(s) in result: {zones}")


class TestLoadOptResLatestFreqInference(unittest.TestCase):
    """Unit tests for #976: _load_opt_res_latest must infer the index frequency
    from the saved CSV instead of asserting the current request's
    optimization_time_step onto it.

    An optimization run with a runtime optimization_time_step (e.g. 60) writes
    an hourly CSV; a later publish-data call whose body does not repeat that
    key falls back to the config value (e.g. 30 min) and the old freq
    assignment raised 'Inferred frequency h from passed values does not
    conform to passed frequency 30min'. The publish path only uses the
    timestamps for nearest-index matching, so the frequency baked into the
    saved data is the correct one.
    """

    @staticmethod
    def _write_csv(tmp_path: pathlib.Path, periods: int, freq: str) -> pd.DataFrame:
        idx = pd.date_range("2026-08-01 00:00", periods=periods, freq=freq, tz="UTC")
        df = pd.DataFrame({"P_Load": range(periods)}, index=idx)
        df.index.name = "timestamp"
        df.to_csv(tmp_path / "opt_res_latest.csv")
        return df

    @staticmethod
    def _input_data_dict(tmp_path: pathlib.Path, step_minutes: int) -> dict:
        import pytz

        return {
            "emhass_conf": {"data_path": tmp_path},
            "retrieve_hass_conf": {
                "time_zone": pytz.timezone("Europe/Paris"),
                "optimization_time_step": pd.Timedelta(minutes=step_minutes),
            },
        }

    def _load_result(self, periods: int, freq: str, step_minutes: int) -> pd.DataFrame | None:
        """Write a CSV and load it back through _load_opt_res_latest."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = pathlib.Path(tmpdir)
            self._write_csv(tmp_path, periods=periods, freq=freq)
            return _load_opt_res_latest(
                self._input_data_dict(tmp_path, step_minutes=step_minutes),
                logger,
                save_data_to_file=False,
            )

    def test_mismatched_step_loads_and_infers_freq(self):
        """An hourly CSV must load under a 30-min config instead of raising.

        This is the #976 repro: naive-mpc-optim wrote the CSV with a runtime
        optimization_time_step of 60; publish-data then arrived using the
        config default of 30 min.
        """
        result = self._load_result(periods=8, freq="60min", step_minutes=30)

        self.assertIsNotNone(result, "_load_opt_res_latest returned None for an hourly CSV")
        self.assertEqual(len(result), 8)
        # The frequency must come from the data, not the request config.
        self.assertEqual(result.index.freq, pd.tseries.frequencies.to_offset("60min"))
        self.assertListEqual(list(result["P_Load"]), list(range(8)))

    def test_matching_step_keeps_frame_and_freq(self):
        """Counterfactual: the healthy matching-step path must be unchanged."""
        result = self._load_result(periods=8, freq="30min", step_minutes=30)

        self.assertIsNotNone(result)
        self.assertEqual(len(result), 8)
        self.assertEqual(result.index.freq, pd.tseries.frequencies.to_offset("30min"))
        self.assertListEqual(list(result["P_Load"]), list(range(8)))

    def test_single_row_csv_does_not_crash(self):
        """A frame with fewer than 2 rows carries no inferable spacing; it must
        load without crashing (the downstream P_Load/optim_status guard in
        publish_data handles degenerate frames)."""
        result = self._load_result(periods=1, freq="30min", step_minutes=30)

        self.assertIsNotNone(result)
        self.assertEqual(len(result), 1)


class TestGetClosestIndex(unittest.TestCase):
    """Unit tests for #1142: _get_closest_index must not return -1 when
    timestamps fall outside the DatetimeIndex range under ffill ('first')
    or bfill ('last') rounding methods.
    """

    def test_out_of_range_ffill_first_fallback(self):
        # Index in the future relative to now_ts
        idx = pd.date_range("2026-10-10 12:00", periods=5, freq="15min", tz="UTC")
        conf = {"time_zone": pytz.UTC, "method_ts_round": "first"}
        with patch("emhass.command_line.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2026, 10, 10, 11, 0, tzinfo=pytz.UTC)
            res = _get_closest_index(conf, idx)
            self.assertEqual(res, 0)

    def test_out_of_range_bfill_last_fallback(self):
        # Index in the past relative to now_ts
        idx = pd.date_range("2026-10-10 12:00", periods=5, freq="15min", tz="UTC")
        conf = {"time_zone": pytz.UTC, "method_ts_round": "last"}
        with patch("emhass.command_line.datetime") as mock_dt:
            mock_dt.now.return_value = datetime(2026, 10, 10, 14, 0, tzinfo=pytz.UTC)
            res = _get_closest_index(conf, idx)
            self.assertEqual(res, 4)


class TestOptimizationCacheIntegration(unittest.IsolatedAsyncioTestCase):
    """Integration tests for CLI warm-start flow using actual naive_mpc_optim calls."""

    @staticmethod
    async def get_test_params():
        """Build params with default config."""
        if emhass_conf["defaults_path"].exists():
            config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
            _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
            params = await utils.build_params(emhass_conf, secrets, config, logger)
            params["optim_conf"]["set_use_pv"] = True
        else:
            raise Exception(
                "config_defaults does not exist in path: " + str(emhass_conf["defaults_path"])
            )
        return params

    async def asyncSetUp(self):
        """Set up test fixtures and clear the cache."""
        data_path = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        shutil.copytree(root / "data", data_path, dirs_exist_ok=True)
        self.enterContext(patch.dict(emhass_conf, {"data_path": data_path}))
        OptimizationCache.clear()
        self.params = await TestOptimizationCacheIntegration.get_test_params()

    def tearDown(self):
        """Clear cache after each test."""
        OptimizationCache.clear()

    def _make_mpc_inputs(self, runtimeparams, costfun="profit"):
        """Build params_json and runtimeparams_json for an MPC integration test.

        Sets forecast methods to "list" and attaches runtimeparams as passed_data.
        Returns (params_json, runtimeparams_json).
        """
        params = copy.deepcopy(self.params)
        params["passed_data"] = runtimeparams
        for key in (
            "weather_forecast_method",
            "load_forecast_method",
            "load_cost_forecast_method",
            "production_price_forecast_method",
        ):
            params["optim_conf"][key] = "list"
        if costfun != "profit":
            params["optim_conf"]["costfun"] = costfun
        params_json = orjson.dumps(params).decode("utf-8")
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        return params_json, runtimeparams_json

    async def _run_set_input(self, runtimeparams, costfun="profit", action="naive-mpc-optim"):
        """Call set_input_data_dict with boilerplate handled. Returns input_data_dict."""
        params_json, runtimeparams_json = self._make_mpc_inputs(runtimeparams, costfun)
        return await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )

    async def test_mpc_cache_hit_on_repeated_calls(self):
        """Test that repeated MPC calls with same config reuse the cached Optimization object.

        Note: set_input_data_dict creates and caches the Optimization object, so the cache
        is populated after the first set_input_data_dict call, not after naive_mpc_optim.
        """
        costfun = "profit"
        action = "naive-mpc-optim"

        # Set up runtime parameters for a 10-step MPC
        runtimeparams = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200 + i * 10 for i in range(10)],
            "load_cost_forecast": [0.15 + i * 0.01 for i in range(10)],
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")

        params = copy.deepcopy(self.params)
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"
        params_json = orjson.dumps(params).decode("utf-8")

        # Verify cache is empty before first call
        stats_before = OptimizationCache.get_stats()
        self.assertFalse(stats_before["has_instance"])

        # First call - set_input_data_dict creates and caches the Optimization object
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )

        # Cache should now be populated (set_input_data_dict creates the Optimization)
        stats_after_setup = OptimizationCache.get_stats()
        self.assertTrue(stats_after_setup["has_instance"])
        first_cache_key = stats_after_setup["cache_key"]

        opt_res1 = await naive_mpc_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res1, pd.DataFrame)

        # Second call with same config - should reuse cached Optimization (cache hit)
        # Change forecast values slightly (these don't affect problem structure)
        runtimeparams2 = {
            "pv_power_forecast": [150 * (i + 1) for i in range(10)],  # Different values
            "load_power_forecast": [250 + i * 10 for i in range(10)],
            "load_cost_forecast": [0.20 + i * 0.01 for i in range(10)],
            "prod_price_forecast": [0.08] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.6,  # Different SOC
            "soc_final": 0.6,
        }
        runtimeparams_json2 = orjson.dumps(runtimeparams2).decode("utf-8")
        params["passed_data"] = runtimeparams2
        params_json2 = orjson.dumps(params).decode("utf-8")

        input_data_dict2 = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json2,
            runtimeparams_json2,
            action,
            logger,
            get_data_from_file=True,
        )

        opt_res2 = await naive_mpc_optim(input_data_dict2, logger, debug=True)
        self.assertIsInstance(opt_res2, pd.DataFrame)

        stats_after_second = OptimizationCache.get_stats()
        self.assertTrue(stats_after_second["has_instance"])
        # Cache key should be the same (hit)
        self.assertEqual(stats_after_second["cache_key"], first_cache_key)

    def _reserve_day_setup(self):
        """A 48 x 30 min day for the #1348 runtime keys: a cheap block, a dear
        block, PV in the afternoon and a dear evening, 10 kWh / 3 kW battery."""
        n = 48
        cost = np.full(n, 0.25)
        cost[0:6] = 0.45
        cost[10:24] = 0.10
        cost[16:18] = 0.60  # a price spike inside the reserve window
        cost[24:30] = 0.50  # a dear block right after it
        cost[30:38] = 0.15
        cost[38:46] = 0.30
        cost[46:48] = 0.60
        pv = np.zeros(n)
        for t in range(26, 46):
            pv[t] = 4000.0 * np.sin(np.pi * (t - 25) / 21)
        load = np.full(n, 800.0)
        load[44:46] = 2500.0
        self.params["optim_conf"]["set_use_battery"] = True
        self.params["optim_conf"]["lp_solver_mip_rel_gap"] = 0
        self.params["plant_conf"].update(
            {
                "battery_nominal_energy_capacity": 10000,
                "battery_charge_power_max": 3000,
                "battery_discharge_power_max": 3000,
                "battery_charge_efficiency": 0.95,
                "battery_discharge_efficiency": 0.95,
                "battery_minimum_state_of_charge": 0.1,
                "battery_maximum_state_of_charge": 1.0,
                "battery_target_state_of_charge": 0.5,
            }
        )

        async def tick(extra):
            runtimeparams = {
                "pv_power_forecast": pv.tolist(),
                "load_power_forecast": load.tolist(),
                "load_cost_forecast": cost.tolist(),
                "prod_price_forecast": [0.05] * n,
                "prediction_horizon": n,
                "soc_init": 0.5,
                "soc_final": 0.5,
                "operating_hours_of_each_deferrable_load": [0, 0],
                **extra,
            }
            input_data_dict = await self._run_set_input(runtimeparams)
            res = await naive_mpc_optim(input_data_dict, logger, debug=True)
            return res, input_data_dict["opt"], OptimizationCache.get_stats()["cache_key"]

        return tick

    async def test_mpc_battery_discharge_availability_end_to_end(self):
        """#1348: battery_discharge_availability in the runtime JSON reaches the
        optimizer (it used to be dropped silently) and blocks discharge where it is
        0, on the same cached problem. The next tick without the key plans exactly
        as before."""
        tick = self._reserve_day_setup()
        hold = [1.0] * 38 + [0.0] * 8 + [1.0] * 2
        with fixture_clock():
            res_free, opt, key = await tick({})
            res_hold, opt_hold, key_hold = await tick({"battery_discharge_availability": hold})
            res_next, opt_next, key_next = await tick({})
        # Counterfactual: the free plan discharges in steps 38-45.
        self.assertGreater(res_free["P_batt"].to_numpy()[38:46].max(), 1.0)
        self.assertEqual(res_hold["optim_status"].iloc[0], "Optimal")
        self.assertLessEqual(res_hold["P_batt"].to_numpy()[38:46].max(), 1e-6)
        self.assertIs(opt_hold, opt)
        self.assertIs(opt_next, opt)
        self.assertEqual(key_hold, key)
        self.assertEqual(key_next, key)
        np.testing.assert_allclose(res_next["P_batt"], res_free["P_batt"], atol=1e-6)

    async def test_mpc_soc_floor_end_to_end(self):
        """#1348: a soc_floor in the runtime JSON reaches the optimizer (it used to
        be dropped silently), holds the reserve over its window and leaves the
        battery free after it. Over four ticks on the one cached Optimization
        (none, floor, none, floor) the soft floor term is built, dropped and built
        again, and each tick plans as a fresh problem with the same inputs would."""
        tick = self._reserve_day_setup()
        window = list(range(9, 24))
        floor = [None] * 9 + [0.6] * 15

        async def tick_and_shape(extra):
            res, opt_k, key_k = await tick(extra)
            shape = ("soc_floor_shortfall" in opt_k.vars, len(opt_k.prob.constraints))
            return res, opt_k, key_k, shape

        with fixture_clock():
            runs = [
                await tick_and_shape(extra)
                for extra in ({}, {"soc_floor": floor}, {}, {"soc_floor": floor})
            ]
            fresh = []
            for extra in ({}, {"soc_floor": floor}):
                OptimizationCache.clear()
                fresh.append(await tick_and_shape(extra))
        res_free, res_floor = runs[0][0], runs[1][0]
        soc_free = res_free["SOC_opt"].to_numpy()
        soc_floor = res_floor["SOC_opt"].to_numpy()
        # Counterfactual: without the floor the battery drains inside the window.
        self.assertLess(soc_free[window].min(), 0.6 - 0.1)
        self.assertEqual(res_floor["optim_status"].iloc[0], "Optimal")
        self.assertGreaterEqual(soc_floor[window].min(), 0.6 - 1e-4)
        # free after the window: the dear block right after it is served from the battery
        self.assertLess(soc_floor[24:30].min(), 0.6 - 0.05)
        # one cached problem for every tick, one cache key
        for _, opt_k, key_k, _ in runs:
            self.assertIs(opt_k, runs[0][1])
            self.assertEqual(key_k, runs[0][2])
        # none -> floor -> none -> floor: built like a fresh problem each time, and
        # the same plan
        self.assertEqual(fresh[0][3][0], False)
        self.assertEqual(fresh[1][3][0], True)
        for (res, _, _, shape), (res_fresh, _, _, shape_fresh) in zip(runs, fresh * 2, strict=True):
            self.assertEqual(shape, shape_fresh)
            np.testing.assert_allclose(res["P_batt"], res_fresh["P_batt"], atol=1e-6)
        np.testing.assert_array_equal(runs[2][0]["P_batt"], fresh[0][0]["P_batt"])

    async def test_mpc_soc_floor_tick_under_the_reserve_holds(self):
        """#1348 regression (the grounding repro): an MPC tick that starts at 0.3
        inside a 0.6 reserve. A hard floor on master's soc_target Parameter made this
        run infeasible; the soft floor holds the battery at 0.3 instead, with no
        charge at the dear start of the day and no extra solve."""
        tick = self._reserve_day_setup()
        floor = [0.6] * 14
        with fixture_clock():
            res_free, _, _ = await tick({"soc_init": 0.3})
            with self.assertLogs(logger, level="INFO") as logs:
                res, _, _ = await tick({"soc_init": 0.3, "soc_floor": floor})
        # Counterfactual: without the floor the battery is used in the dear steps 0-5.
        self.assertLess(res_free["SOC_opt"].to_numpy()[:6].min(), 0.3 - 0.05)
        self.assertEqual(res["optim_status"].iloc[0], "Optimal")
        soc = res["SOC_opt"].to_numpy()
        self.assertGreaterEqual(soc[:14].min(), 0.3 - 1e-4)
        # held, not climbed: no charging in the dear steps 0-5
        self.assertGreaterEqual(res["P_batt"].to_numpy()[:6].min(), -1e-6)
        self.assertTrue(any("held at soc_init" in line for line in logs.output), logs.output)
        self.assertFalse(any("stays under the soc_floor" in line for line in logs.output))

    async def test_mpc_cache_hit_with_capacity_charge_consideration_change(self):
        """Issue #540 follow-up: capacity_charge_consideration is
        runtime-only (never an optim_conf key, exactly like
        capacity_charge_window), so changing it between naive-mpc-optim
        calls must be a cache HIT (same Optimization instance reused, no
        rebuild). This also exercises the full runtime_params ->
        utils.treat_runtimeparams (passed_data) ->
        command_line.naive_mpc_optim -> Optimization.perform_naive_mpc_optim
        plumbing path end-to-end.
        """
        costfun = "profit"
        action = "naive-mpc-optim"

        runtimeparams = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200 + i * 10 for i in range(10)],
            "load_cost_forecast": [0.15 + i * 0.01 for i in range(10)],
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
            "capacity_charge_consideration": [1] * 10,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")

        params = copy.deepcopy(self.params)
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"
        params["optim_conf"]["capacity_cost_per_kw"] = 2.0
        params_json = orjson.dumps(params).decode("utf-8")

        stats_before = OptimizationCache.get_stats()
        self.assertFalse(stats_before["has_instance"])

        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        # Plumbing: capacity_charge_consideration must have reached passed_data.
        self.assertEqual(
            input_data_dict["params"]["passed_data"].get("capacity_charge_consideration"),
            [1] * 10,
        )

        stats_after_setup = OptimizationCache.get_stats()
        self.assertTrue(stats_after_setup["has_instance"])
        first_cache_key = stats_after_setup["cache_key"]

        opt_res1 = await naive_mpc_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res1, pd.DataFrame)

        # Second call: DIFFERENT capacity_charge_consideration - must still
        # be a cache HIT, since this is a runtime-only key, not optim_conf.
        runtimeparams2 = dict(runtimeparams)
        runtimeparams2["capacity_charge_consideration"] = [1, 0, 1, 1, 1, 0, 1, 1, 1, 1]
        runtimeparams_json2 = orjson.dumps(runtimeparams2).decode("utf-8")
        params["passed_data"] = runtimeparams2
        params_json2 = orjson.dumps(params).decode("utf-8")

        input_data_dict2 = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json2,
            runtimeparams_json2,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res2 = await naive_mpc_optim(input_data_dict2, logger, debug=True)
        self.assertIsInstance(opt_res2, pd.DataFrame)

        stats_after_second = OptimizationCache.get_stats()
        self.assertTrue(stats_after_second["has_instance"])
        self.assertEqual(
            stats_after_second["cache_key"],
            first_cache_key,
            msg="capacity_charge_consideration must be runtime-only: changing it "
            "must never change the optimization cache key",
        )

    async def test_mpc_multi_component_capacity_charge_end_to_end_and_cache_hit(self):
        """Issue #540 Part B: capacity_cost_per_kw as a K=2 list flows
        runtime_params -> treat_runtimeparams (passed_data) ->
        command_line.naive_mpc_optim -> perform_naive_mpc_optim end to end, the
        per-component list masks reach passed_data intact, and changing those
        masks between ticks is a cache HIT (they are runtime-only)."""
        costfun = "profit"
        action = "naive-mpc-optim"

        runtimeparams = {
            "pv_power_forecast": [0] * 10,
            "load_power_forecast": [200 + i * 10 for i in range(10)],
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
            "current_period_peak": [300.0, 500.0],
            "capacity_charge_window": [[1] * 10, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")

        params = copy.deepcopy(self.params)
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"
        params["optim_conf"]["capacity_cost_per_kw"] = [2.0, 3.0]
        params_json = orjson.dumps(params).decode("utf-8")

        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        pd_passed = input_data_dict["params"]["passed_data"]
        self.assertEqual(pd_passed.get("current_period_peak"), [300.0, 500.0])
        self.assertEqual(
            pd_passed.get("capacity_charge_window"),
            [[1] * 10, [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]],
        )
        first_cache_key = OptimizationCache.get_stats()["cache_key"]

        opt_res1 = await naive_mpc_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res1, pd.DataFrame)

        # Second tick: different per-component masks - must be a cache HIT.
        runtimeparams2 = dict(runtimeparams)
        runtimeparams2["current_period_peak"] = [900.0, 100.0]
        runtimeparams2["capacity_charge_window"] = [
            [0, 0, 1, 1, 1, 0, 0, 0, 0, 0],
            [1] * 10,
        ]
        params["passed_data"] = runtimeparams2
        input_data_dict2 = await set_input_data_dict(
            emhass_conf,
            costfun,
            orjson.dumps(params).decode("utf-8"),
            orjson.dumps(runtimeparams2).decode("utf-8"),
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res2 = await naive_mpc_optim(input_data_dict2, logger, debug=True)
        self.assertIsInstance(opt_res2, pd.DataFrame)
        self.assertEqual(
            OptimizationCache.get_stats()["cache_key"],
            first_cache_key,
            msg="per-component runtime masks must never change the cache key",
        )

    async def test_mpc_cache_hit_with_different_time_windows(self):
        """Test that changing start/end timesteps results in cache HIT (parameterized)."""
        costfun = "profit"
        action = "naive-mpc-optim"

        runtimeparams = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200] * 10,
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
            "operating_hours_of_each_deferrable_load": [2, 3],
            "start_timesteps_of_each_deferrable_load": [0, 0],
            "end_timesteps_of_each_deferrable_load": [10, 10],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")

        params = copy.deepcopy(self.params)
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"
        params_json = orjson.dumps(params).decode("utf-8")

        # First call
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res1 = await naive_mpc_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res1, pd.DataFrame)

        stats_after_first = OptimizationCache.get_stats()
        first_cache_key = stats_after_first["cache_key"]

        # Second call with different time windows (simulating MPC rolling horizon)
        runtimeparams2 = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200] * 10,
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
            "operating_hours_of_each_deferrable_load": [2, 3],
            "start_timesteps_of_each_deferrable_load": [2, 1],  # Changed!
            "end_timesteps_of_each_deferrable_load": [8, 9],  # Changed!
        }
        runtimeparams_json2 = orjson.dumps(runtimeparams2).decode("utf-8")
        params["passed_data"] = runtimeparams2
        params_json2 = orjson.dumps(params).decode("utf-8")

        input_data_dict2 = await set_input_data_dict(
            emhass_conf,
            costfun,
            params_json2,
            runtimeparams_json2,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res2 = await naive_mpc_optim(input_data_dict2, logger, debug=True)
        self.assertIsInstance(opt_res2, pd.DataFrame)

        stats_after_second = OptimizationCache.get_stats()
        # Cache key should be the same (time windows are parameterized, not in key)
        self.assertEqual(stats_after_second["cache_key"], first_cache_key)

    async def test_mpc_cache_miss_on_structural_change(self):
        """Test that changing structural config (e.g., costfun) causes cache MISS."""
        action = "naive-mpc-optim"

        runtimeparams = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200] * 10,
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")

        params = copy.deepcopy(self.params)
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"
        params_json = orjson.dumps(params).decode("utf-8")

        # First call with costfun="profit"
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            "profit",
            params_json,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res1 = await naive_mpc_optim(input_data_dict, logger, debug=True)
        self.assertIsInstance(opt_res1, pd.DataFrame)

        stats_after_first = OptimizationCache.get_stats()
        first_cache_key = stats_after_first["cache_key"]

        # Second call with costfun="cost" - should cause cache miss
        # Note: costfun from optim_conf takes precedence, so we must update it in params
        params2 = copy.deepcopy(self.params)
        params2["passed_data"] = runtimeparams
        params2["optim_conf"]["weather_forecast_method"] = "list"
        params2["optim_conf"]["load_forecast_method"] = "list"
        params2["optim_conf"]["load_cost_forecast_method"] = "list"
        params2["optim_conf"]["production_price_forecast_method"] = "list"
        params2["optim_conf"]["costfun"] = "cost"  # This is what changes the costfun
        params_json2 = orjson.dumps(params2).decode("utf-8")

        input_data_dict2 = await set_input_data_dict(
            emhass_conf,
            "cost",
            params_json2,
            runtimeparams_json,
            action,
            logger,
            get_data_from_file=True,
        )
        opt_res2 = await naive_mpc_optim(input_data_dict2, logger, debug=True)
        self.assertIsInstance(opt_res2, pd.DataFrame)

        stats_after_second = OptimizationCache.get_stats()
        # Cache key should be different (costfun changed)
        self.assertNotEqual(stats_after_second["cache_key"], first_cache_key)

    async def test_mpc_multiple_iterations_simulate_rolling_horizon(self):
        """Simulate multiple MPC iterations as in real rolling-horizon operation."""
        costfun = "profit"
        action = "naive-mpc-optim"

        params = copy.deepcopy(self.params)
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"

        # Simulate 4 MPC iterations with shifting time windows
        cache_keys = []
        for iteration in range(4):
            runtimeparams = {
                "pv_power_forecast": [100 * (i + 1 + iteration) for i in range(10)],
                "load_power_forecast": [200 + iteration * 5] * 10,
                "load_cost_forecast": [0.15 + iteration * 0.01] * 10,
                "prod_price_forecast": [0.05] * 10,
                "prediction_horizon": 10,
                "soc_init": 0.5 + iteration * 0.05,
                "soc_final": 0.5,
                "operating_hours_of_each_deferrable_load": [2, 3],
                # Simulate rolling horizon: windows shift each iteration
                "start_timesteps_of_each_deferrable_load": [iteration, iteration],
                "end_timesteps_of_each_deferrable_load": [10, 10],
            }
            runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
            params["passed_data"] = runtimeparams
            params_json = orjson.dumps(params).decode("utf-8")

            input_data_dict = await set_input_data_dict(
                emhass_conf,
                costfun,
                params_json,
                runtimeparams_json,
                action,
                logger,
                get_data_from_file=True,
            )
            opt_res = await naive_mpc_optim(input_data_dict, logger, debug=True)
            self.assertIsInstance(opt_res, pd.DataFrame)
            self.assertEqual(len(opt_res), 10)

            stats = OptimizationCache.get_stats()
            cache_keys.append(stats["cache_key"])

        # All iterations should have the same cache key (cache was reused)
        self.assertTrue(all(key == cache_keys[0] for key in cache_keys))

    async def test_thermal_start_temperature_constraint_updates_on_cache_hit(self):
        """Verify that thermal start_temperature constraint value actually changes on cache hit.

        This test ensures that:
        1. The CVXPY constraint predicted_temp[0] == start_temperature uses a cp.Parameter
        2. On cache hit, updating start_temperature actually changes the constraint result
        3. The optimization result reflects the new start_temperature, not the old baked-in value

        This catches the bug where start_temperature was a raw float baked into constraints
        at problem build time, causing cache hits to use stale temperature values.
        """
        from emhass.optimization import Optimization

        # Create minimal configs for a thermal load optimization
        retrieve_hass_conf = {
            "optimization_time_step": pd.Timedelta(minutes=30),
            "time_zone": "UTC",
            "sensor_power_photovoltaics": "pv",
            "sensor_power_load_no_var_loads": "load",
        }

        plant_conf = {
            "pv_module_model": None,
            "pv_inverter_model": None,
            "surface_tilt": 30,
            "surface_azimuth": 180,
            "modules_per_string": 10,
            "strings_per_inverter": 1,
            "inverter_is_hybrid": False,
            "compute_curtailment": False,
            "set_use_battery": False,
            "battery_dynamic_max": 1.0,
            "battery_dynamic_min": -1.0,
            "battery_discharge_power_max": 1000,
            "battery_charge_power_max": 1000,
            "battery_nominal_energy_capacity": 5000,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_discharge_efficiency": 0.95,
            "battery_charge_efficiency": 0.95,
        }

        n_timesteps = 48
        initial_start_temp = 22.0
        updated_start_temp = 18.5

        optim_conf = {
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [2000],
            "operating_hours_of_each_deferrable_load": [8],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [n_timesteps],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [0],
            "set_use_battery": False,
            "set_total_pv_sell": False,
            "delta_forecast_daily": 1,
            "def_load_config": [
                {
                    "thermal_config": {
                        "start_temperature": initial_start_temp,
                        "cooling_constant": 0.1,
                        "heating_rate": 2.0,
                        "overshoot_temperature": None,
                        "desired_temperatures": [],
                        "min_temperatures": [19.0] * n_timesteps,
                        "max_temperatures": [25.0] * n_timesteps,
                        "sense": "heat",
                        "thermal_inertia": 0.0,
                    }
                }
            ],
        }

        # Create test data
        start = pd.Timestamp.now(tz="UTC")
        idx = pd.date_range(start=start, periods=n_timesteps, freq="30min", tz="UTC")
        data_opt = pd.DataFrame(
            {
                "outdoor_temperature_forecast": [10.0] * n_timesteps,
                "pv_forecast": [500.0] * n_timesteps,
                "load_forecast": [1000.0] * n_timesteps,
            },
            index=idx,
        )
        p_pv = np.array([500.0] * n_timesteps)
        p_load = np.array([1000.0] * n_timesteps)
        unit_load_cost = np.array([0.15] * n_timesteps)
        unit_prod_price = np.array([0.05] * n_timesteps)

        # Create Optimization object
        opt = Optimization(
            retrieve_hass_conf=retrieve_hass_conf,
            optim_conf=optim_conf,
            plant_conf=plant_conf,
            var_load_cost="unit_load_cost",
            var_prod_price="unit_prod_price",
            costfun="profit",
            emhass_conf=emhass_conf,
            logger=logger,
        )

        # First optimization with initial_start_temp
        opt.perform_optimization(
            data_opt=data_opt,
            p_pv=p_pv,
            p_load=p_load,
            unit_load_cost=unit_load_cost,
            unit_prod_price=unit_prod_price,
        )

        self.assertEqual(opt.optim_status, "Optimal")
        temp_var_1 = opt.predicted_temps.get(0)
        self.assertIsNotNone(temp_var_1)
        # Capture the actual value (not just the Variable reference, which gets overwritten)
        first_temp_value = float(temp_var_1.value[0])
        self.assertAlmostEqual(
            first_temp_value,
            initial_start_temp,
            places=2,
            msg=f"First call: predicted_temp[0] should be {initial_start_temp}",
        )

        # Simulate cache hit: update optim_conf and call update_thermal_start_temps
        # This is what command_line.py does on cache hit
        opt.optim_conf["def_load_config"][0]["thermal_config"]["start_temperature"] = (
            updated_start_temp
        )
        optim_conf_updated = copy.deepcopy(optim_conf)
        optim_conf_updated["def_load_config"][0]["thermal_config"]["start_temperature"] = (
            updated_start_temp
        )
        opt.update_thermal_start_temps(optim_conf_updated)

        # Second optimization (reuses cached problem structure)
        opt.perform_optimization(
            data_opt=data_opt,
            p_pv=p_pv,
            p_load=p_load,
            unit_load_cost=unit_load_cost,
            unit_prod_price=unit_prod_price,
        )

        self.assertEqual(opt.optim_status, "Optimal")
        temp_var_2 = opt.predicted_temps.get(0)
        self.assertIsNotNone(temp_var_2)
        second_temp_value = float(temp_var_2.value[0])
        self.assertAlmostEqual(
            second_temp_value,
            updated_start_temp,
            places=2,
            msg=f"Second call (cache hit): predicted_temp[0] should be {updated_start_temp}, "
            f"not the old baked-in value {initial_start_temp}",
        )

        # Verify the constraint actually changed (not just a coincidence)
        self.assertNotAlmostEqual(
            first_temp_value,
            second_temp_value,
            places=1,
            msg="The two optimization results should have different starting temperatures",
        )

    async def test_thermal_outdoor_temp_updates_on_cache_hit(self):
        """Verify that outdoor_temp forecast updates affect thermal dynamics on cache hit.

        This test ensures that changing weather forecasts between MPC iterations
        actually affects the thermal model behavior, not using stale baked-in values.
        """
        from emhass.optimization import Optimization

        retrieve_hass_conf = {
            "optimization_time_step": pd.Timedelta(minutes=30),
            "time_zone": "UTC",
            "sensor_power_photovoltaics": "pv",
            "sensor_power_load_no_var_loads": "load",
        }

        plant_conf = {
            "pv_module_model": None,
            "pv_inverter_model": None,
            "surface_tilt": 30,
            "surface_azimuth": 180,
            "modules_per_string": 10,
            "strings_per_inverter": 1,
            "inverter_is_hybrid": False,
            "compute_curtailment": False,
            "set_use_battery": False,
            "battery_dynamic_max": 1.0,
            "battery_dynamic_min": -1.0,
            "battery_discharge_power_max": 1000,
            "battery_charge_power_max": 1000,
            "battery_nominal_energy_capacity": 5000,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_discharge_efficiency": 0.95,
            "battery_charge_efficiency": 0.95,
        }

        n_timesteps = 10

        optim_conf = {
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [2000],
            "operating_hours_of_each_deferrable_load": [4],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [n_timesteps],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [0],
            "set_use_battery": False,
            "set_total_pv_sell": False,
            "delta_forecast_daily": 1,
            "def_load_config": [
                {
                    "thermal_config": {
                        "start_temperature": 20.0,
                        "cooling_constant": 0.1,
                        "heating_rate": 2.0,
                        "min_temperatures": [18.0] * n_timesteps,
                        "max_temperatures": [25.0] * n_timesteps,
                        "sense": "heat",
                        "thermal_inertia": 0.0,
                    }
                }
            ],
        }

        # Create Optimization object
        opt = Optimization(
            retrieve_hass_conf=retrieve_hass_conf,
            optim_conf=optim_conf,
            plant_conf=plant_conf,
            var_load_cost="unit_load_cost",
            var_prod_price="unit_prod_price",
            costfun="profit",
            emhass_conf=emhass_conf,
            logger=logger,
        )

        p_pv = np.array([500.0] * n_timesteps)
        p_load = np.array([1000.0] * n_timesteps)
        unit_load_cost = np.array([0.15] * n_timesteps)
        unit_prod_price = np.array([0.05] * n_timesteps)

        # First call with cold outdoor temp (10°C) - more heating needed
        start1 = pd.Timestamp.now(tz="UTC")
        idx1 = pd.date_range(start=start1, periods=n_timesteps, freq="30min", tz="UTC")
        data_opt_cold = pd.DataFrame(
            {"outdoor_temperature_forecast": [10.0] * n_timesteps},
            index=idx1,
        )

        opt.perform_optimization(
            data_opt=data_opt_cold,
            p_pv=p_pv,
            p_load=p_load,
            unit_load_cost=unit_load_cost,
            unit_prod_price=unit_prod_price,
        )

        # Capture outdoor_temp parameter value after first call
        outdoor_temp_param_first = opt.param_thermal[0]["outdoor_temp"].value.copy()

        # Second call with warm outdoor temp (25°C) - less heating needed
        data_opt_warm = pd.DataFrame(
            {"outdoor_temperature_forecast": [25.0] * n_timesteps},
            index=idx1,
        )

        opt.perform_optimization(
            data_opt=data_opt_warm,
            p_pv=p_pv,
            p_load=p_load,
            unit_load_cost=unit_load_cost,
            unit_prod_price=unit_prod_price,
        )

        # Capture outdoor_temp parameter value after second call
        outdoor_temp_param_second = opt.param_thermal[0]["outdoor_temp"].value.copy()

        # Verify the outdoor_temp parameter was updated
        self.assertAlmostEqual(outdoor_temp_param_first[0], 10.0, places=1)
        self.assertAlmostEqual(outdoor_temp_param_second[0], 25.0, places=1)
        self.assertNotAlmostEqual(
            outdoor_temp_param_first[0],
            outdoor_temp_param_second[0],
            places=1,
            msg="Outdoor temp parameter should update between calls",
        )

    async def test_thermal_battery_params_update_on_cache_hit(self):
        """Verify thermal_battery derived parameters update correctly on cache hit.

        Tests that heating_demand, thermal_losses, and heatpump_cops are recomputed
        when outdoor_temp or indoor_target_temperature changes.
        """
        from emhass.optimization import Optimization

        retrieve_hass_conf = {
            "optimization_time_step": pd.Timedelta(minutes=30),
            "time_zone": "UTC",
            "sensor_power_photovoltaics": "pv",
            "sensor_power_load_no_var_loads": "load",
        }

        plant_conf = {
            "pv_module_model": None,
            "pv_inverter_model": None,
            "surface_tilt": 30,
            "surface_azimuth": 180,
            "modules_per_string": 10,
            "strings_per_inverter": 1,
            "inverter_is_hybrid": False,
            "compute_curtailment": False,
            "set_use_battery": False,
            "battery_dynamic_max": 1.0,
            "battery_dynamic_min": -1.0,
            "battery_discharge_power_max": 1000,
            "battery_charge_power_max": 1000,
            "battery_nominal_energy_capacity": 5000,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_discharge_efficiency": 0.95,
            "battery_charge_efficiency": 0.95,
        }

        n_timesteps = 10

        optim_conf = {
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [3000],
            "operating_hours_of_each_deferrable_load": [4],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [n_timesteps],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [0],
            "set_use_battery": False,
            "set_total_pv_sell": False,
            "delta_forecast_daily": 1,
            "def_load_config": [
                {
                    "thermal_battery": {
                        "start_temperature": 22.0,
                        "indoor_target_temperature": 22.0,
                        "volume": 8,
                        "u_value": 0.231,
                        "envelope_area": 314.0,
                        "ventilation_rate": 0.41,
                        "heated_volume": 356.0,
                        "carnot_efficiency": 0.39,
                        "supply_temperature": 30.0,
                        "min_temperatures": [21.0] * n_timesteps,
                        "max_temperatures": [24.0] * n_timesteps,
                    }
                }
            ],
        }

        opt = Optimization(
            retrieve_hass_conf=retrieve_hass_conf,
            optim_conf=optim_conf,
            plant_conf=plant_conf,
            var_load_cost="unit_load_cost",
            var_prod_price="unit_prod_price",
            costfun="profit",
            emhass_conf=emhass_conf,
            logger=logger,
        )

        p_pv = np.array([500.0] * n_timesteps)
        p_load = np.array([1000.0] * n_timesteps)
        unit_load_cost = np.array([0.15] * n_timesteps)
        unit_prod_price = np.array([0.05] * n_timesteps)

        start1 = pd.Timestamp.now(tz="UTC")
        idx1 = pd.date_range(start=start1, periods=n_timesteps, freq="30min", tz="UTC")

        # First call with cold outdoor temp (0°C)
        data_opt_cold = pd.DataFrame(
            {"outdoor_temperature_forecast": [0.0] * n_timesteps},
            index=idx1,
        )

        opt.perform_optimization(
            data_opt=data_opt_cold,
            p_pv=p_pv,
            p_load=p_load,
            unit_load_cost=unit_load_cost,
            unit_prod_price=unit_prod_price,
        )

        # Capture derived parameter values after first call
        cops_first = opt.param_thermal[0]["heatpump_cops"].value.copy()
        heating_demand_first = opt.param_thermal[0]["heating_demand"].value.copy()

        # Second call with warm outdoor temp (15°C)
        data_opt_warm = pd.DataFrame(
            {"outdoor_temperature_forecast": [15.0] * n_timesteps},
            index=idx1,
        )

        opt.perform_optimization(
            data_opt=data_opt_warm,
            p_pv=p_pv,
            p_load=p_load,
            unit_load_cost=unit_load_cost,
            unit_prod_price=unit_prod_price,
        )

        # Capture derived parameter values after second call
        cops_second = opt.param_thermal[0]["heatpump_cops"].value.copy()
        heating_demand_second = opt.param_thermal[0]["heating_demand"].value.copy()

        # Verify COPs changed (warmer outdoor = higher COP)
        self.assertGreater(
            cops_second[0],
            cops_first[0],
            "Heatpump COP should be higher with warmer outdoor temp",
        )

        # Verify heating demand changed (warmer outdoor = lower heating demand)
        self.assertLess(
            heating_demand_second[0],
            heating_demand_first[0],
            "Heating demand should be lower with warmer outdoor temp",
        )

    async def test_thermal_min_max_temps_update_on_cache_hit(self):
        """Verify min/max temperature constraints update on cache hit.

        Tests that changing min_temperatures/max_temperatures in config
        actually affects the optimization constraints.
        """
        from emhass.optimization import Optimization

        retrieve_hass_conf = {
            "optimization_time_step": pd.Timedelta(minutes=30),
            "time_zone": "UTC",
            "sensor_power_photovoltaics": "pv",
            "sensor_power_load_no_var_loads": "load",
        }

        plant_conf = {
            "pv_module_model": None,
            "pv_inverter_model": None,
            "surface_tilt": 30,
            "surface_azimuth": 180,
            "modules_per_string": 10,
            "strings_per_inverter": 1,
            "inverter_is_hybrid": False,
            "compute_curtailment": False,
            "set_use_battery": False,
            "battery_dynamic_max": 1.0,
            "battery_dynamic_min": -1.0,
            "battery_discharge_power_max": 1000,
            "battery_charge_power_max": 1000,
            "battery_nominal_energy_capacity": 5000,
            "battery_minimum_state_of_charge": 0.1,
            "battery_maximum_state_of_charge": 0.9,
            "battery_discharge_efficiency": 0.95,
            "battery_charge_efficiency": 0.95,
        }

        n_timesteps = 10
        initial_min_temp = 18.0
        updated_min_temp = 22.0

        optim_conf = {
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [2000],
            "operating_hours_of_each_deferrable_load": [4],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [n_timesteps],
            "treat_deferrable_load_as_semi_cont": [False],
            "set_deferrable_load_single_constant": [False],
            "set_deferrable_startup_penalty": [0],
            "set_use_battery": False,
            "set_total_pv_sell": False,
            "delta_forecast_daily": 1,
            "def_load_config": [
                {
                    "thermal_config": {
                        "start_temperature": 20.0,
                        "cooling_constant": 0.1,
                        "heating_rate": 2.0,
                        "min_temperatures": [initial_min_temp] * n_timesteps,
                        "max_temperatures": [26.0] * n_timesteps,
                        "sense": "heat",
                        "thermal_inertia": 0.0,
                    }
                }
            ],
        }

        opt = Optimization(
            retrieve_hass_conf=retrieve_hass_conf,
            optim_conf=optim_conf,
            plant_conf=plant_conf,
            var_load_cost="unit_load_cost",
            var_prod_price="unit_prod_price",
            costfun="profit",
            emhass_conf=emhass_conf,
            logger=logger,
        )

        p_pv = np.array([500.0] * n_timesteps)
        p_load = np.array([1000.0] * n_timesteps)
        unit_load_cost = np.array([0.15] * n_timesteps)
        unit_prod_price = np.array([0.05] * n_timesteps)

        start1 = pd.Timestamp.now(tz="UTC")
        idx1 = pd.date_range(start=start1, periods=n_timesteps, freq="30min", tz="UTC")
        data_opt = pd.DataFrame(
            {"outdoor_temperature_forecast": [10.0] * n_timesteps},
            index=idx1,
        )

        # First call with initial min_temp
        opt.perform_optimization(
            data_opt=data_opt,
            p_pv=p_pv,
            p_load=p_load,
            unit_load_cost=unit_load_cost,
            unit_prod_price=unit_prod_price,
        )

        min_temps_first = opt.param_thermal[0]["min_temps"].value.copy()

        # Update min_temperatures in config and call update_thermal_params
        opt.optim_conf["def_load_config"][0]["thermal_config"]["min_temperatures"] = [
            updated_min_temp
        ] * n_timesteps
        opt.update_thermal_params(opt.optim_conf, data_opt, p_load)

        min_temps_second = opt.param_thermal[0]["min_temps"].value.copy()

        # Verify min_temps parameter was updated
        self.assertAlmostEqual(min_temps_first[1], initial_min_temp, places=1)
        self.assertAlmostEqual(min_temps_second[1], updated_min_temp, places=1)

    async def test_mpc_cache_plant_conf_updates(self):
        """
        Verify that structural plant_conf changes trigger a cache miss,
        and non-structural plant_conf changes update correctly on a hit.
        """
        costfun = "profit"
        action = "naive-mpc-optim"  # Switched to MPC to use shorter prediction horizon
        # Set up the base runtime parameters with lists to bypass PVLib/pickles
        base_runtimeparams = {
            "pv_power_forecast": [100] * 10,
            "load_power_forecast": [200] * 10,
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
        }
        # Base run
        runtimeparams_1 = base_runtimeparams.copy()
        runtimeparams_1.update(
            {"battery_target_state_of_charge": 0.5, "battery_minimum_state_of_charge": 0.2}
        )
        params_1 = copy.deepcopy(self.params)
        params_1["passed_data"] = runtimeparams_1
        # Explicitly bypass forecast downloads/computations
        params_1["optim_conf"]["weather_forecast_method"] = "list"
        params_1["optim_conf"]["load_forecast_method"] = "list"
        params_1["optim_conf"]["load_cost_forecast_method"] = "list"
        params_1["optim_conf"]["production_price_forecast_method"] = "list"

        input_data_1 = await set_input_data_dict(
            emhass_conf,
            costfun,
            orjson.dumps(params_1).decode("utf-8"),
            orjson.dumps(runtimeparams_1).decode("utf-8"),
            action,
            logger,
            get_data_from_file=True,
        )
        opt_1 = input_data_1["opt"]
        # Cache Hit: Change target SOC (Should NOT trigger miss, but SHOULD update plant_conf)
        runtimeparams_2 = base_runtimeparams.copy()
        runtimeparams_2.update(
            {"battery_target_state_of_charge": 0.8, "battery_minimum_state_of_charge": 0.2}
        )
        params_2 = copy.deepcopy(params_1)
        params_2["passed_data"] = runtimeparams_2
        input_data_2 = await set_input_data_dict(
            emhass_conf,
            costfun,
            orjson.dumps(params_2).decode("utf-8"),
            orjson.dumps(runtimeparams_2).decode("utf-8"),
            action,
            logger,
            get_data_from_file=True,
        )
        opt_2 = input_data_2["opt"]
        self.assertIs(opt_1, opt_2, "Target SOC change should result in Cache Hit")
        self.assertEqual(
            opt_2.plant_conf["battery_target_state_of_charge"],
            0.8,
            "Stale plant_conf on cache hit!",
        )
        # Cache Miss: Change Minimum SOC limit (Must rebuild CVXPY constraint)
        runtimeparams_3 = base_runtimeparams.copy()
        runtimeparams_3.update(
            {"battery_target_state_of_charge": 0.8, "battery_minimum_state_of_charge": 0.4}
        )
        params_3 = copy.deepcopy(params_1)
        params_3["passed_data"] = runtimeparams_3
        input_data_3 = await set_input_data_dict(
            emhass_conf,
            costfun,
            orjson.dumps(params_3).decode("utf-8"),
            orjson.dumps(runtimeparams_3).decode("utf-8"),
            action,
            logger,
            get_data_from_file=True,
        )
        opt_3 = input_data_3["opt"]
        self.assertIsNot(
            opt_2, opt_3, "Min SOC change must trigger Cache Miss to rebuild constraints"
        )

    async def test_cache_miss_on_battery_dynamic_change(self):
        """Test that changing set_battery_dynamic causes cache MISS."""
        base_rt = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200] * 10,
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
        }

        opt_1 = (await self._run_set_input(base_rt))["opt"]
        opt_2 = (await self._run_set_input({**base_rt, "set_battery_dynamic": True}))["opt"]

        self.assertIsNot(opt_1, opt_2, "set_battery_dynamic change must cause cache MISS")

    async def test_cache_miss_on_weight_battery_change(self):
        """Test that changing weight_battery_discharge causes cache MISS."""
        base_rt = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200] * 10,
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
        }

        opt_1 = (await self._run_set_input(base_rt))["opt"]
        opt_2 = (await self._run_set_input({**base_rt, "weight_battery_discharge": 2.0}))["opt"]

        self.assertIsNot(opt_1, opt_2, "weight_battery_discharge change must cause cache MISS")

    async def test_cache_miss_on_grid_policy_change(self):
        """Test that changing set_nocharge_from_grid causes cache MISS."""
        base_rt = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200] * 10,
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
        }

        opt_1 = (await self._run_set_input(base_rt))["opt"]
        opt_2 = (await self._run_set_input({**base_rt, "set_nocharge_from_grid": True}))["opt"]

        self.assertIsNot(opt_1, opt_2, "set_nocharge_from_grid change must cause cache MISS")

    async def test_def_current_state_updates_on_cache_hit(self):
        """Test that def_current_state is updated via CVXPY Parameters on cache hit."""
        base_rt = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200] * 10,
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
            "def_current_state": [False, False],
        }

        # First call
        input_data_dict = await self._run_set_input(base_rt)
        opt_1 = input_data_dict["opt"]
        await naive_mpc_optim(input_data_dict, logger, debug=True)

        # Second call with def_current_state changed (should be cache HIT)
        input_data_dict2 = await self._run_set_input(
            {**base_rt, "def_current_state": [True, False]}
        )
        opt_2 = input_data_dict2["opt"]

        # Should be cache HIT (same object)
        self.assertIs(opt_1, opt_2, "def_current_state change should NOT cause cache MISS")

        # Run optimization to trigger parameter update in perform_optimization
        await naive_mpc_optim(input_data_dict2, logger, debug=True)

        # Verify the CVXPY parameter was updated
        self.assertEqual(opt_2.param_def_current_state[0].value, 1.0)
        self.assertEqual(opt_2.param_def_current_state[1].value, 0.0)

    async def test_sequence_load_running_state_change_rebuilds(self):
        """Issue #1221: a sequence load reads def_current_state and
        def_current_operating_timesteps when the problem is built, so a change
        must cause a cache MISS and the resumed load must run only the
        remaining steps of its sequence, as it does without a cached object."""
        base_rt = {
            "pv_power_forecast": [0] * 10,
            "load_power_forecast": [500] * 10,
            "load_cost_forecast": [1.0] * 5 + [0.01] * 5,
            "prod_price_forecast": [0.0] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
            "number_of_deferrable_loads": 1,
            "nominal_power_of_deferrable_loads": [[1000, 2000, 500]],
            "operating_hours_of_each_deferrable_load": [0],
            "start_timesteps_of_each_deferrable_load": [0],
            "end_timesteps_of_each_deferrable_load": [0],
            "def_current_state": [False],
            "def_current_operating_timesteps": [0],
        }

        input_data_dict = await self._run_set_input(base_rt)
        opt_1 = input_data_dict["opt"]
        await naive_mpc_optim(input_data_dict, logger, debug=True)

        input_data_dict2 = await self._run_set_input(
            {**base_rt, "def_current_state": [True], "def_current_operating_timesteps": [1]}
        )
        opt_2 = input_data_dict2["opt"]
        self.assertIsNot(opt_1, opt_2, "sequence load running state change must cause cache MISS")

        opt_res = await naive_mpc_optim(input_data_dict2, logger, debug=True)
        p_def = opt_res["P_deferrable0"].to_numpy()
        np.testing.assert_allclose(p_def[:2], [2000, 500], atol=1e-6)
        np.testing.assert_allclose(p_def[2:], 0, atol=1e-6)

    async def test_cache_hit_on_battery_power_limit_change(self):
        """Test that changing battery_discharge_power_max keeps cache HIT.

        Both battery power limits live in plant_runtime_keys and are wired
        through to cp.Parameters whose .value is updated per solve, so a
        change shouldn't invalidate the cached Optimization instance.
        """
        base_rt = {
            "pv_power_forecast": [100 * (i + 1) for i in range(10)],
            "load_power_forecast": [200] * 10,
            "load_cost_forecast": [0.15] * 10,
            "prod_price_forecast": [0.05] * 10,
            "prediction_horizon": 10,
            "soc_init": 0.5,
            "soc_final": 0.5,
        }

        opt_1 = (await self._run_set_input(base_rt))["opt"]
        opt_2 = (await self._run_set_input({**base_rt, "battery_discharge_power_max": 9999}))["opt"]

        self.assertIs(opt_1, opt_2, "battery_discharge_power_max change must keep cache HIT")
        # And the new value has been propagated to the CVXPY Parameter.
        # #610: param_battery_discharge_power_max is now a per-battery list
        # (index 0 at number_of_batteries==1, uniformly indexed like every
        # other per-battery Parameter/Variable in optimization.py).
        self.assertAlmostEqual(float(opt_2.param_battery_discharge_power_max[0].value), 9999.0)


class _StopContinualPublish(BaseException):
    """Raised by the patched asyncio.sleep to end the continual_publish loop after one sleep."""


class TestContinualPublishSleep(unittest.IsolatedAsyncioTestCase):
    """continual_publish sleeps until the next boundary of the configured period."""

    async def _first_sleep(self, period: pd.Timedelta, now_ts: float) -> float:
        """Return the duration of the first sleep when the wall clock reads now_ts."""
        input_data_dict = {
            "retrieve_hass_conf": {"optimization_time_step": period, "time_zone": UTC}
        }
        fixed_now = datetime.fromtimestamp(now_ts, UTC)
        sleep_mock = AsyncMock(side_effect=_StopContinualPublish)
        with patch("emhass.command_line.asyncio.sleep", sleep_mock):
            with patch("emhass.command_line.datetime") as mock_datetime:
                mock_datetime.now.return_value = fixed_now
                with self.assertRaises(_StopContinualPublish):
                    await continual_publish(
                        input_data_dict, pathlib.Path("/mock/entities"), MagicMock()
                    )
        return sleep_mock.call_args.args[0]

    async def test_one_minute_period_sleeps_to_next_minute(self):
        """A 60 s period keeps the existing behaviour: sleep to the next full minute."""
        midnight = datetime(2026, 1, 1, tzinfo=UTC).timestamp()
        sleep = await self._first_sleep(pd.Timedelta(minutes=1), midnight + 15.5)
        self.assertAlmostEqual(sleep, 44.5)

    async def test_thirty_minute_period_sleeps_to_next_half_hour(self):
        """A 1800 s period sleeps to the next 30-minute boundary, not every 60 s."""
        midnight = datetime(2026, 1, 1, tzinfo=UTC).timestamp()
        sleep = await self._first_sleep(pd.Timedelta(minutes=30), midnight + 600)
        self.assertAlmostEqual(sleep, 1200.0)
        sleep = await self._first_sleep(pd.Timedelta(minutes=30), midnight + 1799.5)
        self.assertAlmostEqual(sleep, 0.5)


class TestWeatherCsvShorterThanGrid(unittest.IsolatedAsyncioTestCase):
    """A weather CSV shorter than the forecast grid stops the cycle cleanly (#1249)."""

    CSV_ROWS_SHIPPED = 48  # data/data_weather_forecast.csv

    async def _inputs(self, action, rows, now):
        """set_input_data_dict on a temporary copy of data/ whose weather CSV has ``rows`` rows."""
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        params["optim_conf"]["weather_forecast_method"] = "csv"
        runtimeparams = {"prediction_horizon": 48} if action == "naive-mpc-optim" else None
        if runtimeparams:
            params["passed_data"] = runtimeparams
        with tempfile.TemporaryDirectory() as tmp:
            data = pathlib.Path(tmp) / "data"
            shutil.copytree(emhass_conf["data_path"], data)
            csv = data / "data_weather_forecast.csv"
            lines = csv.read_text().splitlines()
            lines = (lines * (rows // len(lines) + 1))[:rows]
            csv.write_text("".join(line + "\n" for line in lines))
            with time_machine.travel(now, tick=False):
                return await set_input_data_dict(
                    {**emhass_conf, "data_path": data},
                    "profit",
                    orjson.dumps(params).decode("utf-8"),
                    orjson.dumps(runtimeparams).decode("utf-8") if runtimeparams else None,
                    action,
                    logger,
                    get_data_from_file=True,
                )

    async def test_short_weather_csv_stops_the_cycle_before_the_solver(self):
        for action in ("dayahead-optim", "naive-mpc-optim"):
            with self.subTest(action=action):
                with self.assertLogs(logger, level="ERROR") as logs:
                    result = await self._inputs(action, 24, FIXTURE_NOW)
                self.assertFalse(result)
                self.assertTrue(any("24 rows for 48 forecast steps" in m for m in logs.output))

    async def test_weather_csv_that_covers_the_grid_builds_the_inputs(self):
        for action in ("dayahead-optim", "naive-mpc-optim"):
            for rows in (48, 60):  # exactly the grid, and a longer file
                with self.subTest(action=action, rows=rows):
                    result = await self._inputs(action, rows, FIXTURE_NOW)
                    self.assertTrue(result)
                    self.assertEqual(len(result["df_input_data_dayahead"]), 48)

    async def test_weather_forecast_cache_treats_none_and_false_as_failure(self):
        """The same predicate as the two optimisation actions: None and False are rejections."""
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        params["optim_conf"]["weather_forecast_method"] = "open-meteo"
        params_json = orjson.dumps(params).decode("utf-8")
        for forecast, expected in (
            (None, False),
            (False, False),
            (pd.DataFrame({"yhat": [1.0]}), True),
        ):
            with self.subTest(forecast=type(forecast).__name__):
                with (
                    fixture_clock(),
                    patch.object(
                        Forecast, "get_weather_forecast", AsyncMock(return_value=forecast)
                    ),
                ):
                    result = await weather_forecast_cache(emhass_conf, params_json, "{}", logger)
                self.assertIs(result, expected)

    async def test_weather_forecast_cache_fails_when_solar_forecast_answers_with_an_error(self):
        """forecast.solar returns False for an HTTP error (it does not raise), and that is a failure."""
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        params["optim_conf"]["weather_forecast_method"] = "solar.forecast"
        params_json = orjson.dumps(params).decode("utf-8")
        # a private data folder: a weather cache left in the repository's would be served instead
        with tempfile.TemporaryDirectory() as tmp:
            data = pathlib.Path(tmp) / "data"
            shutil.copytree(emhass_conf["data_path"], data, ignore=shutil.ignore_patterns("*.pkl"))
            async with HttpTestServer(https=("api.forecast.solar",)) as server:
                # A JSON body, so only the status tells this apart from a good reply
                server.get(
                    re.compile(r"https://api\.forecast\.solar/estimate/.*"),
                    status=429,
                    payload={"message": "rate limited"},
                )
                with fixture_clock(), server.intercept(forecast_module):
                    result = await weather_forecast_cache(
                        {**emhass_conf, "data_path": data}, params_json, "{}", logger
                    )
        self.assertIs(result, False)
        # an HTTP error is not retried, unlike a transport failure
        self.assertEqual(len(server.requests), 1)

    async def test_weather_forecast_cache_does_not_hide_a_raised_provider_failure(self):
        """A failure the provider raises is not turned into the False result."""
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        params["optim_conf"]["weather_forecast_method"] = "open-meteo"
        params_json = orjson.dumps(params).decode("utf-8")
        with (
            fixture_clock(),
            patch.object(
                Forecast,
                "get_weather_forecast",
                AsyncMock(side_effect=aiohttp.ClientConnectionError("down")),
            ),
            self.assertRaises(aiohttp.ClientConnectionError),
        ):
            await weather_forecast_cache(emhass_conf, params_json, "{}", logger)

    async def test_weather_forecast_cache_has_nothing_to_cache_for_csv(self):
        """csv is a successful no-op: the file is never read and no forecast is built."""
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        params["optim_conf"]["weather_forecast_method"] = "csv"
        with (
            fixture_clock(),
            patch.object(Forecast, "get_weather_forecast", AsyncMock()) as get_forecast,
            patch.object(Forecast, "__init__", side_effect=AssertionError("no Forecast")),
        ):
            result = await weather_forecast_cache(
                emhass_conf, orjson.dumps(params).decode("utf-8"), "{}", logger
            )
        self.assertIs(result, True)
        get_forecast.assert_not_awaited()

    async def test_weather_forecast_cache_still_runs_for_a_runtime_pv_list(self):
        """A runtime PV list is not short-circuited: a valid one succeeds, a rejected one fails."""
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        params["optim_conf"]["weather_forecast_method"] = "csv"
        params_json = orjson.dumps(params).decode("utf-8")
        nan_list = [1.0] * 95 + [float("nan")]
        for label, runtime, expected in (
            ("valid", {"pv_power_forecast": [1.0] * 96}, True),
            (
                "p10 length mismatch",
                {"pv_power_forecast": [1.0] * 96, "pv_power_forecast_p10": [0.5] * 3},
                False,
            ),
            ("non-finite value", {"pv_power_forecast": nan_list}, False),
        ):
            with self.subTest(runtime=label), fixture_clock():
                runtime = orjson.dumps(runtime).decode("utf-8")
                with patch.object(
                    Forecast,
                    "get_weather_forecast",
                    autospec=True,
                    side_effect=Forecast.get_weather_forecast,
                ) as spy:
                    result = await weather_forecast_cache(emhass_conf, params_json, runtime, logger)
                self.assertIs(result, expected)
                # the runtime list overrides the configured csv, so the csv no-op is not taken
                spy.assert_awaited_once()
                self.assertEqual(spy.await_args.args[1], "list")

    async def test_undersized_runtime_pv_list_is_ignored_so_csv_stays_a_no_op(self):
        """Per the forecast-input contract a short or mistyped list is ignored, not rejected.

        The configured method then applies, as for the optimisation actions. For csv that is the
        approved successful no-op, so the cache action reports success and builds no forecast.
        """
        params = await TestCommandLineAsyncUtils.get_test_params(set_use_pv=True)
        params["optim_conf"]["weather_forecast_method"] = "csv"
        params_json = orjson.dumps(params).decode("utf-8")
        for label, value in (("too short", [1.0, 2.0]), ("wrong type", "not a list")):
            with self.subTest(pv_power_forecast=label), fixture_clock():
                runtime = orjson.dumps({"pv_power_forecast": value}).decode("utf-8")
                with patch.object(Forecast, "get_weather_forecast", AsyncMock()) as get_forecast:
                    result = await weather_forecast_cache(emhass_conf, params_json, runtime, logger)
                self.assertIs(result, True)
                get_forecast.assert_not_awaited()

    async def test_shipped_weather_csv_is_too_short_on_a_fall_back_day(self):
        """The shipped 48-row file does not cover the 50 steps of a fall-back day (Paris)."""
        fall_back = datetime(2025, 10, 25, 22, 10, tzinfo=UTC)
        with self.assertLogs(logger, level="ERROR") as logs:
            result = await self._inputs("dayahead-optim", self.CSV_ROWS_SHIPPED, fall_back)
        self.assertFalse(result)
        self.assertTrue(any("48 rows for 50 forecast steps" in m for m in logs.output))


if __name__ == "__main__":
    unittest.main()
    ch.close()
    logger.removeHandler(ch)
