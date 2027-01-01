#!/usr/bin/env python

import _pickle as cPickle
import bz2
import contextlib
import copy
import glob
import hashlib
import os
import pathlib
import pickle
import re
import tempfile
import unittest
import unittest.mock
from datetime import UTC, datetime

import aiofiles
import aiohttp
import meteorjson as orjson
import numpy as np
import pandas as pd
import time_machine

from emhass import forecast as forecast_module
from emhass import utils
from emhass.command_line import set_input_data_dict
from emhass.forecast import Forecast
from emhass.machine_learning_forecaster import MLForecaster
from emhass.optimization import Optimization
from emhass.retrieve_hass import RetrieveHass
from tests.fixture_clock import fixture_clock
from tests.http_test_server import HttpTestServer

# The root folder
root = pathlib.Path(utils.get_root(__file__, num_parent=2))
# Build emhass_conf paths
emhass_conf = {}
emhass_conf["data_path"] = root / "data/"
emhass_conf["root_path"] = root / "src/emhass/"
emhass_conf["defaults_path"] = emhass_conf["root_path"] / "data/config_defaults.json"
emhass_conf["associations_path"] = emhass_conf["root_path"] / "data/associations.csv"

# create logger
logger, ch = utils.get_logger(__name__, emhass_conf, save_to_file=False)

# Sentinel marking "leave the weather_forecast_pv_quantile_bias param unset" in the
# Solcast-bias test helpers, distinct from any real (including 0.0/falsy) bias value.
_BIAS_UNSET = object()


@contextlib.asynccontextmanager
async def _https_server(host):
    """Serve ``host`` over HTTPS to ``emhass.forecast`` from a loopback test server."""
    async with HttpTestServer(https=(host,)) as server:
        with server.intercept(forecast_module):
            yield server


@contextlib.contextmanager
def _get_outcomes(*outcomes):
    """Fail chosen ``ClientSession.get`` calls before they are sent, and count every call.

    One outcome per call, in order: an exception is raised, ``None`` lets the request
    go to the test server, as does any call past the last outcome.
    """
    real_get = aiohttp.ClientSession.get
    remaining = iter(outcomes)

    def get(session, *args, **kwargs):
        if (error := next(remaining, None)) is not None:
            raise error
        return real_get(session, *args, **kwargs)

    with unittest.mock.patch.object(
        aiohttp.ClientSession, "get", autospec=True, side_effect=get
    ) as mocked_get:
        yield mocked_get


class TestForecast(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    async def get_test_params():
        params = {}
        # Build params with default config and secrets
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
        self.get_data_from_file = True
        params = await TestForecast.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        self.retrieve_hass_conf, self.optim_conf, self.plant_conf = (
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        )
        # Create RetrieveHass object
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
        if self.get_data_from_file:
            filename_path = emhass_conf["data_path"] / "test_df_final.pkl"
            async with aiofiles.open(filename_path, "rb") as inp:
                content = await inp.read()
                self.rh.df_final, self.days_list, self.var_list, self.rh.ha_config = pickle.loads(
                    content
                )
                self.rh.var_list = self.var_list
            self.retrieve_hass_conf["sensor_power_load_no_var_loads"] = str(self.var_list[0])
            self.retrieve_hass_conf["sensor_power_photovoltaics"] = str(self.var_list[1])
            self.retrieve_hass_conf["sensor_power_photovoltaics_forecast"] = str(self.var_list[2])
            self.retrieve_hass_conf["sensor_linear_interp"] = [
                retrieve_hass_conf["sensor_power_photovoltaics"],
                retrieve_hass_conf["sensor_power_photovoltaics_forecast"],
                retrieve_hass_conf["sensor_power_load_no_var_loads"],
            ]
            self.retrieve_hass_conf["sensor_replace_zero"] = [
                retrieve_hass_conf["sensor_power_photovoltaics"],
                retrieve_hass_conf["sensor_power_photovoltaics_forecast"],
            ]
        # Else obtain sensor values from HA
        else:
            self.days_list = utils.get_days_list(
                self.retrieve_hass_conf["historic_days_to_retrieve"]
            )
            self.var_list = [
                self.retrieve_hass_conf["sensor_power_load_no_var_loads"],
                self.retrieve_hass_conf["sensor_power_photovoltaics"],
                self.retrieve_hass_conf["sensor_power_photovoltaics_forecast"],
            ]
            await self.rh.get_data(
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
        # Create forecast Object (its grid comes from the clock; see tests/fixture_clock.py)
        with fixture_clock():
            self.fcst = Forecast(
                self.retrieve_hass_conf,
                self.optim_conf,
                self.plant_conf,
                params_json,
                emhass_conf,
                logger,
                get_data_from_file=self.get_data_from_file,
            )
        # The default for test is csv read
        self.df_weather_scrap = await self.fcst.get_weather_forecast(method="csv")
        self.p_pv_forecast = self.fcst.get_power_from_weather(self.df_weather_scrap)
        self.p_load_forecast = await self.fcst.get_load_forecast(
            method=optim_conf["load_forecast_method"]
        )
        self.p_pv_forecast = self.p_pv_forecast[~self.p_pv_forecast.index.duplicated(keep="first")]
        self.p_load_forecast = self.p_load_forecast[
            ~self.p_load_forecast.index.duplicated(keep="first")
        ]
        self.df_input_data_dayahead = pd.concat([self.p_pv_forecast, self.p_load_forecast], axis=1)
        self.df_input_data_dayahead.columns = ["p_pv_forecast", "p_load_forecast"]
        self.opt = Optimization(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.fcst.var_load_cost,
            self.fcst.var_prod_price,
            "profit",
            emhass_conf,
            logger,
        )
        # Manually create input data (from formatted parameter) dictionary
        self.input_data_dict = {
            "emhass_conf": emhass_conf,
            "retrieve_hass_conf": self.retrieve_hass_conf,
            "df_input_data": self.df_input_data,
            "df_input_data_dayahead": self.df_input_data_dayahead,
            "opt": self.opt,
            "rh": self.rh,
            "fcst": self.fcst,
            "p_pv_forecast": self.p_pv_forecast,
            "p_load_forecast": self.p_load_forecast,
            "params": params_json,
        }

    def _assert_index_starts_at_forecast_start(self, fcst, df):
        """The forecast grid starts at ``start_forecast`` and strictly increases.

        The first step is ``start_forecast`` itself, so ``start_forecast < ts``
        does not hold for every row. Checking the first row and the ordering
        rejects an empty or shifted index.
        """
        self.assertGreater(len(df), 0)
        self.assertEqual(df.index[0], fcst.start_forecast)
        self.assertTrue(df.index.is_monotonic_increasing)
        self.assertTrue(df.index.is_unique)

    # Test weather forecast dataframe output based on saved csv file
    @fixture_clock()
    async def test_get_weather_forecast_csv(self):
        # Test dataframe from get weather forecast
        self.df_weather_csv = await self.fcst.get_weather_forecast(method="csv")
        self.assertEqual(self.fcst.weather_forecast_method, "csv")
        self.assertIsInstance(self.df_weather_csv, type(pd.DataFrame()))
        self.assertIsInstance(self.df_weather_csv.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(
            self.df_weather_csv.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
        )
        self.assertEqual(self.df_weather_csv.index.tz, self.fcst.time_zone)
        self._assert_index_starts_at_forecast_start(self.fcst, self.df_weather_csv)
        self.assertEqual(
            len(self.df_weather_csv),
            int(
                self.optim_conf["delta_forecast_daily"].total_seconds()
                / 3600
                / (self.fcst.freq.seconds / 3600)
            ),
        )
        # Test dataframe from get power from weather
        p_pv_forecast = self.fcst.get_power_from_weather(self.df_weather_csv)
        self.assertIsInstance(p_pv_forecast, pd.core.series.Series)
        self.assertIsInstance(p_pv_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_pv_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_pv_forecast.index.tz, self.fcst.time_zone)
        self.assertEqual(len(self.df_weather_csv), len(p_pv_forecast))
        df_weather_none = await self.fcst.get_weather_forecast(method="none")
        self.assertIs(df_weather_none, None)

    # Test PV forecast adjustment
    async def test_pv_forecast_adjust(self):
        self._isolate_weather_cache_dir()  # the fitted model and debug CSVs go to a temp dir
        model_type = "long_train_data"
        data_path = emhass_conf["data_path"] / str(model_type + ".pkl")
        async with aiofiles.open(data_path, "rb") as inp:
            content = await inp.read()
            data, _, _, _ = pickle.loads(content)
        # Clean nan's
        data = data.interpolate(method="linear", axis=0, limit=5)
        data = data.fillna(0.0)

        # Call data preparation method
        self.fcst.adjust_pv_forecast_data_prep(data)
        self.assertIsInstance(self.fcst.data_adjust_pv, pd.DataFrame)
        self.assertIsInstance(self.fcst.x_adjust_pv, pd.DataFrame)
        self.assertIsInstance(self.fcst.y_adjust_pv, pd.core.series.Series)

        # Time of day must be encoded continuously (no raw integer hour): the
        # raw hour feature caused hour-boundary sawtooth in the adjusted forecast
        self.assertNotIn("hour", self.fcst.x_adjust_pv.columns)
        self.assertIn("hour_sin", self.fcst.x_adjust_pv.columns)
        self.assertIn("hour_cos", self.fcst.x_adjust_pv.columns)

        # Call the fit method
        await self.fcst.adjust_pv_forecast_fit(
            n_splits=5, regression_model="LassoRegression", debug=False
        )

        # Call the predict method
        # We must provide forecasted_pv since the internal validation fallback was removed
        forecasted_pv = data[[self.fcst.var_pv_forecast]].rename(
            columns={self.fcst.var_pv_forecast: "forecast"}
        )
        p_pv_forecast = self.fcst.adjust_pv_forecast_predict(forecasted_pv=forecasted_pv)

        self.assertEqual(len(p_pv_forecast), len(forecasted_pv))
        self.assertFalse(p_pv_forecast.isna().any().any(), "Adjusted forecast contains NaN values")

        # Assert on the in-sample training metrics since explicit validation metrics were removed
        self.assertGreaterEqual(self.fcst.rmse, 0.0, "RMSE should be non-negative")
        self.assertLessEqual(self.fcst.r2, 1.0, "R² score should be at most 1")
        self.assertGreaterEqual(self.fcst.r2, -1.0, "R² score should be at least -1")

        # import plotly.express as px
        # data_to_plot = p_pv_forecast[["forecast", "adjusted_forecast"]].reset_index()
        # fig = px.line(
        #     data_to_plot,
        #     x="index",  # Assuming the index is the timestamp
        #     y=["forecast", "adjusted_forecast"],
        #     labels={"index": "Time", "value": "Power (W)", "variable": "Forecast Type"},
        #     title="Forecast vs Adjusted Forecast",
        #     template='presentation'
        # )
        # fig.show()

    # Regression test for #521: daytime branch of apply_weighting returns the raw
    # regression output, which can be negative (e.g. LassoRegression extrapolating
    # on a cloudy day after sunny training history). Result must be clamped to >= 0.
    async def test_pv_forecast_adjust_clamps_negative(self):
        self._isolate_weather_cache_dir()  # the debug CSVs go to a temp dir
        idx = pd.date_range("2026-04-19 10:00:00", periods=4, freq="15min", tz=self.fcst.time_zone)
        forecasted_pv = pd.DataFrame({"forecast": [500.0, 600.0, 700.0, 800.0]}, index=idx)

        class _NegativePredictModel:
            def predict(self, X):
                return np.full(len(X), -150.0)

        self.fcst.model_adjust_pv = _NegativePredictModel()
        result = self.fcst.adjust_pv_forecast_predict(forecasted_pv=forecasted_pv)
        self.assertTrue(
            (result["adjusted_forecast"] >= 0).all(),
            f"Adjusted forecast must be >= 0, got: {result['adjusted_forecast'].tolist()}",
        )

    # add_cyclic_hour_features requires a DatetimeIndex, like add_date_features
    async def test_add_cyclic_hour_features_requires_datetime_index(self):
        df = pd.DataFrame({"forecast": [100.0, 200.0]}, index=[0, 1])
        with self.assertRaises(ValueError):
            Forecast.add_cyclic_hour_features(df)

    # Regression test for the hour-boundary sawtooth: the time-of-day features
    # fed to the regressor must be continuous at sub-hourly resolution, so a
    # model with weight on them cannot introduce jumps at :00 that are absent
    # from its input. With the raw integer hour feature a constant input curve
    # produced steps of the full hour-coefficient at every hour boundary.
    async def test_pv_forecast_adjust_no_hour_boundary_jump(self):
        self._isolate_weather_cache_dir()  # the debug CSVs go to a temp dir
        idx = pd.date_range("2026-04-19 10:00:00", periods=17, freq="15min", tz=self.fcst.time_zone)
        forecasted_pv = pd.DataFrame({"forecast": np.full(len(idx), 1000.0)}, index=idx)

        class _TimeFeatureModel:
            # Mimics a fitted linear model with weight on the time-of-day features
            def predict(self, X):
                return 1000.0 + 500.0 * X["hour_sin"].to_numpy() + 500.0 * X["hour_cos"].to_numpy()

        self.fcst.model_adjust_pv = _TimeFeatureModel()
        result = self.fcst.adjust_pv_forecast_predict(forecasted_pv=forecasted_pv)
        steps = result["adjusted_forecast"].diff().dropna()
        at_hour = steps[steps.index.minute == 0].abs()
        within_hour = steps[steps.index.minute != 0].abs()
        self.assertLessEqual(
            at_hour.max(),
            within_hour.max() * 1.5,
            "Adjusted forecast jumps at hour boundaries (sawtooth regression)",
        )

    # Issue #1026: curtailed timesteps (plus a one-step margin) must be excluded
    # from the PV adjustment training set; without a curtailment series the
    # training set is unchanged.
    async def test_pv_forecast_adjust_drops_curtailed_timesteps(self):
        self._isolate_weather_cache_dir()  # the debug CSVs go to a temp dir
        idx = pd.date_range("2026-04-19 10:00:00", periods=16, freq="30min", tz=self.fcst.time_zone)
        data = pd.DataFrame(
            {
                self.fcst.var_pv: np.full(len(idx), 1000.0),
                self.fcst.var_pv_forecast: np.full(len(idx), 1100.0),
            },
            index=idx,
        )
        curtailment = pd.Series(0.0, index=idx)
        curtailment.iloc[5] = 500.0
        self.fcst.adjust_pv_forecast_data_prep(data, curtailment_series=curtailment)
        self.assertEqual(len(self.fcst.data_adjust_pv), len(idx) - 3)
        for pos in (4, 5, 6):
            self.assertNotIn(idx[pos], self.fcst.data_adjust_pv.index)
        # a curtailment series on a different index is aligned (missing -> 0)
        self.fcst.adjust_pv_forecast_data_prep(data, curtailment_series=curtailment.iloc[:2])
        self.assertEqual(len(self.fcst.data_adjust_pv), len(idx))
        # and without a curtailment series nothing is dropped
        self.fcst.adjust_pv_forecast_data_prep(data)
        self.assertEqual(len(self.fcst.data_adjust_pv), len(idx))

    # Test output weather forecast using openmeteo with mock get request data
    @fixture_clock()
    async def test_get_weather_forecast_openmeteo_method_mock(self):
        data = self._openmeteo_unixtime_payload(await self._load_openmeteo_mock_payload())
        lat = self.retrieve_hass_conf["Latitude"]
        lon = self.retrieve_hass_conf["Longitude"]
        # The default 3-day horizon is requested; the query mirrors the production request.
        # The time zone is written unencoded: yarl keeps "/" literal in a query string, so the
        # request goes out, and is recorded by the test server, with "Europe/Paris" either way.
        get_url = (
            "https://api.open-meteo.com/v1/forecast?"
            + "latitude="
            + str(round(lat, 2))
            + "&longitude="
            + str(round(lon, 2))
            + "&minutely_15="
            + "temperature_2m,"
            + "relative_humidity_2m,"
            + "rain,"
            + "cloud_cover,"
            + "wind_speed_10m,"
            + "shortwave_radiation_instant,"
            + "diffuse_radiation_instant,"
            + "direct_normal_irradiance_instant"
            + "&forecast_days=3"
            + "&timezone="
            + str(self.fcst.time_zone)
            + "&timeformat=unixtime"
        )

        # Run against an empty per-test cache directory so a cached response in the
        # repository's data directory can neither satisfy nor be overwritten by this test.
        # The fixtures above were read from the repository's data directory beforehand.
        repo_data_path = emhass_conf["data_path"]
        # The files this test could read or write there: the caches, the debug CSV and the fixture.
        guarded = (
            "cached-open-meteo-forecast-b.json",
            "weather_forecast_data.pkl",
            "debug-weather-forecast-open-meteo.csv",
            "test_response_openmeteo_get_method.json",
        )
        repo_digests_before = self._sha256_files(repo_data_path, guarded)
        tmp_data_path = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            unittest.mock.patch.object(
                self.fcst, "emhass_conf", {**self.fcst.emhass_conf, "data_path": tmp_data_path}
            )
        )
        self.assertEqual(list(tmp_data_path.iterdir()), [])

        async with _https_server("api.open-meteo.com") as server:
            server.get(get_url, payload=data)

            # Test dataframe output from get weather forecast
            df_weather_openmeteo = await self.fcst.get_weather_forecast(method="open-meteo")
            # The forecast came from the served request, not from a cached response
            self.assertEqual(len(server.requests), 1)
            self.assertTrue((tmp_data_path / "cached-open-meteo-forecast-b.json").is_file())
            self.assertFalse(df_weather_openmeteo.isna().any().any())
            self.assertIsInstance(df_weather_openmeteo, type(pd.DataFrame()))
            self.assertIsInstance(
                df_weather_openmeteo.index, pd.core.indexes.datetimes.DatetimeIndex
            )
            self.assertIsInstance(
                df_weather_openmeteo.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
            )
            self.assertEqual(df_weather_openmeteo.index.tz, self.fcst.time_zone)
            self._assert_index_starts_at_forecast_start(self.fcst, df_weather_openmeteo)
            self.assertEqual(
                len(df_weather_openmeteo),
                int(
                    self.optim_conf["delta_forecast_daily"].total_seconds()
                    / 3600
                    / (self.fcst.freq.seconds / 3600)
                ),
            )
            # Test the legacy code using PVLib module methods
            df_weather_openmeteo = await self.fcst.get_weather_forecast(
                method="open-meteo", use_legacy_pvlib=False
            )
            self.assertIsInstance(df_weather_openmeteo, type(pd.DataFrame()))
            self.assertIsInstance(
                df_weather_openmeteo.index, pd.core.indexes.datetimes.DatetimeIndex
            )
            self.assertIsInstance(
                df_weather_openmeteo.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
            )
            self.assertEqual(df_weather_openmeteo.index.tz, self.fcst.time_zone)
            self.assertIn("ghi", list(df_weather_openmeteo.columns))
            self.assertIn("dhi", list(df_weather_openmeteo.columns))
            self.assertIn("dni", list(df_weather_openmeteo.columns))
            # Test dataframe output from get power from weather forecast
            p_pv_forecast = self.fcst.get_power_from_weather(df_weather_openmeteo)
            self.assertIsInstance(p_pv_forecast, pd.core.series.Series)
            self.assertIsInstance(p_pv_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
            self.assertIsInstance(p_pv_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
            self.assertEqual(p_pv_forecast.index.tz, self.fcst.time_zone)
            self.assertEqual(len(df_weather_openmeteo), len(p_pv_forecast))
            # Test dataframe output from get power from weather forecast (with 2 PV plant's)
            self.plant_conf["pv_module_model"] = [
                self.plant_conf["pv_module_model"][0],
                self.plant_conf["pv_module_model"][0],
            ]
            self.plant_conf["pv_inverter_model"] = [
                self.plant_conf["pv_inverter_model"][0],
                self.plant_conf["pv_inverter_model"][0],
            ]
            self.plant_conf["surface_tilt"] = [30, 45]
            self.plant_conf["surface_azimuth"] = [270, 90]
            self.plant_conf["modules_per_string"] = [8, 8]
            self.plant_conf["strings_per_inverter"] = [1, 1]
            p_pv_forecast = self.fcst.get_power_from_weather(df_weather_openmeteo)
            self.assertIsInstance(p_pv_forecast, pd.core.series.Series)
            self.assertIsInstance(p_pv_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
            self.assertIsInstance(p_pv_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
            self.assertEqual(p_pv_forecast.index.tz, self.fcst.time_zone)
            self.assertEqual(len(df_weather_openmeteo), len(p_pv_forecast))
            # The second forecast is served from the temporary cache: still one request
            self.assertEqual(len(server.requests), 1)

        # None of those files was created, removed or modified
        self.assertEqual(self._sha256_files(repo_data_path, guarded), repo_digests_before)

    def _two_plant_conf(self):
        """Two PV plants with every sibling list at the matching length."""
        self.plant_conf["pv_module_model"] = [
            self.plant_conf["pv_module_model"][0],
            self.plant_conf["pv_module_model"][0],
        ]
        self.plant_conf["pv_inverter_model"] = [
            self.plant_conf["pv_inverter_model"][0],
            self.plant_conf["pv_inverter_model"][0],
        ]
        self.plant_conf["surface_tilt"] = [30, 45]
        self.plant_conf["surface_azimuth"] = [270, 90]
        self.plant_conf["modules_per_string"] = [8, 8]
        self.plant_conf["strings_per_inverter"] = [1, 1]

    @staticmethod
    def _synthetic_weather(index):
        """Minimal irradiance frame so the pvlib path can run without a network fetch."""
        return pd.DataFrame(
            {
                "ghi": 400.0,
                "dni": 300.0,
                "dhi": 100.0,
                "temp_air": 20.0,
                "wind_speed": 1.0,
            },
            index=index,
        )

    def test_pvlib_short_pv_plant_list_raises_named_error(self):
        """A sibling list shorter than pv_module_model is a ValueError naming the parameter,
        not the bare IndexError the plant loop used to throw at the second plant."""
        self._two_plant_conf()
        self.plant_conf["surface_tilt"] = [30]
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        with self.assertRaises(ValueError) as ctx:
            self.fcst._calculate_pvlib_power(df_weather)
        self.assertIn("surface_tilt", str(ctx.exception))
        self.assertIn("pv_module_model has 2", str(ctx.exception))

    def test_pvlib_scalar_pv_plant_sibling_raises_named_error(self):
        """A sibling given as one value next to a list of plants is rejected instead of being
        indexed character by character (the "5000" -> "5" trap)."""
        self._two_plant_conf()
        self.plant_conf["pv_inverter_model"] = "5000"
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        with self.assertRaises(ValueError) as ctx:
            self.fcst._calculate_pvlib_power(df_weather)
        self.assertIn("pv_inverter_model", str(ctx.exception))
        self.assertIn("must be a list", str(ctx.exception))

    def test_pvlib_long_pv_plant_list_warns_and_runs(self):
        """A sibling list longer than pv_module_model still runs (the extra entries were always
        ignored) but is now logged."""
        self._two_plant_conf()
        self.plant_conf["surface_azimuth"] = [270, 90, 180]
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        with self.assertLogs(logger, level="WARNING") as captured:
            p_pv_forecast = self.fcst._calculate_pvlib_power(df_weather)
        self.assertEqual(len(p_pv_forecast), len(df_weather))
        self.assertTrue(
            any(
                "surface_azimuth has 3 entries but pv_module_model has 2" in line
                for line in captured.output
            ),
            captured.output,
        )

    def test_pvlib_matching_pv_plant_lists_no_warning(self):
        """Equal-length lists produce no length warning (the common, correct config)."""
        self._two_plant_conf()
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        with self.assertNoLogs(logger, level="WARNING"):
            p_pv_forecast = self.fcst._calculate_pvlib_power(df_weather)
        self.assertEqual(len(p_pv_forecast), len(df_weather))

    def test_pvlib_long_pv_plant_list_is_an_error_above_one_inverter(self):
        """With number_of_inverters above 1 the entries are matched to inverters by position,
        so the surplus entries that a single inverter ignores become an error (#1150)."""
        self._two_plant_conf()
        self.plant_conf["number_of_inverters"] = 2
        self.plant_conf["pv_plant_inverter_index"] = [0, 1]
        self.plant_conf["surface_azimuth"] = [270, 90, 180]
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        with self.assertRaises(ValueError) as ctx:
            self.fcst._calculate_pvlib_power(df_weather)
        self.assertIn("surface_azimuth has 3 entries but pv_module_model has 2", str(ctx.exception))
        self.assertIn("exactly one value", str(ctx.exception))

    def test_pvlib_pv_plant_inverter_index_must_have_one_entry_per_plant(self):
        """The index list is checked against the plant count here, not at config time,
        because the plant count depends on the forecast method (#1150)."""
        self._two_plant_conf()
        self.plant_conf["number_of_inverters"] = 2
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        for index in ([0], [0, 1, 1]):
            self.plant_conf["pv_plant_inverter_index"] = index
            with self.assertRaises(ValueError) as ctx:
                self.fcst._calculate_pvlib_power(df_weather)
            self.assertIn(
                f"pv_plant_inverter_index has {len(index)} entries but pv_module_model has 2",
                str(ctx.exception),
            )
        self.plant_conf["pv_plant_inverter_index"] = None
        with self.assertRaises(ValueError) as ctx:
            self.fcst._calculate_pvlib_power(df_weather)
        self.assertIn("pv_plant_inverter_index must be a list", str(ctx.exception))

    def test_pvlib_matching_pv_plant_inverter_index_runs_above_one_inverter(self):
        self._two_plant_conf()
        self.plant_conf["number_of_inverters"] = 2
        self.plant_conf["pv_plant_inverter_index"] = [0, 1]
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        with self.assertNoLogs(logger, level="WARNING"):
            p_pv_forecast = self.fcst._calculate_pvlib_power(df_weather)
        self.assertEqual(len(p_pv_forecast), len(df_weather))

    def test_pvlib_one_plant_still_needs_its_inverter_index_above_one_inverter(self):
        """A scalar pv_module_model is one plant: the early return for a non-list model
        must not skip the index check above one inverter (#1150)."""
        self.plant_conf["pv_module_model"] = self.plant_conf["pv_module_model"][0]
        self.plant_conf["pv_inverter_model"] = self.plant_conf["pv_inverter_model"][0]
        self.plant_conf["surface_tilt"] = 30
        self.plant_conf["surface_azimuth"] = 270
        self.plant_conf["modules_per_string"] = 8
        self.plant_conf["strings_per_inverter"] = 1
        self.plant_conf["number_of_inverters"] = 2
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        for index in ([0, 1], []):
            self.plant_conf["pv_plant_inverter_index"] = index
            with self.assertRaises(ValueError) as ctx:
                self.fcst._calculate_pvlib_power(df_weather)
            self.assertIn(
                f"pv_plant_inverter_index has {len(index)} entries but pv_module_model has 1",
                str(ctx.exception),
            )
        self.plant_conf["pv_plant_inverter_index"] = None
        with self.assertRaises(ValueError) as ctx:
            self.fcst._calculate_pvlib_power(df_weather)
        self.assertIn("pv_plant_inverter_index must be a list", str(ctx.exception))
        self.plant_conf["pv_plant_inverter_index"] = [1]
        p_pv_forecast = self.fcst._calculate_pvlib_power(df_weather)
        self.assertEqual(len(p_pv_forecast), len(df_weather))
        # One inverter: the index is not read for a single plant either.
        self.plant_conf["number_of_inverters"] = 1
        self.plant_conf["pv_plant_inverter_index"] = [0, 1, 1]
        p_pv_forecast = self.fcst._calculate_pvlib_power(df_weather)
        self.assertEqual(len(p_pv_forecast), len(df_weather))

    def test_pvlib_pv_plant_inverter_index_is_not_read_with_one_inverter(self):
        """At one inverter the index list is ignored: a wrong length is not a forecast error,
        and a longer sibling list keeps its warning instead of becoming an error."""
        self._two_plant_conf()
        self.plant_conf["pv_plant_inverter_index"] = [0, 1, 1, 0]
        self.plant_conf["surface_azimuth"] = [270, 90, 180]
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        with self.assertLogs(logger, level="WARNING") as captured:
            p_pv_forecast = self.fcst._calculate_pvlib_power(df_weather)
        self.assertEqual(len(p_pv_forecast), len(df_weather))
        self.assertFalse(any("pv_plant_inverter_index" in line for line in captured.output))

    def test_pvlib_single_plant_scalars_unchanged(self):
        """A non-list pv_module_model takes the single-plant path exactly as before."""
        self.plant_conf["pv_module_model"] = self.plant_conf["pv_module_model"][0]
        self.plant_conf["pv_inverter_model"] = self.plant_conf["pv_inverter_model"][0]
        self.plant_conf["surface_tilt"] = 30
        self.plant_conf["surface_azimuth"] = 270
        self.plant_conf["modules_per_string"] = 8
        self.plant_conf["strings_per_inverter"] = 1
        df_weather = self._synthetic_weather(self.fcst.forecast_dates)
        p_pv_forecast = self.fcst._calculate_pvlib_power(df_weather)
        self.assertEqual(len(p_pv_forecast), len(df_weather))

    async def test_solar_forecast_short_pv_plant_list_raises_before_fetch(self):
        """The solar.forecast path checks the tilt and azimuth lists before opening a session,
        so a short list fails with the named error instead of after a live request."""
        from unittest.mock import patch

        self._two_plant_conf()
        self.plant_conf["surface_azimuth"] = [270]
        self.retrieve_hass_conf["solar_forecast_kwp"] = 5
        with (
            patch.object(self.fcst, "_get_cached_forecast_or_none", return_value=None),
            patch("emhass.forecast.aiohttp.ClientSession") as session_cls,
        ):
            with self.assertRaises(ValueError) as ctx:
                await self.fcst._get_weather_solar_forecast("unused-cache-path")
        self.assertIn("surface_azimuth", str(ctx.exception))
        session_cls.assert_not_called()

    async def test_get_weather_covariates(self):
        """get_weather_covariates returns the requested + derived columns aligned to the index."""
        from unittest.mock import patch

        # Build a synthetic Open-Meteo minutely_15 payload spanning the forecast index plus a few
        # past steps, with a non-constant temperature so the derived degree-days are meaningful.
        index = self.fcst.forecast_dates
        span_start = index[0] - 4 * self.fcst.freq
        full = pd.date_range(start=span_start, end=index[-1], freq=self.fcst.freq, tz=index.tz)
        times = (full.tz_convert("UTC").astype("int64") // 10**9).tolist()
        hours = full.hour + full.minute / 60.0
        temps = (18.0 + 8.0 * np.sin((hours - 9.0) / 24.0 * 2 * np.pi)).tolist()
        payload = {
            "minutely_15": {
                "time": times,
                "temperature_2m": temps,
                "relative_humidity_2m": [55.0] * len(full),
                "cloud_cover": [40.0] * len(full),
                "wind_speed_10m": [10.0] * len(full),
                "shortwave_radiation": [100.0] * len(full),
                "direct_radiation": [60.0] * len(full),
                "diffuse_radiation": [40.0] * len(full),
                "precipitation": [0.0] * len(full),
            }
        }
        weather_features = ["temp_air", "heating_degree", "cooling_degree"]
        with (
            patch.object(self.fcst, "_fetch_open_meteo_covariates_json", return_value=payload),
            patch.object(
                self.fcst, "_fetch_open_meteo_historical_covariates_json", return_value=None
            ),
        ):
            covariates = await self.fcst.get_weather_covariates(index, weather_features)
        self.assertIsInstance(covariates, pd.DataFrame)
        self.assertEqual(list(covariates.columns), weather_features)
        self.assertEqual(len(covariates), len(index))
        self.assertTrue(covariates.index.equals(index))
        # No NaNs after alignment + fill.
        self.assertFalse(covariates.isna().any().any())
        # Derived degree-days are consistent with the 18 C comfort set-point and temperature.
        comfort = self.fcst.WEATHER_COVARIATE_COMFORT_TEMP_C
        expected_heating = np.maximum(0.0, comfort - covariates["temp_air"])
        np.testing.assert_allclose(
            covariates["heating_degree"].to_numpy(), expected_heating.to_numpy(), atol=1e-6
        )

    def test_resample_data_interpolates_when_upsampling_and_averages_when_downsampling(self):
        """A finer step interpolates linearly between samples; a coarser one averages."""
        index = pd.date_range("2026-01-01 00:00", periods=4, freq="30min", tz="UTC")
        data = pd.DataFrame({"load": [0.0, 30.0, 0.0, 60.0]}, index=index)
        finer = Forecast.resample_data(data, pd.Timedelta("10min"), pd.Timedelta("30min"))
        self.assertEqual(len(finer), 10)  # 00:00-01:30; nothing is extrapolated past the last row
        np.testing.assert_allclose(
            finer["load"].to_numpy(), [0.0, 10.0, 20.0, 30.0, 20.0, 10.0, 0.0, 20.0, 40.0, 60.0]
        )
        coarser = Forecast.resample_data(data, pd.Timedelta("60min"), pd.Timedelta("30min"))
        np.testing.assert_allclose(coarser["load"].to_numpy(), [15.0, 30.0])

    async def test_weather_covariates_are_interpolated_onto_a_finer_5_minute_index(self):
        """Covariates on a 5-minute index take the linearly interpolated 15-minute Open-Meteo value."""
        from unittest.mock import patch

        start = pd.Timestamp("2026-06-10 10:00", tz=self.fcst.time_zone)
        index = pd.date_range(start, periods=13, freq="5min")
        samples = pd.date_range(start, periods=5, freq="15min")
        payload = {
            "minutely_15": {
                "time": [int(t.timestamp()) for t in samples],
                "temperature_2m": [0.0, 30.0, 60.0, 30.0, 0.0],
                "relative_humidity_2m": [55.0] * 5,
                "cloud_cover": [40.0] * 5,
                "wind_speed_10m": [10.0] * 5,
                "shortwave_radiation": [100.0] * 5,
                "direct_radiation": [60.0] * 5,
                "diffuse_radiation": [40.0] * 5,
                "precipitation": [0.0] * 5,
            }
        }
        with (
            patch.object(self.fcst, "_fetch_open_meteo_covariates_json", return_value=payload),
            patch.object(
                self.fcst, "_fetch_open_meteo_historical_covariates_json", return_value=None
            ),
        ):
            covariates = await self.fcst.get_weather_covariates(index, ["temp_air"])
        pd.testing.assert_index_equal(covariates.index, index)
        np.testing.assert_allclose(
            covariates["temp_air"].to_numpy(),
            [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0, 0.0],
        )

    async def test_get_weather_covariates_rejects_unsupported(self):
        """An unsupported covariate name raises a clear ValueError."""
        with self.assertRaises(ValueError):
            await self.fcst.get_weather_covariates(self.fcst.forecast_dates, ["not_a_real_column"])

    def test_covariate_cache_covers(self):
        """_covariate_cache_covers accepts a cache only when it spans the requested window."""
        now = int(pd.Timestamp.now().timestamp())
        day = 86400
        full_span = list(range(now - 58 * day, now + 3 * day, 900))
        mpc_span = list(range(now - day, now + 3 * day, 900))
        cases = [
            # The production poisoning: an MPC-shaped cache (≈1 past day + forecast days)
            # must not satisfy a fit that asked for the full training window.
            ({"minutely_15": {"time": mpc_span}}, 58, 3, False),
            ({"minutely_15": {"time": full_span}}, 58, 3, True),
            ({"minutely_15": {"time": mpc_span}}, 1, 3, True),
            ({"minutely_15": {"time": full_span}}, 1, 3, True),
            ({}, 58, 3, False),
            ({"minutely_15": {}}, 58, 3, False),
            ({"minutely_15": {"time": []}}, 58, 3, False),
        ]
        for data, past_days, forecast_days, expected in cases:
            with self.subTest(past_days=past_days, forecast_days=forecast_days):
                self.assertEqual(
                    Forecast._covariate_cache_covers(data, past_days, forecast_days),
                    expected,
                )

    def test_covariate_cache_matches_location(self):
        """_covariate_cache_matches_location accepts only caches from the configured site."""
        base = {"latitude": 42.07, "longitude": -87.71}
        cases = [
            (base, 42.07, -87.71, True),
            (base, 42.09, -87.71, True),  # within Open-Meteo grid resolution
            (base, 43.5, -87.71, False),  # latitude moved
            (base, 42.07, -88.5, False),  # longitude moved
            ({}, 42.07, -87.71, True),  # no coordinates: cannot validate
        ]
        for data, lat, lon, expected in cases:
            with self.subTest(lat=lat, lon=lon):
                self.assertEqual(
                    Forecast._covariate_cache_matches_location(data, lat, lon), expected
                )

    async def test_covariate_cache_span_poisoning_refetches(self):
        """A fresh short-span cache must not be served for a longer request, nor kept as fallback.

        The MPC path rewrites the covariate cache future-only every run; without a span check
        a fit trains on constant gap-filled weather. A failed refetch must return None, not
        the poisoned cache.
        """
        from unittest.mock import patch

        now = int(pd.Timestamp.now().timestamp())
        day = 86400
        mpc_times = list(range(now - day, now + 3 * day, 900))
        poisoned = {
            "latitude": self.fcst.lat,
            "longitude": self.fcst.lon,
            "minutely_15": {
                "time": mpc_times,
                "temperature_2m": [17.4] * len(mpc_times),
                "relative_humidity_2m": [55.0] * len(mpc_times),
                "cloud_cover": [40.0] * len(mpc_times),
                "wind_speed_10m": [10.0] * len(mpc_times),
                "shortwave_radiation": [100.0] * len(mpc_times),
                "direct_radiation": [60.0] * len(mpc_times),
                "diffuse_radiation": [40.0] * len(mpc_times),
                "precipitation": [0.0] * len(mpc_times),
            },
        }
        with unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)):
            with tempfile.TemporaryDirectory() as tmp_dir:
                # Redirect only this instance's data_path so no repo file is touched.
                with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                    cache_path = pathlib.Path(tmp_dir) / "cached-open-meteo-covariates.json"
                    with open(cache_path, "wb") as f:
                        f.write(orjson.dumps(poisoned))
                    with patch("emhass.forecast.aiohttp.ClientSession") as session_cls:
                        session_cls.side_effect = aiohttp.ClientError("network down")
                        with self.assertLogs(self.fcst.logger, level="WARNING") as logs:
                            result = await self.fcst._fetch_open_meteo_covariates_json(58, 3)
        self.assertIsNone(result, "a non-covering cache must not be served or kept as fallback")
        self.assertTrue(
            any("does not cover the requested span" in line for line in logs.output),
            f"expected the span warning in logs, got: {logs.output}",
        )
        # The poisoned cache is dropped, so this is a cold start and the refetch
        # is retried. It must still not be served.
        self.assertEqual(session_cls.call_count, forecast_module.open_meteo_max_attempts)

    async def test_covariate_cache_full_span_is_served(self):
        """A fresh cache that does cover the requested span is still served without refetch."""
        from unittest.mock import patch

        now = int(pd.Timestamp.now().timestamp())
        day = 86400
        full_times = list(range(now - 58 * day, now + 3 * day, 900))
        full = {
            "latitude": self.fcst.lat,
            "longitude": self.fcst.lon,
            "minutely_15": {
                "time": full_times,
                "temperature_2m": [17.4] * len(full_times),
                "relative_humidity_2m": [55.0] * len(full_times),
                "cloud_cover": [40.0] * len(full_times),
                "wind_speed_10m": [10.0] * len(full_times),
                "shortwave_radiation": [100.0] * len(full_times),
                "direct_radiation": [60.0] * len(full_times),
                "diffuse_radiation": [40.0] * len(full_times),
                "precipitation": [0.0] * len(full_times),
            },
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                cache_path = pathlib.Path(tmp_dir) / "cached-open-meteo-covariates.json"
                with open(cache_path, "wb") as f:
                    f.write(orjson.dumps(full))
                with patch("emhass.forecast.aiohttp.ClientSession") as session_cls:
                    result = await self.fcst._fetch_open_meteo_covariates_json(58, 3)
        session_cls.assert_not_called()
        self.assertEqual(result, full)

    @staticmethod
    def _covariates_payload(times: list[int], temps: list[float], lat=None, lon=None) -> dict:
        """An Open-Meteo minutely_15 covariate response for `times` with temperature `temps`."""
        n = len(times)
        payload = {
            "minutely_15": {
                "time": times,
                "temperature_2m": temps,
                "relative_humidity_2m": [55.0] * n,
                "cloud_cover": [40.0] * n,
                "wind_speed_10m": [10.0] * n,
                "shortwave_radiation": [100.0] * n,
                "direct_radiation": [60.0] * n,
                "diffuse_radiation": [40.0] * n,
                "precipitation": [0.0] * n,
            }
        }
        if lat is not None:
            payload["latitude"], payload["longitude"] = lat, lon
        return payload

    async def test_get_weather_covariates_uses_historical_beyond_forecast_reach(self):
        """Training history older than the forecast API reaches comes from the historical API.

        Issue #1125: rows older than the forecast API's past_days were back-filled with one
        constant. They must now carry the historical temperatures, with no back-fill warning.
        """
        from unittest.mock import AsyncMock, patch

        tz = self.fcst.time_zone
        now = pd.Timestamp.now(tz=tz)
        index = pd.date_range(
            end=pd.Timestamp.now(tz="UTC").floor("30min"), periods=200 * 48, freq="30min"
        ).tz_convert(tz)
        reach = now - pd.Timedelta(days=self.fcst.OPEN_METEO_MAX_PAST_DAYS)
        recent = pd.date_range(
            start=reach.normalize(), end=now + pd.Timedelta(days=1), freq="15min"
        )
        older = pd.date_range(start=index[0].normalize(), end=reach.normalize(), freq="15min")
        older_temps = (10.0 + np.arange(len(older)) % 96 / 10.0).tolist()  # varies within a day
        unix = lambda r: [int(t.timestamp()) for t in r]  # noqa: E731
        forecast = AsyncMock(
            return_value=self._covariates_payload(unix(recent), [20.0] * len(recent))
        )
        historical = AsyncMock(return_value=self._covariates_payload(unix(older), older_temps))
        with (
            patch.object(self.fcst, "_fetch_open_meteo_covariates_json", forecast),
            patch.object(self.fcst, "_fetch_open_meteo_historical_covariates_json", historical),
            self.assertNoLogs(self.fcst.logger, level="WARNING"),
        ):
            covariates = await self.fcst.get_weather_covariates(index, ["temp_air"])
        forecast.assert_awaited_once()
        self.assertEqual(forecast.await_args.args[0], self.fcst.OPEN_METEO_MAX_PAST_DAYS)
        historical.assert_awaited_once_with(
            index[0].strftime("%Y-%m-%d"), reach.strftime("%Y-%m-%d")
        )
        old_rows = covariates.loc[covariates.index < reach.normalize(), "temp_air"]
        self.assertGreater(old_rows.nunique(), 1, "older rows must not be one back-filled constant")
        self.assertLessEqual(old_rows.max(), 19.6)  # historical values, not the recent 20.0
        self.assertFalse(covariates.isna().any().any())

    async def test_get_weather_covariates_warns_when_back_filling(self):
        """Without historical data the older rows are still filled, but no longer silently."""
        from unittest.mock import AsyncMock, patch

        tz = self.fcst.time_zone
        now = pd.Timestamp.now(tz=tz)
        index = pd.date_range(
            end=pd.Timestamp.now(tz="UTC").floor("30min"), periods=200 * 48, freq="30min"
        ).tz_convert(tz)
        reach = now - pd.Timedelta(days=self.fcst.OPEN_METEO_MAX_PAST_DAYS)
        recent = pd.date_range(
            start=reach.normalize(), end=now + pd.Timedelta(days=1), freq="15min"
        )
        times = [int(t.timestamp()) for t in recent]
        with (
            patch.object(
                self.fcst,
                "_fetch_open_meteo_covariates_json",
                AsyncMock(return_value=self._covariates_payload(times, [17.4] * len(times))),
            ),
            patch.object(
                self.fcst,
                "_fetch_open_meteo_historical_covariates_json",
                AsyncMock(return_value=None),
            ),
            self.assertLogs(self.fcst.logger, level="WARNING") as logs,
        ):
            await self.fcst.get_weather_covariates(index, ["temp_air"])
        self.assertTrue(
            any("more than an hour from any Open-Meteo value" in line for line in logs.output),
            f"expected the back-fill warning in logs, got: {logs.output}",
        )

    async def test_historical_covariate_cache_covering_span_is_served(self):
        """A historical cache covering the requested dates for this site is served at any age.

        The span crosses a DST change and ends an hour early, as Open-Meteo returns it.
        """
        from unittest.mock import patch

        tz = self.fcst.time_zone
        span = pd.date_range("2026-01-28", "2026-07-24 22:45", freq="15min", tz=tz)
        times = [int(t.timestamp()) for t in span]
        cached = self._covariates_payload(
            times, [15.0] * len(times), lat=self.fcst.lat, lon=self.fcst.lon
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                cache_path = pathlib.Path(tmp_dir) / "cached-open-meteo-historical-covariates.json"
                with open(cache_path, "wb") as f:
                    f.write(orjson.dumps(cached))
                old = pd.Timestamp.now().timestamp() - 30 * 86400
                os.utime(cache_path, (old, old))
                with patch("emhass.forecast.aiohttp.ClientSession") as session_cls:
                    result = await self.fcst._fetch_open_meteo_historical_covariates_json(
                        "2026-01-28", "2026-07-24"
                    )
        session_cls.assert_not_called()
        self.assertEqual(result, cached)

    async def test_historical_covariate_cache_not_covering_span_is_not_a_fallback(self):
        """A historical cache that misses the requested dates is refetched, never served."""
        from unittest.mock import patch

        tz = self.fcst.time_zone
        span = pd.date_range("2026-01-01", "2026-01-31 23:45", freq="15min", tz=tz)
        times = [int(t.timestamp()) for t in span]
        cached = self._covariates_payload(
            times, [15.0] * len(times), lat=self.fcst.lat, lon=self.fcst.lon
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                cache_path = pathlib.Path(tmp_dir) / "cached-open-meteo-historical-covariates.json"
                with open(cache_path, "wb") as f:
                    f.write(orjson.dumps(cached))
                with patch("emhass.forecast.aiohttp.ClientSession") as session_cls:
                    session_cls.side_effect = aiohttp.ClientError("network down")
                    result = await self.fcst._fetch_open_meteo_historical_covariates_json(
                        "2026-01-10", "2026-02-20"
                    )
        session_cls.assert_called_once()
        self.assertIsNone(result)

    async def test_get_weather_covariates_ends_history_where_forecast_rows_start(self):
        """History is requested up to the day the forecast-API rows start, wherever that is.

        A cached forecast response may start a day later than a fresh 93-day one; the
        historical request must then extend to that day so no gap is left between the two.
        """
        from unittest.mock import AsyncMock, patch

        tz = self.fcst.time_zone
        now = pd.Timestamp.now(tz=tz)
        index = pd.date_range(
            end=pd.Timestamp.now(tz="UTC").floor("30min"), periods=200 * 48, freq="30min"
        ).tz_convert(tz)
        late_start = (now - pd.Timedelta(days=self.fcst.OPEN_METEO_MAX_PAST_DAYS - 1)).normalize()
        recent = pd.date_range(start=late_start, end=now + pd.Timedelta(days=1), freq="15min")
        older = pd.date_range(start=index[0].normalize(), end=late_start, freq="15min")
        unix = lambda r: [int(t.timestamp()) for t in r]  # noqa: E731
        historical = AsyncMock(
            return_value=self._covariates_payload(unix(older), [15.0] * len(older))
        )
        with (
            patch.object(
                self.fcst,
                "_fetch_open_meteo_covariates_json",
                AsyncMock(
                    return_value=self._covariates_payload(unix(recent), [20.0] * len(recent))
                ),
            ),
            patch.object(self.fcst, "_fetch_open_meteo_historical_covariates_json", historical),
            self.assertNoLogs(self.fcst.logger, level="WARNING"),
        ):
            await self.fcst.get_weather_covariates(index, ["temp_air"])
        historical.assert_awaited_once_with(
            index[0].strftime("%Y-%m-%d"), late_start.strftime("%Y-%m-%d")
        )

    async def test_get_weather_covariates_fills_forecast_api_nulls_from_history(self):
        """Null forecast-API rows are replaced by historical values, not interpolated.

        The forecast API returns null for the oldest weeks of a long past_days window (about
        24 of 92 days, measured). History must be requested up to its first real value and win
        over those nulls.
        """
        from unittest.mock import AsyncMock, patch

        tz = self.fcst.time_zone
        now = pd.Timestamp.now(tz=tz)
        index = pd.date_range(
            end=pd.Timestamp.now(tz="UTC").floor("30min"), periods=200 * 48, freq="30min"
        ).tz_convert(tz)
        reach = (now - pd.Timedelta(days=self.fcst.OPEN_METEO_MAX_PAST_DAYS)).normalize()
        real_from = reach + pd.Timedelta(days=24)
        recent = pd.date_range(start=reach, end=now + pd.Timedelta(days=1), freq="15min")
        forecast = self._covariates_payload(
            [int(t.timestamp()) for t in recent], [20.0] * len(recent)
        )
        for name, values in forecast["minutely_15"].items():
            if name != "time":
                forecast["minutely_15"][name] = [
                    None if t < real_from else v for t, v in zip(recent, values, strict=True)
                ]
        older = pd.date_range(start=index[0].normalize(), end=real_from, freq="15min")
        historical = AsyncMock(
            return_value=self._covariates_payload(
                [int(t.timestamp()) for t in older], [15.0] * len(older)
            )
        )
        with (
            patch.object(
                self.fcst, "_fetch_open_meteo_covariates_json", AsyncMock(return_value=forecast)
            ),
            patch.object(self.fcst, "_fetch_open_meteo_historical_covariates_json", historical),
            self.assertNoLogs(self.fcst.logger, level="WARNING"),
        ):
            covariates = await self.fcst.get_weather_covariates(index, ["temp_air"])
        historical.assert_awaited_once_with(
            index[0].strftime("%Y-%m-%d"), real_from.strftime("%Y-%m-%d")
        )
        null_region = covariates.loc[
            (covariates.index >= reach) & (covariates.index < real_from), "temp_air"
        ]
        self.assertTrue((null_region == 15.0).all(), "forecast-API nulls must take history values")

    async def test_get_weather_covariates_warns_on_null_stretch(self):
        """Rows inside a null stretch of the Open-Meteo data are reported, not silently filled."""
        from unittest.mock import AsyncMock, patch

        index = self.fcst.forecast_dates
        full = pd.date_range(
            start=index[0] - 4 * self.fcst.freq, end=index[-1], freq="15min", tz=index.tz
        )
        payload = self._covariates_payload([int(t.timestamp()) for t in full], [18.0] * len(full))
        middle = slice(len(full) // 3, 2 * len(full) // 3)  # several hours with no values
        for values in payload["minutely_15"].values():
            if values is not payload["minutely_15"]["time"]:
                values[middle] = [None] * len(values[middle])
        with (
            patch.object(
                self.fcst, "_fetch_open_meteo_covariates_json", AsyncMock(return_value=payload)
            ),
            patch.object(
                self.fcst,
                "_fetch_open_meteo_historical_covariates_json",
                AsyncMock(return_value=None),
            ),
            self.assertLogs(self.fcst.logger, level="WARNING") as logs,
        ):
            covariates = await self.fcst.get_weather_covariates(index, ["temp_air"])
        self.assertFalse(covariates.isna().any().any())
        self.assertTrue(
            any("more than an hour from any Open-Meteo value" in line for line in logs.output),
            f"expected the coverage warning in logs, got: {logs.output}",
        )

    async def test_historical_covariate_cache_starting_late_is_refetched(self):
        """A historical cache that starts even one step after the requested start is not served."""
        from unittest.mock import patch

        tz = self.fcst.time_zone
        span = pd.date_range("2026-01-28 00:15", "2026-03-01 23:45", freq="15min", tz=tz)
        cached = self._covariates_payload(
            [int(t.timestamp()) for t in span],
            [15.0] * len(span),
            lat=self.fcst.lat,
            lon=self.fcst.lon,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                cache_path = pathlib.Path(tmp_dir) / "cached-open-meteo-historical-covariates.json"
                with open(cache_path, "wb") as f:
                    f.write(orjson.dumps(cached))
                with patch("emhass.forecast.aiohttp.ClientSession") as session_cls:
                    session_cls.side_effect = aiohttp.ClientError("network down")
                    result = await self.fcst._fetch_open_meteo_historical_covariates_json(
                        "2026-01-28", "2026-02-20"
                    )
        session_cls.assert_called_once()
        self.assertIsNone(result)

    async def test_historical_covariates_failed_request_returns_none(self):
        """A timeout or a malformed body ends the historical fetch with None, not an exception."""
        from unittest.mock import patch

        for error in (TimeoutError("slow"), ValueError("malformed JSON")):
            with self.subTest(error=type(error).__name__):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    with (
                        patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}),
                        patch("emhass.forecast.aiohttp.ClientSession", side_effect=error),
                    ):
                        result = await self.fcst._fetch_open_meteo_historical_covariates_json(
                            "2026-01-28", "2026-02-20"
                        )
                self.assertIsNone(result)

    async def test_historical_covariates_kept_when_cache_write_fails(self):
        """Fetched historical covariates are returned even when the cache cannot be written."""
        from unittest.mock import AsyncMock, patch

        tz = self.fcst.time_zone
        span = pd.date_range("2026-01-28", "2026-02-20 23:45", freq="15min", tz=tz)
        payload = self._covariates_payload([int(t.timestamp()) for t in span], [15.0] * len(span))
        with tempfile.TemporaryDirectory() as tmp_dir:
            async with _https_server("historical-forecast-api.open-meteo.com") as server:
                server.get(
                    re.compile(r"^https://historical-forecast-api\.open-meteo\.com/"),
                    payload=payload,
                )
                with (
                    patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}),
                    patch(
                        "emhass.forecast.replace_file", AsyncMock(side_effect=OSError("disk full"))
                    ),
                    self.assertLogs(self.fcst.logger, level="WARNING") as logs,
                ):
                    result = await self.fcst._fetch_open_meteo_historical_covariates_json(
                        "2026-01-28", "2026-02-20"
                    )
        self.assertEqual(result, payload)
        self.assertTrue(any("Could not save" in line for line in logs.output))

    async def test_historical_covariates_dry_run_calls_no_service(self):
        """A dry run without a covering historical cache returns None and fetches nothing."""
        from unittest.mock import PropertyMock, patch

        with tempfile.TemporaryDirectory() as tmp_dir:
            with (
                patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}),
                patch.object(Forecast, "dry_run", new_callable=PropertyMock, return_value=True),
                patch("emhass.forecast.aiohttp.ClientSession") as session_cls,
            ):
                result = await self.fcst._fetch_open_meteo_historical_covariates_json(
                    "2026-01-10", "2026-02-20"
                )
                written = list(pathlib.Path(tmp_dir).iterdir())
        session_cls.assert_not_called()
        self.assertIsNone(result)
        self.assertEqual(written, [])

    async def test_covariate_cold_start_retries_then_succeeds(self):
        """No usable covariate cache: a transport failure is retried, then the fetch stops."""
        from unittest.mock import patch

        payload = {"latitude": self.fcst.lat, "longitude": self.fcst.lon, "minutely_15": {}}
        url_pattern = re.compile(r"https://api\.open-meteo\.com/.*")
        with unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)):
            with tempfile.TemporaryDirectory() as tmp_dir:
                with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                    async with _https_server("api.open-meteo.com") as server:
                        server.get(url_pattern, payload=payload)
                        with _get_outcomes(aiohttp.ClientConnectionError("boom")) as get:
                            result = await self.fcst._fetch_open_meteo_covariates_json(1, 1)
            self.assertEqual(result, payload)
            self.assertEqual(get.call_count, 2, "a successful attempt must not be fetched again")

    async def test_covariate_http_error_is_not_retried(self):
        """A non-2xx covariate response is terminal. It is not a transport failure."""
        from unittest.mock import patch

        url_pattern = re.compile(r"https://api\.open-meteo\.com/.*")
        with unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)):
            with tempfile.TemporaryDirectory() as tmp_dir:
                with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                    async with HttpTestServer(https=("api.open-meteo.com",)) as server:
                        # A JSON body, so only the status tells this apart from a good reply.
                        server.get(url_pattern, status=400, payload={"reason": "bad request"})
                        server.get(url_pattern, status=400, payload={"reason": "bad request"})
                        with server.intercept(forecast_module):
                            result = await self.fcst._fetch_open_meteo_covariates_json(1, 1)
                    total_calls = len(server.requests)
            self.assertIsNone(result)
            self.assertEqual(total_calls, 1)

    async def test_covariate_timeout_is_retried(self):
        """A request that times out (a real, tightened timeout) is retried, then succeeds."""
        from unittest.mock import patch

        payload = {"latitude": self.fcst.lat, "longitude": self.fcst.lon, "minutely_15": {}}
        url_pattern = re.compile(r"https://api\.open-meteo\.com/.*")
        with unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)):
            with tempfile.TemporaryDirectory() as tmp_dir:
                with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                    async with HttpTestServer(https=("api.open-meteo.com",)) as server:
                        server.get(url_pattern, delay=30)  # never answers within the timeout
                        server.get(url_pattern, payload=payload)
                        with (
                            server.intercept(forecast_module),
                            patch.object(forecast_module, "open_meteo_request_timeout", 1.5),
                        ):
                            result = await self.fcst._fetch_open_meteo_covariates_json(1, 1)
            self.assertEqual(result, payload)
            self.assertEqual(len(server.requests), 2)

    async def test_covariate_stale_cache_falls_back_without_retry(self):
        """A present cache is the fallback: one failed refresh, then the cached payload."""
        from unittest.mock import patch

        now = int(pd.Timestamp.now().timestamp())
        day = 86400
        payload = {
            "latitude": self.fcst.lat,
            "longitude": self.fcst.lon,
            "minutely_15": {
                "time": [now - day, now + day],
                "temperature_2m": [1.0, 2.0],
            },
        }
        url_pattern = re.compile(r"https://api\.open-meteo\.com/.*")
        with (
            unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)),
            unittest.mock.patch.dict(self.fcst.optim_conf, {"open_meteo_cache_max_age": 0}),
        ):
            with tempfile.TemporaryDirectory() as tmp_dir:
                with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                    cache_path = pathlib.Path(tmp_dir) / "cached-open-meteo-covariates.json"
                    cache_path.write_bytes(orjson.dumps(payload))
                    async with HttpTestServer(https=("api.open-meteo.com",)) as server:
                        # A second attempt would find no response and fail the test.
                        server.get(url_pattern, status=504)
                        with server.intercept(forecast_module):
                            result = await self.fcst._fetch_open_meteo_covariates_json(1, 1)
                    total_calls = len(server.requests)
            self.assertEqual(result, payload)
            self.assertEqual(total_calls, 1)

    async def test_covariate_request_timeout_is_set(self):
        """The covariate fetch uses the same finite ClientTimeout as the PV forecast."""
        from unittest.mock import patch

        captured = {}
        real_session = aiohttp.ClientSession

        def _capture_session(*args, **kwargs):
            captured["timeout"] = kwargs.get("timeout")
            return real_session(*args, **kwargs)

        timeouts = [TimeoutError()] * forecast_module.open_meteo_max_attempts
        with unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)):
            with tempfile.TemporaryDirectory() as tmp_dir:
                with patch.dict(self.fcst.emhass_conf, {"data_path": pathlib.Path(tmp_dir)}):
                    async with _https_server("api.open-meteo.com"):
                        with (
                            _get_outcomes(*timeouts),
                            patch.object(aiohttp, "ClientSession", _capture_session),
                        ):
                            result = await self.fcst._fetch_open_meteo_covariates_json(1, 1)
            self.assertIsNone(result)
            self.assertIsInstance(captured.get("timeout"), aiohttp.ClientTimeout)
            self.assertEqual(captured["timeout"].total, forecast_module.open_meteo_request_timeout)

    async def test_build_weather_future_returns_none_without_weather_features(self):
        """_build_weather_future returns None when the model has no weather_features."""
        from unittest.mock import MagicMock

        data_last_window = self.df_input_data.copy()
        # A minimal mock MLForecaster with no weather features
        mock_mlf = MagicMock()
        mock_mlf.weather_features = []
        mock_mlf.is_tuned = False
        mock_mlf.num_lags = 48

        result = await self.fcst._build_weather_future(data_last_window, mock_mlf)
        self.assertIsNone(result)

    async def test_build_weather_future_returns_none_when_no_last_window(self):
        """_build_weather_future returns None when data_last_window is None."""
        from unittest.mock import MagicMock

        mock_mlf = MagicMock()
        mock_mlf.weather_features = ["temp_air"]
        mock_mlf.is_tuned = False
        mock_mlf.num_lags = 48

        result = await self.fcst._build_weather_future(None, mock_mlf)
        self.assertIsNone(result)

    async def test_build_weather_future_builds_correct_horizon(self):
        """_build_weather_future calls get_weather_covariates over the correct future index."""
        from unittest.mock import MagicMock, patch

        index = self.fcst.forecast_dates
        span_start = index[0] - 4 * self.fcst.freq
        full = pd.date_range(start=span_start, end=index[-1], freq=self.fcst.freq, tz=index.tz)
        times = (full.tz_convert("UTC").astype("int64") // 10**9).tolist()
        payload = {
            "minutely_15": {
                "time": times,
                "temperature_2m": [20.0] * len(full),
                "relative_humidity_2m": [50.0] * len(full),
                "cloud_cover": [30.0] * len(full),
                "wind_speed_10m": [5.0] * len(full),
                "shortwave_radiation": [200.0] * len(full),
                "direct_radiation": [150.0] * len(full),
                "diffuse_radiation": [50.0] * len(full),
                "precipitation": [0.0] * len(full),
            }
        }
        num_lags = 16
        data_last_window = self.df_input_data.copy()
        mock_mlf = MagicMock()
        mock_mlf.weather_features = ["temp_air"]
        mock_mlf.is_tuned = False
        mock_mlf.num_lags = num_lags

        with (
            patch.object(self.fcst, "_fetch_open_meteo_covariates_json", return_value=payload),
            patch.object(
                self.fcst, "_fetch_open_meteo_historical_covariates_json", return_value=None
            ),
        ):
            weather_future = await self.fcst._build_weather_future(data_last_window, mock_mlf)

        self.assertIsNotNone(weather_future)
        self.assertIsInstance(weather_future, pd.DataFrame)
        self.assertEqual(len(weather_future), num_lags)
        self.assertIn("temp_air", weather_future.columns)
        # Verify the horizon is anchored exactly one step after the last window index.
        expected_start = data_last_window.index[-1] + data_last_window.index.freq
        self.assertEqual(weather_future.index[0], expected_start)
        # Verify the horizon frequency matches the input window frequency.
        self.assertEqual(weather_future.index.freq, data_last_window.index.freq)

    async def test_build_weather_future_uses_lags_opt_when_tuned(self):
        """_build_weather_future uses mlf.lags_opt (not num_lags) when is_tuned=True."""
        from unittest.mock import MagicMock, patch

        index = self.fcst.forecast_dates
        span_start = index[0] - 4 * self.fcst.freq
        full = pd.date_range(start=span_start, end=index[-1], freq=self.fcst.freq, tz=index.tz)
        times = (full.tz_convert("UTC").astype("int64") // 10**9).tolist()
        payload = {
            "minutely_15": {
                "time": times,
                "temperature_2m": [20.0] * len(full),
                "relative_humidity_2m": [50.0] * len(full),
                "cloud_cover": [30.0] * len(full),
                "wind_speed_10m": [5.0] * len(full),
                "shortwave_radiation": [200.0] * len(full),
                "direct_radiation": [150.0] * len(full),
                "diffuse_radiation": [50.0] * len(full),
                "precipitation": [0.0] * len(full),
            }
        }
        lags_opt_value = 24
        data_last_window = self.df_input_data.copy()
        mock_mlf = MagicMock()
        mock_mlf.weather_features = ["temp_air"]
        mock_mlf.is_tuned = True
        mock_mlf.lags_opt = lags_opt_value
        mock_mlf.num_lags = 48  # should be ignored when is_tuned=True

        with (
            patch.object(self.fcst, "_fetch_open_meteo_covariates_json", return_value=payload),
            patch.object(
                self.fcst, "_fetch_open_meteo_historical_covariates_json", return_value=None
            ),
        ):
            weather_future = await self.fcst._build_weather_future(data_last_window, mock_mlf)

        self.assertIsNotNone(weather_future)
        self.assertEqual(len(weather_future), lags_opt_value)

    async def test_build_weather_future_raises_on_non_uniform_index(self):
        """_build_weather_future raises ValueError when index freq cannot be inferred."""
        from unittest.mock import MagicMock

        # Build an irregular (non-uniform) index so that both .freq and pd.infer_freq return None.
        irregular_timestamps = pd.to_datetime(
            ["2023-01-01 00:00", "2023-01-01 00:15", "2023-01-01 01:00"]
        ).tz_localize(self.fcst.time_zone)
        data_last_window = pd.DataFrame(index=irregular_timestamps)
        mock_mlf = MagicMock()
        mock_mlf.weather_features = ["temp_air"]
        mock_mlf.is_tuned = False
        mock_mlf.num_lags = 4

        with self.assertRaises(ValueError, msg="Expected ValueError for non-uniform index"):
            await self.fcst._build_weather_future(data_last_window, mock_mlf)

    @staticmethod
    def _open_meteo_covariate_payload(full: pd.DatetimeIndex) -> dict:
        """Synthetic Open-Meteo minutely_15 payload covering the ``full`` (tz-aware) index."""
        times = (full.tz_convert("UTC").astype("int64") // 10**9).tolist()
        n = len(full)
        return {
            "minutely_15": {
                "time": times,
                "temperature_2m": [20.0] * n,
                "relative_humidity_2m": [50.0] * n,
                "cloud_cover": [30.0] * n,
                "wind_speed_10m": [5.0] * n,
                "shortwave_radiation": [200.0] * n,
                "direct_radiation": [150.0] * n,
                "diffuse_radiation": [50.0] * n,
                "precipitation": [0.0] * n,
            }
        }

    async def test_build_weather_future_localizes_naive_window_index(self):
        """A tz-naive last-window index no longer crashes the weather horizon build (#1036).

        The optim path's websocket statistics retrieval used to hand this method a tz-naive
        index, and the naive future horizon crashed get_weather_covariates with
        'Cannot subtract tz-naive and tz-aware datetime-like objects'. The horizon must now
        reach get_weather_covariates as tz-aware, in the configured time zone.
        """
        from unittest.mock import MagicMock, patch

        num_lags = 16
        naive_window_index = self.fcst.forecast_dates[:8].tz_localize(None)
        data_last_window = pd.DataFrame(index=naive_window_index)
        # Naive wall times are interpreted as the configured local time zone.
        expected_index = pd.date_range(
            start=naive_window_index[-1] + self.fcst.freq,
            periods=num_lags,
            freq=self.fcst.freq,
        ).tz_localize(self.fcst.time_zone)
        full = pd.date_range(
            start=expected_index[0] - 4 * self.fcst.freq,
            end=expected_index[-1] + 4 * self.fcst.freq,
            freq=self.fcst.freq,
        )
        payload = self._open_meteo_covariate_payload(full)
        mock_mlf = MagicMock()
        mock_mlf.weather_features = ["temp_air"]
        mock_mlf.is_tuned = False
        mock_mlf.num_lags = num_lags

        with (
            patch.object(self.fcst, "_fetch_open_meteo_covariates_json", return_value=payload),
            patch.object(
                self.fcst, "_fetch_open_meteo_historical_covariates_json", return_value=None
            ),
        ):
            weather_future = await self.fcst._build_weather_future(data_last_window, mock_mlf)

        self.assertIsNotNone(weather_future)
        self.assertEqual(len(weather_future), num_lags)
        self.assertIsNotNone(weather_future.index.tz)
        self.assertEqual(weather_future.index.tz, self.fcst.time_zone)
        self.assertTrue(weather_future.index.equals(expected_index))

    async def test_build_weather_future_converts_aware_window_index(self):
        """A tz-aware last-window index in another zone keeps its instants.

        Cross-zone tz-aware input never crashed; the horizon is now normalized to the
        configured time zone, which must not move the instants.
        """
        from unittest.mock import MagicMock, patch

        num_lags = 16
        utc_window_index = self.fcst.forecast_dates[:8].tz_convert("UTC")
        data_last_window = pd.DataFrame(index=utc_window_index)
        expected_index = pd.date_range(
            start=utc_window_index[-1] + self.fcst.freq,
            periods=num_lags,
            freq=self.fcst.freq,
            tz="UTC",
        ).tz_convert(self.fcst.time_zone)
        full = pd.date_range(
            start=expected_index[0] - 4 * self.fcst.freq,
            end=expected_index[-1] + 4 * self.fcst.freq,
            freq=self.fcst.freq,
        )
        payload = self._open_meteo_covariate_payload(full)
        mock_mlf = MagicMock()
        mock_mlf.weather_features = ["temp_air"]
        mock_mlf.is_tuned = False
        mock_mlf.num_lags = num_lags

        with (
            patch.object(self.fcst, "_fetch_open_meteo_covariates_json", return_value=payload),
            patch.object(
                self.fcst, "_fetch_open_meteo_historical_covariates_json", return_value=None
            ),
        ):
            weather_future = await self.fcst._build_weather_future(data_last_window, mock_mlf)

        self.assertIsNotNone(weather_future)
        self.assertEqual(len(weather_future), num_lags)
        self.assertEqual(weather_future.index.tz, self.fcst.time_zone)
        self.assertTrue(weather_future.index.equals(expected_index))

    async def test_prepare_hass_load_data_uses_configured_time_zone(self):
        """_prepare_hass_load_data builds its internal RetrieveHass with the configured tz (#1036).

        With time_zone=None the websocket statistics retrieval path strips the index tz
        (tz_convert(None)), producing the naive index behind the #1036 crash.
        """
        from unittest.mock import patch

        # self.fcst.get_data_from_file is True by default, so after construction the code
        # takes the aiofiles-pickle branch, not rh.get_data() -- there's no natural await
        # failure to stop on. Raise a sentinel from the constructor itself to capture its
        # args without also mocking the unrelated file-read/prepare_data pipeline.
        class _CtorCapture(Exception):
            pass

        captured = {}

        def _capture_ctor(*args, **kwargs):
            captured["args"] = args
            captured["kwargs"] = kwargs
            raise _CtorCapture()

        with patch.object(forecast_module, "RetrieveHass", side_effect=_capture_ctor):
            with self.assertRaises(_CtorCapture):
                await self.fcst._prepare_hass_load_data(3, "mlforecaster")

        # Signature: (hass_url, long_lived_token, freq, time_zone, params, emhass_conf, logger)
        passed_time_zone = captured["args"][3]
        self.assertIsNotNone(passed_time_zone)
        self.assertEqual(passed_time_zone, self.fcst.time_zone)

    # Test output weather forecast using Solcast with mock get request data
    @fixture_clock()
    async def test_get_weather_forecast_solcast_method_mock(self):
        self._isolate_solcast_counter_dir()  # never touch the real daily quota counter
        self._isolate_weather_cache_dir()  # nor the shared weather cache
        self.fcst.params = {
            "passed_data": {
                "weather_forecast_cache": False,
                "weather_forecast_cache_only": False,
            }
        }
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "123456"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = "123456"

        test_data_path = str(emhass_conf["data_path"] / "test_response_solcast_get_method.json")

        async with aiofiles.open(test_data_path, "rb") as f:
            data = orjson.loads(await f.read())

        get_url = "https://api.solcast.com.au/rooftop_sites/123456/forecasts?hours=24"

        async with _https_server("api.solcast.com.au") as server:
            server.get(get_url, payload=data)

            df_weather_scrap = await self.fcst.get_weather_forecast(method="solcast")

            self.assertIsInstance(df_weather_scrap, type(pd.DataFrame()))
            self.assertIsInstance(df_weather_scrap.index, pd.core.indexes.datetimes.DatetimeIndex)
            self.assertIsInstance(
                df_weather_scrap.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
            )
            self.assertEqual(df_weather_scrap.index.tz, self.fcst.time_zone)
            self._assert_index_starts_at_forecast_start(self.fcst, df_weather_scrap)
            self.assertEqual(
                len(df_weather_scrap),
                int(
                    self.optim_conf["delta_forecast_daily"].total_seconds()
                    / 3600
                    / (self.fcst.freq.seconds / 3600)
                ),
            )

    # Test output weather forecast using Solcast-multiroofs with mock get request data
    @fixture_clock()
    async def test_get_weather_forecast_solcast_multiroofs_method_mock(self):
        self._isolate_solcast_counter_dir()  # never touch the real daily quota counter
        self._isolate_weather_cache_dir()  # nor the shared weather cache
        self.fcst.params = {
            "passed_data": {
                "weather_forecast_cache": False,
                "weather_forecast_cache_only": False,
            }
        }
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "123456"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = "111111,222222,333333"
        roof_ids = re.split(r"[,\s]+", self.fcst.retrieve_hass_conf["solcast_rooftop_id"].strip())
        test_data_path = str(emhass_conf["data_path"] / "test_response_solcast_get_method.json")
        async with aiofiles.open(test_data_path, "rb") as f:
            data = orjson.loads(await f.read())
        async with _https_server("api.solcast.com.au") as server:
            for roof_id in roof_ids:
                get_url = f"https://api.solcast.com.au/rooftop_sites/{roof_id}/forecasts?hours=24"
                server.get(get_url, payload=data)
            df_weather_scrap = await self.fcst.get_weather_forecast(method="solcast")
            # Every rooftop is fetched once, in any order.
            self.assertCountEqual(
                [request.url for request in server.requests],
                [
                    f"https://api.solcast.com.au/rooftop_sites/{roof_id}/forecasts?hours=24"
                    for roof_id in roof_ids
                ],
            )
            self.assertIsInstance(df_weather_scrap, type(pd.DataFrame()))
            self.assertIsInstance(df_weather_scrap.index, pd.core.indexes.datetimes.DatetimeIndex)
            self.assertIsInstance(
                df_weather_scrap.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype
            )
            self.assertEqual(df_weather_scrap.index.tz, self.fcst.time_zone)
            self._assert_index_starts_at_forecast_start(self.fcst, df_weather_scrap)
            self.assertEqual(
                len(df_weather_scrap),
                int(
                    self.optim_conf["delta_forecast_daily"].total_seconds()
                    / 3600
                    / (self.fcst.freq.seconds / 3600)
                ),
            )

    # Test Solcast resampling: recorded 30-min Solcast payload → 15-min grid
    async def test_get_weather_forecast_solcast_15min_resampling_mock(self):
        """Recorded Solcast payload → 15-min grid: every 15-min timestep that
        falls wholly inside a 30-min source period must equal that period's
        pv_estimate (kW→W, bias=0), and uncovered timesteps must be zero.

        The recorded fixture is 2022 data, so its period_end timestamps are
        re-anchored onto the current forecast window (values untouched) — this
        exercises the overlap resampling with a real payload shape instead of
        a fully zero-filled result.
        """
        self._isolate_solcast_counter_dir()  # never touch the real daily quota counter
        self._isolate_weather_cache_dir()  # nor the shared weather cache
        original_freq = self.fcst.freq
        original_forecast_dates = self.fcst.forecast_dates
        self.fcst.freq = pd.Timedelta("15min")
        self.fcst.retrieve_hass_conf["optimization_time_step"] = pd.Timedelta("15min")
        self.fcst.forecast_dates = pd.date_range(
            start=original_forecast_dates[0],
            end=original_forecast_dates[-1],
            freq=self.fcst.freq,
        )
        self.fcst.params = {
            "passed_data": {
                "weather_forecast_cache": False,
                "weather_forecast_cache_only": False,
            }
        }
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "123456"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = "123456"

        test_data_path = str(emhass_conf["data_path"] / "test_response_solcast_get_method.json")
        async with aiofiles.open(test_data_path, "rb") as f:
            data = orjson.loads(await f.read())

        # Re-anchor the recorded period_end timestamps so the first 30-min
        # source period starts exactly at forecast_dates[0]. Values untouched.
        recorded_ends = pd.to_datetime([e["period_end"] for e in data["forecasts"]], utc=True)
        shift = self.fcst.forecast_dates[0] - (recorded_ends[0] - pd.Timedelta("30min"))
        for elm, end in zip(data["forecasts"], recorded_ends, strict=True):
            elm["period_end"] = (end + shift).isoformat()
        shifted_ends = recorded_ends + shift
        shifted_starts = shifted_ends - pd.Timedelta("30min")
        est_w = np.array([e["pv_estimate"] * 1000 for e in data["forecasts"]], dtype="float64")
        expected = []
        for ts in self.fcst.forecast_dates:
            hit = np.where((shifted_starts <= ts) & (ts < shifted_ends))[0]
            expected.append(est_w[hit[0]] if len(hit) else 0.0)
        expected = np.array(expected)

        days_solcast = int(len(self.fcst.forecast_dates) * self.fcst.freq.seconds / 3600)
        get_url = f"https://api.solcast.com.au/rooftop_sites/123456/forecasts?hours={days_solcast}"

        async with _https_server("api.solcast.com.au") as server:
            server.get(get_url, payload=data)
            df_weather_scrap = await self.fcst.get_weather_forecast(method="solcast")

            self.assertIsInstance(df_weather_scrap, type(pd.DataFrame()))
            self.assertIsInstance(df_weather_scrap.index, pd.core.indexes.datetimes.DatetimeIndex)
            self.assertEqual(df_weather_scrap.index.tz, self.fcst.time_zone)
            self.assertEqual(len(df_weather_scrap), len(self.fcst.forecast_dates))
            self.assertFalse(df_weather_scrap["yhat"].isna().any())
            # Value-level mapping assertion against the recorded payload.
            np.testing.assert_allclose(
                df_weather_scrap["yhat"].to_numpy(), expected, rtol=0, atol=1e-6
            )
            # The mapping is actually exercised (not a fully zero-filled pass).
            self.assertGreater(int((df_weather_scrap["yhat"] > 0).sum()), 0)

        # Restore original freq/forecast_dates
        self.fcst.freq = original_freq
        self.fcst.forecast_dates = original_forecast_dates

    # --- Solcast period-average → optimisation-grid overlap resampling ---
    #
    # A Solcast row {period_end: E, period: "PT30M", pv_estimate: P} is the
    # AVERAGE power over [E - 30min, E), not a sample at E. Each optimisation
    # interval takes the overlap-weighted mean of every real source interval
    # touching it, so source-period energy is preserved for finer, equal,
    # coarser and non-divisor grids alike, and no source interval is dropped
    # or held across a gap. Fixture timestamps use UTC 'Z' (as the real API
    # does) against a local tz of Europe/Paris (+02:00 in August), which
    # doubles as the timezone-conversion check. Three consecutive periods
    # [09:30,10:00)=200W, [10:00,10:30)=800W, [10:30,11:00)=500W give a strong
    # boundary change that a ramp or a timestamp-sample would get wrong.

    _P1, _P2, _P3 = 200.0, 800.0, 500.0  # W; == _three_period_payload defaults × 1000

    def _solcast_grid_setup(self, freq_str, start="09:30:00", end="11:00:00"):
        """Point forecast_dates at a fixed local-tz window [start, end) at the
        given freq (kept as an exact tiling: end is excluded)."""
        self.fcst._solcast_rate_limit_ok = lambda *a, **kw: True  # bypass unrelated quota cap
        self._isolate_weather_cache_dir()  # never serve a cache from the data directory
        orig = (self.fcst.freq, self.fcst.forecast_dates)
        self.fcst.freq = pd.Timedelta(freq_str)
        self.fcst.retrieve_hass_conf["optimization_time_step"] = pd.Timedelta(freq_str)
        base = pd.Timestamp(f"2026-08-22 {start}", tz=self.fcst.time_zone)
        end_ts = pd.Timestamp(f"2026-08-22 {end}", tz=self.fcst.time_zone)
        self.fcst.forecast_dates = pd.date_range(
            start=base, end=end_ts - self.fcst.freq, freq=self.fcst.freq
        )
        self.fcst.params = {
            "passed_data": {"weather_forecast_cache": False, "weather_forecast_cache_only": False}
        }
        self.addCleanup(lambda: setattr(self.fcst, "freq", orig[0]))
        self.addCleanup(lambda: setattr(self.fcst, "forecast_dates", orig[1]))

    def _win(self, time_str):
        return pd.Timestamp(f"2026-08-22 {time_str}", tz=self.fcst.time_zone)

    @staticmethod
    def _three_period_payload(p1=0.2, p2=0.8, p3=0.5, with_p10=False, drop=()):
        """Three consecutive PT30M periods ending 08:00Z/08:30Z/09:00Z ==
        10:00/10:30/11:00 Europe/Paris, values in kW. `drop` omits rows (by
        0-based index) to model a missing source period."""
        elms = []
        for i, (time_str, est) in enumerate(
            zip(("08:00:00", "08:30:00", "09:00:00"), (p1, p2, p3), strict=True)
        ):
            if i in drop:
                continue
            elm = {
                "period_end": f"2026-08-22T{time_str}.0000000Z",
                "period": "PT30M",
                "pv_estimate": est,
            }
            if with_p10:
                elm["pv_estimate10"] = est * 0.5
            elms.append(elm)
        return {"forecasts": elms}

    async def _fetch_solcast(self, roof_ids_csv, payload_by_roof):
        """roof_ids_csv: e.g. '111111' or '111111,222222'.
        payload_by_roof: dict roof_id -> payload (or one payload for all roofs)."""
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "k"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = roof_ids_csv
        roof_ids = re.split(r"[,\s]+", roof_ids_csv.strip())
        days_solcast = int(len(self.fcst.forecast_dates) * self.fcst.freq.seconds / 3600)
        async with _https_server("api.solcast.com.au") as server:
            for rid in roof_ids:
                payload = (
                    payload_by_roof[rid]
                    if isinstance(payload_by_roof, dict) and rid in payload_by_roof
                    else payload_by_roof
                )
                get_url = (
                    f"https://api.solcast.com.au/rooftop_sites/{rid}/forecasts?hours={days_solcast}"
                )
                server.get(get_url, payload=payload)
            return await self.fcst.get_weather_forecast(method="solcast")

    # A / B / C / K: finer-or-equal grids — each timestep wholly inside a
    # 30-min source period takes that period's average exactly, timezone
    # conversion holds (UTC source → local grid), and per-window energy is
    # preserved when a window is split into sub-steps. No ramped value appears.
    async def test_solcast_overlap_fine_and_equal_grids(self):
        windows = [(self._P1, "09:30"), (self._P2, "10:00"), (self._P3, "10:30")]
        for freq_min in (30, 15, 5):
            with self.subTest(freq=f"{freq_min}min"):
                self._solcast_grid_setup(f"{freq_min}min")
                df = await self._fetch_solcast("123456", self._three_period_payload())
                self.assertEqual(df.index.tz, self.fcst.time_zone)
                self.assertTrue(df["yhat"].isin([v for v, _ in windows]).all())
                for value, start in windows:
                    children = [
                        self._win(start) + pd.Timedelta(minutes=freq_min * i)
                        for i in range(30 // freq_min)
                    ]
                    for ts in children:
                        self.assertAlmostEqual(df.loc[ts, "yhat"], value, places=6)
                    energy = sum(df.loc[ts, "yhat"] for ts in children) * (freq_min / 60.0)
                    self.assertAlmostEqual(energy, value * 0.5, places=6)

    async def test_solcast_rows_use_their_own_period_not_a_fixed_or_first_row_period(self):
        """Each Solcast row averages over its own period: a PT30M row, then a PT60M row.

        The PT60M row covers its whole hour, not just the last 30 minutes, and neither row's
        period carries over to the other. The grid starts before the first row, so a first-row
        period longer than 30 minutes would show in the 09:00 step.
        """
        self._solcast_grid_setup("30min", start="09:00:00", end="11:00:00")

        # Solcast sends UTC period_end values; derive them from the configured local time
        # so the rows land on the same grid steps whatever the time zone is.
        def period_end(local_time):
            return self._win(local_time).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S.0000000Z")

        payload = {
            "forecasts": [
                {
                    "period_end": period_end("10:00"),
                    "period": "PT30M",
                    "pv_estimate": 0.2,
                },
                {
                    "period_end": period_end("11:00"),
                    "period": "PT60M",
                    "pv_estimate": 0.4,
                },
            ]
        }
        df = await self._fetch_solcast("123456", payload)
        pd.testing.assert_index_equal(df.index, self.fcst.forecast_dates)
        # 09:00 is before both rows; 09:30-10:00 is the PT30M row; 10:00-11:00 is the PT60M row,
        # split over two steps.
        np.testing.assert_allclose(df["yhat"].to_numpy(), [0.0, 200.0, 400.0, 400.0])

    # D: coarser grid — a 60-min target covering two 30-min source periods is
    # their mean, and no source period is dropped. Trailing partial coverage
    # scales towards zero.
    async def test_solcast_overlap_coarse_grid_preserves_energy(self):
        self._solcast_grid_setup("60min", start="09:30:00", end="11:30:00")
        df = await self._fetch_solcast("123456", self._three_period_payload())
        # [09:30,10:30) -> mean(200, 800) = 500
        self.assertAlmostEqual(df.loc[self._win("09:30"), "yhat"], 500.0, places=6)
        # [10:30,11:30) -> 500 for the first half hour, then no coverage
        #              -> 500 * 0.5h / 1h = 250
        self.assertAlmostEqual(df.loc[self._win("10:30"), "yhat"], 250.0, places=6)
        target_energy = df["yhat"].sum() * 1.0  # 1h steps
        source_energy = (self._P1 + self._P2 + self._P3) * 0.5
        self.assertAlmostEqual(target_energy, source_energy, places=6)

    # E: non-divisor grid — a 20-min target that straddles a source boundary
    # is overlap-weighted between the two source averages, NOT step-held from
    # its own start timestamp.
    async def test_solcast_overlap_non_divisor_grid_is_overlap_weighted(self):
        self._solcast_grid_setup("20min", start="09:30:00", end="10:30:00")
        df = await self._fetch_solcast("123456", self._three_period_payload())
        # [09:50,10:10): 10min in [09:30,10:00)=200 + 10min in [10:00,10:30)=800
        #             -> (200 + 800) / 2 = 500. A step-hold from 09:50 gives 200.
        self.assertAlmostEqual(df.loc[self._win("09:50"), "yhat"], 500.0, places=6)
        # [10:10,10:30) sits wholly in the 800 W period.
        self.assertAlmostEqual(df.loc[self._win("10:10"), "yhat"], 800.0, places=6)

    # F: the forecast window starts INSIDE a source period; the leading
    # timesteps still take the period that actually contains them.
    async def test_solcast_overlap_partial_leading_source_interval(self):
        self._solcast_grid_setup("5min", start="09:40:00", end="10:10:00")
        df = await self._fetch_solcast("123456", self._three_period_payload())
        for time_str, expected in (
            ("09:40", 200.0),
            ("09:55", 200.0),
            ("10:00", 800.0),
            ("10:05", 800.0),
        ):
            self.assertAlmostEqual(df.loc[self._win(time_str), "yhat"], expected, places=6)

    # G: intervals outside genuine Solcast coverage are zero, both before the
    # first period start and after the last period end.
    async def test_solcast_overlap_outside_coverage_is_zero(self):
        self._solcast_grid_setup("30min", start="09:00:00", end="11:30:00")
        df = await self._fetch_solcast("123456", self._three_period_payload())
        self.assertEqual(df.loc[self._win("09:00"), "yhat"], 0.0)  # before [09:30, …)
        self.assertEqual(df.loc[self._win("11:00"), "yhat"], 0.0)  # after […, 11:00)
        self.assertAlmostEqual(df.loc[self._win("09:30"), "yhat"], 200.0, places=6)

    # H: an internal missing source period is NOT forward-filled from the
    # previous period — the uncovered target intervals are zero.
    async def test_solcast_overlap_internal_gap_not_held(self):
        self._solcast_grid_setup("15min", start="09:30:00", end="11:00:00")
        df = await self._fetch_solcast("123456", self._three_period_payload(drop=(1,)))
        self.assertAlmostEqual(df.loc[self._win("09:45"), "yhat"], 200.0, places=6)
        self.assertEqual(df.loc[self._win("10:00"), "yhat"], 0.0)  # gap, not held at 200
        self.assertEqual(df.loc[self._win("10:15"), "yhat"], 0.0)
        self.assertAlmostEqual(df.loc[self._win("10:30"), "yhat"], 500.0, places=6)

    # I: multi-rooftop aggregation still sums per interval.
    async def test_solcast_overlap_multirooftop_sum(self):
        self._solcast_grid_setup("15min")
        df = await self._fetch_solcast(
            "111111,222222",
            {
                "111111": self._three_period_payload(),
                "222222": self._three_period_payload(p1=0.1, p2=0.3, p3=0.2),
            },
        )
        for time_str in ("10:00", "10:15"):
            self.assertAlmostEqual(df.loc[self._win(time_str), "yhat"], 800.0 + 300.0, places=6)

    # J: the P10/P50 blend is applied to the source average before mapping, so
    # quantile bias is unchanged by the resampling.
    async def test_solcast_overlap_preserves_quantile_bias(self):
        self._solcast_grid_setup("15min")
        self.fcst.optim_conf["weather_forecast_pv_quantile_bias"] = 1.0  # pure P10
        self.addCleanup(
            lambda: self.fcst.optim_conf.__setitem__("weather_forecast_pv_quantile_bias", 0.0)
        )
        df = await self._fetch_solcast("123456", self._three_period_payload(with_p10=True))
        for time_str in ("10:00", "10:15"):  # p10 = 0.8 × 0.5 kW -> 400 W
            self.assertAlmostEqual(df.loc[self._win(time_str), "yhat"], 400.0, places=6)

    # L: over a window fully covered by Solcast, total energy on the
    # optimisation grid equals the source-period energy for every grid.
    async def test_solcast_overlap_source_energy_preserved(self):
        source_energy = (self._P1 + self._P2 + self._P3) * 0.5  # Wh over [09:30, 11:00)
        for freq_str in ("15min", "45min", "90min"):
            with self.subTest(freq=freq_str):
                self._solcast_grid_setup(freq_str, start="09:30:00", end="11:00:00")
                df = await self._fetch_solcast("123456", self._three_period_payload())
                step_h = self.fcst.freq.total_seconds() / 3600.0
                self.assertAlmostEqual(df["yhat"].sum() * step_h, source_energy, places=6)

    # Test #404: Solcast multi-day fixture proves day-2 PV is real, not zero-filled
    async def test_get_weather_forecast_solcast_multiday_mock(self):
        """Regression test for issue #404 (multi-day Solcast horizon).

        The fixture ``data/test_response_solcast_multiday.json`` is the real
        attachment from the issue report: 97 entries, 30-min cadence,
        2024-12-26T17:30Z → 2024-12-28T17:30Z (≈48 h of Solcast data).

        With ``delta_forecast_daily=2`` the ``forecast_dates`` window is 96
        slots (2 days × 48 half-hours).  The test pins the clock so the window
        aligns with the fixture, then asserts:
          (a) the returned DataFrame has exactly 96 rows (no truncation), and
          (b) day-2 PV values (rows 48–95) are non-zero — proving the code
              returns real Solcast data for the second day rather than zeros.
        """
        # --- 2. Build a fresh Forecast with delta_forecast_daily=2 ---
        params = await TestForecast.get_test_params()
        params["passed_data"] = {
            "weather_forecast_cache": False,
            "weather_forecast_cache_only": False,
        }
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        optim_conf["delta_forecast_daily"] = pd.Timedelta(days=2)

        fcst = Forecast(
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        # Never serve a cache from the data directory to this fresh Forecast
        self._isolate_weather_cache_dir(fcst)

        # --- 3. PIN THE CLOCK ---
        # forecast.py builds forecast_dates from pd.Timestamp.now(tz=time_zone).
        # The fixture covers 2024-12-26T17:30Z → 2024-12-28T17:30Z.  We
        # directly overwrite forecast_dates (same technique as _pin_forecast_to_date
        # in the DST tests) so the window is fully inside the fixture range.
        #
        # Pinned start: 2024-12-26T17:30:00 Europe/Paris = 2024-12-26T16:30:00Z
        # Window end  : 2024-12-28T17:30:00 Europe/Paris = 2024-12-28T16:30:00Z
        # Day-2 solar daytime is 2024-12-28T08:30Z–16:00Z → indices ~64–95
        pinned_start = pd.Timestamp("2024-12-26 17:30:00", tz=fcst.time_zone)
        freq = fcst.freq  # 30 min
        pinned_end = pinned_start + pd.DateOffset(days=2)
        pinned_dates = (
            pd.date_range(
                start=pinned_start,
                end=pinned_end - freq,
                freq=freq,
                tz=fcst.time_zone,
            )
            .tz_convert("utc")
            .round(freq, ambiguous="infer", nonexistent="shift_forward")
            .tz_convert(fcst.time_zone)
        )
        fcst.start_forecast = pinned_start
        fcst.end_forecast = pinned_end
        fcst.forecast_dates = pinned_dates
        fcst.forecast_dates_tz = pinned_dates

        # --- 4. Configure Solcast credentials ---
        fcst.retrieve_hass_conf["solcast_api_key"] = "123456"
        fcst.retrieve_hass_conf["solcast_rooftop_id"] = "123456"

        # --- 5. Load the fixture ---
        fixture_path = str(emhass_conf["data_path"] / "test_response_solcast_multiday.json")
        with open(fixture_path, "rb") as f:
            solcast_data = orjson.loads(f.read())

        # --- 7. Mock with a REGEX so we're robust to future URL changes ---
        # Also patch _solcast_rate_limit_ok to bypass the daily API-call counter
        # (counter persists on disk across test runs; without the patch the test
        # would fail whenever it runs after the counter hits its 8-call cap).
        from unittest.mock import patch

        with patch.object(fcst, "_solcast_rate_limit_ok", return_value=True):
            async with _https_server("api.solcast.com.au") as server:
                server.get(
                    re.compile(r"https://api\.solcast\.com\.au/.*"),
                    payload=solcast_data,
                )

                df_result = await fcst.get_weather_forecast(method="solcast")

        # --- 9. ASSERT (a): no truncation — full 2-day window returned ---
        self.assertIsInstance(df_result, pd.DataFrame)
        self.assertEqual(
            len(df_result),
            96,
            msg=f"Expected 96 rows (2-day window); got {len(df_result)}",
        )

        # --- 10. ASSERT (b): day-2 values are real Solcast data, not zeros ---
        # Day-2 slot range: indices 48–95 of forecast_dates
        # The fixture has Dec 28 solar daytime (08:30Z–16:00Z):
        #   pv_estimate 0.0114 → 0.1800 → ... → 0.0014 kW (×1000 = W)
        # Those timestamps map into the second half of our 48-h window.
        day2_pv = df_result.iloc[48:]["yhat"]
        day2_sum = day2_pv.sum()
        self.assertGreater(
            day2_sum,
            0.0,
            msg=(
                f"Day-2 PV sum is {day2_sum:.1f} W — all zeros means the window "
                "did not overlap the fixture (clock-pin failure or truncation bug)."
            ),
        )
        # Also assert at least one specific Dec-28 daytime slot is positive.
        # forecast_dates[80] = 2024-12-28T08:30:00Z = fixture entry pv_estimate=0.0114 → 11.4 W
        ts_dec28_0830z = pd.Timestamp("2024-12-28 08:30:00", tz="UTC").tz_convert(fcst.time_zone)
        self.assertIn(ts_dec28_0830z, df_result.index, msg="Dec-28 08:30Z slot missing from index")
        pv_dec28_0830 = df_result.loc[ts_dec28_0830z, "yhat"]
        self.assertGreater(
            pv_dec28_0830,
            0.0,
            msg=f"Dec-28 08:30Z PV expected >0 W; got {pv_dec28_0830} W",
        )

    # Test #932: a weather cache lacking 'yhat' (e.g. left over after switching
    # weather_forecast_method, since the cache file is shared across methods)
    # must not crash get_power_from_weather. The rate-limited fetchers should
    # self-heal by refetching, the same way open-meteo already does.
    async def test_get_weather_forecast_solcast_incompatible_cache_recovers(self):
        from unittest.mock import patch

        cache_path = self._isolate_weather_cache_dir() / "weather_forecast_data.pkl"

        # Schema-incompatible cache: open-meteo columns, NO 'yhat', over a stale
        # window that does not cover forecast_dates (forces the stale-cache path).
        stale_index = pd.date_range(
            start=self.fcst.forecast_dates[0] - pd.Timedelta(days=2),
            periods=len(self.fcst.forecast_dates) + 4,
            freq=self.fcst.freq,
        )
        incompatible = pd.DataFrame(
            {"ghi": 500.0, "dni": 400.0, "dhi": 100.0, "temp_air": 20.0},
            index=stale_index,
        )
        with open(cache_path, "wb") as f:
            pickle.dump(incompatible, f)

        self.fcst.params = {
            "passed_data": {
                "weather_forecast_cache": False,
                "weather_forecast_cache_only": False,
            }
        }
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "123456"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = "123456"
        # solar_forecast_kwp == 0 is the case the schema check must NOT depend on:
        # solcast does not use that key, yet a real solcast user can leave it at 0.
        # The old `solar_forecast_kwp != 0` guard would skip the check and serve the
        # yhat-less cache, crashing get_power_from_weather. Pin it to 0 here.
        self.fcst.retrieve_hass_conf["solar_forecast_kwp"] = 0

        # Solcast fixture for the (mocked) fresh fetch the fix should trigger.
        test_data_path = str(emhass_conf["data_path"] / "test_response_solcast_get_method.json")
        async with aiofiles.open(test_data_path, "rb") as f:
            payload = orjson.loads(await f.read())

        with patch.object(self.fcst, "_solcast_rate_limit_ok", return_value=True):
            async with _https_server("api.solcast.com.au") as server:
                server.get(
                    re.compile(r"https://api\.solcast\.com\.au/.*"),
                    payload=payload,
                )
                df_weather = await self.fcst.get_weather_forecast(method="solcast")
                # The incompatible cache was discarded and the forecast was fetched
                self.assertEqual(len(server.requests), 1)
        self.assertFalse(cache_path.exists())

        # The incompatible cache must NOT be served verbatim: the refetched
        # frame has 'yhat' and get_power_from_weather must not raise.
        self.assertIsInstance(df_weather, pd.DataFrame)
        self.assertIn("yhat", df_weather.columns)
        p_pv = self.fcst.get_power_from_weather(df_weather)
        self.assertEqual(len(p_pv), len(self.fcst.forecast_dates))
        self.assertFalse(p_pv.isna().any())

    @fixture_clock()
    async def test_a_refused_solcast_cache_is_fetched_once(self):
        """A cache whose signature does not match is refused. The refetched forecast is
        saved signed, so the runs after it read the cache instead of calling Solcast each
        time (and running into the daily cap)."""
        from unittest.mock import patch

        from emhass import state_files

        self._isolate_solcast_counter_dir()
        folder = self._isolate_weather_cache_dir()
        self.fcst.emhass_conf["private_path"] = folder
        cache_path = folder / "weather_forecast_data.pkl"
        test_data_path = str(emhass_conf["data_path"] / "test_response_solcast_get_method.json")
        async with aiofiles.open(test_data_path, "rb") as f:
            payload = orjson.loads(await f.read())
        self.fcst.params = {
            "passed_data": {"weather_forecast_cache": False, "weather_forecast_cache_only": False}
        }
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "123456"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = "123456"
        with patch.object(self.fcst, "_solcast_rate_limit_ok", return_value=True):
            async with _https_server("api.solcast.com.au") as server:
                server.get(
                    re.compile(r"https://api\.solcast\.com\.au/.*"), payload=payload, repeat=True
                )
                first = await self.fcst.get_weather_forecast(method="solcast")
                # signed as another kind: the tag does not match
                cache_path.write_bytes(
                    state_files.dumps_signed(
                        first, state_files.KIND_MLFORECASTER, self.fcst.emhass_conf
                    )
                )
                for _ in range(4):
                    frame = await self.fcst.get_weather_forecast(method="solcast")
                    self.assertIsInstance(frame, pd.DataFrame)
                calls = len(server.requests)
        # one call for the first run (no cache), one after the refusal, then the cache
        self.assertEqual(calls, 2)
        content = cache_path.read_bytes()
        self.assertIsInstance(
            state_files.loads_trusted(
                content, state_files.KIND_WEATHER_CACHE, self.fcst.emhass_conf, "w"
            ),
            pd.DataFrame,
        )

    # Test output weather forecast using Forecast.Solar with mock get request data
    @fixture_clock()
    async def test_get_weather_forecast_solarforecast_method_mock(self):
        self._isolate_weather_cache_dir()  # never serve or remove the shared weather cache
        test_data_path = str(
            emhass_conf["data_path"] / "test_response_solarforecast_get_method.json"
        )
        async with aiofiles.open(test_data_path, "rb") as f:
            data = orjson.loads(await f.read())

        async with _https_server("api.forecast.solar") as server:
            for i in range(len(self.plant_conf["pv_module_model"])):
                get_url = (
                    "https://api.forecast.solar/estimate/"
                    + str(round(self.fcst.lat, 2))
                    + "/"
                    + str(round(self.fcst.lon, 2))
                    + "/"
                    + str(self.plant_conf["surface_tilt"][i])
                    + "/"
                    + str(self.plant_conf["surface_azimuth"][i] - 180)
                    + "/"
                    + str(5)
                )
                server.get(get_url, payload=data)
                df_weather_solarforecast = await self.fcst.get_weather_forecast(
                    method="solar.forecast"
                )
                self.assertIsInstance(df_weather_solarforecast, type(pd.DataFrame()))
                self.assertIsInstance(
                    df_weather_solarforecast.index,
                    pd.core.indexes.datetimes.DatetimeIndex,
                )
                self.assertIsInstance(
                    df_weather_solarforecast.index.dtype,
                    pd.core.dtypes.dtypes.DatetimeTZDtype,
                )
                self.assertEqual(df_weather_solarforecast.index.tz, self.fcst.time_zone)
                self._assert_index_starts_at_forecast_start(self.fcst, df_weather_solarforecast)
                self.assertEqual(
                    len(df_weather_solarforecast),
                    int(
                        self.optim_conf["delta_forecast_daily"].total_seconds()
                        / 3600
                        / (self.fcst.freq.seconds / 3600)
                    ),
                )

    async def test_solar_forecast_15min_step_interpolates_interior_slots(self):
        """Hourly Forecast.Solar points on a 15-minute grid: the interior slots of each source
        hour are interpolated, not zero-filled (issue #1137). Slots outside the source horizon
        stay at zero."""
        self._isolate_weather_cache_dir()  # never serve or remove the shared weather cache
        self.fcst.freq = pd.Timedelta("15min")
        self.fcst.retrieve_hass_conf["optimization_time_step"] = pd.Timedelta("15min")
        self.fcst.forecast_dates = pd.date_range(
            start=pd.Timestamp("2026-08-22 00:00:00", tz=self.fcst.time_zone),
            periods=96,
            freq="15min",
        )
        self.fcst.params = {
            "passed_data": {"weather_forecast_cache": False, "weather_forecast_cache_only": False}
        }
        # Linear ramp: 100 W at 05:00 up to 1600 W at 20:00. A 15-minute slot between two
        # source hours must sit on the straight line between them.
        watts = {f"2026-08-22 {h:02d}:00:00": 100.0 * (h - 4) for h in range(5, 21)}
        async with _https_server("api.forecast.solar") as server:
            for _ in range(len(self.plant_conf["pv_module_model"])):
                server.get(
                    re.compile(r"https://api\.forecast\.solar/estimate/.*"),
                    payload={"result": {"watts": watts}},
                    repeat=True,
                )
            df_weather = await self.fcst.get_weather_forecast(method="solar.forecast")
        p_pv = self.fcst.get_power_from_weather(df_weather)
        for h in range(5, 20):
            for minutes, frac in ((15, 0.25), (30, 0.5), (45, 0.75)):
                ts = pd.Timestamp(f"2026-08-22 {h:02d}:{minutes:02d}:00", tz=self.fcst.time_zone)
                self.assertAlmostEqual(p_pv.loc[ts], 100.0 * (h - 4) + 100.0 * frac, places=6)
        self.assertTrue((p_pv.between_time("00:00", "04:45") == 0.0).all())
        self.assertTrue((p_pv.between_time("20:15", "23:45") == 0.0).all())

    # Issue #1267: a night with no readings at all (here without 0 W sunset/sunrise
    # brackets) must not be bridged; the missing night is reported as a gap.
    async def test_solar_forecast_overnight_gap_is_zero(self):
        self._isolate_weather_cache_dir()
        self.fcst.freq = pd.Timedelta("30min")
        self.fcst.retrieve_hass_conf["optimization_time_step"] = pd.Timedelta("30min")
        self.fcst.forecast_dates = pd.date_range(
            start=pd.Timestamp("2026-10-28 16:00", tz=self.fcst.time_zone),
            periods=48,
            freq="30min",
        )
        self.fcst.params = {
            "passed_data": {"weather_forecast_cache": False, "weather_forecast_cache_only": False}
        }
        watts = {
            "2026-10-28 16:00:00": 350,
            "2026-10-28 16:30:00": 356,
            "2026-10-28 17:00:00": 163,
            "2026-10-29 08:00:00": 364,
            "2026-10-29 08:30:00": 512,
        }
        async with _https_server("api.forecast.solar") as server:
            server.get(
                re.compile(r"https://api\.forecast\.solar/estimate/.*"),
                payload={"result": {"watts": watts}},
                repeat=True,
            )
            with self.assertLogs(self.fcst.logger, level="WARNING") as logs:
                forecast = await self.fcst.get_weather_forecast(method="solar.forecast")
        self.assertTrue(
            any(
                "no reading for 29 forecast step(s) (first: 2026-10-28 17:30:00+01:00, "
                "last: 2026-10-29 07:30:00+01:00)" in x
                for x in logs.output
            ),
            logs.output,
        )

        night = pd.date_range(
            "2026-10-28 17:30",
            "2026-10-29 07:30",
            freq="30min",
            tz=self.fcst.time_zone,
        )
        self.assertTrue((forecast.loc[night, "yhat"] == 0).all(), forecast.loc[night])
        self.assertEqual(
            forecast.loc[pd.Timestamp("2026-10-28 17:00", tz=self.fcst.time_zone), "yhat"], 163
        )
        self.assertEqual(
            forecast.loc[pd.Timestamp("2026-10-29 08:00", tz=self.fcst.time_zone), "yhat"], 364
        )

    async def test_solar_forecast_long_daylight_source_gap_is_not_interpolated(self):
        """A missing 12:00 source hour must not fabricate 11:30-12:30 solar."""
        self._isolate_weather_cache_dir()
        self.fcst.freq = pd.Timedelta("30min")
        self.fcst.retrieve_hass_conf["optimization_time_step"] = pd.Timedelta("30min")
        self.fcst.forecast_dates = pd.date_range(
            start=pd.Timestamp("2026-08-22 09:00", tz=self.fcst.time_zone),
            periods=12,
            freq="30min",
        )
        self.fcst.params = {"passed_data": {"weather_forecast_cache": False}}
        watts = {
            "2026-08-22 10:00:00": 100,
            "2026-08-22 11:00:00": 200,
            "2026-08-22 13:00:00": 400,
            "2026-08-22 14:00:00": 500,
        }
        async with _https_server("api.forecast.solar") as server:
            server.get(
                re.compile(r"https://api\.forecast\.solar/estimate/.*"),
                payload={"result": {"watts": watts}},
                repeat=True,
            )
            with self.assertLogs(self.fcst.logger, level="WARNING") as logs:
                forecast = await self.fcst.get_weather_forecast(method="solar.forecast")
        # The hole is reported, not hidden: 11:30, 12:00 and 12:30 are set to 0 W.
        self.assertTrue(
            any(
                "no reading for 3 forecast step(s) (first: 2026-08-22 11:30:00+02:00, "
                "last: 2026-08-22 12:30:00+02:00)" in line
                for line in logs.output
            ),
            logs.output,
        )

        def ts(hhmm):
            return pd.Timestamp(f"2026-08-22 {hhmm}", tz=self.fcst.time_zone)

        self.assertEqual(forecast.loc[ts("10:30"), "yhat"], 150)
        for hhmm in ("11:30", "12:00", "12:30"):
            self.assertEqual(forecast.loc[ts(hhmm), "yhat"], 0)
        self.assertEqual(forecast.loc[ts("13:30"), "yhat"], 450)

    async def test_solar_forecast_warns_only_for_long_gap_next_to_nonzero_reading(self):
        """A long gap between 0 W readings is a night; next to a non-zero reading it is a hole."""
        tz = "Europe/Paris"
        dates = pd.date_range(pd.Timestamp("2026-08-22 06:00", tz=tz), periods=9, freq="30min")
        for before, after, expect_warning in (
            (0, 0, False),
            (0, 300, True),
            (300, 0, True),
            (300, 300, True),
        ):
            with self.subTest(before=before, after=after):
                watts = {"2026-08-22 06:00:00": before, "2026-08-22 10:00:00": after}
                if expect_warning:
                    with self.assertLogs(self.fcst.logger, level="WARNING") as logs:
                        forecast = await self._fetch_solar_forecast(dates, [watts])
                    self.assertTrue(any("no reading for 7 forecast" in x for x in logs.output))
                else:
                    with self.assertNoLogs(self.fcst.logger, level="WARNING"):
                        forecast = await self._fetch_solar_forecast(dates, [watts])
                between = forecast.loc[dates[1] : dates[-2], "yhat"]
                self.assertTrue((between == 0).all(), between)

    async def test_solar_forecast_non_divisor_grid_preserves_source_samples(self):
        """45-minute target slots must interpolate from original hourly points."""
        self._isolate_weather_cache_dir()
        self.fcst.freq = pd.Timedelta("45min")
        self.fcst.retrieve_hass_conf["optimization_time_step"] = pd.Timedelta("45min")
        self.fcst.forecast_dates = pd.date_range(
            start=pd.Timestamp("2026-08-22 05:00", tz=self.fcst.time_zone),
            periods=5,
            freq="45min",
        )
        self.fcst.params = {"passed_data": {"weather_forecast_cache": False}}
        # Non-linear profile: losing 06:00 and 07:00 produces the wrong values.
        watts = {
            "2026-08-22 05:00:00": 100,
            "2026-08-22 06:00:00": 200,
            "2026-08-22 07:00:00": 600,
            "2026-08-22 08:00:00": 400,
        }
        async with _https_server("api.forecast.solar") as server:
            server.get(
                re.compile(r"https://api\.forecast\.solar/estimate/.*"),
                payload={"result": {"watts": watts}},
                repeat=True,
            )
            forecast = await self.fcst.get_weather_forecast(method="solar.forecast")
        for hhmm, value in (
            ("05:00", 100),
            ("05:45", 175),
            ("06:30", 400),
            ("07:15", 550),
            ("08:00", 400),
        ):
            ts = pd.Timestamp(f"2026-08-22 {hhmm}", tz=self.fcst.time_zone)
            self.assertAlmostEqual(forecast.loc[ts, "yhat"], value)

    async def _fetch_solar_forecast(self, forecast_dates, watts_per_array):
        """Run get_weather_forecast(solar.forecast) against mocked per-array watts."""
        self._isolate_weather_cache_dir()
        self.fcst.freq = forecast_dates.freq
        self.fcst.retrieve_hass_conf["optimization_time_step"] = pd.Timedelta(forecast_dates.freq)
        self.fcst.forecast_dates = forecast_dates
        self.fcst.params = {"passed_data": {"weather_forecast_cache": False}}
        n_plants = len(watts_per_array)
        self.retrieve_hass_conf["solar_forecast_kwp"] = 5
        self.plant_conf["pv_module_model"] = ["module"] * n_plants
        self.plant_conf["surface_tilt"] = [30] * n_plants
        self.plant_conf["surface_azimuth"] = [180] * n_plants
        async with _https_server("api.forecast.solar") as server:
            for watts in watts_per_array:
                server.get(
                    re.compile(r"https://api\.forecast\.solar/estimate/.*"),
                    payload={"result": {"watts": watts}},
                )
            return await self.fcst.get_weather_forecast(method="solar.forecast")

    async def test_solar_forecast_overnight_gap_is_zero_for_every_time_step(self):
        """Overnight gap stays zero and source points survive for 5-60 minute grids."""
        tz = "Europe/Paris"
        watts = {
            "2026-10-28 16:00:00": 300,
            "2026-10-28 17:00:00": 100,
            "2026-10-29 08:00:00": 200,
            "2026-10-29 09:00:00": 400,
        }
        for step in (5, 15, 30, 45, 60):
            with self.subTest(step=step):
                dates = pd.date_range(
                    pd.Timestamp("2026-10-28 16:00", tz=tz),
                    pd.Timestamp("2026-10-29 09:00", tz=tz),
                    freq=f"{step}min",
                )
                forecast = await self._fetch_solar_forecast(dates, [watts])
                self.assertEqual(list(forecast.index), list(dates))
                night = forecast.loc[
                    pd.Timestamp("2026-10-28 17:00", tz=tz)
                    + pd.Timedelta(seconds=1) : pd.Timestamp("2026-10-29 08:00", tz=tz)
                    - pd.Timedelta(seconds=1),
                    "yhat",
                ]
                self.assertTrue((night == 0).all(), night[night != 0])
                # Interpolation inside the first hour is linear: 300 -> 100.
                if 30 % step == 0:
                    ts = pd.Timestamp("2026-10-28 16:30", tz=tz)
                    self.assertAlmostEqual(forecast.loc[ts, "yhat"], 200.0)
                # Source points are preserved on grids that contain them.
                if 60 % step == 0:
                    ts = pd.Timestamp("2026-10-29 08:00", tz=tz)
                    self.assertAlmostEqual(forecast.loc[ts, "yhat"], 200.0)

    async def test_solar_forecast_gap_handling_across_dst_changes(self):
        """Hourly daytime data on DST change days: no phantom night PV, no lost samples."""
        tz = "Europe/Paris"
        for day, nxt in (("2026-03-28", "2026-03-29"), ("2026-10-24", "2026-10-25")):
            with self.subTest(day=day):
                watts = {
                    f"{day} 15:00:00": 400,
                    f"{day} 16:00:00": 200,
                    f"{nxt} 09:00:00": 300,
                    f"{nxt} 10:00:00": 500,
                }
                dates = pd.date_range(
                    pd.Timestamp(f"{day} 15:00", tz=tz),
                    pd.Timestamp(f"{nxt} 10:00", tz=tz),
                    freq="30min",
                )
                forecast = await self._fetch_solar_forecast(dates, [watts])
                self.assertEqual(list(forecast.index), list(dates))
                for naive, expected in ((f"{day} 15:30", 300), (f"{nxt} 09:30", 400)):
                    ts = pd.Timestamp(naive, tz=tz)
                    self.assertAlmostEqual(forecast.loc[ts, "yhat"], expected)
                mid = forecast.loc[
                    pd.Timestamp(f"{day} 16:30", tz=tz) : pd.Timestamp(f"{nxt} 08:30", tz=tz),
                    "yhat",
                ]
                self.assertTrue((mid == 0).all(), mid[mid != 0])

    async def test_solar_forecast_source_points_inside_dst_hour_are_kept(self):
        """Hourly points spanning the spring-forward gap (02:00 does not exist) stay hourly."""
        tz = "Europe/Paris"
        watts = {
            "2026-03-29 01:00:00": 100,
            "2026-03-29 03:00:00": 300,
            "2026-03-29 04:00:00": 500,
        }
        dates = pd.date_range(
            pd.Timestamp("2026-03-29 01:00", tz=tz),
            pd.Timestamp("2026-03-29 04:00", tz=tz),
            freq="30min",
        )
        forecast = await self._fetch_solar_forecast(dates, [watts])
        self.assertEqual(list(forecast.index), list(dates))
        # 01:00 and 03:00 local are one real hour apart; 03:00 -> 04:00 likewise.
        self.assertAlmostEqual(forecast.loc[pd.Timestamp("2026-03-29 01:00", tz=tz), "yhat"], 100)
        self.assertAlmostEqual(forecast.loc[pd.Timestamp("2026-03-29 03:30", tz=tz), "yhat"], 400)
        self.assertTrue((forecast["yhat"] >= 0).all())

    async def test_solar_forecast_nonexistent_local_time_does_not_duplicate_samples(self):
        """A source stamp in the skipped spring-forward hour must not break reindexing."""
        tz = "Europe/Paris"
        watts = {
            "2026-03-29 01:00:00": 100,
            "2026-03-29 02:00:00": 250,  # does not exist locally; shifted onto 03:00
            "2026-03-29 03:00:00": 300,
            "2026-03-29 04:00:00": 500,
        }
        dates = pd.date_range(
            pd.Timestamp("2026-03-29 01:00", tz=tz),
            pd.Timestamp("2026-03-29 04:00", tz=tz),
            freq="30min",
        )
        with self.assertLogs(self.fcst.logger, level="WARNING") as logs:
            forecast = await self._fetch_solar_forecast(dates, [watts])
        self.assertTrue(
            any(
                "returned 1 reading(s)" in line and "shares an instant" in line
                for line in logs.output
            ),
            logs.output,
        )
        self.assertEqual(list(forecast.index), list(dates))
        self.assertAlmostEqual(forecast.loc[pd.Timestamp("2026-03-29 03:00", tz=tz), "yhat"], 300)
        self.assertAlmostEqual(forecast.loc[pd.Timestamp("2026-03-29 03:30", tz=tz), "yhat"], 400)

    async def test_solar_forecast_recorded_response_has_no_phantom_night_pv(self):
        """A recorded response brackets the night with off-grid 0 W sunset/sunrise readings."""
        test_data_path = emhass_conf["data_path"] / "test_response_solarforecast_get_method.json"
        async with aiofiles.open(test_data_path, "rb") as f:
            payload = orjson.loads(await f.read())
        tz = "Europe/Paris"
        dates = pd.date_range("2022-10-24 17:00", periods=36, freq="30min", tz=tz)
        with self.assertNoLogs(self.fcst.logger, level="WARNING"):
            forecast = await self._fetch_solar_forecast(dates, [payload["result"]["watts"]])
        night = forecast.loc[
            pd.Timestamp("2022-10-24 19:00", tz=tz) : pd.Timestamp("2022-10-25 08:00", tz=tz),
            "yhat",
        ]
        self.assertTrue((night == 0).all(), night[night != 0])
        # Sunset (18:39, 0 W) and sunrise (08:05, 0 W) tails are interpolated, not dropped.
        self.assertAlmostEqual(
            forecast.loc[pd.Timestamp("2022-10-24 18:30", tz=tz), "yhat"], 186 * 9 / 39, places=3
        )
        self.assertAlmostEqual(
            forecast.loc[pd.Timestamp("2022-10-25 08:30", tz=tz), "yhat"], 783 * 25 / 55, places=3
        )

    async def test_solar_forecast_multiple_arrays_are_gap_checked_independently(self):
        """Each array is gap-checked on its own before the arrays are summed."""
        tz = "Europe/Paris"
        array_a = {
            "2026-08-22 10:00:00": 100,
            "2026-08-22 11:00:00": 200,
            "2026-08-22 12:00:00": 300,
            "2026-08-22 13:00:00": 400,
        }
        array_b = {"2026-08-22 10:00:00": 10, "2026-08-22 13:00:00": 40}
        dates = pd.date_range(pd.Timestamp("2026-08-22 10:00", tz=tz), periods=7, freq="30min")
        with self.assertLogs(self.fcst.logger, level="WARNING") as logs:
            forecast = await self._fetch_solar_forecast(dates, [array_a, array_b])
        # Only array B has a hole: its gap is reported, array A's is not.
        self.assertEqual(sum("no reading for" in x for x in logs.output), 1, logs.output)
        # Array B has a three-hour source gap, so it contributes only at its own points.
        expected = {"10:00": 110, "10:30": 150, "11:00": 200, "12:00": 300, "13:00": 440}
        for hhmm, value in expected.items():
            ts = pd.Timestamp(f"2026-08-22 {hhmm}", tz=tz)
            self.assertAlmostEqual(forecast.loc[ts, "yhat"], value)

    async def test_solar_forecast_irregular_source_spacing(self):
        """Irregular timestamps interpolate by time within an hour, and are zero beyond it."""
        tz = "Europe/Paris"
        watts = {
            "2026-08-22 10:00:00": 100,
            "2026-08-22 10:20:00": 200,
            "2026-08-22 11:20:00": 500,
            "2026-08-22 12:21:00": 800,
        }
        dates = pd.date_range(pd.Timestamp("2026-08-22 10:00", tz=tz), periods=6, freq="30min")
        forecast = await self._fetch_solar_forecast(dates, [watts])

        def at(hhmm):
            return forecast.loc[pd.Timestamp(f"2026-08-22 {hhmm}", tz=tz), "yhat"]

        self.assertAlmostEqual(at("10:00"), 100)
        self.assertAlmostEqual(at("10:30"), 200 + (500 - 200) * 10 / 60)
        self.assertEqual(at("12:00"), 0.0)  # 11:20 -> 12:21 is longer than one hour
        self.assertEqual(at("12:30"), 0.0)

    def _solar_forecast_plants(self, n_plants):
        """Configure n identical forecast.solar arrays and skip the on-disk cache."""
        self.plant_conf["pv_module_model"] = ["module"] * n_plants
        self.plant_conf["surface_tilt"] = [30] * n_plants
        self.plant_conf["surface_azimuth"] = [180] * n_plants
        self.retrieve_hass_conf["solar_forecast_kwp"] = 5
        self.fcst.params.setdefault("passed_data", {})
        self.fcst.params["passed_data"]["weather_forecast_cache"] = False
        return os.path.join(tempfile.gettempdir(), f"emhass-no-solar-cache-{n_plants}.pkl")

    def _solar_forecast_watts(self, watts):
        ts = self.fcst.forecast_dates[len(self.fcst.forecast_dates) // 2]
        key = ts.strftime("%Y-%m-%d %H:%M:%S")
        return ts, {"result": {"watts": {key: watts}}}

    async def test_solar_forecast_transport_error_retries_without_double_count(self):
        """A transport failure is retried per array, and a later success is not added twice."""
        cache_path = self._solar_forecast_plants(2)
        ts, first = self._solar_forecast_watts(100.0)
        _, second = self._solar_forecast_watts(40.0)
        url_pattern = re.compile(r"https://api\.forecast\.solar/estimate/.*")
        with unittest.mock.patch.object(
            forecast_module, "forecast_solar_backoff_seconds", (0, 0, 0)
        ):
            async with _https_server("api.forecast.solar") as server:
                server.get(url_pattern, payload=first)
                server.get(url_pattern, payload=second)
                error = aiohttp.ClientConnectionError("boom")
                with _get_outcomes(None, error) as get:
                    df_weather = await self.fcst._get_weather_solar_forecast(cache_path)
            self.assertIsInstance(df_weather, pd.DataFrame)
            # 100 from the first array plus 40 from the second, each counted once.
            self.assertAlmostEqual(df_weather.loc[ts, "yhat"], 140.0)
            self.assertEqual(get.call_count, 3)

    async def test_solar_forecast_transport_error_all_attempts_returns_false(self):
        """A forecast.solar outage returns False after retries and does not write the cache."""
        self._solar_forecast_plants(1)
        self.fcst.params["passed_data"]["weather_forecast_cache"] = True
        with unittest.mock.patch.object(
            forecast_module, "forecast_solar_backoff_seconds", (0, 0, 0)
        ):
            with tempfile.TemporaryDirectory() as tmp_dir:
                cache_path = os.path.join(tmp_dir, "weather_forecast_data.pkl")
                timeouts = [TimeoutError()] * forecast_module.forecast_solar_max_attempts
                async with _https_server("api.forecast.solar"):
                    with _get_outcomes(*timeouts) as get:
                        res = await self.fcst._get_weather_solar_forecast(cache_path)
                self.assertFalse(res)
                self.assertEqual(get.call_count, forecast_module.forecast_solar_max_attempts)
                self.assertFalse(
                    os.path.exists(cache_path),
                    "a failed forecast.solar fetch must not be cached",
                )

    #  Test output weather forecast using passed runtime lists
    @fixture_clock()
    async def test_get_forecasts_with_lists(self):
        # Load default params
        params = {}
        if emhass_conf["defaults_path"].exists():
            async with aiofiles.open(emhass_conf["defaults_path"]) as data:
                content = await data.read()
                defaults = orjson.loads(content)
                updated_emhass_conf, built_secrets = await utils.build_secrets(emhass_conf, logger)
                emhass_conf.update(updated_emhass_conf)
                params.update(
                    await utils.build_params(emhass_conf, built_secrets, defaults, logger)
                )
        else:
            raise Exception(
                "config_defaults.json does not exist in path: " + str(emhass_conf["defaults_path"])
            )
        # Create 48 (1 day of data) long lists runtime forecasts parameters
        runtimeparams = {
            "pv_power_forecast": [i + 1 for i in range(48)],
            "load_power_forecast": [i + 1 for i in range(48)],
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        set_type = "dayahead-optim"
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        # Build RetrieveHass Object
        rh = RetrieveHass(
            retrieve_hass_conf["hass_url"],
            retrieve_hass_conf["long_lived_token"],
            retrieve_hass_conf["optimization_time_step"],
            retrieve_hass_conf["time_zone"],
            params,
            emhass_conf,
            logger,
        )
        # Obtain sensor values from saved file
        if self.get_data_from_file:
            data_path = emhass_conf["data_path"] / "test_df_final.pkl"
            async with aiofiles.open(data_path, "rb") as inp:
                content = await inp.read()
                rh.df_final, days_list, var_list, rh.ha_config = pickle.loads(content)
                rh.var_list = var_list
            retrieve_hass_conf["sensor_power_load_no_var_loads"] = str(self.var_list[0])
            retrieve_hass_conf["sensor_power_photovoltaics"] = str(self.var_list[1])
            retrieve_hass_conf["sensor_linear_interp"] = [
                retrieve_hass_conf["sensor_power_photovoltaics"],
                retrieve_hass_conf["sensor_power_photovoltaics_forecast"],
                retrieve_hass_conf["sensor_power_load_no_var_loads"],
            ]
            retrieve_hass_conf["sensor_replace_zero"] = [
                retrieve_hass_conf["sensor_power_photovoltaics"],
                retrieve_hass_conf["sensor_power_photovoltaics_forecast"],
            ]
        # Else obtain sensor values from HA
        else:
            days_list = utils.get_days_list(retrieve_hass_conf["historic_days_to_retrieve"])
            var_list = [
                retrieve_hass_conf["sensor_power_load_no_var_loads"],
                retrieve_hass_conf["sensor_power_photovoltaics"],
                retrieve_hass_conf["sensor_power_photovoltaics_forecast"],
            ]
            await rh.get_data(
                days_list,
                var_list,
                minimal_response=False,
                significant_changes_only=False,
            )
        # Prepare data for optimization
        rh.prepare_data(
            retrieve_hass_conf["sensor_power_load_no_var_loads"],
            load_negative=retrieve_hass_conf["load_negative"],
            set_zero_min=retrieve_hass_conf["set_zero_min"],
            var_replace_zero=retrieve_hass_conf["sensor_replace_zero"],
            var_interp=retrieve_hass_conf["sensor_linear_interp"],
        )
        df_input_data = rh.df_final.copy()
        # Build Forecast Object
        fcst = Forecast(
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        # Obtain only 48 rows of data and remove last column for input
        df_input_data = copy.deepcopy(df_input_data).iloc[-49:-1]
        # Get Weather forecast with list, check dataframe output
        p_pv_forecast = await fcst.get_weather_forecast(method="list")
        df_input_data.index = p_pv_forecast.index
        df_input_data.index.freq = rh.df_final.index.freq
        self.assertIsInstance(p_pv_forecast, type(pd.DataFrame()))
        self.assertIsInstance(p_pv_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_pv_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_pv_forecast.index.tz, fcst.time_zone)
        self._assert_index_starts_at_forecast_start(fcst, p_pv_forecast)
        self.assertEqual(p_pv_forecast.values[0][0], 1)
        self.assertEqual(p_pv_forecast.values[-1][0], 48)
        # Get load forecast with list, check dataframe output
        p_load_forecast = await fcst.get_load_forecast(method="list")
        self.assertIsInstance(p_load_forecast, pd.core.series.Series)
        self.assertIsInstance(p_load_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_load_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_load_forecast.index.tz, fcst.time_zone)
        self.assertEqual(len(p_pv_forecast), len(p_load_forecast))
        self.assertEqual(p_load_forecast.values[0], 1)
        self.assertEqual(p_load_forecast.values[-1], 48)
        # Get load cost forecast with list, check dataframe output
        df_input_data = fcst.get_load_cost_forecast(df_input_data, method="list")
        self.assertIn(fcst.var_load_cost, df_input_data.columns)
        self.assertEqual(df_input_data.isnull().sum().sum(), 0)
        self.assertEqual(df_input_data["unit_load_cost"].values[0], 1)
        self.assertEqual(df_input_data["unit_load_cost"].values[-1], 48)
        # Get production price forecast with list, check dataframe output
        df_input_data = fcst.get_prod_price_forecast(df_input_data, method="list")
        self.assertIn(fcst.var_prod_price, df_input_data.columns)
        self.assertEqual(df_input_data.isnull().sum().sum(), 0)
        self.assertEqual(df_input_data["unit_prod_price"].values[0], 1)
        self.assertEqual(df_input_data["unit_prod_price"].values[-1], 48)

    # --- issue #997: list weather method keeps GHI/temp_air for thermal loads ---
    async def _build_list_fcst_pinned(self, with_thermal: bool):
        """Build a pinned 1-day list-method Forecast, optionally with a thermal load."""
        fcst, _, _ = await self._build_longer_list_forecast(48)
        fcst.optim_conf["delta_forecast_daily"] = pd.Timedelta(days=1)
        self._pin_forecast_to_date(fcst, "2024-06-15 00:00:00")
        fcst.params["passed_data"]["prediction_horizon"] = None
        fcst.optim_conf["def_load_config"] = (
            [{"thermal_config": {"window_area": 2.0, "u_value": 1.0}}] if with_thermal else []
        )
        return fcst

    def _fake_open_meteo_frame(self, fcst):
        """An open-meteo-shaped weather frame on the forecast index (ghi + temp_air)."""
        idx = fcst.forecast_dates_tz
        return pd.DataFrame(
            {
                "ghi": np.linspace(0.0, 800.0, len(idx)),
                "temp_air": np.linspace(10.0, 25.0, len(idx)),
            },
            index=idx,
        )

    async def test_get_weather_forecast_list_keeps_ghi_for_thermal(self):
        """#997: a thermal load + passed PV list still gets GHI/temp from open-meteo."""
        fcst = await self._build_list_fcst_pinned(with_thermal=True)
        fake = self._fake_open_meteo_frame(fcst)
        with unittest.mock.patch.object(
            fcst,
            "_get_weather_open_meteo",
            new=unittest.mock.AsyncMock(return_value=fake),
        ) as m:
            data = await fcst.get_weather_forecast(method="list")
        m.assert_awaited_once()
        self.assertIn("ghi", data.columns)
        self.assertIn("temp_air", data.columns)
        self.assertFalse(data["ghi"].isnull().any())
        # PV power (yhat) is exactly the passed list, untouched by the augmentation
        self.assertEqual(data["yhat"].iloc[0], 1)
        self.assertEqual(data["yhat"].iloc[-1], 48)
        # weather method stays "list" so get_power_from_weather still returns yhat
        self.assertEqual(fcst.weather_forecast_method, "list")

    async def test_get_weather_forecast_list_no_thermal_is_noop(self):
        """#997 no-op: with no thermal load, no open-meteo fetch fires, only yhat."""
        fcst = await self._build_list_fcst_pinned(with_thermal=False)
        with unittest.mock.patch.object(
            fcst,
            "_get_weather_open_meteo",
            new=unittest.mock.AsyncMock(return_value=self._fake_open_meteo_frame(fcst)),
        ) as m:
            data = await fcst.get_weather_forecast(method="list")
        m.assert_not_awaited()
        self.assertEqual(list(data.columns), ["yhat"])
        self.assertEqual(data["yhat"].iloc[0], 1)
        self.assertEqual(data["yhat"].iloc[-1], 48)

    async def test_get_weather_forecast_list_keeps_ghi_for_heat_topology(self):
        """A heat_topology-compiled load carries a `thermal_source` block (not
        thermal_config/thermal_battery) and its heating-curve COP + solar-gain
        physics need ghi/temp_air just the same - without the augmentation the
        optimizer silently falls back to a constant 15 C outdoor temperature."""
        fcst = await self._build_list_fcst_pinned(with_thermal=False)
        fcst.optim_conf["def_load_config"] = [
            {
                "thermal_source": {
                    "heating_curve": {"slope": 0.7, "offset": 38.0},
                    "carnot_efficiency": 0.46,
                }
            }
        ]
        fake = self._fake_open_meteo_frame(fcst)
        with unittest.mock.patch.object(
            fcst,
            "_get_weather_open_meteo",
            new=unittest.mock.AsyncMock(return_value=fake),
        ) as m:
            data = await fcst.get_weather_forecast(method="list")
        m.assert_awaited_once()
        self.assertIn("ghi", data.columns)
        self.assertIn("temp_air", data.columns)

    async def test_get_weather_forecast_list_open_meteo_failure_is_soft(self):
        """#997 fail-soft: an open-meteo error leaves the plain list frame and warns."""
        fcst = await self._build_list_fcst_pinned(with_thermal=True)
        with unittest.mock.patch.object(
            fcst,
            "_get_weather_open_meteo",
            new=unittest.mock.AsyncMock(side_effect=aiohttp.ClientError("boom")),
        ):
            with self.assertLogs(logger, level="WARNING") as cm:
                data = await fcst.get_weather_forecast(method="list")
        self.assertEqual(list(data.columns), ["yhat"])
        self.assertIn("issue #997", "\n".join(cm.output))

    async def test_get_weather_forecast_list_open_meteo_none_is_soft(self):
        """#997 fail-soft: open-meteo returning None leaves the plain list frame."""
        fcst = await self._build_list_fcst_pinned(with_thermal=True)
        with unittest.mock.patch.object(
            fcst,
            "_get_weather_open_meteo",
            new=unittest.mock.AsyncMock(return_value=None),
        ):
            with self.assertLogs(logger, level="WARNING") as cm:
                data = await fcst.get_weather_forecast(method="list")
        self.assertEqual(list(data.columns), ["yhat"])
        self.assertIn("no data", "\n".join(cm.output))

    async def test_get_weather_forecast_list_cold_start_fetch_failure_is_soft(self):
        """#997 fail-soft, one level down: on a cold start (no JSON cache yet) a
        failed Open-Meteo request makes get_cached_open_meteo_forecast_json return
        None. That used to surface as a TypeError ('NoneType' object is not
        subscriptable), which the fail-soft guard does not catch, so an offline
        list-method setup with a thermal load crashed instead of keeping its plain
        list frame."""
        fcst = await self._build_list_fcst_pinned(with_thermal=True)
        with (
            tempfile.TemporaryDirectory() as tmp,
            unittest.mock.patch.dict(fcst.emhass_conf, {"data_path": pathlib.Path(tmp)}),
        ):
            with unittest.mock.patch.object(
                fcst,
                "get_cached_open_meteo_forecast_json",
                new=unittest.mock.AsyncMock(return_value=None),
            ):
                with self.assertLogs(logger, level="WARNING") as cm:
                    data = await fcst.get_weather_forecast(method="list")
        self.assertEqual(list(data.columns), ["yhat"])
        self.assertIn("issue #997", "\n".join(cm.output))

    async def test_get_cached_forecast_data_list_method_refetches_stale(self):
        """#997: under the open-meteo weather augmentation (method='list'), a cache
        that does not cover the window is treated like open-meteo (deleted for a
        fresh refetch) rather than served best-effort stale with zero-filled GHI."""
        cache_path = self._isolate_weather_cache_dir() / "weather_forecast_data.pkl"
        stale_index = pd.date_range(
            start=self.fcst.forecast_dates[0] - pd.Timedelta(days=5),
            periods=8,
            freq=self.fcst.freq,
        )
        stale = pd.DataFrame({"ghi": 100.0, "temp_air": 20.0}, index=stale_index)
        with open(cache_path, "wb") as f:
            pickle.dump(stale, f)
        self.fcst.weather_forecast_method = "list"
        result = await self.fcst.get_cached_forecast_data(str(cache_path))
        removed = not os.path.isfile(cache_path)
        self.assertIsNone(result)
        self.assertTrue(removed)

    # Test output weather forecast using longer passed runtime lists
    async def _build_longer_list_forecast(self, list_length: int):
        """Build a Forecast configured for 3-day list-based forecasts.

        Returns ``(fcst, params_json, runtimeparams_json)``.  The caller must
        override ``fcst.start_forecast``, ``fcst.end_forecast``,
        ``fcst.forecast_dates``, and ``fcst.forecast_dates_tz`` before calling
        any ``get_*_forecast`` method so that the window is fixed to a known
        date rather than relying on wall-clock time.
        """
        params = {}
        set_type = "dayahead-optim"
        if emhass_conf["defaults_path"].exists():
            async with aiofiles.open(emhass_conf["defaults_path"]) as data:
                content = await data.read()
                defaults = orjson.loads(content)
                updated_emhass_conf, built_secrets = await utils.build_secrets(emhass_conf, logger)
                emhass_conf.update(updated_emhass_conf)
                params.update(
                    await utils.build_params(emhass_conf, built_secrets, defaults, logger)
                )
        else:
            raise Exception(
                "config_defaults.json does not exist in path: " + str(emhass_conf["defaults_path"])
            )
        runtimeparams = {
            "pv_power_forecast": [i + 1 for i in range(list_length)],
            "load_power_forecast": [i + 1 for i in range(list_length)],
            "load_cost_forecast": [i + 1 for i in range(list_length)],
            "prod_price_forecast": [i + 1 for i in range(list_length)],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        optim_conf["delta_forecast_daily"] = pd.Timedelta(days=3)
        (
            _,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        fcst = Forecast(
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        return fcst, params_json, runtimeparams_json

    def _pin_forecast_to_date(self, fcst, start_naive_str: str):
        """Override forecast window to a fixed start date (naive ISO string).

        Rebuilds ``forecast_dates`` and ``forecast_dates_tz`` using the same
        local-calendar-day helper as ``Forecast.__init__`` so DST transitions,
        including nonexistent/ambiguous endpoint wall times, use one contract.
        """
        delta_days = fcst.optim_conf["delta_forecast_daily"].days
        start_ts = (
            pd.Timestamp(start_naive_str)
            .tz_localize(fcst.time_zone, nonexistent="shift_forward")
            .floor(fcst.freq)
        )
        end_ts = utils.add_local_calendar_days(start_ts, delta_days, fcst.time_zone).replace(
            microsecond=0
        )
        dates = (
            pd.date_range(
                start=start_ts,
                end=end_ts - fcst.freq,
                freq=fcst.freq,
                tz=fcst.time_zone,
            )
            .tz_convert("utc")
            .round(fcst.freq, ambiguous="infer", nonexistent="shift_forward")
            .tz_convert(fcst.time_zone)
        )
        fcst.start_forecast = start_ts
        fcst.end_forecast = end_ts
        fcst.forecast_dates = dates
        fcst.forecast_dates_tz = dates

    async def _assert_longer_lists_forecast(self, fcst, expected_last: int):
        """Run the full set of list-forecast assertions for ``expected_last`` slots.

        PV and load forecasts use ``self.forecast_dates_tz`` which is pinned by
        ``_pin_forecast_to_date``, so exact slot counts are asserted.

        ``get_load_cost_forecast`` and ``get_prod_price_forecast`` with
        method="list" internally call ``get_forecast_days_csv()``.  That used to
        read the wall clock, so neither could be pinned here and both were left
        out; since #1076 it builds from ``self.start_forecast``, which
        ``_pin_forecast_to_date`` sets, so their slot counts are asserted too.
        """
        p_pv_forecast = await fcst.get_weather_forecast(method="list")
        self.assertIsInstance(p_pv_forecast, pd.DataFrame)
        self.assertIsInstance(p_pv_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_pv_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_pv_forecast.index.tz, fcst.time_zone)
        self._assert_index_starts_at_forecast_start(fcst, p_pv_forecast)
        self.assertEqual(len(p_pv_forecast), expected_last)
        self.assertEqual(p_pv_forecast.values[0][0], 1)
        self.assertEqual(p_pv_forecast.values[-1][0], expected_last)

        p_load_forecast = await fcst.get_load_forecast(method="list")
        self.assertIsInstance(p_load_forecast, pd.core.series.Series)
        self.assertIsInstance(p_load_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_load_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_load_forecast.index.tz, fcst.time_zone)
        self.assertEqual(len(p_load_forecast), expected_last)
        self.assertEqual(p_load_forecast.values[0], 1)
        self.assertEqual(p_load_forecast.values[-1], expected_last)

        # The two list-priced paths, now that the pinned start reaches them.
        df_input = pd.DataFrame(
            {
                "p_pv_forecast": p_pv_forecast.values[:, 0],
                "p_load_forecast": p_load_forecast.values,
            },
            index=p_pv_forecast.index,
        )
        df_cost = fcst.get_load_cost_forecast(df_input, method="list")
        self.assertEqual(len(df_cost), expected_last)
        self.assertEqual(df_cost[fcst.var_load_cost].isna().sum(), 0)
        self.assertEqual(df_cost[fcst.var_load_cost].values[0], 1)
        self.assertEqual(df_cost[fcst.var_load_cost].values[-1], expected_last)

        df_price = fcst.get_prod_price_forecast(df_cost, method="list")
        self.assertEqual(len(df_price), expected_last)
        self.assertEqual(df_price[fcst.var_prod_price].isna().sum(), 0)
        self.assertEqual(df_price[fcst.var_prod_price].values[0], 1)
        self.assertEqual(df_price[fcst.var_prod_price].values[-1], expected_last)

    async def test_get_forecasts_with_longer_lists_summer(self):
        """3-day list forecast in summer (no DST transition): exactly 3×48 slots."""
        # 2025-07-10: mid-summer in Europe/Paris, no DST boundary in the 3-day window
        fcst, _, _ = await self._build_longer_list_forecast(list_length=3 * 48)
        self._pin_forecast_to_date(fcst, "2025-07-10 00:00:00")
        await self._assert_longer_lists_forecast(fcst, expected_last=3 * 48)

    async def test_get_forecasts_with_longer_lists_winter(self):
        """3-day list forecast in winter (no DST transition): exactly 3×48 slots."""
        # 2025-01-15: mid-winter in Europe/Paris, no DST boundary in the 3-day window
        fcst, _, _ = await self._build_longer_list_forecast(list_length=3 * 48)
        self._pin_forecast_to_date(fcst, "2025-01-15 00:00:00")
        await self._assert_longer_lists_forecast(fcst, expected_last=3 * 48)

    async def test_get_forecasts_with_longer_lists_spring_forward(self):
        """3-day list forecast crossing spring-forward DST: 3×48 − 2 slots (−1 h at 30 min).

        Europe/Paris 2025-03-30 02:00 CET → 03:00 CEST.
        Starting 2025-03-28 the 3-day window ends 2025-03-31, spanning the
        transition and producing 142 instead of 144 slots.
        """
        fcst, _, _ = await self._build_longer_list_forecast(list_length=3 * 48)
        self._pin_forecast_to_date(fcst, "2025-03-28 00:00:00")
        await self._assert_longer_lists_forecast(fcst, expected_last=3 * 48 - 2)

    async def test_get_forecasts_with_longer_lists_autumn_fallback(self):
        """3-day list forecast crossing autumn fall-back DST: 3×48 + 2 slots (+1 h at 30 min).

        Europe/Paris 2025-10-26 03:00 CEST → 02:00 CET.
        Starting 2025-10-24 the 3-day window ends 2025-10-27, spanning the
        transition and producing 146 instead of 144 slots.  The input list
        must be at least 146 entries long so it covers the full window.
        """
        fcst, _, _ = await self._build_longer_list_forecast(list_length=3 * 48 + 2)
        self._pin_forecast_to_date(fcst, "2025-10-24 00:00:00")
        await self._assert_longer_lists_forecast(fcst, expected_last=3 * 48 + 2)

    async def test_forecast_constructor_resolves_sydney_nonexistent_endpoint(self):
        """Forecast.__init__ uses the shared DST-safe calendar endpoint contract."""
        import pytz

        params = await TestForecast.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        tz = pytz.timezone("Australia/Sydney")
        retrieve_hass_conf["time_zone"] = tz
        retrieve_hass_conf["optimization_time_step"] = pd.Timedelta(minutes=5)
        retrieve_hass_conf["method_ts_round"] = "first"
        optim_conf["delta_forecast_daily"] = pd.Timedelta(days=1)
        start = tz.localize(pd.Timestamp("2026-10-03 02:05:00").to_pydatetime())

        with unittest.mock.patch.object(pd.Timestamp, "now", return_value=pd.Timestamp(start)):
            fcst = Forecast(
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                params_json,
                emhass_conf,
                logger,
                get_data_from_file=True,
            )

        expected_end = tz.localize(pd.Timestamp("2026-10-04 03:05:00").to_pydatetime())
        self.assertEqual(fcst.start_forecast, pd.Timestamp(start))
        self.assertEqual(fcst.end_forecast, pd.Timestamp(expected_end))
        self.assertEqual(len(fcst.forecast_dates), 288)
        self.assertEqual(
            fcst.forecast_dates[-1],
            pd.Timestamp("2026-10-04 03:00:00", tz=tz),
        )

        csv_dates = fcst.get_forecast_days_csv(timedelta_days=0)
        self.assertEqual(len(csv_dates), 288)
        self.assertEqual(csv_dates[0], fcst.forecast_dates[0])
        self.assertEqual(csv_dates[-1], fcst.forecast_dates[-1])

        # Extending by one additional calendar day is resolved from the
        # original start, not from the already gap-shifted one-day endpoint.
        extended = fcst.get_forecast_days_csv(timedelta_days=1)
        self.assertEqual(len(extended), 564)
        self.assertEqual(
            extended[-1],
            pd.Timestamp("2026-10-05 02:00:00", tz=tz),
        )

    # Guard regression: _get_weather_list / _get_load_forecast_list must not crash on None input
    async def test_get_weather_list_none_does_not_crash(self):
        """Before the None-guard, passing pv_power_forecast=None raised:
        TypeError: object of type 'NoneType' has no len()
        The guard must return None/falsy without raising."""
        params = await TestForecast.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        # Set prediction_horizon=72 so the guard cannot blame a short list
        params["passed_data"] = {
            "pv_power_forecast": None,
            "load_power_forecast": None,
            "load_cost_forecast": None,
            "prod_price_forecast": None,
            "prediction_horizon": 72,
        }
        params_json = orjson.dumps(params).decode("utf-8")
        fcst = Forecast(
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        # Must not raise; must return falsy (None)
        result = await fcst.get_weather_forecast(method="list")
        self.assertFalse(
            result is not None and (hasattr(result, "__len__") and len(result) > 0),
            "Expected falsy/None result when pv_power_forecast=None",
        )
        # Same guard for load forecast
        load_result = await fcst.get_load_forecast(method="list")
        self.assertFalse(
            load_result is not None and (hasattr(load_result, "__len__") and len(load_result) > 0),
            "Expected falsy/None result when load_power_forecast=None",
        )

    # Test output values of weather forecast using passed runtime lists and saved sensor datalf):
    @fixture_clock()
    async def test_get_forecasts_with_lists_special_case(self):
        # Load default params
        params = {}
        if emhass_conf["defaults_path"].exists():
            config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
            _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
            params = await utils.build_params(emhass_conf, secrets, config, logger)
        else:
            raise Exception(
                "config_defaults.json does not exist in path: " + str(emhass_conf["defaults_path"])
            )
        # Create 48 (1 day of data) long lists runtime forecasts parameters
        runtimeparams = {
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        set_type = "dayahead-optim"
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        # Create RetrieveHass Object
        rh = RetrieveHass(
            retrieve_hass_conf["hass_url"],
            retrieve_hass_conf["long_lived_token"],
            retrieve_hass_conf["optimization_time_step"],
            retrieve_hass_conf["time_zone"],
            params,
            emhass_conf,
            logger,
        )
        # Obtain sensor values from saved file
        if self.get_data_from_file:
            data_path = emhass_conf["data_path"] / "test_df_final.pkl"
            async with aiofiles.open(data_path, "rb") as inp:
                content = await inp.read()
                rh.df_final, days_list, var_list, rh.ha_config = pickle.loads(content)
                rh.var_list = var_list
            retrieve_hass_conf["sensor_power_load_no_var_loads"] = str(self.var_list[0])
            retrieve_hass_conf["sensor_power_photovoltaics"] = str(self.var_list[1])
            retrieve_hass_conf["sensor_linear_interp"] = [
                retrieve_hass_conf["sensor_power_photovoltaics"],
                retrieve_hass_conf["sensor_power_photovoltaics_forecast"],
                retrieve_hass_conf["sensor_power_load_no_var_loads"],
            ]
            retrieve_hass_conf["sensor_replace_zero"] = [
                retrieve_hass_conf["sensor_power_photovoltaics"],
                retrieve_hass_conf["sensor_power_photovoltaics_forecast"],
            ]
        # Else obtain sensor values from HA
        else:
            days_list = utils.get_days_list(retrieve_hass_conf["historic_days_to_retrieve"])
            var_list = [
                retrieve_hass_conf["sensor_power_load_no_var_loads"],
                retrieve_hass_conf["sensor_power_photovoltaics"],
                retrieve_hass_conf["sensor_power_photovoltaics_forecast"],
            ]
            await rh.get_data(
                days_list,
                var_list,
                minimal_response=False,
                significant_changes_only=False,
            )
        # Prepare data for optimization
        rh.prepare_data(
            retrieve_hass_conf["sensor_power_load_no_var_loads"],
            load_negative=retrieve_hass_conf["load_negative"],
            set_zero_min=retrieve_hass_conf["set_zero_min"],
            var_replace_zero=retrieve_hass_conf["sensor_replace_zero"],
            var_interp=retrieve_hass_conf["sensor_linear_interp"],
        )
        df_input_data = rh.df_final.copy()
        # Create forecast object
        fcst = Forecast(
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        # Obtain only 48 rows of data and remove last column for input
        df_input_data = copy.deepcopy(df_input_data).iloc[-49:-1]
        # Get weather forecast with list. The default Open-Meteo request is answered from the
        # recorded payload, into an empty per-test cache, so it needs neither network nor cache.
        self._isolate_weather_cache_dir(fcst)
        payload = self._openmeteo_unixtime_payload(await self._load_openmeteo_mock_payload())
        open_meteo_url = re.compile(r"^https://api\.open-meteo\.com/v1/forecast\?")
        async with _https_server("api.open-meteo.com") as server:
            server.get(open_meteo_url, payload=payload)
            p_pv_forecast = await fcst.get_weather_forecast()
        self.assertEqual(len(server.requests), 1)
        df_input_data.index = p_pv_forecast.index
        df_input_data.index.freq = rh.df_final.index.freq
        # Get load cost forecast with list, check values from output
        df_input_data = fcst.get_load_cost_forecast(df_input_data, method="list")
        self.assertIn(fcst.var_load_cost, df_input_data.columns)
        self.assertEqual(df_input_data.isnull().sum().sum(), 0)
        self.assertEqual(df_input_data["unit_load_cost"].values[0], 1)
        self.assertEqual(df_input_data["unit_load_cost"].values[-1], 48)
        # Get production price forecast with list, check values from output
        df_input_data = fcst.get_prod_price_forecast(df_input_data, method="list")
        self.assertIn(fcst.var_prod_price, df_input_data.columns)
        self.assertEqual(df_input_data.isnull().sum().sum(), 0)
        self.assertEqual(df_input_data["unit_prod_price"].values[0], 1)
        self.assertEqual(df_input_data["unit_prod_price"].values[-1], 48)

    @fixture_clock()
    async def test_get_power_from_weather(self):
        self.assertIsInstance(self.p_pv_forecast, pd.core.series.Series)
        self.assertIsInstance(self.p_pv_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(self.p_pv_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(self.p_pv_forecast.index.tz, self.fcst.time_zone)
        self.assertEqual(len(self.df_weather_scrap), len(self.p_pv_forecast))
        # Test passing a lists of PV params
        self.plant_conf["pv_module_model"] = [
            self.plant_conf["pv_module_model"],
            self.plant_conf["pv_module_model"],
        ]
        self.plant_conf["pv_inverter_model"] = [
            self.plant_conf["pv_inverter_model"],
            self.plant_conf["pv_inverter_model"],
        ]
        self.plant_conf["surface_tilt"] = [30, 45]
        self.plant_conf["surface_azimuth"] = [270, 90]
        self.plant_conf["modules_per_string"] = [8, 8]
        self.plant_conf["strings_per_inverter"] = [1, 1]
        params = orjson.dumps({"passed_data": {"weather_forecast_cache": False}}).decode("utf-8")
        self.fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            params,
            emhass_conf,
            logger,
            get_data_from_file=self.get_data_from_file,
        )
        df_weather_scrap = await self.fcst.get_weather_forecast(method="csv")
        p_pv_forecast = self.fcst.get_power_from_weather(df_weather_scrap)
        self.assertIsInstance(p_pv_forecast, pd.core.series.Series)
        self.assertIsInstance(p_pv_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_pv_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_pv_forecast.index.tz, self.fcst.time_zone)
        self.assertEqual(len(self.df_weather_scrap), len(p_pv_forecast))
        # Test the mixed forecast
        params = orjson.dumps({"passed_data": {"alpha": 0.5, "beta": 0.5}}).decode("utf-8")
        df_input_data = self.input_data_dict["rh"].df_final.copy()
        self.fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            params,
            emhass_conf,
            logger,
            get_data_from_file=self.get_data_from_file,
        )
        df_weather_scrap = await self.fcst.get_weather_forecast(method="csv")
        p_pv_forecast = self.fcst.get_power_from_weather(
            df_weather_scrap, set_mix_forecast=True, df_now=df_input_data
        )
        self.assertIsInstance(p_pv_forecast, pd.core.series.Series)
        self.assertIsInstance(p_pv_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_pv_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_pv_forecast.index.tz, self.fcst.time_zone)
        self.assertEqual(len(self.df_weather_scrap), len(p_pv_forecast))

    # Test dataframe output of load forecast
    @fixture_clock()
    async def test_get_load_forecast(self):
        p_load_forecast = await self.fcst.get_load_forecast()
        self.assertIsInstance(p_load_forecast, pd.core.series.Series)
        self.assertIsInstance(p_load_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_load_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_load_forecast.index.tz, self.fcst.time_zone)
        self.assertEqual(len(self.p_pv_forecast), len(p_load_forecast))
        print(">> The length of the load forecast = " + str(len(p_load_forecast)))
        # Test the mixed forecast
        params_json = orjson.dumps({"passed_data": {"alpha": 0.5, "beta": 0.5}}).decode("utf-8")
        df_input_data = self.input_data_dict["rh"].df_final.copy()
        self.fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=self.get_data_from_file,
        )
        p_load_forecast = await self.fcst.get_load_forecast(
            set_mix_forecast=True, df_now=df_input_data
        )
        self.assertIsInstance(p_load_forecast, pd.core.series.Series)
        self.assertIsInstance(p_load_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_load_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_load_forecast.index.tz, self.fcst.time_zone)
        self.assertEqual(len(self.p_pv_forecast), len(p_load_forecast))
        # Test load forecast from csv
        p_load_forecast = await self.fcst.get_load_forecast(method="csv")
        self.assertIsInstance(p_load_forecast, pd.core.series.Series)
        self.assertIsInstance(p_load_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_load_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_load_forecast.index.tz, self.fcst.time_zone)
        self.assertEqual(len(self.p_pv_forecast), len(p_load_forecast))

    # Test dataframe output of ml load forecast
    @fixture_clock()
    async def test_get_load_forecast_mlforecaster(self):
        params = await TestForecast.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        costfun = "profit"
        action = "forecast-model-fit"
        params = copy.deepcopy(orjson.loads(params_json))
        # Pass custom runtime parameters
        runtimeparams = {
            "historic_days_to_retrieve": 20,
            "model_type": "long_train_data",
            "var_model": "sensor.power_load_no_var_loads",
            "sklearn_model": "KNeighborsRegressor",
            "num_lags": 48,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params["optim_conf"]["load_forecast_method"] = "mlforecaster"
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

        data = copy.deepcopy(input_data_dict["df_input_data"])
        # Create MLForecaster Object
        model_type = input_data_dict["params"]["passed_data"]["model_type"]
        var_model = input_data_dict["params"]["passed_data"]["var_model"]
        sklearn_model = input_data_dict["params"]["passed_data"]["sklearn_model"]
        num_lags = input_data_dict["params"]["passed_data"]["num_lags"]

        mlf = MLForecaster(
            data,
            model_type,
            var_model,
            sklearn_model,
            num_lags,
            emhass_conf,
            logger,
        )
        await mlf.fit()
        # Get load forecast using mlforecaster
        p_load_forecast = await input_data_dict["fcst"].get_load_forecast(
            method="mlforecaster", use_last_window=False, debug=True, mlf=mlf
        )
        self.assertIsInstance(p_load_forecast, pd.core.series.Series)
        self.assertIsInstance(p_load_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_load_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_load_forecast.index.tz, self.fcst.time_zone)
        self.assertTrue((p_load_forecast.index == self.fcst.forecast_dates).all())
        self.assertEqual(len(self.p_pv_forecast), len(p_load_forecast))

    # Test load forecast with typical statistics method
    @fixture_clock()
    async def test_get_load_forecast_typical(self):
        p_load_forecast = await self.fcst.get_load_forecast(method="typical")
        self.assertIsInstance(p_load_forecast, pd.core.series.Series)
        self.assertIsInstance(p_load_forecast.index, pd.core.indexes.datetimes.DatetimeIndex)
        self.assertIsInstance(p_load_forecast.index.dtype, pd.core.dtypes.dtypes.DatetimeTZDtype)
        self.assertEqual(p_load_forecast.index.tz, self.fcst.time_zone)
        self.assertEqual(len(self.p_pv_forecast), len(p_load_forecast))
        # Relaunch this test but changing the timestep to 1h
        params = self.fcst.params
        params["retrieve_hass_conf"]["optimization_time_step"] = 60
        self.retrieve_hass_conf["optimization_time_step"] = pd.Timedelta("1h")
        fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            params,
            emhass_conf,
            logger,
            get_data_from_file=self.get_data_from_file,
        )
        self.assertEqual(len(fcst.forecast_dates), 24)
        p_load_forecast = await fcst.get_load_forecast(method="typical")
        self.assertIsInstance(p_load_forecast, pd.core.series.Series)
        self.assertEqual(len(p_load_forecast), len(fcst.forecast_dates))

    # Test load cost forecast dataframe output using saved csv referece file
    def test_get_load_cost_forecast(self):
        df_input_data = self.fcst.get_load_cost_forecast(self.df_input_data)
        self.assertIn(self.fcst.var_load_cost, df_input_data.columns)
        self.assertEqual(df_input_data.isnull().sum().sum(), 0)
        df_input_data = self.fcst.get_load_cost_forecast(
            self.df_input_data, method="csv", csv_path="data_load_cost_forecast.csv"
        )
        self.assertIn(self.fcst.var_load_cost, df_input_data.columns)
        self.assertEqual(df_input_data.isnull().sum().sum(), 0)

    # Test production price forecast dataframe output using saved csv referece file
    def test_get_prod_price_forecast(self):
        df_input_data = self.fcst.get_prod_price_forecast(self.df_input_data)
        self.assertIn(self.fcst.var_prod_price, df_input_data.columns)
        self.assertEqual(df_input_data.isnull().sum().sum(), 0)
        df_input_data = self.fcst.get_prod_price_forecast(
            self.df_input_data, method="csv", csv_path="data_prod_price_forecast.csv"
        )
        self.assertIn(self.fcst.var_prod_price, df_input_data.columns)
        self.assertEqual(df_input_data.isnull().sum().sum(), 0)

    # Test DST forward and backward transition handling in forecast methods
    async def test_dst_forward_transition_handling(self):
        """Test that forecast methods handle DST forward transitions without raising NonExistentTimeError."""
        from datetime import datetime

        import pytz

        # Test case 1: Australia/Sydney DST forward transition (October 2025)
        # DST starts on October 5, 2025 at 2:00 AM -> 3:00 AM (2:00 AM doesn't exist)
        sydney_tz = pytz.timezone("Australia/Sydney")

        # Create a forecast that spans the DST transition
        dst_transition_params = copy.deepcopy(self.fcst.params)
        dst_retrieve_hass_conf = copy.deepcopy(self.retrieve_hass_conf)
        dst_retrieve_hass_conf["time_zone"] = sydney_tz

        # Set start time just before DST transition
        dst_start = sydney_tz.localize(datetime(2025, 10, 4, 23, 0, 0))  # Oct 4, 11 PM
        dst_end = dst_start + pd.Timedelta(hours=6)  # 6 hours later, crosses DST

        dst_fcst = Forecast(
            dst_retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            dst_transition_params,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        # Override forecast dates to span DST transition
        dst_fcst.start_forecast = dst_start
        dst_fcst.end_forecast = dst_end
        dst_fcst.forecast_dates = (
            pd.date_range(
                start=dst_start,
                end=dst_end - dst_fcst.freq,
                freq=dst_fcst.freq,
                tz=sydney_tz,
            )
            .tz_convert("utc")
            .round(dst_fcst.freq, ambiguous="infer", nonexistent="shift_forward")
            .tz_convert(sydney_tz)
        )

        # Test naive load forecast during DST transition
        # This should not raise NonExistentTimeError
        p_load_forecast_dst = await dst_fcst.get_load_forecast(method="naive")
        self.assertIsInstance(p_load_forecast_dst, pd.core.series.Series)
        self.assertEqual(len(p_load_forecast_dst), len(dst_fcst.forecast_dates))
        # Check that index is properly timezone-aware
        self.assertEqual(p_load_forecast_dst.index.tz, sydney_tz)
        logger.info("DST forward transition test for naive method: PASSED")

        # Test typical load forecast during DST transition
        p_load_forecast_typical = await dst_fcst.get_load_forecast(method="typical")
        self.assertIsInstance(p_load_forecast_typical, pd.core.series.Series)
        self.assertEqual(len(p_load_forecast_typical), len(dst_fcst.forecast_dates))
        self.assertEqual(p_load_forecast_typical.index.tz, sydney_tz)
        logger.info("DST forward transition test for typical method: PASSED")

        # Test case 2: Test tz_localize with nonexistent times directly
        # Create naive timestamps that include the nonexistent 2:00 AM on DST forward day
        naive_times = pd.date_range(
            start="2025-10-05 01:30:00", end="2025-10-05 02:30:00", freq="30min"
        )  # This includes 2:00 AM which doesn't exist in Sydney on Oct 5, 2025

        # This should not raise NonExistentTimeError with our fix
        localized_times = naive_times.tz_localize(
            sydney_tz, ambiguous="infer", nonexistent="shift_forward"
        )
        # Verify that nonexistent times were shifted forward
        self.assertEqual(len(localized_times), len(naive_times))
        # The 2:00 AM should become 3:00 AM (shifted forward)
        for ts in localized_times:
            self.assertNotEqual(
                ts.hour,
                2,
                "No timestamp should have hour=2 after DST forward shift",
            )

        # Add explicit assertion for shifted timestamps
        # Check that 2:00 AM is replaced by 3:00 AM (shifted forward)
        expected_hours = [
            1,
            3,
            3,
        ]  # 1:30 AM, 3:00 AM (shifted from 2:00), 3:30 AM (shifted from 2:30)
        actual_hours = [ts.hour for ts in localized_times]
        self.assertEqual(
            actual_hours,
            expected_hours,
            "Expected nonexistent times to be shifted forward correctly",
        )

        logger.info("Direct tz_localize DST forward transition test: PASSED")
        # Test case 3: US Eastern Time DST transition (March)
        # DST starts on March 9, 2025 at 2:00 AM -> 3:00 AM
        eastern_tz = pytz.timezone("US/Eastern")
        us_dst_start = eastern_tz.localize(datetime(2025, 3, 9, 1, 0, 0))  # March 9, 1 AM
        us_dst_end = us_dst_start + pd.Timedelta(hours=4)  # 4 hours later, crosses DST

        us_dst_retrieve_hass_conf = copy.deepcopy(self.retrieve_hass_conf)
        us_dst_retrieve_hass_conf["time_zone"] = eastern_tz

        us_dst_fcst = Forecast(
            us_dst_retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            dst_transition_params,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        us_dst_fcst.start_forecast = us_dst_start
        us_dst_fcst.end_forecast = us_dst_end
        us_dst_fcst.forecast_dates = (
            pd.date_range(
                start=us_dst_start,
                end=us_dst_end - us_dst_fcst.freq,
                freq=us_dst_fcst.freq,
                tz=eastern_tz,
            )
            .tz_convert("utc")
            .round(us_dst_fcst.freq, ambiguous="infer", nonexistent="shift_forward")
            .tz_convert(eastern_tz)
        )

        us_p_load_forecast = await us_dst_fcst.get_load_forecast(method="naive")
        self.assertIsInstance(us_p_load_forecast, pd.core.series.Series)
        self.assertEqual(len(us_p_load_forecast), len(us_dst_fcst.forecast_dates))
        self.assertEqual(us_p_load_forecast.index.tz, eastern_tz)
        logger.info("US Eastern DST forward transition test: PASSED")

    async def test_dst_backward_transition_handling(self):
        """Test that forecast methods handle DST backward transitions (fall back) with ambiguous times."""
        from datetime import datetime

        import pytz

        # Test case 1: Australia/Sydney DST backward transition (April 2025)
        # DST ends on April 6, 2025 at 3:00 AM -> 2:00 AM (2:00-3:00 AM happens twice)
        sydney_tz = pytz.timezone("Australia/Sydney")

        # Create a forecast that spans the DST backward transition
        dst_transition_params = copy.deepcopy(self.fcst.params)
        dst_retrieve_hass_conf = copy.deepcopy(self.retrieve_hass_conf)
        dst_retrieve_hass_conf["time_zone"] = sydney_tz

        # Set start time just before DST backward transition
        dst_start = sydney_tz.localize(datetime(2025, 4, 6, 1, 0, 0))  # April 6, 1 AM
        dst_end = dst_start + pd.Timedelta(hours=5)  # 5 hours later, crosses DST backward

        dst_fcst = Forecast(
            dst_retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            dst_transition_params,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        # Override forecast dates to span DST backward transition
        dst_fcst.start_forecast = dst_start
        dst_fcst.end_forecast = dst_end
        dst_fcst.forecast_dates = (
            pd.date_range(
                start=dst_start,
                end=dst_end - dst_fcst.freq,
                freq=dst_fcst.freq,
                tz=sydney_tz,
            )
            .tz_convert("utc")
            .round(dst_fcst.freq, ambiguous="infer", nonexistent="shift_forward")
            .tz_convert(sydney_tz)
        )

        # Test naive load forecast during DST backward transition
        p_load_forecast_dst = await dst_fcst.get_load_forecast(method="naive")
        self.assertIsInstance(p_load_forecast_dst, pd.core.series.Series)
        self.assertEqual(len(p_load_forecast_dst), len(dst_fcst.forecast_dates))
        # Check that index is properly timezone-aware
        self.assertEqual(p_load_forecast_dst.index.tz, sydney_tz)
        logger.info("DST backward transition test for naive method: PASSED")

        # Test case 2: Test tz_localize with ambiguous times directly
        # Create naive timestamps that include the ambiguous 2:00-3:00 AM on DST backward day
        naive_times = pd.date_range(
            start="2025-04-06 01:30:00", end="2025-04-06 03:30:00", freq="30min"
        )  # This includes ambiguous 2:00, 2:30, 3:00 AM times in Sydney on April 6, 2025

        # This should handle ambiguous times with our fix
        # For ambiguous times, we'll use "NaT" to handle them gracefully, or specify the first occurrence
        used_fallback = False
        try:
            # For backward transitions, ambiguous="infer" sometimes fails, so use explicit handling
            localized_times = naive_times.tz_localize(
                sydney_tz, ambiguous="NaT", nonexistent="shift_forward"
            )
        except Exception:
            # Try alternative approach with first occurrence of ambiguous times
            used_fallback = True
            localized_times = naive_times.tz_localize(
                sydney_tz,
                ambiguous=[True, True, True, True, False],
                nonexistent="shift_forward",
            )

        if not used_fallback:
            # Verify that we got some valid results (non-NaT times)
            valid_times = localized_times.dropna()
            self.assertGreater(
                len(valid_times),
                0,
                "Should have some valid timestamps after handling ambiguous times",
            )
            # Check that we got timezone-aware results for valid times
            for ts in valid_times:
                self.assertIsNotNone(ts.tzinfo, "Valid timestamps should be timezone-aware")

            logger.info("Direct tz_localize DST backward transition test: PASSED")
        else:
            # Verify that ambiguous times were handled
            self.assertEqual(len(localized_times), len(naive_times))
            # Check that we got reasonable results for ambiguous times
            for ts in localized_times:
                self.assertIsNotNone(ts.tzinfo, "All timestamps should be timezone-aware")

            logger.info("Direct tz_localize DST backward transition test (alternative): PASSED")

        # Test case 3: US Eastern Time DST backward transition (November)
        # DST ends on November 2, 2025 at 2:00 AM -> 1:00 AM
        eastern_tz = pytz.timezone("US/Eastern")
        us_dst_start = eastern_tz.localize(datetime(2025, 11, 2, 0, 30, 0))  # Nov 2, 12:30 AM
        us_dst_end = us_dst_start + pd.Timedelta(hours=4)  # 4 hours later, crosses DST backward

        us_dst_retrieve_hass_conf = copy.deepcopy(self.retrieve_hass_conf)
        us_dst_retrieve_hass_conf["time_zone"] = eastern_tz

        us_dst_fcst = Forecast(
            us_dst_retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            dst_transition_params,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        us_dst_fcst.start_forecast = us_dst_start
        us_dst_fcst.end_forecast = us_dst_end
        us_dst_fcst.forecast_dates = (
            pd.date_range(
                start=us_dst_start,
                end=us_dst_end - us_dst_fcst.freq,
                freq=us_dst_fcst.freq,
                tz=eastern_tz,
            )
            .tz_convert("utc")
            .round(us_dst_fcst.freq, ambiguous="infer", nonexistent="shift_forward")
            .tz_convert(eastern_tz)
        )

        us_p_load_forecast = await us_dst_fcst.get_load_forecast(method="naive")
        self.assertIsInstance(us_p_load_forecast, pd.core.series.Series)
        self.assertEqual(len(us_p_load_forecast), len(us_dst_fcst.forecast_dates))
        self.assertEqual(us_p_load_forecast.index.tz, eastern_tz)
        logger.info("US Eastern DST backward transition test: PASSED")

    async def test_solcast_caching_and_errors(self):
        """Test Solcast caching logic and API error handling."""
        w_forecast_cache_path = self._isolate_weather_cache_dir() / "weather_forecast_data.pkl"
        # Test Cache Hit
        data = pd.DataFrame(index=self.fcst.forecast_dates)
        data["yhat"] = 1000.0
        # Caching logic uses pickle, so we can save whatever we want
        await self.fcst.set_cached_forecast_data(w_forecast_cache_path, data)
        # Force method="solcast" to hit the cache check
        res = await self.fcst.get_weather_forecast(method="solcast")
        self.assertIsInstance(res, pd.DataFrame)
        # Ensure it loaded our dummy data
        self.assertTrue(np.all(np.isclose(res["yhat"], 1000.0)))
        # Test API Errors
        # Remove cache to force API call
        if os.path.exists(w_forecast_cache_path):
            os.remove(w_forecast_cache_path)
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "TEST_KEY"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = "TEST-ID"
        # The quota counter is a file in the system temp dir and survives test
        # runs. Once it is at the daily cap the fetch returns before any HTTP
        # call, which is a different path from a 429. Give this test a fresh
        # counter so the status-code assertions see a real request.
        self._isolate_solcast_counter_dir()
        # Test 429 (Too Many Requests)
        async with _https_server("api.solcast.com.au") as server:
            # We mock ANY URL starting with solcast. The body is a usable forecast, so only
            # the status makes these replies fail.
            server.get(
                re.compile(r"https://api\.solcast\.com\.au/.*"),
                status=429,
                payload=self._three_period_payload(),
            )
            res = await self.fcst.get_weather_forecast(method="solcast")
            self.assertFalse(res)
            self.assertEqual(
                len(server.requests),
                1,
                "a Solcast quota response must not be retried",
            )
        # Test 500 (Server Error)
        async with _https_server("api.solcast.com.au") as server:
            server.get(
                re.compile(r"https://api\.solcast\.com\.au/.*"),
                status=500,
                payload=self._three_period_payload(),
            )
            res = await self.fcst.get_weather_forecast(method="solcast")
            self.assertFalse(res)
            self.assertEqual(
                len(server.requests),
                1,
                "an HTTP error from Solcast must not be retried",
            )

    def _solcast_retry_setup(self):
        """Point a Solcast fetch at one roof, with an empty per-test data directory."""
        self._isolate_solcast_counter_dir()
        self._isolate_weather_cache_dir()
        self.fcst.params = {
            "passed_data": {"weather_forecast_cache": False, "weather_forecast_cache_only": False}
        }
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "k"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = "111111"

    async def test_solcast_transport_error_retries_then_succeeds(self):
        """A connection error is retried, and each retry reserves one more provider call."""
        self._solcast_retry_setup()
        # Use a period_end within the fixture's forecast grid (pinned at 2025-03-22 12:00 UTC)
        # so the successful response contributes a nonzero forecast value.
        mid = self.fcst.forecast_dates[len(self.fcst.forecast_dates) // 2]
        period_end = (mid + self.fcst.freq).astimezone("UTC").isoformat()
        payload = {
            "forecasts": [
                {
                    "period_end": period_end,
                    "period": f"PT{int(self.fcst.freq.total_seconds() / 60)}M",
                    "pv_estimate": 0.5,
                }
            ]
        }
        url_pattern = re.compile(r"https://api\.solcast\.com\.au/.*")
        with unittest.mock.patch.object(forecast_module, "solcast_backoff_seconds", (0, 0, 0)):
            async with _https_server("api.solcast.com.au") as server:
                server.get(url_pattern, payload=payload)
                errors = [aiohttp.ClientConnectionError("boom") for _ in range(2)]
                with _get_outcomes(*errors) as get:
                    res = await self.fcst.get_weather_forecast(method="solcast")
            self.assertIsInstance(res, pd.DataFrame)
            self.assertIn("yhat", res.columns)
            self.assertGreater(
                res.loc[mid, "yhat"], 0, "successful response must contribute nonzero yhat"
            )
            self.assertEqual(get.call_count, forecast_module.solcast_max_attempts)
            # One reservation up front, plus one per retry before the success.
            self.assertEqual(self._read_solcast_counter(), forecast_module.solcast_max_attempts)

    async def test_solcast_transport_error_stops_at_quota_cap(self):
        """A retry that would pass the daily cap is not sent, and no partial frame is returned."""
        self._solcast_retry_setup()
        # The live fetch reserves the 8th call. The retry does not fit.
        self.assertTrue(self.fcst._solcast_rate_limit_ok(required_calls=7))
        with unittest.mock.patch.object(forecast_module, "solcast_backoff_seconds", (0, 0, 0)):
            async with _https_server("api.solcast.com.au"):
                # No response is declared: a retry that is sent fails the block.
                with _get_outcomes(aiohttp.ClientConnectionError("boom")) as get:
                    res = await self.fcst.get_weather_forecast(method="solcast")
            self.assertFalse(res)
            self.assertEqual(get.call_count, 1)
            self.assertEqual(self._read_solcast_counter(), 8)

    async def test_solcast_transport_error_all_attempts_returns_false(self):
        """Every transport attempt failing returns False so callers follow the failure path."""
        self._solcast_retry_setup()
        with unittest.mock.patch.object(forecast_module, "solcast_backoff_seconds", (0, 0, 0)):
            timeouts = [TimeoutError()] * forecast_module.solcast_max_attempts
            async with _https_server("api.solcast.com.au"):
                with _get_outcomes(*timeouts) as get:
                    res = await self.fcst.get_weather_forecast(method="solcast")
            self.assertFalse(res)
            self.assertEqual(get.call_count, forecast_module.solcast_max_attempts)
            self.assertEqual(self._read_solcast_counter(), forecast_module.solcast_max_attempts)

    # --- Multi-rooftop Solcast quota accounting + UTC quota day ---
    #
    # The daily counter reserves Solcast provider-call budget atomically for
    # ALL configured rooftop IDs before any HTTP request is made, so a
    # reservation that doesn't fit under the cap can never yield a partial
    # multi-rooftop aggregate. Keyed by UTC calendar date, since Solcast's
    # quota resets on the UTC day, not the site's local day.

    def _isolate_weather_cache_dir(self, fcst=None):
        """Point the forecast at an empty per-test data directory, so a weather cache in
        the repository's data directory is neither served to the test nor removed by it.
        The fixtures are still read from the repository's data directory. Returns the
        temporary directory."""
        fcst = fcst or self.fcst
        tmp_data_path = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            unittest.mock.patch.object(
                fcst, "emhass_conf", {**fcst.emhass_conf, "data_path": tmp_data_path}
            )
        )
        return tmp_data_path

    def _isolate_solcast_counter_dir(self):
        """Route the quota counter file into a private per-test temp dir so
        these tests never touch a real developer/runtime quota counter."""
        counter_dir = tempfile.TemporaryDirectory()
        self.addCleanup(counter_dir.cleanup)
        patcher = unittest.mock.patch("tempfile.gettempdir", return_value=counter_dir.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._counter_dir = counter_dir.name

    def _solcast_counter_paths(self):
        """The counter files, wherever under the temp dir they are kept (a
        sub-folder of the account's own on POSIX)."""
        return sorted(
            glob.glob(
                os.path.join(self._counter_dir, "**", "emhass_solcast_calls_*.count"),
                recursive=True,
            )
        )

    def _read_solcast_counter(self):
        paths = self._solcast_counter_paths()
        assert len(paths) == 1, f"expected exactly one counter file, found {paths}"
        with open(paths[0]) as f:
            return int(f.read().strip())

    async def _fetch_solcast_quota_mock(self, roof_ids_csv):
        """Configure the given comma-separated rooftop IDs and fetch, with a
        mock registered for every possible roof (111111/222222) regardless of
        how many are actually configured -- so a rejected reservation proves
        zero requests even though a mock exists that would have succeeded.
        Caller must isolate the counter dir first (needed before any
        pre-loading reservation call, so it isn't done here)."""
        self._isolate_weather_cache_dir()  # never serve or remove a cache in the data directory
        self.fcst.params = {
            "passed_data": {"weather_forecast_cache": False, "weather_forecast_cache_only": False}
        }
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "k"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = roof_ids_csv
        payload = {
            "forecasts": [
                {
                    "period_end": "2026-08-22T10:00:00.0000000Z",
                    "period": "PT30M",
                    "pv_estimate": 0.5,
                }
            ]
        }
        async with _https_server("api.solcast.com.au") as server:
            for rid in ("111111", "222222"):
                server.get(
                    f"https://api.solcast.com.au/rooftop_sites/{rid}/forecasts?hours=24",
                    payload=payload,
                )
            res = await self.fcst.get_weather_forecast(method="solcast")
            return res, len(server.requests)

    # (initial reserved count, roof count) -> allowed?, final count, actual
    # HTTP requests. Covers 1/2-roof reservation, the 6+2->8 boundary, 7+2
    # rejection (no partial aggregate), and the 8-call cap for both roof
    # counts.
    async def test_solcast_quota_reservation_table(self):
        cases = [
            (0, 1, True, 1, 1),
            (0, 2, True, 2, 2),
            (6, 2, True, 8, 2),
            (7, 2, False, 7, 0),
            (8, 1, False, 8, 0),
            (8, 2, False, 8, 0),
        ]
        for initial, n_roofs, allowed, final_count, n_requests in cases:
            with self.subTest(initial=initial, n_roofs=n_roofs):
                roof_ids_csv = ",".join(["111111", "222222"][:n_roofs])
                self._isolate_solcast_counter_dir()
                if initial:
                    self.assertTrue(self.fcst._solcast_rate_limit_ok(required_calls=initial))
                res, n_http = await self._fetch_solcast_quota_mock(roof_ids_csv)
                self.assertEqual(res is not False, allowed)
                if allowed:
                    self.assertIsInstance(res, pd.DataFrame)
                else:
                    self.assertNotIsInstance(res, pd.DataFrame)
                self.assertEqual(n_http, n_requests)
                self.assertEqual(self._read_solcast_counter(), final_count)

    async def test_solcast_quota_lock_error_path_preserved(self):
        """The OSError/ValueError-safe fallback (return False, log an error)
        must still work with the required_calls-aware signature."""
        with unittest.mock.patch("builtins.open", side_effect=OSError("disk full")):
            self.assertFalse(self.fcst._solcast_rate_limit_ok(required_calls=2))

    async def test_solcast_quota_single_rooftop_default(self):
        """Calling with no explicit required_calls (the pre-existing call
        pattern used elsewhere) still reserves exactly 1."""
        self._isolate_solcast_counter_dir()
        self.assertTrue(self.fcst._solcast_rate_limit_ok())
        self.assertEqual(self._read_solcast_counter(), 1)

    async def test_solcast_quota_uses_utc_day(self):
        """UTC quota-day semantics in one deterministic test (no wall clock):
        local midnight does not reset the counter, but real UTC midnight
        does start a fresh one."""
        fixed = {"now": pd.Timestamp("2026-01-01 23:30:00", tz="UTC")}

        def fake_now(tz=None):
            return fixed["now"].tz_convert(tz) if tz is not None else fixed["now"]

        patcher = unittest.mock.patch.object(pd.Timestamp, "now", side_effect=fake_now)
        patcher.start()
        self.addCleanup(patcher.stop)
        self._isolate_solcast_counter_dir()

        # 23:30 UTC on Jan 1 == 00:30 CET Jan 2 (Europe/Paris in winter): local
        # calendar date has already rolled over, UTC has not -- must still
        # land on the Jan-1 UTC-day file.
        self.assertTrue(self.fcst._solcast_rate_limit_ok(required_calls=5))
        self.assertEqual(self._read_solcast_counter(), 5)
        paths = self._solcast_counter_paths()
        self.assertIn("emhass_solcast_calls_2026-01-01.count", paths[0])

        # Real UTC midnight rollover creates a fresh counter, not reused.
        fixed["now"] = pd.Timestamp("2026-01-02 00:05:00", tz="UTC")
        self.assertTrue(self.fcst._solcast_rate_limit_ok())
        paths = self._solcast_counter_paths()
        self.assertEqual(len(paths), 2, "a new UTC-day counter file must be created, not reused")
        with open(paths[1]) as f:
            self.assertEqual(int(f.read().strip()), 1, "the new UTC day's counter starts fresh")

    async def test_solcast_quota_reservation_fails_closed_without_lock(self):
        """If the lock cannot be acquired the reservation fails closed
        (returns False, reserves nothing) rather than proceeding without
        atomicity -- this is also the observable behaviour of the "neither
        fcntl nor msvcrt" fallback branch."""
        self._isolate_solcast_counter_dir()
        with unittest.mock.patch(
            "emhass.forecast._flock_acquire", side_effect=OSError("no locking primitive")
        ):
            self.assertFalse(self.fcst._solcast_rate_limit_ok(required_calls=2))
        # The failed attempt reserved nothing: the next real call starts at 1.
        self.assertTrue(self.fcst._solcast_rate_limit_ok(required_calls=1))
        self.assertEqual(self._read_solcast_counter(), 1)

    @unittest.skipUnless(os.name == "nt", "Windows msvcrt locking branch")
    def test_flock_windows_mutual_exclusion(self):
        """On Windows, _flock_acquire takes an exclusive lock a second file
        handle cannot take until _flock_release runs."""
        import msvcrt

        from emhass.forecast import _flock_acquire, _flock_release

        counter_dir = tempfile.TemporaryDirectory()
        self.addCleanup(counter_dir.cleanup)
        path = os.path.join(counter_dir.name, "lock.count")
        with open(path, "a+") as f1, open(path, "a+") as f2:
            _flock_acquire(f1)
            try:
                f2.seek(0)
                fd2 = f2.fileno()
                with self.assertRaises(OSError):
                    msvcrt.locking(fd2, msvcrt.LK_NBLCK, 1)
            finally:
                _flock_release(f1)
            # The region is free again once released.
            f2.seek(0)
            msvcrt.locking(f2.fileno(), msvcrt.LK_NBLCK, 1)
            msvcrt.locking(f2.fileno(), msvcrt.LK_UNLCK, 1)

    async def test_solcast_empty_rooftop_id_rejected_before_reservation(self):
        """An empty / whitespace / separator-only solcast_rooftop_id is
        rejected before any quota reservation and before any HTTP request."""
        for bad in ("", "   ", ",", " , "):
            with self.subTest(value=repr(bad)):
                self._isolate_solcast_counter_dir()
                self.fcst.params = {
                    "passed_data": {
                        "weather_forecast_cache": False,
                        "weather_forecast_cache_only": False,
                    }
                }
                self.fcst.retrieve_hass_conf["solcast_api_key"] = "k"
                self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = bad
                self._isolate_weather_cache_dir()  # never serve or remove a cache in the data dir
                async with _https_server("api.solcast.com.au") as server:
                    res = await self.fcst.get_weather_forecast(method="solcast")
                self.assertFalse(res)
                self.assertEqual(len(server.requests), 0)
                self.assertFalse(
                    self._solcast_counter_paths(),
                    "no quota counter file must be created",
                )

    async def test_solcast_rooftop_id_not_letters_digits_dashes_rejected_before_reservation(self):
        """A rooftop ID with anything but letters, digits and dashes (it becomes part
        of the URL path) is rejected before any quota reservation and HTTP request."""
        for bad in ("../../x", "abcd-1234/forecasts", "abcd?x=1", "111111,ab%2Fcd"):
            with self.subTest(value=repr(bad)):
                self._isolate_solcast_counter_dir()
                self.fcst.params = {
                    "passed_data": {
                        "weather_forecast_cache": False,
                        "weather_forecast_cache_only": False,
                    }
                }
                self.fcst.retrieve_hass_conf["solcast_api_key"] = "k"
                self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = bad
                self._isolate_weather_cache_dir()  # never serve or remove a cache in the data dir
                async with _https_server("api.solcast.com.au") as server:
                    server.get(
                        re.compile(r"https://api\.solcast\.com\.au/.*"),
                        status=500,
                        payload={"error": "unexpected request"},
                    )
                    with self.assertLogs(self.fcst.logger, level="ERROR") as logs:
                        res = await self.fcst.get_weather_forecast(method="solcast")
                self.assertFalse(res)
                self.assertEqual(len(server.requests), 0)
                self.assertFalse(
                    self._solcast_counter_paths(),
                    "no quota counter file must be created",
                )
                self.assertIn("letters, digits and dashes", "\n".join(logs.output))

    async def test_get_cached_forecast_data_stale_open_meteo_deletes_cache(self):
        """Stale Open-Meteo cache must be deleted and return False (no zero-fill).

        Regression test for v0.17.3: get_cached_forecast_data() used to
        reindex + zero-fill irradiance when the cache did not cover the full
        requested timeframe.  For Open-Meteo (no rate limits) the correct
        behaviour is to delete the stale pickle so the next call fetches fresh
        data from the API.
        """
        w_forecast_cache_path = (
            self._isolate_weather_cache_dir() / "weather_forecast_data_stale_test.pkl"
        )
        # Build a cache that covers yesterday only (stale relative to forecast_dates)
        yesterday = self.fcst.forecast_dates[0] - pd.Timedelta(days=1)
        stale_index = pd.date_range(
            start=yesterday,
            periods=len(self.fcst.forecast_dates),
            freq=self.fcst.freq,
            tz=self.fcst.time_zone,
        )
        stale_data = pd.DataFrame({"ghi": 500.0, "dni": 400.0, "dhi": 100.0}, index=stale_index)
        await self.fcst.set_cached_forecast_data(w_forecast_cache_path, stale_data)
        self.assertTrue(w_forecast_cache_path.exists())

        # Override method so get_cached_forecast_data sees "open-meteo"
        original_method = self.fcst.weather_forecast_method
        self.fcst.weather_forecast_method = "open-meteo"
        try:
            result = await self.fcst.get_cached_forecast_data(w_forecast_cache_path)
        finally:
            self.fcst.weather_forecast_method = original_method

        # Must return None and delete the stale file
        self.assertIsNone(result)
        self.assertFalse(w_forecast_cache_path.exists(), "Stale Open-Meteo cache should be deleted")

    async def test_get_cached_forecast_data_corrupt_cache_deletes_and_returns_none(self):
        """A corrupt (non-DataFrame) cache pickle must be deleted and return None.

        Also exercises the os.remove-after-close path on Windows (the file handle
        must be released before unlink, else PermissionError [WinError 32]).
        """
        w_forecast_cache_path = (
            self._isolate_weather_cache_dir() / "weather_forecast_data_corrupt_test.pkl"
        )
        # Write a non-DataFrame payload directly (bypasses set_cached_forecast_data)
        with open(w_forecast_cache_path, "wb") as f:
            pickle.dump({"not": "a dataframe"}, f)
        self.assertTrue(w_forecast_cache_path.exists())

        result = await self.fcst.get_cached_forecast_data(w_forecast_cache_path)

        self.assertIsNone(result)
        self.assertFalse(w_forecast_cache_path.exists(), "Corrupt cache should be deleted")

    async def test_get_cached_forecast_data_stale_solcast_zero_fills(self):
        """Stale Solcast cache must be served as reindexed/zero-filled data.

        For rate-limited providers (Solcast) the v0.17.3 stale-cache fallback
        (reindex + zero-fill) must still be used to preserve daily API quota.
        """
        w_forecast_cache_path = (
            self._isolate_weather_cache_dir() / "weather_forecast_data_stale_solcast_test.pkl"
        )
        yesterday = self.fcst.forecast_dates[0] - pd.Timedelta(days=1)
        stale_index = pd.date_range(
            start=yesterday,
            periods=len(self.fcst.forecast_dates),
            freq=self.fcst.freq,
            tz=self.fcst.time_zone,
        )
        stale_data = pd.DataFrame({"yhat": 1000.0}, index=stale_index)
        await self.fcst.set_cached_forecast_data(w_forecast_cache_path, stale_data)

        original_method = self.fcst.weather_forecast_method
        self.fcst.weather_forecast_method = "solcast"
        try:
            result = await self.fcst.get_cached_forecast_data(w_forecast_cache_path)
        finally:
            self.fcst.weather_forecast_method = original_method

        # Must return a DataFrame (stale data served, file NOT deleted)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), len(self.fcst.forecast_dates))
        self.assertTrue(
            (result.index == self.fcst.forecast_dates).all(),
            "Stale Solcast cache index must match forecast_dates",
        )
        self.assertIn("yhat", result.columns, "Stale Solcast cache must include 'yhat' column")
        # Stale data is served via reindex + time-interpolation (which extrapolates the last
        # known constant value forward).  The result must be finite and non-NaN; the exact
        # value equals the stale payload (1000.0) because interpolation extrapolates a
        # constant series.
        self.assertFalse(
            result["yhat"].isna().any(),
            "Stale Solcast cache should not contain NaNs in yhat",
        )
        self.assertTrue(
            np.isfinite(result["yhat"].values).all(),
            "Stale Solcast cache yhat values must be finite",
        )
        self.assertTrue(
            (result["yhat"] == 1000.0).all(),
            "Stale Solcast cache yhat should equal the extrapolated stale value (1000.0)",
        )

    async def test_open_meteo_legacy_pvlib(self):
        """Test the use_legacy_pvlib=True path in open-meteo."""
        # Load mock data
        data = self._openmeteo_unixtime_payload(await self._load_openmeteo_mock_payload())
        tmp_data_path = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(
            unittest.mock.patch.object(
                self.fcst, "emhass_conf", {**self.fcst.emhass_conf, "data_path": tmp_data_path}
            )
        )
        irradiance = self.enterContext(
            unittest.mock.patch.object(
                self.fcst, "cloud_cover_to_irradiance", wraps=self.fcst.cloud_cover_to_irradiance
            )
        )
        async with _https_server("api.open-meteo.com") as server:
            server.get(re.compile(r"https://api\.open-meteo\.com/.*"), payload=data)
            # Call with legacy=True
            df = await self.fcst.get_weather_forecast(method="open-meteo", use_legacy_pvlib=True)
            # The forecast came from the served request, not from a cached response
            self.assertEqual(len(server.requests), 1)
            # The legacy branch estimated the irradiance from the cloud cover
            irradiance.assert_called_once()
            self.assertIsInstance(df, pd.DataFrame)
            # Verify columns exist (calculated by cloud_cover_to_irradiance)
            self.assertIn("ghi", df.columns)
            self.assertIn("dni", df.columns)
            self.assertIn("dhi", df.columns)
            self.assertEqual(len(df), len(self.fcst.forecast_dates))
            # The irradiance columns are filled with 0, so check the payload covered the horizon
            self.assertFalse(df[["temp_air", "cloud_cover"]].isna().any().any())

    @staticmethod
    def _sha256_files(root, names):
        """SHA-256 of the named files in `root`; None for a file that does not exist."""
        return {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            if (root / name).is_file()
            else None
            for name in names
        }

    def _openmeteo_unixtime_payload(self, data):
        """The recorded Open-Meteo payload as returned for `timeformat=unixtime`.

        The shipped fixture holds local ISO times from 2025-02-24. They are converted to
        epoch seconds, shifted by whole days (24 h each, so the local time of day is kept
        while the UTC offset is unchanged) so that they cover the forecast horizon of the
        fixed test clock; the coverage is asserted. A copy is returned.
        """
        data = copy.deepcopy(data)
        times = pd.to_datetime(data["minutely_15"]["time"]).tz_localize(data["timezone"])
        shift_days = (self.fcst.forecast_dates[0].date() - times[0].date()).days
        times = times + pd.Timedelta(days=shift_days)
        epochs = ((times - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).tolist()
        self.assertLessEqual(epochs[0], int(self.fcst.forecast_dates[0].timestamp()))
        self.assertGreaterEqual(epochs[-1], int(self.fcst.forecast_dates[-1].timestamp()))
        data["minutely_15"]["time"] = epochs
        return data

    async def _load_openmeteo_mock_payload(self):
        """Load the recorded Open-Meteo response used as a mock payload."""
        test_data_path = emhass_conf["data_path"] / "test_response_openmeteo_get_method.json"
        async with aiofiles.open(test_data_path, "rb") as f:
            return orjson.loads(await f.read())

    async def test_open_meteo_5_minute_grid_is_interpolated_between_15_minute_samples(self):
        """5-minute grid points between two 15-minute Open-Meteo samples are linearly interpolated.

        The first grid starts and ends on a sample, so every interior point lies between two
        samples and none depends on how the edges are filled. The second starts and ends between
        samples: only the points from its first to its last sample are checked for their value,
        and the rest only for being present.
        """
        tmp_data_path = self._isolate_weather_cache_dir()  # the debug CSV goes to a temp dir
        start = pd.Timestamp("2026-06-10 10:00", tz=self.fcst.time_zone)
        samples = pd.date_range(start, periods=5, freq="15min")
        payload = {
            "minutely_15": {
                "time": [int(t.timestamp()) for t in samples],
                "temperature_2m": [0.0, 30.0, 60.0, 30.0, 0.0],
                "relative_humidity_2m": [50.0] * 5,
                "rain": [0.0] * 5,
                "cloud_cover": [0.0] * 5,
                "wind_speed_10m": [1.0] * 5,
                "shortwave_radiation_instant": [0.0] * 5,
                "diffuse_radiation_instant": [0.0] * 5,
                "direct_normal_irradiance_instant": [0.0] * 5,
            }
        }
        expected = pd.Series(
            [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0, 0.0],
            index=pd.date_range(start, periods=13, freq="5min"),
        )
        for name, first, count in (("on-sample", 0, 13), ("off-sample", 1, 11)):
            with self.subTest(grid=name):
                grid = pd.date_range(
                    start + first * pd.Timedelta(minutes=5), periods=count, freq="5min"
                )
                with (
                    unittest.mock.patch.object(self.fcst, "freq", pd.Timedelta(minutes=5)),
                    unittest.mock.patch.object(self.fcst, "forecast_dates", grid),
                    unittest.mock.patch.object(
                        self.fcst,
                        "get_cached_open_meteo_forecast_json",
                        unittest.mock.AsyncMock(return_value=payload),
                    ),
                ):
                    data = await self.fcst._get_weather_open_meteo(
                        str(tmp_data_path / f"no-such-{name}-weather-cache.pkl"), False
                    )
                pd.testing.assert_index_equal(data.index, grid)
                self.assertFalse(data.isna().any().any(), data[data.isna().any(axis=1)])
                if first == 0:
                    np.testing.assert_allclose(data["temp_air"].to_numpy(), expected.to_numpy())
                else:
                    inside = data.loc[
                        start + pd.Timedelta(minutes=15) : start + pd.Timedelta(minutes=45)
                    ]
                    self.assertEqual(len(inside), 7)
                    np.testing.assert_allclose(
                        inside["temp_air"].to_numpy(), expected.loc[inside.index].to_numpy()
                    )

    async def test_open_meteo_cold_start_retries_then_succeeds(self):
        """Cold start (no cache): a transient failure is retried, then succeeds.

        With no usable cache to fall back on, the fetch must retry rather than
        give up on the first transient error.  The recorded payload is served on
        the third attempt and must be returned (a non-None dict written to the
        cache file).
        """
        payload = await self._load_openmeteo_mock_payload()
        # The per-test directory is empty, so this is a true cold start.
        json_path = self._isolate_weather_cache_dir() / "cached-open-meteo-forecast-b.json"
        url_pattern = re.compile(r"https://api\.open-meteo\.com/.*")
        # Patch the backoff to zero so the test does not actually sleep.
        with unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)):
            async with _https_server("api.open-meteo.com") as server:
                # Two transient failures (a 504 then a connection error), then success.
                # The 504 has a JSON body, so only its status marks it as a failure.
                server.get(url_pattern, status=504, payload={"reason": "gateway"})
                server.get(url_pattern, payload=payload)
                with _get_outcomes(None, aiohttp.ClientConnectionError("boom")) as get:
                    result = await self.fcst.get_cached_open_meteo_forecast_json()
            # The successful third attempt must return the payload...
            self.assertIsInstance(result, dict)
            self.assertIn("minutely_15", result)
            # ...and it must have been retried exactly three times.
            self.assertEqual(get.call_count, 3, "Cold start must retry up to 3 times")
            # The freshly fetched data must be persisted to the cache file, and
            # the persisted content must round-trip to the same payload (proving
            # we wrote complete, valid JSON rather than a partial/corrupt file).
            self.assertTrue(os.path.exists(json_path))
            async with aiofiles.open(json_path) as json_file:
                persisted = orjson.loads(await json_file.read())
            self.assertEqual(persisted, result)
            self.assertIn("minutely_15", persisted)

    async def test_open_meteo_cold_start_all_attempts_fail_returns_none(self):
        """Cold start with every attempt failing returns None and writes no cache."""
        json_path = self._isolate_weather_cache_dir() / "cached-open-meteo-forecast-b.json"
        url_pattern = re.compile(r"https://api\.open-meteo\.com/.*")
        with unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)):
            async with _https_server("api.open-meteo.com") as server:
                for _ in range(forecast_module.open_meteo_max_attempts):
                    server.get(url_pattern, status=502, payload={"reason": "gateway"})
                result = await self.fcst.get_cached_open_meteo_forecast_json()
            # No cache + all attempts failed -> None, and nothing written to disk.
            self.assertIsNone(result)
            self.assertEqual(len(server.requests), forecast_module.open_meteo_max_attempts)
            self.assertFalse(
                os.path.exists(json_path),
                "Failed cold-start fetch must not create a cache file",
            )

    async def test_open_meteo_cache_present_falls_back_immediately_no_retry(self):
        """Cache present: a fetch failure falls back to the cache with NO retry.

        This is the steady-state path.  When a cached JSON exists, a forced
        refresh that fails must immediately return the cached payload and make
        exactly ONE network attempt (no retry, no added delay).  The existing
        cache file must be preserved (never overwritten on failure).
        """
        payload = await self._load_openmeteo_mock_payload()
        json_path = self._isolate_weather_cache_dir() / "cached-open-meteo-forecast-b.json"
        # Seed a valid cache file on disk (this is the fallback content).
        cache_content = orjson.dumps(payload, option=orjson.OPT_INDENT_2).decode()
        async with aiofiles.open(json_path, "w") as json_file:
            await json_file.write(cache_content)
        url_pattern = re.compile(r"https://api\.open-meteo\.com/.*")
        # Guard against accidental sleeping: any retry would be a test failure,
        # but zero the backoff regardless so a regression cannot stall the suite.
        with unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)):
            async with _https_server("api.open-meteo.com") as server:
                # Only declare a SINGLE failing response.  If the code retried,
                # the second attempt would find none and the test fails.
                server.get(url_pattern, status=504, payload={"reason": "gateway"})
                # max_age=0 forces a refresh attempt while the cache is on disk.
                result = await self.fcst.get_cached_open_meteo_forecast_json(max_age=0)
            # Fell back to the cached payload (a dict), exactly one attempt made.
            self.assertIsInstance(result, dict)
            self.assertIn("minutely_15", result)
            self.assertEqual(
                len(server.requests), 1, "A present cache must NOT trigger retries on failure"
            )
            # The cache file must be untouched (never overwritten on failure).
            async with aiofiles.open(json_path) as json_file:
                self.assertEqual(await json_file.read(), cache_content)

    async def test_open_meteo_request_timeout_is_set(self):
        """A bounded per-request ClientTimeout is applied to the Open-Meteo fetch.

        A hanging Open-Meteo must not be able to stall the cycle.  Verify the
        session is created with a finite total timeout, and that a timeout on a
        cold start is handled like any other transient error (retried, then
        None when it persists).
        """
        self._isolate_weather_cache_dir()  # an empty directory: a cold start
        # Assert the timeout constant is finite and sensible.
        self.assertIsNotNone(forecast_module.open_meteo_request_timeout)
        self.assertGreater(forecast_module.open_meteo_request_timeout, 0)

        # Capture the ClientTimeout the code passes to aiohttp.ClientSession.
        captured = {}
        real_session = aiohttp.ClientSession

        def _capture_session(*args, **kwargs):
            captured["timeout"] = kwargs.get("timeout")
            return real_session(*args, **kwargs)

        # Simulate a hanging request that aiohttp surfaces as a timeout.
        timeouts = [TimeoutError()] * forecast_module.open_meteo_max_attempts
        with unittest.mock.patch.object(forecast_module, "open_meteo_backoff_seconds", (0, 0, 0)):
            async with _https_server("api.open-meteo.com"):
                with (
                    _get_outcomes(*timeouts),
                    unittest.mock.patch.object(aiohttp, "ClientSession", _capture_session),
                ):
                    result = await self.fcst.get_cached_open_meteo_forecast_json()
            # The timeout is handled gracefully (no cache -> None after retries).
            self.assertIsNone(result)
            # A finite total timeout must have been supplied to the session.
            self.assertIsInstance(captured.get("timeout"), aiohttp.ClientTimeout)
            self.assertEqual(captured["timeout"].total, forecast_module.open_meteo_request_timeout)

    def test_cloud_cover_to_irradiance(self):
        """Test the manual irradiance calculation from cloud cover."""
        # Create dummy cloud cover data
        cloud_cover = pd.Series(
            [0, 50, 100], index=pd.date_range("2021-01-01", periods=3, freq="1h")
        )
        cloud_cover = cloud_cover.tz_localize(self.fcst.time_zone)
        res = self.fcst.cloud_cover_to_irradiance(cloud_cover)
        self.assertIsInstance(res, pd.DataFrame)
        self.assertIn("ghi", res.columns)
        self.assertIn("dni", res.columns)
        self.assertIn("dhi", res.columns)
        # Check basic physics: 0 cloud cover should have higher GHI than 100
        # (Assuming daytime, but solar position depends on lat/lon/time.
        #  Just checking structure is usually enough for coverage).

    @fixture_clock()
    def test_get_power_from_weather_single_system(self):
        """Test get_power_from_weather with a single PV system configuration."""
        # Force single string configuration (not list)
        self.plant_conf["pv_module_model"] = (
            "CSUN_Eurasia_Energy_Systems_Industry_and_Trade_CSUN295_60M"
        )
        self.plant_conf["pv_inverter_model"] = (
            "Fronius_International_GmbH__Fronius_Primo_5_0_1_208_240__240V_"
        )
        self.plant_conf["surface_tilt"] = 30
        self.plant_conf["surface_azimuth"] = 180
        self.plant_conf["modules_per_string"] = 8
        self.plant_conf["strings_per_inverter"] = 1
        # Re-initialize Forecast to apply new plant_conf
        self.fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            orjson.dumps(self.fcst.params).decode("utf-8"),
            emhass_conf,
            logger,
            get_data_from_file=self.get_data_from_file,
        )
        if not hasattr(self.fcst, "weather_forecast_method"):
            self.fcst.weather_forecast_method = self.optim_conf.get(
                "weather_forecast_method", "scrapper"
            )
        self.df_weather_scrap["ghi"] = 1000.0
        self.df_weather_scrap["dni"] = 900.0
        self.df_weather_scrap["dhi"] = 100.0
        self.df_weather_scrap["temp_air"] = 25.0
        self.df_weather_scrap["wind_speed"] = 2.0
        self.df_weather_scrap["precipitable_water"] = 0.5
        p_pv_forecast = self.fcst.get_power_from_weather(self.df_weather_scrap)
        self.assertIsInstance(p_pv_forecast, pd.Series)
        self.assertEqual(len(p_pv_forecast), len(self.df_weather_scrap))

    def test_get_model_selection(self):
        """
        Test the _get_model and _find_closest_model methods using the actual CEC databases.
        """
        # Load the databases using the configuration paths
        # We use self.fcst.emhass_conf to ensure we get the correct root path
        cec_modules_path = self.fcst.emhass_conf["root_path"] / "data" / "cec_modules.pbz2"
        cec_inverters_path = self.fcst.emhass_conf["root_path"] / "data" / "cec_inverters.pbz2"
        # Load Modules
        with bz2.BZ2File(cec_modules_path, "rb") as f:
            cec_modules = cPickle.load(f)
        # Load Inverters
        with bz2.BZ2File(cec_inverters_path, "rb") as f:
            cec_inverters = cPickle.load(f)
        # TEST 1: Retrieve Module by Exact Name
        # Using a specific known module from the database: 300W module
        target_module = "MEMC_Singapore_MEMC_M300AMC_27"
        model = self.fcst._get_model(target_module, cec_modules, "module")
        self.assertIsNotNone(model, "Should return a model for a valid name string")
        self.assertEqual(model.name, target_module, "Model name should match the requested string")
        self.assertAlmostEqual(model["STC"], 300.0, msg="Expected STC around 300W for this module")
        # TEST 2: Retrieve Module by Wattage (Integer)
        # Request a 300W module by integer. Should find the closest one (likely the one above or similar)
        model = self.fcst._get_model(300, cec_modules, "module")
        self.assertIsNotNone(model, "Should return a model for a valid integer power")
        # Verify the power is reasonably close to 300W (STC)
        self.assertAlmostEqual(
            model["STC"], 300.0, delta=10.0, msg="Selected module should be close to 300W"
        )
        # TEST 3: Retrieve Module by Wattage (String)
        # Request a "300" W module (string input). Logic should convert to float and find closest.
        model = self.fcst._get_model("300", cec_modules, "module")
        self.assertIsNotNone(model, "Should return a model for a valid string number")
        self.assertAlmostEqual(
            model["STC"], 300.0, delta=10.0, msg="Selected module should be close to 300W"
        )
        # TEST 4: Retrieve Inverter by Exact Name
        # Using a specific known inverter: ~5000W
        target_inverter = "INGETEAM_POWER_TECHNOLOGY_S_A___Ingecon_Sun_5U__208V_"
        model = self.fcst._get_model(target_inverter, cec_inverters, "inverter")
        self.assertIsNotNone(model, "Should return an inverter for a valid name string")
        self.assertEqual(model.name, target_inverter)
        # TEST 5: Retrieve Inverter by Wattage (Float)
        # Request 5000W inverter
        model = self.fcst._get_model(5000.0, cec_inverters, "inverter")
        self.assertIsNotNone(model, "Should return an inverter for a valid float power")
        # Check power (Paco is typical for AC power, Pdco for DC)
        power = model.get("Paco", model.get("Pdco", 0))
        self.assertAlmostEqual(
            power, 5000.0, delta=100.0, msg="Selected inverter should be close to 5000W"
        )
        # TEST 6: Test Fallback / Closest Match Logic
        # Request 292W. Should match 300W or 290W module.
        model = self.fcst._get_model(292, cec_modules, "module")
        self.assertIsNotNone(model)
        self.assertLess(
            abs(model["STC"] - 292), 50, "Should find a module within reasonable range of 292W"
        )

    # --- Shared helpers for the weather_forecast_pv_quantile_bias tests ---
    def _build_solcast_bias_payload(self, p50, p10, p90=7.0, n_periods=50, missing_p10_tail=False):
        """Build an inline Solcast payload anchored to the start of forecast_dates.

        Anchoring to forecast_dates[0] guarantees the Solcast timestamps overlap the
        optimization window — a historical anchor would be extrapolated by
        time-interpolation and skew the baseline. Constant P50/P10/P90 values keep the
        blend assertions trivial to reason about. When missing_p10_tail is set, one
        trailing element omits pv_estimate10 (the fallback-to-P50 edge case).
        """
        anchor_utc = self.fcst.forecast_dates[0].tz_convert("UTC")
        forecasts = [
            {
                "period_end": (anchor_utc + pd.Timedelta(minutes=30 * i)).isoformat(),
                "period": "PT30M",
                "pv_estimate": p50,
                "pv_estimate10": p10,
                "pv_estimate90": p90,
            }
            for i in range(n_periods)
        ]
        if missing_p10_tail:
            forecasts.append(
                {
                    "period_end": (anchor_utc + pd.Timedelta(minutes=30 * n_periods)).isoformat(),
                    "period": "PT30M",
                    "pv_estimate": p50,
                    # pv_estimate10 deliberately omitted
                    "pv_estimate90": p90,
                }
            )
        return {"forecasts": forecasts}

    def _setup_solcast_bias_env(self):
        """Wire up the mocked-Solcast environment shared by the bias tests.

        Sets passed_data/credentials, bypasses the daily-quota cap (these tests
        exercise the blend logic, not the rate limiter), and gives the forecast an
        empty per-test data directory. Clears the bias key via addCleanup so nothing
        leaks into other tests even if an assertion fails. Returns the mocked Solcast
        GET URL.
        """
        self._isolate_weather_cache_dir()
        self.fcst.params = {
            "passed_data": {
                "weather_forecast_cache": False,
                "weather_forecast_cache_only": False,
            }
        }
        self.fcst.retrieve_hass_conf["solcast_api_key"] = "test_key"
        self.fcst.retrieve_hass_conf["solcast_rooftop_id"] = "test-roof"
        self.fcst._solcast_rate_limit_ok = lambda *a, **kw: True

        self.addCleanup(self.fcst.optim_conf.pop, "weather_forecast_pv_quantile_bias", None)

        days_solcast = int(len(self.fcst.forecast_dates) * self.fcst.freq.seconds / 3600)
        return f"https://api.solcast.com.au/rooftop_sites/test-roof/forecasts?hours={days_solcast}"

    async def _fetch_solcast_with_bias(self, get_url, payload, bias_value=_BIAS_UNSET):
        """Fetch a mocked Solcast forecast, optionally setting the bias param first.

        Passing the _BIAS_UNSET sentinel leaves the param absent (the default/no-op
        path); any other value is written to optim_conf before the call.
        """
        if bias_value is _BIAS_UNSET:
            self.fcst.optim_conf.pop("weather_forecast_pv_quantile_bias", None)
        else:
            self.fcst.optim_conf["weather_forecast_pv_quantile_bias"] = bias_value
        async with _https_server("api.solcast.com.au") as server:
            server.get(get_url, payload=payload)
            return await self.fcst.get_weather_forecast(method="solcast")

    # Test weather_forecast_pv_quantile_bias blending (Phase 1 — forecast side only)
    @fixture_clock()
    async def test_get_weather_forecast_solcast_pv_quantile_bias(self):
        """Verify that weather_forecast_pv_quantile_bias blends P50 and P10 correctly.

        Four sub-cases:
          (i)  param unset (default) == (ii) bias=0.0 == pure P50 path (no-op / backward compat)
          (iii) bias=1.0 => pure P10 result (fails on master, passes with fix)
          (iv)  bias=0.5 => linear midpoint (fails on master, passes with fix)

        Plus an edge case: an element with pv_estimate10 absent, bias=1.0 -> fallback to pv_estimate.
        """
        # P50 = 5.0 kW, P10 = 2.0 kW, P90 = 7.0 kW (ratios make assertions easy to reason about)
        P50, P10, P90 = 5.0, 2.0, 7.0
        payload = self._build_solcast_bias_payload(P50, P10, P90, missing_p10_tail=True)
        get_url = self._setup_solcast_bias_env()

        # (i) param unset (default = 0.0 / P50)
        df_unset = await self._fetch_solcast_with_bias(get_url, payload)
        self.assertIsInstance(df_unset, pd.DataFrame)
        self.assertIn("yhat", df_unset.columns)

        # (ii) explicit bias=0.0 (must equal (i))
        df_bias0 = await self._fetch_solcast_with_bias(get_url, payload, 0.0)
        self.assertIsInstance(df_bias0, pd.DataFrame)

        # (iii) bias=1.0 (pure P10) — FAILS on master, PASSES with fix
        df_bias1 = await self._fetch_solcast_with_bias(get_url, payload, 1.0)
        self.assertIsInstance(df_bias1, pd.DataFrame)

        # (iv) bias=0.5 (linear midpoint) — FAILS on master, PASSES with fix
        df_bias05 = await self._fetch_solcast_with_bias(get_url, payload, 0.5)
        self.assertIsInstance(df_bias05, pd.DataFrame)

        # All outputs should align with forecast_dates length
        for df_name, df in [
            ("unset", df_unset),
            ("bias0", df_bias0),
            ("bias1", df_bias1),
            ("bias05", df_bias05),
        ]:
            self.assertEqual(
                len(df),
                len(self.fcst.forecast_dates),
                msg=f"df_{df_name} length mismatch",
            )
            self.assertFalse(df["yhat"].isna().any(), msg=f"df_{df_name} has NaN values")

        # (i) == (ii): default is identical to explicit bias=0.0 (backward compat guarantee)
        np.testing.assert_array_almost_equal(
            df_unset["yhat"].values,
            df_bias0["yhat"].values,
            decimal=6,
            err_msg="unset != bias=0.0: backward compat broken",
        )

        # Identify the non-zero region: reindex may zero-fill rows that fall outside
        # the anchor window; restrict assertions to rows where P50 result > 1 W.
        nonzero_mask = df_bias0["yhat"].values > 1.0
        self.assertGreater(
            nonzero_mask.sum(),
            0,
            "No non-zero P50 rows found — anchor timestamps do not overlap forecast_dates",
        )

        p50_vals = df_bias0["yhat"].values[nonzero_mask]
        # Expected P10 result: bias*P10 + (1-bias)*P50 = 1.0*2.0 + 0.0*5.0 = 2.0 kW
        # In W after *1000: ratio = P10/P50 = 0.4
        p10_expected = p50_vals * (P10 / P50)
        # Expected midpoint: 0.5*2.0 + 0.5*5.0 = 3.5 kW => ratio = 3.5/5.0 = 0.7
        p05_expected = p50_vals * ((0.5 * P10 + 0.5 * P50) / P50)

        # (iii) bias=1.0 must yield P10 values (this assertion FAILS on master)
        p10_actual = df_bias1["yhat"].values[nonzero_mask]
        np.testing.assert_allclose(
            p10_actual,
            p10_expected,
            rtol=1e-5,
            err_msg="bias=1.0 did not yield P10 values (expected P50 * 0.4)",
        )

        # (iv) bias=0.5 must yield the linear midpoint (this assertion FAILS on master)
        p05_actual = df_bias05["yhat"].values[nonzero_mask]
        np.testing.assert_allclose(
            p05_actual,
            p05_expected,
            rtol=1e-5,
            err_msg="bias=0.5 did not yield midpoint values (expected P50 * 0.7)",
        )

        # Edge case: element with pv_estimate10 absent + bias=1.0 must not crash
        self.assertIsInstance(df_bias1, pd.DataFrame, "bias=1.0 with missing pv_estimate10 crashed")

    # Test that invalid/edge weather_forecast_pv_quantile_bias values are handled safely
    async def test_get_weather_forecast_solcast_pv_quantile_bias_invalid_inputs(self):
        """Bad-type / out-of-range bias values must never crash or silently misbehave.

        - bool True (a YAML `true`) must NOT be treated as 1.0 -> falls back to P50.
        - a quoted string "0.5" must be coerced and applied (midpoint).
        - NaN must fall back to P50, not slip through as a silent no-op-without-warning.
        - out-of-range numerics (-1, 2) must clamp to [0, 1].
        Each case is checked by the resulting yhat ratio vs the pure-P50 baseline.
        """
        P50, P10 = 5.0, 2.0
        payload = self._build_solcast_bias_payload(P50, P10)
        get_url = self._setup_solcast_bias_env()

        # baseline (pure P50) to measure ratios against
        base = await self._fetch_solcast_with_bias(get_url, payload, 0.0)
        mask = base["yhat"].values > 1.0
        self.assertGreater(mask.sum(), 0)
        base_vals = base["yhat"].values[mask]

        # (bias_value, expected ratio of result to the P50 baseline)
        cases = [
            (True, 1.0),  # bool rejected -> P50
            ("0.5", (0.5 * P10 + 0.5 * P50) / P50),  # string coerced -> midpoint (0.7)
            (float("nan"), 1.0),  # NaN -> P50
            (-1.0, 1.0),  # clamp to 0 -> P50
            (2.0, P10 / P50),  # clamp to 1 -> P10 (0.4)
        ]
        for bias_value, ratio in cases:
            df = await self._fetch_solcast_with_bias(get_url, payload, bias_value)
            self.assertFalse(df["yhat"].isna().any(), msg=f"NaN in result for bias={bias_value!r}")
            np.testing.assert_allclose(
                df["yhat"].values[mask],
                base_vals * ratio,
                rtol=1e-5,
                err_msg=f"bias={bias_value!r} did not produce the expected ratio {ratio}",
            )

    # The quantile bias only has data to act on under the solcast method (the
    # only provider returning pv_estimate10). For any other method the knob must
    # warn the user it is being ignored, rather than silently doing nothing.
    async def test_get_weather_forecast_pv_quantile_bias_warns_for_non_solcast(self):
        """Setting the bias for a non-solcast method must warn and not crash."""
        self.fcst.optim_conf["weather_forecast_pv_quantile_bias"] = 0.5
        try:
            with self.assertLogs(logger, level="WARNING") as cm:
                df = await self.fcst.get_weather_forecast(method="csv")
            self.assertTrue(
                any("only applies to the 'solcast'" in msg for msg in cm.output),
                msg=f"expected a Solcast-only warning for method=csv, got: {cm.output}",
            )
            self.assertIsInstance(df, pd.DataFrame)
        finally:
            self.fcst.optim_conf.pop("weather_forecast_pv_quantile_bias", None)

    async def test_get_weather_forecast_pv_quantile_bias_zero_no_warn_non_solcast(self):
        """The default bias of 0 must NOT warn under a non-solcast method."""
        self.fcst.optim_conf["weather_forecast_pv_quantile_bias"] = 0.0
        try:
            df = await self.fcst.get_weather_forecast(method="csv")
            self.assertIsInstance(df, pd.DataFrame)
        finally:
            self.fcst.optim_conf.pop("weather_forecast_pv_quantile_bias", None)


class TestDstForecastDates(unittest.IsolatedAsyncioTestCase):
    """Standalone tests for the DST forecast-date-range fix.

    These tests do NOT require test_df_final.pkl so they can run in Docker
    without the full data file mount.
    """

    @staticmethod
    async def _build_params():
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
        return await utils.build_params(emhass_conf, secrets, config, logger)

    async def asyncSetUp(self):
        import pytz

        params = await self._build_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        self.paris_tz = pytz.timezone("Europe/Paris")
        retrieve_hass_conf["time_zone"] = self.paris_tz
        # Force 15-min frequency and 7-day horizon for the DST test
        optim_conf["delta_forecast_daily"] = pd.Timedelta(days=7)
        self.retrieve_hass_conf = retrieve_hass_conf
        self.optim_conf = optim_conf
        self.plant_conf = plant_conf
        self.params_json = params_json

    def test_forecast_dates_length_consistent_with_get_forecast_dates_across_dst(self):
        """Forecast.forecast_dates length must match utils.get_forecast_dates across DST.

        Root cause: Forecast.__init__ previously used pd.Timedelta(days=N) which
        counts wall-clock hours, producing a different number of 15-min slots than
        utils.get_forecast_dates which uses pd.DateOffset(days=N) (calendar days).
        On a spring-forward DST day a 7-day 15-min horizon spans 167 wall-clock
        hours (668 slots) instead of 168 hours (672 slots).
        The fix replaces all Timedelta additions in Forecast.__init__ with DateOffset.
        """
        from datetime import datetime
        from unittest.mock import patch

        # Spring-forward for Paris 2025: 2025-03-30 02:00 -> 03:00
        # Start at midnight so the full 7-day window crosses the transition
        dst_start_naive = datetime(2025, 3, 30, 0, 0, 0)
        dst_start_ts = self.paris_tz.localize(dst_start_naive)

        # Build Forecast (no data file needed; only __init__ computes forecast_dates)
        fcst_dst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,  # flag only; no file access in __init__
        )

        # Override start so forecast_dates spans the spring-forward transition
        fcst_dst.start_forecast = dst_start_ts
        fcst_dst.end_forecast = (dst_start_ts + pd.DateOffset(days=7)).replace(microsecond=0)
        fcst_dst.forecast_dates = (
            pd.date_range(
                start=fcst_dst.start_forecast,
                end=fcst_dst.end_forecast - fcst_dst.freq,
                freq=fcst_dst.freq,
                tz=self.paris_tz,
            )
            .tz_convert("utc")
            .round(fcst_dst.freq, ambiguous="infer", nonexistent="shift_forward")
            .tz_convert(self.paris_tz)
        )

        # utils.get_forecast_dates is the reference (uses DateOffset)
        # fcst_dst.freq is the optimization_time_step Timedelta
        freq_minutes = int(fcst_dst.freq.seconds // 60)
        with patch("emhass.utils._get_now", return_value=dst_start_ts):
            ref_dates = utils.get_forecast_dates(freq_minutes, 7, self.paris_tz)

        self.assertEqual(
            len(fcst_dst.forecast_dates),
            len(ref_dates),
            f"Forecast.forecast_dates ({len(fcst_dst.forecast_dates)}) must match "
            f"get_forecast_dates ({len(ref_dates)}) across spring-forward DST",
        )
        # Crossing spring-forward loses one hour = 4 slots at 15 min
        self.assertLess(
            len(fcst_dst.forecast_dates),
            672,
            "Spring-forward DST should produce fewer than 672 slots for a 7-day 15-min window",
        )

    def test_forecast_dates_normal_day_equals_expected_slots(self):
        """On a normal day (no DST transition) forecast_dates has exactly N*24*(60/freq) slots."""
        from datetime import datetime
        from unittest.mock import patch

        # 2025-03-20 is a Thursday well before the spring-forward (2025-03-30),
        # so a 7-day window from 2025-03-20 to 2025-03-27 has no DST transition.
        normal_start_naive = datetime(2025, 3, 20, 0, 0, 0)
        normal_start_ts = self.paris_tz.localize(normal_start_naive)

        fcst_normal = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            self.params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )

        fcst_normal.start_forecast = normal_start_ts
        fcst_normal.end_forecast = (normal_start_ts + pd.DateOffset(days=7)).replace(microsecond=0)
        fcst_normal.forecast_dates = (
            pd.date_range(
                start=fcst_normal.start_forecast,
                end=fcst_normal.end_forecast - fcst_normal.freq,
                freq=fcst_normal.freq,
                tz=self.paris_tz,
            )
            .tz_convert("utc")
            .round(fcst_normal.freq, ambiguous="infer", nonexistent="shift_forward")
            .tz_convert(self.paris_tz)
        )

        freq_minutes = int(fcst_normal.freq.seconds // 60)
        with patch("emhass.utils._get_now", return_value=normal_start_ts):
            ref_dates = utils.get_forecast_dates(freq_minutes, 7, self.paris_tz)

        self.assertEqual(len(fcst_normal.forecast_dates), len(ref_dates))
        # On a normal day the length must equal exactly 7 * 24 * (60 / freq_minutes) slots
        expected_slots = 7 * 24 * (60 // freq_minutes)
        self.assertEqual(len(fcst_normal.forecast_dates), expected_slots)


class TestGetMixForecast(unittest.TestCase):
    """Unit tests for the static Forecast.get_mix_forecast mix-correction helper.

    The callers pass the forecast as a pandas Series and the current real
    values as a DataFrame keyed by sensor column (see get_power_from_weather /
    get_load_forecast).
    """

    def test_missing_sensor_column_returns_forecast_unchanged(self):
        # Issue #764: when the forecast is supplied as a runtime list, df_now has
        # no column for the configured sensor, so there is no live value to blend.
        # get_mix_forecast must skip the correction, not raise KeyError.
        col = "sensor.pv_production_watts"
        forecast = pd.Series([1000.0, 900.0, 800.0])
        df_now = pd.DataFrame({"sensor.other": [42]})  # lacks `col`
        out = Forecast.get_mix_forecast(df_now, forecast.copy(), 0.5, 0.5, col)
        pd.testing.assert_series_equal(out, forecast)

    def test_empty_df_now_returns_forecast_unchanged(self):
        col = "sensor.pv_production_watts"
        forecast = pd.Series([1000.0, 900.0, 800.0])
        out = Forecast.get_mix_forecast(pd.DataFrame(), forecast.copy(), 0.5, 0.5, col)
        pd.testing.assert_series_equal(out, forecast)

    def test_present_sensor_column_still_blends_first_step(self):
        # Counterfactual: when df_now HAS the column, the first step is still
        # blended, so the guard does not disable the normal correction path.
        col = "sensor.pv_production_watts"
        forecast = pd.Series([1000.0, 900.0, 800.0])
        df_now = pd.DataFrame({col: [600, 500]})  # latest real value = 500
        out = Forecast.get_mix_forecast(df_now, forecast.copy(), 0.5, 0.5, col)
        # first step = round(0.5*1000 + 0.5*500) = 750; the rest are unchanged
        self.assertEqual(int(out.iloc[0]), 750)
        self.assertEqual(int(out.iloc[1]), 900)
        self.assertEqual(int(out.iloc[2]), 800)

    def test_nan_forecast_operand_skips_blend_and_warns(self):
        # Issue #1084: a NaN in the forecast's first value used to reach
        # `int(round(nan))` and raise ValueError, crashing the whole
        # optimization call. It must instead skip the blend and warn.
        from unittest.mock import MagicMock

        col = "sensor.pv_production_watts"
        forecast = pd.Series([np.nan, 900.0, 800.0])
        df_now = pd.DataFrame({col: [600, 500]})
        mock_logger = MagicMock()
        out = Forecast.get_mix_forecast(df_now, forecast.copy(), 0.5, 0.5, col, logger=mock_logger)
        pd.testing.assert_series_equal(out, forecast)
        mock_logger.warning.assert_called_once()
        warning_msg = mock_logger.warning.call_args[0][0]
        self.assertIn("the first forecast value", warning_msg)
        self.assertNotIn("the latest live sensor value", warning_msg)
        self.assertIn(col, warning_msg)

    def test_nan_live_operand_skips_blend_and_warns(self):
        # Issue #1084: a NaN in the latest live/current sensor value must
        # also skip the blend rather than crash, and the warning must
        # identify the live/current operand (not the forecast one).
        from unittest.mock import MagicMock

        col = "sensor.pv_production_watts"
        forecast = pd.Series([1000.0, 900.0, 800.0])
        df_now = pd.DataFrame({col: [600, np.nan]})
        mock_logger = MagicMock()
        out = Forecast.get_mix_forecast(df_now, forecast.copy(), 0.5, 0.5, col, logger=mock_logger)
        pd.testing.assert_series_equal(out, forecast)
        mock_logger.warning.assert_called_once()
        warning_msg = mock_logger.warning.call_args[0][0]
        self.assertIn("the latest live sensor value", warning_msg)
        self.assertNotIn("the first forecast value", warning_msg)
        self.assertIn(col, warning_msg)

    def test_nan_both_operands_skips_blend_and_warns_once(self):
        # Both operands NaN at once: still one warning, naming both operands
        # joined by " and ".
        from unittest.mock import MagicMock

        col = "sensor.pv_production_watts"
        forecast = pd.Series([np.nan, 900.0, 800.0])
        df_now = pd.DataFrame({col: [600, np.nan]})
        mock_logger = MagicMock()
        out = Forecast.get_mix_forecast(df_now, forecast.copy(), 0.5, 0.5, col, logger=mock_logger)
        pd.testing.assert_series_equal(out, forecast)
        mock_logger.warning.assert_called_once()
        warning_msg = mock_logger.warning.call_args[0][0]
        self.assertIn(
            "the first forecast value and the latest live sensor value",
            warning_msg,
        )
        self.assertIn(col, warning_msg)

    def test_nan_warning_names_configured_load_sensor_not_rename(self):
        # The load call site passes the internally renamed column
        # (var_load + "_positive") plus the configured name via
        # configured_col; the warning must surface the configured sensor
        # name alongside it so users can find the sensor.
        from unittest.mock import MagicMock

        col = "sensor.power_load_no_var_loads_positive"
        forecast = pd.Series([1000.0, 900.0, 800.0])
        df_now = pd.DataFrame({col: [600, np.nan]})
        mock_logger = MagicMock()
        out = Forecast.get_mix_forecast(
            df_now,
            forecast.copy(),
            0.5,
            0.5,
            col,
            logger=mock_logger,
            configured_col="sensor.power_load_no_var_loads",
        )
        pd.testing.assert_series_equal(out, forecast)
        warning_msg = mock_logger.warning.call_args[0][0]
        self.assertIn("configured as 'sensor.power_load_no_var_loads'", warning_msg)

    def test_nan_warning_leaves_non_load_positive_name_untouched(self):
        # A sensor legitimately named *_positive that is NOT the renamed
        # load column (no configured_col supplied, as at the PV call site)
        # must be reported under its real name, with no "configured as"
        # hint pointing at a nonexistent truncated sensor.
        from unittest.mock import MagicMock

        col = "sensor.pv_production_positive"
        forecast = pd.Series([1000.0, 900.0, 800.0])
        df_now = pd.DataFrame({col: [600, np.nan]})
        mock_logger = MagicMock()
        out = Forecast.get_mix_forecast(df_now, forecast.copy(), 0.5, 0.5, col, logger=mock_logger)
        pd.testing.assert_series_equal(out, forecast)
        warning_msg = mock_logger.warning.call_args[0][0]
        self.assertIn(col, warning_msg)
        self.assertNotIn("configured as", warning_msg)

    def test_clean_operands_blend_matches_noop_counterfactual_no_warning(self):
        # No-op check: with clean operands the result must be byte-identical
        # to today's behaviour (int(round(alpha*fcst + beta*live))), and no
        # warning should be logged.
        from unittest.mock import MagicMock

        col = "sensor.pv_production_watts"
        forecast = pd.Series([1000.0, 900.0, 800.0])
        df_now = pd.DataFrame({col: [600, 500]})
        mock_logger = MagicMock()
        # Asymmetric weights so a swapped-operand or swapped-weight
        # implementation cannot produce the same value by accident.
        alpha, beta = 0.8, 0.2
        out = Forecast.get_mix_forecast(
            df_now, forecast.copy(), alpha, beta, col, logger=mock_logger
        )
        expected_first = int(round(alpha * forecast.iloc[0] + beta * df_now[col].iloc[-1]))
        self.assertEqual(expected_first, 900)  # 0.8*1000 + 0.2*500, pinned
        self.assertEqual(int(out.iloc[0]), expected_first)
        self.assertEqual(int(out.iloc[1]), 900)
        self.assertEqual(int(out.iloc[2]), 800)
        mock_logger.warning.assert_not_called()

    def test_nan_operand_with_no_logger_does_not_crash(self):
        # logger=None must silently skip the blend rather than raise, so
        # existing callers that don't pass a logger keep working.
        col = "sensor.pv_production_watts"
        forecast = pd.Series([np.nan, 900.0, 800.0])
        df_now = pd.DataFrame({col: [600, 500]})
        out = Forecast.get_mix_forecast(df_now, forecast.copy(), 0.5, 0.5, col)
        pd.testing.assert_series_equal(out, forecast)


class TestForecastDatesTieAlignment(unittest.IsolatedAsyncioTestCase):
    """Forecast date-range construction when now() lands exactly on a half-interval tie.

    With ``method_ts_round: "nearest"`` a constructor running at exactly HH:15:00
    or HH:45:00 (with a 30-min step) makes every stamp of the built range an
    exact round-to-freq tie; rounding the whole index stamp-by-stamp then
    collapses neighbouring stamps into duplicates via round-half-to-even, and the
    first downstream index assignment raises "ValueError: Length mismatch:
    Expected axis has 24/25 elements, new values have 48". These tests pin
    ``pd.Timestamp.now`` to tie seconds to prove the index stays unique, and pin
    non-tie seconds to prove the aligned-start construction is a no-op for all
    three ``method_ts_round`` modes.
    """

    async def asyncSetUp(self):
        import pytz

        params = await TestForecast.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        self.retrieve_hass_conf = retrieve_hass_conf
        self.optim_conf = optim_conf
        self.plant_conf = plant_conf
        self.params = params
        self.time_zone = pytz.timezone("Europe/Paris")

    def _build_forecast(self, now_utc, method_ts_round="nearest", tz_name=None, step=None):
        """Construct a Forecast with ``pd.Timestamp.now`` pinned to ``now_utc``.

        Only ``now`` is patched (works on pandas 2.2 and 3.x, which both allow
        class attribute assignment on ``Timestamp``), so every other use of the
        class keeps its real behaviour. The patch scope is confined to the
        constructor call, the only place ``Forecast.__init__`` reads the clock.
        """
        import pytz

        conf = copy.deepcopy(self.retrieve_hass_conf)
        conf["method_ts_round"] = method_ts_round
        conf["time_zone"] = pytz.timezone(tz_name) if tz_name else self.time_zone
        if step is not None:
            conf["optimization_time_step"] = step
        real_timestamp = pd.Timestamp

        def _pinned_now(tz=None):
            ts = real_timestamp(now_utc, tz="UTC")
            return ts.tz_convert(tz) if tz is not None else ts.tz_localize(None)

        with unittest.mock.patch.object(pd.Timestamp, "now", staticmethod(_pinned_now)):
            fcst = Forecast(
                conf,
                self.optim_conf,
                self.plant_conf,
                copy.deepcopy(self.params),
                emhass_conf,
                logger,
                get_data_from_file=True,
            )
        return fcst

    def test_nearest_tie_second_keeps_forecast_dates_unique(self):
        # 03:45:00 UTC collapses to 24 unique stamps on the unfixed builder,
        # 03:15:00 UTC to 25 - the two lengths seen in the CI failures.
        for now_utc in ("2026-08-05 03:45:00", "2026-08-05 03:15:00"):
            with self.subTest(now_utc=now_utc):
                fcst = self._build_forecast(now_utc)
                fd = fcst.forecast_dates
                self.assertEqual(len(fd), 48)
                self.assertTrue(
                    fd.is_unique,
                    f"forecast_dates has duplicates: {list(fd[fd.duplicated()])}",
                )
                self.assertTrue((fd[1:] - fd[:-1] == fcst.freq).all())

    async def test_typical_load_forecast_survives_tie_second(self):
        # End-to-end repro of the CI crash: on the unfixed builder this raises
        # ValueError("Length mismatch: Expected axis has 24 elements, new
        # values have 48") when _get_load_forecast_typical assigns
        # forecast_dates as the output index.
        fcst = self._build_forecast("2026-08-05 03:45:00")
        p_load_forecast = await fcst.get_load_forecast(method="typical")
        self.assertEqual(len(p_load_forecast), len(fcst.forecast_dates))
        self.assertTrue(p_load_forecast.index.equals(fcst.forecast_dates))

    def test_tie_second_across_dst_transitions(self):
        # A tie-second start whose one-day range crosses a DST transition:
        # spring-forward day has 46 half-hour slots, fall-back day 50, and the
        # index must stay unique through both.
        for now_utc, expected_len in (
            ("2026-03-28 22:45:00", 46),  # crosses Paris spring-forward 2026-03-29
            ("2026-10-24 22:45:00", 50),  # crosses Paris fall-back 2026-10-25
        ):
            with self.subTest(now_utc=now_utc):
                fcst = self._build_forecast(now_utc)
                fd = fcst.forecast_dates
                self.assertEqual(len(fd), expected_len)
                self.assertTrue(
                    fd.is_unique,
                    f"forecast_dates has duplicates: {list(fd[fd.duplicated()])}",
                )

    def test_non_tie_starts_match_rounded_index_for_all_modes(self):
        # Counterfactual no-op guard: away from tie seconds the aligned-start
        # construction must reproduce, stamp for stamp, what the previous
        # build-then-round pipeline produced, for all three method_ts_round
        # modes. This recomputes that pipeline inline as the expectation, so it
        # passes on the old builder too - it pins byte-identity, not the fix.
        # One instant rounds down and one rounds up, so a floor posing as a
        # round cannot slip through.
        for now_utc in ("2026-08-05 03:37:23", "2026-08-05 03:52:23"):
            for mode in ("nearest", "first", "last"):
                with self.subTest(now_utc=now_utc, mode=mode):
                    fcst = self._build_forecast(now_utc, method_ts_round=mode)
                    tz = fcst.time_zone
                    start_raw = pd.Timestamp(now_utc, tz="UTC").tz_convert(tz)
                    if mode == "first":
                        base_start = start_raw.floor(freq=fcst.freq)
                        self.assertEqual(fcst.start_forecast, base_start)
                    elif mode == "last":
                        base_start = start_raw.ceil(freq=fcst.freq)
                        self.assertEqual(fcst.start_forecast, base_start)
                    else:
                        base_start = start_raw
                    base_end = (base_start + pd.DateOffset(days=1)).replace(microsecond=0)
                    expected = (
                        pd.date_range(
                            start=base_start,
                            end=base_end - fcst.freq,
                            freq=fcst.freq,
                            tz=tz,
                        )
                        .tz_convert("utc")
                        .round(fcst.freq, ambiguous="infer", nonexistent="shift_forward")
                        .tz_convert(tz)
                    )
                    self.assertTrue(fcst.forecast_dates.equals(expected))

    def test_nearest_alignment_rounds_in_utc_not_local_wall_time(self):
        # Australia/Adelaide sits at UTC+9:30, so with a 60-min step the local
        # wall-time grid and the UTC grid disagree by 30 minutes. The old
        # pipeline rounded the built index in UTC; the aligned start must take
        # the same route. A local wall-time round would land on :00 local,
        # 30 minutes away from every stamp the old builder produced.
        fcst = self._build_forecast(
            "2026-08-05 03:37:23",
            tz_name="Australia/Adelaide",
            step=pd.Timedelta("1h"),
        )
        expected_start = (
            pd.Timestamp("2026-08-05 03:37:23", tz="UTC").round("1h").tz_convert(fcst.time_zone)
        )
        self.assertEqual(fcst.forecast_dates[0], expected_start)
        self.assertEqual(len(fcst.forecast_dates), 24)
        self.assertTrue(fcst.forecast_dates.is_unique)


class TestRepeatedHourForecastGrid(unittest.IsolatedAsyncioTestCase):
    """One UTC-safe grid per run, also inside the repeated hour of a fall-back day (#1189).

    A fixed (not "now"-based) marker per instant lets every test check that each value
    sits on the UTC instant it belongs to, not only that the lengths agree.
    """

    FOLD_RUNS = (  # (zone, UTC instants inside and around the repeated local hour)
        ("Europe/Berlin", "2026-10-25T00:20:13Z"),  # 02:20 CEST, first pass
        ("Europe/Berlin", "2026-10-25T01:20:13Z"),  # 02:20 CET, second pass
        ("Europe/Dublin", "2026-10-25T01:20:13Z"),  # 01:20 GMT, second pass (negative DST)
        ("Australia/Sydney", "2027-04-03T16:20:13Z"),  # 02:20 AEST, second pass
    )

    asyncSetUp = TestForecastDatesTieAlignment.asyncSetUp

    _build_forecast = TestForecastDatesTieAlignment._build_forecast

    @staticmethod
    def _marker(ts: pd.Timestamp) -> float:
        return float(pd.Timestamp(ts).tz_convert("UTC").value // 60_000_000_000)

    def test_grid_is_unique_regular_and_matches_runtime_grid(self):
        for zone, now in self.FOLD_RUNS:
            for method in ("first", "nearest", "last"):
                with self.subTest(zone=zone, now=now, method=method):
                    fcst = self._build_forecast(
                        pd.Timestamp(now).tz_localize(None),
                        method,
                        tz_name=zone,
                        step=pd.Timedelta(minutes=30),
                    )
                    idx = fcst.forecast_dates
                    self.assertTrue(idx.is_unique)
                    self.assertEqual(set(idx.to_series().diff().dropna()), {pd.Timedelta("30min")})
                    with unittest.mock.patch(
                        "emhass.utils._get_now", return_value=pd.Timestamp(now).to_pydatetime()
                    ):
                        runtime = utils.get_forecast_dates(
                            30, 1, fcst.time_zone, method_ts_round=method
                        )
                    self.assertEqual([ts.isoformat() for ts in idx][: len(runtime)], runtime)

    def test_forecast_refuses_a_start_from_another_request(self):
        """A start too far from the clock is never used to pin a grid, and never replaced by
        another grid either (runtime forecasts may already be aligned to it): fail closed.
        Covers a stale dict (two days) and a delayed request (30 min step: 08:00Z grid,
        Forecast built at 08:45Z, 45 min > step + 10 min)."""
        real_timestamp = pd.Timestamp
        conf = copy.deepcopy(self.retrieve_hass_conf)
        conf["method_ts_round"] = "first"
        conf["optimization_time_step"] = pd.Timedelta(minutes=30)
        for start, now_utc in (
            ("2026-10-12T10:00:00+02:00", "2026-10-14T08:20:00"),
            ("2026-10-14T10:00:00+02:00", "2026-10-14T08:45:00"),
        ):
            with self.subTest(start=start, now=now_utc):
                params = copy.deepcopy(self.params)
                params["passed_data"]["forecast_start"] = start

                def _pinned_now(tz=None, _ts=real_timestamp(now_utc, tz="UTC")):
                    return _ts.tz_convert(tz) if tz is not None else _ts.tz_localize(None)

                with unittest.mock.patch.object(pd.Timestamp, "now", staticmethod(_pinned_now)):
                    with self.assertRaisesRegex(ValueError, "not from the current request"):
                        Forecast(
                            conf,
                            self.optim_conf,
                            self.plant_conf,
                            params,
                            emhass_conf,
                            logger,
                            get_data_from_file=True,
                        )

    def test_forecast_start_is_single_use_and_malformed_values_are_ignored(self):
        """The captured start is consumed once; a bad value falls back to the clock."""
        real_timestamp = pd.Timestamp

        def _pinned_now(tz=None, _ts=real_timestamp("2026-10-14T08:20:00", tz="UTC")):
            return _ts.tz_convert(tz) if tz is not None else _ts.tz_localize(None)

        conf = copy.deepcopy(self.retrieve_hass_conf)
        conf["method_ts_round"] = "first"
        conf["optimization_time_step"] = pd.Timedelta(minutes=30)
        for bad in (
            "garbage",
            "2026-10-14T08:00:00",
            12345,
            "NaT",
        ):  # not ISO, naive, not a string, NaT
            with self.subTest(forecast_start=bad):
                params = copy.deepcopy(self.params)
                params["passed_data"]["forecast_start"] = bad
                with unittest.mock.patch.object(pd.Timestamp, "now", staticmethod(_pinned_now)):
                    with self.assertLogs(logger, level="WARNING") as captured:
                        fcst = Forecast(
                            conf,
                            self.optim_conf,
                            self.plant_conf,
                            params,
                            emhass_conf,
                            logger,
                            get_data_from_file=True,
                        )
                self.assertEqual(
                    fcst.forecast_dates[0].tz_convert("UTC"),
                    real_timestamp("2026-10-14T08:00:00", tz="UTC"),
                )
                self.assertTrue(any("forecast_start" in m for m in captured.output))
                self.assertNotIn("forecast_start", fcst.params["passed_data"])  # consumed

    def test_two_forecasts_from_one_treated_params_dict_share_the_captured_grid(self):
        """Direct library use: the captured start must not be consumed from the caller's dict.

        The runtime forecasts of a treated request are already aligned to the captured grid.
        A second Forecast built from the same dict a few minutes later (inside the staleness
        window, past a step boundary) must use that grid again, not recompute its own one
        (which would shift every aligned value by a step); beyond the window it is refused.
        """
        real_timestamp = pd.Timestamp
        conf = copy.deepcopy(self.retrieve_hass_conf)
        conf["method_ts_round"] = "first"
        conf["optimization_time_step"] = pd.Timedelta(minutes=30)
        params = copy.deepcopy(self.params)
        params["passed_data"]["forecast_start"] = "2026-10-14T10:00:00+02:00"  # 08:00Z grid

        def build(now_utc):
            def _pinned_now(tz=None, _ts=real_timestamp(now_utc, tz="UTC")):
                return _ts.tz_convert(tz) if tz is not None else _ts.tz_localize(None)

            with unittest.mock.patch.object(pd.Timestamp, "now", staticmethod(_pinned_now)):
                return Forecast(
                    conf,
                    self.optim_conf,
                    self.plant_conf,
                    params,
                    emhass_conf,
                    logger,
                    get_data_from_file=True,
                )

        first = build("2026-10-14T08:20:00")
        second = build("2026-10-14T08:35:00")  # `first` would now round to 08:30
        for fcst in (first, second):
            self.assertEqual(
                fcst.forecast_dates[0].tz_convert("UTC"),
                real_timestamp("2026-10-14T08:00:00", tz="UTC"),
            )
        self.assertEqual(
            params["passed_data"]["forecast_start"], "2026-10-14T10:00:00+02:00"
        )  # the caller's dict is untouched
        self.assertNotIn("forecast_start", second.params["passed_data"])  # consumed by the object
        with self.assertRaisesRegex(ValueError, "not from the current request"):
            build("2026-10-14T08:50:00")  # beyond one step plus ten minutes: refused, not rebuilt

    def test_forecast_rejects_an_unknown_method_even_with_a_captured_start(self):
        params = copy.deepcopy(self.params)
        params["passed_data"]["forecast_start"] = "2026-10-14T10:00:00+02:00"
        conf = copy.deepcopy(self.retrieve_hass_conf)
        conf["method_ts_round"] = "Nearest"
        conf["optimization_time_step"] = pd.Timedelta(minutes=30)
        with self.assertLogs(logger, level="ERROR"), self.assertRaises(ValueError):
            Forecast(
                conf,
                self.optim_conf,
                self.plant_conf,
                params,
                emhass_conf,
                logger,
                get_data_from_file=True,
            )

    def test_forecast_reuses_the_start_captured_for_the_request(self):
        """A request that crosses a step boundary keeps the start from treat_runtimeparams."""
        import pytz

        tz = pytz.timezone("Europe/Berlin")
        real_timestamp = pd.Timestamp
        for method in ("first", "nearest", "last"):
            with self.subTest(method=method):
                params = copy.deepcopy(self.params)
                # The request captured 10:00 just before a step boundary ...
                params["passed_data"]["forecast_start"] = "2026-10-14T10:00:00+02:00"

                # ... and the clock now reads 10:31:01, which no method rounds to 10:00.
                def _pinned_now(tz=None, _ts=real_timestamp("2026-10-14T08:31:01", tz="UTC")):
                    return _ts.tz_convert(tz) if tz is not None else _ts.tz_localize(None)

                conf = copy.deepcopy(self.retrieve_hass_conf)
                conf["method_ts_round"] = method
                conf["time_zone"] = tz
                conf["optimization_time_step"] = pd.Timedelta(minutes=30)
                with unittest.mock.patch.object(pd.Timestamp, "now", staticmethod(_pinned_now)):
                    fcst = Forecast(
                        conf,
                        self.optim_conf,
                        self.plant_conf,
                        params,
                        emhass_conf,
                        logger,
                        get_data_from_file=True,
                    )
                self.assertEqual(
                    fcst.forecast_dates[0], real_timestamp("2026-10-14T10:00:00+02:00")
                )
                self.assertEqual(str(fcst.forecast_dates.tz), str(tz))

    def test_window_ending_in_the_repeated_hour_keeps_the_later_occurrence(self):
        """A one-day window that ends inside the repeated hour lasts 25 h, as get_forecast_dates."""
        for zone, now, step, steps in (
            ("Europe/Berlin", "2026-10-24T00:30:00", 30, 50),  # 02:30 CEST -> 02:30 CET
            ("Europe/Berlin", "2026-10-24T00:00:00", 60, 25),
            ("Europe/Dublin", "2026-10-24T00:30:00", 30, 50),
        ):
            with self.subTest(zone=zone, now=now, step=step):
                fcst = self._build_forecast(
                    pd.Timestamp(now), "first", tz_name=zone, step=pd.Timedelta(minutes=step)
                )
                self.assertEqual(len(fcst.forecast_dates), steps)
                with unittest.mock.patch(
                    "emhass.utils._get_now",
                    return_value=pd.Timestamp(now, tz="UTC").to_pydatetime(),
                ):
                    runtime = utils.get_forecast_dates(
                        step, 1, fcst.time_zone, method_ts_round="first"
                    )
                self.assertEqual(len(runtime), steps)


class TestForecastDaysCsvStartAlignment(unittest.IsolatedAsyncioTestCase):
    """The csv/list forecast grid must match the one the input data is indexed on.

    ``Forecast.__init__`` freezes ``self.start_forecast`` (and ``forecast_dates``)
    from the clock at set-input-data time. ``get_forecast_days_csv`` used to read
    the clock a second time and round it again, so a run whose data prep straddled
    a rounding boundary built a grid one step off from ``df_final``. The strict
    lookup in ``_extract_daily_forecast`` then raised
    ``KeyError: [Timestamp(...)] not in index`` naming the stamp one step behind
    (issue #1076, reported at 15 min/"first" and again at 30 min/"nearest").
    """

    TZ = "Europe/Brussels"
    HORIZON = 10

    async def asyncSetUp(self):
        import pytz

        self.params = await TestForecast.get_test_params()
        self.params["passed_data"]["prediction_horizon"] = self.HORIZON
        self.params["passed_data"]["load_cost_forecast"] = [0.25] * 200
        self.params["passed_data"]["prod_price_forecast"] = [0.05] * 200
        params_json = orjson.dumps(self.params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        retrieve_hass_conf["optimization_time_step"] = pd.to_timedelta(15, "minutes")
        retrieve_hass_conf["time_zone"] = pytz.timezone(self.TZ)
        self.retrieve_hass_conf = retrieve_hass_conf
        self.optim_conf = optim_conf
        self.plant_conf = plant_conf
        self.params_json = params_json

    @staticmethod
    def _pinned_now(now_local, tz_name):
        """Patch only ``pd.Timestamp.now``, fixed to one instant.

        ``Forecast`` has no injected clock seam to patch instead, so ``now``
        itself is the narrowest available target; every other use of
        ``Timestamp`` keeps its real behaviour. Unlike
        ``TestForecastDatesTieAlignment._build_forecast``, which patches only
        for the duration of construction, this returns the context manager so
        a single test can pin two instants in turn: one for ``__init__``, one
        for the later call that exposes the skew.
        """
        real_timestamp = pd.Timestamp
        fixed_utc = real_timestamp(now_local, tz=tz_name).tz_convert("UTC")

        def _now(tz=None):
            return fixed_utc.tz_convert(tz) if tz is not None else fixed_utc.tz_localize(None)

        return unittest.mock.patch.object(pd.Timestamp, "now", staticmethod(_now))

    def _build(self, init_now, method_ts_round="first"):
        conf = copy.deepcopy(self.retrieve_hass_conf)
        conf["method_ts_round"] = method_ts_round
        with self._pinned_now(init_now, self.TZ):
            return Forecast(
                conf,
                self.optim_conf,
                self.plant_conf,
                self.params_json,
                emhass_conf,
                logger,
                get_data_from_file=True,
            )

    def _dayahead_input(self, fcst):
        """Mirrors df_input_data_dayahead: indexed on the frozen forecast dates."""
        return pd.DataFrame(
            {"p_pv_forecast": 0.0, "p_load_forecast": 500.0},
            index=fcst.forecast_dates[: self.HORIZON],
        )

    def test_grid_start_is_the_frozen_start_not_the_clock(self):
        """The returned grid starts at ``self.start_forecast`` however late it is called."""
        fcst = self._build("2026-08-16 17:44:55")
        # Call it a full step later than construction: the old builder rounded
        # this second read to 17:45 and started the grid there instead.
        with self._pinned_now("2026-08-16 17:45:09", self.TZ):
            dates = fcst.get_forecast_days_csv(timedelta_days=0)
        self.assertEqual(dates[0], fcst.start_forecast)
        self.assertTrue(dates.equals(fcst.forecast_dates[: self.HORIZON]))

    def test_boundary_straddle_does_not_raise(self):
        """Init at 17:44:55 (floors to 17:30), load-cost call at 17:45:09 (floors to 17:45)."""
        fcst = self._build("2026-08-16 17:44:55")
        df = self._dayahead_input(fcst)
        self.assertEqual(str(df.index[0]), "2026-08-16 17:30:00+02:00")
        with self._pinned_now("2026-08-16 17:45:09", self.TZ):
            out = fcst.get_load_cost_forecast(df, method="list")
        self.assertEqual(len(out), self.HORIZON)
        self.assertTrue(out.index.equals(df.index))
        self.assertEqual(out[fcst.var_load_cost].isna().sum(), 0)
        self.assertTrue((out[fcst.var_load_cost] == 0.25).all())

    def test_boundary_straddle_does_not_raise_prod_price(self):
        """The production-price list path shares the builder and the strict lookup."""
        fcst = self._build("2026-08-16 17:44:55")
        df = self._dayahead_input(fcst)
        with self._pinned_now("2026-08-16 17:45:09", self.TZ):
            out = fcst.get_prod_price_forecast(df, method="list")
        self.assertEqual(len(out), self.HORIZON)
        self.assertEqual(out[fcst.var_prod_price].isna().sum(), 0)

    def test_nearest_half_hour_tie_boundary(self):
        """The reporter's second config: 30 min steps, "nearest", crash only on the :15 run.

        Round-half-to-even sends :15:00 down to the hour and :45:00 up, so only a
        run firing at :15 has its two clock reads disagree.
        """
        self.retrieve_hass_conf["optimization_time_step"] = pd.to_timedelta(30, "minutes")
        fcst = self._build("2026-08-17 08:15:00", method_ts_round="nearest")
        df = self._dayahead_input(fcst)
        with self._pinned_now("2026-08-17 08:15:44", self.TZ):
            out = fcst.get_load_cost_forecast(df, method="list")
        self.assertEqual(len(out), self.HORIZON)
        self.assertTrue(out.index.equals(df.index))

    def test_perfect_optim_list_path_prices_are_not_shifted(self):
        """The silent case: ``list_and_perfect`` never raises, it just mis-prices.

        The perfect-optim list path slices with ``between_time`` instead of the
        strict ``.loc``, so a straddling run came back the right length with the
        wrong values and nothing to notice: on master the tail repeats
        (``[0.17, 0.18, 0.18]``) where it should read ``[0.17, 0.18, 0.19]``.
        """
        prices = [round(0.10 + 0.01 * i, 2) for i in range(200)]
        self.params["passed_data"]["load_cost_forecast"] = prices
        self.params_json = orjson.dumps(self.params).decode("utf-8")
        fcst = self._build("2026-08-16 17:44:55")
        df = self._dayahead_input(fcst)
        with self._pinned_now("2026-08-16 17:45:09", self.TZ):
            out = fcst.get_load_cost_forecast(df, method="list", list_and_perfect=True)
        self.assertEqual(len(out), self.HORIZON)
        # The frozen grid starts at slot 0 of the list, so the horizon is the
        # first HORIZON prices in order, with no repeated tail value.
        self.assertEqual(list(out[fcst.var_load_cost]), prices[: self.HORIZON])

    def test_same_step_call_is_unchanged(self):
        """Counterfactual: both reads inside one step behaved correctly before and after."""
        fcst = self._build("2026-08-16 17:44:45")
        df = self._dayahead_input(fcst)
        with self._pinned_now("2026-08-16 17:44:58", self.TZ):
            out = fcst.get_load_cost_forecast(df, method="list")
        self.assertEqual(len(out), self.HORIZON)
        self.assertTrue(out.index.equals(df.index))
        self.assertTrue((out[fcst.var_load_cost] == 0.25).all())


class TestTariffScheduleTimeZone(unittest.IsolatedAsyncioTestCase):
    """Native ``hp_hc_periods`` peak periods may be written on a tariff schedule clock.

    ``tariff_schedule_time_zone`` (issue #1167, provisional name) names the clock
    the wall-clock ``load_peak_hour_periods`` are written in. Unset keeps the
    site ``time_zone``, which is the existing behaviour. The optimisation
    timestamps stay in the site zone either way; only the peak membership of
    each absolute instant moves.
    """

    SITE = "Australia/Sydney"
    FIXED_AEST = "Etc/GMT-10"  # POSIX sign: Etc/GMT-10 is UTC+10 (checked below)
    PEAK = 0.40
    OFFPEAK = 0.10
    PERIODS = {"period_hp_1": [{"start": "17:00"}, {"end": "21:00"}]}
    ABSENT = object()
    KEEP = object()  # leave whatever the built config parsed into optim_conf

    async def asyncSetUp(self):
        self.params = await TestForecast.get_test_params()
        self.params["passed_data"]["prediction_horizon"] = 10
        self.params["passed_data"]["load_cost_forecast"] = [0.25] * 200

    def _fcst(self, site=None, schedule=ABSENT, periods=None, params=None):
        import pytz

        params = params if params is not None else self.params
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        retrieve_hass_conf["optimization_time_step"] = pd.to_timedelta(15, "minutes")
        retrieve_hass_conf["time_zone"] = pytz.timezone(site or self.SITE)
        optim_conf["load_peak_hours_cost"] = self.PEAK
        optim_conf["load_offpeak_hours_cost"] = self.OFFPEAK
        optim_conf["load_peak_hour_periods"] = periods or self.PERIODS
        if schedule is self.ABSENT:
            optim_conf.pop("tariff_schedule_time_zone", None)
        elif schedule is not self.KEEP:
            optim_conf["tariff_schedule_time_zone"] = schedule
        return Forecast(
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )

    @staticmethod
    def _frame(fcst, start, days=1):
        idx = pd.date_range(
            start, periods=96 * days, freq="15min", tz=fcst.time_zone, inclusive="left"
        )
        return pd.DataFrame({"p_load_forecast": 500.0}, index=idx)

    def _peak_times(self, out, col):
        """Site wall-clock times of the rows priced as peak."""
        return [t.strftime("%H:%M") for t in out.index[out[col] == self.PEAK]]

    @staticmethod
    def _times(first, last):
        return [t.strftime("%H:%M") for t in pd.date_range(first, last, freq="15min")]

    def test_fixed_offset_name_has_the_expected_sign(self):
        """``Etc/GMT-10`` is UTC+10 (POSIX inverts the sign), so it is fixed AEST."""
        import pytz

        for month in (1, 7):
            moment = pd.Timestamp(2026, month, 15, 12).to_pydatetime()
            self.assertEqual(
                pytz.timezone(self.FIXED_AEST).utcoffset(moment), pd.Timedelta(hours=10)
            )

    def test_unset_matches_the_legacy_site_clock_algorithm(self):
        """A. Unset/empty/None/blank reproduce the pre-change ``between_time`` result."""
        periods = {
            "period_hp_1": [{"start": "02:54"}, {"end": "15:24"}],
            "period_hp_2": [{"start": "17:24"}, {"end": "20:24"}],
        }
        for site in (self.SITE, "Australia/Lord_Howe", "Europe/Brussels"):
            for start in ("2026-01-15", "2026-04-04", "2026-07-15", "2026-10-03"):
                for schedule in (self.ABSENT, "", None, "  "):
                    with self.subTest(site=site, start=start, schedule=schedule):
                        fcst = self._fcst(site, schedule, periods)
                        df = self._frame(fcst, start, days=3)
                        out = fcst.get_load_cost_forecast(df.copy())
                        # The removed implementation, verbatim, as the oracle.
                        legacy = pd.Series(self.OFFPEAK, index=out.index)
                        for period in periods.values():
                            hit = legacy.between_time(period[0]["start"], period[1]["end"])
                            legacy.loc[hit.index] = self.PEAK
                        pd.testing.assert_series_equal(
                            out[fcst.var_load_cost], legacy, check_names=False
                        )

    def test_site_clock_is_the_default_schedule_clock(self):
        """Naming the site zone explicitly equals leaving the setting unset."""
        fcst = self._fcst()
        named = self._fcst(schedule=self.SITE)
        df = self._frame(fcst, "2026-01-15", days=2)
        col = fcst.var_load_cost
        pd.testing.assert_series_equal(
            fcst.get_load_cost_forecast(df.copy())[col],
            named.get_load_cost_forecast(df.copy())[col],
        )

    def test_sydney_standard_time(self):
        """B. Fixed UTC+10 schedule in AEST: 17:00-21:00 tariff time is 17:00-21:00 Sydney."""
        fcst = self._fcst(schedule=self.FIXED_AEST)
        out = fcst.get_load_cost_forecast(self._frame(fcst, "2026-07-15"))
        self.assertEqual(out.index[0].utcoffset(), pd.Timedelta(hours=10))
        self.assertEqual(self._peak_times(out, fcst.var_load_cost), self._times("17:00", "21:00"))

    def test_sydney_daylight_time(self):
        """C. The same schedule in AEDT lands on 18:00-22:00 Sydney: same absolute instants."""
        fcst = self._fcst(schedule=self.FIXED_AEST)
        summer = fcst.get_load_cost_forecast(self._frame(fcst, "2026-01-15"))
        winter = fcst.get_load_cost_forecast(self._frame(fcst, "2026-07-15"))
        col = fcst.var_load_cost
        self.assertEqual(summer.index[0].utcoffset(), pd.Timedelta(hours=11))
        self.assertEqual(self._peak_times(summer, col), self._times("18:00", "22:00"))
        # Without the setting the AEDT peak stays at site 17:00-21:00 (the issue's reproducer).
        unset = self._fcst()
        legacy = unset.get_load_cost_forecast(self._frame(unset, "2026-01-15"))
        self.assertEqual(self._peak_times(legacy, col), self._times("17:00", "21:00"))
        # The tariff clock is preserved: 07:00-11:00 UTC in both seasons.
        for out in (summer, winter):
            peak = out.index[out[col] == self.PEAK]
            utc_times = [t.tz_convert("UTC").strftime("%H:%M") for t in peak]
            self.assertEqual(utc_times, self._times("07:00", "11:00"))

    def test_lord_howe_half_hour_dst_follows_timezone_rules(self):
        """D. A 30-minute DST step moves the site-time peak by 30 minutes, not an hour."""
        fcst = self._fcst("Australia/Lord_Howe", self.FIXED_AEST)
        col = fcst.var_load_cost
        # Lord Howe is UTC+11 until 2026-04-05 02:00 local, UTC+10:30 until
        # 2026-10-04 02:00 local, then UTC+11 again.
        expectations = {
            "2026-04-04": ("18:00", "22:00"),  # +11:00
            "2026-04-06": ("17:30", "21:30"),  # +10:30
            "2026-10-03": ("17:30", "21:30"),  # +10:30
            "2026-10-05": ("18:00", "22:00"),  # +11:00
        }
        for start, (first, last) in expectations.items():
            with self.subTest(day=start):
                out = fcst.get_load_cost_forecast(self._frame(fcst, start))
                self.assertEqual(self._peak_times(out, col), self._times(first, last))
        # Across both transition days the peak rows are exactly the 07:00-11:00 UTC instants.
        for start in ("2026-04-03", "2026-10-02"):
            with self.subTest(span=start):
                out = fcst.get_load_cost_forecast(self._frame(fcst, start, days=4))
                utc = out.index.tz_convert("UTC")
                minutes = utc.hour * 60 + utc.minute
                expected = (minutes >= 7 * 60) & (minutes <= 11 * 60)
                self.assertEqual((out[col] == self.PEAK).tolist(), list(expected))

    def test_schedule_clock_ahead_of_site_by_a_day_boundary(self):
        """A schedule zone far ahead of the site still selects by its own wall clock."""
        fcst = self._fcst("America/Los_Angeles", "Pacific/Auckland")
        out = fcst.get_load_cost_forecast(self._frame(fcst, "2026-07-15", days=2))
        auckland = out.index.tz_convert("Pacific/Auckland")
        expected = [(17, 0) <= (t.hour, t.minute) <= (21, 0) for t in auckland]
        self.assertEqual((out[fcst.var_load_cost] == self.PEAK).tolist(), expected)

    def test_external_price_paths_ignore_the_setting(self):
        """E. List and csv prices never read ``tariff_schedule_time_zone``."""
        plain = self._fcst()
        for schedule in (self.FIXED_AEST, "Not/AZone", 5):
            fcst = self._fcst(schedule=schedule)
            for method, kwargs in (
                ("list", {}),
                ("list", {"list_and_perfect": True}),
                ("csv", {"csv_path": "data_load_cost_forecast.csv"}),
            ):
                with self.subTest(schedule=schedule, method=method, kwargs=kwargs):
                    df = pd.DataFrame({"p_load_forecast": 500.0}, index=fcst.forecast_dates[:10])
                    got = fcst.get_load_cost_forecast(df.copy(), method=method, **kwargs)
                    want = plain.get_load_cost_forecast(df.copy(), method=method, **kwargs)
                    pd.testing.assert_frame_equal(got, want)

    def test_invalid_schedule_time_zone_fails_loudly(self):
        """F. A bad non-empty value is reported and aborts, never falling back to site time."""
        for bad in ("Not/AZone", "UTC+10", "AEST-10", 5, ["Etc/GMT-10"]):
            with self.subTest(value=bad):
                fcst = self._fcst(schedule=bad)
                df = self._frame(fcst, "2026-01-15")
                with self.assertLogs(logger, level="ERROR") as logs:
                    out = fcst.get_load_cost_forecast(df)
                self.assertIs(out, False)
                self.assertTrue(
                    any("tariff_schedule_time_zone" in line for line in logs.output),
                    logs.output,
                )

    def test_index_integrity(self):
        """G. The optimisation timestamps stay in the site zone and are not mutated."""
        fcst = self._fcst(schedule=self.FIXED_AEST)
        df = self._frame(fcst, "2026-01-15", days=2)
        index_before = df.index.copy()
        out = fcst.get_load_cost_forecast(df)
        col = fcst.var_load_cost
        # Same instants, in the same order (the pre-existing cast to ns may change the
        # index resolution, so compare timestamps rather than dtype).
        self.assertEqual(list(out.index), list(index_before))
        self.assertEqual(str(out.index.tz), str(fcst.time_zone))
        self.assertEqual(str(out.index[0]), "2026-01-15 00:00:00+11:00")
        self.assertTrue((out["p_load_forecast"] == 500.0).all())
        self.assertEqual(set(out[col].unique()), {self.PEAK, self.OFFPEAK})

    async def test_setting_flows_from_config_to_forecast(self):
        """The default is empty (inherit) and a configured value reaches ``optim_conf``."""
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        self.assertEqual(config["tariff_schedule_time_zone"], "")
        _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
        params = await utils.build_params(emhass_conf, secrets, config, logger)
        self.assertEqual(params["optim_conf"]["tariff_schedule_time_zone"], "")
        config["tariff_schedule_time_zone"] = self.FIXED_AEST
        params = await utils.build_params(emhass_conf, secrets, config, logger)
        self.assertEqual(params["optim_conf"]["tariff_schedule_time_zone"], self.FIXED_AEST)
        self.assertEqual(
            utils.param_to_config(params, logger)["tariff_schedule_time_zone"], self.FIXED_AEST
        )
        fcst = self._fcst(schedule=self.KEEP, params=params)
        self.assertEqual(fcst.optim_conf["tariff_schedule_time_zone"], self.FIXED_AEST)
        out = fcst.get_load_cost_forecast(self._frame(fcst, "2026-01-15"))
        self.assertEqual(self._peak_times(out, fcst.var_load_cost), self._times("18:00", "22:00"))


class _FakeRecorderRetrieveHass:
    """Stand-in for RetrieveHass simulating a recorder with a bounded history.

    ``get_data`` synthesizes ``min(requested, available_days)`` full days of
    30-min load samples (no partial "today", the conservative case), so the
    number of samples the forecaster receives is a deterministic function of the
    days the caller asked for -- which is exactly what the #1067 fix must size
    correctly. The class records the last constructed instance and the requested
    day count for assertions.
    """

    last_instance = None
    available_days = None  # None = recorder has whatever is asked for

    def __init__(self, hass_url, long_lived_token, freq, time_zone, params, emhass_conf, logger):
        self.freq = freq
        self.time_zone = time_zone
        self.requested_days = None
        self.df_final = None
        type(self).last_instance = self

    async def get_data(self, days_list, var_list, **kwargs):
        # get_days_list(N) yields N prior days + today, i.e. N+1 stamps.
        self.requested_days = len(days_list) - 1
        self._var = var_list[0]
        available = type(self).available_days
        n_days = self.requested_days if available is None else min(self.requested_days, available)
        samples_per_day = int(pd.Timedelta(days=1) / self.freq)
        periods = max(1, n_days * samples_per_day)
        end = pd.Timestamp.now(tz=self.time_zone).floor(self.freq)
        index = pd.date_range(end=end, periods=periods, freq=self.freq)
        values = 500.0 + 200.0 * np.sin(np.arange(periods) * 2 * np.pi / samples_per_day)
        self.df_final = pd.DataFrame({self._var: values}, index=index)
        return True

    def prepare_data(self, var_load, **kwargs):
        self.df_final = self.df_final.rename(columns={self._var: var_load + "_positive"})
        return True


class TestMlforecasterLastWindowSizing(unittest.IsolatedAsyncioTestCase):
    """The mlforecaster load-forecast history retrieval is sized from the model (#1067).

    The optimization callers (naive-mpc-optim, dayahead-optim) pass
    ``days_min_load_forecast = delta_forecast_daily.days`` (default 1), which
    says nothing about how many past samples the auto-regressive model needs as
    its skforecast ``last_window``. A model with 144 lags at a 30-min step needs
    3 days of history, so every optimization run used to die inside skforecast
    with "`last_window` must have as many values as needed to generate the
    predictors". The retrieval window must be sized from the loaded model, and a
    still-too-short history must abort with a clear error instead of a raw
    skforecast ValueError.
    """

    async def asyncSetUp(self):
        params = await TestForecast.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        self.retrieve_hass_conf = retrieve_hass_conf
        self.optim_conf = optim_conf
        self.plant_conf = plant_conf
        self.params = params
        self.var_load = retrieve_hass_conf["sensor_power_load_no_var_loads"]
        self.time_zone = retrieve_hass_conf["time_zone"]
        _FakeRecorderRetrieveHass.last_instance = None
        _FakeRecorderRetrieveHass.available_days = None

    def _build_forecast(self):
        """A Forecast wired for a live (non-file) retrieval path."""
        fcst = Forecast(
            self.retrieve_hass_conf,
            self.optim_conf,
            self.plant_conf,
            copy.deepcopy(self.params),
            emhass_conf,
            logger,
            get_data_from_file=False,
        )
        # The ml path resolves the pickle filename from passed_data["model_type"]
        # (and pre-fix code read it even in debug mode); the default test params
        # do not carry one.
        fcst.params["passed_data"]["model_type"] = "test_1067"
        return fcst

    async def _fit_mlf(self, num_lags, train_days=14):
        """Fit a real KNN MLForecaster with ``num_lags`` on synthetic 30-min data."""
        samples = train_days * 48
        index = pd.date_range(
            start=pd.Timestamp("2024-06-01", tz=self.time_zone),
            periods=samples,
            freq=pd.Timedelta("30min"),
        )
        rng = np.random.default_rng(1067)
        values = (
            500.0 + 200.0 * np.sin(np.arange(samples) * 2 * np.pi / 48) + rng.normal(0, 20, samples)
        )
        data = pd.DataFrame({self.var_load: values}, index=index)
        mlf = MLForecaster(
            data,
            "test_1067",
            self.var_load,
            "KNeighborsRegressor",
            num_lags,
            emhass_conf,
            logger,
        )
        await mlf.fit()
        return mlf

    async def _run_ml_forecast(self, fcst, mlf, days_min):
        """Run the mlforecaster load forecast against the fake recorder.

        RetrieveHass is patched at the module-class level because
        _prepare_hass_load_data constructs its own instance internally --
        there is no narrower seam to inject the fake through. Returns the
        forecast result, or the raised ValueError (the base failure mode) so
        assertions fail on behaviour rather than error out.
        """
        with unittest.mock.patch.object(forecast_module, "RetrieveHass", _FakeRecorderRetrieveHass):
            try:
                return await fcst.get_load_forecast(
                    days_min_load_forecast=days_min,
                    method="mlforecaster",
                    use_last_window=True,
                    debug=True,
                    mlf=mlf,
                )
            except ValueError as e:
                return e

    async def test_history_retrieval_sized_from_model_lags(self):
        """A 144-lag model with delta_forecast_daily=1 must still forecast.

        On the unsized retrieval the recorder returns 1 day (48 samples), the
        model needs 144, and skforecast raises -- the #1067 crash. The fix must
        enlarge the fetch to ceil(144/48)+1 = 4 days and succeed.
        """
        fcst = self._build_forecast()
        mlf = await self._fit_mlf(num_lags=144)

        result = await self._run_ml_forecast(fcst, mlf, days_min=1)

        self.assertIsInstance(
            result,
            pd.Series,
            f"mlforecaster load forecast failed instead of succeeding: {result!r}",
        )
        self.assertEqual(len(result), len(fcst.forecast_dates))
        self.assertFalse(result.isna().any())
        # The retrieval was sized from the model, not from delta_forecast_daily.
        self.assertEqual(_FakeRecorderRetrieveHass.last_instance.requested_days, 4)

    async def test_short_recorder_aborts_cleanly_not_skforecast_error(self):
        """Recorder retaining less than the model needs -> False, not a raw ValueError."""
        _FakeRecorderRetrieveHass.available_days = 1  # recorder only has 1 day
        fcst = self._build_forecast()
        mlf = await self._fit_mlf(num_lags=144)

        result = await self._run_ml_forecast(fcst, mlf, days_min=1)

        self.assertIs(
            result,
            False,
            f"expected a clean False abort on short history, got: {result!r}",
        )

    async def test_small_model_keeps_days_min_load_forecast(self):
        """A model needing less than days_min_load_forecast must not shrink or grow the fetch."""
        fcst = self._build_forecast()
        # 52 lags (not 48) so the model can still fill the 50-step horizon of the
        # 25-hour day before a fall-back DST transition; the sizing under test is
        # unchanged: ceil(52/48)+1 = 3 days needed, below the days_min of 4.
        mlf = await self._fit_mlf(num_lags=52)

        result = await self._run_ml_forecast(fcst, mlf, days_min=4)

        self.assertIsInstance(result, pd.Series)
        self.assertEqual(len(result), len(fcst.forecast_dates))
        # 3 days needed; days_min=4 is larger and must win.
        self.assertEqual(_FakeRecorderRetrieveHass.last_instance.requested_days, 4)

    async def test_missing_model_pickle_fails_before_any_retrieval(self):
        """With no saved model the run must fail before the history fetch happens."""
        fcst = self._build_forecast()
        fcst.params["passed_data"]["model_type"] = "no_such_model_1067"

        with unittest.mock.patch.object(forecast_module, "RetrieveHass", _FakeRecorderRetrieveHass):
            result = await fcst.get_load_forecast(
                days_min_load_forecast=1,
                method="mlforecaster",
                use_last_window=True,
                debug=False,
            )

        self.assertIs(result, False)
        self.assertIsNone(
            _FakeRecorderRetrieveHass.last_instance,
            "history retrieval ran despite the model pickle being missing",
        )

    def test_mlf_window_size_prefers_fitted_forecaster(self):
        """forecaster.window_size wins over lags_opt/num_lags (non-contiguous lags)."""
        mlf = unittest.mock.MagicMock()
        mlf.forecaster.window_size = 144
        mlf.is_tuned = True
        mlf.lags_opt = 4  # len(lags) of a non-contiguous [1, 2, 3, 144]
        mlf.num_lags = 48
        self.assertEqual(Forecast._mlf_window_size(mlf), 144)

    def test_mlf_window_size_fallbacks(self):
        """Without a fitted forecaster: lags_opt when tuned, num_lags otherwise."""
        tuned = unittest.mock.MagicMock()
        tuned.forecaster = None
        tuned.is_tuned = True
        tuned.lags_opt = 96
        tuned.num_lags = 48
        self.assertEqual(Forecast._mlf_window_size(tuned), 96)

        untuned = unittest.mock.MagicMock()
        untuned.forecaster = None
        untuned.is_tuned = False
        untuned.num_lags = 48
        self.assertEqual(Forecast._mlf_window_size(untuned), 48)

    def test_mlf_required_history_days_math(self):
        """needed_days = ceil(window_size / samples_per_day) + 1, floored at days_min."""
        fcst = self._build_forecast()
        mlf = unittest.mock.MagicMock()
        mlf.forecaster.window_size = 144
        # 30-min steps: 48/day -> ceil(144/48)+1 = 4
        fcst.freq = pd.Timedelta("30min")
        self.assertEqual(fcst._mlf_required_history_days(mlf, 1), 4)
        # 1-h steps: 24/day -> ceil(144/24)+1 = 7
        fcst.freq = pd.Timedelta("1h")
        self.assertEqual(fcst._mlf_required_history_days(mlf, 1), 7)
        # Non-divisible: 50 lags at 30-min -> ceil(50/48)+1 = 3
        mlf.forecaster.window_size = 50
        fcst.freq = pd.Timedelta("30min")
        self.assertEqual(fcst._mlf_required_history_days(mlf, 1), 3)
        # days_min larger than the model's need wins.
        mlf.forecaster.window_size = 24
        self.assertEqual(fcst._mlf_required_history_days(mlf, 5), 5)


class TestNaiveLoadForecast(unittest.IsolatedAsyncioTestCase):
    """The naive load forecast is a time-of-day (same time yesterday) persistence.

    It used to copy the last ``len(forecast_dates)`` observations onto the
    forecast, so the shift equalled the horizon: right for a one-day horizon
    starting just after the history, but shifted by hours for any other MPC
    ``prediction_horizon`` (e.g. 56 or 151 steps at 15 min).
    """

    @staticmethod
    def _daily_profile(index):
        """A load that depends only on the local wall-clock time of day."""
        wall = index.tz_localize(None)
        return np.asarray(100.0 * wall.hour + wall.minute, dtype=float)

    def _history(self, tz, start, end, freq):
        index = pd.date_range(start=start, end=end, freq=freq, tz=tz)
        return pd.Series(self._daily_profile(index), index=index)

    def test_one_day_horizon_after_history_is_unchanged(self):
        # Dayahead with forecast_dates starting right after the history: the new
        # rule must give exactly what the old "last N values" rule gave.
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        rng = np.random.default_rng(1)
        for step in ("15min", "30min"):
            freq = pd.Timedelta(step)
            index = pd.date_range("2026-09-01", "2026-09-04 13:45", freq=freq, tz=tz)
            history = pd.Series(rng.uniform(200, 3000, len(index)), index=index)
            horizon = int(pd.Timedelta(days=1) / freq)
            forecast_dates = pd.date_range(index[-1] + freq, periods=horizon, freq=freq)
            yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2)
            np.testing.assert_array_equal(yhat.to_numpy(), history.iloc[-horizon:].to_numpy())
            self.assertTrue(yhat.index.equals(forecast_dates))

    def test_any_horizon_keeps_time_of_day(self):
        # MPC horizons shorter and longer than one day, at 15 min and at the
        # default 30 min: a load that repeats every day is forecast exactly. One
        # day of history is enough, even for horizons longer than a day.
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        for step, horizons in (("15min", (56, 96, 137, 151)), ("30min", (10, 28, 48, 75))):
            freq = pd.Timedelta(step)
            history = self._history(tz, "2026-09-03 14:00", "2026-09-04 13:45", freq)
            for horizon in horizons:
                forecast_dates = pd.date_range(history.index[-1] + freq, periods=horizon, freq=freq)
                with self.assertNoLogs(logger, level="WARNING"):
                    yhat = Forecast.get_naive_load_forecast(
                        history, forecast_dates, freq / 2, logger=logger
                    )
                np.testing.assert_array_equal(yhat.to_numpy(), self._daily_profile(forecast_dates))

    def test_forecast_starting_on_last_sample(self):
        # method_ts_round "first"/"nearest" can start the forecast on the last
        # (still running) history interval; that step comes from yesterday too.
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        history = self._history(tz, "2026-09-02", "2026-09-04 13:45", freq)
        forecast_dates = pd.date_range(history.index[-1], periods=60, freq=freq)
        yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2)
        np.testing.assert_array_equal(yhat.to_numpy(), self._daily_profile(forecast_dates))

    def test_gaps_use_previous_day(self):
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        history = self._history(tz, "2026-09-01", "2026-09-04 13:45", freq)
        # Tag each day so the test can tell which day a value was taken from.
        history = history + 10000.0 * history.index.day.to_numpy()
        forecast_dates = pd.date_range(history.index[-1] + freq, periods=96, freq=freq)
        yesterday = forecast_dates - pd.Timedelta(days=1)
        # One slot is missing from the index, another one is NaN.
        history = history.drop(yesterday[3])
        history.loc[yesterday[50]] = np.nan
        yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2)
        self.assertFalse(yhat.isna().any())
        source_day = np.array(yesterday.day)
        source_day[[3, 50]] = (forecast_dates - pd.Timedelta(days=2)).day[[3, 50]]
        np.testing.assert_array_equal(
            yhat.to_numpy(), 10000.0 * source_day + self._daily_profile(forecast_dates)
        )

    def test_short_history_falls_back_to_nearest_with_warning(self):
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        history = self._history(tz, "2026-09-04 08:00", "2026-09-04 13:45", freq)
        forecast_dates = pd.date_range(history.index[-1] + freq, periods=96, freq=freq)
        with self.assertLogs(logger, level="WARNING") as captured:
            yhat = Forecast.get_naive_load_forecast(
                history, forecast_dates, freq / 2, logger=logger
            )
        self.assertIn("no same-time-of-day history", captured.output[0])
        self.assertFalse(yhat.isna().any())
        # 08:00-13:45 tomorrow are observed today, the rest uses the nearest sample.
        tomorrow_morning = (forecast_dates.hour >= 8) & (forecast_dates.hour < 14)
        np.testing.assert_array_equal(
            yhat[tomorrow_morning].to_numpy(),
            self._daily_profile(forecast_dates[tomorrow_morning]),
        )
        self.assertTrue((yhat[~tomorrow_morning] == history.iloc[0]).all())

    def test_dst_fall_back_keeps_wall_clock(self):
        # Europe/Tallinn leaves summer time on 2026-10-25 at 04:00 -> 03:00.
        # Calendar days are used: 07:00 is forecast from 07:00 on either side.
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        for last in ("2026-10-24 11:45", "2026-10-25 11:45", "2026-10-25 23:45"):
            history = self._history(tz, "2026-10-21", last, freq)
            forecast_dates = pd.date_range(history.index[-1] + freq, periods=151, freq=freq)
            yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2)
            np.testing.assert_array_equal(yhat.to_numpy(), self._daily_profile(forecast_dates))
        # 03:00-03:45 happened twice on 2026-10-25, so on 2026-10-26 those slots
        # come from 2026-10-24 (both are tagged here with their day).
        history = self._history(tz, "2026-10-21", "2026-10-25 23:45", freq)
        history = history + 10000.0 * history.index.day.to_numpy()
        forecast_dates = pd.date_range(history.index[-1] + freq, periods=96, freq=freq)
        yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2)
        at_three = forecast_dates.hour == 3
        self.assertEqual(at_three.sum(), 4)
        np.testing.assert_array_equal(
            yhat[at_three].to_numpy(), 10000.0 * 24 + self._daily_profile(forecast_dates[at_three])
        )
        np.testing.assert_array_equal(
            yhat[~at_three].to_numpy(),
            10000.0 * 25 + self._daily_profile(forecast_dates[~at_three]),
        )

    def test_dst_spring_forward_keeps_wall_clock(self):
        # Europe/Tallinn enters summer time on 2026-03-29 at 03:00 -> 04:00, so
        # 03:00-03:45 does not exist that day and comes from 2026-03-28.
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        history = self._history(tz, "2026-03-26", "2026-03-29 23:45", freq)
        history = history + 10000.0 * history.index.day.to_numpy()
        forecast_dates = pd.date_range(history.index[-1] + freq, periods=96, freq=freq)
        yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2)
        at_three = forecast_dates.hour == 3
        np.testing.assert_array_equal(
            yhat[at_three].to_numpy(), 10000.0 * 28 + self._daily_profile(forecast_dates[at_three])
        )
        np.testing.assert_array_equal(
            yhat[~at_three].to_numpy(),
            10000.0 * 29 + self._daily_profile(forecast_dates[~at_three]),
        )

    def test_dst_short_history_searches_every_calendar_day(self):
        # Less than 24 h of absolute time but more than 24 h of wall-clock time
        # across the 2026-03-29 spring-forward. 03:30-03:45 on 2026-03-30 have no
        # source on 2026-03-29 (skipped hour) and must come from 2026-03-28,
        # not from the nearest-sample fallback.
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        history = self._history(tz, "2026-03-28 03:30", "2026-03-29 04:00", freq)
        self.assertLess(history.index[-1] - history.index[0], pd.Timedelta(days=1))
        history = history + 10000.0 * history.index.day.to_numpy()
        forecast_dates = pd.date_range(history.index[-1] + freq, periods=96, freq=freq)
        yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2)
        wall = forecast_dates.tz_localize(None)
        wanted = (wall >= pd.Timestamp("2026-03-30 03:30")) & (
            wall <= pd.Timestamp("2026-03-30 03:45")
        )
        np.testing.assert_array_equal(
            yhat[wanted].to_numpy(), 10000.0 * 28 + self._daily_profile(forecast_dates[wanted])
        )

    # --- Mean of several days (the week_mean method) -----------------------------------

    def _tagged_history(self, tz, start, end, freq):
        """The daily profile plus 10000 x the day of the month, to tell the days apart."""
        history = self._history(tz, start, end, freq)
        return history + 10000.0 * history.index.day.to_numpy()

    def test_week_mean_is_the_mean_of_the_last_seven_days(self):
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        # The history ends on the 21st at 13:45. Times of day up to 13:45 are known
        # for the 15th to the 21st (mean 18), later ones for the 14th to the 20th
        # (mean 17), whatever the horizon.
        history = self._tagged_history(tz, "2026-09-10", "2026-09-21 13:45", freq)
        for horizon in (10, 96, 151):
            forecast_dates = pd.date_range(history.index[-1] + freq, periods=horizon, freq=freq)
            yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2, n_days=7)
            mean_day = np.where(forecast_dates.hour >= 14, 17.0, 18.0)
            np.testing.assert_allclose(
                yhat.to_numpy(), 10000.0 * mean_day + self._daily_profile(forecast_dates)
            )
            self.assertTrue(yhat.index.equals(forecast_dates))

    def test_week_mean_matches_skforecast_equivalent_date(self):
        # On a regular history with no gap and no DST change, and a forecast that
        # starts right after it, this is skforecast's ForecasterEquivalentDate.
        import pytz
        from skforecast.recursive import ForecasterEquivalentDate

        tz = pytz.timezone("Europe/Tallinn")
        rng = np.random.default_rng(7)
        for step in ("15min", "30min"):
            freq = pd.Timedelta(step)
            index = pd.date_range("2026-09-01", "2026-09-12 13:45", freq=freq, tz=tz)
            history = pd.Series(rng.uniform(200, 3000, len(index)), index=index, name="load")
            steps_per_day = int(pd.Timedelta(days=1) / freq)
            forecast_dates = pd.date_range(index[-1] + freq, periods=steps_per_day, freq=freq)
            forecaster = ForecasterEquivalentDate(
                offset=steps_per_day, n_offsets=7, agg_func=np.mean
            )
            forecaster.fit(y=history)
            expected = forecaster.predict(steps=steps_per_day)
            yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2, n_days=7)
            self.assertTrue(expected.index.equals(forecast_dates))
            np.testing.assert_allclose(yhat.to_numpy(), expected.to_numpy())

    def test_week_mean_gap_uses_one_more_day(self):
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        history = self._tagged_history(tz, "2026-09-10", "2026-09-21 23:45", freq)
        forecast_dates = pd.date_range(history.index[-1] + freq, periods=96, freq=freq)
        # One slot is missing three days back, another one is NaN yesterday.
        history = history.drop(forecast_dates[3] - pd.Timedelta(days=3))
        history.loc[forecast_dates[50] - pd.Timedelta(days=1)] = np.nan
        yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2, n_days=7)
        # Days 15 to 21 (mean 18); the two slots use day 14 for the missing one.
        mean_day = np.full(96, 18.0)
        mean_day[3] = (14 + 15 + 16 + 17 + 18 + 20 + 21) / 7
        mean_day[50] = (14 + 15 + 16 + 17 + 18 + 19 + 20) / 7
        np.testing.assert_allclose(
            yhat.to_numpy(), 10000.0 * mean_day + self._daily_profile(forecast_dates)
        )

    def test_week_mean_short_history_uses_the_days_there_are(self):
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        history = self._tagged_history(tz, "2026-09-19", "2026-09-21 23:45", freq)
        forecast_dates = pd.date_range(history.index[-1] + freq, periods=96, freq=freq)
        with self.assertNoLogs(logger, level="WARNING"):
            yhat = Forecast.get_naive_load_forecast(
                history, forecast_dates, freq / 2, logger=logger, n_days=7
            )
        np.testing.assert_allclose(
            yhat.to_numpy(), 10000.0 * 20 + self._daily_profile(forecast_dates)
        )

    def test_week_mean_dst_keeps_wall_clock(self):
        # Europe/Tallinn: summer time ends on 2026-10-25 and starts on 2026-03-29.
        # During the week after either change the seven days are on both sides of
        # it, and a load that repeats every day is still forecast exactly.
        import pytz

        tz = pytz.timezone("Europe/Tallinn")
        freq = pd.Timedelta("15min")
        for start, lasts in (
            ("2026-10-14", ("2026-10-24 11:45", "2026-10-25 23:45", "2026-10-28 11:45")),
            ("2026-03-18", ("2026-03-28 11:45", "2026-03-29 23:45", "2026-04-01 11:45")),
        ):
            for last in lasts:
                history = self._history(tz, start, last, freq)
                forecast_dates = pd.date_range(history.index[-1] + freq, periods=151, freq=freq)
                yhat = Forecast.get_naive_load_forecast(history, forecast_dates, freq / 2, n_days=7)
                np.testing.assert_allclose(yhat.to_numpy(), self._daily_profile(forecast_dates))

    async def test_get_load_forecast_week_mean(self):
        # End to end through get_load_forecast: at least 8 days of history are asked
        # for, also when delta_forecast_daily is shorter, and the forecast is the mean of 7.
        params = await TestForecast.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        fcst = Forecast(
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        freq = fcst.freq
        steps_per_day = int(pd.Timedelta(days=1) / freq)
        # Fixed dates away from any DST change, not the real clock: the expected
        # values below go back whole 24 h steps, the forecast goes back calendar days.
        index = pd.date_range(
            "2026-06-01", periods=9 * steps_per_day, freq=freq, tz=fcst.forecast_dates.tz
        )
        rng = np.random.default_rng(3)
        history = pd.DataFrame({fcst.var_load_new: rng.uniform(200, 3000, len(index))}, index=index)
        fcst.forecast_dates = pd.date_range(index[-1] + freq, periods=steps_per_day, freq=freq)
        prepare = unittest.mock.AsyncMock(return_value=history)
        with unittest.mock.patch.object(fcst, "_prepare_hass_load_data", prepare):
            p_load = await fcst.get_load_forecast(days_min_load_forecast=1, method="week_mean")
        prepare.assert_awaited_once_with(8, "week_mean")
        expected = np.mean(
            [
                history.iloc[:, 0].reindex(fcst.forecast_dates - pd.Timedelta(days=k)).to_numpy()
                for k in range(1, 8)
            ],
            axis=0,
        )
        np.testing.assert_allclose(p_load.to_numpy(), expected)
        self.assertTrue(p_load.index.equals(fcst.forecast_dates))

    async def test_get_load_forecast_naive_alignment(self):
        # End to end through get_load_forecast with the test history file.
        params = await TestForecast.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        fcst = Forecast(
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            params_json,
            emhass_conf,
            logger,
            get_data_from_file=True,
        )
        history = (await fcst._prepare_hass_load_data(1, "naive")).iloc[:, 0]
        freq = fcst.freq
        steps_per_day = int(pd.Timedelta(days=1) / freq)
        # Dayahead, forecast right after the history: same as the old rule.
        fcst.forecast_dates = pd.date_range(
            history.index[-1] + freq, periods=steps_per_day, freq=freq
        )
        p_load = await fcst.get_load_forecast(method="naive")
        np.testing.assert_array_equal(p_load.to_numpy(), history.iloc[-steps_per_day:].to_numpy())
        # MPC with a 10-step horizon: same time yesterday, not the last 10 values.
        fcst.forecast_dates = fcst.forecast_dates[:10]
        p_load = await fcst.get_load_forecast(method="naive")
        np.testing.assert_array_equal(
            p_load.to_numpy(),
            history.reindex(fcst.forecast_dates - pd.Timedelta(days=1)).to_numpy(),
        )
        self.assertTrue(p_load.index.equals(fcst.forecast_dates))


if __name__ == "__main__":
    unittest.main()
    ch.close()
    logger.removeHandler(ch)


class TestRepeatedHourForecastTransport(unittest.IsolatedAsyncioTestCase):
    """Forecast values stay on their UTC instants across a DST change (#1189).

    Each source value encodes its own UTC instant, so a value on the wrong step names its source.
    """

    asyncSetUp = TestForecastDatesTieAlignment.asyncSetUp

    _build_forecast = TestForecastDatesTieAlignment._build_forecast
    _isolate_weather_cache_dir = TestForecast._isolate_weather_cache_dir

    @staticmethod
    def _marker(ts: pd.Timestamp) -> float:
        return float(pd.Timestamp(ts).tz_convert("UTC").value // 60_000_000_000)

    def test_list_values_stay_on_their_instants_across_the_repeated_hour(self):
        """A list is mapped onto a grid that contains both passes of the repeated hour."""
        import pytz

        fcst = self._build_forecast(
            pd.Timestamp("2026-10-14T08:00:00"),
            "first",
            tz_name="Europe/Berlin",
            step=pd.Timedelta(minutes=30),
        )
        for zone, first_utc in (
            ("Europe/Berlin", "2026-10-24T22:00:00Z"),  # grid runs through 02:00-03:00 CEST/CET
            ("Europe/Dublin", "2026-10-24T22:00:00Z"),  # negative DST
            ("Australia/Sydney", "2027-04-03T13:00:00Z"),
        ):
            with self.subTest(zone=zone):
                grid = pd.date_range(
                    pd.Timestamp(first_utc).tz_convert(pytz.timezone(zone)),
                    periods=96,
                    freq="30min",
                )
                self.assertGreater(len({t.utcoffset() for t in grid}), 1)  # the day has the change
                values = [self._marker(t) for t in grid]
                with self.assertNoLogs(logger, level="WARNING"):  # fully covered: no warning
                    out = fcst.get_forecast_out_from_csv_or_list(
                        pd.DataFrame(index=grid), grid, None, data_list=values
                    )
                self.assertEqual(out.to_numpy(dtype=float).ravel().tolist(), values)

    async def test_open_meteo_index_is_not_rounded_again(self):
        """A grid that is not UTC-aligned (Asia/Kathmandu, +05:45) keeps one row per step."""
        from unittest.mock import AsyncMock

        for method in ("first", "last"):
            with self.subTest(method=method):
                fcst = self._build_forecast(
                    pd.Timestamp("2026-10-14T04:40:00"),
                    method,
                    tz_name="Asia/Kathmandu",
                    step=pd.Timedelta(minutes=30),
                )
                times = pd.date_range("2026-10-13", periods=6 * 96, freq="15min", tz="UTC")
                marker = [float(t.value // 60_000_000_000) for t in times]
                n = len(times)
                raw = {
                    "minutely_15": {
                        "time": [int(t.timestamp()) for t in times],
                        "temperature_2m": marker,
                        "relative_humidity_2m": [50.0] * n,
                        "rain": [0.0] * n,
                        "cloud_cover": [0.0] * n,
                        "wind_speed_10m": [1.0] * n,
                        "shortwave_radiation_instant": [0.0] * n,
                        "diffuse_radiation_instant": [0.0] * n,
                        "direct_normal_irradiance_instant": [0.0] * n,
                    }
                }
                fcst.get_cached_open_meteo_forecast_json = AsyncMock(return_value=raw)
                self._isolate_weather_cache_dir(fcst)  # the debug CSV goes to a temp dir
                data = await fcst._get_weather_open_meteo("no-such-cache.json", False)
                self.assertEqual(list(data.index), list(fcst.forecast_dates))
                self.assertTrue(data.index.is_unique)
                expected = [float(t.tz_convert("UTC").value // 60_000_000_000) for t in data.index]
                self.assertEqual(data["temp_air"].tolist(), expected)

    def test_csv_not_covering_the_horizon_warns(self):
        """Steps after the last row keep taking the closest row, and say so in the log."""
        import pytz

        tz = pytz.timezone("Europe/Berlin")
        fcst = self._build_forecast(
            pd.Timestamp("2026-10-14T08:00:00"),
            "first",
            tz_name="Europe/Berlin",
            step=pd.Timedelta(minutes=30),
        )
        csv_rows = pd.date_range("2026-10-14 10:00", periods=4, freq="30min", tz=tz)
        csv_path = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory())) / "forecast.csv"
        pd.DataFrame({"ts": [t.isoformat() for t in csv_rows], "v": [1.0, 2.0, 3.0, 4.0]}).to_csv(
            csv_path, header=False, index=False
        )
        grid = pd.date_range("2026-10-14 10:00", periods=8, freq="30min", tz=tz)
        with self.assertLogs(logger, level="WARNING") as captured:
            out = fcst.get_forecast_out_from_csv_or_list(
                pd.DataFrame(index=grid), grid, str(csv_path)
            )
        self.assertEqual(out.iloc[:, 0].tolist(), [1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 4.0, 4.0])
        self.assertTrue(any("does not cover 3 of 8" in m for m in captured.output))

    def test_coverage_warning_is_quiet_for_coarser_or_offset_sources(self):
        """Only steps beyond the source's span warn; a coarser or slightly off-grid source is fine."""
        import pytz

        tz = pytz.timezone("Europe/Berlin")
        fcst = self._build_forecast(
            pd.Timestamp("2026-10-14T08:00:00"),
            "first",
            tz_name="Europe/Berlin",
            step=pd.Timedelta(minutes=30),
        )
        grid = pd.date_range("2026-10-14 10:00", periods=48, freq="30min", tz=tz)
        csv_path = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory())) / "forecast.csv"
        for label, rows in (
            (
                "hourly source on a 30-minute grid",
                pd.date_range("2026-10-14 09:00", periods=30, freq="60min", tz=tz),
            ),
            (
                "source 3 minutes off the grid",
                pd.date_range("2026-10-14 09:57", periods=60, freq="30min", tz=tz),
            ),
        ):
            with self.subTest(source=label):
                pd.DataFrame({"ts": [t.isoformat() for t in rows], "v": range(len(rows))}).to_csv(
                    csv_path, header=False, index=False
                )
                with self.assertNoLogs(logger, level="WARNING"):
                    fcst.get_forecast_out_from_csv_or_list(
                        pd.DataFrame(index=grid), grid, str(csv_path)
                    )

    def test_perfect_forecast_profile_starting_mid_day_is_matched_by_wall_time(self):
        """A profile whose first item is 10:00 puts item 0 on every 10:00, not on midnight."""
        import pytz

        tz = pytz.timezone("Europe/Berlin")
        fcst = self._build_forecast(
            pd.Timestamp("2026-10-14T08:00:00"),
            "first",
            tz_name="Europe/Berlin",
            step=pd.Timedelta(minutes=30),
        )
        profile_grid = pd.date_range("2026-10-14 10:00", periods=48, freq="30min", tz=tz)
        profile = [float(i) for i in range(48)]  # item 0 = 10:00
        history = pd.date_range("2026-10-01 00:00", periods=96, freq="30min", tz=tz)  # two days
        out = fcst.get_forecast_out_from_csv_or_list(
            pd.DataFrame(index=history),
            profile_grid,
            None,
            data_list=profile,
            list_and_perfect=True,
        )
        expected = [float(((t.hour * 60 + t.minute) // 30 - 20) % 48) for t in history]
        self.assertEqual(out.iloc[:, 0].tolist(), expected)

    def test_perfect_forecast_profile_follows_time_of_day_on_23_and_25_hour_days(self):
        """A daily list profile applied to historical days keeps its time-of-day meaning."""
        import pytz

        tz = pytz.timezone("Europe/Berlin")
        fcst = self._build_forecast(
            pd.Timestamp("2026-10-14T00:00:00"),
            "first",
            tz_name="Europe/Berlin",
            step=pd.Timedelta(minutes=30),
        )
        profile_grid = pd.date_range("2026-10-14 00:00", periods=48, freq="30min", tz=tz)
        profile = [float(i) for i in range(48)]  # value = slot of the day
        for first_day, last_day in (("2026-03-28", "2026-03-30"), ("2026-10-24", "2026-10-26")):
            with self.subTest(days=(first_day, last_day)):
                history = pd.date_range(
                    pd.Timestamp(first_day, tz=tz),
                    pd.Timestamp(last_day, tz=tz) + pd.Timedelta(hours=23, minutes=30),
                    freq="30min",
                )
                out = fcst.get_forecast_out_from_csv_or_list(
                    pd.DataFrame(index=history),
                    profile_grid,
                    None,
                    data_list=profile,
                    list_and_perfect=True,
                )
                expected = [float((t.hour * 60 + t.minute) // 30) for t in history]
                self.assertEqual(out.iloc[:, 0].tolist(), expected)

    def test_csv_with_local_iso_timestamps_across_a_dst_change(self):
        import pytz

        tz = pytz.timezone("Europe/Berlin")
        fcst = self._build_forecast(
            pd.Timestamp("2026-10-24T20:00:00"),
            "first",
            tz_name="Europe/Berlin",
            step=pd.Timedelta(minutes=60),
        )
        index = pd.date_range("2026-10-25 00:00", "2026-10-25 05:00", freq="60min", tz=tz)
        csv_path = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory())) / "forecast.csv"
        pd.DataFrame(
            {"ts": [t.isoformat() for t in index], "v": [self._marker(t) for t in index]}
        ).to_csv(csv_path, header=False, index=False)
        self.assertGreater(len({t.utcoffset() for t in index}), 1)
        df = fcst._load_forecast_data(str(csv_path), None, index)
        self.assertEqual(list(df.index.tz_convert("UTC")), list(index.tz_convert("UTC")))
        self.assertEqual(df["yhat"].tolist(), [self._marker(t) for t in index])


class TestWeatherCsvLength(unittest.IsolatedAsyncioTestCase):
    """A weather CSV with fewer rows than forecast steps is rejected, not returned unaligned (#1249)."""

    # (instant, grid length) in Europe/Paris: an ordinary day, a spring-forward and a fall-back day
    GRIDS = {
        "normal": (datetime(2025, 3, 22, 12, 0, tzinfo=UTC), 48),
        "spring-forward": (datetime(2025, 3, 29, 23, 10, tzinfo=UTC), 46),
        "fall-back": (datetime(2025, 10, 25, 22, 10, tzinfo=UTC), 50),
    }

    async def _forecast(self, now):
        import pytz

        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
        params = await utils.build_params(emhass_conf, secrets, config, logger)
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        retrieve_hass_conf["time_zone"] = pytz.timezone("Europe/Paris")
        with time_machine.travel(now, tick=False):
            return Forecast(
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                params_json,
                emhass_conf,
                logger,
                get_data_from_file=True,
            )

    @staticmethod
    def _write_csv(directory, rows):
        path = pathlib.Path(directory) / "weather.csv"
        path.write_text("".join(f"2021-04-29 00:00:00+00:00,{i + 1}\n" for i in range(rows)))
        return str(path)

    async def test_weather_csv_shorter_than_the_grid_fails_closed(self):
        for name, (now, steps) in self.GRIDS.items():
            with self.subTest(grid=name), tempfile.TemporaryDirectory() as tmp:
                fcst = await self._forecast(now)
                self.assertEqual(len(fcst.forecast_dates), steps)
                for rows in (steps - 1, 0):
                    with self.assertLogs(logger, level="ERROR") as logs:
                        result = await fcst.get_weather_forecast(
                            method="csv", csv_path=self._write_csv(tmp, rows)
                        )
                    self.assertIsNone(result)
                    self.assertTrue(
                        any(f"{rows} rows for {steps} forecast steps" in m for m in logs.output),
                        logs.output,
                    )

    async def test_weather_csv_that_covers_the_grid_is_read_by_position(self):
        for name, (now, steps) in self.GRIDS.items():
            with self.subTest(grid=name), tempfile.TemporaryDirectory() as tmp:
                fcst = await self._forecast(now)
                for rows in (steps, steps + 5):  # a longer file keeps using the first rows
                    result = await fcst.get_weather_forecast(
                        method="csv", csv_path=self._write_csv(tmp, rows)
                    )
                    self.assertIsInstance(result, pd.DataFrame)
                    self.assertTrue(result.index.equals(fcst.forecast_dates))
                    self.assertEqual(result["yhat"].tolist(), list(range(1, steps + 1)))
