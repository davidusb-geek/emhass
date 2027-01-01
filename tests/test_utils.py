#!/usr/bin/env python

import asyncio
import json
import logging
import os
import pathlib
import re
import tempfile
import tracemalloc
import unittest
from copy import deepcopy
from datetime import UTC, datetime
from unittest.mock import patch

import meteorjson as orjson
import numpy as np
import pandas as pd
import pytz

from emhass import utils
from emhass.utils import treat_runtimeparams

# The root folder
root = pathlib.Path(utils.get_root(__file__, num_parent=2))
# Build emhass_conf paths
emhass_conf = {}
emhass_conf["data_path"] = root / "data/"
emhass_conf["root_path"] = root / "src/emhass/"
emhass_conf["options_path"] = root / "options.json"
emhass_conf["config_path"] = root / "config.json"
emhass_conf["secrets_path"] = root / "secrets_emhass(example).yaml"
emhass_conf["legacy_config_path"] = (
    pathlib.Path(utils.get_root(__file__, num_parent=1)) / "config_emhass.yaml"
)
emhass_conf["defaults_path"] = emhass_conf["root_path"] / "data/config_defaults.json"
emhass_conf["associations_path"] = emhass_conf["root_path"] / "data/associations.csv"

# Create logger
logger, ch = utils.get_logger(__name__, emhass_conf, save_to_file=False)


class TestUtils(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    async def get_test_params():
        print(emhass_conf["legacy_config_path"])
        # Build params with default config and secrets
        if emhass_conf["defaults_path"].exists():
            config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
            _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
            # Add Altitude secret manually for testing get_yaml_parse
            secrets["Altitude"] = 8000.0
            params = await utils.build_params(emhass_conf, secrets, config, logger)
        else:
            raise Exception(
                "config_defaults. does not exist in path: " + str(emhass_conf["defaults_path"])
            )

        return params

    async def asyncSetUp(self):
        params = await TestUtils.get_test_params()
        # Add runtime parameters for forecast lists
        runtimeparams = {
            "pv_power_forecast": [i + 1 for i in range(48)],
            "load_power_forecast": [i + 1 for i in range(48)],
            "load_cost_forecast": [i + 1 for i in range(48)],
            "prod_price_forecast": [i + 1 for i in range(48)],
        }
        self.runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"
        self.params_json = orjson.dumps(params).decode("utf-8")
        # Create dummy data resembling optimization output
        generator = np.random.default_rng(42)
        dates = pd.date_range(start="2024-01-01", periods=24, freq="1h")
        self.df = pd.DataFrame(index=dates)
        self.df["P_PV"] = generator.standard_normal(24) * 1000
        self.df["P_Load"] = generator.standard_normal(24) * 500
        self.df["optim_status"] = "Optimal"
        self.df["cost_fun_profit"] = 0.5

    async def test_build_config(self):
        # Test building with the different config methods
        config = {}
        params = {}
        # Test with defaults
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        params = await utils.build_params(emhass_conf, {}, config, logger)
        self.assertEqual(
            config["load_peak_hour_periods"],
            {
                "period_hp_1": [{"start": "02:54"}, {"end": "15:24"}],
                "period_hp_2": [{"start": "17:24"}, {"end": "20:24"}],
            },
        )
        self.assertEqual(
            params["retrieve_hass_conf"]["sensor_replace_zero"],
            ["sensor.power_photovoltaics", "sensor.p_pv_forecast"],
        )
        # Test with config.json
        config = await utils.build_config(
            emhass_conf,
            logger,
            emhass_conf["defaults_path"],
            emhass_conf["config_path"],
        )
        params = await utils.build_params(emhass_conf, {}, config, logger)
        # Test with legacy config_emhass yaml
        config = await utils.build_config(
            emhass_conf,
            logger,
            emhass_conf["defaults_path"],
            legacy_config_path=emhass_conf["legacy_config_path"],
        )
        params = await utils.build_params(emhass_conf, {}, config, logger)
        self.assertEqual(
            params["retrieve_hass_conf"]["sensor_replace_zero"], ["sensor.power_photovoltaics"]
        )
        self.assertEqual(
            config["load_peak_hour_periods"],
            {
                "period_hp_1": [{"start": "02:54"}, {"end": "15:24"}],
                "period_hp_2": [{"start": "17:24"}, {"end": "20:24"}],
            },
        )
        self.assertEqual(params["plant_conf"]["battery_charge_efficiency"], 0.95)

    async def test_get_yaml_parse(self):
        # Test get_yaml_parse with only secrets
        params = {}
        updated_emhass_conf, secrets = await utils.build_secrets(emhass_conf, logger)
        emhass_conf.update(updated_emhass_conf)
        params.update(await utils.build_params(emhass_conf, secrets, {}, logger))
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(
            orjson.dumps(params).decode("utf-8"), logger
        )
        self.assertIsInstance(retrieve_hass_conf, dict)
        self.assertIsInstance(optim_conf, dict)
        self.assertIsInstance(plant_conf, dict)
        self.assertEqual(retrieve_hass_conf["Altitude"], 4807.8)
        # Test get_yaml_parse with built params in get_test_params
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        self.assertEqual(retrieve_hass_conf["Altitude"], 8000.0)

    def test_get_forecast_start_inside_repeated_hour(self):
        """The start is rounded on the UTC clock, so both passes of a repeated hour work (#1189)."""
        # (zone, first UTC instant of the repeated local interval, its length in minutes)
        folds = [
            ("Europe/Berlin", "2026-10-25T00:00Z", 60),
            ("Australia/Sydney", "2027-04-03T15:00Z", 60),
            ("Europe/Dublin", "2026-10-25T00:00Z", 60),
            ("Africa/Casablanca", "2026-02-15T01:00Z", 60),
            ("Australia/Lord_Howe", "2027-04-03T14:30Z", 30),
        ]
        for zone, fold_start, length in folds:
            tz = pytz.timezone(zone)
            for offset_min in range(-30, length * 2 + 31, 7):
                # includes seconds and sub-second parts: whole seconds are kept in UTC
                now = pd.Timestamp(fold_start) + pd.Timedelta(minutes=offset_min, seconds=13.7)
                for freq in (5, 15, 30, 60):
                    step = pd.Timedelta(minutes=freq)
                    for method in ("first", "nearest", "last"):
                        with self.subTest(zone=zone, now=now, freq=freq, method=method):
                            start = utils.get_forecast_start(now, step, tz, method)
                            self.assertEqual(str(start.tz), str(tz))
                            delta = start.tz_convert("UTC") - now.floor("s")  # whole seconds
                            if method == "first":
                                self.assertTrue(-step < delta <= pd.Timedelta(0))
                            elif method == "last":
                                self.assertTrue(pd.Timedelta(0) <= delta < step)
                            else:
                                self.assertLessEqual(abs(delta), step / 2)

    def test_get_forecast_start_nearest_exact_midpoint_goes_to_the_even_step(self):
        """docs/config.md: an exact midpoint under nearest goes to the even-numbered step counted
        from the UTC epoch, whatever the zone and the fractional seconds (#1189)."""
        hour = pd.Timedelta("60min")
        for zone in ("UTC", "Europe/Berlin", "Australia/Sydney", "Asia/Kathmandu"):
            tz = pytz.timezone(zone)
            for now, expected in (
                ("2026-10-14T08:30:00Z", "2026-10-14T08:00:00Z"),
                ("2026-10-14T09:30:00Z", "2026-10-14T10:00:00Z"),
                ("2026-10-14T09:30:00.900Z", "2026-10-14T10:00:00Z"),  # whole seconds
            ):
                with self.subTest(zone=zone, now=now):
                    start = utils.get_forecast_start(pd.Timestamp(now), hour, tz, "nearest")
                    self.assertEqual(start, pd.Timestamp(expected))

    def test_timestamped_mapping_holds_the_bucket_mean_until_the_next_bucket_with_a_point(self):
        """Points in one step are averaged and that mean is what is held (docs/passing_data.md)."""
        tz = pytz.timezone("Australia/Sydney")
        grid = [t.isoformat() for t in pd.date_range("2026-10-16T00:00Z", periods=6, freq="30min")]
        mapping = {
            "2026-10-16T00:00:00Z": 0.0,
            "2026-10-16T00:10:00Z": 10.0,
            "2026-10-16T02:00:00Z": 99.0,
        }
        got = utils._align_runtime_forecast_mapping(mapping, grid, 30, tz)
        self.assertEqual(got, [5.0, 5.0, 5.0, 5.0, 99.0, 99.0])

    def test_timestamped_mapping_buckets_are_one_grid_step_wide_in_any_zone(self):
        """In Asia/Kathmandu (+05:45) a 'nearest' grid sits on UTC hours; buckets must follow it."""
        tz = pytz.timezone("Asia/Kathmandu")
        grid = pd.date_range("2026-10-14T05:00Z", periods=6, freq="60min").tz_convert(tz)
        points = pd.date_range("2026-10-14T04:00Z", periods=48, freq="15min")
        mapping = {t.isoformat(): float(i) for i, t in enumerate(points)}  # value = point number
        got = utils._align_runtime_forecast_mapping(mapping, [t.isoformat() for t in grid], 60, tz)
        # independent expectation: the mean of the points inside [grid step, grid step + 60 min)
        expected = [
            np.mean([i for i, p in enumerate(points) if g <= p < g + pd.Timedelta("60min")])
            for g in grid
        ]
        self.assertEqual(got, expected)

    def test_get_forecast_dates_default_is_the_configuration_default(self):
        """Omitting method_ts_round gives the grid of a default-configured run (nearest)."""
        tz = pytz.timezone("Europe/Berlin")
        now = tz.localize(datetime(2026, 10, 12, 10, 20, 0)).astimezone(UTC)
        with patch("emhass.utils._get_now", return_value=now):
            self.assertEqual(utils.get_forecast_dates(30, 1, tz)[0], "2026-10-12T10:30:00+02:00")

    async def test_a_scheduled_run_builds_its_grid_from_its_own_clock_reading(self):
        """The scheduler counted steps from it, so a step boundary passed since does not move
        the grid (#1536). It is used once: the next request reads the clock again."""
        params = orjson.loads(self.params_json)
        params.setdefault("passed_data", {})["request_now"] = "2026-06-01T10:14:59+00:00"
        params_json = orjson.dumps(params).decode()
        later = datetime(2026, 6, 1, 10, 15, 2, tzinfo=UTC)
        starts = []
        for _ in range(2):
            with patch("emhass.utils._get_now", return_value=later):
                params_json, *_rest = await utils.treat_runtimeparams(
                    self.runtimeparams_json,
                    params_json,
                    *utils.get_yaml_parse(self.params_json, logger),
                    "naive-mpc-optim",
                    logger,
                    emhass_conf,
                )
            passed = orjson.loads(params_json)["passed_data"]
            self.assertNotIn("request_now", passed)
            starts.append(pd.Timestamp(passed["forecast_start"]).tz_convert("UTC"))
        self.assertEqual([f"{start:%H:%M}" for start in starts], ["10:00", "10:30"])

    async def test_unknown_method_ts_round_does_not_break_actions_without_a_grid(self):
        """publish-data and friends never needed the rounding; they must not start failing."""
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        params = orjson.loads(self.params_json)
        params["retrieve_hass_conf"]["method_ts_round"] = "Nearest"
        retrieve_hass_conf["method_ts_round"] = "Nearest"
        with self.assertLogs(logger, level="ERROR"):
            await utils.treat_runtimeparams(
                self.runtimeparams_json,
                orjson.dumps(params).decode(),
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                "publish-data",
                logger,
                emhass_conf,
            )

    async def test_a_hand_written_load_count_is_the_whole_number_it_stands_for(self):
        """ "2" or 2.0 in a config.json is the integer 2 in the prepared params and in the
        parameters a run uses; a count that is not a whole number is not truncated to one."""
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        _, secrets = await utils.build_secrets(emhass_conf, logger, no_response=True)
        secrets["Altitude"] = 8000.0
        for written in (2, 2.0, "2", "2.0"):
            with self.subTest(written=written):
                params = await utils.build_params(
                    emhass_conf, secrets, {**config, "number_of_deferrable_loads": written}, logger
                )
                params_json = orjson.dumps(params).decode()
                self.assertIs(type(params["optim_conf"]["number_of_deferrable_loads"]), int)
                self.assertEqual(params["optim_conf"]["number_of_deferrable_loads"], 2)
                self.assertEqual(len(params["optim_conf"]["nominal_power_of_deferrable_loads"]), 2)
                parsed = utils.get_yaml_parse(params, logger)
                _, retrieve_hass_conf, optim_conf, plant_conf = (None, *parsed)
                run_params, *_ = await utils.treat_runtimeparams(
                    "{}",
                    params_json,
                    retrieve_hass_conf,
                    optim_conf,
                    plant_conf,
                    "dayahead-optim",
                    logger,
                    emhass_conf,
                )
                run = orjson.loads(run_params)
                self.assertEqual(run["optim_conf"]["number_of_deferrable_loads"], 2)
        # a count that is not a whole number is not made whole, whatever then happens to it
        for fractional in (2.5, "2.5"):
            with self.subTest(fractional=fractional):
                self.assertEqual(
                    utils.bounded_value_forms({"number_of_deferrable_loads": fractional}), {}
                )
                outcome = await asyncio.gather(
                    utils.build_params(
                        emhass_conf,
                        secrets,
                        {**config, "number_of_deferrable_loads": fractional},
                        logger,
                    ),
                    return_exceptions=True,
                )
                # it is refused, not read as 2 or any other whole number
                self.assertIsInstance(outcome[0], TypeError)

    def test_get_forecast_start_rejects_unknown_method(self):
        with self.assertRaises(ValueError):
            utils.get_forecast_start(
                pd.Timestamp("2026-10-12T08:20Z"), pd.Timedelta("30min"), pytz.UTC, "middle"
            )

    @patch("emhass.utils._get_now")
    def test_get_forecast_dates_follows_method_ts_round(self, mock_ts_now):
        """Runtime grid and Forecast use one start: 10:20 Berlin, 30 min steps (#1189)."""
        tz = pytz.timezone("Europe/Berlin")
        mock_ts_now.return_value = tz.localize(datetime(2026, 10, 12, 10, 20, 0)).astimezone(UTC)
        starts = {
            method: utils.get_forecast_dates(30, 1, tz, method_ts_round=method)[0]
            for method in ("first", "nearest", "last")
        }
        self.assertEqual(starts["first"], "2026-10-12T10:00:00+02:00")
        self.assertEqual(starts["nearest"], "2026-10-12T10:30:00+02:00")
        self.assertEqual(starts["last"], "2026-10-12T10:30:00+02:00")

    @patch("emhass.utils._get_now")
    def test_get_forecast_dates_second_pass_of_repeated_hour(self, mock_ts_now):
        """02:20 CET (second pass) must start in the second pass, not at the first (#1189)."""
        tz = pytz.timezone("Europe/Berlin")
        mock_ts_now.return_value = pd.Timestamp("2026-10-25T01:20:00Z").to_pydatetime()
        dates = utils.get_forecast_dates(60, 1, tz, method_ts_round="first")
        self.assertEqual(dates[0], "2026-10-25T02:00:00+01:00")
        self.assertEqual(len(dates), 24)
        # First pass (02:20 CEST) starts 02:00 CEST; the local day then lasts 25 hours.
        mock_ts_now.return_value = pd.Timestamp("2026-10-25T00:20:00Z").to_pydatetime()
        dates = utils.get_forecast_dates(60, 1, tz, method_ts_round="first")
        self.assertEqual(dates[0], "2026-10-25T02:00:00+02:00")
        self.assertEqual(len(dates), 25)

    @patch("emhass.utils._get_now")
    def test_get_forecast_dates_standard_day(self, mock_ts_now):
        """
        Tests the forecast date generation on a standard 24-hour day.
        """
        # 1. Define parameters for this specific test
        time_zone = pytz.timezone("Australia/Sydney")
        freq = 60  # in minutes
        delta_forecast = 1  # in days

        # 2. Define the mock 'now' and the expected results
        mock_now = datetime(2025, 10, 11, 7, 0, 0)
        expected_start = "2025-10-11T07:00:00"
        expected_end = "2025-10-12T06:00:00"
        expected_range = pd.date_range(
            start=expected_start, end=expected_end, freq=f"{freq}min", tz=time_zone
        )
        expected_dates = [ts.isoformat() for ts in expected_range]

        # 3. Set the return value for the mock - tz-aware UTC instant equal to the local time
        mock_ts_now.return_value = time_zone.localize(mock_now).astimezone(UTC)

        actual_dates = utils.get_forecast_dates(freq, delta_forecast, time_zone)

        # 4. Perform assertions
        self.assertIsInstance(actual_dates, list)
        self.assertEqual(len(actual_dates), 24)
        self.assertListEqual(actual_dates, expected_dates)

    @patch("emhass.utils._get_now")
    def test_get_forecast_dates_dst_crossing(self, mock_ts_now):
        """
        Tests the forecast date generation on a day with a DST transition (23 hours).
        """
        # 1. Define parameters for this specific test
        time_zone = pytz.timezone("Australia/Sydney")
        freq = 60  # in minutes
        delta_forecast = 1  # in days

        # 2. Define mock 'now' and expected results
        mock_now = datetime(2025, 10, 4, 23, 0, 0)
        expected_start = "2025-10-04T23:00:00"
        expected_end = "2025-10-05T22:00:00"
        expected_range = pd.date_range(
            start=expected_start, end=expected_end, freq=f"{freq}min", tz=time_zone
        )
        expected_dates = [ts.isoformat() for ts in expected_range]

        # 3. Set the return value for the mock - tz-aware UTC instant equal to the local time
        mock_ts_now.return_value = time_zone.localize(mock_now).astimezone(UTC)

        actual_dates = utils.get_forecast_dates(freq, delta_forecast, time_zone)
        # 4. Perform assertions
        self.assertIsInstance(actual_dates, list)
        self.assertEqual(len(actual_dates), 23)  # This day correctly has 23 hours
        self.assertListEqual(actual_dates, expected_dates)
        self.assertIn("+10:00", actual_dates[2])
        self.assertIn("+11:00", actual_dates[3])

    def test_add_local_calendar_days_sydney_nonexistent_endpoint(self):
        """Nonexistent spring-forward endpoints move by the actual Sydney gap."""
        tz = pytz.timezone("Australia/Sydney")
        for minute in (0, 5, 30, 55):
            with self.subTest(minute=minute):
                start = tz.localize(datetime(2026, 10, 3, 2, minute))
                result = utils.add_local_calendar_days(start, 1, tz)
                self.assertEqual(
                    result,
                    tz.localize(datetime(2026, 10, 4, 3, minute)),
                )
                self.assertEqual(
                    result.tz_convert("UTC") - pd.Timestamp(start).tz_convert("UTC"),
                    pd.Timedelta(hours=24),
                )

    def test_add_local_calendar_days_accepts_configured_iana_name(self):
        """Runtime-param paths may still carry the configured timezone as a string."""
        start = pd.Timestamp("2026-10-03 02:05:00")
        result = utils.add_local_calendar_days(start, 1, "Australia/Sydney")
        expected = pytz.timezone("Australia/Sydney").localize(datetime(2026, 10, 4, 3, 5))
        self.assertEqual(result, expected)

    def test_add_local_calendar_days_preserves_naive_timezone_optional_behavior(self):
        """No configured timezone keeps the pre-existing naive calendar-day path."""
        start = pd.Timestamp("2026-10-03 02:05:00")
        result = utils.add_local_calendar_days(start, 1, None)
        self.assertEqual(result, pd.Timestamp("2026-10-04 02:05:00"))
        self.assertIsNone(result.tzinfo)

    def test_add_local_calendar_days_zero_is_identity_in_fall_back_fold(self):
        """Zero calendar days must not switch between ambiguous fall-back occurrences."""
        tz = pytz.timezone("Australia/Sydney")
        first_occurrence = tz.localize(
            datetime(2027, 4, 4, 2, 30),
            is_dst=True,
        )
        result = utils.add_local_calendar_days(first_occurrence, 0, tz)
        self.assertEqual(result, pd.Timestamp(first_occurrence))

    def test_add_local_calendar_days_sydney_ambiguous_endpoint(self):
        """Ambiguous fall-back endpoints select the post-transition occurrence."""
        tz = pytz.timezone("Australia/Sydney")
        start = tz.localize(datetime(2027, 4, 3, 2, 30))
        result = utils.add_local_calendar_days(start, 1, tz)
        expected = tz.localize(datetime(2027, 4, 4, 2, 30), is_dst=False)
        self.assertEqual(result, expected)
        self.assertEqual(
            result.tz_convert("UTC") - pd.Timestamp(start).tz_convert("UTC"),
            pd.Timedelta(hours=25),
        )

    def test_add_local_calendar_days_ambiguous_endpoint_is_chronologically_later(self):
        """The later UTC instant wins, including zones where is_dst=False is the earlier one.

        Africa/Casablanca and Europe/Dublin use negative DST: their clocks fall back
        into the "DST" offset, so is_dst=True is the post-transition occurrence there.
        """
        cases = (
            # zone, start (local), repeated wall time, expected later UTC instant
            (
                "Australia/Sydney",
                datetime(2027, 4, 3, 2, 30),
                "2027-04-04 02:30",
                "2027-04-03 16:30",
            ),
            (
                "Africa/Casablanca",
                datetime(2026, 2, 14, 2, 30),
                "2026-02-15 02:30",
                "2026-02-15 02:30",
            ),
            (
                "Europe/Dublin",
                datetime(2026, 10, 24, 1, 30),
                "2026-10-25 01:30",
                "2026-10-25 01:30",
            ),
        )
        for zone, start_naive, repeated, expected_utc in cases:
            with self.subTest(zone=zone):
                tz = pytz.timezone(zone)
                start = tz.localize(start_naive)
                result = utils.add_local_calendar_days(start, 1, tz)

                nominal = datetime.fromisoformat(repeated)
                earlier, later = sorted(
                    (tz.localize(nominal, is_dst=True), tz.localize(nominal, is_dst=False)),
                    key=lambda candidate: candidate.astimezone(UTC),
                )
                self.assertLess(earlier.astimezone(UTC), later.astimezone(UTC))
                self.assertEqual(result, later)
                self.assertEqual(result.tz_convert("UTC"), pd.Timestamp(expected_utc, tz="UTC"))

    def test_add_local_calendar_days_nonexistent_endpoint_negative_dst(self):
        """Spring-forward gaps advance by the real gap when the DST flag is negative."""
        cases = (
            ("Africa/Casablanca", datetime(2026, 3, 21, 2, 30), datetime(2026, 3, 22, 3, 30)),
            ("Europe/Dublin", datetime(2026, 3, 28, 1, 30), datetime(2026, 3, 29, 2, 30)),
        )
        for zone, start_naive, expected_naive in cases:
            with self.subTest(zone=zone):
                tz = pytz.timezone(zone)
                start = tz.localize(start_naive)
                result = utils.add_local_calendar_days(start, 1, tz)
                self.assertEqual(result, tz.localize(expected_naive))
                self.assertEqual(
                    result.tz_convert("UTC") - pd.Timestamp(start).tz_convert("UTC"),
                    pd.Timedelta(hours=24),
                )

    def test_add_local_calendar_days_lord_howe_half_hour_transitions(self):
        """DST resolution follows the timezone's 30-minute gap/fold, not a hard-coded hour."""
        tz = pytz.timezone("Australia/Lord_Howe")

        spring_start = tz.localize(datetime(2026, 10, 3, 2, 15))
        spring_result = utils.add_local_calendar_days(spring_start, 1, tz)
        self.assertEqual(
            spring_result,
            tz.localize(datetime(2026, 10, 4, 2, 45)),
        )
        self.assertEqual(
            spring_result.tz_convert("UTC") - pd.Timestamp(spring_start).tz_convert("UTC"),
            pd.Timedelta(hours=24),
        )

        fall_start = tz.localize(datetime(2026, 4, 4, 1, 45))
        fall_result = utils.add_local_calendar_days(fall_start, 1, tz)
        fall_expected = tz.localize(datetime(2026, 4, 5, 1, 45), is_dst=False)
        self.assertEqual(fall_result, fall_expected)
        self.assertEqual(
            fall_result.tz_convert("UTC") - pd.Timestamp(fall_start).tz_convert("UTC"),
            pd.Timedelta(hours=24, minutes=30),
        )

    @patch("emhass.utils._get_now")
    def test_get_forecast_dates_sydney_nonexistent_endpoint(self, mock_ts_now):
        """Issue #406 reproducer: 02:xx the day before spring-forward must not crash."""
        tz = pytz.timezone("Australia/Sydney")
        start = tz.localize(datetime(2026, 10, 3, 2, 5))
        mock_ts_now.return_value = start.astimezone(UTC)

        dates = utils.get_forecast_dates(5, 1, tz)

        self.assertEqual(len(dates), 288)
        self.assertEqual(dates[0], "2026-10-03T02:05:00+10:00")
        self.assertEqual(dates[-1], "2026-10-04T03:00:00+11:00")

    @patch("emhass.utils._get_now")
    def test_get_forecast_dates_sydney_extension_resolves_from_original_start(self, mock_ts_now):
        """Extra forecast days must not carry a spring-gap shift into later days."""
        tz = pytz.timezone("Australia/Sydney")
        start = tz.localize(datetime(2026, 10, 3, 2, 5))
        mock_ts_now.return_value = start.astimezone(UTC)

        dates = utils.get_forecast_dates(5, 1, tz, timedelta_days=1)

        self.assertEqual(len(dates), 564)
        self.assertEqual(dates[0], "2026-10-03T02:05:00+10:00")
        self.assertEqual(dates[-1], "2026-10-05T02:00:00+11:00")

    @patch("emhass.utils._get_now")
    def test_get_forecast_dates_sydney_ambiguous_endpoint(self, mock_ts_now):
        """Fall-back target inside 02:xx uses the post-transition occurrence."""
        tz = pytz.timezone("Australia/Sydney")
        start = tz.localize(datetime(2027, 4, 3, 2, 5))
        mock_ts_now.return_value = start.astimezone(UTC)

        dates = utils.get_forecast_dates(5, 1, tz)

        self.assertEqual(len(dates), 300)
        self.assertEqual(dates[0], "2027-04-03T02:05:00+11:00")
        self.assertEqual(dates[-1], "2027-04-04T02:00:00+10:00")

    @patch("emhass.utils._get_now")
    def test_get_forecast_dates_casablanca_ambiguous_endpoint_negative_dst(self, mock_ts_now):
        """Negative-DST fall-back endpoint uses the later (+00:00) occurrence: a 25-hour window."""
        tz = pytz.timezone("Africa/Casablanca")
        start = tz.localize(datetime(2026, 2, 14, 2, 5))
        mock_ts_now.return_value = start.astimezone(UTC)

        dates = utils.get_forecast_dates(5, 1, tz)

        self.assertEqual(len(dates), 300)
        self.assertEqual(dates[0], "2026-02-14T02:05:00+01:00")
        self.assertEqual(dates[-1], "2026-02-15T02:00:00+00:00")

    def test_get_forecast_dates_host_tz_differs_from_config(self):
        """Issue #984: forecast dates must be correct when host clock is UTC but EMHASS tz differs.

        Simulates a UTC host by patching emhass.utils.datetime so both call forms
        (datetime.now() and datetime.now(tz)) behave as on a UTC host. The fix converts
        the aware UTC instant to the config tz (tz_convert) instead of localizing a naive
        wall clock (which mislabels UTC wall-clock time as local time).
        """

        class _FakeDT(datetime):
            """Subclass of datetime so isinstance checks in utils still work."""

            @classmethod
            def now(cls, tz=None):
                base = datetime(2026, 6, 15, 11, 17, 0)  # UTC wall clock
                if tz is None:
                    # Base-code path: old _get_now() calls datetime.now() with no tz.
                    # Kept so this same test runs (and fails) against the unfixed code.
                    return base
                return base.replace(tzinfo=UTC).astimezone(tz)

        brisbane = pytz.timezone("Australia/Brisbane")

        # --- host != config tz case (UTC host, Brisbane config) ---
        with patch("emhass.utils.datetime", _FakeDT):
            dates = utils.get_forecast_dates(5, 2, brisbane)
        # Correct local now: 11:17 UTC -> 21:17 AEST (+10); floored to 5min -> 21:15
        self.assertEqual(dates[0], "2026-06-15T21:15:00+10:00")

        # --- control: host clock == config tz (Brisbane host, Brisbane config) ---
        class _FakeDTLocal(datetime):
            """Simulates a Brisbane host: naive now() is 21:17 local; aware now() is consistent."""

            @classmethod
            def now(cls, tz=None):
                local_naive = datetime(2026, 6, 15, 21, 17, 0)
                if tz is None:
                    # Base-code path (datetime.now() with no tz); kept for base-safety.
                    return local_naive
                # Express the same instant tz-aware in the requested tz
                return brisbane.localize(local_naive).astimezone(tz)

        with patch("emhass.utils.datetime", _FakeDTLocal):
            dates_local = utils.get_forecast_dates(5, 2, brisbane)
        # Same correct local start expected
        self.assertEqual(dates_local[0], "2026-06-15T21:15:00+10:00")

    async def test_treat_runtimeparams_captures_the_request_start_once(self):
        """The first grid step is stored in passed_data so Forecast does not read the clock again."""
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        now = pd.Timestamp("2026-10-25T00:20:13Z").to_pydatetime()  # 02:20 CEST, repeated hour
        with patch("emhass.utils._get_now", return_value=now):
            params, retrieve_hass_conf, *_ = await utils.treat_runtimeparams(
                self.runtimeparams_json,
                self.params_json,
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                "naive-mpc-optim",
                logger,
                emhass_conf,
            )
            grid = utils.get_forecast_dates(
                retrieve_hass_conf["optimization_time_step"].total_seconds() / 60,
                1,
                retrieve_hass_conf["time_zone"],
                method_ts_round=retrieve_hass_conf["method_ts_round"],
            )
        start = orjson.loads(params)["passed_data"]["forecast_start"]
        self.assertEqual(pd.Timestamp(start), pd.Timestamp(grid[0]))
        self.assertEqual(pd.Timestamp(start).tz_convert("UTC").second, 0)

    async def test_dayahead_forwards_current_period_peak(self):
        """The capacity-tariff peak floor (current_period_peak) must reach
        passed_data in the DAYAHEAD path, not only MPC. The dayahead branch
        previously hardcoded it to None, silently dropping the floor so the
        solver minimised the absolute import peak (flat grid) instead of
        honouring the already-incurred billing-period peak."""
        runtimeparams = orjson.loads(self.runtimeparams_json)
        runtimeparams["current_period_peak"] = 3790
        rp_json = orjson.dumps(runtimeparams).decode("utf-8")
        for set_type in ("dayahead-optim", "naive-mpc-optim"):
            rhc, oc, pc = utils.get_yaml_parse(self.params_json, logger)
            params, *_ = await utils.treat_runtimeparams(
                rp_json, self.params_json, rhc, oc, pc, set_type, logger, emhass_conf
            )
            params = orjson.loads(params)
            self.assertEqual(
                params["passed_data"]["current_period_peak"],
                3790,
                f"current_period_peak dropped in {set_type}",
            )

    async def test_treat_runtimeparams(self):
        # Test dayahead runtime params
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        set_type = "dayahead-optim"
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            self.runtimeparams_json,
            self.params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        self.assertIsInstance(params, str)
        params = orjson.loads(params)
        self.assertIsInstance(params["passed_data"]["pv_power_forecast"], list)
        self.assertIsInstance(params["passed_data"]["load_power_forecast"], list)
        self.assertIsInstance(params["passed_data"]["load_cost_forecast"], list)
        self.assertIsInstance(params["passed_data"]["prod_price_forecast"], list)
        self.assertEqual(optim_conf["weather_forecast_method"], "list")
        self.assertEqual(optim_conf["load_forecast_method"], "list")
        self.assertEqual(optim_conf["load_cost_forecast_method"], "list")
        self.assertEqual(optim_conf["production_price_forecast_method"], "list")
        # Test naive MPC runtime params
        set_type = "naive-mpc-optim"
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            self.runtimeparams_json,
            self.params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        self.assertIsInstance(params, str)
        params = orjson.loads(params)
        self.assertEqual(params["passed_data"]["prediction_horizon"], 10)
        self.assertEqual(
            params["passed_data"]["soc_init"], plant_conf["battery_target_state_of_charge"]
        )
        self.assertEqual(
            params["passed_data"]["soc_final"], plant_conf["battery_target_state_of_charge"]
        )
        self.assertEqual(
            params["optim_conf"]["operating_hours_of_each_deferrable_load"],
            optim_conf["operating_hours_of_each_deferrable_load"],
        )
        # Test passing optimization and plant configuration parameters at runtime
        runtimeparams = orjson.loads(self.runtimeparams_json)
        runtimeparams.update({"number_of_deferrable_loads": 3})
        runtimeparams.update({"nominal_power_of_deferrable_loads": [3000.0, 750.0, 2500.0]})
        runtimeparams.update({"operating_hours_of_each_deferrable_load": [5, 8, 10]})
        runtimeparams.update({"treat_deferrable_load_as_semi_cont": [True, True, True]})
        runtimeparams.update({"set_deferrable_load_single_constant": [False, False, False]})
        runtimeparams.update({"weight_battery_discharge": 2.0})
        runtimeparams.update({"weight_battery_charge": 2.0})
        runtimeparams.update({"solcast_api_key": "yoursecretsolcastapikey"})
        runtimeparams.update({"solcast_rooftop_id": "yourrooftopid"})
        runtimeparams.update({"solar_forecast_kwp": 5.0})
        runtimeparams.update({"battery_target_state_of_charge": 0.4})
        runtimeparams.update({"publish_prefix": "emhass_"})
        runtimeparams.update({"custom_pv_forecast_id": "my_custom_pv_forecast_id"})
        runtimeparams.update({"custom_load_forecast_id": "my_custom_load_forecast_id"})
        runtimeparams.update({"custom_batt_forecast_id": "my_custom_batt_forecast_id"})
        runtimeparams.update({"custom_batt_soc_forecast_id": "my_custom_batt_soc_forecast_id"})
        runtimeparams.update({"custom_grid_forecast_id": "my_custom_grid_forecast_id"})
        runtimeparams.update({"custom_cost_fun_id": "my_custom_cost_fun_id"})
        runtimeparams.update({"custom_optim_status_id": "my_custom_optim_status_id"})
        runtimeparams.update({"custom_unit_load_cost_id": "my_custom_unit_load_cost_id"})
        runtimeparams.update({"custom_unit_prod_price_id": "my_custom_unit_prod_price_id"})
        runtimeparams.update({"custom_deferrable_forecast_id": "my_custom_deferrable_forecast_id"})
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        set_type = "dayahead-optim"
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            runtimeparams,
            self.params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        self.assertIsInstance(params, str)
        params = orjson.loads(params)
        self.assertIsInstance(params["passed_data"]["pv_power_forecast"], list)
        self.assertIsInstance(params["passed_data"]["load_power_forecast"], list)
        self.assertIsInstance(params["passed_data"]["load_cost_forecast"], list)
        self.assertIsInstance(params["passed_data"]["prod_price_forecast"], list)
        self.assertEqual(optim_conf["number_of_deferrable_loads"], 3)
        self.assertEqual(optim_conf["nominal_power_of_deferrable_loads"], [3000.0, 750.0, 2500.0])
        self.assertEqual(optim_conf["operating_hours_of_each_deferrable_load"], [5, 8, 10])
        self.assertEqual(optim_conf["treat_deferrable_load_as_semi_cont"], [True, True, True])
        self.assertEqual(optim_conf["set_deferrable_load_single_constant"], [False, False, False])
        self.assertEqual(optim_conf["weight_battery_discharge"], 2.0)
        self.assertEqual(optim_conf["weight_battery_charge"], 2.0)
        self.assertEqual(retrieve_hass_conf["solcast_api_key"], "yoursecretsolcastapikey")
        self.assertEqual(retrieve_hass_conf["solcast_rooftop_id"], "yourrooftopid")
        self.assertEqual(retrieve_hass_conf["solar_forecast_kwp"], 5.0)
        self.assertEqual(plant_conf["battery_target_state_of_charge"], 0.4)
        self.assertEqual(params["passed_data"]["publish_prefix"], "emhass_")
        self.assertEqual(params["passed_data"]["custom_pv_forecast_id"], "my_custom_pv_forecast_id")
        self.assertEqual(
            params["passed_data"]["custom_load_forecast_id"], "my_custom_load_forecast_id"
        )
        self.assertEqual(
            params["passed_data"]["custom_batt_forecast_id"], "my_custom_batt_forecast_id"
        )
        self.assertEqual(
            params["passed_data"]["custom_batt_soc_forecast_id"], "my_custom_batt_soc_forecast_id"
        )
        self.assertEqual(
            params["passed_data"]["custom_grid_forecast_id"], "my_custom_grid_forecast_id"
        )
        self.assertEqual(params["passed_data"]["custom_cost_fun_id"], "my_custom_cost_fun_id")
        self.assertEqual(
            params["passed_data"]["custom_optim_status_id"], "my_custom_optim_status_id"
        )
        self.assertEqual(
            params["passed_data"]["custom_unit_load_cost_id"], "my_custom_unit_load_cost_id"
        )
        self.assertEqual(
            params["passed_data"]["custom_unit_prod_price_id"], "my_custom_unit_prod_price_id"
        )
        self.assertEqual(
            params["passed_data"]["custom_deferrable_forecast_id"],
            "my_custom_deferrable_forecast_id",
        )

    async def test_treat_runtimeparams_forecast_calibration_day_windows(self):
        """The forecast-calibration day windows are runtime-overridable passed_data
        keys: valid values land as ints, a non-integer is dropped (not fatal), and
        omitting them leaves them absent so the action uses its defaults."""
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        runtimeparams = orjson.loads(self.runtimeparams_json)
        runtimeparams.update(
            {
                "calibration_days_to_retrieve": "120",  # string int -> cast
                "calibration_test_days": 21,
                "calibration_val_days": "not-a-number",  # invalid -> ignored
            }
        )
        (params, _, _, _) = await utils.treat_runtimeparams(
            runtimeparams,
            self.params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "forecast-calibration",
            logger,
            emhass_conf,
        )
        passed = orjson.loads(params)["passed_data"]
        self.assertEqual(passed["calibration_days_to_retrieve"], 120)
        self.assertIsInstance(passed["calibration_days_to_retrieve"], int)
        self.assertEqual(passed["calibration_test_days"], 21)
        # invalid value is skipped, never raised, and the config GUI is untouched
        self.assertNotIn("calibration_val_days", passed)

    async def test_treat_runtimeparams_forecast_calibration_defaults_absent(self):
        """With no calibration keys passed, none appear in passed_data, so the
        action falls back to its 90 / 14 / 14 defaults (true no-op)."""
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        (params, _, _, _) = await utils.treat_runtimeparams(
            orjson.loads(self.runtimeparams_json),
            self.params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "forecast-calibration",
            logger,
            emhass_conf,
        )
        passed = orjson.loads(params)["passed_data"]
        for key in (
            "calibration_days_to_retrieve",
            "calibration_test_days",
            "calibration_val_days",
        ):
            self.assertNotIn(key, passed)

    async def test_treat_runtimeparams_var_model_follows_custom_load_sensor(self):
        """Regression for issue #1208.

        config_defaults.json always supplies var_model, and the GUI save rewrites the stock
        value, so a custom sensor_power_load_no_var_loads must still be the forecaster input
        unless the user set a different var_model on purpose.
        """
        stock = "sensor.power_load_no_var_loads"
        load = "sensor.house_load"
        other = "sensor.other_model_input"
        cases = {
            "no var_model in config.json": ({"sensor_power_load_no_var_loads": load}, {}, load),
            "stock var_model left by GUI save": (
                {"sensor_power_load_no_var_loads": load, "var_model": stock},
                {},
                load,
            ),
            "deliberate var_model kept": (
                {"sensor_power_load_no_var_loads": load, "var_model": other},
                {},
                other,
            ),
            "runtime var_model wins": (
                {"sensor_power_load_no_var_loads": load},
                {"var_model": other},
                other,
            ),
            "stock load sensor unchanged": ({}, {}, stock),
        }
        with tempfile.TemporaryDirectory() as tmp:
            for label, (config_json, runtime, expected) in cases.items():
                with self.subTest(case=label):
                    conf = {**emhass_conf, "config_path": pathlib.Path(tmp) / "config.json"}
                    conf["config_path"].write_text(orjson.dumps(config_json).decode("utf-8"))
                    config = await utils.build_config(
                        conf, logger, str(conf["defaults_path"]), str(conf["config_path"])
                    )
                    params = await utils.build_params(conf, {}, config, logger)
                    params_json = orjson.dumps(params).decode("utf-8")
                    retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(
                        params_json, logger
                    )
                    out, _, _, _ = await utils.treat_runtimeparams(
                        orjson.dumps(runtime).decode("utf-8"),
                        params_json,
                        retrieve_hass_conf,
                        optim_conf,
                        plant_conf,
                        "forecast-model-fit",
                        logger,
                        conf,
                    )
                    self.assertEqual(orjson.loads(out)["passed_data"]["var_model"], expected)

    @patch("emhass.utils._get_now")
    async def test_treat_runtimeparams_dict_forecast_holds_last_value(self, mock_now):
        """Regression for issue #1003.

        A dict forecast (load_cost_forecast / prod_price_forecast) must hold each
        value until the next provided point (step semantics). A point defined
        BEFORE the forecast horizon start must anchor the leading slots; it must
        not be discarded so that the trailing back-fill paints those slots with
        the NEXT value. Before the fix, reindex(method="nearest") dropped the
        pre-horizon anchor and the bfill filled the leading slots with the next
        value, so the load price before the first in-horizon point read 0 and the
        production price before its first point read the later peak value.
        """
        params = await TestUtils.get_test_params()
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(
            orjson.dumps(params).decode("utf-8"), logger
        )
        time_zone = retrieve_hass_conf["time_zone"]

        # Pin "now" to 09:00 local so the 30 min forecast grid starts there.
        mock_local = pd.Timestamp("2026-06-26T09:00:00", tz=time_zone)
        mock_now.return_value = mock_local.tz_convert(UTC)

        def iso(hour, minute=0):
            return pd.Timestamp(f"2026-06-26T{hour:02d}:{minute:02d}:00", tz=time_zone).isoformat()

        horizon = 12  # 12 x 30 min = 09:00 .. 14:30
        runtimeparams = {
            "prediction_horizon": horizon,
            # First point (08:00) is one hour before the horizon start (09:00).
            "load_cost_forecast": {iso(8): 0.308, iso(11): 0.0, iso(14): 0.308},
            "prod_price_forecast": {iso(8): 0.0, iso(13): 0.1, iso(21): 0.0},
        }
        set_type = "naive-mpc-optim"
        params_out, _, _, _ = await utils.treat_runtimeparams(
            runtimeparams,
            orjson.dumps(params).decode("utf-8"),
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        passed = orjson.loads(params_out)["passed_data"]
        load_cost = passed["load_cost_forecast"]
        prod_price = passed["prod_price_forecast"]

        self.assertEqual(len(load_cost), horizon)
        self.assertEqual(len(prod_price), horizon)

        # Leading slots hold the pre-horizon anchor (the bug back-filled the next
        # value here: load_cost[0] -> 0.0 and prod_price[0] -> 0.1).
        self.assertAlmostEqual(load_cost[0], 0.308)
        self.assertAlmostEqual(prod_price[0], 0.0)

        # Full step profile across the horizon.
        # load_cost: 0.308 until 11:00 (idx 4), 0.0 until 14:00 (idx 10), then 0.308.
        for idx in range(0, 4):
            self.assertAlmostEqual(load_cost[idx], 0.308)
        for idx in range(4, 10):
            self.assertAlmostEqual(load_cost[idx], 0.0)
        for idx in range(10, 12):
            self.assertAlmostEqual(load_cost[idx], 0.308)
        # prod_price: 0.0 until 13:00 (idx 8), then 0.1 to the end of the horizon.
        for idx in range(0, 8):
            self.assertAlmostEqual(prod_price[idx], 0.0)
        for idx in range(8, 12):
            self.assertAlmostEqual(prod_price[idx], 0.1)

    async def test_treat_runtimeparams_failed(self):
        # Test treatment of nan values
        params = await TestUtils.get_test_params()
        runtimeparams = {
            "pv_power_forecast": [1, 2, 3, 4, 5, "nan", 7, 8, 9, 10],
            "load_power_forecast": [1, 2, "nan", 4, 5, 6, 7, 8, 9, 10],
            "load_cost_forecast": [1, 2, 3, 4, 5, 6, 7, 8, "nan", 10],
            "prod_price_forecast": [1, 2, 3, 4, "nan", 6, 7, 8, 9, 10],
        }
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params, logger)
        set_type = "dayahead-optim"
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            runtimeparams,
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )

        self.assertGreater(
            len([x for x in runtimeparams["pv_power_forecast"] if not str(x).isdigit()]), 0
        )
        self.assertGreater(
            len([x for x in runtimeparams["load_power_forecast"] if not str(x).isdigit()]), 0
        )
        self.assertGreater(
            len([x for x in runtimeparams["load_cost_forecast"] if not str(x).isdigit()]), 0
        )
        self.assertGreater(
            len([x for x in runtimeparams["prod_price_forecast"] if not str(x).isdigit()]), 0
        )
        # Test list embedded into a string
        params = await TestUtils.get_test_params()
        runtimeparams = {
            "pv_power_forecast": "[1,2,3,4,5,6,7,8,9,10]",
            "load_power_forecast": "[1,2,3,4,5,6,7,8,9,10]",
            "load_cost_forecast": "[1,2,3,4,5,6,7,8,9,10]",
            "prod_price_forecast": "[1,2,3,4,5,6,7,8,9,10]",
        }
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params, logger)
        set_type = "dayahead-optim"
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            runtimeparams,
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        self.assertIsInstance(runtimeparams["pv_power_forecast"], list)
        self.assertIsInstance(runtimeparams["load_power_forecast"], list)
        self.assertIsInstance(runtimeparams["load_cost_forecast"], list)
        self.assertIsInstance(runtimeparams["prod_price_forecast"], list)
        treated = orjson.loads(params)
        self.assertEqual(
            treated["passed_data"]["pv_power_forecast"], runtimeparams["pv_power_forecast"]
        )
        self.assertEqual(
            treated["passed_data"]["load_power_forecast"], runtimeparams["load_power_forecast"]
        )
        self.assertEqual(
            treated["passed_data"]["load_cost_forecast"], runtimeparams["load_cost_forecast"]
        )
        self.assertEqual(
            treated["passed_data"]["prod_price_forecast"], runtimeparams["prod_price_forecast"]
        )
        # Test string of numbers
        params = await TestUtils.get_test_params()
        runtimeparams = {
            "pv_power_forecast": "1,2,3,4,5,6,7,8,9,10",
            "load_power_forecast": "1,2,3,4,5,6,7,8,9,10",
            "load_cost_forecast": "1,2,3,4,5,6,7,8,9,10",
            "prod_price_forecast": "1,2,3,4,5,6,7,8,9,10",
        }
        params["passed_data"] = runtimeparams
        params["optim_conf"]["weather_forecast_method"] = "list"
        params["optim_conf"]["load_forecast_method"] = "list"
        params["optim_conf"]["load_cost_forecast_method"] = "list"
        params["optim_conf"]["production_price_forecast_method"] = "list"
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params, logger)
        set_type = "dayahead-optim"
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            runtimeparams,
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        self.assertIsInstance(runtimeparams["pv_power_forecast"], str)
        self.assertIsInstance(runtimeparams["load_power_forecast"], str)
        self.assertIsInstance(runtimeparams["load_cost_forecast"], str)
        self.assertIsInstance(runtimeparams["prod_price_forecast"], str)

    async def test_update_params_with_ha_config(self):
        # Test dayahead runtime params
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        set_type = "dayahead-optim"
        (
            params,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
        ) = await utils.treat_runtimeparams(
            self.runtimeparams_json,
            self.params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        ha_config = {"currency": "USD", "unit_system": {"temperature": "°F"}}
        params_with_ha_config_json = utils.update_params_with_ha_config(
            params,
            ha_config,
        )
        params_with_ha_config = orjson.loads(params_with_ha_config_json)
        self.assertEqual(
            params_with_ha_config["passed_data"]["custom_cost_fun_id"]["unit_of_measurement"], "$"
        )
        self.assertEqual(
            params_with_ha_config["passed_data"]["custom_unit_load_cost_id"]["unit_of_measurement"],
            "$/kWh",
        )
        self.assertEqual(
            params_with_ha_config["passed_data"]["custom_unit_prod_price_id"][
                "unit_of_measurement"
            ],
            "$/kWh",
        )

    async def test_update_params_with_ha_config_special_case(self):
        # Test special passed runtime params
        runtimeparams = {
            "prediction_horizon": 28,
            "pv_power_forecast": [
                523,
                873,
                1059,
                1195,
                1291,
                1352,
                1366,
                1327,
                1254,
                1150,
                1004,
                813,
                589,
                372,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                153,
                228,
                301,
                363,
                407,
                438,
                456,
                458,
                443,
                417,
                381,
                332,
                269,
                195,
                123,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            "num_def_loads": 2,
            "P_deferrable_nom": [0, 0],
            "def_total_hours": [0, 0],
            "treat_def_as_semi_cont": [1, 1],
            "set_def_constant": [1, 1],
            "def_start_timestep": [0, 0],
            "def_end_timestep": [0, 0],
            "soc_init": 0.64,
            "soc_final": 0.9,
            "load_cost_forecast": [
                0.2751,
                0.2751,
                0.2729,
                0.2729,
                0.2748,
                0.2748,
                0.2746,
                0.2746,
                0.2815,
                0.2815,
                0.2841,
                0.2841,
                0.282,
                0.282,
                0.288,
                0.288,
                0.29,
                0.29,
                0.2841,
                0.2841,
                0.2747,
                0.2747,
                0.2677,
                0.2677,
                0.2628,
                0.2628,
                0.2532,
                0.2532,
            ],
            "prod_price_forecast": [
                0.1213,
                0.1213,
                0.1192,
                0.1192,
                0.121,
                0.121,
                0.1208,
                0.1208,
                0.1274,
                0.1274,
                0.1298,
                0.1298,
                0.1278,
                0.1278,
                0.1335,
                0.1335,
                0.1353,
                0.1353,
                0.1298,
                0.1298,
                0.1209,
                0.1209,
                0.1143,
                0.1143,
                0.1097,
                0.1097,
                0.1007,
                0.1007,
            ],
            "alpha": 1,
            "beta": 0,
            "load_power_forecast": [
                399,
                300,
                400,
                600,
                300,
                200,
                200,
                200,
                200,
                300,
                300,
                200,
                400,
                200,
                200,
                400,
                400,
                400,
                300,
                300,
                300,
                600,
                800,
                500,
                400,
                400,
                500,
                500,
                2400,
                2300,
                2400,
                2400,
                2300,
                2400,
                2400,
                2400,
                2300,
                2400,
                2400,
                200,
                200,
                300,
                300,
                300,
                300,
                300,
                300,
                300,
            ],
        }
        params_ = orjson.loads(self.params_json)
        params_["passed_data"].update(runtimeparams)

        runtimeparams_json = orjson.dumps(runtimeparams).decode()
        params_json = orjson.dumps(params_).decode()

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
        ha_config = {"currency": "USD"}
        params_with_ha_config_json = utils.update_params_with_ha_config(
            params,
            ha_config,
        )
        params_with_ha_config = orjson.loads(params_with_ha_config_json)
        self.assertEqual(
            params_with_ha_config["passed_data"]["custom_cost_fun_id"]["unit_of_measurement"], "$"
        )
        self.assertEqual(
            params_with_ha_config["passed_data"]["custom_unit_load_cost_id"]["unit_of_measurement"],
            "$/kWh",
        )
        self.assertEqual(
            params_with_ha_config["passed_data"]["custom_unit_prod_price_id"][
                "unit_of_measurement"
            ],
            "$/kWh",
        )
        # Test with 0 deferrable loads
        runtimeparams = {
            "prediction_horizon": 28,
            "pv_power_forecast": [
                523,
                873,
                1059,
                1195,
                1291,
                1352,
                1366,
                1327,
                1254,
                1150,
                1004,
                813,
                589,
                372,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                153,
                228,
                301,
                363,
                407,
                438,
                456,
                458,
                443,
                417,
                381,
                332,
                269,
                195,
                123,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            "num_def_loads": 0,
            "def_start_timestep": [0, 0],
            "def_end_timestep": [0, 0],
            "soc_init": 0.64,
            "soc_final": 0.9,
            "load_cost_forecast": [
                0.2751,
                0.2751,
                0.2729,
                0.2729,
                0.2748,
                0.2748,
                0.2746,
                0.2746,
                0.2815,
                0.2815,
                0.2841,
                0.2841,
                0.282,
                0.282,
                0.288,
                0.288,
                0.29,
                0.29,
                0.2841,
                0.2841,
                0.2747,
                0.2747,
                0.2677,
                0.2677,
                0.2628,
                0.2628,
                0.2532,
                0.2532,
            ],
            "prod_price_forecast": [
                0.1213,
                0.1213,
                0.1192,
                0.1192,
                0.121,
                0.121,
                0.1208,
                0.1208,
                0.1274,
                0.1274,
                0.1298,
                0.1298,
                0.1278,
                0.1278,
                0.1335,
                0.1335,
                0.1353,
                0.1353,
                0.1298,
                0.1298,
                0.1209,
                0.1209,
                0.1143,
                0.1143,
                0.1097,
                0.1097,
                0.1007,
                0.1007,
            ],
            "alpha": 1,
            "beta": 0,
            "load_power_forecast": [
                399,
                300,
                400,
                600,
                300,
                200,
                200,
                200,
                200,
                300,
                300,
                200,
                400,
                200,
                200,
                400,
                400,
                400,
                300,
                300,
                300,
                600,
                800,
                500,
                400,
                400,
                500,
                500,
                2400,
                2300,
                2400,
                2400,
                2300,
                2400,
                2400,
                2400,
                2300,
                2400,
                2400,
                200,
                200,
                300,
                300,
                300,
                300,
                300,
                300,
                300,
            ],
        }
        params_ = orjson.loads(self.params_json)
        params_["passed_data"].update(runtimeparams)
        runtimeparams_json = orjson.dumps(runtimeparams).decode()
        params_json = orjson.dumps(params_).decode()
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
        ha_config = {"currency": "USD"}
        params_with_ha_config_json = utils.update_params_with_ha_config(
            params,
            ha_config,
        )
        params_with_ha_config = orjson.loads(params_with_ha_config_json)
        self.assertEqual(
            params_with_ha_config["passed_data"]["custom_cost_fun_id"]["unit_of_measurement"], "$"
        )
        self.assertEqual(
            params_with_ha_config["passed_data"]["custom_unit_load_cost_id"]["unit_of_measurement"],
            "$/kWh",
        )
        self.assertEqual(
            params_with_ha_config["passed_data"]["custom_unit_prod_price_id"][
                "unit_of_measurement"
            ],
            "$/kWh",
        )

    async def test_build_secrets(self):
        # build_secrets prefers EMHASS_URL, SUPERVISOR_TOKEN and TIME_ZONE from the environment over
        # the files under test; a developer's own values must not change the expected defaults.
        environ = self.enterContext(patch.dict(os.environ))
        for name in ("EMHASS_URL", "EMHASS_KEY", "SUPERVISOR_TOKEN", "TIME_ZONE"):
            environ.pop(name, None)
        # Test the build_secrets defaults from get_test_params()
        params = await TestUtils.get_test_params()
        expected_keys = [
            "retrieve_hass_conf",
            "params_secrets",
            "optim_conf",
            "plant_conf",
            "passed_data",
        ]
        for key in expected_keys:
            self.assertIn(key, params.keys())
        self.assertEqual(params["retrieve_hass_conf"]["time_zone"], "Europe/Paris")
        self.assertEqual(
            params["retrieve_hass_conf"]["hass_url"], "https://homeassistant.invalid:8123/"
        )
        self.assertEqual(params["retrieve_hass_conf"]["long_lived_token"], "thatverylongtokenhere")
        # Test Secrets from options.json
        params = {}
        secrets = {}
        _, secrets = await utils.build_secrets(
            emhass_conf,
            logger,
            options_path=emhass_conf["options_path"],
            secrets_path="",
            no_response=True,
        )
        params = await utils.build_params(emhass_conf, secrets, {}, logger)
        for key in expected_keys:
            self.assertIn(key, params.keys())
        self.assertEqual(params["retrieve_hass_conf"]["time_zone"], "Europe/Paris")
        self.assertEqual(
            params["retrieve_hass_conf"]["hass_url"], "https://homeassistant.invalid:8123/"
        )
        self.assertEqual(params["retrieve_hass_conf"]["long_lived_token"], "thatverylongtokenhere")
        # Test Secrets from secrets_emhass(example).yaml
        params = {}
        secrets = {}
        _, secrets = await utils.build_secrets(
            emhass_conf, logger, secrets_path=emhass_conf["secrets_path"]
        )
        params = await utils.build_params(emhass_conf, secrets, {}, logger)
        for key in expected_keys:
            self.assertIn(key, params.keys())
        self.assertEqual(params["retrieve_hass_conf"]["time_zone"], "Europe/Paris")
        self.assertEqual(
            params["retrieve_hass_conf"]["hass_url"], "https://homeassistant.invalid:8123/"
        )
        self.assertEqual(params["retrieve_hass_conf"]["long_lived_token"], "thatverylongtokenhere")
        # Test Secrets from arguments (command_line cli)
        params = {}
        secrets = {}
        _, secrets = await utils.build_secrets(
            emhass_conf, logger, {"url": "test.url", "key": "test.key"}, secrets_path=""
        )
        logger.debug("Obtaining long_lived_token from passed argument")
        params = await utils.build_params(emhass_conf, secrets, {}, logger)
        for key in expected_keys:
            self.assertIn(key, params.keys())
        self.assertEqual(params["retrieve_hass_conf"]["time_zone"], "Europe/Paris")
        self.assertEqual(params["retrieve_hass_conf"]["hass_url"], "test.url")
        self.assertEqual(params["retrieve_hass_conf"]["long_lived_token"], "test.key")

    async def test_build_secrets_emhass_key_env(self):
        environ = self.enterContext(patch.dict(os.environ))
        environ.pop("SUPERVISOR_TOKEN", None)
        environ["EMHASS_URL"] = "http://homeassistant.local:8123/"
        environ["EMHASS_KEY"] = "env.key"
        _, secrets = await utils.build_secrets(
            emhass_conf, logger, secrets_path="", no_response=True
        )
        self.assertEqual(secrets["hass_url"], "http://homeassistant.local:8123/")
        self.assertEqual(secrets["long_lived_token"], "env.key")
        environ["SUPERVISOR_TOKEN"] = "supervisor.token"
        _, secrets = await utils.build_secrets(
            emhass_conf, logger, secrets_path="", no_response=True
        )
        self.assertEqual(secrets["long_lived_token"], "env.key")
        environ["EMHASS_KEY"] = ""
        # An empty EMHASS_KEY falls back to the Supervisor token, but only for the
        # Supervisor URL; for another host the token is dropped, not sent.
        with self.assertLogs(logger, level="ERROR") as logs:
            _, secrets = await utils.build_secrets(
                emhass_conf, logger, secrets_path="", no_response=True
            )
        self.assertEqual(secrets["long_lived_token"], "")
        self.assertTrue(any("Supervisor token" in line for line in logs.output))
        environ["EMHASS_URL"] = "http://supervisor/core/api"
        _, secrets = await utils.build_secrets(
            emhass_conf, logger, secrets_path="", no_response=True
        )
        self.assertEqual(secrets["long_lived_token"], "supervisor.token")

    async def test_build_secrets_emhass_key_beats_supervisor(self):
        environ = self.enterContext(patch.dict(os.environ))
        # With no URL at all the example URL counts as unset and the Supervisor is used
        # (tests/test_placeholder_hass_url.py), so give EMHASS_KEY a URL here.
        environ["EMHASS_URL"] = "http://homeassistant.local:8123/"
        environ["EMHASS_KEY"] = "env.key"
        environ["SUPERVISOR_TOKEN"] = "supervisor.token"
        with patch("aiohttp.ClientSession") as session:
            _, secrets = await utils.build_secrets(
                emhass_conf,
                logger,
                options_path=emhass_conf["options_path"],
                secrets_path="",
                no_response=False,
            )
        session.assert_not_called()
        self.assertEqual(secrets["long_lived_token"], "env.key")

    async def test_build_secrets_emhass_key_keeps_options_url(self):
        environ = self.enterContext(patch.dict(os.environ))
        environ.pop("EMHASS_URL", None)
        environ["EMHASS_KEY"] = "env.key"
        environ["SUPERVISOR_TOKEN"] = "supervisor.token"
        with tempfile.TemporaryDirectory() as tmp:
            options_path = pathlib.Path(tmp) / "options.json"
            options_path.write_text(json.dumps({"hass_url": "http://options.local:8123/"}))
            with patch("aiohttp.ClientSession") as session:
                _, secrets = await utils.build_secrets(
                    emhass_conf,
                    logger,
                    options_path=str(options_path),
                    secrets_path="",
                    no_response=False,
                )
        session.assert_not_called()
        self.assertEqual(secrets["long_lived_token"], "env.key")
        self.assertEqual(secrets["hass_url"], "http://options.local:8123/")

    async def test_build_secrets_participant_tokens_from_options(self):
        """The add-on's Configuration page: participant_token, and each remote
        solver's token under its name, from options.json - a name a
        token_secret may not take is skipped, with nothing of it logged."""
        options = {
            "participant_token": "participant-token-0123456789",
            "remote_solver_tokens": [
                {"name": "garage_token", "token": "garage-token-0123456789"},
                {"name": "long_lived_token", "token": "s3cret-not-taken"},
                {"name": "Bad Name", "token": "s3cret-bad-name"},
                {"name": "shed_token"},
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            options_path = pathlib.Path(tmp) / "options.json"
            options_path.write_text(json.dumps(options))
            with self.assertLogs(logger, level="WARNING") as logs:
                _, secrets = await utils.build_secrets(
                    emhass_conf,
                    logger,
                    options_path=str(options_path),
                    secrets_path="",
                    no_response=True,
                )
        self.assertEqual(secrets["participant_token"], "participant-token-0123456789")
        self.assertEqual(secrets["garage_token"], "garage-token-0123456789")
        self.assertNotEqual(secrets.get("long_lived_token"), "s3cret-not-taken")
        self.assertNotIn("shed_token", secrets)
        warned = "\n".join(logs.output)
        self.assertIn("entry 2", warned)
        self.assertIn("entry 3", warned)
        self.assertIn("entry 4", warned)
        self.assertNotIn("s3cret", warned)
        self.assertNotIn("Bad Name", warned)
        # the remote's token reaches the coordinator through its token_secret
        site = [
            {"id": "grid"},
            {
                "id": "garage",
                "parent": "grid",
                "solver": {"url": "https://garage.lan/participant", "token_secret": "garage_token"},
            },
        ]
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        params = await utils.build_params(emhass_conf, secrets, config, logger)
        self.assertEqual(
            params["retrieve_hass_conf"]["remote_tokens"],
            {"garage_token": "garage-token-0123456789"},
        )

    async def test_an_api_token_in_options_is_never_sent_as_a_remotes_token(self):
        """The command line does not load api_auth: an emhass_api_token set
        only in options.json is still never sent as a remote's token, and is
        kept out of the secrets."""
        self.enterContext(patch.object(utils, "_own_api_tokens", set()))
        self.enterContext(patch("emhass.api_auth.current_token", return_value=None))
        options = {
            "emhass_api_token": "the-api-token-0123456789",
            "remote_solver_tokens": [{"name": "garage_token", "token": "the-api-token-0123456789"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            options_path = pathlib.Path(tmp) / "options.json"
            options_path.write_text(json.dumps(options))
            _, secrets = await utils.build_secrets(
                emhass_conf,
                logger,
                options_path=str(options_path),
                secrets_path="",
                no_response=True,
            )
        self.assertNotIn("emhass_api_token", secrets)
        site = [
            {"id": "grid"},
            {
                "id": "garage",
                "parent": "grid",
                "solver": {"url": "https://garage.lan/participant", "token_secret": "garage_token"},
            },
        ]
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        params = await utils.build_params(emhass_conf, secrets, config, logger)
        self.assertNotIn("remote_tokens", params["retrieve_hass_conf"])

    async def test_build_secrets_without_participant_options_changes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            options_path = pathlib.Path(tmp) / "options.json"
            options_path.write_text(json.dumps({"remote_solver_tokens": "not a list"}))
            with self.assertLogs(logger, level="WARNING") as logs:
                _, secrets = await utils.build_secrets(
                    emhass_conf,
                    logger,
                    options_path=str(options_path),
                    secrets_path="",
                    no_response=True,
                )
        self.assertNotIn("participant_token", secrets)
        self.assertIn("not a list", "\n".join(logs.output))

    def test_get_injection_dict_with_thermal(self):
        # Add thermal columns to dummy df
        self.df["predicted_temp_heater1"] = 21.0
        self.df["target_temp_heater1"] = 22.0
        # Run function
        injection_dict = utils.get_injection_dict(self.df.copy())
        # Verify Keys
        self.assertIn("figure_0", injection_dict, "Powers plot missing")
        self.assertIn("figure_thermal", injection_dict, "Thermal plot missing")
        self.assertIn("figure_2", injection_dict, "Cost plot missing")
        # Verify Content
        self.assertIn("Thermal loads temperature schedule", injection_dict["figure_thermal"])
        self.assertIn("Temperature (&deg;C)", injection_dict["figure_thermal"])

    def test_get_injection_dict_without_thermal(self):
        # Ensure no thermal columns
        cols = [c for c in self.df.columns if "heater" not in c]
        df_clean = self.df[cols].copy()
        # Run function
        injection_dict = utils.get_injection_dict(df_clean)
        # Verify Thermal is NOT present
        self.assertNotIn("figure_thermal", injection_dict)
        self.assertIn("figure_0", injection_dict)

    def test_get_injection_dict_single_battery_soc(self):
        # One battery: the bare SOC_opt column gives the SOC plot, as before
        df = self.df.copy()
        df["SOC_opt"] = 0.5
        injection_dict = utils.get_injection_dict(df)
        self.assertIn("figure_1", injection_dict, "SOC plot missing")
        self.assertIn("SOC_opt", injection_dict["figure_1"])

    def test_get_injection_dict_multi_battery_soc(self):
        # number_of_batteries > 1 (#610): the result frame carries SOC_opt_<k> per battery
        # and no bare SOC_opt; the SOC plot must still appear, with one trace per battery
        df = self.df.copy()
        df["SOC_opt_0"] = 0.5
        df["SOC_opt_1"] = 0.7
        injection_dict = utils.get_injection_dict(df)
        self.assertIn("figure_1", injection_dict, "SOC plot missing with per-battery columns")
        self.assertIn("SOC_opt_0", injection_dict["figure_1"])
        self.assertIn("SOC_opt_1", injection_dict["figure_1"])

    def test_get_injection_dict_no_soc_columns(self):
        # No battery: no SOC plot, and a column that merely starts with SOC_opt_ but is not a
        # per-battery index is not mistaken for one
        df = self.df.copy()
        df["SOC_opt_target"] = 0.6
        injection_dict = utils.get_injection_dict(df)
        self.assertNotIn("figure_1", injection_dict)
        self.assertIn("figure_0", injection_dict)

    def test_get_injection_dict_multi_battery_soc_traces_get_distinct_colours(self):
        # The SOC palette is sized to the SOC traces, not to the power columns, so two
        # batteries do not both land on the first two near-identical samples of the ramp
        df = self.df.copy()
        df["SOC_opt_0"] = 0.5
        df["SOC_opt_1"] = 0.7
        html = utils.get_injection_dict(df)["figure_1"]
        # A two-point sample of the jet scale spans both ends of the ramp
        self.assertIn("rgb(0, 0, 131)", html)
        self.assertIn("rgb(128, 0, 0)", html)

    def test_get_injection_dict_nan_in_power_columns(self):
        # Issue #1119: results containing missing/NaN values in power columns
        # must serialize safely without IntCastingNaNError
        df = self.df.copy()
        df.loc[df.index[0], "P_PV"] = float("nan")
        df.loc[df.index[1], "P_Load"] = float("nan")
        injection_dict = utils.get_injection_dict(df)
        self.assertIn("figure_0", injection_dict)
        self.assertIn("table1", injection_dict)
        if "optim_status" in self.df.columns:
            self.assertIn("optim_status", df.columns)

    def test_get_injection_dict_drops_grid_pos_neg_and_max_grid_caps(self):
        df = self.df.copy()
        df["P_grid_pos"] = 100.0
        df["P_grid_neg"] = -50.0
        df["maximum_power_from_grid"] = 9000.0
        df["maximum_power_to_grid"] = 5000.0
        injection_dict = utils.get_injection_dict(df)
        self.assertNotIn("P_grid_pos", injection_dict["figure_0"])
        self.assertNotIn("P_grid_neg", injection_dict["figure_0"])
        for col in (
            "P_grid_pos",
            "P_grid_neg",
            "maximum_power_from_grid",
            "maximum_power_to_grid",
        ):
            self.assertNotIn(col, injection_dict["table1"])

    def test_get_injection_dict_overhaul_analytics_and_battery_sources(self):
        idx = pd.date_range("2026-06-01 00:00", periods=6, freq="30min", tz="UTC")
        df = pd.DataFrame(
            {
                "P_PV": [0.0, 2000.0, 4000.0, 100.0, 0.0, 0.0],
                "P_Load": [400.0, 500.0, 600.0, 800.0, 900.0, 500.0],
                "P_grid": [400.0, -500.0, 0.0, 1200.0, 100.0, -300.0],
                "P_batt": [0.0, -1000.0, -3400.0, -500.0, 800.0, 800.0],
                "P_deferrable0": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                "SOC_opt": [0.4, 0.5, 0.7, 0.75, 0.65, 0.55],
                "unit_load_cost": [0.15] * 6,
                "cost_fun_profit": [-0.1] * 6,
                "optim_status": ["Optimal"] * 6,
            },
            index=idx,
        )
        injection_dict = utils.get_injection_dict(df)
        for key in (
            "figure_pv_forecast",
            "figure_battery_sources",
            "figure_energy_pie",
            "figure_histograms",
            "figure_heatmap",
            "figure_load_effectiveness",
        ):
            self.assertIn(key, injection_dict)
        self.assertIn("Battery Charging Sources", injection_dict["figure_battery_sources"])
        self.assertIn("Charged from Excess PV", injection_dict["figure_battery_sources"])
        self.assertIn("Discharged to Home Loads", injection_dict["figure_battery_sources"])
        self.assertIn("Energy Balance", injection_dict["figure_energy_pie"])
        self.assertIn("Power Distribution Histograms", injection_dict["figure_histograms"])
        self.assertIn("System Power Matrix Heatmap", injection_dict["figure_heatmap"])
        self.assertIn("Load Forecast Effectiveness", injection_dict["figure_load_effectiveness"])

    def test_get_injection_dict_pv_quantiles_load_history_and_stage_times(self):
        from emhass import web_server

        df = self.df.copy()
        n = len(df)
        hist_idx = pd.date_range(
            df.index[0] - pd.Timedelta(days=1), periods=n, freq="30min", tz=df.index.tz
        )
        load_hist = pd.Series(np.full(n, 450.0), index=hist_idx)
        df.attrs["emhass_ui_meta"] = {
            "optim_conf": {"load_forecast_method": "naive"},
            "pv_quantiles": {
                "timestamps": [str(ts) for ts in df.index],
                "p50": np.full(n, 1500.0).tolist(),
                "p10": np.full(n, 900.0).tolist(),
                "p90": np.full(n, 2100.0).tolist(),
                "bias": 0.4,
                "source": "solcast",
            },
            "load_history_series": load_hist,
            "last_run": {
                "stage_times": {
                    "pv_forecast": 0.12,
                    "load_forecast": 0.08,
                    "optim_solve.build": 0.05,
                    "optim_solve": 0.35,
                },
                "duration_total_seconds": 0.55,
            },
        }
        # Slice result horizon to verify timestamp-based quantile reindexing instead of positional shift
        df_sliced = df.iloc[2:].copy()
        df_sliced.attrs["emhass_ui_meta"] = df.attrs["emhass_ui_meta"]
        injection_dict = utils.get_injection_dict(df_sliced)
        self.assertIn("figure_pv_forecast", injection_dict)
        self.assertIn("Solcast", injection_dict["figure_pv_forecast"])
        self.assertIn("P10", injection_dict["figure_pv_forecast"])
        self.assertIn("P90", injection_dict["figure_pv_forecast"])
        self.assertIn("MAE=", injection_dict["figure_load_effectiveness"])
        self.assertIn("figure_stage_times", injection_dict)
        self.assertIn("Pipeline Stage Execution Times", injection_dict["figure_stage_times"])
        self.assertIn("optim_solve", injection_dict["figure_stage_times"])

        # Also test _attach_ui_metadata double-count guard and timestamp serialization
        class _FakeFcst:
            last_pv_quantiles = {
                "p50": pd.Series(np.arange(n, dtype=float) * 100.0, index=df.index),
                "p10": pd.Series(np.arange(n, dtype=float) * 60.0, index=df.index),
                "p90": None,
                "bias": 0.25,
                "source": "solcast",
            }

        df_attached = df_sliced.copy()
        web_server._attach_ui_metadata(
            df_attached,
            {
                "optim_conf": {"load_forecast_method": "naive"},
                "fcst": _FakeFcst(),
                "stage_times": {"pv_forecast": 0.1, "optim_solve.build": 0.05, "optim_solve": 0.3},
            },
            action_name="dayahead-optim",
        )
        attached_meta = df_attached.attrs["emhass_ui_meta"]
        self.assertIn("timestamps", attached_meta["pv_quantiles"])
        if attached_meta.get("last_run"):
            self.assertLess(attached_meta["last_run"].get("duration_total_seconds", 0.0), 0.45)
        attached_inj = utils.get_injection_dict(df_attached)
        self.assertIn("PV P50", attached_inj["figure_pv_forecast"])

    def test_get_injection_dict_federated_figures_and_scalar_summary(self):
        df = self.df.copy()
        n = len(df)
        df["fed_meter_price"] = np.linspace(0.1, 0.3, n)
        df["fed_local_price_0"] = np.linspace(0.12, 0.28, n)
        df["fed_node_power_0"] = np.linspace(100.0, 500.0, n)
        df["fed_share_battery"] = -0.45
        df["fed_share_loads"] = 1.25
        df["fed_lower_bound"] = 0.8
        df["fed_gap"] = 0.001
        df["fed_iterations"] = 7
        df["backend_used"] = "dantzig_wolfe"
        injection_dict = utils.get_injection_dict(df)
        self.assertIn("figure_fed_prices", injection_dict)
        self.assertIn("figure_fed_shares", injection_dict)
        self.assertIn("figure_fed_nodes", injection_dict)
        self.assertNotIn("fed_node_power_0", injection_dict["figure_0"])
        for scalar_col in (
            "fed_share_battery",
            "fed_share_loads",
            "fed_lower_bound",
            "fed_gap",
            "fed_iterations",
        ):
            self.assertNotIn(scalar_col, injection_dict["table1"])
            self.assertIn(scalar_col, injection_dict["table2"])

    def test_get_injection_dict_method_badges_and_analytics_intro(self):
        df = self.df.copy()
        df.attrs["emhass_ui_meta"] = {
            "optim_conf": {
                "set_use_pv": True,
                "weather_forecast_method": "solcast",
                "load_forecast_method": "mlforecaster",
                "costfun": "profit",
            },
            "pv_quantiles": {"bias": 0.4, "source": "solcast", "p50": [100.0] * len(df)},
        }
        injection_dict = utils.get_injection_dict(df)
        self.assertIn("analytics_intro", injection_dict)
        self.assertIn("How to Read Advanced Analytics", injection_dict["analytics_intro"])
        self.assertIn("PV Forecast Method:", injection_dict["figure_pv_forecast"])
        self.assertIn("solcast", injection_dict["figure_pv_forecast"])
        self.assertIn("Load Forecast Method:", injection_dict["figure_pv_forecast"])
        self.assertIn("ML Forecaster", injection_dict["figure_pv_forecast"])

    def test_hybrid_load_result_label(self):
        from emhass import web_server

        df = self.df.copy()
        load = pd.Series(500.0, index=df.index)
        load.attrs["ml_steps"] = 3
        conf = {"load_forecast_method": "mlforecaster"}
        inputs = {
            "optim_conf": conf,
            "retrieve_hass_conf": {"optimization_time_step": pd.Timedelta(minutes=45)},
            "p_load_forecast": load,
        }
        web_server._attach_ui_metadata(df, inputs)
        label = f"ML (2.25h) + Naive ({(len(df) - 3) * 0.75:g}h)"
        figures = utils.get_injection_dict(df)
        self.assertIn(label, figures["figure_pv_forecast"])
        self.assertIn(label, figures["figure_load_effectiveness"])
        self.assertNotIn("effective_load_forecast_method", conf)
        short = df.iloc[:3].copy()
        web_server._attach_ui_metadata(short, inputs)
        self.assertNotIn(
            "effective_load_forecast_method", short.attrs["emhass_ui_meta"]["optim_conf"]
        )

    def test_get_injection_dict_forecast_calibration_builds_two_figures(self):
        idx = pd.date_range("2026-11-01 00:00", periods=6, freq="30min", tz="UTC")
        plot_df = pd.DataFrame(
            {
                "actual": [500.0, 600.0, 550.0, 700.0, 650.0, 500.0],
                "naive": [510.0, 590.0, 560.0, 680.0, 640.0, 520.0],
            },
            index=idx,
        )
        table_df = pd.DataFrame(
            [
                {
                    "method": "naive",
                    "test_mae": 45.2,
                    "val_mae": 40.1,
                    "test_rmse": 60.0,
                    "val_rmse": 55.0,
                },
                {
                    "method": "typical",
                    "test_mae": 38.0,
                    "val_mae": 35.4,
                    "test_rmse": 50.0,
                    "val_rmse": 48.0,
                },
            ]
        )
        inj = utils.get_injection_dict_forecast_calibration(
            {
                "plot": plot_df,
                "table": table_df,
                "val_window": ("2026-11-01", "2026-11-02"),
                "caveats": "None",
            }
        )
        self.assertIn("figure_0", inj)
        self.assertIn("figure_calibration_metrics", inj)
        self.assertIn("Forecast Error Comparison Across Methods", inj["figure_calibration_metrics"])
        self.assertIn("table1", inj)

    def test_fig_to_html_non_overlapping_title_axis_and_legend_layout(self):
        """Regression for #1449: chart title must clear top modebar via container pad, and
        horizontal legend must use container yref at bottom with transparent background so
        x-axis ticks and x-axis title never overlap or get clipped on mobile."""
        inj = utils.get_injection_dict(self.df.copy())
        fig_html = inj["figure_2"]  # no inlined plotly.js help strings before Plotly.newPlot(
        call_idx = fig_html.index("Plotly.newPlot(")
        decoder = json.JSONDecoder()
        _, id_end = decoder.raw_decode(fig_html, fig_html.index('"', call_idx))
        _, traces_end = decoder.raw_decode(fig_html, fig_html.index("[", id_end))
        layout, _ = decoder.raw_decode(fig_html, fig_html.index("{", traces_end))

        title_cfg = layout["title"]
        self.assertEqual(title_cfg.get("yref"), "container")
        self.assertEqual(title_cfg.get("y"), 1.0)
        self.assertEqual(title_cfg.get("yanchor"), "top")
        self.assertTrue(title_cfg.get("automargin"))
        self.assertGreaterEqual(title_cfg.get("pad", {}).get("t", 0), 24)

        legend_cfg = layout["legend"]
        self.assertEqual(legend_cfg.get("orientation"), "h")
        self.assertEqual(legend_cfg.get("yref"), "container")
        self.assertEqual(legend_cfg.get("y"), 0.0)
        self.assertEqual(legend_cfg.get("yanchor"), "bottom")
        self.assertEqual(legend_cfg.get("bgcolor"), "rgba(0, 0, 0, 0)")
        self.assertTrue(layout["xaxis"].get("automargin"))
        self.assertTrue(layout["yaxis"].get("automargin"))

    async def test_compute_and_render_thermal_model_calibration(self):
        # Generate noiseless 1-step-lag synthetic thermal trajectory and recover parameters
        dt_h = 0.5
        p_nom = 3000.0
        alpha_true, gamma_true = 1.2, 0.05
        n = 32
        p_def = np.array(
            [p_nom if 4 <= i < 14 or 20 <= i < 26 else 0.0 for i in range(n)], dtype=float
        )
        t_out = np.full(n, 8.0, dtype=float)
        t_in = np.empty(n, dtype=float)
        t_in[0] = 19.0
        for i in range(n - 1):
            p_eff = p_def[i - 1] if i >= 1 else 0.0
            t_in[i + 1] = (
                t_in[i]
                + alpha_true * dt_h * (p_eff / p_nom)
                - gamma_true * dt_h * (t_in[i] - t_out[i])
            )

        payload = {
            "nominal_power": p_nom,
            "indoor_temperature": t_in.tolist(),
            "outdoor_temperature": t_out.tolist(),
            "heater_power": p_def.tolist(),
            "current_heating_rate": 0.5,
            "current_cooling_constant": 0.1,
            "current_thermal_inertia": 0.0,
        }
        result = await utils.compute_thermal_model_calibration(
            emhass_conf, None, payload, logger, get_data_from_file=True
        )
        self.assertEqual(result["data_source"], "runtime_payload")
        self.assertEqual(result["best_params"]["lag_steps"], 1)
        self.assertAlmostEqual(result["best_params"]["heating_rate"], alpha_true, places=2)
        self.assertAlmostEqual(result["best_params"]["cooling_constant"], gamma_true, places=3)

        inj = utils.get_injection_dict_thermal_calibration(result)
        for key in (
            "figure_0",
            "figure_thermal_lag_comparison",
            "figure_thermal_scatter",
            "table1",
            "table2",
        ):
            self.assertIn(key, inj)
        self.assertIn("Predicted vs Actual Indoor Temperature Trajectory", inj["figure_0"])

        # 5-minute timestep with 1-step lag preserves sub-0.1h inertia precision for optimizer conversion
        dt_5m = 5.0 / 60.0
        n_5m = 48
        p_5m = np.array(
            [p_nom if 6 <= i < 20 or 30 <= i < 40 else 0.0 for i in range(n_5m)], dtype=float
        )
        t_out_5m = np.full(n_5m, 8.0, dtype=float)
        t_in_5m = np.empty(n_5m, dtype=float)
        t_in_5m[0] = 19.0
        for i in range(n_5m - 1):
            p_eff = p_5m[i - 1] if i >= 1 else 0.0
            t_in_5m[i + 1] = (
                t_in_5m[i]
                + alpha_true * dt_5m * (p_eff / p_nom)
                - gamma_true * dt_5m * (t_in_5m[i] - t_out_5m[i])
            )
        res_5m = await utils.compute_thermal_model_calibration(
            emhass_conf,
            {"retrieve_hass_conf": {"optimization_time_step": 5}},
            {
                "nominal_power": p_nom,
                "indoor_temperature": t_in_5m.tolist(),
                "outdoor_temperature": t_out_5m.tolist(),
                "heater_power": p_5m.tolist(),
            },
            logger,
            get_data_from_file=True,
        )
        self.assertEqual(res_5m["best_params"]["lag_steps"], 1)
        self.assertGreaterEqual(int(res_5m["best_params"]["thermal_inertia"] / dt_5m), 1)

        # Cooling-only window when heater power is identically zero
        t_cool = np.empty(24, dtype=float)
        t_cool[0] = 21.0
        for i in range(23):
            t_cool[i + 1] = t_cool[i] - 0.08 * dt_h * (t_cool[i] - 8.0)
        res_cool = await utils.compute_thermal_model_calibration(
            emhass_conf,
            None,
            {
                "nominal_power": p_nom,
                "indoor_temperature": t_cool.tolist(),
                "outdoor_temperature": [8.0] * 24,
                "heater_power": [0.0] * 24,
                "current_heating_rate": 2.5,
                "current_thermal_inertia": 0.5,
            },
            logger,
            get_data_from_file=True,
        )
        self.assertTrue(res_cool["cooling_only"])
        self.assertEqual(res_cool["best_params"]["heating_rate"], 2.5)
        self.assertEqual(res_cool["best_params"]["thermal_inertia"], 0.5)
        self.assertAlmostEqual(res_cool["best_params"]["cooling_constant"], 0.08, places=3)
        inj_cool = utils.get_injection_dict_thermal_calibration(res_cool)
        self.assertIn("cooling-only window", inj_cool["subsubtitle0"])
        self.assertNotIn("thermal_inertia", inj_cool["subsubtitle0"].split("<pre>")[1])

        # Explicit current_thermal_inertia=0.0 overrides tc thermal_inertia; sense="cool" works
        t_ac = np.empty(20, dtype=float)
        t_ac[0] = 26.0
        p_ac = np.array([p_nom if 4 <= i < 14 else 0.0 for i in range(20)], dtype=float)
        for i in range(19):
            t_ac[i + 1] = t_ac[i] - 1.5 * dt_h * (p_ac[i] / p_nom) - 0.04 * dt_h * (t_ac[i] - 30.0)
        res_ac = await utils.compute_thermal_model_calibration(
            emhass_conf,
            orjson.dumps(
                {
                    "optim_conf": {
                        "nominal_power_of_deferrable_loads": [p_nom],
                        "def_load_config": [
                            {"thermal_config": {"thermal_inertia": 1.0, "sense": "cool"}}
                        ],
                    },
                    "retrieve_hass_conf": {"optimization_time_step": "0 days 00:30:00"},
                }
            ).decode("utf-8"),
            orjson.dumps(
                {
                    "indoor_temperature": t_ac.tolist(),
                    "outdoor_temperature": [30.0] * 20,
                    "heater_power": p_ac.tolist(),
                    "current_thermal_inertia": 0.0,
                }
            ).decode("utf-8"),
            logger,
            get_data_from_file=True,
        )
        self.assertEqual(res_ac["sense"], "cool")
        self.assertEqual(res_ac["current_params"]["thermal_inertia"], 0.0)
        self.assertAlmostEqual(res_ac["best_params"]["heating_rate"], 1.5, places=2)

        # Invalid sense raises ValueError
        with self.assertRaises(ValueError):
            await utils.compute_thermal_model_calibration(
                emhass_conf, None, {"sense": "invalid"}, logger, get_data_from_file=True
            )

        # Offline synthetic demo fallback & malformed JSON runtimeparams
        res_demo = await utils.compute_thermal_model_calibration(
            emhass_conf, None, "{not-valid-json", logger, get_data_from_file=True
        )
        self.assertEqual(res_demo["data_source"], "offline_demo")
        self.assertTrue(res_demo["fit_succeeded"])

    async def test_thermal_calibration_influx_and_ha_fallbacks(self):
        from unittest.mock import AsyncMock, MagicMock, patch

        # Test _fetch_influx_thermal_window directly with mocked aiohttp session
        idx = pd.date_range("2026-11-19 00:00", periods=10, freq="30min", tz="UTC")
        ts_list = [ts.isoformat() for ts in idx]

        class _FakeResp:
            status = 200

            def __init__(self, payload):
                self._payload = payload

            def raise_for_status(self):
                pass

            async def json(self):
                return self._payload

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class _FakeSession:
            def __init__(self, mode="direct"):
                self.mode = mode

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            def get(self, _url, params=None, **_kwargs):
                q = (params or {}).get("q", "")
                if q.startswith("SHOW SERIES"):
                    return _FakeResp(
                        {
                            "results": [
                                {"series": [{"columns": ["key"], "values": [["°C,entity_id=x"]]}]}
                            ]
                        }
                    )
                if "SELECT *" in q:
                    if self.mode == "switch_val":
                        return _FakeResp(
                            {
                                "results": [
                                    {
                                        "series": [
                                            {
                                                "columns": ["time", "value"],
                                                "values": [[ts_list[0], 1], [ts_list[5], 0]],
                                            }
                                        ]
                                    }
                                ]
                            }
                        )
                    return _FakeResp(
                        {
                            "results": [
                                {
                                    "series": [
                                        {
                                            "columns": ["time", "state"],
                                            "values": [[ts_list[0], "on"], [ts_list[5], "off"]],
                                        }
                                    ]
                                }
                            ]
                        }
                    )
                if "temp_air_in" in q:
                    vals = [[t, 20.0 + 0.1 * i] for i, t in enumerate(ts_list)]
                elif "outdoor_temperature" in q:
                    vals = [[t, 10.0] for t in ts_list]
                elif "p_deferrable" in q:
                    vals = (
                        [[t, 2000.0 if i < 5 else 0.0] for i, t in enumerate(ts_list)]
                        if self.mode == "direct"
                        else []
                    )
                elif "temp_predicted" in q:
                    vals = (
                        [[t, 22.0] for t in ts_list]
                        if self.mode in ("setpoint_heat", "setpoint_cool")
                        else []
                    )
                else:
                    vals = []
                series = [{"columns": ["time", "val"], "values": vals}] if vals else []
                return _FakeResp({"results": [{"series": series}]})

        rh_conf = {"influxdb_host": "localhost", "influxdb_port": 8086, "influxdb_database": "ha"}
        for mode, sense in (
            ("direct", "heat"),
            ("setpoint_heat", "heat"),
            ("setpoint_cool", "cool"),
            ("switch_val", "heat"),
        ):
            with patch("emhass.utils.aiohttp.ClientSession", return_value=_FakeSession(mode)):
                df_inf = await utils._fetch_influx_thermal_window(
                    rh_conf,
                    "sensor.temp_air_in",
                    "sensor.outdoor_temperature",
                    "sensor.p_deferrable0" if mode == "direct" else "",
                    "sensor.temp_predicted_0" if "setpoint" in mode else "",
                    "switch.heater",
                    idx[0],
                    idx[-1],
                    30,
                    3000.0,
                    logger,
                    sense=sense,
                )
            self.assertEqual(len(df_inf), 10)

        # Invalid entity ID returns empty DataFrame without raising
        with patch("emhass.utils.aiohttp.ClientSession", return_value=_FakeSession("direct")):
            df_bad = await utils._fetch_influx_thermal_window(
                rh_conf,
                "sensor.bad'; DROP",
                "sensor.outdoor_temperature",
                "",
                "",
                "",
                idx[0],
                idx[-1],
                30,
                3000.0,
                logger,
            )
        self.assertTrue(df_bad.empty)

        # HA RetrieveHass fallback closes rh in finally and honors date_ranges
        df_ha = pd.DataFrame(
            {
                "sensor.temp_air_in": [20.0 + 0.2 * i for i in range(10)],
                "sensor.outdoor_temperature": [8.0] * 10,
                "sensor.p_deferrable0": [3000.0 if i < 5 else 0.0 for i in range(10)],
            },
            index=idx,
        )
        fake_rh = MagicMock()
        fake_rh.get_data = AsyncMock(return_value=True)
        fake_rh.close = AsyncMock()
        fake_rh.df_final = df_ha
        with (
            patch("emhass.utils._fetch_influx_thermal_window", side_effect=RuntimeError("db down")),
            patch("emhass.retrieve_hass.RetrieveHass", return_value=fake_rh) as rh_cls,
        ):
            res_ha = await utils.compute_thermal_model_calibration(
                emhass_conf,
                {
                    "retrieve_hass_conf": {
                        "use_influxdb": True,
                        "hass_url": "http://ha.local/api",
                        "long_lived_token": "tok",
                        "optimization_time_step": 30,
                    }
                },
                {"date_ranges": [[idx[0].isoformat(), idx[-1].isoformat()]]},
                logger,
                get_data_from_file=False,
            )
        self.assertEqual(res_ha["data_source"], "home_assistant")
        fake_rh.close.assert_awaited_once()
        # Verify use_influxdb was forced False on the RetrieveHass fallback params
        passed_params = rh_cls.call_args[0][4]
        self.assertFalse(passed_params["retrieve_hass_conf"]["use_influxdb"])

    async def test_thermal_influx_reader_refuses_a_redirect(self):
        # Two loopback servers: the configured one redirects to the other
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        import aiohttp

        reached = []

        class Target(BaseHTTPRequestHandler):
            def do_GET(self):
                reached.append(self.headers.get("Authorization"))
                body = b'{"results": [{}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        target = HTTPServer(("127.0.0.1", 0), Target)

        class Redirector(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(307)
                self.send_header("Location", f"http://127.0.0.1:{target.server_port}/query")
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        redirector = HTTPServer(("127.0.0.1", 0), Redirector)
        for server in (target, redirector):
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        idx = pd.date_range("2026-11-19 00:00", periods=4, freq="30min", tz="UTC")
        rh_conf = {
            "influxdb_host": "127.0.0.1",
            "influxdb_port": redirector.server_port,
            "influxdb_username": "user",
            "influxdb_password": "password",  # pragma: allowlist secret
        }
        with (
            patch.dict(os.environ),
            self.assertRaises(aiohttp.ClientResponseError) as caught,
        ):
            os.environ.pop("INFLUXDB_USERNAME", None)
            os.environ.pop("INFLUXDB_PASSWORD", None)
            await utils._fetch_influx_thermal_window(
                rh_conf,
                "sensor.t_in",
                "sensor.t_out",
                "",
                "",
                "",
                idx[0],
                idx[-1],
                30,
                1000.0,
                logger,
            )
        self.assertEqual(caught.exception.status, 307)
        self.assertEqual(reached, [])

    def test_ui_charts_edge_cases_and_quantile_variants(self):
        idx = pd.date_range("2026-11-19 00:00", periods=6, freq="30min", tz="UTC")
        # Single-row timestep inference via freq, ui_meta, and default
        self.assertEqual(utils._infer_timestep_hours(idx[:1]), 0.5)
        self.assertEqual(
            utils._infer_timestep_hours(
                pd.Index(["2026-11-19 00:00"]), {"optimization_time_step_hours": 0.25}
            ),
            0.25,
        )
        self.assertEqual(utils._infer_timestep_hours(pd.Index(["single"])), 0.5)

        # Multi-battery + curtailment + non-electric deferrable + set_nodischarge_to_grid + charge_from_other
        df = pd.DataFrame(
            {
                "P_PV": [0.0, 500.0, 2000.0, 2000.0, 0.0, 0.0],
                "P_PV_curtailment": [0.0, 0.0, 200.0, 100.0, 0.0, 0.0],
                "P_Load": [400.0, 400.0, 400.0, 400.0, 800.0, 600.0],
                "P_grid": [400.0, 0.0, -500.0, -400.0, 200.0, -300.0],
                "P_batt_0": [-500.0, -200.0, -600.0, 0.0, 400.0, 600.0],
                "P_batt_1": [-300.0, 0.0, -200.0, 0.0, 200.0, 300.0],
                "P_deferrable0": [1000.0, 1000.0, 0.0, 0.0, 0.0, 0.0],
                "P_deferrable1": [200.0, 200.0, 200.0, 0.0, 0.0, 0.0],
            },
            index=idx,
        )
        meta_no_export = {
            "optim_conf": {
                "set_nodischarge_to_grid": True,
                "is_electric_load": [False, True],
                "weather_forecast_pv_quantile_bias": 0.2,
                "load_forecast_method": "naive",
            },
            "load_history_series": {
                "timestamps": [str(t) for t in (idx - pd.Timedelta(days=1))],
                "values": [450.0] * 6,
            },
        }
        batt_html = utils._build_battery_sources_figure(df, meta_no_export)
        self.assertIsNotNone(batt_html)
        self.assertNotIn("Discharged to Grid Export", batt_html)
        self.assertIn("Charged from Other", batt_html)

        batt_export_html = utils._build_battery_sources_figure(
            df, {"optim_conf": {"set_nodischarge_to_grid": False}}
        )
        self.assertIn("Discharged to Grid Export (est.", batt_export_html)

        pie_html = utils._build_energy_pie_figure(df, meta_no_export)
        self.assertIn("PV Curtailment", pie_html)
        self.assertNotIn("Deferrable Load 0", pie_html)
        self.assertIn("Deferrable Load 1", pie_html)

        # Quantile combinations: P50+P90, P50-only, P10-only, and RangeIndex
        for q_dict, expected in (
            ({"p50": [100.0] * 6, "p90": [150.0] * 6}, "PV P90"),
            ({"p50": [100.0] * 6}, "PV P50"),
            ({"p10": [80.0] * 6}, "PV P10"),
        ):
            q_html = utils._build_pv_forecast_quantiles_figure(
                df, q_dict, meta_no_export["optim_conf"]
            )
            self.assertIn(expected, q_html)

        # Load effectiveness with dict history + rolling-mean fallback
        eff_dict = utils._build_load_effectiveness_figure(df, meta_no_export)
        self.assertIn("Historical Diurnal Median", eff_dict)
        eff_roll = utils._build_load_effectiveness_figure(
            df, {"optim_conf": {"load_forecast_method": "naive"}}
        )
        self.assertIn("Rolling Mean", eff_roll)

    async def test_forecast_solcast_cache_quantiles_and_per_inverter_quantiles(self):
        import tempfile
        from pathlib import Path

        from emhass.forecast import Forecast

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            rh_conf = {
                "optimization_time_step": pd.Timedelta(minutes=30),
                "time_zone": pytz.UTC,
                "method_ts_round": "nearest",
                "sensor_power_photovoltaics": "sensor.pv",
                "sensor_power_photovoltaics_forecast": "sensor.pv_fcst",
                "sensor_power_load_no_var_loads": "sensor.load",
                "Latitude": 45.0,
                "Longitude": 5.0,
            }
            optim_conf = {
                "delta_forecast_daily": pd.Timedelta(days=1),
                "weather_forecast_pv_quantile_bias": 0.2,
                "number_of_deferrable_loads": 0,
            }
            plant_conf = {
                "number_of_inverters": 2,
                "pv_module_model": ["m1", "m2"],
                "pv_inverter_model": ["i1", "i2"],
                "pv_plant_inverter_index": [0, 1],
                "surface_tilt": [30, 30],
                "surface_azimuth": [180, 180],
                "modules_per_string": [10, 10],
                "strings_per_inverter": [1, 1],
            }
            local_conf = {
                "data_path": tmp_path,
                "root_path": Path(utils.get_root(__file__, 2)) / "src" / "emhass",
            }
            fcst = Forecast(
                rh_conf,
                optim_conf,
                plant_conf,
                {
                    "passed_data": {
                        "weather_forecast_cache": False,
                        "weather_forecast_cache_only": True,
                    }
                },
                local_conf,
                logger,
                opt_time_delta=6,
            )
            # Write a Solcast cache carrying stored bias=0.45 and provider="solcast"
            cache_path = str(tmp_path / "weather_forecast_data.pkl")
            cached_df = pd.DataFrame(
                {"yhat": [500.0] * len(fcst.forecast_dates)}, index=fcst.forecast_dates
            )
            cached_df.attrs["emhass_weather_provider"] = "solcast"
            cached_df.attrs["emhass_pv_quantiles"] = {
                "timestamps": [str(t) for t in fcst.forecast_dates],
                "p50": [600.0] * len(fcst.forecast_dates),
                "p10": [300.0] * len(fcst.forecast_dates),
                "p90": [800.0] * len(fcst.forecast_dates),
                "bias": 0.45,
                "source": "solcast",
            }
            await fcst.set_cached_forecast_data(cache_path, cached_df)
            fcst.weather_forecast_method = "solcast"
            hit = await fcst._get_weather_solcast(cache_path)
            self.assertIsInstance(hit, pd.DataFrame)
            self.assertEqual(fcst.last_pv_quantiles["bias"], 0.45)
            self.assertEqual(fcst.last_pv_quantiles["source"], "solcast")

            # Per-inverter list PV quantiles populate site-wide last_pv_quantiles
            n_steps = len(fcst.forecast_dates_tz)
            fcst.params["passed_data"]["pv_power_forecast"] = [[100.0] * n_steps, [200.0] * n_steps]
            fcst.params["passed_data"]["pv_power_forecast_p10"] = [
                [60.0] * n_steps,
                [140.0] * n_steps,
            ]
            inv_df = fcst._get_weather_list_per_inverter([0, 1])
            self.assertIsNotNone(inv_df)
            self.assertEqual(fcst.last_pv_quantiles["source"], "external")
            self.assertAlmostEqual(float(fcst.last_pv_quantiles["p50"].iloc[0]), 300.0)
            self.assertAlmostEqual(float(fcst.last_pv_quantiles["p10"].iloc[0]), 200.0)

    async def test_treat_runtimeparams_historic_days_to_retrieve(self):
        # Setup base configuration
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(self.params_json, logger)
        set_type = "forecast-model-fit"
        # Case 1: Parameter NOT provided in runtimeparams
        # Should fallback to config default (usually 2), which is < 9, so it should be forced to 9.
        runtimeparams_empty = {}
        runtimeparams_json_1 = orjson.dumps(runtimeparams_empty).decode("utf-8")
        params_1, _, _, _ = await utils.treat_runtimeparams(
            runtimeparams_json_1,
            self.params_json,
            retrieve_hass_conf.copy(),
            optim_conf.copy(),
            plant_conf.copy(),
            set_type,
            logger,
            emhass_conf,
        )
        params_1 = orjson.loads(params_1)
        self.assertEqual(
            params_1["passed_data"]["historic_days_to_retrieve"],
            9,
            "If not provided (and default < 9), should be forced to 9",
        )
        # Case 2: Provided but < 9 (e.g. 5 days)
        # The user specifically asks for 5 days. Since 5 < 9, validation should force it to 9.
        runtimeparams_low = {"historic_days_to_retrieve": 5}
        runtimeparams_json_2 = orjson.dumps(runtimeparams_low).decode("utf-8")
        params_2, _, _, _ = await utils.treat_runtimeparams(
            runtimeparams_json_2,
            self.params_json,
            retrieve_hass_conf.copy(),
            optim_conf.copy(),
            plant_conf.copy(),
            set_type,
            logger,
            emhass_conf,
        )
        params_2 = orjson.loads(params_2)
        self.assertEqual(
            params_2["passed_data"]["historic_days_to_retrieve"],
            9,
            "If provided value is < 9, should be overridden to 9",
        )
        # Case 3: Provided and >= 9 (e.g. 26 days)
        # This is the fix verification. It should NOT be overridden.
        runtimeparams_high = {"historic_days_to_retrieve": 26}
        runtimeparams_json_3 = orjson.dumps(runtimeparams_high).decode("utf-8")
        params_3, _, _, _ = await utils.treat_runtimeparams(
            runtimeparams_json_3,
            self.params_json,
            retrieve_hass_conf.copy(),
            optim_conf.copy(),
            plant_conf.copy(),
            set_type,
            logger,
            emhass_conf,
        )
        params_3 = orjson.loads(params_3)
        self.assertEqual(
            params_3["passed_data"]["historic_days_to_retrieve"],
            26,
            "If provided value is >= 9, it should be respected",
        )

    async def test_treat_runtimeparams_power_limits_parsing(self):
        """Test parsing of power limits (scalar, list, stringified list)."""
        params = await TestUtils.get_test_params()
        params["retrieve_hass_conf"]["optimization_time_step"] = pd.to_timedelta(
            params["retrieve_hass_conf"]["optimization_time_step"], "minutes"
        )
        params["optim_conf"]["delta_forecast_daily"] = pd.Timedelta(
            days=params["optim_conf"]["delta_forecast_daily"]
        )
        retrieve_hass_conf = params["retrieve_hass_conf"]
        optim_conf = params["optim_conf"]
        plant_conf = params["plant_conf"]
        # Test Scalars (should remain scalars)
        runtimeparams = json.dumps(
            {"maximum_power_from_grid": 5000, "maximum_power_to_grid": 2000.5}
        )
        _, _, _, plant_conf_out = await treat_runtimeparams(
            runtimeparams,
            deepcopy(params),
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )
        self.assertEqual(plant_conf_out["maximum_power_from_grid"], 5000)
        self.assertEqual(plant_conf_out["maximum_power_to_grid"], 2000.5)
        # Test Lists (should remain lists)
        runtimeparams = json.dumps(
            {"maximum_power_from_grid": [1000, 2000, 3000], "maximum_power_to_grid": [4000, 5000]}
        )
        _, _, _, plant_conf_out = await treat_runtimeparams(
            runtimeparams,
            deepcopy(params),
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )
        self.assertIsInstance(plant_conf_out["maximum_power_from_grid"], list)
        self.assertListEqual(plant_conf_out["maximum_power_from_grid"], [1000, 2000, 3000])
        self.assertListEqual(plant_conf_out["maximum_power_to_grid"], [4000, 5000])
        # Test Stringified Lists (should be parsed into lists)
        runtimeparams = json.dumps(
            {"maximum_power_from_grid": "[100, 200, 300]", "maximum_power_to_grid": "[400, 500]"}
        )
        _, _, _, plant_conf_out = await treat_runtimeparams(
            runtimeparams,
            deepcopy(params),
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )
        self.assertIsInstance(plant_conf_out["maximum_power_from_grid"], list)
        self.assertListEqual(plant_conf_out["maximum_power_from_grid"], [100, 200, 300])
        self.assertListEqual(plant_conf_out["maximum_power_to_grid"], [400, 500])

    async def test_treat_runtimeparams_power_limits_invalid(self):
        """Test invalid power limit strings triggers warning but doesn't crash."""
        params = await TestUtils.get_test_params()
        params["retrieve_hass_conf"]["optimization_time_step"] = pd.to_timedelta(
            params["retrieve_hass_conf"]["optimization_time_step"], "minutes"
        )
        params["optim_conf"]["delta_forecast_daily"] = pd.Timedelta(
            days=params["optim_conf"]["delta_forecast_daily"]
        )
        retrieve_hass_conf = params["retrieve_hass_conf"]
        optim_conf = params["optim_conf"]
        plant_conf = params["plant_conf"]
        # Default values from config to verify fallback
        default_from_grid = plant_conf.get("maximum_power_from_grid")
        runtimeparams = json.dumps({"maximum_power_from_grid": "this-is-not-a-list"})
        # Capture logs to verify warning
        with self.assertLogs(logger, level="WARNING") as cm:
            _, _, _, plant_conf_out = await treat_runtimeparams(
                runtimeparams,
                deepcopy(params),
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                "dayahead-optim",
                logger,
                emhass_conf,
            )
        # Verify the warning message was logged
        self.assertTrue(any("Could not parse maximum_power_from_grid" in o for o in cm.output))
        # Verify it fell back to default or kept original value (depending on logic, usually implies no change)
        self.assertEqual(plant_conf_out["maximum_power_from_grid"], default_from_grid)

    async def test_treat_runtimeparams_preserves_out_of_band_soc_init(self):
        """Naive MPC should preserve the real initial SOC even if it is out of bounds."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)

        runtimeparams = {
            "prediction_horizon": 10,
            "soc_init": 0.05,
            "soc_final": 0.6,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")

        params_out, _, _, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "naive-mpc-optim",
            logger,
            emhass_conf,
        )
        params_out = orjson.loads(params_out)

        self.assertEqual(params_out["passed_data"]["soc_init"], 0.05)
        self.assertEqual(params_out["passed_data"]["soc_final"], 0.6)

    async def test_treat_runtimeparams_preserves_high_out_of_band_soc_init(self):
        """Naive MPC should preserve a high initial SOC that starts above soc_max."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)

        runtimeparams = {
            "prediction_horizon": 10,
            "soc_init": 0.95,
            "soc_final": 0.6,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")

        params_out, _, _, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "naive-mpc-optim",
            logger,
            emhass_conf,
        )
        params_out = orjson.loads(params_out)

        self.assertEqual(params_out["passed_data"]["soc_init"], 0.95)
        self.assertEqual(params_out["passed_data"]["soc_final"], 0.6)

    async def _treat_soc_runtime(self, runtimeparams, set_type="naive-mpc-optim"):
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        return await treat_runtimeparams(
            orjson.dumps(runtimeparams).decode("utf-8"),
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )

    async def test_treat_runtimeparams_rejects_soc_above_one(self):
        """A percentage fails before the solver, and the error names the field (#935)."""
        cases = (
            (
                {"prediction_horizon": 10, "soc_init": 65, "soc_final": 0.6},
                "soc_init=65",
                "naive-mpc-optim",
            ),
            (
                {"prediction_horizon": 10, "soc_init": 0.5, "soc_final": 65},
                "soc_final=65",
                "naive-mpc-optim",
            ),
            (
                {"prediction_horizon": 10, "soc_init": 0.5, "soc_target": 80},
                "soc_target=80",
                "naive-mpc-optim",
            ),
            ({"soc_init": 65}, "soc_init=65", "dayahead-optim"),
            (
                {"prediction_horizon": 10, "battery_minimum_state_of_charge": 10},
                "battery_minimum_state_of_charge=10",
                "naive-mpc-optim",
            ),
            (
                {"prediction_horizon": 10, "battery_maximum_state_of_charge": 90},
                "battery_maximum_state_of_charge=90",
                "naive-mpc-optim",
            ),
            (
                {"prediction_horizon": 10, "battery_target_state_of_charge": 60},
                "battery_target_state_of_charge=60",
                "naive-mpc-optim",
            ),
            (
                {"prediction_horizon": 10, "number_of_batteries": 2, "soc_init": [0.4, 65]},
                "soc_init[1]=65",
                "naive-mpc-optim",
            ),
            (
                {"prediction_horizon": 10, "soc_target": "80"},
                "soc_target=80",
                "naive-mpc-optim",
            ),
            (
                {"prediction_horizon": 10, "battery_soc_deficit_threshold": 40},
                "battery_soc_deficit_threshold=40",
                "naive-mpc-optim",
            ),
            (
                {"prediction_horizon": 10, "battery_soc_surplus_threshold": 65},
                "battery_soc_surplus_threshold=65",
                "naive-mpc-optim",
            ),
        )
        for runtimeparams, expected, set_type in cases:
            with self.subTest(expected=expected):
                with self.assertLogs(logger, level="ERROR") as logs:
                    with self.assertRaises(utils.SocFractionError) as ctx:
                        await self._treat_soc_runtime(runtimeparams, set_type)
                message = str(ctx.exception)
                self.assertIn(expected, message)
                self.assertIn("not a percentage", message)
                self.assertTrue(any(message in line for line in logs.output))

    async def test_treat_runtimeparams_accepts_full_soc_fraction(self):
        """1 is a full battery and must still be accepted."""
        params_out, _, _, plant_conf_out = await self._treat_soc_runtime(
            {
                "prediction_horizon": 10,
                "soc_init": 1.0,
                "soc_final": 1,
                "battery_maximum_state_of_charge": 1.0,
            }
        )
        params_out = orjson.loads(params_out)
        self.assertEqual(params_out["passed_data"]["soc_init"], 1.0)
        self.assertEqual(params_out["passed_data"]["soc_final"], 1.0)
        self.assertEqual(plant_conf_out["battery_maximum_state_of_charge"], 1.0)

    async def test_treat_runtimeparams_dayahead_passes_per_battery_soc_target(self):
        """A runtimeparams blob shared with naive-mpc-optim (per-battery soc_target
        lists) must not crash dayahead-optim."""
        params_out, _, _, _ = await self._treat_soc_runtime(
            {"soc_target": [None, 0.8], "soc_target_timestep": [None, 5]},
            "dayahead-optim",
        )
        params_out = orjson.loads(params_out)
        self.assertEqual(params_out["passed_data"]["soc_target"], [None, 0.8])
        self.assertEqual(params_out["passed_data"]["soc_target_timestep"], [None, 5])

    async def test_treat_runtimeparams_passes_def_availability(self):
        """def_availability reaches naive-mpc-optim unchanged; validation happens in
        Optimization.perform_optimization, as for battery_availability."""
        mask = [None, [1, 1, 0, 0, 0.5]]
        params_out, _, _, _ = await self._treat_soc_runtime(
            {"prediction_horizon": 10, "def_availability": mask}
        )
        params_out = orjson.loads(params_out)
        self.assertEqual(params_out["passed_data"]["def_availability"], mask)

    async def test_treat_runtimeparams_passes_battery_discharge_availability(self):
        """battery_discharge_availability (#1348) reaches naive-mpc-optim unchanged;
        validation happens in Optimization.perform_optimization. dayahead-optim does
        not use it."""
        mask = [None, [1, 1, 0, 0, 0.5]]
        params_out, _, _, _ = await self._treat_soc_runtime(
            {"prediction_horizon": 10, "battery_discharge_availability": mask}
        )
        passed = orjson.loads(params_out)["passed_data"]
        self.assertEqual(passed.get("battery_discharge_availability"), mask)
        params_out, _, _, _ = await self._treat_soc_runtime(
            {"battery_discharge_availability": mask}, "dayahead-optim"
        )
        self.assertIsNone(
            orjson.loads(params_out)["passed_data"].get("battery_discharge_availability")
        )

    async def test_treat_runtimeparams_passes_soc_floor(self):
        """soc_floor (#1348) reaches naive-mpc-optim unchanged; shape and range are
        checked in Optimization.perform_optimization. dayahead-optim does not use it."""
        floor = [None, [None, 0.6, 0.6]]
        params_out, _, _, _ = await self._treat_soc_runtime(
            {"prediction_horizon": 10, "soc_floor": floor}
        )
        self.assertEqual(orjson.loads(params_out)["passed_data"].get("soc_floor"), floor)
        params_out, _, _, _ = await self._treat_soc_runtime({"soc_floor": floor}, "dayahead-optim")
        self.assertIsNone(orjson.loads(params_out)["passed_data"].get("soc_floor"))

    async def test_treat_runtimeparams_rejects_soc_floor_above_one(self):
        """A percentage in soc_floor fails before the solver like soc_target (#935)."""
        for value, expected in (
            ([0.5, 60], "soc_floor[1]=60"),
            ([None, [0.5, 60]], "soc_floor[1][1]=60"),
        ):
            with self.subTest(expected=expected):
                with self.assertRaises(utils.SocFractionError) as ctx:
                    await self._treat_soc_runtime({"prediction_horizon": 10, "soc_floor": value})
                self.assertIn(expected, str(ctx.exception))

    async def test_treat_runtimeparams_rejects_configured_soc_without_runtime(self):
        """A percentage saved in the plant config fails even when the request adds nothing."""
        params = await TestUtils.get_test_params()
        params["plant_conf"]["battery_maximum_state_of_charge"] = 90
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        with self.assertRaises(utils.SocFractionError) as ctx:
            await treat_runtimeparams(
                None,
                params_json,
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                "dayahead-optim",
                logger,
                emhass_conf,
            )
        self.assertIn("battery_maximum_state_of_charge=90", str(ctx.exception))

    async def test_treat_runtimeparams_ignore_pv_feedback_during_curtailment(self):
        """Wiring for ignore_pv_feedback_during_curtailment runtime flag (#818).

        The read site in forecast.py reads from params["passed_data"]; this
        test pins the runtime → passed_data path for the four realistic input
        shapes: missing key (default False), JSON bool true, string "true",
        string "false". The string cases document the bool() coerce behaviour.
        """
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)

        async def run(runtimeparams_dict):
            runtimeparams_json = orjson.dumps(runtimeparams_dict).decode("utf-8")
            params_out, _, _, _ = await treat_runtimeparams(
                runtimeparams_json,
                params_json,
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                "naive-mpc-optim",
                logger,
                emhass_conf,
            )
            return orjson.loads(params_out)

        # Case 1: key absent -> default False
        out = await run({"prediction_horizon": 10})
        self.assertIs(out["passed_data"]["ignore_pv_feedback_during_curtailment"], False)

        # Case 2: JSON bool true -> True
        out = await run({"prediction_horizon": 10, "ignore_pv_feedback_during_curtailment": True})
        self.assertIs(out["passed_data"]["ignore_pv_feedback_during_curtailment"], True)

        # Case 3: string "true" -> bool() coerce -> True
        out = await run({"prediction_horizon": 10, "ignore_pv_feedback_during_curtailment": "true"})
        self.assertIs(out["passed_data"]["ignore_pv_feedback_during_curtailment"], True)

        # Case 4: string "false" -> bool() coerce -> True (Python bool("false") is True)
        # Documents the known limitation of bool() on non-empty strings;
        # JSON bool transport is the supported shape.
        out = await run(
            {"prediction_horizon": 10, "ignore_pv_feedback_during_curtailment": "false"}
        )
        self.assertIs(out["passed_data"]["ignore_pv_feedback_during_curtailment"], True)

    async def test_treat_runtimeparams_handles_string_null_heat_topology(self):
        """String "null" heat_topology must not crash; warning logged; no compiled fields merged."""
        params = await TestUtils.get_test_params()
        params["optim_conf"]["heat_topology"] = "null"
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        original_num_loads = optim_conf["number_of_deferrable_loads"]

        runtimeparams_json = orjson.dumps({}).decode("utf-8")

        with self.assertLogs(logger, level="WARNING") as log_cm:
            _, _, optim_conf_out, _ = await treat_runtimeparams(
                runtimeparams_json,
                params_json,
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                "dayahead-optim",
                logger,
                emhass_conf,
            )

        self.assertEqual(optim_conf_out["number_of_deferrable_loads"], original_num_loads)
        self.assertTrue(any("heat_topology" in m for m in log_cm.output))

    async def test_treat_runtimeparams_compiles_valid_heat_topology(self):
        """Valid dict heat_topology is compiled and merged into optim_conf."""
        params = await TestUtils.get_test_params()
        topo = {
            "sources": [
                {
                    "id": "boiler",
                    "type": "gas",
                    "efficiency": 0.9,
                    "nominal_power": 10000,
                    "min_power": 2000,
                }
            ],
            "storage": [
                {
                    "id": "tank",
                    "volume": 0.1,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [60] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "boiler", "to": "tank"}],
        }
        params["optim_conf"]["heat_topology"] = topo
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)

        runtimeparams_json = orjson.dumps({}).decode("utf-8")
        _, _, optim_conf_out, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )

        self.assertEqual(optim_conf_out["number_of_deferrable_loads"], 1)
        self.assertEqual(len(optim_conf_out["def_load_config"]), 1)

    async def test_treat_runtimeparams_heat_topology_startup_penalty_survives(self):
        """A source's startup_penalty/max_startups survive compilation into
        optim_conf. The compiler is the authority for these per-load arrays
        (it always overrides them), so a regression that zeroed them would
        silently disable anti-short-cycling for every heat_topology user."""
        params = await TestUtils.get_test_params()
        topo = {
            "sources": [
                {
                    "id": "boiler",
                    "type": "gas",
                    "efficiency": 0.9,
                    "nominal_power": 38000,
                    "min_power": 4400,
                    "startup_penalty": 0.3,
                    "max_startups": 2,
                }
            ],
            "storage": [
                {
                    "id": "tank",
                    "volume": 0.1,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [60] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "boiler", "to": "tank"}],
        }
        params["optim_conf"]["heat_topology"] = topo
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)

        runtimeparams_json = orjson.dumps({}).decode("utf-8")
        _, _, optim_conf_out, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )

        self.assertEqual(optim_conf_out["set_deferrable_startup_penalty"], [0.3])
        self.assertEqual(optim_conf_out["set_deferrable_max_startups"], [2])

    @staticmethod
    def _hp_booster_extend_topo(extend):
        """HP + booster feeding one DHW tank, with a mutex actuator group."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 3500,
                },
                {"id": "booster", "type": "electric", "efficiency": 1.0, "nominal_power": 3000},
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 48,
                    "min_temperature": [45] * 48,
                    "max_temperature": [65] * 48,
                }
            ],
            "flows": [{"from": "hp", "to": "dhw"}, {"from": "booster", "to": "dhw"}],
            "actuator_groups": [
                {"flows": [["hp", "dhw"], ["booster", "dhw"]], "mutual_exclusion": True}
            ],
        }
        if extend:
            topo["extend_deferrable_loads"] = True
        return topo

    async def test_treat_runtimeparams_heat_topology_extend_appends_loads(self):
        """extend_deferrable_loads keeps the configured loads and appends the
        topology loads after them, shifting tank load_ids and group names."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        original_num = optim_conf["number_of_deferrable_loads"]
        original_nominal = list(optim_conf["nominal_power_of_deferrable_loads"])

        runtimeparams_json = orjson.dumps(
            {"heat_topology": self._hp_booster_extend_topo(extend=True)}
        ).decode("utf-8")
        _, _, out, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )

        self.assertEqual(out["number_of_deferrable_loads"], original_num + 2)
        # User loads untouched, topology loads appended
        self.assertEqual(out["nominal_power_of_deferrable_loads"][:original_num], original_nominal)
        self.assertEqual(out["nominal_power_of_deferrable_loads"][original_num:], [3500.0, 3000.0])
        # Compiled load references shifted by the user's load count
        self.assertEqual(
            out["shared_thermal_tanks"][0]["load_ids"],
            [original_num, original_num + 1],
        )
        self.assertEqual(
            out["deferrable_load_groups"][0]["names"],
            [f"deferrable{original_num}", f"deferrable{original_num + 1}"],
        )
        # Per-load arrays all sized to the new count; padded slots get defaults
        for key in (
            "treat_deferrable_load_as_semi_cont",
            "set_deferrable_load_single_constant",
            "cost_forecast_per_deferrable_load",
            "is_electric_load",
            "def_load_config",
        ):
            self.assertEqual(len(out[key]), original_num + 2, key)
        self.assertEqual(out["is_electric_load"], [True] * (original_num + 2))
        self.assertIn("thermal_source", out["def_load_config"][original_num])

    async def test_heat_topology_extend_keeps_compiled_values_under_runtime_scalars(self):
        """In extend mode a runtime scalar applies to the user's own loads only:
        the appended topology loads keep their compiled ratings and get no
        minimum on/off time. Before, the scalar was broadcast over every load,
        so a 3000 W runtime nominal power overwrote a 3500 W heat pump."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        n_user = optim_conf["number_of_deferrable_loads"]
        runtimeparams_json = orjson.dumps(
            {
                "heat_topology": self._hp_booster_extend_topo(extend=True),
                "nominal_power_of_deferrable_loads": 1234,
                "def_minimum_on_time": 2,
            }
        ).decode("utf-8")
        _, _, out, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )
        self.assertEqual(out["nominal_power_of_deferrable_loads"][:n_user], [1234] * n_user)
        self.assertEqual(out["nominal_power_of_deferrable_loads"][n_user:], [3500.0, 3000.0])
        self.assertEqual(out["def_minimum_on_time"][:n_user], [2] * n_user)
        self.assertEqual(out["def_minimum_on_time"][n_user:], [0, 0])

    async def test_heat_topology_extend_pads_operating_timesteps_for_mpc(self):
        """A runtime operating_timesteps_of_each_deferrable_load covers the user's
        loads; extend mode appends 0 for the topology loads in optim_conf and in
        passed_data, which naive-mpc-optim reads. A short array made the
        optimizer index past its end."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        n_user = optim_conf["number_of_deferrable_loads"]
        runtimeparams_json = orjson.dumps(
            {
                "heat_topology": self._hp_booster_extend_topo(extend=True),
                "prediction_horizon": 10,
                "operating_timesteps_of_each_deferrable_load": [4] * n_user,
            }
        ).decode("utf-8")
        params_out, _, out, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "naive-mpc-optim",
            logger,
            emhass_conf,
        )
        expected = [4] * n_user + [0, 0]
        self.assertEqual(out["operating_timesteps_of_each_deferrable_load"], expected)
        passed = orjson.loads(params_out)["passed_data"]
        self.assertEqual(passed["operating_timesteps_of_each_deferrable_load"], expected)

    async def test_heat_topology_extend_does_not_leak_minimum_times(self):
        """A def_minimum_on/off_time array longer than the user's load count must
        not leak its extra entries onto the appended topology loads."""
        params = await TestUtils.get_test_params()
        original_num = params["optim_conf"]["number_of_deferrable_loads"]
        params["optim_conf"]["def_minimum_on_time"] = [3] * (original_num + 4)
        params["optim_conf"]["def_minimum_off_time"] = [2] * (original_num + 4)
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        runtimeparams_json = orjson.dumps(
            {"heat_topology": self._hp_booster_extend_topo(extend=True)}
        ).decode("utf-8")
        _, _, out, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )
        self.assertEqual(out["def_minimum_on_time"], [3] * original_num + [0, 0])
        self.assertEqual(out["def_minimum_off_time"], [2] * original_num + [0, 0])

    def test_compile_heat_topology_rejects_unusable_series_and_groups(self):
        """Values the optimizer cannot use are rejected at compile (and so at
        save) instead of failing the next run: a non-numeric profile or cost
        track, an actuator group without flows, and a combined power limit that
        is not positive."""

        def topo(**overrides):
            base = {
                "sources": [
                    {
                        "id": "gas",
                        "type": "gas",
                        "efficiency": 0.9,
                        "nominal_power": 20000,
                        "cost_track": "gas",
                    }
                ],
                "storage": [{"id": "dhw", "volume": 0.2, "start_temperature": 50}],
                "flows": [{"from": "gas", "to": "dhw"}],
                "cost_tracks": {"gas": [0.1] * 4},
            }
            base.update(overrides)
            return base

        for case, topology, field in (
            (
                "profile with text",
                topo(
                    consumers=[
                        {"id": "c", "target": "dhw", "type": "profile", "profile": [1.0, "x"]}
                    ]
                ),
                "consumers[0]",
            ),
            (
                "profile as a string",
                topo(consumers=[{"id": "c", "target": "dhw", "type": "profile", "profile": "12"}]),
                "consumers[0]",
            ),
            ("cost track with text", topo(cost_tracks={"gas": [0.1, "x"]}), "cost_tracks"),
            (
                "group without flows",
                topo(actuator_groups=[{"flows": [], "mutual_exclusion": True}]),
                "actuator_groups[0]",
            ),
            (
                "zero combined power",
                topo(actuator_groups=[{"flows": [["gas", "dhw"]], "max_combined_power": 0}]),
                "max_combined_power",
            ),
            (
                "negative combined power",
                topo(actuator_groups=[{"flows": [["gas", "dhw"]], "max_combined_power": -5}]),
                "max_combined_power",
            ),
        ):
            with self.subTest(case=case), self.assertRaisesRegex(ValueError, re.escape(field)):
                utils.compile_heat_topology(topology)
        # The valid base still compiles, with a positive limit on a real group.
        out = utils.compile_heat_topology(
            topo(actuator_groups=[{"flows": [["gas", "dhw"]], "max_combined_power": 15000}])
        )
        self.assertEqual(out["deferrable_load_groups"][0]["max_power"], 15000.0)

    def test_compile_heat_topology_rejects_unusable_storage_and_transfers(self):
        """A storage without volume or thermal_mass, a non-positive capacity, or a
        non-positive transfer field is rejected by the compiler (so the config save
        refuses it), not at the next optimization run."""

        def topo(storage_extra=None, transfer_extra=None):
            house = {
                "id": "house",
                "thermal_mass": 8,
                "loss_coefficient": 0.25,
                "start_temperature": 20,
                "min_temperature": [19] * 4,
                "max_temperature": [22] * 4,
            }
            buffer = {
                "id": "buffer",
                "volume": 0.3,
                "start_temperature": 40,
                "min_temperature": [30] * 4,
                "max_temperature": [55] * 4,
            }
            buffer.update(storage_extra or {})
            transfer = {"from": "buffer", "to": "house", **(transfer_extra or {})}
            return {
                "sources": [
                    {"id": "e", "type": "electric", "efficiency": 1.0, "nominal_power": 3000}
                ],
                "storage": [buffer, house],
                "flows": [{"from": "e", "to": "buffer"}, transfer],
            }

        utils.compile_heat_topology(topo())  # the valid baseline compiles
        for storage_extra, transfer_extra, field in (
            ({"volume": None}, None, "volume"),
            ({"volume": -0.1}, None, "volume"),
            ({"heat_capacity": 0}, None, "heat_capacity"),
            (None, {"max_transfer_power": -5}, "max_transfer_power"),
            (None, {"transfer_coefficient": float("nan")}, "transfer_coefficient"),
        ):
            with self.subTest(field=field, storage=storage_extra, transfer=transfer_extra):
                topology = topo(storage_extra, transfer_extra)
                with self.assertRaisesRegex(ValueError, field):
                    utils.compile_heat_topology(topology)

    def test_compile_heat_topology_rejects_bad_zone_values(self):
        """Zone physics fields must be finite numbers in their physical range, or
        the topology fails at save time instead of in every optimization run."""

        def topo(**zone):
            return {
                "sources": [
                    {"id": "gas", "type": "gas", "efficiency": 0.9, "nominal_power": 20000}
                ],
                "storage": [{"id": "room", "start_temperature": 20, "thermal_mass": 5.0, **zone}],
                "flows": [{"from": "gas", "to": "room"}],
            }

        for field, value in (
            ("thermal_mass", float("nan")),
            ("thermal_mass", 0.0),
            ("loss_coefficient", -0.1),
            ("loss_coefficient", float("inf")),
            ("thermal_inertia", -1.0),
            ("window_area", -2.0),
            ("shgc", 1.5),
            ("shgc", True),
            ("window_area", "big"),
            ("internal_gains_factor", -0.1),
            ("internal_gains_factor", 1.5),
        ):
            with self.subTest(field=field, value=value):
                topology = topo(**{field: value})
                with self.assertRaisesRegex(ValueError, field):
                    utils.compile_heat_topology(topology)
        compiled = utils.compile_heat_topology(
            topo(
                loss_coefficient=0.2,
                thermal_inertia=0.0,
                window_area=4.0,
                shgc=0.6,
                internal_gains_factor=0.7,
            )
        )
        self.assertEqual(compiled["shared_thermal_tanks"][0]["shgc"], 0.6)
        self.assertEqual(compiled["shared_thermal_tanks"][0]["internal_gains_factor"], 0.7)

    def test_compile_heat_topology_rejects_colliding_transfer_columns(self):
        """Each transfer publishes P_transfer_<from>_<to>; two pairs that give the
        same column name would overwrite each other's schedule."""
        storage = [
            {"id": sid, "volume": 0.1, "start_temperature": 40} for sid in ("a", "a_b", "b_c", "c")
        ]
        topo = {
            "sources": [{"id": "gas", "type": "gas", "efficiency": 0.9, "nominal_power": 20000}],
            "storage": storage,
            "flows": [
                {"from": "gas", "to": "a"},
                {"from": "a_b", "to": "c", "transfer_coefficient": 0.3},
                {"from": "a", "to": "b_c", "transfer_coefficient": 0.3},
            ],
        }
        with self.assertRaisesRegex(ValueError, "P_transfer_a_b_c"):
            utils.compile_heat_topology(topo)

    def test_compile_heat_topology_rejects_a_duplicate_transfer(self):
        """Two storage-to-storage flows with the same ends would be counted twice
        in the heat balances but published once."""
        topo = {
            "sources": [{"id": "gas", "type": "gas", "efficiency": 0.9, "nominal_power": 20000}],
            "storage": [
                {"id": "buffer", "volume": 0.1, "start_temperature": 40},
                {
                    "id": "room",
                    "thermal_mass": 5.0,
                    "loss_coefficient": 0.2,
                    "start_temperature": 20,
                },
            ],
            "flows": [
                {"from": "gas", "to": "buffer"},
                {"from": "buffer", "to": "room", "transfer_coefficient": 0.3},
                {"from": "buffer", "to": "room", "transfer_coefficient": 0.3},
            ],
        }
        with self.assertRaisesRegex(ValueError, "buffer->room"):
            utils.compile_heat_topology(topo)

    def test_cool_source_with_heating_curve_keeps_working(self):
        """A sense='cool' source configured with heating_curve (the only curve key
        before cooling_curve existed) must keep using it."""
        curve = {"slope": 0.5, "offset": 20, "min_supply": 7, "max_supply": 18}
        outdoor = np.array([25.0, 30.0, 35.0])
        cops = utils.resolve_thermal_battery_cop(
            {"sense": "cool", "heating_curve": curve, "carnot_efficiency": 0.4}, outdoor
        )
        expected = utils.calculate_cop_heatpump(
            supply_temperature=utils.apply_heating_curve(curve, outdoor),
            carnot_efficiency=0.4,
            outdoor_temperature_forecast=outdoor,
            mode="cool",
        )
        np.testing.assert_allclose(cops, expected)

    def test_compile_heat_topology_rejects_wrong_types(self):
        """Wrong top-level types raise the documented ValueError instead of an
        AttributeError, and a string extend flag is not treated as true."""
        for topology, field in (
            ({"sources": [], "flows": "x"}, "flows"),
            ({"sources": {"id": "hp"}}, "sources"),
            ({"sources": [], "cost_tracks": ["gas"]}, "cost_tracks"),
            ({"sources": [], "extend_deferrable_loads": "false"}, "extend_deferrable_loads"),
            # A falsey value of the wrong type is still the wrong type.
            ({"sources": [], "flows": ""}, "flows"),
            ({"sources": [], "storage": 0}, "storage"),
            ({"sources": [], "cost_tracks": ""}, "cost_tracks"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, f"heat_topology.{field}"):
                    utils.compile_heat_topology(topology)

    async def test_treat_runtimeparams_heat_topology_replace_stays_default(self):
        """Without the flag the compiler keeps today's replace behaviour:
        the topology defines the whole load set, indices start at 0."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)

        runtimeparams_json = orjson.dumps(
            {"heat_topology": self._hp_booster_extend_topo(extend=False)}
        ).decode("utf-8")
        _, _, out, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )

        self.assertEqual(out["number_of_deferrable_loads"], 2)
        self.assertEqual(out["shared_thermal_tanks"][0]["load_ids"], [0, 1])
        self.assertEqual(out["deferrable_load_groups"][0]["names"], ["deferrable0", "deferrable1"])

    @staticmethod
    async def _run_treat_runtimeparams(runtimeparams_dict, set_type="naive-mpc-optim"):
        """Helper: run treat_runtimeparams with default params and the given
        runtime dict; return the resulting optim_conf."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        runtimeparams_json = orjson.dumps(runtimeparams_dict).decode("utf-8")
        _, _, optim_conf_out, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        return optim_conf_out

    @staticmethod
    def _manual_tank(start_temperature=50.0):
        return {
            "id": "dhw",
            "load_ids": [0, 1],
            "volume": 0.2,
            "start_temperature": start_temperature,
            "min_temperatures": [45.0] * 48,
            "max_temperatures": [65.0] * 48,
        }

    async def test_treat_runtimeparams_shared_thermal_tanks_rejects_bad_members(self):
        """Runtime tanks whose load_ids are not a list of whole numbers within the
        configured loads, or whose ids repeat, are ignored with a warning: a
        scalar crashed, a string could select the wrong load, and an index past
        the last load broke the solve."""
        two_loads = [
            {"thermal_source": {"efficiency": 1.0}},
            {"thermal_source": {"efficiency": 1.0}},
        ]
        bad_cases = {
            "scalar": [dict(self._manual_tank(), load_ids=0)],
            "string": [dict(self._manual_tank(), load_ids=["0"])],
            "bool": [dict(self._manual_tank(), load_ids=[True])],
            "out of range": [dict(self._manual_tank(), load_ids=[0, 5])],
            "duplicate tank id": [
                dict(self._manual_tank(), load_ids=[0]),
                dict(self._manual_tank(), load_ids=[1]),
            ],
        }
        for case, tanks in bad_cases.items():
            with self.subTest(case=case), self.assertLogs(logger, level="WARNING"):
                out = await self._run_treat_runtimeparams(
                    {"def_load_config": two_loads, "shared_thermal_tanks": tanks}
                )
                self.assertFalse(out.get("shared_thermal_tanks"))
        out = await self._run_treat_runtimeparams(
            {"def_load_config": two_loads, "shared_thermal_tanks": [self._manual_tank()]}
        )
        self.assertEqual(out["shared_thermal_tanks"][0]["load_ids"], [0, 1])

    async def test_treat_runtimeparams_start_temperature_matches_ids_as_text(self):
        """A JSON object key is always a string, so a tank with a numeric id is
        matched by its text; a boolean is not a temperature and is ignored."""
        tank = dict(self._manual_tank(start_temperature=50.0), id=7)
        out = await self._run_treat_runtimeparams(
            {"shared_thermal_tanks": [tank], "shared_tank_start_temperatures": {"7": 41.0}}
        )
        self.assertEqual(out["shared_thermal_tanks"][0]["start_temperature"], 41.0)
        with self.assertLogs(logger, level="WARNING"):
            out = await self._run_treat_runtimeparams(
                {
                    "shared_thermal_tanks": [self._manual_tank(start_temperature=50.0)],
                    "shared_tank_start_temperatures": {"dhw": True},
                }
            )
        self.assertEqual(out["shared_thermal_tanks"][0]["start_temperature"], 50.0)

    async def _run_treat_runtimeparams_dict(self, runtimeparams, set_type="naive-mpc-optim"):
        """Like _run_treat_runtimeparams, but passes the dict as is (no JSON
        round trip), so values JSON cannot carry, like huge integers, reach it."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        _, _, optim_conf_out, _ = await treat_runtimeparams(
            runtimeparams,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            set_type,
            logger,
            emhass_conf,
        )
        return optim_conf_out

    async def test_runtime_tanks_and_start_temperatures_reject_huge_integers(self):
        """An integer too large for a float is rejected with a warning instead of
        an OverflowError that aborts the request."""
        huge = 10**400
        with self.assertLogs(logger, level="WARNING"):
            out = await self._run_treat_runtimeparams_dict(
                {"shared_thermal_tanks": [dict(self._manual_tank(), load_ids=[0, huge])]}
            )
        self.assertFalse(out.get("shared_thermal_tanks"))
        with self.assertLogs(logger, level="WARNING"):
            out = await self._run_treat_runtimeparams_dict(
                {
                    "shared_thermal_tanks": [self._manual_tank(start_temperature=50.0)],
                    "shared_tank_start_temperatures": {"dhw": huge},
                }
            )
        self.assertEqual(out["shared_thermal_tanks"][0]["start_temperature"], 50.0)
        with self.assertLogs(logger, level="WARNING"):
            out = await self._run_treat_runtimeparams_dict(
                {
                    "shared_thermal_tanks": [self._manual_tank(start_temperature=50.0)],
                    "shared_tank_prior_heat": {"dhw": [huge]},
                }
            )
        self.assertNotIn("prior_heat", out["shared_thermal_tanks"][0])

    async def test_heat_topology_extend_pads_runtime_state_arrays(self):
        """Runtime state given for the user's loads gets the defaults for the
        appended topology loads (off, no elapsed time, no power), so every array
        matches the final load count; an array that already covers every load is
        kept as is."""
        params = await TestUtils.get_test_params()
        n_user = params["optim_conf"]["number_of_deferrable_loads"]
        out = await self._run_treat_runtimeparams(
            {
                "heat_topology": self._hp_booster_extend_topo(extend=True),
                "prediction_horizon": 10,
                "def_current_state": [True] * n_user,
                "def_current_on_timesteps": [3] * n_user,
                "def_current_off_timesteps": [2] * n_user,
                "def_current_power": [500.0] * n_user,
                "def_current_operating_timesteps": [1] * n_user,
            }
        )
        self.assertEqual(out["def_current_state"], [True] * n_user + [False, False])
        self.assertEqual(out["def_current_on_timesteps"], [3] * n_user + [0, 0])
        self.assertEqual(out["def_current_off_timesteps"], [2] * n_user + [0, 0])
        self.assertEqual(out["def_current_power"], [500.0] * n_user + [0.0, 0.0])
        self.assertEqual(out["def_current_operating_timesteps"], [1] * n_user + [0, 0])
        full = [True] * n_user + [True, False]
        out = await self._run_treat_runtimeparams(
            {
                "heat_topology": self._hp_booster_extend_topo(extend=True),
                "prediction_horizon": 10,
                "def_current_state": full,
            }
        )
        self.assertEqual(out["def_current_state"], full)

    async def test_heat_topology_extend_keeps_compiled_values_under_short_runtime_lists(self):
        """A runtime per-load list that covers only the user's loads keeps the
        compiled values of the appended topology loads."""
        params = await TestUtils.get_test_params()
        n_user = params["optim_conf"]["number_of_deferrable_loads"]
        out = await self._run_treat_runtimeparams(
            {
                "heat_topology": self._hp_booster_extend_topo(extend=True),
                "nominal_power_of_deferrable_loads": [1234] * n_user,
                "def_minimum_on_time": [2] * n_user,
            },
            set_type="dayahead-optim",
        )
        self.assertEqual(out["nominal_power_of_deferrable_loads"][:n_user], [1234] * n_user)
        self.assertEqual(out["nominal_power_of_deferrable_loads"][n_user:], [3500.0, 3000.0])
        self.assertEqual(out["def_minimum_on_time"][n_user:], [0, 0])

    async def test_heat_topology_extend_rejects_a_tank_id_used_twice(self):
        """In extend mode the kept runtime tanks and the compiled ones share one
        list; two tanks with the same id would both take that id's start
        temperature, so the combination is rejected."""
        runtimeparams = {
            "def_load_config": [
                {"thermal_source": {"efficiency": 1.0}},
                {"thermal_source": {"efficiency": 1.0}},
            ],
            "shared_thermal_tanks": [self._manual_tank()],
            "heat_topology": self._hp_booster_extend_topo(extend=True),
        }
        with self.assertRaisesRegex(ValueError, "dhw"):
            await self._run_treat_runtimeparams(runtimeparams)

    async def test_treat_runtimeparams_shared_thermal_tanks_runtime(self):
        """shared_thermal_tanks passed at runtime lands in optim_conf: the
        manual flat alternative to heat_topology (issue #539), so tanks can be
        combined with arbitrary other deferrable loads and refreshed per run."""
        out = await self._run_treat_runtimeparams(
            {
                "def_load_config": [
                    {"thermal_source": {"supply_temperature": 55.0, "carnot_efficiency": 0.4}},
                    {"thermal_source": {"efficiency": 1.0}},
                ],
                "shared_thermal_tanks": [self._manual_tank()],
            }
        )
        self.assertEqual(len(out["shared_thermal_tanks"]), 1)
        self.assertEqual(out["shared_thermal_tanks"][0]["id"], "dhw")
        self.assertEqual(out["shared_thermal_tanks"][0]["start_temperature"], 50.0)
        self.assertEqual(out["number_of_deferrable_loads"], 2)

    async def test_treat_runtimeparams_shared_thermal_tanks_rejects_garbage(self):
        """A non-list (e.g. an accidentally stringified payload) is ignored
        with a warning instead of crashing the optimizer later."""
        with self.assertLogs(logger, level="WARNING") as log_cm:
            out = await self._run_treat_runtimeparams({"shared_thermal_tanks": "[{'id': 'dhw'}]"})
        self.assertTrue(any("shared_thermal_tanks" in m for m in log_cm.output))
        self.assertFalse(out.get("shared_thermal_tanks"))

    async def test_treat_runtimeparams_shared_tank_start_temperature_patch(self):
        """shared_tank_start_temperatures patches a manual tank by id; unknown
        ids and non-numeric values warn and are skipped."""
        with self.assertLogs(logger, level="WARNING") as log_cm:
            out = await self._run_treat_runtimeparams(
                {
                    "shared_thermal_tanks": [self._manual_tank(start_temperature=50.0)],
                    "shared_tank_start_temperatures": {
                        "dhw": 48.5,
                        "no_such_tank": 30.0,
                        # non-numeric for a KNOWN id requires a second tank
                    },
                }
            )
        self.assertEqual(out["shared_thermal_tanks"][0]["start_temperature"], 48.5)
        self.assertTrue(any("no_such_tank" in m for m in log_cm.output))

    async def test_treat_runtimeparams_shared_tank_start_temperature_non_numeric(self):
        """A non-numeric override for a known tank id warns and keeps the
        configured start_temperature."""
        with self.assertLogs(logger, level="WARNING") as log_cm:
            out = await self._run_treat_runtimeparams(
                {
                    "shared_thermal_tanks": [self._manual_tank(start_temperature=50.0)],
                    "shared_tank_start_temperatures": {"dhw": "warm-ish"},
                }
            )
        self.assertEqual(out["shared_thermal_tanks"][0]["start_temperature"], 50.0)
        self.assertTrue(any("not numeric" in m for m in log_cm.output))

    async def test_treat_runtimeparams_shared_tank_start_temperature_non_finite(self):
        """A non-finite override (e.g. a sensor reading "nan" or "inf") warns
        and keeps the configured start_temperature: NaN would erase the
        initial-state constraint."""
        for bad in ("nan", "inf", float("nan")):
            with self.subTest(value=bad), self.assertLogs(logger, level="WARNING"):
                out = await self._run_treat_runtimeparams(
                    {
                        "shared_thermal_tanks": [self._manual_tank(start_temperature=50.0)],
                        "shared_tank_start_temperatures": {"dhw": bad},
                    }
                )
                self.assertEqual(out["shared_thermal_tanks"][0]["start_temperature"], 50.0)

    async def test_treat_runtimeparams_shared_thermal_tanks_rejects_duplicate_members(self):
        """A runtime tank that lists the same load twice would count that source's
        heat twice while its electricity is counted once: the tank list is
        ignored with a warning."""
        # The optimizer reads members with int(), so 0, 0.0 and "00" are the
        # same load.
        for ids in ([0, 0], [0, 0.0], [0, "00"]):
            tank = self._manual_tank()
            tank["load_ids"] = ids
            with self.subTest(load_ids=ids), self.assertLogs(logger, level="WARNING") as log_cm:
                out = await self._run_treat_runtimeparams(
                    {
                        "def_load_config": [{"thermal_source": {"efficiency": 1.0}}],
                        "shared_thermal_tanks": [tank],
                    }
                )
                self.assertFalse(out.get("shared_thermal_tanks"))
                self.assertTrue(any("load_ids" in m for m in log_cm.output))

    async def test_treat_runtimeparams_shared_tank_prior_heat_patch(self):
        """shared_tank_prior_heat feeds the lag model's initial condition (thermal
        kWh already in flight from previous MPC runs) by tank id."""
        out = await self._run_treat_runtimeparams(
            {
                "shared_thermal_tanks": [self._manual_tank(start_temperature=50.0)],
                "shared_tank_prior_heat": {"dhw": [0.4, 1.2]},
            }
        )
        self.assertEqual(out["shared_thermal_tanks"][0]["prior_heat"], [0.4, 1.2])

    async def test_treat_runtimeparams_shared_tank_prior_heat_rejects_bad_feeds(self):
        """A stale or malformed feed must degrade to the previous cold-start
        behaviour (no prior_heat) with a warning, never a wrong-but-plausible plan."""
        for payload, needle in (
            ({"no_such_tank": [1.0]}, "no_such_tank"),
            ({"dhw": "1.0,2.0"}, "must be a list"),
            ({"dhw": [1.0, "warm"]}, "not all numeric"),
            ({"dhw": [-1.0, 2.0]}, ">= 0"),
            # A boolean is not heat (float(True) would be 1.0).
            ({"dhw": [True, 1.0]}, "not all numeric"),
        ):
            with self.assertLogs(logger, level="WARNING") as log_cm:
                out = await self._run_treat_runtimeparams(
                    {
                        "shared_thermal_tanks": [self._manual_tank(start_temperature=50.0)],
                        "shared_tank_prior_heat": payload,
                    }
                )
            self.assertNotIn("prior_heat", out["shared_thermal_tanks"][0])
            self.assertTrue(any(needle in m for m in log_cm.output), f"expected {needle!r} warning")

    async def test_treat_runtimeparams_shared_tank_prior_heat_matches_ids_as_text(self):
        """JSON object keys are always strings, so a tank with a numeric id is
        matched by its text form, as shared_tank_start_temperatures does."""
        tank = self._manual_tank(start_temperature=50.0)
        tank["id"] = 0
        out = await self._run_treat_runtimeparams(
            {
                "shared_thermal_tanks": [tank],
                "shared_tank_prior_heat": {"0": [0.4, 1.2]},
            }
        )
        self.assertEqual(out["shared_thermal_tanks"][0]["prior_heat"], [0.4, 1.2])

    async def test_treat_runtimeparams_bad_prior_heat_starts_the_tank_cold(self):
        """A malformed runtime value replaces a configured prior_heat with none, so
        the tank starts cold for the run instead of using stale heat."""
        tank = self._manual_tank(start_temperature=50.0)
        tank["prior_heat"] = [2.0, 2.0]
        with self.assertLogs(logger, level="WARNING") as log_cm:
            out = await self._run_treat_runtimeparams(
                {"shared_thermal_tanks": [tank], "shared_tank_prior_heat": {"dhw": "warm"}}
            )
        self.assertNotIn("prior_heat", out["shared_thermal_tanks"][0])
        self.assertTrue(any("starts cold" in m for m in log_cm.output), log_cm.output)

    async def test_treat_runtimeparams_prior_heat_ambiguous_ids_are_ignored(self):
        """Storage ids 0 and "0" pass the topology compiler (it compares raw ids)
        but read the same as a JSON key: the value is applied to neither."""
        storage = {"thermal_mass": 8.0, "thermal_inertia": 1.0, "start_temperature": 20.0}
        topo = {
            "sources": [
                {"id": "hp", "type": "heatpump", "nominal_power": 3000, "supply_temperature": 45}
            ],
            "storage": [{"id": 0, **storage}, {"id": "0", **storage}],
            "flows": [{"from": "hp", "to": 0}, {"from": "hp", "to": "0"}],
        }
        with self.assertLogs(logger, level="WARNING") as log_cm:
            out = await self._run_treat_runtimeparams(
                {"heat_topology": topo, "shared_tank_prior_heat": {"0": [1.0]}}
            )
        tanks = out["shared_thermal_tanks"]
        self.assertEqual(len(tanks), 2)
        self.assertTrue(all("prior_heat" not in t for t in tanks))
        self.assertTrue(any("read the same" in m for m in log_cm.output), log_cm.output)

    async def test_compile_heat_topology_passes_prior_heat_through(self):
        """prior_heat is a per-step list, so the compiler must pass it through
        unconverted (the sibling zone keys are coerced to scalar floats)."""
        topo = {
            "sources": [
                {"id": "hp", "type": "heatpump", "nominal_power": 3000, "supply_temperature": 45}
            ],
            "storage": [
                {
                    "id": "zone",
                    "thermal_mass": 8.0,
                    "thermal_inertia": 1.0,
                    "prior_heat": [0.5, 1.5],
                    "start_temperature": 20.0,
                }
            ],
            "flows": [{"from": "hp", "to": "zone"}],
        }
        compiled = utils.compile_heat_topology(topo)
        tank = compiled["shared_thermal_tanks"][0]
        self.assertEqual(tank["prior_heat"], [0.5, 1.5])
        self.assertEqual(tank["thermal_inertia"], 1.0)

    async def test_treat_runtimeparams_shared_tank_start_temperature_patches_compiled(self):
        """The override applies AFTER the heat_topology compile, so a tank that
        only exists as compiled topology output is patched too."""
        topo = {
            "sources": [{"id": "boiler", "type": "gas", "efficiency": 0.9, "nominal_power": 10000}],
            "storage": [
                {
                    "id": "tank",
                    "volume": 0.1,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [60] * 48,
                }
            ],
            "flows": [{"from": "boiler", "to": "tank"}],
        }
        out = await self._run_treat_runtimeparams(
            {
                "heat_topology": topo,
                "shared_tank_start_temperatures": {"tank": 41.0},
            }
        )
        self.assertEqual(out["shared_thermal_tanks"][0]["start_temperature"], 41.0)

    async def test_treat_runtimeparams_bool_coercion(self):
        """_cast_bool None-guard and scalar-padding paths must be covered.

        def_current_state=None hits `if value is None` in _cast_bool and the
        scalar else-branch (padded to n_loads).  set_deferrable_load_single_constant
        with a scalar bool hits its scalar else-branch identically.
        """
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        runtimeparams_json = orjson.dumps(
            {
                "def_current_state": None,
                "set_deferrable_load_single_constant": False,
            }
        ).decode("utf-8")
        _, _, optim_conf_out, _ = await utils.treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )
        n = len(optim_conf_out["nominal_power_of_deferrable_loads"])
        self.assertEqual(optim_conf_out["def_current_state"], [False] * n)
        self.assertEqual(optim_conf_out["set_deferrable_load_single_constant"], [False] * n)

    def test_param_to_config(self):
        """Test converting built params back to a flat config dictionary and masking secrets."""
        # Create a mock parameter dictionary with the required categories
        mock_param = {
            "retrieve_hass_conf": {
                "hass_url": "http://secret",  # This should be masked
                "optimization_time_step": 30,
                "time_zone": "Europe/Paris",
            },
            "optim_conf": {"set_use_battery": True, "costfun": "profit"},
            "plant_conf": {"battery_capacity": 10.0},
        }
        # Execute
        result_config = utils.param_to_config(mock_param, logger)
        # Verify structure was flattened correctly
        self.assertIn("optimization_time_step", result_config)
        self.assertIn("set_use_battery", result_config)
        self.assertIn("battery_capacity", result_config)
        # Verify secrets were excluded
        self.assertNotIn("hass_url", result_config)
        # Verify values transferred correctly
        self.assertEqual(result_config["costfun"], "profit")
        self.assertTrue(result_config["set_use_battery"])

    async def test_publish_ids_cover_loads_added_by_heat_topology(self):
        """The default per-load publish ids are built from the configured load
        count, before a heat_topology compile can raise it. They must be padded to
        the final count, or publish-data indexes past the end of the list."""
        params = await TestUtils.get_test_params()
        self.assertEqual(params["optim_conf"]["number_of_deferrable_loads"], 2)
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        topology = {
            "sources": [
                {"id": f"e{i}", "type": "electric", "nominal_power": 2000, "efficiency": 1.0}
                for i in range(3)
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 48,
                    "max_temperature": [65] * 48,
                }
            ],
            "flows": [{"from": f"e{i}", "to": "dhw"} for i in range(3)],
        }
        runtimeparams_json = orjson.dumps({"heat_topology": topology}).decode("utf-8")
        out_params, _, out_optim, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "naive-mpc-optim",
            logger,
            emhass_conf,
        )
        self.assertEqual(out_optim["number_of_deferrable_loads"], 3)
        passed = orjson.loads(out_params)["passed_data"]
        for key in (
            "custom_deferrable_forecast_id",
            "custom_deferrable_state_id",
            "custom_predicted_temperature_id",
            "custom_heating_demand_id",
        ):
            self.assertEqual(len(passed[key]), 3, key)
        self.assertEqual(
            passed["custom_deferrable_forecast_id"][2]["entity_id"], "sensor.p_deferrable2"
        )

    async def test_short_user_publish_id_list_is_padded_with_a_warning(self):
        """A publish id list the caller passes that is shorter than the load count
        is padded with the default names (publish-data would otherwise index past
        its end), and the padding is logged rather than silent."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        runtimeparams = {
            "custom_predicted_temperature_id": [
                {
                    "entity_id": "sensor.my_t0",
                    "unit_of_measurement": "°C",
                    "friendly_name": "T0",
                }
            ]
        }
        with self.assertLogs(logger, level="WARNING") as logs:
            out_params, _, _, _ = await treat_runtimeparams(
                orjson.dumps(runtimeparams).decode("utf-8"),
                params_json,
                retrieve_hass_conf,
                optim_conf,
                plant_conf,
                "naive-mpc-optim",
                logger,
                emhass_conf,
            )
        ids = orjson.loads(out_params)["passed_data"]["custom_predicted_temperature_id"]
        self.assertEqual([i["entity_id"] for i in ids], ["sensor.my_t0", "sensor.temp_predicted1"])
        self.assertTrue(
            any("custom_predicted_temperature_id has 1 entries" in m for m in logs.output)
        )

    async def test_runtime_custom_deferrable_state_id_is_applied(self):
        """custom_deferrable_state_id passed at runtime replaces the default
        command sensor ids, like custom_deferrable_forecast_id does for the power
        sensors (docs/publish_data.md)."""
        params = await TestUtils.get_test_params()
        self.assertEqual(params["optim_conf"]["number_of_deferrable_loads"], 2)
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        runtimeparams = {
            "custom_deferrable_state_id": [
                {
                    "entity_id": f"sensor.my_command{k}",
                    "device_class": "enum",
                    "unit_of_measurement": "",
                    "friendly_name": f"My command {k}",
                }
                for k in range(2)
            ]
        }
        out_params, _, _, _ = await treat_runtimeparams(
            orjson.dumps(runtimeparams).decode("utf-8"),
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "publish-data",
            logger,
            emhass_conf,
        )
        ids = orjson.loads(out_params)["passed_data"]["custom_deferrable_state_id"]
        self.assertEqual(ids, runtimeparams["custom_deferrable_state_id"])

    async def test_build_params_pads_def_minimum_on_off_time(self):
        """def_minimum_on_time / def_minimum_off_time must be padded to
        number_of_deferrable_loads like every sibling per-load array, so every
        load has an explicit entry (padded with 0, i.e. no minimum) instead of
        relying on optimization.py's silent out-of-range fallback."""
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        config["number_of_deferrable_loads"] = 3
        config["def_minimum_on_time"] = [3, 0]
        config["def_minimum_off_time"] = [2, 0]
        params = await utils.build_params(emhass_conf, {}, config, logger)
        self.assertEqual(params["optim_conf"]["def_minimum_on_time"], [3, 0, 0])
        self.assertEqual(params["optim_conf"]["def_minimum_off_time"], [2, 0, 0])

    async def test_cop_hx_approach_wired_through_config(self):
        """cop_hx_approach must follow the four-step add-parameter workflow like
        its cop_solver siblings: present in the canonical defaults + schema, and
        a user-configured value must reach optim_conf (it was previously read
        only via an inline .get() default, unreachable from any config file)."""
        import csv as csv_mod

        import meteorjson as _orjson

        defaults = _orjson.loads(open(emhass_conf["defaults_path"], "rb").read())
        self.assertIn("cop_hx_approach", defaults)
        self.assertEqual(defaults["cop_hx_approach"], 5.0)
        definitions = _orjson.loads(
            open(
                emhass_conf["root_path"] / "static" / "data" / "param_definitions.json", "rb"
            ).read()
        )
        self.assertIn("cop_hx_approach", definitions["System"])
        with open(emhass_conf["associations_path"]) as f:
            assoc_params = [row[2] for row in csv_mod.reader(f) if len(row) > 2]
        self.assertIn("cop_hx_approach", assoc_params)
        # A configured value flows into optim_conf
        config = await utils.build_config(emhass_conf, logger, emhass_conf["defaults_path"])
        config["cop_hx_approach"] = 3.5
        params = await utils.build_params(emhass_conf, {}, config, logger)
        self.assertEqual(params["optim_conf"]["cop_hx_approach"], 3.5)

    def test_check_def_loads(self):
        """Test padding of deferrable load parameter lists."""
        default_val = 5
        # Case 1: Needs padding (num_def_loads > list length)
        parameter = {"operating_hours": [3, 4]}
        result1 = utils.check_def_loads(4, parameter, default_val, "operating_hours", logger)
        self.assertEqual(len(result1), 4)
        self.assertEqual(result1, [3, 4, 5, 5])
        # Case 2: No padding needed (num_def_loads == list length)
        parameter = {"operating_hours": [3, 4]}  # Reset
        result2 = utils.check_def_loads(2, parameter, default_val, "operating_hours", logger)
        self.assertEqual(len(result2), 2)
        self.assertEqual(result2, [3, 4])
        # Case 3: Missing key -> fill with defaults instead of raising KeyError (#929)
        parameter = {"other_param": "test"}
        result3 = utils.check_def_loads(2, parameter, default_val, "missing_key", logger)
        self.assertEqual(result3, [5, 5])
        self.assertEqual(parameter["missing_key"], [5, 5])
        # Case 4: Explicit JSON null (None) -> fill with defaults, no crash
        parameter = {"deferrable_load_max_cost": None}
        result4 = utils.check_def_loads(3, parameter, 0.0, "deferrable_load_max_cost", logger)
        self.assertEqual(result4, [0.0, 0.0, 0.0])
        # Case 5 (#929 regression): a per-load list shorter than the load count
        # (e.g. the length-2 shipped default vs number_of_deferrable_loads=3) must pad
        # SILENTLY. Enlarging-to-fit is the function's documented job, not a warning, so
        # it is logged at DEBUG and never at WARNING.
        parameter = {"deferrable_load_max_cost": [0.0, 0.0]}
        with self.assertLogs(logger, level="DEBUG") as cm:
            result5 = utils.check_def_loads(3, parameter, 0.0, "deferrable_load_max_cost", logger)
        self.assertEqual(result5, [0.0, 0.0, 0.0])
        self.assertTrue(any(r.levelno == logging.DEBUG for r in cm.records))
        self.assertFalse(any(r.levelno >= logging.WARNING for r in cm.records))

    def test_parse_export_time_range(self):
        """Test timestamp parsing and validation for data exports."""
        time_zone = pytz.timezone("Europe/Paris")
        # Case 1: Valid start and end times
        start_time = "2024-01-01 00:00:00"
        end_time = "2024-01-02 00:00:00"
        start_dt, end_dt = utils.parse_export_time_range(start_time, end_time, time_zone, logger)
        self.assertIsInstance(start_dt, pd.Timestamp)
        self.assertIsInstance(end_dt, pd.Timestamp)
        self.assertEqual(str(start_dt.tz), "Europe/Paris")
        # Case 2: Missing end time (should default to now)
        start_dt, end_dt = utils.parse_export_time_range(start_time, None, time_zone, logger)
        self.assertIsInstance(start_dt, pd.Timestamp)
        self.assertIsInstance(end_dt, pd.Timestamp)
        self.assertAlmostEqual(
            end_dt.timestamp(), pd.Timestamp.now(tz=time_zone).timestamp(), delta=5.0
        )
        # Case 3: Invalid start time
        start_dt, end_dt = utils.parse_export_time_range(
            "invalid-date", end_time, time_zone, logger
        )
        self.assertFalse(start_dt)
        self.assertFalse(end_dt)
        # Case 4: Invalid end time
        start_dt, end_dt = utils.parse_export_time_range(
            start_time, "invalid-date", time_zone, logger
        )
        self.assertFalse(start_dt)
        self.assertFalse(end_dt)

    def test_handle_nan_values(self):
        """Test NaN handling strategies for dataframes."""
        # Create a test dataframe with NaNs
        df = pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-01-01", periods=4, freq="1h"),
                "value1": [1.0, np.nan, np.nan, 4.0],
                "value2": [10.0, 20.0, np.nan, 40.0],
            }
        )
        # Case 1: Drop
        df_drop = utils.handle_nan_values(df.copy(), "drop", "timestamp", logger)
        self.assertEqual(len(df_drop), 2)
        # Case 2: Fill Zero
        df_zero = utils.handle_nan_values(df.copy(), "fill_zero", "timestamp", logger)
        self.assertEqual(df_zero["value1"].iloc[1], 0.0)
        # Case 3: Interpolate
        df_interp = utils.handle_nan_values(df.copy(), "interpolate", "timestamp", logger)
        self.assertEqual(df_interp["value1"].iloc[1], 2.0)
        self.assertEqual(df_interp["value1"].iloc[2], 3.0)
        # Case 4: Forward Fill
        df_ffill = utils.handle_nan_values(df.copy(), "forward_fill", "timestamp", logger)
        self.assertEqual(df_ffill["value1"].iloc[1], 1.0)
        self.assertEqual(df_ffill["value1"].iloc[2], 1.0)
        # Case 5: Backward Fill
        df_bfill = utils.handle_nan_values(df.copy(), "backward_fill", "timestamp", logger)
        self.assertEqual(df_bfill["value1"].iloc[1], 4.0)
        self.assertEqual(df_bfill["value1"].iloc[2], 4.0)
        # Case 6: No NaNs present (should return immediately)
        df_clean = df.dropna()
        df_result = utils.handle_nan_values(df_clean, "drop", "timestamp", logger)
        self.assertEqual(len(df_result), 2)

    async def test_naive_mpc_horizon_extends_forecast_window(self):
        """RED regression test: naive-mpc with prediction_horizon > default window must
        expand delta_forecast_daily to cover the full horizon.

        Bug: forecast_dates is built from delta_forecast_daily (config default = 1 day = 48
        steps at 30 min) BEFORE prediction_horizon is parsed.  The subsequent slice
          forecast_dates = copy.deepcopy(forecast_dates)[0:prediction_horizon]
        is a no-op when prediction_horizon > len(forecast_dates), silently leaving the
        window at 1 day with no warning.

        Fix (Phase 1): once prediction_horizon is known inside the naive-mpc-optim branch,
        if it needs more steps than delta_forecast provides, raise delta_forecast to
        ceil(prediction_horizon * optimization_time_step_minutes / 1440) and update
        params["optim_conf"]["delta_forecast_daily"].

        Observable: returned optim_conf["delta_forecast_daily"].days
        """
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)

        # --- PRIMARY assertion (RED today) ---
        # prediction_horizon=72 steps @ 30 min = 36 h = 2 days
        # No delta_forecast_daily in runtimeparams → config default of 1 day
        # After the fix, delta_forecast_daily must be extended to 2 days.
        runtimeparams_wide = {
            "prediction_horizon": 72,
            "optimization_time_step": 30,
        }
        runtimeparams_wide_json = orjson.dumps(runtimeparams_wide).decode("utf-8")

        _, _, optim_conf_wide, _ = await treat_runtimeparams(
            runtimeparams_wide_json,
            params_json,
            retrieve_hass_conf.copy(),
            optim_conf.copy(),
            plant_conf.copy(),
            "naive-mpc-optim",
            logger,
            emhass_conf,
        )

        actual_days_wide = optim_conf_wide["delta_forecast_daily"].days
        self.assertEqual(
            actual_days_wide,
            2,
            f"prediction_horizon=72 @ 30 min = 36 h requires delta_forecast_daily=2 days, "
            f"but got {actual_days_wide} day(s). "
            f"This is the silent-truncation bug: forecast_dates is built before "
            f"prediction_horizon is parsed, so the horizon is never extended.",
        )

    @patch("emhass.utils._get_now")
    async def test_naive_mpc_horizon_extends_across_sydney_spring_forward(self, mock_now):
        """A timestep-count MPC horizon must not be silently shortened by a
        shorter DST local-calendar day.

        Retained production shape from 2026-10-03 23:05 in Australia/Sydney: at a
        5-minute optimization step, the next local calendar day crosses
        spring-forward and contains 276 real timesteps (23 h). The retained
        request used prediction_horizon=287, which therefore does not fit even
        though the old fixed 288-steps/day proxy said that it did.
        """
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        time_zone = pytz.timezone("Australia/Sydney")
        retrieve_hass_conf["time_zone"] = time_zone
        start = time_zone.localize(datetime(2026, 10, 3, 23, 5))
        mock_now.return_value = start.astimezone(UTC)

        one_day_grid = utils.get_forecast_dates(5, 1, time_zone)
        self.assertEqual(len(one_day_grid), 276)

        runtimeparams = {
            "prediction_horizon": 287,
            "optimization_time_step": 5,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")

        _, _, optim_conf_dst, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf.copy(),
            optim_conf.copy(),
            plant_conf.copy(),
            "naive-mpc-optim",
            logger,
            emhass_conf,
        )

        self.assertEqual(
            optim_conf_dst["delta_forecast_daily"].days,
            2,
            "287 requested 5-minute timesteps do not fit the 276-slot Sydney "
            "spring-forward calendar day; the forecast window must extend.",
        )
        self.assertGreaterEqual(
            len(utils.get_forecast_dates(5, 2, time_zone)),
            287,
        )

    @patch("emhass.utils._get_now")
    async def test_naive_mpc_horizon_uses_extra_fall_back_capacity(self, mock_now):
        """A 25-hour local calendar day can satisfy more than the fixed
        24h/timestep proxy and must not be extended unnecessarily."""
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        time_zone = pytz.timezone("Australia/Sydney")
        retrieve_hass_conf["time_zone"] = time_zone
        start = time_zone.localize(datetime(2027, 4, 3, 20, 15))
        mock_now.return_value = start.astimezone(UTC)

        one_day_grid = utils.get_forecast_dates(5, 1, time_zone)
        self.assertEqual(len(one_day_grid), 300)

        runtimeparams = {
            "prediction_horizon": 295,
            "optimization_time_step": 5,
        }
        runtimeparams_json = orjson.dumps(runtimeparams).decode("utf-8")

        _, _, optim_conf_dst, _ = await treat_runtimeparams(
            runtimeparams_json,
            params_json,
            retrieve_hass_conf.copy(),
            optim_conf.copy(),
            plant_conf.copy(),
            "naive-mpc-optim",
            logger,
            emhass_conf,
        )

        self.assertEqual(
            optim_conf_dst["delta_forecast_daily"].days,
            1,
            "295 requested 5-minute timesteps fit inside the 300-slot Sydney "
            "fall-back calendar day and must not trigger a spurious extension.",
        )

    async def test_naive_mpc_horizon_unchanged_when_within_one_day(self):
        """Backwards-compat guard (must PASS before AND after the Phase 1 fix):
        a naive-mpc prediction_horizon that fits inside the default 1-day window
        must leave delta_forecast_daily untouched (no spurious extension).

        Kept as its own test (not appended to the RED extend-test) so it always
        runs: assertEqual short-circuits, so a guard sharing a method with a RED
        assertion would never execute during the RED phase.
        """
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)

        # prediction_horizon=24 steps @ 30 min = 12 h < 1 day -> no change needed
        runtimeparams_narrow = {
            "prediction_horizon": 24,
            "optimization_time_step": 30,
        }
        runtimeparams_narrow_json = orjson.dumps(runtimeparams_narrow).decode("utf-8")

        _, _, optim_conf_narrow, _ = await treat_runtimeparams(
            runtimeparams_narrow_json,
            params_json,
            retrieve_hass_conf.copy(),
            optim_conf.copy(),
            plant_conf.copy(),
            "naive-mpc-optim",
            logger,
            emhass_conf,
        )

        actual_days_narrow = optim_conf_narrow["delta_forecast_daily"].days
        self.assertEqual(
            actual_days_narrow,
            1,
            f"prediction_horizon=24 @ 30 min = 12 h fits within 1 day; "
            f"delta_forecast_daily must remain 1, but got {actual_days_narrow}.",
        )

    def test_resample_and_filter_data(self):
        """Test time range filtering and data resampling."""
        time_zone = pytz.timezone("Europe/Paris")

        # Create a dummy 5-minute dataset
        idx = pd.date_range("2024-01-01", periods=100, freq="5min", tz=time_zone)
        df = pd.DataFrame({"value": range(100)}, index=idx)

        start_dt = idx[10]  # 2024-01-01 00:50:00
        end_dt = idx[60]  # 2024-01-01 05:00:00

        # Case 1: Valid resample from 5min to 30min
        df_resampled = utils.resample_and_filter_data(df, start_dt, end_dt, "30min", logger)
        self.assertIsInstance(df_resampled, pd.DataFrame)
        # Verify index frequency is correctly applied
        self.assertEqual(df_resampled.index.freq.freqstr, "30min")
        # Verify filtering worked
        self.assertEqual(df_resampled.index[0], start_dt.floor("30min"))

        # Case 2: Invalid index type
        df_invalid_index = df.reset_index()
        res = utils.resample_and_filter_data(df_invalid_index, start_dt, end_dt, "30min", logger)
        self.assertFalse(res)

        # Case 3: Empty after filtering
        future_start = pd.Timestamp("2025-01-01", tz=time_zone)
        future_end = pd.Timestamp("2025-01-02", tz=time_zone)
        res = utils.resample_and_filter_data(df, future_start, future_end, "30min", logger)
        self.assertFalse(res)

        # Case 4: Naive timezone handling (should auto-localize)
        df_naive = pd.DataFrame(
            {"value": range(100)}, index=pd.date_range("2024-01-01", periods=100, freq="5min")
        )
        # Using a slice that overlaps with the naive index dates
        res = utils.resample_and_filter_data(df_naive, start_dt, end_dt, "30min", logger)
        self.assertIsInstance(res, pd.DataFrame)
        self.assertEqual(res.index.tz, time_zone)

    async def test_compile_heat_topology_missing_fields_raise_valueerror(self):
        """Missing required fields must raise ValueError naming the field, not a
        bare KeyError: the documented contract is that an invalid topology
        raises ValueError."""
        no_efficiency = {
            "sources": [{"id": "gas", "type": "gas", "nominal_power": 20000}],
            "storage": [{"id": "dhw", "volume": 0.2}],
            "flows": [{"from": "gas", "to": "dhw"}],
        }
        with self.assertRaises(ValueError) as cm:
            utils.compile_heat_topology(no_efficiency)
        self.assertIn("efficiency", str(cm.exception))
        no_profile = {
            "sources": [{"id": "gas", "type": "gas", "efficiency": 0.9, "nominal_power": 20000}],
            "storage": [{"id": "dhw", "volume": 0.2}],
            "flows": [{"from": "gas", "to": "dhw"}],
            "consumers": [{"id": "tap", "type": "profile", "target": "dhw"}],
        }
        with self.assertRaises(ValueError) as cm:
            utils.compile_heat_topology(no_profile)
        self.assertIn("profile", str(cm.exception))

    async def test_compile_heat_topology_rejects_id_used_by_source_and_storage(self):
        """A flow's `from` is resolved against sources first, so an id shared by a
        source and a storage silently turned a tank->tank transfer into a source
        load (a phantom heater with the source's power) with no error."""
        topo = {
            "sources": [
                {"id": "buf", "type": "electric", "efficiency": 1.0, "nominal_power": 5000}
            ],
            "storage": [
                {"id": "buf", "volume": 0.1, "start_temperature": 40.0},
                {"id": "room", "thermal_mass": 10.0, "start_temperature": 20.0},
            ],
            "flows": [
                {"from": "buf", "to": "buf"},
                {
                    "from": "buf",
                    "to": "room",
                    "transfer_coefficient": 0.5,
                    "max_transfer_power": 4000,
                },
            ],
        }
        with self.assertRaises(ValueError) as cm:
            utils.compile_heat_topology(topo)
        self.assertIn("buf", str(cm.exception))

    async def _treat_with_optim_conf(self, extra_optim_conf):
        params = await TestUtils.get_test_params()
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        optim_conf.update(extra_optim_conf)
        _, _, optim_conf_out, _ = await treat_runtimeparams(
            orjson.dumps({}).decode("utf-8"),
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "naive-mpc-optim",
            logger,
            emhass_conf,
        )
        return optim_conf_out

    async def test_heat_topology_merge_replaces_stale_tank_transfers(self):
        """tank_transfers is compiler output like shared_thermal_tanks, so a
        re-treated optim_conf must carry the CURRENT topology's transfers: replace
        mode kept a stale value, extend mode appended to it."""
        stale = [
            {"from": "old", "to": "gone", "transfer_coefficient": 1.0, "max_transfer_power": 1}
        ]
        base = {
            "sources": [
                {"id": "hp", "type": "heatpump", "nominal_power": 3000, "supply_temperature": 45}
            ],
            "storage": [
                {"id": "buffer", "volume": 0.1, "start_temperature": 40.0},
                {"id": "house", "thermal_mass": 18.0, "start_temperature": 20.0},
            ],
            "flows": [{"from": "hp", "to": "buffer"}],
        }
        out = await self._treat_with_optim_conf({"heat_topology": base, "tank_transfers": stale})
        self.assertEqual(out.get("tank_transfers") or [], [], "replace mode kept stale transfers")

        extend = dict(base)
        extend["extend_deferrable_loads"] = True
        extend["flows"] = base["flows"] + [
            {
                "from": "buffer",
                "to": "house",
                "transfer_coefficient": 0.7,
                "max_transfer_power": 8000,
            }
        ]
        out = await self._treat_with_optim_conf({"heat_topology": extend, "tank_transfers": stale})
        pairs = [(tr["from"], tr["to"]) for tr in out.get("tank_transfers") or []]
        self.assertEqual(
            pairs, [("buffer", "house")], "extend mode must not append to stale transfers"
        )

    async def _treat_with_groups(self, config_optim, runtimeparams):
        """treat_runtimeparams on the test params with optim_conf entries set as if they
        came from config.json (the config check is not run, so this is base-safe)."""
        params = orjson.loads(self.params_json)
        params["optim_conf"].update(config_optim)
        params_json = orjson.dumps(params).decode("utf-8")
        retrieve_hass_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, logger)
        runtime = orjson.loads(self.runtimeparams_json)
        runtime.update(runtimeparams)
        return await utils.treat_runtimeparams(
            orjson.dumps(runtime).decode("utf-8"),
            params_json,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            "dayahead-optim",
            logger,
            emhass_conf,
        )

    async def test_deferrable_load_groups_battery_rule_checked_on_final_params(self):
        """A runtime flip to a hybrid inverter cannot slip a config.json battery member
        past the v1 layout rule (#1366): the final parameters are checked."""
        config_optim = {
            "set_use_battery": True,
            "deferrable_load_groups": [{"names": ["deferrable0", "battery0"], "max_power": 5000}],
        }
        # The same group passes without the flip.
        await self._treat_with_groups(config_optim, {})
        with self.assertRaises(ValueError) as caught:
            await self._treat_with_groups(config_optim, {"inverter_is_hybrid": True})
        self.assertIsInstance(caught.exception, utils.RuntimeParamError)
        self.assertIn("deferrable_load_groups[0]:", str(caught.exception))
        with self.assertRaises(utils.RuntimeParamError):
            await self._treat_with_groups(config_optim, {"set_use_battery": False})

    async def test_deferrable_load_groups_heat_topology_overlapping_mutex(self):
        """heat_topology can compile one flow into two mutual exclusion groups; the final
        check keeps accepting that (#1366, the config.json rule does not apply)."""
        topology = {
            "sources": [
                {"id": "hp", "type": "heatpump", "nominal_power": 3500, "supply_temperature": 55},
                {"id": "booster", "type": "electric", "efficiency": 1.0, "nominal_power": 3000},
                {"id": "b2", "type": "electric", "efficiency": 1.0, "nominal_power": 2000},
            ],
            "storage": [{"id": "dhw", "volume": 0.2, "start_temperature": 48}],
            "flows": [
                {"from": "hp", "to": "dhw"},
                {"from": "booster", "to": "dhw"},
                {"from": "b2", "to": "dhw"},
            ],
            "actuator_groups": [
                {"flows": [["hp", "dhw"], ["booster", "dhw"]], "mutual_exclusion": True},
                {"flows": [["booster", "dhw"], ["b2", "dhw"]], "mutual_exclusion": True},
            ],
        }
        out = await self._treat_with_optim_conf({"heat_topology": topology})
        groups = out["deferrable_load_groups"]
        self.assertEqual(len(groups), 2)
        self.assertTrue(set(groups[0]["names"]) & set(groups[1]["names"]))

    async def test_deferrable_load_groups_heat_topology_group_without_limit(self):
        """An actuator group with no max_combined_power and mutual_exclusion false
        compiles to a group that adds nothing. It ran before #1366 and still does."""
        topology = {
            "sources": [
                {"id": "hp", "type": "heatpump", "nominal_power": 3500, "supply_temperature": 55},
                {"id": "booster", "type": "electric", "efficiency": 1.0, "nominal_power": 3000},
            ],
            "storage": [{"id": "dhw", "volume": 0.2, "start_temperature": 48}],
            "flows": [{"from": "hp", "to": "dhw"}, {"from": "booster", "to": "dhw"}],
            "actuator_groups": [
                {"flows": [["hp", "dhw"], ["booster", "dhw"]], "mutual_exclusion": False}
            ],
        }
        out = await self._treat_with_optim_conf({"heat_topology": topology})
        groups = out["deferrable_load_groups"]
        self.assertEqual(len(groups), 1)
        self.assertNotIn("max_power", groups[0])
        self.assertFalse(groups[0]["mutual_exclusion"])

    async def test_deferrable_load_groups_runtime_no_op_shapes_pass(self):
        """Runtime group shapes that always built as "nothing to add" still pass the
        final check: no groups as "", {}, 0 or false, a group with neither field (a
        repeated name included), and a null mutual_exclusion read as false (#1366)."""
        d01 = ["deferrable0", "deferrable1"]
        for groups in (
            "",
            {},
            0,
            False,
            [{"names": d01}],
            [{"names": d01, "max_power": 4000, "mutual_exclusion": None}],
            [{"names": ["deferrable0", "deferrable0"]}],
            [{"names": ["deferrable0", "deferrable0"], "mutual_exclusion": None}],
        ):
            with self.subTest(groups=groups):
                _, _, optim_conf, _ = await self._treat_with_groups(
                    {}, {"deferrable_load_groups": groups}
                )
                self.assertEqual(optim_conf["deferrable_load_groups"], groups)

    async def test_deferrable_load_groups_runtime_groups_checked(self):
        """Runtime groups get the final rules: overlapping mutual exclusion and a per-step
        list still pass, a bad member fails early with a message (#1366)."""
        overlapping_mutex = [
            {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True},
            {"names": ["deferrable1", "deferrable0"], "mutual_exclusion": True},
            {"names": ["deferrable0", "deferrable1"], "max_power": [0.0] + [4000.0] * 47},
        ]
        _, _, optim_conf, _ = await self._treat_with_groups(
            {}, {"deferrable_load_groups": overlapping_mutex}
        )
        self.assertEqual(optim_conf["deferrable_load_groups"], overlapping_mutex)
        with self.assertRaises(utils.RuntimeParamError):
            await self._treat_with_groups(
                {},
                {"deferrable_load_groups": [{"names": ["deferrable9"], "max_power": 5000}]},
            )


class TestCheckDeferrableLoadGroups(unittest.TestCase):
    """The deferrable_load_groups rules on both paths (#1366)."""

    OPTIM = {
        "number_of_deferrable_loads": 3,
        "set_use_battery": True,
        "is_electric_load": [True, True, False],
    }
    PLANT = {"number_of_batteries": 1, "number_of_inverters": 1, "inverter_is_hybrid": False}

    def _check(self, groups, config_file, optim=None, plant=None):
        check = getattr(utils, "check_deferrable_load_groups", None)
        self.assertIsNotNone(check, "check_deferrable_load_groups is missing")
        optim_conf = {**self.OPTIM, **(optim or {}), "deferrable_load_groups": groups}
        plant_conf = {**self.PLANT, **(plant or {})}
        error_cls = ValueError if config_file else utils.RuntimeParamError
        check(optim_conf, plant_conf, config_file=config_file, error_cls=error_cls)

    def test_valid_groups(self):
        battery_group = {
            "names": ["deferrable0", "deferrable1", "battery0"],
            "max_power": 5000,
            "weights": {"deferrable0": 1 / 3, "battery0": {"charge": 1.0, "discharge": -1.0}},
        }
        both = [
            [],
            None,
            "",
            {},
            # Any false value means no groups (0 and false crashed at the cache key before).
            0,
            False,
            [battery_group],
            [{"names": ["deferrable0", "battery0"], "max_power": 5000, "weights": {}}],
            # An unsigned NumPy charge must not wrap around when negated.
            [
                {
                    "names": ["deferrable0", "battery0"],
                    "max_power": 5000,
                    "weights": {"battery0": {"charge": np.uint8(1), "discharge": -1.0}},
                }
            ],
            [
                {
                    "names": ["deferrable0", "battery0"],
                    "max_power": 5000,
                    "weights": {"battery0": {"charge": np.uint64(1), "discharge": -0.5}},
                }
            ],
            [{"names": ["deferrable0"], "max_power": 5000, "note": "unknown keys are ignored"}],
            [{"names": ["deferrable0"], "max_power": float("inf")}],
            [
                {"names": ["deferrable0", "deferrable1"], "max_power": 3300},
                {"names": ["deferrable0", "deferrable1", "battery0"], "max_power": 5000},
            ],
            [
                {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True},
                {"names": ["deferrable1", "deferrable2"], "max_power": 2000},
            ],
            # Weights in a mutual-exclusion-only group are accepted and have no effect.
            [
                {
                    "names": ["deferrable0", "deferrable1"],
                    "mutual_exclusion": True,
                    "weights": {"deferrable0": 0.5},
                }
            ],
        ]
        runtime_only = [
            [{"names": ["deferrable0"], "max_power": 0}],
            [{"names": ["deferrable0"], "max_power": [0]}],
            [{"names": ["deferrable0", "battery0"], "max_power": [0, 100.5, 5000]}],
            [
                {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True},
                {"names": ["deferrable1", "deferrable2"], "mutual_exclusion": True},
            ],
            # Infinity is "no limit" in a list as for a number.
            [{"names": ["deferrable0"], "max_power": [100, float("inf")]}],
            # Groups that add nothing were never refused at runtime: a heat_topology
            # actuator group without max_combined_power compiles to the second one.
            [{"names": ["deferrable0", "deferrable1"]}],
            [{"names": ["deferrable0", "deferrable1"], "mutual_exclusion": False}],
            [{"names": ["deferrable0"], "max_power": 5000, "mutual_exclusion": None}],
            # A repeated name in such a group adds nothing either (a heat_topology
            # actuator group can list the same flow twice).
            [{"names": ["deferrable0", "deferrable0"]}],
            [{"names": ["deferrable0", "deferrable 0"], "mutual_exclusion": False}],
            [{"names": ["deferrable0", "deferrable0"], "mutual_exclusion": None}],
        ]
        for groups in both:
            for config_file in (True, False):
                with self.subTest(groups=groups, config_file=config_file):
                    self._check(groups, config_file)
        for groups in runtime_only:
            with self.subTest(groups=groups):
                self._check(groups, False)
                with self.assertRaises(ValueError):
                    self._check(groups, True)

    def test_refused_groups(self):
        d0 = "deferrable0"
        cases = [
            ("not a list", {"names": [d0], "max_power": 1}, {}, {}),
            ("group not an object", [d0], {}, {}),
            ("names not a list", [{"names": d0, "max_power": 1}], {}, {}),
            ("names empty", [{"names": [], "max_power": 1}], {}, {}),
            ("name not a string", [{"names": [0], "max_power": 1}], {}, {}),
            ("unparsable name", [{"names": [d0, "pv0"], "max_power": 1}], {}, {}),
            ("battery with underscore", [{"names": [d0, "battery_0"], "max_power": 1}], {}, {}),
            ("load out of range", [{"names": ["deferrable3"], "max_power": 1}], {}, {}),
            ("duplicate", [{"names": [d0, "deferrable 0"], "max_power": 1}], {}, {}),
            ("duplicate in a list budget", [{"names": [d0, d0], "max_power": [1]}], {}, {}),
            ("duplicate in a mutex", [{"names": [d0, d0], "mutual_exclusion": True}], {}, {}),
            ("battery only", [{"names": ["battery0"], "max_power": 1}], {}, {}),
            (
                "battery in mutex",
                [{"names": [d0, "battery0"], "max_power": 1, "mutual_exclusion": True}],
                {},
                {},
            ),
            (
                "battery off",
                [{"names": [d0, "battery0"], "max_power": 1}],
                {"set_use_battery": False},
                {},
            ),
            ("battery out of range", [{"names": [d0, "battery1"], "max_power": 1}], {}, {}),
            (
                "hybrid inverter",
                [{"names": [d0, "battery0"], "max_power": 1}],
                {},
                {"inverter_is_hybrid": True},
            ),
            (
                "two inverters",
                [{"names": [d0, "battery0"], "max_power": 1}],
                {},
                {"number_of_inverters": 2},
            ),
            (
                "non-electric load with a battery",
                [{"names": ["deferrable2", "battery0"], "max_power": 1}],
                {},
                {},
            ),
            ("mutex not a bool", [{"names": [d0], "max_power": 1, "mutual_exclusion": 1}], {}, {}),
            ("max_power bool", [{"names": [d0], "max_power": True}], {}, {}),
            ("max_power nan", [{"names": [d0], "max_power": float("nan")}], {}, {}),
            ("max_power -inf", [{"names": [d0], "max_power": float("-inf")}], {}, {}),
            ("max_power string", [{"names": [d0], "max_power": "5000"}], {}, {}),
            ("max_power negative", [{"names": [d0], "max_power": -1}], {}, {}),
            ("list empty", [{"names": [d0], "max_power": []}], {}, {}),
            ("list negative", [{"names": [d0], "max_power": [100, -1]}], {}, {}),
            ("list nan", [{"names": [d0], "max_power": [100, float("nan")]}], {}, {}),
            (
                "battery count unreadable",
                [{"names": [d0, "battery0"], "max_power": 1}],
                {},
                {"number_of_batteries": "x2x"},
            ),
            ("list bool", [{"names": [d0], "max_power": [100, True]}], {}, {}),
            ("weights not an object", [{"names": [d0], "max_power": 1, "weights": [1]}], {}, {}),
            (
                "weight key not a member",
                [{"names": [d0], "max_power": 1, "weights": {"deferrable1": 0.5}}],
                {},
                {},
            ),
            (
                "weight key spelled differently",
                [{"names": [d0], "max_power": 1, "weights": {"0": 0.5}}],
                {},
                {},
            ),
            ("load weight 0", [{"names": [d0], "max_power": 1, "weights": {d0: 0}}], {}, {}),
            ("load weight 1.5", [{"names": [d0], "max_power": 1, "weights": {d0: 1.5}}], {}, {}),
            ("load weight bool", [{"names": [d0], "max_power": 1, "weights": {d0: True}}], {}, {}),
        ]
        battery_weights = [
            ("bare number", 1.0),
            ("typo key", {"charge": 1.0, "dischage": -1.0}),
            ("charge 0", {"charge": 0}),
            ("charge above 1", {"charge": 1.2}),
            ("discharge positive", {"discharge": 0.5}),
            ("discharge below minus charge", {"charge": 0.5, "discharge": -0.6}),
            ("discharge nan", {"discharge": float("nan")}),
        ]
        for label, weight in battery_weights:
            cases.append(
                (
                    f"battery weight {label}",
                    [{"names": [d0, "battery0"], "max_power": 1, "weights": {"battery0": weight}}],
                    {},
                    {},
                )
            )
        for label, groups, optim, plant in cases:
            for config_file in (True, False):
                with self.subTest(label, config_file=config_file):
                    with self.assertRaises(ValueError) as caught:
                        self._check(groups, config_file, optim, plant)
                    if not config_file:
                        self.assertIsInstance(caught.exception, utils.RuntimeParamError)
                    message = str(caught.exception)
                    self.assertTrue(message.startswith("deferrable_load_groups"), message)
                    for raw in ("pv0", "battery_0", "deferrable 0", "dischage", "5000", "x2x"):
                        self.assertNotIn(raw, message)

    def test_mutex_overlap_only_refused_in_config(self):
        groups = [
            {"names": ["deferrable0", "deferrable1"], "mutual_exclusion": True},
            {"names": ["deferrable1", "deferrable2"], "mutual_exclusion": True},
        ]
        with self.assertRaises(ValueError) as caught:
            self._check(groups, True)
        self.assertIn("deferrable_load_groups[1]:", str(caught.exception))
        self._check(groups, False)

    def test_missing_is_electric_load_costs_no_work(self):
        """With no is_electric_load list, every load reads as electric without a list
        sized by number_of_deferrable_loads being built."""
        groups = [{"names": ["deferrable0", "battery0"], "max_power": 5000}]
        optim = {"number_of_deferrable_loads": 10**7, "is_electric_load": None}
        tracemalloc.start()
        try:
            self._check(groups, True, optim=optim)
            self._check(groups, False, optim=optim)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 1_000_000)

    def test_config_inverter_fault_left_to_final_check(self):
        """build_params never refuses on an inverter fault, so a battery group with an
        unreadable inverter count passes the config check; the final check refuses it."""
        groups = [{"names": ["deferrable0", "battery0"], "max_power": 5000}]
        self._check(groups, True, plant={"number_of_inverters": "two"})
        with self.assertRaises(utils.RuntimeParamError):
            self._check(groups, False, plant={"number_of_inverters": "two"})

    def test_huge_battery_index_refused_without_work(self):
        """A battery index far above the count is refused by comparison only."""
        for name in ("battery" + "9" * 50, "deferrable" + "9" * 50, "battery" + "9" * 5000):
            groups = [{"names": ["deferrable0", name], "max_power": 5000}]
            with self.subTest(digits=len(name)), self.assertRaises(ValueError) as caught:
                self._check(groups, True)
            self.assertNotIn("9" * 50, str(caught.exception))


class TestHeatingDemand(unittest.TestCase):
    def test_calculate_heating_demand_basic(self):
        """Test heating demand calculation with basic parameters."""
        specific_heating_demand = 100.0  # kWh/m²/year
        floor_area = 150.0  # m²
        # Outdoor temps: cold weather requiring heating
        outdoor_temps = np.array([5.0, 10.0, 15.0, 8.0, 12.0, 6.0, 9.0, 11.0, 7.0, 13.0])
        base_temperature = 18.0
        annual_reference_hdd = 3000.0
        optimization_time_step = 30  # minutes

        heating_demand = utils.calculate_heating_demand(
            specific_heating_demand,
            floor_area,
            outdoor_temps,
            base_temperature,
            annual_reference_hdd,
            optimization_time_step,
        )

        # Verify output is numpy array
        self.assertIsInstance(heating_demand, np.ndarray)
        # Verify output length matches input length
        self.assertEqual(len(heating_demand), len(outdoor_temps))
        # Verify all values are non-negative
        self.assertTrue(np.all(heating_demand >= 0.0))

        # Manual verification for first timestep: outdoor_temp = 5°C
        # HDD = max(18 - 5, 0) = 13 degree-days
        # HDD scaled to 30 min = 13 * (0.5 / 24) = 0.270833
        # heating_demand = 100 * 150 * (0.270833 / 3000) = 1.354 kWh
        hdd_first = max(base_temperature - outdoor_temps[0], 0.0)
        hours_per_timestep = optimization_time_step / 60.0
        hdd_scaled = hdd_first * (hours_per_timestep / 24.0)
        expected_demand = specific_heating_demand * floor_area * (hdd_scaled / annual_reference_hdd)
        self.assertAlmostEqual(heating_demand[0], expected_demand, places=6)

    def test_calculate_heating_demand_no_heating_needed(self):
        """Test heating demand when outdoor temp exceeds base temperature."""
        specific_heating_demand = 100.0
        floor_area = 150.0
        # Summer temperatures - all above base temperature
        outdoor_temps = np.array([20.0, 25.0, 22.0, 24.0, 28.0])
        base_temperature = 18.0

        heating_demand = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps, base_temperature
        )

        # All heating demand should be zero when outdoor temp >= base temp
        self.assertTrue(np.allclose(heating_demand, 0.0))

    def test_calculate_heating_demand_pandas_series(self):
        """Test heating demand with pandas Series input."""
        specific_heating_demand = 100.0
        floor_area = 150.0
        outdoor_temps_array = np.array([5.0, 10.0, 15.0, 8.0, 12.0])
        outdoor_temps_series = pd.Series(outdoor_temps_array)

        heating_demand_array = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps_array
        )
        heating_demand_series = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps_series
        )

        # Results should be identical regardless of input type
        np.testing.assert_array_almost_equal(heating_demand_array, heating_demand_series)

    def test_calculate_heating_demand_different_timestep(self):
        """Test heating demand with different optimization time steps."""
        specific_heating_demand = 100.0
        floor_area = 150.0
        outdoor_temps = np.array([10.0, 12.0, 8.0])
        base_temperature = 18.0

        # Compare 30-minute vs 60-minute timesteps
        demand_30min = utils.calculate_heating_demand(
            specific_heating_demand,
            floor_area,
            outdoor_temps,
            base_temperature,
            optimization_time_step=30,
        )
        demand_60min = utils.calculate_heating_demand(
            specific_heating_demand,
            floor_area,
            outdoor_temps,
            base_temperature,
            optimization_time_step=60,
        )

        # 60-minute timestep should have exactly double the demand of 30-minute
        np.testing.assert_array_almost_equal(demand_60min, demand_30min * 2.0)

    def test_calculate_heating_demand_different_reference_hdd(self):
        """Test heating demand with different annual reference HDD values."""
        specific_heating_demand = 100.0
        floor_area = 150.0
        outdoor_temps = np.array([5.0, 10.0, 15.0])

        # Compare different reference HDD values
        demand_hdd_3000 = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps, annual_reference_hdd=3000.0
        )
        demand_hdd_1500 = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps, annual_reference_hdd=1500.0
        )

        # Half the reference HDD should double the heating demand
        np.testing.assert_array_almost_equal(demand_hdd_1500, demand_hdd_3000 * 2.0)

    def test_calculate_heating_demand_at_base_temperature(self):
        """Test heating demand exactly at base temperature (boundary condition)."""
        specific_heating_demand = 100.0
        floor_area = 150.0
        # Outdoor temp exactly at base temperature
        outdoor_temps = np.array([18.0, 18.0, 18.0])
        base_temperature = 18.0

        heating_demand = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps, base_temperature
        )

        # At base temperature, HDD should be zero, so heating demand should be zero
        self.assertTrue(np.allclose(heating_demand, 0.0))

    def test_calculate_heating_demand_realistic_scenario(self):
        """Test heating demand with realistic winter scenario."""
        # Realistic parameters for Central European home
        specific_heating_demand = 80.0  # kWh/m²/year (modern insulated home)
        floor_area = 120.0  # m² (typical family home)
        # Typical winter week hourly temperatures (°C)
        outdoor_temps = np.array([2.0, 1.0, 0.0, -1.0, 0.0, 1.0, 3.0, 5.0, 7.0, 8.0])
        base_temperature = 18.0
        annual_reference_hdd = 2800.0  # Typical for Central Europe
        optimization_time_step = 60  # 1-hour timestep

        heating_demand = utils.calculate_heating_demand(
            specific_heating_demand,
            floor_area,
            outdoor_temps,
            base_temperature,
            annual_reference_hdd,
            optimization_time_step,
        )

        # Verify all values are positive (cold weather)
        self.assertTrue(np.all(heating_demand > 0.0))

        # Verify coldest temperature has highest demand
        coldest_idx = np.argmin(outdoor_temps)
        self.assertEqual(coldest_idx, np.argmax(heating_demand))

        # Verify warmer temperature has lower demand
        warmest_idx = np.argmax(outdoor_temps)
        self.assertEqual(warmest_idx, np.argmin(heating_demand))

    def test_calculate_heating_demand_auto_infer_timestep(self):
        """Test automatic inference of optimization_time_step from pandas Series index."""
        specific_heating_demand = 100.0
        floor_area = 150.0
        outdoor_temps_values = np.array([5.0, 10.0, 15.0, 8.0, 12.0])

        # Create pandas Series with 30-minute DatetimeIndex
        start_date = pd.Timestamp("2024-01-01 00:00:00", tz="UTC")
        date_range_30min = pd.date_range(
            start=start_date, periods=len(outdoor_temps_values), freq="30min"
        )
        outdoor_temps_30min = pd.Series(outdoor_temps_values, index=date_range_30min)

        # Create pandas Series with 60-minute DatetimeIndex
        date_range_60min = pd.date_range(
            start=start_date, periods=len(outdoor_temps_values), freq="60min"
        )
        outdoor_temps_60min = pd.Series(outdoor_temps_values, index=date_range_60min)

        # Test auto-inference (should infer 30 min from Series)
        demand_auto_30 = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps_30min
        )

        # Test explicit 30 min parameter (should match auto-inference)
        demand_explicit_30 = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps_30min, optimization_time_step=30
        )

        # Results should be identical
        np.testing.assert_array_almost_equal(demand_auto_30, demand_explicit_30)

        # Test auto-inference with 60-minute frequency
        demand_auto_60 = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps_60min
        )

        # Test explicit 60 min parameter
        demand_explicit_60 = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps_60min, optimization_time_step=60
        )

        # Results should be identical
        np.testing.assert_array_almost_equal(demand_auto_60, demand_explicit_60)

        # Verify 60-min is double the demand of 30-min (when auto-inferred)
        np.testing.assert_array_almost_equal(demand_auto_60, demand_auto_30 * 2.0)

    def test_calculate_heating_demand_fallback_to_default(self):
        """Test fallback to default 30-minute timestep when not inferrable."""
        specific_heating_demand = 100.0
        floor_area = 150.0
        outdoor_temps_array = np.array([5.0, 10.0, 15.0])

        # Test with numpy array (should fall back to 30 min)
        demand_array = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps_array
        )

        # Test explicit 30 min parameter
        demand_explicit = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps_array, optimization_time_step=30
        )

        # Results should be identical (both use 30 min)
        np.testing.assert_array_almost_equal(demand_array, demand_explicit)

        # Test with pandas Series without DatetimeIndex (should fall back to 30 min)
        outdoor_temps_series_no_dt = pd.Series(outdoor_temps_array)
        demand_series_no_dt = utils.calculate_heating_demand(
            specific_heating_demand, floor_area, outdoor_temps_series_no_dt
        )

        # Should also match explicit 30 min
        np.testing.assert_array_almost_equal(demand_series_no_dt, demand_explicit)

    def test_calculate_heating_demand_physics_no_solar_basic_monotonic(self):
        """No solar gains: zero demand when outdoor >= indoor, higher demand for colder steps."""
        indoor_temp = 21.0
        # Outdoor temps: some above, some below indoor
        outdoor_temps = np.array([22.0, 21.0, 20.0, 15.0, 10.0, 5.0])
        optimization_time_step = 60  # minutes
        u_value = 0.35  # W/m²K
        envelope_area = 380.0  # m²
        ventilation_rate = 0.4  # ACH
        heated_volume = 240.0  # m³

        demand = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            solar_irradiance_forecast=None,
            window_area=None,
        )

        # 1) Non-negative demand
        self.assertTrue(np.all(demand >= 0.0), "All heating demands should be non-negative")

        # 2) Zero demand when outdoor >= indoor (first two steps)
        self.assertEqual(demand[0], 0.0, "No heating needed when outdoor (22°C) > indoor (21°C)")
        self.assertEqual(demand[1], 0.0, "No heating needed when outdoor (21°C) = indoor (21°C)")

        # 3) Positive demand when outdoor < indoor
        self.assertGreater(demand[2], 0.0, "Heating needed when outdoor (20°C) < indoor (21°C)")
        self.assertGreater(demand[3], 0.0, "Heating needed when outdoor (15°C) < indoor (21°C)")

        # 4) Colder timesteps yield higher demand (monotonic relationship)
        colder_indices = [2, 3, 4, 5]
        for i in range(len(colder_indices) - 1):
            idx_warmer = colder_indices[i]
            idx_colder = colder_indices[i + 1]
            self.assertGreaterEqual(
                demand[idx_colder],
                demand[idx_warmer],
                msg=f"Demand at colder step {idx_colder} ({outdoor_temps[idx_colder]}°C) "
                f"should be >= step {idx_warmer} ({outdoor_temps[idx_warmer]}°C)",
            )

    def test_calculate_heating_demand_physics_with_solar_gains_reduces_demand(self):
        """Solar gains reduce demand vs. no-solar case, and demand never becomes negative."""
        indoor_temp = 21.0
        outdoor_temps = np.array([0.0, 0.0, 0.0, 0.0])
        optimization_time_step = 60  # minutes
        u_value = 0.35  # W/m²K
        envelope_area = 380.0  # m²
        ventilation_rate = 0.4  # ACH
        heated_volume = 240.0  # m³
        window_area = 28.0  # m²
        shgc = 0.6  # Solar Heat Gain Coefficient

        # Simple GHI profile with some non-zero irradiance
        solar_irradiance = np.array([0.0, 200.0, 400.0, 0.0])  # W/m²

        demand_no_solar = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            solar_irradiance_forecast=None,
            window_area=None,
        )

        demand_with_solar = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            solar_irradiance_forecast=solar_irradiance,
            window_area=window_area,
            shgc=shgc,
        )

        # Demand must never be negative
        self.assertTrue(
            np.all(demand_with_solar >= 0.0), "Demand with solar gains should never be negative"
        )

        # With solar gains, demand should not increase at any timestep
        self.assertTrue(
            np.all(demand_with_solar <= demand_no_solar),
            msg=f"Demand with solar gains should be <= no-solar demand at all timesteps.\n"
            f"no_solar={demand_no_solar}, with_solar={demand_with_solar}",
        )

        # For timesteps with non-zero irradiance, some reduction is expected
        self.assertLess(
            np.sum(demand_with_solar[solar_irradiance > 0.0]),
            np.sum(demand_no_solar[solar_irradiance > 0.0]),
            "Solar irradiance should reduce total heating demand during sunny periods",
        )

    def test_calculate_thermal_balance_physics_excess_gains_can_be_negative(self):
        """Excess solar/internal gains are retained in signed balance but not demand."""
        indoor_temp = 21.0
        outdoor_temps = np.array([5.0, 5.0, 5.0, 5.0])
        solar_irradiance = np.array([0.0, 800.0, 0.0, 800.0])
        load_forecast = np.array([0.0, 0.0, 10000.0, 10000.0])

        kwargs = {
            "u_value": 0.35,
            "envelope_area": 380.0,
            "ventilation_rate": 0.4,
            "heated_volume": 240.0,
            "indoor_target_temperature": indoor_temp,
            "outdoor_temperature_forecast": outdoor_temps,
            "optimization_time_step": 60,
            "solar_irradiance_forecast": solar_irradiance,
            "window_area": 28.0,
            "shgc": 0.6,
            "internal_gains_forecast": load_forecast,
            "internal_gains_factor": 0.8,
        }

        balance = utils.calculate_thermal_balance_physics(**kwargs)
        demand = utils.calculate_heating_demand_physics(**kwargs)

        # 2.64256 kW envelope/ventilation loss; 13.44 kW solar and 8 kW internal gains.
        np.testing.assert_allclose(
            balance,
            [2.64256, -10.79744, -5.35744, -18.79744],
            atol=1e-8,
        )
        np.testing.assert_allclose(
            demand,
            [2.64256, 0.0, 0.0, 0.0],
            atol=1e-8,
            err_msg="Reported heating demand must stay clipped at zero",
        )

    def test_calculate_heating_demand_physics_scaling_with_timestep(self):
        """Sanity check: total demand scales appropriately with optimization_time_step."""
        indoor_temp = 21.0
        outdoor_temps = np.array([5.0, 5.0, 5.0, 5.0])  # constant cold
        u_value = 0.35  # W/m²K
        envelope_area = 380.0  # m²
        ventilation_rate = 0.4  # ACH
        heated_volume = 240.0  # m³

        # Case 1: 30-minute timestep
        demand_30min = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=30,
            solar_irradiance_forecast=None,
            window_area=None,
        )

        # Case 2: 60-minute timestep with same temperatures
        demand_60min = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=60,
            solar_irradiance_forecast=None,
            window_area=None,
        )

        total_30 = np.sum(demand_30min)
        total_60 = np.sum(demand_60min)

        # For a purely linear time scaling, 60-minute steps should yield about 2× 30-minute steps
        # (depending on implementation details, allow a small numerical tolerance).
        self.assertAlmostEqual(
            total_60,
            2.0 * total_30,
            delta=0.01 * total_60,
            msg=f"60-minute timestep total ({total_60:.3f}) should be ~2x 30-minute total ({total_30:.3f})",
        )

    def test_calculate_heating_demand_physics_with_internal_gains_reduces_demand(self):
        """Internal gains from electrical load reduce heating demand, and demand never becomes negative."""
        indoor_temp = 21.0
        outdoor_temps = np.array([0.0, 0.0, 0.0, 0.0])
        optimization_time_step = 60  # minutes
        u_value = 0.35  # W/m²K
        envelope_area = 380.0  # m²
        ventilation_rate = 0.4  # ACH
        heated_volume = 240.0  # m³

        # Electrical load profile in W
        load_forecast = np.array([1000.0, 2000.0, 3000.0, 1500.0])
        internal_gains_factor = 0.7  # 70% of electrical load becomes heat

        demand_no_internal = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
        )

        demand_with_internal = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            internal_gains_forecast=load_forecast,
            internal_gains_factor=internal_gains_factor,
        )

        # Demand must never be negative
        self.assertTrue(
            np.all(demand_with_internal >= 0.0),
            "Demand with internal gains should never be negative",
        )

        # With internal gains, demand should not increase at any timestep
        self.assertTrue(
            np.all(demand_with_internal <= demand_no_internal),
            msg=f"Demand with internal gains should be <= no-internal demand at all timesteps.\n"
            f"no_internal={demand_no_internal}, with_internal={demand_with_internal}",
        )

        # Total demand should be reduced
        self.assertLess(
            np.sum(demand_with_internal),
            np.sum(demand_no_internal),
            "Internal gains should reduce total heating demand",
        )

    def test_calculate_heating_demand_physics_with_both_solar_and_internal_gains(self):
        """Both solar and internal gains reduce heating demand cumulatively."""
        indoor_temp = 21.0
        outdoor_temps = np.array([0.0, 0.0, 0.0, 0.0])
        optimization_time_step = 60  # minutes
        u_value = 0.35  # W/m²K
        envelope_area = 380.0  # m²
        ventilation_rate = 0.4  # ACH
        heated_volume = 240.0  # m³
        window_area = 28.0  # m²
        shgc = 0.6

        # Solar and load profiles
        solar_irradiance = np.array([0.0, 200.0, 400.0, 0.0])  # W/m²
        load_forecast = np.array([1000.0, 2000.0, 2500.0, 1000.0])  # W
        internal_gains_factor = 0.7

        demand_no_gains = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
        )

        demand_solar_only = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            solar_irradiance_forecast=solar_irradiance,
            window_area=window_area,
            shgc=shgc,
        )

        demand_internal_only = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            internal_gains_forecast=load_forecast,
            internal_gains_factor=internal_gains_factor,
        )

        demand_both_gains = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            solar_irradiance_forecast=solar_irradiance,
            window_area=window_area,
            shgc=shgc,
            internal_gains_forecast=load_forecast,
            internal_gains_factor=internal_gains_factor,
        )

        # Demand must never be negative
        self.assertTrue(
            np.all(demand_both_gains >= 0.0),
            "Demand with both gains should never be negative",
        )

        # Per-timestep checks: gains must never increase demand at any timestep
        self.assertTrue(
            np.all(demand_both_gains <= demand_no_gains),
            f"Combined gains should not increase demand at any timestep:\n"
            f"no_gains={demand_no_gains}, both_gains={demand_both_gains}",
        )
        self.assertTrue(
            np.all(demand_both_gains <= demand_solar_only),
            f"Combined gains should not increase demand vs solar-only at any timestep:\n"
            f"solar_only={demand_solar_only}, both_gains={demand_both_gains}",
        )
        self.assertTrue(
            np.all(demand_both_gains <= demand_internal_only),
            f"Combined gains should not increase demand vs internal-only at any timestep:\n"
            f"internal_only={demand_internal_only}, both_gains={demand_both_gains}",
        )

        # Total demand should also be reduced (sum check)
        self.assertLess(
            np.sum(demand_both_gains),
            np.sum(demand_solar_only),
            "Combined gains should reduce total demand more than solar only",
        )
        self.assertLess(
            np.sum(demand_both_gains),
            np.sum(demand_internal_only),
            "Combined gains should reduce total demand more than internal only",
        )
        self.assertLess(
            np.sum(demand_both_gains),
            np.sum(demand_no_gains),
            "Combined gains should reduce total demand vs no gains",
        )

    def test_calculate_heating_demand_physics_internal_gains_factor_zero(self):
        """Factor of 0 should have no effect (backwards compatibility)."""
        indoor_temp = 21.0
        outdoor_temps = np.array([5.0, 5.0, 5.0, 5.0])
        optimization_time_step = 30
        u_value = 0.35
        envelope_area = 380.0
        ventilation_rate = 0.4
        heated_volume = 240.0
        load_forecast = np.array([2000.0, 3000.0, 4000.0, 2500.0])  # W

        demand_no_internal = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
        )

        demand_with_zero_factor = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            internal_gains_forecast=load_forecast,
            internal_gains_factor=0.0,
        )

        # With factor=0, demand should be identical to no internal gains
        np.testing.assert_array_almost_equal(
            demand_no_internal,
            demand_with_zero_factor,
            decimal=10,
            err_msg="Factor=0 should produce identical results to no internal gains",
        )

    def test_calculate_heating_demand_physics_internal_gains_with_pandas_series(self):
        """Internal gains should work with pandas Series input."""
        indoor_temp = 21.0
        outdoor_temps = np.array([5.0, 5.0, 5.0, 5.0])
        optimization_time_step = 30
        u_value = 0.35
        envelope_area = 380.0
        ventilation_rate = 0.4
        heated_volume = 240.0
        load_array = np.array([2000.0, 3000.0, 4000.0, 2500.0])  # W
        load_series = pd.Series(load_array)
        internal_gains_factor = 0.8

        demand_from_array = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            internal_gains_forecast=load_array,
            internal_gains_factor=internal_gains_factor,
        )

        demand_from_series = utils.calculate_heating_demand_physics(
            u_value=u_value,
            envelope_area=envelope_area,
            ventilation_rate=ventilation_rate,
            heated_volume=heated_volume,
            indoor_target_temperature=indoor_temp,
            outdoor_temperature_forecast=outdoor_temps,
            optimization_time_step=optimization_time_step,
            internal_gains_forecast=load_series,
            internal_gains_factor=internal_gains_factor,
        )

        np.testing.assert_array_almost_equal(
            demand_from_array,
            demand_from_series,
            decimal=10,
            err_msg="Results should be identical for array and Series input",
        )

    def test_calculate_heating_demand_physics_internal_gains_mismatched_lengths(self):
        """Mismatched internal gains and outdoor temperature forecasts raise ValueError."""
        indoor_temp = 21.0
        outdoor_temps = np.array([0.0, 0.0, 0.0, 0.0])  # 4 elements
        optimization_time_step = 60
        u_value = 0.35
        envelope_area = 380.0
        ventilation_rate = 0.4
        heated_volume = 240.0

        # Internal gains forecast with different length (3 instead of 4)
        load_forecast_wrong_length = np.array([1000.0, 2000.0, 3000.0])  # 3 elements (W)
        internal_gains_factor = 0.7

        with self.assertRaises(ValueError) as context:
            utils.calculate_heating_demand_physics(
                u_value=u_value,
                envelope_area=envelope_area,
                ventilation_rate=ventilation_rate,
                heated_volume=heated_volume,
                indoor_target_temperature=indoor_temp,
                outdoor_temperature_forecast=outdoor_temps,
                optimization_time_step=optimization_time_step,
                internal_gains_forecast=load_forecast_wrong_length,
                internal_gains_factor=internal_gains_factor,
            )

        self.assertIn("internal_gains_forecast length", str(context.exception))
        self.assertIn("outdoor_temperature_forecast length", str(context.exception))

    def test_calculate_heating_demand_physics_internal_gains_factor_out_of_range(self):
        """Factor outside [0, 1] range raises ValueError."""
        indoor_temp = 21.0
        outdoor_temps = np.array([0.0, 0.0, 0.0, 0.0])
        optimization_time_step = 60
        u_value = 0.35
        envelope_area = 380.0
        ventilation_rate = 0.4
        heated_volume = 240.0
        load_forecast = np.array([1000.0, 2000.0, 3000.0, 1500.0])  # W

        # Test factor > 1
        with self.assertRaises(ValueError) as context:
            utils.calculate_heating_demand_physics(
                u_value=u_value,
                envelope_area=envelope_area,
                ventilation_rate=ventilation_rate,
                heated_volume=heated_volume,
                indoor_target_temperature=indoor_temp,
                outdoor_temperature_forecast=outdoor_temps,
                optimization_time_step=optimization_time_step,
                internal_gains_forecast=load_forecast,
                internal_gains_factor=1.5,  # Invalid: > 1
            )

        self.assertIn("internal_gains_factor must be between 0 and 1", str(context.exception))

        # Test factor < 0 should also raise ValueError
        with self.assertRaises(ValueError) as context_neg:
            utils.calculate_heating_demand_physics(
                u_value=u_value,
                envelope_area=envelope_area,
                ventilation_rate=ventilation_rate,
                heated_volume=heated_volume,
                indoor_target_temperature=indoor_temp,
                outdoor_temperature_forecast=outdoor_temps,
                optimization_time_step=optimization_time_step,
                internal_gains_forecast=load_forecast,
                internal_gains_factor=-0.5,  # Invalid: < 0
            )

        self.assertIn("internal_gains_factor must be between 0 and 1", str(context_neg.exception))

    def test_calculate_heating_demand_physics_internal_gains_warns_on_low_values(self):
        """Warning should be raised when values look like kW instead of W."""
        import warnings

        indoor_temp = 21.0
        outdoor_temps = np.array([0.0, 0.0, 0.0, 0.0])
        optimization_time_step = 60
        u_value = 0.35
        envelope_area = 380.0
        ventilation_rate = 0.4
        heated_volume = 240.0
        # Values that look like kW (1-5 range) instead of W (1000-5000 range)
        load_forecast_kw_mistake = np.array([1.0, 2.0, 3.0, 1.5])

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            utils.calculate_heating_demand_physics(
                u_value=u_value,
                envelope_area=envelope_area,
                ventilation_rate=ventilation_rate,
                heated_volume=heated_volume,
                indoor_target_temperature=indoor_temp,
                outdoor_temperature_forecast=outdoor_temps,
                optimization_time_step=optimization_time_step,
                internal_gains_forecast=load_forecast_kw_mistake,
                internal_gains_factor=0.7,
            )

            # Verify warning was raised
            self.assertEqual(len(w), 1)
            self.assertTrue(issubclass(w[0].category, UserWarning))
            self.assertIn("very low", str(w[0].message))
            self.assertIn("Watts, not kilowatts", str(w[0].message))

    def test_calculate_heating_demand_physics_cooling_sense_targets_hot_steps(self):
        """sense='cool': demand magnitude lands on HOT steps, not cold ones (#994).

        Base-safe: if the running build does not accept a ``sense`` argument the
        call falls back to the default (heating) behaviour, under which the
        magnitude ordering is INVERTED, so this test fails on the behavioural
        assertion rather than on a TypeError.
        """
        import inspect

        indoor_temp = 24.0
        # Hot day, cool night profile: steps 0-1 hot (outdoor > indoor),
        # steps 2-3 cool (outdoor < indoor).
        outdoor_temps = np.array([34.0, 30.0, 20.0, 16.0])
        kwargs = {
            "u_value": 0.30,
            "envelope_area": 342.0,
            "ventilation_rate": 0.3,
            "heated_volume": 597.0,
            "indoor_target_temperature": indoor_temp,
            "outdoor_temperature_forecast": outdoor_temps,
            "optimization_time_step": 60,
        }
        supports_sense = (
            "sense" in inspect.signature(utils.calculate_heating_demand_physics).parameters
        )
        if supports_sense:
            kwargs["sense"] = "cool"

        demand = utils.calculate_heating_demand_physics(**kwargs)

        hot_magnitude = abs(demand[0]) + abs(demand[1])
        cool_magnitude = abs(demand[2]) + abs(demand[3])

        # Cooling need must be driven by the HOT steps, not the cool ones.
        self.assertGreater(
            hot_magnitude,
            cool_magnitude,
            msg=(
                "Cooling demand should be non-zero when it is hot outside, near-zero "
                f"when it is cool (got hot={hot_magnitude:.4f} cool={cool_magnitude:.4f})"
            ),
        )

    def test_calculate_heating_demand_physics_cooling_sign_and_solar(self):
        """sense='cool': demand is signed as a heat gain (<= 0) and solar adds load.

        Skipped on builds without ``sense`` support so the suite stays green on
        base; the behavioural RED proof above is the base-sensitive one.
        """
        import inspect

        if "sense" not in inspect.signature(utils.calculate_heating_demand_physics).parameters:
            self.skipTest("running build has no cooling sense support")

        indoor_temp = 24.0
        outdoor_temps = np.array([34.0, 34.0, 34.0, 34.0])
        base_kwargs = {
            "u_value": 0.30,
            "envelope_area": 342.0,
            "ventilation_rate": 0.3,
            "heated_volume": 597.0,
            "indoor_target_temperature": indoor_temp,
            "outdoor_temperature_forecast": outdoor_temps,
            "optimization_time_step": 60,
            "sense": "cool",
        }

        demand_no_solar = utils.calculate_heating_demand_physics(**base_kwargs)
        # Signed as a heat gain: cooling demand is never positive.
        self.assertTrue(
            np.all(demand_no_solar <= 0.0),
            "Cooling demand should be returned as a heat gain (<= 0)",
        )

        # Solar gains ADD to the cooling load (push demand more negative).
        demand_with_solar = utils.calculate_heating_demand_physics(
            **base_kwargs,
            solar_irradiance_forecast=np.array([600.0, 600.0, 600.0, 600.0]),
            window_area=12.0,
            shgc=0.6,
        )
        self.assertTrue(
            np.all(demand_with_solar <= demand_no_solar + 1e-9),
            "Solar gains should increase cooling load (more negative demand)",
        )

    def test_calculate_heating_demand_physics_heating_sense_is_noop(self):
        """Default and explicit sense='heat' must be byte-identical (true no-op)."""
        import inspect

        indoor_temp = 21.0
        outdoor_temps = np.array([22.0, 15.0, 10.0, 5.0])
        kwargs = {
            "u_value": 0.35,
            "envelope_area": 380.0,
            "ventilation_rate": 0.4,
            "heated_volume": 240.0,
            "indoor_target_temperature": indoor_temp,
            "outdoor_temperature_forecast": outdoor_temps,
            "optimization_time_step": 60,
            "solar_irradiance_forecast": np.array([0.0, 200.0, 400.0, 0.0]),
            "window_area": 28.0,
            "shgc": 0.6,
        }
        demand_default = utils.calculate_heating_demand_physics(**kwargs)

        if "sense" in inspect.signature(utils.calculate_heating_demand_physics).parameters:
            demand_heat = utils.calculate_heating_demand_physics(**kwargs, sense="heat")
            np.testing.assert_array_equal(demand_default, demand_heat)

        # Heating demand stays non-negative regardless.
        self.assertTrue(np.all(demand_default >= 0.0))

    def test_calculate_cop_heatpump(self):
        """Test heat pump COP calculation utility function with Carnot-based formula."""
        # Test basic calculation with example outdoor temperatures
        supply_temp = 35.0  # °C
        carnot_efficiency = 0.4  # Typical value for real heat pumps (40% of Carnot)
        outdoor_temps = np.array([0.0, 5.0, 10.0, 15.0, 20.0])

        cops = utils.calculate_cop_heatpump(supply_temp, carnot_efficiency, outdoor_temps)

        # Verify output is numpy array
        self.assertIsInstance(cops, np.ndarray)
        # Verify output length matches input length
        self.assertEqual(len(cops), len(outdoor_temps))

        # Manually verify first value using Carnot formula:
        # COP = carnot_efficiency * T_supply_kelvin / (T_supply_kelvin - T_outdoor_kelvin)
        # COP = 0.4 * (35 + 273.15) / |(35 + 273.15) - (0 + 273.15)|
        # COP = 0.4 * 308.15 / 35 = 3.521...
        supply_kelvin = supply_temp + 273.15
        outdoor_kelvin = outdoor_temps[0] + 273.15
        expected_first_cop = carnot_efficiency * supply_kelvin / abs(supply_kelvin - outdoor_kelvin)
        self.assertAlmostEqual(cops[0], expected_first_cop, places=6)

        # Verify all COPs are non-negative
        self.assertTrue(np.all(cops >= 0.0))

        # Test with pandas Series input
        outdoor_temps_series = pd.Series(outdoor_temps)
        cops_from_series = utils.calculate_cop_heatpump(
            supply_temp, carnot_efficiency, outdoor_temps_series
        )
        np.testing.assert_array_almost_equal(cops, cops_from_series)

        # Test that COP decreases as temperature difference increases
        # When outdoor temp gets further from supply temp, COP should decrease
        outdoor_increasing = np.array([30.0, 25.0, 20.0, 15.0, 10.0])  # Getting colder
        cops_decreasing = utils.calculate_cop_heatpump(
            supply_temp, carnot_efficiency, outdoor_increasing
        )
        # Each successive COP should be lower as temp difference increases
        for i in range(len(cops_decreasing) - 1):
            self.assertGreaterEqual(cops_decreasing[i], cops_decreasing[i + 1])

        # Test with different carnot_efficiency values
        carnot_eff_high = 0.5
        cops_high_eff = utils.calculate_cop_heatpump(supply_temp, carnot_eff_high, outdoor_temps)
        # Higher Carnot efficiency should give proportionally higher COPs (subject to 8.0 cap)
        expected_ratio = carnot_eff_high / carnot_efficiency
        expected_cops_uncapped = cops * expected_ratio
        expected_cops_capped = np.minimum(expected_cops_uncapped, 8.0)
        np.testing.assert_array_almost_equal(cops_high_eff, expected_cops_capped)

        # Test realistic scenario: heat pump at 35°C supply, 5°C outdoor
        # COP = 0.4 * 308.15 / |308.15 - 278.15| = 0.4 * 308.15 / 30 = 4.108
        cop_realistic = utils.calculate_cop_heatpump(35.0, 0.4, np.array([5.0]))
        expected_realistic = 0.4 * (35 + 273.15) / abs((35 + 273.15) - (5 + 273.15))
        self.assertAlmostEqual(cop_realistic[0], expected_realistic, places=6)
        # Typical heat pump COP should be in range 2-6 for normal conditions
        self.assertGreater(cop_realistic[0], 2.0)
        self.assertLess(cop_realistic[0], 6.0)

    def test_calculate_cop_heatpump_edge_case_warning(self):
        """Test COP calculation logs warning when outdoor temp >= supply temp."""

        # Test case where outdoor temps exceed or equal supply temp
        supply_temp = 30.0
        carnot_eff = 0.4
        # Mix of normal and problematic outdoor temps
        outdoor_temps = np.array([5.0, 10.0, 30.0, 35.0, 40.0])  # Last 3 >= supply

        # Capture log messages
        with self.assertLogs("emhass.utils", level="WARNING") as log_context:
            cops = utils.calculate_cop_heatpump(supply_temp, carnot_eff, outdoor_temps)

            # Verify warning was logged
            self.assertTrue(
                any(
                    "outdoor temperature >= supply temperature" in msg for msg in log_context.output
                ),
                "Should log warning about non-physical temperature scenario",
            )

        # Verify result is still valid (uses COP=1.0 for non-physical scenarios)
        self.assertIsInstance(cops, np.ndarray)
        self.assertEqual(len(cops), len(outdoor_temps))
        self.assertTrue(np.all(cops >= 1.0), "All COPs should be >= 1.0 (lower bound)")
        self.assertTrue(np.all(cops <= 8.0), "All COPs should be <= 8.0 (upper bound)")
        self.assertTrue(np.all(np.isfinite(cops)), "All COPs should be finite (no inf/nan)")
        # Non-physical scenarios (outdoor >= supply) should get COP=1.0 (direct electric heating)
        # outdoor_temps = [5, 10, 30, 35, 40], supply = 30
        # Valid: cops[0], cops[1]  (5 < 30, 10 < 30)
        # Invalid: cops[2], cops[3], cops[4]  (30 >= 30, 35 > 30, 40 > 30)
        self.assertEqual(cops[2], 1.0, "Boundary case (equal temps) should have COP=1.0")
        self.assertEqual(
            cops[3], 1.0, "Non-physical scenario (outdoor > supply) should have COP=1.0"
        )
        self.assertEqual(
            cops[4], 1.0, "Non-physical scenario (outdoor > supply) should have COP=1.0"
        )
        # Valid scenarios should have reasonable COP > 1.0
        self.assertGreater(cops[0], 1.0, "Valid scenario should have COP > 1.0")
        self.assertGreater(cops[1], 1.0, "Valid scenario should have COP > 1.0")

    def test_calculate_cop_heatpump_cooling_mode(self):
        """Cooling mode uses the inverted Carnot lift (outdoor - supply)."""
        supply_temp = 18.5
        carnot_eff = 0.45
        outdoor_temps = np.array([24.0, 30.0])

        cops = utils.calculate_cop_heatpump(
            supply_temp,
            carnot_eff,
            outdoor_temps,
            mode="cool",
        )

        supply_kelvin = supply_temp + 273.15
        expected = carnot_eff * supply_kelvin / ((outdoor_temps + 273.15) - supply_kelvin)
        expected = np.clip(expected, 1.0, 8.0)

        np.testing.assert_allclose(cops, expected)
        self.assertTrue(np.all(cops > 1.0))

    def test_calculate_cop_heatpump_cooling_mode_warning(self):
        """Cooling mode warns and clamps to COP=1.0 when outdoor <= supply."""
        supply_temp = 18.5
        carnot_eff = 0.45
        outdoor_temps = np.array([15.0, 18.5, 22.0])

        with self.assertLogs("emhass.utils", level="WARNING") as log_context:
            cops = utils.calculate_cop_heatpump(
                supply_temp,
                carnot_eff,
                outdoor_temps,
                mode="cool",
            )

            self.assertTrue(
                any(
                    "outdoor temperature <= supply temperature" in msg for msg in log_context.output
                )
            )

        self.assertEqual(cops[0], 1.0)
        self.assertEqual(cops[1], 1.0)
        self.assertGreater(cops[2], 1.0)

    def test_calculate_cop_heatpump_invalid_mode_raises(self):
        """Invalid mode must fail explicitly instead of silently falling back."""
        with self.assertRaises(ValueError) as ctx:
            utils.calculate_cop_heatpump(
                supply_temperature=35.0,
                carnot_efficiency=0.4,
                outdoor_temperature_forecast=np.array([5.0, 10.0]),
                mode=" typo ",
            )
        self.assertIn("COP calculation", str(ctx.exception))
        self.assertIn("Expected 'heat' or 'cool'", str(ctx.exception))

    def test_normalize_heat_cool_mode(self):
        self.assertEqual(utils.normalize_heat_cool_mode(" HeAt "), "heat")
        self.assertEqual(utils.normalize_heat_cool_mode(" COOL "), "cool")

        with self.assertRaises(ValueError) as ctx:
            utils.normalize_heat_cool_mode(" typo ", field_name="sense", context="thermal_battery")
        self.assertIn("thermal_battery", str(ctx.exception))
        self.assertIn("invalid sense", str(ctx.exception))

    def test_calculate_thermal_loss_signed(self):
        """Test thermal loss sign-switching utility function based on Langer & Volling (2020)."""
        # Test basic calculation with temperatures crossing the indoor threshold
        indoor_temp = 20.0
        base_loss = 0.045
        # Outdoor temps: some below indoor (loss), some above indoor (gain)
        outdoor_temps = np.array([10.0, 15.0, 20.0, 25.0, 30.0])

        losses = utils.calculate_thermal_loss_signed(outdoor_temps, indoor_temp, base_loss)

        # Verify output is numpy array
        self.assertIsInstance(losses, np.ndarray)
        # Verify output length matches input length
        self.assertEqual(len(losses), len(outdoor_temps))

        # Verify sign switching based on temperature threshold
        # When outdoor < indoor: Hot(h) = 0, Loss = base_loss * (1 - 2*0) = +base_loss (positive loss)
        # When outdoor >= indoor: Hot(h) = 1, Loss = base_loss * (1 - 2*1) = -base_loss (negative loss/gain)
        self.assertAlmostEqual(losses[0], base_loss, places=6)  # 10°C < 20°C: +loss
        self.assertAlmostEqual(losses[1], base_loss, places=6)  # 15°C < 20°C: +loss
        self.assertAlmostEqual(losses[2], -base_loss, places=6)  # 20°C >= 20°C: -loss (gain)
        self.assertAlmostEqual(losses[3], -base_loss, places=6)  # 25°C >= 20°C: -loss (gain)
        self.assertAlmostEqual(losses[4], -base_loss, places=6)  # 30°C >= 20°C: -loss (gain)

        # Test with pandas Series input
        outdoor_temps_series = pd.Series(outdoor_temps)
        losses_from_series = utils.calculate_thermal_loss_signed(
            outdoor_temps_series, indoor_temp, base_loss
        )
        np.testing.assert_array_almost_equal(losses, losses_from_series)

        # Test winter scenario: all outdoor temps below indoor (all positive losses)
        outdoor_winter = np.array([0.0, 5.0, 10.0, 15.0])
        losses_winter = utils.calculate_thermal_loss_signed(outdoor_winter, indoor_temp, base_loss)
        self.assertTrue(np.all(losses_winter > 0))
        self.assertTrue(np.allclose(losses_winter, base_loss))

        # Test summer scenario: all outdoor temps above indoor (all negative losses)
        outdoor_summer = np.array([25.0, 30.0, 35.0, 40.0])
        losses_summer = utils.calculate_thermal_loss_signed(outdoor_summer, indoor_temp, base_loss)
        self.assertTrue(np.all(losses_summer < 0))
        self.assertTrue(np.allclose(losses_summer, -base_loss))

        # Test with different base_loss value
        base_loss_2 = 0.1
        losses_2 = utils.calculate_thermal_loss_signed(outdoor_temps, indoor_temp, base_loss_2)
        # Verify magnitude is scaled by base_loss
        expected_ratio = base_loss_2 / base_loss
        np.testing.assert_array_almost_equal(losses_2, losses * expected_ratio)

        # Test formula correctness per Langer & Volling (2020) Equation B.13
        # Loss+/- = base_loss * (1 - 2 * Hot(h))
        # Manual verification for outdoor_temp = 18°C (< 20°C indoor)
        loss_manual_cold = base_loss * (1 - 2 * 0)
        self.assertAlmostEqual(loss_manual_cold, base_loss, places=6)

        # Manual verification for outdoor_temp = 22°C (>= 20°C indoor)
        loss_manual_warm = base_loss * (1 - 2 * 1)
        self.assertAlmostEqual(loss_manual_warm, -base_loss, places=6)


class TestResolveThermalBatteryCop(unittest.TestCase):
    """Tests for the dispatch helper that picks between Carnot COP and flat efficiency."""

    def test_efficiency_mode_returns_flat_array(self):
        """When 'efficiency' is set, return a flat conversion-factor array."""
        hc = {"efficiency": 0.9}
        outdoor = np.array([0.0, 5.0, 10.0, 15.0])
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=4)
        np.testing.assert_array_almost_equal(cops, np.full(4, 0.9))

    def test_efficiency_mode_ignores_outdoor_temperature(self):
        """Flat efficiency does not vary with outdoor temperature."""
        hc = {"efficiency": 0.85}
        hot = utils.resolve_thermal_battery_cop(hc, np.array([20.0] * 6), length=6)
        cold = utils.resolve_thermal_battery_cop(hc, np.array([-15.0] * 6), length=6)
        np.testing.assert_array_almost_equal(hot, cold)
        self.assertTrue(np.all(hot == 0.85))

    def test_efficiency_mode_does_not_require_supply_temperature(self):
        """Constant-efficiency mode works without a supply_temperature field."""
        hc = {"efficiency": 0.9}  # no supply_temperature, no carnot_efficiency
        cops = utils.resolve_thermal_battery_cop(hc, np.array([5.0, 5.0]), length=2)
        np.testing.assert_array_almost_equal(cops, np.array([0.9, 0.9]))

    def test_heatpump_mode_falls_back_to_carnot(self):
        """When 'efficiency' is not set, fall back to the existing Carnot COP."""
        hc = {"supply_temperature": 35.0, "carnot_efficiency": 0.4}
        outdoor = np.array([5.0])
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=1)
        expected = utils.calculate_cop_heatpump(35.0, 0.4, outdoor)
        np.testing.assert_array_almost_equal(cops, expected)

    def test_heatpump_source_temperature_overrides_outdoor_for_cop(self):
        """A configured source temperature replaces outdoor air only in the COP."""
        outdoor = np.array([0.0, 10.0, 20.0])
        hc = {
            "heating_curve": {"slope": 0.5, "offset": 40.0},
            "source_temperature": 8.0,
            "carnot_efficiency": 0.4,
        }
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=3)
        supply = utils.apply_heating_curve(hc["heating_curve"], outdoor)
        expected = utils.calculate_cop_heatpump(supply, 0.4, np.full(3, 8.0))
        np.testing.assert_array_almost_equal(cops, expected)

    def test_heatpump_source_temperature_must_be_a_finite_number(self):
        for source_temperature in (True, float("nan"), "8"):
            with self.subTest(source_temperature=source_temperature):
                with self.assertRaisesRegex(ValueError, "source_temperature"):
                    utils.resolve_thermal_battery_cop(
                        {"supply_temperature": 35.0, "source_temperature": source_temperature},
                        np.array([5.0]),
                        length=1,
                    )

    def test_heatpump_mode_default_carnot_efficiency(self):
        """carnot_efficiency defaults to 0.4 when not set."""
        hc_explicit = {"supply_temperature": 35.0, "carnot_efficiency": 0.4}
        hc_implicit = {"supply_temperature": 35.0}
        outdoor = np.array([0.0, 5.0, 10.0])
        cops_explicit = utils.resolve_thermal_battery_cop(hc_explicit, outdoor, length=3)
        cops_implicit = utils.resolve_thermal_battery_cop(hc_implicit, outdoor, length=3)
        np.testing.assert_array_almost_equal(cops_explicit, cops_implicit)

    def test_heatpump_mode_cooling_sense_uses_cooling_cop(self):
        """resolve_thermal_battery_cop should forward sense='cool' to COP calc."""
        hc = {
            "sense": "cool",
            "supply_temperature": 18.5,
            "carnot_efficiency": 0.45,
        }
        outdoor = np.array([24.0, 30.0])
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=2)
        expected = utils.calculate_cop_heatpump(18.5, 0.45, outdoor, mode="cool")
        np.testing.assert_array_almost_equal(cops, expected)

    def test_heatpump_mode_invalid_sense_raises(self):
        hc = {
            "sense": "invalid",
            "supply_temperature": 18.5,
            "carnot_efficiency": 0.45,
        }
        outdoor = np.array([24.0, 30.0])
        with self.assertRaises(ValueError) as ctx:
            utils.resolve_thermal_battery_cop(hc, outdoor, length=2)
        self.assertIn("thermal_battery", str(ctx.exception))
        self.assertIn("invalid sense", str(ctx.exception))

    def test_sense_null_falls_back_to_heat(self):
        outdoor = np.array([0.0, 5.0])
        expected = utils.calculate_cop_heatpump(35.0, 0.4, outdoor, mode="heat")
        hc = {"sense": None, "supply_temperature": 35.0}
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=2)
        np.testing.assert_array_almost_equal(cops, expected)

    def test_missing_both_efficiency_and_supply_temperature_raises(self):
        """At least one of efficiency or supply_temperature must be set."""
        hc = {"carnot_efficiency": 0.4}
        outdoor = np.array([5.0])
        with self.assertRaises(ValueError) as ctx:
            utils.resolve_thermal_battery_cop(hc, outdoor, length=1)
        self.assertIn("efficiency", str(ctx.exception))
        self.assertIn("supply_temperature", str(ctx.exception))

    def test_nonpositive_efficiency_raises(self):
        """efficiency must be strictly positive."""
        for bad in (0.0, -0.5):
            hc = {"efficiency": bad}
            with self.assertRaises(ValueError) as ctx:
                utils.resolve_thermal_battery_cop(hc, np.array([5.0]), length=1)
            self.assertIn("positive", str(ctx.exception))

    def test_length_truncation_in_heatpump_mode(self):
        """When `length` is given, the returned array is truncated."""
        hc = {"supply_temperature": 35.0}
        outdoor = np.array([0.0, 5.0, 10.0, 15.0, 20.0])
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=3)
        self.assertEqual(len(cops), 3)

    def test_length_none_returns_full_forecast(self):
        """When `length` is None, return the full forecast length."""
        hc = {"supply_temperature": 35.0}
        outdoor = np.array([0.0, 5.0, 10.0])
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=None)
        self.assertEqual(len(cops), 3)

    def test_efficiency_mode_accepts_outdoor_none_when_length_given(self):
        """Constant-efficiency mode ignores outdoor; passing None is allowed
        when `length` is supplied explicitly."""
        hc = {"efficiency": 0.9}
        cops = utils.resolve_thermal_battery_cop(hc, None, length=4)
        np.testing.assert_array_almost_equal(cops, np.full(4, 0.9))

    def test_efficiency_mode_outdoor_none_without_length_raises(self):
        """Constant-efficiency mode with outdoor=None and length=None is
        ambiguous and raises with a clear message."""
        hc = {"efficiency": 0.9}
        with self.assertRaises(ValueError) as ctx:
            utils.resolve_thermal_battery_cop(hc, None, length=None)
        self.assertIn("length", str(ctx.exception))

    def test_heatpump_mode_outdoor_none_raises(self):
        """Heat-pump mode requires outdoor temperature; None must raise."""
        hc = {"supply_temperature": 35.0}
        with self.assertRaises(ValueError) as ctx:
            utils.resolve_thermal_battery_cop(hc, None, length=3)
        self.assertIn("outdoor_temperature_forecast", str(ctx.exception))

    def test_supply_temperature_profile_per_step(self):
        """A per-timestep supply profile prices each step at its own supply T (#1327)."""
        profile = [30.0, 35.0, 40.0, 45.0]
        outdoor = np.array([0.0, 0.0, 0.0, 0.0])
        hc = {"supply_temperature": profile, "carnot_efficiency": 0.4}
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=4)
        expected = utils.calculate_cop_heatpump(np.array(profile), 0.4, outdoor)
        np.testing.assert_array_almost_equal(cops, expected)
        # At a fixed outdoor temperature a hotter supply is a larger lift, so the
        # COP has to fall as the profile rises.
        self.assertTrue(np.all(np.diff(cops) < 0))

    def test_supply_temperature_profile_single_value_broadcasts(self):
        """A one-element list means the same as the scalar it generalizes."""
        outdoor = np.array([0.0, 5.0, 10.0])
        scalar = utils.resolve_thermal_battery_cop({"supply_temperature": 35.0}, outdoor, length=3)
        listed = utils.resolve_thermal_battery_cop(
            {"supply_temperature": [35.0]}, outdoor, length=3
        )
        np.testing.assert_array_almost_equal(scalar, listed)

    def test_supply_temperature_profile_accepts_pandas_series(self):
        """A Series is accepted and means the same as the equivalent list."""
        outdoor = np.array([0.0, 5.0, 10.0])
        as_series = utils.resolve_thermal_battery_cop(
            {"supply_temperature": pd.Series([30.0, 32.0, 34.0])}, outdoor, length=3
        )
        as_list = utils.resolve_thermal_battery_cop(
            {"supply_temperature": [30.0, 32.0, 34.0]}, outdoor, length=3
        )
        np.testing.assert_array_almost_equal(as_series, as_list)

    def test_supply_temperature_profile_longer_than_horizon_is_truncated(self):
        """A profile longer than the horizon is truncated, like the COP array."""
        outdoor = np.array([0.0, 5.0])
        hc = {"supply_temperature": [30.0, 31.0, 32.0, 33.0]}
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=2)
        expected = utils.calculate_cop_heatpump(np.array([30.0, 31.0]), 0.4, outdoor)
        np.testing.assert_array_almost_equal(cops, expected)

    def test_supply_temperature_profile_shorter_than_horizon_raises(self):
        """A too-short profile raises instead of inventing the missing temperatures."""
        outdoor = np.array([0.0, 5.0, 10.0, 15.0])
        with self.assertRaises(ValueError) as ctx:
            utils.resolve_thermal_battery_cop(
                {"supply_temperature": [30.0, 31.0]}, outdoor, length=4
            )
        self.assertIn("supply_temperature", str(ctx.exception))

    def test_supply_temperature_profile_rejects_non_finite(self):
        """A NaN in the profile is a configuration error, not a COP of NaN."""
        outdoor = np.array([0.0, 5.0])
        with self.assertRaises(ValueError):
            utils.resolve_thermal_battery_cop(
                {"supply_temperature": [30.0, float("nan")]}, outdoor, length=2
            )

    def test_supply_temperature_profile_rejects_nested_list(self):
        """A nested list is rejected rather than silently flattened."""
        outdoor = np.array([0.0, 5.0])
        with self.assertRaises(ValueError):
            utils.resolve_thermal_battery_cop(
                {"supply_temperature": [[30.0, 31.0], [32.0, 33.0]]}, outdoor, length=2
            )

    def test_supply_temperature_profile_rejects_strings_and_booleans(self):
        """A string or a bool is a config error, not a temperature: converted with
        plain `dtype=float`, "30" would be read as 30.0 and True as 1.0."""
        outdoor = np.array([0.0, 5.0])
        for bad in (["30", "31"], [True, False]):
            with self.assertRaises(ValueError) as ctx:
                utils.resolve_thermal_battery_cop({"supply_temperature": bad}, outdoor, length=2)
            self.assertIn("supply_temperature", str(ctx.exception))

    def test_supply_temperature_profile_accepts_numpy_scalars(self):
        """A list built from a NumPy computation holds NumPy scalars, which are
        numbers like their Python equivalents; the same values in an array already
        passed through `tolist()`."""
        outdoor = np.array([0.0, 5.0])
        scalars = utils.resolve_thermal_battery_cop(
            {"supply_temperature": [np.int64(30), np.int32(31)]}, outdoor, length=2
        )
        floats = utils.resolve_thermal_battery_cop(
            {"supply_temperature": [np.float32(30.0), np.float64(31.0)]}, outdoor, length=2
        )
        expected = utils.resolve_thermal_battery_cop(
            {"supply_temperature": [30.0, 31.0]}, outdoor, length=2
        )
        np.testing.assert_array_equal(scalars, expected)
        np.testing.assert_array_equal(floats, expected)

    def test_supply_temperature_profile_truncates_a_longer_outdoor_forecast(self):
        """`length` cuts the horizon on both sides: the profile is truncated to it,
        so the outdoor forecast driving the Carnot lift has to be cut as well."""
        outdoor = np.array([0.0, 5.0, 10.0, 15.0, 20.0])
        hc = {"supply_temperature": [30.0, 31.0, 32.0, 33.0, 34.0]}
        cops = utils.resolve_thermal_battery_cop(hc, outdoor, length=3)
        expected = utils.calculate_cop_heatpump(np.array([30.0, 31.0, 32.0]), 0.4, outdoor[:3])
        np.testing.assert_array_almost_equal(cops, expected)


class TestCalculateSurfaceSolarGain(unittest.TestCase):
    """Tests for the pool/outdoor-thermal-mass solar absorption helper."""

    def test_returns_none_when_absorption_area_unset(self):
        hc = {}  # no solar_absorption_area
        result = utils.calculate_surface_solar_gain(
            hc, np.array([500.0, 600.0]), optimization_time_step_minutes=30, length=2
        )
        self.assertIsNone(result)

    def test_returns_none_when_absorption_area_zero(self):
        hc = {"solar_absorption_area": 0.0}
        result = utils.calculate_surface_solar_gain(
            hc, np.array([500.0]), optimization_time_step_minutes=30, length=1
        )
        self.assertIsNone(result)

    def test_returns_none_when_ghi_forecast_none(self):
        hc = {"solar_absorption_area": 30.0}
        result = utils.calculate_surface_solar_gain(
            hc, None, optimization_time_step_minutes=30, length=4
        )
        self.assertIsNone(result)

    def test_computes_expected_gain(self):
        """100 W/m² over 30 min on a 30 m² pool at 0.7 absorption =
        100 * 30 * 0.7 / 1000 * 0.5 = 1.05 kWh per timestep."""
        hc = {"solar_absorption_area": 30.0, "solar_absorption_factor": 0.7}
        result = utils.calculate_surface_solar_gain(
            hc, np.array([100.0, 200.0]), optimization_time_step_minutes=30, length=2
        )
        np.testing.assert_array_almost_equal(result, np.array([1.05, 2.10]))

    def test_default_absorption_factor_is_0_7(self):
        hc = {"solar_absorption_area": 30.0}
        result = utils.calculate_surface_solar_gain(
            hc, np.array([1000.0]), optimization_time_step_minutes=60, length=1
        )
        # 1000 * 30 * 0.7 / 1000 * 1 = 21 kWh
        np.testing.assert_array_almost_equal(result, np.array([21.0]))

    def test_length_pads_with_zero(self):
        """When ghi is shorter than length, pad with zeros (no solar at night)."""
        hc = {"solar_absorption_area": 10.0, "solar_absorption_factor": 0.5}
        result = utils.calculate_surface_solar_gain(
            hc, np.array([200.0]), optimization_time_step_minutes=60, length=3
        )
        # First slot: 200*10*0.5/1000*1 = 1.0 kWh; remaining padded to zero
        np.testing.assert_array_almost_equal(result, np.array([1.0, 0.0, 0.0]))

    def test_length_truncates_excess(self):
        hc = {"solar_absorption_area": 10.0, "solar_absorption_factor": 1.0}
        ghi = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
        result = utils.calculate_surface_solar_gain(
            hc, ghi, optimization_time_step_minutes=60, length=2
        )
        self.assertEqual(len(result), 2)
        np.testing.assert_array_almost_equal(result, np.array([1.0, 2.0]))

    def test_negative_absorption_factor_raises(self):
        hc = {"solar_absorption_area": 10.0, "solar_absorption_factor": -0.1}
        with self.assertRaises(ValueError) as ctx:
            utils.calculate_surface_solar_gain(
                hc, np.array([100.0]), optimization_time_step_minutes=60, length=1
            )
        self.assertIn(">= 0", str(ctx.exception))

    def test_zero_absorption_factor_returns_zero_array(self):
        """A fully-covered pool (factor=0) absorbs nothing."""
        hc = {"solar_absorption_area": 30.0, "solar_absorption_factor": 0.0}
        result = utils.calculate_surface_solar_gain(
            hc, np.array([500.0, 600.0]), optimization_time_step_minutes=30, length=2
        )
        np.testing.assert_array_almost_equal(result, np.zeros(2))


class TestApplyHeatingCurve(unittest.TestCase):
    """Heating-curve: T_supply = clip(offset - slope*T_outdoor, min, max)."""

    def test_linear_curve_negative_slope_clipped_high(self):
        """Cold outdoor should raise supply T, clipped at max_supply."""
        curve = {"slope": 1.5, "offset": 35.0, "min_supply": 25.0, "max_supply": 55.0}
        outdoor = np.array([-10.0, 0.0, 5.0, 15.0, 25.0])
        supply = utils.apply_heating_curve(curve, outdoor)
        # at -10: 35 + 15 = 50 (within bounds)
        # at  0: 35 (within bounds)
        # at  5: 27.5
        # at 15: 12.5 -> clipped to 25
        # at 25: -2.5 -> clipped to 25
        np.testing.assert_array_almost_equal(supply, [50.0, 35.0, 27.5, 25.0, 25.0])

    def test_curve_clipped_at_max(self):
        """Very cold outdoor should clip at max_supply."""
        curve = {"slope": 2.0, "offset": 40.0, "min_supply": 30.0, "max_supply": 50.0}
        outdoor = np.array([-20.0, -10.0, 0.0])
        supply = utils.apply_heating_curve(curve, outdoor)
        # at -20: 40 + 40 = 80 -> clipped to 50
        # at -10: 40 + 20 = 60 -> clipped to 50
        # at   0: 40 (within bounds)
        np.testing.assert_array_almost_equal(supply, [50.0, 50.0, 40.0])

    def test_default_bounds(self):
        """min_supply defaults to 25, max_supply to 70."""
        curve = {"slope": 1.0, "offset": 30.0}
        outdoor = np.array([-50.0, 50.0])
        supply = utils.apply_heating_curve(curve, outdoor)
        # -50: 30+50=80 -> clipped to 70 default
        #  50: 30-50=-20 -> clipped to 25 default
        np.testing.assert_array_almost_equal(supply, [70.0, 25.0])

    def test_inverted_bounds_raises(self):
        """min_supply >= max_supply is a config error."""
        curve = {"slope": 1.0, "offset": 30.0, "min_supply": 60.0, "max_supply": 40.0}
        with self.assertRaises(ValueError) as ctx:
            utils.apply_heating_curve(curve, np.array([5.0]))
        self.assertIn("min_supply", str(ctx.exception))

    def test_accepts_pandas_series(self):
        """pd.Series input should produce numpy output."""
        curve = {"slope": 1.0, "offset": 30.0, "min_supply": 25.0, "max_supply": 50.0}
        outdoor = pd.Series([0.0, 10.0, 20.0])
        supply = utils.apply_heating_curve(curve, outdoor)
        np.testing.assert_array_almost_equal(supply, [30.0, 25.0, 25.0])


class TestResolveMinTemperatures(unittest.TestCase):
    """Weather-compensated min buffer T floor (radiator emission floor)."""

    def test_static_only(self):
        """A config with only static `min_temperatures` returns it unchanged."""
        cfg = {"min_temperatures": [25.0] * 48}
        out = utils.resolve_min_temperatures(cfg, None, length=48)
        self.assertEqual(out, [25.0] * 48)

    def test_null_entries_become_none_not_nan(self):
        """A null/None entry (an unbounded step) must come back as None, not nan.
        np.asarray(dtype=float) turns None into nan; if that leaked, the downstream
        `v is not None` guards in the bound/penalty builders would pass it straight
        into the LP as a `>= nan` constraint."""
        cfg = {"min_temperatures": [45.0, None, 45.0, None, 45.0]}
        out = utils.resolve_min_temperatures(cfg, None, length=5)
        self.assertEqual(out, [45.0, None, 45.0, None, 45.0])
        self.assertFalse(
            any(isinstance(v, float) and np.isnan(v) for v in out),
            "no nan may leak from a null floor entry",
        )

    def test_curve_only(self):
        """A config with only `min_temperature_curve` returns per-slot derived floor."""
        cfg = {
            "min_temperature_curve": {
                "slope": 1.0,
                "offset": 35.0,
                "min_supply": 30.0,
                "max_supply": 55.0,
            }
        }
        outdoor = np.array([-5.0, 0.0, 5.0, 15.0, 25.0])
        out = utils.resolve_min_temperatures(cfg, outdoor, length=5)
        # at -5: 35-(-5)=40 -> 40
        # at  0: 35 -> 35
        # at  5: 30 -> 30
        # at 15: 20 -> clipped to 30
        # at 25: 10 -> clipped to 30
        self.assertEqual(out, [40.0, 35.0, 30.0, 30.0, 30.0])

    def test_curve_and_static_max_wins_elementwise(self):
        """When both are set, element-wise max is taken (more conservative floor wins)."""
        cfg = {
            "min_temperatures": [20.0, 30.0, 40.0, 50.0, 60.0],
            "min_temperature_curve": {
                "slope": 1.0,
                "offset": 35.0,
                "min_supply": 30.0,
                "max_supply": 55.0,
            },
        }
        # curve at outdoor = -5,0,5,15,25 -> [40, 35, 30, 30, 30]
        # static                          -> [20, 30, 40, 50, 60]
        # elementwise max                 -> [40, 35, 40, 50, 60]
        outdoor = np.array([-5.0, 0.0, 5.0, 15.0, 25.0])
        out = utils.resolve_min_temperatures(cfg, outdoor, length=5)
        self.assertEqual(out, [40.0, 35.0, 40.0, 50.0, 60.0])

    def test_null_static_entry_defers_to_curve(self):
        """A None static entry means "no static floor at this step" - the curve
        floor must survive there, not be poisoned to None by a NaN-propagating
        max. Regression: np.maximum(nan, curve) is nan, which the nan->None
        mapping then turned into "no floor at all" for exactly the slots the
        user marked curve-only."""
        cfg = {
            "min_temperatures": [20.0, None, 20.0, None, 60.0],
            "min_temperature_curve": {
                "slope": 1.0,
                "offset": 35.0,
                "min_supply": 30.0,
                "max_supply": 55.0,
            },
        }
        # curve at outdoor = -5,0,5,15,25 -> [40, 35, 30, 30, 30]
        # static                          -> [20, None, 20, None, 60]
        # expected: None defers to curve  -> [40, 35, 30, 30, 60]
        outdoor = np.array([-5.0, 0.0, 5.0, 15.0, 25.0])
        out = utils.resolve_min_temperatures(cfg, outdoor, length=5)
        self.assertEqual(out, [40.0, 35.0, 30.0, 30.0, 60.0])

    def test_floor_of_30_via_curve_min_supply(self):
        """User-friendly pattern: curve with min_supply=30 keeps buffer at 30 even in summer."""
        cfg = {
            "min_temperature_curve": {
                "slope": 1.0,
                "offset": 35.0,
                "min_supply": 30.0,
                "max_supply": 50.0,
            }
        }
        # Summer outdoor: 20, 25, 30 °C - curve says 15, 10, 5 -> all clipped to 30
        out = utils.resolve_min_temperatures(cfg, np.array([20.0, 25.0, 30.0]), length=3)
        self.assertEqual(out, [30.0, 30.0, 30.0])

    def test_neither_set_returns_empty(self):
        """Tank with no min config returns empty list (caller raises)."""
        cfg = {}
        out = utils.resolve_min_temperatures(cfg, np.array([5.0]), length=1)
        self.assertEqual(out, [])

    def test_curve_without_outdoor_raises(self):
        """min_temperature_curve requires outdoor temperature input."""
        cfg = {"min_temperature_curve": {"slope": 1.0, "offset": 35.0}}
        with self.assertRaises(ValueError) as ctx:
            utils.resolve_min_temperatures(cfg, None, length=1)
        self.assertIn("outdoor", str(ctx.exception))

    def test_short_static_list_padded(self):
        """Static list shorter than horizon is padded with its last value."""
        cfg = {"min_temperatures": [25.0, 28.0]}
        outdoor = None  # curve absent so outdoor not needed
        out = utils.resolve_min_temperatures(cfg, outdoor, length=4)
        self.assertEqual(out, [25.0, 28.0, 28.0, 28.0])

    def test_scalar_min_temperature_normalised(self):
        """A scalar (int / float) under the singular `min_temperature` key is
        accepted and treated as a one-element list (padded to horizon)."""
        # float scalar
        cfg = {"min_temperature": 20.0}
        out = utils.resolve_min_temperatures(cfg, None, length=3)
        self.assertEqual(out, [20.0, 20.0, 20.0])

        # int scalar
        cfg_int = {"min_temperature": 18}
        out_int = utils.resolve_min_temperatures(cfg_int, None, length=2)
        self.assertEqual(out_int, [18.0, 18.0])


class TestResolveThermalBatteryCopHeatingCurve(unittest.TestCase):
    """resolve_thermal_battery_cop with heating_curve."""

    def test_heating_curve_produces_per_slot_cop_variation(self):
        """COP should differ between cold and mild slots when heating curve drops supply T."""
        hc = {
            "heating_curve": {"slope": 1.0, "offset": 30.0, "min_supply": 25.0, "max_supply": 55.0},
            "carnot_efficiency": 0.45,
        }
        # Cold morning, mild noon
        outdoor = np.array([-5.0, -5.0, 0.0, 5.0, 10.0, 15.0])
        cops = utils.resolve_thermal_battery_cop(hc, outdoor)
        # At -5 outdoor: supply = 35, ΔT = 40 -> COP = 0.45 * 308 / 40 ≈ 3.47
        # At 15 outdoor: supply = 25 (clipped), ΔT = 10 -> COP = 0.45 * 298 / 10 ≈ 13.4 -> capped at 8.0
        # COP should increase as outdoor rises (closer to supply T)
        self.assertLess(cops[0], cops[-1])
        self.assertGreater(cops[-1], 5.0)  # mild day, high COP

    def test_heating_curve_takes_precedence_over_constant(self):
        """If both heating_curve and supply_temperature are set, heating_curve wins."""
        hc = {
            "heating_curve": {"slope": 1.0, "offset": 30.0, "min_supply": 25.0, "max_supply": 55.0},
            "supply_temperature": 55.0,  # would give much lower COP - should be ignored
            "carnot_efficiency": 0.4,
        }
        outdoor = np.array([10.0])
        cops = utils.resolve_thermal_battery_cop(hc, outdoor)
        # heating_curve at 10 outdoor: supply = 25 (clipped), so high COP
        # If supply_temperature=55 had been used: COP = 0.4 * 328 / 45 ≈ 2.92
        self.assertGreater(cops[0], 4.0)

    def test_no_heating_curve_falls_back_to_supply_temperature(self):
        """Backward compatibility: configs without heating_curve still work."""
        hc = {"supply_temperature": 55.0, "carnot_efficiency": 0.4}
        outdoor = np.array([5.0, 10.0])
        cops = utils.resolve_thermal_battery_cop(hc, outdoor)
        # At 5°C outdoor, 55°C supply: COP = 0.4 * 328.15 / 50 ≈ 2.625
        self.assertAlmostEqual(cops[0], 2.625, places=2)

    def test_missing_both_raises_with_clear_message(self):
        """When neither supply_temperature nor heating_curve nor efficiency is set, raise."""
        hc = {"carnot_efficiency": 0.4}
        with self.assertRaises(ValueError) as ctx:
            utils.resolve_thermal_battery_cop(hc, np.array([5.0]))
        msg = str(ctx.exception)
        self.assertIn("supply_temperature", msg)
        self.assertIn("heating_curve", msg)

    def test_cooling_curve_gives_per_slot_cooling_cop(self):
        """A cool source with a cooling_curve gets a weather-compensated chilled supply
        and the cooling Carnot lift (T_outdoor - T_supply), so the COP varies per slot
        and is higher when it is cooler outside."""
        hc = {
            "carnot_efficiency": 0.35,
            "sense": "cool",
            "cooling_curve": {"slope": 0.3, "offset": 20, "min_supply": 8, "max_supply": 18},
        }
        # outdoor 35 -> supply clip(20 - 0.3*35, 8, 18) = 9.5; outdoor 25 -> 12.5
        cops = utils.resolve_thermal_battery_cop(hc, np.array([35.0, 25.0]))
        # cooling COP = carnot * T_supply_K / (T_outdoor - T_supply); higher when cooler out
        self.assertGreater(cops[1], cops[0])

    def test_cooling_curve_compiles_through_topology(self):
        """A heatpump source with a cooling_curve compiles into its thermal_source block
        (mirroring heating_curve), so a chiller can be weather-compensated and DP-refined
        via heat_topology - not only via def_load_config."""
        topo = {
            "sources": [
                {
                    "id": "chiller",
                    "type": "heatpump",
                    "carnot_efficiency": 0.35,
                    "nominal_power": 2100,
                    "cooling_curve": {
                        "slope": 0.3,
                        "offset": 20,
                        "min_supply": 8,
                        "max_supply": 18,
                    },
                }
            ],
            "storage": [
                {
                    "id": "zone",
                    "thermal_mass": 5.0,
                    "loss_coefficient": 0.2,
                    "comfort_sense": "cool",
                    "start_temperature": 24,
                    "min_temperature": [10] * 48,
                    "max_temperature": [28] * 48,
                }
            ],
            "flows": [{"from": "chiller", "to": "zone"}],
        }
        src = utils.compile_heat_topology(topo)["def_load_config"][0]["thermal_source"]
        self.assertEqual(
            src["cooling_curve"],
            {"slope": 0.3, "offset": 20.0, "min_supply": 8.0, "max_supply": 18.0},
        )
        self.assertEqual(src["sense"], "cool")


class TestCompileHeatTopology(unittest.TestCase):
    """Tests for the graph -> primitives compiler."""

    def test_minimal_single_source_single_storage(self):
        topo = {
            "sources": [
                {
                    "id": "boiler",
                    "type": "gas",
                    "efficiency": 0.92,
                    "nominal_power": 25000,
                    "min_power": 8000,
                    "cost_track": "gas",
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.05,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [50] * 48,
                    "thermal_loss": 0.06,
                }
            ],
            "flows": [{"from": "boiler", "to": "buf"}],
            "cost_tracks": {"gas": [0.085] * 48},
        }
        out = utils.compile_heat_topology(topo)
        self.assertEqual(out["number_of_deferrable_loads"], 1)
        self.assertEqual(out["nominal_power_of_deferrable_loads"], [25000.0])
        self.assertEqual(out["minimum_power_of_deferrable_loads"], [8000.0])
        self.assertEqual(out["def_load_config"][0]["thermal_source"]["efficiency"], 0.92)
        self.assertEqual(out["shared_thermal_tanks"][0]["id"], "buf")
        self.assertEqual(out["shared_thermal_tanks"][0]["load_ids"], [0])
        self.assertEqual(out["cost_forecast_per_deferrable_load"][0], [0.085] * 48)

    def test_fixed_supply_hp_without_cap_warns(self):
        """A fixed-supply heat pump (supply_temperature, no heating curve) without
        max_supply_temperature is warned: supply_temperature drives the COP only and
        is not enforced as a physical ceiling, so the optimiser may plan to heat the
        tank above it. Setting max_supply_temperature silences the warning (the cap is
        left opt-in because auto-capping at the supply temperature makes a tank whose
        min_temperature sits at that temperature infeasible)."""

        def topo(with_cap):
            src = {
                "id": "hp",
                "type": "heatpump",
                "supply_temperature": 45,
                "carnot_efficiency": 0.4,
                "nominal_power": 3000,
                "cost_track": "e",
            }
            if with_cap:
                src["max_supply_temperature"] = 45
            return {
                "sources": [src],
                "storage": [
                    {
                        "id": "buf",
                        "volume": 0.1,
                        "start_temperature": 38,
                        "min_temperature": [30] * 48,
                        "max_temperature": [60] * 48,
                        "thermal_loss": 0.08,
                    }
                ],
                "flows": [{"from": "hp", "to": "buf"}],
                "cost_tracks": {"e": [0.2] * 48},
            }

        logger = logging.getLogger("emhass.utils")
        with self.assertLogs(logger, level="WARNING") as cm:
            utils.compile_heat_topology(topo(with_cap=False))
        self.assertTrue(
            any("not enforced as a physical ceiling" in m for m in cm.output),
            "expected a ceiling warning for a fixed-supply HP without max_supply_temperature",
        )
        # With the cap set the warning must not fire.
        with self.assertNoLogs(logger, level="WARNING"):
            utils.compile_heat_topology(topo(with_cap=True))
        # Nor when the storage's own ceiling is already at or below the supply
        # temperature, or for a cooling storage.
        capped_storage = topo(with_cap=False)
        capped_storage["storage"][0]["max_temperature"] = [40] * 48
        with self.assertNoLogs(logger, level="WARNING"):
            utils.compile_heat_topology(capped_storage)
        cooling = topo(with_cap=False)
        cooling["sources"][0]["supply_temperature"] = 7
        cooling["storage"][0].update(
            {"comfort_sense": "cool", "min_temperature": [16] * 48, "max_temperature": [26] * 48}
        )
        with self.assertNoLogs(logger, level="WARNING"):
            utils.compile_heat_topology(cooling)

    @staticmethod
    def _fixed_supply_topology(supply, storage_max=60):
        return {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": supply,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 3000,
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.1,
                    "start_temperature": 38,
                    "min_temperature": [30] * 48,
                    "max_temperature": [storage_max] * 48,
                    "thermal_loss": 0.08,
                }
            ],
            "flows": [{"from": "hp", "to": "buf"}],
        }

    def test_fixed_supply_hp_accepts_a_per_step_profile(self):
        """#1503: a heatpump source's supply_temperature may be a per-timestep list,
        as on a thermal_battery (#1327). It is passed through as floats for
        resolve_thermal_battery_cop to price; a number stays a number."""
        profile = [30] * 24 + [36.0] * 24
        out = utils.compile_heat_topology(self._fixed_supply_topology(profile))
        src = out["def_load_config"][0]["thermal_source"]
        self.assertEqual(src["supply_temperature"], [30.0] * 24 + [36.0] * 24)
        self.assertTrue(all(isinstance(v, float) for v in src["supply_temperature"]))
        out = utils.compile_heat_topology(self._fixed_supply_topology(tuple(profile)))
        self.assertEqual(out["def_load_config"][0]["thermal_source"]["supply_temperature"], profile)
        out = utils.compile_heat_topology(self._fixed_supply_topology(45))
        self.assertEqual(out["def_load_config"][0]["thermal_source"]["supply_temperature"], 45.0)

    def test_fixed_supply_hp_profile_rejects_bad_values(self):
        for bad in ([], [30, "35"], [30, True], [30, float("nan")], [[30, 35]]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "supply_temperature"):
                utils.compile_heat_topology(self._fixed_supply_topology(bad))

    def test_fixed_supply_hp_profile_warning_uses_the_peak(self):
        """The fixed-supply ceiling warning compares the storage maximum with the
        profile's highest value: a storage capped at or below that peak is not warned."""
        logger = logging.getLogger("emhass.utils")
        with self.assertNoLogs(logger, level="WARNING"):
            utils.compile_heat_topology(
                self._fixed_supply_topology([35] * 24 + [45] * 24, storage_max=40)
            )
        with self.assertLogs(logger, level="WARNING") as cm:
            utils.compile_heat_topology(self._fixed_supply_topology([35] * 48, storage_max=40))
        self.assertTrue(any("supply_temperature=35 C" in m for m in cm.output), cm.output)

    def test_two_sources_one_storage(self):
        """HP + gas both feed the same DHW tank."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.40,
                    "nominal_power": 3500,
                    "min_power": 800,
                    "cost_track": "retail",
                },
                {
                    "id": "gas",
                    "type": "gas",
                    "efficiency": 0.92,
                    "nominal_power": 25000,
                    "min_power": 8000,
                    "cost_track": "gas_flat",
                },
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.20,
                    "start_temperature": 51,
                    "min_temperature": [48] * 48,
                    "max_temperature": [62] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "consumers": [
                {
                    "id": "drw",
                    "type": "profile",
                    "target": "dhw",
                    "profile": [0] * 14 + [1.0] + [0] * 33,
                }
            ],
            "flows": [
                {"from": "hp", "to": "dhw"},
                {"from": "gas", "to": "dhw"},
            ],
            "cost_tracks": {"retail": [0.25] * 48, "gas_flat": [0.085] * 48},
        }
        out = utils.compile_heat_topology(topo)
        self.assertEqual(out["number_of_deferrable_loads"], 2)
        # Tank has both loads
        self.assertEqual(out["shared_thermal_tanks"][0]["load_ids"], [0, 1])
        # Draw profile passed through
        self.assertEqual(sum(out["shared_thermal_tanks"][0]["draw_off_demand"]), 1.0)
        # Per-source cost tracks
        self.assertEqual(out["cost_forecast_per_deferrable_load"][0][0], 0.25)
        self.assertEqual(out["cost_forecast_per_deferrable_load"][1][0], 0.085)

    def test_startup_penalty_and_max_startups_compiled_per_source(self):
        """A source's startup_penalty and max_startups compile into the per-load
        anti-short-cycle arrays, applied to EVERY flow the source drives. Sources
        that omit them default to 0 (disabled), so existing topologies are
        unchanged."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.40,
                    "nominal_power": 3000,
                    "cost_track": "retail",
                },
                {
                    "id": "gas",
                    "type": "gas",
                    "efficiency": 0.92,
                    "nominal_power": 38000,
                    "min_power": 4400,
                    "startup_penalty": 0.3,
                    "max_startups": 2,
                    "cost_track": "gas_flat",
                },
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.1,
                    "start_temperature": 38,
                    "min_temperature": [30] * 48,
                    "max_temperature": [52] * 48,
                    "thermal_loss": 0.08,
                },
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 48,
                    "max_temperature": [62] * 48,
                    "thermal_loss": 0.1,
                },
            ],
            "flows": [
                {"from": "hp", "to": "buf"},
                {"from": "gas", "to": "buf"},
                {"from": "gas", "to": "dhw"},
            ],
            "cost_tracks": {"retail": [0.25] * 48, "gas_flat": [0.11] * 48},
        }
        out = utils.compile_heat_topology(topo)
        # Flows compile in order: 0 hp->buf, 1 gas->buf, 2 gas->dhw. The gas
        # penalty/cap apply to BOTH gas loads (1, 2); the hp load (0) stays 0.
        self.assertEqual(out["set_deferrable_startup_penalty"], [0.0, 0.3, 0.3])
        self.assertEqual(out["set_deferrable_max_startups"], [0, 2, 2])

    def test_startup_penalty_and_max_startups_default_zero(self):
        """A source that omits the fields compiles to disabled (0) controls."""
        topo = {
            "sources": [
                {
                    "id": "gas",
                    "type": "gas",
                    "efficiency": 0.92,
                    "nominal_power": 25000,
                    "cost_track": "gas",
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.05,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [50] * 48,
                    "thermal_loss": 0.06,
                }
            ],
            "flows": [{"from": "gas", "to": "buf"}],
            "cost_tracks": {"gas": [0.085] * 48},
        }
        out = utils.compile_heat_topology(topo)
        self.assertEqual(out["set_deferrable_startup_penalty"], [0.0])
        self.assertEqual(out["set_deferrable_max_startups"], [0])

    def test_startup_penalty_rejects_negative(self):
        """A negative startup_penalty or max_startups is rejected at compile."""

        def topo(extra):
            return {
                "sources": [
                    {
                        "id": "gas",
                        "type": "gas",
                        "efficiency": 0.9,
                        "nominal_power": 25000,
                        "cost_track": "gas",
                        **extra,
                    }
                ],
                "storage": [
                    {
                        "id": "buf",
                        "volume": 0.05,
                        "start_temperature": 35,
                        "min_temperature": [25] * 48,
                        "max_temperature": [50] * 48,
                        "thermal_loss": 0.06,
                    }
                ],
                "flows": [{"from": "gas", "to": "buf"}],
                "cost_tracks": {"gas": [0.085] * 48},
            }

        negative_penalty = topo({"startup_penalty": -0.1})
        with self.assertRaises(ValueError):
            utils.compile_heat_topology(negative_penalty)
        negative_startups = topo({"max_startups": -1})
        with self.assertRaises(ValueError):
            utils.compile_heat_topology(negative_startups)
        # A start count is a whole number: -0.9, 0.9 and 1.9 must not be
        # truncated by int() into a silently different limit.
        for bad in (-0.9, 0.9, 1.9, "two"):
            with self.subTest(max_startups=bad):
                topology = topo({"max_startups": bad})
                with self.assertRaises(ValueError):
                    utils.compile_heat_topology(topology)
        out = utils.compile_heat_topology(topo({"max_startups": 2.0}))
        self.assertEqual(out["set_deferrable_max_startups"], [2])

    def test_max_supply_temperature_passed_through(self):
        """A source's max_supply_temperature is compiled into its thermal_source
        block; sources without it omit the key (backward compatible)."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 3500,
                    "max_supply_temperature": 53,
                },
                {"id": "booster", "type": "electric", "efficiency": 1.0, "nominal_power": 3000},
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 4,
                    "max_temperature": [65] * 4,
                }
            ],
            "flows": [{"from": "hp", "to": "dhw"}, {"from": "booster", "to": "dhw"}],
        }
        out = utils.compile_heat_topology(topo)
        self.assertEqual(
            out["def_load_config"][0]["thermal_source"]["max_supply_temperature"], 53.0
        )
        # Booster (load 1) has no cap -> key absent
        self.assertNotIn("max_supply_temperature", out["def_load_config"][1]["thermal_source"])

    def test_source_overshoot_temperature_passed_through(self):
        """A source's overshoot_temperature (soft per-source threshold) is
        compiled into its thermal_source block; sources without it omit the
        key (they inherit the storage-level value at solve time)."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 3500,
                    "overshoot_temperature": 55,
                },
                {"id": "booster", "type": "electric", "efficiency": 1.0, "nominal_power": 3000},
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 4,
                    "max_temperature": [65] * 4,
                    "desired_temperature": 60,
                }
            ],
            "flows": [{"from": "hp", "to": "dhw"}, {"from": "booster", "to": "dhw"}],
        }
        out = utils.compile_heat_topology(topo)
        self.assertEqual(out["def_load_config"][0]["thermal_source"]["overshoot_temperature"], 55.0)
        self.assertNotIn("overshoot_temperature", out["def_load_config"][1]["thermal_source"])
        # Storage-level soft target still lands on the tank (scalar broadcast at solve time)
        self.assertEqual(out["shared_thermal_tanks"][0]["desired_temperatures"], 60.0)

    def _hp_booster_topo(self, hp_cap):
        """Minimal HP+booster topology with the given HP max_supply_temperature."""
        return {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 3500,
                    "max_supply_temperature": hp_cap,
                },
                {"id": "booster", "type": "electric", "efficiency": 1.0, "nominal_power": 3000},
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 4,
                    "max_temperature": [65] * 4,
                }
            ],
            "flows": [{"from": "hp", "to": "dhw"}, {"from": "booster", "to": "dhw"}],
        }

    def test_max_supply_temperature_per_step_list_and_ndarray(self):
        """A per-step cap (weather-compensated supply temperature) compiles to a
        float list; numpy arrays are accepted and normalized to a plain list."""
        out = utils.compile_heat_topology(self._hp_booster_topo([53, 53, 46, 46]))
        self.assertEqual(
            out["def_load_config"][0]["thermal_source"]["max_supply_temperature"],
            [53.0, 53.0, 46.0, 46.0],
        )
        out = utils.compile_heat_topology(self._hp_booster_topo(np.array([53.0, 46.0])))
        self.assertEqual(
            out["def_load_config"][0]["thermal_source"]["max_supply_temperature"],
            [53.0, 46.0],
        )

    def test_max_supply_temperature_rejects_non_positive_and_empty(self):
        """A cap <= 0 (likely a typo or a mistaken 'disable' sentinel) and an
        empty list are rejected with a clear error naming the source."""
        for bad_cap in (0, -5, [53.0, 0.0], []):
            topology = self._hp_booster_topo(bad_cap)
            with self.assertRaises(ValueError, msg=f"cap={bad_cap!r} should raise"):
                utils.compile_heat_topology(topology)

    def _capped_hp_only_topo(self, hp_cap, min_temps):
        """Single capped heat pump feeding one tank (no uncapped fallback)."""
        return {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 3500,
                    "max_supply_temperature": hp_cap,
                }
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": min_temps,
                    "max_temperature": [65] * len(min_temps),
                }
            ],
            "flows": [{"from": "hp", "to": "dhw"}],
        }

    def test_min_temperatures_above_all_source_ceilings_warns(self):
        """A static minimum above every feeding source's ceiling is usually
        unreachable, but not always (the tank can start hot enough): compile
        warns, naming storage and step, and leaves the verdict to the solver."""
        with self.assertLogs("emhass.utils", level="WARNING") as logs:
            out = utils.compile_heat_topology(
                self._capped_hp_only_topo(53.0, [45.0, 45.0, 60.0, 45.0])
            )
        self.assertEqual(out["shared_thermal_tanks"][0]["min_temperatures"][2], 60.0)
        self.assertTrue(any("dhw" in m and "min_temperatures[2]" in m for m in logs.output))

    def test_null_overshoot_temperature_is_treated_as_unset(self):
        """overshoot_temperature: null on a source or a storage means "not set":
        it compiles, and the source block carries no threshold of its own, so it
        inherits the storage's at solve time."""
        topo = self._capped_hp_only_topo(53.0, [45.0] * 4)
        topo["sources"][0]["overshoot_temperature"] = None
        topo["storage"][0]["overshoot_temperature"] = None
        out = utils.compile_heat_topology(topo)
        self.assertNotIn("overshoot_temperature", out["def_load_config"][0]["thermal_source"])
        self.assertNotIn("overshoot_temperature", out["shared_thermal_tanks"][0])

    def test_min_temperatures_above_every_overshoot_warns(self):
        """A continuous source does not heat in a step that would end beyond its
        overshoot_temperature, so a floor above the threshold of every feeding
        source can only be held by a tank that is already hot enough: compile
        warns. No warning when one source has no threshold, or is
        semi-continuous (gated at the start of a step, so it can cross it).
        For cooling the mirror image applies to the maximum."""

        def topo(hp_os, booster_os, semi_cont=False, cool=False):
            hp = {
                "id": "hp",
                "type": "heatpump",
                "supply_temperature": 55,
                "carnot_efficiency": 0.4,
                "nominal_power": 3500,
                "max_supply_temperature": 60,
                "treat_as_semi_cont": semi_cont,
            }
            booster = {
                "id": "booster",
                "type": "electric",
                "efficiency": 1.0,
                "nominal_power": 3000,
                "treat_as_semi_cont": False,
            }
            if hp_os is not None:
                hp["overshoot_temperature"] = hp_os
            if booster_os is not None:
                booster["overshoot_temperature"] = booster_os
            storage = {
                "id": "dhw",
                "volume": 0.2,
                "start_temperature": 50,
                "min_temperature": [45.0, 45.0, 60.0, 45.0],
                "max_temperature": [65.0] * 4,
                "desired_temperature": 55,
            }
            if cool:
                hp = {
                    "id": "chiller",
                    "type": "electric",
                    "efficiency": 3.0,
                    "nominal_power": 3000,
                    "treat_as_semi_cont": False,
                    "overshoot_temperature": 20.0,
                }
                storage = {
                    "id": "room",
                    "volume": 0.2,
                    "start_temperature": 30,
                    "min_temperature": [10.0] * 4,
                    "max_temperature": [30.0, 30.0, 15.0, 30.0],
                    "desired_temperature": 22,
                    "comfort_sense": "cool",
                }
                return {
                    "sources": [hp],
                    "storage": [storage],
                    "flows": [{"from": "chiller", "to": "room"}],
                }
            return {
                "sources": [hp, booster],
                "storage": [storage],
                "flows": [{"from": "hp", "to": "dhw"}, {"from": "booster", "to": "dhw"}],
            }

        with self.assertLogs("emhass.utils", level="WARNING") as logs:
            utils.compile_heat_topology(topo(55.0, 58.0))
        self.assertTrue(
            any("overshoot_temperature" in m and "min_temperatures[2]" in m for m in logs.output)
        )
        with self.assertLogs("emhass.utils", level="WARNING") as logs:
            utils.compile_heat_topology(topo(None, None, cool=True))
        self.assertTrue(
            any("overshoot_temperature" in m and "max_temperatures[2]" in m for m in logs.output)
        )
        for quiet in (topo(55.0, None), topo(55.0, 58.0, semi_cont=True)):
            with self.subTest(topology=quiet), self.assertNoLogs("emhass.utils", level="WARNING"):
                utils.compile_heat_topology(quiet)

    def test_min_temperatures_above_cap_ok_with_uncapped_source(self):
        """The same 60 C band is fine when an uncapped source also feeds the
        tank (it can serve the band above the heat pump's ceiling)."""
        topo = self._hp_booster_topo(53.0)
        topo["storage"][0]["min_temperature"] = [45.0, 45.0, 60.0, 45.0]
        with self.assertNoLogs("emhass.utils", level="WARNING"):
            out = utils.compile_heat_topology(topo)
        self.assertEqual(out["shared_thermal_tanks"][0]["min_temperatures"][2], 60.0)

    def test_min_temperatures_above_cap_ok_on_a_cooling_storage(self):
        """The ceiling is a heating limit, so a cooling storage is not checked
        against it: no warning for a minimum above the cap."""
        topo = self._capped_hp_only_topo(53.0, [45.0, 45.0, 60.0, 45.0])
        topo["storage"][0]["comfort_sense"] = "cool"
        with self.assertNoLogs("emhass.utils", level="WARNING"):
            utils.compile_heat_topology(topo)

    def test_min_temperatures_vs_padded_per_step_cap(self):
        """The ceiling check pads a short per-step cap with its last value, and
        a minimum exactly at the ceiling is allowed (boundary is reachable)."""
        # Cap list [53, 46] pads to 46 for steps 2-3; min of 50 at step 3 warns.
        with self.assertLogs("emhass.utils", level="WARNING") as logs:
            utils.compile_heat_topology(
                self._capped_hp_only_topo([53.0, 46.0], [45.0, 45.0, 45.0, 50.0])
            )
        self.assertTrue(any("min_temperatures[3]" in m for m in logs.output))
        # min == ceiling everywhere is reachable -> compiles without a warning.
        with self.assertNoLogs("emhass.utils", level="WARNING"):
            out = utils.compile_heat_topology(
                self._capped_hp_only_topo(53.0, [53.0, 53.0, 53.0, 53.0])
            )
        self.assertEqual(len(out["shared_thermal_tanks"]), 1)

    def test_actuator_group_emits_deferrable_group(self):
        """One physical boiler serving two tanks via mutex."""
        topo = {
            "sources": [
                {
                    "id": "g",
                    "type": "gas",
                    "efficiency": 0.9,
                    "nominal_power": 25000,
                    "min_power": 8000,
                    "cost_track": "gas",
                }
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 48,
                    "max_temperature": [60] * 48,
                    "thermal_loss": 0.05,
                },
                {
                    "id": "buf",
                    "volume": 0.1,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [50] * 48,
                    "thermal_loss": 0.06,
                },
            ],
            "flows": [
                {"from": "g", "to": "dhw"},
                {"from": "g", "to": "buf"},
            ],
            "actuator_groups": [
                {
                    "flows": [["g", "dhw"], ["g", "buf"]],
                    "mutual_exclusion": True,
                    "max_combined_power": 25000,
                }
            ],
            "cost_tracks": {"gas": [0.085] * 48},
        }
        out = utils.compile_heat_topology(topo)
        self.assertEqual(len(out["deferrable_load_groups"]), 1)
        g = out["deferrable_load_groups"][0]
        self.assertEqual(set(g["names"]), {"deferrable0", "deferrable1"})
        self.assertTrue(g["mutual_exclusion"])
        self.assertEqual(g["max_power"], 25000.0)

    def test_negative_profile_consumer_is_kept_as_a_gain(self):
        """A profile consumer may be negative (free heat gains on a zone): the
        compiler keeps the sign and adds it to a draw-off profile on the same
        storage element by element."""
        topo = {
            "sources": [
                {"id": "hp", "type": "heatpump", "nominal_power": 3000, "supply_temperature": 35}
            ],
            "storage": [
                {
                    "id": "house",
                    "thermal_mass": 10.0,
                    "loss_coefficient": 0.25,
                    "start_temperature": 20,
                    "min_temperature": [19.0] * 48,
                    "max_temperature": [23.0] * 48,
                }
            ],
            "flows": [{"from": "hp", "to": "house"}],
            "consumers": [
                {"id": "gains", "type": "profile", "target": "house", "profile": [-0.25] * 48},
                {"id": "extra", "type": "profile", "target": "house", "profile": [0.05] * 48},
            ],
        }
        out = utils.compile_heat_topology(topo)
        merged = out["shared_thermal_tanks"][0]["draw_off_demand"]
        self.assertEqual(len(merged), 48)
        self.assertAlmostEqual(merged[0], -0.20)
        self.assertAlmostEqual(merged[47], -0.20)

    def test_two_profile_consumers_on_same_storage_pad_to_max_length(self):
        """When two profile consumers target the same storage with different
        profile lengths, the merged profile must preserve the LONGER input
        instead of silently truncating to the first profile's length."""
        topo = {
            "sources": [
                {
                    "id": "g",
                    "type": "gas",
                    "efficiency": 0.9,
                    "nominal_power": 25000,
                    "min_power": 8000,
                    "cost_track": "gas",
                }
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 48,
                    "max_temperature": [60] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "consumers": [
                # First profile: 24 slots
                {"id": "morning", "type": "profile", "target": "dhw", "profile": [0.1] * 24},
                # Second profile: 48 slots - must NOT be truncated to 24.
                {"id": "evening", "type": "profile", "target": "dhw", "profile": [0.05] * 48},
            ],
            "flows": [{"from": "g", "to": "dhw"}],
            "cost_tracks": {"gas": [0.085] * 48},
        }
        out = utils.compile_heat_topology(topo)
        merged = out["shared_thermal_tanks"][0]["draw_off_demand"]
        self.assertEqual(len(merged), 48)
        # First 24 slots: 0.1 + 0.05 = 0.15
        self.assertAlmostEqual(merged[0], 0.15)
        self.assertAlmostEqual(merged[23], 0.15)
        # Slots 24..47: only the second profile contributes
        self.assertAlmostEqual(merged[24], 0.05)
        self.assertAlmostEqual(merged[47], 0.05)

    def test_passive_transfer_flow_is_validated_and_passed_through(self):
        def topo(flow_extra):
            return {
                "sources": [
                    {
                        "id": "hp",
                        "type": "heatpump",
                        "nominal_power": 3000,
                        "supply_temperature": 35,
                    }
                ],
                "storage": [
                    {
                        "id": "slab",
                        "thermal_mass": 8.0,
                        "start_temperature": 24,
                        "min_temperature": [15.0] * 48,
                        "max_temperature": [29.0] * 48,
                    },
                    {
                        "id": "air",
                        "thermal_mass": 1.5,
                        "loss_coefficient": 0.25,
                        "start_temperature": 20,
                        "min_temperature": [19.5] * 48,
                        "max_temperature": [24.0] * 48,
                    },
                ],
                "flows": [
                    {"from": "hp", "to": "slab"},
                    {"from": "slab", "to": "air", "transfer_coefficient": 1.0, **flow_extra},
                ],
            }

        out = utils.compile_heat_topology(topo({"passive": True}))
        self.assertTrue(out["tank_transfers"][0]["passive"])
        out = utils.compile_heat_topology(topo({}))
        self.assertNotIn("passive", out["tank_transfers"][0])
        for bad in (
            {"passive": "yes"},
            {"passive": 1},
            {"passive": True, "max_transfer_power": 3000},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                utils.compile_heat_topology(topo(bad))

    def test_unknown_source_type_error_includes_id_and_index(self):
        """The error for an unrecognised source type must include both the
        offending source's id AND its index in topology.sources to aid
        diagnosis when multiple sources are present."""
        topo = {
            "sources": [
                {
                    "id": "ok",
                    "type": "gas",
                    "efficiency": 0.9,
                    "nominal_power": 25000,
                    "min_power": 8000,
                },
                {
                    "id": "bad",
                    "type": "nuclear",
                    "efficiency": 0.99,
                    "nominal_power": 1000000,
                    "min_power": 10000,
                },
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.1,
                    "start_temperature": 30,
                    "min_temperature": [25] * 48,
                    "max_temperature": [50] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [
                {"from": "ok", "to": "buf"},
                {"from": "bad", "to": "buf"},
            ],
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(topo)
        msg = str(ctx.exception)
        self.assertIn("'bad'", msg)
        self.assertIn("[1]", msg)
        self.assertIn("nuclear", msg)

    def test_unknown_source_id_in_flow_raises(self):
        topo = {
            "sources": [
                {
                    "id": "boiler",
                    "type": "gas",
                    "efficiency": 0.9,
                    "nominal_power": 25000,
                    "min_power": 8000,
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.1,
                    "start_temperature": 30,
                    "min_temperature": [25] * 48,
                    "max_temperature": [50] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "WRONG", "to": "buf"}],
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(topo)
        self.assertIn("WRONG", str(ctx.exception))

    def test_unknown_storage_id_in_consumer_raises(self):
        topo = {
            "sources": [
                {
                    "id": "b",
                    "type": "gas",
                    "efficiency": 0.9,
                    "nominal_power": 25000,
                    "min_power": 8000,
                }
            ],
            "storage": [
                {
                    "id": "ok",
                    "volume": 0.1,
                    "start_temperature": 30,
                    "min_temperature": [25] * 48,
                    "max_temperature": [50] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "consumers": [{"id": "x", "type": "profile", "target": "GHOST", "profile": [0] * 48}],
            "flows": [{"from": "b", "to": "ok"}],
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(topo)
        self.assertIn("GHOST", str(ctx.exception))

    def test_electric_flag_auto_default_by_source_type(self):
        """Source type 'gas' / 'oil' / 'district' defaults electric=False;
        type 'heatpump' / 'electric' defaults electric=True."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.40,
                    "nominal_power": 3500,
                    "min_power": 800,
                },
                {
                    "id": "gas",
                    "type": "gas",
                    "efficiency": 0.92,
                    "nominal_power": 25000,
                    "min_power": 8000,
                },
                {
                    "id": "oil",
                    "type": "oil",
                    "efficiency": 0.88,
                    "nominal_power": 30000,
                    "min_power": 10000,
                },
                {
                    "id": "dh",
                    "type": "district",
                    "efficiency": 0.95,
                    "nominal_power": 15000,
                    "min_power": 5000,
                },
                {
                    "id": "el",
                    "type": "electric",
                    "efficiency": 1.0,
                    "nominal_power": 2000,
                    "min_power": 0,
                },
            ],
            "storage": [
                {
                    "id": "tank",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 48,
                    "max_temperature": [62] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": s, "to": "tank"} for s in ("hp", "gas", "oil", "dh", "el")],
        }
        out = utils.compile_heat_topology(topo)
        self.assertEqual(
            out["is_electric_load"],
            [True, False, False, False, True],
            "Expected HP/electric → True, gas/oil/district → False",
        )

    def test_electric_flag_explicit_override_wins(self):
        """An explicit `electric: true|false` on a source overrides the type default."""
        topo = {
            "sources": [
                # Gas but flagged as electric (e.g., gas-fired heat pump with
                # large parasitic electric draw - hypothetical override case)
                {
                    "id": "weird",
                    "type": "gas",
                    "efficiency": 0.92,
                    "nominal_power": 25000,
                    "min_power": 8000,
                    "electric": True,
                },
            ],
            "storage": [
                {
                    "id": "tank",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 48,
                    "max_temperature": [62] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "weird", "to": "tank"}],
        }
        out = utils.compile_heat_topology(topo)
        self.assertEqual(out["is_electric_load"], [True])

    def test_storage_soft_comfort_fields_propagate(self):
        """desired_temperatures + overshoot_temperature + penalty_factor + comfort_sense
        on a storage block should flow through to the compiled shared_thermal_tank."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 35,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 10000,
                    "min_power": 1000,
                }
            ],
            "storage": [
                {
                    "id": "buffer",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [20] * 48,
                    "max_temperature": [55] * 48,
                    "thermal_loss": 0.05,
                    "desired_temperatures": [30.0] * 48,
                    "overshoot_temperature": 40.0,
                    "penalty_factor": 5.0,
                    "comfort_sense": "heat",
                }
            ],
            "flows": [{"from": "hp", "to": "buffer"}],
        }
        out = utils.compile_heat_topology(topo)
        tank = out["shared_thermal_tanks"][0]
        self.assertEqual(tank["desired_temperatures"], [30.0] * 48)
        self.assertEqual(tank["overshoot_temperature"], 40.0)
        self.assertEqual(tank["penalty_factor"], 5.0)
        self.assertEqual(tank["sense"], "heat")

    def test_storage_comfort_sense_propagates_to_source(self):
        """A heat-pump source feeding a `comfort_sense: cool` storage must receive
        sense="cool" on its compiled thermal_source block, so
        resolve_thermal_battery_cop computes the cooling COP instead of defaulting
        to "heat" and clamping the COP to 1.0 on a warm day (outdoor >= supply)."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 18,
                    "carnot_efficiency": 0.35,
                    "nominal_power": 2100,
                    "min_power": 250,
                }
            ],
            "storage": [
                {
                    "id": "zone",
                    "volume": 0.2,
                    "start_temperature": 24,
                    "min_temperatures": [10] * 48,
                    "max_temperatures": [28] * 48,
                    "comfort_sense": "cool",
                }
            ],
            "flows": [{"from": "hp", "to": "zone"}],
        }
        out = utils.compile_heat_topology(topo)
        source = out["def_load_config"][0]["thermal_source"]
        self.assertEqual(source.get("sense"), "cool")
        # On a warm day the cooling COP must not collapse to the clamped 1.0.
        cop = utils.resolve_thermal_battery_cop(source, [31.0] * 48, length=48)
        self.assertGreater(cop[0], 1.5)

    def test_storage_soft_comfort_scalar_desired_temperature(self):
        """Scalar `desired_temperature` is accepted and stored as a float."""
        topo = {
            "sources": [
                {
                    "id": "g",
                    "type": "gas",
                    "efficiency": 0.92,
                    "nominal_power": 25000,
                    "min_power": 4000,
                }
            ],
            "storage": [
                {
                    "id": "buffer",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [20] * 48,
                    "max_temperature": [55] * 48,
                    "thermal_loss": 0.05,
                    "desired_temperature": 35.0,
                    "overshoot_temperature": 45.0,
                }
            ],
            "flows": [{"from": "g", "to": "buffer"}],
        }
        out = utils.compile_heat_topology(topo)
        tank = out["shared_thermal_tanks"][0]
        self.assertEqual(tank["desired_temperatures"], 35.0)
        self.assertEqual(tank["overshoot_temperature"], 45.0)

    def test_storage_soft_comfort_omitted_does_not_add_fields(self):
        """When no soft-comfort fields are set, nothing extra is added to the tank."""
        topo = {
            "sources": [
                {
                    "id": "g",
                    "type": "gas",
                    "efficiency": 0.92,
                    "nominal_power": 25000,
                    "min_power": 4000,
                }
            ],
            "storage": [
                {
                    "id": "buffer",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [20] * 48,
                    "max_temperature": [55] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "g", "to": "buffer"}],
        }
        out = utils.compile_heat_topology(topo)
        tank = out["shared_thermal_tanks"][0]
        self.assertNotIn("desired_temperatures", tank)
        self.assertNotIn("overshoot_temperature", tank)
        self.assertNotIn("penalty_factor", tank)
        self.assertNotIn("sense", tank)

    def test_storage_comfort_sense_invalid_raises(self):
        """An invalid comfort_sense should raise ValueError."""
        topo = {
            "sources": [
                {
                    "id": "g",
                    "type": "gas",
                    "efficiency": 0.92,
                    "nominal_power": 25000,
                    "min_power": 4000,
                }
            ],
            "storage": [
                {
                    "id": "buffer",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [20] * 48,
                    "max_temperature": [55] * 48,
                    "thermal_loss": 0.05,
                    "comfort_sense": "freeze",
                }
            ],
            "flows": [{"from": "g", "to": "buffer"}],
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(topo)
        self.assertIn("comfort_sense", str(ctx.exception))

    def test_heating_curve_propagates_through_compiler(self):
        """`heating_curve` on a heatpump source should flow through to def_load_config."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "heating_curve": {
                        "slope": 1.0,
                        "offset": 30.0,
                        "min_supply": 28.0,
                        "max_supply": 50.0,
                    },
                    "carnot_efficiency": 0.45,
                    "nominal_power": 10000,
                    "min_power": 1000,
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [55] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "hp", "to": "buf"}],
        }
        out = utils.compile_heat_topology(topo)
        ts = out["def_load_config"][0]["thermal_source"]
        self.assertIn("heating_curve", ts)
        self.assertEqual(ts["heating_curve"]["slope"], 1.0)
        self.assertEqual(ts["heating_curve"]["offset"], 30.0)
        self.assertEqual(ts["heating_curve"]["min_supply"], 28.0)
        self.assertEqual(ts["heating_curve"]["max_supply"], 50.0)
        # Constant supply_temperature should NOT be set when heating_curve is given
        self.assertNotIn("supply_temperature", ts)
        # Carnot efficiency still propagates
        self.assertEqual(ts["carnot_efficiency"], 0.45)

    def test_heating_curve_missing_required_field_raises(self):
        """heating_curve must include slope and offset."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "heating_curve": {"slope": 1.0},  # missing offset
                    "nominal_power": 10000,
                    "min_power": 1000,
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [55] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "hp", "to": "buf"}],
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(topo)
        self.assertIn("heating_curve", str(ctx.exception))
        self.assertIn("offset", str(ctx.exception))

    def test_heatpump_without_supply_or_curve_raises(self):
        """A heatpump source must specify supply_temperature or heating_curve."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "nominal_power": 10000,
                    "min_power": 1000,
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [55] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "hp", "to": "buf"}],
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(topo)
        msg = str(ctx.exception)
        self.assertIn("supply_temperature", msg)
        self.assertIn("heating_curve", msg)

    def test_min_temperature_curve_propagates(self):
        """min_temperature_curve on storage should flow through to the compiled tank."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 10000,
                    "min_power": 1000,
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [20] * 48,
                    "max_temperature": [60] * 48,
                    "thermal_loss": 0.06,
                    "min_temperature_curve": {
                        "slope": 1.0,
                        "offset": 35,
                        "min_supply": 30,
                        "max_supply": 55,
                    },
                }
            ],
            "flows": [{"from": "hp", "to": "buf"}],
        }
        out = utils.compile_heat_topology(topo)
        tank = out["shared_thermal_tanks"][0]
        self.assertIn("min_temperature_curve", tank)
        self.assertEqual(tank["min_temperature_curve"]["slope"], 1.0)
        self.assertEqual(tank["min_temperature_curve"]["offset"], 35.0)
        self.assertEqual(tank["min_temperature_curve"]["min_supply"], 30.0)
        self.assertEqual(tank["min_temperature_curve"]["max_supply"], 55.0)
        # Static absolute floor is still there for safety
        self.assertEqual(tank["min_temperatures"], [20] * 48)

    def test_min_temperature_curve_missing_slope_raises(self):
        """min_temperature_curve must include slope + offset."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "nominal_power": 10000,
                    "min_power": 1000,
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [20] * 48,
                    "max_temperature": [60] * 48,
                    "thermal_loss": 0.06,
                    "min_temperature_curve": {"offset": 35},  # missing slope
                }
            ],
            "flows": [{"from": "hp", "to": "buf"}],
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(topo)
        msg = str(ctx.exception)
        self.assertIn("min_temperature_curve", msg)
        self.assertIn("slope", msg)

    def test_constant_supply_temperature_still_works(self):
        """Back-compat: heatpump with supply_temperature only (no curve) still compiles."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55.0,
                    "carnot_efficiency": 0.4,
                    "source_temperature": 10.0,
                    "nominal_power": 10000,
                    "min_power": 1000,
                }
            ],
            "storage": [
                {
                    "id": "buf",
                    "volume": 0.2,
                    "start_temperature": 35,
                    "min_temperature": [25] * 48,
                    "max_temperature": [55] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "hp", "to": "buf"}],
        }
        out = utils.compile_heat_topology(topo)
        ts = out["def_load_config"][0]["thermal_source"]
        self.assertEqual(ts["supply_temperature"], 55.0)
        self.assertEqual(ts["source_temperature"], 10.0)
        self.assertNotIn("heating_curve", ts)

    def test_cost_track_not_found_raises(self):
        topo = {
            "sources": [
                {
                    "id": "b",
                    "type": "gas",
                    "efficiency": 0.9,
                    "nominal_power": 25000,
                    "min_power": 8000,
                    "cost_track": "missing",
                }
            ],
            "storage": [
                {
                    "id": "ok",
                    "volume": 0.1,
                    "start_temperature": 30,
                    "min_temperature": [25] * 48,
                    "max_temperature": [50] * 48,
                    "thermal_loss": 0.05,
                }
            ],
            "flows": [{"from": "b", "to": "ok"}],
            "cost_tracks": {"gas": [0.085] * 48},
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(topo)
        self.assertIn("missing", str(ctx.exception))

    def test_min_power_above_nominal_power_rejected(self):
        """A source whose min_power exceeds its nominal_power is structurally
        unsatisfiable (a semi-continuous load cannot honour both p >= min_power
        and p <= nominal_power), so it is rejected at compile time instead of
        handing the optimizer an infeasible per-load bound. The boundary case
        min_power == nominal_power (always off or pinned at nominal) stays valid.
        """

        def topo(min_power):
            return {
                "sources": [
                    {
                        "id": "hp",
                        "type": "heatpump",
                        "supply_temperature": 55,
                        "carnot_efficiency": 0.40,
                        "nominal_power": 3000,
                        "min_power": min_power,
                    }
                ],
                "storage": [
                    {
                        "id": "buf",
                        "volume": 0.05,
                        "start_temperature": 35,
                        "min_temperature": [25] * 48,
                        "max_temperature": [50] * 48,
                        "thermal_loss": 0.06,
                    }
                ],
                "flows": [{"from": "hp", "to": "buf"}],
            }

        min_power_above_nominal = topo(4000)
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(min_power_above_nominal)
        msg = str(ctx.exception)
        self.assertIn("hp", msg)
        self.assertIn("min_power", msg)
        self.assertIn("nominal_power", msg)

        # Boundary: min_power == nominal_power is a legitimate configuration.
        out = utils.compile_heat_topology(topo(3000))
        self.assertEqual(out["minimum_power_of_deferrable_loads"], [3000.0])
        self.assertEqual(out["nominal_power_of_deferrable_loads"], [3000.0])

    def test_compile_heat_topology_rejects_non_dict(self):
        """Non-dict inputs (string "null", None, "") must return {} without raising."""
        self.assertEqual(utils.compile_heat_topology("null"), {})
        self.assertEqual(utils.compile_heat_topology(None), {})
        self.assertEqual(utils.compile_heat_topology(""), {})

    def test_compile_heat_topology_rejects_empty_dict(self):
        """Empty dict must return {} without raising."""
        self.assertEqual(utils.compile_heat_topology({}), {})

    def test_integer_id_zero_is_a_valid_id(self):
        """An id of 0 is a valid id, not a missing one."""
        topo = {
            "sources": [{"id": 0, "type": "gas", "efficiency": 0.9, "nominal_power": 1000}],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 4,
                    "max_temperature": [65] * 4,
                }
            ],
            "flows": [{"from": 0, "to": "dhw"}],
        }
        compiled = utils.compile_heat_topology(topo)
        self.assertEqual(compiled["number_of_deferrable_loads"], 1)

    def test_missing_id_raises_value_error_with_field_path(self):
        """A source/storage entry without an `id` must raise the documented
        ValueError naming the offending field, not an internal KeyError: the
        documented contract is that an invalid topology raises ValueError."""
        no_source_id = {
            "sources": [{"type": "gas", "efficiency": 0.9, "nominal_power": 1000}],
            "storage": [{"id": "dhw", "volume": 0.2}],
            "flows": [],
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(no_source_id)
        self.assertIn("sources[0]", str(ctx.exception))
        self.assertIn("id", str(ctx.exception))

        no_storage_id = {
            "sources": [{"id": "boiler", "type": "gas", "efficiency": 0.9, "nominal_power": 1000}],
            "storage": [{"volume": 0.2}],
            "flows": [],
        }
        with self.assertRaises(ValueError) as ctx:
            utils.compile_heat_topology(no_storage_id)
        self.assertIn("storage[0]", str(ctx.exception))
        self.assertIn("id", str(ctx.exception))

    def test_max_thermal_power_rejects_non_positive(self):
        """A non-positive, non-finite or non-numeric max_thermal_power is rejected:
        a zero/negative ceiling would permanently disable the source, and NaN, inf
        or a boolean is not a power."""
        for bad in (0, -100, float("nan"), float("inf"), True, "15000"):
            topo = {
                "sources": [
                    {
                        "id": "hp",
                        "type": "heatpump",
                        "supply_temperature": 55,
                        "carnot_efficiency": 0.4,
                        "nominal_power": 3500,
                        "max_thermal_power": bad,
                    },
                ],
                "storage": [
                    {
                        "id": "dhw",
                        "volume": 0.2,
                        "start_temperature": 50,
                        "min_temperature": [45] * 4,
                        "max_temperature": [65] * 4,
                    }
                ],
                "flows": [{"from": "hp", "to": "dhw"}],
            }
            with self.assertRaises(ValueError):
                utils.compile_heat_topology(topo)

    def test_max_thermal_power_passed_through(self):
        """A source's max_thermal_power is compiled into its thermal_source block;
        sources without it omit the key (backward compatible)."""
        topo = {
            "sources": [
                {
                    "id": "hp",
                    "type": "heatpump",
                    "supply_temperature": 55,
                    "carnot_efficiency": 0.4,
                    "nominal_power": 3500,
                    "max_thermal_power": 4000,
                },
                {"id": "booster", "type": "electric", "efficiency": 1.0, "nominal_power": 3000},
            ],
            "storage": [
                {
                    "id": "dhw",
                    "volume": 0.2,
                    "start_temperature": 50,
                    "min_temperature": [45] * 4,
                    "max_temperature": [65] * 4,
                }
            ],
            "flows": [{"from": "hp", "to": "dhw"}, {"from": "booster", "to": "dhw"}],
        }
        out = utils.compile_heat_topology(topo)
        self.assertEqual(out["def_load_config"][0]["thermal_source"]["max_thermal_power"], 4000.0)
        # Booster (load 1) has no cap -> key absent
        self.assertNotIn("max_thermal_power", out["def_load_config"][1]["thermal_source"])


class TestRuntimeBanner(unittest.TestCase):
    def test_log_runtime_banner_logs_info(self):
        from emhass.utils import log_runtime_banner

        test_logger = logging.getLogger("emhass-test-banner")
        with self.assertLogs("emhass-test-banner", level="INFO") as cm:
            log_runtime_banner(test_logger)
        self.assertEqual(len(cm.output), 1, f"Expected one INFO record, got {len(cm.output)}")
        msg = cm.records[0].getMessage()
        self.assertRegex(
            msg,
            r"^EMHASS \S+ \| Python \S+ \| CVXPY \S+ \(\S+\) \| \S+-\S+$",
            f"Banner format mismatch: {msg!r}",
        )

    def test_log_runtime_banner_survives_introspection_failure(self):
        import unittest.mock

        from emhass.utils import log_runtime_banner

        test_logger = logging.getLogger("emhass-test-banner-fail")
        with unittest.mock.patch(
            "cvxpy.installed_solvers",
            side_effect=RuntimeError("simulated solver-introspection failure"),
        ):
            with self.assertLogs("emhass-test-banner-fail", level="INFO") as cm:
                log_runtime_banner(test_logger)  # must not raise
        self.assertEqual(len(cm.output), 1)
        self.assertIn("runtime info unavailable", cm.records[0].getMessage())

    def test_log_runtime_banner_uses_active_solver_from_optim_conf(self):
        from emhass.utils import log_runtime_banner

        test_logger = logging.getLogger("emhass-test-banner-active")
        with self.assertLogs("emhass-test-banner-active", level="INFO") as cm:
            log_runtime_banner(test_logger, optim_conf={"lp_solver": "COIN_CMD"})
        self.assertEqual(len(cm.output), 1, f"Expected one INFO record, got {len(cm.output)}")
        msg = cm.records[0].getMessage()
        self.assertIn("COIN_CMD", msg, f"Expected active solver in banner: {msg!r}")
        self.assertRegex(
            msg,
            r"^EMHASS \S+ \| Python \S+ \| CVXPY \S+ \(COIN_CMD\) \| \S+-\S+$",
            f"Banner format mismatch: {msg!r}",
        )

    def test_log_runtime_banner_defaults_to_highs_when_key_missing(self):
        # Mirrors optimization.py default: when lp_solver is not set in optim_conf,
        # the LP uses "Highs". Banner must match reality.
        from emhass.utils import log_runtime_banner

        test_logger = logging.getLogger("emhass-test-banner-default")
        with self.assertLogs("emhass-test-banner-default", level="INFO") as cm:
            log_runtime_banner(test_logger, optim_conf={})
        self.assertEqual(len(cm.output), 1, f"Expected one INFO record, got {len(cm.output)}")
        msg = cm.records[0].getMessage()
        self.assertIn("Highs", msg, f"Expected default Highs in banner: {msg!r}")

    def test_log_runtime_banner_double_fallback_when_version_lookup_fails(self):
        # Covers the inner except: outer introspection AND importlib.metadata.version
        # both fail. Banner must still emit one INFO and not raise.
        import unittest.mock

        from emhass.utils import log_runtime_banner

        test_logger = logging.getLogger("emhass-test-banner-double-fail")
        with (
            unittest.mock.patch("emhass.__version__", ""),
            unittest.mock.patch(
                "cvxpy.installed_solvers",
                side_effect=RuntimeError("primary failure"),
            ),
        ):
            with unittest.mock.patch(
                "importlib.metadata.version",
                side_effect=RuntimeError("version lookup failure"),
            ):
                with self.assertLogs("emhass-test-banner-double-fail", level="INFO") as cm:
                    log_runtime_banner(test_logger)  # must not raise
        self.assertEqual(len(cm.output), 1)
        self.assertIn("runtime info unavailable", cm.records[0].getMessage())

    def test_log_runtime_banner_prefers_source_dunder_version_over_stale_metadata(self):
        import unittest.mock

        import emhass
        from emhass.utils import log_runtime_banner

        test_logger = logging.getLogger("emhass-test-banner-src-ver")
        with unittest.mock.patch("importlib.metadata.version", return_value="0.15.6"):
            with self.assertLogs("emhass-test-banner-src-ver", level="INFO") as cm:
                log_runtime_banner(test_logger)
        self.assertIn(f"EMHASS {emhass.__version__} |", cm.records[0].getMessage())


class TestValidateNumBatteriesOverflow(unittest.TestCase):
    def test_an_int_too_large_for_a_float_is_a_value_error(self):
        # A count far too large for a float must still raise the documented
        # ValueError (callers catch ValueError), and name the limit.
        with self.assertRaises(ValueError) as ctx:
            utils.validate_num_batteries({"number_of_batteries": 10**400})
        self.assertIn("number_of_batteries must be at most 100", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
    ch.close()
    logger.removeHandler(ch)
