"""Timestamped per-load prices use the same request grid as the import tariff."""

import json
import logging
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from emhass import utils

KEY = "cost_forecast_per_deferrable_load"
ZONE = "Europe/Vienna"


class TestPerLoadCostMaps(unittest.TestCase):
    def test_mixed_entries_and_replanning(self):
        grid = pd.date_range("2026-06-01 12:00", periods=4, freq="15min", tz="UTC")
        dates = [ts.isoformat() for ts in grid]
        prices = dict(zip(dates, [0.1, 0.3, 0.2, -0.1], strict=True))
        raw = [prices, None, [0.4, 0.5, 0.6]]
        for offset in (0, 1):
            conf = {KEY: raw}
            utils._align_per_load_cost_maps(conf, dates[offset : offset + 3], 15, ZONE)
            expected = list(prices.values())[offset : offset + 3]
            self.assertEqual(conf[KEY], [expected, None, raw[2]])
            self.assertIs(raw[0], prices)

    def test_legacy_inputs_unchanged(self):
        for raw in (None, [None, [0.25]], [[0.1, 0.2], None]):
            conf = {KEY: raw}
            utils._align_per_load_cost_maps(conf, ["2026-01-01T00:00:00Z"], 15, ZONE)
            self.assertIs(conf[KEY], raw)

    def test_invalid_maps_name_the_load(self):
        stamp = "2026-01-01T00:00:00Z"
        for entry in ({}, {"bad": 1}, {stamp: True}, {stamp: "1"}, {stamp: float("inf")}):
            with (
                self.subTest(entry=entry),
                self.assertRaisesRegex(utils.RuntimeParamError, rf"{KEY}\[1\]"),
            ):
                utils._align_per_load_cost_maps({KEY: [None, entry]}, [stamp], 15, ZONE)

    def test_missing_timestamp_among_valid_prices(self):
        stamp = "2026-01-01T00:00:00Z"
        for missing in ("", "NaT"):
            conf = {KEY: [None, {stamp: 0.1, missing: 0.2}]}
            with self.assertRaisesRegex(utils.RuntimeParamError, rf"{KEY}\[1\]"):
                utils._align_per_load_cost_maps(conf, [stamp], 15, ZONE)

    def test_excessive_span_rejected_before_resampling(self):
        dates = ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z"]
        prices = {"1900-01-01T00:00:00Z": 0.1, "2100-01-01T00:00:00Z": 0.2}
        with (
            patch.object(utils, "_align_runtime_forecast_mapping") as align,
            self.assertRaisesRegex(utils.RuntimeParamError, rf"{KEY}\[0\] spans"),
        ):
            utils._align_per_load_cost_maps({KEY: [prices]}, dates, 1, ZONE)
        align.assert_not_called()

    def test_dst_and_substep_ramp(self):
        for day in ("2026-03-29", "2026-10-25"):
            grid = pd.date_range(day, periods=12, freq="30min", tz=ZONE)
            dates = [ts.isoformat() for ts in grid]
            samples = pd.date_range(grid[0], periods=24, freq="15min")
            prices = {ts.isoformat(): i / 100 for i, ts in enumerate(samples)}
            ramp = {ts: price + i * 0.000125 for i, (ts, price) in enumerate(prices.items())}
            conf = {KEY: [prices, ramp]}
            utils._align_per_load_cost_maps(conf, dates, 30, ZONE)
            shared = utils._align_runtime_forecast_mapping(prices, dates, 30, ZONE)
            np.testing.assert_array_equal(conf[KEY][0], shared)
            np.testing.assert_allclose(shared, np.arange(12) * 0.02 + 0.005)
            np.testing.assert_allclose(
                np.subtract(conf[KEY][1], shared), (2 * np.arange(12) + 0.5) * 0.000125
            )


class TestRuntimeCostMaps(unittest.IsolatedAsyncioTestCase):
    async def test_runtime_uses_shared_grid(self):
        data = Path(utils.__file__).parent / "data"
        paths = {"associations_path": data / "associations.csv"}
        config = json.loads((data / "config_defaults.json").read_text(encoding="utf-8"))
        config.update(optimization_time_step=30, number_of_deferrable_loads=2)
        logger = logging.getLogger(__name__)
        params = await utils.build_params(paths, {"time_zone": "UTC"}, config, logger)
        saved = json.dumps(params)
        now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
        prices = {
            "2026-06-01T12:00:00Z": 0.1,
            "2026-06-01T12:15:00Z": 0.3,
            "2026-06-01T12:30:00Z": 0.4,
        }
        for action in ("naive-mpc-optim", "dayahead-optim"):
            request = {"load_cost_forecast": prices, KEY: [None, prices]}
            if action == "naive-mpc-optim":
                request["prediction_horizon"] = 3
            with patch.object(utils, "_get_now", return_value=now):
                result, _, optim, _ = await utils.treat_runtimeparams(
                    json.dumps(request),
                    saved,
                    *utils.get_yaml_parse(saved, logger),
                    action,
                    logger,
                    paths,
                )
            shared = json.loads(result)["passed_data"]["load_cost_forecast"]
            self.assertEqual(optim[KEY], [None, shared])
            self.assertEqual(shared[:3], [0.2, 0.4, 0.4])
