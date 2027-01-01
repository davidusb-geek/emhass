"""Issue #1487: load cost and injection prices read from a Home Assistant sensor."""

import logging
import unittest
from types import SimpleNamespace

import pandas as pd

from emhass.command_line import _apply_sensor_prices
from emhass.utils import _align_sensor_prices

TZ = "Europe/Amsterdam"


def _ctx(attributes, load="sensor", prod="constant", state="1.0"):
    dates = pd.date_range("2026-01-01 00:00", periods=4, freq="60min", tz=TZ)
    optim_conf = {
        "load_cost_forecast_method": load,
        "load_cost_forecast_sensor": "sensor.nordpool",
        "load_cost_forecast_sensor_attributes": ["raw_today", "raw_tomorrow"],
        "production_price_forecast_method": prod,
        "production_price_forecast_sensor": "sensor.prod",
        "production_price_forecast_sensor_attributes": ["raw_today", "raw_tomorrow"],
    }

    class RH:
        async def get_state(self, entity_id):
            return None if attributes is None else {"state": state, "attributes": attributes}

    fcst = SimpleNamespace(optim_conf=optim_conf, params={"passed_data": {}}, forecast_dates=dates)
    return SimpleNamespace(
        fcst=fcst,
        rh=RH(),
        logger=logging.getLogger("t"),
        retrieve_hass_conf={"optimization_time_step": 60, "time_zone": TZ},
    )


def _entry(hour, value):
    return {"start": f"2026-01-01T{hour:02d}:00:00+01:00", "value": value}


def _zonneplan(hour, price):
    return {"start_date": f"2026-01-01T{hour:02d}:00:00+01:00", "electricity_price": price}


def _zonneplan_quarter(amounts, returns):
    times = pd.date_range("2026-01-01 00:00", periods=len(amounts), freq="15min", tz=TZ)
    return [
        {
            "start_date": t.isoformat(),
            "end_date": (t + pd.Timedelta(minutes=15)).isoformat(),
            "price_tax_included": {"amount": amount},
            "return_price": ret,
        }
        for t, amount, ret in zip(times, amounts, returns, strict=True)
    ]


class TestSensorPrices(unittest.IsolatedAsyncioTestCase):
    async def test_sensor_prices_become_the_list_path(self):
        ctx = _ctx(
            {"raw_today": [_entry(0, 1.0), _entry(1, 2.0)], "raw_tomorrow": [_entry(2, 3.0)]}
        )
        self.assertTrue(await _apply_sensor_prices(ctx))
        self.assertEqual(ctx.fcst.optim_conf["load_cost_forecast_method"], "list")
        # the last published price is held where tomorrow's prices are missing
        self.assertEqual(ctx.fcst.params["passed_data"]["load_cost_forecast"], [1.0, 2.0, 3.0, 3.0])

    async def test_zonneplan_format_is_found_and_rescaled_to_the_sensor_state(self):
        # another list name, start and price keys, and prices in 1e-7: the state is the price now
        forecast = [
            {"start_date": f"2026-01-01T{h:02d}:00:00+01:00", "electricity_price": h * 10**7}
            for h in (1, 2, 3)
        ]
        ctx = _ctx({"forecast": forecast, "unit_of_measurement": "EUR/kWh"}, state="3.0")
        self.assertTrue(await _apply_sensor_prices(ctx))
        self.assertEqual(ctx.fcst.params["passed_data"]["load_cost_forecast"], [1.0, 1.0, 2.0, 3.0])

    async def test_zonneplan_quarter_hourly_purchase_prices_are_found_and_rescaled(self):
        # Issue #1549: the price is in price_tax_included.amount (1e-7 euro), as on the hourly sensor
        forecast = _zonneplan_quarter([1 * 10**6, 2 * 10**6, 3 * 10**6, 4 * 10**6], [0.01] * 4)
        ctx = _ctx({"forecast": forecast}, state="0.4")
        self.assertTrue(await _apply_sensor_prices(ctx))
        self.assertEqual(
            ctx.fcst.params["passed_data"]["load_cost_forecast"], [0.25, 0.4, 0.4, 0.4]
        )

    async def test_zonneplan_quarter_hourly_feed_in_uses_return_price_without_rescaling(self):
        # The same sensor supplies the feed-in price in EUR/kWh, while its state is the purchase price
        forecast = _zonneplan_quarter(
            [1 * 10**6, 2 * 10**6, 3 * 10**6, 4 * 10**6], [0.01, 0.02, 0.03, 0.04]
        )
        ctx = _ctx(
            {"forecast": forecast},
            load="sensor",
            prod="sensor",
            state="0.4",
        )
        self.assertTrue(await _apply_sensor_prices(ctx))
        self.assertEqual(
            ctx.fcst.params["passed_data"]["load_cost_forecast"], [0.25, 0.4, 0.4, 0.4]
        )
        self.assertEqual(
            ctx.fcst.params["passed_data"]["prod_price_forecast"], [0.025, 0.04, 0.04, 0.04]
        )

    async def test_an_explicit_null_price_stops_the_run(self):
        ctx = _ctx({"raw_today": [_entry(0, 0.2), _entry(1, None), _entry(2, 0.4)]})
        self.assertFalse(await _apply_sensor_prices(ctx))

    async def test_zero_price_now_keeps_plausible_prices_but_refuses_unscaled_ones(self):
        # Nordpool at a zero price: nothing to rescale, the prices are plausible per kWh
        ctx = _ctx({"raw_today": [_entry(0, 0.2), _entry(1, 0.0)]}, state="0.0")
        self.assertTrue(await _apply_sensor_prices(ctx))
        self.assertEqual(ctx.fcst.params["passed_data"]["load_cost_forecast"], [0.2, 0.0, 0.0, 0.0])
        # Zonneplan at a zero price: the scale cannot be told and 3000000 is not a price
        zero = {"forecast": [_zonneplan(0, 3 * 10**6), _zonneplan(1, 0)]}
        self.assertFalse(await _apply_sensor_prices(_ctx(zero, state="0.0")))

    async def test_nan_or_inf_state_cannot_tell_the_scale(self):
        zonneplan = {"forecast": [_zonneplan(0, 3 * 10**6), _zonneplan(1, 4 * 10**6)]}
        for state in ("nan", "inf", "-inf"):
            with self.subTest(state=state):
                nordpool = _ctx({"raw_today": [_entry(0, 0.2), _entry(1, 0.3)]}, state=state)
                self.assertTrue(await _apply_sensor_prices(nordpool))
                self.assertFalse(await _apply_sensor_prices(_ctx(zonneplan, state=state)))

    async def test_other_methods_are_untouched(self):
        ctx = _ctx(None, load="hp_hc_periods")
        self.assertTrue(await _apply_sensor_prices(ctx))
        self.assertEqual(ctx.fcst.optim_conf["load_cost_forecast_method"], "hp_hc_periods")

    async def test_unusable_sensor_stops_the_run(self):
        for attributes in (
            None,
            {},
            {"raw_today": [{"start": "2026-01-01T00:00:00+01:00"}]},
            {"raw_today": [_entry(0, "x")]},
        ):
            with self.subTest(attributes=attributes):
                self.assertFalse(await _apply_sensor_prices(_ctx(attributes)))


class TestSensorPriceAlignment(unittest.TestCase):
    def test_prices_are_weighted_by_the_time_they_apply(self):
        # 15-minute prices on a 20-minute grid: the sample mean would give 0.3, 0.9, 1.3
        prices = {
            f"2026-01-01T00:{m:02d}:00+00:00": v
            for m, v in ((0, 0.1), (15, 0.5), (30, 0.9), (45, 1.3))
        }
        dates = pd.date_range("2026-01-01 00:00", periods=3, freq="20min", tz="UTC")
        got = _align_sensor_prices(prices, dates, 20)
        self.assertEqual([round(v, 4) for v in got], [0.2, 0.7, 1.2])

    def test_prices_that_divide_the_step_evenly_are_averaged_as_before(self):
        prices = {
            f"2026-01-01T00:{m:02d}:00+00:00": v
            for m, v in ((0, 1.0), (15, 2.0), (30, 3.0), (45, 4.0))
        }
        dates = pd.date_range("2026-01-01 00:00", periods=2, freq="30min", tz="UTC")
        self.assertEqual(_align_sensor_prices(prices, dates, 30), [1.5, 3.5])

    def test_the_step_may_be_the_timedelta_the_configuration_parser_makes(self):
        prices = {
            f"2026-01-01T00:{m:02d}:00+00:00": v
            for m, v in ((0, 1.0), (15, 2.0), (30, 3.0), (45, 4.0))
        }
        dates = pd.date_range("2026-01-01 00:00", periods=2, freq="30min", tz="UTC")
        self.assertEqual(_align_sensor_prices(prices, dates, pd.Timedelta(minutes=30)), [1.5, 3.5])

    def test_a_start_between_two_minutes_applies_from_the_minute_before(self):
        # 00:00:30 is floored to 00:00, so a 30-minute step is entirely the first price
        prices = {"2026-01-01T00:00:30+00:00": 1.0, "2026-01-01T00:30:30+00:00": 2.0}
        dates = pd.date_range("2026-01-01 00:00", periods=2, freq="30min", tz="UTC")
        self.assertEqual(_align_sensor_prices(prices, dates, 30), [1.0, 2.0])

    def test_the_latest_start_wins_when_two_share_a_minute(self):
        # listed out of order: 00:00:40 is later than 00:00:20, so its price applies
        prices = {"2026-01-01T00:00:40+00:00": 2.0, "2026-01-01T00:00:20+00:00": 1.0}
        dates = pd.date_range("2026-01-01 00:00", periods=1, freq="30min", tz="UTC")
        self.assertEqual(_align_sensor_prices(prices, dates, 30), [2.0])


if __name__ == "__main__":
    unittest.main()
