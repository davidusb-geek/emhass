"""Issue #1487: load cost and injection prices read from a Home Assistant sensor."""

import logging
import unittest
from types import SimpleNamespace

import pandas as pd

from emhass.command_line import _apply_sensor_prices

TZ = "Europe/Amsterdam"


def _ctx(attributes, load="sensor", prod="constant", state="1.0"):
    dates = pd.date_range("2026-01-01 00:00", periods=4, freq="60min", tz=TZ)
    optim_conf = {
        "load_cost_forecast_method": load,
        "load_cost_forecast_sensor": "sensor.nordpool",
        "load_cost_forecast_sensor_attributes": ["raw_today", "raw_tomorrow"],
        "production_price_forecast_method": prod,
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


if __name__ == "__main__":
    unittest.main()
