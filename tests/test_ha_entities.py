import logging
import pathlib
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import meteorjson as orjson
import pandas as pd

from emhass import web_server
from emhass.retrieve_hass import RetrieveHass

logging.getLogger("quart.app").setLevel(logging.CRITICAL)
logging.getLogger("emhass").setLevel(logging.CRITICAL)

STATES = [
    {
        "entity_id": "sensor.solar",
        "attributes": {"unit_of_measurement": "W", "friendly_name": "Solar"},
    },
    {"entity_id": "sensor.house", "attributes": {"unit_of_measurement": "W"}},
    {"entity_id": "sensor.solar_energy", "attributes": {"unit_of_measurement": "kWh"}},
    {"entity_id": "sensor.house_kw", "attributes": {"unit_of_measurement": "kW"}},
    {"entity_id": "switch.plug", "attributes": {"unit_of_measurement": "W"}},
    {"entity_id": "sensor.broken", "attributes": None},
    {
        "entity_id": "sensor.p_pv_forecast",
        "attributes": {"unit_of_measurement": "W", "forecasts": [{"date": "x"}]},
    },
    "not a state",
]


class _Response:
    def __init__(self, status=200, body=b"[]"):
        self.status = status
        self._body = body
        self.content = MagicMock()

        async def chunks(_size):
            yield self._body

        self.content.iter_chunked = chunks

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False


def _hass(response, token="token"):
    session = MagicMock()
    session.get = MagicMock(return_value=response)
    rh = RetrieveHass(
        "http://ha.example:8123/",
        token,
        pd.Timedelta(minutes=30),
        "UTC",
        {},
        {"data_path": pathlib.Path(".")},
        logging.getLogger("emhass"),
    )
    rh._get_session = AsyncMock(return_value=session)
    return rh, session


class TestListEntities(unittest.IsolatedAsyncioTestCase):
    async def test_only_the_domain_and_unit_asked_for_are_listed_by_name(self):
        rh, session = _hass(_Response(body=orjson.dumps(STATES)))
        found = await rh.list_entities("sensor", "W")
        self.assertEqual(
            found,
            [
                {"entity_id": "sensor.house", "name": "sensor.house", "unit": "W"},
                {"entity_id": "sensor.solar", "name": "Solar", "unit": "W"},
            ],
        )
        url = session.get.call_args.args[0]
        self.assertEqual(url, "http://ha.example:8123/api/states")
        self.assertFalse(session.get.call_args.kwargs["allow_redirects"])

    async def test_several_units_can_be_asked_for_and_each_entity_names_its_unit(self):
        rh, _ = _hass(_Response(body=orjson.dumps(STATES)))
        found = await rh.list_entities("sensor", "W,kW")
        self.assertEqual(
            {(e["entity_id"], e["unit"]) for e in found},
            {("sensor.house", "W"), ("sensor.solar", "W"), ("sensor.house_kw", "kW")},
        )

    async def test_a_unit_that_is_not_text_is_skipped_not_a_crash(self):
        states = [
            *STATES,
            {"entity_id": "sensor.odd", "state": "1", "attributes": {"unit_of_measurement": ["W"]}},
            {"entity_id": "sensor.odd2", "state": "1", "attributes": {"unit_of_measurement": {}}},
        ]
        rh, _ = _hass(_Response(body=orjson.dumps(states)))
        found = await rh.list_entities("sensor", "W")
        self.assertEqual([e["entity_id"] for e in found], ["sensor.house", "sensor.solar"])

    async def test_without_a_unit_every_entity_of_the_domain_is_listed(self):
        rh, _ = _hass(_Response(body=orjson.dumps(STATES)))
        found = await rh.list_entities("sensor")
        self.assertEqual(len(found), 5)  # not the EMHASS forecast

    async def test_a_sensor_marked_as_published_by_emhass_is_not_listed(self):
        # as published with publish_horizon_attributes off: no forecasts attribute
        marked = {"unit_of_measurement": "W", "emhass_managed": True}
        states = [*STATES, {"entity_id": "sensor.p_load_forecast", "attributes": marked}]
        rh, _ = _hass(_Response(body=orjson.dumps(states)))
        found = await rh.list_entities("sensor", "W")
        self.assertEqual([e["entity_id"] for e in found], ["sensor.house", "sensor.solar"])

    async def test_only_a_marker_that_is_true_hides_a_sensor(self):
        for marker in (False, None, "false", 0, []):
            attributes = {"unit_of_measurement": "W", "emhass_managed": marker}
            states = [{"entity_id": "sensor.other", "attributes": attributes}]
            rh, _ = _hass(_Response(body=orjson.dumps(states)))
            with self.subTest(marker=marker):
                found = await rh.list_entities("sensor", "W")
                self.assertEqual([e["entity_id"] for e in found], ["sensor.other"])

    async def test_an_error_status_or_a_redirect_gives_none(self):
        for status in (401, 500, 302):
            rh, _ = _hass(_Response(status=status))
            self.assertIsNone(await rh.list_entities("sensor", "W"), status)

    async def test_a_reply_that_is_not_a_list_gives_none(self):
        rh, _ = _hass(_Response(body=b'{"message": "no"}'))
        self.assertIsNone(await rh.list_entities("sensor", "W"))

    async def test_without_a_token_home_assistant_is_not_asked(self):
        rh, session = _hass(_Response(), token="")
        self.assertIsNone(await rh.list_entities("sensor", "W"))
        session.get.assert_not_called()


class TestHaEntitiesRoute(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = web_server.app.test_client()
        conf = {
            "data_path": pathlib.Path("."),
            "config_path": pathlib.Path("config.json"),
            "defaults_path": pathlib.Path("defaults.json"),
            "legacy_config_path": pathlib.Path("legacy.yaml"),
        }
        self.enterContext(patch.object(web_server, "emhass_conf", conf))
        self.enterContext(
            patch.object(
                web_server,
                "params_secrets",
                {"hass_url": "http://localhost", "long_lived_token": "t"},
            )
        )
        self.enterContext(patch("emhass.web_server.build_config", AsyncMock(return_value={})))

    async def test_the_entities_are_returned(self):
        entities = [{"entity_id": "sensor.solar", "name": "Solar"}]
        with patch.object(RetrieveHass, "list_entities", AsyncMock(return_value=entities)) as lst:
            response = await self.client.get("/ha-entities?domain=sensor&unit=W")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(await response.get_json(), {"entities": entities})
        lst.assert_awaited_once_with("sensor", "W")

    async def _status(self, ok, ha_config):
        async def fake(rh):
            rh.ha_config = ha_config
            return ok

        with patch.object(RetrieveHass, "get_ha_config", fake):
            response = await self.client.get("/ha-status")
        self.assertEqual(response.status_code, 200)
        return await response.get_json()

    async def test_status_connected_gives_time_zone_and_location(self):
        body = await self._status(
            True, {"time_zone": "Europe/Amsterdam", "latitude": 52.123456, "longitude": 4.5, "x": 1}
        )
        self.assertEqual(
            body,
            {
                "state": "connected",
                "time_zone": "Europe/Amsterdam",
                "latitude": 52.1235,
                "longitude": 4.5,
            },
        )

    async def test_status_without_url_or_token_is_not_configured(self):
        self.assertEqual(await self._status(True, {}), {"state": "not_configured"})

    async def test_status_of_an_unreachable_home_assistant(self):
        self.assertEqual(await self._status(False, {}), {"state": "unreachable"})

    async def test_an_unreadable_home_assistant_is_a_502(self):
        with patch.object(RetrieveHass, "list_entities", AsyncMock(return_value=None)):
            response = await self.client.get("/ha-entities?domain=sensor&unit=W")
        self.assertEqual(response.status_code, 502)

    async def test_a_bad_domain_is_refused_before_home_assistant_is_asked(self):
        with patch.object(RetrieveHass, "list_entities", AsyncMock()) as lst:
            for query in ("domain=", "domain=../config", "domain=sensor&unit=" + "W" * 30):
                response = await self.client.get("/ha-entities?" + query)
                self.assertEqual(response.status_code, 400, query)
        lst.assert_not_awaited()
