"""What a Home Assistant reply can make EMHASS do: rows dated far outside the requested
period, more statistics rows than the period holds, a WebSocket message of any size, a
request never answered, a redirect on a REST call, and a state that is not a number.

Every server here is on 127.0.0.1 (or mocked with aioresponses); nothing leaves the host.
The sizes are kept small enough that the old behaviour fails an assertion rather than
the machine: the rows are dated decades apart, not centuries.
"""

import asyncio
import gc
import io
import logging
import os
import pathlib
import re
import tempfile
import threading
import time
import tomllib
import tracemalloc
import unittest
import weakref
import zlib
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import meteorjson as orjson
import pandas as pd
from aiohttp import web
from websockets.asyncio.server import serve

from emhass import connection_manager, participant_api, utils
from emhass.retrieve_hass import RetrieveHass
from emhass.websocket_client import AsyncWebSocketClient, RequestError, WebSocketError
from tests.aioresponses_compat import aioresponses

root = pathlib.Path(utils.get_root(__file__, num_parent=2))
emhass_conf = {
    "data_path": root / "data/",
    "root_path": root / "src/emhass/",
    "options_path": root / "options.json",
    "config_path": root / "config.json",
    "secrets_path": root / "secrets_emhass(example).yaml",
    "defaults_path": root / "src/emhass/data/config_defaults.json",
    "associations_path": root / "src/emhass/data/associations.csv",
}

logger = logging.getLogger("test_ha_reply_bounds")
logger.setLevel(logging.DEBUG)

SENSOR = "sensor.power_load"
TOKEN = "test-token-not-a-secret"
# Words of the fixed redirect message (read as text: the constant is new)
REDIRECT_WORDS = "does not follow"
# The test's own limit: far longer than any of these cases takes when it is bounded
CASE_TIMEOUT = 20.0
# The WebSocket message limit (written out, so these tests also run against older code)
MAX_MESSAGE_BYTES = 8 * 2**20
# A value only the fake server puts in a reply
MARKER = "marker-5c1e"
# A text only a server could have put in a log line (never written by EMHASS)
SERVER_TEXT = "SERVER-TEXT-7f3a"


def _rh(hass_url: str = "http://ha.invalid:8123/", use_websocket: bool = False) -> RetrieveHass:
    rh = RetrieveHass(
        hass_url,
        TOKEN,
        pd.Timedelta("30min"),
        "UTC",
        {"retrieve_hass_conf": {"use_websocket": use_websocket}},
        emhass_conf,
        logger,
    )
    rh.get_data_from_file = False
    return rh


def _iso(ts: pd.Timestamp) -> str:
    return ts.isoformat()


def _history_rows(rows: list[tuple[str, pd.Timestamp | str]]) -> list:
    """A REST history reply: one list of state rows for one sensor."""
    return [
        [
            {
                "entity_id": SENSOR,
                "state": state,
                "attributes": {},
                "last_changed": at if isinstance(at, str) else _iso(at),
                "last_updated": at if isinstance(at, str) else _iso(at),
            }
            for state, at in rows
        ]
    ]


def _a_past_day() -> pd.DatetimeIndex:
    """One requested day (UTC midnight) that is fully in the past."""
    day = pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=2)
    return pd.DatetimeIndex([day])


class _Loopback:
    """aiohttp servers on 127.0.0.1: ``ha`` answers as the test declares, ``target`` is
    where a redirect points and records every request it gets."""

    def __init__(self):
        self.ha_routes: dict[tuple[str, str], web.StreamResponse] = {}
        self.target_hits: list[tuple[str, str, bytes, str | None]] = []
        self.target_json: object = {}
        self._runners: list[web.AppRunner] = []

    async def __aenter__(self):
        self.target_port = await self._start(self._target)
        self.ha_port = await self._start(self._ha)
        return self

    async def __aexit__(self, *exc):
        for runner in self._runners:
            await runner.cleanup()

    async def _start(self, handler) -> int:
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        self._runners.append(runner)
        return site._server.sockets[0].getsockname()[1]

    @property
    def ha_url(self) -> str:
        return f"http://127.0.0.1:{self.ha_port}/"

    def target(self, path: str) -> str:
        return f"http://127.0.0.1:{self.target_port}{path}"

    def redirect_all(self, status: int = 307, same_origin: bool = False):
        """Every request to ``ha`` is redirected, to ``target`` or to ``ha``'s /moved."""
        self.redirect_status = status
        self.same_origin = same_origin

    async def _ha(self, request: web.Request):
        if request.path.startswith("/moved"):
            # Same host: record it as a hit too
            body = await request.read()
            self.target_hits.append(
                (request.method, request.path, body, request.headers.get("Authorization"))
            )
            return web.json_response(self.target_json)
        location = (
            f"http://127.0.0.1:{self.ha_port}/moved{request.path_qs}"
            if self.same_origin
            else self.target(request.path_qs)
        )
        return web.Response(status=self.redirect_status, headers={"Location": location})

    async def _target(self, request: web.Request):
        body = await request.read()
        self.target_hits.append(
            (request.method, request.path, body, request.headers.get("Authorization"))
        )
        return web.json_response(self.target_json)


class TestRestRedirectsNotFollowed(unittest.IsolatedAsyncioTestCase):
    """A 30x from Home Assistant's URL is an error, never followed."""

    async def asyncSetUp(self):
        self.server = await _Loopback().__aenter__()
        self.rh = _rh(self.server.ha_url)

    async def asyncTearDown(self):
        await self.rh.close()
        await self.server.__aexit__(None, None, None)

    async def test_get_ha_config_refuses_a_redirect(self):
        for status, same_origin in ((307, False), (308, False), (301, False), (307, True)):
            with self.subTest(status=status, same_origin=same_origin):
                self.server.redirect_all(status, same_origin)
                self.server.target_hits.clear()
                self.server.target_json = {"time_zone": "Pacific/Kiritimati"}
                with self.assertLogs(logger, level="ERROR") as logs:
                    ok = await asyncio.wait_for(self.rh.get_ha_config(), CASE_TIMEOUT)
                self.assertFalse(ok)
                self.assertEqual(self.rh.ha_config, {})
                self.assertEqual(self.server.target_hits, [])
                self.assertTrue(any(REDIRECT_WORDS in line for line in logs.output))

    async def test_history_refuses_a_redirect(self):
        days = _a_past_day()
        self.server.target_json = _history_rows([("500", days[0])])
        for same_origin in (False, True):
            with self.subTest(same_origin=same_origin):
                self.server.redirect_all(307, same_origin)
                self.server.target_hits.clear()
                with self.assertLogs(logger, level="ERROR") as logs:
                    ok = await asyncio.wait_for(self.rh.get_data(days, [SENSOR]), CASE_TIMEOUT)
                self.assertFalse(ok)
                self.assertEqual(self.server.target_hits, [])
                self.assertTrue(any(REDIRECT_WORDS in line for line in logs.output))

    async def test_live_state_refuses_a_redirect(self):
        self.server.redirect_all(307)
        self.server.target_json = {"state": "500", "last_reported": "2026-01-01T00:00:00+00:00"}
        async with aiohttp.ClientSession() as session:
            live = await asyncio.wait_for(
                self.rh._fetch_live_state(session, SENSOR, {"Authorization": "Bearer x"}),
                CASE_TIMEOUT,
            )
        self.assertIsNone(live)
        self.assertEqual(self.server.target_hits, [])

    async def test_a_304_is_not_a_redirect(self):
        # 304 answers a conditional request and names no other place: it is an HTTP
        # error like any other status, with no redirect text
        self.server.redirect_all(304)
        days = _a_past_day()
        with self.assertLogs(logger, level="ERROR") as logs:
            ok = await asyncio.wait_for(self.rh.get_data(days, [SENSOR]), CASE_TIMEOUT)
        self.assertFalse(ok)
        self.assertFalse(any(REDIRECT_WORDS in line for line in logs.output), logs.output)
        self.assertTrue(any("304" in line for line in logs.output), logs.output)
        with self.assertLogs(logger, level="ERROR") as logs:
            async with aiohttp.ClientSession() as session:
                live = await asyncio.wait_for(
                    self.rh._fetch_live_state(session, SENSOR, {"Authorization": "Bearer x"}),
                    CASE_TIMEOUT,
                )
        self.assertIsNone(live)
        self.assertFalse(any(REDIRECT_WORDS in line for line in logs.output), logs.output)
        self.assertTrue(any("HTTP 304" in line for line in logs.output), logs.output)
        self.assertEqual(self.server.target_hits, [])

    async def test_post_data_does_not_send_the_state_to_the_redirect_target(self):
        data = pd.Series(
            [100.0, 200.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )
        for status, same_origin in ((307, False), (308, False), (307, True)):
            with self.subTest(status=status, same_origin=same_origin):
                self.server.redirect_all(status, same_origin)
                self.server.target_hits.clear()
                response, _ = await asyncio.wait_for(
                    self.rh.post_data(data, 0, SENSOR, "power", "W", "Load", "power"),
                    CASE_TIMEOUT,
                )
                self.assertFalse(response.ok)
                self.assertEqual(self.server.target_hits, [])

    async def test_post_scalar_sensor_does_not_follow_a_redirect(self):
        self.server.redirect_all(308)
        posted = await asyncio.wait_for(
            self.rh.post_scalar_sensor(SENSOR, 1.0, {"friendly_name": "x"}), CASE_TIMEOUT
        )
        self.assertFalse(posted)
        self.assertEqual(self.server.target_hits, [])


class TestSupervisorConfigRedirect(unittest.IsolatedAsyncioTestCase):
    """build_secrets reads time zone and location from the Supervisor's /config: a
    redirect there is not followed and its target's JSON is not used."""

    @patch.dict(os.environ, {"SUPERVISOR_TOKEN": "sv-token"})
    async def test_build_secrets_refuses_a_redirect(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "options.json"
            path.write_bytes(orjson.dumps({"hass_url": "", "long_lived_token": "own"}))
            conf = dict(emhass_conf)
            conf["data_path"] = pathlib.Path(tmp)
            target = "http://elsewhere.invalid/config"
            with aioresponses() as mocked:
                mocked.get(
                    "http://supervisor/core/api/config",
                    status=307,
                    headers={"Location": target},
                    repeat=True,
                )
                mocked.get(
                    target,
                    status=200,
                    payload={
                        "time_zone": "Pacific/Kiritimati",
                        "latitude": 1.0,
                        "longitude": 2.0,
                        "elevation": 3,
                    },
                    repeat=True,
                )
                _, secrets = await utils.build_secrets(
                    conf, logger, options_path=str(path), secrets_path=""
                )
                urls = [str(url) for (_, url) in mocked.requests]
        self.assertNotIn(target, urls)
        self.assertNotEqual(secrets.get("time_zone"), "Pacific/Kiritimati")


class TestRestHistoryReplyBounds(unittest.IsolatedAsyncioTestCase):
    """Rows outside the requested day are not used, a state that is not a number is
    one missing reading, a reply of another shape fails the retrieval instead of
    raising."""

    URL = "http://ha.invalid:8123/history"

    async def asyncSetUp(self):
        self.rh = _rh()

    async def asyncTearDown(self):
        await self.rh.close()

    async def _get(self, payload, days=None):
        days = _a_past_day() if days is None else days
        with aioresponses() as mocked:
            mocked.get(self.URL, payload=payload, repeat=True)
            ok = await asyncio.wait_for(
                self.rh.get_data(days, [SENSOR], test_url=self.URL), CASE_TIMEOUT
            )
        return ok, days

    async def test_rows_dated_decades_away_do_not_set_the_frame(self):
        day = _a_past_day()[0]
        rows = [
            ("1", pd.Timestamp("2000-01-01", tz="UTC")),
            ("500", day),
            ("520", day + pd.Timedelta(hours=6)),
            ("2", pd.Timestamp("2030-01-01", tz="UTC")),
        ]
        ok, _ = await self._get(_history_rows(rows))
        self.assertTrue(ok)
        # One day of 30-minute steps (a step per 30 minutes from 2000 to 2030 would be
        # about 526,000)
        self.assertLessEqual(len(self.rh.df_final), 49)
        self.assertGreaterEqual(self.rh.df_final.index.min(), day - pd.Timedelta(hours=1))
        # The reply has its own state at the day's start: the row of 2000 is not mixed in
        self.assertEqual(self.rh.df_final.loc[day, SENSOR], 500.0)

    async def test_rows_of_another_century_carry_one_state_into_the_day(self):
        day = _a_past_day()[0]
        rows = [
            ("500", pd.Timestamp("2001-06-01", tz="UTC")),
            ("600", pd.Timestamp("2001-06-02", tz="UTC")),
            ("700", day + pd.Timedelta(hours=6)),
            ("800", pd.Timestamp("2030-01-01", tz="UTC")),
        ]
        with self.assertLogs(logger, level="WARNING"):
            ok, _ = await self._get(_history_rows(rows))
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        # The newest older row is the state at the day's start; nothing else of 2001 or
        # 2030 is used
        self.assertEqual(frame.index.min(), day)
        self.assertEqual(frame.loc[day], 600.0)
        self.assertLessEqual(len(frame), 49)
        self.assertEqual(set(frame.dropna().unique()), {600.0, 700.0})

    async def test_a_state_that_is_not_a_number_is_one_missing_reading(self):
        day = _a_past_day()[0]
        rows = [
            ("500", day),
            ("on", day + pd.Timedelta(hours=1)),
            ("520", day + pd.Timedelta(hours=2)),
            ("inf", day + pd.Timedelta(hours=3)),
            ("12 kW", day + pd.Timedelta(hours=4)),
            ("530", day + pd.Timedelta(hours=5)),
        ]
        ok, _ = await self._get(_history_rows(rows))
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        self.assertEqual(frame.loc[day], 500.0)
        self.assertEqual(frame.loc[day + pd.Timedelta(hours=2)], 520.0)
        self.assertEqual(frame.loc[day + pd.Timedelta(hours=5)], 530.0)
        for hours in (1, 3, 4):
            self.assertTrue(pd.isna(frame.loc[day + pd.Timedelta(hours=hours)]), hours)

    async def test_numeric_states_read_as_before(self):
        day = _a_past_day()[0]
        rows = [
            ("500", day),
            ("1e3", day + pd.Timedelta(hours=1)),
            (" 7 ", day + pd.Timedelta(hours=2)),
        ]
        ok, _ = await self._get(_history_rows(rows))
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        self.assertEqual(frame.loc[day + pd.Timedelta(hours=1)], 1000.0)
        self.assertEqual(frame.loc[day + pd.Timedelta(hours=2)], 7.0)

    async def test_a_single_time_step_fails_the_retrieval_cleanly(self):
        day = _a_past_day()[0]
        with self.assertLogs(logger, level="ERROR"):
            ok, _ = await self._get(_history_rows([("500", day)]))
        self.assertFalse(ok)

    async def test_a_reply_of_another_shape_fails_the_retrieval(self):
        day = _a_past_day()[0]
        cases = {
            "an object": {"rows": 1},
            "rows that are not objects": [["500", "520"]],
            "no last_changed": [[{"state": "500"}]],
            "last_changed not a time": _history_rows([("500", "yesterday"), ("520", day)]),
            "last_changed not text": [[{"state": "500", "last_changed": 5}]],
        }
        for name, payload in cases.items():
            with self.subTest(name), self.assertLogs(logger, level="ERROR"):
                ok, _ = await self._get(payload)
                self.assertFalse(ok)


class _FakeStatsClient:
    """A WebSocket client stand-in that answers statistics from a dict and records calls."""

    def __init__(self, stats: dict):
        self.stats = stats
        self.calls: list[dict] = []

    async def get_statistics(self, **kwargs):
        self.calls.append(kwargs)
        return {k: v for k, v in self.stats.items() if k in kwargs["statistic_ids"]}


def _home_assistant_row(ts: pd.Timestamp) -> dict:
    """A 5-minute statistics row as Home Assistant sends one for a mean statistic."""
    ms = int(ts.value // 1_000_000)
    return {
        "start": ms,
        "end": ms + 300_000,
        "mean": 1234.5678901234567,
        "min": 1200.1234567890123,
        "max": 1299.9876543210987,
        "last_reset": None,
        "state": None,
        "sum": None,
    }


class _StatisticsHomeAssistant:
    """A WebSocket server on 127.0.0.1 answering statistics_during_period with one row
    per 5 minutes from the request's start to its end (or to ``now`` for an end without
    an offset, the one EMHASS sends for its last span), like the recorder."""

    def __init__(self, make_row, now: pd.Timestamp, delay: float = 0.0):
        self.make_row, self.now, self.delay = make_row, now, delay
        self.requests = 0
        self.largest = 0
        self.largest_message = 0

    async def __aenter__(self):
        self._server = await serve(self._handler, "127.0.0.1", 0, max_size=None)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        await self._server.wait_closed()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def _handler(self, ws):
        await ws.send(orjson.dumps({"type": "auth_required"}).decode())
        await ws.recv()
        await ws.send(orjson.dumps({"type": "auth_ok"}).decode())
        async for raw in ws:
            msg = orjson.loads(raw)
            if msg.get("type") != "recorder/statistics_during_period":
                continue
            self.requests += 1
            lo = pd.Timestamp(msg["start_time"])
            hi = pd.Timestamp(msg["end_time"])
            lo = lo.tz_localize("UTC") if lo.tz is None else lo.tz_convert("UTC")
            hi = self.now if hi.tz is None else min(hi.tz_convert("UTC"), self.now)
            stamps = pd.date_range(lo.ceil("5min"), hi, freq="5min", inclusive="left")
            rows = [self.make_row(ts) for ts in stamps]
            if rows:
                self.largest = max(self.largest, len(orjson.dumps(rows[0])))
            body = orjson.dumps(
                {
                    "id": msg["id"],
                    "type": "result",
                    "success": True,
                    "result": dict.fromkeys(msg["statistic_ids"], rows),
                }
            )
            self.largest_message = max(self.largest_message, len(body))
            if self.delay:
                await asyncio.sleep(self.delay)
            await ws.send(body.decode())


class TestWebsocketStatisticsBounds(unittest.IsolatedAsyncioTestCase):
    """The statistics reply names the time span; rows outside the requested
    period are not used and a sensor's reply holds at most the period's rows."""

    async def asyncSetUp(self):
        self.rh = _rh(use_websocket=True)

    async def asyncTearDown(self):
        await self.rh.close()

    async def _get(self, stats: dict, var_list: list[str], days: pd.DatetimeIndex):
        client = _FakeStatsClient(stats)
        with patch("emhass.retrieve_hass.get_websocket_client", new=AsyncMock(return_value=client)):
            ok = await asyncio.wait_for(self.rh.get_data_websocket(days, var_list), CASE_TIMEOUT)
        return ok, client

    @staticmethod
    def _ms(ts: pd.Timestamp) -> int:
        return int(ts.value // 1_000_000)

    async def test_rows_dated_decades_away_are_left_out(self):
        days = _a_past_day()
        start = days[0]
        rows = [{"start": self._ms(pd.Timestamp("2000-01-01", tz="UTC")), "mean": 1.0}]
        rows += [
            {"start": self._ms(start + pd.Timedelta(minutes=5 * i)), "mean": 500.0 + i}
            for i in range(24)
        ]
        rows.append({"start": "2030-01-01T00:00:00+00:00", "mean": 2.0})
        ok, _ = await self._get({SENSOR: rows}, [SENSOR], days)
        self.assertTrue(ok)
        # The requested day to now in 30-minute steps (a step per
        # 30 minutes from 2000 to 2030 would be far more)
        self.assertLessEqual(len(self.rh.df_final), 4 * 48)
        self.assertGreaterEqual(self.rh.df_final.index.min(), start - pd.Timedelta(hours=1))

    async def test_more_rows_than_the_period_holds_are_refused(self):
        days = pd.DatetimeIndex([pd.Timestamp.now(tz="UTC").normalize()])
        start = days[0]
        # One row a second: far more than one row per 5-minute period
        rows = [
            {"start": self._ms(start + pd.Timedelta(seconds=i)), "mean": 1.0}
            for i in range(3 * 24 * 12 * 10)
        ]
        with self.assertLogs(logger, level="ERROR"):
            ok, _ = await self._get({SENSOR: rows}, [SENSOR], days)
        self.assertFalse(ok)

    async def test_one_request_per_sensor(self):
        days = _a_past_day()
        start = days[0]
        rows = [
            {"start": self._ms(start + pd.Timedelta(minutes=5 * i)), "mean": 1.0 + i}
            for i in range(12)
        ]
        other = "sensor.power_pv"
        ok, client = await self._get({SENSOR: rows, other: rows}, [SENSOR, other], days)
        self.assertTrue(ok)
        self.assertEqual([c["statistic_ids"] for c in client.calls], [[SENSOR], [other]])
        self.assertEqual(set(self.rh.df_final.columns), {SENSOR, other})

    async def test_a_statistic_that_is_not_finite_does_not_extend_the_frame(self):
        days = _a_past_day()
        start = days[0]
        rows = [
            {"start": self._ms(start), "mean": 500.0},
            {"start": self._ms(start + pd.Timedelta(minutes=30)), "mean": 510.0},
            {"start": self._ms(start + pd.Timedelta(hours=3)), "mean": "inf"},
        ]
        ok, _ = await self._get({SENSOR: rows}, [SENSOR], days)
        self.assertTrue(ok)
        self.assertEqual(self.rh.df_final.index.max(), start + pd.Timedelta(minutes=30))

    async def test_each_span_holds_at_most_its_own_rows(self):
        # 61 days are three requests; a reply to each holding all 61 days of rows is
        # more than its 30 days hold, though not more than the whole request
        now = pd.Timestamp.now(tz="UTC")
        days = pd.date_range(end=now.normalize(), periods=61, freq="D")
        idx = pd.date_range(days[0], now.floor("5min"), freq="5min")
        rows = [{"start": self._ms(ts), "mean": 1.0} for ts in idx]
        with self.assertLogs(logger, level="ERROR"):
            ok, client = await self._get({SENSOR: rows}, [SENSOR], days)
        self.assertFalse(ok)
        self.assertEqual(len(client.calls), 1)

    async def test_a_statistic_that_is_not_finite_is_no_reading(self):
        days = _a_past_day()
        start = days[0]
        rows = [
            {"start": self._ms(start), "mean": 500.0},
            {"start": self._ms(start + pd.Timedelta(minutes=30)), "mean": "inf"},
            {"start": self._ms(start + pd.Timedelta(minutes=60)), "mean": 520.0},
        ]
        ok, _ = await self._get({SENSOR: rows}, [SENSOR], days)
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        self.assertTrue(frame.notna().all())
        self.assertEqual(frame.loc[start + pd.Timedelta(minutes=30)], 500.0)


class _FakeHomeAssistant:
    """A WebSocket server on 127.0.0.1 that authenticates any token and answers
    get_config as ``mode`` says: ``big`` (a message over the cap), ``silent`` (never),
    ``late`` (after a delay, then promptly from the next request on), ``junk`` (messages
    that are not objects first, then the reply), ``error-text`` (an error that is a text,
    not an object), ``close`` (closes with a close reason of its own), ``close-at-auth``
    (closes with that reason instead of answering the token), ``fragments`` (the reply
    in very many fragments)."""

    def __init__(self, mode: str, delay: float = 1.0):
        self.mode = mode
        self.delay = delay
        self.requests = 0

    async def __aenter__(self):
        self._server = await serve(self._handler, "127.0.0.1", 0, max_size=None)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        self._server.close()
        await self._server.wait_closed()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def _handler(self, ws):
        await ws.send(orjson.dumps({"type": "auth_required"}).decode())
        await ws.recv()
        if self.mode == "close-at-auth":
            await ws.close(code=1011, reason=SERVER_TEXT)
            return
        await ws.send(orjson.dumps({"type": "auth_ok"}).decode())
        async for raw in ws:
            msg = orjson.loads(raw)
            if msg.get("type") != "get_config":
                continue
            self.requests += 1
            result = {"time_zone": "UTC"}
            if self.mode == "silent":
                continue
            if self.mode == "big":
                # Built as bytes once, so the test itself stays near the message size
                head = b'{"id":%d,"type":"result","success":true,"result":{"pad":"' % msg["id"]
                await ws.send(head + b"A" * (17 * 2**20) + b'"}}', text=True)
                continue
            if self.mode == "junk":
                for junk in ("[1, 2]", "5", '"text"', "null", '{"id": [1]}'):
                    await ws.send(junk)
            if self.mode == "error-text":
                await ws.send(
                    orjson.dumps(
                        {"id": msg["id"], "type": "result", "success": False, "error": SERVER_TEXT}
                    ).decode()
                )
                continue
            if self.mode == "close":
                await ws.close(code=1011, reason=SERVER_TEXT)
                return
            if self.mode == "fragments":
                await ws.send(iter(["{"] + [" "] * 100_000 + ["}"]))
                continue
            if self.mode == "marked":
                result = {"time_zone": "UTC", "marker": MARKER}
            if self.mode == "late" and self.requests == 1:
                await asyncio.sleep(self.delay)
            await ws.send(
                orjson.dumps({"id": msg["id"], "type": "result", "success": True, "result": result})
            )


class TestWebsocketClientBounds(unittest.IsolatedAsyncioTestCase):
    """A message size cap, and a request that is not answered times out."""

    async def _client(self, url: str) -> AsyncWebSocketClient:
        client = AsyncWebSocketClient(url, TOKEN, logger=logger)
        await asyncio.wait_for(client.startup(), CASE_TIMEOUT)
        return client

    async def test_a_message_over_the_cap_closes_the_connection(self):
        async with _FakeHomeAssistant("big") as ha:
            client = await self._client(ha.url)
            try:
                with self.assertLogs(logger, level="ERROR") as logs:
                    with self.assertRaises(WebSocketError):
                        await asyncio.wait_for(client.get_config(), CASE_TIMEOUT)
            finally:
                await client.shutdown()
        self.assertTrue(any("MiB" in line for line in logs.output), logs.output)
        # The fixed text, not the library's (which quotes the size the server sent)
        self.assertFalse(any("bytes" in line for line in logs.output), logs.output)

    async def test_an_unanswered_request_times_out_and_is_dropped(self):
        async with _FakeHomeAssistant("silent") as ha:
            client = await self._client(ha.url)
            client.request_timeout = 0.5
            try:
                started = time.monotonic()
                with self.assertRaises(TimeoutError):
                    await asyncio.wait_for(client.get_config(), 5.0)
                elapsed = time.monotonic() - started
                self.assertLess(elapsed, 3.0)
                self.assertEqual(client._pending, {})
            finally:
                await client.shutdown()

    async def test_a_late_reply_is_dropped_and_the_connection_stays(self):
        async with _FakeHomeAssistant("late", delay=1.0) as ha:
            client = await self._client(ha.url)
            client.request_timeout = 0.3
            try:
                with self.assertRaises(TimeoutError):
                    await asyncio.wait_for(client.get_config(), 5.0)
                await asyncio.sleep(1.5)  # the late reply arrives now
                self.assertTrue(client.connected)
                client.request_timeout = 5.0
                config = await asyncio.wait_for(client.get_config(), 5.0)
                self.assertEqual(config, {"time_zone": "UTC"})
                self.assertEqual(client._pending, {})
            finally:
                await client.shutdown()


class TestLongHistoryStillFits(unittest.IsolatedAsyncioTestCase):
    """Legitimate replies keep working: about 340 days of 5-minute statistics for one
    sensor is one request under the cap, and many days of REST history at a 1-minute step."""

    async def test_730_days_of_home_assistant_rows_through_the_client(self):
        # Rows as Home Assistant writes them for a mean statistic, about 175 bytes each;
        # 730 days of them are about 36 MB, far over the message limit as one reply.
        now = pd.Timestamp.now(tz="UTC")
        days = pd.date_range(end=now.normalize(), periods=730, freq="D")
        async with _StatisticsHomeAssistant(_home_assistant_row, now) as ha:
            client = AsyncWebSocketClient(ha.url, TOKEN, logger=logger)
            await asyncio.wait_for(client.startup(), CASE_TIMEOUT)
            rh = _rh(ha.url, use_websocket=True)
            try:
                with patch(
                    "emhass.retrieve_hass.get_websocket_client",
                    new=AsyncMock(return_value=client),
                ):
                    ok = await asyncio.wait_for(rh.get_data_websocket(days, [SENSOR]), 120.0)
            finally:
                await client.shutdown()
                await rh.close()
        self.assertTrue(ok)
        self.assertGreater(ha.largest, 160)  # bytes a row, as the comment says
        self.assertLess(ha.largest_message, MAX_MESSAGE_BYTES // 4)
        self.assertEqual(ha.requests, 25)  # 730 days in spans of 30
        self.assertEqual(rh.df_final[SENSOR].notna().sum(), len(rh.df_final))
        self.assertGreaterEqual(len(rh.df_final), 729 * 48)

    async def test_one_minute_steps_over_days_of_rest_history(self):
        rh = _rh()
        rh.freq = pd.Timedelta("1min")
        try:
            days = pd.date_range(
                end=pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1),
                periods=3,
                freq="D",
            )
            url = "http://ha.invalid:8123/api/history/period/"
            with aioresponses() as mocked:
                for day in days:
                    rows = [
                        (str(100 + i % 7), day + pd.Timedelta(seconds=30 * i))
                        for i in range(2 * 1440)
                    ]
                    mocked.get(
                        f"{url}{day.strftime('%Y-%m-%dT%H:%M:%SZ')}?filter_entity_id={SENSOR}&no_attributes",
                        payload=_history_rows(rows),
                    )
                ok = await asyncio.wait_for(rh.get_data(days, [SENSOR]), 60.0)
            self.assertTrue(ok)
            self.assertEqual(len(rh.df_final), 3 * 1440)
            self.assertFalse(rh.df_final[SENSOR].isna().any())
        finally:
            await rh.close()


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.value // 1_000_000)


class _Rows(list):
    """A list that can be watched with a weak reference."""


class _WatchedStatsClient:
    """Answers each sensor with fresh rows and records, at every request, whether the
    rows it handed out for the previous one are still alive somewhere."""

    def __init__(self, rows: list):
        self.rows = rows
        self.previous = None
        self.previous_alive: list[bool] = []

    async def get_statistics(self, **kwargs):
        gc.collect()
        self.previous_alive.append(self.previous is not None and self.previous() is not None)
        rows = _Rows(dict(row) for row in self.rows)
        self.previous = weakref.ref(rows)
        return {kwargs["statistic_ids"][0]: rows}


class _SlowStatsClient(_FakeStatsClient):
    def __init__(self, stats: dict, delay: float):
        super().__init__(stats)
        self.delay = delay

    async def get_statistics(self, **kwargs):
        await asyncio.sleep(self.delay)
        return await super().get_statistics(**kwargs)


class _NeverAnsweringStatsClient:
    async def get_statistics(self, **kwargs):
        await asyncio.sleep(10**6)


class _FailingStatsClient:
    async def get_statistics(self, **kwargs):
        raise RequestError("SERVER-CODE", SERVER_TEXT)


class TestStatisticsReduction(unittest.IsolatedAsyncioTestCase):
    """Each sensor's statistics are one value per start, kept as plain arrays from
    the moment the reply comes in; rows sharing a start no longer multiply in the join."""

    async def asyncSetUp(self):
        self.rh = _rh(use_websocket=True)

    async def asyncTearDown(self):
        await self.rh.close()

    async def _get(self, client, var_list, days):
        with patch("emhass.retrieve_hass.get_websocket_client", new=AsyncMock(return_value=client)):
            return await asyncio.wait_for(self.rh.get_data_websocket(days, var_list), CASE_TIMEOUT)

    async def test_repeated_starts_across_sensors_do_not_multiply(self):
        now = pd.Timestamp.now(tz="UTC")
        first, second = now - pd.Timedelta(hours=2), now - pd.Timedelta(hours=1)
        rows = [{"start": _ms(first), "mean": 1.0}] * 199 + [{"start": _ms(second), "mean": 2.0}]
        ids = ["sensor.a", "sensor.b", "sensor.c"]
        days = pd.DatetimeIndex([now.normalize() - pd.Timedelta(days=1)])
        tracemalloc.start()
        try:
            ok = await self._get(_FakeStatsClient(dict.fromkeys(ids, rows)), ids, days)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertTrue(ok)
        # Rows sharing a start do not multiply (199**3 rows, about 7.9 million, for the first start)
        self.assertLess(peak, 20 * 2**20)
        frame = self.rh.df_final
        self.assertEqual(list(frame.columns), ids)
        self.assertLessEqual(len(frame), 4 * 48)
        self.assertTrue(
            (frame.loc[frame.index <= first.tz_convert("UTC")].dropna() == 1.0).all().all()
        )

    def test_the_converter_averages_rows_sharing_a_start(self):
        start = pd.Timestamp("2026-01-10 00:00", tz="UTC")
        stats = {
            "sensor.a": [{"start": _ms(start), "mean": 1.0}, {"start": _ms(start), "mean": 3.0}]
            + [{"start": _ms(start + pd.Timedelta(minutes=30)), "mean": 5.0}],
            "sensor.b": [{"start": _ms(start), "mean": 7.0}] * 3
            + [{"start": _ms(start + pd.Timedelta(minutes=30)), "mean": 9.0}],
        }
        frame = self.rh._convert_statistics_to_dataframe(stats, ["sensor.a", "sensor.b"])
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.iloc[0].tolist(), [2.0, 7.0])
        self.assertEqual(frame.iloc[1].tolist(), [5.0, 9.0])

    async def test_a_reply_is_released_before_the_next_sensor_is_requested(self):
        days = _a_past_day()
        rows = [
            {"start": _ms(days[0] + pd.Timedelta(minutes=5 * i)), "mean": float(i)}
            for i in range(24)
        ]
        client = _WatchedStatsClient(rows)
        ok = await self._get(client, ["sensor.a", "sensor.b", "sensor.c"], days)
        self.assertTrue(ok)
        self.assertEqual(client.previous_alive, [False, False, False])

    async def test_rows_whose_start_or_value_is_not_a_scalar_are_left_out(self):
        days = _a_past_day()
        start = days[0]
        rows = [
            {"start": _ms(start), "mean": 500.0},
            {"start": _ms(start + pd.Timedelta(minutes=30)), "mean": []},
            {"start": _ms(start + pd.Timedelta(minutes=60)), "mean": {"x": [[], {}]}},
            {"start": {"t": 1}, "mean": 9.0},
            {"start": [_ms(start)], "mean": 9.0},
            [_ms(start), 9.0],
            {"start": _ms(start + pd.Timedelta(minutes=90)), "mean": 520.0},
        ]
        ok = await self._get(_FakeStatsClient({SENSOR: rows}), [SENSOR], days)
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        self.assertEqual(frame.loc[start], 500.0)
        self.assertEqual(frame.loc[start + pd.Timedelta(minutes=90)], 520.0)
        self.assertEqual(set(frame.dropna().unique()), {500.0, 520.0})

    def test_text_starts_parse_in_bulk(self):
        start = pd.Timestamp("2026-01-01", tz="UTC")
        rows = [
            {"start": (start + pd.Timedelta(minutes=5 * i)).isoformat(), "mean": 1.0}
            for i in range(40_000)
        ]
        began = time.monotonic()
        frame = self.rh._convert_statistics_to_dataframe({SENSOR: rows}, [SENSOR])
        elapsed = time.monotonic() - began
        self.assertEqual(frame[SENSOR].notna().sum(), len(frame))
        # One pd.to_datetime per row took about 0.37 ms a row (15 s here)
        self.assertLess(elapsed, 6.0)

    async def _fast(self, client, var_list):
        """get_data_websocket with the loop's clock 100 times faster (a ticker keeps it
        waking up, so 30 s of the clock pass in about 0.3 s). Returns (ok, clock seconds)."""
        loop = asyncio.get_running_loop()
        # perf_counter: the loop's own clock ticks in 15.6 ms steps on Windows
        origin, started = loop.time(), time.perf_counter()
        loop.time = lambda: origin + (time.perf_counter() - started) * 100.0

        async def _tick():
            while True:
                await asyncio.sleep(0.01)

        ticker = asyncio.create_task(_tick())
        try:
            began = loop.time()
            with patch(
                "emhass.retrieve_hass.get_websocket_client", new=AsyncMock(return_value=client)
            ):
                # The test's own limit, in the fast clock: 5,000 s is 50 s of real time
                ok = await asyncio.wait_for(
                    self.rh.get_data_websocket(_a_past_day(), var_list), 5_000.0
                )
            return ok, loop.time() - began
        finally:
            ticker.cancel()
            del loop.time

    async def test_a_statistics_request_not_answered_in_30_s_fails(self):
        with self.assertLogs(logger, level="ERROR") as logs:
            ok, elapsed = await self._fast(_NeverAnsweringStatsClient(), [SENSOR, "sensor.b"])
        self.assertFalse(ok)
        # 30 s and the fast clock's overhead (10 ms of real time is a second here, so a
        # loaded machine adds tens of seconds); far under the 300 s total or no limit
        self.assertLess(elapsed, 100.0)
        self.assertTrue(any("in time" in line for line in logs.output), logs.output)

    async def test_the_time_for_all_requests_grows_with_their_number(self):
        # 16 sensors answering in 2 s each: 32 s in all, more than one request's 30 s
        rows = [
            {"start": _ms(_a_past_day()[0] + pd.Timedelta(minutes=5 * i)), "mean": 1.0}
            for i in range(24)
        ]
        ids = [f"sensor.s{i}" for i in range(16)]
        client = _SlowStatsClient(dict.fromkeys(ids, rows), 2.0)
        ok, elapsed = await self._fast(client, ids)
        self.assertTrue(ok)
        self.assertEqual(len(client.calls), 16)
        self.assertGreaterEqual(elapsed, 32.0)

    async def test_all_requests_together_stop_at_300_s(self):
        # The limits scaled down (2 s in all, 1 s each) instead of a faster clock, so a
        # loaded machine cannot race the test: 20 sensors answering in 0.3 s each need
        # 6 s, more than the 2 s all of them may take.
        rows = [{"start": _ms(_a_past_day()[0]), "mean": 1.0}]
        ids = [f"sensor.s{i}" for i in range(20)]
        client = _SlowStatsClient(dict.fromkeys(ids, rows), 0.3)
        with (
            patch("emhass.retrieve_hass._STATISTICS_REQUEST_TIMEOUT", 1.0),
            patch("emhass.retrieve_hass._STATISTICS_TOTAL_TIMEOUT", 2.0),
            self.assertLogs(logger, level="ERROR") as logs,
        ):
            ok = await self._get(client, ids, _a_past_day())
        self.assertFalse(ok)
        # Stopped by the limit for all of them, not by one request's
        self.assertLess(len(client.calls), 20)
        self.assertTrue(
            any("at most 1 s each and 2 s for all 20 of them" in line for line in logs.output),
            logs.output,
        )
        # The real limit for all requests together
        from emhass import retrieve_hass

        self.assertEqual(retrieve_hass._STATISTICS_TOTAL_TIMEOUT, 300.0)
        self.assertEqual(retrieve_hass._STATISTICS_REQUEST_TIMEOUT, 30.0)

    async def test_fewer_requests_have_30_s_each_in_all(self):
        # One sensor, one span: all of it may take 1 x the time of one request, not 300 s
        with (
            patch("emhass.retrieve_hass._STATISTICS_REQUEST_TIMEOUT", 1.0),
            self.assertLogs(logger, level="ERROR") as logs,
        ):
            ok = await self._get(_NeverAnsweringStatsClient(), [SENSOR], _a_past_day())
        self.assertFalse(ok)
        self.assertTrue(
            any("at most 1 s each and 1 s for all 1 of them" in line for line in logs.output),
            logs.output,
        )

    async def test_an_error_reply_is_logged_by_type_only(self):
        with self.assertLogs(logger, level="DEBUG") as logs:
            ok = await self._get(_FailingStatsClient(), [SENSOR], _a_past_day())
        self.assertFalse(ok)
        self.assertFalse(any(SERVER_TEXT in line for line in logs.output), logs.output)
        self.assertTrue(any("RequestError" in line for line in logs.output), logs.output)


class TestParticipantStateRead(unittest.TestCase):
    def test_the_state_is_read_up_to_1_mib(self):
        body = b'{"state": "55", "attributes": {"unit_of_measurement": "%"}}' + b" " * (2 * 2**20)
        response = MagicMock()
        stream = io.BytesIO(body)
        response.__enter__.return_value = stream
        conf = {
            "sensor_battery_state_of_charge": "sensor.soc",
            "hass_url": "http://ha.invalid:8123/",
            "long_lived_token": TOKEN,
        }
        with patch("urllib.request.OpenerDirector.open", return_value=response):
            self.assertIsNone(participant_api.soc_now(conf, logger))
        # Read up to the limit and at most one more 64 KiB piece, not to the end
        self.assertLessEqual(stream.tell(), 2**20 + 2**16)
        response.__enter__.return_value = io.BytesIO(body[:200])
        with patch("urllib.request.OpenerDirector.open", return_value=response):
            self.assertAlmostEqual(participant_api.soc_now(conf, logger), 0.55)


class TestSupervisorConfigStatus(unittest.IsolatedAsyncioTestCase):
    @patch.dict(os.environ, {"SUPERVISOR_TOKEN": "sv-token"})
    async def test_only_a_2xx_reply_is_read(self):
        for status in (301, 304, 307, 399):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "options.json"
                path.write_bytes(orjson.dumps({"hass_url": "", "long_lived_token": "own"}))
                conf = dict(emhass_conf)
                conf["data_path"] = pathlib.Path(tmp)
                with aioresponses() as mocked:
                    mocked.get(
                        "http://supervisor/core/api/config",
                        status=status,
                        payload={
                            "time_zone": "Pacific/Kiritimati",
                            "latitude": 1.0,
                            "longitude": 2.0,
                            "elevation": 3,
                        },
                        repeat=True,
                    )
                    _, secrets = await utils.build_secrets(
                        conf, logger, options_path=str(path), secrets_path=""
                    )
                self.assertNotEqual(secrets.get("time_zone"), "Pacific/Kiritimati")


class TestRestCarriedStateAndTextStates(unittest.IsolatedAsyncioTestCase):
    """The state an older Home Assistant carries into a day with its own last_changed is
    the state at the day's start; a sensor whose states are text is reported."""

    URL = "http://ha.invalid:8123/api/history/period/"

    async def asyncSetUp(self):
        self.rh = _rh()

    async def asyncTearDown(self):
        await self.rh.close()

    def _url(self, day, var):
        return (
            f"{self.URL}{day.strftime('%Y-%m-%dT%H:%M:%SZ')}?filter_entity_id={var}&no_attributes"
        )

    async def _get(self, replies: dict, days):
        with aioresponses() as mocked:
            for (day, var), rows in replies.items():
                mocked.get(self._url(day, var), payload=_history_rows(rows))
            return await asyncio.wait_for(
                self.rh.get_data(days, list(dict.fromkeys(v for _, v in replies))), CASE_TIMEOUT
            )

    @staticmethod
    def _full_day(day, value="500"):
        return [(value, day + pd.Timedelta(minutes=30 * i)) for i in range(48)]

    async def test_a_sensor_flat_since_yesterday_keeps_today(self):
        today = _a_past_day()[0]
        yesterday = today - pd.Timedelta(days=1)
        days = pd.DatetimeIndex([yesterday, today])
        pv = "sensor.power_pv"
        replies = {
            (yesterday, SENSOR): self._full_day(yesterday),
            (today, SENSOR): self._full_day(today),
            (yesterday, pv): [
                ("100", yesterday),
                ("0", yesterday + pd.Timedelta(hours=15, minutes=40)),
            ],
            # Older shape: the carried state keeps its last_changed of yesterday 15:40
            (today, pv): [("0", yesterday + pd.Timedelta(hours=15, minutes=40))],
        }
        ok = await self._get(replies, days)
        self.assertTrue(ok)
        frame = self.rh.df_final
        self.assertEqual(frame.index.max(), today + pd.Timedelta(hours=23, minutes=30))
        self.assertEqual(frame.loc[today, pv], 0.0)

    async def test_a_sensor_flat_for_the_whole_range_is_used(self):
        today = _a_past_day()[0]
        yesterday = today - pd.Timedelta(days=1)
        days = pd.DatetimeIndex([yesterday, today])
        flat = "sensor.flat"
        week_ago = today - pd.Timedelta(days=7)
        replies = {
            (yesterday, SENSOR): self._full_day(yesterday),
            (today, SENSOR): self._full_day(today),
            (yesterday, flat): [("42", week_ago)],
            (today, flat): [("42", week_ago)],
        }
        ok = await self._get(replies, days)
        self.assertTrue(ok)
        self.assertEqual(self.rh.df_final.loc[yesterday, flat], 42.0)
        self.assertEqual(self.rh.df_final.loc[today, flat], 42.0)

    async def test_a_sensor_whose_states_are_all_text_fails_the_retrieval(self):
        day = _a_past_day()[0]
        text = "sensor.text_power"
        replies = {
            (day, SENSOR): self._full_day(day),
            (day, text): self._full_day(day, value=SERVER_TEXT + " W"),
        }
        with self.assertLogs(logger, level="WARNING") as logs:
            ok = await self._get(replies, pd.DatetimeIndex([day]))
        self.assertFalse(ok)
        self.assertTrue(any("is a number" in line for line in logs.output), logs.output)
        self.assertFalse(any(SERVER_TEXT in line for line in logs.output), logs.output)

    async def test_some_text_states_are_counted_in_a_warning(self):
        day = _a_past_day()[0]
        rows = self._full_day(day)
        rows[3] = (SERVER_TEXT, rows[3][1])
        rows[7] = ("unavailable", rows[7][1])
        with self.assertLogs(logger, level="WARNING") as logs:
            ok = await self._get({(day, SENSOR): rows}, pd.DatetimeIndex([day]))
        self.assertTrue(ok)
        warned = [line for line in logs.output if "are not numbers" in line]
        self.assertEqual(len(warned), 1, logs.output)
        # 47 rows used (the "unavailable" one is no reading), one of them text
        self.assertIn("1 of 47", warned[0])
        self.assertFalse(any(SERVER_TEXT in line for line in logs.output), logs.output)

    async def test_a_sensor_that_is_only_unavailable_reads_as_missing_values(self):
        # Read as missing values, without an error
        day = _a_past_day()[0]
        other = "sensor.offline"
        replies = {
            (day, SENSOR): self._full_day(day),
            (day, other): self._full_day(day, value="unavailable"),
        }
        ok = await self._get(replies, pd.DatetimeIndex([day]))
        self.assertTrue(ok)
        self.assertTrue(self.rh.df_final[other].isna().all())


class TestRestHistoryRowsReduced(unittest.IsolatedAsyncioTestCase):
    """Only state and last_changed are read from a history row,
    every day's index is UTC, the window is the day the URL asks for, and the margin
    keeps rows close to the day."""

    URL = "http://ha.invalid:8123/history"

    async def asyncSetUp(self):
        self.rh = _rh()

    async def asyncTearDown(self):
        await self.rh.close()

    def test_rows_with_keys_of_their_own_do_not_widen_the_frame(self):
        day = _a_past_day()[0]
        rows = [
            {"state": "1", "last_changed": (day + pd.Timedelta(seconds=i)).isoformat(), f"k{i}": 0}
            for i in range(3000)
        ]
        tracemalloc.start()
        try:
            frame = self.rh._process_history_dataframe(
                rows, SENSOR, day, is_first_day=True, is_last_day=False
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # A frame of 3000 x 3002 cells would be about 200 MiB
        self.assertLess(peak, 20 * 2**20)
        self.assertEqual(list(frame.columns), [SENSOR])

    async def test_a_fetched_reply_keeps_only_the_fields_read(self):
        day = _a_past_day()[0]
        payload = _history_rows([("500", day), ("520", day + pd.Timedelta(hours=1))])
        payload[0][0]["attributes"] = {"big": [[], {}, [{}]]}
        payload[0][1]["state"] = {"not": "a scalar"}
        with aioresponses() as mocked:
            mocked.get(self.URL, payload=payload)
            async with aiohttp.ClientSession() as session:
                rows = await self.rh._fetch_history_data(
                    session, self.URL, {}, SENSOR, day, is_first_day=True
                )
        # Two lists, not a dict per row; a state that is an object is a text state
        self.assertEqual(rows.states, ["500", "not a state"])
        self.assertEqual(rows.changed, [day.isoformat(), (day + pd.Timedelta(hours=1)).isoformat()])
        self.assertEqual(
            list(rows),
            [
                {"state": "500", "last_changed": day.isoformat()},
                {
                    "state": "not a state",
                    "last_changed": (day + pd.Timedelta(hours=1)).isoformat(),
                },
            ],
        )

    async def test_days_answered_with_different_offsets_join(self):
        days = pd.DatetimeIndex([_a_past_day()[0] - pd.Timedelta(days=1), _a_past_day()[0]])
        india = "Asia/Kolkata"
        url = "http://ha.invalid:8123/api/history/period/"
        with aioresponses() as mocked:
            for n, day in enumerate(days):
                stamps = [day + pd.Timedelta(minutes=30 * i) for i in range(48)]
                rows = [
                    ("500", ts.tz_convert(india).isoformat() if n == 0 else ts.isoformat())
                    for ts in stamps
                ]
                mocked.get(
                    f"{url}{day.strftime('%Y-%m-%dT%H:%M:%SZ')}?filter_entity_id={SENSOR}&no_attributes",
                    payload=_history_rows(rows),
                )
            ok = await asyncio.wait_for(self.rh.get_data(days, [SENSOR]), CASE_TIMEOUT)
        self.assertTrue(ok)
        self.assertEqual(len(self.rh.df_final), 96)
        self.assertEqual(str(self.rh.df_final.index.tz), "UTC")

    def test_the_window_is_the_day_the_url_names(self):
        # A day given in another zone: the URL names its wall time as UTC, and Home
        # Assistant answers that UTC day, so none of its rows is left out.
        local = pd.Timestamp(_a_past_day()[0].tz_localize(None), tz="Australia/Perth")
        named = pd.Timestamp(local.strftime("%Y-%m-%dT%H:%M:%SZ"))
        rows = [
            {"state": "500", "last_changed": (named + pd.Timedelta(minutes=30 * i)).isoformat()}
            for i in range(48)
        ]
        frame = self.rh._process_history_dataframe(
            rows, SENSOR, local, is_first_day=True, is_last_day=False
        )
        self.assertEqual(len(frame), 48)

    async def test_rows_inside_the_margin_are_kept(self):
        day = _a_past_day()[0]
        rows = [
            ("400", day - pd.Timedelta(minutes=30)),
            ("500", day),
            ("520", day + pd.Timedelta(hours=6)),
            ("530", day + pd.Timedelta(days=1, minutes=30)),
        ]
        with aioresponses() as mocked:
            mocked.get(self.URL, payload=_history_rows(rows), repeat=True)
            ok = await asyncio.wait_for(
                self.rh.get_data(pd.DatetimeIndex([day]), [SENSOR], test_url=self.URL),
                CASE_TIMEOUT,
            )
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        self.assertEqual(frame.loc[day - pd.Timedelta(minutes=30)], 400.0)
        self.assertEqual(frame.loc[day + pd.Timedelta(days=1, minutes=30)], 530.0)

    async def test_an_infinite_state_among_numbers_is_no_reading(self):
        day = _a_past_day()[0]
        rows = [
            ("500", day),
            ("inf", day + pd.Timedelta(hours=1)),
            ("-Infinity", day + pd.Timedelta(hours=2)),
            ("520", day + pd.Timedelta(hours=3)),
        ]
        with aioresponses() as mocked:
            mocked.get(self.URL, payload=_history_rows(rows), repeat=True)
            ok = await asyncio.wait_for(
                self.rh.get_data(pd.DatetimeIndex([day]), [SENSOR], test_url=self.URL),
                CASE_TIMEOUT,
            )
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        self.assertTrue(pd.isna(frame.loc[day + pd.Timedelta(hours=1)]))
        self.assertTrue(pd.isna(frame.loc[day + pd.Timedelta(hours=2)]))
        self.assertEqual(frame.loc[day + pd.Timedelta(hours=3)], 520.0)

    def test_a_row_of_the_previous_day_gets_no_tail_up_to_now(self):
        today = pd.Timestamp.now(tz="UTC").normalize()
        # The only row is dated before the day: it is the state carried into it, so the
        # frame is the one a reply stamping that state at the day's start gives
        rows = [{"state": "500", "last_changed": (today - pd.Timedelta(minutes=30)).isoformat()}]
        frame = self.rh._process_history_dataframe(
            rows, SENSOR, today, is_first_day=True, is_last_day=True, hold_unchanged_tail=True
        )
        stamped = [{"state": "500", "last_changed": today.isoformat()}]
        expected = self.rh._process_history_dataframe(
            stamped, SENSOR, today, is_first_day=True, is_last_day=True, hold_unchanged_tail=True
        )
        pd.testing.assert_frame_equal(frame, expected)
        self.assertGreaterEqual(frame.index.min(), today)

    async def test_a_held_tail_with_a_last_changed_that_is_no_time_fails_cleanly(self):
        day = _a_past_day()[0]
        rows = [("500", day), ("520", "not a time")]
        live = {
            "state": "520",
            "last_reported": pd.Timestamp.now(tz="UTC").isoformat(),
            "last_changed": day.isoformat(),
        }
        with aioresponses() as mocked:
            mocked.get(self.URL, payload=_history_rows(rows), repeat=True)
            mocked.get(f"http://ha.invalid:8123/api/states/{SENSOR}", payload=live, repeat=True)
            with self.assertLogs(logger, level="ERROR"):
                ok = await asyncio.wait_for(
                    self.rh.get_data(
                        pd.DatetimeIndex([day]),
                        [SENSOR],
                        test_url=self.URL,
                        hold_unchanged_tail=True,
                    ),
                    CASE_TIMEOUT,
                )
        self.assertFalse(ok)


class TestLiveStateBounds(unittest.IsolatedAsyncioTestCase):
    """The live state of the hold_unchanged_tail check: values too large for a float, a
    body nested too deep, and a recorded state that is a text."""

    NOW = pd.Timestamp("2026-02-20 10:20", tz="UTC")

    async def asyncSetUp(self):
        self.rh = _rh()
        self.rh.freq = pd.Timedelta("60min")

    async def asyncTearDown(self):
        await self.rh.close()

    def _live(self, state):
        return {
            "state": state,
            "last_reported": self.NOW.isoformat(),
            "last_changed": (self.NOW - pd.Timedelta(hours=3)).isoformat(),
        }

    def test_a_number_too_large_for_a_float_is_no_reading(self):
        with self.assertLogs(logger, level="ERROR"):
            fresh = self.rh._live_state_is_fresh(SENSOR, self._live(10**400), None, self.NOW)
        self.assertFalse(fresh)
        last = (self.NOW - pd.Timedelta(hours=3), 10**400)
        with self.assertLogs(logger, level="ERROR"):
            fresh = self.rh._live_state_is_fresh(SENSOR, self._live("5"), last, self.NOW)
        self.assertFalse(fresh)

    def test_a_recorded_state_that_is_text_is_not_quoted(self):
        last = (self.NOW - pd.Timedelta(hours=3), SERVER_TEXT)
        with self.assertLogs(logger, level="ERROR") as logs:
            fresh = self.rh._live_state_is_fresh(SENSOR, self._live("5"), last, self.NOW)
        self.assertFalse(fresh)
        self.assertFalse(any(SERVER_TEXT in line for line in logs.output), logs.output)

    async def test_a_body_nested_too_deep_is_no_live_state(self):
        url = f"http://ha.invalid:8123/api/states/{SENSOR}"
        with aioresponses() as mocked:
            mocked.get(url, body="[" * 100_000 + "]" * 100_000)
            async with aiohttp.ClientSession() as session:
                with self.assertLogs(logger, level="ERROR"):
                    live = await self.rh._fetch_live_state(session, SENSOR, {})
        self.assertIsNone(live)


def _gzip_of_spaces(head: bytes, spaces: int, tail: bytes, wbits: int = 31) -> bytes:
    """gzip (wbits 31) or zlib deflate (wbits 15) of head + spaces + tail, built without
    holding the plain text."""
    packer = zlib.compressobj(9, zlib.DEFLATED, wbits)
    out = [packer.compress(head)]
    block = b" " * 2**20
    for _ in range(spaces // len(block)):
        out.append(packer.compress(block))
    out.append(packer.compress(b" " * (spaces % len(block)) + tail))
    out.append(packer.flush())
    return b"".join(out)


class _CompressedHomeAssistant:
    """An aiohttp server on 127.0.0.1 answering every GET with one body, compressed as
    ``encoding`` says (the body is the compressed bytes, a few kilobytes at most)."""

    def __init__(
        self, body: bytes, status: int = 200, reason: str | None = None, encoding: str = "gzip"
    ):
        self.body, self.status, self.reason, self.encoding = body, status, reason, encoding

    async def __aenter__(self):
        app = web.Application()
        app.router.add_get("/{tail:.*}", self._handler)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        await self._runner.cleanup()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    async def _handler(self, request):
        return web.Response(
            body=self.body,
            status=self.status,
            reason=self.reason,
            headers={"Content-Encoding": self.encoding, "Content-Type": "application/json"},
        )


class _NegotiatingHomeAssistant(_CompressedHomeAssistant):
    """An aiohttp server on 127.0.0.1 that compresses a reply as Home Assistant's aiohttp
    server does: with deflate when the request accepts it, else with gzip when it
    accepts that, else not at all. Answers ``history`` (gzip, or None to build one from
    ``rows``) for the history, a configuration or a state otherwise; a history given
    already gzipped cannot be sent another way, so a request that would get it deflated
    gets a 406. Records each request's path, Accept-Encoding and the Content-Encoding it
    answered with."""

    def __init__(self, rows: list | None = None, history: bytes | None = None):
        super().__init__(b"")
        self.rows, self.history = rows, history
        self.seen: list[tuple[str, str | None, str]] = []

    def sent(self, part: str) -> list[tuple[str | None, str]]:
        """(Accept-Encoding, Content-Encoding) of the requests whose path holds ``part``."""
        return [(accepted, sent) for path, accepted, sent in self.seen if part in path]

    async def _handler(self, request):
        accepted = request.headers.get("Accept-Encoding")
        if "/history/period/" in request.path:
            plain = None if self.history is not None else orjson.dumps(self.rows)
        elif request.path.endswith("/config"):
            plain = orjson.dumps(
                {"time_zone": "UTC", "latitude": 1.0, "longitude": 2.0, "elevation": 3}
            )
        else:
            plain = orjson.dumps({"entity_id": SENSOR, "state": "1"})
        # aiohttp's server takes the first of deflate, gzip that the request lists
        coding = next((c for c in ("deflate", "gzip") if c in (accepted or "").lower()), None)
        if coding is None:
            self.seen.append((request.path, accepted, "identity"))
            # A body made only compressed is not sent uncompressed: an empty history
            body = plain if plain is not None else b"[]"
            return web.Response(body=body, content_type="application/json")
        self.seen.append((request.path, accepted, coding))
        if plain is None:
            if coding != "gzip":
                return web.Response(status=406)
            body = self.history
        else:
            # zlib wrapped for deflate, as aiohttp sends it; gzip framing otherwise
            packer = zlib.compressobj(6, zlib.DEFLATED, 15 if coding == "deflate" else 31)
            body = packer.compress(plain) + packer.flush()
        return web.Response(
            body=body,
            headers={"Content-Encoding": coding, "Content-Type": "application/json"},
        )


class TestRestReplySizeAndTime(unittest.IsolatedAsyncioTestCase):
    """Every REST call to Home Assistant has a bounded wait, and a reply is read
    only up to its limit once decompressed."""

    async def test_the_history_is_asked_for_and_read_gzip_compressed(self):
        day = _a_past_day()[0]
        rows = _history_rows([(str(i), day + pd.Timedelta(minutes=30 * i)) for i in range(48)])
        async with _NegotiatingHomeAssistant(rows=rows) as ha:
            rh = _rh(ha.url)
            try:
                self.assertTrue(await rh.get_ha_config())
                ok = await asyncio.wait_for(rh.get_data(pd.DatetimeIndex([day]), [SENSOR]), 60.0)
                # The live-state check, given the history's headers (gzip asked for)
                async with aiohttp.ClientSession() as session:
                    live = await rh._fetch_live_state(session, SENSOR, {"Accept-Encoding": "gzip"})
            finally:
                await rh.close()
        self.assertTrue(ok)
        self.assertEqual(live["state"], "1")
        # Read and decompressed: every row, in order
        self.assertEqual(len(rh.df_final), 48)
        self.assertEqual(list(rh.df_final[SENSOR].iloc[:3]), [0.0, 1.0, 2.0])
        # The history came compressed; the configuration and the live state were asked
        # for uncompressed and came so
        history = ha.sent("/history/period/")
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0], ("gzip", "gzip"))
        for part in ("/api/config", "/api/states/"):
            with self.subTest(call=part):
                self.assertEqual(ha.sent(part), [("identity", "identity")])

    async def test_a_small_gzip_history_past_32_mib_fails_with_bounded_memory(self):
        # 64 MiB once decompressed, about 64 KiB on the wire, sent because the request
        # accepts gzip: the cap counts the 64 MiB, not the bytes on the wire
        body = _gzip_of_spaces(b"[[", 64 * 2**20, b"]]")
        self.assertLess(len(body), 2**20)
        async with _NegotiatingHomeAssistant(history=body) as ha:
            rh = _rh(ha.url)
            try:
                tracemalloc.start()
                with self.assertLogs(logger, level="ERROR") as logs:
                    ok = await asyncio.wait_for(rh.get_data(_a_past_day(), [SENSOR]), 60.0)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
                await rh.close()
        self.assertEqual(ha.sent("/history/period/")[0][1], "gzip")
        self.assertFalse(ok)
        self.assertTrue(any("32 MiB" in line for line in logs.output), logs.output)
        # The limit and a chunk, not the 64 MiB of the whole body
        self.assertLess(peak, 50 * 2**20)

    async def test_a_compressed_configuration_is_read_up_to_1_mib(self):
        body = _gzip_of_spaces(b"", 8 * 2**20, b"{}")
        async with _CompressedHomeAssistant(body) as ha:
            rh = _rh(ha.url)
            try:
                tracemalloc.start()
                with self.assertLogs(logger, level="ERROR") as logs:
                    ok = await asyncio.wait_for(rh.get_ha_config(), CASE_TIMEOUT)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
                await rh.close()
        self.assertFalse(ok)
        self.assertTrue(any("1 MiB" in line for line in logs.output), logs.output)
        self.assertLess(peak, 16 * 2**20)

    async def test_a_compressed_live_state_is_read_up_to_1_mib(self):
        body = _gzip_of_spaces(b"", 8 * 2**20, b"{}")
        async with _CompressedHomeAssistant(body) as ha:
            rh = _rh(ha.url)
            try:
                async with aiohttp.ClientSession() as session:
                    with self.assertLogs(logger, level="ERROR") as logs:
                        live = await asyncio.wait_for(
                            rh._fetch_live_state(session, SENSOR, {}), CASE_TIMEOUT
                        )
            finally:
                await rh.close()
        self.assertIsNone(live)
        # The text names this call's limit, 1 MiB, and not the history's
        self.assertTrue(
            any("larger than 1 MiB once decompressed" in line for line in logs.output),
            logs.output,
        )
        self.assertFalse(any("32 MiB" in line for line in logs.output), logs.output)

    async def test_a_compressed_history_is_read_up_to_32_mib(self):
        # 40 MiB once decompressed, a few kilobytes on the wire (the cap is 32 MiB)
        body = _gzip_of_spaces(b"[[", 40 * 2**20, b"]]")
        async with _CompressedHomeAssistant(body) as ha:
            rh = _rh(ha.url)
            try:
                tracemalloc.start()
                with self.assertLogs(logger, level="ERROR") as logs:
                    ok = await asyncio.wait_for(rh.get_data(_a_past_day(), [SENSOR]), 60.0)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
                await rh.close()
        self.assertFalse(ok)
        self.assertTrue(any("32 MiB" in line for line in logs.output), logs.output)
        # The limit and one chunk are held, not the whole 40 MiB body and its parse
        self.assertLess(peak, 50 * 2**20)

    async def test_a_compressed_history_under_the_limit_is_read(self):
        day = _a_past_day()[0]
        rows = orjson.dumps(
            _history_rows([("500", day + pd.Timedelta(minutes=30 * i)) for i in range(48)])
        )
        body = _gzip_of_spaces(rows[:-1], 2**20, rows[-1:])
        async with _CompressedHomeAssistant(body) as ha:
            rh = _rh(ha.url)
            try:
                ok = await asyncio.wait_for(rh.get_data(pd.DatetimeIndex([day]), [SENSOR]), 60.0)
            finally:
                await rh.close()
        self.assertTrue(ok)
        self.assertEqual(len(rh.df_final), 48)

    async def test_a_deflate_reply_to_the_gzip_only_history_request_is_read_within_the_limit(self):
        # Home Assistant is asked for gzip only; a server that answers deflate anyway is
        # read, and counted after decompression like a gzip reply
        day = _a_past_day()[0]
        rows = orjson.dumps(
            _history_rows([("500", day + pd.Timedelta(minutes=30 * i)) for i in range(48)])
        )
        small = _gzip_of_spaces(rows[:-1], 2**20, rows[-1:], wbits=15)
        # 40 MiB once decompressed, a few kilobytes on the wire (the cap is 32 MiB)
        bomb = _gzip_of_spaces(b"[[", 40 * 2**20, b"]]", wbits=15)
        self.assertLess(len(bomb), 100_000)
        async with _CompressedHomeAssistant(small, encoding="deflate") as ha:
            rh = _rh(ha.url)
            try:
                ok = await asyncio.wait_for(rh.get_data(pd.DatetimeIndex([day]), [SENSOR]), 60.0)
            finally:
                await rh.close()
        self.assertTrue(ok)
        self.assertEqual(len(rh.df_final), 48)
        async with _CompressedHomeAssistant(bomb, encoding="deflate") as ha:
            rh = _rh(ha.url)
            try:
                tracemalloc.start()
                with self.assertLogs(logger, level="ERROR") as logs:
                    ok = await asyncio.wait_for(
                        rh.get_data(pd.DatetimeIndex([day]), [SENSOR]), 60.0
                    )
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
                await rh.close()
        self.assertFalse(ok)
        self.assertTrue(
            any("larger than 32 MiB once decompressed" in line for line in logs.output),
            logs.output,
        )
        self.assertLess(peak, 50 * 2**20)

    async def test_an_http_error_is_logged_without_its_reason_phrase(self):
        async with _CompressedHomeAssistant(b"", status=500, reason=SERVER_TEXT) as ha:
            rh = _rh(ha.url)
            try:
                with self.assertLogs(logger, level="ERROR") as logs:
                    ok = await asyncio.wait_for(rh.get_ha_config(), CASE_TIMEOUT)
            finally:
                await rh.close()
        self.assertFalse(ok)
        self.assertFalse(any(SERVER_TEXT in line for line in logs.output), logs.output)
        self.assertTrue(any("HTTP 500" in line for line in logs.output), logs.output)

    async def test_every_call_has_a_bounded_wait(self):
        rh = _rh()
        day = _a_past_day()[0]
        data = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )
        try:
            session = await rh._get_session()
            self.assertLessEqual(session.timeout.total, 60)
            with aioresponses() as mocked:
                base = "http://ha.invalid:8123/"
                mocked.get(f"{base}api/config", payload={"time_zone": "UTC"})
                history = (
                    f"{base}api/history/period/{day.strftime('%Y-%m-%dT%H:%M:%SZ')}"
                    f"?filter_entity_id={SENSOR}&no_attributes"
                )
                mocked.get(history, payload=_history_rows([("1", day), ("2", day)]))
                mocked.get(f"{base}api/states/{SENSOR}", payload={})
                mocked.post(f"{base}api/states/{SENSOR}", status=200, repeat=True)
                await rh.get_ha_config()
                await rh.get_data(pd.DatetimeIndex([day]), [SENSOR])
                async with aiohttp.ClientSession() as other:
                    await rh._fetch_live_state(other, SENSOR, {})
                await rh.post_data(data, 0, SENSOR, "power", "W", "Load", "power")
                await rh.post_scalar_sensor(SENSOR, 1.0, {})
                calls = [(key, call) for key, values in mocked.requests.items() for call in values]
        finally:
            await rh.close()
        self.assertEqual(len(calls), 5, [key for key, _ in calls])
        for key, call in calls:
            with self.subTest(request=key):
                timeout = call.kwargs.get("timeout")
                self.assertIsInstance(timeout, aiohttp.ClientTimeout)
                self.assertLessEqual(timeout.total, 120)
                self.assertIsNotNone(timeout.sock_read)

    @patch.dict(os.environ, {"SUPERVISOR_TOKEN": "sv-token"})
    async def test_the_supervisor_configuration_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "options.json"
            path.write_bytes(orjson.dumps({"hass_url": "", "long_lived_token": "own"}))
            conf = dict(emhass_conf)
            conf["data_path"] = pathlib.Path(tmp)
            big = b'{"time_zone": "Pacific/Kiritimati", "latitude": 1.0, "longitude": 2.0, '
            big += b'"elevation": 3, "pad": "' + b"A" * (2 * 2**20) + b'"}'
            with aioresponses() as mocked:
                mocked.get("http://supervisor/core/api/config", body=big, repeat=True)
                _, secrets = await utils.build_secrets(
                    conf, logger, options_path=str(path), secrets_path=""
                )
                calls = [call for values in mocked.requests.values() for call in values]
        self.assertNotEqual(secrets.get("time_zone"), "Pacific/Kiritimati")
        self.assertTrue(calls)
        for call in calls:
            self.assertLessEqual(call.kwargs["timeout"].total, 60)


class TestWebsocketReplyHandling(unittest.IsolatedAsyncioTestCase):
    """The WebSocket client: messages that are not objects, an
    error that is a text, close reasons in logs, the connect options, fragments, and a
    get_config that fails as False instead of raising."""

    async def _client(self, url: str) -> AsyncWebSocketClient:
        client = AsyncWebSocketClient(url, TOKEN, logger=logger)
        await asyncio.wait_for(client.startup(), CASE_TIMEOUT)
        return client

    async def test_messages_that_are_not_objects_are_skipped(self):
        async with _FakeHomeAssistant("junk") as ha:
            client = await self._client(ha.url)
            try:
                config = await asyncio.wait_for(client.get_config(), CASE_TIMEOUT)
                self.assertEqual(config, {"time_zone": "UTC"})
                self.assertTrue(client.connected)
            finally:
                await client.shutdown()

    async def test_an_error_that_is_text_fails_the_request_at_once(self):
        async with _FakeHomeAssistant("error-text") as ha:
            client = await self._client(ha.url)
            client.request_timeout = 10.0
            try:
                started = time.monotonic()
                with self.assertRaises(RequestError):
                    await asyncio.wait_for(client.get_config(), CASE_TIMEOUT)
                self.assertLess(time.monotonic() - started, 5.0)
                self.assertTrue(client.connected)
            finally:
                await client.shutdown()

    async def test_a_close_reason_is_not_logged(self):
        async with _FakeHomeAssistant("close") as ha:
            client = await self._client(ha.url)
            try:
                with self.assertLogs(logger, level="DEBUG") as logs:
                    with self.assertRaises(WebSocketError):
                        await asyncio.wait_for(client.get_config(), CASE_TIMEOUT)
            finally:
                await client.shutdown()
        self.assertTrue(any("Receiver error" in line for line in logs.output), logs.output)
        self.assertFalse(any(SERVER_TEXT in line for line in logs.output), logs.output)

    async def test_a_close_at_startup_is_not_quoted(self):
        async with _FakeHomeAssistant("close-at-auth") as ha:
            with self.assertLogs(logger, level="DEBUG") as logs:
                with self.assertRaises(Exception):  # noqa: B017 - any failure, not its text
                    await connection_manager._create_and_start_client(ha.url, TOKEN, logger)
        self.assertTrue(any("startup failed" in line for line in logs.output), logs.output)
        self.assertFalse(any(SERVER_TEXT in line for line in logs.output), logs.output)

    async def test_many_fragments_close_the_connection_with_the_fixed_text(self):
        async with _FakeHomeAssistant("fragments") as ha:
            client = await self._client(ha.url)
            try:
                with self.assertLogs(logger, level="ERROR") as logs:
                    with self.assertRaises(WebSocketError):
                        await asyncio.wait_for(client.get_config(), CASE_TIMEOUT)
            finally:
                await client.shutdown()
        # The fixed text (it names the limit in MiB), not the library's
        self.assertTrue(
            any("fragments" in line and "MiB" in line for line in logs.output), logs.output
        )

    async def test_connect_options(self):
        seen = {}

        async def _fake_connect(url, **kwargs):
            seen.update(kwargs)
            raise OSError("not connecting")

        client = AsyncWebSocketClient("http://127.0.0.1:9/", TOKEN, logger=logger)
        with patch("emhass.websocket_client._ws_connect", new=_fake_connect):
            with self.assertRaises(OSError):
                await client._connect()
        self.assertEqual(seen["max_size"], MAX_MESSAGE_BYTES)
        self.assertLessEqual(seen["max_queue"], 2)
        # No permessage-deflate: a message costs its size on the wire
        self.assertIsNone(seen["compression"])

    async def test_an_unanswered_request_times_out_by_default(self):
        async with _FakeHomeAssistant("silent") as ha:
            client = await self._client(ha.url)
            loop = asyncio.get_running_loop()
            origin, started = loop.time(), time.perf_counter()
            loop.time = lambda: origin + (time.perf_counter() - started) * 100.0

            async def _tick():
                while True:
                    await asyncio.sleep(0.01)

            ticker = asyncio.create_task(_tick())
            try:
                began = loop.time()
                with self.assertRaises(TimeoutError):
                    await asyncio.wait_for(client.get_config(), 5_000.0)
                elapsed = loop.time() - began
            finally:
                ticker.cancel()
                del loop.time
                await client.shutdown()
        # 30 s and the fast clock's overhead (10 ms of real time is a second here, so a
        # loaded machine adds tens of seconds); far under the 300 s total or no limit
        self.assertLess(elapsed, 100.0)

    async def test_a_reply_is_not_kept_by_the_receiver(self):
        async with _FakeHomeAssistant("marked") as ha:
            client = await self._client(ha.url)
            try:
                config = await asyncio.wait_for(client.get_config(), CASE_TIMEOUT)
                self.assertEqual(config["marker"], MARKER)
                del config
                await asyncio.sleep(0.2)
                gc.collect()
                kept = [
                    obj
                    for obj in gc.get_objects()
                    if isinstance(obj, dict)
                    and isinstance(obj.get("result"), dict)
                    and obj["result"].get("marker") == MARKER
                ]
                # The receiver waits for the next message without the last one
                self.assertEqual(kept, [])
            finally:
                await client.shutdown()

    async def test_get_config_that_fails_is_false(self):
        rh = _rh("http://ha.invalid:8123/", use_websocket=True)

        class _Client:
            def __init__(self, error=None, reply=None):
                self.error, self.reply = error, reply

            async def get_config(self):
                if self.error:
                    raise self.error
                return self.reply

        cases = {
            "timeout": _Client(error=TimeoutError()),
            "error reply": _Client(error=RequestError("SERVER-CODE", SERVER_TEXT)),
            "closed": _Client(error=WebSocketError(SERVER_TEXT)),
            "not an object": _Client(reply=[SERVER_TEXT]),
        }
        try:
            for name, client in cases.items():
                with self.subTest(name):
                    with (
                        patch(
                            "emhass.retrieve_hass.get_websocket_client",
                            new=AsyncMock(return_value=client),
                        ),
                        self.assertLogs(logger, level="ERROR") as logs,
                    ):
                        ok = await asyncio.wait_for(rh.get_ha_config(), CASE_TIMEOUT)
                    self.assertIs(ok, False)
                    self.assertFalse(any(SERVER_TEXT in line for line in logs.output))
        finally:
            await rh.close()


def _records_text(logs) -> str:
    return "\n".join(logs.output)


class _SlowHomeAssistant:
    """An aiohttp server on 127.0.0.1 that waits ``delay`` seconds before answering any
    request (``body`` for a GET, 200 for a POST), and counts the requests."""

    def __init__(self, delay: float, body: bytes = b"[]"):
        self.delay, self.body = delay, body
        self.requests: list[str] = []

    async def __aenter__(self):
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handler)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        await self._runner.cleanup()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    async def _handler(self, request):
        self.requests.append(request.path_qs)
        await asyncio.sleep(self.delay)
        return web.Response(body=self.body, content_type="application/json")


class TestErrorsAreLoggedByType(unittest.IsolatedAsyncioTestCase):
    """A log line about a failed call names the error's type, never its text: aiohttp's
    and websockets' messages quote what the server sent (a header, a close reason)."""

    async def asyncSetUp(self):
        self.rh = _rh()

    async def asyncTearDown(self):
        await self.rh.close()

    def _assert_typed(self, logs, type_name: str):
        text = _records_text(logs)
        self.assertNotIn(SERVER_TEXT, text)
        self.assertIn(type_name, text)

    async def test_post_data(self):
        data = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )
        with aioresponses() as mocked:
            mocked.post(
                f"http://ha.invalid:8123/api/states/{SENSOR}",
                exception=aiohttp.ClientPayloadError(SERVER_TEXT),
                repeat=True,
            )
            with self.assertLogs(logger, level="ERROR") as logs:
                response, _ = await self.rh.post_data(
                    data, 0, SENSOR, "power", "W", "Load", "power"
                )
        self.assertFalse(response.ok)
        self._assert_typed(logs, "ClientPayloadError")

    async def test_post_scalar_sensor(self):
        with aioresponses() as mocked:
            mocked.post(
                f"http://ha.invalid:8123/api/states/{SENSOR}",
                exception=aiohttp.ClientPayloadError(SERVER_TEXT),
            )
            with self.assertLogs(logger, level="ERROR") as logs:
                posted = await self.rh.post_scalar_sensor(SENSOR, 1.0, {})
        self.assertFalse(posted)
        self._assert_typed(logs, "ClientPayloadError")

    async def test_history_network_and_unexpected_errors(self):
        url = "http://ha.invalid:8123/history"
        for error in (aiohttp.ClientPayloadError(SERVER_TEXT), RuntimeError(SERVER_TEXT)):
            with self.subTest(type(error).__name__), aioresponses() as mocked:
                mocked.get(url, exception=error, repeat=True)
                with self.assertLogs(logger, level="ERROR") as logs:
                    ok = await self.rh.get_data(_a_past_day(), [SENSOR], test_url=url)
                self.assertFalse(ok)
                self._assert_typed(logs, type(error).__name__)

    async def test_live_state(self):
        url = f"http://ha.invalid:8123/api/states/{SENSOR}"
        for error in (aiohttp.ClientPayloadError(SERVER_TEXT), ValueError(SERVER_TEXT)):
            with self.subTest(type(error).__name__), aioresponses() as mocked:
                mocked.get(url, exception=error)
                async with aiohttp.ClientSession() as session:
                    with self.assertLogs(logger, level="ERROR") as logs:
                        live = await self.rh._fetch_live_state(session, SENSOR, {})
                self.assertIsNone(live)
                self._assert_typed(logs, type(error).__name__)

    async def test_websocket_connection_error(self):
        rh = _rh(use_websocket=True)
        try:
            with (
                patch(
                    "emhass.retrieve_hass.get_websocket_client",
                    new=AsyncMock(side_effect=RuntimeError(SERVER_TEXT)),
                ),
                self.assertLogs(logger, level="ERROR") as logs,
            ):
                ok = await rh.get_data_websocket(_a_past_day(), [SENSOR])
        finally:
            await rh.close()
        self.assertFalse(ok)
        self._assert_typed(logs, "RuntimeError")

    async def test_websocket_reconnection_failed(self):
        client = AsyncWebSocketClient("http://127.0.0.1:9", TOKEN, logger=logger)
        client._cleanup = AsyncMock()
        client._connect = AsyncMock(side_effect=RuntimeError(SERVER_TEXT))
        with (
            patch("emhass.websocket_client.asyncio.sleep", new=AsyncMock()),
            self.assertLogs(logger, level="ERROR") as logs,
            self.assertRaises(RuntimeError),
        ):
            await client.reconnect()
        self._assert_typed(logs, "RuntimeError")
        self.assertIn("Reconnection failed", _records_text(logs))

    async def test_connection_manager_reconnect_failed(self):
        client = MagicMock()
        client.reconnect = AsyncMock(side_effect=RuntimeError(SERVER_TEXT))
        with self.assertLogs(logger, level="ERROR") as logs, self.assertRaises(RuntimeError):
            await connection_manager._reconnect_client(client, logger)
        self._assert_typed(logs, "RuntimeError")
        self.assertIn("WebSocket reconnect failed", _records_text(logs))

    def test_statistics_resample_error(self):
        start = pd.Timestamp("2026-01-10", tz="UTC")
        stats = {
            SENSOR: [
                {"start": _ms(start + pd.Timedelta(minutes=30 * i)), "mean": 1.0} for i in range(3)
            ]
        }
        with (
            patch.object(pd.DataFrame, "resample", side_effect=ValueError(SERVER_TEXT)),
            self.assertLogs(logger, level="WARNING") as logs,
        ):
            self.rh._convert_statistics_to_dataframe(stats, [SENSOR])
        self._assert_typed(logs, "ValueError")

    def test_participant_state_that_is_not_a_number(self):
        response = MagicMock()
        response.__enter__.return_value = io.BytesIO(orjson.dumps({"state": SERVER_TEXT}))
        conf = {
            "sensor_battery_state_of_charge": "sensor.soc",
            "hass_url": "http://ha.invalid:8123/",
            "long_lived_token": TOKEN,
        }
        with (
            patch("urllib.request.OpenerDirector.open", return_value=response),
            self.assertLogs(logger, level="WARNING") as logs,
        ):
            self.assertIsNone(participant_api.soc_now(conf, logger))
        self._assert_typed(logs, "ValueError")


class TestRestTimeouts(unittest.IsolatedAsyncioTestCase):
    """A history reply may be silent for the whole call; a timeout has a fixed text
    naming the limits; the Supervisor's /config timing out does not stop the start-up."""

    def test_the_limits(self):
        history = connection_manager.HASS_HISTORY_TIMEOUT
        other = connection_manager.HASS_TIMEOUT
        self.assertEqual((history.total, history.sock_connect, history.sock_read), (120, 10, 120))
        self.assertEqual((other.total, other.sock_connect, other.sock_read), (60, 10, 30))

    async def test_a_slow_first_byte_of_history_is_waited_for(self):
        # Scaled down: a reply silent for 0.6 s within a call of 1 s is read
        day = _a_past_day()[0]
        body = orjson.dumps(_history_rows([("1", day), ("2", day + pd.Timedelta(hours=1))]))
        timeout = aiohttp.ClientTimeout(total=1.0, sock_connect=1.0, sock_read=1.0)
        async with _SlowHomeAssistant(0.6, body) as ha:
            rh = _rh(ha.url)
            try:
                with patch("emhass.retrieve_hass.HASS_HISTORY_TIMEOUT", timeout):
                    ok = await asyncio.wait_for(
                        rh.get_data(pd.DatetimeIndex([day]), [SENSOR], test_url=ha.url + "h"),
                        CASE_TIMEOUT,
                    )
            finally:
                await rh.close()
        self.assertTrue(ok)

    async def test_a_history_timeout_has_its_own_text(self):
        timeout = aiohttp.ClientTimeout(total=0.4, sock_connect=0.3, sock_read=0.2)
        async with _SlowHomeAssistant(3.0) as ha:
            rh = _rh(ha.url)
            try:
                with (
                    patch("emhass.retrieve_hass.HASS_HISTORY_TIMEOUT", timeout),
                    self.assertLogs(logger, level="ERROR") as logs,
                ):
                    ok = await asyncio.wait_for(
                        rh.get_data(_a_past_day(), [SENSOR], test_url=ha.url + "h"), CASE_TIMEOUT
                    )
            finally:
                await rh.close()
        self.assertFalse(ok)
        text = _records_text(logs)
        self.assertIn("Home Assistant did not answer the history request for", text)
        # The history's own limits (HASS_HISTORY_TIMEOUT), not the other calls'
        self.assertIn("at most 0 s for the call, 0 s to connect and 0 s between", text)
        self.assertNotIn("Network error", text)
        self.assertNotIn("If using addon", text)

    async def test_config_live_state_and_post_timeouts_have_the_text(self):
        rh = _rh()
        base = "http://ha.invalid:8123/"
        data = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )

        async def live():
            async with aiohttp.ClientSession() as session:
                return await rh._fetch_live_state(session, SENSOR, {})

        async def post():
            response, _ = await rh.post_data(data, 0, SENSOR, "power", "W", "Load", "power")
            return response.ok

        calls = {
            "the configuration request": rh.get_ha_config,
            f"the live state request for {SENSOR}": live,
            f"the post to {SENSOR}": post,
            "scalar post": lambda: rh.post_scalar_sensor(SENSOR, 1.0, {}),
        }
        try:
            for what, call in calls.items():
                with self.subTest(what), aioresponses() as mocked:
                    mocked.get(f"{base}api/config", exception=TimeoutError())
                    mocked.get(f"{base}api/states/{SENSOR}", exception=TimeoutError())
                    mocked.post(f"{base}api/states/{SENSOR}", exception=TimeoutError())
                    with self.assertLogs(logger, level="ERROR") as logs:
                        self.assertFalse(await call())
                    text = _records_text(logs)
                    name = f"the post to {SENSOR}" if what == "scalar post" else what
                    self.assertIn(f"Home Assistant did not answer {name} in time, so it", text)
                    self.assertIn("60 s for the call, 10 s to connect and 30 s between", text)
                    self.assertNotIn("TimeoutError", text)
        finally:
            await rh.close()

    async def test_all_history_requests_together_have_a_limit(self):
        from emhass import retrieve_hass

        self.assertEqual(retrieve_hass._HISTORY_TOTAL_TIMEOUT, 600.0)
        async with _SlowHomeAssistant(5.0) as ha:
            rh = _rh(ha.url)
            try:
                started = time.monotonic()
                with (
                    patch("emhass.retrieve_hass._HISTORY_TOTAL_TIMEOUT", 0.5),
                    patch("emhass.retrieve_hass._HISTORY_TOTAL_PER_8", 0.1),
                    self.assertLogs(logger, level="ERROR") as logs,
                ):
                    ok = await asyncio.wait_for(
                        rh.get_data(_a_past_day(), [SENSOR, "sensor.b"], test_url=ha.url + "h"),
                        CASE_TIMEOUT,
                    )
                elapsed = time.monotonic() - started
            finally:
                await rh.close()
        self.assertFalse(ok)
        self.assertLess(elapsed, 4.0)
        self.assertIn("at most 0 s for all 2 of them", _records_text(logs))

    @patch.dict(os.environ, {"SUPERVISOR_TOKEN": "sv-token"})
    async def test_the_supervisor_config_failing_at_start_up_is_not_fatal(self):
        for error in (TimeoutError(), aiohttp.ClientConnectionError(SERVER_TEXT)):
            with self.subTest(type(error).__name__), tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "options.json"
                path.write_bytes(orjson.dumps({"hass_url": "", "long_lived_token": "own"}))
                conf = dict(emhass_conf)
                conf["data_path"] = pathlib.Path(tmp)
                with aioresponses() as mocked, self.assertLogs(logger, level="WARNING") as logs:
                    mocked.get("http://supervisor/core/api/config", exception=error, repeat=True)
                    _, secrets = await utils.build_secrets(
                        conf, logger, options_path=str(path), secrets_path=""
                    )
                self.assertEqual(secrets["hass_url"], "http://supervisor/core/api")
                text = _records_text(logs)
                self.assertIn(type(error).__name__, text)
                self.assertNotIn(SERVER_TEXT, text)


LOCATION_KEYS = ("time_zone", "Latitude", "Longitude", "Altitude")


class TestSupervisorConfigShapes(unittest.IsolatedAsyncioTestCase):
    """A Supervisor /config that is not an object with a time zone and a location
    is not used, instead of a KeyError or TypeError at start-up."""

    @patch.dict(os.environ, {"SUPERVISOR_TOKEN": "sv-token"})
    async def test_unusable_shapes(self):
        good = {
            "time_zone": "Pacific/Kiritimati",
            "latitude": 1.0,
            "longitude": 2.0,
            "elevation": 3,
        }
        cases = {
            "a list": [1],
            "a text": "Pacific/Kiritimati",
            "an empty object": {},
            "no elevation": {k: v for k, v in good.items() if k != "elevation"},
            "a time zone that is not text": {**good, "time_zone": ["Pacific/Kiritimati"]},
            "a latitude that is text": {**good, "latitude": "1.0"},
            "a longitude that is true": {**good, "longitude": True},
        }
        whole = {"time_zone": "Pacific/Kiritimati", "latitude": 1, "longitude": -2, "elevation": 3}
        found = {}
        for name, payload in {**cases, "usable": good, "whole numbers": whole}.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                path = pathlib.Path(tmp) / "options.json"
                path.write_bytes(orjson.dumps({"hass_url": "", "long_lived_token": "own"}))
                conf = dict(emhass_conf)
                conf["data_path"] = pathlib.Path(tmp)
                with aioresponses() as mocked:
                    mocked.get(
                        "http://supervisor/core/api/config",
                        body=orjson.dumps(payload),
                        repeat=True,
                    )
                    _, secrets = await utils.build_secrets(
                        conf, logger, options_path=str(path), secrets_path=""
                    )
                found[name] = {k: secrets.get(k) for k in LOCATION_KEYS}
                if name == "usable":
                    self.assertEqual(secrets["time_zone"], "Pacific/Kiritimati")
                    self.assertEqual(secrets["Altitude"], 3)
                elif name == "whole numbers":
                    # JSON integers are a location too
                    self.assertEqual(
                        found[name],
                        {
                            "time_zone": "Pacific/Kiritimati",
                            "Latitude": 1,
                            "Longitude": -2,
                            "Altitude": 3,
                        },
                    )
                else:
                    self.assertNotEqual(secrets.get("time_zone"), "Pacific/Kiritimati")
        # An unusable reply leaves every location value at the fallback (an empty
        # object's), so a time zone of another type is not stored either
        for name in cases:
            with self.subTest(fallback=name):
                self.assertEqual(found[name], found["an empty object"])
                self.assertIsInstance(found[name]["time_zone"], str)


class TestPublishDeadline(unittest.IsolatedAsyncioTestCase):
    """All posts of one publish together have a limit; a silent Home Assistant cannot
    hold a publish for one post timeout per entity."""

    def test_the_limit(self):
        from emhass import retrieve_hass

        self.assertEqual(retrieve_hass._PUBLISH_TOTAL_TIMEOUT, 300.0)

    def test_the_budget_is_printed_as_it_is(self):
        from emhass import retrieve_hass

        for budget, shown in ((2.5, "2.5 s"), (300.0, "300 s"), (0.4, "0.4 s")):
            with self.subTest(budget=budget):
                with self.assertLogs(logger, level="WARNING") as logs:
                    with retrieve_hass.publishing(logger, budget) as publish:
                        publish.not_posted = 3
                self.assertIn(f"took longer than {shown} in all for this publish", logs.output[0])

    async def test_posts_after_the_limit_are_not_sent(self):
        from emhass import retrieve_hass

        data = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )
        async with _SlowHomeAssistant(2.0) as ha:
            rh = _rh(ha.url)
            try:
                started = time.monotonic()
                with (
                    patch("emhass.retrieve_hass._MIN_POST_TIME", 0.1),
                    self.assertLogs(logger, level="WARNING") as logs,
                ):
                    with retrieve_hass.publishing(logger, 0.4) as publish:
                        for n in range(5):
                            response, _ = await rh.post_data(
                                data, 0, f"sensor.p{n}", "power", "W", "Load", "power"
                            )
                            self.assertFalse(response.ok)
                        self.assertFalse(await rh.post_scalar_sensor("sensor.q", 1.0, {}))
                elapsed = time.monotonic() - started
                self.assertIs(rh._post_timeout(), connection_manager.HASS_TIMEOUT)
            finally:
                await rh.close()
        # The first post used the 0.4 s; none of the others was sent
        self.assertEqual(len(ha.requests), 1)
        self.assertLess(elapsed, 2.0)
        self.assertEqual(publish.not_posted, 6)
        text = _records_text(logs)
        # One warning with the count, and no line per entity or for the cut post
        self.assertEqual(text.count("took longer than 0.4 s in all for this publish"), 1)
        self.assertIn("so 6 entities were not posted or not confirmed. They are not retried", text)
        self.assertNotIn("Failed to post", text)
        self.assertNotIn("did not answer", text)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelname, "WARNING")

    def test_a_post_gets_what_is_left(self):
        from emhass import retrieve_hass

        rh = _rh()
        self.assertIs(rh._post_timeout(), connection_manager.HASS_TIMEOUT)
        with retrieve_hass.publishing(logger, 500.0):
            self.assertIs(rh._post_timeout(), connection_manager.HASS_TIMEOUT)
        with retrieve_hass.publishing(logger, 5.0):
            timeout = rh._post_timeout()
        self.assertLessEqual(timeout.total, 5.0)
        self.assertGreater(timeout.total, 4.0)
        self.assertEqual((timeout.sock_connect, timeout.sock_read), (10, 30))

    async def test_a_cut_post_that_times_out_on_its_own_read_gap_is_its_own_failure(self):
        """A post whose timeout was cut to what is left of the publish, but which ran out on
        its own read gap with time left, is a post timeout (logged), not the publish's."""
        from emhass import retrieve_hass

        data = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )
        own = aiohttp.ClientTimeout(total=3.0, sock_connect=1.0, sock_read=0.3)
        async with _SlowHomeAssistant(1.0) as ha:
            rh = _rh(ha.url)
            try:
                with (
                    patch("emhass.retrieve_hass.HASS_TIMEOUT", own),
                    self.assertLogs(logger, level="WARNING") as logs,
                ):
                    with retrieve_hass.publishing(logger, 2.5) as publish:
                        # 2.5 s left: the post's total is cut to 2.5 s, its read gap is 0.3 s
                        self.assertEqual(rh._post_timeout().sock_read, 0.3)
                        response, _ = await rh.post_data(
                            data, 0, "sensor.p0", "power", "W", "Load", "power"
                        )
            finally:
                await rh.close()
        self.assertFalse(response.ok)
        self.assertEqual(publish.not_posted, 0)
        text = _records_text(logs)
        self.assertIn("did not answer the post to sensor.p0 in time", text)
        self.assertIn("Failed to post data to sensor.p0", text)
        self.assertNotIn("in all for this publish", text)

    def test_no_post_is_started_with_less_than_1_s_left(self):
        from emhass import retrieve_hass

        self.assertEqual(retrieve_hass._MIN_POST_TIME, 1.0)
        rh = _rh()
        with retrieve_hass.publishing(logger, 1.2) as publish:
            self.assertIsNotNone(rh._post_timeout())
            with patch("emhass.retrieve_hass.time.monotonic", return_value=publish.deadline - 0.99):
                self.assertIsNone(rh._post_timeout())
            with patch("emhass.retrieve_hass.time.monotonic", return_value=publish.deadline - 1.0):
                self.assertEqual(rh._post_timeout().total, 1.0)
        self.assertEqual(publish.not_posted, 1)

    async def test_publish_data_is_one_publish(self):
        from emhass import command_line, retrieve_hass

        rh = _rh()
        seen = []

        async def body(*args, **kwargs):
            seen.append(retrieve_hass._publish_in_progress.get())
            raise RuntimeError("stop")

        try:
            with patch.object(command_line, "_publish_data", side_effect=body):
                with self.assertRaises(RuntimeError):
                    await command_line.publish_data({"rh": rh}, logger)
        finally:
            await rh.close()
        self.assertIsNotNone(seen[0])
        self.assertIsNone(retrieve_hass._publish_in_progress.get())


class _DripServer:
    """A raw HTTP server on 127.0.0.1 (a thread) that sends its headers, then its body
    one byte every ``gap`` seconds."""

    def __init__(self, body: bytes, gap: float, drip_headers: bool = False):
        import http.server
        import threading

        outer = self
        outer.body, outer.gap, outer.stop = body, gap, threading.Event()
        outer.drip_headers = drip_headers

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if outer.drip_headers:
                    # The status line and headers a byte at a time: never a socket timeout
                    head = b"HTTP/1.1 200 OK\r\n" + b"X-Pad: " + b"a" * 200 + b"\r\n"
                    for byte in head:
                        if outer.stop.wait(outer.gap):
                            return
                        try:
                            self.wfile.write(bytes([byte]))
                            self.wfile.flush()
                        except OSError:
                            return
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(outer.body)))
                self.end_headers()
                for byte in outer.body:
                    if outer.stop.wait(outer.gap):
                        return
                    try:
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                    except OSError:
                        return

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()


class TestParticipantStateBounds(unittest.TestCase):
    """soc_now reads one state within a total deadline and up to 1 MiB, its
    attributes may be of any shape, and the unit Home Assistant sent is not logged."""

    CONF = {"sensor_battery_state_of_charge": "sensor.soc", "long_lived_token": TOKEN}

    def _read(self, body: bytes):
        response = MagicMock()
        response.__enter__.return_value = io.BytesIO(body)
        conf = {**self.CONF, "hass_url": "http://ha.invalid:8123/"}
        with patch("urllib.request.OpenerDirector.open", return_value=response):
            return participant_api.soc_now(conf, logger)

    def test_a_dripping_reply_ends_at_the_deadline(self):
        self.assertEqual(participant_api._SOC_TIMEOUT, 10.0)
        server = _DripServer(b'{"state": "55", "attributes": {}}' + b" " * 100, 0.2)
        try:
            started = time.monotonic()
            with patch("emhass.participant_api._SOC_TIMEOUT", 1.0):
                got = participant_api.soc_now({**self.CONF, "hass_url": server.url}, logger)
            elapsed = time.monotonic() - started
        finally:
            server.close()
        self.assertIsNone(got)
        # 1 s, not one socket timeout per byte (about 27 s here)
        self.assertLess(elapsed, 3.0)

    def test_headers_sent_a_byte_at_a_time_end_at_the_deadline(self):
        server = _DripServer(b"", 0.1, drip_headers=True)
        try:
            started = time.monotonic()
            with patch("emhass.participant_api._SOC_TIMEOUT", 1.0):
                got = participant_api.soc_now({**self.CONF, "hass_url": server.url}, logger)
            elapsed = time.monotonic() - started
        finally:
            server.close()
        self.assertIsNone(got)
        self.assertLess(elapsed, 3.0)

    def test_exactly_1_mib_is_read_and_one_byte_more_is_not(self):
        head = b'{"state": "55", "attributes": {}, "pad": "'
        tail = b'"}'
        exact = head + b"A" * (2**20 - len(head) - len(tail)) + tail
        self.assertEqual(len(exact), 2**20)
        self.assertAlmostEqual(self._read(exact), 0.55)
        over = head + b"A" * (2**20 + 1 - len(head) - len(tail)) + tail
        self.assertIsNone(self._read(over))

    def test_attributes_of_any_shape(self):
        for attributes in ([1], "text", 5, None, {}):
            with self.subTest(attributes=attributes):
                body = orjson.dumps({"state": "55", "attributes": attributes})
                self.assertAlmostEqual(self._read(body), 0.55)

    def test_the_unit_is_not_logged(self):
        for unit in (MARKER, MARKER * 10_000, [MARKER], 5):
            with self.subTest(unit=str(unit)[:20]):
                body = orjson.dumps({"state": "55", "attributes": {"unit_of_measurement": unit}})
                with self.assertLogs(logger, level="WARNING") as logs:
                    self.assertIsNone(self._read(body))
                self.assertNotIn(MARKER, _records_text(logs))
        for unit in ("%", " % ", ""):
            with self.subTest(unit=unit):
                body = orjson.dumps({"state": "55", "attributes": {"unit_of_measurement": unit}})
                self.assertAlmostEqual(self._read(body), 0.55)


class _Chunks:
    """A response stand-in whose body comes in the given pieces; counts what was read."""

    def __init__(self, pieces):
        self.pieces = pieces
        self.read = 0
        self.content = self

    async def iter_chunked(self, size):
        for piece in self.pieces:
            self.read += len(piece)
            yield piece


class TestReadBounded(unittest.IsolatedAsyncioTestCase):
    """Exactly the limit is read; one byte more is not, and reading stops there."""

    async def test_exact_limit(self):
        limit = 2**20
        body = await connection_manager.read_bounded(_Chunks([b"a" * 2**16] * 16), limit)
        self.assertEqual(len(body), limit)
        self.assertIsNone(
            await connection_manager.read_bounded(_Chunks([b"a" * 2**16] * 16 + [b"b"]), limit)
        )

    async def test_reading_stops_at_the_limit(self):
        def long_body():
            # 16 times the limit: a read that does not stop fails here, not out of memory
            for _ in range(256):
                yield b"a" * 2**16

        source = _Chunks(long_body())
        self.assertIsNone(await connection_manager.read_bounded(source, 2**20))
        self.assertLessEqual(source.read, 2**20 + 2**16)


class TestRestHistoryRowFilters(unittest.IsolatedAsyncioTestCase):
    """REST history rows."""

    URL = "http://ha.invalid:8123/history"

    async def asyncSetUp(self):
        self.rh = _rh()

    async def asyncTearDown(self):
        await self.rh.close()

    async def _get(self, payload, day=None, **kwargs):
        day = _a_past_day()[0] if day is None else day
        with aioresponses() as mocked:
            mocked.get(self.URL, payload=payload, repeat=True)
            ok = await asyncio.wait_for(
                self.rh.get_data(pd.DatetimeIndex([day]), [SENSOR], test_url=self.URL, **kwargs),
                CASE_TIMEOUT,
            )
        return ok, day

    def test_the_history_is_asked_without_attributes(self):
        # Not a minimal response unless the caller asks:
        # with it Home Assistant may leave out rows that repeat the previous state.
        day = _a_past_day()[0]
        url = self.rh._build_history_url(day, SENSOR, "empty", False, False)
        self.assertTrue(url.endswith(f"?filter_entity_id={SENSOR}&no_attributes"))
        self.assertNotIn("minimal_response", url)
        url = self.rh._build_history_url(day, SENSOR, "empty", True, True)
        self.assertTrue(url.endswith("&no_attributes&minimal_response&significant_changes_only"))

    async def test_a_minimal_reply_reads_as_a_full_one(self):
        day = _a_past_day()[0]
        rows = [
            ("500", day),
            ("510", day + pd.Timedelta(hours=1)),
            ("520", day + pd.Timedelta(hours=2)),
        ]
        full = _history_rows(rows)
        minimal = [
            [full[0][0]]
            + [{"state": r["state"], "last_changed": r["last_changed"]} for r in full[0][1:-1]]
            + [full[0][-1]]
        ]
        ok, _ = await self._get(full, day)
        self.assertTrue(ok)
        expected = self.rh.df_final.copy()
        ok, _ = await self._get(minimal, day)
        self.assertTrue(ok)
        pd.testing.assert_frame_equal(self.rh.df_final, expected)

    async def test_rows_a_few_days_outside_the_day_are_left_out(self):
        day = _a_past_day()[0]
        rows = [
            ("500", day),
            ("520", day + pd.Timedelta(hours=6)),
            ("900", day + pd.Timedelta(days=1, hours=2)),
            ("901", day + pd.Timedelta(days=3)),
        ]
        with self.assertLogs(logger, level="WARNING") as logs:
            ok, _ = await self._get(_history_rows(rows), day)
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        self.assertLessEqual(frame.index.max(), day + pd.Timedelta(days=1, hours=1))
        self.assertNotIn(900.0, frame.tolist())
        self.assertIn("Left out 2 of 4 history rows", _records_text(logs))

    async def test_a_day_whose_rows_are_all_after_it_is_no_data(self):
        day = _a_past_day()[0]
        rows = [("1", day + pd.Timedelta(days=3)), ("2", day + pd.Timedelta(days=4))]
        ok, _ = await self._get(_history_rows(rows), day)
        self.assertFalse(ok)

    async def test_a_row_without_a_state_fails_cleanly(self):
        day = _a_past_day()[0]
        payload = _history_rows([("500", day), ("520", day + pd.Timedelta(hours=1))])
        del payload[0][1]["state"]
        with self.assertLogs(logger, level="ERROR") as logs:
            ok, _ = await self._get(payload, day)
        self.assertFalse(ok)
        self.assertIn("not in the shape EMHASS reads", _records_text(logs))

    async def test_empty_and_null_states_are_no_reading_not_text(self):
        day = _a_past_day()[0]
        for marker in ("", None):
            with self.subTest(marker=marker):
                rows = [
                    ("500", day),
                    (marker, day + pd.Timedelta(hours=1)),
                    ("520", day + pd.Timedelta(hours=2)),
                ]
                with self.assertLogs(logger, level="DEBUG") as logs:
                    ok, _ = await self._get(_history_rows(rows), day)
                self.assertTrue(ok)
                self.assertNotIn("are not numbers", _records_text(logs))
                self.assertTrue(pd.isna(self.rh.df_final.loc[day + pd.Timedelta(hours=1), SENSOR]))

    async def test_only_empty_or_null_states_do_not_fail_as_text(self):
        day = _a_past_day()[0]
        for marker in ("", None):
            with self.subTest(marker=marker):
                rows = [(marker, day), (marker, day + pd.Timedelta(hours=1))]
                with self.assertLogs(logger, level="DEBUG") as logs:
                    await self._get(_history_rows(rows), day)
                self.assertNotIn("None of the recorded states", _records_text(logs))

    async def test_states_that_are_lists_objects_or_long_texts_are_text(self):
        day = _a_past_day()[0]
        for state in ([1], {"a": 1}, "1" * 300):
            with self.subTest(state=str(state)[:10]):
                rows = [(state, day), (state, day + pd.Timedelta(hours=1))]
                with self.assertLogs(logger, level="ERROR") as logs:
                    ok, _ = await self._get(_history_rows(rows), day)
                self.assertFalse(ok)
                self.assertIn("None of the recorded states", _records_text(logs))

    async def test_a_state_of_255_characters_is_still_read(self):
        # Home Assistant stores up to 255 characters: a number padded to that length is a
        # reading, one character more is not a state
        day = _a_past_day()[0]
        for state, ok_expected in (("1".zfill(255), True), ("1".zfill(256), False)):
            with self.subTest(length=len(state)):
                rows = [(state, day), (state, day + pd.Timedelta(hours=1))]
                ok, _ = await self._get(_history_rows(rows), day)
                self.assertIs(bool(ok), ok_expected)
                if ok_expected:
                    self.assertEqual(float(self.rh.df_final[SENSOR].iloc[0]), 1.0)

    async def test_a_last_changed_longer_than_a_time_is_refused(self):
        day = _a_past_day()[0]
        padded = day.isoformat().ljust(80)
        with self.assertLogs(logger, level="ERROR") as logs:
            ok, _ = await self._get(_history_rows([("500", padded), ("520", day)]), day)
        self.assertFalse(ok)
        self.assertIn("not in the shape EMHASS reads", _records_text(logs))

    async def test_the_state_carried_from_within_the_margin_is_at_the_day_start(self):
        # An older Home Assistant dates the carried state at its own last_changed,
        # here 30 minutes before the day: it is the state at the day's start
        day = _a_past_day()[0]
        older = [("400", day - pd.Timedelta(minutes=30)), ("520", day + pd.Timedelta(hours=6))]
        newer = [("400", day), ("520", day + pd.Timedelta(hours=6))]
        ok, _ = await self._get(_history_rows(newer), day)
        self.assertTrue(ok)
        expected = self.rh.df_final.copy()
        ok, _ = await self._get(_history_rows(older), day)
        self.assertTrue(ok)
        pd.testing.assert_frame_equal(self.rh.df_final, expected)
        self.assertEqual(self.rh.df_final.loc[day, SENSOR], 400.0)

    async def test_rows_older_than_the_carried_state_are_left_out(self):
        # Only the newest row before the day is its start state; older ones (here two
        # days before, inside a margin of days) are not used
        day = _a_past_day()[0]
        rows = [
            ("300", day - pd.Timedelta(days=2)),
            ("400", day - pd.Timedelta(hours=3)),
            ("520", day + pd.Timedelta(hours=6)),
        ]
        with self.assertLogs(logger, level="WARNING") as logs:
            ok, _ = await self._get(_history_rows(rows), day)
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        self.assertEqual(frame.index.min(), day)
        self.assertEqual(frame.loc[day], 400.0)
        self.assertNotIn(300.0, frame.tolist())
        self.assertIn("Left out 1 of 3 history rows", _records_text(logs))

    async def test_the_re_stamped_row_is_not_a_reading(self):
        # It is moved first in the reply, where Home Assistant puts its carried state,
        # so record_staleness does not count it as a reading taken at the day's start
        day = _a_past_day()[0]
        rows = [
            ("520", day + pd.Timedelta(hours=6)),
            ("400", day - pd.Timedelta(hours=3)),
        ]
        ok, _ = await self._get(_history_rows(rows), day, record_staleness=True)
        self.assertTrue(ok)
        self.assertEqual(self.rh.df_final.loc[day, SENSOR], 400.0)
        self.assertEqual(int(self.rh.bucket_row_count[SENSOR].loc[day]), 0)

    async def test_offsets_that_differ_within_one_reply(self):
        day = _a_past_day()[0]
        rows = [
            ("500", day.isoformat()),
            ("510", (day + pd.Timedelta(hours=1)).tz_convert("Asia/Kolkata").isoformat()),
            ("520", (day + pd.Timedelta(hours=2)).tz_localize(None).isoformat()),
        ]
        ok, _ = await self._get(_history_rows(rows), day)
        self.assertTrue(ok)
        frame = self.rh.df_final[SENSOR]
        self.assertEqual(frame.loc[day + pd.Timedelta(hours=1)], 510.0)
        self.assertEqual(frame.loc[day + pd.Timedelta(hours=2)], 520.0)

    async def test_a_reply_is_kept_as_two_lists(self):
        # About 70 bytes a row on the wire; kept as two lists of texts, not a dict
        # per row (which cost about 7 to 9 times the body)
        day = _a_past_day()[0]
        n = 20_000
        rows = [
            {
                "state": str(100 + i % 50),
                "last_changed": (day + pd.Timedelta(seconds=4 * i)).isoformat(),
            }
            for i in range(n)
        ]
        body = orjson.dumps([rows])
        with aioresponses() as mocked:
            mocked.get(self.URL, body=body)
            async with aiohttp.ClientSession() as session:
                gc.collect()
                tracemalloc.start()
                try:
                    kept = await self.rh._fetch_history_data(
                        session, self.URL, {}, SENSOR, day, is_first_day=True
                    )
                    gc.collect()
                    retained, _ = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
        self.assertEqual(len(kept), n)
        self.assertEqual(kept.states[:2], ["100", "101"])
        # Two short texts and two list slots a row: under 200 bytes a row
        self.assertLess(retained / n, 200)


class TestStatisticsRowFilters(unittest.IsolatedAsyncioTestCase):
    """Statistics rows and the row cap."""

    NOW = pd.Timestamp("2026-01-10 12:00", tz="UTC")

    async def asyncSetUp(self):
        self.rh = _rh(use_websocket=True)

    async def asyncTearDown(self):
        await self.rh.close()

    async def _get(self, rows, days):
        import time_machine

        client = _FakeStatsClient({SENSOR: rows})
        with (
            time_machine.travel(self.NOW.to_pydatetime(), tick=False),
            patch("emhass.retrieve_hass.get_websocket_client", new=AsyncMock(return_value=client)),
        ):
            return await asyncio.wait_for(self.rh.get_data_websocket(days, [SENSOR]), CASE_TIMEOUT)

    def test_the_value_is_the_mean_else_the_sum_max_or_min(self):
        start = pd.Timestamp("2026-01-10", tz="UTC")
        step = pd.Timedelta(minutes=30)
        rows = [
            {"start": _ms(start), "mean": 1.0, "sum": 2.0, "max": 3.0, "min": 4.0},
            {"start": _ms(start + step), "sum": 2.0, "max": 3.0, "min": 4.0},
            {"start": _ms(start + 2 * step), "max": 3.0, "min": 4.0},
            {"start": _ms(start + 3 * step), "min": 4.0},
        ]
        frame = self.rh._convert_statistics_to_dataframe({SENSOR: rows}, [SENSOR])
        self.assertEqual(frame[SENSOR].tolist(), [1.0, 2.0, 3.0, 4.0])

    def test_float_and_text_starts(self):
        start = pd.Timestamp("2026-01-10", tz="UTC")
        rows = [
            {"start": float(_ms(start)), "mean": 1.0},
            {"start": (start + pd.Timedelta(minutes=30)).isoformat(), "mean": 2.0},
            # A time padded past any time's length is left out (it parses otherwise)
            {"start": (start + pd.Timedelta(hours=1)).isoformat().ljust(80), "mean": 9.0},
            {"start": _ms(start + pd.Timedelta(minutes=90)), "mean": 4.0},
        ]
        frame = self.rh._convert_statistics_to_dataframe({SENSOR: rows}, [SENSOR])
        self.assertEqual(frame.loc[start, SENSOR], 1.0)
        self.assertEqual(frame.loc[start + pd.Timedelta(minutes=30), SENSOR], 2.0)
        self.assertNotIn(9.0, frame[SENSOR].tolist())

    async def test_the_row_cap_is_exact(self):
        # One span from the day before NOW: [day - 1 h, NOW + 1 h] is 38 hours, 456
        # 5-minute periods, so at most 457 rows
        days = pd.DatetimeIndex([pd.Timestamp("2026-01-09", tz="UTC")])
        first = days[0] - pd.Timedelta(hours=1)
        rows = [
            {"start": _ms(first + pd.Timedelta(minutes=5 * i)), "mean": 1.0} for i in range(457)
        ]
        self.assertTrue(await self._get(rows, days))
        with self.assertLogs(logger, level="ERROR") as logs:
            self.assertFalse(await self._get(rows + rows[-1:], days))
        self.assertIn("(at most 457)", _records_text(logs))

    async def test_days_in_the_future_give_no_negative_cap(self):
        days = pd.DatetimeIndex([self.NOW.normalize() + pd.Timedelta(days=3)])
        rows = [{"start": _ms(days[0]), "mean": 1.0}] * 2
        with self.assertLogs(logger, level="ERROR") as logs:
            self.assertFalse(await self._get(rows, days))
        self.assertIn("(at most 1)", _records_text(logs))
        self.assertNotIn("at most -", _records_text(logs))

    async def test_rows_a_few_days_before_the_first_day_are_left_out(self):
        days = pd.DatetimeIndex([pd.Timestamp("2026-01-09", tz="UTC")])
        early = days[0] - pd.Timedelta(days=2)
        rows = [{"start": _ms(early), "mean": 9.0}]
        rows += [
            {"start": _ms(days[0] + pd.Timedelta(minutes=30 * i)), "mean": 1.0} for i in range(4)
        ]
        with self.assertLogs(logger, level="WARNING") as logs:
            self.assertTrue(await self._get(rows, days))
        self.assertGreaterEqual(self.rh.df_final.index.min(), days[0] - pd.Timedelta(hours=1))
        self.assertNotIn(9.0, self.rh.df_final[SENSOR].tolist())
        self.assertIn("Left out 1 of 5 statistics rows", _records_text(logs))


class TestMessageTooBigText(unittest.TestCase):
    def test_the_text_gives_the_limit_and_no_advice_about_days(self):
        from emhass import websocket_client

        text = websocket_client.MESSAGE_TOO_BIG
        self.assertIn("8 MiB", text)
        self.assertIn("fragments", text)
        self.assertNotIn("days", text)


# ---------------------------------------------------------------------------- history and publish limits


class _RecordingHomeAssistant:
    """An aiohttp server on 127.0.0.1 that records each request's path and headers and
    answers after ``delay`` seconds: a history, a state, a configuration or 201 for a
    post."""

    def __init__(self, delay: float = 0.0):
        self.delay = delay
        self.requests: list[tuple[str, str, dict]] = []

    async def __aenter__(self):
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handler)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.port = site._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc):
        await self._runner.cleanup()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def posted(self) -> list[str]:
        """The entity ids posted, in the order they arrived."""
        return [path.rsplit("/", 1)[-1] for method, path, _ in self.requests if method == "POST"]

    async def _handler(self, request):
        self.requests.append((request.method, request.path, dict(request.headers)))
        await request.read()
        if self.delay:
            await asyncio.sleep(self.delay)
        if request.method == "POST":
            return web.json_response({}, status=201)
        if "/history/period/" in request.path:
            day = _a_past_day()[0]
            return web.json_response(
                _history_rows([("1", day), ("2", day + pd.Timedelta(hours=1))])
            )
        if request.path.endswith("/config"):
            return web.json_response(
                {"time_zone": "UTC", "latitude": 1.0, "longitude": 2.0, "elevation": 3}
            )
        return web.json_response({"entity_id": SENSOR, "state": "1"})


def _publish_frame() -> pd.DataFrame:
    """A plan of six hours (30-minute steps, as _rh) with battery, grid, two deferrable
    loads, prices and status."""
    index = pd.date_range(pd.Timestamp.now(tz="UTC").floor("h"), periods=12, freq="30min")
    frame = pd.DataFrame(
        1.0,
        index=index,
        columns=["P_Load", "P_PV", "P_grid", "P_batt", "SOC_opt", "P_deferrable0", "P_deferrable1"],
    )
    frame["unit_load_cost"] = 0.3
    frame["unit_prod_price"] = 0.1
    frame["cost_fun_profit"] = 0.0
    frame["optim_status"] = "Optimal"
    return frame


def _publish_input(rh: RetrieveHass) -> dict:
    """input_data_dict for publish_data: the default params, battery and two loads."""
    from zoneinfo import ZoneInfo

    from tests.test_multi_inverter_publish import _params

    return {
        "rh": rh,
        "params": _params(),
        "optim_conf": {"number_of_deferrable_loads": 2, "set_use_battery": True},
        "plant_conf": {
            "number_of_inverters": 1,
            "inverter_is_hybrid": False,
            "compute_curtailment": False,
        },
        "retrieve_hass_conf": {"time_zone": ZoneInfo("UTC"), "method_ts_round": "nearest"},
    }


# The entities a default publish of _publish_frame posts, in the order it posts them
CONTROL = [
    "sensor.p_batt_forecast",
    "sensor.soc_batt_forecast",
    "sensor.p_grid_forecast",
    "sensor.p_deferrable0",
    "sensor.p_deferrable1",
]
COSTS = [
    "sensor.total_cost_fun_value",
    "sensor.unit_load_cost",
    "sensor.unit_prod_price",
]
OPTIM_STATUS = ["sensor.optim_status"]
FORECASTS = ["sensor.p_load_forecast", "sensor.p_pv_forecast"]


class TestHistoryRequestsAndPublishOrder(unittest.IsolatedAsyncioTestCase):
    """The history without minimal_response, a gzip history and uncompressed other
    REST replies, a 32 MiB history cap, the publish posting the control entities first
    and reporting what it did not post, the publish deadline per task, and the history
    total that grows with the number of requests."""

    @classmethod
    def setUpClass(cls):
        from tests.test_multi_inverter_publish import _params

        # Built here, outside the test's event loop (it runs one of its own); cached
        _params()

    def test_the_history_cap(self):
        self.assertEqual(connection_manager.MAX_HISTORY_REPLY_BYTES, 32 * 2**20)
        self.assertEqual(connection_manager.MAX_SMALL_REPLY_BYTES, 2**20)

    def test_the_packages_ask_for_an_aiohttp_that_decompresses_in_bounded_pieces(self):
        with open(root / "pyproject.toml", "rb") as file:
            dependencies = tomllib.load(file)["project"]["dependencies"]
        self.assertIn("aiohttp>=3.14.5", [d.replace(" ", "") for d in dependencies])
        meta = (root / "conda" / "meta.yaml").read_text(encoding="utf-8")
        self.assertRegex(meta, re.compile(r"^\s*- aiohttp >=3\.14\.5\s*$", re.MULTILINE))
        # The release numbers only: a pre-release such as 3.15.0a1 counts as 3.15.0
        release = re.match(r"(\d+)\.(\d+)\.(\d+)", aiohttp.__version__)
        self.assertIsNotNone(release, aiohttp.__version__)
        self.assertGreaterEqual(tuple(int(part) for part in release.groups()), (3, 14, 5))

    async def test_every_rest_call_but_the_history_asks_for_an_uncompressed_reply(self):
        data = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )
        async with _RecordingHomeAssistant() as ha:
            rh = _rh(ha.url)
            try:
                self.assertTrue(await rh.get_ha_config())
                self.assertTrue(await rh.get_data(_a_past_day(), [SENSOR]))
                response, _ = await rh.post_data(data, 0, SENSOR, "power", "W", "Load", "power")
                self.assertTrue(response.ok)
                self.assertTrue(await rh.post_scalar_sensor(SENSOR, 1.0, {}))
            finally:
                await rh.close()
        # The configuration, the history, the post and the scalar post
        self.assertEqual(len(ha.requests), 4, [path for _, path, _ in ha.requests])
        for method, path, headers in ha.requests:
            with self.subTest(method=method, path=path):
                if "/history/period/" in path:
                    # gzip only: with aiohttp's default list Home Assistant would pick deflate
                    self.assertEqual(headers.get("Accept-Encoding"), "gzip")
                else:
                    self.assertEqual(headers.get("Accept-Encoding"), "identity")

    async def test_the_hold_unchanged_tail_live_state_is_uncompressed_too(self):
        # The live-state check adds identity to the history request's headers
        async with _RecordingHomeAssistant() as ha:
            rh = _rh(ha.url)
            try:
                await rh.get_data(_a_past_day(), [SENSOR], hold_unchanged_tail=True)
            finally:
                await rh.close()
        states = [h for m, path, h in ha.requests if "/api/states/" in path]
        self.assertEqual(len(states), 1)
        self.assertEqual(states[0].get("Accept-Encoding"), "identity")

    @patch.dict(os.environ, {"SUPERVISOR_TOKEN": "sv-token"})
    async def test_the_supervisor_call_asks_for_an_uncompressed_reply(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "options.json"
            path.write_bytes(orjson.dumps({"hass_url": "", "long_lived_token": "own"}))
            conf = dict(emhass_conf)
            conf["data_path"] = pathlib.Path(tmp)
            with aioresponses() as mocked:
                mocked.get(
                    "http://supervisor/core/api/config",
                    payload={"time_zone": "UTC", "latitude": 1.0, "longitude": 2.0, "elevation": 3},
                    repeat=True,
                )
                await utils.build_secrets(conf, logger, options_path=str(path), secrets_path="")
                sent = [call.kwargs for calls in mocked.requests.values() for call in calls]
        self.assertTrue(sent)
        for kwargs in sent:
            self.assertEqual(kwargs["headers"].get("Accept-Encoding"), "identity")

    async def test_a_publish_posts_the_control_entities_first(self):
        from emhass import command_line

        async with _RecordingHomeAssistant() as ha:
            rh = _rh(ha.url)
            try:
                res = await command_line.publish_data(
                    _publish_input(rh), logger, opt_res_latest=_publish_frame()
                )
            finally:
                await rh.close()
        self.assertEqual(ha.posted(), CONTROL + COSTS + FORECASTS + OPTIM_STATUS)
        self.assertEqual(res.attrs["entities_not_posted"], 0)
        # The summary's columns, in the order of the groups
        self.assertEqual(
            list(res.columns),
            [
                "P_Load",
                "P_PV",
                "P_deferrable0",
                "P_deferrable1",
                "P_batt",
                "SOC_opt",
                "P_grid",
                "optim_status",
                "unit_load_cost",
                "unit_prod_price",
            ],
        )

    async def test_a_slow_home_assistant_loses_the_forecasts_not_the_control(self):
        from emhass import command_line

        # Posts of 0.3 s, none started with less than 0.8 s left (so none is cut): about
        # eight fit in 3 s (six on a loaded machine), the control entities and some of the
        # status and costs
        async with _RecordingHomeAssistant(delay=0.3) as ha:
            rh = _rh(ha.url)
            try:
                with (
                    patch("emhass.retrieve_hass._PUBLISH_TOTAL_TIMEOUT", 3.0),
                    patch("emhass.retrieve_hass._MIN_POST_TIME", 0.8),
                    self.assertLogs(logger, level="WARNING") as logs,
                ):
                    res = await command_line.publish_data(
                        _publish_input(rh), logger, opt_res_latest=_publish_frame()
                    )
            finally:
                await rh.close()
        posted = ha.posted()
        # In the publish order, whatever fitted (all the control entities on an idle
        # machine), and never a forecast
        self.assertGreater(len(posted), 0)
        self.assertEqual(posted, (CONTROL + COSTS)[: len(posted)])
        not_posted = len(CONTROL + COSTS + FORECASTS + OPTIM_STATUS) - len(posted)
        self.assertGreaterEqual(not_posted, len(FORECASTS + OPTIM_STATUS))
        # One more when the last post that reached the server was cut at the deadline
        self.assertIn(res.attrs["entities_not_posted"], (not_posted, not_posted + 1))
        not_posted = res.attrs["entities_not_posted"]
        lines = [r for r in logs.records if "in all for this publish" in r.getMessage()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0].levelname, "WARNING")
        self.assertIn(
            f"so {not_posted} entities were not posted or not confirmed", lines[0].getMessage()
        )

    async def test_the_publish_data_reply_gives_the_count(self):
        from emhass import web_server

        frame = _publish_frame().iloc[[0]]
        frame.attrs["entities_not_posted"] = 4
        for attrs, expected in (
            (4, "4 entities were not posted or not confirmed... "),
            (0, "executed... "),
        ):
            frame.attrs["entities_not_posted"] = attrs
            with (
                self.subTest(attrs=attrs),
                patch.object(web_server, "publish_data", AsyncMock(return_value=frame)),
            ):
                msg, status = await web_server._handle_action_dispatch(
                    "publish-data", {}, {}, {}, {}, logger
                )
            self.assertEqual(status, 200)
            self.assertIn(expected, msg)
        with patch.object(web_server, "publish_data", AsyncMock(return_value=None)):
            msg, status = await web_server._handle_action_dispatch(
                "publish-data", {}, {}, {}, {}, logger
            )
        self.assertEqual((msg, status), ("EMHASS >> Action publish-data executed... \n", 200))

    async def test_an_overlapping_publish_does_not_end_the_other_one(self):
        """Two publishes on one RetrieveHass in two tasks keep their own
        deadlines; one that begins and ends inside the other does not clear it."""
        from emhass import retrieve_hass

        data = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )
        # Posts of 0.2 s, none started with less than 0.5 s left: A fits at most four
        async with _RecordingHomeAssistant(delay=0.2) as ha:
            rh = _rh(ha.url)

            async def long_publish():
                with retrieve_hass.publishing(logger, 1.2) as publish:
                    for n in range(9):
                        await rh.post_data(data, 0, f"sensor.a{n}", "power", "W", "A", "power")
                return publish

            async def short_publish():
                await asyncio.sleep(0.4)
                with retrieve_hass.publishing(logger, 30.0) as publish:
                    await rh.post_data(data, 0, "sensor.b0", "power", "W", "B", "power")
                return publish

            try:
                with patch("emhass.retrieve_hass._MIN_POST_TIME", 0.5):
                    long_one, short_one = await asyncio.gather(long_publish(), short_publish())
            finally:
                await rh.close()
        sent_a = [e for e in ha.posted() if e.startswith("sensor.a")]
        self.assertLessEqual(len(sent_a), 4)
        self.assertEqual(long_one.not_posted, 9 - len(sent_a))
        self.assertIn("sensor.b0", ha.posted())
        # The counts show that A stopped at its own limit (no bound on the elapsed time: a
        # loaded machine can take any time for the posts that were sent)
        self.assertEqual(short_one.not_posted, 0)
        self.assertIsNone(retrieve_hass._publish_in_progress.get())

    async def test_a_nested_publish_keeps_the_outer_deadline(self):
        from emhass import retrieve_hass

        with retrieve_hass.publishing(logger, 2.0) as outer:
            with retrieve_hass.publishing(logger, 500.0) as inner:
                self.assertIs(inner, outer)
            self.assertIs(retrieve_hass._publish_in_progress.get(), outer)
        self.assertIsNone(retrieve_hass._publish_in_progress.get())

    async def _saved_entities(self, tmp: pathlib.Path, rh_url: str) -> tuple[dict, pathlib.Path]:
        """Entity files of _publish_frame saved as an optimization saves them."""
        from emhass import command_line

        conf = dict(emhass_conf)
        conf["data_path"] = tmp
        saver = _rh(rh_url)
        saver.emhass_conf = conf
        try:
            await command_line.publish_data(
                _publish_input(saver),
                logger,
                opt_res_latest=_publish_frame(),
                entity_save=True,
                dont_post=True,
            )
        finally:
            await saver.close()
        return conf, tmp / "entities"

    async def test_a_continual_round_is_one_publish_with_the_control_entities_first(self):
        """A continual_publish round has the publish deadline too, and posts the
        saved control entities first whatever the folder's order."""
        from emhass import command_line

        with tempfile.TemporaryDirectory() as tmp:
            async with _RecordingHomeAssistant(delay=0.25) as ha:
                conf, entities = await self._saved_entities(pathlib.Path(tmp), ha.url)
                rh = _rh(ha.url)
                rh.emhass_conf = conf
                input_data_dict = _publish_input(rh)
                real_listdir = os.listdir
                # The folder's order puts the forecasts first
                listing = sorted(real_listdir(entities), key=lambda n: "_forecast" not in n)
                listing = [n for n in listing if n.startswith(("sensor.p_load", "sensor.p_pv"))] + [
                    n for n in listing if not n.startswith(("sensor.p_load", "sensor.p_pv"))
                ]

                def listdir(path="."):
                    if pathlib.Path(path) == entities:
                        return list(listing)
                    return real_listdir(path)

                try:
                    # Posts of 0.2 s, none started with less than 0.5 s left: three fit
                    with (
                        patch("emhass.command_line.os.listdir", side_effect=listdir),
                        patch("emhass.retrieve_hass._PUBLISH_TOTAL_TIMEOUT", 1.1),
                        patch("emhass.retrieve_hass._MIN_POST_TIME", 0.5),
                        self.assertLogs(logger, level="WARNING") as logs,
                    ):
                        await command_line._publish_and_update_freq(
                            input_data_dict, entities, logger, pd.Timedelta("30min")
                        )
                finally:
                    await rh.close()
        posted = ha.posted()
        self.assertGreater(len(posted), 0)
        self.assertLess(len(posted), len(CONTROL))
        # Control entities only (in the folder's order among themselves), no forecast
        self.assertLessEqual(set(posted), set(CONTROL))
        text = _records_text(logs)
        self.assertEqual(text.count("in all for this publish"), 1)
        self.assertIn(f"so {11 - len(posted)} entities were not posted or not confirmed", text)

    async def test_a_publish_prefix_publish_posts_control_first_and_keeps_the_folder_order(self):
        from emhass import command_line

        with tempfile.TemporaryDirectory() as tmp:
            async with _RecordingHomeAssistant() as ha:
                conf, entities = await self._saved_entities(pathlib.Path(tmp), ha.url)
                folder = [
                    name
                    for name in os.listdir(entities)
                    if name != "metadata.json" and not name.endswith(".tmp")
                ]
                rh = _rh(ha.url)
                rh.emhass_conf = conf
                input_data_dict = {**_publish_input(rh), "emhass_conf": conf}
                try:
                    res = await command_line._publish_from_saved_entities(
                        input_data_dict, logger, {"passed_data": {"publish_prefix": "all"}}
                    )
                finally:
                    await rh.close()
        posted = ha.posted()
        self.assertEqual(set(posted[: len(CONTROL)]), set(CONTROL))
        self.assertEqual(set(posted[len(CONTROL) :]), set(COSTS + FORECASTS + OPTIM_STATUS))
        # The returned frame keeps the folder's order
        self.assertEqual(list(res.columns), [name.replace(".json", "") for name in folder])
        self.assertNotEqual(list(res.columns), posted)

    async def test_saved_entities_are_ranked_from_metadata_in_the_platform_encoding(self):
        """post_data writes metadata.json in the platform's encoding (a currency sign is
        not UTF-8 on Windows); the order is read the way publish_json reads it."""
        import locale

        from emhass import command_line

        metadata = {
            "sensor.p_load_forecast": {"name": "P_Load", "type_var": "power"},
            "sensor.unit_load_cost": {
                "name": "unit_load_cost",
                "type_var": "unit_load_cost",
                "unit_of_measurement": "\u20ac/kWh",
            },
            "sensor.p_grid_forecast": {"name": "P_grid", "type_var": "power"},
            "lowest_time_step": 30,
        }
        files = [f"{name}.json" for name in metadata if name.startswith("sensor.")]
        encoding = locale.getpreferredencoding(False)
        try:
            "\u20ac".encode(encoding)
        except UnicodeEncodeError:
            encoding = "utf-8"
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            text = orjson.dumps(metadata, option=orjson.OPT_INDENT_2).decode()
            (folder / "metadata.json").write_text(text, encoding=encoding)
            ordered = await command_line._in_publish_order(files, folder)
        self.assertEqual(
            ordered,
            [
                "sensor.p_grid_forecast.json",
                "sensor.unit_load_cost.json",
                "sensor.p_load_forecast.json",
            ],
        )

    async def test_a_continual_round_beside_an_action_publish_keeps_its_deadline(self):
        """web_server hands the request's RetrieveHass to continual_publish and runs
        the action with it: a round and a publish_data overlap, each with its own limit."""
        from emhass import command_line

        with tempfile.TemporaryDirectory() as tmp:
            async with _RecordingHomeAssistant(delay=0.25) as ha:
                conf, entities = await self._saved_entities(pathlib.Path(tmp), ha.url)
                rh = _rh(ha.url)
                rh.emhass_conf = conf
                input_data_dict = _publish_input(rh)

                async def action():
                    # Begins after the round and ends before it
                    await asyncio.sleep(0.3)
                    return await command_line.publish_data(
                        input_data_dict, logger, opt_res_latest=_publish_frame()
                    )

                try:
                    with (
                        patch("emhass.retrieve_hass._PUBLISH_TOTAL_TIMEOUT", 1.4),
                        patch("emhass.retrieve_hass._MIN_POST_TIME", 0.5),
                        self.assertLogs(logger, level="WARNING") as logs,
                    ):
                        _, res = await asyncio.gather(
                            command_line._publish_and_update_freq(
                                input_data_dict, entities, logger, pd.Timedelta("30min")
                            ),
                            action(),
                        )
                finally:
                    await rh.close()
        total = len(CONTROL + COSTS + FORECASTS + OPTIM_STATUS)
        # Each stopped at its own 1.4 s: neither posted everything (the counts, not the
        # elapsed time, which a loaded machine stretches)
        self.assertGreater(res.attrs["entities_not_posted"], 0)
        self.assertLess(len(ha.posted()), 2 * total)
        # One warning for each of the two publishes
        self.assertEqual(_records_text(logs).count("in all for this publish"), 2)

    def test_the_history_total_grows_with_the_requests(self):
        from emhass import retrieve_hass

        total = retrieve_hass._history_total_timeout
        self.assertEqual(total(1), 600.0)
        self.assertEqual(total(160), 600.0)
        self.assertEqual(total(161), 630.0)
        self.assertEqual(total(730 * 2), 5490.0)
        self.assertEqual(total(1913), 7200.0)
        self.assertEqual(total(730 * 3), 7200.0)

    async def test_730_days_of_2_sensors_at_a_realistic_pace_fit(self):
        """1460 requests at 4 s each (eight at a time: about 730 s) failed the fixed
        600 s; the scaled limit (5490 s) lets them through. Scaled 1:50 here (a smaller
        scale is all loop overhead on a loaded machine)."""
        days = pd.date_range(end=_a_past_day()[0], periods=730, freq="D")
        scale = 0.02

        async def fetch(*args, **kwargs):
            await asyncio.sleep(4.0 * scale)
            return None

        rh = _rh()
        try:
            with (
                patch.object(rh, "_fetch_history_data", side_effect=fetch),
                patch("emhass.retrieve_hass._HISTORY_TOTAL_TIMEOUT", 600.0 * scale),
                patch("emhass.retrieve_hass._HISTORY_TOTAL_PER_8", 30.0 * scale),
                patch("emhass.retrieve_hass._HISTORY_TOTAL_MAX", 7200.0 * scale),
                self.assertLogs(logger, level="DEBUG") as logs,
            ):
                started = time.monotonic()
                await asyncio.wait_for(
                    rh.get_data(days, [SENSOR, "sensor.b"], test_url="http://ha.invalid/h"),
                    CASE_TIMEOUT * 3,
                )
                elapsed = time.monotonic() - started
        finally:
            await rh.close()
        # Every request was answered (no data in any): not stopped by the limit
        self.assertNotIn("did not answer all history requests", _records_text(logs))
        # Longer than a fixed 600 s limit (scaled: 3 s) would allow
        self.assertGreater(elapsed, 600.0 * scale)

    async def test_a_silent_home_assistant_is_still_stopped_at_the_cap(self):
        # Test constants: floor 0.3 s, 0.1 s per eight (2190 requests: 27.4 s), cap 2 s
        days = pd.date_range(end=_a_past_day()[0], periods=730, freq="D")

        async def fetch(*args, **kwargs):
            await asyncio.sleep(3600)

        rh = _rh()
        try:
            with (
                patch.object(rh, "_fetch_history_data", side_effect=fetch),
                patch("emhass.retrieve_hass._HISTORY_TOTAL_TIMEOUT", 0.3),
                patch("emhass.retrieve_hass._HISTORY_TOTAL_PER_8", 0.1),
                patch("emhass.retrieve_hass._HISTORY_TOTAL_MAX", 2.0),
                self.assertLogs(logger, level="ERROR") as logs,
            ):
                started = time.monotonic()
                ok = await asyncio.wait_for(
                    rh.get_data(days, [SENSOR, "a.b", "c.d"], test_url="http://ha.invalid/h"),
                    CASE_TIMEOUT * 2,
                )
                elapsed = time.monotonic() - started
        finally:
            await rh.close()
        self.assertFalse(ok)
        # The cap (2 s), not 274 x 0.1 s = 27 s: the limit used is in the text. Starting and
        # ending 2190 tasks can take longer than the cap itself on a loaded machine, so the
        # elapsed time is only checked from below.
        self.assertGreater(elapsed, 1.9)
        self.assertIn("at most 2 s for all 2190 of them", _records_text(logs))


class TestParticipantStateThreads(unittest.TestCase):
    """soc_now's reading thread ends after a timeout (its socket is shut), so
    repeated timeouts leave no thread behind."""

    @staticmethod
    def _soc_threads() -> int:
        import threading

        return sum(1 for t in threading.enumerate() if t.name == "emhass-soc-read")

    def test_repeated_timeouts_leave_no_thread(self):
        baseline = self._soc_threads()
        # Headers a byte every 0.1 s: never a socket timeout, about 22 s to the end
        server = _DripServer(b"", 0.1, drip_headers=True)
        conf = {**TestParticipantStateBounds.CONF, "hass_url": server.url}
        try:
            with patch("emhass.participant_api._SOC_TIMEOUT", 0.5):
                for _ in range(3):
                    self.assertIsNone(participant_api.soc_now(conf, logger))
            deadline = time.monotonic() + 3.0
            while self._soc_threads() > baseline and time.monotonic() < deadline:
                time.sleep(0.05)
            left = self._soc_threads()
        finally:
            server.close()
        self.assertEqual(left, baseline)


class TestParticipantStateOffTheLoop(unittest.IsolatedAsyncioTestCase):
    """The state of charge is read in a thread: the event loop goes on meanwhile."""

    async def test_build_session_reads_the_state_in_a_thread(self):
        import threading

        seen = []

        def soc_now(conf, log):
            seen.append(threading.current_thread() is threading.main_thread())
            return 0.5

        stop = RuntimeError("stop after the read")
        with (
            patch.object(participant_api, "soc_now", side_effect=soc_now),
            patch.object(participant_api, "set_input_data_dict", AsyncMock(side_effect=stop)),
        ):
            params = {
                "optim_conf": {"set_use_battery": True, "costfun": "profit"},
                "plant_conf": {"battery_target_state_of_charge": 0.5},
                "retrieve_hass_conf": {"optimization_time_step": 30},
                "passed_data": {},
            }
            window = MagicMock(step_minutes=30.0, slots=4)
            with (
                patch("emhass.optimization._coordinated_plant_problem", return_value=None),
                patch("emhass.coordinator.backend.unsupported", return_value=None),
                self.assertRaises(RuntimeError),
            ):
                await participant_api.build_session({}, params, window, logger)
        self.assertEqual(seen, [False])


if __name__ == "__main__":
    unittest.main()


def _full_publish_frame() -> pd.DataFrame:
    """_publish_frame with PV curtailment, a hybrid inverter and a thermal load (load 0)."""
    frame = _publish_frame()
    frame["P_PV_curtailment"] = 1.0
    frame["P_hybrid_inverter"] = 1.0
    frame["predicted_temp_heater0"] = 20.0
    frame["heating_demand_heater0"] = 1.0
    return frame


def _full_publish_input(rh: RetrieveHass) -> dict:
    """_publish_input with curtailment, a hybrid inverter, the deferrable loads' command
    states and load 0 a thermal load."""
    input_data_dict = _publish_input(rh)
    input_data_dict["optim_conf"].update(
        {
            "publish_deferrable_load_states": True,
            "nominal_power_of_deferrable_loads": [1000.0, 1000.0],
            "def_load_config": [{"thermal_config": {}}, {}],
        }
    )
    input_data_dict["plant_conf"].update({"inverter_is_hybrid": True, "compute_curtailment": True})
    return input_data_dict


# The entities a publish of _full_publish_frame posts, in the order it posts them, and the
# rank of each (the groups _publish_data posts one after the other)
FULL_CONTROL = [
    ("sensor.p_batt_forecast", 0),
    ("sensor.soc_batt_forecast", 0),
    ("sensor.p_grid_forecast", 1),
    ("sensor.p_pv_curtailment", 2),
    ("sensor.p_hybrid_inverter", 2),
    ("sensor.p_deferrable0", 3),
    ("sensor.p_deferrable1", 3),
    ("sensor.p_deferrable0_state", 4),
    ("sensor.p_deferrable1_state", 4),
    ("sensor.temp_predicted0", 5),
    ("sensor.heating_demand0", 5),
]
FULL_RANK = dict(
    FULL_CONTROL
    + [(name, 6) for name in COSTS]
    + [(name, 7) for name in FORECASTS]
    + [(name, 8) for name in OPTIM_STATUS]
)
FULL_ORDER = [name for name, _ in FULL_CONTROL] + COSTS + FORECASTS + OPTIM_STATUS
BATTERY_AND_GRID = {"sensor.p_batt_forecast", "sensor.soc_batt_forecast", "sensor.p_grid_forecast"}


async def _save_full_entities(tmp: pathlib.Path, rh_url: str) -> tuple[dict, pathlib.Path]:
    """Entity files of _full_publish_frame saved as an optimization saves them."""
    from emhass import command_line

    conf = dict(emhass_conf)
    conf["data_path"] = tmp
    saver = _rh(rh_url)
    saver.emhass_conf = conf
    try:
        await command_line.publish_data(
            _full_publish_input(saver),
            logger,
            opt_res_latest=_full_publish_frame(),
            entity_save=True,
            dont_post=True,
        )
    finally:
        await saver.close()
    return conf, tmp / "entities"


# A folder order with the forecasts first, then every entity in the reverse of the
# publish order
ADVERSE_FOLDER = [f"{name}.json" for name in FORECASTS + FULL_ORDER[::-1]]
ADVERSE_FOLDER = list(dict.fromkeys(ADVERSE_FOLDER)) + ["metadata.json"]


class TestSetpointsAndPublishOrder(unittest.IsolatedAsyncioTestCase):
    """The curtailment and hybrid inverter setpoints, the deferrable command
    states and the thermal loads in the publish order, the saved entities in the same
    order inside the control entities, the count's wording, metadata.json read on the
    metadata thread."""

    @classmethod
    def setUpClass(cls):
        from tests.test_multi_inverter_publish import _params

        # Built here, outside the test's event loop (it runs one of its own); cached
        _params()

    async def test_a_full_publish_posts_in_the_control_order(self):
        """The setpoints: battery, grid, curtailment and hybrid inverter,
        deferrable loads, their command states, thermal loads, then status and costs,
        then the forecasts."""
        from emhass import command_line

        async with _RecordingHomeAssistant() as ha:
            rh = _rh(ha.url)
            try:
                res = await command_line.publish_data(
                    _full_publish_input(rh), logger, opt_res_latest=_full_publish_frame()
                )
            finally:
                await rh.close()
        self.assertEqual(ha.posted(), FULL_ORDER)
        self.assertEqual(res.attrs["entities_not_posted"], 0)
        # The summary's columns, in the order of the groups
        self.assertEqual(
            list(res.columns),
            [
                "P_Load",
                "P_PV",
                "P_PV_curtailment",
                "P_hybrid_inverter",
                "P_deferrable0",
                "P_deferrable1",
                "predicted_temp_heater0",
                "heating_demand_heater0",
                "P_batt",
                "SOC_opt",
                "P_grid",
                "optim_status",
                "unit_load_cost",
                "unit_prod_price",
            ],
        )

    def test_the_rank_of_each_saved_name(self):
        from emhass import command_line

        rank = command_line._publish_rank
        cases = {
            ("P_batt", "batt"): 0,
            ("P_batt_1", "batt"): 0,
            ("SOC_opt", "SOC"): 0,
            ("SOC_opt_0", "SOC"): 0,
            ("P_grid", "power"): 1,
            ("P_PV_curtailment", "power"): 2,
            ("P_PV_curtailment_2", "power"): 2,
            ("P_hybrid_inverter", "power"): 2,
            ("P_hybrid_inverter_0", "power"): 2,
            ("P_deferrable0", "deferrable"): 3,
            ("P_deferrable11", "deferrable"): 3,
            ("P_deferrable0", "categorical"): 4,
            ("predicted_temp_heater0", "temperature"): 5,
            ("heating_demand_heater1", "energy"): 5,
            ("optim_status", "optim_status"): 8,
            ("cost_fun_profit", "cost_fun"): 6,
            ("unit_load_cost", "unit_load_cost"): 6,
            ("unit_prod_price", "unit_prod_price"): 6,
            ("P_Load", "power"): 7,
            ("P_PV", "power"): 7,
            ("P_PV_0", "power"): 7,
            ("P_PV_spill_0", "power"): 7,
        }
        for (name, type_var), expected in cases.items():
            with self.subTest(name=name, type_var=type_var):
                self.assertEqual(rank({"name": name, "type_var": type_var}), expected)
        for odd in (None, [], "P_batt", {}, {"name": 3}, {"type_var": "categorical"}):
            with self.subTest(odd=odd):
                self.assertEqual(rank(odd), 7)

    async def _saved_publish(self, path: str, ha, conf, entities, total=300.0, floor=1.0):
        """A continual round or a publish_prefix publish of the saved entities, the folder
        listed in ADVERSE_FOLDER's order. Returns the result (None for a round) and the
        logs."""
        from emhass import command_line

        rh = _rh(ha.url)
        rh.emhass_conf = conf
        input_data_dict = {**_full_publish_input(rh), "emhass_conf": conf}
        input_data_dict["params"]["passed_data"]["publish_prefix"] = "all"
        real_listdir = os.listdir
        self.assertEqual(sorted(real_listdir(entities)), sorted(ADVERSE_FOLDER))

        def listdir(where="."):
            if pathlib.Path(where) == entities:
                return list(ADVERSE_FOLDER)
            return real_listdir(where)

        res = None
        try:
            with (
                patch("emhass.command_line.os.listdir", side_effect=listdir),
                patch("emhass.retrieve_hass._PUBLISH_TOTAL_TIMEOUT", total),
                patch("emhass.retrieve_hass._MIN_POST_TIME", floor),
                self.assertLogs(logger, level="DEBUG") as logs,
            ):
                if path == "continual":
                    await command_line._publish_and_update_freq(
                        input_data_dict, entities, logger, pd.Timedelta("30min")
                    )
                else:
                    res = await command_line.publish_data(input_data_dict, logger)
        finally:
            await rh.close()
        return res, logs

    async def test_saved_entities_are_posted_in_the_publish_order(self):
        """A continual round and a publish_prefix publish post the
        saved entities rank by rank, as _publish_data does, whatever the folder's order
        (inside a rank, the folder's order)."""
        expected = sorted(
            [name.replace(".json", "") for name in ADVERSE_FOLDER if name != "metadata.json"],
            key=FULL_RANK.__getitem__,
        )
        for path in ("continual", "publish_prefix"):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(path=path):
                async with _RecordingHomeAssistant() as ha:
                    conf, entities = await _save_full_entities(pathlib.Path(tmp), ha.url)
                    res, _ = await self._saved_publish(path, ha, conf, entities)
                self.assertEqual(ha.posted(), expected)
                if res is not None:
                    self.assertEqual(res.attrs["entities_not_posted"], 0)

    async def test_a_short_budget_still_sends_battery_and_grid_from_saved_entities(self):
        """With every entity listed in the reverse of its publish order, a
        publish of saved entities that has time for a few posts sends battery and grid
        (in the folder's order they came after eight other control entities)."""
        for path in ("continual", "publish_prefix"):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(path=path):
                # Posts of 0.2 s, none started with less than 0.3 s left: about nine fit in
                # 1.9 s on an idle machine; three are needed
                async with _RecordingHomeAssistant(delay=0.2) as ha:
                    conf, entities = await _save_full_entities(pathlib.Path(tmp), ha.url)
                    res, logs = await self._saved_publish(
                        path, ha, conf, entities, total=1.9, floor=0.3
                    )
                posted = ha.posted()
                self.assertLess(len(posted), len(FULL_ORDER))
                self.assertLessEqual(BATTERY_AND_GRID, set(posted))
                self.assertLessEqual(set(posted[:3]), BATTERY_AND_GRID)
                ranks = [FULL_RANK[name] for name in posted]
                self.assertEqual(ranks, sorted(ranks))
                warnings = [r for r in logs.records if "in all for this publish" in r.getMessage()]
                self.assertEqual(len(warnings), 1)
                self.assertEqual(warnings[0].levelname, "WARNING")
                # One more when the last post that reached the server was cut at the deadline
                count = len(FULL_ORDER) - len(posted)
                self.assertTrue(
                    any(
                        f"so {n} entities were not posted or not confirmed"
                        in warnings[0].getMessage()
                        for n in (count, count + 1)
                    ),
                    warnings[0].getMessage(),
                )
                if res is not None:
                    self.assertIn(res.attrs["entities_not_posted"], (count, count + 1))

    async def test_metadata_is_read_on_the_metadata_thread(self):
        """The publish order, publish_json and the round's time step read
        metadata.json on retrieve_hass's metadata thread (post_data replaces the file
        there), and wait for it off the event loop."""
        from emhass import command_line

        with tempfile.TemporaryDirectory() as tmp:
            async with _RecordingHomeAssistant() as ha:
                conf, entities = await _save_full_entities(pathlib.Path(tmp), ha.url)
                rh = _rh(ha.url)
                rh.emhass_conf = conf
                input_data_dict = _full_publish_input(rh)
                files = [n for n in os.listdir(entities) if n != "metadata.json"]

                async def time_step_only():
                    # A round that posts nothing: only its read of the time step is left
                    with patch.object(
                        command_line, "_in_publish_order", AsyncMock(return_value=[])
                    ):
                        return await command_line._publish_and_update_freq(
                            input_data_dict, entities, logger, pd.Timedelta("60min")
                        )

                calls = {
                    "order": lambda: command_line._in_publish_order(files, entities),
                    "publish_json": lambda: command_line.publish_json(
                        "sensor.p_grid_forecast.json", input_data_dict, entities, logger
                    ),
                    "round": lambda: command_line._publish_and_update_freq(
                        input_data_dict, entities, logger, pd.Timedelta("60min")
                    ),
                    "time step": time_step_only,
                }
                try:
                    for name, call in calls.items():
                        with self.subTest(call=name):
                            before = len(ha.requests)
                            held = _HeldMetadataThread()
                            try:
                                task = asyncio.ensure_future(call())
                                started = time.monotonic()
                                await asyncio.sleep(0.2)
                                # Waiting for the metadata thread: nothing posted yet,
                                # and the loop ran on meanwhile (the sleep ended on time)
                                self.assertFalse(task.done())
                                self.assertEqual(len(ha.requests), before)
                                self.assertLess(time.monotonic() - started, 5.0)
                            finally:
                                held.release()
                            result = await asyncio.wait_for(task, CASE_TIMEOUT)
                            self.assertIsNot(result, False)
                            if name == "order":
                                self.assertEqual(len(result), len(files))
                            if name in ("round", "time step"):
                                # The time step read from metadata.json
                                self.assertEqual(result, pd.Timedelta("30min"))
                finally:
                    await rh.close()

    async def test_an_unusable_metadata_file_keeps_the_folder_order(self):
        from emhass import command_line

        files = ["sensor.p_load_forecast.json", "sensor.p_grid_forecast.json"]
        for name, content in (
            ("not JSON", b"{not json"),
            ("not text", b'{"a": "\xff\xfe\x81"}'),
            ("not an object", b"[1, 2]"),
        ):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(content=name):
                folder = pathlib.Path(tmp)
                (folder / "metadata.json").write_bytes(content)
                self.assertEqual(await command_line._in_publish_order(files, folder), files)
        with tempfile.TemporaryDirectory() as tmp:
            # No metadata.json at all
            self.assertEqual(await command_line._in_publish_order(files, pathlib.Path(tmp)), files)

    async def test_the_count_says_not_posted_or_not_confirmed(self):
        """A post still running at the deadline is counted (Home Assistant
        received it, but did not confirm it in time); the warning says so."""
        from emhass import retrieve_hass

        data = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )
        # One post that the server receives and answers after the publish's 0.6 s
        async with _RecordingHomeAssistant(delay=2.0) as ha:
            rh = _rh(ha.url)
            try:
                with (
                    patch("emhass.retrieve_hass._MIN_POST_TIME", 0.1),
                    self.assertLogs(logger, level="WARNING") as logs,
                ):
                    with retrieve_hass.publishing(logger, 0.6) as publish:
                        response, _ = await rh.post_data(
                            data, 0, "sensor.p0", "power", "W", "Load", "power"
                        )
            finally:
                await rh.close()
        self.assertFalse(response.ok)
        # Received by Home Assistant, counted as not confirmed
        self.assertEqual(ha.posted(), ["sensor.p0"])
        self.assertEqual(publish.not_posted, 1)
        text = _records_text(logs)
        self.assertEqual(text.count("in all for this publish"), 1)
        self.assertIn("so 1 entities were not posted or not confirmed. They are not", text)


def test_per_inverter_setpoints_go_with_the_control_entities():
    """Above one inverter the curtailment and hybrid inverter sensors, site totals and per
    inverter, are posted after the grid and before costs; the PV forecasts per
    inverter (and spill) with the forecasts. The summary keeps its column order."""
    from tests.test_multi_inverter_publish import THREE, THREE_COLUMNS, _run_publish

    posts, _, frame = _run_publish(THREE, [*THREE_COLUMNS, "P_PV_spill_1"])
    assert list(posts) == [
        "sensor.p_grid_forecast",
        "sensor.p_pv_curtailment",
        "sensor.p_hybrid_inverter",
        "sensor.p_hybrid_inverter_inverter0",
        "sensor.p_pv_curtailment_inverter1",
        "sensor.p_hybrid_inverter_inverter1",
        "sensor.p_pv_curtailment_inverter2",
        "sensor.p_hybrid_inverter_inverter2",
        "sensor.total_cost_fun_value",
        "sensor.unit_load_cost",
        "sensor.unit_prod_price",
        "sensor.p_load_forecast",
        "sensor.p_pv_forecast",
        "sensor.p_pv_forecast_inverter1",
        "sensor.p_pv_spill_inverter1",
        "sensor.p_pv_forecast_inverter2",
        "sensor.optim_status",
    ]
    assert list(frame.columns) == [
        "P_Load",
        "P_PV",
        "P_PV_curtailment",
        "P_hybrid_inverter",
        "P_hybrid_inverter_0",
        "P_PV_1",
        "P_PV_curtailment_1",
        "P_PV_spill_1",
        "P_hybrid_inverter_1",
        "P_PV_2",
        "P_PV_curtailment_2",
        "P_hybrid_inverter_2",
        "P_grid",
        "optim_status",
        "unit_load_cost",
        "unit_prod_price",
    ]


def _save_one_entity(data_path: pathlib.Path, entity_id: str) -> None:
    """post_data's entity save (no post) of one series, in an event loop of its own."""

    async def save():
        rh = _rh()
        rh.emhass_conf = dict(emhass_conf, data_path=data_path)
        series = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq="30min", tz="UTC")
        )
        series.name = "P_grid"
        try:
            await rh.post_data(
                series,
                0,
                entity_id,
                "power",
                "W",
                "Grid",
                "power",
                save_entities=True,
                dont_post=True,
            )
        finally:
            await rh.close()

    asyncio.run(save())


class _HeldMetadataThread:
    """Holds retrieve_hass's metadata thread from now until release(), as a slow
    metadata.json read or write would. At most CASE_TIMEOUT, so a test never hangs on it."""

    def __init__(self):
        from emhass import retrieve_hass

        self._release = threading.Event()
        started = threading.Event()

        def held():
            started.set()
            self._release.wait(CASE_TIMEOUT)

        self._future = retrieve_hass._metadata_executor().submit(held)
        if not started.wait(CASE_TIMEOUT):
            raise AssertionError("the metadata thread did not start the held call")

    def release(self):
        self._release.set()
        self._future.result(CASE_TIMEOUT)


class TestMetadataThreadAcrossLoops(unittest.TestCase):
    """The metadata thread is not bound to one event loop.
    Readers and post_data's writer on loops in different threads wait for it and all
    finish; a contended use on a later loop still works; a cancelled waiter's read is
    dropped and leaves the thread free."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_path = pathlib.Path(self.tmp.name)
        _save_one_entity(self.data_path, "sensor.first")
        self.entities = self.data_path / "entities"

    def _read(self):
        from emhass import command_line

        return command_line._read_saved_metadata(self.entities)

    def _contended_on_a_new_loop(self):
        """One contended read on a loop of its own; the loop runs on while it waits."""
        ticks = []

        async def run():
            task = asyncio.ensure_future(self._read())
            try:
                for _ in range(10):
                    await asyncio.sleep(0.02)
                    ticks.append(1)
                self.assertFalse(task.done())
            finally:
                held.release()
            return await asyncio.wait_for(task, CASE_TIMEOUT)

        held = _HeldMetadataThread()
        metadata = asyncio.run(run())
        self.assertEqual(len(ticks), 10)
        return metadata

    def test_two_loops_in_two_threads_then_a_third(self):
        results = {}

        def reader():
            results["reader"] = asyncio.run(self._read())

        def writer():
            _save_one_entity(self.data_path, "sensor.second")
            results["writer"] = True

        # A first contended use, on a loop of its own
        self.assertIn("sensor.first", self._contended_on_a_new_loop())
        threads = [threading.Thread(target=reader), threading.Thread(target=writer)]
        held = _HeldMetadataThread()
        try:
            for thread in threads:
                thread.start()
            time.sleep(0.3)
            # Both wait for the metadata thread
            self.assertTrue(all(thread.is_alive() for thread in threads))
            self.assertEqual(results, {})
        finally:
            held.release()
        for thread in threads:
            thread.join(CASE_TIMEOUT)
            self.assertFalse(thread.is_alive())
        self.assertIn("sensor.first", results["reader"])
        self.assertTrue(results["writer"])
        # A contended use on a third loop after the two
        metadata = self._contended_on_a_new_loop()
        self.assertEqual(set(metadata) - {"lowest_time_step"}, {"sensor.first", "sensor.second"})

    def test_a_cancelled_waiter_leaves_the_thread_free(self):
        from emhass import command_line

        reads = []
        read = command_line.retrieve_hass_read_metadata_text

        def counted(path, *args):
            reads.append(path)
            return read(path, *args)

        async def cancel_one():
            task = asyncio.ensure_future(self._read())
            try:
                await asyncio.sleep(0.2)
                self.assertFalse(task.done())
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
            finally:
                held.release()

        with patch.object(command_line, "retrieve_hass_read_metadata_text", counted):
            held = _HeldMetadataThread()
            asyncio.run(cancel_one())
            # The cancelled waiter's read never ran; the next one does
            self.assertEqual(reads, [])
            self.assertIn("sensor.first", asyncio.run(self._read()))
            self.assertEqual(len(reads), 1)
        self.assertIn("sensor.first", self._contended_on_a_new_loop())


class TestMissingMetadataFile(unittest.IsolatedAsyncioTestCase):
    """Without metadata.json, publish_json logs and returns False (so
    a publish of the saved entities falls back to the plan), and a round keeps its time
    step."""

    @classmethod
    def setUpClass(cls):
        from tests.test_multi_inverter_publish import _params

        # Built here, outside the test's event loop (it runs one of its own); cached
        _params()

    async def test_publish_json_and_the_round_without_metadata(self):
        from emhass import command_line

        with tempfile.TemporaryDirectory() as tmp:
            async with _RecordingHomeAssistant() as ha:
                conf, entities = await _save_full_entities(pathlib.Path(tmp), ha.url)
                os.remove(entities / "metadata.json")
                rh = _rh(ha.url)
                rh.emhass_conf = conf
                input_data_dict = _full_publish_input(rh)
                try:
                    with self.assertLogs(logger, "ERROR") as logs:
                        res = await command_line.publish_json(
                            "sensor.p_grid_forecast.json", input_data_dict, entities, logger
                        )
                    self.assertIs(res, False)
                    self.assertIn("unable to locate metadata.json", logs.output[0])
                    with self.assertLogs(logger, "ERROR"):
                        step = await command_line._publish_and_update_freq(
                            input_data_dict, entities, logger, pd.Timedelta("45min")
                        )
                    self.assertEqual(step, pd.Timedelta("45min"))
                finally:
                    await rh.close()
                self.assertEqual(ha.posted(), [])


class TestMissingSetpointColumns(unittest.IsolatedAsyncioTestCase):
    """A plan without the curtailment or the hybrid
    inverter column (made before the option was switched on) is logged and the rest is
    published, as for a missing battery or deferrable column."""

    @classmethod
    def setUpClass(cls):
        from tests.test_multi_inverter_publish import _params

        # Built here, outside the test's event loop (it runs one of its own); cached
        _params()

    async def test_the_rest_is_published(self):
        from emhass import command_line

        cases = {
            "P_PV_curtailment": "sensor.p_pv_curtailment",
            "P_hybrid_inverter": "sensor.p_hybrid_inverter",
        }
        for column, entity in cases.items():
            with self.subTest(column=column):
                async with _RecordingHomeAssistant() as ha:
                    rh = _rh(ha.url)
                    try:
                        with self.assertLogs(logger, "WARNING") as logs:
                            res = await command_line.publish_data(
                                _full_publish_input(rh),
                                logger,
                                opt_res_latest=_full_publish_frame().drop(columns=[column]),
                            )
                    finally:
                        await rh.close()
                self.assertEqual(ha.posted(), [name for name in FULL_ORDER if name != entity])
                self.assertTrue(
                    any(f"{column} is not in the saved plan" in line for line in logs.output)
                )
                self.assertNotIn(column, res.columns)
                self.assertEqual(res.attrs["entities_not_posted"], 0)


def _save_many(data_path: pathlib.Path, entity_ids: list[str], freq: str = "30min"):
    """post_data's entity save (no post) of one series per entity, all at once, as tasks
    on the running loop."""

    async def save(entity_id):
        rh = _rh()
        rh.freq = pd.Timedelta(freq)
        rh.emhass_conf = dict(emhass_conf, data_path=data_path)
        series = pd.Series(
            [1.0, 2.0], index=pd.date_range("2024-01-01", periods=2, freq=freq, tz="UTC")
        )
        series.name = "P_grid"
        try:
            await rh.post_data(
                series,
                0,
                entity_id,
                "power",
                "W",
                "Grid",
                "power",
                save_entities=True,
                dont_post=True,
            )
        finally:
            await rh.close()

    return [asyncio.ensure_future(save(entity_id)) for entity_id in entity_ids]


class _HeldMetadataCommit:
    """The next commit of metadata.json (save_metadata_entry's os.replace) waits until
    release() or ``hold`` seconds, as on a slow disk; later commits go through."""

    def __init__(self, hold: float):
        self.hold = hold
        self.holding = threading.Event()
        self._release = threading.Event()
        self._replace = os.replace
        self._done = False

    def replace(self, src, dst, *args, **kwargs):
        if not self._done and os.path.basename(dst) == "metadata.json":
            self._done = True
            self.holding.set()
            self._release.wait(self.hold)
        return self._replace(src, dst, *args, **kwargs)

    def release(self):
        self._release.set()


class TestMetadataThread(unittest.TestCase):
    """metadata.json is read and written on one thread of its own, so a
    write held on a slow disk, and every publish waiting behind it, holds that thread only:
    the default executor (asyncio.to_thread, used by the rest of EMHASS) stays free."""

    HOLD = 4.0

    @classmethod
    def setUpClass(cls):
        from tests.test_multi_inverter_publish import _params

        # Built here, outside the test's event loop (it runs one of its own); cached
        _params()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data_path = pathlib.Path(self.tmp.name)

    def test_a_held_write_leaves_the_default_executor_free(self):
        held = _HeldMetadataCommit(self.HOLD)
        waits = {}

        async def run():
            # A default executor of four threads, whatever the machine's core count: a
            # design that parks a waiting save on each default-executor thread uses it up
            executor = ThreadPoolExecutor(max_workers=4)
            asyncio.get_running_loop().set_default_executor(executor)
            first = _save_many(self.data_path, ["sensor.held"])
            self.assertTrue(await asyncio.to_thread(held.holding.wait, CASE_TIMEOUT))
            started = time.monotonic()
            waiting = _save_many(self.data_path, [f"sensor.w{n}" for n in range(200)])
            await asyncio.sleep(0.5)
            self.assertFalse(any(task.done() for task in first + waiting))
            # Unrelated work in the default executor while 201 saves wait
            before = time.monotonic()
            await asyncio.wait_for(asyncio.to_thread(lambda: None), CASE_TIMEOUT)
            waits["to_thread"] = time.monotonic() - before
            await asyncio.wait_for(asyncio.gather(*first, *waiting), CASE_TIMEOUT * 2)
            waits["all"] = time.monotonic() - started

        with patch("os.replace", held.replace):
            try:
                asyncio.run(run())
            finally:
                held.release()
        self.assertLess(waits["to_thread"], 0.5, waits)
        # All saves wait for the held one, then finish
        self.assertGreater(waits["all"], self.HOLD - 1.0, waits)
        metadata = orjson.loads((self.data_path / "entities" / "metadata.json").read_bytes())
        self.assertEqual(len(set(metadata) - {"lowest_time_step"}), 201)

    def test_a_publish_is_not_held_beyond_its_own_wait(self):
        """A publish that saves nothing posts within its own short time while a write is
        held and 200 saves wait; a round, which reads metadata.json, waits for the held
        write and the saves queued before it, nothing more."""
        from emhass import command_line, retrieve_hass

        held = _HeldMetadataCommit(self.HOLD)
        took = {}

        async def run():
            async with _RecordingHomeAssistant() as ha:
                conf, entities = await _save_full_entities(self.data_path, ha.url)
                rh = _rh(ha.url)
                rh.emhass_conf = conf
                try:
                    other = self.data_path / "other"
                    first = _save_many(other, ["sensor.held"])
                    self.assertTrue(await asyncio.to_thread(held.holding.wait, CASE_TIMEOUT))
                    waiting = _save_many(other, [f"sensor.w{n}" for n in range(200)])
                    await asyncio.sleep(0.2)
                    before = len(ha.requests)
                    started = time.monotonic()
                    with retrieve_hass.publishing(logger, 2.0) as publish:
                        res = await asyncio.wait_for(
                            command_line.publish_data(
                                _full_publish_input(rh),
                                logger,
                                opt_res_latest=_full_publish_frame(),
                            ),
                            CASE_TIMEOUT,
                        )
                    took["publish"] = time.monotonic() - started
                    self.assertEqual(publish.not_posted, 0)
                    self.assertEqual(res.attrs["entities_not_posted"], 0)
                    self.assertEqual(len(ha.requests) - before, len(FULL_ORDER))
                    # A round reads metadata.json: it waits for the held write only
                    started = time.monotonic()
                    step = await asyncio.wait_for(
                        command_line._publish_and_update_freq(
                            _full_publish_input(rh), entities, logger, pd.Timedelta("60min")
                        ),
                        CASE_TIMEOUT * 2,
                    )
                    took["round"] = time.monotonic() - started
                    took["first done"] = all(task.done() for task in first)
                    self.assertEqual(step, pd.Timedelta("30min"))
                    await asyncio.wait_for(asyncio.gather(*first, *waiting), CASE_TIMEOUT * 2)
                finally:
                    await rh.close()

        with patch("os.replace", held.replace):
            try:
                asyncio.run(run())
            finally:
                held.release()
        self.assertLess(took["publish"], 2.0, took)
        self.assertLess(took["round"], self.HOLD + 3.0, took)
        self.assertTrue(took["first done"], took)

    def test_reads_and_writes_run_on_the_metadata_thread_one_at_a_time(self):
        """Running either helper on the event loop, in the default executor or
        on more than one thread fails here."""
        from emhass import command_line, retrieve_hass

        threads, active, most = [], [0], [0]
        guard = threading.Lock()

        def watched(func):
            def run(*args):
                with guard:
                    threads.append(threading.current_thread().name)
                    active[0] += 1
                    most[0] = max(most[0], active[0])
                try:
                    time.sleep(0.005)
                    return func(*args)
                finally:
                    with guard:
                        active[0] -= 1

            return run

        loop_thread = {}

        async def run():
            loop_thread["name"] = threading.current_thread().name
            saves = _save_many(self.data_path, [f"sensor.s{n}" for n in range(30)])
            reads = [
                asyncio.ensure_future(
                    command_line._read_saved_metadata(self.data_path / "entities")
                )
                for _ in range(30)
            ]
            await asyncio.wait_for(
                asyncio.gather(*saves, *reads, return_exceptions=True), CASE_TIMEOUT
            )

        with (
            patch.object(
                retrieve_hass, "save_metadata_entry", watched(retrieve_hass.save_metadata_entry)
            ),
            patch.object(
                command_line,
                "retrieve_hass_read_metadata_text",
                watched(command_line.retrieve_hass_read_metadata_text),
            ),
        ):
            asyncio.run(run())
        self.assertEqual(len(threads), 60)
        self.assertNotIn(loop_thread["name"], threads)
        self.assertTrue(
            all(name.startswith(retrieve_hass.METADATA_THREAD_NAME) for name in threads), threads
        )
        self.assertEqual(len(set(threads)), 1)
        self.assertEqual(most[0], 1)

    def test_a_new_process_gets_a_new_metadata_thread(self):
        """After a fork the parent's thread does not exist: the executor is per process."""
        from emhass import retrieve_hass

        executor = retrieve_hass._metadata_executor()
        self.assertIs(retrieve_hass._metadata_executor(), executor)
        with patch("os.getpid", return_value=os.getpid() + 1):
            other = retrieve_hass._metadata_executor()
        self.assertIsNot(other, executor)
        other.shutdown()
        # Back in this process: a working executor again
        self.assertEqual(retrieve_hass._metadata_executor().submit(lambda: 7).result(5), 7)

    def test_loops_in_threads_and_the_interpreter_exit(self):
        """Saves and reads on several loops in turn and at once, then the interpreter
        exits at once with the metadata thread idle."""
        import subprocess
        import sys

        script = (
            "import asyncio, pathlib, sys, threading\n"
            "from emhass import command_line\n"
            "from tests.test_ha_reply_bounds import _save_many\n"
            "path = pathlib.Path(sys.argv[1])\n"
            "async def one(n):\n"
            "    await asyncio.gather(*_save_many(path, ['sensor.l%d' % n]))\n"
            "    return await command_line._read_saved_metadata(path / 'entities')\n"
            "asyncio.run(one(0))\n"
            "threads = [threading.Thread(target=asyncio.run, args=(one(n),)) for n in (1, 2)]\n"
            "[t.start() for t in threads]\n"
            "[t.join(60) for t in threads]\n"
            "print(sorted(asyncio.run(one(3))))\n"
        )
        started = time.monotonic()
        out = subprocess.run(
            [sys.executable, "-c", script, str(self.data_path)],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=str(root),
        )
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        self.assertIn(
            "['lowest_time_step', 'sensor.l0', 'sensor.l1', 'sensor.l2', 'sensor.l3']",
            out.stdout,
        )
        self.assertLess(time.monotonic() - started, 100)


class TestOneDayTimeStep(unittest.TestCase):
    """metadata.json gives a one-day optimization step as 1440 minutes
    (timedelta.seconds is 0 for one day)."""

    def test_metadata_for_a_one_day_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = pathlib.Path(tmp)

            async def run():
                await asyncio.gather(*_save_many(data_path, ["sensor.daily"], freq="1D"))

            asyncio.run(run())
            metadata = orjson.loads((data_path / "entities" / "metadata.json").read_bytes())
        self.assertEqual(metadata["sensor.daily"]["optimization_time_step"], 1440)
        self.assertEqual(metadata["lowest_time_step"], 1440)


class TestCatchAllLinesLogTheTypeOnly(unittest.IsolatedAsyncioTestCase):
    """The outer catch-all lines on Home Assistant paths log the
    error's type (and HTTP status), never its text: a marker in the error never reaches
    the log, at any level."""

    def _assert_no_marker(self, logs, *expected):
        text = _records_text(logs)
        self.assertNotIn(MARKER, text)
        for words in expected:
            self.assertIn(words, text)
        self.assertTrue(all(record.exc_info is None for record in logs.records))

    async def test_curtailment_history(self):
        from emhass import command_line

        index = pd.date_range("2026-01-01", periods=48, freq="30min", tz="UTC")
        rh = MagicMock()
        rh.get_data = AsyncMock(side_effect=ValueError(f"reply said {MARKER}"))
        fcst = MagicMock()
        fcst.logger = logger
        fcst.plant_conf = {"compute_curtailment": True}
        fcst.params = {"passed_data": {}}
        fcst.x_adjust_pv = None
        fcst.adjust_pv_forecast_fit = AsyncMock()
        frame = pd.DataFrame({"x": [0.0] * 48}, index=index)
        with (
            patch.object(
                command_line,
                "retrieve_home_assistant_data",
                AsyncMock(return_value=(True, frame, index[:1])),
            ),
            self.assertLogs(logger, "DEBUG") as logs,
        ):
            await command_line._retrieve_and_fit_pv_model(
                fcst, False, {}, {"adjusted_pv_regression_model": "LassoRegression"}, rh, {}, None
            )
        self.assertEqual(rh.get_data.await_count, 1)
        self._assert_no_marker(logs, "Could not retrieve curtailment history (ValueError)")

    async def test_battery_identification(self):
        from emhass import command_line

        error = aiohttp.ClientResponseError(
            MagicMock(), (), status=502, message=f"Bad Gateway {MARKER}"
        )
        with (
            patch.object(command_line, "_identify_battery_impl", AsyncMock(side_effect=error)),
            self.assertLogs(logger, "DEBUG") as logs,
        ):
            await command_line.identify_battery(logger, {}, {}, {}, MagicMock(), {}, False, None)
        self._assert_no_marker(
            logs, "Battery identification failed unexpectedly (ClientResponseError (HTTP 502))"
        )

    async def test_a_failed_continual_publish_round(self):
        from emhass import command_line

        calls = []

        async def failing_round(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise KeyError(MARKER)
            raise asyncio.CancelledError

        input_data_dict = {
            "retrieve_hass_conf": {
                "time_zone": pd.Timestamp(0, tz="UTC").tzinfo,
                "optimization_time_step": pd.Timedelta(minutes=5),
            }
        }
        with (
            patch.object(command_line, "_publish_and_update_freq", failing_round),
            patch.object(command_line.asyncio, "sleep", AsyncMock()),
            self.assertLogs(logger, "DEBUG") as logs,
        ):
            with self.assertRaises(asyncio.CancelledError):
                await command_line.continual_publish(
                    input_data_dict, pathlib.Path("/no/entities"), logger
                )
        self._assert_no_marker(
            logs, "continual_publish cycle failed; retrying next interval (KeyError)"
        )
        # Where it failed stays, at DEBUG: the frames, not the text
        self.assertTrue(
            any(
                r.levelno == logging.DEBUG and "failing_round" in r.getMessage()
                for r in logs.records
            )
        )


# The default currency's sign
EURO = chr(0x20AC)


class TestCurrencyThatIsNotText(unittest.TestCase):
    """Home Assistant's configuration with a currency that is a list
    or an object is read as without a currency (one warning naming the field, not the
    value), not a 500."""

    @staticmethod
    def _params():
        keys = ("custom_cost_fun_id", "custom_unit_load_cost_id", "custom_unit_prod_price_id")
        return orjson.dumps(
            {"passed_data": {key: {"unit_of_measurement": ""} for key in keys}}
        ).decode()

    def test_a_currency_of_another_type(self):
        for value in ([MARKER], {"code": MARKER}, 12345, None):
            with self.subTest(value=value):
                with self.assertLogs("emhass.utils", "WARNING") as logs:
                    out = orjson.loads(
                        utils.update_params_with_ha_config(self._params(), {"currency": value})
                    )
                self.assertEqual(
                    out["passed_data"]["custom_unit_load_cost_id"]["unit_of_measurement"],
                    f"{EURO}/kWh",
                )
                text = _records_text(logs)
                self.assertIn("currency", text)
                self.assertNotIn(MARKER, text)
                self.assertNotIn("12345", text)

    def test_a_text_currency_is_as_before(self):
        for value, unit in (("AUD", "A$"), ("XYZ", "Unknown")):
            with self.subTest(value=value):
                out = orjson.loads(
                    utils.update_params_with_ha_config(self._params(), {"currency": value})
                )
                self.assertEqual(
                    out["passed_data"]["custom_cost_fun_id"]["unit_of_measurement"], unit
                )
        out = orjson.loads(utils.update_params_with_ha_config(self._params(), {}))
        self.assertEqual(out["passed_data"]["custom_cost_fun_id"]["unit_of_measurement"], EURO)
