"""The hours a load has already run, subtracted in a scheduled MPC run (#1536)."""

import asyncio
import logging
import math
from datetime import UTC, datetime, timedelta

import meteorjson as orjson
import pandas as pd
import pytest
import pytz
from aiohttp import web
from aiohttp.test_utils import TestServer

from emhass import load_run_time, utils, web_server
from emhass.retrieve_hass import RetrieveHass
from emhass.scheduler import MPC

AMSTERDAM = pytz.timezone("Europe/Amsterdam")
STEP = timedelta(minutes=30)


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


START, END = _utc("2026-06-01 10:00"), _utc("2026-06-01 14:00")


@pytest.mark.parametrize(
    ("plan_start", "at", "resets"),
    [
        ("2026-06-01 10:00", "00:00", ("2026-05-31 22:00", "2026-06-01 22:00")),
        ("2026-06-01 14:30", "17:00", ("2026-05-31 15:00", "2026-06-01 15:00")),
        ("2026-06-01 15:00", "17:00", ("2026-06-01 15:00", "2026-06-02 15:00")),
        # no whole step left before the reset: the new day
        ("2026-06-01 14:30", "16:50", ("2026-06-01 14:50", "2026-06-02 14:50")),
        ("2026-10-25 12:00", "00:00", ("2026-10-24 22:00", "2026-10-25 23:00")),  # 25 hours
        ("2026-06-01 22:00", "00:00", ("2026-06-01 22:00", "2026-06-02 22:00")),
    ],
)
def test_day_of_plan(plan_start, at, resets):
    day = load_run_time.day_of_plan(_utc(plan_start), STEP, at, AMSTERDAM)
    assert day == tuple(_utc(reset) for reset in resets)


def _hours(*states, nominal=2000.0, on_off=True):
    states = [(_utc(f"2026-06-01 {at}"), state) for at, state in states]
    return load_run_time.hours_run(states, START, END, nominal, on_off)


def test_hours_of_a_switch():
    assert _hours(("10:00", "off"), ("11:00", "on"), ("12:30", "off")) == 1.5
    assert _hours(("13:00", "on")) == 1  # still on
    assert _hours(("09:00", "on"), ("10:30", "off")) == 0.5  # only from the reset on
    assert _hours(("10:00", "off")) == 0


def test_hours_of_a_power_sensor_leave_out_standby():
    assert _hours(("10:00", "3.5"), ("11:00", "1900"), ("12:00", "150"), ("13:00", "250")) == 2


def test_a_load_with_variable_power_counts_its_energy():
    states = (("10:00", "0"), ("11:00", "1000"), ("13:00", "-4"))
    assert _hours(*states, on_off=False) == 1
    assert _hours(("13:00", "on"), on_off=False) == 1  # a switch has no power


def test_time_without_a_reading_does_not_count():
    states = (("10:00", "on"), ("11:00", "unavailable"), ("13:00", "on"), ("13:30", "off"))
    assert _hours(*states) == 1.5
    assert _hours(("10:00", "unavailable"), ("12:00", "unknown"), ("13:00", "nan")) is None
    assert _hours() is None
    # known before the reset, not since
    assert _hours(("09:00", "on"), ("10:00", "unavailable")) is None


def test_a_reset_later_in_the_first_step_needs_no_state_after_it():
    states = [(START, "on")]
    assert load_run_time.hours_run(states, END, END, 2000.0, True) == 0
    assert load_run_time.hours_run([(START, "unknown")], END, END, 2000.0, True) is None


def test_the_overhead_of_a_load_with_variable_power_is_no_energy():
    states = [(START, "6000"), (_utc("2026-06-01 12:00"), "200")]
    assert load_run_time.hours_run(states, START, END, 11000.0, False, 1000.0) == 1


def test_whole_steps_go_to_the_nearest():
    hours = (0, 0.24, 0.25, 0.99, 1.25)
    assert [load_run_time.whole_steps(h, STEP) for h in hours] == [0, 0, 1, 2, 3]
    ran = _hours(("10:00", "on"), ("10:32:30", "off"))
    assert load_run_time.whole_steps(ran, timedelta(minutes=5)) == 7  # 6.5 steps


def test_steps_needed_round_up():
    hours = (0, 0.25, 0.5, 0.5002, 1.1, 3.0000001)
    assert [load_run_time.steps_needed(h, STEP) for h in hours] == [0, 1, 1, 2, 3, 6]


def test_hours_of_steps_are_never_a_step_more():
    for minutes in (1, 5, 7, 30):
        step = timedelta(minutes=minutes)
        for steps in range(200):
            hours = load_run_time.hours_of_steps(steps, step)
            assert math.ceil(hours / (minutes / 60)) == steps
            assert hours == pytest.approx(steps * minutes / 60)
            assert load_run_time.hours_of_steps(-steps, step) == 0


# --- the settings


@pytest.mark.parametrize(
    "change",
    [
        {"sensor_deferrable_loads": "switch.pump"},
        {"sensor_deferrable_loads": ["switch.pump", "pump"]},
        {"sensor_deferrable_loads": ["switch.pump?x=1"]},
        {"deferrable_load_reset_time": "17:00"},
        {"deferrable_load_reset_time": ["00:00", "5 pm"]},
        {"deferrable_load_reset_time": [17]},
        {"deferrable_load_reset_time": ["١٧:٠٠"]},  # digits time.fromisoformat cannot read
    ],
)
def test_bad_settings_are_refused_on_save(change):
    (key,) = change
    assert any(key in fault for fault in utils.config_value_faults(change))


def test_an_entry_can_be_empty():
    config = {
        "sensor_deferrable_loads": ["", None, "switch.pump"],
        "deferrable_load_reset_time": ["", None, "17:00"],
    }
    assert utils.config_value_faults(config) == []


# --- the history in Home Assistant


def _read(reply, status=200, token="secret"):
    """What get_states_between makes of ``reply``, and the requests it sent."""
    requests = []

    async def answer(request):
        requests.append(request)
        return web.json_response(reply, status=status)

    async def main():
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", answer)
        async with TestServer(app) as server:
            async with RetrieveHass(
                str(server.make_url("/")),
                token,
                pd.Timedelta(STEP),
                UTC,
                {},
                {},
                logging.getLogger(),
            ) as rh:
                return await rh.get_states_between("switch.pump", START, END)

    return asyncio.run(main()), requests


def test_the_history_is_read_from_the_reset_until_now():
    rows = [
        {"entity_id": "switch.pump", "state": "off", "last_changed": "2026-06-01T10:00:00+00:00"},
        {"state": "on", "last_changed": "2026-06-01T11:00:00.5+00:00"},
    ]
    states, (request,) = _read([rows])
    assert states == [(START, "off"), (_utc("2026-06-01 11:00:00.5"), "on")]
    assert request.path == "/api/history/period/2026-06-01T10:00:00Z"
    assert request.query["filter_entity_id"] == "switch.pump"
    assert datetime.fromisoformat(request.query["end_time"]) == END


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ([], 200),
        ([[]], 200),
        ({"message": "no"}, 200),
        ([[{"state": "on", "last_changed": "yesterday"}]], 200),
        ([], 401),
    ],
)
def test_a_history_that_cannot_be_read_is_none(reply, status):
    assert _read(reply, status)[0] is None


def test_without_a_token_nothing_is_sent():
    assert _read([], token="") == (None, [])


# --- the scheduled run


@pytest.fixture
def home(monkeypatch, tmp_path):
    """web_server with two loads, the states of their sensors and the runs it makes."""
    monkeypatch.setattr(web_server, "_live_optim_slot", lambda: tmp_path / "live-optim.lock")
    params = {
        "retrieve_hass_conf": {
            "optimization_time_step": 30,
            "time_zone": "UTC",
            "scheduler_enabled": True,
            "scheduler_mpc_interval": 30,
            "sensor_deferrable_loads": ["switch.pump", "sensor.washer"],
            "deferrable_load_reset_time": ["", "12:00"],
        },
        "optim_conf": {
            "delta_forecast_daily": 1,
            "number_of_deferrable_loads": 2,
            "nominal_power_of_deferrable_loads": [3000.0, 1000.0],
            "operating_hours_of_each_deferrable_load": [4, 3],
            "treat_deferrable_load_as_semi_cont": [True, True],
        },
        "plant_conf": {},
    }

    class Home:
        conf, optim_conf = params["retrieve_hass_conf"], params["optim_conf"]
        now = _utc("2026-06-01 14:00")
        states = {"switch.pump": "on", "sensor.washer": "900"}  # since 11:00
        asked, runs, run_params = {}, [], []

        def run(self):
            """The def_current_operating_timesteps of a run; "skipped" when there is none."""
            self.runs.clear()
            self.run_params.clear()
            self.asked.clear()
            asyncio.run(web_server._run_scheduled(MPC))
            if not self.runs:
                return "skipped"
            return self.runs[0].get("def_current_operating_timesteps")

        def ends(self):
            """The end_timesteps_of_each_deferrable_load of that run."""
            return self.runs[0].get("end_timesteps_of_each_deferrable_load")

        def hours(self):
            """The operating_hours_of_each_deferrable_load of that run."""
            return self.runs[0].get("operating_hours_of_each_deferrable_load")

    home = Home()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return home.now

    async def states(_self, entity_id, start, end):
        home.asked[entity_id] = (start, end)
        state = home.states[entity_id]
        return None if state is None else [(_utc("2026-06-01 11:00"), state)]

    async def load(*_):
        return orjson.dumps(params).decode(), "profit"

    async def run_action(_action, run_params, _costfun, runtime, outcome=None):
        home.run_params.append(orjson.loads(run_params))
        home.runs.append(orjson.loads(runtime))
        if outcome is not None:
            outcome["made_plan"] = True

    monkeypatch.setattr(web_server, "datetime", Clock)
    monkeypatch.setattr(RetrieveHass, "get_states_between", states)
    monkeypatch.setattr(web_server, "_load_params", load)
    monkeypatch.setattr(web_server, "_run_action", run_action)
    return home


def test_mpc_gets_the_steps_each_load_has_run_since_its_own_reset(home):
    assert home.run() == [6, 4]
    assert home.asked == {
        "switch.pump": (_utc("2026-06-01 00:00"), home.now),
        "sensor.washer": (_utc("2026-06-01 12:00"), home.now),
    }


def test_the_hours_left_end_before_the_reset_of_each_load(home):
    home.run()  # at 14:00: resets at 00:00 and 12:00
    assert home.ends() == [20, 44]
    home.optim_conf["end_timesteps_of_each_deferrable_load"] = [8, 48]
    home.run()
    assert home.ends() == [8, 44]  # an earlier end stays
    assert home.hours() == [4, 3]


def test_only_what_fits_before_the_reset_is_planned(home, caplog):
    home.conf["deferrable_load_reset_time"] = ["15:00", "12:00"]
    home.states["switch.pump"] = "off"
    home.optim_conf["operating_hours_of_each_deferrable_load"] = [3.75, 3]
    assert home.run() == [0, 4]
    assert home.ends() == [2, 44]
    assert home.hours() == [1, 3]  # both steps in full
    assert "load 0 has 8 time steps left, but only 2 fit" in caplog.text


def test_only_what_fits_before_an_earlier_configured_end_is_planned(home):
    home.optim_conf["operating_hours_of_each_deferrable_load"] = [6, 3]
    home.optim_conf["start_timesteps_of_each_deferrable_load"] = [1, 0]
    home.optim_conf["end_timesteps_of_each_deferrable_load"] = [4, 0]
    assert home.run() == [6, 4]
    assert home.ends() == [4, 44]
    assert home.hours() == [4.5, 3]  # 3 h run and 3 steps that fit


def test_a_load_that_may_only_start_after_the_reset_stays_off(home):
    home.optim_conf["start_timesteps_of_each_deferrable_load"] = [0, 46]
    assert home.run() == [6, 4]
    assert home.ends() == [20, 46]  # from 46 to 46: an empty window
    assert home.hours() == [4, 2]


def test_the_window_of_a_load_that_is_done_stays(home):
    home.optim_conf["operating_hours_of_each_deferrable_load"] = [3, 2]
    assert home.run() == [6, 4]
    assert home.ends() == [0, 0]


def test_the_run_uses_the_clock_reading_of_its_steps(home):
    home.run()
    optimize, publish = home.run_params
    assert datetime.fromisoformat(optimize["passed_data"]["request_now"]) == home.now
    assert "passed_data" not in publish


@pytest.mark.parametrize(("flag", "steps"), [(0, 3), (False, 3), (1, 6), (True, 6)])
def test_a_semi_continuous_flag_can_be_a_number(home, flag, steps):
    home.states["switch.pump"] = "1500"  # half the nominal power for 3 hours
    home.optim_conf["treat_deferrable_load_as_semi_cont"] = [flag, True]
    assert home.run() == [steps, 4]


def test_an_overhead_counts_only_where_the_optimizer_applies_it(home):
    home.states["switch.pump"] = "1500"
    home.optim_conf["treat_deferrable_load_as_semi_cont"] = [False, True]
    home.optim_conf["overhead_power_of_deferrable_loads"] = [1000]
    home.optim_conf["minimum_power_of_deferrable_loads"] = [1200, 0]
    assert home.run() == [2, 4]  # (1500 - 1000) / (3000 - 1000) of 3 hours is 0.75 h
    home.optim_conf["minimum_power_of_deferrable_loads"] = [0, 0]
    assert home.run() == [3, 4]


def test_a_load_without_hours_to_run_is_left_alone(home):
    home.optim_conf["operating_hours_of_each_deferrable_load"] = [0, -1.1]
    assert home.run() == [6, 4]
    assert home.ends() == [0, 0]
    assert home.hours() == [0, -1.1]


def test_a_single_value_is_that_of_every_load(home):
    home.conf["sensor_deferrable_loads"] = ["switch.pump", ""]
    home.optim_conf.update(
        nominal_power_of_deferrable_loads=3000.0,
        treat_deferrable_load_as_semi_cont=True,
        operating_hours_of_each_deferrable_load=4,
        end_timesteps_of_each_deferrable_load=8,
    )
    assert home.run() == [6, 0]
    assert home.ends() == [8, 8]
    assert home.hours() == [4, 4]


def test_a_load_without_a_sensor_keeps_its_full_hours(home):
    home.conf["sensor_deferrable_loads"] = ["", "sensor.washer", "switch.removed"]
    assert home.run() == [0, 4]
    assert home.ends() == [0, 44]
    for none in (["", ""], [], None):
        home.conf["sensor_deferrable_loads"] = none
        assert home.run() is None
        assert home.asked == {}


def test_mpc_is_skipped_when_a_history_cannot_be_read(home, caplog):
    for state in (None, "unavailable"):
        home.states["sensor.washer"] = state
        assert home.run() == "skipped"
    assert "the history of sensor.washer has no usable state" in caplog.text


def test_mpc_is_skipped_on_settings_that_cannot_be_used(home):
    home.conf["deferrable_load_reset_time"] = ["25:00"]
    assert home.run() == "skipped"


def test_right_after_the_reset_a_load_starts_from_zero(home):
    home.now = _utc("2026-06-01 12:00:01")
    assert home.run() == [2, 0]
    assert home.asked["sensor.washer"] == (home.now - STEP, home.now)
    home.states["sensor.washer"] = None
    assert home.run() == "skipped"


def test_sequence_and_thermal_loads_are_not_measured(home):
    home.optim_conf["nominal_power_of_deferrable_loads"] = [[500, 2000], 1000.0]
    assert home.run() == [0, 4]
    home.optim_conf["def_load_config"] = [{}, {"thermal_config": {"heating_rate": 5}}]
    assert home.run() is None


def test_loads_that_a_heat_topology_replaces_are_not_measured(home):
    home.optim_conf["heat_topology"] = {"sources": []}
    assert home.run() is None
    home.optim_conf["heat_topology"]["extend_deferrable_loads"] = True
    assert home.run() == [6, 4]
