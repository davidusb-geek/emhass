"""The built-in scheduler (#1493): when runs are due, who starts them, and what they do."""

import asyncio
import logging
from datetime import UTC, datetime, time, timedelta
from unittest.mock import AsyncMock, MagicMock

import meteorjson as orjson
import pandas as pd
import pytest
import pytz

from emhass import command_line, last_run, participant_api, scheduler, utils, web_server
from emhass.scheduler import DAYAHEAD, MPC

AMSTERDAM = pytz.timezone("Europe/Amsterdam")
LOGGER = logging.getLogger("test_scheduler")
ON = {
    "scheduler_enabled": True,
    "scheduler_dayahead_time": "05:30",
    "scheduler_mpc_interval": 0,
    "time_zone": "Europe/Amsterdam",
    "continual_publish": True,
}


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


# --- next times


@pytest.mark.parametrize(
    ("now", "at", "due"),
    [
        ("2026-06-01 03:29", time(5, 30), "2026-06-01 03:30"),
        ("2026-06-01 03:30", time(5, 30), "2026-06-02 03:30"),  # due now: the next one
        ("2026-03-28 12:00", time(5, 30), "2026-03-29 03:30"),  # to summer time
        ("2026-10-24 12:00", time(5, 30), "2026-10-25 04:30"),  # back to winter time
        ("2026-03-28 12:00", time(2, 30), "2026-03-29 01:30"),  # 02:30 is skipped: 03:30
        ("2026-10-24 12:00", time(2, 30), "2026-10-25 01:30"),  # 02:30 comes twice
        ("2026-10-25 01:30", time(2, 30), "2026-10-26 01:30"),
    ],
)
def test_next_dayahead(now, at, due):
    assert scheduler.next_dayahead(_utc(now), at, AMSTERDAM) == _utc(due)


def test_next_dayahead_where_winter_time_is_the_daylight_saving_time():
    dublin = pytz.timezone("Europe/Dublin")
    autumn = scheduler.next_dayahead(_utc("2026-10-24 12:00"), time(1, 30), dublin)
    assert autumn == _utc("2026-10-25 01:30")  # the second 01:30
    spring = scheduler.next_dayahead(_utc("2026-03-28 12:00"), time(1, 30), dublin)
    assert spring == _utc("2026-03-29 01:30")  # 01:30 is skipped: 02:30


@pytest.mark.parametrize("at", [time(0, 0), time(2, 30), time(3, 0), time(23, 59)])
def test_dayahead_runs_once_per_local_day_all_year(at):
    now, days = _utc("2026-01-01 12:00"), []
    for _ in range(365):
        now = scheduler.next_dayahead(now, at, AMSTERDAM)
        days.append(now.astimezone(AMSTERDAM).date())
    assert days == [days[0] + timedelta(days=n) for n in range(365)]


def test_next_mpc_is_on_the_time_grid():
    assert scheduler.next_mpc(_utc("2026-06-01 10:07"), 15) == _utc("2026-06-01 10:15")
    assert scheduler.next_mpc(_utc("2026-06-01 10:15"), 15) == _utc("2026-06-01 10:30")


# --- settings


@pytest.mark.parametrize(
    "change",
    [
        {"scheduler_enabled": "true"},
        {"scheduler_dayahead_time": "5:30"},
        {"scheduler_dayahead_time": "24:00"},
        {"scheduler_dayahead_time": 530},
        {"scheduler_mpc_interval": -5},
        {"scheduler_mpc_interval": 1441},
        {"scheduler_mpc_interval": 7.5},
        {"scheduler_mpc_interval": float("nan")},
        {"scheduler_mpc_interval": "15"},
        {"scheduler_mpc_interval": True},
    ],
)
def test_bad_settings_are_refused_on_save_and_never_scheduled(change):
    (key,) = change
    assert any(key in fault for fault in utils.config_value_faults(change))
    with pytest.raises(ValueError, match=key):
        scheduler.read_schedule({**ON, **change})


def test_each_run_can_be_on_without_the_other():
    now = _utc("2026-06-01 10:00")
    conf = {**ON, "scheduler_mpc_interval": 30.0}
    assert utils.config_value_faults(conf) == []
    assert list(scheduler.read_schedule(conf).next_runs(now)) == [DAYAHEAD, MPC]
    assert list(scheduler.read_schedule(ON).next_runs(now)) == [DAYAHEAD]
    for cleared in ("", None):
        only_mpc = {**conf, "scheduler_dayahead_time": cleared}
        assert utils.config_value_faults(only_mpc) == []
        assert list(scheduler.read_schedule(only_mpc).next_runs(now)) == [MPC]


def test_off_by_default():
    assert scheduler.read_schedule({}) is None
    assert scheduler.read_schedule({**ON, "scheduler_enabled": False}) is None


# --- the loop


class _World:
    """A clock that only asyncio.sleep and the runs move, and what ran at which time."""

    def __init__(self, monkeypatch, start, until, conf):
        self.time, self.until, self.conf = _utc(start), _utc(until), conf
        self.ran, self.takes, self.leader = [], timedelta(0), lambda: True
        self.at = {}  # moment -> what happens then
        monkeypatch.setattr(scheduler.asyncio, "sleep", self.sleep)

    async def sleep(self, seconds):
        self.time += timedelta(seconds=seconds)
        for moment in [m for m in self.at if m <= self.time]:
            self.at.pop(moment)()
        if self.time >= self.until:
            raise asyncio.CancelledError

    async def read_conf(self):
        if isinstance(self.conf, Exception):
            raise self.conf
        return self.conf

    async def run(self, action):
        self.ran.append((self.time.strftime("%H:%M"), action))
        self.time += self.takes

    def go(self):
        async def main():
            await scheduler.run_scheduler(
                self.read_conf, lambda: self.leader(), self.run, LOGGER, lambda: self.time
            )

        with pytest.raises(asyncio.CancelledError):
            asyncio.run(main())
        return self.ran


def test_runs_at_the_set_times(monkeypatch):
    conf = {**ON, "scheduler_mpc_interval": 60}
    world = _World(monkeypatch, "2026-06-01 01:10", "2026-06-01 04:10", conf)
    assert world.go() == [("02:00", MPC), ("03:00", MPC), ("03:30", DAYAHEAD), ("04:00", MPC)]


def test_mpc_runs_that_fall_due_during_an_mpc_run_are_skipped(monkeypatch):
    conf = {**ON, "scheduler_dayahead_time": "", "scheduler_mpc_interval": 5}
    world = _World(monkeypatch, "2026-06-01 03:26", "2026-06-01 03:54", conf)
    world.takes = timedelta(minutes=12)
    assert world.go() == [("03:30", MPC), ("03:45", MPC)]


def test_mpc_due_with_the_dayahead_run_follows_it_directly_and_once(monkeypatch):
    conf = {**ON, "scheduler_mpc_interval": 5}
    world = _World(monkeypatch, "2026-06-01 03:26", "2026-06-01 03:49", conf)
    world.takes = timedelta(minutes=7)
    # The day-ahead run goes first at 03:30; the grid is kept after the MPC run
    assert world.go() == [("03:30", DAYAHEAD), ("03:37", MPC), ("03:45", MPC)]


def test_mpc_follows_a_failed_dayahead_run_too(monkeypatch):
    conf = {**ON, "scheduler_mpc_interval": 30}
    world = _World(monkeypatch, "2026-06-01 03:26", "2026-06-01 03:55", conf)
    world.run = AsyncMock(side_effect=RuntimeError)
    world.go()
    assert [call.args[0] for call in world.run.await_args_list] == [DAYAHEAD, MPC]


def test_a_dayahead_run_that_falls_due_during_an_mpc_run_still_runs(monkeypatch):
    conf = {**ON, "scheduler_dayahead_time": "05:35", "scheduler_mpc_interval": 30}
    world = _World(monkeypatch, "2026-06-01 03:20", "2026-06-01 03:55", conf)
    world.takes = timedelta(minutes=8)
    assert world.go() == [("03:30", MPC), ("03:38", DAYAHEAD)]


def test_a_failed_run_does_not_end_the_scheduler(monkeypatch, caplog):
    conf = {**ON, "scheduler_dayahead_time": "", "scheduler_mpc_interval": 30}
    world = _World(monkeypatch, "2026-06-01 10:10", "2026-06-01 11:10", conf)
    world.run = AsyncMock(side_effect=RuntimeError("secret reply"))
    with caplog.at_level(logging.INFO, logger=LOGGER.name):
        world.go()
    assert world.run.await_count == 2
    assert "Scheduled naive-mpc-optim failed (RuntimeError)" in caplog.text
    assert "secret reply" not in caplog.text


def test_a_saved_change_is_taken_up_without_a_restart(monkeypatch):
    world = _World(monkeypatch, "2026-06-01 10:10", "2026-06-01 12:10", {})
    on = {**ON, "scheduler_dayahead_time": "", "scheduler_mpc_interval": 30}

    def set_conf(conf):
        world.conf = conf

    world.at = {
        _utc("2026-06-01 10:40"): lambda: set_conf(on),
        _utc("2026-06-01 11:10"): lambda: set_conf(OSError("being saved")),  # keeps running
        _utc("2026-06-01 11:40"): lambda: set_conf({**on, "scheduler_enabled": False}),
    }
    assert world.go() == [("11:00", MPC), ("11:30", MPC)]


def test_a_corrected_setting_that_compares_equal_is_taken_up(monkeypatch):
    conf = {**ON, "scheduler_dayahead_time": "", "scheduler_mpc_interval": 30}
    world = _World(
        monkeypatch, "2026-06-01 10:10", "2026-06-01 11:10", {**conf, "scheduler_enabled": 1}
    )
    world.at = {_utc("2026-06-01 10:40"): lambda: setattr(world, "conf", conf)}
    assert world.go() == [("11:00", MPC)]


def test_a_worker_that_takes_over_does_not_repeat_a_run(monkeypatch):
    world = _World(monkeypatch, "2026-06-01 03:00", "2026-06-01 05:00", ON)
    # Another worker schedules until just after it started the 05:30 (03:30 UTC) run
    world.leader = lambda: world.time > _utc("2026-06-01 03:31")
    assert world.go() == []


def test_unusable_settings_are_logged_once(monkeypatch, caplog):
    conf = {**ON, "scheduler_dayahead_time": "half six"}
    world = _World(monkeypatch, "2026-06-01 03:00", "2026-06-01 05:00", conf)
    assert world.go() == []
    assert caplog.text.count("its settings cannot be used") == 1


# --- the runs, in the web server


@pytest.fixture
def server(monkeypatch, tmp_path):
    """web_server with its file lock in tmp_path and the actions themselves replaced."""
    monkeypatch.setattr(web_server, "_live_optim_slot", lambda: tmp_path / "live-optim.lock")
    monkeypatch.setitem(web_server.emhass_conf, "data_path", tmp_path)
    params = {
        "retrieve_hass_conf": {
            "optimization_time_step": 30,
            "time_zone": "UTC",
            "scheduler_enabled": True,
            "scheduler_dayahead_time": "05:30",
            "scheduler_mpc_interval": 30,
            "sensor_battery_state_of_charge": "sensor.soc",
        },
        "optim_conf": {"delta_forecast_daily": 1, "set_use_battery": True},
        "plant_conf": {"number_of_batteries": 1},
    }
    mock = MagicMock(params=params, runs=[], made_plan=True)

    async def load(*_):
        return orjson.dumps(params).decode(), "profit"

    async def run_action(action, _params, _costfun, runtime, outcome=None):
        with open(tmp_path / "live-optim.lock", "a+") as probe:
            assert not utils.try_lock_file(probe)  # held while it runs and publishes
        mock.runs.append((action, orjson.loads(runtime)))
        if action != "publish-data":
            outcome["made_plan"] = mock.made_plan

    monkeypatch.setattr(web_server, "_load_params", load)
    monkeypatch.setattr(web_server, "_run_action", run_action)
    monkeypatch.setattr(participant_api, "soc_now", lambda conf, _: 0.42)
    return mock


def test_a_scheduled_dayahead_run_is_published(server):
    asyncio.run(web_server._run_scheduled(DAYAHEAD))
    assert server.runs == [(DAYAHEAD, {}), ("publish-data", {})]


def test_a_run_without_a_new_plan_is_not_published(server):
    server.made_plan = False
    asyncio.run(web_server._run_scheduled(DAYAHEAD))
    assert [action for action, _ in server.runs] == [DAYAHEAD]


@pytest.mark.parametrize(
    ("status", "made_plan"), [("Optimal", True), ("Infeasible", False), (None, False)]
)
def test_a_run_says_itself_whether_it_made_a_plan(monkeypatch, tmp_path, status, made_plan):
    """Another action that succeeds meanwhile, and writes last_run.json, is not this run."""

    async def input_data(*_):
        return {
            "retrieve_hass_conf": {},
            "stage_times": {},
            "emhass_conf": {"data_path": tmp_path},
            "rh": AsyncMock(),
        }

    async def dispatch(_action, input_data_dict, *_):
        if status is not None:  # else the run ends before it has a result
            result = pd.DataFrame({"optim_status": [status]}, index=[pd.Timestamp("2026", tz=UTC)])
            command_line._record_optim_snapshot(input_data_dict, DAYAHEAD, result, 0.0, LOGGER)
        last_run.record(tmp_path, "battery-techno-economic", {}, "Optimal", False, 1.0, "1")
        return "done", 201

    async def main():
        async with web_server.app.app_context():
            await web_server._run_action(DAYAHEAD, "{}", "profit", "{}", outcome)

    monkeypatch.setattr(web_server, "set_input_data_dict", input_data)
    monkeypatch.setattr(web_server, "_handle_action_dispatch", dispatch)
    outcome = {}
    asyncio.run(main())
    assert outcome == {"made_plan": made_plan}


@pytest.mark.parametrize(
    ("action", "change"),
    [
        (DAYAHEAD, {"scheduler_enabled": False}),
        (DAYAHEAD, {"scheduler_dayahead_time": ""}),
        (MPC, {"scheduler_mpc_interval": 0}),
    ],
)
def test_a_run_turned_off_while_it_waited_is_dropped(server, action, change):
    server.params["retrieve_hass_conf"].update(change)
    asyncio.run(web_server._run_scheduled(action))
    assert server.runs == []


def test_mpc_on_a_long_saved_grid_stays_within_the_bound_of_a_horizon(server):
    server.params["retrieve_hass_conf"]["optimization_time_step"] = 1
    server.params["optim_conf"]["delta_forecast_daily"] = 5
    asyncio.run(web_server._run_scheduled(MPC))
    assert server.runs[0][1]["prediction_horizon"] == utils.MAX_TIME_STEPS


def test_mpc_starts_from_the_measured_charge_over_the_whole_window(server):
    asyncio.run(web_server._run_scheduled(MPC))
    assert server.runs[0] == (MPC, {"prediction_horizon": 48, "soc_init": 0.42})


def test_mpc_without_a_battery_needs_no_sensor(server, monkeypatch):
    server.params["optim_conf"]["set_use_battery"] = False
    monkeypatch.setattr(participant_api, "soc_now", MagicMock(side_effect=AssertionError))
    asyncio.run(web_server._run_scheduled(MPC))
    assert server.runs[0] == (MPC, {"prediction_horizon": 48})


def test_mpc_with_two_batteries_reads_two_sensors(server, monkeypatch):
    conf = server.params["retrieve_hass_conf"]
    server.params["plant_conf"]["number_of_batteries"] = 2
    charge = {"sensor.a": 0.2, "sensor.b": 0.8}
    monkeypatch.setattr(
        participant_api, "soc_now", lambda c, _: charge.get(c["sensor_battery_state_of_charge"])
    )
    conf["sensor_battery_state_of_charge"] = ["sensor.a", "sensor.b"]
    asyncio.run(web_server._run_scheduled(MPC))
    assert server.runs[0][1]["soc_init"] == [0.2, 0.8]
    server.runs.clear()
    conf["sensor_battery_state_of_charge"] = "sensor.a"  # never used for both
    asyncio.run(web_server._run_scheduled(MPC))
    assert server.runs == []


def test_mpc_is_skipped_when_the_charge_cannot_be_read(server, monkeypatch):
    monkeypatch.setattr(participant_api, "soc_now", lambda *_: None)
    asyncio.run(web_server._run_scheduled(MPC))
    assert server.runs == []


def test_while_another_optimization_runs_mpc_is_skipped_and_dayahead_waits(server):
    async def main():
        with open(web_server._live_optim_slot(), "a+") as other:
            assert utils.try_lock_file(other)
            await web_server._run_scheduled(MPC)
            assert server.runs == []
            waiting = asyncio.create_task(web_server._run_scheduled(DAYAHEAD))
            await asyncio.sleep(0.2)
            assert server.runs == []
            utils.unlock_file(other)
            await asyncio.wait_for(waiting, 5)

    asyncio.run(main())
    assert [action for action, _ in server.runs] == [DAYAHEAD, "publish-data"]


def test_one_worker_schedules_and_stopping_frees_the_place(server, monkeypatch):
    leads = []

    async def loop(_read_conf, is_leader, *_):
        leads.append(is_leader())
        await asyncio.sleep(60)

    monkeypatch.setattr(scheduler, "run_scheduler", loop)

    async def main():
        web_server._start_scheduler()
        first = web_server._scheduler_task
        await asyncio.sleep(0.05)
        web_server._start_scheduler()  # as a second worker would
        await asyncio.sleep(0.05)
        await web_server._stop_scheduler()
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        web_server._start_scheduler()
        await asyncio.sleep(0.05)
        await web_server._stop_scheduler()

    asyncio.run(main())
    assert leads == [True, False, True]


def test_stopping_after_another_event_loop_started_the_scheduler(server, monkeypatch):
    """A test that ran before_serving() in its own asyncio.run() loop must not break a
    later after_serving() run on a new event loop (Python 3.14 asyncio.gather checks loop
    ownership even on finished tasks)."""
    monkeypatch.setattr(web_server, "initialize", AsyncMock())
    monkeypatch.setattr(web_server, "_configure_api_auth", AsyncMock())
    monkeypatch.setattr(web_server, "_resume_participant_steps", AsyncMock())
    monkeypatch.setattr(web_server, "_participant_service_for_params", AsyncMock())

    asyncio.run(web_server.before_serving())
    assert web_server._scheduler_task is None

    # Even if a task from a previous closed loop remained stored, _stop_scheduler clears it
    # without awaiting it across loops.
    async def make_foreign_task():
        t = asyncio.create_task(asyncio.sleep(0))
        await t
        return t

    foreign = asyncio.run(make_foreign_task())
    web_server._scheduler_task = foreign
    asyncio.run(web_server.after_serving())
    assert web_server._scheduler_task is None
