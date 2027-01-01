"""The built-in scheduler: starts the day-ahead and MPC optimizations at set times.

Off by default (``scheduler_enabled``). This module holds only the timing: when a run is
due, which web worker starts it, and that a failed run never ends the loop. The runs
themselves are the web server's own actions (``web_server._run_scheduled``).
"""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta, tzinfo

import pytz

from emhass.connection_manager import error_frames, error_type

DAYAHEAD = "dayahead-optim"
MPC = "naive-mpc-optim"
SETTING_KEYS = ("scheduler_enabled", "scheduler_dayahead_time", "scheduler_mpc_interval")
# The saved configuration is read again this often, so every web worker sees a change
POLL_S = 30.0
MAX_MPC_INTERVAL = 1440
_TIME_OF_DAY = re.compile(r"([01][0-9]|2[0-3]):([0-5][0-9])")


@dataclass(frozen=True)
class Schedule:
    """What runs when. ``dayahead_at`` None and ``mpc_minutes`` 0 mean that run is off."""

    dayahead_at: time | None
    mpc_minutes: int
    time_zone: tzinfo

    def next_runs(self, now: datetime) -> dict[str, datetime]:
        """The first moment after ``now`` each run that is on is due, in UTC."""
        due = {}
        if self.dayahead_at is not None:
            due[DAYAHEAD] = next_dayahead(now, self.dayahead_at, self.time_zone)
        if self.mpc_minutes:
            due[MPC] = next_mpc(now, self.mpc_minutes)
        return due


def is_on(conf: dict, action: str) -> bool:
    """Whether the saved ``retrieve_hass_conf`` schedules ``action``."""
    try:
        schedule = read_schedule(conf)
    except ValueError:
        return False
    if schedule is None:
        return False
    return bool(schedule.mpc_minutes) if action == MPC else schedule.dayahead_at is not None


def is_time_or_empty(value: object) -> bool:
    """Whether ``value`` is a local time as HH:MM, or not set."""
    return value in (None, "") or (
        isinstance(value, str) and _TIME_OF_DAY.fullmatch(value) is not None
    )


def schedule_faults(config: dict) -> list[str]:
    """Faults in the scheduler settings of ``config``; a key it leaves out is not one."""
    faults = []
    if not isinstance(config.get("scheduler_enabled"), bool | None):
        faults.append("scheduler_enabled must be true or false")
    if not is_time_or_empty(config.get("scheduler_dayahead_time")):
        faults.append("scheduler_dayahead_time must be a time as HH:MM, or empty for no run")
    minutes = config.get("scheduler_mpc_interval")
    if minutes is not None and not (
        isinstance(minutes, int | float)
        and not isinstance(minutes, bool)
        and 0 <= minutes <= MAX_MPC_INTERVAL
        and minutes == int(minutes)
    ):
        faults.append(f"scheduler_mpc_interval must be a whole number from 0 to {MAX_MPC_INTERVAL}")
    return faults


def read_schedule(conf: dict) -> Schedule | None:
    """The schedule in the saved ``retrieve_hass_conf``, or None while the scheduler is off.

    Raises ValueError for settings that cannot be used (a hand-written config.json)."""
    if conf.get("scheduler_enabled") in (None, False):
        return None
    faults = schedule_faults(conf)
    if faults:
        raise ValueError("; ".join(faults))
    at = conf.get("scheduler_dayahead_time")
    try:
        time_zone = pytz.timezone(str(conf.get("time_zone")))
    except pytz.UnknownTimeZoneError as exc:
        raise ValueError("time_zone is not a known time zone") from exc
    return Schedule(
        dayahead_at=time.fromisoformat(at) if at else None,
        mpc_minutes=int(conf.get("scheduler_mpc_interval") or 0),
        time_zone=time_zone,
    )


def next_dayahead(now: datetime, at: time, time_zone: tzinfo) -> datetime:
    """The next local ``at`` after ``now``, in UTC: exactly one per local calendar day.

    A time skipped by the change to summer time falls as much later as the clock moved
    (02:30 becomes 03:30); a time that comes twice in autumn is taken the second time."""
    day = now.astimezone(time_zone).date()
    while (due := local_moment(day, at, time_zone)) <= now:
        day += timedelta(days=1)
    return due


def local_moment(day: date, at: time, time_zone: tzinfo) -> datetime:
    """The local time ``at`` on ``day``, in UTC; see next_dayahead for the clock changes."""
    # The later of both readings, not is_dst=False: Dublin's winter time is its "DST"
    local = datetime.combine(day, at)
    return max(time_zone.localize(local, is_dst=dst).astimezone(UTC) for dst in (True, False))


def next_mpc(now: datetime, minutes: int) -> datetime:
    """The next multiple of ``minutes`` on the UTC clock after ``now``: the clock the
    optimization steps are on (and continual_publish), so runs do not drift."""
    period = minutes * 60
    return datetime.fromtimestamp((now.timestamp() // period + 1) * period, UTC)


async def run_scheduler(
    read_conf: Callable[[], Awaitable[dict | None]],
    is_leader: Callable[[], bool],
    run: Callable[[str], Awaitable[None]],
    logger: logging.Logger,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> None:
    """Start each run when it is due, until cancelled.

    :param read_conf: The saved ``retrieve_hass_conf``, or None when there is none now.
    :param is_leader: Whether this web worker is the one that schedules.
    :param run: Runs one action to its end.

    The next times are counted from the current one, never from the past, so a run missed
    while EMHASS was down is not made up for. An MPC run due with the day-ahead run, or
    during it, follows it directly, once: the day-ahead plan assumes the battery's target
    charge and MPC measures it. An MPC run that falls due during another is skipped."""
    settings, schedule, due = None, None, {}
    while True:
        try:
            conf = await read_conf()
        except Exception as exc:  # noqa: BLE001 - being saved, say: the schedule stays as it is
            logger.warning("Scheduler: the saved configuration was not read (%s)", error_type(exc))
            conf = None
        if conf is not None:
            # As text: 1 equals True, but only True is a setting that can be used
            read = [repr(conf.get(key)) for key in (*SETTING_KEYS, "time_zone")]
            if read != settings:
                settings = read
                schedule = _changed_schedule(conf, schedule, logger)
                due = {}
        if schedule is None or not is_leader():
            due = {}  # counted from now once this worker schedules
            await asyncio.sleep(POLL_S)
            continue
        if not due:
            due = schedule.next_runs(now())
            for action, moment in due.items():
                local = moment.astimezone(schedule.time_zone)
                logger.info("Scheduler: next %s at %s", action, local.isoformat())
        # The day-ahead run is first in the schedule, so it goes first when both are due
        action = next((a for a, moment in due.items() if moment <= now()), None)
        if action is not None:
            try:
                await run(action)
            except Exception as exc:  # noqa: BLE001 - one failed run never ends the scheduler
                # The type only: the error's text can quote Home Assistant's reply
                logger.error("Scheduled %s failed (%s)", action, error_type(exc))
                logger.debug("Scheduled %s failed at:\n%s", action, error_frames(exc))
            due[action] = schedule.next_runs(now())[action]
            continue
        wait = min((moment - now()).total_seconds() for moment in due.values()) if due else POLL_S
        await asyncio.sleep(min(POLL_S, max(0.0, wait)))


def _changed_schedule(
    conf: dict, before: Schedule | None, logger: logging.Logger
) -> Schedule | None:
    """The schedule of settings that are new, said once in the log."""
    try:
        schedule = read_schedule(conf)
    except ValueError as exc:
        logger.error("Scheduler: off, its settings cannot be used: %s", exc)
        return None
    if schedule is None:
        if before is not None:
            logger.info("Scheduler: turned off")
        return None
    if schedule.dayahead_at is None and not schedule.mpc_minutes:
        logger.warning("Scheduler: on, but neither a day-ahead time nor an MPC interval is set")
    elif not conf.get("continual_publish"):
        logger.info(
            "Scheduler: continual_publish is off, so the published values change only when "
            "a scheduled run ends"
        )
    return schedule
