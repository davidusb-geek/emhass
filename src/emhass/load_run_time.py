"""How long the deferrable loads have run since their daily reset (#1536).

The built-in scheduler measures this before an MPC run, from each load's sensor in Home
Assistant, and passes it on as ``def_current_operating_timesteps``, with the next reset as
the end of the load's window. This module holds only the arithmetic;
``RetrieveHass.get_states_between`` reads the history.
"""

import math
from datetime import UTC, datetime, time, timedelta, tzinfo

from emhass.scheduler import local_moment

# A power sensor counts as on above this share of the nominal power: not on standby
ON_SHARE = 0.1


def day_of_plan(
    plan_start: datetime, step: timedelta, at: str, time_zone: tzinfo
) -> tuple[datetime, datetime]:
    """The day of a load at the start of a plan, in UTC: from its last reset at the local
    ``at`` (HH:MM) to the next one. At least one whole ``step`` of the plan is left in it: a
    reset within the first step has already begun the new day."""
    at = time.fromisoformat(at)
    day = plan_start.astimezone(time_zone).date() - timedelta(days=1)
    reset = local_moment(day, at, time_zone)
    while (following := local_moment(day := day + timedelta(days=1), at, time_zone)) < (
        plan_start + step
    ):
        reset = following
    return reset, following


def hours_run(
    states: list[tuple[datetime, object]],
    start: datetime,
    end: datetime,
    nominal_power: float,
    on_off: bool,
    overhead: float = 0.0,
) -> float | None:
    """The hours a load ran from ``start`` to ``end``, or None without one usable state in
    that time; a ``start`` that is not before ``end`` only needs a usable state before it.

    :param states: (time, state) in order; each state holds until the next. A state is
        "on", "off" or a power in W. Any other (unavailable, unknown) counts as not running.
    :param on_off: The load runs at its nominal power or not at all. Else a power sensor
        counts its energy, as hours at the nominal power: that is what the optimizer plans.
    :param overhead: The part of that power that does not count as energy for the load, in W.
    """
    usable, hours = False, 0.0
    for i, (moment, state) in enumerate(states):
        share = _share_on(state, nominal_power, on_off, overhead)
        if share is None:
            continue
        until = states[i + 1][0] if i + 1 < len(states) else end
        seconds = max(0.0, (min(until, end) - max(moment, start)).total_seconds())
        usable = usable or seconds > 0 or start >= end
        hours += share * seconds / 3600
    return hours if usable else None


def _share_on(state: object, nominal_power: float, on_off: bool, overhead: float) -> float | None:
    if state in ("on", "off"):
        return float(state == "on")
    try:
        power = float(state)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(power):
        return None
    if on_off or nominal_power <= 0:
        return float(power > ON_SHARE * nominal_power)
    return max(0.0, power - overhead) / (nominal_power - overhead)


def whole_steps(hours: float, step: timedelta) -> int:
    """``hours`` in optimization time steps, to the nearest whole one (a half goes up)."""
    # The margin is for the rounding error of a sum of hours, which can fall just below a half
    return math.floor(hours * 3600 / step.total_seconds() + 0.5 + 1e-9)


def steps_needed(hours: float, step: timedelta) -> int:
    """The time steps the optimizer plans for ``hours``: part of a step takes a whole one,
    from FRACTIONAL_STEP_RESOLUTION of a step in emhass.optimization on."""
    return math.ceil(hours * 3600 / step.total_seconds() - 1e-5)


def hours_of_steps(steps: int, step: timedelta) -> float:
    """``steps`` time steps in hours, never a rounding error above it: the optimizer would
    plan a whole step more for that. 0 for a negative number."""
    if steps <= 0:
        return 0.0
    step_hours = step.total_seconds() / 3600
    hours = steps * step_hours
    while hours / step_hours > steps:
        hours = math.nextafter(hours, 0)
    return hours


def parse_states(rows) -> list[tuple[datetime, object]]:
    """(time, state) of each Home Assistant history row. Raises ValueError on a bad time."""
    states = []
    for row in rows:
        moment = datetime.fromisoformat(row["last_changed"])
        states.append((moment if moment.tzinfo else moment.replace(tzinfo=UTC), row["state"]))
    return states
