import ast
import asyncio
import base64
import concurrent.futures
import contextlib
import contextvars
import copy
import functools
import locale
import logging
import math
import operator
import os
import pathlib
import re
import socket
import threading
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Self
from urllib.parse import quote

import aiohttp
import meteorjson as orjson
import numpy as np
import pandas as pd

from emhass import server_pins, state_files
from emhass.connection_manager import (
    HASS_HISTORY_TIMEOUT,
    HASS_REDIRECT_REFUSED,
    HASS_TIMEOUT,
    HASS_URL_UNSET_REFUSED,
    HISTORY_COMPRESSION,
    MAX_HISTORY_REPLY_BYTES,
    MAX_SMALL_REPLY_BYTES,
    NO_COMPRESSION,
    PLACEHOLDER_URL_REFUSED,
    SUPERVISOR_TOKEN_REFUSED,
    SUPERVISOR_URLS,
    canonical_supervisor_url,
    get_websocket_client,
    holds_supervisor_token,
    is_real_token,
    is_refused_placeholder,
    is_supervisor_request_url,
    is_supervisor_token_for_another_host,
    is_token_for_placeholder,
    is_unset_hass_url,
    read_bounded,
    rest_timed_out,
)
from emhass.connection_manager import REPLY_TOO_BIG as _REPLY_TOO_BIG
from emhass.connection_manager import is_supervisor_url as _is_supervisor_url
from emhass.load_run_time import parse_states
from emhass.utils import (
    data_file_path,
    db_aiohttp_ssl,
    db_ca_context,
    db_ca_unusable,
    db_flag,
    db_tls_setting,
    is_valid_db_host,
    is_valid_db_port,
    is_valid_entity_id,
    set_df_index_freq,
    stored_db_logins,
    warn_if_unverified_ssl,
)

logger = logging.getLogger(__name__)

# metadata.json of the saved entities is shared by every RetrieveHass instance in this
# process: concurrent publishes (e.g. the day-ahead, MPC and HWC pipelines) save their
# entries in it and the publish of the saved entities reads it. Every read and every
# read-modify-write runs on one dedicated thread (run_metadata_io), so they never
# interleave, no event loop waits on them, and a slow disk holds that thread only, never
# the default executor's threads that the rest of EMHASS uses (asyncio.to_thread). The
# executor is not bound to an event loop, so callers on any loop or thread share it; a
# child process after a fork gets a new one.
METADATA_THREAD_NAME = "emhass-metadata"
_metadata_executor_guard = threading.Lock()
_metadata_executor_state: tuple[int, concurrent.futures.ThreadPoolExecutor] | None = None


def _metadata_executor() -> concurrent.futures.ThreadPoolExecutor:
    """The one-thread executor that reads and writes metadata.json in this process."""
    global _metadata_executor_state
    with _metadata_executor_guard:
        state = _metadata_executor_state
        if state is None or state[0] != os.getpid():
            executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=METADATA_THREAD_NAME
            )
            state = (os.getpid(), executor)
            _metadata_executor_state = state
        return state[1]


def _forget_metadata_executor() -> None:
    """In a forked child: the parent's metadata thread does not exist there."""
    global _metadata_executor_guard, _metadata_executor_state
    _metadata_executor_guard = threading.Lock()
    _metadata_executor_state = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_metadata_executor)


async def run_metadata_io(func, /, *args):
    """Run ``func(*args)``, read_metadata_text or save_metadata_entry, on the metadata
    thread and return its result; calls run one at a time in the order they come. A
    caller cancelled while its call waits removes it; one cancelled while its call runs
    leaves it to finish (the file stays whole either way)."""
    loop = asyncio.get_running_loop()
    context = contextvars.copy_context()
    return await loop.run_in_executor(
        _metadata_executor(), functools.partial(context.run, func, *args)
    )


# metadata.json is a few KiB; a larger one is not EMHASS's
_METADATA_MAX_BYTES = 16 << 20


def _metadata_encoding() -> str:
    """The platform's encoding, the one open() uses for text: metadata.json is written
    and read in it (a currency sign is not UTF-8 on Windows)."""
    return locale.getpreferredencoding(False)


def read_metadata_text(metadata_path: pathlib.Path, nofollow: bool = False) -> str | None:
    """metadata.json's text, or None when there is no file. Text in the platform's
    encoding, as save_metadata_entry writes it. Only a regular file is read, opened
    without blocking (a FIFO cannot hold the thread), and with ``nofollow`` not through a
    link (state_files.read_regular_file); NotARegularFile or FileTooLarge (OSError)
    otherwise. Blocking: run it on the metadata thread (run_metadata_io)."""
    try:
        content = state_files.read_regular_file(
            metadata_path, nofollow=nofollow, max_size=_METADATA_MAX_BYTES
        )
    except FileNotFoundError:
        return None
    return content.decode(_metadata_encoding())


def save_metadata_entry(
    metadata_path: pathlib.Path,
    entity_id: str,
    entry: dict,
    time_step: int,
    logger: logging.Logger,
    nofollow: bool = True,
) -> None:
    """Save one entity's entry in metadata.json and lower its lowest_time_step to
    time_step if needed, committed whole (state_files.replace_whole_sync: a new temp
    file with a random name, created exclusively without following a link, then
    os.replace) so a reader never sees a truncated or half-written document. The file
    read first is read as read_metadata_text reads it (with ``nofollow``, in a shared
    layout, never through a link); one that cannot be read or parsed is set aside as
    corrupt when it can be. A set-aside that fails (any OS error, a folder at
    metadata_corrupt.json say) is logged and the fresh index, with the entry, is
    still written. An index write that fails (any OS error: a folder at the name, a
    permission error, a full or read-only disk) is logged and the call returns
    without raising: the entity file is saved, its entry is not. Blocking: run it on
    the metadata thread (run_metadata_io), where calls do not interleave."""
    try:
        content = read_metadata_text(metadata_path, nofollow)
    except (OSError, ValueError):
        content = ""  # not a file EMHASS wrote: handled as corrupt
    if content is not None:
        try:
            metadata = orjson.loads(content)
            if not isinstance(metadata, dict):
                raise orjson.JSONDecodeError("not an object", "", 0)
        except orjson.JSONDecodeError:
            logger.error(f"Corrupted metadata file found at {metadata_path}. Creating a new one.")
            metadata = {}
            # Quarantine the corrupted file; tolerate it already having been moved
            # by a concurrent process, or not being movable there (a folder at either
            # name): the fresh index is still written when it can be.
            corrupt_path = metadata_path.with_name("metadata_corrupt.json")
            try:
                os.replace(metadata_path, corrupt_path)
            except FileNotFoundError:
                pass
            except OSError as exc:
                logger.error(
                    "The corrupted metadata file could not be set aside as metadata_corrupt.json "
                    "(%s)",
                    type(exc).__name__,
                )
    else:
        metadata = {}
    # Save entity metadata, key = entity_id
    metadata[entity_id] = entry
    # Find lowest frequency to set for continual loop freq
    if metadata.get("lowest_time_step") is None or metadata["lowest_time_step"] > time_step:
        metadata["lowest_time_step"] = time_step
    try:
        state_files.replace_whole_sync(
            metadata_path,
            orjson.dumps(metadata, option=orjson.OPT_INDENT_2)
            .decode()
            .encode(_metadata_encoding()),
            state_files.SHARED_MODE,
        )
    except OSError as exc:
        # Any OS error (a folder at metadata.json, a permission error, a full or
        # read-only disk): the entity file is saved, its entry is not
        logger.error(
            "metadata.json of the saved entities could not be written (%s): the entry of %s "
            "is not saved in it",
            type(exc).__name__,
            entity_id,
        )


header_accept = "application/json"
header_auth = "Bearer"
# The recorder commits in batches (Home Assistant's default commit_interval is 5 s); a change
# this close to the running bucket may not be stored yet and is not counted as missing.
_RECORDER_COMMIT_GRACE = pd.Timedelta(seconds=10)
# Rounding of the timestamps Home Assistant returns for the same change.
_TIMESTAMP_TOLERANCE = pd.Timedelta(seconds=1)
# Each Home Assistant statistics row covers one 5-minute period (period="5minute").
_STATISTICS_PERIOD = pd.Timedelta(minutes=5)
# How far outside the requested period a history row or a statistics row may be dated
# and still be used; the margin is for clocks. The rows set how many time steps EMHASS
# builds, so a row dated in another century would otherwise make the worker allocate
# centuries of time steps. Home Assistant stamps the state it carries into a history
# period at the period's start; an older one keeps that state's own last_changed, so
# the newest row dated before the period is read as the state at its start.
_REPLY_TIME_MARGIN = pd.Timedelta(hours=1)
# The statistics are requested per sensor in spans of this many days, so one reply stays
# far under the WebSocket message limit however long the history (30 days of one
# sensor's 5-minute rows are about 1.5 MB at 175 bytes a row).
_STATISTICS_SPAN = pd.Timedelta(days=30)
# Seconds one statistics request may take, and all of one retrieval together at most
_STATISTICS_REQUEST_TIMEOUT = 30.0
_STATISTICS_TOTAL_TIMEOUT = 300.0
# Seconds all REST history requests of one retrieval may take together (each one at most
# HASS_HISTORY_TIMEOUT, eight at a time): a Home Assistant answering every request just
# inside its own limit would otherwise hold a retrieval for days x sensors / 8 x 120 s.
# The limit grows with the number of requests, 30 s for each eight of them (a request
# that takes a few seconds on a slow recorder still fits), at least 600 s and at most
# 7200 s: see _history_total_timeout.
_HISTORY_TOTAL_TIMEOUT = 600.0
_HISTORY_TOTAL_PER_8 = 30.0
_HISTORY_TOTAL_MAX = 7200.0
# Seconds one publish (publish_data, or one round of continual_publish) may spend posting
# to Home Assistant, each post at most HASS_TIMEOUT. A full publish is a few dozen posts
# that a healthy Home Assistant answers in milliseconds each; 300 s is aiohttp's
# default timeout for a whole request, and keeps a silent Home Assistant from
# holding one publish for an hour (60 posts x 60 s).
_PUBLISH_TOTAL_TIMEOUT = 300.0
# A post is not started with less than this many seconds of the publish left.
_MIN_POST_TIME = 1.0
hass_url = "http://supervisor/core/api"
sensor_prefix = "sensor."

NO_NUMERIC_STATE = (
    "None of the recorded states of {var} in the requested days is a number (a unit written "
    "into the state, say), so its history is not used. The sensor's state must be a plain "
    "number."
)

STATISTICS_TIMED_OUT = (
    "Home Assistant did not answer the statistics requests in time (at most {each:.0f} s "
    "each and {total:.0f} s for all {count} of them)."
)

UNUSABLE_HISTORY = (
    "Home Assistant's history reply for {var} is not in the shape EMHASS reads (a list of "
    "states, each with a state and a last_changed time), so it is not used."
)

HISTORY_TIMED_OUT = (
    "Home Assistant did not answer all history requests in time (at most {total:.0f} s "
    "for all {count} of them), so the history is not used."
)

# The count is of posts not sent, and of the post cut at the deadline, which Home Assistant
# may have received but did not confirm.
PUBLISH_TIMED_OUT = (
    "Posting to Home Assistant took longer than {total:g} s in all for this publish, so "
    "{count} entities were not posted or not confirmed. They are not retried: the next "
    "publish posts every entity again, the battery and grid first."
)


def _history_total_timeout(requests: int) -> float:
    """Seconds all ``requests`` REST history requests of one retrieval may take together:
    min(max(600, ceil(requests / 8) x 30), 7200)."""
    grown = math.ceil(requests / 8) * _HISTORY_TOTAL_PER_8
    return min(max(_HISTORY_TOTAL_TIMEOUT, grown), _HISTORY_TOTAL_MAX)


class _PublishBudget:
    """The time one publish has left for its posts, and how many were not posted."""

    def __init__(self, budget: float) -> None:
        self.budget = budget
        self.deadline = time.monotonic() + budget
        self.not_posted = 0


# The publish in progress in this task (contextvars: an action's publish and a
# continual_publish round on the same RetrieveHass run in their own tasks and do not see
# each other's). None: each post has only its own timeout.
_publish_in_progress: contextvars.ContextVar[_PublishBudget | None] = contextvars.ContextVar(
    "emhass_publish_in_progress", default=None
)


@contextlib.contextmanager
def publishing(logger: logging.Logger, budget: float | None = None):
    """One publish: all its posts to Home Assistant together may take at most ``budget``
    seconds (_PUBLISH_TOTAL_TIMEOUT by default); the posts left after that are not sent,
    and one warning gives their number. Yields the _PublishBudget (its ``not_posted``).
    Inside a publish already in progress, that one goes on (no second budget)."""
    current = _publish_in_progress.get()
    if current is not None:
        yield current
        return
    state = _PublishBudget(_PUBLISH_TOTAL_TIMEOUT if budget is None else budget)
    token = _publish_in_progress.set(state)
    try:
        yield state
    finally:
        _publish_in_progress.reset(token)
        if state.not_posted:
            logger.warning(PUBLISH_TIMED_OUT.format(total=state.budget, count=state.not_posted))


def _is_redirect(status: int) -> bool:
    """True for an HTTP status that asks the client to go elsewhere (not 304, which
    answers a conditional request and names no other place)."""
    return 300 <= status < 400 and status != 304


def _state_as_float(value) -> float:
    """A recorded state as a finite float, or NaN when it is not one."""
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def _numeric_states(states: pd.Series) -> pd.Series:
    """Recorded states as floats: unknown, unavailable, empty, any other text that is not
    a number, and an infinite value all become NaN (no reading)."""
    states = states.replace(["unknown", "unavailable", ""], np.nan)
    try:
        values = states.astype(float)
    except (TypeError, ValueError, OverflowError):
        # One state that is not a number (a text an integration wrote, say) must not fail
        # the whole history: only that row is left without a reading.
        return states.map(_state_as_float).astype(float)
    return values.where(np.isfinite(values))


def _reply_too_big(what: str, limit: int) -> str:
    return _REPLY_TOO_BIG.format(what=what, limit=limit // 2**20)


def _loggable_state(value) -> str:
    """A recorded state for a log line: the number it holds, never the server's text."""
    number = _state_as_float(value)
    return f"{number!r}" if np.isfinite(number) else "a value that is not a finite number"


# What a history row keeps: the two fields EMHASS reads.
_SCALAR_TYPES = (str, int, float)
# An ISO 8601 time with an offset is at most about 35 characters
_MAX_TIME_TEXT = 64
# Home Assistant keeps a state of at most 255 characters
_MAX_STATE_TEXT = 255
# Kept in place of a state that cannot be a reading: a list or an object, or a text
# longer than Home Assistant stores. It counts as a text state (no number).
_NOT_A_STATE = "not a state"


class _HistoryRows:
    """One sensor's history reply for one day as two lists, the state and the
    last_changed text of each row, in Home Assistant's order.

    Iterating gives each row as a {"state", "last_changed"} dict, as the parsed reply had.
    """

    __slots__ = ("changed", "states")

    def __init__(self, states: list, changed: list):
        self.states = states
        self.changed = changed

    def __len__(self) -> int:
        return len(self.states)

    def __iter__(self):
        for state, changed in zip(self.states, self.changed, strict=True):
            yield {"state": state, "last_changed": changed}


def _kept_state(state):
    """A recorded state as it is kept: None (null) stays no reading, a number or a text
    of at most _MAX_STATE_TEXT characters stays as it is, anything else is text."""
    if state is None:
        return None
    if isinstance(state, str):
        return state if len(state) <= _MAX_STATE_TEXT else _NOT_A_STATE
    return state if isinstance(state, _SCALAR_TYPES) else _NOT_A_STATE


def _compact_history_rows(rows: list) -> _HistoryRows:
    """The two fields EMHASS reads of each row; the rest of the parsed reply (attributes,
    any other keys, the row dicts themselves) can be released."""
    return _HistoryRows(
        [_kept_state(row["state"]) for row in rows], [row["last_changed"] for row in rows]
    )


def _history_columns(data) -> tuple[list, list]:
    """(states, last_changed texts) of a history reply: _HistoryRows or a list of rows."""
    if isinstance(data, _HistoryRows):
        return data.states, data.changed
    return [row["state"] for row in data], [row["last_changed"] for row in data]


def _history_day_text(day: pd.Timestamp) -> str:
    """The start of the period the history URL asks for, as the URL writes it."""
    return day.strftime("%Y-%m-%dT%H:%M:%SZ")


def _is_history_shape(rows) -> bool:
    """True when ``rows`` is a list of state dicts, each with a state and a last_changed
    text no longer than a time is."""
    return isinstance(rows, list) and all(
        isinstance(row, dict)
        and "state" in row
        and isinstance(row.get("last_changed"), str)
        and len(row["last_changed"]) <= _MAX_TIME_TEXT
        for row in rows
    )


# Attributes only the sensors EMHASS publishes carry (see publish_data).
EMHASS_SENSOR_ATTRIBUTES = frozenset(
    {"forecasts", "deferrables_schedule", "battery_scheduled_power", "scheduled_forecast"}
)


def _uses_supervisor_api(url: str | None) -> bool:
    """True when ``url`` is the Supervisor proxy URL.

    Any case, surrounding spaces or a trailing slash count. An unset or ``"empty"`` URL does
    not: callers that default it to the Supervisor do that first.
    """
    return canonical_supervisor_url(url) == hass_url


def _influx_string(value) -> str:
    """``value`` escaped for the inside of an InfluxQL single-quoted string."""
    return str(value).replace("\\", "\\\\").replace("'", "\\'")


def _influx_identifier(value) -> str:
    """``value`` escaped for the inside of an InfluxQL double-quoted identifier."""
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


# InfluxDB error messages worth naming in the log. Only these fixed texts are shown,
# never the server's own words.
_KNOWN_DB_ERRORS = (
    "database not found",
    "retention policy not found",
    "authorization failed",
    "user not found",
    "error parsing query",
)


def _upstream_error(exc: BaseException) -> str:
    """Describe a database client error by its type, HTTP status and a known reason.

    The server's reply is left out: it ends up in an action's error response,
    which would let a caller read whatever the configured address answers.
    """
    code = getattr(exc, "status", None) or getattr(exc, "code", None)
    text = type(exc).__name__ + (f" (HTTP {code})" if isinstance(code, int) else "")
    message = str(exc).lower()
    reason = next((known for known in _KNOWN_DB_ERRORS if known in message), None)
    return text + (f": {reason}" if reason else "")


def _unreachable(exc: BaseException) -> bool:
    """True when ``exc`` means no HTTP reply came back: no such name, refused, reset,
    timed out or a failed TLS handshake."""
    if isinstance(exc, (aiohttp.ClientConnectionError, ConnectionError, TimeoutError)):
        return True
    try:
        import requests
    except ImportError:
        return False
    return isinstance(
        exc,
        (
            requests.exceptions.ConnectionError,
            requests.exceptions.Timeout,
            # A reply cut off part way
            requests.exceptions.ChunkedEncodingError,
            requests.exceptions.ContentDecodingError,
        ),
    )


# 4xx replies that say "not now" rather than "never": a request timeout (from a proxy),
# too early, too many requests (InfluxDB Cloud's rate limit, a rate-limiting proxy)
_TRANSIENT_4XX = frozenset({408, 425, 429})


def _refused_query(exc: BaseException) -> bool:
    """True when ``exc`` is a 4xx reply: the server answered and refuses the query. A
    5xx, a 408, 425 or 429 (the query was not run this time), an error inside a 200
    (InfluxDB's query timeout comes so, with no status) or a reply that is not JSON is
    not: the query may have found something had it run."""
    status = _http_status(exc)
    return status is not None and 400 <= status < 500 and status not in _TRANSIENT_4XX


def _could_not_connect(exc: BaseException) -> bool:
    """True when a request to the InfluxDB server failed before it was connected: no such
    name, refused, a connect timeout, a failed TLS handshake or a proxy that would not
    connect. A read timeout, a reset or a reply cut off part way is not: the server
    answered the connection, and the next query may still get through."""
    try:
        import requests
        from urllib3.exceptions import MaxRetryError
    except ImportError:
        return False
    if isinstance(
        exc,
        (
            requests.exceptions.ConnectTimeout,
            requests.exceptions.SSLError,
            requests.exceptions.ProxyError,
        ),
    ):
        return True
    # requests' adapter, with no retries, raises a failure to connect as a
    # ConnectionError of urllib3's MaxRetryError; a reset on a connection it already had
    # comes as a ConnectionError of a ProtocolError
    return isinstance(exc, requests.exceptions.ConnectionError) and any(
        isinstance(arg, MaxRetryError) for arg in exc.args
    )


# The cause of a database failure, for the operator: the error's type and its own text,
# which can hold the server's URL or reply. It goes to this logger only, never to the
# logger an action was given. The web server writes the action log, which a caller can
# read, from app.logger alone (it does not propagate), and this is not a child of it.
db_detail_logger = logging.getLogger("emhass.database")


def _printable(value, limit: int = 300) -> str:
    """``value`` as text for db_detail_logger: control characters escaped, so a server's
    reply cannot start a line of its own on the console, and at most ``limit`` characters."""
    try:
        text = str(value)
    except Exception:  # noqa: BLE001 - only for a log line
        text = "?"
    return repr(text)[1:-1][:limit]


def _http_status(exc: BaseException) -> int | None:
    """The HTTP status a database client error carries, if any."""
    code = getattr(exc, "status", None) or getattr(exc, "code", None)
    return code if isinstance(code, int) else None


def _unexpected_reply(server: str) -> str:
    return f"unexpected reply from the configured {server} server"


def _db_error(exc: BaseException, server: str, level: int = logging.WARNING) -> str:
    """A database failure in fixed words for the action log; the cause goes to
    ``db_detail_logger`` at ``level``.

    Every failure to reach the server reads the same, and so does every reply but a
    401 or 403: which one it was would tell a caller who chose the host whether, and
    what, answers there.
    """
    db_detail_logger.log(
        level, "%s read failed: %s: %s", server, type(exc).__name__, _printable(exc)
    )
    if _unreachable(exc):
        return f"could not reach the configured {server} server"
    if _http_status(exc) in (401, 403):
        return _upstream_error(exc)
    return _unexpected_reply(server)


def _names_the_supervisor(url: str | None) -> bool:
    """True only when ``url`` is the Supervisor proxy URL itself, not when it is unset.

    build_secrets writes that URL out for the add-on, so an unset URL here is not the
    add-on, and outside it "supervisor" is whatever the local DNS answers.
    """
    return str(url or "").strip().rstrip("/").lower() in SUPERVISOR_URLS


# When a var_list entry is an arithmetic expression, every entity it references is
# queried over a window padded this much earlier than the requested start, then sliced
# back. This lets InfluxDB's GROUP BY time() FILL(previous) seed the leading in-window
# buckets from the most recent prior value instead of returning leading NaNs (which would
# misalign two series that update at different phases). A prior value older than this is
# not recovered; the downstream regression absorbs the residual leading gap.
INFLUX_EXPRESSION_LOOKBACK = pd.Timedelta(days=1)

# Upper bound on a constant exponent in an InfluxDB var_list expression. Real energy
# arithmetic never needs large exponents; the cap stops a crafted ``10 ** 1000000`` style
# entry from materializing a multi-megabyte integer and exhausting CPU/memory.
INFLUX_EXPRESSION_MAX_POW_EXPONENT = 1000

# VictoriaMetrics refuses a single /api/v1/query_range call that would return more than
# -search.maxPointsPerTimeseries points (30000 by default). A year at a 15 min step is
# 35040 points, so long training windows are fetched in consecutive chunks of at most
# this many steps each and concatenated.
VM_MAX_POINTS_PER_REQUEST = 10000

# Metric name pattern used to locate a sensor in VictoriaMetrics. The Home Assistant
# InfluxDB integration (which VictoriaMetrics ingests over the InfluxDB line protocol)
# stores the numeric state of a sensor as ``<unit_of_measurement>_value`` with the
# entity id (without its domain) as the ``entity_id`` label, e.g.
# ``W_value{entity_id="power_load", domain="sensor", db="homeassistant"}``. Matching on
# the label and a name regex means EMHASS does not need to know the unit of every sensor.
VM_DEFAULT_METRIC_REGEX = ".+_value"

# A PromQL label name. Unlike a label value it cannot be quoted, so
# ``victoriametrics_entity_label`` is checked against this before it enters a selector.
VM_LABEL_NAME_PATTERN = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")

# Limits on reading the databases, so a server that accepts a connection and never
# answers cannot hold a read open. Constants, not settings. InfluxDB: (connect, read)
# seconds for each request, one attempt per request, and a limit on the whole read
# (the ping, measurement discovery and every query).
INFLUXDB_TIMEOUT_S = (5, 60)
INFLUXDB_RETRIES = 1
INFLUXDB_READ_DEADLINE_S = 300
# The action waits this much longer than the deadline before it gives up on the read,
# shuts its connections and returns; then up to this long for the thread to end, so
# that what it logs stays with this action.
INFLUXDB_DEADLINE_MARGIN_S = 5
INFLUXDB_CUT_GRACE_S = 2
# InfluxDB reads run on threads of their own: one stuck on a slow server cannot take
# the threads asyncio.to_thread uses for everything else. A read waits here when all are
# busy, and its action's wait (deadline plus margin) starts when it is submitted.
_influx_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="emhass-influxdb")
VM_CLIENT_TIMEOUT = aiohttp.ClientTimeout(total=60, connect=10, sock_read=30)


class _InfluxDeadlineExceeded(TimeoutError):
    """The whole InfluxDB read took longer than INFLUXDB_READ_DEADLINE_S, or was cut."""


class _InfluxReadStopped(Exception):
    """The InfluxDB server could not be reached: the rest of the read is not tried."""


# Either ends the whole read, not just the query it was raised in
_INFLUX_READ_ENDED = (_InfluxDeadlineExceeded, _InfluxReadStopped)


class _DbCaUnusable(Exception):
    """The CA bundle a *_verify_ssl setting names was not loaded: no request is made."""


_logged_once: set[str] = set()


def _log_once(topic: str, message: str) -> None:
    """Log ``message`` on db_detail_logger at ERROR, once per process."""
    if topic not in _logged_once:
        _logged_once.add(topic)
        db_detail_logger.error(message)


def _influx_session(seconds: float):
    """A requests session that refuses redirects and keeps every request inside a deadline
    ``seconds`` after its first request (the ping, so loading the client does not count):
    no request starts after it, none may wait past it.

    The read timeout applies to each wait for data, so a server sending a byte at a time
    could still hold a request open past the deadline: ``cut()`` shuts every connection
    the session opened, from any thread, and a read in progress fails at once. That holds
    for TLS and for connections through a proxy (HTTP_PROXY and the like) as well.
    """
    import requests

    # A duplicate of the socket of each connection the session has open: the TLS wrap
    # takes over the socket urllib3 returns (its descriptor becomes -1), but a duplicate
    # still reaches the same connection, so shutting it ends a TLS read or handshake too.
    # One per urllib3 connection object. When the connection closes, or opens a new
    # socket in place, its duplicate is closed as soon as the socket it stands for is:
    # http.client closes a connection whose reply ends it (Connection: close) before
    # that reply's body is read, so the duplicate is kept, and cut() still reaches the
    # body, until then. That is checked at the next connection and at the session's
    # close. So the server sees each connection end soon after urllib3 drops it, and no
    # more duplicates are open than connections are in use. Shut and closed only with
    # ``lock`` held.
    opened = []
    # (duplicate, weak reference to the socket it stands for) of a closed connection
    # whose socket a reply was still being read from
    released = []
    lock = threading.Lock()
    cut_off = threading.Event()
    deadline = []

    def _shut(sock) -> str | None:
        """Shut ``sock`` (``lock`` held); the error's name when it could not be."""
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError as exc:
            # Normal for a connection the server or urllib3 already closed
            return type(exc).__name__
        return None

    def _not_shut(errors):
        for name in filter(None, errors):
            db_detail_logger.debug("InfluxDB connection not shut: %s", name)

    def _still_open(ref) -> bool:
        live = ref() if ref is not None else None
        if live is None:
            return False
        try:
            return live.fileno() != -1
        except Exception:  # noqa: BLE001 - one that cannot say is kept, see _release
            return True

    def _drop(duplicate):
        """Close ``duplicate`` and stop tracking it (``lock`` held)."""
        if duplicate in opened:
            opened.remove(duplicate)
        duplicate.close()

    def _release(connection, live):
        """The duplicate of ``connection``, whose socket ``live`` was, is no longer its
        own: closed now, or once ``live`` is closed (``lock`` held)."""
        duplicate = connection.__dict__.pop("_emhass_dup", None)
        if duplicate is None:
            return
        if live is None:
            _drop(duplicate)
            return
        try:
            ref = weakref.ref(live)
        except TypeError:
            # Cannot tell when that socket closes: the duplicate is kept until the
            # session closes, so a reply still being read can still be cut
            released.append((duplicate, None))
            return
        if _still_open(ref):
            released.append((duplicate, ref))
        else:
            _drop(duplicate)

    def _prune():
        """Close the duplicates whose socket has closed since (``lock`` held)."""
        for item in list(released):
            if item[1] is not None and not _still_open(item[1]):
                released.remove(item)
                _drop(item[0])

    def _tracked_connection(connection_class):
        class _Tracked(connection_class):
            def _new_conn(self):
                # urllib3 reconnects in place: the socket this connection had before
                # is no longer its own
                previous = self.__dict__.get("sock")
                sock = super()._new_conn()
                with lock:
                    _release(self, previous)
                    _prune()
                try:
                    duplicate = sock.dup()
                except Exception:  # noqa: BLE001 - a SOCKS socket may raise anything
                    _log_once(
                        "dup",
                        "An InfluxDB connection cannot be duplicated, so a read on it "
                        "cannot be cut at its deadline",
                    )
                    return sock
                error = None
                with lock:
                    self._emhass_dup = duplicate
                    opened.append(duplicate)
                    if cut_off.is_set():
                        error = _shut(duplicate)
                _not_shut([error])
                return sock

            def close(self):
                live = self.__dict__.get("sock")
                try:
                    super().close()
                finally:
                    with lock:
                        _release(self, live)
                        _prune()

        return _Tracked

    # Pool classes that record their connections, each derived from the class a pool
    # manager already uses (a proxy or SOCKS manager has its own)
    tracked_pools = {}

    def _tracked_pool(pool_class):
        if pool_class in tracked_pools.values():
            return pool_class
        if pool_class not in tracked_pools:
            tracked_pools[pool_class] = type(
                pool_class.__name__,
                (pool_class,),
                {"ConnectionCls": _tracked_connection(pool_class.ConnectionCls)},
            )
        return tracked_pools[pool_class]

    def _track(manager):
        classes = getattr(manager, "pool_classes_by_scheme", None)
        if isinstance(classes, dict):
            manager.pool_classes_by_scheme = {
                scheme: _tracked_pool(pool_class) for scheme, pool_class in classes.items()
            }
        else:
            _log_once(
                "pools",
                "This version of urllib3 has no pool_classes_by_scheme, so a stuck "
                "InfluxDB read cannot be cut at its deadline",
            )
        return manager

    class _Session(requests.Session):
        def request(self, *args, **kwargs):
            if not deadline:
                deadline.append(time.monotonic() + seconds)
            remaining = deadline[0] - time.monotonic()
            if remaining <= 0 or cut_off.is_set():
                raise _InfluxDeadlineExceeded()
            connect, read = kwargs.get("timeout") or INFLUXDB_TIMEOUT_S
            kwargs["timeout"] = (min(connect, remaining), min(read, remaining))
            try:
                return super().request(*args, **kwargs)
            except requests.exceptions.RequestException as exc:
                # A request that failed because the read was cut, or because its wait
                # was the time left to the deadline, ends the whole read: it is not
                # one query the server could not answer
                if (
                    cut_off.is_set()
                    or time.monotonic() >= deadline[0]
                    or (
                        isinstance(exc, requests.exceptions.ConnectTimeout) and remaining <= connect
                    )
                    or (isinstance(exc, requests.exceptions.ReadTimeout) and remaining <= read)
                ):
                    raise _InfluxDeadlineExceeded() from exc
                raise

        def mount(self, prefix, adapter):
            # Every adapter, the InfluxDB client's own included, opens its connections
            # through pools that record them for cut(), directly or through a proxy
            # manager, which requests builds only when a proxy is first used
            super().mount(prefix, adapter)
            if hasattr(adapter, "poolmanager"):
                _track(adapter.poolmanager)
            proxy_manager_for = getattr(adapter, "proxy_manager_for", None)
            if proxy_manager_for is not None:
                adapter.proxy_manager_for = lambda *a, **k: _track(proxy_manager_for(*a, **k))

        def was_cut(self) -> bool:
            return cut_off.is_set()

        def cut(self):
            with lock:
                cut_off.set()
                errors = [_shut(sock) for sock in opened]
            _not_shut(errors)

        def close(self):
            super().close()
            with lock:
                for sock in opened:
                    sock.close()
                opened.clear()
                released.clear()

    session = _Session()
    # A redirect raises instead of being followed: the configured server must
    # not be able to send EMHASS, with its login, to an address of its choosing.
    session.max_redirects = 0
    return session


# Threads running an InfluxDB read that its action no longer waits for
_abandoned_reads: set[int] = set()
_abandoned_lock = threading.Lock()


class _AbandonedReadFilter(logging.Filter):
    """On an action's logger: a line from an InfluxDB read the action stopped waiting for
    goes to db_detail_logger instead. In the action log it would land among the lines of
    a later action, which can fail that action's log check."""

    def filter(self, record):
        # Not on db_detail_logger itself, should it be an action's logger: the line
        # would come back here
        if record.thread not in _abandoned_reads or record.name == db_detail_logger.name:
            return True
        db_detail_logger.log(record.levelno, "After its action returned: %s", record.getMessage())
        return False


_abandoned_read_filter = _AbandonedReadFilter()


class RetrieveHass:
    r"""
    Retrieve data from Home Assistant using the restful API.

    This class allows the user to retrieve data from a Home Assistant instance \
    using the provided restful API (https://developers.home-assistant.io/docs/api/rest/)

    This class methods are:

    - get_data: to retrieve the actual data from hass

    - prepare_data: to apply some data treatment in preparation for the optimization task

    - post_data: Post passed data to hass

    """

    def __init__(
        self,
        hass_url: str,
        long_lived_token: str,
        freq: pd.Timedelta,
        time_zone: timezone,
        params: str,
        emhass_conf: dict,
        logger: logging.Logger,
        get_data_from_file: bool | None = False,
    ) -> None:
        """
        Define constructor for RetrieveHass class.

        :param hass_url: The URL of the Home Assistant instance
        :type hass_url: str
        :param long_lived_token: The long lived token retrieved from the configuration pane
        :type long_lived_token: str
        :param freq: The frequency of the data DateTimeIndexes
        :type freq: pd.TimeDelta
        :param time_zone: The time zone
        :type time_zone: datetime.timezone
        :param params: Configuration parameters passed from data/options.json
        :type params: str
        :param emhass_conf: Dictionary containing the needed emhass paths
        :type emhass_conf: dict
        :param logger: The passed logger object
        :type logger: logging object
        :param get_data_from_file: Select if data should be retrieved from a
        previously saved pickle useful for testing or directly from connection to
        hass database
        :type get_data_from_file: bool, optional

        """
        self.hass_url = hass_url
        self.long_lived_token = long_lived_token
        # The Supervisor token is only for the Supervisor proxy. Never send it to another host.
        if is_supervisor_token_for_another_host(hass_url, long_lived_token):
            logger.error(SUPERVISOR_TOKEN_REFUSED)
            self.long_lived_token = ""
        # The example hass_url is not anyone's Home Assistant. Never send it a token.
        if is_token_for_placeholder(hass_url, self.long_lived_token):
            logger.error(PLACEHOLDER_URL_REFUSED)
            self.long_lived_token = ""
        if isinstance(freq, int | float | str):
            self.freq = pd.Timedelta(minutes=int(freq))
        else:
            self.freq = freq
        self.time_zone = time_zone
        # Buckets of the last REST retrieval where the sensor was unavailable or unknown
        self.unavailable_buckets: dict[str, pd.DatetimeIndex] = {}
        # Per sensor, the last real recorded state and the number of real readings
        # of each bucket, and the buckets holding an unavailable/unknown row, of the
        # last REST retrieval made with record_staleness=True (battery
        # identification, #1073). Empty otherwise.
        self.bucket_last_state: dict[str, pd.Series] = {}
        self.bucket_row_count: dict[str, pd.Series] = {}
        self.marker_buckets: dict[str, pd.DatetimeIndex] = {}
        if (params is None) or (params == "null"):
            self.params = {}
        elif type(params) is dict:
            self.params = params
        else:
            self.params = orjson.loads(params)
        self.emhass_conf = emhass_conf
        self.logger = logger
        self.get_data_from_file = get_data_from_file
        self.var_list = []
        # #1077: opt-in control for attaching the full optimisation horizon to
        # Home Assistant state attributes. Default (unset) keeps the historical
        # behaviour; setting retrieve_hass_conf.publish_horizon_attributes to
        # false keeps HA entities compact (scalar state + normal metadata only)
        # while /api/v1/plan still exposes the complete plan. Resolved once here
        # so every publication path (direct publish, post-optimisation,
        # saved-entity and continual_publish) shares one contract via this
        # RetrieveHass instance.
        self.publish_horizon_attributes = self.params.get("retrieve_hass_conf", {}).get(
            "publish_horizon_attributes", True
        )
        # Check if we should verify SSL certificates (defaults to True)
        self.ssl_verify = None
        # Only a real true turns it off, as the participant API reads it: text such as
        # "false" keeps verification on. The configuration keeps it in retrieve_hass_conf
        # (associations.csv); the root and passed_data places are kept for --params.
        params = self.params or {}
        ssl_no_verify = (
            params.get("retrieve_hass_conf", {}).get("ssl_no_verify") is True
            or params.get("ssl_no_verify") is True
            or params.get("passed_data", {}).get("ssl_no_verify") is True
        )
        if ssl_no_verify:
            self.ssl_verify = False
            self.logger.warning("SSL verification is disabled for Home Assistant connection.")
        # Check websocket activation
        self.use_websocket = self.params.get("retrieve_hass_conf", {}).get("use_websocket", False)
        if self.use_websocket:
            self._client = None
        else:
            self.logger.debug("Websocket integration disabled, using Home Assistant API")
        # Initialize InfluxDB configuration
        # use_* is on only when it is the boolean True (see db_flag); the SSL settings are
        # off only when they are False (see db_tls_setting)
        self.use_influxdb = db_flag(self.params.get("retrieve_hass_conf", {}), "use_influxdb")
        if self.use_influxdb:
            influx_conf = self.params.get("retrieve_hass_conf", {})
            self.influxdb_host = influx_conf.get("influxdb_host", "localhost")
            self.influxdb_port = influx_conf.get("influxdb_port", 8086)
            self.influxdb_username = influx_conf.get("influxdb_username", "")
            self.influxdb_password = influx_conf.get("influxdb_password", "")
            self.influxdb_database = influx_conf.get("influxdb_database", "homeassistant")
            self.influxdb_measurement = influx_conf.get("influxdb_measurement", "W")
            self.influxdb_retention_policy = influx_conf.get("influxdb_retention_policy", "autogen")
            self.influxdb_use_ssl = db_tls_setting(influx_conf, "influxdb_use_ssl")
            # True, False or the path of a CA bundle file or folder, which requests takes
            # as it is. It is loaded on the read's own thread (see _init_influx_client),
            # not here on the event loop; one that cannot be loaded stops the read before
            # anything is sent (as for VictoriaMetrics and the thermal reader)
            self.influxdb_verify_ssl = db_tls_setting(influx_conf, "influxdb_verify_ssl")
            if not is_valid_db_host(self.influxdb_host) or not is_valid_db_port(self.influxdb_port):
                # A path or query in the host or port would send the stored login, and
                # the request, somewhere other than the database server
                self.logger.error(
                    "influxdb_host must be a host name or IP address, without a scheme or "
                    "path, and influxdb_port a port number. InfluxDB is disabled until "
                    "they are fixed."
                )
                self.use_influxdb = False
        if self.use_influxdb:
            warn_if_unverified_ssl(influx_conf, "influxdb", "InfluxDB")
            self.logger.info(
                f"InfluxDB integration enabled: {self.influxdb_host}:{self.influxdb_port}/{self.influxdb_database}"
            )
        else:
            self.logger.debug("InfluxDB integration disabled, using Home Assistant API")
        # Initialize VictoriaMetrics configuration (PromQL/MetricsQL over HTTP, no client lib)
        self.use_victoriametrics = db_flag(
            self.params.get("retrieve_hass_conf", {}), "use_victoriametrics"
        )
        if self.use_victoriametrics:
            vm_conf = self.params.get("retrieve_hass_conf", {})
            self.victoriametrics_host = vm_conf.get("victoriametrics_host", "localhost")
            self.victoriametrics_port = vm_conf.get("victoriametrics_port", 8428)
            self.victoriametrics_username = vm_conf.get("victoriametrics_username", "")
            self.victoriametrics_password = vm_conf.get("victoriametrics_password", "")
            self.victoriametrics_database = vm_conf.get("victoriametrics_database", "")
            self.victoriametrics_metric_regex = (
                vm_conf.get("victoriametrics_metric_regex", "") or VM_DEFAULT_METRIC_REGEX
            )
            self.victoriametrics_entity_label = (
                vm_conf.get("victoriametrics_entity_label", "") or ""
            ).strip()
            if self.victoriametrics_entity_label and not VM_LABEL_NAME_PATTERN.fullmatch(
                self.victoriametrics_entity_label
            ):
                self.logger.error(
                    f"Invalid victoriametrics_entity_label '{self.victoriametrics_entity_label}', "
                    "matching on the entity_id and domain labels instead"
                )
                self.victoriametrics_entity_label = ""
            self.victoriametrics_use_ssl = db_tls_setting(vm_conf, "victoriametrics_use_ssl")
            self.victoriametrics_verify_ssl = db_tls_setting(vm_conf, "victoriametrics_verify_ssl")
            if not is_valid_db_host(self.victoriametrics_host) or not is_valid_db_port(
                self.victoriametrics_port
            ):
                self.logger.error(
                    "victoriametrics_host must be a host name or IP address, without a scheme "
                    "or path, and victoriametrics_port a port number. VictoriaMetrics is "
                    "disabled until they are fixed."
                )
                self.use_victoriametrics = False
        if self.use_victoriametrics:
            warn_if_unverified_ssl(vm_conf, "victoriametrics", "VictoriaMetrics")
            if self.use_influxdb:
                self.logger.warning(
                    "Both use_influxdb and use_victoriametrics are enabled, InfluxDB takes precedence"
                )
            self.logger.info(
                f"VictoriaMetrics integration enabled: {self.victoriametrics_host}:{self.victoriametrics_port}"
            )
        else:
            self.logger.debug("VictoriaMetrics integration disabled")
        # Persistent HTTP session for connection reuse (lazy-initialized)
        self._session: aiohttp.ClientSession | None = None
        self._session_lock = asyncio.Lock()

    async def _server_pin_refusal(self) -> str | None:
        """Why the database get_data would read now may not get its stored login, or
        None: InfluxDB before VictoriaMetrics, as get_data picks them, and only when a
        login is stored for it."""
        if self.use_influxdb:
            kind = "influxdb"
        elif self.use_victoriametrics:
            kind = "victoriametrics"
        else:
            return None
        conf = self.params.get("retrieve_hass_conf", {}) or {}
        if not any(prefix == kind for _, prefix, _ in stored_db_logins(conf)):
            return None
        return await asyncio.to_thread(server_pins.refusal, self.emhass_conf, kind, conf)

    @staticmethod
    def _post_timeout() -> aiohttp.ClientTimeout | None:
        """The timeout of the next post: HASS_TIMEOUT, cut to what is left of the publish
        in progress (publishing), or None when less than _MIN_POST_TIME is left: the post
        is not sent and counts as not posted."""
        publish = _publish_in_progress.get()
        if publish is None:
            return HASS_TIMEOUT
        left = publish.deadline - time.monotonic()
        if left < _MIN_POST_TIME:
            publish.not_posted += 1
            return None
        if left >= HASS_TIMEOUT.total:
            return HASS_TIMEOUT
        return aiohttp.ClientTimeout(
            total=left, sock_connect=HASS_TIMEOUT.sock_connect, sock_read=HASS_TIMEOUT.sock_read
        )

    @staticmethod
    def _cut_by_the_publish(timeout: aiohttp.ClientTimeout) -> bool:
        """True when ``timeout``, a post's timeout that ran out, was cut to what was left of
        the publish in progress and that time is used up: the publish's limit, not the
        post's own (a read gap, say), so the post counts as not posted."""
        publish = _publish_in_progress.get()
        if publish is None or timeout is HASS_TIMEOUT:
            return False
        if time.monotonic() < publish.deadline - _MIN_POST_TIME:
            return False
        publish.not_posted += 1
        return True

    async def _get_session(self) -> aiohttp.ClientSession:
        """
        Get or create a persistent aiohttp session for HTTP requests.

        This enables connection reuse and avoids the overhead of creating
        a new TCP connection + TLS handshake for each request.
        Uses an asyncio.Lock to prevent concurrent callers from creating
        multiple sessions.
        """
        async with self._session_lock:
            if self._session is None or self._session.closed:
                connector = aiohttp.TCPConnector(force_close=True)
                self._session = aiohttp.ClientSession(connector=connector, timeout=HASS_TIMEOUT)
            return self._session

    async def close(self) -> None:
        """
        Close the persistent HTTP session.

        Should be called when the RetrieveHass instance is no longer needed
        to properly release resources.
        """
        async with self._session_lock:
            if self._session is not None and not self._session.closed:
                await self._session.close()
                self._session = None

    async def __aenter__(self) -> Self:
        """Enter async context manager."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Exit async context manager, closing the HTTP session."""
        await self.close()

    async def get_ha_config(self):
        """
        Extract some configuration data from HA.

        :rtype: bool
        """
        # Initialize empty config immediately for safety
        self.ha_config = {}

        # Resolve the token: if empty, fall back to SUPERVISOR_TOKEN env var (injected by HA addon supervisor)
        token = self.long_lived_token
        if not token or token == "empty":
            # Only the Supervisor proxy, named as such, may receive the Supervisor token.
            token = (
                os.getenv("SUPERVISOR_TOKEN", "") if _names_the_supervisor(self.hass_url) else ""
            )
            if token:
                self.logger.debug(
                    "Using SUPERVISOR_TOKEN from environment for HA config retrieval."
                )

        # Resolve the URL: if empty, use the default supervisor URL
        url_to_use = self.hass_url
        if is_unset_hass_url(url_to_use):
            url_to_use = hass_url  # default: http://supervisor/core/api
            # No URL means the Supervisor, which only takes the Supervisor token. Any other
            # token is not sent there (outside the add-on, "supervisor" is whatever answers).
            if token and str(token).strip() != os.getenv("SUPERVISOR_TOKEN", "").strip():
                if is_real_token(token):
                    self.logger.error(HASS_URL_UNSET_REFUSED)
                else:
                    self.logger.info(
                        "No Home Assistant URL set. Using only local configuration file."
                    )
                return True

        # If we still have no token after checking env, skip HA config retrieval
        if not token:
            self.logger.info(
                "No Home Assistant URL or Long Lived Token found. Using only local configuration file."
            )
            return True

        # Use WebSocket if configured
        if self.use_websocket:
            return await self.get_ha_config_websocket()

        self.logger.info("get HA config from rest api.")

        # Set up headers
        headers = {
            "Authorization": header_auth + " " + token,
            "content-type": header_accept,
            **NO_COMPRESSION,
        }

        # Construct the URL (incorporating the PR's helpful checks)
        # The Supervisor API sometimes uses a different path structure
        if _uses_supervisor_api(url_to_use):
            url = hass_url + "/config"
        else:
            # Helpful check for users who forget the trailing slash
            if not url_to_use.endswith("/"):
                self.logger.warning(
                    "The defined HA URL is missing a trailing slash </>. Appending it, but please fix your configuration."
                )
                url_to_use = url_to_use + "/"
            url = url_to_use + "api/config"

        # Attempt the connection using persistent session for connection reuse
        try:
            session = await self._get_session()
            # A redirect is not followed: the token goes to the configured host only
            async with session.get(
                url,
                headers=headers,
                ssl=self.ssl_verify,
                allow_redirects=False,
                timeout=HASS_TIMEOUT,
            ) as response:
                if _is_redirect(response.status):
                    self.logger.error(HASS_REDIRECT_REFUSED)
                    return False
                # Check for HTTP errors (404, 401, 500) before trying to parse JSON
                response.raise_for_status()
                limit = MAX_SMALL_REPLY_BYTES
                data = await read_bounded(response, limit)
                if data is None:
                    self.logger.error(_reply_too_big("configuration", limit))
                    return False
                config = orjson.loads(data)
                if not isinstance(config, dict):
                    self.logger.error(
                        "Home Assistant's configuration reply is not a JSON object, so it "
                        "is not used."
                    )
                    return False
                self.ha_config = config
                return True

        except TimeoutError:
            self.logger.error(f"Unable to obtain configuration from Home Assistant at: {url}")
            self.logger.error(rest_timed_out("the configuration request", HASS_TIMEOUT))
            return False
        except Exception as e:
            # The error's type, and the HTTP status for an HTTP error, so the user knows
            # if it's a Timeout, Connection Refused, or 401 Auth error. Not its text: the
            # reason phrase and any message come from the server.
            status = getattr(e, "status", None)
            detail = f", HTTP {status}" if isinstance(status, int) else ""
            self.logger.error(f"Unable to obtain configuration from Home Assistant at: {url}")
            self.logger.error(f"Error details: {type(e).__name__}{detail}")

            # Helpful hint for Add-on users without confusing Docker users
            if "supervisor" in self.hass_url:
                self.logger.error(
                    "If using the add-on, try setting url and token to 'empty' to force local config."
                )

            return False

    async def list_entities(self, domain: str, unit: str | None = None) -> list[dict] | None:
        """The entities of one domain (and unit of measurement) in Home Assistant.

        ``unit`` may list several units, comma separated ("W,kW"). Each entity is
        ``{"entity_id", "name", "unit"}``, sorted by name. None when Home Assistant cannot
        be read: no token, a redirect, an error status or a reply that is too big.
        """
        if not self.long_lived_token or is_unset_hass_url(self.hass_url):
            return None
        if _uses_supervisor_api(self.hass_url):
            url = hass_url + "/states"
        else:
            url = self.hass_url.rstrip("/") + "/api/states"
        headers = {
            "Authorization": header_auth + " " + self.long_lived_token,
            "content-type": header_accept,
            **NO_COMPRESSION,
        }
        try:
            session = await self._get_session()
            async with session.get(
                url,
                headers=headers,
                ssl=self.ssl_verify,
                allow_redirects=False,
                timeout=HASS_TIMEOUT,
            ) as response:
                if _is_redirect(response.status):
                    self.logger.error(HASS_REDIRECT_REFUSED)
                    return None
                if response.status != 200:
                    self.logger.error(
                        f"Home Assistant returned HTTP {response.status} for the states."
                    )
                    return None
                body = await read_bounded(response, MAX_HISTORY_REPLY_BYTES)
                if body is None:
                    self.logger.error(_reply_too_big("states", MAX_HISTORY_REPLY_BYTES))
                    return None
                states = orjson.loads(body)
        except Exception as e:
            self.logger.error(f"Unable to read the states from Home Assistant: {type(e).__name__}")
            return None
        if not isinstance(states, list):
            return None
        units = set(unit.split(",")) if unit is not None else None
        found = []
        for state in states:
            entity_id = state.get("entity_id") if isinstance(state, dict) else None
            if not isinstance(entity_id, str) or not entity_id.startswith(domain + "."):
                continue
            attributes = state.get("attributes")
            if not isinstance(attributes, dict):
                attributes = {}
            if units is not None:
                unit = attributes.get("unit_of_measurement")
                # a state written through the REST API can hold any type here
                if not isinstance(unit, str) or unit not in units:
                    continue
            if EMHASS_SENSOR_ATTRIBUTES & attributes.keys():
                continue  # one of EMHASS's own forecast sensors, never an input
            name = attributes.get("friendly_name")
            found.append(
                {
                    "entity_id": entity_id,
                    "name": name if isinstance(name, str) else entity_id,
                    "unit": attributes.get("unit_of_measurement"),
                }
            )
        return sorted(found, key=lambda e: e["name"].casefold())

    async def get_ha_config_websocket(self) -> dict[str, Any] | bool:
        """Get Home Assistant configuration.

        :return: The configuration, or False when it could not be read (no answer in \
            time, a closed connection, an error reply or a reply that is not an object).
        """
        try:
            self._client = await get_websocket_client(
                self.hass_url, self.long_lived_token, self.logger
            )
            config = await self._client.get_config()
        except Exception as e:
            # The type only: a close reason or an error reply's text can quote the server
            self.logger.error(
                "EMHASS was unable to obtain configuration data from Home Assistant "
                f"through websocket: {type(e).__name__}"
            )
            return False
        if not isinstance(config, dict):
            self.logger.error(
                "Home Assistant's configuration reply is not a JSON object, so it is not used."
            )
            return False
        self.ha_config = config
        return self.ha_config

    async def get_data(
        self,
        days_list: pd.date_range,
        var_list: list,
        minimal_response: bool | None = False,
        significant_changes_only: bool | None = False,
        test_url: str | None = "empty",
        keep_partial_days: bool = False,
        hold_unchanged_tail: bool = False,
        record_staleness: bool = False,
        keep_websocket_gaps: bool = False,
    ) -> bool:
        r"""
        Retrieve the actual data from hass.

        :param days_list: A list of days to retrieve. The ISO format should be used \
            and the timezone is UTC. The frequency of the data_range should be freq='D'
        :type days_list: pandas.date_range
        :param var_list: The list of variables to retrive from hass. These should \
            be the exact name of the sensor in Home Assistant. \
            For example: ['sensor.home_load', 'sensor.home_pv']
        :type var_list: list
        :param minimal_response: Retrieve a minimal response using the hass \
            restful API (the history is always requested without attributes), \
            defaults to False
        :type minimal_response: bool, optional
        :param significant_changes_only: Retrieve significant changes only \
            using the hass restful API, defaults to False
        :type significant_changes_only: bool, optional
        :param keep_partial_days: Only applies to the REST API path, including \
            when a websocket-configured retrieval falls back to REST. When False \
            (default), a day is dropped for every variable in var_list if any one \
            variable has no data for that day, matching today's behaviour. When \
            True, a day is only dropped if every variable is missing for it; a \
            variable missing on an otherwise-kept day shows up as NaN for that \
            stretch instead. Used by battery self-identification so one stale \
            sensor doesn't cost other sensors days they did have data for. \
            Defaults to False
        :type keep_partial_days: bool, optional
        :param hold_unchanged_tail: Only applies to the REST API path. When True, \
            the last numeric state of the final requested day is held up to the \
            bucket containing now, because Home Assistant only returns a row per \
            recorded state change. The history alone is not evidence that the \
            sensor is still reporting, so enabling this option also requires live \
            Home Assistant ``/api/states`` freshness and recorder-consistency \
            validation for every requested sensor. The two cannot be requested \
            separately, and retrieval fails closed (returns False) when that \
            verification cannot be established. It also records the unavailable \
            buckets in ``unavailable_buckets``; other calls do not. Defaults to False
        :type hold_unchanged_tail: bool, optional
        :param record_staleness: Only applies to the REST API path, including \
            when a websocket-configured retrieval falls back to REST. When True, \
            also records, per sensor, the last real recorded state of each bucket \
            in ``bucket_last_state`` (NaN where the bucket has none; the state row \
            Home Assistant adds at the start of each requested day does not count), \
            the number of real readings in each bucket in ``bucket_row_count`` and \
            the buckets holding an unavailable or unknown row in \
            ``marker_buckets``, all limited to the buckets ``df_final`` holds. \
            ``df_final`` is the same either way. Used by battery \
            self-identification to hold short silences at the last recorded state. \
            All three attributes are emptied at the start of every call. Defaults to False
        :type record_staleness: bool, optional
        :param keep_websocket_gaps: Only applies to the websocket path. When True, \
            a time step with no statistics for a variable stays NaN instead of \
            being filled with the last value, so a stretch without data shows up \
            as a gap, as it does on REST. Used by battery self-identification \
            only; every other caller, including those that set keep_partial_days, \
            gets the forward-filled frame. Defaults to False
        :type keep_websocket_gaps: bool, optional
        :return: The DataFrame populated with the retrieved data from hass
        :rtype: pandas.DataFrame
        """
        # Only a REST retrieval asked to record them fills these (battery
        # identification), so no other call can see a previous call's values.
        self.bucket_last_state = {}
        self.bucket_row_count = {}
        self.marker_buckets = {}
        # A stored database login goes only to a server confirmed for it (server_pins)
        held = await self._server_pin_refusal()
        if held:
            self.logger.error(held)
            return False
        # Use InfluxDB if configured (Prioritize over WebSocket/REST for history)
        if self.use_influxdb:
            return await self._get_data_influxdb_off_loop(days_list, var_list)

        # Use VictoriaMetrics if configured (same role as InfluxDB: long history for ML)
        if self.use_victoriametrics:
            return await self.get_data_victoriametrics(days_list, var_list)

        # Use WebSockets if configured, otherwise use Home Assistant REST API
        if self.use_websocket:
            success = await self.get_data_websocket(
                days_list, var_list, keep_websocket_gaps=keep_websocket_gaps
            )
            if not success:
                self.logger.warning("WebSocket data retrieval failed, falling back to REST API")
                # Fall back to REST API if websocket fails
                return await self._get_data_rest_api(
                    days_list,
                    var_list,
                    minimal_response,
                    significant_changes_only,
                    test_url,
                    keep_partial_days=keep_partial_days,
                    hold_unchanged_tail=hold_unchanged_tail,
                    record_staleness=record_staleness,
                )
            return success

        self.logger.info("Using REST API for data retrieval")
        return await self._get_data_rest_api(
            days_list,
            var_list,
            minimal_response,
            significant_changes_only,
            test_url,
            keep_partial_days=keep_partial_days,
            hold_unchanged_tail=hold_unchanged_tail,
            record_staleness=record_staleness,
        )

    def _build_history_url(
        self,
        day: pd.Timestamp,
        var: str,
        test_url: str,
        minimal_response: bool,
        significant_changes_only: bool,
    ) -> str:
        """Helper to construct the Home Assistant History URL."""
        if test_url != "empty":
            return test_url
        # Format the date with a strict 'Z' suffix instead of '+00:00'
        day_str = _history_day_text(day)
        # Check if using supervisor API or Core API
        if _uses_supervisor_api(self.hass_url):
            base_url = f"{hass_url}/history/period/{day_str}"
        else:
            # Ensure trailing slash for Core API
            if self.hass_url[-1] != "/":
                self.logger.warning(
                    "Missing slash </> at the end of the defined URL, appending a slash but please fix your URL"
                )
                self.hass_url = self.hass_url + "/"
            base_url = f"{self.hass_url}api/history/period/{day_str}"
        # Encoded, so a sensor name cannot add query parameters of its own
        url = f"{base_url}?filter_entity_id={quote(str(var), safe='')}"
        # Always without attributes: EMHASS reads only each row's state and last_changed
        # (about 175 bytes a row instead of the full state object with every attribute).
        # A minimal response only when a caller asks for one: with it Home
        # Assistant may leave out rows that repeat the previous state.
        url += "&no_attributes"
        if minimal_response:
            url += "&minimal_response"
        if significant_changes_only:
            url += "&significant_changes_only"
        return url

    async def _fetch_history_data(
        self,
        session: aiohttp.ClientSession,
        url: str,
        headers: dict,
        var: str,
        day: pd.Timestamp,
        is_first_day: bool,
    ) -> list | bool | None:
        """Helper to execute the HTTP request and return the raw JSON list."""
        try:
            async with session.get(
                url,
                headers=headers,
                ssl=self.ssl_verify,
                allow_redirects=False,
                timeout=HASS_HISTORY_TIMEOUT,
            ) as response:
                # Catch specific HTTP errors before trying to parse the JSON
                if _is_redirect(response.status):
                    self.logger.error(HASS_REDIRECT_REFUSED)
                    return False
                if response.status == 400:
                    self.logger.error(f"Home Assistant returned 400 Bad Request. URL: {url}")
                    return False
                elif response.status == 401:
                    self.logger.error(
                        "Unable to access Home Assistant instance, TOKEN/KEY is invalid or missing"
                    )
                    return False
                elif response.status > 299:
                    self.logger.error(
                        f"Home assistant request GET error: {response.status} for var {var}. URL: {url}"
                    )
                    return False
                # If status is 200 OK, proceed to read and parse
                limit = MAX_HISTORY_REPLY_BYTES
                data = await read_bounded(response, limit)
                if data is None:
                    self.logger.error(_reply_too_big(f"history of {var}", limit))
                    return False
                data_list = orjson.loads(data)
                data = None
        except TimeoutError:
            # Before ClientError: aiohttp's socket timeouts are both. A fixed text, and
            # not the add-on hint below, which is about the URL and the token.
            self.logger.error(
                rest_timed_out(
                    f"the history request for {var} on {day.date()}", HASS_HISTORY_TIMEOUT
                )
            )
            return False
        # The error's type only: its text can quote what the server sent
        except aiohttp.ClientError as e:
            self.logger.error(f"Network error connecting to Home Assistant: {type(e).__name__}")
            self.logger.error("If using addon, try setting url and token to 'empty'")
            return False
        except Exception as e:
            self.logger.error(
                f"Unexpected error retrieving data from Home Assistant: {type(e).__name__}"
            )
            return False
        if not isinstance(data_list, list):
            self.logger.error(UNUSABLE_HISTORY.format(var=var))
            return False
        try:
            rows = data_list[0]
        except IndexError:
            if is_first_day:
                self.logger.debug(
                    f"No history data for sensor: {var} on {day.date()}. "
                    "The sensor may not have existed yet, or days_to_retrieve "
                    "may exceed the available history. Skipping this day."
                )
            else:
                self.logger.debug(
                    f"No history data for sensor: {var} on day: {day.date()}. Skipping this day."
                )
            return None
        if not _is_history_shape(rows):
            self.logger.error(UNUSABLE_HISTORY.format(var=var))
            return False
        # Only the fields EMHASS reads are kept while the other replies come in, as two
        # lists: the rest of the parsed reply is released here.
        return _compact_history_rows(rows)

    async def get_states_between(
        self, entity_id: str, start: datetime, end: datetime
    ) -> list[tuple[datetime, object]] | None:
        """The recorded states of one entity in Home Assistant as (time, state), oldest
        first: the one it had at ``start`` (a whole second), then each change until ``end``.
        None when there are none or they cannot be read."""
        if not self.long_lived_token or is_unset_hass_url(self.hass_url):
            return None
        first = pd.Timestamp(start).tz_convert("UTC")
        url = self._build_history_url(first, entity_id, "empty", True, False)
        # Without an end, Home Assistant stops a day after the start: a day can have 25 hours
        url += f"&end_time={quote(pd.Timestamp(end).tz_convert('UTC').isoformat(), safe='')}"
        headers = {
            "Authorization": header_auth + " " + self.long_lived_token,
            "content-type": header_accept,
        }
        rows = await self._fetch_history_data(
            await self._get_session(), url, headers, entity_id, first, True
        )
        if not rows:
            return None  # logged
        try:
            return parse_states(rows)
        except ValueError:
            self.logger.error(UNUSABLE_HISTORY.format(var=entity_id))
            return None

    def _process_history_dataframe(
        self,
        data: list,
        var: str,
        day: pd.Timestamp,
        is_first_day: bool,
        is_last_day: bool,
        hold_unchanged_tail: bool = False,
        unavailable: list | None = None,
        staleness: list | None = None,
        bucket_rows: list | None = None,
        state_counts: dict | None = None,
    ) -> pd.DataFrame | None:
        """Helper to convert raw data to a resampled DataFrame.

        ``state_counts`` adds up, per sensor, [states that are text (or not finite),
        states that are numbers].

        ``unavailable`` collects the buckets where the sensor was unavailable or unknown.
        ``staleness`` collects the (last real state per bucket, real readings per
        bucket, marker buckets) triple described for ``record_staleness`` in
        :meth:`get_data`. ``bucket_rows`` collects the (time-weighted sum, valid seconds,
        numeric source buckets, occupied source buckets) per day, to merge buckets
        across days and distinguish a numeric prefix estimate from an actual source row.
        """
        # Only the two columns read below: a frame of every key the rows carry would have
        # one column per distinct key, rows x keys cells for a reply of distinct keys.
        states_in, changed_in = _history_columns(data)
        df_raw = pd.DataFrame({"state": states_in, "last_changed": changed_in})
        states_in = changed_in = None
        # Check for empty DataFrame
        if len(df_raw) == 0:
            if is_first_day:
                self.logger.debug(
                    f"Empty dataframe for sensor: {var} on {day.date()}. "
                    "The sensor may not have existed yet. Skipping this day."
                )
            else:
                self.logger.debug(
                    f"Empty dataframe for sensor: {var} on day: {day.date()}. Skipping this day."
                )
            return None
        freq_minutes = self.freq.total_seconds() / 60.0
        expected_count = (60.0 / freq_minutes) * 24.0
        if len(df_raw) < expected_count and not is_last_day:
            self.logger.debug(
                f"sensor: {var} retrieved Dataframe count: {len(df_raw)}, on day: {day}. "
                f"This is less than expected count: {expected_count} (freq: {self.freq})"
            )
        # Process and Resample
        # In UTC (a time without an offset is read as UTC): days answered with different
        # offsets are joined into one index below, and so may rows of one reply.
        changed = pd.DatetimeIndex(
            pd.to_datetime(df_raw["last_changed"], format="ISO8601", utc=True)
        )
        # Only rows of the requested day: the rows' span sets how many buckets the
        # resample below builds, for this day and for every day after it is joined.
        # The day as the request URL names it (its wall time read as UTC).
        day_start = pd.Timestamp(_history_day_text(day))
        before = np.asarray(changed < day_start)
        early = np.asarray(changed < day_start - _REPLY_TIME_MARGIN)
        in_day = ~early & np.asarray(
            changed <= day_start + pd.Timedelta(days=1) + _REPLY_TIME_MARGIN
        )
        all_values = _numeric_states(df_raw["state"])
        carried_position = None
        if before.any() and not np.asarray(changed == day_start).any():
            carried_position = np.flatnonzero(before)[changed[before].argmax()]
            # Keep the carried state separate from the source rows. A recent row keeps
            # its real time for margin weighting; an older one still supplies the start
            # state, but neither is an observation inside this requested day.
            in_day[carried_position] = True
        carried_state = all_values.iloc[carried_position] if carried_position is not None else None
        kept_positions = np.flatnonzero(in_day)
        carried_kept_position = (
            int(np.flatnonzero(kept_positions == carried_position)[0])
            if carried_position is not None
            else None
        )
        if not in_day.all():
            self.logger.warning(
                f"Left out {int((~in_day).sum())} of {len(df_raw)} history rows of {var} "
                f"for {day_start.date()}: they are dated outside the requested day."
            )
        df_raw, changed = df_raw.iloc[kept_positions], changed[kept_positions]
        values = all_values.iloc[kept_positions]
        if not len(df_raw) and carried_state is None:
            return None
        if state_counts is not None:
            # Rows whose state is neither a finite number nor a marker of no reading
            no_reading = df_raw["state"].isna() | df_raw["state"].isin(
                ["unknown", "unavailable", ""]
            )
            counts = state_counts.setdefault(var, [0, 0])
            counts[0] += int((values.isna() & ~no_reading).sum())
            counts[1] += int(values.notna().sum())
        df_tp = pd.DataFrame({var: values.to_numpy()}, index=changed)
        states = df_tp[var].sort_index(kind="stable")
        day_end = day_start + pd.Timedelta(days=1)
        window_states = states[(states.index >= day_start) & (states.index < day_end)]
        if window_states.empty and carried_state is None:
            return None
        last_state = window_states.iloc[-1] if not window_states.empty else np.nan
        clipped_states = df_tp[var]
        if carried_kept_position is not None:
            order = np.r_[
                carried_kept_position, np.delete(np.arange(len(values)), carried_kept_position)
            ]
            raw_index = changed[order].tolist()
            raw_index[0] = day_start
            clipped_states = pd.Series(
                values.iloc[order].to_numpy(), index=pd.DatetimeIndex(raw_index), name=var
            )
        raw_states = clipped_states if staleness is not None else None
        metadata_states = (
            clipped_states.sort_index(kind="stable")
            if carried_kept_position is not None and pd.isna(carried_state)
            else states
        )
        staleness_states = states
        if carried_kept_position is not None and pd.isna(carried_state):
            clipped_marker = pd.Series(
                [np.nan],
                index=pd.DatetimeIndex([day_start], name=states.index.name),
                name=var,
            )
            staleness_states = pd.concat([states, clipped_marker]).sort_index(kind="stable")
        # Weight only time within this requested day. The day-edge bucket is partial
        # when the step does not divide a day; adjacent day's half is merged later.
        core_frame, weighted_sum, valid_seconds = self._time_weighted_resample(
            window_states, day_start, day_end, prefix_state=carried_state
        )
        # A state may still be holding when a bucket crosses this day boundary,
        # even when the day has no row inside that bucket. Preserve that partial
        # contribution so the next day's half can be merged with it.
        if not is_last_day:
            boundary_bucket = day_end.floor(self.freq)
            if boundary_bucket < day_end:
                if window_states.empty:
                    boundary_state = carried_state
                    state_since = day_start
                else:
                    boundary_state = window_states.iloc[-1]
                    state_since = window_states.index[-1]
                if pd.notna(boundary_state) and state_since < boundary_bucket:
                    boundary_seconds = (day_end - boundary_bucket).total_seconds()
                    weighted_sum.loc[boundary_bucket] = (
                        weighted_sum.get(boundary_bucket, 0.0) + boundary_state * boundary_seconds
                    )
                    valid_seconds.loc[boundary_bucket] = (
                        valid_seconds.get(boundary_bucket, 0.0) + boundary_seconds
                    )
        # Preserve the existing one-hour request margin outside the requested day.
        # Complete outside buckets remain available to callers. The final requested
        # day also uses margin rows in its right-edge bucket, which has no next-day
        # request to supply that half.
        outside_rows = (states.index < day_start) | (states.index >= day_end)
        df_tp = core_frame
        if outside_rows.any():
            margin_states = states[
                (states.index >= day_start - _REPLY_TIME_MARGIN)
                & (states.index <= day_end + _REPLY_TIME_MARGIN)
            ]
            margin_frame, _, _ = self._time_weighted_resample(
                margin_states,
                day_start - _REPLY_TIME_MARGIN,
                day_end + _REPLY_TIME_MARGIN + self.freq,
            )
            outside_day = (margin_frame.index + self.freq <= day_start) | (
                margin_frame.index >= day_end
            )
            if carried_kept_position is not None:
                carried_timestamp = changed[carried_kept_position]
                carried_bucket = carried_timestamp.floor(self.freq)
                if carried_bucket + self.freq <= day_start:
                    other_bucket_rows = (
                        (states.index.floor(self.freq) == carried_bucket)
                        & (states.index != carried_timestamp)
                    ).any()
                    if not other_bucket_rows:
                        outside_day &= margin_frame.index != carried_bucket
            df_tp = core_frame.combine_first(margin_frame.loc[outside_day])
            if is_last_day:
                right_boundary = (margin_frame.index < day_end) & (
                    margin_frame.index + self.freq > day_end
                )
                has_margin_rows = (
                    (states.index >= day_end) & (states.index < day_end + self.freq)
                ).any()
                if right_boundary.any() and has_margin_rows:
                    boundary_index = margin_frame.index[right_boundary]
                    df_tp.loc[boundary_index] = margin_frame.loc[boundary_index]
            if is_first_day:
                left_boundary = (margin_frame.index < day_start) & (
                    margin_frame.index + self.freq > day_start
                )
                has_margin_rows = (
                    (states.index >= day_start - self.freq) & (states.index < day_start)
                ).any()
                if left_boundary.any() and has_margin_rows:
                    boundary_index = margin_frame.index[left_boundary]
                    df_tp.loc[boundary_index] = margin_frame.loc[boundary_index]
        last_core_bucket = core_frame.index[-1]
        if bucket_rows is not None:
            numeric_source_buckets = (
                window_states[window_states.notna()].index.floor(self.freq).unique()
            )
            occupied_source_buckets = window_states.index.floor(self.freq).unique()
            bucket_rows.append(
                (weighted_sum, valid_seconds, numeric_source_buckets, occupied_source_buckets)
            )
        if staleness is not None:
            staleness.append(
                self._staleness_buckets(raw_states, staleness_states, df_tp.index, day)
            )
        tail = self._tail_buckets(last_core_bucket, day, is_last_day)
        if unavailable is not None:
            # The bucket holding the day's last instant, which may end after midnight
            day_end = (self._as_utc(day) + pd.Timedelta(days=1)).ceil(self.freq) - self.freq
            after = (
                tail
                if is_last_day
                else pd.date_range(last_core_bucket + self.freq, day_end, freq=self.freq)
            )
            row_means = metadata_states.resample(self.freq, origin="epoch").mean()
            unavailable.append(self._unavailable_buckets(metadata_states, row_means, after))
        tail_state = carried_state if window_states.empty else last_state
        if not hold_unchanged_tail or pd.isna(tail_state) or tail.empty:
            return df_tp
        self.logger.info(
            f"Holding the last state of {var} for {len(tail)} bucket(s) after its last "
            "recorded change: the history cannot show whether the sensor is still reporting."
        )
        return pd.concat([df_tp, pd.DataFrame({var: tail_state}, index=tail)])

    def _time_weighted_resample(
        self,
        states: pd.Series,
        day_start: pd.Timestamp,
        day_end: pd.Timestamp,
        prefix_state: float | None = None,
    ) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
        """Average each observed bucket by how long its numeric state held.

        A bucket with no history rows remains NaN. Inside an observed bucket the
        preceding state contributes only up to its first row; markers end that
        state's interval and never contribute duration themselves. A carried state can
        supply the first bucket's prefix on this private resampling copy without
        becoming a source row elsewhere in history processing.
        """
        if prefix_state is not None:
            prefix_index = pd.DatetimeIndex([day_start])
            prefix_index.name = states.index.name
            prefix = pd.Series([prefix_state], index=prefix_index, name=states.name)
            states = pd.concat([prefix, states])
        if states.empty:
            empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
            return pd.DataFrame({states.name: empty}), empty, empty

        states = states.sort_index(kind="stable")
        # Keep the complete regular grid, including empty buckets between rows.
        bucket_index = states.resample(self.freq, origin="epoch").size().index
        timestamps = states.index.as_unit("ns").asi8
        values = states.to_numpy(dtype=float)
        step_ns = self.freq.value
        bucket_ns = (timestamps // step_ns) * step_ns
        occupied, group_ids = np.unique(bucket_ns, return_inverse=True)

        next_same_bucket = np.r_[bucket_ns[1:] == bucket_ns[:-1], False]
        interval_end = np.where(
            next_same_bucket,
            np.r_[timestamps[1:], timestamps[-1]],
            np.minimum(occupied[group_ids] + step_ns, day_end.value),
        )
        interval_duration = np.maximum(interval_end - timestamps, 0) / 1e9
        numeric = np.isfinite(values) & (interval_duration > 0)
        sums = np.bincount(
            group_ids,
            weights=np.where(numeric, values * interval_duration, 0.0),
            minlength=len(occupied),
        )
        seconds = np.bincount(
            group_ids,
            weights=np.where(numeric, interval_duration, 0.0),
            minlength=len(occupied),
        )

        # Each occupied bucket can inherit the state that was already in force at
        # its start, but only across this bucket's prefix. Empty buckets stay empty.
        first_positions = np.searchsorted(timestamps, occupied, side="left")
        previous_positions = first_positions - 1
        has_previous = previous_positions >= 0
        previous_values = np.full(len(occupied), np.nan, dtype=float)
        previous_values[has_previous] = values[previous_positions[has_previous]]
        prefix_start = np.maximum(occupied, day_start.value)
        prefix_end = timestamps[first_positions]
        prefix_duration = np.maximum(prefix_end - prefix_start, 0) / 1e9
        prefix_numeric = np.isfinite(previous_values) & (prefix_duration > 0)
        sums += np.where(prefix_numeric, previous_values * prefix_duration, 0.0)
        seconds += np.where(prefix_numeric, prefix_duration, 0.0)

        occupied_index = pd.to_datetime(occupied, utc=True)
        weighted_sum = pd.Series(sums, index=occupied_index, name=states.name)
        valid_seconds = pd.Series(seconds, index=occupied_index, name=states.name)
        bucket_mean = (weighted_sum / valid_seconds.where(valid_seconds > 0)).reindex(bucket_index)
        weighted_sum = weighted_sum.reindex(bucket_index, fill_value=0.0)
        valid_seconds = valid_seconds.reindex(bucket_index, fill_value=0.0)
        return bucket_mean.to_frame(), weighted_sum, valid_seconds

    @staticmethod
    def _as_utc(day: pd.Timestamp) -> pd.Timestamp:
        """A requested day as a UTC timestamp; a naive one is read as UTC."""
        day = pd.Timestamp(day)
        return day.tz_localize("UTC") if day.tz is None else day.tz_convert("UTC")

    def _tail_buckets(
        self, last_seen: pd.Timestamp, day: pd.Timestamp, is_last_day: bool
    ) -> pd.DatetimeIndex:
        """Buckets after the last recorded one up to the bucket containing now.

        Home Assistant only returns a row per recorded state change, so nothing is
        recorded after a sensor's last change. Data not belonging to the period
        containing now has no tail. The day's first bucket can start before its
        midnight when the time step does not divide a day.
        """
        day = self._as_utc(day)
        last_bucket = pd.Timestamp.now(tz="UTC").floor(self.freq)
        in_day = day < last_seen + self.freq and last_bucket < day + pd.Timedelta(days=1)
        if not (is_last_day and in_day and last_seen < last_bucket):
            return pd.DatetimeIndex([], tz="UTC")
        return pd.date_range(last_seen + self.freq, last_bucket, freq=self.freq)

    def _unavailable_buckets(
        self, states: pd.Series, resampled: pd.Series, after: pd.DatetimeIndex
    ) -> pd.DatetimeIndex:
        """Buckets without a numeric observation while the state was unavailable/unknown.

        An unavailable state lasts until the next recorded change, so it also covers
        the empty buckets after it, and ``after`` (the buckets this day's frame lacks
        after its last row) when the last recorded state is unavailable. Buckets that
        have a numeric reading of their own are observed and not listed.
        """
        last_unavailable = (
            states.isna().resample(self.freq, origin="epoch").last().astype("boolean")
        )
        carried = last_unavailable.ffill().fillna(False).to_numpy(dtype=bool)
        buckets = resampled.index[resampled.isna().to_numpy() & carried]
        return buckets.append(after) if pd.isna(states.iloc[-1]) else buckets

    def _staleness_buckets(
        self,
        raw_states: pd.Series,
        states: pd.Series,
        buckets: pd.DatetimeIndex,
        day: pd.Timestamp,
    ) -> tuple[pd.Series, pd.Series, pd.DatetimeIndex]:
        """Last real recorded state and number of real readings per bucket, and the
        buckets with a marker row.

        ``raw_states`` is in Home Assistant's row order. Its first row, when stamped
        exactly at the requested day start, is the state Home Assistant carries into
        the period rather than a reading taken then, so it is no real observation and
        is left out of the last states and the counts (its marker, if any, still
        counts). Buckets with no real numeric state are NaN, with a count of 0. Rows
        sharing a timestamp (an attribute-only update) count as one reading.
        """
        real = raw_states
        if len(raw_states) and self._as_utc(raw_states.index[0]) == self._as_utc(day):
            real = raw_states.iloc[1:]
        real = real.dropna().sort_index(kind="stable")
        if real.empty:
            last = pd.Series(np.nan, index=buckets, name=states.name)
            count = pd.Series(0, index=buckets, name=states.name, dtype="int64")
        else:
            last = real.resample(self.freq, origin=buckets[0]).last().reindex(buckets)
            readings = pd.Series(1, index=real.index.unique(), name=states.name, dtype="int64")
            count = (
                readings.resample(self.freq, origin=buckets[0])
                .sum()
                .reindex(buckets, fill_value=0)
                .astype("int64")
            )
        has_marker = (
            states.isna().resample(self.freq, origin="epoch").sum().reindex(buckets, fill_value=0)
        )
        return last, count, buckets[has_marker.to_numpy() > 0]

    async def _fetch_live_state(
        self, session: aiohttp.ClientSession, entity_id: str, headers: dict
    ) -> dict | None:
        """The entity's current state object from ``/api/states``, or None on any failure."""
        if not is_valid_entity_id(entity_id):
            # Not a plain entity id (an expression, say): it must not become a URL path
            self.logger.error(
                f"{entity_id} is not a plain entity id; its freshness cannot be verified."
            )
            return None
        if _uses_supervisor_api(self.hass_url):
            url = f"{hass_url}/states/{entity_id}"
        else:
            url = f"{self.hass_url.rstrip('/')}/api/states/{entity_id}"
        try:
            # Uncompressed, as every call but the history (``headers`` are the history's)
            async with session.get(
                url,
                headers={**headers, **NO_COMPRESSION},
                ssl=self.ssl_verify,
                allow_redirects=False,
                timeout=HASS_TIMEOUT,
            ) as response:
                if _is_redirect(response.status):
                    self.logger.error(HASS_REDIRECT_REFUSED)
                    return None
                if response.status != 200:
                    self.logger.error(
                        f"Home Assistant returned HTTP {response.status} for the live state of "
                        f"{entity_id}; its freshness cannot be verified."
                    )
                    return None
                limit = MAX_SMALL_REPLY_BYTES
                body = await read_bounded(response, limit)
                if body is None:
                    self.logger.error(_reply_too_big(f"live state of {entity_id}", limit))
                    return None
                # orjson: nesting deeper than 1024 is a decode error, not a RecursionError
                live = orjson.loads(body)
        except TimeoutError:
            self.logger.error(
                rest_timed_out(f"the live state request for {entity_id}", HASS_TIMEOUT)
            )
            return None
        except (aiohttp.ClientError, ValueError) as exc:
            self.logger.error(
                f"Could not read the live state of {entity_id} to verify its freshness: "
                f"{type(exc).__name__}"
            )
            return None
        return live if isinstance(live, dict) else None

    async def get_state(self, entity_id: str) -> dict | None:
        """An entity's current state object (state and attributes), or None when unreadable."""
        if not self.long_lived_token or is_unset_hass_url(self.hass_url):
            return None
        headers = {
            "Authorization": header_auth + " " + self.long_lived_token,
            "content-type": header_accept,
        }
        return await self._fetch_live_state(await self._get_session(), entity_id, headers)

    def _live_state_is_fresh(
        self,
        var: str,
        live: dict | None,
        last_recorded: tuple[pd.Timestamp, Any] | None,
        now: pd.Timestamp,
    ) -> bool:
        """Whether the live state shows the sensor still reporting and the recorder up to date.

        Two independent pieces of evidence, both required (a missing or invalid one fails):

        - Reporting: ``last_reported`` (not ``last_changed``/``last_updated``, which stay put
          for an unchanged sensor) lies within the last completed bucket or later, and the
          live state is a finite number. A constant reading passes while the sensor keeps
          reporting it.
        - Recorder: when the live sensor last changed before the running bucket, the newest
          recorded row (the one stamped at the start of the last requested day included)
          must hold the live value, and the live change must not be newer than that row.
          Otherwise the recorder has not persisted a change, however fresh the sensor.
          Home Assistant's history API does not expose ``last_reported``, so this detects
          a recorder that missed a change, not one that is merely idle; a change that
          returns to the recorded value is not visible either.
        """
        if live is None:
            self.logger.error(
                f"No live state for {var}: its reporting freshness cannot be verified, so the "
                "load history is rejected."
            )
            return False
        try:
            value = float(live["state"])
            reported = pd.Timestamp(live["last_reported"])
            changed = pd.Timestamp(live["last_changed"])
        except (KeyError, TypeError, ValueError, OverflowError):
            value = reported = changed = None
        if value is None or not np.isfinite(value) or pd.isna(reported) or pd.isna(changed):
            self.logger.error(
                f"The live state of {var} is not a finite number with valid last_reported and "
                "last_changed timestamps (last_reported needs Home Assistant 2024.3 or newer); "
                "its freshness cannot be verified, so the load history is rejected."
            )
            return False
        reported, changed = self._as_utc(reported), self._as_utc(changed)
        running = now.floor(self.freq)
        if reported < running - self.freq:
            self.logger.error(
                f"{var} stopped reporting: last reported {reported}, but a fresh load history "
                f"needs a report since {running - self.freq}. The load history is rejected."
            )
            return False
        if last_recorded is not None and changed < running - _RECORDER_COMMIT_GRACE:
            recorded_at, recorded_state = last_recorded
            try:
                same_value = bool(np.isclose(float(recorded_state), value, rtol=1e-9, atol=1e-9))
            except (TypeError, ValueError, OverflowError):
                same_value = False
            if not same_value or changed - recorded_at > _TIMESTAMP_TOLERANCE:
                self.logger.error(
                    f"The Home Assistant history of {var} ends at {recorded_at} with "
                    f"{_loggable_state(recorded_state)}, but the sensor changed at {changed} "
                    f"to {value}: the "
                    "recorder has not stored that change. The load history is rejected."
                )
                return False
        return True

    @staticmethod
    def _last_recorded_row(
        results: dict[tuple[int, str], Any], n_days: int, var: str
    ) -> tuple[pd.Timestamp, Any] | None:
        """The newest retrieved row of ``var`` as (``last_changed``, state)."""
        latest = None
        for day_idx in range(n_days):
            for row in results.get((day_idx, var)) or []:
                at = RetrieveHass._as_utc(pd.Timestamp(row["last_changed"]))
                if latest is None or at >= latest[0]:
                    latest = (at, row["state"])
        return latest

    def _merge_straddling_buckets(self, bucket_rows_by_var: dict[str, list]) -> None:
        """Merge the two halves of each bucket that holds rows from two days.

        With a time step that does not divide a day, private sums may include a held
        state from one day even when that day has no source row in the boundary bucket.
        Merge those sums into the bucket only if at least one day's source rows occupy
        it. A bucket listed as unavailable from one day's side is dropped when another
        day has a numeric reading in it.
        """
        observed_buckets_by_var = {}
        occupied_buckets_by_var = {}
        for var, parts in bucket_rows_by_var.items():
            observed = pd.DatetimeIndex([], tz="UTC")
            occupied = pd.DatetimeIndex([], tz="UTC")
            for _, _, numeric_source_buckets, occupied_source_buckets in parts:
                observed = observed.union(numeric_source_buckets)
                occupied = occupied.union(occupied_source_buckets)
            observed_buckets_by_var[var] = observed
            occupied_buckets_by_var[var] = occupied

        duplicated = self.df_final.index.duplicated()
        frame_straddling_buckets = self.df_final.index[duplicated].unique()
        merged = self.df_final[~duplicated].copy() if duplicated.any() else self.df_final.copy()
        for var, parts in bucket_rows_by_var.items():
            sums = pd.concat([total for total, _, _, _ in parts])
            seconds = pd.concat([duration for _, duration, _, _ in parts])
            # A frame can hold a duplicated boundary label even if this variable has a
            # core sum for only one side. Include both sources, then let occupancy decide
            # whether that variable should publish a value for the bucket.
            sum_straddling_buckets = sums.index[sums.index.duplicated()].unique()
            straddling = sum_straddling_buckets.union(frame_straddling_buckets)
            if straddling.empty:
                continue

            occupied = occupied_buckets_by_var[var]
            publish = straddling.intersection(occupied)
            empty = straddling.difference(occupied).intersection(merged.index)
            if not empty.empty:
                merged.loc[empty, var] = np.nan
            if not publish.empty:
                bucket_sums = sums[sums.index.isin(publish)].groupby(level=0).sum()
                bucket_seconds = seconds[seconds.index.isin(publish)].groupby(level=0).sum()
                merged.loc[bucket_seconds.index, var] = bucket_sums / bucket_seconds.where(
                    bucket_seconds > 0
                )
        self.df_final = merged
        for var, buckets in list(self.unavailable_buckets.items()):
            if var in observed_buckets_by_var:
                observed = buckets.isin(observed_buckets_by_var[var])
                self.unavailable_buckets[var] = buckets[~observed]

    async def _get_data_rest_api(
        self,
        days_list: pd.date_range,
        var_list: list,
        minimal_response: bool | None = False,
        significant_changes_only: bool | None = False,
        test_url: str | None = "empty",
        keep_partial_days: bool = False,
        hold_unchanged_tail: bool = False,
        record_staleness: bool = False,
    ) -> bool:
        """Internal method to handle REST API data retrieval."""
        self.logger.info("Retrieve hass get data method initiated...")
        # The history requests go to test_url when one is given, and the live-state check
        # still goes to hass_url: the Supervisor token needs both on the Supervisor proxy.
        to_supervisor = _is_supervisor_url(self.hass_url)
        if test_url is not None and test_url != "empty":
            to_supervisor = to_supervisor and is_supervisor_request_url(test_url)
        # Resolve the token to use for authentication.
        # If long_lived_token is empty or not set, fall back to the SUPERVISOR_TOKEN
        # environment variable injected by Home Assistant when running as an addon.
        token = self.long_lived_token
        if token and token != "empty" and not to_supervisor and holds_supervisor_token(token):
            self.logger.error(SUPERVISOR_TOKEN_REFUSED)
            return False
        if not token or token == "empty":
            # Only the Supervisor proxy, named as such, may receive the Supervisor token.
            use_supervisor_token = to_supervisor and _names_the_supervisor(self.hass_url)
            token = os.getenv("SUPERVISOR_TOKEN", "") if use_supervisor_token else ""
            if token:
                self.logger.debug(
                    "Using SUPERVISOR_TOKEN from environment for REST API authentication."
                )
            else:
                self.logger.error(
                    "No valid authentication token found. Set a long-lived access token for "
                    "this Home Assistant URL (add-on option long_lived_token, the secrets file "
                    "or --key). The add-on's Supervisor token is only used with the Supervisor URL."
                )
                return False
        # The history is asked for gzip compressed (about ten times fewer bytes on the
        # network), and read_bounded counts its size once decompressed. The live-state
        # check below replaces it with NO_COMPRESSION.
        headers = {
            "Authorization": header_auth + " " + token,
            "content-type": header_accept,
            **HISTORY_COMPRESSION,
        }
        var_list = [var for var in var_list if var != ""]
        self.df_final = pd.DataFrame()
        self.unavailable_buckets = {}
        self.bucket_last_state = {}
        self.bucket_row_count = {}
        self.marker_buckets = {}
        # Per sensor, the kept days' (last real state, readings, marker buckets);
        # only collected when record_staleness is on.
        staleness_by_var: dict[str, list] = {}

        days_skipped = 0
        # Per sensor: [text states, numeric states] of the rows used
        state_counts: dict[str, list[int]] = {}
        # Concurrent fetch: run all (day, var) HTTP requests in parallel, bounded
        # by a Semaphore so we don't hammer Home Assistant's recorder. The
        # post-fetch processing (resampling + per-day concat) is then done
        # sequentially to preserve the original day order and the
        # "first-var's resampled index is the day's spine" behaviour.
        max_concurrency = 8
        semaphore = asyncio.Semaphore(max_concurrency)

        async def _fetch_one(day_idx: int, day, var: str):
            url = self._build_history_url(
                day, var, test_url, minimal_response, significant_changes_only
            )
            async with semaphore:
                data = await self._fetch_history_data(
                    session, url, headers, var, day, is_first_day=(day_idx == 0)
                )
            return day_idx, var, data

        # The instant the history is read: a change after the running bucket it starts in
        # is never counted as missing, however long the retrieval takes.
        observed_at = pd.Timestamp.now(tz="UTC")
        async with aiohttp.ClientSession(timeout=HASS_HISTORY_TIMEOUT) as session:
            tasks = [
                _fetch_one(day_idx, day, var)
                for day_idx, day in enumerate(days_list)
                for var in var_list
            ]
            total = _history_total_timeout(len(tasks))
            try:
                fetched = await asyncio.wait_for(asyncio.gather(*tasks), timeout=total)
            except TimeoutError:
                self.logger.error(HISTORY_TIMED_OUT.format(total=total, count=len(tasks)))
                return False

            # Map (day_idx, var) -> data; fail-fast on any False sentinel.
            results: dict[tuple[int, str], Any] = {}
            for day_idx, var, data in fetched:
                if data is False:
                    return False
                results[(day_idx, var)] = data

            if hold_unchanged_tail:
                # ML load retrieval: the history alone cannot show a stopped sensor or a
                # recorder that missed a change, so require live evidence for each sensor.
                for var in var_list:
                    live = await self._fetch_live_state(session, var, headers)
                    try:
                        last_recorded = self._last_recorded_row(results, len(days_list), var)
                    except (TypeError, ValueError):
                        self.logger.error(UNUSABLE_HISTORY.format(var=var))
                        return False
                    if not self._live_state_is_fresh(var, live, last_recorded, observed_at):
                        return False

            partial_days = 0
            # With a step that does not divide a day, the bucket across each midnight
            # holds rows from both days: keep each kept day's per-bucket sums and row
            # counts so the two halves can be merged once every day is in.
            straddles = pd.Timedelta(days=1) % self.freq != pd.Timedelta(0)
            bucket_rows_by_var: dict[str, list] = {}
            for day_idx, day in enumerate(days_list):
                day_frames = []
                day_staleness = {}
                day_bucket_rows = {}
                skip_day = False
                missing_var = False
                for var in var_list:
                    # Fetched concurrently above; just pick the result out
                    data = results.get((day_idx, var))
                    df_resampled = None
                    # Outages are only tracked for the ML opt-in; other callers skip the work.
                    unavailable: list | None = [] if hold_unchanged_tail else None
                    staleness: list | None = [] if record_staleness else None
                    bucket_rows: list | None = [] if straddles else None
                    if data is not None:
                        try:
                            df_resampled = self._process_history_dataframe(
                                data,
                                var,
                                day,
                                is_first_day=(day_idx == 0),
                                is_last_day=(day_idx == len(days_list) - 1),
                                hold_unchanged_tail=hold_unchanged_tail,
                                unavailable=unavailable,
                                staleness=staleness,
                                bucket_rows=bucket_rows,
                                state_counts=state_counts,
                            )
                        except (KeyError, TypeError, ValueError):
                            # A last_changed that is not a time, say: the reply is not
                            # Home Assistant's, so the retrieval fails as for an HTTP error.
                            self.logger.error(UNUSABLE_HISTORY.format(var=var))
                            return False
                    if staleness:
                        day_staleness[var] = staleness[0]
                    if bucket_rows:
                        day_bucket_rows[var] = bucket_rows[0]
                    if unavailable:
                        self.unavailable_buckets[var] = self.unavailable_buckets.get(
                            var, pd.DatetimeIndex([], tz="UTC")
                        ).union(unavailable[0])
                    if df_resampled is None:
                        missing_var = True
                        if not keep_partial_days:
                            skip_day = True
                            break
                        # Keep going: this variable is missing for this day,
                        # but other variables may still have data for it.
                        continue
                    day_frames.append(df_resampled)
                # In default mode this only triggers via skip_day (exact legacy
                # behaviour). In keep_partial_days mode a day is only skipped
                # once every requested variable came back empty for it.
                if skip_day or (keep_partial_days and not day_frames):
                    days_skipped += 1
                    continue
                if keep_partial_days and missing_var:
                    partial_days += 1
                for var, aux in day_staleness.items():
                    staleness_by_var.setdefault(var, []).append(aux)
                for var, rows in day_bucket_rows.items():
                    bucket_rows_by_var.setdefault(var, []).append(rows)
                # Merge the day's per-variable frames on their real resampled
                # indices; a variable missing for this day (kept mode) is just
                # absent from the day's frame, and the cross-day concat below
                # unions columns so it surfaces as a NaN stretch rather than
                # forcing a synthetic index.
                df_day = pd.concat(day_frames, axis=1) if day_frames else pd.DataFrame()
                self.df_final = pd.concat([self.df_final, df_day], axis=0)
        for var, (text, numeric) in state_counts.items():
            if text:
                # Counts only: the states themselves come from the server
                self.logger.warning(
                    f"{text} of {text + numeric} recorded states of {var} are not numbers; "
                    "they are read as missing values, like unavailable."
                )
                if not numeric:
                    self.logger.error(NO_NUMERIC_STATE.format(var=var))
                    return False
        if days_skipped > 0:
            self.logger.warning(
                f"Skipped {days_skipped} of {len(days_list)} days due to missing history data"
            )
        if keep_partial_days and partial_days > 0:
            self.logger.warning(
                f"Kept {partial_days} of {len(days_list)} days with partial data "
                "(one or more variables missing for part of the requested range)"
            )
        if self.df_final.empty:
            self.logger.error(
                "No data was retrieved for any day in the requested range. "
                "Check sensor names and recorder history settings."
            )
            return False

        if straddles:
            self._merge_straddling_buckets(bucket_rows_by_var)
        # Final Cleanup
        if self.df_final.index.nunique() < 2:
            # One time step has no step size to read (set_df_index_freq would raise)
            self.logger.error(
                "The retrieved history holds a single time step, which is not enough "
                "to use. Check sensor names and recorder history settings."
            )
            return False
        self.df_final = set_df_index_freq(self.df_final)
        if self.df_final.index.freq != self.freq:
            self.logger.error(
                f"The inferred freq: {self.df_final.index.freq} from data is not equal "
                f"to the defined freq in passed: {self.freq}"
            )
            return False
        # With keep_partial_days, a variable that returned no data for the
        # entire range is listed here without a matching df_final column, so
        # consumers must key off df_final.columns rather than this list.
        self.var_list = var_list
        # Keep the aux series to the labels df_final holds. Every day is on one
        # grid now, so nothing is expected to fall outside it; the filter stays
        # as a guard for the documented contract.
        final_index = self.df_final.index
        for var, parts in staleness_by_var.items():
            last = pd.concat([last for last, _, _ in parts])
            count = pd.concat([count for _, count, _ in parts])
            if straddles:
                # A bucket across midnight has an entry from each day: the later real
                # state wins (a day with no real state there is skipped) and the
                # readings add up.
                last = last.groupby(level=0).last()
                count = count.groupby(level=0).sum()
            on_final = last.index.isin(final_index)
            if not on_final.all():
                self.logger.debug(
                    f"Staleness data of {var}: {int((~on_final).sum())} of {len(last)} "
                    "buckets are off the history grid and were left out"
                )
            self.bucket_last_state[var] = last[on_final]
            self.bucket_row_count[var] = count[count.index.isin(final_index)]
            markers = parts[0][2].append([m for _, _, m in parts[1:]]).unique().sort_values()
            self.marker_buckets[var] = markers[markers.isin(final_index)]
        return True

    async def get_data_websocket(
        self,
        days_list: pd.date_range,
        var_list: list[str],
        keep_websocket_gaps: bool = False,
    ) -> bool:
        r"""
        Retrieve the actual data from hass.

        :param days_list: A list of days to retrieve. The ISO format should be used \
            and the timezone is UTC. The frequency of the data_range should be freq='D'
        :type days_list: pandas.date_range
        :param var_list: The list of variables to retrive from hass. These should \
            be the exact name of the sensor in Home Assistant. \
            For example: ['sensor.home_load', 'sensor.home_pv']
        :type var_list: list
        :param keep_websocket_gaps: When True, a time step with no statistics for a \
            variable stays NaN instead of being filled with the last value, so a \
            stretch without data shows up as a gap. Used by battery \
            self-identification only. Defaults to False
        :type keep_websocket_gaps: bool, optional
        :return: The DataFrame populated with the retrieved data from hass
        :rtype: pandas.DataFrame
        """
        try:
            self._client = await asyncio.wait_for(
                get_websocket_client(self.hass_url, self.long_lived_token, self.logger),
                timeout=20.0,
            )
        except TimeoutError:
            self.logger.error("WebSocket connection timed out")
            return False
        except Exception as e:
            # The type only: a close reason or an error text can quote the server
            self.logger.error(f"Websocket connection error: {type(e).__name__}")
            return False

        self.var_list = var_list

        # Calculate time range
        start_time = min(days_list).to_pydatetime()
        end_time = datetime.now()
        # Rows dated outside the requested period are not used, and a reply may not hold
        # more rows than its span has 5-minute statistics periods.
        window = (
            self._as_utc(min(days_list)) - _REPLY_TIME_MARGIN,
            pd.Timestamp.now(tz="UTC") + _REPLY_TIME_MARGIN,
        )
        # Spans of at most _STATISTICS_SPAN; the last one ends now.
        first = self._as_utc(min(days_list))
        bounds = list(pd.date_range(first, window[1] - _REPLY_TIME_MARGIN, freq=_STATISTICS_SPAN))
        spans = [
            (lo.to_pydatetime(), hi.to_pydatetime(), hi)
            for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)
        ]
        last_start = bounds[-1].to_pydatetime() if spans else start_time
        spans.append((last_start, end_time, window[1] - _REPLY_TIME_MARGIN))
        requests = len(spans) * len(var_list)
        total_timeout = min(_STATISTICS_REQUEST_TIMEOUT * requests, _STATISTICS_TOTAL_TIMEOUT)

        async def _get_statistics() -> dict[str, Any] | None:
            # One request per sensor and span, so the WebSocket message size limit holds
            # for any number of sensors and days.
            stats: dict[str, Any] = {}
            for var in var_list:
                parts = []
                for lo, hi, hi_utc in spans:
                    reply = await asyncio.wait_for(
                        self._client.get_statistics(
                            start_time=lo,
                            end_time=hi,
                            statistic_ids=[var],
                            period="5minute",
                        ),
                        timeout=_STATISTICS_REQUEST_TIMEOUT,
                    )
                    rows = reply.get(var) if isinstance(reply, dict) else None
                    if rows is None:
                        continue
                    if not isinstance(rows, list):
                        self.logger.warning(f"Statistics of {var} are not a list of rows, not used")
                        continue
                    span = min(hi_utc + _REPLY_TIME_MARGIN, window[1]) - max(
                        self._as_utc(pd.Timestamp(lo)) - _REPLY_TIME_MARGIN, window[0]
                    )
                    # A span that is empty (requested days all in the future) holds none
                    max_rows = max(int(span / _STATISTICS_PERIOD), 0) + 1
                    if len(rows) > max_rows:
                        self.logger.error(
                            f"Home Assistant's statistics reply for {var} has more rows than "
                            f"the requested period holds (at most {max_rows}), so it is not used."
                        )
                        return None
                    # Reduced to one value per start right away, so the parsed reply is
                    # released before the next one is requested
                    parts.append(self._statistics_series(rows, var, window))
                    reply = rows = None
                if parts:
                    joined = pd.concat(parts) if len(parts) > 1 else parts[0]
                    stats[var] = joined.groupby(level=0).mean()
            return stats

        # Try to get statistics data (which contains the actual historical data)
        try:
            # Get statistics data with 5-minute period for good resolution
            t0 = time.time()
            try:
                stats_data = await asyncio.wait_for(_get_statistics(), timeout=total_timeout)
            except TimeoutError:
                self.logger.error(
                    STATISTICS_TIMED_OUT.format(
                        each=_STATISTICS_REQUEST_TIMEOUT, total=total_timeout, count=requests
                    )
                )
                return False
            if stats_data is None:
                return False

            # Convert statistics data to DataFrame
            self.df_final = self._convert_statistics_to_dataframe(
                stats_data, var_list, forward_fill=not keep_websocket_gaps, window=window
            )

            t1 = time.time()
            self.logger.info(f"Statistics data retrieval took {t1 - t0:.2f} seconds")

            return not self.df_final.empty

        except Exception as e:
            # The type only: an error reply's code and message come from the server
            self.logger.error(f"Failed to get data via WebSocket: {type(e).__name__}")
            return False

    def get_data_influxdb(
        self,
        days_list: pd.date_range,
        var_list: list,
        session=None,
    ) -> bool:
        """
        Retrieve data from InfluxDB database.

        This method provides an alternative data source to Home Assistant API,
        enabling longer historical data retention for better machine learning model training.

        :param days_list: A list of days to retrieve data for
        :type days_list: pandas.date_range
        :param var_list: List of variables to retrieve. Each entry is either a plain
            sensor entity id (e.g. ``'sensor.power_a'``) or an arithmetic expression
            combining several timeseries with the ``{{ ... }}`` syntax, for example
            ``"{{'sensor.power_a' - 'sensor.power_b' * 1000}}"``. For an expression every
            referenced entity is queried separately and the operation (``+``, ``-``,
            ``*``, ``/``, ``**``, ``%``, unary ``+``/``-`` and numeric constants only) is
            applied element-wise on the values returned for the matching timestamps.
        :type var_list: list
        :return: Success status of data retrieval
        :rtype: bool
        """
        self.logger.info("Retrieve InfluxDB get data method initiated...")

        # Check for empty inputs
        if not days_list.size:
            self.logger.error("Empty days_list provided")
            return False

        if session is None:
            session = _influx_session(INFLUXDB_READ_DEADLINE_S)
        client = self._init_influx_client(session=session)
        if not client:
            return False
        try:
            return self._read_influx(client, days_list, var_list)
        except _InfluxDeadlineExceeded:
            # When the read was cut, the action that cut it says why
            if not session.was_cut():
                self.logger.error(
                    f"InfluxDB read stopped: it took longer than {INFLUXDB_READ_DEADLINE_S} s"
                )
            return False
        except _InfluxReadStopped:
            self.logger.error(
                "InfluxDB read stopped: could not reach the configured InfluxDB server"
            )
            return False
        finally:
            client.close()

    async def _get_data_influxdb_off_loop(self, days_list: pd.date_range, var_list: list) -> bool:
        """get_data_influxdb on the InfluxDB threads, returning by the deadline.

        The client blocks, so it runs off the event loop, which keeps serving every other
        request while the server is slow or silent. The action, and any lock it holds,
        returns a few seconds after INFLUXDB_READ_DEADLINE_S even if a reply is still
        trickling in: the read's connections are then shut and its thread left to end.
        That wait starts when the read is submitted, so a read still queued behind busy
        threads by then is dropped without running. What the read logs once its action
        has returned goes to db_detail_logger, not to the action's log.
        """
        session = _influx_session(INFLUXDB_READ_DEADLINE_S)
        state = {"thread": None, "abandoned": False}

        def run():
            with _abandoned_lock:
                state["thread"] = threading.get_ident()
                if state["abandoned"]:
                    _abandoned_reads.add(state["thread"])
            try:
                return self.get_data_influxdb(days_list, var_list, session)
            finally:
                with _abandoned_lock:
                    _abandoned_reads.discard(state["thread"])
                    state["thread"] = None

        def abandon():
            session.cut()
            # A read that has not started yet never will
            future.cancel()
            with _abandoned_lock:
                state["abandoned"] = True
                if state["thread"] is not None:
                    _abandoned_reads.add(state["thread"])
            # However it ends, it has been answered for here
            read.add_done_callback(lambda f: f.cancelled() or f.exception())

        add_filter = getattr(self.logger, "addFilter", None)
        if add_filter is not None:
            add_filter(_abandoned_read_filter)  # added once per logger
        # In the request's context, as asyncio.to_thread would run it: a dry run's
        # records then stay with its reply, out of the action log (web_server._dry_run_log)
        future = _influx_executor.submit(contextvars.copy_context().run, run)
        read = asyncio.wrap_future(future)
        try:
            # shield: the read is not cancelled, so it can still be waited on below
            return await asyncio.wait_for(
                asyncio.shield(read), INFLUXDB_READ_DEADLINE_S + INFLUXDB_DEADLINE_MARGIN_S
            )
        except asyncio.CancelledError:
            # Nobody waits for this read any more: end it too
            abandon()
            self.logger.error("InfluxDB read stopped: the action was cancelled")
            raise
        except TimeoutError:
            session.cut()
            future.cancel()
            # A moment for the read to end, so that what it logs stays with this action
            try:
                await asyncio.wait({read}, timeout=INFLUXDB_CUT_GRACE_S)
            except asyncio.CancelledError:
                abandon()
                self.logger.error("InfluxDB read stopped: the action was cancelled")
                raise
            abandon()
            self.logger.error(
                f"InfluxDB read stopped: it took longer than {INFLUXDB_READ_DEADLINE_S} s"
            )
            return False

    def _read_influx(self, client, days_list: pd.date_range, var_list: list) -> bool:
        """The body of get_data_influxdb, with a connected client."""
        # Convert all timestamps to UTC for comparison, then make naive for InfluxDB
        # This ensures we compare actual instants in time, not wall clock times
        # InfluxDB queries expect naive UTC timestamps (with 'Z' suffix). The end is
        # capped at the current time so FILL(previous) cannot create fake future points.
        start_time, requested_end, end_time = self._utc_query_window(days_list)
        total_days = (end_time - start_time).days
        # A measurement whose tag query failed is asked once per read (see
        # _discover_entity_measurement); the next read asks again
        self._failed_tag_measurements = set()

        self.logger.info(f"Retrieving {len(var_list)} sensors over {total_days} days from InfluxDB")
        self.logger.debug(f"Time range: {start_time} to {end_time}")
        if end_time < requested_end:
            self.logger.debug(f"End time capped at current time (requested: {requested_end})")

        # Collect dataframes for every variable (plain sensors and expression outputs).
        # Plain sensors and expression entities use separate caches: plain sensors are queried
        # over the requested window (the same query as before, now de-duplicated through the
        # cache), expression entities over a padded window so leading buckets can be
        # forward-filled (see _build_influx_expression_df).
        sensor_dfs = []
        sensor_cache: dict[str, pd.DataFrame | None] = {}
        expr_entity_cache: dict[str, pd.DataFrame | None] = {}
        failed_variables: list[str] = []

        for variable in filter(None, var_list):
            if self._is_influx_expression(variable):
                df_variable = self._build_influx_expression_df(
                    client, variable, start_time, end_time, expr_entity_cache
                )
                if df_variable is None or df_variable.empty:
                    failed_variables.append(variable)
                    continue
            else:
                if variable not in sensor_cache:
                    sensor_cache[variable] = self._fetch_sensor_data(
                        client, variable, start_time, end_time
                    )
                df_variable = sensor_cache[variable]
                if df_variable is None:
                    # Preserve existing behavior: a missing plain sensor is skipped, not
                    # treated as a hard failure. Only expressions abort the retrieval, since
                    # they cannot be evaluated when a referenced entity has no data.
                    continue

            sensor_dfs.append(df_variable)

        if failed_variables:
            self.logger.error(
                f"InfluxDB expression evaluation failed for: {sorted(set(failed_variables))}"
            )
            return False

        return self._assemble_timeseries_source_df(sensor_dfs, var_list, "InfluxDB")

    def _assemble_timeseries_source_df(
        self, sensor_dfs: list[pd.DataFrame], var_list: list, source: str
    ) -> bool:
        """Merge per-variable frames from an external time series database into df_final.

        Shared by the InfluxDB and VictoriaMetrics paths so both produce the exact same
        frame shape: one column per var_list entry on a complete ``self.freq`` index
        spanning the earliest to the latest retrieved timestamp (UTC).
        """
        if not sensor_dfs:
            self.logger.error(f"No data retrieved from {source}")
            return False

        # Create complete time index covering all sensors
        global_min_time = min(df.index.min() for df in sensor_dfs)
        global_max_time = max(df.index.max() for df in sensor_dfs)
        complete_index = pd.date_range(start=global_min_time, end=global_max_time, freq=self.freq)
        self.df_final = pd.DataFrame(index=complete_index)

        # Merge all sensor dataframes
        for df_sensor in sensor_dfs:
            self.df_final = pd.concat([self.df_final, df_sensor], axis=1)

        # Set frequency and validate with error handling
        try:
            self.df_final = set_df_index_freq(self.df_final)
        except Exception as e:
            self.logger.error(
                f"Exception occurred while setting DataFrame index frequency: {type(e).__name__}"
            )
            return False

        if self.df_final.index.freq != self.freq:
            self.logger.warning(
                f"{source} data frequency ({self.df_final.index.freq}) differs from expected ({self.freq})"
            )

        self.var_list = var_list
        self.logger.info(f"{source} data retrieval completed: {self.df_final.shape}")
        return True

    @staticmethod
    def _utc_query_window(
        days_list: pd.date_range,
    ) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
        """Return (start, requested_end, end) as naive UTC timestamps for a days_list.

        ``end`` is ``requested_end`` capped at the current time so no future buckets are
        requested (a forward-fill would otherwise fabricate data points).
        """
        start_time = pd.Timestamp(days_list[0])
        if start_time.tz is not None:
            start_time = start_time.tz_convert("UTC").tz_localize(None)
        requested_end = pd.Timestamp(days_list[-1]) + pd.Timedelta(days=1)
        if requested_end.tz is not None:
            requested_end = requested_end.tz_convert("UTC").tz_localize(None)
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
        return start_time, requested_end, min(now, requested_end)

    async def get_data_victoriametrics(
        self,
        days_list: pd.date_range,
        var_list: list,
    ) -> bool:
        """
        Retrieve data from a VictoriaMetrics instance.

        VictoriaMetrics accepts the InfluxDB line protocol for writes (so the standard Home
        Assistant ``influxdb`` integration can feed it) but is queried with PromQL /
        MetricsQL over its HTTP API, so the InfluxDB (InfluxQL) path cannot be reused. This
        method fills the same role as :meth:`get_data_influxdb`: an alternative to the Home
        Assistant recorder offering a much longer history for machine learning model training.

        Every sensor is fetched with ``avg_over_time(<selector>[<step>])`` through
        ``/api/v1/query_range`` at ``step = optimization_time_step`` and produces the same
        DataFrame shape as the InfluxDB and Home Assistant paths (UTC index, one column per
        var_list entry). The metric is located by the ``entity_id`` label plus a metric
        name regex (default ``.+_value``), see :meth:`_vm_selector`.

        :param days_list: A list of days to retrieve data for
        :type days_list: pandas.date_range
        :param var_list: List of variables to retrieve. As for InfluxDB, each entry is
            either a plain sensor entity id or a ``{{ ... }}`` arithmetic expression over
            several entities (see :meth:`get_data_influxdb`).
        :type var_list: list
        :return: Success status of data retrieval
        :rtype: bool
        """
        self.logger.info("Retrieve VictoriaMetrics get data method initiated...")

        if not days_list.size:
            self.logger.error("Empty days_list provided")
            return False

        start_time, requested_end, end_time = self._utc_query_window(days_list)
        total_days = (end_time - start_time).days
        self.logger.info(
            f"Retrieving {len(var_list)} sensors over {total_days} days from VictoriaMetrics"
        )
        self.logger.debug(f"Time range: {start_time} to {end_time}")
        if end_time < requested_end:
            self.logger.debug(f"End time capped at current time (requested: {requested_end})")

        # Work out every entity to fetch up front so all HTTP calls can run concurrently.
        # Plain sensors are fetched over the requested window; entities referenced by an
        # expression over a window padded by INFLUX_EXPRESSION_LOOKBACK (the expression
        # builder slices them back and forward-fills the leading buckets).
        failed_variables: list[str] = []
        plain_sensors: list[str] = []
        expression_entities: list[str] = []
        for variable in filter(None, var_list):
            if self._is_influx_expression(variable):
                try:
                    _, entities, _ = self._extract_influx_expression_entities(variable)
                except ValueError:
                    self.logger.exception(f"Invalid VictoriaMetrics expression '{variable}'")
                    failed_variables.append(variable)
                    continue
                expression_entities.extend(e for e in entities if e not in expression_entities)
            elif variable not in plain_sensors:
                plain_sensors.append(variable)

        if not await self._vm_load_ca():
            return False
        padded_start = start_time - INFLUX_EXPRESSION_LOOKBACK
        semaphore = asyncio.Semaphore(4)

        async def _fetch_one(session, entity, window_start):
            async with semaphore:
                return await self._fetch_sensor_data_vm(session, entity, window_start, end_time)

        async with aiohttp.ClientSession(timeout=VM_CLIENT_TIMEOUT) as session:
            fetched = await asyncio.gather(
                *[_fetch_one(session, s, start_time) for s in plain_sensors],
                *[_fetch_one(session, e, padded_start) for e in expression_entities],
            )
        sensor_cache = dict(zip(plain_sensors, fetched[: len(plain_sensors)], strict=True))
        expression_raw = dict(zip(expression_entities, fetched[len(plain_sensors) :], strict=True))

        def _prefetched(_client, entity, _start, _end):
            return expression_raw.get(entity)

        # Assemble in var_list order, mirroring get_data_influxdb: a missing plain sensor is
        # skipped, a failing expression aborts the retrieval.
        sensor_dfs: list[pd.DataFrame] = []
        expr_entity_cache: dict[str, pd.DataFrame | None] = {}
        for variable in filter(None, var_list):
            if self._is_influx_expression(variable):
                if variable in failed_variables:
                    continue
                df_variable = self._build_influx_expression_df(
                    None,
                    variable,
                    start_time,
                    end_time,
                    expr_entity_cache,
                    fetch_fn=_prefetched,
                )
                if df_variable is None or df_variable.empty:
                    failed_variables.append(variable)
                    continue
            else:
                df_variable = sensor_cache.get(variable)
                if df_variable is None:
                    continue
            sensor_dfs.append(df_variable)

        if failed_variables:
            self.logger.error(
                f"VictoriaMetrics expression evaluation failed for: {sorted(set(failed_variables))}"
            )
            return False

        return self._assemble_timeseries_source_df(sensor_dfs, var_list, "VictoriaMetrics")

    def _vm_base_url(self) -> str:
        """Base URL of the VictoriaMetrics HTTP API."""
        scheme = "https" if self.victoriametrics_use_ssl else "http"
        return f"{scheme}://{self.victoriametrics_host}:{self.victoriametrics_port}"

    def _vm_auth_headers(self) -> dict[str, str]:
        """HTTP headers authenticating against VictoriaMetrics.

        Empty when no username is configured. Otherwise a ``Basic`` ``Authorization`` header
        encoded as latin-1, matching the encoding EMHASS has always sent. It is built with
        ``base64`` since ``aiohttp.encode_basic_auth`` only exists in aiohttp >= 3.14.

        Raises:
            ValueError: if the credentials cannot be encoded. The message never contains
                the username, password or token.
        """
        if not self.victoriametrics_username:
            return {}
        if ":" in self.victoriametrics_username:
            raise ValueError("victoriametrics_username must not contain a colon")
        credentials = f"{self.victoriametrics_username}:{self.victoriametrics_password or ''}"
        try:
            token = base64.b64encode(credentials.encode("latin1")).decode("ascii")
        except UnicodeEncodeError:
            raise ValueError(
                "victoriametrics_username/password must be encodable as latin-1"
            ) from None
        return {"Authorization": f"Basic {token}"}

    async def _vm_load_ca(self) -> bool:
        """Load the CA bundle victoriametrics_verify_ssl names, once, off the event loop
        (see db_aiohttp_ssl). False, with a fixed line in the action log, when it cannot
        be used: VictoriaMetrics is then not contacted."""
        if not self.victoriametrics_use_ssl or not isinstance(self.victoriametrics_verify_ssl, str):
            return True
        if getattr(self, "_vm_ca_context", None) is None:
            self._vm_ca_context = await db_aiohttp_ssl(
                self.victoriametrics_verify_ssl, "victoriametrics_verify_ssl"
            )
        if self._vm_ca_context is None:
            self.logger.error(db_ca_unusable("VictoriaMetrics"))
            return False
        return True

    def _vm_ssl(self):
        """aiohttp ``ssl`` argument: False disables certificate verification over HTTPS,
        a context checks the certificate against the CA bundle victoriametrics_verify_ssl
        names, as _vm_load_ca loaded it. Raises _DbCaUnusable for a bundle that was not
        loaded: it is never loaded here, on the event loop, and never replaced by the
        default CAs."""
        if not self.victoriametrics_use_ssl:
            return None
        if self.victoriametrics_verify_ssl is False:
            return False
        if isinstance(self.victoriametrics_verify_ssl, str):
            context = getattr(self, "_vm_ca_context", None)
            if context is None:
                raise _DbCaUnusable()
            return context
        return None

    def _vm_selector(self, sensor: str) -> str:
        """Build the PromQL series selector locating ``sensor`` in VictoriaMetrics.

        Data written by the Home Assistant InfluxDB integration lands as
        ``<unit_of_measurement>_value{entity_id="<object_id>", domain="<domain>", db="<database>"}``.
        EMHASS configuration only knows the entity id, not the unit, so the metric name is
        matched with ``victoriametrics_metric_regex`` (default ``.+_value``) and the entity
        with its ``entity_id`` (object id) and ``domain`` labels. ``victoriametrics_database``
        adds a ``db`` label filter when set (VictoriaMetrics attaches it from the ``?db=``
        write parameter unless started with ``-influxSkipDatabaseLabel``).

        When ``victoriametrics_entity_label`` is set, the full entity id (domain included)
        is matched against that one label instead. That is the layout of series scraped
        from the Home Assistant Prometheus integration, e.g.
        ``homeassistant_sensor_power_w{entity="sensor.power_load", domain="sensor"}``.
        """

        def _quote(value: str) -> str:
            return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

        if self.victoriametrics_entity_label:
            matchers = [
                f"{self.victoriametrics_entity_label}={_quote(sensor)}",
                f"__name__=~{_quote(self.victoriametrics_metric_regex)}",
            ]
        else:
            domain, _, entity_id = sensor.rpartition(".")
            matchers = [
                f"entity_id={_quote(entity_id)}",
                f"__name__=~{_quote(self.victoriametrics_metric_regex)}",
            ]
            if domain:
                matchers.append(f"domain={_quote(domain)}")
        if self.victoriametrics_database:
            matchers.append(f"db={_quote(self.victoriametrics_database)}")
        return "{" + ",".join(matchers) + "}"

    async def _vm_query_range(
        self,
        session: aiohttp.ClientSession,
        query: str,
        start_s: int,
        end_s: int,
        step_s: int,
    ) -> list[dict] | None:
        """Run one ``/api/v1/query_range`` call and return the matrix result list.

        Returns None on any HTTP, network or query error (already logged).
        """
        url = f"{self._vm_base_url()}/api/v1/query_range"
        params = {"query": query, "start": start_s, "end": end_s, "step": step_s}
        try:
            headers = self._vm_auth_headers()
        except ValueError as e:
            self.logger.error(f"Invalid VictoriaMetrics credentials: {e}")
            return None
        try:
            ssl_arg = self._vm_ssl()
        except _DbCaUnusable:
            self.logger.error(db_ca_unusable("VictoriaMetrics"))
            return None
        try:
            # Redirects are not followed: the configured server must not be able to send
            # EMHASS, with its credentials, to an address and path of its choosing.
            async with session.get(
                url,
                params=params,
                headers=headers,
                ssl=ssl_arg,
                allow_redirects=False,
            ) as response:
                body = await response.read()
                if response.status == 401:
                    self.logger.error(
                        "VictoriaMetrics returned 401 Unauthorized, check victoriametrics_username/password"
                    )
                    return None
                if response.status == 403:
                    self.logger.error(
                        "VictoriaMetrics returned 403 Forbidden, check victoriametrics_username/password"
                    )
                    return None
                if response.status > 299:
                    # Neither the status nor the length of the reply: they would let a
                    # caller probe the server
                    db_detail_logger.warning(
                        "VictoriaMetrics read failed: HTTP %s", response.status
                    )
                    self.logger.error(
                        f"VictoriaMetrics query failed: {_unexpected_reply('VictoriaMetrics')}"
                    )
                    return None
                payload = orjson.loads(body)
        except (aiohttp.ClientError, TimeoutError) as e:
            # The total timeout raises TimeoutError, not a ClientError.
            # Neither the URL nor the kind of connection error: see _db_error
            self.logger.error(
                f"Network error connecting to VictoriaMetrics: {_db_error(e, 'VictoriaMetrics')}"
            )
            return None
        except (orjson.JSONDecodeError, ValueError) as e:
            db_detail_logger.warning(
                "VictoriaMetrics read failed: %s: %s", type(e).__name__, _printable(e)
            )
            self.logger.error(
                f"VictoriaMetrics query failed: {_unexpected_reply('VictoriaMetrics')}"
            )
            return None
        if not isinstance(payload, dict) or payload.get("status") != "success":
            detail = payload.get("error") if isinstance(payload, dict) else None
            db_detail_logger.warning(
                "VictoriaMetrics read failed: the reply is not a success: %s",
                _printable(detail),
            )
            self.logger.error(
                f"VictoriaMetrics query failed: {_unexpected_reply('VictoriaMetrics')}"
            )
            return None
        return payload.get("data", {}).get("result", [])

    @staticmethod
    def _to_epoch_seconds(ts: pd.Timestamp) -> int:
        """Epoch seconds of a timestamp, treating a naive timestamp as UTC."""
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return int(ts.timestamp())

    async def _fetch_sensor_data_vm(
        self,
        session: aiohttp.ClientSession,
        sensor: str,
        start_time: pd.Timestamp,
        end_time: pd.Timestamp,
    ) -> pd.DataFrame | None:
        """Fetch one sensor from VictoriaMetrics resampled to ``self.freq``.

        The series is evaluated with ``avg_over_time(<selector>[step])`` on a grid aligned
        to whole steps. At evaluation time ``t`` that rollup covers ``(t - step, t]``, so the
        returned timestamps are shifted back by one step to label each bucket by its
        start, matching the InfluxDB ``GROUP BY time()`` and the pandas ``resample`` paths.
        Empty buckets are forward-filled like InfluxDB's ``FILL(previous)``: leading buckets
        before the first sample stay absent (no backward fill), and the last known state is
        held through every eligible bucket up to (but not including) ``end_time``, matching
        the half-open query interval ``[start_time, end_time)``.
        """
        self.logger.debug(f"Retrieving sensor: {sensor}")
        step_s = int(self.freq.total_seconds())
        if step_s <= 0:
            self.logger.error(f"Invalid optimization time step for VictoriaMetrics: {self.freq}")
            return None
        query = f"avg_over_time({self._vm_selector(sensor)}[{step_s}s])"
        self.logger.debug(f"VictoriaMetrics query: {query}")

        # Align the grid on whole steps; the first evaluation point is the end of the
        # first bucket that starts at (or after) start_time.
        aligned_start = (self._to_epoch_seconds(start_time) // step_s) * step_s
        first_eval = aligned_start + step_s
        last_eval = self._to_epoch_seconds(end_time)
        if last_eval < first_eval:
            self.logger.warning(f"Requested window for {sensor} is shorter than one step")
            return None

        # Chunk long windows to stay under VictoriaMetrics' max points per request.
        series_values: dict[str, list] = {}
        chunk_span = VM_MAX_POINTS_PER_REQUEST * step_s
        chunk_start = first_eval
        while chunk_start <= last_eval:
            chunk_end = min(chunk_start + chunk_span - step_s, last_eval)
            result = await self._vm_query_range(session, query, chunk_start, chunk_end, step_s)
            if result is None:
                return None
            for item in result:
                labels = item.get("metric", {})
                # MetricsQL keeps __name__ through avg_over_time; a plain PromQL backend
                # drops it, so fall back to the full label set as the series key.
                name = labels.get("__name__") or ",".join(
                    f"{k}={v}" for k, v in sorted(labels.items())
                )
                series_values.setdefault(name, []).extend(item.get("values", []))
            chunk_start = chunk_end + step_s

        if not series_values:
            self.logger.warning(f"No data found in VictoriaMetrics for entity: {sensor}")
            return None
        if len(series_values) > 1:
            # Several metrics matched: the sensor changed unit at some point (e.g. W -> kW).
            # Keep the one with the most samples rather than mixing units.
            # The metric names and labels are the server's: count them, don't print them
            self.logger.warning(
                f"Entity '{sensor}' matches several VictoriaMetrics metrics "
                f"({len(series_values)}), keeping the one with the most samples. "
                "Set victoriametrics_metric_regex to pin the metric."
            )
        _, values = max(series_values.items(), key=lambda kv: len(kv[1]))
        if not values:
            self.logger.warning(f"No data found in VictoriaMetrics for entity: {sensor}")
            return None
        self.logger.info(f"Retrieved {len(values)} data points for {sensor}")

        df_sensor = pd.DataFrame(values, columns=["time", sensor])
        df_sensor["time"] = pd.to_datetime(
            df_sensor["time"].astype("int64") - step_s, unit="s", utc=True
        )
        df_sensor = df_sensor.set_index("time")
        df_sensor[sensor] = pd.to_numeric(df_sensor[sensor], errors="coerce")
        duplicated = df_sensor.index.duplicated()
        if duplicated.any():
            # Only happens when several series came back under one key (backend dropped the
            # metric names): the samples overlap and cannot be told apart, keep the first.
            self.logger.warning(
                f"Entity '{sensor}': {int(duplicated.sum())} duplicate timestamps in the "
                "VictoriaMetrics result (overlapping series without a metric name), "
                "keeping the first value of each"
            )
        df_sensor = df_sensor[~duplicated].sort_index()
        # FILL(previous): complete the grid from the first sample through the last bucket
        # strictly before end_time (the query window is the half-open interval
        # [start_time, end_time)), holding the most recent state through any trailing
        # buckets that got no new sample. Leading buckets before the first sample are
        # intentionally left absent (no backward fill).
        last_bucket = pd.to_datetime(last_eval - step_s, unit="s", utc=True)
        full_index = pd.date_range(df_sensor.index.min(), last_bucket, freq=self.freq)
        df_sensor = df_sensor.reindex(full_index).ffill()
        df_sensor.index.name = "time"
        self.logger.debug(f"Successfully retrieved {len(df_sensor)} data points for '{sensor}'")
        return df_sensor

    def _is_influx_expression(self, variable: str) -> bool:
        """Check if a var_list entry uses the arithmetic expression syntax: ``{{ ... }}``."""
        stripped = variable.strip() if isinstance(variable, str) else ""
        return stripped.startswith("{{") and stripped.endswith("}}")

    def _extract_influx_expression_entities(
        self, expression: str
    ) -> tuple[str, list[str], dict[str, str]]:
        """Replace quoted entity IDs in an expression with safe variable tokens.

        Example::

            "{{'sensor.a' - 'sensor.b' * 1000}}"
            -> ("_v0 - _v1 * 1000", ["sensor.a", "sensor.b"], {"_v0": "sensor.a", "_v1": "sensor.b"})

        A repeated entity reuses its token (so it is only queried once).
        """
        expression_body = expression.strip()[2:-2].strip()
        quoted_entity = r"'([^']+)'|\"([^\"]+)\""
        if not re.search(quoted_entity, expression_body):
            raise ValueError("Expression does not contain quoted entity IDs.")

        entities: list[str] = []
        token_to_entity: dict[str, str] = {}
        entity_to_token: dict[str, str] = {}

        def replace_entity(match: re.Match[str]) -> str:
            entity = match.group(1) or match.group(2)
            if entity not in entity_to_token:
                token = f"_v{len(entity_to_token)}"
                entity_to_token[entity] = token
                token_to_entity[token] = entity
                entities.append(entity)
            return entity_to_token[entity]

        parsed_expression = re.sub(quoted_entity, replace_entity, expression_body)
        return parsed_expression, entities, token_to_entity

    def _build_influx_expression_df(
        self,
        client,
        expression: str,
        start_time: pd.Timestamp,
        end_time: pd.Timestamp,
        entity_cache: dict[str, pd.DataFrame | None],
        fetch_fn=None,
    ) -> pd.DataFrame | None:
        """Fetch the referenced entities and evaluate an arithmetic var_list expression.

        Returns a single-column DataFrame named after the ``expression`` string, or None if
        the expression is invalid or any referenced entity returned no data. Each entity is
        queried over a window padded by ``INFLUX_EXPRESSION_LOOKBACK`` and sliced back to
        ``[start_time, end_time)`` so the leading buckets are forward-filled from the most
        recent prior value, keeping series that update at different phases aligned.

        ``fetch_fn(client, entity, start, end)`` defaults to the InfluxDB fetcher; the
        VictoriaMetrics path passes its own so the same expression syntax works there.
        """
        if fetch_fn is None:
            fetch_fn = self._fetch_sensor_data
        try:
            parsed_expression, entities, token_to_entity = self._extract_influx_expression_entities(
                expression
            )
        except ValueError:
            self.logger.exception(f"Invalid InfluxDB expression '{expression}'")
            return None

        padded_start = start_time - INFLUX_EXPRESSION_LOOKBACK
        start_aware = (
            start_time.tz_localize("UTC")
            if start_time.tzinfo is None
            else start_time.tz_convert("UTC")
        )

        series_mapping: dict[str, pd.Series] = {}
        for token, entity in token_to_entity.items():
            if entity not in entity_cache:
                df_entity = fetch_fn(client, entity, padded_start, end_time)
                if df_entity is not None:
                    df_entity = df_entity.loc[df_entity.index >= start_aware]
                entity_cache[entity] = df_entity
            df_entity = entity_cache[entity]
            if df_entity is None or df_entity.empty:
                self.logger.error(
                    f"InfluxDB expression '{expression}' references entity '{entity}' "
                    "which returned no data"
                )
                return None
            series_mapping[token] = df_entity[entity]

        try:
            expression_result = self._evaluate_influx_expression(parsed_expression, series_mapping)
        except (TypeError, ValueError, SyntaxError, ArithmeticError, RecursionError, MemoryError):
            # A malformed or pathological entry (deep nesting, integer overflow, a dtype mismatch
            # raising TypeError, division by zero, ...) must fail the retrieval cleanly rather than
            # propagate out and abort the whole optimization.
            self.logger.exception(f"Failed to evaluate InfluxDB expression '{expression}'")
            return None

        self.logger.debug(f"Evaluated InfluxDB expression '{expression}' with entities: {entities}")
        return pd.DataFrame({expression: expression_result})

    def _evaluate_influx_expression(
        self, parsed_expression: str, series_mapping: dict[str, pd.Series]
    ) -> pd.Series:
        """Safely evaluate an arithmetic expression over pandas Series and numeric constants.

        Only the arithmetic operators ``+ - * / ** %``, unary ``+``/``-`` and int/float
        constants are allowed; entity tokens resolve to their fetched Series. Any other AST
        node (attribute access, calls, subscripts, comparisons, bare names, booleans, ...)
        raises ValueError, so a crafted var_list entry cannot reach arbitrary code.
        """
        tree = ast.parse(parsed_expression, mode="eval")

        binary_operators = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.Mod: operator.mod,
        }
        unary_operators = {
            ast.UAdd: operator.pos,
            ast.USub: operator.neg,
        }

        def eval_node(node):
            if isinstance(node, ast.Expression):
                return eval_node(node.body)
            if isinstance(node, ast.BinOp):
                op_type = type(node.op)
                if op_type not in binary_operators:
                    raise ValueError(f"Unsupported binary operator: {op_type.__name__}")
                left = eval_node(node.left)
                right = eval_node(node.right)
                # Guard against a huge integer power exhausting CPU/memory. Cap BOTH operands:
                # a large exponent (``_v0 ** 1e6``) and a large base built by a chained power
                # (``(10 ** 1000) ** 100``) are both rejected before the expensive computation.
                if op_type is ast.Pow:
                    for operand in (left, right):
                        if (
                            isinstance(operand, (int, float))
                            and not isinstance(operand, bool)
                            and abs(operand) > INFLUX_EXPRESSION_MAX_POW_EXPONENT
                        ):
                            raise ValueError(
                                "Power operand magnitude too large in InfluxDB expression"
                            )
                return binary_operators[op_type](left, right)
            if isinstance(node, ast.UnaryOp):
                op_type = type(node.op)
                if op_type not in unary_operators:
                    raise ValueError(f"Unsupported unary operator: {op_type.__name__}")
                return unary_operators[op_type](eval_node(node.operand))
            if isinstance(node, ast.Name):
                if node.id not in series_mapping:
                    raise ValueError(f"Unknown entity token in expression: {node.id}")
                return series_mapping[node.id]
            if isinstance(node, ast.Constant):
                value = node.value
                # bool is a subclass of int; reject it so True/False can't silently mean 1/0
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Unsupported constant type: {type(value).__name__}")
                return value
            raise ValueError(f"Unsupported expression element: {type(node).__name__}")

        result = eval_node(tree)
        if not isinstance(result, pd.Series):
            raise ValueError("Expression must produce a pandas Series result.")
        return result

    def _init_influx_client(self, session=None):
        """Initialize InfluxDB client connection.

        Every request the client makes, the ping included, ends by the deadline of
        ``session`` (from _influx_session; by default a new one, so
        INFLUXDB_READ_DEADLINE_S from the ping).
        """
        try:
            from influxdb import InfluxDBClient
        except ImportError:
            self.logger.error("InfluxDB client not installed. Install with: pip install influxdb")
            return None

        if self.influxdb_use_ssl and isinstance(self.influxdb_verify_ssl, str):
            # Loaded here, on the read's own thread: a path that blocks (a stale network
            # mount) holds this read, bounded by its action's wait, not the event loop.
            # One that cannot be loaded stops the read: no request, so no login, is sent.
            if db_ca_context(self.influxdb_verify_ssl, "influxdb_verify_ssl") is None:
                self.logger.error(db_ca_unusable("InfluxDB"))
                return None
        if session is None:
            session = _influx_session(INFLUXDB_READ_DEADLINE_S)
        client = None
        try:
            client = InfluxDBClient(
                host=self.influxdb_host,
                port=self.influxdb_port,
                username=self.influxdb_username or None,
                password=self.influxdb_password or None,
                database=self.influxdb_database,
                ssl=self.influxdb_use_ssl,
                verify_ssl=self.influxdb_verify_ssl,
                timeout=INFLUXDB_TIMEOUT_S,
                retries=INFLUXDB_RETRIES,
                session=session,
            )
            # Test connection
            client.ping()
            self.logger.debug(
                f"Successfully connected to InfluxDB at {self.influxdb_host}:{self.influxdb_port}"
            )

            # Initialize measurement cache
            if not hasattr(self, "_measurement_cache"):
                self._measurement_cache = {}

            return client
        except Exception as e:
            self.logger.error(f"Failed to connect to InfluxDB: {_db_error(e, 'InfluxDB')}")
            if client is not None:
                client.close()
            return None

    def _shown_measurement(self, measurement) -> str:
        """A measurement name for the log: the configured one by name, any other (it
        came from the server, and the log can end up in an action's reply) not."""
        if measurement == getattr(self, "influxdb_measurement", None):
            return repr(measurement)
        return "found on the server"

    def _discover_entity_measurement(self, client, entity_id: str) -> str | None:
        """Auto-discover which measurement contains the given entity.

        When a SHOW TAG VALUES it needs fails in any way but a refusal (see
        _refused_query): no reply (a read timeout, a reset, a reply cut off part way: the
        query is skipped, see _could_not_connect), a 5xx, a 408 or 429, a reply that is
        not JSON (one cut off with no length given), or an error inside a 200 (InfluxDB's
        own query timeout), that measurement is returned, not cached, and its SELECT
        decides (see _fetch_sensor_data): data there means it is the first measurement
        in the search order to hold the entity, which is what the tag query would have
        found; no data skips the sensor. Neither a later measurement that also holds it
        (a sensor whose unit changed is in both, read 1000 times off from the other) nor
        the default measurement is taken. Such a measurement is remembered for the rest
        of the read: a later sensor that gets to it is sent to it the same way, without
        asking again. A refusal is passed over as before, so a server that refuses SHOW
        TAG VALUES still falls back to the default measurement; so is an empty reply,
        which is how a measurement without the entity answers.
        """
        # Check cache first
        if entity_id in self._measurement_cache:
            return self._measurement_cache[entity_id]
        # The measurements whose tag query failed in this read (see _read_influx)
        failed = self.__dict__.setdefault("_failed_tag_measurements", set())

        try:
            # Get all available measurements
            measurements_query = "SHOW MEASUREMENTS"
            measurements_result = client.query(measurements_query)
            measurements = [m["name"] for m in measurements_result.get_points()]

            # Priority order: check common sensor types first
            priority_measurements = ["EUR/kWh", "€/kWh", "W", "EUR", "€", "%", "A", "V"]
            all_measurements = priority_measurements + [
                m for m in measurements if m not in priority_measurements
            ]

            self.logger.debug(
                f"Searching for entity '{entity_id}' across {len(measurements)} measurements"
            )

            # Search for entity in each measurement
            for measurement in all_measurements:
                if measurement not in measurements:
                    continue  # Skip if measurement doesn't exist
                if measurement in failed:
                    return measurement

                try:
                    # Use SHOW TAG VALUES to get all entity_ids in this measurement
                    tag_query = (
                        f'SHOW TAG VALUES FROM "{_influx_identifier(measurement)}" '
                        'WITH KEY = "entity_id"'
                    )
                    self.logger.debug(
                        f"Checking measurement {self._shown_measurement(measurement)}"
                    )
                    result = client.query(tag_query)
                    points = list(result.get_points())

                    # Check if our target entity_id is in the tag values
                    for point in points:
                        if point.get("value") == entity_id:
                            self.logger.debug(
                                f"Found entity '{entity_id}' in measurement "
                                f"{self._shown_measurement(measurement)}"
                            )
                            # Cache the result
                            self._measurement_cache[entity_id] = measurement
                            return measurement

                except _INFLUX_READ_ENDED:
                    raise
                except Exception as query_error:
                    self.logger.debug(
                        f"Tag query failed for measurement {self._shown_measurement(measurement)}: "
                        f"{_db_error(query_error, 'InfluxDB', logging.DEBUG)}"
                    )
                    # Only a server that cannot be connected to ends the read. A 4xx
                    # says the server refuses the query: the next measurement is
                    # searched. On any other failure the measurements after this one
                    # cannot say where the entity is first: this one's SELECT decides
                    if _could_not_connect(query_error):
                        raise _InfluxReadStopped() from None
                    if _refused_query(query_error):
                        continue
                    failed.add(measurement)
                    return measurement

        except _INFLUX_READ_ENDED:
            # Ends the whole read, not just this entity's discovery: no query on the
            # default measurement of a server that cannot be reached
            raise
        except Exception as e:
            self.logger.error(
                f"Error discovering measurement for entity {entity_id!r}: "
                f"{_db_error(e, 'InfluxDB')}"
            )
            if _unreachable(e):
                raise _InfluxReadStopped() from None

        # Fallback to default measurement if not found
        self.logger.warning(
            f"Entity '{entity_id}' not found in any measurement, using default: {self.influxdb_measurement}"
        )
        return self.influxdb_measurement

    def _build_influx_query_for_measurement(
        self, entity_id: str, measurement: str, start_time, end_time
    ) -> str:
        """Build InfluxQL query for specific measurement and entity."""
        # Convert frequency to InfluxDB interval
        freq_minutes = int(self.freq.total_seconds() / 60)
        interval = f"{freq_minutes}m"

        # Format times properly for InfluxDB
        start_time_str = start_time.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_time_str = end_time.strftime("%Y-%m-%dT%H:%M:%SZ")

        # Every value is escaped, so a sensor name or a saved setting cannot end the
        # string or identifier and add statements of its own.
        database = _influx_identifier(self.influxdb_database)
        retention_policy = _influx_identifier(self.influxdb_retention_policy)
        measurement_id = _influx_identifier(measurement)
        # Use FILL(previous) instead of FILL(linear) for compatibility with open-source InfluxDB
        query = f"""
        SELECT mean("value") AS "mean_value"
        FROM "{database}"."{retention_policy}"."{measurement_id}"
        WHERE time >= '{start_time_str}'
        AND time < '{end_time_str}'
        AND "entity_id"='{_influx_string(entity_id)}'
        GROUP BY time({interval}) FILL(previous)
        """
        return query

    def _build_influx_query(self, sensor: str, start_time, end_time) -> str:
        """Build InfluxQL query for sensor data retrieval (legacy method)."""
        # Convert sensor name: sensor.sec_pac_solar -> sec_pac_solar
        entity_id = (
            sensor.replace(sensor_prefix, "") if sensor.startswith(sensor_prefix) else sensor
        )

        # Use default measurement (for backward compatibility)
        return self._build_influx_query_for_measurement(
            entity_id, self.influxdb_measurement, start_time, end_time
        )

    def _fetch_sensor_data(self, client, sensor: str, start_time, end_time):
        """Fetch and process data for a single sensor with auto-discovery."""
        self.logger.debug(f"Retrieving sensor: {sensor}")

        # Clean sensor name (remove sensor. prefix if present)
        entity_id = (
            sensor.replace(sensor_prefix, "") if sensor.startswith(sensor_prefix) else sensor
        )

        # Auto-discover which measurement contains this entity
        measurement = self._discover_entity_measurement(client, entity_id)
        # Not found by a tag query but sent there after one failed: no data means the
        # entity may be in a later measurement, which is not taken
        unconfirmed = self._measurement_cache.get(entity_id) != measurement and (
            measurement in self.__dict__.get("_failed_tag_measurements", ())
        )
        if not measurement:
            self.logger.warning(f"Entity '{entity_id}' not found in any InfluxDB measurement")
            return None

        try:
            query = self._build_influx_query_for_measurement(
                entity_id, measurement, start_time, end_time
            )
            # Not the query text: it names a measurement the server may have supplied
            self.logger.debug(
                f"InfluxDB query for {entity_id!r} in measurement "
                f"{self._shown_measurement(measurement)}"
            )

            # Execute query
            result = client.query(query)
            points = list(result.get_points())

            if not points:
                if unconfirmed:
                    self.logger.error(
                        f"InfluxDB sensor {entity_id!r} skipped: a query looking for its "
                        "measurement failed"
                    )
                    return None
                self.logger.warning(
                    f"No data found for entity: {entity_id} in measurement "
                    f"{self._shown_measurement(measurement)}"
                )
                return None

            self.logger.info(f"Retrieved {len(points)} data points for {sensor}")

            # Create DataFrame from points
            df_sensor = pd.DataFrame(points)

            # Convert time column and set as index with timezone awareness
            df_sensor["time"] = pd.to_datetime(df_sensor["time"], utc=True)
            df_sensor.set_index("time", inplace=True)

            # Rename value column to original sensor name
            if "mean_value" in df_sensor.columns:
                df_sensor = df_sensor[["mean_value"]].rename(columns={"mean_value": sensor})
            else:
                self.logger.error(
                    f"Expected 'mean_value' column not found for {sensor} in measurement "
                    f"{self._shown_measurement(measurement)}"
                )
                return None

            # Handle non-numeric data with NaN ratio warning
            df_sensor[sensor] = pd.to_numeric(df_sensor[sensor], errors="coerce")

            # Check proportion of NaNs and log warning if high
            nan_count = df_sensor[sensor].isna().sum()
            total_count = len(df_sensor[sensor])
            if total_count > 0:
                nan_ratio = nan_count / total_count
                if nan_ratio > 0.2:
                    self.logger.warning(
                        f"Entity '{entity_id}' has {nan_count}/{total_count} ({nan_ratio:.1%}) non-numeric values coerced to NaN."
                    )

            self.logger.debug(
                f"Successfully retrieved {len(df_sensor)} data points for '{entity_id}' "
                f"from measurement {self._shown_measurement(measurement)}"
            )
            return df_sensor

        except _INFLUX_READ_ENDED:
            raise
        except Exception as e:
            self.logger.error(
                f"Failed to query entity {entity_id!r} from measurement "
                f"{self._shown_measurement(measurement)}: "
                f"{_db_error(e, 'InfluxDB')}"
            )
            # Only a server that cannot be connected to ends the read: a timeout or a
            # reset on this query skips this sensor, as a missing sensor is skipped
            if _could_not_connect(e):
                raise _InfluxReadStopped() from None
            return None

    def _validate_sensor_list(self, target_list: list, list_name: str) -> list:
        """Helper to validate that config lists only contain known sensors."""
        if not isinstance(target_list, list):
            return []
        valid_items = [item for item in target_list if item in self.var_list]
        removed = set(target_list) - set(valid_items)
        for item in removed:
            self.logger.warning(
                f"Sensor '{item}' in {list_name} not found in self.var_list and has been removed."
            )
        return valid_items

    def _process_load_column_renaming(
        self, var_load: str, load_negative: bool, skip_renaming: bool
    ) -> bool:
        """Helper to handle the sign flip and renaming of the main load column."""
        if skip_renaming:
            return True
        try:
            # Apply the correct sign to load power
            if load_negative:
                self.df_final[var_load + "_positive"] = -self.df_final[var_load]
            else:
                self.df_final[var_load + "_positive"] = self.df_final[var_load]
            self.df_final.drop([var_load], inplace=True, axis=1)
            # Update var_list to reflect the renamed column
            self.var_list = [var.replace(var_load, var_load + "_positive") for var in self.var_list]
            self.logger.debug(f"prepare_data var_list updated after rename: {self.var_list}")
            return True
        except KeyError as e:
            self.logger.error(
                f"Variable '{var_load}' was not found in DataFrame columns: {list(self.df_final.columns)}. "
                f"This is typically because no data could be retrieved from Home Assistant or InfluxDB. Error: {e}"
            )
            return False
        except ValueError:
            self.logger.error(
                "sensor.power_photovoltaics and sensor.power_load_no_var_loads should not be the same"
            )
            return False

    def _map_variable_names(
        self, target_list: list, var_load: str, skip_renaming: bool, param_name: str
    ) -> list | None:
        """Helper to map old variable names to new ones (if renaming occurred)."""
        if not target_list:
            # Dynamic Warning Message
            # Don't hardcode "sensor_power_photovoltaics". Use the actual parameter name.
            self.logger.warning(f"The list of sensors for parameter '{param_name}' is empty.")
            self.logger.warning(
                f"Please verify that the sensors defined in '{param_name}' match "
                "the sensors connected to EMHASS."
            )
            return None
        new_list = []
        for string in target_list:
            if not skip_renaming:
                # Exact Match Logic
                # Prevent dangerous substring replacements (e.g. 'sensor.power' inside 'sensor.power_meter')
                if string == var_load:
                    new_list.append(var_load + "_positive")
                else:
                    new_list.append(string)
            else:
                new_list.append(string)
        return new_list

    def prepare_data(
        self,
        var_load: str,
        load_negative: bool,
        set_zero_min: bool,
        var_replace_zero: list[str],
        var_interp: list[str],
        skip_renaming: bool = False,
        protected_columns: list[str] | None = None,
    ) -> bool:
        r"""
        Apply some data treatment in preparation for the optimization task.

        :param var_load: The name of the variable for the household load consumption.
        :type var_load: str
        :param load_negative: Set to True if the retrived load variable is \
            negative by convention, defaults to False
        :type load_negative: bool, optional
        :param set_zero_min: A special treatment for a minimum value saturation \
            to zero. Values below zero are replaced by nans, defaults to True
        :type set_zero_min: bool, optional
        :param var_replace_zero: A list of retrived variables that we would want \
            to replace nans with zeros, defaults to None
        :type var_replace_zero: list, optional
        :param var_interp: A list of retrived variables that we would want to \
            interpolate nan values using linear interpolation, defaults to None
        :type var_interp: list, optional
        :param protected_columns: Columns excluded from the ``set_zero_min`` \
            clip and zero-to-nan replacement, for signed data that must keep \
            both directions (e.g. battery power) or legitimate zero readings \
            (e.g. a measured 0% state of charge). All other treatment \
            (timezone conversion, duplicate-index cleanup) still applies to \
            them, defaults to None
        :type protected_columns: list, optional
        :return: The DataFrame populated with the retrieved data from hass and \
            after the data treatment
        :rtype: pandas.DataFrame

        """
        self.logger.debug("prepare_data self.var_list=%s", self.var_list)
        self.logger.debug("prepare_data var_load=%s", var_load)
        # Filter Missing Sensors
        # Entries not present in the fetched data are dropped from the repair
        # lists (debug-logged only). What got dropped is recorded so the end of
        # this method can warn if the drop left unrepaired NaNs behind (#1084).
        dropped_replace_zero = []
        if var_replace_zero:
            # Optional: Log if we are dropping items to help debugging
            dropped_replace_zero = [x for x in var_replace_zero if x not in self.var_list]
            if dropped_replace_zero:
                self.logger.debug(
                    f"Sensors in 'sensor_replace_zero' not found in data: {dropped_replace_zero}"
                )
            var_replace_zero = [x for x in var_replace_zero if x in self.var_list]
        dropped_interp = []
        if var_interp:
            dropped_interp = [x for x in var_interp if x not in self.var_list]
            if dropped_interp:
                self.logger.debug(
                    f"Sensors in 'sensor_linear_interp' not found in data: {dropped_interp}"
                )
            var_interp = [x for x in var_interp if x in self.var_list]
        # Rename Load Columns (Handle sign change)
        if not self._process_load_column_renaming(var_load, load_negative, skip_renaming):
            return False
        # Apply Zero Saturation (Min value clipping)
        if set_zero_min:
            protected = [c for c in (protected_columns or []) if c in self.df_final.columns]
            if not protected:
                self.df_final.clip(lower=0.0, inplace=True, axis=1)
                self.df_final.replace(to_replace=0.0, value=np.nan, inplace=True)
            else:
                unprotected = [c for c in self.df_final.columns if c not in protected]
                self.df_final[unprotected] = self.df_final[unprotected].clip(lower=0.0)
                self.df_final[unprotected] = self.df_final[unprotected].replace(
                    to_replace=0.0, value=np.nan
                )
        # Map Variable Names (Update lists to match new column names)
        # Only call mapping if the list is not empty to avoid spurious warnings
        new_var_replace_zero = None
        if var_replace_zero:
            new_var_replace_zero = self._map_variable_names(
                var_replace_zero, var_load, skip_renaming, "sensor_replace_zero"
            )
        new_var_interp = None
        if var_interp:
            new_var_interp = self._map_variable_names(
                var_interp, var_load, skip_renaming, "sensor_linear_interp"
            )
        # Apply Data Cleaning (FillNA / Interpolate)
        if new_var_replace_zero:
            cols_to_fix = [c for c in new_var_replace_zero if c in self.df_final.columns]
            if cols_to_fix:
                self.df_final[cols_to_fix] = self.df_final[cols_to_fix].fillna(0.0)
        if new_var_interp:
            cols_to_fix = [c for c in new_var_interp if c in self.df_final.columns]
            if cols_to_fix:
                self.df_final[cols_to_fix] = self.df_final[cols_to_fix].interpolate(
                    method="linear", axis=0, limit=None
                )
                self.df_final[cols_to_fix] = self.df_final[cols_to_fix].fillna(0.0)
        # Finalize Index (Timezone and Duplicates)
        if self.time_zone is not None:
            self.df_final.index = self.df_final.index.tz_convert(self.time_zone)
        self.df_final = self.df_final[~self.df_final.index.duplicated(keep="first")]
        # Issue #1084: a sensor name dropped from 'sensor_replace_zero' or
        # 'sensor_linear_interp' silently loses its repair. That is harmless
        # when nothing needed repairing, but if NaNs are still present after
        # cleaning it is a strong signal that a configured sensor name does
        # not match what was actually retrieved from HA. Warn once, naming
        # both the dropped entries and the still-affected columns.
        # Two deliberate exclusions keep this quiet on healthy setups:
        # - skip_renaming=True marks the single-sensor ML paths (model fit /
        #   tune / predict, forecast calibration), which retrieve only their
        #   target sensor while forwarding the full configured lists, so
        #   dropped entries are structural there, not a misconfiguration;
        # - protected_columns are exempt from the set_zero_min repair by
        #   design (e.g. signed battery power), so residual NaN in them is
        #   expected and handled downstream, not a missing repair.
        if not skip_renaming:
            dropped_entries = {}
            if dropped_replace_zero:
                dropped_entries["sensor_replace_zero"] = dropped_replace_zero
            if dropped_interp:
                dropped_entries["sensor_linear_interp"] = dropped_interp
            if dropped_entries:
                # protected_columns holds configured sensor names, but the load
                # column was renamed to var_load + "_positive" above, so a
                # protected load would no longer match. Track it under both names.
                protected_names = set(protected_columns or [])
                if var_load in protected_names:
                    protected_names.add(var_load + "_positive")
                columns_to_check = [c for c in self.df_final.columns if c not in protected_names]
                nan_cols = [c for c in columns_to_check if self.df_final[c].isna().any()]
                # Report the load column under its configured name, not the
                # internal var_load + "_positive" rename applied above.
                nan_cols = [var_load if c == var_load + "_positive" else c for c in nan_cols]
                if nan_cols:
                    self.logger.warning(
                        "prepare_data: the following configured sensor names were not "
                        f"found in the retrieved data and were dropped: {dropped_entries}; "
                        f"these columns still contain NaN values after cleaning: {nan_cols}. "
                        "Please verify that these sensor names match the sensors connected "
                        "to EMHASS."
                    )
        return True

    @staticmethod
    def get_attr_data_dict(
        data_df: pd.DataFrame,
        idx: int,
        entity_id: str,
        device_class: str,
        unit_of_measurement: str,
        friendly_name: str,
        list_name: str,
        state: float,
        decimals: int = 2,
        include_horizon: bool = True,
    ) -> dict:
        attributes = {
            "device_class": device_class,
            "unit_of_measurement": unit_of_measurement,
            "friendly_name": friendly_name,
        }
        # Full-horizon list attribute (#1077). When horizon publication is
        # disabled we skip building it entirely rather than constructing the
        # list and discarding it.
        if include_horizon:
            list_df = copy.deepcopy(data_df).loc[data_df.index[idx] :].reset_index()
            list_df.columns = ["timestamps", entity_id]
            ts_list = [i.isoformat() for i in list_df["timestamps"].tolist()]
            vals_list = [str(np.round(i, decimals)) for i in list_df[entity_id].tolist()]
            forecast_list = []
            for i, ts in enumerate(ts_list):
                datum = {}
                datum["date"] = ts
                datum[entity_id.split(sensor_prefix)[1]] = vals_list[i]
                forecast_list.append(datum)
            attributes[list_name] = forecast_list

        # Add state_class to ensure HA tracks long-term statistics
        if device_class in [
            "power",
            "temperature",
            "voltage",
            "current",
            "battery",
            "monetary",
            "power_factor",
        ]:
            attributes["state_class"] = "measurement"
        elif device_class == "energy":
            attributes["state_class"] = "total"

        data = {
            "state": f"{state:.{decimals}f}",
            "attributes": attributes,
        }
        return data

    async def post_data(
        self,
        data_df: pd.DataFrame,
        idx: int,
        entity_id: str,
        device_class: str,
        unit_of_measurement: str,
        friendly_name: str,
        type_var: str,
        publish_prefix: str | None = "",
        save_entities: bool | None = False,
        logger_levels: str | None = "info",
        dont_post: bool | None = False,
        extra_attributes: dict | None = None,
    ) -> None:
        r"""
        Post passed data to hass using REST API.

        .. note:: This method ALWAYS uses the REST API for posting data to Home Assistant,
                  regardless of the use_websocket setting. WebSocket is only used for
                  data retrieval, not for publishing/posting data.

        :param data_df: The DataFrame containing the data that will be posted \
            to hass. This should be a one columns DF or a series.
        :type data_df: pd.DataFrame
        :param idx: The int index of the location of the data within the passed \
            DataFrame. We will post just one value at a time.
        :type idx: int
        :param entity_id: The unique entity_id of the sensor in hass.
        :type entity_id: str
        :param device_class: The HASS device class for the sensor.
        :type device_class: str
        :param unit_of_measurement: The units of the sensor.
        :type unit_of_measurement: str
        :param friendly_name: The friendly name that will be used in the hass frontend.
        :type friendly_name: str
        :param type_var: A variable to indicate the type of variable: power, SOC, etc.
        :type type_var: str
        :param publish_prefix: A common prefix for all published data entity_id.
        :type publish_prefix: str, optional
        :param save_entities: if entity data should be saved in data_path/entities
        :type save_entities: bool, optional
        :param logger_levels: set logger level, info or debug, to output
        :type logger_levels: str, optional
        :param dont_post: dont post to HA
        :type dont_post: bool, optional
        :param extra_attributes: extra attributes merged into the sensor attributes, and kept in
            the saved entity metadata so a continual publish posts them again
        :type extra_attributes: dict, optional

        """
        # Add a possible prefix to the entity ID
        entity_id = entity_id.replace(sensor_prefix, sensor_prefix + publish_prefix)
        # It becomes part of the URL path and of a saved file name
        if not is_valid_entity_id(entity_id):
            self.logger.error(
                "Not publishing: %r is not an entity id like sensor.my_name", entity_id
            )
            return None
        # Set the URL
        if _uses_supervisor_api(self.hass_url):  # If we are using the supervisor API
            url = hass_url + "/states/" + entity_id
        else:  # Otherwise the Home Assistant Core API it is
            url = self.hass_url.rstrip("/") + "/api/states/" + entity_id
        headers = {
            "Authorization": header_auth + " " + self.long_lived_token,
            "content-type": header_accept,
            **NO_COMPRESSION,
        }
        # Preparing the data dict to be published
        if type_var == "cost_fun":
            if isinstance(data_df.iloc[0], pd.Series):  # if Series extract
                data_df = data_df.iloc[:, 0]
            state = np.round(data_df.sum(), 2)
        elif type_var == "unit_load_cost" or type_var == "unit_prod_price":
            state = np.round(data_df.loc[data_df.index[idx]], 4)
        elif type_var == "optim_status":
            state = data_df.loc[data_df.index[idx]]
        elif type_var == "mlregressor":
            state = float(data_df[idx])
        elif type_var == "categorical":
            # String/label state (e.g. a deferrable load 'on'/'off'/'variable'
            # command); the full horizon of labels rides along as an attribute.
            state = data_df.loc[data_df.index[idx]]
        else:
            state = np.round(data_df.loc[data_df.index[idx]], 2)
        if type_var == "power":
            data = RetrieveHass.get_attr_data_dict(
                data_df,
                idx,
                entity_id,
                device_class,
                unit_of_measurement,
                friendly_name,
                "forecasts",
                state,
                include_horizon=self.publish_horizon_attributes,
            )
        elif type_var == "deferrable":
            data = RetrieveHass.get_attr_data_dict(
                data_df,
                idx,
                entity_id,
                device_class,
                unit_of_measurement,
                friendly_name,
                "deferrables_schedule",
                state,
                include_horizon=self.publish_horizon_attributes,
            )
        elif type_var == "temperature":
            data = RetrieveHass.get_attr_data_dict(
                data_df,
                idx,
                entity_id,
                device_class,
                unit_of_measurement,
                friendly_name,
                "predicted_temperatures",
                state,
                include_horizon=self.publish_horizon_attributes,
            )
        elif type_var == "batt":
            data = RetrieveHass.get_attr_data_dict(
                data_df,
                idx,
                entity_id,
                device_class,
                unit_of_measurement,
                friendly_name,
                "battery_scheduled_power",
                state,
                include_horizon=self.publish_horizon_attributes,
            )
        elif type_var == "SOC":
            data = RetrieveHass.get_attr_data_dict(
                data_df,
                idx,
                entity_id,
                device_class,
                unit_of_measurement,
                friendly_name,
                "battery_scheduled_soc",
                state,
                include_horizon=self.publish_horizon_attributes,
            )
        elif type_var == "unit_load_cost":
            data = RetrieveHass.get_attr_data_dict(
                data_df,
                idx,
                entity_id,
                device_class,
                unit_of_measurement,
                friendly_name,
                "unit_load_cost_forecasts",
                state,
                decimals=4,
                include_horizon=self.publish_horizon_attributes,
            )
        elif type_var == "unit_prod_price":
            data = RetrieveHass.get_attr_data_dict(
                data_df,
                idx,
                entity_id,
                device_class,
                unit_of_measurement,
                friendly_name,
                "unit_prod_price_forecasts",
                state,
                decimals=4,
                include_horizon=self.publish_horizon_attributes,
            )
        elif type_var == "mlforecaster":
            data = RetrieveHass.get_attr_data_dict(
                data_df,
                idx,
                entity_id,
                device_class,
                unit_of_measurement,
                friendly_name,
                "scheduled_forecast",
                state,
                include_horizon=self.publish_horizon_attributes,
            )
        elif type_var == "categorical":
            # A string/label state for interpretable per-load command sensors
            # (e.g. 'on'/'off'/'variable'); no numeric rounding. The full
            # horizon of labels rides along as a 'schedule' attribute unless
            # horizon publication is disabled (#1077), in which case only the
            # existing scalar state + friendly_name are published.
            attributes = {"friendly_name": friendly_name}
            if self.publish_horizon_attributes:
                list_df = copy.deepcopy(data_df).loc[data_df.index[idx] :].reset_index()
                list_df.columns = ["timestamps", entity_id]
                attributes["schedule"] = [
                    {"date": ts.isoformat(), "value": str(val)}
                    for ts, val in zip(list_df["timestamps"].tolist(), list_df[entity_id].tolist())
                ]
            data = {
                "state": str(state),
                "attributes": attributes,
            }
        elif type_var == "energy":
            data = RetrieveHass.get_attr_data_dict(
                data_df,
                idx,
                entity_id,
                device_class,
                unit_of_measurement,
                friendly_name,
                "heating_demand_forecast",
                state,
                include_horizon=self.publish_horizon_attributes,
            )
        elif type_var == "optim_status":
            data = {
                "state": state,
                "attributes": {
                    "friendly_name": friendly_name,
                },
            }
        elif type_var == "mlregressor":
            attributes = {
                "device_class": device_class,
                "unit_of_measurement": unit_of_measurement,
                "friendly_name": friendly_name,
            }
            if device_class in [
                "power",
                "temperature",
                "voltage",
                "current",
                "battery",
                "monetary",
                "power_factor",
            ]:
                attributes["state_class"] = "measurement"
            elif device_class == "energy":
                attributes["state_class"] = "total"
            data = {
                "state": state,
                "attributes": attributes,
            }
        else:
            attributes = {
                "device_class": device_class,
                "unit_of_measurement": unit_of_measurement,
                "friendly_name": friendly_name,
            }
            if device_class in [
                "power",
                "temperature",
                "voltage",
                "current",
                "battery",
                "monetary",
                "power_factor",
            ]:
                attributes["state_class"] = "measurement"
            elif device_class == "energy":
                attributes["state_class"] = "total"
            data = {
                "state": f"{state:.2f}",
                "attributes": attributes,
            }
        if extra_attributes:
            data["attributes"].update(extra_attributes)
        # Actually post the data. skipped: not posted because the publish in progress
        # ran out of time (counted there, one warning at its end).
        skipped = False
        if self.get_data_from_file or dont_post:
            # Create mock response for file mode or dont_post mode
            self.logger.debug(
                f"Skipping actual POST (get_data_from_file={self.get_data_from_file}, dont_post={dont_post})"
            )
            response_ok = True
            response_status_code = 200
        elif is_refused_placeholder(self.hass_url, self.long_lived_token):
            # A token was set without a URL (and dropped), so nothing is posted there either.
            self.logger.error(PLACEHOLDER_URL_REFUSED)
            response_ok = False
            response_status_code = 0
        elif (post_timeout := self._post_timeout()) is None:
            # The publish in progress has used its time: nothing more is sent
            response_ok = False
            response_status_code = 0
            skipped = True
        else:
            # Always use REST API for posting data, regardless of use_websocket setting
            # Use persistent session for connection reuse (avoids TLS handshake per request)
            self.logger.debug(f"Posting data to URL: {url}")
            try:
                session = await self._get_session()
                # A redirect is not followed: a 307 or 308 would send the posted state
                # to the host it names.
                async with session.post(
                    url,
                    headers=headers,
                    data=orjson.dumps(data).decode("utf-8"),
                    ssl=self.ssl_verify,
                    allow_redirects=False,
                    timeout=post_timeout,
                ) as response:
                    # The body is not read: only the status counts, and the session's
                    # connections are closed after each request (force_close)

                    # Store response data since we need to access it after the context manager
                    # (response.ok is also true for a redirect)
                    response_ok = 200 <= response.status < 300
                    response_status_code = response.status
                    if _is_redirect(response.status):
                        self.logger.error(HASS_REDIRECT_REFUSED)
                    self.logger.debug(
                        f"HTTP POST response: ok={response_ok}, status={response_status_code}"
                    )
            except TimeoutError:
                if self._cut_by_the_publish(post_timeout):
                    # The publish's limit, not this post's: counted like a post not sent
                    skipped = True
                else:
                    self.logger.error(rest_timed_out(f"the post to {entity_id}", post_timeout))
                response_ok = False
                response_status_code = 500
            except Exception as e:
                # The type only: a malformed reply's error quotes the bytes the server sent
                self.logger.error(f"Failed to post data to {entity_id}: {type(e).__name__}")
                response_ok = False
                response_status_code = 500

        # Treating the response status and posting them on the logger
        if response_ok:
            if logger_levels == "DEBUG" or dont_post:
                self.logger.debug("Successfully posted to " + entity_id + " = " + str(state))
            else:
                self.logger.info("Successfully posted to " + entity_id + " = " + str(state))

            # If save entities is set, save entity data to /data_path/entities
            if save_entities:
                entities_path = self.emhass_conf["data_path"] / "entities"

                # Clarify folder exists
                pathlib.Path(entities_path).mkdir(parents=True, exist_ok=True)

                # Save entity data to json file
                result = data_df.to_json(
                    index="timestamp", orient="index", date_unit="s", date_format="iso"
                )
                parsed = orjson.loads(result)
                # Atomic commit: write to a unique temp file then os.replace, so
                # a concurrent reader (the continual_publish background task)
                # always sees a complete document, never the zero-byte window an
                # in-place truncating write would expose. The uuid suffix keeps
                # the temp name unique even if the same entity is published
                # concurrently (this write is not on the metadata thread).
                entity_file = data_file_path(entities_path, entity_id + ".json")
                await asyncio.to_thread(
                    state_files.replace_whole_sync,
                    entity_file,
                    orjson.dumps(parsed, option=orjson.OPT_INDENT_2),
                    state_files.SHARED_MODE,
                )

                # Save the required metadata to json file, on the metadata thread
                # (save_metadata_entry); the time step in minutes, a day included.
                entry = {
                    "name": data_df.name,
                    "device_class": device_class,
                    "unit_of_measurement": unit_of_measurement,
                    "friendly_name": friendly_name,
                    "type_var": type_var,
                    "optimization_time_step": int(self.freq.total_seconds() / 60),
                }
                if extra_attributes:
                    entry["attributes"] = extra_attributes
                await run_metadata_io(
                    save_metadata_entry,
                    entities_path / "metadata.json",
                    entity_id,
                    entry,
                    int(self.freq.total_seconds() / 60),
                    self.logger,
                    state_files.shared_layout(self.emhass_conf),
                )
                self.logger.debug("Saved " + entity_id + " to json file")

        elif not skipped:
            self.logger.warning(
                f"Failed to post data to {entity_id}. Status code: {response_status_code}"
            )

        # Create a response object to maintain compatibility
        class MockResponse:
            def __init__(self, ok, status_code):
                self.ok = ok
                self.status_code = status_code

        mock_response = MockResponse(response_ok, response_status_code)
        self.logger.debug(f"Completed post_data for {entity_id}")
        return mock_response, data

    async def post_scalar_sensor(
        self,
        entity_id: str,
        state: float | str,
        attributes: dict,
    ) -> bool:
        """
        Publish a single read-only scalar sensor with arbitrary attributes.

        A lightweight sibling of :meth:`post_data` for advisory values that are
        a single number plus a small metadata dict (confidence interval, sample
        count, last-fit time), rather than a forecast horizon. Reuses the same
        URL, auth headers, and persistent session, and honours ``get_data_from_file``
        so tests and file-mode runs never hit the network.

        :param entity_id: Full sensor entity_id (e.g. ``sensor.battery_identified_capacity``).
        :param state: The scalar state value to publish.
        :param attributes: Attribute dict to attach (friendly_name, unit, CI, ...).
        :return: True if the post succeeded (or was skipped in file mode), else False.
        """
        # It becomes part of the URL path
        if not is_valid_entity_id(entity_id):
            self.logger.error(
                "Not publishing: %r is not an entity id like sensor.my_name", entity_id
            )
            return False
        if _uses_supervisor_api(self.hass_url):  # supervisor API
            url = hass_url + "/states/" + entity_id
        else:  # Home Assistant Core API
            url = self.hass_url.rstrip("/") + "/api/states/" + entity_id
        headers = {
            "Authorization": header_auth + " " + self.long_lived_token,
            "content-type": header_accept,
            **NO_COMPRESSION,
        }
        data = {"state": state, "attributes": attributes}
        if self.get_data_from_file:
            self.logger.debug(f"Skipping scalar POST for {entity_id} (get_data_from_file)")
            return True
        if is_refused_placeholder(self.hass_url, self.long_lived_token):
            self.logger.error(PLACEHOLDER_URL_REFUSED)
            return False
        post_timeout = self._post_timeout()
        if post_timeout is None:
            return False
        try:
            session = await self._get_session()
            async with session.post(
                url,
                headers=headers,
                data=orjson.dumps(data, option=orjson.OPT_SERIALIZE_NUMPY).decode("utf-8"),
                ssl=self.ssl_verify,
                allow_redirects=False,
                timeout=post_timeout,
            ) as response:
                # Only the status counts; the body is not read
                if _is_redirect(response.status):
                    self.logger.error(HASS_REDIRECT_REFUSED)
                    return False
                if 200 <= response.status < 300:
                    self.logger.info("Successfully posted to %s = %.300r", entity_id, state)
                    return True
                self.logger.warning(f"Failed to post {entity_id}. Status code: {response.status}")
                return False
        except TimeoutError:
            if not self._cut_by_the_publish(post_timeout):
                self.logger.error(rest_timed_out(f"the post to {entity_id}", post_timeout))
            return False
        except Exception as e:
            self.logger.error(f"Failed to post data to {entity_id}: {type(e).__name__}")
            return False

    def _statistics_series(
        self,
        rows: list,
        entity_id: str,
        window: tuple[pd.Timestamp, pd.Timestamp] | None,
    ) -> pd.Series:
        """One sensor's statistics rows as finite floats indexed by their UTC start.

        The value is the row's mean, else its sum, max or min. Rows sharing a start are
        averaged into one. Left out: rows whose start is not a time in ``window`` (None
        keeps every time), whose start or value is not a JSON scalar, and values that are
        not finite numbers. A start is milliseconds since the epoch or an ISO 8601 text.
        """
        ms_starts, ms_values, text_starts, text_values = [], [], [], []
        skipped = 0
        for stat in rows:
            if not isinstance(stat, dict):
                skipped += 1
                continue
            start = stat.get("start")
            value = None
            for key in ("mean", "sum", "max", "min"):
                if stat.get(key) is not None:
                    value = stat[key]
                    break
            if value is None:
                continue
            if not isinstance(value, _SCALAR_TYPES):
                skipped += 1
            elif isinstance(start, int | float):
                ms_starts.append(_state_as_float(start))
                ms_values.append(value)
            elif isinstance(start, str) and len(start) <= _MAX_TIME_TEXT:
                text_starts.append(start)
                text_values.append(value)
            else:
                skipped += 1
        # Parsed in bulk: a start that is not a time becomes NaT and is left out below
        at_ms = pd.to_datetime(
            np.asarray(ms_starts, dtype="float64"), unit="ms", utc=True, errors="coerce"
        )
        at_text = pd.to_datetime(
            pd.Series(text_starts, dtype=object), utc=True, format="ISO8601", errors="coerce"
        )
        starts = pd.DatetimeIndex(at_ms).append(pd.DatetimeIndex(at_text))
        values = np.array([_state_as_float(v) for v in ms_values + text_values], dtype="float64")
        in_window = np.asarray(starts.notna())
        if window is not None:
            in_window &= np.asarray((starts >= window[0]) & (starts <= window[1]))
        outside = int((~in_window).sum())
        if outside:
            self.logger.warning(
                f"Left out {outside} of {len(rows)} statistics rows of {entity_id}: "
                "they are dated outside the requested period."
            )
        keep = in_window & np.isfinite(values)
        if skipped or int((in_window & ~keep).sum()):
            self.logger.debug(
                f"Left out statistics rows of {entity_id} that are not a finite number"
            )
        series = pd.Series(
            values[keep], index=starts[keep].rename("timestamp"), name=entity_id, dtype="float64"
        )
        return series.groupby(level=0).mean()

    def _convert_statistics_to_dataframe(
        self,
        stats_data: dict[str, Any],
        var_list: list[str],
        forward_fill: bool = True,
        window: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    ) -> pd.DataFrame:
        r"""
        Convert WebSocket statistics data to DataFrame.

        :param stats_data: Statistics rows from the websocket, keyed by entity id.
        :type stats_data: dict[str, Any]
        :param var_list: Entity ids to include as columns.
        :type var_list: list[str]
        :param forward_fill: Fill time steps that have no statistics with the last \
            value (default). When False they stay NaN, so a stretch without data \
            is kept as a gap. A time step shorter than the 5-minute statistics \
            period still takes the value of the row whose period it falls in.
        :type forward_fill: bool, optional
        :param window: The first and last UTC time a row may start at; rows outside \
            it are left out. get_data_websocket passes the requested period, which \
            bounds the time steps built here. None keeps every row.
        :type window: tuple[pd.Timestamp, pd.Timestamp] | None, optional
        :return: Statistics resampled to the time step, indexed in the local \
            time zone. Empty when no entity has usable statistics.
        :rtype: pd.DataFrame
        """
        series = []
        for entity_id in var_list:
            if entity_id not in stats_data:
                self.logger.warning(f"No statistics data for {entity_id}")
                continue
            entity_stats = stats_data[entity_id]
            if isinstance(entity_stats, pd.Series):
                # Already reduced by get_data_websocket
                values = entity_stats
            elif not entity_stats:
                continue
            elif not isinstance(entity_stats, list):
                self.logger.warning(f"Statistics of {entity_id} are not a list of rows, not used")
                continue
            else:
                values = self._statistics_series(entity_stats, entity_id, window)
            if not values.empty:
                series.append(values.rename(entity_id))
        # One value per start in each series, so aligning them is a union of their
        # starts. (Joining frames with repeated starts would pair every row of one
        # sensor with every row of another at that start.)
        df_final = pd.concat(series, axis=1) if series else pd.DataFrame()

        # Process the final DataFrame
        if not df_final.empty:
            # Ensure timezone awareness - timestamps should already be UTC from conversion above
            if df_final.index.tz is None:
                # If somehow still naive, localize as UTC first then convert
                df_final.index = df_final.index.tz_localize("UTC").tz_convert(self.time_zone)
            else:
                # Convert from existing timezone to target timezone
                df_final.index = df_final.index.tz_convert(self.time_zone)

            # Sort by index
            df_final = df_final.sort_index()

            # Resample to frequency if needed
            try:
                df_final = df_final.resample(self.freq).mean()
            except Exception as e:
                self.logger.warning(f"Could not resample data to {self.freq}: {type(e).__name__}")

            # Forward fill missing values. Callers that need to see a stretch with
            # no statistics as a gap pass forward_fill=False: a missing row there
            # means no statistics were compiled for that period, not that the value
            # stayed the same.
            if forward_fill:
                df_final = df_final.ffill()
            else:
                # Each statistics row covers a 5-minute period. With a time step
                # shorter than that, hold a row over the steps inside its own period
                # only, so the normal 5-minute spacing is not read as a gap.
                # hold = ceil(period / freq) - 1 steps (floor division on the negative).
                hold = -(-_STATISTICS_PERIOD // pd.Timedelta(self.freq)) - 1
                if hold > 0:
                    df_final = df_final.ffill(limit=hold)

            # Set frequency for the DataFrame index
            df_final = set_df_index_freq(df_final)

        return df_final
