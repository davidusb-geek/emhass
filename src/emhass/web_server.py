#!/usr/bin/env python3

import argparse
import asyncio
import contextvars
import errno
import hashlib
import hmac
import json
import logging
import os
import platform
import re
import time
import weakref
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlparse

import aiofiles
import jinja2
import meteorjson as orjson
import pandas as pd
import pytz
import uvicorn
import yaml
from markupsafe import Markup
from quart import Quart, make_response, request
from quart import logging as log
from werkzeug.exceptions import HTTPException
from yaml.composer import ComposerError
from yaml.events import AliasEvent

from emhass import (
    api_auth,
    browser_guard,
    last_run,
    load_run_time,
    plan_store,
    scheduler,
    server_pins,
    state_files,
    utils,
)
from emhass.command_line import (
    EMHASS_SCHEMA_VERSION,
    continual_publish,
    dayahead_forecast_optim,
    error_place,
    export_influxdb_to_csv,
    forecast_calibration,
    forecast_model_fit,
    forecast_model_predict,
    forecast_model_tune,
    naive_mpc_optim,
    perfect_forecast_optim,
    publish_data,
    pv_bias_calibration,
    regressor_model_fit,
    regressor_model_predict,
    set_input_data_dict,
    weather_forecast_cache,
)
from emhass.connection_manager import close_global_connection, get_websocket_client, is_connected
from emhass.retrieve_hass import RetrieveHass
from emhass.techno_economic import (
    compute_battery_techno_economic,
    get_injection_dict_battery_roi,
)
from emhass.utils import (
    DRY_RUN_ACTIONS,
    DRY_RUN_FLAGS,
    HEAT_TOPOLOGY_KEYS,
    BatteryConfigError,
    InverterConfigError,
    RuntimeParamError,
    SocFractionError,
    battery_count_faults,
    bounded_value_faults,
    bounded_value_forms,
    build_config,
    build_legacy_config_params,
    build_params,
    build_secrets,
    compile_heat_topology,
    compute_thermal_model_calibration,
    config_shape,
    config_value_faults,
    db_endpoint_changes,
    db_flag,
    dry_run_request_problem,
    get_injection_dict,
    get_injection_dict_forecast_calibration,
    get_injection_dict_forecast_model_fit,
    get_injection_dict_forecast_model_tune,
    get_injection_dict_thermal_calibration,
    inverter_config_faults,
    inverter_power_curve_faults,
    param_to_config,
    private_temp_dir,
    read_flag,
    replace_file,
    save_shape_faults,
    stored_config_faults,
    stored_db_logins,
    stored_load_number_faults,
    try_lock_file,
    unlock_file,
)

app = Quart(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
# API access control: a before_request hook plus /login, /logout and /api-token.
api_auth.install(app)
# Server name and origin checks, framing rule and Content-Security-Policy (after access control).
browser_guard.install(app)


def _malformed_request(scope: dict) -> str | None:
    """Why Quart could not take this request in, or None.

    These requests fail inside Quart before its error handling and the API's
    access control are reached, and each one logged a full traceback with a
    500: an empty path (a request line such as "GET ?x"), a target that is not
    a path and that urlparse refuses (such as "http://["), and a Host whose name
    has no IDNA form (an empty or over-long label, as in "a..b"). The checks
    are the ones Quart and werkzeug make: Quart parses a target that does not
    start with "/" with urlparse, and werkzeug encodes the host name when it
    binds the URL map."""
    path = scope.get("path")
    if not path:
        return "the request has no path"
    if path[0] != "/":
        try:
            urlparse(path)
        except ValueError:
            return "the request target is not a valid URL"
    for name, value in scope.get("headers") or ():
        if name.lower() == b"host":
            host = value.decode("latin-1").lower().partition(":")[0]
            if not host.isascii():
                # werkzeug takes a host it cannot match as empty and never encodes it;
                # encoding a long one here would cost far more than the request
                continue
            try:
                host.encode("idna")
            except UnicodeError:
                return "the Host header is not a valid host name"
    return None


# Refused malformed requests are logged at most once a minute, with a count, on
# the server's own log (uvicorn.error, which gunicorn's error log receives) and
# never on app.logger: its handler writes the action log, which a caller
# without credentials must not be able to fill.
MALFORMED_LOG_INTERVAL_S = 60.0
_malformed_log = {"count": 0, "last": float("-inf")}


def _note_malformed_request(problem: str) -> None:
    _malformed_log["count"] += 1
    now = time.monotonic()
    if now - _malformed_log["last"] < MALFORMED_LOG_INTERVAL_S:
        return
    logging.getLogger("uvicorn.error").warning(
        "EMHASS refused %d malformed request(s) since the last such message, the latest because %s",
        _malformed_log["count"],
        problem,
    )
    _malformed_log["count"] = 0
    _malformed_log["last"] = now


def _refusing_malformed_requests(asgi_app):
    async def refusing(scope, receive, send):
        problem = _malformed_request(scope) if scope["type"] in ("http", "websocket") else None
        if problem is None:
            return await asgi_app(scope, receive, send)
        _note_malformed_request(problem)
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return None
        body = f"EMHASS >> Bad request: {problem}.\n".encode()
        await send(
            {
                "type": "http.response.start",
                "status": 400,
                "headers": [
                    (b"content-type", b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(body)).encode()),
                    (b"x-content-type-options", b"nosniff"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
        return None

    return refusing


app.asgi_app = _refusing_malformed_requests(app.asgi_app)


def _api_token_sources() -> tuple[str, str]:
    """The secrets and options files, as _setup_paths and _setup_secrets find them."""
    return (
        os.getenv("SECRETS_PATH", default="/app/secrets_emhass.yaml"),
        os.getenv("OPTIONS_PATH", default="/data/options.json"),
    )


def _api_token_dir() -> str:
    """Where a generated API token is kept: the folder EMHASS already writes its state to."""
    return os.getenv("DATA_PATH", default="/data/")


# Loaded at import: under Gunicorn with preload_app this runs once in the master,
# so every worker, including one that starts later, shares one snapshot.
api_auth.configure_now(*_api_token_sources(), app.logger, data_dir=_api_token_dir())

emhass_conf: dict[str, Path] = {}
entity_path: Path = Path()
params_secrets: dict[str, str | float] = {}
continual_publish_thread: list = []
injection_dict: dict = {}

templates = jinja2.Environment(
    autoescape=True,
    loader=jinja2.PackageLoader("emhass", "templates"),
)

action_log_str = "action_logs.txt"
# The action log is cut back to its last ACTION_LOG_KEEP_BYTES once it passes
# ACTION_LOG_MAX_BYTES (_ActionLogHandler).
ACTION_LOG_MAX_BYTES = 4 * 1024 * 1024
ACTION_LOG_KEEP_BYTES = 1024 * 1024
# Both in the private folder, as JSON (state_files)
injection_dict_file = state_files.INJECTION_FILE
params_file = state_files.PARAMS_FILE
# What orjson cannot write back, for the 400 a request body that hits it gets.
ORJSON_LIMITS = (
    "Whole numbers must fit in 64 bits, objects and lists can be nested at most "
    "254 levels deep, and text must be valid UTF-8"
)
error_msg_associations_file = "Unable to obtain associations file"
# The largest YAML /get-json reads: a configuration file is a few KiB.
GET_JSON_MAX_BYTES = 256 * 1024
# A configuration that build_params cannot read (a setting of the wrong type or shape)
_SHAPE_REFUSED = "config is invalid: a setting has the wrong type or shape; see the log"


class _AliasRefused(ComposerError):
    """An alias in the YAML sent to /get-json."""


class _NoAliasSafeLoader(yaml.SafeLoader):
    """yaml.SafeLoader that refuses aliases. An anchor used over and over can turn a
    few hundred bytes into a structure of millions of entries, which every later
    step (the conversion, the JSON reply) then copies. A configuration has no use
    for one. A merge key reuses an anchor through an alias, so it is refused too."""

    def compose_node(self, parent, index):
        if self.check_event(AliasEvent):
            raise _AliasRefused(
                None, None, "aliases are not accepted", self.peek_event().start_mark
            )
        return super().compose_node(parent, index)


# The (level, message) records of the dry run being served, or None outside
# one. Each request runs in its own task with its own copy of the context, so
# a record lands with the request that logged it and never with another.
_dry_run_log: contextvars.ContextVar[list[tuple[int, str]] | None] = contextvars.ContextVar(
    "emhass_dry_run_log", default=None
)


class _DryRunLog(logging.Handler):
    """Collects the warnings and errors a dry run logs, for its own response."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        records = _dry_run_log.get()
        if records is not None:
            records.append((record.levelno, record.getMessage()))


# The participant API's own records (its commits, its plan steps, run in their
# own threads): on the console like any other, but never in the action log, from
# which a local action's HTTP status is read.
participant_logger = app.logger.getChild("participant")


def _not_from_the_participant(record: logging.LogRecord) -> bool:
    """Keep the participant API's records out of the action log: an error a
    commit or a plan step logged there could fail an unrelated local action
    running at the same time."""
    return not record.name.startswith(participant_logger.name)


def _not_from_a_dry_run(record: logging.LogRecord) -> bool:
    """Keep a dry run's records out of the action log.

    An action's HTTP status is read back from that shared file, so an error a
    dry run logged there could fail a live request running at the same time.
    A dry run's records go to the console and to its own response instead.
    """
    return _dry_run_log.get() is None


_dry_run_handler = _DryRunLog()
app.logger.addHandler(_dry_run_handler)


class _RequestLog:
    """The action log lines of one /action request, for its own status and error body.

    The action log file is shared by every request, so reading a request's status
    or error lines back from it mixed in the lines of requests running at the same
    time: their runtime parameters in the body, their errors in the status. These
    lines are this request's alone. They are kept up to REQUEST_LOG_MAX_CHARS;
    after that only ERROR lines and action (" >> ") lines are kept, cut to
    REQUEST_LOG_LINE_MAX characters, up to REQUEST_LOG_MAX_EXTRA of them (then the
    latest one replaces the last), so the status stays right. Sizes are in characters."""

    __slots__ = ("records", "chars", "extra", "closed")

    def __init__(self) -> None:
        self.records: list[str] = []
        self.chars = 0
        self.extra = 0
        self.closed = False

    def add(self, levelname: str, text: str) -> None:
        if self.closed:
            return  # a background task started by the request outlives it
        if self.chars + len(text) <= REQUEST_LOG_MAX_CHARS:
            self.records.append(text)
            self.chars += len(text)
        elif levelname == "ERROR" or " >> " in text:
            if self.extra < REQUEST_LOG_MAX_EXTRA:
                self.records.append(text[:REQUEST_LOG_LINE_MAX])
                self.extra += 1
            else:
                # Full: the latest such line takes the last place, so a late error is kept
                self.records[-1] = text[:REQUEST_LOG_LINE_MAX]

    def lines(self) -> list[str]:
        return "\n".join(self.records).splitlines()


REQUEST_LOG_MAX_CHARS = 1 << 20
REQUEST_LOG_LINE_MAX = 1000
REQUEST_LOG_MAX_EXTRA = 1000
_request_log: contextvars.ContextVar[_RequestLog | None] = contextvars.ContextVar(
    "emhass_request_log", default=None
)


class _RequestLogHandler(logging.Handler):
    """Copies app.logger's records, as the action log file has them, to the
    _RequestLog of the /action request that logged them."""

    def __init__(self) -> None:
        super().__init__()
        self.setFormatter(logging.Formatter("%(levelname)s - %(name)s - %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        log = _request_log.get()
        if log is None or not self.filter(record):
            return
        try:
            log.add(record.levelname, self.format(record))
        except Exception:  # noqa: BLE001 - a log call must not fail the request
            log.add("ERROR", "ERROR - emhass.web_server - A log record could not be formatted")


_request_log_handler = _RequestLogHandler()
_request_log_handler.addFilter(_not_from_a_dry_run)
app.logger.addHandler(_request_log_handler)

# The actions /action/<name> runs; any other name is refused before it is logged
WEB_ACTIONS = frozenset(
    {
        "perfect-optim",
        "dayahead-optim",
        "naive-mpc-optim",
        "publish-data",
        "weather-forecast-cache",
        "export-influxdb-to-csv",
        "pv-bias-calibration",
        "thermal-model-calibration",
        "battery-techno-economic",
        "forecast-model-fit",
        "forecast-model-predict",
        "forecast-model-tune",
        "forecast-calibration",
        "regressor-model-fit",
        "regressor-model-predict",
    }
)

# A runtime parameter whose name holds one of these is logged as "***"
_SECRET_NAME_PARTS = (
    "token",
    "password",
    "passwd",
    "api_key",
    "apikey",
    "secret",
    "username",
    "authorization",
    "credential",
    "bearer",
)


# Masked on the configuration page but not secret in a log line
_LOGGED_IN_CLEAR = frozenset({"time_zone", "solar_forecast_kwp"})


def _redacted_params(value, depth: int = 0):
    """Runtime parameters for a log line: the values of credentials and of the
    location (the settings the configuration page masks, less time_zone and
    solar_forecast_kwp, and any name that looks like a credential) are replaced by
    "***", in nested objects and lists too."""
    if depth > 8:
        return "***"  # nested deeper than any setting: not logged
    if isinstance(value, list):
        return [_redacted_params(item, depth + 1) for item in value]
    if not isinstance(value, dict):
        return value
    from emhass.utils import get_keys_to_mask

    masked = (set(get_keys_to_mask()) - _LOGGED_IN_CLEAR) | {api_auth.SETTING_NAME}
    out = {}
    for key, item in value.items():
        name = str(key)
        if name in masked or any(part in name.lower() for part in _SECRET_NAME_PARTS):
            out[key] = "***"
        else:
            out[key] = _redacted_params(item, depth + 1)
    return out


# Mask the API token by value in every log record this process makes.
api_auth.install_log_masking()


@app.before_request
async def _refuse_cross_site_writes():
    """Refuse a state-changing request that a browser marks as cross-site.

    Clients that send no Sec-Fetch-Site header (curl, Home Assistant, scripts)
    are not affected.
    """
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return None
    if request.headers.get("Sec-Fetch-Site", "").strip().lower() == "cross-site":
        return await make_response("EMHASS >> ERROR: Cross-site requests are refused.\n", 403)
    return None


# What a conf that keeps EMHASS's own files in a shared data folder must not serve or
# run (state_files.layout_unsettled): actions, publishing, plans and the run record
_REFUSED_WHILE_UNSETTLED = ("/action/", "/api/", "/participant/", "/healthz")


@app.before_request
async def _refuse_while_unsettled():
    """Fail closed: while the data folder is shared and the conf was never settled
    (a start that failed before settle_layout), nothing that reads or writes EMHASS's
    own files runs: 503 with a fixed text."""
    if request.path.startswith(_REFUSED_WHILE_UNSETTLED) and state_files.layout_unsettled(
        emhass_conf
    ):
        return await make_response("EMHASS >> " + state_files.LAYOUT_UNSETTLED_TEXT + "\n", 503)
    return None


# Routes that answer with text or JSON, never with a page
_API_PATH_PREFIXES = ("/action/", "/set-config", "/get-json", "/api/")


@app.after_request
async def _safe_response_headers(response):
    """Tell browsers to use the declared content type, and never declare an API
    reply as HTML: an error that names the caller's own value must not render."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.path.startswith(_API_PATH_PREFIXES) and response.mimetype == "text/html":
        response.mimetype = "text/plain"
    return response


async def _non_json_body_response():
    """A 415 response when the request has a body that is not declared as JSON, else None.

    An empty body is accepted, as it always was.
    """
    try:
        body = await request.get_data()
    except Exception:  # noqa: BLE001 - e.g. a body over the size limit; the caller's own handling reports it
        return None
    if body.strip() and not request.is_json:
        return await make_response(
            "EMHASS >> ERROR: The request body must be sent with Content-Type: application/json.\n",
            415,
        )
    return None


def _dry_run_slot() -> Path:
    """The lock file that lets one dry run at a time run on this EMHASS, across
    all its Gunicorn workers. It is normally outside the data folder, where a dry
    run writes nothing, in this account's own temp folder (see private_temp_dir), and
    named after the data folder, so two EMHASS on one host each have their own."""
    key = hashlib.sha256(str(Path(emhass_conf["data_path"]).resolve()).encode()).hexdigest()
    return private_temp_dir(emhass_conf["data_path"]) / f"emhass-dry-run-{key[:16]}.lock"


# A configuration save refused because config.json is a link into EMHASS's private
# folder, a folder or its folder is missing (or, written in place, a link, not a regular
# file, a hard link, read-only, not there, or replaced on the host). The reason follows
# in the answer and the log.
CONFIG_NOT_SAVED_TEXT = (
    "config.json was not saved: it is a link into EMHASS's private folder or a folder, or "
    "its folder is not there; or, where it has to be written in place (a file mounted on "
    "its own), it is a link, not a regular file, a file with a second name (a hard "
    "link), read-only, not there, or was replaced on the host (restart the container). "
    "Nothing was saved"
)

# How long a configuration save waits for another one to finish writing. Writing the
# two files takes milliseconds, so this only runs out if a save is stuck.
CONFIG_SAVE_LOCK_WAIT_S = 5.0


def _config_save_slot() -> Path:
    """The lock file that lets one configuration save at a time write config.json and
    params.json (and server_pins.json), across all Gunicorn workers. Placed and named like
    the dry run's (server_pins.config_save_slot, which the start-up code shares)."""
    return server_pins.config_save_slot(emhass_conf)


async def _write_config_json(path: Path, content: str) -> None:
    """Replace config.json whole, or write it in place where it cannot be replaced: a
    config.json bind-mounted on its own (docker run -v ./config.json:...) is a mount
    point, and renaming over it fails with EBUSY. The content is built before this runs,
    so only the write itself is left to fail there. In place, a link at config.json is
    refused and never followed (state_files.write_in_place_outside_private).

    SharedFolderWrite (answered with CONFIG_NOT_SAVED_TEXT and its reason) when
    config.json is a link into the private folder, a folder, its folder is not there,
    or, in place, a link, not a regular file, a hard link, read-only, replaced on the
    host or no longer there."""
    try:
        await replace_file(path, content)
    except state_files.SharedFolderWrite:
        raise
    except OSError as e:
        if os.path.isdir(path):  # EISDIR (Windows: EACCES); nothing was written
            raise state_files.SharedFolderWrite("config.json was not written: a folder") from e
        if isinstance(e, FileNotFoundError) and not os.path.isdir(
            os.path.dirname(os.path.abspath(path))
        ):
            # a missing file is made, so this is its folder gone (anything else: as before)
            raise state_files.SharedFolderWrite(
                "config.json was not written: its folder is not there"
            ) from e
        if e.errno not in (errno.EBUSY, errno.EXDEV):
            raise
        try:
            await asyncio.to_thread(
                state_files.write_in_place_outside_private, path, content.encode("utf-8")
            )
        except FileNotFoundError as exc:
            there = os.path.isdir(os.path.dirname(os.path.abspath(path)))
            reason = "not there" if there else "its folder is not there"
            raise state_files.SharedFolderWrite(f"config.json was not written: {reason}") from exc


async def _wait_for_lock(slot, timeout_s: float) -> bool:
    """Take the lock on the open file ``slot``, retrying until ``timeout_s`` runs out.
    True if it was taken."""
    deadline = time.monotonic() + timeout_s
    while not try_lock_file(slot):
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.05)
    return True


def _live_optim_slot() -> Path:
    """One live optimization at a time across workers sharing a data folder."""
    key = hashlib.sha256(str(Path(emhass_conf["data_path"]).resolve()).encode()).hexdigest()
    return private_temp_dir(emhass_conf["data_path"]) / f"emhass-live-optim-{key[:16]}.lock"


@asynccontextmanager
async def _open_lock_slot(path: Path):
    """Open a lock-slot file off the event loop and close it on exit."""
    slot = await asyncio.to_thread(open, path, "a+")
    try:
        yield slot
    finally:
        await asyncio.to_thread(slot.close)


@asynccontextmanager
async def _config_save_lock_taken():
    """The configuration save lock, waited for as a save waits: yields True when it was
    taken, False when another save holds it or its file cannot be opened."""
    try:
        opened = _open_lock_slot(_config_save_slot())
        slot = await opened.__aenter__()
    except OSError:
        yield False
        return
    try:
        if not await _wait_for_lock(slot, CONFIG_SAVE_LOCK_WAIT_S):
            yield False
            return
        try:
            yield True
        finally:
            unlock_file(slot)
    finally:
        await opened.__aexit__(None, None, None)


def _take_live_optim_slot():
    """The live-optimization slot for a commit that runs after its request is
    answered (participant API, 202): ("ok", release), ("busy", None) while a
    live optimization holds it, or ("unavailable", why). `release()` frees
    it, from the thread that ran the commit."""
    try:
        slot = open(_live_optim_slot(), "a+")
    except OSError as exc:
        return "unavailable", type(exc).__name__
    # A participant's own plan stepper holds it a second or two at each slot
    # boundary, when coordinators tend to commit: waited for, briefly; a live
    # optimization holds it for longer, and the commit is refused (429)
    deadline = time.monotonic() + 5.0
    while not try_lock_file(slot):
        if time.monotonic() >= deadline:
            slot.close()
            return "busy", None
        time.sleep(0.25)

    def release() -> None:
        try:
            unlock_file(slot)
        finally:
            slot.close()

    return "ok", release


def _web_workers() -> int:
    """The web workers serving this EMHASS (gunicorn.conf.py's WEB_CONCURRENCY)."""
    try:
        return max(1, int(os.getenv("WEB_CONCURRENCY", "1")))
    except ValueError:
        return 1


# Add custom filter for trusted HTML content
def mark_safe(value):
    """Mark pre-rendered HTML plots as safe (use only for trusted content)"""
    if value is None:
        return ""
    return Markup(value)


templates.filters["mark_safe"] = mark_safe


def _health_verdict(has_run: bool, stale: bool) -> tuple[str, int]:
    """Map run-existence + staleness to (status, http_code).

    Recency-only: last-run correctness (infeasible/error) does NOT affect the
    health verdict. ``has_run`` is False when no optimization has ever completed;
    ``stale`` is True only when a freshness window was requested and the last run
    falls outside it.
    """
    if not has_run:
        return "degraded", 503
    if stale:
        return "degraded", 503
    return "ok", 200


# Register async startup and shutdown handlers
@app.before_serving
async def before_serving():
    """Initialize EMHASS before starting to serve requests."""
    # Capture boot timestamp first, so /healthz reports it even if initialize() fails.
    app.config["boot_ts"] = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    # Normally loaded at import. If not (a test reset it), load it here, before
    # initialize(), so a failure there cannot leave a configured token unenforced.
    # If it was, check that no token appeared since the snapshot found none.
    await _configure_api_auth()
    # Initialize the application
    try:
        await initialize()
        app.logger.info("Full initialization completed")
    except Exception as e:
        # A YAML error's text quotes the offending line of the file, which can be
        # a secret, so only its type is logged.
        detail = type(e).__name__ if isinstance(e, yaml.YAMLError) else e
        if isinstance(e, PrivateFolderUnusable):
            app.logger.error("%s", e)  # the cause, said plainly (a fixed text)
        app.logger.warning(
            f"Full initialization failed (this is normal in test environments): {detail}"
        )
        app.logger.info("Continuing without WebSocket connection...")
        # The initialize() function already sets up all necessary components except WebSocket
        # So we can continue serving requests even if WebSocket connection fails
        # A start that stopped before the layout was settled: settled now, or refused
        _settle_layout_now()
    if state_files.layout_unsettled(emhass_conf):
        app.logger.error(state_files.LAYOUT_UNSETTLED_TEXT)
        return  # no participant plan is resumed and nothing is scheduled either
    await _stop_scheduler()
    _start_scheduler()
    try:
        await _resume_participant_steps()
        await _participant_service_for_params()
    except Exception as exc:  # noqa: BLE001 - serving goes on; the route says why
        app.logger.warning(f"participant API: not resumed at start-up ({exc})")


async def _resume_participant_steps() -> None:
    """At start-up, a plan this EMHASS was committed to is published again
    from its current slot - whether or not its participant API serves now
    (switched off, its token unset): a plan committed runs on regardless."""
    from emhass import participant_api

    if _web_workers() > 1:
        return  # no participant API, so no commit to step
    loop = asyncio.get_running_loop()
    # a commit (in a worker thread) that leaves its resume pending: retried here
    participant_api.resume_pending_hook = lambda: loop.call_soon_threadsafe(_ensure_resume_retry)
    try:
        params = await participant_api.read_params(emhass_conf)
    except Exception:  # noqa: BLE001 - not read now: tried again
        if _resume_retry["task"] is None:
            _resume_retry["task"] = asyncio.create_task(_retry_resume())
        return
    if params is not None:
        try:
            await asyncio.to_thread(
                participant_api.resume_steps,
                emhass_conf,
                params,
                participant_logger,
                _take_live_optim_slot,
            )
        except Exception as exc:  # noqa: BLE001 - tried again below
            participant_logger.warning(f"participant API: not resumed at start-up ({exc})")
        if participant_api.resume_pending(emhass_conf) and _resume_retry["task"] is None:
            # what it needed could not be read: tried again, whether or not
            # the participant API serves (nothing else would try it then)
            _resume_retry["task"] = asyncio.create_task(_retry_resume())


RESUME_RETRY_S, RESUME_RETRIES = 60.0, 60  # an hour of tries, one a minute


def _ensure_resume_retry() -> None:
    """A resume left pending (what it needed could not be read): tried again
    in the background, one task at a time, even if no request comes."""
    from emhass import participant_api

    if not emhass_conf.get("data_path"):
        return  # no data folder: no committed plan to resume
    if participant_api.resume_pending(emhass_conf) and _resume_retry["task"] is None:
        _resume_retry["task"] = asyncio.create_task(_retry_resume())


_resume_retry: dict[str, asyncio.Task | None] = {"task": None}


async def _retry_resume() -> None:
    from emhass import participant_api

    try:
        for _ in range(RESUME_RETRIES):
            await asyncio.sleep(RESUME_RETRY_S)
            try:
                params = await participant_api.read_params(emhass_conf)
            except Exception:  # noqa: BLE001 - tried again next time
                continue
            if params is None:
                continue  # no params file now (being saved, say): tried again next time
            try:
                await asyncio.to_thread(
                    participant_api.resume_steps,
                    emhass_conf,
                    params,
                    participant_logger,
                    _take_live_optim_slot,
                )
            except Exception as exc:  # noqa: BLE001 - tried again next time
                participant_logger.warning(f"participant API: resume failed ({exc})")
                continue
            if not participant_api.resume_pending(emhass_conf):
                return
        participant_logger.warning(
            "participant API: the committed plan could not be resumed; it is "
            "tried again on the next participant request, or when EMHASS restarts"
        )
    finally:
        _resume_retry["task"] = None


async def _participant_service_for_params():
    """The participant API's service for the saved params (None while it is
    off). Built once per params and token; building it also goes on stepping
    a committed plan, so at start-up a plan this EMHASS was running before a
    restart is published again from its current slot, coordinator or not."""
    from emhass import participant_api

    try:
        params = await participant_api.read_params(emhass_conf)
    except Exception:  # noqa: BLE001 - reported by the route when asked
        return None
    token = params_secrets.get("participant_token")
    if (
        params is None
        or not isinstance(params["optim_conf"].get("participant_api"), dict)
        or not token
        or not api_auth.is_text(token)
        or len(token) < api_auth.MIN_LENGTH
        or api_auth.is_example_token(token)
        or _web_workers() > 1
    ):
        return None
    built_from = orjson.dumps([params, token], option=orjson.OPT_SORT_KEYS, default=str)
    async with _participant_service_lock():  # built once, however many ask at once
        return await _participant_service_built(params, token, built_from)


_participant_service_locks: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _participant_service_lock() -> asyncio.Lock:
    """The lock building the participant service, one per event loop."""
    loop = asyncio.get_running_loop()
    lock = _participant_service_locks.get(loop)
    if lock is None:
        lock = _participant_service_locks[loop] = asyncio.Lock()
    return lock


async def _participant_service_built(params, token, built_from):
    global _participant_service
    from emhass import participant_api

    if _participant_service is None or _participant_service[0] != built_from:
        service = await asyncio.to_thread(
            participant_api.make_service,
            emhass_conf,
            params,
            token,
            participant_logger,
            begin=_take_live_optim_slot,
        )
        _participant_service = (built_from, service)
    else:
        # the same params: a quick check that the committed plan is stepped
        try:
            await asyncio.to_thread(
                participant_api.resume_steps,
                emhass_conf,
                params,
                participant_logger,
                _take_live_optim_slot,
            )
        except Exception as exc:  # noqa: BLE001 - still pending: tried again, served meanwhile
            participant_logger.warning(
                f"participant API: the committed plan was not resumed ({exc})"
            )
    _ensure_resume_retry()  # left pending by this request: tried again in the background
    return _participant_service[1]


async def _configure_api_auth() -> None:
    """Load the API token from the same files _setup_paths and _setup_secrets use,
    or, when the import already loaded it, recheck them."""
    if not api_auth.is_loaded():
        await api_auth.configure(*_api_token_sources(), app.logger, data_dir=_api_token_dir())
    else:
        api_auth.recheck_now(*_api_token_sources(), app.logger)


@app.after_serving
async def after_serving():
    """Clean up resources after serving."""
    from emhass import participant_api

    # its loop ends with serving: a later failed follow never schedules on it
    participant_api.resume_pending_hook = None
    await _stop_scheduler()
    try:
        # Only close WebSocket connection if it was established
        if is_connected():
            await close_global_connection()
            app.logger.info("WebSocket connection closed")
        else:
            app.logger.info("No WebSocket connection to close")
    except Exception as e:
        app.logger.warning(f"WebSocket shutdown failed: {type(e).__name__}")
    app.logger.info("Quart shutdown complete")


async def check_file_log(ref_string: str | None = None) -> bool:
    """
    Check logfile for error, anything after string match if provided.

    :param ref_string: String to reduce log area to check for errors. Use to reduce log to check anything after string match (ie. an action).
    :type ref_string: str
    :return: Boolean return if error was found in logs
    :rtype: bool

    """
    log_array: list[str] = []

    if _request_log.get() is not None:
        # an /action request: its own lines only, never the shared file
        log_array = (
            await grab_log(ref_string) if ref_string is not None else _request_log.get().lines()
        )
    elif ref_string is not None:
        if _cut_from_the_action_log("lost_error", ref_string):
            return True  # this action logged an error, and the log has been cut past it since
        log_array = await grab_log(
            ref_string
        )  # grab reduced log array (everything after string match)
    else:
        if (emhass_conf["data_path"] / action_log_str).exists():
            async with aiofiles.open(
                str(emhass_conf["data_path"] / action_log_str), errors="replace"
            ) as fp:
                content = await fp.read()
                log_array = content.splitlines()
        else:
            app.logger.debug("Unable to obtain {action_log_str}")
            return False

    for log_string in log_array:
        if log_string.split(" ", 1)[0] == "ERROR":
            return True
    return False


async def grab_log(ref_string: str | None = None) -> list[str]:
    """
    Find string in logs, append all lines after into list to return.

    :param ref_string: String used to string match log.
    :type ref_string: str
    :return: List of lines in log after string match.
    :rtype: list

    """
    is_found = []
    output = []
    request_log = _request_log.get()
    if request_log is not None:
        # an /action request: its own lines only, never the shared file
        log_array = request_log.lines()
        is_found = [x for x in range(len(log_array)) if re.search(ref_string, log_array[x])]
        return log_array[is_found[-1] :] if is_found else []
    if (emhass_conf["data_path"] / action_log_str).exists():
        async with aiofiles.open(
            str(emhass_conf["data_path"] / action_log_str), errors="replace"
        ) as fp:
            content = await fp.read()
            log_array = content.splitlines()
        # Find all string matches, log key (line Number) in is_found
        for x in range(len(log_array) - 1):
            if re.search(ref_string, log_array[x]):
                is_found.append(x)
        if len(is_found) != 0:
            # Use last item in is_found to extract action logs
            for x in range(is_found[-1], len(log_array)):
                output.append(log_array[x])
        elif ref_string is not None and _cut_from_the_action_log("lost_action_line", ref_string):
            # The newest action's line, the one asked for, was written and has been
            # cut away since, so every line still in the file is newer than it.
            output = log_array
    return output


def _cut_from_the_action_log(what: str, ref_string: str) -> bool:
    """Whether an action log handler on app.logger has cut away the newest action's
    " >> " line ("lost_action_line"), or an ERROR logged after it ("lost_error"),
    and that line is one ref_string matches. Each handler knows only its own cuts,
    so this holds for one handler per file in one process."""
    return any(
        getattr(handler, what, False) is True
        and re.search(ref_string, getattr(handler, "action_line", "")) is not None
        for handler in app.logger.handlers
    )


# Clear the log file
async def clear_file_log():
    """
    Clear the contents of the log file

    """
    path = emhass_conf["data_path"] / action_log_str
    try:
        if state_files.shared_layout(emhass_conf):
            # a shared layout: never through a link (state_files)
            await asyncio.to_thread(state_files.empty_log_file, path)
        elif path.exists():
            async with aiofiles.open(str(path), "w") as fp:
                await fp.write("")
    except OSError as exc:  # a folder in its place, say: logged, start-up goes on
        app.logger.error("The action log could not be emptied (%s)", type(exc).__name__)


def _charts_without_webgl(injection_dict):
    """Results stored before the forecaster charts were pinned to SVG can hold WebGL traces
    ("scattergl", chosen by plotly above 1000 points). plotly.js builds its WebGL code with
    Function(), which the Content-Security-Policy refuses, so such a chart would stay blank:
    draw it as an ordinary SVG trace instead. Only the trace list of each figure (the second
    argument of its Plotly.newPlot call) changes; an inlined plotly.js and the layout's template
    are left as they are."""
    if not isinstance(injection_dict, dict):
        return injection_dict
    return {key: _svg_traces(value) for key, value in injection_dict.items()}


_WEBGL_TRACE = '"type":"scattergl"'
_NEW_PLOT = "Plotly.newPlot("
# plotly.py writes Plotly.newPlot("<id>", [<traces>], ...). Only a text of that shape (a JSON
# string, a comma and the start of a list) is parsed; the regular expression finds it without
# a parse, so texts that start like a call but have another shape (plotly.js 6 holds
# "Plotly.newPlot(gd, data, ..." in a help string) are passed over at the cost of a search.
_CALL = re.compile(r'Plotly\.newPlot\(\s*+("[^"\\]*+(?:\\.[^"\\]*+)*+")\s*+,\s*+\[', re.DOTALL)
# A failed JSON parse costs time in proportion to its position in the text (the error works out
# a line and column), so without a limit a value made of texts of that shape whose parse fails
# would take time quadratic in its size, on the event loop: after this many failed parses in
# one value (counted over the whole value, never reset) the rest is served as it is.
_MAX_UNPARSABLE_CALLS = 8


def _svg_traces(value):
    if not isinstance(value, str) or _WEBGL_TRACE not in value:
        return value
    decoder = json.JSONDecoder()
    out, pos, unparsable = [], 0, 0
    while (call := _CALL.search(value, pos)) is not None:
        try:
            decoder.raw_decode(value, call.start(1))  # the element id, as JSON
            cursor = call.end() - 1  # the "[" of the trace list
            traces, end = decoder.raw_decode(value, cursor)
        except (ValueError, RecursionError):
            # Not JSON after all, or nested too deep to parse: go on after the text.
            end = call.start() + len(_NEW_PLOT)
            out.append(value[pos:end])
            pos = end
            unparsable += 1
            if unparsable >= _MAX_UNPARSABLE_CALLS:
                break
            continue
        if isinstance(traces, list) and any(
            isinstance(t, dict) and t.get("type") == "scattergl" for t in traces
        ):
            out.append(value[pos:cursor])
            out.append(value[cursor:end].replace(_WEBGL_TRACE, '"type":"scatter"'))
        else:
            out.append(value[pos:end])
        pos = end
    out.append(value[pos:])
    return "".join(out)


@app.route("/")
@app.route("/index")
async def index():
    """
    Render initial index page and serve to web server.
    Appends plot tables saved from previous optimization into index.html, then serves.
    """
    app.logger.info("EMHASS server online, serving index.html...")

    # Load cached dict (if exists), to present generated plot tables
    try:
        injection_dict = await state_files.read_injection(emhass_conf)
    except (state_files.StateFileUnreadable, OSError):
        app.logger.warning(
            "The data container file is unreadable or incomplete. Please launch an optimization task."
        )
        injection_dict = {}
    if injection_dict is None:
        app.logger.info(
            "The data container dictionary is empty... Please launch an optimization task"
        )
        injection_dict = {}

    template = templates.get_template("index.html")
    return await make_response(
        template.render(
            injection_dict=_charts_without_webgl(injection_dict),
            api_token_link=api_auth.token_page_available(),
            emhass_version=last_run.emhass_version(),
            current_year=datetime.now().year,
        )
    )


_CONFIGURATION_LIST_PATH = Path(__file__).resolve().parent / "static" / "configuration_list.html"


async def _read_configuration_list_markup() -> Markup:
    """Return the packaged configuration list fragment, marked safe for Jinja.

    Only this fragment, which ships with EMHASS, is ever marked safe; it is never built from
    request data. If it cannot be read, an empty fragment is returned so the page still
    renders and the client-side template validation shows a recovery message with Save disabled.
    """
    try:
        async with aiofiles.open(str(_CONFIGURATION_LIST_PATH), encoding="utf-8") as fp:
            return Markup(await fp.read())  # noqa: S704 - packaged static markup only
    except (OSError, UnicodeDecodeError) as e:
        app.logger.error("Unable to read the packaged configuration list template: %s", e)
        return Markup("")


@app.route("/configuration", methods=["GET"])
async def configuration():
    """
    Configuration page actions:
    Render and serve configuration page html
    """
    app.logger.info("serving configuration.html...")

    # get params
    try:
        params = await state_files.read_params(emhass_conf) or {}
    except (state_files.StateFileUnreadable, OSError):
        params = {}

    template = templates.get_template("configuration.html")
    return await make_response(
        template.render(
            config=params,
            configuration_list_markup=await _read_configuration_list_markup(),
            emhass_version=last_run.emhass_version(),
            current_year=datetime.now().year,
        )
    )


@app.route("/setup", methods=["GET"])
async def setup_wizard():
    """Render the guided setup wizard (it reads and saves the config with get-config/set-config)."""
    app.logger.info("serving setup.html...")
    template = templates.get_template("setup.html")
    return await make_response(
        template.render(
            emhass_version=last_run.emhass_version(),
            current_year=datetime.now().year,
        )
    )


async def _wizard_retrieve_hass() -> RetrieveHass:
    """A RetrieveHass for the setup wizard's read-only Home Assistant calls."""
    config = await build_config(
        emhass_conf,
        app.logger,
        str(emhass_conf["defaults_path"]),
        str(emhass_conf["config_path"]),
        str(emhass_conf["legacy_config_path"]),
    )
    config = config if isinstance(config, dict) else {}
    return RetrieveHass(
        params_secrets.get("hass_url", ""),
        params_secrets.get("long_lived_token", ""),
        pd.Timedelta(minutes=30),
        UTC,
        {
            "retrieve_hass_conf": {
                "ssl_no_verify": config.get("ssl_no_verify") is True,
                "use_websocket": config.get("use_websocket") is True,
            }
        },
        emhass_conf,
        app.logger,
    )


@app.route("/ha-status", methods=["GET"])
async def ha_status():
    """Read-only check of the Home Assistant connection, for the setup wizard's first step.

    Always answers 200 with ``state``: "connected" (plus the time zone and location Home
    Assistant reports), "not_configured" (no URL or token) or "unreachable".
    """
    rh = await _wizard_retrieve_hass()
    try:
        ok = await rh.get_ha_config()
    finally:
        await rh.close()
    ha = rh.ha_config if isinstance(rh.ha_config, dict) else {}
    if not ok:
        return await make_response({"state": "unreachable"}, 200)
    if not ha:
        return await make_response({"state": "not_configured"}, 200)
    body = {"state": "connected"}
    tz = ha.get("time_zone")
    if isinstance(tz, str):
        body["time_zone"] = tz[:64]
    for key in ("latitude", "longitude"):
        value = ha.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool):
            body[key] = round(float(value), 4)
    return await make_response(body, 200)


@app.route("/ha-entities", methods=["GET"])
async def ha_entities():
    """The Home Assistant entities of one domain and unit, for the setup wizard's pickers.

    The wizard falls back to typing the name when this answers with an error.
    """
    domain = request.args.get("domain", "")
    unit = request.args.get("unit") or None
    if not re.fullmatch(r"[a-z_]{1,40}", domain) or (
        unit is not None and any(len(part) > 20 for part in unit.split(","))
    ):
        return await make_response({"error": "domain or unit is not valid"}, 400)
    rh = await _wizard_retrieve_hass()
    try:
        entities = await rh.list_entities(domain, unit)
    finally:
        await rh.close()
    if entities is None:
        return await make_response({"error": "Home Assistant could not be read"}, 502)
    return await make_response({"entities": entities}, 200)


@app.route("/template", methods=["GET"])
async def template_action():
    """
    template page actions:
    Render and serve template html
    """
    # No " >> " here: an action's status is read from the action log after the
    # last line holding it, so this line would hide a failing action's errors.
    app.logger.info("Sending rendered template data")

    try:
        injection_dict = await state_files.read_injection(emhass_conf)
    except (state_files.StateFileUnreadable, OSError):
        app.logger.warning(
            "The data container file is unreadable or incomplete. Please launch an optimization task."
        )
        injection_dict = {}
    if injection_dict is None:
        app.logger.warning(f"Unable to obtain plot data from {injection_dict_file}")
        app.logger.warning("Try running an launch an optimization task")
        injection_dict = {}

    template = templates.get_template("template.html")
    return await make_response(
        template.render(injection_dict=_charts_without_webgl(injection_dict))
    )


@app.route("/get-config", methods=["GET"])
async def parameter_get():
    """
    Get request action that builds, formats and sends config as json (config.json format)

    """
    app.logger.debug("Obtaining current saved parameters as config")
    # Build config from all possible sources (inc. legacy yaml config)
    config = await build_config(
        emhass_conf,
        app.logger,
        str(emhass_conf["defaults_path"]),
        str(emhass_conf["config_path"]),
        str(emhass_conf["legacy_config_path"]),
    )
    if type(config) is bool and not config:
        return await make_response(["failed to retrieve default config file"], 500)
    # Format parameters in config with params (converting legacy json parameters from options.json if any)
    params = await build_params(emhass_conf, {}, config, app.logger)
    if type(params) is bool and not params:
        return await make_response([error_msg_associations_file], 500)
    # Covert formatted parameters from params back into config.json format
    return_config = param_to_config(params, app.logger)
    # Send config
    return await make_response(return_config, 200)


# Get default Config
@app.route("/get-config/defaults", methods=["GET"])
async def config_get():
    """
    Get request action, retrieves and sends default configuration

    """
    app.logger.debug("Obtaining default parameters")
    # Build config, passing only default file
    config = await build_config(emhass_conf, app.logger, str(emhass_conf["defaults_path"]))
    if type(config) is bool and not config:
        return await make_response(["failed to retrieve default config file"], 500)
    # Format parameters in config with params
    params = await build_params(emhass_conf, {}, config, app.logger)
    if type(params) is bool and not params:
        return await make_response([error_msg_associations_file], 500)
    # Covert formatted parameters from params back into config.json format
    return_config = param_to_config(params, app.logger)
    # Send params
    return await make_response(return_config, 200)


# Get YAML-to-JSON config
@app.route("/get-json", methods=["POST"])
async def json_convert():
    """
    Post request action, receives yaml config (config_emhass.yaml or EMHASS-Add-on config page) and converts to config json format.

    """
    app.logger.info("Attempting to convert YAML to JSON")
    data = await request.get_data()
    if len(data) > GET_JSON_MAX_BYTES:
        app.logger.warning("Refused the YAML sent to /get-json: it is larger than 256 KiB")
        return await make_response(["The YAML must be at most 256 KiB"], 400)
    try:
        yaml_config = yaml.load(data, Loader=_NoAliasSafeLoader)
    except _AliasRefused:
        app.logger.warning("Refused the YAML sent to /get-json: it uses an alias")
        return await make_response(["YAML aliases and merge keys are not accepted"], 400)
    except Exception as e:
        # A YAML error's text quotes the lines around the error, which can hold
        # a secret: the API token, in pieces the log mask cannot match. A tag
        # such as !!bool or !!int raises KeyError or ValueError with the value
        # lowercased or without its underscores, which the mask cannot match
        # either. So only the type is logged, whatever the error.
        app.logger.warning(f"Could not parse the YAML sent to /get-json ({type(e).__name__})")
        return await make_response(["failed to Parse YAML from data"], 400)

    # If filed to Parse YAML. A list or a scalar is not a configuration either.
    if not isinstance(yaml_config, dict):
        return await make_response(["failed to Parse YAML from data"], 400)
    # Test YAML is legacy config format (from config_emhass.yaml)
    try:
        test_legacy_config = await build_legacy_config_params(emhass_conf, yaml_config, app.logger)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        # A legacy section that is not a mapping, for one
        app.logger.warning("Refused the YAML sent to /get-json: %s", type(e).__name__)
        return await make_response([_SHAPE_REFUSED], 400)
    if test_legacy_config:
        yaml_config = test_legacy_config
    # build_params builds one entry per deferrable load, so the sizes are checked first
    bound_faults = bounded_value_faults(yaml_config) + battery_count_faults(yaml_config)
    if bound_faults:
        app.logger.warning("Refused the YAML sent to /get-json: %s", bound_faults)
        return await make_response(bound_faults, 400)
    # As the numbers they stand for: build_params needs an int where "3.0" or 3.0 was sent
    yaml_config.update(bounded_value_forms(yaml_config))
    # Format YAML to params (format params. check if params match legacy option.json format)
    try:
        params = await build_params(emhass_conf, {}, yaml_config, app.logger)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        app.logger.warning("Refused the YAML sent to /get-json: %s", type(e).__name__)
        return await make_response([_SHAPE_REFUSED], 400)
    if type(params) is bool and not params:
        return await make_response([error_msg_associations_file], 500)
    # Covert formatted parameters from params back into config.json format
    config = param_to_config(params, app.logger)
    # Send params as JSON. A str response would go out as text/html, which a web
    # page could use to run script in EMHASS's origin through the values it posts.
    response = await make_response(orjson.dumps(config), 200)
    response.headers["Content-Type"] = "application/json"
    return response


DB_SERVER_CHANGE_REFUSED = (
    "The server of a database whose login is stored (its host or port, or turning SSL or "
    "certificate checks off, or a different CA file) can only be changed in config.json "
    "followed by a restart, or by an administrator in the EMHASS web UI opened from the "
    "Home Assistant sidebar. Turning SSL or certificate checks on is allowed; turning them "
    "off again needs one of those two. A new server gets the stored login only once that "
    "administrator confirms it in the same web UI, or, outside the add-on, after "
    "server_pins.json in the DATA_PATH folder is deleted and EMHASS restarted. Nothing was "
    "saved"
)
# The settings that may hold the path of a CA bundle in a hand-written config.json
_DB_CA_PATH_KEYS = ("influxdb_verify_ssl", "victoriametrics_verify_ssl")
SAVED_PARAMS_UNREADABLE = (
    "The saved settings cannot be read; restart EMHASS, which rebuilds them, then save "
    "again. Nothing was saved"
)


async def _read_saved_params() -> dict | None:
    """The params in params.json, or None when it is missing or cannot be read, or its
    retrieve_hass_conf is not a dict."""
    from emhass import participant_api

    try:
        params = await participant_api.read_params(emhass_conf)
    except participant_api.ConfigUnreadable:
        return None
    if not isinstance(params, dict):
        return None
    if not isinstance(params.get("retrieve_hass_conf", {}), dict):
        return None
    return params


def _ca_paths(conf) -> dict[str, str]:
    """The CA paths (non-empty texts) in the ``*_verify_ssl`` settings of ``conf``."""
    if not isinstance(conf, dict):
        return {}
    return {
        key: conf[key] for key in _DB_CA_PATH_KEYS if isinstance(conf.get(key), str) and conf[key]
    }


async def _read_config_json(path) -> bytes:
    """config.json's bytes, read as a regular file only and opened without blocking, so a
    FIFO in its place cannot hold a save (state_files.read_regular_file). A link is
    followed, as build_config reads it. OSError (NotARegularFile) otherwise."""
    return await asyncio.to_thread(state_files.read_regular_file, path, nofollow=False)


async def _config_json_ca_paths() -> dict[str, str] | None:
    """The CA paths written in config.json; None when it cannot be read, or holds no
    JSON object, which says nothing about them."""
    try:
        written = orjson.loads(await _read_config_json(emhass_conf["config_path"]))
    except (OSError, orjson.JSONDecodeError):
        return None
    if not isinstance(written, dict):
        return None
    return _ca_paths(written)


def _config_json_is_newer() -> bool:
    """True when config.json was written after params.json: edited by hand since the last
    start or save, which write config.json first."""
    try:
        written = os.stat(emhass_conf["config_path"]).st_mtime_ns
        built = os.stat(state_files.params_path(emhass_conf)).st_mtime_ns
    except OSError:
        return False
    return written > built


async def _saved_ca_paths(saved: dict | None) -> dict[str, str]:
    """The CA paths a save keeps: those in params.json (``saved``), or in config.json when
    params.json cannot be read or config.json was edited by hand after it. A config.json
    that cannot be read or parsed says nothing about them: the params.json ones are kept,
    so a typo in a hand edit does not turn a pinned CA into the default CAs."""
    if saved is None or _config_json_is_newer():
        written = await _config_json_ca_paths()
        if written is not None:
            return written
        if saved is None:
            return {}
    return _ca_paths(saved.get("retrieve_hass_conf"))


async def _take_resent_ca_paths_as_true(request_data: dict) -> None:
    """A posted ``*_verify_ssl`` text equal to the saved CA path counts as true (unchanged).

    GET /get-config returns the path, and the web UI's JSON view or an API client posts
    it back as it is. config_value_faults would refuse that text; as true it passes, and
    _keep_saved_ca_paths keeps the saved path. Only the path _saved_ca_paths gives, the
    one such a save keeps, matches: a text equal to the other file's path stays refused,
    as does any other. True turns no check off, so nothing is weakened.
    """
    posted = {
        key: request_data[key] for key in _DB_CA_PATH_KEYS if isinstance(request_data.get(key), str)
    }
    if not posted:
        return
    kept = await _saved_ca_paths(await _read_saved_params())
    for key, value in posted.items():
        if kept.get(key) == value:
            request_data[key] = True


def _keep_saved_ca_paths(saved_paths: dict[str, str], config: dict, new_params: dict) -> bool:
    """Keep a CA bundle path saved in ``*_verify_ssl`` when a save sends true for it.

    The web UI shows such a setting as a ticked checkbox, since it is on, and cannot show
    the path, so each save from it sends true. Taking that as "the default CAs" would
    drop the path the operator wrote into config.json. A save that sends false still
    turns the check off. ``saved_paths`` is from _saved_ca_paths. Changes ``config``
    (config.json) and ``new_params`` (params.json) in place; True when it kept one.
    """
    new_conf = new_params.get("retrieve_hass_conf")
    if not isinstance(new_conf, dict):
        return False
    kept = False
    for key in _DB_CA_PATH_KEYS:
        path = saved_paths.get(key)
        if path and new_conf.get(key) is True:
            new_conf[key] = path
            config[key] = path
            kept = True
    return kept


def _ingress_administrator_may_move_db() -> bool:
    """True for a Home Assistant administrator on the add-on's ingress, as Home Assistant
    vouches for it: only in a real add-on (``SUPERVISOR_TOKEN`` is set) whose ingress peer
    is the Supervisor's default address (``EMHASS_INGRESS_PEERS`` not set). Only there is
    the peer known to be a Supervisor that adds the user headers and removes a client's
    copy of them."""
    if not os.environ.get("SUPERVISOR_TOKEN", "").strip():
        return False
    if api_auth.INGRESS_PEERS_ENV in os.environ:
        return False
    return api_auth.is_trusted_ingress_request() and api_auth.ha_administrator_request()


async def _db_server_change_refusal(new_params: dict, saved: dict | None):
    """A 400 when a save would move a database whose login is stored, else None.

    The login stays in the secrets and goes to whatever server the saved settings name,
    so a caller who may save settings but cannot read the login could otherwise have it
    sent to a server of their choosing. A Home Assistant administrator on ingress already
    manages the add-on options that hold it. Compared with the saved values, since the
    web UI sends every field on each save. Called with the save lock held, so the saved
    values cannot change between this check and the write. ``saved`` is what
    _read_saved_params read under that lock.
    """
    logins = stored_db_logins(params_secrets)
    if not logins:
        return None
    if _ingress_administrator_may_move_db():
        return None
    if saved is None:
        # Nothing to compare with: the defaults would let any server through
        app.logger.warning(
            "Rejected config save: a database login is stored and the saved "
            "parameters cannot be read to compare its server with"
        )
        return await make_response([SAVED_PARAMS_UNREADABLE], 400)
    changed = db_endpoint_changes(
        saved.get("retrieve_hass_conf") or {},
        new_params.get("retrieve_hass_conf") or {},
        logins,
    )
    if not changed:
        return None
    app.logger.warning(
        "Rejected config save: it changes the server of %s, whose login is stored",
        " and ".join(changed),
    )
    return await make_response([DB_SERVER_CHANGE_REFUSED], 400)


async def _current_config() -> dict | None:
    """The configuration saved now (config.json), or None when there is none to read."""
    path = emhass_conf.get("config_path")
    try:
        if path and Path(path).is_file():
            current = orjson.loads(await _read_config_json(path))
            return current if isinstance(current, dict) else None
    except (OSError, orjson.JSONDecodeError):
        return None
    return None


async def _served_config():
    """The configuration saved now as /get-config serves it, which is what the
    configuration page sends back: config.json or a legacy YAML over the defaults,
    through build_params and param_to_config, so padded lists and legacy names read as
    the page shows them. config.json as it is when that cannot be built, whatever the
    error, else None."""
    try:
        config = await build_config(
            emhass_conf,
            app.logger,
            str(emhass_conf["defaults_path"]),
            str(emhass_conf["config_path"]),
            str(emhass_conf.get("legacy_config_path")),
        )
        if isinstance(config, dict):
            params = await build_params(emhass_conf, {}, config, app.logger)
            if isinstance(params, dict):
                return param_to_config(params, app.logger)
    except Exception as exc:  # noqa: BLE001 - only the reference of the checks
        app.logger.warning(
            "The saved configuration could not be built to compare a save with (%s)",
            type(exc).__name__,
        )
    return await _current_config()


async def _compiled_topology(config, known_topology, known_compiled):
    """The compiled heat_topology of ``config``: ``known_compiled`` when it is
    ``known_topology``, None when there is none or it does not compile."""
    if config is None:
        return None
    topology = config.get("heat_topology")
    if not (isinstance(topology, dict) and topology):
        return None
    if topology == known_topology and known_compiled is not None:
        return known_compiled
    try:
        return await asyncio.to_thread(compile_heat_topology, topology)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None


async def _current_shape(current, defaults, new_topology, new_compiled):
    """config_shape of the configuration saved now, its heat_topology compiled (the
    one to save, when it is the same)."""
    if current is None:
        return None
    compiled = await _compiled_topology(current, new_topology, new_compiled)
    return config_shape(current, defaults, compiled)


@app.route("/set-config", methods=["POST"])
async def parameter_set():
    """
    Receive JSON config, and save config to file (config.json and params.json)

    """
    config = {}
    if not emhass_conf["defaults_path"]:
        return await make_response(["Unable to Obtain defaults_path from emhass_conf"], 500)
    if not emhass_conf["config_path"]:
        return await make_response(["Unable to Obtain config_path from emhass_conf"], 500)

    # Load defaults as a reference point (for sorting) and a base to override
    if (
        os.path.exists(emhass_conf["defaults_path"])
        and Path(emhass_conf["defaults_path"]).is_file()
    ):
        async with aiofiles.open(str(emhass_conf["defaults_path"])) as data:
            content = await data.read()
            config = orjson.loads(content)
    else:
        app.logger.warning(
            "Unable to obtain default config. only parameters passed from request will be saved to config.json"
        )

    # Retrieve sent config json. A body not declared as JSON is refused.
    not_json = await _non_json_body_response()
    if not_json is not None:
        return not_json
    # get_json does not turn two failures into a 400: nesting past Python's recursion
    # limit (RecursionError in the json module) and a body that is not UTF-8
    # (UnicodeDecodeError, raised before it parses).
    try:
        request_data = await request.get_json()
    except (RecursionError, UnicodeDecodeError) as e:
        app.logger.warning("Rejected config save: the body cannot be read: %s", type(e).__name__)
        return await make_response([f"config is invalid: {ORJSON_LIMITS}"], 400)

    # check if data is empty (an empty body without a JSON content type reads as None)
    if not request_data:
        return await make_response(["failed to retrieve config json"], 400)
    if not isinstance(request_data, dict):
        app.logger.warning("Rejected config save: the body is not a JSON object")
        return await make_response(["config is invalid: it must be a JSON object"], 400)

    # The body was parsed by the standard json module, but config.json is written with
    # orjson, which refuses more (ORJSON_LIMITS). Find that out now, but answer it after
    # the checks below that name a setting, and before anything is built or written.
    try:
        orjson.dumps(request_data)
        unwritable = None
    except orjson.JSONEncodeError as e:
        unwritable = e

    # Validate heat_topology at save time instead of at the next optimization
    # run: the compiler's ValueError names the offending field, so surface it
    # in the UI alert now rather than failing an unattended run later.
    heat_topology = request_data.get("heat_topology")
    new_compiled = None
    # An empty text box arrives as null, "", "null" or {} and means "no
    # topology". Anything else that is not an object (a list, a JSON topology
    # quoted as a string) would be saved and then silently ignored at run time.
    if heat_topology not in (None, "", "null") and not isinstance(heat_topology, dict):
        app.logger.warning("Rejected config save: heat_topology is not an object")
        return await make_response(
            [
                "heat_topology is invalid: it must be a JSON object, got "
                f"{type(heat_topology).__name__}"
            ],
            400,
        )
    if isinstance(heat_topology, dict) and heat_topology:
        # The compiler ignores keys it does not know, so a misspelled section
        # (e.g. "source") would compile to zero loads and, in replace mode,
        # remove the configured ones. At save time that is a typo: reject it.
        unknown = sorted(set(heat_topology) - HEAT_TOPOLOGY_KEYS)
        if unknown:
            app.logger.warning("Rejected config save: heat_topology unknown keys %s", unknown)
            return await make_response(
                [
                    f"heat_topology is invalid: unknown key(s) {unknown}; expected "
                    f"{sorted(HEAT_TOPOLOGY_KEYS)}"
                ],
                400,
            )
        try:
            # Off the event loop: a large topology must not stall other requests.
            compiled = await asyncio.to_thread(compile_heat_topology, heat_topology)
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as e:
            # The compiler raises ValueError with a field path; the others are a
            # backstop for malformed entries it does not check explicitly (e.g. a
            # string where an object is expected), which would otherwise surface
            # as an unhandled 500.
            app.logger.warning("Rejected config save: heat_topology invalid: %s", e)
            return await make_response([f"heat_topology is invalid: {e}"], 400)
        else:
            new_compiled = compiled

    # Reject an unusable inverter curve before anything is written: build_params would
    # otherwise clear it (recovery for an already-persisted file), and a silent clear
    # here would leave the user believing the curve is active. The per-inverter settings
    # (#1150) are checked in the same pass, so one answer lists every fault: the curves
    # first, then the other inverter settings.
    try:
        inverter_faults = inverter_power_curve_faults(request_data) + inverter_config_faults(
            request_data
        )
        # A bad battery count would otherwise escape build_params as a 500. The inverter
        # check above already names it when it reads the battery list, so add it once.
        inverter_faults += [
            f for f in battery_count_faults(request_data) if f not in inverter_faults
        ]
    except RecursionError:
        # inverter_config_faults copies the whole body, which a body nested several
        # hundred levels deep cannot survive. orjson has already refused such a body.
        if unwritable is None:
            raise
        inverter_faults = []
    # Settings that become a file name or a database host, checked before they are
    # saved. A saved CA path posted back as it is counts as unchanged first. A key the
    # body leaves out is saved with its default (config, so far). A setting already
    # saved outside its bound (before the bounds) may be saved again unchanged: the
    # configuration saved now, as the page was served it, is the reference.
    await _take_resent_ca_paths_as_true(request_data)
    current = await _served_config()
    inverter_faults += config_value_faults(
        request_data, config, current, saved_model_type=await _saved_model_type()
    )
    # Every run builds one entry per load and solves loads x time steps: the loads, the
    # groups and that product, a heat_topology's included, are held to their bounds
    if not inverter_faults:
        inverter_faults += save_shape_faults(
            config_shape(request_data, config, new_compiled),
            await _current_shape(current, config, heat_topology, new_compiled),
        )
    if inverter_faults:
        app.logger.warning("Rejected config save: settings invalid: %s", inverter_faults)
        return await make_response(inverter_faults, 400)

    if unwritable is not None:
        app.logger.warning("Rejected config save: %s", unwritable)
        return await make_response([f"config is invalid: {unwritable}. {ORJSON_LIMITS}"], 400)

    # The bounded settings as the numbers they stand for, so "30.0" is saved as 30 and
    # every later run can use it
    request_data.update(bounded_value_forms(request_data))
    # Format config by converting to params (format params. check if params match legacy option.json format. If so format)
    try:
        params = await build_params(emhass_conf, params_secrets, request_data, app.logger)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        app.logger.warning("Rejected config save: %s: %s", type(e).__name__, e)
        return await make_response([_SHAPE_REFUSED], 400)
    if type(params) is bool and not params:
        return await make_response([error_msg_associations_file], 500)

    # Covert formatted parameters from params back into config.json format.
    # Overwrite existing default parameters in config
    config.update(param_to_config(params, app.logger))
    # What will be stored, judged as stored: a legacy name in the body (freq,
    # delta_forecast, num_def_loads) is not stored as itself, so the checks above,
    # which read the body, can count a grid or loads the save does not keep
    stored_faults = stored_config_faults(
        config,
        await _compiled_topology(config, heat_topology, new_compiled),
        current,
        await _compiled_topology(current, heat_topology, new_compiled),
    )
    if stored_faults:
        app.logger.warning("Rejected config save: settings invalid: %s", stored_faults)
        return await make_response(stored_faults, 400)
    # The per-load settings as a run reads them: a text or a shape the optimizer cannot
    # use would make every later run a 500
    load_faults, load_forms = stored_load_number_faults(config, current)
    if load_faults:
        app.logger.warning("Rejected config save: settings invalid: %s", load_faults)
        return await make_response(load_faults, 400)
    config.update(load_forms)

    if not os.path.exists(emhass_conf["config_path"].parent):
        return await make_response(["Unable to save config file"], 500)
    if not os.path.exists(emhass_conf["data_path"]):
        return await make_response(["Unable to save params file, missing data_path"], 500)

    # Build both files' contents before writing either, so a failure here leaves the
    # saved pair as it was instead of a new config.json next to an empty params.json.
    try:
        saved_params = await build_params(emhass_conf, params_secrets, config, app.logger)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as e:
        app.logger.warning("Rejected config save: %s: %s", type(e).__name__, e)
        return await make_response([_SHAPE_REFUSED], 400)
    if type(saved_params) is bool and not saved_params:
        return await make_response([error_msg_associations_file], 500)
    config_content = orjson.dumps(config, option=orjson.OPT_INDENT_2).decode()
    params_content = state_files.params_content(emhass_conf["config_path"], saved_params)

    # Each file is replaced whole, so an action reading params.json meanwhile sees the
    # old file or the new one. The lock keeps two saves, on this worker or another,
    # from leaving config.json from one next to params.json from the other.
    async with _open_lock_slot(_config_save_slot()) as slot:
        if not await _wait_for_lock(slot, CONFIG_SAVE_LOCK_WAIT_S):
            app.logger.error("Another configuration save is running. Nothing was saved")
            response = await make_response(
                ["Another configuration save is running. Nothing was saved, retry shortly"],
                409,
            )
            response.headers["Retry-After"] = "1"
            return response
        try:
            # Under the lock: against the params as they are when this save writes
            saved = await _read_saved_params()
            if _keep_saved_ca_paths(await _saved_ca_paths(saved), config, saved_params):
                config_content = orjson.dumps(config, option=orjson.OPT_INDENT_2).decode()
                params_content = state_files.params_content(
                    emhass_conf["config_path"], saved_params
                )
            refused = await _db_server_change_refusal(saved_params, saved)
            if refused is not None:
                return refused
            # A file that cannot be replaced (no space, no permission, a folder in its
            # place) gets a fixed answer, not an unhandled 500. config.json is written
            # first, so when it fails neither file has changed
            try:
                await _write_config_json(emhass_conf["config_path"], config_content)
            except state_files.SharedFolderWrite as exc:
                # The reason is one of EMHASS's fixed texts (a file name at most, no
                # folder, nothing of the content)
                reason = str(exc)
                app.logger.error("%s (%s)", CONFIG_NOT_SAVED_TEXT, reason)
                return await make_response([CONFIG_NOT_SAVED_TEXT, reason], 403)
            except OSError as e:
                app.logger.error("Config save failed: config.json: %s", type(e).__name__)
                return await make_response(["Unable to save config file"], 500)
            try:
                await state_files.write_private(
                    state_files.params_path(emhass_conf), params_content
                )
            except OSError as e:
                app.logger.error("Config save failed: %s: %s", params_file, type(e).__name__)
                return await make_response(["Unable to save params file"], 500)
        finally:
            unlock_file(slot)

    app.logger.info("Saved parameters from webserver")
    return await make_response({}, 200)


SERVER_CHANGES_UNREADABLE = (
    "The saved settings cannot be read; restart EMHASS, which rebuilds them, then reload the page"
)


async def _saved_params_for_pins() -> dict | None:
    """The saved params (params.json), or None when they cannot be read."""
    try:
        return await state_files.read_params(emhass_conf)
    except (state_files.StateFileUnreadable, OSError):
        return None


@app.route("/get-config/server-changes", methods=["GET"])
async def server_changes_get():
    """The stored database logins and remote solver tokens held because their server in
    config.json is not the confirmed one (server_pins), for the configuration page.
    Servers, ports, element ids and labels only, never a login or a token."""
    params = await _saved_params_for_pins()
    if params is None:
        return await make_response([SERVER_CHANGES_UNREADABLE], 500)
    result = await asyncio.to_thread(server_pins.pending, emhass_conf, params_secrets, params)
    result["may_confirm"] = _ingress_administrator_may_move_db()
    return await make_response(result, 200)


@app.route("/set-config/confirm-server", methods=["POST"])
async def server_change_confirm():
    """Confirm the server config.json names for one held login or token ({"key",
    "change"}), or rebuild a server_pins.json that cannot be read ({"key": "rebuild"}).
    Only a Home Assistant administrator on ingress, and only the change the page showed:
    a save never confirms one."""
    if not _ingress_administrator_may_move_db():
        app.logger.warning("Refused a server confirmation: not an administrator on ingress")
        return await make_response([server_pins.CONFIRM_REFUSED], 403)
    not_json = await _non_json_body_response()
    if not_json is not None:
        return not_json
    try:
        body = await request.get_json()
    except (RecursionError, UnicodeDecodeError):
        body = None
    if not isinstance(body, dict):
        return await make_response([server_pins.CONFIRM_UNKNOWN], 400)
    async with _config_save_lock_taken() as taken:
        if not taken:
            response = await make_response(
                ["Another configuration save is running. Nothing was changed, retry shortly"],
                409,
            )
            response.headers["Retry-After"] = "1"
            return response
        params = await _saved_params_for_pins()
        if params is None:
            return await make_response([SERVER_CHANGES_UNREADABLE], 400)
        status, text = await asyncio.to_thread(
            server_pins.confirm,
            emhass_conf,
            params_secrets,
            params,
            body.get("key"),
            body.get("change"),
            app.logger,
        )
    if text is None:
        return await make_response({}, status)
    return await make_response([text], status)


def _runtime_params_for_log(runtimeparams: dict) -> str:
    """The runtime parameters as JSON for a log line, with credentials, the location
    and the API token masked (_redacted_params).

    JSON rather than a Python dict, so the line can be pasted back into the web UI
    to replay a run (#468). As with ``repr()`` before, a string value cannot break
    the line or drive the terminal: ``json.dumps`` escapes the control characters,
    and every other non-printable character (DEL, C1, line separators, format
    characters) is written as a ``\\u`` escape, which keeps the JSON valid. The
    token is masked before that escaping, which could otherwise leave it in a
    spelling the log filter does not recognise.
    """
    try:
        text = api_auth.mask_text(json.dumps(_redacted_params(runtimeparams), ensure_ascii=False))
    except (TypeError, ValueError, RecursionError):
        return str(_redacted_params(runtimeparams))
    return "".join(
        char if char.isprintable() else "\\u007f" if char == "\x7f" else json.dumps(char)[1:-1]
        for char in text
    )


async def _saved_model_type():
    """The model_type in the saved params, or None, for /set-config: a configuration
    saved back as /get-config returned it keeps its model_type."""
    try:
        saved = await state_files.read_params(emhass_conf)
    except (state_files.StateFileUnreadable, OSError):
        return None
    return ((saved or {}).get("optim_conf") or {}).get("model_type")


async def _load_params_and_runtime(request, emhass_conf, logger):
    """
    Loads configuration parameters from params.json and runtime parameters from the request.
    Returns a tuple (params, costfun, runtimeparams) or raises an exception/returns None on failure.
    A body that is JSON but not an object raises RuntimeParamError.
    """
    action_str = " >> Obtaining params: "
    logger.info(action_str)
    params, costfun = await _load_params(emhass_conf, logger)
    if params is None:
        return None, None, None

    # Load runtime params
    try:
        runtimeparams = await request.get_json()
        if runtimeparams:
            logger.info("Passed runtime parameters: " + _runtime_params_for_log(runtimeparams))
        else:
            runtimeparams = {}
    except Exception as e:
        logger.error(f"Error parsing runtime params JSON: {e}")
        logger.error("Check your payload for syntax errors (e.g., use 'false' instead of 'False')")
        runtimeparams = {}
    # A list or a scalar would fail deep inside the run, as a 500
    if not isinstance(runtimeparams, dict):
        raise RuntimeParamError("The runtime parameters must be a JSON object")

    # The body was parsed by the standard json module, which takes more than orjson can
    # write back (ORJSON_LIMITS; orjson.JSONEncodeError is TypeError), so say so here as
    # a bad request rather than letting it escape as a 500.
    try:
        runtimeparams = orjson.dumps(runtimeparams).decode()
    except orjson.JSONEncodeError as e:
        logger.error(f"Unable to read the runtime parameters: {e}. {ORJSON_LIMITS}")
        return None, None, None

    return params, costfun, runtimeparams


async def _load_params(emhass_conf, logger):
    """Load the configuration parameters saved in params.json.

    Returns (params as a JSON string, costfun), or (None, None) on failure.
    """
    costfun = "profit"
    try:
        params = await state_files.read_params(emhass_conf)
    except (state_files.StateFileUnreadable, OSError):
        logger.error(f"{params_file} is unreadable; cannot proceed")
        return None, None
    if params is None:
        logger.error(f"Unable to find {params_file} file")
        return None, None
    # Set local costfun variable
    if isinstance(params.get("optim_conf"), dict):
        costfun = params["optim_conf"].get("costfun", "profit")
    return orjson.dumps(params).decode(), costfun


def _attach_ui_metadata(
    opt_res: pd.DataFrame, input_data_dict: dict, action_name: str = ""
) -> None:
    """Attach optional runtime metadata onto ``opt_res.attrs`` for ``get_injection_dict``."""
    optim_conf = input_data_dict.get("optim_conf") or {}
    retrieve_hass_conf = input_data_dict.get("retrieve_hass_conf") or {}
    fcst = input_data_dict.get("fcst")
    data_path = emhass_conf.get("data_path")
    persisted_snap = last_run.read(data_path) if data_path is not None else None
    cur_stages = input_data_dict.get("stage_times")
    if isinstance(cur_stages, dict) and cur_stages:
        cur_stages_dict = dict(cur_stages)
        if (
            isinstance(persisted_snap, dict)
            and persisted_snap.get("action") == action_name
            and persisted_snap.get("stage_times") == cur_stages_dict
        ):
            last_run_snap = persisted_snap
        else:
            top_level_stages = [
                float(v)
                for k, v in cur_stages_dict.items()
                if "." not in str(k) and isinstance(v, int | float)
            ]
            last_run_snap = {
                "status": "ok",
                "action": action_name,
                "stage_times": cur_stages_dict,
                "duration_total_seconds": sum(top_level_stages),
                "emhass_version": last_run.emhass_version(),
                "schema_version": EMHASS_SCHEMA_VERSION,
            }
    else:
        last_run_snap = persisted_snap

    load_history_meta = None
    df_hist = input_data_dict.get("df_input_data")
    if isinstance(df_hist, pd.DataFrame) and not df_hist.empty:
        var_load = retrieve_hass_conf.get(
            "sensor_power_load_no_var_loads", "sensor.power_load_no_var_loads"
        )
        for col in (f"{var_load}_positive", var_load):
            if col in df_hist.columns:
                hist_s = pd.to_numeric(df_hist[col], errors="coerce").dropna()
                if not hist_s.empty:
                    load_history_meta = {
                        "timestamps": [str(ts) for ts in hist_s.index],
                        "values": [float(v) for v in hist_s.to_numpy()],
                    }
                break

    raw_q = getattr(fcst, "last_pv_quantiles", None) if fcst is not None else None
    pv_quantiles_meta = None
    if isinstance(raw_q, dict):
        pv_quantiles_meta = {
            "bias": raw_q.get("bias"),
            "source": raw_q.get("source"),
        }
        for q_key in ("p50", "p10", "p90"):
            q_val = raw_q.get(q_key)
            if isinstance(q_val, pd.Series) and "timestamps" not in pv_quantiles_meta:
                pv_quantiles_meta["timestamps"] = [str(ts) for ts in q_val.index]
            if isinstance(q_val, list | tuple | pd.Series) or (
                hasattr(q_val, "tolist") and not isinstance(q_val, str | bytes)
            ):
                arr = pd.to_numeric(pd.Series(q_val), errors="coerce")
                pv_quantiles_meta[q_key] = [
                    float(v) if pd.notna(v) else None for v in arr.to_numpy()
                ]
            else:
                pv_quantiles_meta[q_key] = None

    raw_step = retrieve_hass_conf.get("optimization_time_step")
    step_hours = None
    if hasattr(raw_step, "total_seconds"):
        step_hours = float(raw_step.total_seconds() / 3600.0)
    elif isinstance(raw_step, int | float) and raw_step > 0:
        step_hours = float(raw_step) / 60.0

    # Report the actual split, including cutoffs between steps and truncated MPC plans.
    load = input_data_dict.get("p_load_forecast")
    ml_steps = load.attrs.get("ml_steps") if isinstance(load, pd.Series) else None
    if ml_steps is not None and step_hours and 0 < ml_steps < len(opt_res):
        ml_hours = ml_steps * step_hours
        naive_hours = (len(opt_res) - ml_steps) * step_hours
        optim_conf = {
            **optim_conf,
            "effective_load_forecast_method": f"ML ({ml_hours:g}h) + Naive ({naive_hours:g}h)",
        }

    opt_res.attrs["emhass_ui_meta"] = {
        "emhass_version": last_run.emhass_version(),
        "last_run": last_run_snap,
        "optimization_time_step_hours": step_hours,
        "optim_conf": {
            key: optim_conf.get(key)
            for key in (
                "set_use_pv",
                "set_use_battery",
                "set_nodischarge_to_grid",
                "is_electric_load",
                "number_of_deferrable_loads",
                "load_forecast_method",
                "effective_load_forecast_method",
                "weather_forecast_method",
                "weather_forecast_pv_quantile_bias",
                "optimization_backend",
                "costfun",
            )
            if key in optim_conf
        },
        "pv_quantiles": pv_quantiles_meta,
        "load_history_series": load_history_meta,
    }


async def _handle_action_dispatch(
    action_name, input_data_dict, emhass_conf, params, runtimeparams, logger
):
    """
    Dispatches the specific logic based on the action_name.
    Returns (response_msg, status_code).
    """
    # Actions that don't require input_data_dict or have specific flows
    # #1128: pure caller-fed calibration has no HA/config/optimizer side
    # effects, so it is dispatched directly from the request payload.
    if action_name == "pv-bias-calibration":
        action_str = " >> Performing pv-bias-calibration..."
        logger.info(action_str)
        try:
            result = await pv_bias_calibration(runtimeparams, logger)
        except (TypeError, ValueError) as exc:
            logger.error("PV bias calibration: %s", exc)
            return {"error": str(exc)}, 400
        return result, 200

    if action_name == "thermal-model-calibration":
        action_str = " >> Performing thermal-model-calibration..."
        logger.info(action_str)
        try:
            result = await compute_thermal_model_calibration(
                emhass_conf, params, runtimeparams, logger
            )
            injection_dict = get_injection_dict_thermal_calibration(result)
            await _save_injection_dict(injection_dict, emhass_conf["data_path"])
        except RuntimeParamError as exc:
            # Fixed text naming the setting, before the handler below that quotes the error
            logger.error("Thermal model calibration: %s", exc)
            return f"EMHASS >> ERROR: Thermal model calibration refused: {exc}\n", 400
        except Exception as exc:
            logger.error("Thermal model calibration failed: %s", exc)
            return f"EMHASS >> ERROR: Thermal model calibration failed ({exc})\n", 400
        return "EMHASS >> Action thermal-model-calibration executed... \n", 200

    if action_name == "battery-techno-economic":
        action_str = " >> Performing battery-techno-economic..."
        logger.info(action_str)
        try:
            result = await compute_battery_techno_economic(
                emhass_conf, params, runtimeparams, logger
            )
            injection_dict = get_injection_dict_battery_roi(result)
            await _save_injection_dict(injection_dict, emhass_conf["data_path"])
        except RuntimeParamError as exc:
            # Fixed text naming the setting, before the handler below
            logger.error("Battery sizing & ROI: %s", exc)
            return f"EMHASS >> ERROR: Battery sizing & ROI refused: {exc}\n", 400
        except Exception as exc:
            logger.error("Battery sizing & ROI failed: %s", type(exc).__name__)
            return "EMHASS >> ERROR: Battery sizing & ROI failed\n", 400
        return "EMHASS >> Action battery-techno-economic executed... \n", 200

    if action_name == "weather-forecast-cache":
        action_str = " >> Performing weather forecast, try to caching result"
        logger.info(action_str)
        try:
            success = await weather_forecast_cache(emhass_conf, params, runtimeparams, logger)
        except (
            SocFractionError,
            InverterConfigError,
            BatteryConfigError,
            RuntimeParamError,
        ) as exc:
            # The message names only this request's own value, unlike the shared log's tail.
            return f"EMHASS >> ERROR: {exc}\n", 400
        if not success:
            # Not the shared action-log tail: it can hold the lines of concurrent requests, which
            # include their runtime parameters. The reason is in the action log.
            return "EMHASS >> Weather forecast failed, see the action log for the reason... \n", 400
        return "EMHASS >> Weather Forecast has run and results possibly cached... \n", 200

    if action_name == "export-influxdb-to-csv":
        action_str = " >> Exporting InfluxDB data to CSV..."
        logger.info(action_str)
        try:
            success = await export_influxdb_to_csv(None, logger, emhass_conf, params, runtimeparams)
        except RuntimeParamError as exc:
            return f"EMHASS >> ERROR: {exc}\n", 400
        except (SocFractionError, InverterConfigError, BatteryConfigError):
            return await grab_log(action_str), 400
        if success:
            return "EMHASS >> Action export-influxdb-to-csv executed successfully... \n", 200
        return await grab_log(action_str), 400

    # Actions requiring input_data_dict
    if action_name == "publish-data":
        action_str = " >> Publishing data..."
        logger.info(action_str)
        opt_res = await publish_data(input_data_dict, logger)
        # A count only: the posts Home Assistant had no time left for, or did not confirm
        # before the deadline
        not_posted = (
            opt_res.attrs.get("entities_not_posted", 0) if isinstance(opt_res, pd.DataFrame) else 0
        )
        if not_posted:
            return (
                "EMHASS >> Action publish-data executed, but Home Assistant took too long "
                f"to accept all posts: {int(not_posted)} entities were not posted or not "
                "confirmed... \n",
                200,
            )
        return "EMHASS >> Action publish-data executed... \n", 200

    # Mapping for optimization actions to their functions
    optim_actions = {
        "perfect-optim": perfect_forecast_optim,
        "dayahead-optim": dayahead_forecast_optim,
        "naive-mpc-optim": naive_mpc_optim,
    }

    if action_name in optim_actions:
        action_str = f" >> Performing {action_name}..."
        logger.info(action_str)
        try:
            opt_res = await optim_actions[action_name](input_data_dict, logger)
        except InverterConfigError as exc:
            # Above one inverter the optimizer refuses a plan it cannot build (perfect-optim,
            # or a PV forecast with no per-inverter split): a bad request, not a crash.
            logger.error("%s", exc)
            return await grab_log(action_str), 400
        # False: the action stopped before the solver, e.g. on a rejected
        # runtime forecast (#1135); there is no plan to render.
        if isinstance(opt_res, bool) and not opt_res:
            return await grab_log(action_str), 400
        if isinstance(opt_res, pd.DataFrame):
            _attach_ui_metadata(opt_res, input_data_dict, action_name=action_name)
        injection_dict = get_injection_dict(opt_res)
        await _save_injection_dict(injection_dict, emhass_conf["data_path"])
        return f"EMHASS >> Action {action_name} executed... \n", 200

    # Delegate Machine Learning actions to helper
    ml_response = await _handle_ml_actions(action_name, input_data_dict, emhass_conf, logger)
    if ml_response:
        return ml_response

    # Fallback for invalid action
    logger.error("ERROR: passed action is not valid")
    return "EMHASS >> ERROR: Passed action is not valid... \n", 400


async def _handle_ml_actions(action_name, input_data_dict, emhass_conf, logger):
    """
    Helper function to handle Machine Learning specific actions.
    Returns (msg, status) if action is handled, otherwise None.
    """
    # forecast-model-fit
    if action_name == "forecast-model-fit":
        action_str = " >> Performing a machine learning forecast model fit..."
        logger.info(action_str)
        df_fit_pred, _, mlf = await forecast_model_fit(input_data_dict, logger)
        injection_dict = get_injection_dict_forecast_model_fit(df_fit_pred, mlf)
        await _save_injection_dict(injection_dict, emhass_conf["data_path"])
        return "EMHASS >> Action forecast-model-fit executed... \n", 200

    # forecast-model-predict
    if action_name == "forecast-model-predict":
        action_str = " >> Performing a machine learning forecast model predict..."
        logger.info(action_str)
        df_pred = await forecast_model_predict(input_data_dict, logger)
        if df_pred is None:
            return await grab_log(action_str), 400

        table1 = df_pred.reset_index().to_html(classes="mystyle", index=False)
        injection_dict = {
            "title": "<h2>Custom machine learning forecast model predict</h2>",
            "subsubtitle0": "<h4>Performed a prediction using a pre-trained model</h4>",
            "table1": table1,
        }
        await _save_injection_dict(injection_dict, emhass_conf["data_path"])
        return "EMHASS >> Action forecast-model-predict executed... \n", 200

    # forecast-model-tune
    if action_name == "forecast-model-tune":
        action_str = " >> Performing a machine learning forecast model tune..."
        logger.info(action_str)
        df_pred_optim, mlf = await forecast_model_tune(input_data_dict, logger)
        if df_pred_optim is None or mlf is None:
            return await grab_log(action_str), 400

        injection_dict = get_injection_dict_forecast_model_tune(df_pred_optim, mlf)
        await _save_injection_dict(injection_dict, emhass_conf["data_path"])
        return "EMHASS >> Action forecast-model-tune executed... \n", 200

    # forecast-calibration
    if action_name == "forecast-calibration":
        action_str = " >> Performing a load forecast calibration..."
        logger.info(action_str)
        result = await forecast_calibration(input_data_dict, logger)
        if result is None:
            return await grab_log(action_str), 400

        injection_dict = get_injection_dict_forecast_calibration(result)
        await _save_injection_dict(injection_dict, emhass_conf["data_path"])
        return "EMHASS >> Action forecast-calibration executed... \n", 200

    # regressor-model-fit
    if action_name == "regressor-model-fit":
        action_str = " >> Performing a machine learning regressor fit..."
        logger.info(action_str)
        await regressor_model_fit(input_data_dict, logger)
        return "EMHASS >> Action regressor-model-fit executed... \n", 200

    # regressor-model-predict
    if action_name == "regressor-model-predict":
        action_str = " >> Performing a machine learning regressor predict..."
        logger.info(action_str)
        await regressor_model_predict(input_data_dict, logger)
        return "EMHASS >> Action regressor-model-predict executed... \n", 200

    return None


async def _save_injection_dict(injection_dict, data_path):
    """Helper to save the results page's parts (JSON, in the private folder)."""
    await state_files.write_injection({**emhass_conf, "data_path": data_path}, injection_dict)


@app.route("/api/v1/last-run", methods=["GET"])
async def api_v1_last_run():
    """Return metadata about the most recent optimization run.

    Always-200 envelope with status enum:
      - "no-run": no optim has completed yet (or state lost on restart with no disk file)
      - "ok": last solve succeeded
      - "infeasible": solver returned Infeasible
      - "error": run errored out

    Other fields are populated for status != "no-run"; null otherwise.

    Schema: docs/api/v1/last-run.schema.json (JSON Schema draft 2020-12).
    """
    snap = last_run.read(emhass_conf["data_path"])
    if snap is None:
        response_body = {
            "status": "no-run",
            "timestamp": None,
            "action": None,
            "stage_times": None,
            "duration_total_seconds": None,
            "emhass_version": last_run.emhass_version(),
            "schema_version": EMHASS_SCHEMA_VERSION,
            "infeasible": None,
            "error_message": None,
        }
    else:
        response_body = snap

    response = await make_response(orjson.dumps(response_body))
    response.headers["Content-Type"] = "application/json"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/api/v1/plan", methods=["GET"])
async def api_v1_plan():
    """Return the latest optimization plan as structured JSON.

    Always-200 envelope with status enum:
      - "no-run": no optim has completed yet (state lost on restart with no disk file)
      - "ok": a plan is available

    Schema: docs/api/v1/plan.schema.json (JSON Schema draft 2020-12).
    """
    snap = plan_store.read(emhass_conf["data_path"])
    if snap is None:
        response_body = {
            "status": "no-run",
            "generated_at": None,
            "emhass_schema_version": EMHASS_SCHEMA_VERSION,
            "plan": None,
        }
    else:
        # what made it (a participant API commit) is this server's own bookkeeping
        served = {k: v for k, v in snap.items() if k not in ("origin", "plan_id")}
        response_body = {"status": "ok", **served}

    response = await make_response(orjson.dumps(response_body))
    response.headers["Content-Type"] = "application/json"
    response.headers["Cache-Control"] = "no-store"
    return response


def _log_escape(char: str) -> str:
    """One character as it is safe to log: a backslash is doubled, a printable
    character is kept, anything else becomes a visible backslash escape."""
    if char == "\\":
        return "\\\\"
    if char.isprintable():
        return char
    code = ord(char)
    kind = "x%02x" if code < 0x100 else "u%04x" if code < 0x10000 else "U%08x"
    return "\\" + kind % code


def _log_safe(value: object, limit: int = 200, *, double_backslash: bool = True) -> str:
    """Render request-derived text as bounded, single-line log text.

    The API token is masked first: truncating or escaping it beforehand would
    leave a prefix or a spelling that the record-level masking cannot match.
    Then at most ``limit`` characters are kept; a backslash and every
    non-printable character (control characters, DEL, C1, Unicode line and
    paragraph separators, bidi overrides, zero-width and other format
    characters) become visible escapes, and printable text is left as it is.
    An escape is at most ten characters, so the output is at most ``limit * 10``
    plus the truncation marker. ``double_backslash=False`` keeps a backslash as
    it is, for text that already carries ``repr``'s escapes.
    """
    text = api_auth.mask_text(str(value))
    cut = len(text) > limit
    escape = _log_escape if double_backslash else lambda c: c if c == "\\" else _log_escape(c)
    text = "".join(map(escape, text[:limit]))
    return text + "...[truncated]" if cut else text


def _safe_exc_info(exc: BaseException):
    """``exc_info`` for logging ``exc`` with its message made log-safe.

    The logging module prints ``Type: message`` from the exception itself, so a
    request-derived message would reach the log unescaped. The traceback frames
    are kept; the message is escaped and bounded, and the chained exceptions
    (whose messages are equally unvetted) are left out.
    """
    cls = type(exc)
    proxy_cls = type(
        cls.__name__, (Exception,), {"__module__": cls.__module__, "__qualname__": cls.__qualname__}
    )
    proxy = proxy_cls(_log_safe(exc)).with_traceback(exc.__traceback__)
    return proxy_cls, proxy, exc.__traceback__


_DRY_RUN_LINE_LIMIT = 1000
_UNRENDERABLE_RECORD = "A log record could not be rendered safely"


def _dry_run_record_safe(record: logging.LogRecord) -> bool:
    """Make a warning or error that ``app.logger`` records during a dry run safe.

    Request values reach these records from many places: the flag and inverter
    checks, ``treat_runtimeparams`` and the run itself log them with ``%s`` or
    ``repr`` on this logger, and the response collects the same text. So the
    record is made safe once, here, before any handler of this logger sees it:
    the message is masked, bounded and escaped, and the exception is replaced by
    :func:`_safe_exc_info`. The text logging cached from the original exception
    is dropped, so it is rebuilt from the safe one. A message that carries
    ``repr``'s own backslashes keeps its wording. A record that cannot be
    rendered becomes a fixed message instead, with no arguments, exception or
    stack. INFO lines, records of other loggers and every record outside a dry
    run are left alone.
    """
    if record.levelno < logging.WARNING or _dry_run_log.get() is None:
        return True
    try:
        record.msg = _log_safe(record.getMessage(), _DRY_RUN_LINE_LIMIT, double_backslash=False)
        if record.exc_info and record.exc_info[1] is not None:
            record.exc_info = _safe_exc_info(record.exc_info[1])
    except Exception:  # noqa: BLE001 - a log call must not fail the request
        record.msg = _UNRENDERABLE_RECORD
        record.exc_info = record.stack_info = None
    record.args = record.exc_text = None
    return True


app.logger.addFilter(_dry_run_record_safe)


_participant_service: tuple[bytes, object] | None = None  # (what it was built from, the service)
PARTICIPANT_BODY_MAX = 1 << 20  # 1 MiB
# As Quart's own BODY_TIMEOUT bounds get_data(): a body that stalls is refused.
PARTICIPANT_BODY_TIMEOUT_S = 30.0


async def _problem(status: int, title: str, detail: str = "", retry_after: str | None = None):
    """An RFC 9457 problem response."""
    body = {"type": "about:blank", "title": title, "status": status, "detail": detail}
    response = await make_response(orjson.dumps(body), status)
    response.headers["Content-Type"] = "application/problem+json"
    response.headers["Cache-Control"] = "no-store"
    if retry_after:
        response.headers["Retry-After"] = retry_after
    return response


# no automatic OPTIONS answer: the hook leaves this route to its own token check,
# so an OPTIONS request is gated as on every other route
@app.route("/participant/v1/<path:op>", methods=["GET", "POST"], provide_automatic_options=False)
async def participant_v1(op: str):
    """This EMHASS's devices, served to a coordinator elsewhere: the
    participant API (home-energy-optimizer's participant-api.v1.json) -
    describe, baseline, query, commit. Off unless `participant_api` is set;
    every call presents the `participant_token` secret. Only a commit has an
    effect: the chosen plan is published, under `participant_api.publish_prefix`.
    """
    global _participant_service
    from emhass import participant_api

    if (request.content_length or 0) > PARTICIPANT_BODY_MAX:
        # A query or a commit is a few kB; refused before the body is read.
        return await _problem(413, "Content Too Large", f"at most {PARTICIPANT_BODY_MAX} bytes")
    # A commit this EMHASS cannot take is refused as such (409: nothing ran),
    # never "unavailable" (503), which a coordinator reads as "it may have run"
    refused = (409, "Conflict") if op == "commit" else (503, "Service Unavailable")
    token = params_secrets.get("participant_token")
    if not token:
        return await _problem(*refused, "set participant_token in the secrets")
    if not api_auth.is_text(token):
        return await _problem(*refused, "participant_token must be valid text")
    if len(token) < api_auth.MIN_LENGTH:
        # as the API token: a short token is guessable, so it is not served
        return await _problem(
            *refused, f"participant_token must be at least {api_auth.MIN_LENGTH} characters"
        )
    if api_auth.is_example_token(token):
        # as the API token: a value published in the docs is known to everyone
        return await _problem(*refused, "participant_token is a published placeholder value")
    presented = request.headers.get("Authorization", "").encode()
    if not hmac.compare_digest(presented, f"Bearer {token}".encode()):
        # Before any file or body is read: a caller without the token learns
        # nothing of the configuration and costs nothing more.
        return await _problem(401, "Unauthorized", "present participant_token as a bearer token")
    try:
        params = await participant_api.read_params(emhass_conf)
    except participant_api.ConfigUnreadable as exc:
        return await _problem(*refused, str(exc))
    if params is None or not isinstance(params["optim_conf"].get("participant_api"), dict):
        return await _problem(404, "Not Found", "the participant API is off (set participant_api)")
    if _web_workers() > 1:
        # A coordinator's answers live in one worker's memory: its commit, sent
        # to another worker, would name an answer that worker never gave.
        return await _problem(
            *refused, "the participant API needs one web worker (WEB_CONCURRENCY=1)"
        )
    try:
        service = await _participant_service_for_params()
    except Exception as exc:  # noqa: BLE001 - nothing ran: said so
        service = None
        participant_logger.warning(f"participant API: the service could not be started ({exc})")
    if service is None:
        return await _problem(*refused, "the participant API could not be started")
    # A chunked body has no Content-Length: the limit holds on what arrives,
    # and the whole body must arrive in time.
    received = bytearray()

    async def receive() -> bool:
        async for chunk in request.body:
            received.extend(chunk)
            if len(received) > PARTICIPANT_BODY_MAX:
                return False
        return True

    try:
        within = await asyncio.wait_for(receive(), PARTICIPANT_BODY_TIMEOUT_S)
    except TimeoutError:
        return await _problem(
            408,
            "Request Timeout",
            f"the body did not arrive within {PARTICIPANT_BODY_TIMEOUT_S:g} s",
        )
    if not within:
        return await _problem(413, "Content Too Large", f"at most {PARTICIPANT_BODY_MAX} bytes")
    body = bytes(received)
    # A commit ends a live run - it writes the latest results and publishes - so
    # it takes the live-optimization slot, as POST /action/<optimization> does
    # (the service's `begin`), and is refused (429) while this EMHASS runs its
    # own. It is answered at once (202) and runs after, holding the slot until
    # it has; its outcome is then at GET /participant/v1/commit/<id>. Queries
    # are not slotted: they write nothing, and belong to another EMHASS's run.
    status, out = await asyncio.to_thread(
        service.handle, request.method, f"/v1/{op}", dict(request.headers), body
    )
    response = await make_response(orjson.dumps(out), status)
    response.headers["Content-Type"] = (
        "application/problem+json" if status >= 400 else "application/json"
    )
    response.headers["Cache-Control"] = "no-store"
    if status in (429, 503):
        response.headers["Retry-After"] = "2"
    return response


@app.route("/api/v1/dry-run/<action_name>", methods=["POST"])
async def api_v1_dry_run(action_name: str):
    """Solve an optimization as POST /action/<action_name> would, and return
    the plan instead of keeping it.

    The body is the action's body. Nothing is written: no results CSV, entity
    file, plan store, last-run record, weather cache, model or publish, and
    the OptimizationCache is left as the last live run left it. No forecast
    service is called: it plans with the forecasts in the body, or those live
    runs saved, so it spends no provider's quota. The response
    carries the run record /api/v1/last-run would have served, the plan
    /api/v1/plan would have served, and the warnings and errors this request
    logged, and no other request's.

    HTTP 200: the solver ran; ``status`` says how (ok, infeasible, error).
    HTTP 400: refused, or stopped before the solver; ``status`` is "not-run".
    HTTP 413: the body is over MAX_CONTENT_LENGTH (16 MB); ``status`` is "not-run".
    HTTP 429: another dry run is running (one runs at a time); ``status`` is "not-run".
    HTTP 500: the run failed; ``status`` is "not-run".

    Schema: docs/api/v1/dry-run.schema.json (JSON Schema draft 2020-12).
    """
    records: list[tuple[int, str]] = []
    token = _dry_run_log.set(records)
    headers = {}
    try:
        # One dry run at a time: a burst of them, which cold-solve, must never
        # queue ahead of the live MPC run. One that arrives while another runs,
        # on this worker or another, gets 429.
        async with _open_lock_slot(_dry_run_slot()) as slot:
            if not try_lock_file(slot):
                app.logger.error(
                    "Another dry run is running, and one runs at a time. Retry shortly. "
                    "Nothing was run"
                )
                body, code = {"status": "not-run", "plan": None}, 429
                headers["Retry-After"] = "2"
            else:
                try:
                    body, code = await _dry_run(action_name)
                finally:
                    unlock_file(slot)
    except HTTPException as exc:  # e.g. 413: the body is over MAX_CONTENT_LENGTH
        app.logger.error(f"{exc.description} Nothing was run")
        body, code = {"status": "not-run", "plan": None}, exc.code or 400
    except Exception as exc:  # noqa: BLE001 - reported in the response, never raised
        # The line names the error's type and place, never its text: that can quote
        # the request, and the response returns this line. The text and the
        # traceback stay in the console log (exc_info, made safe by
        # _dry_run_record_safe), which the response does not carry.
        app.logger.error(
            f"Dry run of {_log_safe(action_name)} failed "
            f"({_log_safe(type(exc).__name__ + error_place(exc))}); see the log",
            exc_info=exc,
        )
        body, code = {"status": "not-run", "plan": None}, 500
    finally:
        _dry_run_log.reset(token)
    response_body = {
        "dry_run": True,
        "action": action_name,
        **body,
        "warnings": [msg for level, msg in records if level == logging.WARNING],
        "errors": [msg for level, msg in records if level >= logging.ERROR],
    }
    response = await make_response(orjson.dumps(response_body), code)
    response.headers["Content-Type"] = "application/json"
    response.headers["Cache-Control"] = "no-store"
    response.headers.update(headers)
    return response


def _explain(message: str) -> None:
    """Log ``message`` as the dry run's error, unless it has logged one already."""
    if not any(level >= logging.ERROR for level, _ in _dry_run_log.get() or []):
        app.logger.error(message)


async def _dry_run(action_name: str) -> tuple[dict, int]:
    """Run ``action_name`` as a dry run. Returns (body, HTTP status)."""
    not_run = {"status": "not-run", "plan": None}
    wrappers = {
        "perfect-optim": perfect_forecast_optim,
        "dayahead-optim": dayahead_forecast_optim,
        "naive-mpc-optim": naive_mpc_optim,
    }
    if action_name not in DRY_RUN_ACTIONS:
        app.logger.error(
            f"A dry run is for {', '.join(DRY_RUN_ACTIONS)}, not '{_log_safe(action_name)}'. "
            "Nothing was run"
        )
        return not_run, 400
    raw = await request.get_data()
    if not raw.strip():
        runtime = {}  # no body, as /action/<action> allows
    else:
        try:
            runtime = orjson.loads(raw)
        except orjson.JSONDecodeError as exc:
            app.logger.error(f"The body is not JSON ({exc}). Nothing was run")
            return not_run, 400
    if not isinstance(runtime, dict):
        app.logger.error("The body must be a JSON object. Nothing was run")
        return not_run, 400
    problem = dry_run_request_problem(runtime, dry_run=True)
    if problem:
        app.logger.error(problem)
        return not_run, 400
    runtime.pop("dry_run", None)
    for key in DRY_RUN_FLAGS:
        if key in runtime:
            runtime[key] = read_flag(runtime[key], key)

    # orjson reads nesting up to 1024 levels deep but writes only 254 (ORJSON_LIMITS).
    try:
        runtime_json = orjson.dumps(runtime).decode()
    except orjson.JSONEncodeError as exc:
        app.logger.error(f"The body cannot be used ({exc}). {ORJSON_LIMITS}. Nothing was run")
        return not_run, 400

    if runtime:
        app.logger.info(f"Passed runtime parameters: {_runtime_params_for_log(runtime)}")
    params, costfun = await _load_params(emhass_conf, app.logger)
    if params is None:
        _explain("The configuration could not be read. Nothing was run")
        return not_run, 400
    try:
        input_data_dict = await set_input_data_dict(
            emhass_conf,
            costfun,
            params,
            runtime_json,
            action_name,
            app.logger,
            dry_run=True,
        )
    except RuntimeParamError as exc:
        app.logger.error(f"{exc}. Nothing was run")
        return not_run, 400
    if not input_data_dict:
        _explain("The inputs could not be built; see the warnings. Nothing was solved")
        return not_run, 400
    try:
        opt_res = await wrappers[action_name](input_data_dict, app.logger)
    except InverterConfigError as exc:
        # Same as /action: a plan the inverter settings rule out is a bad request.
        _explain(str(exc))
        return not_run, 400
    except RuntimeParamError as exc:
        # Same as /action: a runtime value the optimizer can only check once the
        # run's horizon is known, e.g. a deferrable_load_groups max_power list (#1366).
        # Logged as an error, not explained, so it shows even after an earlier
        # recoverable error, such as a runtime site that was refused.
        app.logger.error(f"{exc}. Nothing was solved")
        return not_run, 400
    finally:
        if "rh" in input_data_dict:
            await input_data_dict["rh"].close()
    # False: the action stopped before the solver, e.g. on a rejected runtime
    # forecast (#1135); there is no plan.
    if not isinstance(opt_res, pd.DataFrame):
        _explain("The run stopped before the solver; see the warnings. Nothing was solved")
        return not_run, 400
    run = input_data_dict.get("run_record")
    if run is None:
        app.logger.error("The dry run's record could not be built")
        return not_run, 500
    return {**run, "plan": plan_store.serialize(opt_res)}, 200


@app.route("/healthz", methods=["GET"])
async def healthz():
    """Liveness/readiness probe for container watchdogs.

    HTTP 200 status:"ok"       -> a run exists (and is within ?max_age_seconds= if given)
    HTTP 503 status:"degraded" -> no run yet, or the run is older than the requested window

    Recency-only: an infeasible/errored last solve is still a healthy server; the raw
    result is reported as last_run_status for diagnostics. Unauthenticated, read-only.
    Schema: docs/api/healthz.schema.json (JSON Schema draft 2020-12).
    """
    raw = request.args.get("max_age_seconds")
    try:
        max_age = int(raw) if raw is not None else None
    except (TypeError, ValueError):
        max_age = None  # graceful-ignore: a 400 would read as "unhealthy" to a watchdog
    snap = last_run.read(emhass_conf["data_path"])
    has_run = snap is not None
    stale = (
        max_age is not None
        and has_run
        and not last_run.is_recent(emhass_conf["data_path"], max_age)
    )
    status, code = _health_verdict(has_run, stale)
    body = {
        "status": status,
        "boot_ts": app.config.get("boot_ts"),
        "last_run_ts": snap.get("timestamp") if snap else None,
        "last_run_status": snap.get("status") if snap else None,
        "versions": {
            "emhass": last_run.emhass_version(),
            "python": platform.python_version(),
            "schema_version": EMHASS_SCHEMA_VERSION,
        },
    }
    response = await make_response(orjson.dumps(body), code)
    response.headers["Content-Type"] = "application/json"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.route("/action/<action_name>", methods=["POST"])
async def action_call(action_name: str):
    """Reject concurrent live optimizations before loading inputs or writing results.

    The non-blocking file lock also protects against another Gunicorn worker.
    publish-data and dry runs are not locked; atomic result files remain readable.
    An action name EMHASS does not know is refused first, without logging it.
    The request's status and error body come from its own log lines (_RequestLog).
    """
    if action_name not in WEB_ACTIONS:
        app.logger.error("ERROR: passed action is not valid")
        return await make_response("EMHASS >> ERROR: Passed action is not valid... \n", 400)
    request_log = _RequestLog()
    token = _request_log.set(request_log)
    try:
        return await _action_call_logged(action_name)
    except state_files.InputFileRefused:
        # set_input_data_dict answers these with a 400 already; any other reader too
        app.logger.error(state_files.INPUT_REFUSED_TEXT)
        return await make_response("EMHASS >> ERROR: " + state_files.INPUT_REFUSED_TEXT + "\n", 400)
    finally:
        request_log.closed = True
        _request_log.reset(token)


async def _action_call_logged(action_name: str):
    if action_name not in {"naive-mpc-optim", "dayahead-optim", "perfect-optim"}:
        return await _action_call_unlocked(action_name)

    try:
        slot = await asyncio.to_thread(open, _live_optim_slot(), "a+")
    except OSError as exc:
        # Fail closed: without the lock an overlapping run could not be told apart,
        # so nothing is loaded, solved or written. The caller may retry.
        app.logger.warning(
            "Live optimization lock unavailable (%s); %s rejected (503)", exc, action_name
        )
        response = await make_response(
            "EMHASS >> The live optimization lock is unavailable. "
            "Retry shortly; this request was not run.\n",
            503,
        )
        response.headers["Retry-After"] = "2"
        return response

    try:
        if not try_lock_file(slot):
            # Warning only, and no " >> ": an ERROR line in the shared action log
            # would make the in-flight request incorrectly report a failure.
            app.logger.warning(
                "Another live optimization is running; %s rejected (429)", action_name
            )
            response = await make_response(
                "EMHASS >> Another live optimization is running. "
                "Retry shortly; this request was not run.\n",
                429,
            )
            response.headers["Retry-After"] = "2"
            return response
        try:
            return await _action_call_unlocked(action_name)
        finally:
            unlock_file(slot)
    finally:
        await asyncio.to_thread(slot.close)


def _saved_continual_publish(params: str) -> bool:
    """Whether continual_publish is on in the saved configuration (params.json, as
    _load_params returns it), whatever a request sets at runtime."""
    saved = orjson.loads(params).get("retrieve_hass_conf") or {}
    return bool(saved.get("continual_publish", False))


async def _action_call_unlocked(action_name: str):
    """Existing action dispatch, called with the live-optimization slot if needed."""
    # A body that is not declared as JSON is refused; an empty body is fine
    not_json = await _non_json_body_response()
    if not_json is not None:
        return not_json

    # Load Parameters
    try:
        params, costfun, runtimeparams = await _load_params_and_runtime(
            request, emhass_conf, app.logger
        )
    except RuntimeParamError as exc:
        app.logger.warning("Rejected runtime parameter: %r", str(exc))
        return await make_response(f"EMHASS >> ERROR: {exc}\n", 400)
    if params is None:
        return await make_response(await grab_log(" >> Obtaining params: "), 400)
    # A dry run has a URL of its own. Asked for here, it is refused before
    # anything runs: running live would replace the plan the caller meant to keep.
    runtime = orjson.loads(runtimeparams)
    problem = dry_run_request_problem(runtime, dry_run=False) if isinstance(runtime, dict) else None
    if problem:
        app.logger.error(problem)
        return await make_response(f"EMHASS >> ERROR: {problem}\n", 400)
    return await _run_action(action_name, params, costfun, runtimeparams)


async def _run_action(
    action_name: str,
    params: str,
    costfun: str,
    runtimeparams: str,
    outcome: dict | None = None,
):
    """Run an action with its runtime parameters (JSON) read already: the part a request
    and a scheduled run share. Needs an app context, not a request.

    ``outcome``, when given, gets ``made_plan``: whether this very run made a plan."""
    global continual_publish_thread
    global injection_dict

    # Check for actions that do not need input_data_dict
    if action_name in [
        "weather-forecast-cache",
        "export-influxdb-to-csv",
        "pv-bias-calibration",
        "thermal-model-calibration",
        "battery-techno-economic",
    ]:
        msg, status = await _handle_action_dispatch(
            action_name, None, emhass_conf, params, runtimeparams, app.logger
        )
        if status == 400 or action_name in (
            "pv-bias-calibration",
            "thermal-model-calibration",
            "battery-techno-economic",
        ):
            return await make_response(msg, status)

        # Check logs for these specific actions
        action_str = f" >> Performing {action_name}..."
        if not await check_file_log(action_str):
            return await make_response(msg, status)
        return await make_response(await grab_log(action_str), 400)

    # Set Input Data Dict (Common for all other actions)
    action_str = " >> Setting input data dict"
    app.logger.info(action_str)
    try:
        input_data_dict = await set_input_data_dict(
            emhass_conf, costfun, params, runtimeparams, action_name, app.logger
        )
    except RuntimeParamError as exc:
        # The message names only this request's own parameter, unlike the shared log's tail.
        app.logger.warning("Rejected runtime parameter: %r", str(exc))
        return await make_response(f"EMHASS >> ERROR: {exc}\n", 400)

    if not input_data_dict:
        return await make_response(await grab_log(action_str), 400)

    # Handle Continual Publish Threading. The loop only starts when continual_publish
    # is on in the saved configuration; a runtime false still skips it for this run.
    rh_handed_to_thread = False
    if input_data_dict["retrieve_hass_conf"].get("continual_publish", False):
        if not _saved_continual_publish(params):
            app.logger.info(
                "continual_publish is set for this run only: the background loop "
                "starts only when it is enabled in the saved configuration"
            )
        elif len(continual_publish_thread) == 0:
            rh_handed_to_thread = True
            continual_loop = app.add_background_task(
                continual_publish, input_data_dict, entity_path, app.logger
            )
            continual_publish_thread.append(continual_loop)

    # Execute Action
    try:
        msg, status = await _handle_action_dispatch(
            action_name, input_data_dict, emhass_conf, params, runtimeparams, app.logger
        )
    except RuntimeParamError as exc:
        # A file name that would leave the data folder (utils.data_file_path)
        app.logger.warning("Rejected runtime parameter: %r", str(exc))
        msg, status = f"EMHASS >> ERROR: {exc}\n", 400
        return await make_response(msg, status)
    finally:
        if outcome is not None:
            outcome["made_plan"] = input_data_dict.get("made_plan") is True
        # Close HTTP session unless this rh was handed to the continual_publish thread.
        # Each call to set_input_data_dict creates a fresh rh, so closing here only
        # affects this request's rh, not any previously started background thread's.
        if not rh_handed_to_thread and "rh" in input_data_dict:
            await input_data_dict["rh"].close()

    # Final Log Check & Response
    if status == 200:
        if not await check_file_log(" >> "):
            return await make_response(msg, 200)
        return await make_response(await grab_log(" >> "), 400)

    return await make_response(msg, status)


# How long the once-a-day run waits for another optimization to end: as long as the
# longest history retrieval may take
SCHEDULED_DAYAHEAD_WAIT_S = 7200.0
_scheduler_task: asyncio.Task | None = None


def _start_scheduler() -> None:
    """Start the scheduler's loop, which does nothing while scheduler_enabled is off."""
    global _scheduler_task
    slot = None

    async def read_conf() -> dict | None:
        params = await state_files.read_params(emhass_conf)
        return (params or {}).get("retrieve_hass_conf")

    def is_leader() -> bool:
        """One web worker schedules: the one that holds this lock file, until it ends."""
        nonlocal slot
        if slot is not None:
            return True
        live = _live_optim_slot()
        try:
            opened = open(live.with_name(live.name.replace("live-optim", "scheduler")), "a+")
        except OSError as exc:
            app.logger.warning("Scheduler: its lock file is unavailable (%s)", type(exc).__name__)
            return False
        if try_lock_file(opened):
            slot = opened
            return True
        opened.close()
        return False

    task: asyncio.Task | None = None

    async def loop() -> None:
        global _scheduler_task
        try:
            async with app.app_context():
                await scheduler.run_scheduler(read_conf, is_leader, _run_scheduled, app.logger)
        finally:
            if _scheduler_task is task:
                _scheduler_task = None
            if slot is not None:
                unlock_file(slot)
                slot.close()

    task = _scheduler_task = asyncio.create_task(loop())


async def _stop_scheduler() -> None:
    global _scheduler_task
    task, _scheduler_task = _scheduler_task, None
    if task is not None and not task.done() and task.get_loop() is asyncio.get_running_loop():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _run_scheduled(action_name: str) -> None:
    """Run a scheduled optimization as POST /action/<action_name> would, then publish it.

    It holds the live-optimization slot until it has published. While another
    optimization holds it, an MPC run is skipped and the day-ahead run waits."""
    # Its log lines are its own: a request running meanwhile never answers with them
    request_log = _RequestLog()
    token = _request_log.set(request_log)
    try:
        async with _open_lock_slot(_live_optim_slot()) as slot:
            wait_s = SCHEDULED_DAYAHEAD_WAIT_S if action_name == scheduler.DAYAHEAD else 0.0
            if not await _wait_for_lock(slot, wait_s):
                app.logger.warning(
                    "Scheduled %s skipped: another optimization is running", action_name
                )
                return
            try:
                await _optimize_and_publish(action_name)
            finally:
                unlock_file(slot)
    finally:
        request_log.closed = True
        _request_log.reset(token)


async def _optimize_and_publish(action_name: str) -> None:
    app.logger.info("Scheduled %s started", action_name)
    params, costfun = await _load_params(emhass_conf, app.logger)
    if params is None:
        return  # logged
    saved = orjson.loads(params)
    if not scheduler.is_on(saved["retrieve_hass_conf"], action_name):
        # Turned off since it fell due: a day-ahead run can wait for hours for its turn
        app.logger.info("Scheduled %s dropped: it was turned off", action_name)
        return
    runtime, run_params = {}, params
    if action_name == scheduler.MPC:
        now = datetime.now(UTC)
        runtime = await _scheduled_mpc_params(saved, now)
        if runtime is None:
            return  # logged
        # The run builds its grid from the same clock reading, as the steps in runtime count
        # from its start: reading the sensors can take it past a step boundary
        saved.setdefault("passed_data", {})["request_now"] = now.isoformat()
        run_params = orjson.dumps(saved).decode()
    outcome = {}
    await _run_action(action_name, run_params, costfun, orjson.dumps(runtime).decode(), outcome)
    # Not the response: that is a 400 for any error line, one the run recovered from too.
    # Nor last_run.json: another action or the command line can write it meanwhile
    if not outcome.get("made_plan"):
        app.logger.error("Scheduled %s made no plan, so nothing was published", action_name)
        return
    await _run_action("publish-data", params, costfun, "{}")
    app.logger.info("Scheduled %s finished", action_name)


async def _scheduled_mpc_params(params: dict, now: datetime) -> dict | None:
    """The runtime parameters of a scheduled MPC run, or None (logged) when it cannot run.

    The horizon is the configured forecast window, up to utils.MAX_TIME_STEPS. The battery's charge is read from
    sensor_battery_state_of_charge: without it a run would assume the target charge at
    every run, and plan the battery from a charge it does not have."""
    from emhass import participant_api

    conf, optim_conf = params["retrieve_hass_conf"], params["optim_conf"]
    dates = utils.get_forecast_dates(
        conf["optimization_time_step"],
        optim_conf["delta_forecast_daily"],
        pytz.timezone(conf["time_zone"]),
        method_ts_round=conf.get("method_ts_round", "nearest"),
        now=now,
    )
    # A saved grid may be longer than a horizon may be: then the horizon is as long as it may
    runtime = {"prediction_horizon": min(max(2, len(dates)), utils.MAX_TIME_STEPS)}
    hours_left = await _hours_left_today(params, now, datetime.fromisoformat(dates[0]))
    if hours_left is None:
        return None  # logged
    runtime.update(hours_left)
    if not optim_conf.get("set_use_battery"):
        return runtime
    sensors = conf.get("sensor_battery_state_of_charge")
    sensors = sensors if isinstance(sensors, list) else [sensors]
    count = int(params["plant_conf"].get("number_of_batteries") or 1)
    charges = [
        await asyncio.to_thread(
            participant_api.soc_now,
            {**conf, "sensor_battery_state_of_charge": sensor},
            app.logger,
        )
        for sensor in sensors
    ]
    if len(charges) != count or None in charges:
        app.logger.error(
            "Scheduled %s skipped: the battery's state of charge could not be read. Set "
            "sensor_battery_state_of_charge to a sensor in percent, one per battery",
            scheduler.MPC,
        )
        return None
    runtime["soc_init"] = charges if count > 1 else charges[0]
    return runtime


async def _hours_left_today(params: dict, now: datetime, plan_start: datetime) -> dict | None:
    """The runtime parameters that plan only the hours each load has left today, before its
    daily reset: the whole time steps it has run, as its sensor_deferrable_loads entity
    recorded them, the end of its window, and its hours, fewer if they do not fit. Empty when no load has a sensor. None (logged)
    when a history cannot be read: the run would plan hours the load has already run."""
    conf, optim_conf = params["retrieve_hass_conf"], params["optim_conf"]
    faults = utils.load_sensor_faults(conf)
    if faults:
        app.logger.error("Scheduled %s skipped: %s", scheduler.MPC, "; ".join(faults))
        return None
    topology = optim_conf.get("heat_topology")
    if topology and not topology.get("extend_deferrable_loads"):
        return {}  # its own loads replace the configured ones
    count = int(optim_conf.get("number_of_deferrable_loads") or 0)
    sensors = conf.get("sensor_deferrable_loads") or []
    resets = conf.get("deferrable_load_reset_time") or []
    powers = _per_load(optim_conf, "nominal_power_of_deferrable_loads", count)
    on_off = _per_load(optim_conf, "treat_deferrable_load_as_semi_cont", count, True)
    models = optim_conf.get("def_load_config") or []

    def is_thermal(k: int) -> bool:
        model = models[k] if k < len(models) else None
        return any(key.startswith("thermal") for key in model or {})

    # Not a load with a power sequence, for which the parameter means something else, nor
    # a thermal one, which has no operating hours
    measured = [
        k
        for k, sensor in enumerate(sensors[:count])
        if sensor and not isinstance(powers[k], list) and not is_thermal(k)
    ]
    if not measured:
        return {}
    time_zone = pytz.timezone(conf["time_zone"])
    step = timedelta(minutes=int(conf["optimization_time_step"]))
    days = {
        k: load_run_time.day_of_plan(
            plan_start, step, resets[k] if k < len(resets) and resets[k] else "00:00", time_zone
        )
        for k in measured
    }

    async def hours_run(rh: RetrieveHass, k: int) -> float | None:
        start = days[k][0]
        # At least a step of history: the reset can be just now, or later in the first step
        states = await rh.get_states_between(sensors[k], min(start, now - step), now)
        if states is None:
            return None
        return load_run_time.hours_run(
            states, start, now, float(powers[k]), bool(on_off[k]), _overhead(optim_conf, k, count)
        )

    async with RetrieveHass(
        conf.get("hass_url", ""),
        conf.get("long_lived_token", ""),
        pd.Timedelta(step),
        time_zone,
        # Home Assistant's own history, also when the forecasts read a database
        {"retrieve_hass_conf": {"ssl_no_verify": conf.get("ssl_no_verify") is True}},
        emhass_conf,
        app.logger,
    ) as rh:
        hours = await asyncio.gather(*(hours_run(rh, k) for k in measured))
    unread = [sensors[k] for k, ran in zip(measured, hours, strict=True) if ran is None]
    if unread:
        app.logger.error(
            "Scheduled %s skipped: the history of %s has no usable state since the daily "
            "reset, so the hours the load has run today are not known. "
            "sensor_deferrable_loads takes a power sensor in W or a switch",
            scheduler.MPC,
            ", ".join(unread),
        )
        return None
    steps = [0] * count
    starts = _per_load(optim_conf, "start_timesteps_of_each_deferrable_load", count)
    ends = _per_load(optim_conf, "end_timesteps_of_each_deferrable_load", count)
    needed = _per_load(optim_conf, "operating_hours_of_each_deferrable_load", count)
    for k, ran in zip(measured, hours, strict=True):
        steps[k] = load_run_time.whole_steps(ran, step)
        app.logger.info(
            "Scheduled %s: load %d has run %.2f h since its daily reset (%d time steps)",
            scheduler.MPC,
            k,
            ran,
            steps[k],
        )
        whole = load_run_time.steps_needed(needed[k], step)
        if whole <= 0:
            continue  # nothing to plan
        needed[k] = min(needed[k], load_run_time.hours_of_steps(whole, step))
        left = whole - steps[k]
        if left <= 0:
            continue
        # After the reset the count starts again, so hours planned there would not be today's.
        # An end before the start is no limit to the optimizer either; an end at the start is
        # an empty window, which keeps the load off in this plan
        to_reset, start = (days[k][1] - plan_start) // step, max(0, starts[k])
        end = min(ends[k], to_reset) if ends[k] >= max(1, start) else to_reset
        ends[k] = max(start, end)
        room = ends[k] - start
        if left > room:
            app.logger.warning(
                "Scheduled %s: load %d has %d time steps left, but only %d fit in its "
                "window before the daily reset: only those are planned",
                scheduler.MPC,
                k,
                left,
                room,
            )
            needed[k] = load_run_time.hours_of_steps(steps[k] + room, step)
    return {
        "def_current_operating_timesteps": steps,
        "end_timesteps_of_each_deferrable_load": ends,
        "operating_hours_of_each_deferrable_load": needed,
    }


def _per_load(optim_conf: dict, key: str, count: int, default=0) -> list:
    """A per-load setting with an entry for each of ``count`` loads: ``default`` where it has
    none. A hand-written single value is that of every load, as for a runtime parameter."""
    values = optim_conf.get(key)
    if not isinstance(values, list):
        values = [values] * count
    values = [default if value is None else value for value in values[:count]]
    return values + [default] * (count - len(values))


def _overhead(optim_conf: dict, k: int, count: int) -> float:
    """The overhead of load ``k`` that the optimizer leaves out of its energy, in W: 0 where
    it ignores the setting, see Optimization._resolve_deferrable_overheads."""
    overheads = optim_conf.get("overhead_power_of_deferrable_loads")
    overhead = overheads[k] if isinstance(overheads, list) and k < len(overheads) else None
    if not isinstance(overhead, int | float) or isinstance(overhead, bool):
        return 0.0
    applies = (
        not _per_load(optim_conf, "treat_deferrable_load_as_semi_cont", count, True)[k]
        and not _per_load(optim_conf, "set_deferrable_load_single_constant", count, False)[k]
        and _per_load(optim_conf, "is_electric_load", count, True)[k]
        and 0 < overhead < _per_load(optim_conf, "nominal_power_of_deferrable_loads", count)[k]
        and overhead < _per_load(optim_conf, "minimum_power_of_deferrable_loads", count)[k]
    )
    return float(overhead) if applies else 0.0


async def _setup_paths() -> tuple[Path, Path, Path, Path, Path, Path]:
    """Helper to set up environment paths and update emhass_conf."""
    # Find env's, not not set defaults
    DATA_PATH = os.getenv("DATA_PATH", default="/data/")
    ROOT_PATH = os.getenv("ROOT_PATH", default=str(Path(__file__).parent))
    CONFIG_PATH = os.getenv("CONFIG_PATH", default="/share/config.json")
    OPTIONS_PATH = os.getenv("OPTIONS_PATH", default="/data/options.json")
    DEFAULTS_PATH = os.getenv("DEFAULTS_PATH", default=ROOT_PATH + "/data/config_defaults.json")
    ASSOCIATIONS_PATH = os.getenv("ASSOCIATIONS_PATH", default=ROOT_PATH + "/data/associations.csv")
    LEGACY_CONFIG_PATH = os.getenv("LEGACY_CONFIG_PATH", default="/app/config_emhass.yaml")
    # Define the paths
    config_path = Path(CONFIG_PATH)
    options_path = Path(OPTIONS_PATH)
    defaults_path = Path(DEFAULTS_PATH)
    associations_path = Path(ASSOCIATIONS_PATH)
    legacy_config_path = Path(LEGACY_CONFIG_PATH)
    data_path = Path(DATA_PATH)
    root_path = Path(ROOT_PATH)
    # Add paths to emhass_conf
    emhass_conf["config_path"] = config_path
    emhass_conf["options_path"] = options_path
    emhass_conf["defaults_path"] = defaults_path
    emhass_conf["associations_path"] = associations_path
    emhass_conf["legacy_config_path"] = legacy_config_path
    emhass_conf["data_path"] = data_path
    # The folder DATA_PATH names stays private when options.json moves data_path
    # (to /share, say): the API token, params.json and the signing key live there.
    emhass_conf["private_path"] = data_path
    # Known now, before anything can fail: no write from outside it lands in it
    state_files.register_private(data_path)
    emhass_conf.pop("input_path", None)  # settled again from these paths (settle_layout)
    emhass_conf["root_path"] = root_path
    return (
        config_path,
        options_path,
        defaults_path,
        associations_path,
        legacy_config_path,
        root_path,
    )


async def _build_configuration(
    config_path: Path, legacy_config_path: Path, defaults_path: Path
) -> tuple[dict, str, str]:
    """Helper to build configuration and local variables."""
    config = {}
    # Combine parameters from configuration sources (if exists)
    built_config = await build_config(
        emhass_conf,
        app.logger,
        str(defaults_path),
        str(config_path) if config_path.exists() else None,
        str(legacy_config_path) if legacy_config_path.exists() else None,
    )
    # Catch the False return BEFORE trying to update the dictionary
    if type(built_config) is bool and not built_config:
        raise Exception("Failed to find default config")
    config.update(built_config)
    # Set local variables
    costfun = os.getenv("LOCAL_COSTFUN", config.get("costfun", "profit"))
    logging_level = os.getenv("LOGGING_LEVEL", config.get("logging_level", "INFO"))
    # Temporary set logging level if debug
    if logging_level == "DEBUG":
        app.logger.setLevel(logging.DEBUG)

    return config, costfun, logging_level


async def _setup_secrets(args: dict | None, options_path: Path) -> str:
    """Helper to parse arguments and build secrets."""
    ## Secrets
    # Argument
    argument = {}
    no_response = False
    if args is not None:
        if args.get("url", None):
            argument["url"] = args["url"]
        if args.get("key", None):
            argument["key"] = args["key"]
        if args.get("no_response", None):
            no_response = args["no_response"]

    # Define secrets_path and save to emhass_conf
    secrets_path = Path(os.getenv("SECRETS_PATH", default="/app/secrets_emhass.yaml"))

    # Store it in the global config so configuration() can use it later
    global emhass_conf
    emhass_conf["secrets_path"] = secrets_path

    # Combine secrets from ENV, Arguments/ARG, Secrets file (secrets_emhass.yaml), options (options.json from addon configuration file) and/or Home Assistant Standalone API (if exist)
    emhass_conf, secrets = await build_secrets(
        emhass_conf,
        app.logger,
        secrets_path=secrets_path,  # Use the variable we defined above
        options_path=str(options_path),
        argument=argument,
        no_response=bool(no_response),
    )
    params_secrets.update(secrets)
    return params_secrets.get("server_ip", "0.0.0.0")


PRIVATE_FOLDER_UNUSABLE_TEXT = (
    "The folder DATA_PATH names does not exist and could not be made, so EMHASS has nowhere "
    "to keep its own files, params.json and the data signing key (it never keeps them in a "
    "data_path set by options.json). Create that folder, or set DATA_PATH to a folder only "
    "EMHASS can write"
)


class PrivateFolderUnusable(OSError):
    """The private folder (DATA_PATH) is missing and cannot be made."""


async def _settle_server_pins(params: dict) -> None:
    """server_pins.settle with the configuration save lock held, off the event loop."""
    async with _config_save_lock_taken() as taken:
        if not taken:
            app.logger.error(
                server_pins.PINS_NOT_WRITTEN.format(reason=server_pins.LOCK_BUSY_REASON)
            )
            return
        await asyncio.to_thread(server_pins.settle, emhass_conf, params_secrets, params, app.logger)


def _settle_layout_now() -> None:
    """settle_layout on the server's conf, never raising: a conf it cannot settle is
    refused by _refuse_while_unsettled instead."""
    try:
        state_files.settle_layout(emhass_conf)
    except Exception:  # noqa: BLE001 - logged; the requests are refused (fail closed)
        app.logger.error(state_files.LAYOUT_UNSETTLED_TEXT)


def _validate_data_path(root_path: Path) -> None:
    """Helper to validate and create the data path if necessary."""
    # Check if data path exists. In a settled shared layout data_path is the private
    # folder: it is made below, never replaced by another folder
    settled_shared = emhass_conf.get("input_path") is not None
    if not settled_shared and not os.path.isdir(emhass_conf["data_path"]):
        app.logger.warning("Unable to find data_path: " + str(emhass_conf["data_path"]))
        # The data folder was the private folder (DATA_PATH, not moved by options.json):
        # the folder taking its place is private too, as it was before
        moved_together = state_files.unsigned_allowed(emhass_conf)
        if os.path.isdir(Path("/data/")):
            emhass_conf["data_path"] = Path("/data/")
        else:
            Path(root_path / "data/").mkdir(parents=True, exist_ok=True)
            emhass_conf["data_path"] = root_path / "data/"
        if moved_together:
            emhass_conf["private_path"] = emhass_conf["data_path"]
        app.logger.info("data_path has been set to " + str(emhass_conf["data_path"]))
    private = emhass_conf.get("private_path")
    if private is not None and not os.path.isdir(private):
        # Never the data folder in its place (it may be shared): the folder is made, owner
        # only, as a pip install's data folder would be; if that fails, start-up stops here
        try:
            Path(private).mkdir(mode=0o700, parents=True, exist_ok=True)
        except OSError as exc:
            raise PrivateFolderUnusable(PRIVATE_FOLDER_UNUSABLE_TEXT) from exc
        app.logger.warning(
            "The folder DATA_PATH names did not exist; EMHASS made it (owner only) to keep its "
            "own files, params.json and the data signing key there"
        )
    # A data folder that is not the private folder is input only: EMHASS keeps its own
    # files in the private folder from here on (state_files.settle_layout)
    if state_files.settle_layout(emhass_conf):
        app.logger.info(
            "The data folder is used for input files only; EMHASS keeps its own files in "
            + str(emhass_conf["data_path"])
        )


async def _load_injection_dict() -> dict | None:
    """Helper to load the injection dictionary."""
    try:
        return await state_files.read_injection(emhass_conf)
    except (state_files.StateFileUnreadable, OSError):
        return None  # treat as not yet available


async def _build_and_save_params(
    config: dict, costfun: str, logging_level: str, config_path: Path
) -> dict:
    """Helper to build parameters and save them to params.json."""
    # Build params from config and param_secrets (migrate params to correct config catagories), save result to params.json
    params = await build_params(emhass_conf, params_secrets, config, app.logger)
    if type(params) is bool:
        raise Exception("A error has occurred while building params")
    # Update params with local variables
    params["optim_conf"]["costfun"] = costfun
    params["optim_conf"]["logging_level"] = logging_level
    # Save params to file for later reference (use emhass_conf["config_path"] which may have been updated by build_secrets)
    # Replaced whole: every Gunicorn worker writes this file as it starts, while the
    # others may already be reading it.
    if os.path.exists(str(emhass_conf["data_path"])):
        await state_files.write_params(emhass_conf, emhass_conf["config_path"], params)
        state_files.remove_legacy_files(emhass_conf, app.logger)
    else:
        raise Exception("missing: " + str(emhass_conf["data_path"]))
    return params


class _ActionLogHandler(state_files.DataFolderFileHandler):
    """The action log's file handler. It appends as logging.FileHandler does, and
    once the file has grown past ACTION_LOG_MAX_BYTES it keeps only the last
    ACTION_LOG_KEEP_BYTES of it, from the first whole line on. It never cuts into
    the newest record it wrote, whatever its length or number of lines: one longer
    than ACTION_LOG_KEEP_BYTES is kept whole, with up to ACTION_LOG_KEEP_BYTES of
    whole lines before it. Older records are cut, and with them, at times, the
    newest action's " >> " line or an ERROR logged after it. The handler remembers
    when that happens (lost_action_line, lost_error), so that grab_log still
    returns the action's lines that are left in the file and check_file_log still
    reports its error. It knows only of its own cuts, which is why
    _configure_logging keeps one handler per file in a process.

    The log is read whole after every action (grab_log, check_file_log), and
    only a start of the server empties it, so without this it grows for as long
    as the server runs. The cut is made in emit(), which logging calls with the
    handler's lock held, so no record of this process is written meanwhile. With
    more than one process writing the file (more than one web worker), a record
    another one writes during the cut can be lost, and on Windows, where an
    append is a seek then a write, it can leave NUL bytes where it would have
    been, and each process knows only of its own cuts, so a cut by another can
    take an action's error unnoticed. A reader that overlaps the cut can see old
    and new bytes spliced, so the readers decode with errors="replace".

    It opens the file as state_files.DataFolderFileHandler does, for appending and for
    the cut (open_for_update): in a shared layout never through a link, and only a
    regular file."""

    # Where in the file the newest action's " >> " line is, and the first ERROR
    # logged after it: None while there is none, -1 once it has been cut away.
    # The handler takes for an action's line a message that starts with " >> "
    # (every action_str does); one that only contains it may be a request's own
    # text echoed back. (grab_log's own search still matches it anywhere.)
    _action_line_at: int | None = None
    _error_at: int | None = None
    action_line = ""  # the newest action's line itself, which a reader's ref must match

    def __init__(self, filename, no_follow: bool = True, **kwargs):
        # _configure_logging passes no_follow for the layout (state_files.log_file_handler)
        super().__init__(filename, no_follow, **kwargs)

    @property
    def lost_action_line(self) -> bool:
        return self._action_line_at == -1

    @property
    def lost_error(self) -> bool:
        return self._error_at == -1

    def emit(self, record: logging.LogRecord) -> None:
        # open it now, as FileHandler.emit would, so that this record is measured too
        if self.stream is None and (self.mode != "w" or not getattr(self, "_closed", False)):
            try:
                self.stream = self._open()
            except OSError:
                pass  # FileHandler.emit tries again, as it always has
        try:
            # where this record will start; asked of the file itself, since the
            # stream's own position goes stale after a cut
            before = os.fstat(self.stream.fileno()).st_size if self.stream else None
        except (OSError, ValueError):
            before = None
        super().emit(record)
        if before is not None:
            message = getattr(record, "message", "")
            if message.startswith(" >> "):
                self._action_line_at, self._error_at = before, None
                self.action_line = message
            if (
                record.levelname == "ERROR"
                and self._action_line_at is not None
                and self._error_at is None
            ):
                self._error_at = before
        try:
            cut = self._keep_the_end(before)
        except (OSError, ValueError):
            return  # the file stays as it is; the next record tries again
        if cut:
            self._action_line_at = self._moved_by(cut, self._action_line_at)
            self._error_at = self._moved_by(cut, self._error_at)

    @staticmethod
    def _moved_by(cut: int, at: int | None) -> int | None:
        return at if at is None or at < 0 else max(-1, at - cut)

    def _keep_the_end(self, newest: int | None = None) -> int:
        """Cut the file if it is past the limit; newest is where the newest record
        starts. Returns how many bytes were cut from the start."""
        if self.stream is None:
            return 0
        size = os.fstat(self.stream.fileno()).st_size
        if size <= ACTION_LOG_MAX_BYTES:
            return 0
        with self.open_for_update() as fp:
            if newest is None or not 0 <= newest < size:
                # not measured: take the last line for the newest record
                newest = fp.read().rfind(b"\n", 0, size - 1) + 1
            # Keep from the first whole line in the last ACTION_LOG_KEEP_BYTES, and
            # never from inside the newest record, which may be more than one line.
            want = size - ACTION_LOG_KEEP_BYTES
            if want >= newest:
                # the newest record alone is longer than what is kept: keep all of it,
                # and up to ACTION_LOG_KEEP_BYTES of whole lines before it, where its
                # action's own " >> " line is
                want = newest - ACTION_LOG_KEEP_BYTES
            if want <= 0:
                return 0
            fp.seek(want - 1)
            line_end = fp.read(newest - want + 1).find(b"\n")
            start = newest if line_end < 0 else want + line_end
            fp.seek(start)
            end = fp.read()
            fp.seek(0)
            fp.write(end)
            fp.truncate()
        return start


async def _configure_logging(logging_level: str) -> None:
    """Helper to configure logging handlers and levels."""
    # Define loggers
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    log.default_handler.setFormatter(formatter)
    # Action file logger. A second start in one process (python -m emhass.web_server
    # runs initialize() from main() and again before serving) replaces the handler
    # of the same file rather than adding one: two would write every line twice and
    # each miss the other's cuts of the file.
    action_log_path = str(emhass_conf["data_path"] / action_log_str)
    for old in [
        handler
        for handler in app.logger.handlers
        if isinstance(handler, logging.FileHandler)
        and handler.baseFilename == os.path.abspath(action_log_path)
    ]:
        app.logger.removeHandler(old)
        old.close()
    # In a shared layout never through a link (state_files). A file that cannot be
    # opened (a folder in its place): the console only, one ERROR
    file_logger = state_files.log_file_handler(
        action_log_path, emhass_conf, app.logger, _ActionLogHandler
    )
    if file_logger is None:
        file_logger = logging.NullHandler()
    formatter = logging.Formatter("%(levelname)s - %(name)s - %(message)s")
    file_logger.setFormatter(formatter)  # add format to Handler
    file_logger.addFilter(_not_from_a_dry_run)
    file_logger.addFilter(_not_from_the_participant)
    if logging_level == "DEBUG":
        app.logger.setLevel(logging.DEBUG)
        file_logger.setLevel(logging.DEBUG)
    elif logging_level == "INFO":
        app.logger.setLevel(logging.INFO)
        file_logger.setLevel(logging.INFO)
    elif logging_level == "WARNING":
        app.logger.setLevel(logging.WARNING)
        file_logger.setLevel(logging.WARNING)
    elif logging_level == "ERROR":
        app.logger.setLevel(logging.ERROR)
        file_logger.setLevel(logging.ERROR)
    else:
        app.logger.setLevel(logging.DEBUG)
        file_logger.setLevel(logging.DEBUG)
    app.logger.propagate = False
    app.logger.addHandler(file_logger)
    # The cause of a database failure goes to the console only, never to the action log
    # (see retrieve_hass.db_detail_logger)
    db_logger = logging.getLogger("emhass.database")
    db_logger.addHandler(log.default_handler)
    db_logger.propagate = False
    db_logger.setLevel(
        logging_level if logging_level in ("DEBUG", "INFO", "WARNING", "ERROR") else "DEBUG"
    )
    # Clear Action File logger file, ready for new instance
    await clear_file_log()


def _cleanup_entities() -> Path:
    """Helper to remove entity/metadata files, never through a link (state_files)."""
    return state_files.empty_entities_folder(emhass_conf, app.logger)


async def _initialize_connections(params: dict) -> None:
    """Helper to initialize WebSocket or InfluxDB connections."""
    # Initialize persistent WebSocket connection only if use_websocket is enabled
    use_websocket = params.get("retrieve_hass_conf", {}).get("use_websocket", False)
    use_influxdb = db_flag(params.get("retrieve_hass_conf", {}), "use_influxdb")
    use_victoriametrics = db_flag(params.get("retrieve_hass_conf", {}), "use_victoriametrics")
    # Initialize persistent WebSocket connection if enabled
    if use_websocket:
        app.logger.info("WebSocket mode enabled - initializing connection...")
        try:
            await get_websocket_client(
                hass_url=params_secrets["hass_url"],
                token=params_secrets["long_lived_token"],
                logger=app.logger,
            )
            app.logger.info("WebSocket connection established")
            # WebSocket shutdown is already handled by @app.after_serving
        except Exception as ws_error:
            app.logger.warning(f"WebSocket connection failed: {ws_error}")
            app.logger.info("Continuing without WebSocket connection...")
            # Re-raise the exception so before_serving can handle it
            raise
    # Log InfluxDB mode if enabled (No persistent connection init required here)
    elif use_influxdb:
        app.logger.info("InfluxDB mode enabled - using InfluxDB for data retrieval")
    # Same for VictoriaMetrics (plain HTTP API, no persistent connection)
    elif use_victoriametrics:
        app.logger.info("VictoriaMetrics mode enabled - using VictoriaMetrics for data retrieval")
    # Default to REST API if none is enabled
    else:
        app.logger.info(
            "WebSocket, InfluxDB and VictoriaMetrics modes disabled - using REST API for data retrieval"
        )


def _log_launch_address(server_ip: str | None, port: int) -> None:
    """Log the address the web server listens on.

    Under Gunicorn (the Docker image and the add-on) the IP environment variable
    sets it (gunicorn.conf.py); server_ip sets it only when this module is run
    directly (main()).
    """
    host = api_auth.bind_host(server_ip) or "0.0.0.0"
    app.logger.info("Launching the emhass webserver at: http://%s:%s", host, port)
    # 0.0.0.0 is the default when server_ip is not set, so it is not reported
    if server_ip and server_ip != "0.0.0.0" and server_ip != host:
        app.logger.warning(
            "server_ip is %s, but the web server listens on %s. Under Gunicorn (the Docker "
            "image and the add-on) the IP environment variable sets the address; server_ip "
            "is used only when web_server.py is run directly.",
            server_ip,
            host,
        )


async def initialize(args: dict | None = None):
    global emhass_conf, params_secrets, continual_publish_thread, injection_dict, entity_path
    # Grab the logging level early from ENV so initialization functions can log properly
    early_log_level = os.getenv("LOGGING_LEVEL", "INFO")
    normalized_log_level = early_log_level.upper()
    log_level = getattr(logging, normalized_log_level, logging.INFO)
    app.logger.setLevel(log_level)
    # A web server: from here on a stored login or token without a confirmed server is
    # held, whatever fails later in this start (server_pins)
    server_pins.mark_pin_aware()
    # Setup paths
    (
        config_path,
        options_path,
        defaults_path,
        _,
        legacy_config_path,
        root_path,
    ) = await _setup_paths()
    # Setup Secrets (must run BEFORE build_configuration to allow options.json to override config_path)
    try:
        server_ip = await _setup_secrets(args, options_path)
    finally:
        # options.json may have moved data_path (build_secrets). Settled here, before
        # anything else can fail (a config.json that is not JSON, the Supervisor), so a
        # start that stops later never keeps EMHASS's own files in a shared data folder
        _settle_layout_now()
        api_auth.log_status(app.logger, api_auth.bind_host(params_secrets.get("server_ip")))
        browser_guard.load_options(options_path, app.logger)
        browser_guard.log_status(app.logger)
    # Build configuration (now uses potentially updated emhass_conf["config_path"] from options.json)
    config, costfun, logging_level = await _build_configuration(
        emhass_conf["config_path"],
        emhass_conf.get("legacy_config_path", legacy_config_path),
        defaults_path,
    )
    # Validate Data Path
    _validate_data_path(root_path)
    # Read or make the data signing key now, so a key that cannot be used is reported at start
    await asyncio.to_thread(state_files.ensure_signing_key, emhass_conf, app.logger)
    # Load Injection Dict
    injection_dict = await _load_injection_dict()
    # Build and Save Params
    params = await _build_and_save_params(config, costfun, logging_level, config_path)
    # The servers of logins and tokens seen for the first time, and which ones are held
    await _settle_server_pins(params)
    # Configure Logging
    await _configure_logging(logging_level)
    # What this version will refuse, said once at start rather than at the first failed run
    utils.saved_model_type_warning(params, app.logger)
    imported, refused = await asyncio.to_thread(
        state_files.import_previous_results, emhass_conf, app.logger
    )
    await asyncio.to_thread(
        state_files.warn_leftover_files, emhass_conf, app.logger, imported, refused
    )
    # Cleanup Entities
    entity_path = _cleanup_entities()
    # Initialize Continual Publish Thread
    # Initialise continual publish thread list
    continual_publish_thread = []
    # Log Startup Info
    # Logging
    port = int(os.environ.get("PORT", 5000))
    _log_launch_address(server_ip, port)
    app.logger.info(
        "Home Assistant data fetch will be performed using url: " + params_secrets["hass_url"]
    )
    app.logger.info("The data path is: " + str(state_files.input_dir(emhass_conf)))
    app.logger.info("The config path is: " + str(emhass_conf["config_path"]))
    app.logger.info("The logging is: " + str(logging_level))
    core_version = last_run.emhass_version()
    if core_version and core_version != "unknown":
        app.logger.info("Using core emhass version: " + core_version)
    else:
        app.logger.info("Using development emhass version")
    # Initialize Connections (WebSocket/InfluxDB)
    await _initialize_connections(params)
    app.logger.info("Initialization complete")


async def main() -> None:
    """
    Main function to handle command line arguments.

    Note: In production, the app should be run via gunicorn with uvicorn workers:
    gunicorn emhass.web_server:app -c gunicorn.conf.py -k uvicorn.workers.UvicornWorker
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", type=str, help="HA URL")
    parser.add_argument("--key", type=str, help="HA long‑lived token")
    parser.add_argument("--no_response", action="store_true")
    args = parser.parse_args()
    args_dict = {k: v for k, v in vars(args).items() if v is not None}
    # Initialize the app before starting server
    await initialize(args_dict)
    # For direct execution (development/testing), use uvicorn programmatically
    host = params_secrets.get("server_ip", "0.0.0.0")
    port = int(os.getenv("PORT", 5000))
    app.logger.info(f"Starting server directly on {host}:{port}")
    # Use uvicorn.Server to run within existing event loop
    # proxy_headers=False: access control must see the real TCP peer, never an X-Forwarded-For value
    config = uvicorn.Config(app, host=host, port=port, log_level="warning", proxy_headers=False)
    server = uvicorn.Server(config)
    await server.serve()


if __name__ == "__main__":
    asyncio.run(main())
