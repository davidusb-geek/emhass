"""This EMHASS's devices served to a coordinator elsewhere (participant_api),
and the coordinator's side: a remote solver named in `site`.

The remote side is emhass.coordinator.remote's ParticipantService, served on
a local port (`serve`, below), building its model with EMHASS's own input path;
the coordinator is another EMHASS's optimize, as a live run calls it."""

import asyncio
import contextlib
import copy
import functools
import io
import json
import logging
import os
import pathlib
import shutil
import ssl
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Self
from unittest import mock

import meteorjson as orjson
import numpy as np
import pandas as pd
import pytest
import time_machine

from emhass import (
    connection_manager,
    forecast,
    last_run,
    participant_api,
    plan_store,
    retrieve_hass,
    state_files,
    utils,
    web_server,
)
from emhass.command_line import _format_generated_at
from emhass.coordinator.backend import emhass_description
from emhass.coordinator.interface import SCHEMA_VERSION, Answer, Query
from emhass.coordinator.remote import ParticipantService, PlanWindow, WindowRefused
from emhass.optimization import Optimization
from emhass.utils import (
    build_config,
    build_params,
    build_secrets,
    get_logger,
    get_root,
    get_yaml_parse,
)

from .api_auth_support import BEARER as API_BEARER
from .api_auth_support import AuthSupportBase
from .http_test_server import HttpTestServer

root = pathlib.Path(get_root(__file__, num_parent=2))
logger, _ = get_logger(__name__, {"data_path": root / "data/"}, save_to_file=False)
EMHASS_CONF = {
    "data_path": root / "data/",
    "root_path": root / "src/emhass/",
    "defaults_path": root / "src/emhass/data/config_defaults.json",
    "associations_path": root / "src/emhass/data/associations.csv",
}

# participant_token as the route requires it: at least api_auth.MIN_LENGTH characters
TOKEN = "participant-token-0123456789"


def _confs():
    """EMHASS's default configuration, as at startup: (retrieve_hass_conf,
    optim_conf, plant_conf)."""
    params = _params(EMHASS_CONF)
    return get_yaml_parse(orjson.dumps(params).decode("utf-8"), logger)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    service: ParticipantService
    url: str

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()
        self.server_close()


_servers: list[_Server] = []  # every server a test started, closed after it


@pytest.fixture(autouse=True)
def _own_tokens_reset(monkeypatch):
    """The tokens build_secrets remembers are per process: each test starts
    with none, so one test's tokens cannot decide another's result."""
    monkeypatch.setattr(utils, "_own_ha_tokens", set())
    monkeypatch.setattr(utils, "_own_api_tokens", set())


@pytest.fixture(autouse=True)
def _servers_closed():
    """Every server a test started is shut down and closed after it, however
    the test ended - one started before a later one failed to start too."""
    yield
    while _servers:
        server = _servers.pop()
        with contextlib.suppress(Exception):
            server.shutdown()
        with contextlib.suppress(Exception):
            server.server_close()


class _Handler(BaseHTTPRequestHandler):
    """The participant API on the standard library's HTTP server: another
    EMHASS, as far as the coordinator can tell."""

    server: _Server

    def _reply(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        status, out = self.server.service.handle(
            self.command, self.path.split("?", 1)[0], dict(self.headers), body
        )
        raw = json.dumps(out).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_GET = do_POST = _reply

    def log_message(self, format, *args):  # noqa: A002 - the stdlib's name
        pass


def serve(service: ParticipantService) -> _Server:
    """Serve `service` on a free local port from a daemon thread; `url` is
    the API's base. Usable as a context manager; whatever a test leaves
    running is shut down and closed after it (_servers_closed)."""
    server = _Server(("127.0.0.1", 0), _Handler)
    server.service = service
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    except BaseException:
        server.server_close()  # never served: shutdown() would wait for ever
        raise
    _servers.append(server)
    return server


def _conf(data_path: pathlib.Path) -> dict:
    return {
        "data_path": data_path,
        "root_path": root / "src/emhass/",
        "defaults_path": root / "src/emhass/data/config_defaults.json",
        "associations_path": root / "src/emhass/data/associations.csv",
    }


def _params(ec: dict, **optim) -> dict:
    """EMHASS's default params, with `optim` in optim_conf."""

    async def build():
        _, secrets = await build_secrets(ec, logger, no_response=True)
        return await build_params(
            ec, secrets, await build_config(ec, logger, ec["defaults_path"]), logger
        )

    params = asyncio.run(build())
    params["optim_conf"].update(optim)
    return params


GARAGE = {
    # the remote: an EV charger, 7 kW for 2 h, nothing else
    "set_use_battery": False,
    "set_use_pv": False,
    "number_of_deferrable_loads": 1,
    "nominal_power_of_deferrable_loads": [7000],
    "operating_hours_of_each_deferrable_load": [2],
    "treat_deferrable_load_as_semi_cont": [True],
    "set_deferrable_load_single_constant": [False],
    "start_timesteps_of_each_deferrable_load": [0],
    "end_timesteps_of_each_deferrable_load": [0],
    "minimum_power_of_deferrable_loads": [0],
    "set_deferrable_startup_penalty": [0],
    "set_deferrable_max_startups": [0],
    "deferrable_load_max_cost": [0],
    "def_minimum_on_time": [0],
    "def_minimum_off_time": [0],
    "participant_api": {"publish_prefix": "garage_", "key": "garage_emhass"},
}


@pytest.fixture
def data_path():
    with tempfile.TemporaryDirectory() as tmp:
        path = pathlib.Path(tmp) / "data"
        shutil.copytree(root / "data", path)
        yield path


def _client_get(
    data_path: pathlib.Path,
    params: dict | None,
    path: str,
    token: str | None = None,
    presented: str | None = None,
):
    """GET `path` from the web app, with `params` as its params.json, the
    server holding `token` and the caller presenting `presented` (the
    server's token by default)."""

    async def get():
        saved_conf, saved_secret = (
            web_server.emhass_conf,
            web_server.params_secrets.get("participant_token"),
        )
        web_server.emhass_conf = {**saved_conf, "data_path": data_path}
        if params is not None:
            (data_path / "params.json").write_bytes(state_files.params_content(None, params))
        if token is None:
            web_server.params_secrets.pop("participant_token", None)
        else:
            web_server.params_secrets["participant_token"] = token
        try:
            client = web_server.app.test_client()
            r = await client.get(
                path, headers={"Authorization": f"Bearer {presented or token or 'wrong'}"}
            )
            return r.status_code, await r.get_json()
        finally:
            web_server.emhass_conf = saved_conf
            if saved_secret is None:
                web_server.params_secrets.pop("participant_token", None)
            else:
                web_server.params_secrets["participant_token"] = saved_secret

    return asyncio.run(get())


def test_the_participant_api_is_off_unless_set(data_path):
    params = _params(_conf(data_path))
    status, body = _client_get(data_path, params, "/participant/v1/describe", token=TOKEN)
    assert status == 404
    assert "participant_api" in body["detail"]


@pytest.mark.parametrize("configured", [False, True])
def test_a_wrong_token_learns_nothing_of_the_configuration(data_path, configured):
    """Without the token a caller is refused (401) whether the API is on or
    off, and nothing is read for it: not params.json, not its body."""
    params = _params(_conf(data_path), **(GARAGE if configured else {}))
    with mock.patch.object(
        participant_api, "read_params", side_effect=AssertionError("read")
    ) as read:
        status, _ = _client_get(
            data_path, params, "/participant/v1/describe", token=TOKEN, presented="wrong"
        )
    assert status == 401
    read.assert_not_called()


def test_the_participant_api_needs_a_token(data_path):
    params = _params(_conf(data_path), **GARAGE)
    status, body = _client_get(data_path, params, "/participant/v1/describe")
    assert status == 503
    assert "participant_token" in body["detail"]


def test_a_short_participant_token_is_not_served(data_path):
    """As the API token: a participant_token shorter than api_auth.MIN_LENGTH
    is guessable, so the API answers 503 and says so, even to its holder."""
    from emhass import api_auth

    params = _params(_conf(data_path), **GARAGE)
    short = "x" * (api_auth.MIN_LENGTH - 1)
    status, body = _client_get(data_path, params, "/participant/v1/describe", token=short)
    assert status == 503
    assert str(api_auth.MIN_LENGTH) in body["detail"]
    status, body = _client_get(data_path, params, "/participant/v1/describe", token=short + "x")
    assert not (status == 503 and str(api_auth.MIN_LENGTH) in body["detail"]), body


def test_a_placeholder_participant_token_is_not_served(data_path):
    """As the API token: a participant_token that is a copy of a placeholder value published in the
    example file or the docs is known to everyone, so the API answers 503."""
    params = _params(_conf(data_path), **GARAGE)
    token = '"replace-with-a-long-random-value"'
    status, body = _client_get(data_path, params, "/participant/v1/describe", token=token)
    assert status == 503
    assert "placeholder" in body["detail"]
    assert "replace" not in body["detail"]


def test_a_participant_token_that_is_not_text_is_not_served(data_path):
    """A YAML list or mapping is not a token: 503 with the reason, never a 500."""
    params = _params(_conf(data_path), **GARAGE)
    for token in (["x"] * 20, "\ud800" * 20):
        status, body = _client_get(
            data_path, params, "/participant/v1/describe", token=token, presented="wrong"
        )
        assert status == 503, token
        assert "text" in body["detail"], token


def test_the_participant_api_needs_one_web_worker(data_path, monkeypatch):
    """A coordinator's answers live in one worker's memory: with more, its
    commit could reach a worker that never gave the answer it names."""
    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    params = _params(_conf(data_path), **GARAGE)
    status, body = _client_get(data_path, params, "/participant/v1/describe", token=TOKEN)
    assert status == 503
    assert "one web worker" in body["detail"]


class _Fixed:
    """A participant with one plan, for the commit tests: no model built."""

    key, max_power_kw, modulating, onoff = "fixed", 1.0, False, True

    def baseline(self):
        return Answer(np.array([1.0, 0.0]), 0.0, np.zeros(3))

    def respond(self, query):
        return self.baseline()


_HORIZON = {"step_minutes": 30.0, "slots": 2, "start": "2026-11-21T10:00:00+00:00"}
_PLAN = [1.0, 0.0]


def _service(commit, begin=None, log=None):
    """A ParticipantService over _Fixed with one answer, q1, to commit."""
    from emhass.coordinator.remote import CommitLog

    service = ParticipantService(
        lambda: {"key": "fixed", "max_power_kw": 1.0},
        lambda window: _Fixed(),
        commit,
        begin=begin,
        log=log if log is not None else CommitLog(),
    )
    status, _ = service.handle(
        "POST", "/v1/baseline", {"Query-Id": "q1"}, json.dumps(_HORIZON).encode()
    )
    assert status == 200
    return service


def _commit_body(plan=_PLAN, qid="q1"):
    body = {"version": SCHEMA_VERSION, "horizon": _HORIZON, "plan_kw": plan, "query_id": qid}
    return json.dumps(body).encode()


def _until_final(service, cid="q1"):
    for _ in range(200):
        status, record = service.handle("GET", f"/v1/commit/{cid}", {}, None)
        if status != 202:
            return status, record
        threading.Event().wait(0.02)
    raise AssertionError("the commit did not end")


def test_a_commit_is_answered_at_once_and_holds_the_slot_until_it_has_run(data_path, monkeypatch):
    """The participant answers a commit at once (202, running) and runs it
    after, holding the live-optimization slot until it has run: a live
    optimization cannot start under it. Its outcome is then asked for."""
    monkeypatch.setattr(
        web_server, "emhass_conf", {**web_server.emhass_conf, "data_path": data_path}
    )
    started, go = threading.Event(), threading.Event()

    def commit(participant, answer):
        started.set()
        assert go.wait(10)
        return "accepted", ""

    def slot_free() -> bool:
        with open(web_server._live_optim_slot(), "a+") as f:
            if utils.try_lock_file(f):
                utils.unlock_file(f)
                return True
            return False

    try:
        service = _service(commit, begin=web_server._take_live_optim_slot)
        status, record = service.handle("POST", "/v1/commit", {}, _commit_body())
        assert status == 202
        assert record["state"] == "running"
        assert record["accepted"] is None
        assert started.wait(10)
        assert not slot_free(), "the slot was free while the commit ran"
        assert service.handle("GET", "/v1/commit/q1", {}, None)[0] == 202
        go.set()
        status, record = _until_final(service)
        assert status == 200
        assert record["state"] == "accepted"
        assert record["accepted"] is True
        for _ in range(100):
            if slot_free():
                break
            threading.Event().wait(0.02)
        else:
            raise AssertionError("the slot was not freed once the commit ended")
    finally:
        go.set()


def test_a_commit_while_a_live_optimization_runs_is_refused_and_runs_nothing(
    data_path, monkeypatch
):
    """While this EMHASS runs its own optimization (it holds the slot), a
    commit is refused (429, Retry-After): nothing runs and nothing is
    recorded, so the same commit may be sent again."""
    monkeypatch.setattr(
        web_server, "emhass_conf", {**web_server.emhass_conf, "data_path": data_path}
    )
    ran = []
    service = _service(
        lambda p, a: (ran.append(1), ("accepted", ""))[1],
        begin=web_server._take_live_optim_slot,
    )
    with open(web_server._live_optim_slot(), "a+") as live:
        assert utils.try_lock_file(live)
        try:
            status, problem = service.handle("POST", "/v1/commit", {}, _commit_body())
        finally:
            utils.unlock_file(live)
    assert status == 429, problem
    assert service.handle("GET", "/v1/commit/q1", {}, None)[0] == 404
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[0] == 202
    assert _until_final(service)[1]["state"] == "accepted"
    assert ran == [1]


_HOST_TEXT = "host-text-3c1f /home/user/secret-path"


def _answered(service):
    """What a commit's own replies and record say, as one string."""
    status, body = service.handle("POST", "/v1/commit", {}, _commit_body())
    seen = [json.dumps(body)]
    if status == 202:
        seen.append(json.dumps(_until_final(service)[1]))
    return status, " ".join(seen)


def test_a_commit_that_raises_keeps_its_text_out_of_the_record_and_replies(tmp_path):
    """The exception's type is kept; its text is not stored or returned."""
    from emhass.coordinator.remote import CommitLog

    def commit(participant, answer):
        raise RuntimeError(_HOST_TEXT)

    log = CommitLog(path=tmp_path / "commits.json")
    service = _service(commit, log=log)
    status, seen = _answered(service)
    assert status == 202
    assert "partial" in seen
    assert "RuntimeError" in seen
    assert _HOST_TEXT not in seen
    assert "secret-path" not in (tmp_path / "commits.json").read_text()


def test_a_failed_commit_is_logged_by_type_with_its_frames_at_debug(tmp_path, caplog):
    """The reply and record carry only the type, so the host's log is where an unexpected
    failure is diagnosed: its type at WARNING, its frames at DEBUG, never its text."""
    import logging

    from emhass.coordinator.remote import CommitLog

    def commit(participant, answer):
        raise RuntimeError(_HOST_TEXT)

    logger = logging.getLogger("test_failed_commit")
    service = _service(commit, log=CommitLog(path=tmp_path / "commits.json"))
    service._logger = logger
    with caplog.at_level(logging.DEBUG, logger=logger.name):
        _answered(service)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("the commit raised" in m and "RuntimeError" in m for m in warnings)
    assert all(_HOST_TEXT not in m for m in warnings)
    assert any("in commit" in r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG)
    assert _HOST_TEXT not in caplog.text


def test_a_commit_that_could_not_start_is_logged_by_the_reason_its_reply_gives(tmp_path, caplog):
    """Its reply carries a type or a fixed text, never a path: the host's log has the same."""
    import logging

    from emhass.coordinator.remote import CommitLog

    logger = logging.getLogger("test_could_not_start")
    cases = [
        (
            {"begin": lambda: ("unavailable", "PermissionError")},
            "could not start (PermissionError)",
        ),
        (
            {"log": CommitLog(path=tmp_path / "missing" / "commits.json")},
            "could not start (its record could not be saved)",
        ),
    ]
    for options, reason in cases:
        service = _service(lambda p, a: ("accepted", ""), **options)
        service._logger = logger
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=logger.name):
            status, seen = _answered(service)
        assert status == 409
        assert reason in seen
        assert [r.getMessage() for r in caplog.records] == [f"participant_api: the commit {reason}"]
        assert str(tmp_path) not in caplog.text


def test_the_service_made_for_the_host_logs_a_failed_request_to_its_logger(data_path, caplog):
    """make_service gives the service the host's logger: without it the type a reply no
    longer carries would reach no log."""
    import logging

    logger = logging.getLogger("test_made_service")
    params = _params(_conf(data_path), **GARAGE)

    async def build(*args, **kwargs):
        raise RuntimeError(_HOST_TEXT)

    with mock.patch.object(participant_api, "build_session", build):
        service = participant_api.make_service(_conf(data_path), params, "t", logger)
        with caplog.at_level(logging.WARNING, logger=logger.name):
            status, *_ = service.handle("GET", "/v1/describe", {"Authorization": "Bearer t"}, None)
    assert status == 503
    assert [r.getMessage() for r in caplog.records if r.name == logger.name] == [
        "participant_api: a request failed (RuntimeError)"
    ]
    assert _HOST_TEXT not in caplog.text


def test_a_slot_that_cannot_be_taken_says_what_failed_not_its_text():
    def begin():
        raise OSError(_HOST_TEXT)

    service = _service(lambda p, a: ("accepted", ""), begin=begin)
    status, seen = _answered(service)
    assert status == 409
    assert "could not start" in seen
    assert "OSError" in seen
    assert _HOST_TEXT not in seen


def test_the_live_slot_that_cannot_be_opened_is_reported_by_type(tmp_path, monkeypatch):
    missing = tmp_path / "secret-folder" / "slot"
    monkeypatch.setattr(web_server, "_live_optim_slot", lambda: missing)
    assert web_server._take_live_optim_slot() == ("unavailable", "FileNotFoundError")


def test_a_commit_that_cannot_be_recorded_does_not_name_the_record_file(tmp_path, monkeypatch):
    from emhass.coordinator.remote import CommitLog

    log = CommitLog(path=tmp_path / "private-records" / "commits.json")
    monkeypatch.setattr(log, "_save", lambda: False)
    service = _service(lambda p, a: ("accepted", ""), log=log)
    status, seen = _answered(service)
    assert status == 409
    assert "could not be saved" in seen
    assert "private-records" not in seen
    assert str(tmp_path) not in seen


def test_a_model_that_fails_is_reported_by_type_only():
    def build(window):
        raise RuntimeError(_HOST_TEXT)

    from emhass.coordinator.remote import CommitLog

    service = ParticipantService(
        lambda: {"key": "fixed", "max_power_kw": 1.0}, build, None, log=CommitLog()
    )
    status, body = service.handle(
        "POST", "/v1/baseline", {"Query-Id": "q1"}, json.dumps(_HORIZON).encode()
    )
    assert status == 503
    assert "RuntimeError" in json.dumps(body)
    assert _HOST_TEXT not in json.dumps(body)


def test_the_route_tells_a_busy_coordinator_when_to_retry(data_path):
    """The service's 429 reaches the coordinator with Retry-After."""
    params = _params(_conf(data_path), **GARAGE)
    service = mock.MagicMock()
    service.handle.return_value = (429, {"title": "Too Many Requests", "status": 429})

    async def post():
        saved_conf = web_server.emhass_conf
        web_server.emhass_conf = {**saved_conf, "data_path": data_path}
        web_server.params_secrets["participant_token"] = TOKEN
        (data_path / "params.json").write_bytes(state_files.params_content(None, params))
        try:
            r = await web_server.app.test_client().post(
                "/participant/v1/commit",
                data=b"{}",
                headers={"Authorization": f"Bearer {TOKEN}"},
            )
            return r.status_code, r.headers.get("Retry-After")
        finally:
            web_server.emhass_conf = saved_conf
            web_server.params_secrets.pop("participant_token", None)

    with (
        mock.patch.object(participant_api, "make_service", return_value=service),
        mock.patch.object(web_server, "_participant_service", None),
    ):
        assert asyncio.run(post()) == (429, "2")


def test_a_commit_sent_again_is_never_run_twice():
    """A coordinator whose commit got no answer may send it again: the
    participant answers that commit's record, running or ended, and never
    runs it twice; the same id with another plan is refused (409)."""
    go, ran = threading.Event(), []

    def commit(participant, answer):
        ran.append(1)
        assert go.wait(10)
        return "accepted", ""

    service = _service(commit)
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[0] == 202
    again = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert again[0] == 202
    assert again[1]["state"] == "running"
    go.set()
    _until_final(service)
    again = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert again[0] == 200
    assert again[1]["state"] == "accepted"
    assert service.handle("POST", "/v1/commit", {}, _commit_body([0.0, 1.0]))[0] == 409
    assert ran == [1]


@pytest.mark.parametrize(
    "outcome, state, accepted",
    [
        (("accepted", ""), "accepted", True),
        (("refused", "no"), "refused", False),
        (("partial", "cut off"), "partial", None),
        ((True, ""), "accepted", True),  # a host's (bool, reason)
        ((False, "no"), "refused", False),
        (RuntimeError("boom"), "partial", None),  # it may have run part of it
    ],
)
def test_a_commits_outcome_is_recorded_as_it_ended(outcome, state, accepted):
    def commit(participant, answer):
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    service = _service(commit)
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[0] == 202
    status, record = _until_final(service)
    assert status == 200
    assert record["state"] == state
    assert record["accepted"] is accepted
    assert record["terms"] is None  # reserved
    assert record["signatures"] == []
    _, described = service.handle("GET", "/v1/describe", {}, None)
    if state in ("accepted", "partial"):  # the plan it runs from now on (in part)
        assert described["active_commit"]["commit_id"] == "q1"
        assert described["active_commit"]["plan_kw"] == _PLAN
    else:  # refused: the plan before it stays (none here)
        assert "active_commit" not in described
    assert service.handle("GET", "/v1/commit/unknown", {}, None)[0] == 404


def test_the_commit_log_outlives_a_restart(tmp_path):
    """Records are kept in the data folder: a restarted participant still
    answers for its commits, and one that was running when it stopped is
    read back as partial (what it published is not known)."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("done", [1.0])
    log.end("done", "accepted", "")
    log.begin("cut", [1.0])
    log.started("cut")  # publishing, never ended: the process stopped
    again = CommitLog(path)
    assert again.get("done")["state"] == "accepted"
    assert again.get("cut")["state"] == "partial"
    assert "stopped" in again.get("cut")["reason"]
    assert again.get("cut").get("interrupted") is True
    old = CommitLog(path, keep_s=0.0)  # past its keeping time
    assert old.get("cut") is not None  # kept: the latest that ran (in part)
    # kept too while the one after it was cut off by the stop: its host may
    # find nothing of that one ran, and then this plan is the one that runs
    assert old.get("done") is not None
    old.end("cut", "refused", "EMHASS stopped before it published this plan")
    old.records()  # pruned as it is read
    assert old.get("done") is not None  # the latest that ran now
    old.begin("next", [1.0])
    old.end("next", "accepted", "")
    old.records()
    assert old.get("done") is None  # pruned: a later one ran whole
    assert old.get("cut") is None


def test_a_wrong_token_is_refused(data_path):
    params = _params(_conf(data_path), **GARAGE)
    status, _ = _client_get(
        data_path, params, "/participant/v1/describe", token=TOKEN, presented="wrong"
    )
    assert status == 401


def test_a_hybrid_inverter_is_not_served(data_path):
    """A participant's own solve has no inverter, so its answers would not
    hold a hybrid inverter's AC limit, however it is set: refused."""
    ec = _conf(data_path)
    params = _params(ec, **{**GARAGE, "set_use_battery": True})
    params["optim_conf"]["set_nodischarge_to_grid"] = False  # declined on its own
    params["plant_conf"].update(inverter_is_hybrid=True, inverter_ac_output_max=3000)
    with pytest.raises(WindowRefused, match="its AC limits"):
        asyncio.run(
            participant_api.build_session(
                ec, params, PlanWindow(30, 48, _now().isoformat()), logger, get_data_from_file=True
            )
        )


@pytest.mark.parametrize("path", ["/v1/baseline", "/v1/query", "/v1/commit"])
def test_a_horizon_without_its_start_is_refused(path):
    """A session is a model built for given slots: a horizon that does not
    name its first slot could be answered from slots that have passed."""
    built = []
    service = ParticipantService(lambda: {}, lambda w: built.append(w))
    horizon = {"step_minutes": 30, "slots": 2}
    body = (
        horizon
        if path == "/v1/baseline"
        else {"version": 1, "kind": "price_response", "horizon": horizon, "plan_kw": [0, 0]}
    )
    status, problem = service.handle("POST", path, {}, json.dumps(body).encode())
    assert status == 400, problem
    assert "horizon.start" in problem["detail"], problem
    assert built == []


def test_a_session_answers_for_a_horizon_and_refuses_another_slot_length(data_path):
    """Built through EMHASS's own input path, for the horizon asked about: its
    EV at a price runs its 2 h, the same query gives the same answer, and
    another slot length is refused."""

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    p = asyncio.run(
        participant_api.build_session(
            ec, params, PlanWindow(30, 48), logger, get_data_from_file=True
        )
    )
    price = np.linspace(0.1, 0.3, 48)
    a = p.respond(Query("price_response", price, price))
    assert a.status == "ok"
    assert a.plan_kw.sum() * 0.5 == pytest.approx(14.0)
    assert np.argmax(a.plan_kw) < 4  # where it is cheapest
    p._last = None
    assert np.array_equal(p.respond(Query("price_response", price, price)).plan_kw, a.plan_kw)
    with pytest.raises(WindowRefused, match="30-minute slots"):
        asyncio.run(
            participant_api.build_session(
                ec, params, PlanWindow(15, 96), logger, get_data_from_file=True
            )
        )


def _house(start: pd.Timestamp):
    """The coordinator's house: a battery, two loads, 5 kW of PV, a tariff,
    on a day from `start` (the remote plans the same slots)."""
    rh, oc, pc = _confs()
    oc.update(set_use_battery=True, set_use_pv=True, operating_hours_of_each_deferrable_load=[4, 2])
    pc.update(
        battery_nominal_energy_capacity=10000,
        battery_charge_power_max=5000,
        battery_discharge_power_max=5000,
    )
    n = 48
    index = pd.date_range(start, periods=n, freq=rh["optimization_time_step"])
    h = np.arange(n) / 2
    buy = 0.20 + 0.10 * np.sin((h - 13) / 24 * 2 * np.pi)
    sell = np.full(n, 0.06)
    pv = np.clip(5000 * np.sin((h - 6) / 12 * np.pi), 0, None)
    load = 400 + 1200 * np.exp(-0.5 * ((h - 19.5) / 1.8) ** 2)
    data = pd.DataFrame({"unit_load_cost": buy, "unit_prod_price": sell}, index=index)
    return rh, oc, pc, data, pv, load, buy, sell


@pytest.fixture(autouse=True)
def _mid_slot():
    """Each test runs from the middle of a slot, as EMHASS rounds it (to the
    nearest): _now() and a remote's own clock, read a moment later, then
    place the first slot alike, however long the test takes up to a quarter
    hour. The clock still runs."""
    step = _confs()[0]["optimization_time_step"]
    step = step if isinstance(step, pd.Timedelta) else pd.Timedelta(minutes=float(step))
    mid = pd.Timestamp.now(tz="UTC").round(step)
    with time_machine.travel(mid.to_pydatetime(), tick=True):
        yield


def _now() -> pd.Timestamp:
    """The first slot EMHASS plans now, as EMHASS rounds it (to the nearest
    slot, by default): the remote plans from its own clock, and refuses a
    horizon that starts on another slot."""
    rh = _confs()[0]
    step = rh["optimization_time_step"]
    return utils.get_forecast_start(
        pd.Timestamp.now(tz="UTC"),
        step if isinstance(step, pd.Timedelta) else pd.Timedelta(minutes=float(step)),
        rh["time_zone"],
        rh.get("method_ts_round", "nearest"),
    )


def _coordinate(house, site, dry_run=False):
    rh, oc, pc, data, pv, load, buy, sell = house
    oc = copy.deepcopy(oc)
    oc.update(optimization_backend="dantzig_wolfe", site=site)
    opt = Optimization(
        rh,
        oc,
        copy.deepcopy(pc),
        "unit_load_cost",
        "unit_prod_price",
        "profit",
        EMHASS_CONF,
        logger,
    )
    opt.fed_dry_run = dry_run
    return opt.perform_optimization(data, pv, load, buy, sell, soc_init=0.5, soc_final=0.5)


def test_a_remote_emhass_is_planned_with_the_house_and_runs_its_part(data_path):
    """A second EMHASS (an EV charger), served over HTTP, is one participant of
    this EMHASS's plan: its 2 h run, its power and share in the plan; on a
    live run it is asked to run the plan chosen, on a dry run it is not."""

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    committed = []

    def build(window):
        return asyncio.run(
            participant_api.build_session(ec, params, window, logger, get_data_from_file=True)
        )

    def describe():
        return emhass_description(build(PlanWindow(30, 48)))

    server = serve(
        ParticipantService(describe, build, lambda p, a: (committed.append(a), (True, ""))[1])
    )
    try:
        house = _house(_now())
        site = [{"id": "garage_emhass", "parent": "grid", "solver": {"url": server.url}}]
        res = _coordinate(house, site)
        assert (res["backend_used"] == "dantzig_wolfe").all(), res["backend_fallback_reason"].iloc[
            0
        ]
        ev = res["fed_remote_power_garage_emhass"]
        assert ev.sum() * 0.5 == pytest.approx(14000.0)  # 7 kW for 2 h, in W
        assert (res["fed_remote_status_garage_emhass"] == "committed").all()
        assert len(committed) == 1
        assert np.allclose(committed[0].plan_kw * 1000.0, ev.values)
        assert "fed_share_garage_emhass" in res.columns
        # the meter carries the EV too
        balance = res["P_PV"] + res["P_grid"] + res["P_batt"]
        used = res["P_Load"] + res["P_deferrable0"] + res["P_deferrable1"] + ev
        assert np.allclose(balance, used, atol=1e-3)
        res = _coordinate(house, site, dry_run=True)
        assert (res["fed_remote_status_garage_emhass"] == "planned (dry run)").all()
        assert len(committed) == 1  # a dry run asks nothing
    finally:
        server.shutdown()


def test_a_remote_that_does_not_answer_is_planned_without(data_path):
    """A remote that is down costs its part of the coordination, not the plan:
    the house is planned without it, and the plan says so."""

    server = serve(ParticipantService(lambda: {}, lambda w: None))
    url = server.url
    server.shutdown()
    server.server_close()
    res = _coordinate(
        _house(_now()), [{"id": "garage_emhass", "parent": "grid", "solver": {"url": url}}]
    )
    assert (res["backend_used"] == "dantzig_wolfe").all()
    assert (res["fed_remote_status_garage_emhass"] == "unreachable").all()
    assert "fed_remote_power_garage_emhass" not in res.columns


def test_a_remote_that_refuses_its_plan_is_planned_without(data_path):
    """The garage takes its plan; the shed refuses its own. The house is
    planned again without the shed, the garage held to the plan it took (not
    asked again): the published plan holds neither the shed's power nor a
    plan the garage does not run."""

    ec = _conf(data_path)
    asked = {"garage": [], "shed": []}

    def remote(optim, key, ok):
        params = _params(ec, **optim)

        def build(window):
            return asyncio.run(
                participant_api.build_session(ec, params, window, logger, get_data_from_file=True)
            )

        def describe():
            return emhass_description(build(PlanWindow(30, 48)))

        def commit(_p, a):
            asked[key].append(a)
            return ok, "" if ok else "its owner is away"

        return serve(ParticipantService(describe, build, commit))

    garage, shed = remote(GARAGE, "garage", True), remote(SHED, "shed", False)
    try:
        site = [
            {"id": "garage", "parent": "grid", "solver": {"url": garage.url}},
            {"id": "shed", "parent": "grid", "solver": {"url": shed.url}},
        ]
        res = _coordinate(_house(_now()), site)
        assert (res["backend_used"] == "dantzig_wolfe").all(), res["backend_fallback_reason"].iloc[
            0
        ]
        assert (res["fed_remote_status_shed"] == "refused: its owner is away").all()
        assert (res["fed_remote_status_garage"] == "committed").all()
        assert len(asked["shed"]) == 1
        assert len(asked["garage"]) == 1
        assert "fed_remote_power_shed" not in res.columns
        ev = res["fed_remote_power_garage"]
        assert np.allclose(asked["garage"][0].plan_kw * 1000.0, ev.values)
        balance = res["P_PV"] + res["P_grid"] + res["P_batt"]
        used = res["P_Load"] + res["P_deferrable0"] + res["P_deferrable1"] + ev
        assert np.allclose(balance, used, atol=1e-3)
    finally:
        garage.shutdown()
        shed.shutdown()


def test_a_commit_that_gets_no_answer_keeps_the_remotes_part(data_path, monkeypatch):
    """A commit that times out may have reached the remote and be running:
    the plan keeps its part (not planned around it as absent), and says the
    outcome is uncertain."""
    from emhass.coordinator.remote import RemoteError, RemoteParticipant

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)

    def build(window):
        return asyncio.run(
            participant_api.build_session(ec, params, window, logger, get_data_from_file=True)
        )

    def describe():
        return emhass_description(build(PlanWindow(30, 48)))

    from emhass.coordinator import backend

    call = RemoteParticipant._call
    sent, asked = [], []

    def no_answer_to_commits(self, method, path, body=None, query_id=None, deadline=None):
        if path == "/v1/commit":
            sent.append(body)
            raise RemoteError(f"{self.key}: timed out")  # status 0: nothing came back
        if path.startswith("/v1/commit/"):
            asked.append(path)
            raise RemoteError(f"{self.key}: timed out")
        return call(self, method, path, body, query_id, deadline)

    monkeypatch.setattr(RemoteParticipant, "_call", no_answer_to_commits)
    monkeypatch.setattr(backend, "REMOTE_COMMIT_WAIT_S", 0.5)
    server = serve(ParticipantService(describe, build, lambda p, a: (True, "")))
    try:
        site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
        res = _coordinate(_house(_now()), site)
        assert (res["backend_used"] == "dantzig_wolfe").all(), res["backend_fallback_reason"].iloc[
            0
        ]
        assert res["fed_remote_status_garage"].iloc[0].startswith("uncertain")
        # its outcome was asked for, and the commit was never sent blind again
        assert len(sent) == 1
        assert asked
        ev = res["fed_remote_power_garage"]
        assert np.allclose(np.asarray(sent[0]["plan_kw"]) * 1000.0, ev.values)
        balance = res["P_PV"] + res["P_grid"] + res["P_batt"]
        used = res["P_Load"] + res["P_deferrable0"] + res["P_deferrable1"] + ev
        assert np.allclose(balance, used, atol=1e-3)
    finally:
        server.shutdown()


def test_a_failed_plan_after_a_commit_plans_around_the_remotes_running(data_path, monkeypatch):
    """The garage takes its plan; the shed refuses; planning the house again
    without the shed fails outright. The plan made with the shed cannot be
    published (it counts the shed's power), and the garage runs already: so
    EMHASS's default solver plans the house around the garage's power, as
    load it cannot move, without the shed. Both statuses are kept."""
    from emhass.coordinator import backend

    ec = _conf(data_path)

    def remote(optim, ok):
        params = _params(ec, **optim)

        def build(window):
            return asyncio.run(
                participant_api.build_session(ec, params, window, logger, get_data_from_file=True)
            )

        def describe():
            return emhass_description(build(PlanWindow(30, 48)))

        return serve(ParticipantService(describe, build, lambda p, a: (ok, "" if ok else "no")))

    built = []
    coordinator = backend.DWCoordinator

    def fails_the_third(*args, **kwargs):
        built.append(1)
        if len(built) == 3:  # the plan, its split, then the plan made again
            raise RuntimeError("the re-plan failed")
        return coordinator(*args, **kwargs)

    monkeypatch.setattr(backend, "DWCoordinator", fails_the_third)
    garage, shed = remote(GARAGE, True), remote(SHED, False)
    try:
        site = [
            {"id": "garage", "parent": "grid", "solver": {"url": garage.url}},
            {"id": "shed", "parent": "grid", "solver": {"url": shed.url}},
        ]
        house = _house(_now())
        res = _coordinate(house, site)
        assert (res["backend_used"] == "cvxpy").all()
        assert "running a plan" in res["backend_fallback_reason"].iloc[0]
        assert (res["fed_remote_status_garage"] == "committed").all()
        assert res["fed_remote_status_shed"].iloc[0].startswith("refused")
        assert "fed_remote_power_shed" not in res.columns
        ev = res["fed_remote_power_garage"]
        assert ev.sum() * 0.5 == pytest.approx(14000.0)  # its 7 kW for 2 h, in W
        # the default solver counted it as load
        assert np.allclose(res["P_Load"].values, np.asarray(house[5]) + ev.values)
        assert len(built) == 3
    finally:
        garage.shutdown()
        shed.shutdown()


def test_the_plan_says_which_commit_each_remote_runs(data_path):
    """A remote reports the commit whose plan it runs (describe's
    active_commit): the plan shows it, so a run starts from what the remote
    actually does - here, the commit of the run before, published part way
    (it runs that, in part) and then accepted."""
    ec = _conf(data_path)
    params = _params(ec, **GARAGE)

    def build(window):
        return asyncio.run(
            participant_api.build_session(ec, params, window, logger, get_data_from_file=True)
        )

    def describe():
        return emhass_description(build(PlanWindow(30, 48)))

    outcome = {"next": ("partial", "cut off")}
    server = serve(ParticipantService(describe, build, lambda p, a: outcome["next"]))
    try:
        site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
        first = _coordinate(_house(_now()), site)
        assert "fed_remote_last_commit_garage" not in first.columns  # no commit before
        assert first["fed_remote_status_garage"].iloc[0].startswith("uncertain")
        outcome["next"] = ("accepted", "")
        second = _coordinate(_house(_now()), site)
        assert second["fed_remote_last_commit_garage"].iloc[0] == "partial: cut off"
        third = _coordinate(_house(_now()), site)
        assert third["fed_remote_last_commit_garage"].iloc[0] == "accepted"
    finally:
        server.shutdown()


def _declined_for_a_limit(res) -> bool:
    """Whether the plan is the default solver's because the coordinator's own
    breached a limit by a little (its on/off plans could not quite fit, as on
    some platforms' solvers): the one fallback these tests accept. Any other
    fallback fails the test; a coordinated plan is checked by the caller."""
    if (res["backend_used"] == "dantzig_wolfe").all():
        return False
    reason = res["backend_fallback_reason"].iloc[0]
    assert "exceeds a limit" in reason, reason
    return True


@pytest.mark.parametrize("soc", [0.15, 0.6, 0.95])
def test_a_remote_battery_behind_a_panel_holds_every_limit(data_path, monkeypatch, soc):
    """The remote's EV and a battery behind a garage panel (7.4 kW in, no
    backfeed), sharing a 7 kW limit with the house's first load, from a
    nearly empty, a half and a full battery. The remote's own model holds its
    connection's limits (its maximum_power_from_grid / _to_grid), however big
    its EV; the coordinator holds what it shares with that load. No
    limit is breached."""

    ec = _conf(data_path)
    params = _params(ec, **{**GARAGE, "set_use_battery": True})
    params["plant_conf"].update(
        battery_nominal_energy_capacity=5000,
        battery_charge_power_max=3000,
        battery_discharge_power_max=3000,
        maximum_power_from_grid=7000,  # its connection: its share of the garage
        maximum_power_to_grid=0,  # and no backfeed
    )
    # its battery's state now; it ends the day at 50%
    monkeypatch.setattr(participant_api, "soc_now", lambda *_: soc)

    def build(window):
        return asyncio.run(
            participant_api.build_session(ec, params, window, logger, get_data_from_file=True)
        )

    server = serve(
        ParticipantService(
            lambda: emhass_description(build(PlanWindow(30, 48))), build, lambda p, a: (True, "")
        )
    )
    try:
        site = [
            {
                "id": "garage",
                "parent": "grid",
                "type": "panel",
                "max_import": 7400,
                "max_export": 0,
            },
            {"id": "l1", "type": "limit", "max_import": 7000},
            {"id": "deferrable0", "parent": "garage", "limits": ["l1"]},
            {
                "id": "garage_emhass",
                "parent": "garage",
                "limits": ["l1"],
                "solver": {"url": server.url},
            },
        ]
        res = _coordinate(_house(_now()), site)
    finally:
        server.shutdown()
    if _declined_for_a_limit(res):
        return
    garage = res["fed_node_power_garage"]  # W, + = up the tree
    assert garage.max() <= 1.0, (garage.min(), garage.max())
    assert garage.min() >= -7400 - 1.0, (garage.min(), garage.max())
    shared = res["P_deferrable0"] + res["fed_remote_power_garage_emhass"]
    assert shared.max() <= 7000 + 1.0, shared.max()


SHED = {
    **GARAGE,
    "nominal_power_of_deferrable_loads": [1100],
    "operating_hours_of_each_deferrable_load": [6],
    "participant_api": {"publish_prefix": "shed_", "key": "shed"},
}


@pytest.mark.parametrize("soc", [0.15, 0.6, 0.95])
def test_two_remotes_and_a_load_share_a_panel_within_its_rating(tmp_path, monkeypatch, soc):
    """Two remote EMHASS behind one garage panel (7.4 kW in, no backfeed) with
    the house's first load: the garage's EV and battery (holding its own 7 kW
    connection), the shed's pool pump (1.1 kW for 6 h). Each is on/off, so the
    plan picks one of each one's plans; the panel's rating holds."""

    monkeypatch.setattr(participant_api, "soc_now", lambda *_: soc)
    servers = []
    for name, extra, plant in (
        (
            "garage",
            {**GARAGE, "set_use_battery": True},
            {
                "battery_nominal_energy_capacity": 5000,
                "battery_charge_power_max": 3000,
                "battery_discharge_power_max": 3000,
                "maximum_power_from_grid": 7000,
                "maximum_power_to_grid": 0,
            },
        ),
        ("shed", SHED, {}),
    ):
        path = tmp_path / name
        shutil.copytree(root / "data", path)
        ec = _conf(path)
        params = _params(ec, **extra)
        params["plant_conf"].update(plant)

        def build(window, ec=ec, params=params):
            return asyncio.run(
                participant_api.build_session(ec, params, window, logger, get_data_from_file=True)
            )

        servers.append(
            serve(
                ParticipantService(
                    lambda build=build: emhass_description(build(PlanWindow(30, 48))),
                    build,
                    lambda p, a: (True, ""),
                )
            )
        )
    try:
        site = [
            {
                "id": "garage",
                "parent": "grid",
                "type": "panel",
                "max_import": 7400,
                "max_export": 0,
            },
            {"id": "l1", "type": "limit", "max_import": 7000},
            {"id": "deferrable0", "parent": "garage", "limits": ["l1"]},
            {
                "id": "garage_emhass",
                "parent": "garage",
                "limits": ["l1"],
                "solver": {"url": servers[0].url},
            },
            {"id": "shed_emhass", "parent": "garage", "solver": {"url": servers[1].url}},
        ]
        res = _coordinate(_house(_now()), site)
    finally:
        for server in servers:
            server.shutdown()
    if _declined_for_a_limit(res):
        return
    garage = res["fed_node_power_garage"]
    assert garage.max() <= 1.0, (garage.min(), garage.max())
    assert garage.min() >= -7400 - 1.0, (garage.min(), garage.max())
    shared = res["P_deferrable0"] + res["fed_remote_power_garage_emhass"]
    assert shared.max() <= 7000 + 1.0, shared.max()
    assert res["fed_remote_power_shed_emhass"].sum() * 0.5 == pytest.approx(6600.0)


# --------------------------------------------------------------------------
# A commit: published as the plan it is, then saved and recorded
# --------------------------------------------------------------------------

DAY = {
    "pv_power_forecast": [0.0] * 48,
    "load_power_forecast": [500.0] * 48,
    "load_cost_forecast": [0.1 + (i % 6) / 20 for i in range(48)],
    "prod_price_forecast": [0.05] * 48,
    "prediction_horizon": 48,
}


def _a_plan(ec: dict, params: dict) -> pd.DataFrame:
    """A plan for the garage, as the default solver makes it (a dry run)."""

    async def run():
        from emhass.command_line import naive_mpc_optim, set_input_data_dict

        idd = await set_input_data_dict(
            ec,
            "profit",
            orjson.dumps(params).decode(),
            orjson.dumps(DAY).decode(),
            "naive-mpc-optim",
            logger,
            get_data_from_file=True,
            dry_run=True,
        )
        return await naive_mpc_optim(idd, logger, debug=True)

    return asyncio.run(run())


def _commit(
    ec: dict,
    params: dict,
    res: pd.DataFrame,
    published: list,
    ok: bool = True,
    refuse: str | None = None,
    **kw,
):
    """publish_commit on the saved test data (`kw`: its own keywords); `published` gets each
    (entity_id, publish_prefix) posted to Home Assistant, which refuses (HTTP
    500) the entities whose id contains `refuse`."""

    async def post(self, data_df, idx, entity_id, *args, **kwargs):
        published.append((entity_id, kwargs.get("publish_prefix")))
        taken = refuse is None or refuse not in entity_id
        return mock.MagicMock(ok=taken, status_code=200 if taken else 500), {}

    saved = mock.AsyncMock(return_value=pd.DataFrame({"stale": [1.0]}))
    with (
        mock.patch("emhass.retrieve_hass.RetrieveHass.post_data", post),
        mock.patch("emhass.command_line._publish_from_saved_entities", saved),
        mock.patch.object(participant_api, "publish_data", mock.AsyncMock(return_value=None))
        if not ok
        else contextlib.nullcontext(),
    ):
        out = asyncio.run(
            participant_api.publish_commit(ec, params, res, logger, get_data_from_file=True, **kw)
        )
    return out, saved


def test_a_commit_through_the_route_publishes_and_records_the_plan_it_names(data_path):
    """End to end through /participant/v1: a baseline answered by this
    EMHASS's own service (make_service), then a commit of that answer, which
    publishes it under the prefix and records it as the latest plan. Only
    Home Assistant itself (post_data) is stood in for."""

    params = _params(_conf(data_path), **GARAGE)
    published: list = []
    stamps: list = []

    async def post(self, data_df, idx, entity_id, *args, **kwargs):
        published.append((entity_id, kwargs.get("publish_prefix")))
        if "generated_at" in (kwargs.get("extra_attributes") or {}):
            stamps.append(kwargs["extra_attributes"]["generated_at"])
        return mock.MagicMock(ok=True, status_code=200), {}

    horizon = {"step_minutes": 30.0, "slots": 48, "start": _now().isoformat()}

    async def run():
        saved_conf = web_server.emhass_conf
        saved_secret = web_server.params_secrets.get("participant_token")
        web_server.emhass_conf = _conf(data_path)
        web_server.params_secrets["participant_token"] = TOKEN
        (data_path / "params.json").write_bytes(state_files.params_content(None, params))
        auth = {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"}
        try:
            client = web_server.app.test_client()
            r = await client.post(
                "/participant/v1/baseline",
                data=json.dumps(horizon).encode(),
                headers={**auth, "Query-Id": "q1"},
            )
            assert r.status_code == 200, await r.get_data()
            answer = await r.get_json()
            commit = {
                "version": SCHEMA_VERSION,
                "horizon": horizon,
                "plan_kw": answer["plan_kw"],
                "query_id": "q1",
            }
            r = await client.post(
                "/participant/v1/commit", data=json.dumps(commit).encode(), headers=auth
            )
            taken = (r.status_code, await r.get_json())
            # it runs after it is answered: its outcome, once known
            for _ in range(200):
                r = await client.get("/participant/v1/commit/q1", headers=auth)
                if r.status_code == 200:
                    break
                await asyncio.sleep(0.05)
            return taken, (r.status_code, await r.get_json()), answer
        finally:
            web_server.emhass_conf = saved_conf
            if saved_secret is None:
                web_server.params_secrets.pop("participant_token", None)
            else:
                web_server.params_secrets["participant_token"] = saved_secret

    # the saved test data, not a live Home Assistant: the real functions, from files
    from_files = {
        name: functools.partial(getattr(participant_api, name), get_data_from_file=True)
        for name in ("build_session", "publish_commit")
    }
    with (
        mock.patch("emhass.retrieve_hass.RetrieveHass.post_data", post),
        mock.patch.object(web_server, "_participant_service", None),
        mock.patch.object(participant_api, "build_session", from_files["build_session"]),
        mock.patch.object(participant_api, "publish_commit", from_files["publish_commit"]),
    ):
        taken, (status, out), answer = asyncio.run(run())
    assert taken[0] == 202, taken
    assert taken[1]["state"] == "running", taken
    assert status == 200, out
    assert out["state"] == "accepted", out
    assert out["accepted"] is True, out
    assert published
    assert {prefix for _, prefix in published} == {"garage_"}
    plan = plan_store.read(data_path)
    assert plan
    assert len(plan["plan"]) == len(answer["plan_kw"])
    assert pd.Timestamp(plan["plan"][0]["timestamp"]) == pd.Timestamp(horizon["start"])
    assert last_run.read(data_path)["action"] == "naive-mpc-optim"
    # saved as made by that commit: known for its own whatever its record says
    assert plan.get("origin") == "commit:q1"
    # the kept plan's write time, which a resume after a restart reads back
    kept = participant_api.committed_plan_path(_conf(data_path), "q1")
    assert set(stamps) == {_format_generated_at(kept.stat().st_mtime)}
    # and publish-data, which reads the latest plan's write time, reports the same
    latest = data_path / "opt_res_latest.csv"
    assert set(stamps) == {_format_generated_at(latest.stat().st_mtime)}


def test_a_commit_home_assistant_did_not_take_is_partial_and_not_recorded(data_path):
    """publish_data logs an entity Home Assistant refused and goes on; the
    commit is partial (Home Assistant keeps what it took), names the entity,
    and saves and records nothing."""
    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    res = _a_plan(ec, params)
    csv = data_path / "opt_res_latest.csv"
    before = (
        plan_store.read(data_path),
        last_run.read(data_path),
        csv.exists() and csv.read_bytes(),
    )
    published: list = []
    (state, why), _ = _commit(ec, params, res, published, refuse="p_deferrable0")
    assert state == "partial", why
    assert "did not take" in why, why
    assert "p_deferrable0" in why, why
    assert published  # it was published as far as it went
    after = (
        plan_store.read(data_path),
        last_run.read(data_path),
        csv.exists() and csv.read_bytes(),
    )
    assert after == before


def test_a_commit_publishes_its_plan_under_the_prefix_and_records_it(data_path):
    """The committed plan itself is published - under participant_api's
    publish_prefix, never the entity files a prefix would otherwise republish -
    then saved as the latest results and recorded for /api/v1/plan and
    /api/v1/last-run."""
    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    res = _a_plan(ec, params)
    published: list = []
    row_at: list = []
    (state, why), saved = _commit(ec, params, res, published, row_at=row_at)
    assert state == "accepted", why
    assert len(row_at) == 1  # the row it posted, for `held`
    assert row_at[0] in set(res.index)
    saved.assert_not_called()
    assert published
    assert {prefix for _, prefix in published} == {"garage_"}
    latest = pd.read_csv(data_path / "opt_res_latest.csv", index_col="timestamp")
    assert len(latest) == len(res)
    plan = plan_store.read(data_path)
    assert plan
    assert len(plan["plan"]) == len(res)
    assert pd.Timestamp(plan["plan"][0]["timestamp"]) == res.index[0]
    assert last_run.read(data_path)["action"] == "naive-mpc-optim"


def test_a_commit_that_fails_to_publish_keeps_the_latest_plan(data_path):
    """Nothing is saved or recorded until the plan is published. Failing
    before anything was sent to Home Assistant, it is refused; failing after,
    partial (some of the plan may run)."""
    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    res = _a_plan(ec, params)
    before = (data_path / "opt_res_latest.csv").read_bytes()
    (state, why), _ = _commit(ec, params, res, [], ok=False)
    assert state == "refused", why
    assert "nothing was published" in why, why
    assert (data_path / "opt_res_latest.csv").read_bytes() == before
    # publishing raises after Home Assistant took an entity: partial
    published: list = []

    async def fails_part_way(idd, logger, **kwargs):
        await idd["rh"].post_data(None, 0, "sensor.p_deferrable0", publish_prefix="garage_")
        raise RuntimeError("cut off")

    with mock.patch.object(participant_api, "publish_data", fails_part_way):
        (state, why), _ = _commit(ec, params, res, published)
    assert state == "partial", why
    assert "part way" in why, why
    assert published, why
    assert (data_path / "opt_res_latest.csv").read_bytes() == before


def test_a_commit_is_refused_while_continual_publish_runs(data_path):
    """Its loop republishes the entity files of an earlier run, which would
    put that plan back over the committed one."""
    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    params["retrieve_hass_conf"]["continual_publish"] = True
    published: list = []
    (state, why), _ = _commit(ec, params, _a_plan(ec, params), published)
    assert state == "refused"
    assert "continual_publish" in why
    assert not published


def test_an_older_commit_does_not_replace_a_newer_plan(data_path):
    """A late or repeated commit for an earlier horizon is refused once a
    plan that starts later is in place."""
    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    res = _a_plan(ec, params)
    later = res.copy()
    later.index = later.index + pd.Timedelta(hours=1)
    plan_store.record(data_path, plan_store.serialize(later), "2026-11-15T00:00:00Z", "1.0")
    published: list = []
    (state, why), _ = _commit(ec, params, res, published)
    assert state == "refused"
    assert "before the latest plan" in why
    assert not published


@pytest.mark.parametrize(
    "state, unit, expected",
    [
        ("0.5", "%", 0.005),
        ("55", "%", 0.55),
        ("1", "%", 0.01),
        ("55", None, 0.55),
        ("0.5", None, 0.005),
        ("150", "%", None),
        ("-3", "%", None),
        ("0.55", "kWh", None),
    ],
)
def test_the_battery_charge_is_read_in_percent(state, unit, expected):
    """The sensor is in percent, as EMHASS documents it: never guessed from
    the value; another unit, or a charge outside 0-100 %, is None."""
    body = {"state": state, "attributes": {"unit_of_measurement": unit} if unit else {}}
    response = mock.MagicMock()
    response.__enter__.return_value = io.BytesIO(json.dumps(body).encode())
    conf = {
        "sensor_battery_state_of_charge": "sensor.soc",
        "hass_url": "http://ha",
        "long_lived_token": "ha-test-token",
    }
    with mock.patch("urllib.request.OpenerDirector.open", return_value=response):
        got = participant_api.soc_now(conf, logger)
    assert got is None if expected is None else got == pytest.approx(expected)


@pytest.mark.parametrize(
    "base, no_verify, expected",
    [
        ("http://ha:8123/", False, "http://ha:8123/api/states/sensor.soc"),
        ("http://supervisor/core/api", False, "http://supervisor/core/api/states/sensor.soc"),
        ("https://ha.local", True, "https://ha.local/api/states/sensor.soc"),
        # only a real true turns verification off, not text such as "false"
        ("https://ha.local", "false", "https://ha.local/api/states/sensor.soc"),
        ("https://ha.local", "true", "https://ha.local/api/states/sensor.soc"),
    ],
)
def test_the_battery_charge_is_asked_where_home_assistant_answers(base, no_verify, expected):
    """Under the add-on hass_url is the Supervisor's, which already ends in
    /api; ssl_no_verify holds for this call as for EMHASS's others."""
    response = mock.MagicMock()
    response.__enter__.return_value = io.BytesIO(b'{"state": "55", "attributes": {}}')
    conf = {
        "sensor_battery_state_of_charge": "sensor.soc",
        "hass_url": base,
        "long_lived_token": "ha-test-token",
        "ssl_no_verify": no_verify,
    }
    contexts = []
    build = urllib.request.build_opener

    def opener(*handlers):
        contexts.extend(h._context for h in handlers if isinstance(h, urllib.request.HTTPSHandler))
        return build(*handlers)

    with (
        mock.patch("urllib.request.build_opener", side_effect=opener),
        mock.patch("urllib.request.OpenerDirector.open", return_value=response) as opened,
    ):
        assert participant_api.soc_now(conf, logger) == pytest.approx(0.55)
    assert opened.call_args.args[0].full_url == expected
    # the handler's own default context verifies; ssl_no_verify's does not
    assert len(contexts) == 1
    assert (contexts[0].verify_mode == ssl.CERT_NONE) == (no_verify is True)


@pytest.mark.parametrize(
    "base",
    [
        "http://ha:8123",
        "https://ha.example",
        "http://supervisor.evil/core/api",
        # The Supervisor proxy is HTTP only (#1403)
        "https://supervisor/core/api",
    ],
)
def test_the_battery_charge_never_sends_the_supervisor_token_to_another_host(base, monkeypatch):
    """The add-on's Supervisor token as the token for a URL that is not the
    Supervisor: nothing is asked (the token would go to that host), and the
    target stands in."""
    monkeypatch.setenv("SUPERVISOR_TOKEN", "the-supervisor-token")
    conf = {
        "sensor_battery_state_of_charge": "sensor.soc",
        "hass_url": base,
        "long_lived_token": " the-supervisor-token ",
    }
    with mock.patch("urllib.request.OpenerDirector.open") as opened:
        assert participant_api.soc_now(conf, logger) is None
    opened.assert_not_called()


def test_the_battery_charge_stands_in_for_a_url_urllib_cannot_ask(caplog):
    """A hass_url with neither a scheme nor a port, as `homeassistant.local`:
    urllib cannot even build the request. That is a failure to read the sensor
    like any other, so the configured target stands in, and the coordinator
    is not answered with a 400 (#1404)."""
    conf = {
        "sensor_battery_state_of_charge": "sensor.soc",
        "hass_url": "homeassistant.local",
        "long_lived_token": "ha-test-token",
    }
    with (
        caplog.at_level(logging.WARNING),
        mock.patch("urllib.request.OpenerDirector.open") as opened,
    ):
        assert participant_api.soc_now(conf, logger) is None
    opened.assert_not_called()
    assert "could not read sensor.soc" in caplog.text


@pytest.mark.parametrize(
    "sensor",
    [
        "../config/core.config",
        "sensor.soc/../../config",
        "sensor.soc?x=1",
        "soc",
        ["../config/core.config", "sensor.soc"],
    ],
)
def test_the_battery_charge_is_only_read_from_an_entity_id(sensor, caplog):
    """sensor_battery_state_of_charge becomes part of the URL path: a value
    that is not a plain entity id is not asked for, and the target stands in."""
    response = mock.MagicMock()
    response.__enter__.return_value = io.BytesIO(b'{"state": "55", "attributes": {}}')
    conf = {
        "sensor_battery_state_of_charge": sensor,
        "hass_url": "http://ha:8123",
        "long_lived_token": "t",
    }
    with (
        caplog.at_level(logging.ERROR),
        mock.patch("urllib.request.OpenerDirector.open", return_value=response) as opened,
    ):
        assert participant_api.soc_now(conf, logger) is None
    opened.assert_not_called()
    assert "is not an entity id" in caplog.text


@pytest.mark.parametrize(
    "base, expected",
    [
        ("http://supervisor/core/api", "http://supervisor/core/api/states/sensor.soc"),
        ("http://supervisor/core/api/", "http://supervisor/core/api/states/sensor.soc"),
        ("HTTP://Supervisor/core/api/", "http://supervisor/core/api/states/sensor.soc"),
    ],
)
def test_the_battery_charge_asks_the_supervisor_with_its_token(base, expected, monkeypatch):
    """The Supervisor token still reaches the Supervisor, in any form of its
    URL, on the Supervisor's own path."""
    monkeypatch.setenv("SUPERVISOR_TOKEN", "the-supervisor-token")
    response = mock.MagicMock()
    response.__enter__.return_value = io.BytesIO(b'{"state": "55", "attributes": {}}')
    conf = {
        "sensor_battery_state_of_charge": "sensor.soc",
        "hass_url": base,
        "long_lived_token": "the-supervisor-token",
    }
    with mock.patch("urllib.request.OpenerDirector.open", return_value=response) as opened:
        assert participant_api.soc_now(conf, logger) == pytest.approx(0.55)
    request = opened.call_args.args[0]
    assert request.full_url == expected
    assert request.get_header("Authorization") == "Bearer the-supervisor-token"


def test_the_battery_charge_is_not_asked_of_a_redirect():
    """Home Assistant's URL redirecting elsewhere: the redirect is not
    followed (it would carry the token there), and the target stands in."""
    seen = []

    class Other(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"state": "55", "attributes": {}}')

        def log_message(self, *args):
            pass

    other = _raw_server(Other)

    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(302)
            port = other.server_address[1]
            self.send_header("Location", f"http://127.0.0.1:{port}/api/states/sensor.soc")
            self.end_headers()

        def log_message(self, *args):
            pass

    redirect = _raw_server(Redirect)
    try:
        conf = {
            "sensor_battery_state_of_charge": "sensor.soc",
            "hass_url": f"http://127.0.0.1:{redirect.server_address[1]}",
            "long_lived_token": "ha-test-token",
        }
        assert participant_api.soc_now(conf, logger) is None
    finally:
        redirect.shutdown()
        other.shutdown()
    assert seen == []


@pytest.mark.parametrize("name", ["long_lived_token", "participant_token", "solcast_api_key"])
def test_a_remote_may_not_be_sent_one_of_emhass_own_secrets(name):
    """A saved site naming EMHASS's own secret as a remote's token would send
    it to that remote's URL: the site is refused, and the secret is never
    among the remotes' tokens."""
    site = [
        {"id": "grid"},
        {
            "id": "elsewhere",
            "parent": "grid",
            "solver": {"url": "http://elsewhere.example/x", "token_secret": name},
        },
    ]
    assert "not one of EMHASS's secrets" in utils.site_problem(site)
    secrets = {"long_lived_token": "HA", "participant_token": "P", "solcast_api_key": "S"}

    async def build():
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        return await build_params(EMHASS_CONF, secrets, config, logger)

    assert "remote_tokens" not in asyncio.run(build())["retrieve_hass_conf"]
    site[1]["solver"]["token_secret"] = "garage_token"
    assert utils.site_problem(site) is None


def test_a_corrupt_configuration_is_reported_not_called_off(data_path):
    """An unreadable params.json is a server error, not "the API is off"."""
    (data_path / "params.json").write_bytes(b"not json")
    status, body = _client_get(data_path, None, "/participant/v1/describe", token=TOKEN)
    assert status == 503
    assert "could not be read" in body["detail"]


def test_a_large_body_is_refused_before_it_is_read(data_path):
    """Queries and commits are a few kB: a body over 1 MiB is refused (413)."""

    async def post():
        client = web_server.app.test_client()
        body = b"x" * (web_server.PARTICIPANT_BODY_MAX + 1)
        r = await client.post(
            "/participant/v1/query",
            data=body,
            headers={"Authorization": f"Bearer {TOKEN}", "Content-Length": str(len(body))},
        )
        return r.status_code

    with mock.patch.object(participant_api, "read_params", mock.AsyncMock()) as read:
        assert asyncio.run(post()) == 413
    read.assert_not_called()


def _stream(data_path, chunks: list[bytes], token: str = TOKEN):
    """POST /participant/v1/query as a chunked upload that sends `chunks` and
    then stops, never ending its body: the status answered before the end
    (None if none), and the service the route would have called."""
    params = _params(_conf(data_path), **GARAGE)
    service = mock.MagicMock()
    service.handle.return_value = (200, {})

    async def upload():
        saved_conf = web_server.emhass_conf
        saved_secret = web_server.params_secrets.get("participant_token")
        web_server.emhass_conf = {**saved_conf, "data_path": data_path}
        web_server.params_secrets["participant_token"] = TOKEN
        (data_path / "params.json").write_bytes(state_files.params_content(None, params))
        try:
            client = web_server.app.test_client()
            async with client.request(
                "/participant/v1/query",
                method="POST",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
            ) as connection:
                for chunk in chunks:
                    await connection.send(chunk)
                for _ in range(200):  # up to 4 s for an answer, the body not ended
                    if connection.status_code is not None:
                        break
                    await asyncio.sleep(0.02)
                status = connection.status_code
                await connection.send_complete()  # so a route that waits for it ends
            return status
        finally:
            web_server.emhass_conf = saved_conf
            if saved_secret is None:
                web_server.params_secrets.pop("participant_token", None)
            else:
                web_server.params_secrets["participant_token"] = saved_secret

    with (
        mock.patch.object(participant_api, "make_service", return_value=service),
        mock.patch.object(web_server, "_participant_service", None),
    ):
        return asyncio.run(upload()), service


def test_a_chunked_large_body_is_refused_as_it_arrives(data_path):
    """Chunks each well below 1 MiB, more than 1 MiB together, and no
    Content-Length: refused (413) before the upload ends."""
    chunk = b" " * (64 * 1024)
    status, service = _stream(
        data_path, [chunk] * (web_server.PARTICIPANT_BODY_MAX // len(chunk) + 1)
    )
    assert status == 413
    service.handle.assert_not_called()


def test_a_body_that_stalls_is_refused(data_path, monkeypatch):
    """A body that stops arriving is refused (408), as Quart's own
    BODY_TIMEOUT refuses one read whole."""
    monkeypatch.setattr(web_server, "PARTICIPANT_BODY_TIMEOUT_S", 0.2)
    status, service = _stream(data_path, [b"{"])
    assert status == 408
    service.handle.assert_not_called()


def test_a_caller_without_the_token_is_refused_before_its_body(data_path):
    """A wrong token is refused (401) before any body is read: the upload has
    not ended when the answer comes."""
    status, service = _stream(data_path, [b"{"], token="wrong")
    assert status == 401
    service.handle.assert_not_called()


@pytest.mark.parametrize(
    "window, problem",
    [
        ({"step_minutes": 30, "slots": 7 * 48 + 1}, "1 to 336 slots"),
        ({"step_minutes": 30, "slots": 0}, "1 to 336 slots"),
    ],
)
def test_a_session_refuses_a_horizon_it_cannot_plan(data_path, window, problem):
    ec = _conf(data_path)
    with pytest.raises(WindowRefused, match=problem):
        asyncio.run(
            participant_api.build_session(
                ec, _params(ec, **GARAGE), PlanWindow(**window), logger, get_data_from_file=True
            )
        )


def test_a_session_refuses_slots_it_does_not_forecast(data_path):
    """Asked about slots one step off its own, a remote refuses rather than
    plan them with the neighbouring slots' forecasts."""

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    p = asyncio.run(
        participant_api.build_session(
            ec, params, PlanWindow(30, 48), logger, get_data_from_file=True
        )
    )
    off = (p.data.index[0] + pd.Timedelta(minutes=30)).isoformat()  # one step after its own
    with pytest.raises(WindowRefused, match="must agree on the slot"):
        asyncio.run(
            participant_api.build_session(
                ec, params, PlanWindow(30, 48, off), logger, get_data_from_file=True
            )
        )


def test_the_published_api_says_how_to_authenticate():
    """A client generated from openapi.json sends the participant token."""
    spec = json.loads((root / "src/emhass/static/openapi.json").read_text(encoding="utf-8"))
    path = spec["paths"]["/participant/v1/{op}"]
    scheme = spec["components"]["securitySchemes"]["participantToken"]
    assert scheme == {**scheme, "type": "http", "scheme": "bearer"}
    for method in ("get", "post"):
        assert path[method]["security"] == [{"participantToken": []}]
    assert "application/json" in path["post"]["requestBody"]["content"]
    # a commit's 429 and lock-unavailable 503 are retryable: the client is told when
    for code in ("429", "503"):
        assert "Retry-After" in path["post"]["responses"][code]["headers"]
    # the lock unavailable refuses a commit (409): nothing ran
    assert "lock" in path["post"]["responses"]["409"]["description"]
    assert "lock" not in path["post"]["responses"]["503"]["description"]


# --------------------------------------------------------------------------
# The wire format: EMHASS's own schemas, and fixed bodies another solver sends
# --------------------------------------------------------------------------

SCHEMAS = root / "src/emhass/static/participant-api"


def _fits(body: dict, schema: dict) -> None:
    """`body` has every field `schema` requires, and no other (the schemas
    allow no additional properties)."""
    assert set(schema["required"]) <= set(body), set(schema["required"]) - set(body)
    assert set(body) <= set(schema["properties"]), set(body) - set(schema["properties"])


def test_queries_and_answers_are_the_published_schemas():
    """What EMHASS sends and answers is what device-query.v1.json and
    device-answer.v1.json describe, at their version."""
    from emhass.coordinator.interface import Answer, answer_to_dict, query_to_dict

    query_schema = json.loads((SCHEMAS / "device-query.v1.json").read_text(encoding="utf-8"))
    answer_schema = json.loads((SCHEMAS / "device-answer.v1.json").read_text(encoding="utf-8"))
    prices = np.full(4, 0.2)
    for q in (
        Query("price_response", prices, prices),
        Query("best_response", prices, prices, residual_kw=np.ones(4)),
    ):
        body = query_to_dict(q, 30.0, "2026-11-15T00:00:00+00:00")
        _fits(body, query_schema)
        assert body["version"] == SCHEMA_VERSION
    answer = answer_to_dict(Answer(np.zeros(4), 0.0, np.zeros(5)), solver="emhass")
    _fits(answer, answer_schema)
    spec = json.loads((SCHEMAS / "participant-api.v1.json").read_text(encoding="utf-8"))
    assert "home_energy_optimizer" not in json.dumps(spec)


def test_a_fixed_body_from_another_solver_is_read_as_written():
    """A solver that is not EMHASS sends these bodies, written by hand from
    the schemas: they are read field for field, and a body of another
    version is refused rather than misread."""
    from emhass.coordinator.interface import answer_from_dict, query_from_dict

    query = {
        "version": SCHEMA_VERSION,
        "kind": "price_response",
        "horizon": {"step_minutes": 30.0, "slots": 3, "start": "2026-11-15T00:00:00+00:00"},
        "price_draw": [0.1, 0.2, 0.3],
        "price_supply": [0.05, 0.05, 0.05],
    }
    q = query_from_dict(query)
    assert q.kind == "price_response"
    assert list(q.price_draw) == [0.1, 0.2, 0.3]
    assert list(q.price_supply) == [0.05] * 3
    answer = {
        "version": SCHEMA_VERSION,
        "plan_kw": [1.0, 0.0, -1.0],
        "private_cost": 0.25,
        "trajectory": [5.0, 5.5, 5.5, 4.5],
        "status": "ok",
        "solver": "someone-elses-optimizer",
    }
    a = answer_from_dict(answer)
    assert list(a.plan_kw) == [1.0, 0.0, -1.0]
    assert a.private_cost == 0.25
    assert list(a.trajectory) == [5.0, 5.5, 5.5, 4.5]
    assert a.status == "ok"
    # The service refuses a query of another version (400), never misreads it
    service = ParticipantService(lambda: {}, lambda window: None, token=TOKEN)
    status, _ = service.handle(
        "POST",
        "/v1/query",
        {"Authorization": f"Bearer {TOKEN}", "Query-Id": "q1"},
        json.dumps({**query, "version": SCHEMA_VERSION + 1}).encode(),
    )
    assert status == 400


class TestTheParticipantApiHasItsOwnToken(AuthSupportBase):
    """With the server's API token on (GHSA-c39q-j4r5-9xq5), the participant
    route answers to participant_token alone - one Authorization header
    carries one token - while the other routes still need the API token."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        await self.enable()
        web_server.params_secrets["participant_token"] = TOKEN

    async def asyncTearDown(self):
        web_server.params_secrets.pop("participant_token", None)
        await super().asyncTearDown()

    async def test_its_own_token_reaches_the_route_and_the_api_token_does_not(self):
        path = "/participant/v1/describe"
        # participant_token, without the API token: past the hook, to the route
        # (no params.json here, so the API is off: 404)
        own = await self.send("GET", path, headers={"Authorization": f"Bearer {TOKEN}"})
        self.assertEqual(own.status_code, 404)
        # the API token is not participant_token: the route's own refusal
        api = await self.send("GET", path, headers=API_BEARER)
        self.assertEqual(api.status_code, 401)
        self.assertIn("participant_token", (await api.get_json())["detail"])
        # and participant_token opens nothing else
        other = await self.send("GET", "/api/v1/plan", headers={"Authorization": f"Bearer {TOKEN}"})
        self.assertEqual(other.status_code, 401)
        # while the API token opens it, as before
        plan = await self.send("GET", "/api/v1/plan", headers=API_BEARER)
        self.assertNotEqual(plan.status_code, 401)


# --------------------------------------------------------------------------
# The coordinator's client against a remote that misbehaves (#1372 review)
# --------------------------------------------------------------------------


def _raw_server(handler_cls):
    """A local HTTP server for `handler_cls`, from a daemon thread."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_a_redirect_is_not_followed_with_the_token():
    """A remote that redirects is answered as it answered (an HTTP error):
    the bearer token never reaches a host the configuration did not name."""
    from emhass.coordinator.remote import RemoteError, RemoteParticipant

    seen = []

    class Other(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    other = _raw_server(Other)

    class Redirect(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(307)
            self.send_header("Location", f"http://127.0.0.1:{other.server_address[1]}/steal")
            self.end_headers()

        def log_message(self, *args):
            pass

    redirect = _raw_server(Redirect)
    try:
        with pytest.raises(RemoteError, match="HTTP 307"):
            RemoteParticipant(
                "r",
                f"http://127.0.0.1:{redirect.server_address[1]}/participant",
                PlanWindow(30, 48),
                token="garage-secret",
                timeout=5,
            )
    finally:
        redirect.shutdown()
        other.shutdown()
    assert seen == []


@pytest.mark.parametrize("answer", ["slow", "slow headers", "large"])
def test_a_remote_answer_is_bounded_in_time_and_size(answer):
    """The timeout bounds the whole call, not each read: a remote dripping
    its headers or its answer is cut off, as is an answer over the size cap."""
    import time as clock

    from emhass.coordinator import remote

    class Bad(BaseHTTPRequestHandler):
        def do_GET(self):
            if answer == "slow headers":
                self.wfile.write(b"HTTP/1.0 200 OK\r\n")
                for byte in b"X-Pad: " + b"x" * 40 + b"\r\n\r\n{}":
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    clock.sleep(0.2)
                return
            self.send_response(200)
            self.end_headers()
            if answer == "slow":
                for byte in b'{"version": 1, "kinds": []}':
                    self.wfile.write(bytes([byte]))
                    self.wfile.flush()
                    clock.sleep(0.2)
            else:  # a valid description, padded past the cap
                pad = "x" * ((1 << 20) + 10)  # past a 1 MiB cap
                self.wfile.write(
                    (
                        '{"version": 1, "kinds": ["price_response"], "max_power_kw": 1.0, '
                        f'"pad": "{pad}"}}'
                    ).encode()
                )

        def log_message(self, *args):
            pass

    server = _raw_server(Bad)
    try:
        t0 = clock.perf_counter()
        with pytest.raises(remote.RemoteError):
            remote.RemoteParticipant(
                "r", f"http://127.0.0.1:{server.server_address[1]}", PlanWindow(30, 2), timeout=1.0
            )
        assert clock.perf_counter() - t0 < 3.0
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    "url, token, trusted, refused",
    [
        ("http://garage.lan:5000/participant", "participant-test-token", False, True),
        ("http://garage.lan:5000/participant", "participant-test-token", True, False),  # opted in
        ("https://garage.lan:5000/participant", "participant-test-token", False, False),
        ("http://127.0.0.1:5000/participant", "participant-test-token", False, False),
        ("http://localhost:5000/participant", "participant-test-token", False, False),
        ("http://garage.lan:5000/participant", None, False, False),  # no token to send
    ],
)
def test_a_token_goes_in_the_clear_only_on_a_trusted_network(url, token, trusted, refused):
    """A bearer token over plain http:// to another machine can be read on the
    network: refused (the remote is not called at all) unless its solver is
    marked trusted_network. https://, this machine, or no token need no mark."""
    from emhass.coordinator import remote

    called = []

    def transport(method, url, headers, data):
        called.append(url)
        return 200, b'{"version": 1, "kinds": ["price_response"], "max_power_kw": 1.0}'

    def build():
        return remote.RemoteParticipant(
            "r", url, PlanWindow(30, 2), token=token, transport=transport, trusted_network=trusted
        )

    if refused:
        with pytest.raises(remote.PlainHttpRefused, match="trusted_network"):
            build()
        assert called == []
    else:
        build()
        assert len(called) == 1


def test_a_remote_over_plain_http_is_declined_unless_trusted(data_path, monkeypatch):
    """The coordinator plans the house without a remote it would send its
    token to in the clear, and says why; marked trusted_network, it is
    planned with it."""
    from emhass.coordinator import remote

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)

    def build(window):
        return asyncio.run(
            participant_api.build_session(ec, params, window, logger, get_data_from_file=True)
        )

    def describe():
        return emhass_description(build(PlanWindow(30, 48)))

    # the test server is on this machine: taken as another for the check
    monkeypatch.setattr(remote, "_loopback", lambda url: False)
    server = serve(ParticipantService(describe, build, lambda p, a: (True, ""), token=TOKEN))
    try:
        house = _house(_now())
        rh = house[0]
        house = (
            {**rh, "remote_tokens": {"garage_token": TOKEN}},
            *house[1:],
        )
        solver = {"url": server.url, "token_secret": "garage_token"}
        site = [{"id": "garage", "parent": "grid", "solver": solver}]
        res = _coordinate(house, site)
        assert (res["backend_used"] == "dantzig_wolfe").all()
        status = res["fed_remote_status_garage"].iloc[0]
        assert status.startswith("declined"), status
        assert "trusted_network" in status, status
        assert "fed_remote_power_garage" not in res.columns
        site[0]["solver"] = {**solver, "trusted_network": True}
        res = _coordinate(house, site)
        assert (res["fed_remote_status_garage"] == "committed").all()
    finally:
        server.shutdown()


def test_trusted_network_is_a_flag_of_a_remote_solver():
    """trusted_network is true or false, on a remote solver only."""
    from emhass.coordinator import site as site_mod

    def site(solver):
        return [{"id": "garage", "parent": "grid", "solver": solver}]

    url = "http://garage.lan:5000/participant"
    assert site_mod.site_problem(site({"url": url, "trusted_network": True})) is None
    assert site_mod.site_problem(site({"url": url, "trusted_network": False})) is None
    assert site_mod.site_problem(site({"url": url, "trusted_network": "yes"})) is not None


_RUNNING = {"commit_id": "q", "state": "running", "accepted": None}


def _ended(state):
    return {"commit_id": "q", "state": state, "accepted": None, "reason": state}


@pytest.mark.parametrize(
    "script, expected",
    [
        # (method, status, body): what the remote answers, call by call
        ([("POST", 202, _RUNNING), ("GET", 200, _ended("accepted"))], True),
        ([("POST", 202, _RUNNING), ("GET", 202, _RUNNING), ("GET", 200, _ended("refused"))], False),
        ([("POST", 202, _RUNNING), ("GET", 200, _ended("partial"))], None),  # some may run
        # no answer to the commit: asked about, not sent again
        ([("POST", 0, None), ("GET", 200, _ended("accepted"))], True),
        # no answer, and the remote never had it: sent again, once
        (
            [("POST", 0, None), ("GET", 404, None), ("POST", 202, _RUNNING)]
            + [("GET", 200, _ended("accepted"))],
            True,
        ),
        ([("POST", 429, None)], False),  # busy: refused, nothing ran
        ([("POST", 409, None)], False),
        # sent again, and that refused (busy with the first, perhaps): asked
        # about again, never a refusal - here the first had run
        (
            [("POST", 0, None), ("GET", 404, None), ("POST", 429, None)]
            + [("GET", 200, _ended("accepted"))],
            True,
        ),
        ([("POST", 0, None), ("GET", 404, None), ("POST", 409, None), ("GET", 404, None)], None),
        # a gateway's error, its own failure, or a 2xx that is no record: it
        # may have taken the commit - asked about, never a refusal
        ([("POST", 504, None), ("GET", 200, _ended("accepted"))], True),
        (
            [("POST", 502, None), ("GET", 404, None), ("POST", 202, _RUNNING)]
            + [("GET", 200, _ended("refused"))],
            False,
        ),
        ([("POST", 500, None), ("GET", 0, None)], None),
        ([("POST", 202, {"what": "?"}), ("GET", 200, _ended("accepted"))], True),
        ([("POST", 200, {"accepted": "yes"}), ("GET", 0, None)], None),
        ([("POST", 200, {"accepted": True})], True),  # a participant of the first draft
        ([("POST", 0, None), ("GET", 0, None)], None),  # no outcome in time
        ([("POST", 202, _RUNNING), ("GET", 202, _RUNNING)], None),  # still running
    ],
)
def test_a_commits_outcome_is_asked_for_until_it_is_known(script, expected):
    """A commit is answered at once and run after: the coordinator asks for
    its outcome until it is known, or the timeout passes (None: not known, so
    its part stays in the plan). A commit that got no answer is asked about,
    and sent again only if the remote never had it."""
    from emhass.coordinator.remote import RemoteParticipant

    steps = list(script)
    seen = []

    def transport(method, url, headers, data):
        if url.endswith("/v1/describe"):
            return 200, (
                b'{"version": 1, "kinds": ["price_response"], "max_power_kw": 1.0, '
                b'"features": ["commit_status"]}'
            )
        want, status, body = steps.pop(0) if len(steps) > 1 else steps[0]
        assert method == want, (method, url, want)
        seen.append((method, url.rsplit("/v1/", 1)[1]))
        if status == 0:
            raise TimeoutError("no answer")
        return status, json.dumps(body or {"title": "x", "status": status}).encode()

    rp = RemoteParticipant(
        "r", "http://127.0.0.1:1", PlanWindow(30, 2, "x"), transport=transport, timeout=0.5
    )
    ok, why = rp.commit({"query_id": "q"}, np.zeros(2))
    assert ok is expected, (ok, why, seen)
    assert seen[0] == ("POST", "commit")
    assert [m for m, _ in seen].count("POST") <= 2  # never sent more than twice
    assert all(path in ("commit", "commit/q") for _, path in seen)


def test_a_participant_without_commit_status_is_never_asked_about_a_commit():
    """A participant of the first draft has no commit record: a commit it
    did not answer is not known (it may run), and is neither asked about nor
    sent again."""
    from emhass.coordinator.remote import RemoteParticipant

    seen = []

    def transport(method, url, headers, data):
        if url.endswith("/v1/describe"):
            return 200, b'{"version": 1, "kinds": ["price_response"], "max_power_kw": 1.0}'
        seen.append((method, url))
        raise TimeoutError("no answer")

    rp = RemoteParticipant("r", "http://127.0.0.1:1", PlanWindow(30, 2, "x"), transport=transport)
    ok, _ = rp.commit({"query_id": "q"}, np.zeros(2))
    assert ok is None
    assert len(seen) == 1


def test_a_commit_is_recorded_before_it_takes_the_slot():
    """From the moment it may run, a commit is asked about as running, never
    as unknown (404): the record is made before the slot is taken, and
    dropped again if the slot is busy (nothing ran)."""
    service = None
    seen = []

    def begin():
        seen.append(service.handle("GET", "/v1/commit/q1", {}, None))
        return "busy", None

    service = _service(lambda p, a: ("accepted", ""), begin=begin)
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[0] == 429
    assert seen[0][0] == 202
    assert seen[0][1]["state"] == "running"
    assert service.handle("GET", "/v1/commit/q1", {}, None)[0] == 404  # dropped


def test_a_call_past_its_deadline_never_sends(monkeypatch):
    """A call still connecting when its deadline passes (a slow name lookup,
    a slow connection) sends nothing when it connects later: a commit cannot
    arrive after the coordinator has given up on it."""
    import http.client
    import socket as sockets
    import time as clock

    from emhass.coordinator.remote import urllib_transport

    received = []

    class Count(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = _raw_server(Count)
    connect = sockets.create_connection

    def slow(*args, **kwargs):
        clock.sleep(0.6)  # past the 0.2 s deadline
        return connect(*args, **kwargs)

    monkeypatch.setattr(http.client.socket, "create_connection", slow)
    try:
        send = urllib_transport(0.2)
        with pytest.raises(TimeoutError):
            send("POST", f"http://127.0.0.1:{server.server_address[1]}/v1/commit", {}, b"{}")
        clock.sleep(1.0)  # the call has connected by now
        assert received == []
    finally:
        server.shutdown()


def test_a_horizon_is_answered_only_while_its_first_slot_is_current():
    """A session built for a horizon is not answered from once its first
    slot has passed: baseline, query and a new commit are refused (409),
    while a commit already made is still reported."""
    from emhass.coordinator.remote import WindowRefused

    now = {"start": _HORIZON["start"]}

    def current(window):
        if window.start != now["start"]:
            raise WindowRefused("the coordinator and this EMHASS must agree on the slot")

    service = ParticipantService(
        lambda: {"key": "fixed", "max_power_kw": 1.0},
        lambda window: _Fixed(),
        lambda p, a: ("accepted", ""),
        current=current,
    )
    body = json.dumps(_HORIZON).encode()
    query = json.dumps(
        {
            "version": SCHEMA_VERSION,
            "kind": "price_response",
            "horizon": _HORIZON,
            "price_draw": [0.1, 0.2],
            "rho": 0.0,
        }
    ).encode()
    assert service.handle("POST", "/v1/baseline", {"Query-Id": "q1"}, body)[0] == 200
    assert service.handle("POST", "/v1/baseline", {"Query-Id": "q2"}, body)[0] == 200
    assert service.handle("POST", "/v1/query", {"Query-Id": "q2"}, query)[0] == 200
    assert service.handle("POST", "/v1/commit", {}, _commit_body(qid="q1"))[0] == 202
    now["start"] = "2026-11-21T10:30:00+00:00"  # the next slot
    assert service.handle("POST", "/v1/baseline", {"Query-Id": "q3"}, body)[0] == 409
    assert service.handle("POST", "/v1/query", {"Query-Id": "q2"}, query)[0] == 409
    assert service.handle("POST", "/v1/commit", {}, _commit_body(qid="q2"))[0] == 409
    assert service.handle("POST", "/v1/commit", {}, _commit_body(qid="q1"))[0] in (200, 202)


def test_emhass_checks_a_horizon_against_its_own_current_slot(data_path):
    """EMHASS's check rounds its own clock as a run does: a horizon starting
    on the current slot passes, the one before is refused."""
    import time_machine as travel

    from emhass.coordinator.remote import WindowRefused

    params = _params(_conf(data_path), **GARAGE)
    check = participant_api.current_slot_check(params)
    with travel.travel(pd.Timestamp("2026-11-21T10:07:00Z").to_pydatetime(), tick=False):
        now = _now()
        check(PlanWindow(30, 48, now.isoformat()))
        with pytest.raises(WindowRefused, match="agree on the slot"):
            check(PlanWindow(30, 48, (now - pd.Timedelta(minutes=30)).isoformat()))


@pytest.mark.parametrize(
    "power",
    [
        "",
        '"max_power_kw": null, ',
        '"max_power_kw": Infinity, ',
        '"max_power_kw": true, ',
        '"max_power_kw": 18446744073709551616, ',  # numpy cannot test it as an integer
        '"max_power_kw": 1' + "0" * 400 + ", ",  # too large for a float
        '"max_power_kw": 1e9, ',  # absurd for a site
    ],
)
def test_a_description_without_a_finite_power_is_refused(power):
    """max_power_kw bounds the coordinator's meter: missing, null, infinite
    or not a number, the remote cannot be planned with (RemoteError, so the
    house is planned without it)."""
    from emhass.coordinator.remote import RemoteError, RemoteParticipant

    def transport(method, url, headers, data):
        return 200, ('{"version": 1, ' + power + '"kinds": ["price_response"]}').encode()

    with pytest.raises(RemoteError, match="max_power_kw"):
        RemoteParticipant("r", "http://r", PlanWindow(30, 2), transport=transport)


def test_the_description_is_built_once_per_service(data_path):
    """Every coordinator run asks for the description: it is built once for
    the service (its params do not change while it lives), not every time."""
    params = _params(_conf(data_path), **GARAGE)
    built = []

    async def build(*args, **kwargs):
        built.append(args[2])
        return mock.MagicMock(battery=False, loads=[0], key="garage", max_power_kw=7.0, onoff=True)

    with mock.patch.object(participant_api, "build_session", build):
        service = participant_api.make_service(_conf(data_path), params, "t", logger)
        first = service.handle("GET", "/v1/describe", {"Authorization": "Bearer t"}, None)
        again = service.handle("GET", "/v1/describe", {"Authorization": "Bearer t"}, None)
    assert first == again
    assert first[0] == 200
    assert len(built) == 1


@pytest.mark.parametrize(
    "field, value", [("private_cost", "NaN"), ("trajectory", "[0, Infinity, 0]")]
)
def test_an_answer_that_is_not_finite_makes_the_remote_unavailable(field, value):
    """A NaN cost or an infinite state would break the coordinator's LP for
    the whole house: such an answer is no plan, and the remote is planned
    without."""
    from emhass.coordinator.remote import RemoteParticipant, RemoteUnavailable

    body = {"plan_kw": "[0, 0]", "private_cost": "0", "trajectory": "[0, 0, 0]"}
    body[field] = value
    answer = (
        '{"version": 1, "status": "ok", ' + ", ".join(f'"{k}": {v}' for k, v in body.items()) + "}"
    ).encode()

    def transport(method, url, headers, data):
        if url.endswith("/v1/describe"):
            return 200, b'{"version": 1, "kinds": ["price_response"], "max_power_kw": 1.0}'
        return 200, answer

    rp = RemoteParticipant("r", "http://x", PlanWindow(30, 2), transport=transport)
    with pytest.raises(RemoteUnavailable, match="not a finite plan"):
        rp.respond(Query("price_response", np.ones(2), np.ones(2)))


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"is_electric_load": [False]}, "non-electric"),
        ({"set_deferrable_startup_penalty": [1.0]}, "startup_penalty"),
    ],
)
def test_an_emhass_declines_to_serve_what_the_coordinator_declines(data_path, change, reason):
    """An EMHASS serving its devices refuses (409, "declined" at the
    coordinator) what the coordinator would decline in its own house: its
    answers would not be what the coordinator can coordinate."""
    ec = _conf(data_path)
    params = _params(ec, **{**GARAGE, **change})
    with pytest.raises(WindowRefused, match=reason):
        asyncio.run(
            participant_api.build_session(
                ec, params, PlanWindow(30, 48), logger, get_data_from_file=True
            )
        )


# --------------------------------------------------------------------------
# Versioning: the handshake can grow without breaking either side
# --------------------------------------------------------------------------


def test_the_participant_says_its_version_and_features():
    """describe and every commit record carry the major version; describe
    lists what the participant serves beyond the first draft (features)."""
    from emhass.coordinator.interface import FEATURES

    service = _service(lambda p, a: ("accepted", ""))
    _, described = service.handle("GET", "/v1/describe", {}, None)
    assert described["version"] == SCHEMA_VERSION
    assert set(FEATURES) <= set(described["features"])
    assert "commit_status" in FEATURES
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[1]["version"] == SCHEMA_VERSION
    assert _until_final(service)[1]["version"] == SCHEMA_VERSION


def _scripted(commit_body=None, answer=None, describe=None):
    """A RemoteParticipant whose remote answers describe, a query and a commit
    as given (dicts, sent as JSON)."""
    from emhass.coordinator.remote import RemoteParticipant

    d = describe or {"version": 1, "kinds": ["price_response"], "max_power_kw": 1.0}

    def transport(method, url, headers, data):
        if url.endswith("/v1/describe"):
            return 200, json.dumps(d).encode()
        if "/v1/commit" in url:
            return 200, json.dumps(commit_body).encode()
        return 200, json.dumps(answer).encode()

    return RemoteParticipant(
        "r", "http://127.0.0.1:1", PlanWindow(30, 2, "x"), transport=transport, timeout=5.0
    )


def test_a_newer_participant_is_read_as_far_as_it_is_understood():
    """Within a major version the API only grows: a coordinator ignores fields
    and features it does not know, and treats a commit state it does not know
    as not known - at once, not after waiting for one it does know."""
    import time as clock

    newer = {
        "version": 1,
        "kinds": ["price_response", "some_future_kind"],
        "max_power_kw": 1.0,
        "features": ["commit_status", "some_future_feature"],
        "some_future_field": {"x": 1},
    }
    answer = {
        "version": 1,
        "plan_kw": [1.0, 0.0],
        "private_cost": 0.5,
        "trajectory": [0.0, 0.5, 0.5],
        "status": "ok",
        "some_future_field": [1, 2],
    }
    rp = _scripted(answer=answer, describe=newer)
    assert rp.features == {"commit_status", "some_future_feature"}
    assert rp.kinds == ("price_response",)
    assert rp.baseline().plan_kw.tolist() == [1.0, 0.0]
    record = {"version": 1, "commit_id": "q", "state": "superseded", "some_future_field": 1}
    t0 = clock.monotonic()
    ok, why = _scripted(commit_body=record).commit({"query_id": "q"}, np.zeros(2))
    assert ok is None
    assert "superseded" in why
    assert clock.monotonic() - t0 < 1.0


def test_another_major_version_is_never_misread():
    """A description, an answer or a commit record of another major version
    is not read as this one: the remote is left out, its answer is no plan,
    and a commit's outcome is not known."""
    from emhass.coordinator.remote import RemoteError, RemoteUnavailable

    with pytest.raises(RemoteError, match="version"):
        _scripted(describe={"version": 2, "kinds": ["price_response"], "max_power_kw": 1.0})
    answer = {"version": 2, "plan_kw": [1.0, 0.0], "private_cost": 0.0, "trajectory": [0, 0, 0]}
    with pytest.raises(RemoteUnavailable):
        _scripted(answer=answer).baseline()
    record = {"version": 2, "commit_id": "q", "state": "accepted", "accepted": True}
    ok, why = _scripted(commit_body=record).commit({"query_id": "q"}, np.zeros(2))
    assert ok is None
    assert "version" in why


def test_requests_are_closed_and_answers_open_to_new_fields():
    """The schemas' versioning rule: every path is below /v1/, info.version
    is the minor version of major 1; what a participant answers may gain
    fields (open), what it is asked may not without a feature (closed)."""
    base = root / "src/emhass/static/participant-api"
    api = json.loads((base / "participant-api.v1.json").read_text(encoding="utf-8"))
    assert all(path.startswith("/v1/") for path in api["paths"])
    major, minor, _ = api["info"]["version"].split("-")[0].split(".")
    assert major == str(SCHEMA_VERSION)
    assert int(minor) >= 1
    schemas = api["components"]["schemas"]
    for name in ("Description", "CommitResult"):
        assert schemas[name].get("additionalProperties", True) is not False, name
    for name in ("Commit", "Horizon"):
        assert schemas[name]["additionalProperties"] is False, name
    answer = json.loads((base / "device-answer.v1.json").read_text(encoding="utf-8"))
    query = json.loads((base / "device-query.v1.json").read_text(encoding="utf-8"))
    assert answer.get("additionalProperties", True) is not False
    assert query["additionalProperties"] is False
    assert schemas["CommitResult"]["properties"]["version"] == {"const": SCHEMA_VERSION}


# --------------------------------------------------------------------------
# A remote runs what it last took until a new plan replaces it (blind review)
# --------------------------------------------------------------------------


def _garage_service(ec, begin=None):
    params = _params(ec, **GARAGE)

    def build(window):
        return asyncio.run(
            participant_api.build_session(ec, params, window, logger, get_data_from_file=True)
        )

    def describe():
        return emhass_description(build(PlanWindow(30, 48)))

    return ParticipantService(describe, build, lambda p, a: ("accepted", ""), begin=begin)


def _balanced(res, ev):
    balance = res["P_PV"] + res["P_grid"] + res["P_batt"]
    used = res["P_Load"] + res["P_deferrable0"] + res["P_deferrable1"] + ev
    return np.allclose(balance, used, atol=1e-3)


def test_a_remote_that_refuses_this_run_is_held_to_the_plan_it_runs(data_path):
    """Run one commits the garage's EV. Run two, in the same slot, the
    garage is busy (429): it did not take the new plan, but Home Assistant
    still has the first, so the house is planned around what is left of it,
    never as if the EV were off."""
    ec = _conf(data_path)
    busy = {"on": False}
    service = _garage_service(ec, begin=lambda: ("busy", None) if busy["on"] else ("ok", None))
    server = serve(service)
    try:
        site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
        house = _house(_now())
        first = _coordinate(house, site)
        assert (first["fed_remote_status_garage"] == "committed").all()
        took = first["fed_remote_power_garage"].values
        busy["on"] = True
        second = _coordinate(house, site)
        status = second["fed_remote_status_garage"].iloc[0]
        assert status.startswith("refused"), status
        assert "held" in status, status
        assert np.allclose(second["fed_remote_power_garage"].values, took)
        assert _balanced(second, second["fed_remote_power_garage"])
    finally:
        server.shutdown()


def test_an_unreachable_remote_is_held_to_the_plan_it_was_last_committed_to(data_path):
    """The coordinator keeps what it committed each remote to: one it cannot
    reach next run is held to what is left of that plan."""
    ec = _conf(data_path)
    server = serve(_garage_service(ec))
    site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
    house = _house(_now())
    try:
        first = _coordinate(house, site)
        assert (first["fed_remote_status_garage"] == "committed").all()
        took = first["fed_remote_power_garage"].values
    finally:
        server.shutdown()
        server.server_close()
    second = _coordinate(house, site)
    status = second["fed_remote_status_garage"].iloc[0]
    assert status.startswith("unreachable"), status
    assert "held" in status, status
    assert np.allclose(second["fed_remote_power_garage"].values, took)
    assert _balanced(second, second["fed_remote_power_garage"])


def test_only_a_plan_that_starts_now_is_live():
    """The coordinator commits remotes only for a plan that starts at its
    current slot, as EMHASS rounds its clock: a backtest or another day's
    plan is not run."""
    import time_machine as travel

    from emhass.coordinator.backend import _starts_now

    rh = _confs()[0]
    opt = mock.MagicMock(retrieve_hass_conf=rh, time_step=0.5)
    with travel.travel(pd.Timestamp("2026-11-21T10:07:00Z").to_pydatetime(), tick=False):
        now = _now()
        assert _starts_now(opt, pd.DataFrame(index=pd.date_range(now, periods=4, freq="30min")))
        for other in (now + pd.Timedelta(days=1), now - pd.Timedelta(days=30)):
            frame = pd.DataFrame(index=pd.date_range(other, periods=4, freq="30min"))
            assert not _starts_now(opt, frame)


def test_a_plan_that_is_not_live_commits_no_remote(data_path, monkeypatch):
    """Planned with the remotes, but none is asked to run it."""
    from emhass.coordinator import backend

    monkeypatch.setattr(backend, "_starts_now", lambda opt, data_opt: False)
    ran = []
    service = _garage_service(_conf(data_path))
    service._commit = lambda p, a: (ran.append(1), ("accepted", ""))[1]
    server = serve(service)
    try:
        site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
        res = _coordinate(_house(_now()), site)
        assert res["fed_remote_status_garage"].iloc[0].startswith("planned without (not live")
        assert ran == []
        # not asked at all, and no power it was never asked to run is published
        assert "fed_remote_power_garage" not in res.columns
    finally:
        server.shutdown()


def test_a_commit_that_raises_is_not_known(data_path, monkeypatch):
    """Whatever fails while committing, the commit may have been sent: its
    remote is uncertain, its part kept, never planned around as refused."""
    from emhass.coordinator.remote import RemoteParticipant

    def raises(self, detail, plan_kw):
        raise RecursionError("deeply nested")

    monkeypatch.setattr(RemoteParticipant, "commit", raises)
    server = serve(_garage_service(_conf(data_path)))
    try:
        site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
        res = _coordinate(_house(_now()), site)
        assert res["fed_remote_status_garage"].iloc[0].startswith("uncertain")
        assert "fed_remote_power_garage" in res.columns
    finally:
        server.shutdown()


@pytest.mark.parametrize(
    "answer",
    [
        {"private_cost": 10**400},  # too large for a float
        {"plan_kw": [5.0, 0.0]},  # past its max_power_kw of 1 kW
        {"trajectory": [0.0, 1e12, 0.0]},
    ],
)
def test_an_answer_out_of_bounds_leaves_out_its_remote_not_the_house(answer):
    """An answer it cannot use makes that remote unavailable (or falls back to
    its last good answer); it never escapes to fail the whole plan."""
    from emhass.coordinator.remote import RemoteUnavailable

    body = {
        "version": 1,
        "plan_kw": [1.0, 0.0],
        "private_cost": 0.0,
        "trajectory": [0.0, 0.5, 0.5],
        "status": "ok",
        **answer,
    }
    rp = _scripted(answer=json.loads(json.dumps(body)))
    with pytest.raises(RemoteUnavailable):
        rp.baseline()


def test_a_description_it_cannot_read_is_a_remote_error():
    from emhass.coordinator.remote import RemoteError

    describe = {"version": 1, "kinds": ["price_response"], "max_power_kw": 1.0, "devices": 5}
    with pytest.raises(RemoteError, match="cannot read"):
        _scripted(describe=describe)


def test_no_proxy_from_the_environment_sees_a_token(monkeypatch):
    """HTTP_PROXY is not used by the participant API's client or by soc_now:
    a proxy would receive the bearer token, even for this machine."""
    from emhass.coordinator.remote import urllib_transport

    got = []

    class Echo(BaseHTTPRequestHandler):
        def do_GET(self):
            got.append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    server = _raw_server(Echo)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # nothing listens there
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    try:
        send = urllib_transport(5.0)
        url = f"http://127.0.0.1:{server.server_address[1]}/v1/describe"
        assert send("GET", url, {"Authorization": "Bearer t"}, None)[0] == 200
        assert got == ["Bearer t"]  # straight to the participant
    finally:
        server.shutdown()
    built = []
    build = urllib.request.build_opener

    def spy(*handlers):
        built.extend(handlers)
        return build(*handlers)

    conf = {
        "sensor_battery_state_of_charge": "sensor.soc",
        "hass_url": "http://ha",
        "long_lived_token": "ha-test-token",
    }
    with (
        mock.patch("urllib.request.build_opener", side_effect=spy),
        mock.patch("urllib.request.OpenerDirector.open", side_effect=OSError("no")),
    ):
        participant_api.soc_now(conf, logger)
    proxies = [h for h in built if isinstance(h, urllib.request.ProxyHandler)]
    assert proxies
    assert all(h.proxies == {} for h in proxies)


def test_a_commit_that_cannot_start_leaves_no_record_and_frees_the_slot(monkeypatch):
    """The host fails to take its slot, or no thread can be started: the
    commit never ran, so it is not recorded (it may be sent again) and the
    slot is not held."""

    def begin_fails():
        raise OSError("disk")

    service = _service(lambda p, a: ("accepted", ""), begin=begin_fails)
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[0] == 409  # nothing ran
    assert service.handle("GET", "/v1/commit/q1", {}, None)[0] == 404
    released = []
    service = _service(
        lambda p, a: ("accepted", ""), begin=lambda: ("ok", lambda: released.append(1))
    )

    def no_thread(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", no_thread)
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[0] == 409
    assert service.handle("GET", "/v1/commit/q1", {}, None)[0] == 404
    assert released == [1]


def test_a_commit_runs_in_a_thread_the_process_waits_for():
    """A worker that is stopped (a recycled web worker) finishes publishing
    before it exits: the commit's thread is not a daemon."""
    seen = []
    service = _service(
        lambda p, a: (seen.append(threading.current_thread().daemon), ("accepted", ""))[1]
    )
    service.handle("POST", "/v1/commit", {}, _commit_body())
    _until_final(service)
    assert seen == [False]


@pytest.mark.parametrize(
    "change",
    [{"kind": None}, {"price_draw": None}, {"rho": float("nan")}, {"rho": -1.0}],
)
def test_a_query_it_cannot_answer_is_a_bad_request(change):
    """A query with no kind, a price response with no price, a rho that is
    not a finite number of at least 0: 400, never the model's failure (503)."""
    service = _service(lambda p, a: ("accepted", ""))
    query = {
        "version": SCHEMA_VERSION,
        "kind": "price_response",
        "horizon": _HORIZON,
        "price_draw": [0.1, 0.2],
        "price_supply": [0.0, 0.0],
    }
    for k, v in change.items():
        if v is None:
            query.pop(k)
        else:
            query[k] = v
    body = json.dumps(query).encode()
    status, problem = service.handle("POST", "/v1/query", {"Query-Id": "x"}, body)
    assert status == 400, problem


# --------------------------------------------------------------------------
# What a remote runs between commits (second blind review)
# --------------------------------------------------------------------------


def _record(plan, start="2026-11-21T10:00:00+00:00", step=30.0, state="accepted"):
    return {
        "state": state,
        "horizon": {"step_minutes": step, "slots": len(plan), "start": start},
        "plan_kw": plan,
    }


def _at(start, slots=4):
    return PlanWindow(30.0, slots, start)


def test_a_stepping_remote_runs_what_is_left_of_its_plan_then_its_last_value():
    """A remote that steps through its committed plan (plan_steps) runs, a
    slot later, the rest of it; once it has ended, its last value, which Home
    Assistant keeps - never nothing."""
    from emhass.coordinator.backend import _carried

    rec = _record([7.0, 7.0, 0.0])
    assert _carried(rec, _at("2026-11-21T10:00:00+00:00"), True).tolist() == [7, 7, 0, 0]
    assert _carried(rec, _at("2026-11-21T10:30:00+00:00"), True).tolist() == [7, 0, 0, 0]
    rec = _record([0.0, 7.0])
    assert _carried(rec, _at("2026-11-21T12:00:00+00:00"), True).tolist() == [7, 7, 7, 7]
    # in another time zone, the same instant
    assert _carried(rec, _at("2026-11-21T11:30:00+01:00"), True).tolist() == [7, 7, 7, 7]


def test_a_remote_that_does_not_step_runs_what_its_commit_published():
    """Without plan_steps, Home Assistant keeps the value the commit published
    (its first slot), with no end."""
    from emhass.coordinator.backend import _carried

    rec = _record([7.0, 0.0, 0.0])
    for start in ("2026-11-21T10:30:00+00:00", "2026-11-22T10:00:00+00:00"):
        assert _carried(rec, _at(start), False).tolist() == [7, 7, 7, 7]


@pytest.mark.parametrize(
    "record",
    [
        _record([1.0], start=None),
        _record([1.0], step=float("nan")),
        {**_record([1.0]), "plan_kw": [float("nan")]},
        _record([1.0], state="refused"),  # nothing of it runs
        {"state": "accepted"},
        "garbage",
    ],
)
def test_a_record_it_cannot_use_holds_nothing_and_never_raises(record):
    from emhass.coordinator.backend import _carried

    assert _carried(record, _at("2026-11-21T10:30:00+00:00"), True, 10.0) is None


def test_a_record_of_other_slots_is_read_by_time():
    """A plan of other slots is read by time: finer slots averaged within
    each of this window's (the same energy), coarser ones looked up; before
    the plan, nothing of it; past it, its last value. A value past what the
    remote can draw or supply is clipped to it, not dropped."""
    from emhass.coordinator.backend import _carried

    rec = _record([2.0, -9.0, 1.0], step=15.0)
    assert _carried(rec, _at("2026-11-21T10:00:00+00:00"), True).tolist() == [-3.5, 1, 1, 1]
    rec = _record([4.0, 1.0], step=60.0)
    assert _carried(rec, _at("2026-11-21T10:30:00+00:00"), True).tolist() == [4, 1, 1, 1]
    rec = _record([7.0, 0.0])
    assert _carried(rec, _at("2026-11-21T09:30:00+00:00"), True).tolist() == [0, 7, 0, 0]
    rec = _record([1e300, 0.0])
    assert _carried(rec, _at("2026-11-21T10:00:00+00:00"), True, 10.0).tolist() == [10, 0, 0, 0]


def test_the_remotes_own_record_wins_over_the_coordinators():
    """A remote that answered says itself what it runs: with no plan running,
    nothing is held, whatever this coordinator last committed it to; one that
    did not answer is held to that, only if it is at the same url."""
    from emhass.coordinator.backend import _held_plan

    window = _at("2026-11-21T10:00:00+00:00")
    saved = {"garage": {**_record([7.0]), "url": "http://g", "steps": True, "max_power_kw": 8.0}}
    answered = mock.MagicMock(active_commit=None, features=frozenset({"plan_steps"}))
    answered.max_power_kw = 8.0
    assert _held_plan(answered, "garage", "http://g", window, saved) is None
    assert _held_plan(None, "garage", "http://g", window, saved).tolist() == [7.0] * 4
    assert _held_plan(None, "garage", "http://elsewhere", window, saved) is None


def test_a_remote_held_to_its_plan_is_counted_when_the_coordinator_declines(data_path, monkeypatch):
    """The garage is held to its last plan (unreachable), and the coordinator
    then cannot plan: EMHASS's default solver plans the house around the
    garage's power, never as if it were off."""
    from emhass.coordinator import backend

    ec = _conf(data_path)
    server = serve(_garage_service(ec))
    site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
    house = _house(_now())
    try:
        took = _coordinate(house, site)["fed_remote_power_garage"].values
    finally:
        server.shutdown()
        server.server_close()

    def fails(self, **kwargs):
        raise RuntimeError("the coordinator failed")

    monkeypatch.setattr(backend.DWCoordinator, "run", fails)
    res = _coordinate(house, site)
    assert (res["backend_used"] == "cvxpy").all()
    assert "held" in res["fed_remote_status_garage"].iloc[0]
    assert np.allclose(res["fed_remote_power_garage"].values, took)
    assert np.allclose(res["P_Load"].values, np.asarray(house[5]) + took)


def test_a_run_that_crosses_a_slot_boundary_is_still_live():
    """A run started just before a boundary (or a cron job on it, or two
    clocks a little apart) plans the slot next to the clock's: still live."""
    import time_machine as travel

    from emhass import utils
    from emhass.coordinator.backend import _starts_now

    rh = _confs()[0]
    opt = mock.MagicMock(retrieve_hass_conf=rh, time_step=0.5)
    step = pd.Timedelta(minutes=30)
    for method in ("nearest", "first", "last"):
        rh_m = {**rh, "method_ts_round": method}
        opt.retrieve_hass_conf = rh_m
        with travel.travel(pd.Timestamp("2026-11-21T10:14:20Z").to_pydatetime(), tick=False):
            planned = utils.get_forecast_start(
                pd.Timestamp.now(tz="UTC"), step, rh["time_zone"], method
            )
        with travel.travel(pd.Timestamp("2026-11-21T10:15:40Z").to_pydatetime(), tick=False):
            frame = pd.DataFrame(index=pd.date_range(planned, periods=4, freq="30min"))
            assert _starts_now(opt, frame), method
            stale = pd.DataFrame(index=pd.date_range(planned - 4 * step, periods=4, freq="30min"))
            assert not _starts_now(opt, stale), method


def test_a_null_rho_is_a_bad_request():
    service = _service(lambda p, a: ("accepted", ""))
    query = {
        "version": SCHEMA_VERSION,
        "kind": "price_response",
        "horizon": _HORIZON,
        "price_draw": [0.1, 0.2],
        "rho": None,
    }
    status, problem = service.handle("POST", "/v1/query", {}, json.dumps(query).encode())
    assert status == 400
    assert "rho" in problem["detail"]


class _StepperCase:
    """A committed plan of four 30-minute slots from 10:00, saved as the
    latest plan, and a stepper whose publishes are counted."""

    def __init__(self, data_path):
        from emhass.participant_api import PlanStepper

        self.ec = _conf(data_path)
        self.params = _params(self.ec, **GARAGE)
        self.res = pd.DataFrame(
            {"P_deferrable0": [7000.0, 7000.0, 0.0, 0.0]},
            index=pd.date_range("2026-11-21T10:00:00Z", periods=4, freq="30min"),
        )
        plan_store.record(data_path, plan_store.serialize(self.res), "2026-11-21T10:00:00Z", "1.0")
        self.published = []
        self.stepper = PlanStepper()
        self.gen = 1
        self.stepper._gen = 1
        self.stamp = plan_store.stamp(plan_store.read(data_path))

    def tick(self, at, begin=None):
        return self.stepper.tick(
            self.gen,
            self.stamp,
            self.ec,
            self.params,
            self.res,
            logger,
            begin,
            lambda *a: (self.published.append(at), ("accepted", ""))[1],
            pd.Timestamp(at),
        )


def test_a_committed_plan_is_published_again_at_each_slot(data_path):
    """After an accepted commit, its plan is published again at each slot
    (as publish-data does from the latest results), skipping a slot while a
    live optimization runs, until the plan has ended."""
    case = _StepperCase(data_path)
    assert case.tick("2026-11-21T10:30:01Z") == "published"
    assert case.published == ["2026-11-21T10:30:01Z"]
    assert case.tick("2026-11-21T11:00:01Z", begin=lambda: ("busy", None)) == "busy"  # again
    assert case.published == ["2026-11-21T10:30:01Z"]
    released = []
    out = case.tick("2026-11-21T11:30:01Z", begin=lambda: ("ok", lambda: released.append(1)))
    assert out == "published"
    assert released == [1]
    assert len(case.published) == 2
    assert case.tick("2026-11-21T12:00:01Z") == "stop"  # ended: Home Assistant keeps the last
    assert len(case.published) == 2
    assert not case.stepper.superseded


def test_stepping_stops_for_a_newer_commit_or_plan(data_path):
    """A newer commit replaces the plan stepped through; a newer plan saved
    (this EMHASS ran its own) stops it too."""
    case = _StepperCase(data_path)
    case.stepper._gen = 2  # a newer commit is followed
    assert case.tick("2026-11-21T10:30:01Z") == "stop"
    assert case.published == []
    # this EMHASS saved a plan of its own - starting in the same slot, too
    case = _StepperCase(data_path)
    plan_store.record(data_path, plan_store.serialize(case.res), "2026-11-21T10:10:00Z", "1.0")
    assert case.tick("2026-11-21T10:30:01Z") == "stop"
    assert case.published == []
    assert case.stepper.superseded


def test_emhass_says_it_steps_its_plans():
    from emhass.coordinator.interface import FEATURES

    service = _service(lambda p, a: ("accepted", ""))
    _, described = service.handle("GET", "/v1/describe", {}, None)
    assert "plan_steps" in FEATURES
    assert "plan_steps" in described["features"]


# --------------------------------------------------------------------------
# One record of what each remote runs, read by every fallback (third review)
# --------------------------------------------------------------------------


def test_a_reachable_remote_running_a_plan_is_counted_when_the_first_plan_fails(
    data_path, monkeypatch
):
    """The garage answers, and runs the plan of the run before; this run's
    first plan fails outright. EMHASS's default solver plans the house around
    what the garage runs, as it reports it."""
    from emhass.coordinator import backend

    server = serve(_garage_service(_conf(data_path)))
    site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
    house = _house(_now())
    try:
        took = _coordinate(house, site)["fed_remote_power_garage"].values

        def fails(self, **kwargs):
            raise RuntimeError("the coordinator failed")

        monkeypatch.setattr(backend.DWCoordinator, "run", fails)
        res = _coordinate(house, site)
    finally:
        server.shutdown()
    assert (res["backend_used"] == "cvxpy").all()
    assert np.allclose(res["fed_remote_power_garage"].values, took)
    assert np.allclose(res["P_Load"].values, np.asarray(house[5]) + took)


def test_an_early_decline_still_counts_what_the_remotes_run(data_path):
    """The coordinator declines before it reaches any remote (an export price
    above the import price): the default solver still plans around what this
    coordinator last committed them to."""
    server = serve(_garage_service(_conf(data_path)))
    site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
    house = _house(_now())
    try:
        took = _coordinate(house, site)["fed_remote_power_garage"].values
    finally:
        server.shutdown()
        server.server_close()
    rh, oc, pc, data, pv, load, buy, sell = house
    above = (rh, oc, pc, data, pv, load, buy, np.asarray(buy) + 0.5)  # sells above buying
    res = _coordinate(above, site)
    assert (res["backend_used"] == "cvxpy").all()
    assert "export price" in res["backend_fallback_reason"].iloc[0]
    assert np.allclose(res["P_Load"].values, np.asarray(load) + took)
    assert "held" in res["fed_remote_status_garage"].iloc[0]


def test_a_remote_without_plan_steps_is_held_to_what_was_committed(data_path, monkeypatch):
    """A remote of an earlier draft (no plan_steps) answers, but cannot say
    what it runs: it is held to what this coordinator committed it to, the
    value its commit published, never to nothing."""
    from emhass.coordinator import interface, remote

    monkeypatch.setattr(remote, "FEATURES", ("commit_status",))
    monkeypatch.setattr(interface, "FEATURES", ("commit_status",))
    busy = {"on": False}
    service = _garage_service(
        _conf(data_path), begin=lambda: ("busy", None) if busy["on"] else ("ok", None)
    )
    server = serve(service)
    site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
    house = _house(_now())
    try:
        took = _coordinate(house, site)["fed_remote_power_garage"].values
        busy["on"] = True
        res = _coordinate(house, site)
    finally:
        server.shutdown()
    assert "held" in res["fed_remote_status_garage"].iloc[0]
    assert np.allclose(res["fed_remote_power_garage"].values, took[0])  # its first slot, held


def test_a_partial_commit_is_followed_and_reported(data_path):
    """Published part way, a commit's plan is stepped through all the same
    (Home Assistant converges on it) and reported as the one it runs."""
    from emhass.coordinator.remote import CommitLog
    from emhass.participant_api import PlanStepper, _active_commit

    log = CommitLog()
    stepper = PlanStepper()
    log.begin("a", [1.0], _HORIZON)
    log.end("a", "accepted", "", {"plan_stamp": "s1"})
    stepper.following, stepper.stamp = "a", "s1"
    assert _active_commit(log, stepper)["commit_id"] == "a"
    log.begin("b", [2.0], _HORIZON)
    assert _active_commit(log, stepper)["commit_id"] == "a"  # b waits for the slot
    log.started("b")
    assert _active_commit(log, stepper)["state"] == "running"  # it may run
    log.end("b", "partial", "cut off", {"plan_stamp": "s1"})  # made over the same plan
    stepper.following = "b"  # it steps that one now
    assert _active_commit(log, stepper)["commit_id"] == "b"
    log.begin("c", [3.0], _HORIZON)
    log.end("c", "refused", "no")
    assert _active_commit(log, stepper)["commit_id"] == "b"  # a refusal changes nothing
    stepper.superseded = True  # a plan of its own since
    assert _active_commit(log, stepper) is None


def test_stepping_resumes_at_once_after_a_restart(data_path, monkeypatch):
    """After a restart the committed plan's current slot is published at once
    (not a slot late), from its saved copy - read back across a change of
    daylight saving time too."""
    import emhass.participant_api as pa
    from emhass.coordinator.remote import CommitLog

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    index = pd.date_range("2026-10-24T22:00:00Z", periods=96, freq="30min").tz_convert(
        "Europe/Paris"
    )  # across the end of summer time
    res = pd.DataFrame({"P_deferrable0": 1000.0}, index=index)
    path = pa.committed_plan_path(ec, "a")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(res.to_csv(index_label="timestamp"))
    plan_store.record(data_path, plan_store.serialize(res), "2026-10-24T22:00:01Z", "1.0")
    log = CommitLog(data_path / pa.COMMIT_LOG_FILE)
    log.begin("a", [1.0], _HORIZON)
    log.end("a", "accepted", "", {"plan_stamp": plan_store.stamp(plan_store.read(data_path))})
    monkeypatch.setattr(pa, "_commit_logs", {data_path / pa.COMMIT_LOG_FILE: log})
    published = threading.Event()
    stepper = pa.PlanStepper()
    monkeypatch.setattr(pa, "_publish_now", lambda *a: (published.set(), ("accepted", ""))[1])
    import time_machine as travel

    with travel.travel(pd.Timestamp("2026-10-25T09:05:00Z").to_pydatetime(), tick=True):
        pa._resume(ec, params, logger, stepper, None)
        assert published.wait(5)
    stepper.stop()


def test_a_resumed_plan_keeps_the_generated_at_of_its_kept_copy(data_path, monkeypatch):
    """A restart publishes the committed plan with the time it was kept at, not
    with the time of the restart."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    ec, stepper, _, log = _resume_case(data_path, monkeypatch, [("b", "running", {})])
    log._records["b"]["state"] = "partial"  # as a restart reads a running one back
    path = pa.committed_plan_path(ec, "b")
    os.utime(path, (1_700_000_000, 1_700_000_000))
    resumed: list = []

    def follow(cid, stamp, emhass_conf, params, res, *a, **k):
        resumed.append(res.attrs.get("generated_at"))
        return True

    monkeypatch.setattr(stepper, "follow", follow)
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert resumed == ["2023-11-14T22:13:20.000Z"]


def test_a_slot_that_is_busy_for_a_moment_is_published_when_it_is_free(data_path):
    """The stepper retries a busy slot within the slot, and a failure in one
    slot never ends stepping."""
    from emhass.participant_api import PlanStepper

    case = _StepperCase(data_path)
    stepper = PlanStepper()
    stepper.RETRY_S = 0.05
    tries = {"n": 0}
    done = threading.Event()

    def begin():
        tries["n"] += 1
        return ("busy", None) if tries["n"] < 3 else ("ok", None)

    def publish(*a):
        done.set()
        return "accepted", ""

    case.res.index = pd.date_range(
        pd.Timestamp.now(tz="UTC").floor("30min"), periods=4, freq="30min"
    )
    plan_store.record(data_path, plan_store.serialize(case.res), "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    stepper.follow(
        "a",
        stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        begin=begin,
        publish=publish,
        now_first=True,
    )
    assert done.wait(5)
    assert tries["n"] == 3
    stepper.stop()
    failing = PlanStepper()
    calls = []

    def boom(*a):
        calls.append(1)
        raise RuntimeError("Home Assistant is down")

    # its next slot begins in a moment: a publish that raised loses that
    # slot, never the plan, and the next slot is published
    soon = pd.Timestamp.now(tz="UTC") + pd.Timedelta(seconds=0.3)
    case.res.index = pd.date_range(soon - pd.Timedelta(minutes=30), periods=4, freq="30min")
    try:
        failing.follow(
            "a", stamp, case.ec, case.params, case.res, logger, publish=boom, now_first=True
        )
        for _ in range(250):
            if len(calls) >= 2:
                break
            threading.Event().wait(0.02)
        assert calls == [1, 1]  # the slot that raised, then the next
        assert failing._gen == 1  # still stepping
    finally:
        failing.stop()
        assert failing.join(10.0)


def test_a_commit_waits_briefly_for_a_slot_the_stepper_holds(data_path, monkeypatch):
    """The stepper holds the live-optimization slot a moment at each slot
    boundary: a commit then waits for it, rather than being refused."""
    monkeypatch.setattr(
        web_server, "emhass_conf", {**web_server.emhass_conf, "data_path": data_path}
    )
    holder = open(web_server._live_optim_slot(), "a+")
    assert utils.try_lock_file(holder)
    threading.Timer(0.5, lambda: (utils.unlock_file(holder), holder.close())).start()
    taken, release = web_server._take_live_optim_slot()
    assert taken == "ok"
    release()


def test_a_stale_fallback_is_never_planned_around(data_path):
    """The coordinator's record of what its remotes run is reset on every
    run, even one it declines at once: an Optimization used again never plans
    around remotes of an earlier run."""
    from emhass import optimization

    opt = mock.MagicMock()
    opt.optim_conf = {"optimization_backend": "dantzig_wolfe", "number_of_inverters": 2}
    opt.plant_conf = {"number_of_inverters": 2, "inverter_ac_output_max": [1, 1]}
    opt.fed_running = {"garage": np.ones(2)}
    opt.fed_site_remotes = ["garage"]
    res, reason = optimization._coordinated_plan(opt)
    assert res is None
    assert reason
    assert opt.fed_running == {}
    assert optimization._remotes_running_w(opt) is None


# --------------------------------------------------------------------------
# Fourth blind review
# --------------------------------------------------------------------------


def test_a_config_the_coordinator_cannot_plan_still_counts_what_remotes_run(tmp_path):
    """Declined before the coordinator runs at all (here, two inverters): the
    default solver still plans around what the remotes it last committed run."""
    from emhass import optimization
    from emhass.coordinator import backend

    index = pd.date_range("2026-11-21T10:00:00Z", periods=4, freq="30min")
    record = {
        "state": "committed",
        "url": "http://garage:5000/participant",
        "steps": True,
        "max_power_kw": 8.0,
        "horizon": {"step_minutes": 30.0, "slots": 4, "start": index[0].isoformat()},
        "plan_kw": [7.0, 7.0, 0.0, 0.0],
    }
    (tmp_path / "coordinator_remote_commits.json").write_text(json.dumps({"garage": record}))
    opt = mock.MagicMock(time_step=0.5, emhass_conf={"data_path": tmp_path})
    opt.optim_conf = {
        "optimization_backend": "dantzig_wolfe",
        "site": [{"id": "garage", "parent": "grid", "solver": {"url": record["url"]}}],
    }
    opt.plant_conf = {"number_of_inverters": 2, "inverter_ac_output_max": [1, 1]}
    res, reason = optimization._coordinated_plan(opt, data_opt=pd.DataFrame(index=index))
    assert res is None
    assert reason
    assert optimization._remotes_running_w(opt).tolist() == [7000.0, 7000.0, 0.0, 0.0]
    assert backend.fallback_columns(opt)["fed_remote_status_garage"].endswith("held)")


def test_a_plan_of_its_own_ends_the_commit_it_reports_at_once(data_path):
    """Once this EMHASS saves a plan of its own, it reports no commit as the
    one it runs - even after the committed plan has ended and nothing steps."""
    from emhass.coordinator.remote import CommitLog
    from emhass.participant_api import PlanStepper, _active_commit

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    log, stepper = CommitLog(), PlanStepper()
    log.begin("a", [1.0], _HORIZON)
    log.end("a", "accepted", "", {"plan_stamp": stamp})
    stepper.following, stepper.stamp = "a", stamp
    assert _active_commit(log, stepper, data_path)["commit_id"] == "a"
    plan_store.record(data_path, [], "2026-11-21T10:20:00Z", "1.0")  # its own run
    assert _active_commit(log, stepper, data_path) is None
    assert stepper.superseded


def test_a_step_checks_again_once_it_has_the_slot(data_path):
    """A live optimization it waited for saved a plan of this EMHASS's own:
    the step does not publish the committed plan over it."""
    case = _StepperCase(data_path)

    def begin():  # the slot comes free once the live run has saved its plan
        plan_store.record(data_path, [], "2026-11-21T10:31:00Z", "1.0")
        return "ok", None

    assert case.tick("2026-11-21T10:30:01Z", begin=begin) == "stop"
    assert case.published == []
    assert case.stepper.superseded


def test_a_step_not_published_is_tried_again_in_the_slot(data_path):
    case = _StepperCase(data_path)
    out = case.stepper.tick(
        case.gen,
        case.stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        None,
        lambda *a: ("refused", "Home Assistant is not answering"),
        pd.Timestamp("2026-11-21T10:30:01Z"),
    )
    assert out == "busy"


def test_a_restart_resumes_only_the_plan_of_the_commit_it_names(data_path, monkeypatch):
    """The plan kept for resuming names its commit: one of another commit (a
    restart part way through keeping it) is never stepped."""
    import emhass.participant_api as pa
    from emhass.coordinator.remote import CommitLog

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=4, freq="30min"))
    path = pa.committed_plan_path(ec, "older")  # kept for another commit than the last
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(res.to_csv(index_label="timestamp"))
    log = CommitLog()
    log.begin("newer", [1.0], _HORIZON)
    log.end("newer", "accepted", "", {})
    monkeypatch.setattr(pa, "_commit_logs", {data_path / pa.COMMIT_LOG_FILE: log})
    stepper = pa.PlanStepper()
    followed = []
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: followed.append(1))
    pa._resume(ec, params, logger, stepper, None)
    assert followed == []


def test_a_commit_that_raises_while_publishing_is_followed_as_partial(data_path, monkeypatch):
    """Publishing raised part way: Home Assistant may hold part of the plan,
    so it is recorded partial and stepped through all the same."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)

    async def raises(*a, **k):
        raise RuntimeError("Home Assistant went away")

    monkeypatch.setattr(pa, "publish_commit", raises)
    followed = []
    stepper = pa.plan_stepper(ec)
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: followed.append(a[0]))
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, params, TOKEN, logger)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert out[0] == "partial"
    assert followed == ["c1"]
    assert pa.committed_plan_path(ec, "c1").exists()


def test_the_participant_service_starts_with_the_web_server(data_path, monkeypatch):
    """At start-up the participant API's service is built (so a committed plan
    is stepped again at once after a restart), not only on the first request."""
    params = _params(_conf(data_path), **GARAGE)
    built = []

    async def read(conf):
        return params

    monkeypatch.setattr(participant_api, "read_params", read)
    monkeypatch.setattr(participant_api, "make_service", lambda *a, **k: built.append(1) or "svc")
    resumed = []
    monkeypatch.setattr(participant_api, "resume_steps", lambda *a, **k: resumed.append(1))
    monkeypatch.setattr(web_server, "_participant_service", None)
    monkeypatch.setitem(web_server.params_secrets, "participant_token", TOKEN)
    assert asyncio.run(web_server._participant_service_for_params()) == "svc"
    assert asyncio.run(web_server._participant_service_for_params()) == "svc"
    assert built == [1]  # once per params and token
    assert resumed == [1]  # and then: stepping resumed if it had stopped


def test_what_a_stepping_remote_reports_corrects_the_saved_record(tmp_path):
    """A remote that steps its plans and reports none running is no longer
    held to the plan this coordinator last committed it to, the next time it
    cannot be reached."""
    from emhass.coordinator import backend

    opt = mock.MagicMock(fed_dry_run=False)
    saved = {"garage": {**_record([7.0]), "url": "http://g", "steps": True, "max_power_kw": 8.0}}
    running = {"garage": np.full(4, 7.0)}
    rp = mock.MagicMock(key="garage", url="http://g", active_commit=None, max_power_kw=8.0)
    rp.features = frozenset({"plan_steps"})
    backend._heard(opt, running, saved, rp, _at("2026-11-21T10:00:00+00:00"))
    assert running == {}
    assert saved == {}
    stored = json.loads((tmp_path / "coordinator_remote_commits.json").read_text())
    assert stored == {}


# --------------------------------------------------------------------------
# Fifth blind review: which commit the stepper follows, explicitly
# --------------------------------------------------------------------------


def _resume_case(data_path, monkeypatch, records):
    """A participant restarting with these commit records (id, state, fields),
    each with its plan kept; returns (stepper, followed, log)."""
    import emhass.participant_api as pa
    from emhass.coordinator.remote import CommitLog

    ec = _conf(data_path)
    log = CommitLog(data_path / pa.COMMIT_LOG_FILE)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=4, freq="30min"))
    for cid, state, fields in records:
        log.begin(cid, [1.0], _HORIZON)
        if state != "running":
            log.end(cid, state, "", fields)
        path = pa.committed_plan_path(ec, cid)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(res.to_csv(index_label="timestamp"))
    monkeypatch.setattr(pa, "_commit_logs", {data_path / pa.COMMIT_LOG_FILE: log})
    stepper = pa.PlanStepper()
    followed = []

    # a follow that started (it returns whether it steps the plan now)
    def follow(*a, **k):  # started, and its first slot published
        followed.append(a[:2])
        if k.get("on_published"):
            k["on_published"]()
        return True

    monkeypatch.setattr(stepper, "follow", follow)
    return ec, stepper, followed, log


def test_a_commit_cut_off_by_a_restart_keeps_the_stamp_it_was_resumed_with(data_path, monkeypatch):
    """Resumed once (no stamp: it was cut off while publishing), it keeps the
    stamp it resumed with: after this EMHASS saves a plan of its own, a later
    resume never steps it over that plan."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    s2 = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(data_path, monkeypatch, [("b", "running", {})])
    log._records["b"]["state"] = "partial"  # as a restart reads a running one back
    params = _params(ec, **GARAGE)
    pa._resume(ec, params, logger, stepper, None)
    assert followed == [("b", s2)]
    assert log.get("b")["plan_stamp"] == s2
    plan_store.record(data_path, [], "2026-11-21T10:20:00Z", "1.0")  # its own run
    stepper.resumed = None  # a second restart (or new params)
    pa._resume(ec, params, logger, stepper, None)
    assert followed == [("b", s2)]
    assert stepper.superseded
    assert pa._active_commit(log, stepper, data_path) is None


def test_a_refused_commit_leaves_the_running_plan_to_resume(data_path, monkeypatch):
    """A refused commit keeps its plan under its own name: after a restart,
    the plan that runs (the accepted one before it) is the one resumed."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(
        data_path,
        monkeypatch,
        [("a", "accepted", {"plan_stamp": stamp}), ("b", "refused", {})],
    )
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert followed == [("a", stamp)]


def test_a_first_commit_on_a_new_participant_is_reported_while_stepped(data_path, monkeypatch):
    """No plan saved before (a stamp of None) is a stamp all the same: the
    partial first commit it steps is reported as the one it runs."""
    from emhass.coordinator.remote import CommitLog
    from emhass.participant_api import PlanStepper, _active_commit

    monkeypatch.setattr(plan_store, "_cache", None)  # a new participant: nothing saved

    log, stepper = CommitLog(), PlanStepper()
    log.begin("first", [1.0], _HORIZON)
    log.end("first", "partial", "cut off", {"plan_stamp": None})
    stepper.following, stepper.stamp = "first", None
    assert plan_store.read(data_path) is None
    assert _active_commit(log, stepper, data_path)["commit_id"] == "first"


@pytest.mark.parametrize(
    "change",
    [
        lambda p: p["optim_conf"].pop("participant_api"),
        lambda p: p["retrieve_hass_conf"].__setitem__("continual_publish", True),
    ],
    ids=["switched-off", "continual-publish"],
)
def test_stepping_follows_its_params(data_path, monkeypatch, change):
    """The participant API switched off changes nothing: a plan committed
    runs on whether or not it answers. continual_publish turned on (its loop
    publishes this EMHASS's own plan) ends it, for good."""
    import emhass.participant_api as pa

    case = _StepperCase(data_path)
    now = copy.deepcopy(case.params)
    change(now)
    monkeypatch.setattr(pa, "_current_params", lambda conf, fallback: now)
    out = case.tick("2026-11-21T10:30:01Z")
    if "participant_api" in now["optim_conf"]:  # continual_publish
        assert out == "stop"
        assert case.stepper.superseded
        assert case.published == []
    else:  # switched off: stepped all the same, under the prefix it was committed with
        assert out == "published"
        assert not case.stepper.superseded


def test_a_new_prefix_is_used_at_the_next_step(data_path, monkeypatch):
    import emhass.participant_api as pa

    case = _StepperCase(data_path)
    now = copy.deepcopy(case.params)
    now["optim_conf"]["participant_api"]["publish_prefix"] = "garage2_"
    monkeypatch.setattr(pa, "_current_params", lambda conf, fallback: now)
    used = []
    out = case.stepper.tick(
        case.gen,
        case.stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        None,
        lambda conf, params, *a: (used.append(params), ("accepted", ""))[1],
        pd.Timestamp("2026-11-21T10:30:01Z"),
    )
    assert out == "published"
    assert used[0]["optim_conf"]["participant_api"]["publish_prefix"] == "garage2_"


def test_a_commit_id_never_names_a_path(data_path):
    from emhass.participant_api import COMMITTED_PLANS, committed_plan_path

    ec = _conf(data_path)
    for cid in ("../../etc/passwd", "a/b", "q1"):
        path = committed_plan_path(ec, cid)
        assert path.parent == data_path / COMMITTED_PLANS
        assert "/" not in path.name


def test_a_dry_run_writes_no_record_of_what_remotes_run(tmp_path):
    from emhass.coordinator import backend

    opt = mock.MagicMock(fed_dry_run=True)
    saved = {"garage": {**_record([7.0]), "url": "http://g", "steps": True, "max_power_kw": 8.0}}
    rp = mock.MagicMock(key="garage", url="http://g", active_commit=None, max_power_kw=8.0)
    rp.features = frozenset({"plan_steps"})
    backend._heard(opt, {}, saved, rp, _at("2026-11-21T10:00:00+00:00"))
    assert not (tmp_path / "coordinator_remote_commits.json").exists()


# --------------------------------------------------------------------------
# Sixth blind review
# --------------------------------------------------------------------------


def test_the_commit_that_may_run_is_never_pruned(tmp_path):
    """The latest commit that may run (accepted, partial or publishing)
    outlives the log's keeping time and size - and a restart: its plan may
    run however long the coordinator is away. A full log refuses a new commit
    rather than evict one a coordinator may still ask about."""
    from emhass.coordinator.remote import CommitLog, CommitNotRecorded

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path, keep_s=3600.0, max_entries=2)
    log.begin("old", [1.0], _HORIZON)
    log.end("old", "accepted", "")
    log._records["old"]["received_ts"] -= 7200  # past its keeping time
    log.begin("b", [1.0], _HORIZON)
    log.end("b", "refused", "no")
    with pytest.raises(CommitNotRecorded, match="are kept"):
        log.begin("c", [1.0], _HORIZON)  # b is within its window: kept
    assert log.get("old") is not None
    assert log.get("b") is not None
    assert len(log.records()) == 2
    again = CommitLog(path, keep_s=3600.0, max_entries=2)  # a restart
    assert again.get("old") is not None
    assert again.latest(running=True)["commit_id"] == "old"


def test_a_commit_carries_its_stamp_before_it_publishes(data_path, monkeypatch):
    """Cut off while publishing, its record already names the plan it was
    made over."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    seen = []

    async def publishing(*a, **k):
        seen.append(log.get("c1").get("plan_stamp"))
        return "refused", "no"

    monkeypatch.setattr(pa, "publish_commit", publishing)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, params, TOKEN, logger)
    log = service.log
    log.begin("c1", [1.0], _HORIZON)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert seen == [stamp]


def test_a_partial_commit_is_stepped_at_once(data_path, monkeypatch):
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)

    async def partial(*a, **k):
        return "partial", "cut off"

    monkeypatch.setattr(pa, "publish_commit", partial)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    stepper = pa.plan_stepper(ec)
    calls = []
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: calls.append(k.get("now_first")))
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert calls == [True]


def test_a_commit_this_emhass_cannot_take_is_refused_not_unavailable(data_path, monkeypatch):
    """Without its token, a commit is refused (409: nothing ran), never 503,
    which a coordinator reads as "it may have run"; other calls stay 503."""
    params = _params(_conf(data_path), **GARAGE)
    monkeypatch.setattr(
        web_server, "emhass_conf", {**web_server.emhass_conf, "data_path": data_path}
    )
    monkeypatch.delitem(web_server.params_secrets, "participant_token", raising=False)

    async def post(op):
        (data_path / "params.json").write_bytes(state_files.params_content(None, params))
        client = web_server.app.test_client()
        if op == "commit":
            r = await client.post("/participant/v1/commit", data=b"{}")
        else:
            r = await client.get("/participant/v1/describe")
        return r.status_code

    assert asyncio.run(post("commit")) == 409
    assert asyncio.run(post("describe")) == 503


def test_a_dry_run_of_another_day_asks_no_remote(data_path, monkeypatch):
    """A dry run counts as live only when its plan starts now: one of another
    day plans the remotes as held, and asks them nothing."""
    from emhass.coordinator import backend

    monkeypatch.setattr(backend, "_starts_now", lambda opt, data_opt: False)
    asked = []
    service = _garage_service(_conf(data_path))
    describe = service._describe
    service._describe = lambda: (asked.append(1), describe())[1]
    server = serve(service)
    try:
        site = [{"id": "garage", "parent": "grid", "solver": {"url": server.url}}]
        res = _coordinate(_house(_now()), site, dry_run=True)
        assert res["fed_remote_status_garage"].iloc[0].startswith("planned without (not live")
        assert asked == []
    finally:
        server.shutdown()


def test_a_resume_at_start_up_that_fails_never_stops_serving(monkeypatch):
    async def fails():
        raise RuntimeError("a thread could not be started")

    monkeypatch.setattr(web_server, "_participant_service_for_params", fails)
    monkeypatch.setattr(web_server, "initialize", mock.AsyncMock())
    monkeypatch.setattr(web_server, "_configure_api_auth", mock.AsyncMock())
    asyncio.run(web_server.before_serving())  # does not raise


# --------------------------------------------------------------------------
# Seventh blind review
# --------------------------------------------------------------------------


def test_continual_publish_ends_a_plan_for_good(data_path, monkeypatch):
    """Turned on, continual_publish ends the plan stepped; turned off again,
    or after a restart, that old plan is never run again."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(
        data_path, monkeypatch, [("a", "accepted", {"plan_stamp": stamp})]
    )
    params = _params(ec, **GARAGE)
    on = copy.deepcopy(params)
    on["retrieve_hass_conf"]["continual_publish"] = True
    pa._resume(ec, on, logger, stepper, None)
    assert followed == []
    assert log.get("a")["superseded"] is True
    assert pa._active_commit(log, stepper, data_path) is None
    stepper2 = pa.PlanStepper()  # a restart, with it off again
    monkeypatch.setattr(stepper2, "follow", lambda *a, **k: followed.append(a[:2]))
    pa._resume(ec, params, logger, stepper2, None)
    assert followed == []


def test_a_plan_that_ended_while_down_is_published_once_at_its_last_value(data_path):
    """Down over the plan's end: back up, its last value is published once
    (Home Assistant was left on a value from its middle), then it stops."""
    case = _StepperCase(data_path)
    out = case.stepper.tick(
        case.gen,
        case.stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        None,
        lambda *a: (case.published.append("last"), ("accepted", ""))[1],
        pd.Timestamp("2026-11-21T14:00:01Z"),
        True,
    )
    assert out == "stop"
    assert case.published == ["last"]
    assert case.tick("2026-11-21T14:30:01Z") == "stop"
    assert case.published == ["last"]


def test_a_remote_that_does_not_step_is_held_from_its_commit_on():
    """Without plan_steps, held to the value its commit published - from the
    commit's slot on, never before it."""
    from emhass.coordinator.backend import _carried

    rec = _record([5.0, 0.0])
    assert _carried(rec, _at("2026-11-21T09:30:00+00:00"), False).tolist() == [0, 5, 5, 5]
    assert _carried(rec, _at("2026-10-01T10:00:00+00:00"), False) is None
    assert _carried(rec, _at("2026-11-22T10:00:00+00:00"), False).tolist() == [5, 5, 5, 5]


def test_an_accepted_commit_names_its_own_plan_as_soon_as_it_is_saved(data_path, monkeypatch):
    """Its plan saved, its record names that plan at once: a crash before the
    commit is recorded as accepted resumes it rather than taking it for a
    plan of this EMHASS's own."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)
    seen = {}

    async def publishing(conf, params, res, logger, on_recorded=None, **k):
        plan_store.record(data_path, [], "2026-11-21T10:05:00Z", "1.0")
        on_recorded(plan_store.stamp(plan_store.read(data_path)))
        seen["stamp"] = log.get("c1").get("plan_stamp")
        return "accepted", ""

    monkeypatch.setattr(pa, "publish_commit", publishing)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    log = service.log
    log.begin("c1", [1.0], _HORIZON)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert seen["stamp"] == plan_store.stamp(plan_store.read(data_path))
    # the stamp followed is the one recorded as it was saved, not one read later
    plan_store.record(data_path, [], "2026-11-21T10:06:00Z", "1.0")
    assert out[2]["plan_stamp"] == seen["stamp"]


# --------------------------------------------------------------------------
# Eighth blind review
# --------------------------------------------------------------------------


def test_a_plan_is_published_under_its_commits_prefix_with_the_api_off(data_path, monkeypatch):
    """Switched off since the commit, the participant API's prefix is gone
    from the params: the plan is still published under the commit's, never
    over this EMHASS's own (unprefixed) entities."""
    import emhass.participant_api as pa

    case = _StepperCase(data_path)
    now = copy.deepcopy(case.params)
    now["optim_conf"].pop("participant_api")
    monkeypatch.setattr(pa, "_current_params", lambda conf, fallback: now)
    used = []
    out = case.stepper.tick(
        case.gen,
        case.stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        None,
        lambda conf, params, *a: (used.append(params), ("accepted", ""))[1],
        pd.Timestamp("2026-11-21T10:30:01Z"),
    )
    assert out == "published"
    assert used[0]["optim_conf"]["participant_api"]["publish_prefix"] == "garage_"


def test_a_resume_with_the_api_off_publishes_under_the_commits_prefix(data_path, monkeypatch):
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    conf = {"publish_prefix": "garage_", "key": "garage"}
    ec, stepper, followed, log = _resume_case(
        data_path,
        monkeypatch,
        [("a", "accepted", {"plan_stamp": stamp, "participant_api": conf})],
    )
    params = _params(ec, **GARAGE)
    params["optim_conf"].pop("participant_api")  # switched off
    resumed = []
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: resumed.append(a[3]))
    pa._resume(ec, params, logger, stepper, None)
    assert resumed
    assert resumed[0]["optim_conf"]["participant_api"]["publish_prefix"] == "garage_"


def test_web_server_start_up_resumes_stepping_even_with_the_api_off(data_path, monkeypatch):
    params = _params(_conf(data_path))  # no participant_api
    resumed = []

    async def read(conf):
        return params

    monkeypatch.setattr(participant_api, "read_params", read)
    monkeypatch.setattr(participant_api, "resume_steps", lambda *a, **k: resumed.append(a[1]))
    monkeypatch.setattr(web_server, "initialize", mock.AsyncMock())
    monkeypatch.setattr(web_server, "_configure_api_auth", mock.AsyncMock())
    asyncio.run(web_server.before_serving())
    assert resumed == [params]


def test_a_commit_cut_off_before_its_plan_was_kept_leaves_the_one_that_ran(data_path, monkeypatch):
    """Restarted between taking a commit and keeping its plan: nothing of it
    was published (that comes after), so it is refused, and the commit
    before it - which runs - is the one resumed."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(
        data_path, monkeypatch, [("a", "accepted", {"plan_stamp": stamp})]
    )
    log.begin("x", [1.0], _HORIZON)
    log._records["x"]["state"] = "partial"  # as a restart reads a running one back
    assert not pa.committed_plan_path(ec, "x").exists()
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert followed == [("a", stamp)]
    assert log.get("x")["state"] == "refused"


def test_a_resume_yields_to_a_commit_followed_meanwhile(data_path, monkeypatch):
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(
        data_path, monkeypatch, [("a", "accepted", {"plan_stamp": stamp})]
    )
    real_read = pd.read_csv

    def read_while_a_commit_lands(*a, **k):
        stepper._gen += 1  # a newer commit is followed while the plan is read
        return real_read(*a, **k)

    monkeypatch.setattr(pa.pd, "read_csv", read_while_a_commit_lands)
    asked = []
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: asked.append(k.get("expect_gen")))
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    # it asks to follow only as of the generation it began with, which the
    # commit has moved past: follow() then starts nothing (tested on its own)
    assert asked == [0]
    assert stepper.generation() == 1


def test_the_participant_service_is_built_once_however_many_ask(data_path, monkeypatch):
    params = _params(_conf(data_path), **GARAGE)
    built = []

    async def read(conf):
        return params

    def build(*a, **k):
        built.append(1)
        threading.Event().wait(0.2)  # slow enough for every request to ask
        return "svc"

    monkeypatch.setattr(participant_api, "read_params", read)
    monkeypatch.setattr(participant_api, "make_service", build)
    monkeypatch.setattr(participant_api, "resume_steps", lambda *a, **k: None)
    monkeypatch.setattr(web_server, "_participant_service", None)
    monkeypatch.setitem(web_server.params_secrets, "participant_token", TOKEN)

    async def many():
        return await asyncio.gather(
            *(web_server._participant_service_for_params() for _ in range(5))
        )

    assert asyncio.run(many()) == ["svc"] * 5
    assert built == [1]


# --------------------------------------------------------------------------
# Ninth blind review
# --------------------------------------------------------------------------


def test_an_end_seen_while_the_api_is_off_is_recorded(data_path, monkeypatch):
    """Resumed with the participant API off (no service built), the stepper
    still records an end it sees: a later restart never revives the plan."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(
        data_path, monkeypatch, [("a", "accepted", {"plan_stamp": stamp})]
    )
    params = _params(ec, **GARAGE)
    pa._resume(ec, params, logger, stepper, None)  # no make_service: the API is off
    assert stepper.log is log
    stepper.following, stepper._gen = "a", 1
    stepper._end(1)  # e.g. continual_publish seen by a step
    assert log.get("a")["superseded"] is True
    again = pa.PlanStepper()
    revived = []
    monkeypatch.setattr(again, "follow", lambda *a, **k: revived.append(1))
    pa._resume(ec, params, logger, again, None)
    assert revived == []


def test_a_commit_whose_plan_cannot_be_kept_is_refused_unpublished(data_path, monkeypatch):
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)
    published = []

    async def publishing(*a, **k):
        published.append(1)
        return "accepted", ""

    async def disk_full(*a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(pa, "publish_commit", publishing)
    monkeypatch.setattr(pa.utils, "replace_file", disk_full)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    service.log.begin("c1", [1.0], _HORIZON)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert out[0] == "refused"
    assert "nothing was published" in out[1]
    assert published == []
    assert "OSError" in out[1]  # no local error text sent
    assert "No space" not in out[1]


def test_a_resume_never_overtakes_a_commit_followed_meanwhile(data_path):
    from emhass.participant_api import PlanStepper

    case = _StepperCase(data_path)
    stepper = PlanStepper()
    gen = stepper.generation()
    stepper.follow("b", case.stamp, case.ec, case.params, case.res, logger)  # a commit lands
    stepper.follow(
        "a", case.stamp, case.ec, case.params, case.res, logger, expect_gen=gen
    )  # the resume, too late
    assert stepper.following == "b"
    stepper.stop()


def test_a_plan_store_it_cannot_read_now_is_tried_again_not_taken_as_replaced(
    data_path, monkeypatch
):
    case = _StepperCase(data_path)
    monkeypatch.setattr(plan_store, "read", lambda path: None)  # the file is there, unreadable
    assert case.tick("2026-11-21T10:30:01Z") == "busy"
    assert not case.stepper.superseded
    assert case.published == []


def test_no_plan_is_stepped_without_a_prefix(data_path, monkeypatch):
    """The API switched off and the commit's prefix not known (a record from
    before it was kept): nothing is published over this EMHASS's own
    entities."""
    import emhass.participant_api as pa

    case = _StepperCase(data_path)
    now = copy.deepcopy(case.params)
    now["optim_conf"].pop("participant_api")
    committed = copy.deepcopy(now)  # no prefix known either
    monkeypatch.setattr(pa, "_current_params", lambda conf, fallback: now)
    out = case.stepper.tick(
        case.gen,
        case.stamp,
        case.ec,
        committed,
        case.res,
        logger,
        None,
        lambda *a: (case.published.append(1), ("accepted", ""))[1],
        pd.Timestamp("2026-11-21T10:30:01Z"),
    )
    assert out == "busy"  # tried again; published once known
    assert case.published == []


def test_without_a_site_no_remote_is_held(tmp_path):
    from emhass.coordinator import backend

    index = pd.date_range("2026-11-21T10:00:00Z", periods=4, freq="30min")
    saved = {"old": {**_record([7.0, 7.0, 7.0, 7.0]), "url": "http://g", "steps": True}}
    (tmp_path / "coordinator_remote_commits.json").write_text(json.dumps(saved))
    opt = mock.MagicMock(
        time_step=0.5,
        emhass_conf={"data_path": tmp_path},
        optim_conf={"optimization_backend": "dantzig_wolfe"},
    )
    running, _, _ = backend.note_running(opt, pd.DataFrame(index=index))
    assert running == {}
    # control: a site it cannot read holds every remote it committed
    opt.optim_conf = {"optimization_backend": "dantzig_wolfe", "site": 5}
    running, _, _ = backend.note_running(opt, pd.DataFrame(index=index))
    assert list(running) == ["old"]


def test_a_plan_store_it_cannot_read_never_ends_a_plan_elsewhere(data_path, monkeypatch):
    """Unreadable for a moment, the plan store is never taken as "a plan of
    its own replaced it": not by a resume (which tries again later), not by
    what it reports, and a commit made then is refused, unpublished."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(
        data_path, monkeypatch, [("a", "accepted", {"plan_stamp": stamp})]
    )
    monkeypatch.setattr(plan_store, "read", lambda path: None)  # the file is there, unreadable
    params = _params(ec, **GARAGE)
    pa._resume(ec, params, logger, stepper, None)
    assert followed == []
    assert not log.get("a").get("superseded")
    assert stepper.resumed is None
    stepper.following, stepper.stamp = "a", stamp
    assert pa._active_commit(log, stepper, data_path)["commit_id"] == "a"
    assert not stepper.superseded
    published = []

    async def publishing(*a, **k):
        published.append(1)
        return "accepted", ""

    monkeypatch.setattr(pa, "publish_commit", publishing)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, params, TOKEN, logger)
    service.log.begin("c1", [1.0], _HORIZON)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert out[0] == "refused"
    assert published == []


def test_continual_publish_ends_a_plan_even_with_its_prefix_unknown(data_path, monkeypatch):
    import emhass.participant_api as pa

    case = _StepperCase(data_path)
    now = copy.deepcopy(case.params)
    now["optim_conf"].pop("participant_api")
    now["retrieve_hass_conf"]["continual_publish"] = True
    committed = copy.deepcopy(now)
    monkeypatch.setattr(pa, "_current_params", lambda conf, fallback: now)
    out = case.stepper.tick(
        case.gen,
        case.stamp,
        case.ec,
        committed,
        case.res,
        logger,
        None,
        lambda *a: ("accepted", ""),
        pd.Timestamp("2026-11-21T10:30:01Z"),
    )
    assert out == "stop"
    assert case.stepper.superseded


# --------------------------------------------------------------------------
# CodeRabbit's review of 9c21e919
# --------------------------------------------------------------------------


def test_a_carried_plan_is_averaged_over_each_slots_time():
    """Each window slot runs, on average, what the plan runs over its time:
    a 20-minute plan [0, 6, 0] gives a 30-minute slot 10 minutes at 6 kW (2 kW,
    not the 3 kW of its two samples), and a plan that starts within a slot
    counts from its start."""
    from emhass.coordinator.backend import _carried

    rec = _record([0.0, 6.0, 0.0], step=20.0)
    assert np.allclose(_carried(rec, _at("2026-11-21T10:00:00+00:00", 2), True), [2.0, 2.0])
    # aligned and equal slots: as before
    rec = _record([7.0, 0.0])
    assert _carried(rec, _at("2026-11-21T10:00:00+00:00", 3), True).tolist() == [7, 0, 0]
    # a plan from 10:10: the slot from 10:00 runs it for 20 of its 30 minutes
    rec = _record([6.0], start="2026-11-21T10:10:00+00:00", step=60.0)
    assert np.allclose(_carried(rec, _at("2026-11-21T10:00:00+00:00", 2), True), [4.0, 6.0])
    # a window that ends before the plan begins: nothing of it
    assert _carried(rec, _at("2026-11-21T09:00:00+00:00", 1), True) is None
    # a remote that does not step is weighted the same way in that slot
    assert np.allclose(_carried(rec, _at("2026-11-21T10:00:00+00:00", 2), False), [4.0, 6.0])
    assert _carried(rec, _at("2026-11-21T09:00:00+00:00", 1), False) is None


def test_a_carried_plan_of_tiny_slots_needs_no_sample_per_slot():
    """A record whose slots are tiny (any step is valid) is carried by its own
    boundaries, not one sample per plan slot: 48 slots of 30 minutes over a
    two-value plan of 0.001 minutes (30,000 plan slots in each) take a few kB,
    and run its last value."""
    import tracemalloc

    from emhass.coordinator.backend import _carried

    rec = _record([5.0, 3.0], step=1e-3)
    tracemalloc.start()
    try:
        out = _carried(rec, _at("2026-11-21T10:00:00+00:00", 48), True)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000, peak  # one sample per plan slot: over 10 MB
    # 0.001 of the first slot's 30 minutes at 5 kW, then 3 kW for good
    assert out[0] == pytest.approx(3.0 + 2.0 * 1e-3 / 30.0)
    assert np.allclose(out[1:], 3.0)


def test_a_commits_outcome_is_never_asked_for_past_its_wait():
    """The wait for a commit's outcome bounds every call: a status poll to a
    remote that hangs is cut off when the wait ends, not at the call's
    timeout, and no call starts once it has passed."""
    import time as _time

    from emhass.coordinator.remote import RemoteParticipant

    polls = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, status, body):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.endswith("/v1/describe"):
                return self._send(
                    200,
                    {
                        "version": 1,
                        "kinds": ["price_response"],
                        "max_power_kw": 1.0,
                        "features": ["commit_status"],
                    },
                )
            polls.append(self.path)
            _time.sleep(3.0)  # a remote that hangs on the status poll
            with contextlib.suppress(OSError):
                self._send(202, _RUNNING)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self._send(202, _RUNNING)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        rp = RemoteParticipant(
            "r",
            f"http://127.0.0.1:{server.server_address[1]}",
            PlanWindow(30, 2, "x"),
            timeout=10.0,
            commit_wait_s=0.4,
        )
        t0 = _time.monotonic()
        ok, _ = rp.commit({"query_id": "q"}, np.zeros(2))
        took = _time.monotonic() - t0
        assert ok is None  # not known: its part stays in the plan
        assert polls, took  # cut off at the wait, not after 3 s
        assert took < 2.0, took
    finally:
        server.shutdown()
        server.server_close()


def test_a_call_is_cut_off_at_what_is_left_of_the_wait():
    """The default transport takes a shorter time for one call: a poll near
    the end of a commit's wait is cut off there, not at the call's timeout."""
    import socket
    import time as _time

    from emhass.coordinator.remote import urllib_transport

    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(1)  # accepts, never answers
    try:
        send = urllib_transport(10.0)
        url = f"http://127.0.0.1:{server.getsockname()[1]}/v1/commit/q"
        t0 = _time.monotonic()
        with pytest.raises(TimeoutError):
            send("GET", url, {}, None, 0.3)
        assert _time.monotonic() - t0 < 2.0
    finally:
        server.close()


def test_a_commit_whose_record_cannot_be_saved_never_runs(tmp_path, monkeypatch):
    """A commit that ran without its record on disk would be lost to a
    restart: its plan in Home Assistant, nothing stepping or reporting it. So
    a record that cannot be saved refuses the commit (409), and nothing runs."""
    from emhass.coordinator.remote import CommitLog, CommitNotRecorded

    log = CommitLog(tmp_path / "participant_commits.json")
    real = state_files.os.replace

    def fails(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(state_files.os, "replace", fails)
    with pytest.raises(CommitNotRecorded):
        log.begin("a", [1.0])
    assert log.get("a") is None
    ran = []
    service = _service(lambda p, a: ran.append(1) or ("accepted", ""), log=log)
    status, problem = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 409
    assert "could not be saved" in problem["detail"]
    assert ran == []
    assert log.get("q1") is None
    monkeypatch.setattr(state_files.os, "replace", real)
    status, _ = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 202
    assert _until_final(service)[1]["state"] == "accepted"
    assert ran == [1]


def test_a_committed_plan_that_cannot_be_read_is_resumed_later(data_path, monkeypatch):
    """A committed plan that cannot be read back at a resume is tried again at
    the next, rather than never."""
    import emhass.participant_api as pa

    ec, stepper, followed, _ = _resume_case(data_path, monkeypatch, [("a", "accepted", {})])
    params = _params(ec, **GARAGE)
    read = pd.read_csv
    fails = {"n": 1}

    def flaky(*a, **k):
        if fails["n"]:
            fails["n"] -= 1
            raise OSError("busy")
        return read(*a, **k)

    monkeypatch.setattr(pa.pd, "read_csv", flaky)
    pa._resume(ec, params, logger, stepper, None)
    assert followed == []
    assert stepper.resumed is None
    pa._resume(ec, params, logger, stepper, None)
    assert [f[0] for f in followed] == ["a"]


def test_the_active_commit_is_never_superseded_by_a_stamp_read_before_it(monkeypatch):
    """The saved stamp is read while a commit may be followed on another
    thread: a stamp read before that commit never marks it superseded."""
    import emhass.participant_api as pa
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    for cid in ("a", "b"):
        log.begin(cid, [1.0], _HORIZON)
        log.end(cid, "accepted", "")
    stepper = pa.PlanStepper()
    stepper.following, stepper.stamp = "a", "s1"

    def read_then_followed(conf):
        # the stamp read is s1; meanwhile commit b is followed, made over s2
        with stepper._lock:
            stepper._gen += 1
            stepper.following, stepper.stamp, stepper.superseded = "b", "s2", False
        return "s1", None

    monkeypatch.setattr(pa, "_latest_saved", read_then_followed)
    assert pa._active_commit(log, stepper, "/nowhere")["commit_id"] in ("a", "b")
    assert not stepper.superseded
    # a plan of its own replacing the one followed is still seen
    monkeypatch.setattr(pa, "_latest_saved", lambda conf: ("s3", None))
    assert pa._active_commit(log, stepper, "/nowhere") is None
    assert stepper.superseded


@pytest.mark.parametrize("pv_all_sold", [False, True])
def test_the_default_solver_takes_a_remotes_supply_as_less_load_never_below_zero(
    monkeypatch, pv_all_sold
):
    """A remote supplying more than the house draws (3 kW against 0.4 kW):
    the default solver's load stays >= 0 W, so self-consumption still
    solves. The surplus is planned as generation (P_PV still shows the
    house's own) where that is exact; with set_total_pv_sell on it is not,
    and the log says it goes to the grid unplanned."""
    from emhass import optimization

    rh, oc, pc, data, pv, load, buy, sell = _house(_now())
    oc = copy.deepcopy(oc)
    oc.update(optimization_backend="dantzig_wolfe", set_total_pv_sell=pv_all_sold)
    opt = Optimization(
        rh,
        oc,
        copy.deepcopy(pc),
        "unit_load_cost",
        "unit_prod_price",
        "self-consumption",
        EMHASS_CONF,
        logger,
    )
    monkeypatch.setattr(optimization, "_coordinated_plan", lambda *a, **k: (None, "declined"))
    monkeypatch.setattr(optimization, "_remotes_running_w", lambda o: np.full(len(load), -3000.0))
    with (
        mock.patch.object(opt.logger, "warning") as warned,
        mock.patch.object(opt.logger, "info") as told,
    ):
        res = opt.perform_optimization(data, pv, load, buy, sell, soc_init=0.5, soc_final=0.5)
    assert str(res["optim_status"].iloc[0]).lower() == "optimal"
    assert (res["P_Load"] >= 0).all()
    assert np.allclose(res["P_Load"].values, np.maximum(np.asarray(load) - 3000.0, 0.0))
    assert np.allclose(res["P_PV"].values, np.asarray(pv))  # the house's own PV
    as_generation = any("planned as generation" in str(c) for c in told.call_args_list)
    unplanned = any("supply more than the house" in str(c) for c in warned.call_args_list)
    assert (as_generation, unplanned) == ((False, True) if pv_all_sold else (True, False))


def test_a_remotes_surplus_meets_the_houses_other_loads_within_the_import_limit(monkeypatch):
    """A remote supplying 3 kW, the house drawing 0.4 kW, and a 2 kW load that
    must run, under a 1 kW import limit: the meter would export 0.6 kW, so the
    default solver must find that schedule rather than see 2 kW of import."""
    from emhass import optimization

    rh, oc, pc, data, pv, load, buy, sell = _house(_now())
    oc = copy.deepcopy(oc)
    oc.update(
        optimization_backend="dantzig_wolfe",
        number_of_deferrable_loads=1,
        nominal_power_of_deferrable_loads=[2000],
        operating_hours_of_each_deferrable_load=[24],
        treat_deferrable_load_as_semi_cont=[True],
        set_deferrable_load_single_constant=[False],
        start_timesteps_of_each_deferrable_load=[0],
        end_timesteps_of_each_deferrable_load=[0],
        set_use_battery=False,
    )
    pc = copy.deepcopy(pc)
    pc.update(maximum_power_from_grid=1000, maximum_power_to_grid=1000)
    opt = Optimization(
        rh, oc, pc, "unit_load_cost", "unit_prod_price", "profit", EMHASS_CONF, logger
    )
    monkeypatch.setattr(optimization, "_coordinated_plan", lambda *a, **k: (None, "declined"))
    monkeypatch.setattr(optimization, "_remotes_running_w", lambda o: np.full(len(load), -3000.0))
    house = np.full(len(load), 400.0)
    res = opt.perform_optimization(
        data, np.zeros(len(load)), house, buy, sell, soc_init=0.5, soc_final=0.5
    )
    # the meter: 0.4 + 2 - 3 = -0.6 kW, an export within its limit. The solver
    # counts the surplus as generation up to the export limit (1 kW), so it
    # plans 1 kW of import at most: within the import limit, where it saw 2 kW
    assert str(res["optim_status"].iloc[0]).lower() == "optimal"
    assert np.allclose(res["P_deferrable0"].values, 2000.0)
    assert (res["P_grid"].values <= 1000.0 + 1e-6).all()


def test_a_resume_that_finds_its_commit_superseded_yields_to_a_commit_followed_meanwhile(
    data_path, monkeypatch
):
    """A resume that finds the last commit superseded marks it so only if no
    commit was followed meanwhile: one followed while it read the plans keeps
    being stepped."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    before = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(
        data_path, monkeypatch, [("b", "accepted", {"plan_stamp": before})]
    )
    plan_store.record(data_path, [], "2026-11-21T11:00:00Z", "1.0")  # its own since
    read = pa._latest_saved

    def commit_followed_meanwhile(conf):
        with stepper._lock:  # as follow("c") does
            stepper._gen += 1
            stepper.following, stepper.stamp, stepper.superseded = "c", "sc", False
        return read(conf)

    monkeypatch.setattr(pa, "_latest_saved", commit_followed_meanwhile)
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    _, following, stamp, superseded = stepper.view()
    assert (following, stamp, superseded) == ("c", "sc", False)


def test_a_commit_whose_record_cannot_be_annotated_is_refused_before_publishing(
    data_path, monkeypatch
):
    """The stamp and prefix a commit is made with are saved before anything
    is published: if they cannot be, nothing is published (refused)."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)
    called = []

    async def publishing(*a, **k):
        called.append(1)
        return "accepted", ""

    monkeypatch.setattr(pa, "publish_commit", publishing)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    service.log.begin("c1", [1.0], _HORIZON)
    monkeypatch.setattr(service.log, "annotate", lambda cid, fields: False)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert out[0] == "refused"
    assert "nothing was published" in out[1]
    assert called == []


def test_the_default_solver_heats_the_house_with_its_own_load_alone(monkeypatch):
    """Thermal internal gains come from the house's own load: what a remote
    draws (counted in P_Load on a fallback) is not heat in this house."""
    from emhass import optimization

    rh, oc, pc, data, pv, load, buy, sell = _house(_now())
    oc = copy.deepcopy(oc)
    oc.update(optimization_backend="dantzig_wolfe")
    opt = Optimization(
        rh,
        oc,
        copy.deepcopy(pc),
        "unit_load_cost",
        "unit_prod_price",
        "profit",
        EMHASS_CONF,
        logger,
    )
    monkeypatch.setattr(optimization, "_coordinated_plan", lambda *a, **k: (None, "declined"))
    monkeypatch.setattr(optimization, "_remotes_running_w", lambda o: np.full(len(load), 3000.0))
    seen = []
    build = Optimization._add_deferrable_load_constraints

    def spy(self, *a):
        seen.append(np.asarray(a[-1], dtype=float))
        return build(self, *a)

    monkeypatch.setattr(Optimization, "_add_deferrable_load_constraints", spy)
    gains = []
    update = Optimization.update_thermal_params

    def spy_update(self, optim_conf, data_opt, p_load, *a, **k):
        gains.append(np.asarray(p_load, dtype=float))
        return update(self, optim_conf, data_opt, p_load, *a, **k)

    monkeypatch.setattr(Optimization, "update_thermal_params", spy_update)
    res = opt.perform_optimization(data, pv, load, buy, sell, soc_init=0.5, soc_final=0.5)
    assert np.allclose(res["P_Load"].values, np.asarray(load) + 3000.0)
    assert seen
    assert all(np.allclose(s, load) for s in seen)
    # planned again over the same problem: its thermal inputs refreshed alike
    opt.perform_optimization(data, pv, load, buy, sell, soc_init=0.5, soc_final=0.5)
    assert all(np.allclose(g, load) for g in gains)


def test_a_failed_note_leaves_the_record_as_it_was(tmp_path, monkeypatch):
    """A field that could not be saved is not kept in memory either, so a
    later save never writes it."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog(tmp_path / "participant_commits.json")
    log.begin("c1", [1.0])

    def fails(*a, **k):
        raise OSError("disk full")

    real = state_files.os.replace
    monkeypatch.setattr(state_files.os, "replace", fails)
    assert log.annotate("c1", {"note": 1.0}) is False
    assert "note" not in log.get("c1")
    monkeypatch.setattr(state_files.os, "replace", real)
    assert log.annotate("c1", {"plan_stamp": "s"}) is True
    stored = json.loads((tmp_path / "participant_commits.json").read_text())
    assert "note" not in stored[0]
    assert stored[0]["plan_stamp"] == "s"
    assert log.annotate("nope", {"x": 1}) is None


def test_a_commit_refused_for_its_record_keeps_no_plan_to_resume(data_path, monkeypatch):
    """Refused because its record could not be saved, the commit keeps no
    plan: its record may still read running on disk, and a restart then
    finds nothing of it to step."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)

    async def publishing(*a, **k):
        raise AssertionError("never published")

    monkeypatch.setattr(pa, "publish_commit", publishing)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    service.log.begin("c1", [1.0], _HORIZON)
    monkeypatch.setattr(service.log, "annotate", lambda cid, fields: False)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert out[0] == "refused"
    assert not pa.committed_plan_path(ec, "c1").exists()


def test_a_commit_whose_plan_cannot_be_removed_is_not_reported_refused(data_path, monkeypatch):
    """Refused by publish_commit, its kept plan not removable: a restart may
    step it, so it is not reported refused - it raises, which the service
    records as a commit that may have run (partial)."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)

    async def refusing(*a, **k):
        return "refused", "EMHASS could not build its inputs to publish"

    monkeypatch.setattr(pa, "publish_commit", refusing)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    service.log.begin("c1", [1.0], _HORIZON)

    def cannot(self, missing_ok=False):
        raise PermissionError("read-only")

    monkeypatch.setattr(pathlib.Path, "unlink", cannot)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    with pytest.raises(OSError, match="a restart may run it"):
        service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")


def test_a_commits_stamp_is_saved_before_its_plan_is_kept(data_path, monkeypatch):
    """The stamp a commit is made over is saved before its plan is kept: a
    record that cannot be saved refuses it with no plan kept, so a restart
    never resumes a plan without the stamp to compare against."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)
    order = []

    async def publishing(*a, **k):
        raise AssertionError("never published")

    monkeypatch.setattr(pa, "publish_commit", publishing)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    service.log.begin("c1", [1.0], _HORIZON)
    replace = pa.utils.replace_file

    async def kept(path, content):
        order.append("plan kept")
        return await replace(path, content)

    monkeypatch.setattr(pa.utils, "replace_file", kept)
    monkeypatch.setattr(
        service.log, "annotate", lambda cid, fields: order.append("stamp saved") or False
    )
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert out[0] == "refused"
    assert order == ["stamp saved"]
    assert not pa.committed_plan_path(ec, "c1").exists()


def test_a_publish_that_cannot_be_set_up_is_refused(data_path, monkeypatch):
    """Setting up the publish failed before any post: nothing was published,
    so the commit is refused - never partial, which a stepper would follow."""
    import emhass.participant_api as pa

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)

    async def fails(*a, **k):
        raise ConnectionError("Home Assistant is down")

    monkeypatch.setattr(pa, "set_input_data_dict", fails)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    state, why = asyncio.run(pa.publish_commit(ec, params, res, logger))
    assert state == "refused"
    assert "set up" in why


def test_the_participant_apis_records_stay_out_of_the_action_log():
    """A local action's status is read from the action log: the participant
    API's records (its own logger) never go there, other records do."""
    import logging as _logging

    record = _logging.LogRecord(
        web_server.participant_logger.name, _logging.ERROR, __file__, 1, "x", None, None
    )
    assert not web_server._not_from_the_participant(record)
    other = _logging.LogRecord(
        web_server.app.logger.name, _logging.ERROR, __file__, 1, "x", None, None
    )
    assert web_server._not_from_the_participant(other)
    assert web_server.participant_logger.name.startswith(web_server.app.logger.name + ".")


# --------------------------------------------------------------------------
# A commit's plan knows its commit (plan_store's origin)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("annotated", [False, True])
def test_a_commits_own_plan_is_known_by_its_origin_after_a_stop(data_path, monkeypatch, annotated):
    """A commit stopped after its plan was saved - before its stamp was noted
    (`annotated=False`), or a record that could not be saved - is resumed:
    the plan says it is that commit's, however long the save took. Then a
    plan of this EMHASS's own supersedes it."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    before = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(data_path, monkeypatch, [("b", "running", {})])
    log.annotate("b", {"plan_stamp": before})
    log._records["b"].update(state="partial", interrupted=annotated is False)
    plan_store.record(data_path, [], "2026-11-21T11:30:00Z", "1.0", origin="commit:b")
    own = plan_store.stamp(plan_store.read(data_path))
    params = _params(ec, **GARAGE)
    pa._resume(ec, params, logger, stepper, None)
    assert followed == [("b", own)]
    assert log.get("b")["plan_stamp"] == own
    assert log.get("b").get("interrupted") in (None, False)
    plan_store.record(data_path, [], "2026-11-21T12:00:00Z", "1.0")  # its own run
    stepper.resumed = None
    pa._resume(ec, params, logger, stepper, None)
    assert followed == [("b", own)]
    assert stepper.view()[3]


@pytest.mark.parametrize("origin", [None, "commit:other"])
def test_a_plan_without_the_commits_origin_supersedes_it(data_path, monkeypatch, origin):
    """A plan saved since the commit's stamp that is not that commit's - of
    this EMHASS's own, or another commit's - supersedes it, whatever its
    content or timing."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    before = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(data_path, monkeypatch, [("b", "running", {})])
    log.annotate("b", {"plan_stamp": before})
    log._records["b"].update(state="partial", interrupted=True)
    plan_store.record(data_path, [], "2026-11-21T10:00:01Z", "1.0", origin=origin)
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert followed == []
    assert stepper.view()[3]


def test_a_stepper_keeps_stepping_its_commits_own_plan_under_another_stamp(data_path):
    """The stamp a stepper was given may be stale (its record could not be
    saved): a plan saved by its own commit is still its plan, stepped on; a
    plan of this EMHASS's own ends it."""
    case = _StepperCase(data_path)
    case.stepper.following = "c"
    plan_store.record(data_path, [], "2026-11-21T10:00:05Z", "1.0", origin="commit:c")
    assert case.tick("2026-11-21T10:30:01Z") == "published"
    plan_store.record(data_path, [], "2026-11-21T10:40:00Z", "1.0")
    assert case.tick("2026-11-21T11:00:01Z") == "stop"
    assert case.stepper.superseded


def test_a_commit_names_its_plan_and_follows_its_stamp_even_if_its_record_fails(
    data_path, monkeypatch
):
    """The commit's plan is saved with its origin; the stepper follows the
    stamp it was saved under even when that stamp cannot be recorded (the
    record keeps the one before), and returns it for the final record."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)
    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    seen = {}

    async def publishing(conf, params, res, logger, on_recorded=None, origin=None, row_at=None):
        seen["origin"] = origin
        plan_store.record(data_path, [], "2026-11-21T10:05:00Z", "1.0", origin=origin)
        on_recorded(plan_store.stamp(plan_store.read(data_path)))
        return "accepted", ""

    monkeypatch.setattr(pa, "publish_commit", publishing)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    followed = []
    stepper = pa.plan_stepper(ec)
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: followed.append(a[:2]))
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    log = service.log
    log.begin("c1", [1.0], _HORIZON)
    annotate = log.annotate
    monkeypatch.setattr(
        log,
        "annotate",
        lambda cid, fields: False if set(fields) == {"plan_stamp"} else annotate(cid, fields),
    )
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    saved = plan_store.stamp(plan_store.read(data_path))
    assert seen["origin"] == "commit:c1"
    assert out[0] == "accepted"
    assert followed == [("c1", saved)]
    assert out[2] == {"plan_stamp": saved}


def test_a_plan_not_saved_never_names_a_stamp(data_path, monkeypatch):
    """publish_commit reports a stamp only for a plan it saved: one that
    could not be saved never hands over the plan before's stamp."""
    from emhass import command_line

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    res = _a_plan(ec, params)
    monkeypatch.setattr(command_line.plan_store, "record", lambda *a, **k: None)
    stamps = []
    (state, why), _ = _commit(ec, params, res, [], on_recorded=stamps.append)
    assert state == "accepted", why
    assert stamps == []


def test_the_plan_endpoint_never_serves_a_plans_origin(data_path, monkeypatch):
    """What made a plan (a commit) is this server's own bookkeeping."""
    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0", origin="commit:c1")
    monkeypatch.setattr(
        web_server, "emhass_conf", {**web_server.emhass_conf, "data_path": data_path}
    )

    async def get():
        async with web_server.app.app_context():
            response = await web_server.api_v1_plan()
            return json.loads(await response.get_data())

    body = asyncio.run(get())
    assert body["status"] == "ok"
    assert "origin" not in body


# --------------------------------------------------------------------------
# CodeRabbit's review of 1d68bf81
# --------------------------------------------------------------------------


def test_the_remote_commit_file_keeps_every_other_runs_record(tmp_path):
    """Two runs sharing a data folder: each records only the remotes it
    committed, so one never drops the other's record (read and written under
    one lock)."""
    from emhass.coordinator import backend

    opt = mock.MagicMock(fed_dry_run=False)
    path = tmp_path / "coordinator_remote_commits.json"
    a, b = {"state": "committed", "url": "http://a"}, {"state": "committed", "url": "http://b"}
    snapshot = backend._read_remote_commits(opt)  # both runs read it empty
    assert snapshot == {}
    backend._write_remote_commits(opt, {"garage": a})
    backend._write_remote_commits(opt, {"shed": b})  # the other run, from its older view
    assert json.loads(path.read_text()) == {"garage": a, "shed": b}
    backend._write_remote_commits(opt, {"garage": None})
    assert json.loads(path.read_text()) == {"shed": b}
    assert (tmp_path / "coordinator_remote_commits.json.lock").exists()


@pytest.mark.parametrize("start", ["NaT", "not a time"])
def test_a_record_whose_start_is_no_time_carries_nothing(start):
    """A saved record with no time for its start never becomes non-finite
    load in the default solver: it is not carried."""
    from emhass.coordinator.backend import _carried

    rec = _record([7.0, 0.0], start=start)
    for steps in (True, False):
        assert _carried(rec, _at("2026-11-21T10:00:00+00:00"), steps) is None
    assert _carried(_record([7.0]), _at("NaT"), True) is None


@pytest.mark.parametrize("site", [{}, "invalid", 42])
def test_a_site_that_is_not_a_list_holds_what_was_committed(tmp_path, site):
    """A configured site that cannot be read (not a list) is not an absent
    one: the remotes this coordinator committed are still held."""
    from emhass.coordinator import backend

    record = {**_record([7.0, 7.0, 0.0, 0.0]), "url": "http://g", "steps": True}
    (tmp_path / "coordinator_remote_commits.json").write_text(json.dumps({"garage": record}))
    opt = mock.MagicMock(fed_dry_run=False, optim_conf={"site": site}, time_step=0.5)
    data_opt = pd.DataFrame(index=pd.date_range("2026-11-21T10:00:00Z", periods=4, freq="30min"))
    running, _, _ = backend.note_running(opt, data_opt)
    assert running["garage"].tolist() == [7.0, 7.0, 0.0, 0.0]
    for empty in (None, []):
        opt.optim_conf = {"site": empty}
        assert backend.note_running(opt, data_opt)[0] == {}


# 2 s: its last slot is tried until it ends; 0.5 s: the plan has ended by its
# first try (a slow runner, a try past its slot), which ends the loop at once
@pytest.mark.parametrize("step_s", [2.0, 0.5])
def test_a_stepped_plan_whose_last_slots_were_not_published_is_held_at_what_was(
    data_path, request, step_s
):
    """The final slot's publish failed: Home Assistant keeps the slot before.
    The commit records that slot, and a coordinator carries its value after
    the plan's end, not the plan's last."""
    import emhass.participant_api as pa
    from emhass.coordinator.backend import _carried
    from emhass.coordinator.remote import CommitLog, commit_view

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    log = CommitLog()
    log.begin("c", [7.0, 7.0, 0.0], _HORIZON)
    log.end("c", "accepted", "")
    stepper = pa.PlanStepper()
    stepper.log = log
    # mid-minute, so the minute publishing rounds to stays the same throughout
    traveller = time_machine.travel(
        pd.Timestamp.now(tz="UTC").floor("min") + pd.Timedelta(seconds=20), tick=True
    )
    traveller.start()
    request.addfinalizer(traveller.stop)
    now = pd.Timestamp.now(tz="UTC")
    # slot 0 now (its commit published it), slot 1 - the last - in a moment
    res = pd.DataFrame(
        {"P_deferrable0": [7000.0, 7000.0]},
        index=pd.DatetimeIndex([now - pd.Timedelta(seconds=0.1), now + pd.Timedelta(seconds=0.9)]),
    )
    stepper.RETRY_S = 0.05
    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))

    def refuses(*a):
        return "partial", "Home Assistant refused it"

    # its commit published slot 0 (accepted); slot 1, the last, never publishes
    with mock.patch.object(pa, "_step", lambda p: pd.Timedelta(seconds=step_s)):
        stepper.follow(
            "c", stamp, ec, params, res, logger, publish=refuses, published_at=res.index[0]
        )
        # its last slot retried until the slot ends, then the plan ends: a
        # few seconds, longer on a slow runner
        for _ in range(1000):
            if (log.get("c") or {}).get("held_slot") is not None:
                break
            threading.Event().wait(0.02)
    stepper.stop()
    assert stepper.join(5.0)
    record = commit_view(log.get("c"))
    assert record["held_slot"] == 0
    rec = {**_record([7.0, 0.0]), "held_slot": 0}
    assert _carried(rec, _at("2026-11-21T11:00:00+00:00", 2), True).tolist() == [7.0, 7.0]
    assert _carried(_record([7.0, 0.0]), _at("2026-11-21T11:00:00+00:00", 2), True).tolist() == [
        0,
        0,
    ]


@pytest.mark.parametrize(
    "field, value",
    [("price_draw", ["0.1", 0.2]), ("price_draw", [True, 0.2]), ("price_supply", [None, 0.1])],
)
def test_a_query_with_arrays_of_anything_but_numbers_is_a_bad_request(field, value):
    service = _service(lambda p, a: ("accepted", ""))
    query = {
        "version": SCHEMA_VERSION,
        "kind": "price_response",
        "horizon": _HORIZON,
        "price_draw": [0.1, 0.2],
        field: value,
    }
    status, problem = service.handle("POST", "/v1/query", {}, json.dumps(query).encode())
    assert status == 400
    assert field in problem["detail"]


def test_a_commit_sent_again_for_another_horizon_is_refused():
    """A commit replayed with its plan but another horizon is not that
    commit: refused (409), the record unchanged; the same horizon, written
    another way, is the same."""
    service = _service(lambda p, a: ("accepted", ""))
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[0] == 202
    _until_final(service)
    body = json.loads(_commit_body())
    body["horizon"] = {**_HORIZON, "start": "2026-11-21T10:30:00+00:00"}
    status, problem = service.handle("POST", "/v1/commit", {}, json.dumps(body).encode())
    assert status == 409
    assert "another horizon" in problem["detail"]
    body["horizon"] = {**_HORIZON, "start": "2026-11-21T11:00:00+01:00"}  # the same instant
    assert service.handle("POST", "/v1/commit", {}, json.dumps(body).encode())[0] == 200


def test_a_commit_whose_slot_passes_while_it_waits_for_the_lock_never_runs():
    """A commit waits for the live-optimization slot; if its horizon's first
    slot has passed by then, it is refused (409) and nothing runs."""
    from emhass.coordinator.remote import CommitLog, WindowRefused

    now = {"start": _HORIZON["start"]}
    released, ran = [], []

    def current(window):
        if window.start != now["start"]:
            raise WindowRefused("the coordinator and this EMHASS must agree on the slot")

    def begin():
        now["start"] = "2026-11-21T10:30:00+00:00"  # the slot passed while it waited
        return "ok", lambda: released.append(1)

    log = CommitLog()
    service = ParticipantService(
        lambda: {"key": "fixed", "max_power_kw": 1.0},
        lambda window: _Fixed(),
        lambda p, a: ran.append(1) or ("accepted", ""),
        begin=begin,
        log=log,
        current=current,
    )
    assert (
        service.handle("POST", "/v1/baseline", {"Query-Id": "q1"}, json.dumps(_HORIZON).encode())[0]
        == 200
    )
    status, _ = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 409
    assert ran == []
    assert released == [1]
    assert log.get("q1") is None


def test_a_remote_token_with_the_value_of_one_of_emhass_own_secrets_is_never_sent():
    """A token_secret of its own name, holding Home Assistant's token (or the
    API token): never among the remotes' tokens."""
    site = [
        {"id": "grid"},
        {
            "id": "elsewhere",
            "parent": "grid",
            "solver": {"url": "http://elsewhere.example/x", "token_secret": "garage_token"},
        },
    ]

    async def build(secrets):
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        return await build_params(EMHASS_CONF, secrets, config, logger)

    for own in ({"long_lived_token": "HA"}, {"emhass_api_token": "HA"}):
        out = asyncio.run(build({**own, "garage_token": "HA"}))
        assert "remote_tokens" not in out["retrieve_hass_conf"]
    out = asyncio.run(build({"long_lived_token": "HA", "garage_token": "G"}))
    assert out["retrieve_hass_conf"]["remote_tokens"] == {"garage_token": "G"}


@pytest.mark.parametrize("env", ["SUPERVISOR_TOKEN", "EMHASS_KEY"])
def test_a_remote_token_with_an_environment_home_assistant_token_is_never_sent(env, monkeypatch):
    """The Supervisor token or EMHASS_KEY held by a remote's token_secret:
    never among the remotes' tokens, even when long_lived_token holds another
    value (the Supervisor token is dropped for a URL that is not the
    Supervisor's)."""
    monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
    monkeypatch.delenv("EMHASS_KEY", raising=False)
    monkeypatch.setenv(env, "env-ha-token-0123456789")
    site = [
        {"id": "grid"},
        {
            "id": "elsewhere",
            "parent": "grid",
            "solver": {"url": "http://elsewhere.example/x", "token_secret": "garage_token"},
        },
    ]

    async def build(secrets):
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        return await build_params(EMHASS_CONF, secrets, config, logger)

    out = asyncio.run(build({"long_lived_token": "", "garage_token": "env-ha-token-0123456789"}))
    assert "remote_tokens" not in out["retrieve_hass_conf"]
    out = asyncio.run(build({"long_lived_token": "", "garage_token": "G"}))
    assert out["retrieve_hass_conf"]["remote_tokens"] == {"garage_token": "G"}


_SV = "sv-token-0123456789abcdef"
_KEY = "ha-key-fedcba9876543210"
_LLT = "llt-token-0123456789abcdef"


@contextlib.asynccontextmanager
async def _served_home_assistant():
    """Serve the secrets files' Home Assistant from a loopback test server to every EMHASS module
    that uses ``aiohttp``: a request to any other host fails the block."""
    async with HttpTestServer(http=("other-ha.test", "supervisor")) as server:
        with server.intercept(connection_manager, forecast, retrieve_hass, utils):
            yield server


@pytest.mark.parametrize(
    "env, secrets, garage_token, expected",
    [
        # a padded copy of an environment Home Assistant token: never sent
        ({"SUPERVISOR_TOKEN": _SV}, "", f'"{_SV} "', None),
        ({"SUPERVISOR_TOKEN": _SV}, "", f'" {_SV}"', None),
        ({"SUPERVISOR_TOKEN": _SV}, "", f'"\\t{_SV}"', None),
        ({"SUPERVISOR_TOKEN": _SV}, "", f'"{_SV}"', None),
        ({"EMHASS_KEY": _KEY}, "", f'"{_KEY} "', None),
        ({"EMHASS_KEY": _KEY}, "", f'" {_KEY}"', None),
        ({"EMHASS_KEY": _KEY}, "", f'"\\t{_KEY}"', None),
        # EMHASS's own token padded in the secrets file, the remote's copy exact
        ({}, f'long_lived_token: "{_LLT} "\n', f'"{_LLT}"', None),
        ({}, f'long_lived_token: "\\t{_LLT}"\n', f'"{_LLT}"', None),
        # the remote's own token: sent, exactly as it was given
        ({"SUPERVISOR_TOKEN": _SV}, "", '"remote-token-0123456789"', "remote-token-0123456789"),
        ({"SUPERVISOR_TOKEN": _SV}, "", '"remote-token-0123456789 "', "remote-token-0123456789 "),
    ],
)
def test_a_padded_home_assistant_token_is_never_a_remotes_token(
    env, secrets, garage_token, expected, tmp_path, monkeypatch
):
    """Through build_secrets and build_params, as EMHASS runs them: a remote's
    token_secret holding the Supervisor token, exact or padded, a padded copy
    of EMHASS_KEY, or an exact copy of a padded long_lived_token, is not among
    the remotes' tokens; a token of the remote's own still is, unchanged."""
    import re

    for name in ("SUPERVISOR_TOKEN", "EMHASS_KEY", "EMHASS_URL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    secrets_file = tmp_path / "secrets_emhass.yaml"
    secrets_file.write_text(
        f'hass_url: "http://other-ha.test:8123"\n{secrets}garage_token: {garage_token}\n',
        encoding="utf-8",
    )
    site = [
        {"id": "grid"},
        {
            "id": "elsewhere",
            "parent": "grid",
            "solver": {"url": "https://elsewhere.test/participant", "token_secret": "garage_token"},
        },
    ]

    async def build():
        # Without an options file build_secrets asks Home Assistant nothing; the mock
        # keeps it from reaching any host if that ever changes
        async with _served_home_assistant() as server:
            server.get(re.compile(r".*"), status=401, repeat=True)
            _, built = await utils.build_secrets(
                EMHASS_CONF, logger, options_path="", secrets_path=str(secrets_file)
            )
            asked = list(server.requests)
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        return asked, await build_params(EMHASS_CONF, built, config, logger)

    asked, out = asyncio.run(build())
    assert asked == []
    tokens = out["retrieve_hass_conf"].get("remote_tokens")
    if expected is None:
        assert tokens is None
    else:
        assert tokens == {"garage_token": expected}


_OLD = "old-llt-0123456789abcdef"
_NEW = "new-key-0123456789abcdef"
_OPT = "opt-llt-0123456789abcdef"
_LONG_SV = "sv-token-0123456789abcdefghij"


@pytest.mark.parametrize(
    "env, options, secrets, argument, garage_token, expected",
    [
        # a Home Assistant token a later source replaced: still never a remote's
        ({}, None, f'long_lived_token: "{_OLD}"\n', {"key": _NEW}, f'"{_OLD}"', None),
        ({}, None, 'long_lived_token: "old-llt"\n', {"key": _NEW}, '"old-llt"', None),
        (
            {},
            {"hass_url": "http://other-ha.test:8123", "long_lived_token": _OPT},
            "",
            {"key": _NEW},
            f'"{_OPT}"',
            None,
        ),
        # one of EMHASS's own secrets that YAML reads as a number
        ({}, None, "influxdb_password: 123456789\n", None, "123456789", None),
        # a Home Assistant token with something around it
        ({}, None, f'long_lived_token: "{_OLD}"\n', None, f'"Bearer {_OLD}"', None),
        ({}, None, f'long_lived_token: "{_OLD}"\n', {"key": _NEW}, f'"Bearer {_OLD}"', None),
        ({"SUPERVISOR_TOKEN": _LONG_SV}, None, "", None, f'"Bearer {_LONG_SV}"', None),
        ({"EMHASS_KEY": _NEW}, None, "", None, f'"{_NEW}x"', None),
        ({"EMHASS_KEY": _NEW}, None, "", {"key": _OPT}, f'"Bearer {_NEW}"', None),
        # a short token is only compared whole: inside a longer value it is no match
        ({}, None, 'long_lived_token: "old-llt"\n', {"key": _NEW}, '"xold-lltx"', "xold-lltx"),
        # the remote's own token: sent
        (
            {},
            None,
            f'long_lived_token: "{_OLD}"\n',
            {"key": _NEW},
            '"remote-token-0123456789"',
            "remote-token-0123456789",
        ),
    ],
)
def test_no_home_assistant_token_ever_read_is_a_remotes_token(
    env, options, secrets, argument, garage_token, expected, tmp_path, monkeypatch
):
    """A remote's token_secret holding any Home Assistant token build_secrets read
    (from the add-on options, the secrets file, --key or the environment), even
    one a later source replaced, or one of them with something around it, or a
    secret YAML read as a number, is not among the remotes' tokens."""
    import re

    for name in ("SUPERVISOR_TOKEN", "EMHASS_KEY", "EMHASS_URL"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    secrets_file = tmp_path / "secrets_emhass.yaml"
    secrets_file.write_text(
        f'hass_url: "http://other-ha.test:8123"\n{secrets}garage_token: {garage_token}\n',
        encoding="utf-8",
    )
    options_path = ""
    if options is not None:
        options_file = tmp_path / "options.json"
        options_file.write_bytes(orjson.dumps(options))
        options_path = str(options_file)
    site = [
        {"id": "grid"},
        {
            "id": "elsewhere",
            "parent": "grid",
            "solver": {"url": "https://elsewhere.test/participant", "token_secret": "garage_token"},
        },
    ]

    async def build():
        async with _served_home_assistant() as server:
            server.get(re.compile(r".*"), status=401, repeat=True)
            _, built = await utils.build_secrets(
                EMHASS_CONF,
                logger,
                argument=argument,
                options_path=options_path,
                secrets_path=str(secrets_file),
            )
            asked = list(server.requests)
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        return asked, await build_params(EMHASS_CONF, built, config, logger)

    asked, out = asyncio.run(build())
    assert asked == []
    tokens = out["retrieve_hass_conf"].get("remote_tokens")
    if expected is None:
        assert tokens is None
    else:
        assert tokens == {"garage_token": expected}


def test_a_remote_token_no_header_can_carry_is_never_quoted():
    """A remote's token with a line break in it: the request cannot be sent, and
    the error names the remote and the error's type, never the header it quotes,
    not even as its cause or context."""
    from emhass.coordinator.remote import RemoteError, RemoteParticipant

    with pytest.raises(RemoteError) as caught:
        RemoteParticipant(
            "r",
            "http://127.0.0.1:9/participant",
            PlanWindow(30, 48),
            token="remote-token-0123456789\n",
            timeout=5,
        )
    assert "could not be sent (ValueError)" in str(caught.value)
    assert "0123456789" not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None


def test_the_battery_charge_logs_why_the_connection_failed():
    """A connection that failed is logged with the type of its reason, never
    its text."""
    import logging

    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    conf = {
        "sensor_battery_state_of_charge": "sensor.soc",
        "hass_url": "http://127.0.0.1:9",
        "long_lived_token": "llt-0123456789abcdef",
    }
    try:
        assert participant_api.soc_now(conf, logger) is None
    finally:
        logger.removeHandler(handler)
    text = "\n".join(record.getMessage() for record in records)
    assert "could not read sensor.soc (URLError, " in text
    assert "0123456789" not in text


def test_the_battery_charge_never_logs_the_token():
    """A token no HTTP header can carry (a line break in it): the error is
    logged by its type, never with the header it quotes."""
    import logging

    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)
    conf = {
        "sensor_battery_state_of_charge": "sensor.soc",
        "hass_url": "http://127.0.0.1:9",
        "long_lived_token": "llt-0123456789abcdef\r\nX-Other: 1",
    }
    try:
        assert participant_api.soc_now(conf, logger) is None
    finally:
        logger.removeHandler(handler)
    text = "\n".join(record.getMessage() for record in records)
    assert "could not read sensor.soc" in text
    assert "0123456789" not in text
    assert "X-Other" not in text


def test_each_remote_token_map_has_its_own_cached_optimizer():
    """The optimizer cache keys a salted digest of the remotes' tokens: a
    request with other tokens never shares the optimizer (nor its tokens)
    with one in flight, and no token appears in the key."""
    from emhass.command_line import OptimizationCache

    rh = {"optimization_time_step": pd.Timedelta(minutes=30), "remote_tokens": {"g": "s3cr3t-a"}}
    oc = {"number_of_deferrable_loads": 0}
    pc = {}
    a = OptimizationCache._compute_cache_key(oc, pc, "profit", rh)
    b = OptimizationCache._compute_cache_key(
        oc, pc, "profit", {**rh, "remote_tokens": {"g": "s3cr3t-b"}}
    )
    c = OptimizationCache._compute_cache_key(oc, pc, "profit", dict(rh))
    assert a != b
    assert a == c
    assert "s3cr3t" not in repr(a)
    assert "s3cr3t" not in repr(b)


@pytest.mark.parametrize("limit", ["scalar", "per slot"])
def test_a_remotes_surplus_planned_as_generation_stays_within_the_export_limit(monkeypatch, limit):
    """The export limit is hard and no PV can be curtailed: the surplus is
    planned as generation only up to what the grid can take beside the
    house's own PV, so a fallback that solved before still solves."""
    from emhass import optimization

    rh, oc, pc, data, pv, load, buy, sell = _house(_now())
    oc = copy.deepcopy(oc)
    oc.update(optimization_backend="dantzig_wolfe", set_use_battery=False)
    pc = copy.deepcopy(pc)
    # a scalar, or a limit per slot (5 kW, then 4.6 kW from the 10th slot)
    n = len(load)
    limits = [5000.0] * 10 + [4600.0] * (n - 10)
    pc.update(maximum_power_to_grid=5000 if limit == "scalar" else limits)
    opt = Optimization(
        rh, oc, pc, "unit_load_cost", "unit_prod_price", "profit", EMHASS_CONF, logger
    )
    monkeypatch.setattr(optimization, "_coordinated_plan", lambda *a, **k: (None, "declined"))
    monkeypatch.setattr(optimization, "_remotes_running_w", lambda o: np.full(len(load), -3000.0))
    house_pv = np.full(len(load), 4000.0)
    res = opt.perform_optimization(
        data, house_pv, np.full(len(load), 400.0), buy, sell, soc_init=0.5, soc_final=0.5
    )
    assert str(res["optim_status"].iloc[0]).lower() == "optimal"
    assert np.allclose(res["P_PV"].values, house_pv)
    bound = np.full(n, 5000.0) if limit == "scalar" else np.asarray(limits)
    assert (res["P_grid"].values >= -bound - 1e-6).all()


@pytest.mark.parametrize(
    "rounding, expected", [("nearest", 1), ("first", 1), ("last", 2), (None, 1)]
)
def test_the_slot_recorded_published_is_the_one_publishing_picks(rounding, expected):
    from emhass.participant_api import _slot_of

    index = pd.date_range("2026-11-21T10:00:00Z", periods=4, freq="30min")
    at = pd.Timestamp("2026-11-21T10:40:30Z")  # within slot 1; the minute: 10:40
    assert _slot_of(index, at, rounding) == expected
    assert _slot_of(index, pd.Timestamp("2026-11-21T10:30:01Z"), rounding) == 1  # a boundary


def test_an_ended_plan_published_again_clears_what_it_held(data_path):
    """A plan that ended with its last slot not published records the slot
    held; published again after a restart (its last value), that record is
    cleared, so a coordinator carries the last value again."""
    import emhass.participant_api as pa
    from emhass.coordinator.remote import CommitLog, commit_view

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    log = CommitLog()
    log.begin("c", [7.0, 0.0], _HORIZON)
    log.end("c", "accepted", "", {"held_slot": 0})
    assert commit_view(log.get("c"))["held_slot"] == 0
    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    res = pd.DataFrame(
        {"P_deferrable0": [7000.0, 0.0]},
        index=pd.date_range("2026-11-21T09:00:00Z", periods=2, freq="30min"),  # ended
    )
    stepper = pa.PlanStepper()
    stepper.log = log
    stepper.follow(
        "c", stamp, ec, params, res, logger, publish=lambda *a: ("accepted", ""), now_first=True
    )
    for _ in range(200):
        if "held_slot" not in commit_view(log.get("c")):
            break
        threading.Event().wait(0.02)
    stepper.stop()
    assert stepper.join(5.0)
    assert "held_slot" not in commit_view(log.get("c"))


def test_an_unreadable_commit_file_is_never_rewritten(tmp_path, monkeypatch):
    """A commit file there but not readable now (a read error) is left as it
    is: rewriting it would lose every other remote's record."""
    from emhass.coordinator import backend

    opt = mock.MagicMock(fed_dry_run=False)
    path = tmp_path / "coordinator_remote_commits.json"
    path.write_text('{"garage": {"state": "committed"}}')
    read = pathlib.Path.read_text

    def refused(self, *a, **k):
        if self == path:
            raise PermissionError("not now")
        return read(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "read_text", refused)
    backend._write_remote_commits(opt, {"shed": {"state": "committed"}})
    monkeypatch.setattr(pathlib.Path, "read_text", read)
    assert json.loads(path.read_text()) == {"garage": {"state": "committed"}}
    assert any("cannot be read" in str(c) for c in opt.logger.warning.call_args_list)


def test_a_corrupt_commit_file_is_kept_aside_and_recorded_anew(tmp_path):
    """A commit file that is not JSON never will be: it is kept aside for
    diagnosis, and the remotes' commits are recorded anew, rather than never
    again."""
    from emhass.coordinator import backend

    opt = mock.MagicMock(fed_dry_run=False)
    path = tmp_path / "coordinator_remote_commits.json"
    path.write_text('{"garage": {"state": "committed"')  # cut short
    backend._write_remote_commits(opt, {"shed": {"state": "committed"}})
    assert json.loads(path.read_text()) == {"shed": {"state": "committed"}}
    aside = list(tmp_path.glob("coordinator_remote_commits.json.corrupt-*"))
    assert len(aside) == 1
    assert aside[0].read_text() == '{"garage": {"state": "committed"'
    # a list at the root is JSON, and not a record of commits: kept aside too
    path.write_text("[]")
    backend._write_remote_commits(opt, {"shed": {"state": "committed"}})
    assert json.loads(path.read_text()) == {"shed": {"state": "committed"}}
    aside = list(tmp_path.glob("coordinator_remote_commits.json.corrupt-*"))
    assert len(aside) == 2
    assert "[]" in {a.read_text() for a in aside}


def test_a_participants_commit_log_is_never_written_over_when_unreadable(tmp_path, monkeypatch):
    """The participant's commit log: missing, a new log; not JSON, kept aside
    and a new log; not readable now, no new commit until it can be read, so
    the only record of the plan that runs is never written over."""
    from emhass.coordinator.remote import CommitLog, CommitNotRecorded

    path = tmp_path / "participant_commits.json"
    assert CommitLog(path).begin("a", [1.0])[1]  # missing: a new log
    path.write_text("[{")
    log = CommitLog(path)
    assert log.begin("b", [1.0])[1]
    assert list(tmp_path.glob("participant_commits.json.corrupt-*"))
    read = pathlib.Path.read_text

    def refused(self, *a, **k):
        if self == path:
            raise PermissionError("not now")
        return read(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "read_text", refused)
    unread = CommitLog(path)
    with pytest.raises(CommitNotRecorded, match="cannot be read"):
        unread.begin("c", [1.0])
    assert json.loads(read(path))[0]["commit_id"] == "b"  # never written over
    monkeypatch.setattr(pathlib.Path, "read_text", read)
    assert unread.begin("c", [1.0])[1]  # readable again: read back, then recorded
    assert unread.get("b") is not None


def test_a_commit_log_that_is_valid_json_but_no_list_is_kept_aside(tmp_path):
    """Valid JSON that is not a list of records is as unreadable as broken
    JSON: kept aside, never silently written over."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    path.write_text('{"a": 1}')
    assert CommitLog(path).begin("b", [1.0])[1]
    aside = list(tmp_path.glob("participant_commits.json.corrupt-*"))
    assert len(aside) == 1
    assert aside[0].read_text() == '{"a": 1}'


def test_a_commit_log_unreadable_at_start_up_is_resumed_once_readable(tmp_path, monkeypatch):
    """Not readable when EMHASS starts: read again when next asked, and its
    last commit taken up then, not only after a restart or new params (here
    its plan was never kept, so it is ended as never published). Meanwhile
    a coordinator asking about it is told to try again, never "no such
    commit"."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("a", [1.0])
    log.end("a", "accepted", "")
    read = pathlib.Path.read_text

    def refused(self, *a, **k):
        if self == path:
            raise PermissionError("not now")
        return read(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "read_text", refused)
    unread = CommitLog(path)
    assert unread.latest(running=True) is None
    assert unread.unreadable
    stepper = participant_api.PlanStepper()
    monkeypatch.setattr(participant_api, "commit_log", lambda conf: unread)
    params = {"retrieve_hass_conf": {}, "optim_conf": {}}
    participant_api._resume({"data_path": str(tmp_path)}, params, mock.MagicMock(), stepper, None)
    assert stepper.resumed is None  # tried again next time
    service = ParticipantService(lambda: {}, lambda window: _Fixed(), None, log=unread)
    status, problem = service.handle("GET", "/v1/commit/a", {}, None)
    assert status == 503
    assert "cannot be read" in problem["detail"]
    monkeypatch.setattr(pathlib.Path, "read_text", read)
    participant_api._resume({"data_path": str(tmp_path)}, params, mock.MagicMock(), stepper, None)
    assert not unread.unreadable
    assert unread.get("a")["state"] == "refused"  # taken up: no plan of it was kept
    assert service.handle("GET", "/v1/commit/a", {}, None)[0] == 200


def test_a_superseded_commit_keeps_only_its_plans_digest():
    """A commit older than the latest that ran keeps its plan's digest, not
    the plan, so the log stays small whatever the horizon; a resend of it is
    still told apart from another plan by that digest."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    service = _service(lambda p, a: ("accepted", ""), log=log)
    log.begin("q1", list(_PLAN), _HORIZON)
    log.end("q1", "accepted", "")
    log.begin("later", [0.0])
    log.end("later", "accepted", "")
    old = log.records()[0]
    assert old["commit_id"] == "q1"
    assert old["plan_kw"] is None
    assert isinstance(old["plan_sha"], str)
    assert log.latest()["plan_kw"] == [0.0]  # the latest that ran: whole
    status, again = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 200
    assert again["commit_id"] == "q1"
    status, problem = service.handle("POST", "/v1/commit", {}, _commit_body([2.0, 0.0]))
    assert status == 409
    assert "another plan_kw" in problem["detail"]


def test_the_commit_that_ran_last_keeps_its_plan_whatever_order_it_was_recorded_in():
    """Two commits waiting for the slot run in either order: the one that took
    it last is the latest, and keeps its plan whole; the one it ran over keeps
    only its digest."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    log.begin("b", [1.0])
    log.begin("c", [2.0])
    assert log.started("c")
    log.end("c", "accepted", "")
    assert log.started("b")
    log.end("b", "accepted", "")
    assert log.latest(running=True)["commit_id"] == "b"
    assert log.get("b")["plan_kw"] == [1.0]
    assert log.get("c")["plan_kw"] is None
    assert log.get("c")["plan_sha"]


def test_a_commit_publishing_over_the_one_before_is_the_latest_and_read_back_so(tmp_path):
    """B waited for the slot while A ran, then took it: while B publishes it is
    the latest (A's plan is the one before it), and if EMHASS stops then, B is
    read back as the latest, cut off, with its plan whole - never put behind
    A and stripped. A commit still waiting for the slot is never the latest
    of a plan it runs."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("a", [0.5])
    assert log.started("a")
    log.begin("b", [1.0])
    assert log.latest(running=True)["commit_id"] == "a"  # b waits: a's plan runs
    log.end("a", "accepted", "")
    assert log.started("b")
    assert log.latest(running=True)["commit_id"] == "b"
    after = CommitLog(path)  # EMHASS stopped while b published
    last = after.latest(running=True)
    assert last["commit_id"] == "b"
    assert last["interrupted"]
    assert last["plan_kw"] == [1.0]
    assert after.get("a")["plan_kw"] == [0.5]  # the one before, kept whole


def test_a_commit_still_waiting_for_the_slot_at_a_stop_is_read_back_refused(tmp_path):
    """EMHASS stops while a publishes and b waits for the slot: b never ran,
    so it is read back refused, and a is the latest, cut off, its plan
    whole."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("a", [0.5])
    assert log.started("a")
    log.begin("b", [1.0])
    after = CommitLog(path)
    assert after.get("b")["state"] == "refused"
    assert "took the slot" in after.get("b")["reason"]
    last = after.latest(running=True)
    assert last["commit_id"] == "a"
    assert last["interrupted"]
    assert last["plan_kw"] == [0.5]


def test_a_running_record_of_an_older_version_is_read_back_cut_off(tmp_path):
    """A running record written before `started` existed may have published:
    read back as cut off (partial), never as refused."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("a", [1.0])
    records = json.loads(path.read_text())
    del records[0]["started"]
    path.write_text(json.dumps(records))
    a = CommitLog(path).get("a")
    assert a["state"] == "partial"
    assert a["interrupted"]
    assert a["plan_kw"] == [1.0]


def test_a_start_that_cannot_be_saved_is_read_back_as_never_run(tmp_path):
    """The slot taken but its start not saved (nor the drop after it): on
    disk it still waits for the slot, so a restart reads it back refused,
    and the slot is released."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    released = []
    service = _service(
        lambda p, a: ("accepted", ""),
        begin=lambda: ("ok", lambda: released.append(1)),
        log=log,
    )
    begin = log.begin

    def begin_then_fail_saves(*a, **k):
        out = begin(*a, **k)
        log._save = lambda: False  # the disk is full from here on
        return out

    log.begin = begin_then_fail_saves
    with time_machine.travel("2026-11-21T09:50:00+00:00"):
        status, problem = service.handle("POST", "/v1/commit", {}, _commit_body())
        assert status == 409
        assert released == [1]
        assert log.get("q1") is None
        assert CommitLog(path).get("q1")["state"] == "refused"


def test_an_outcome_with_fields_json_cannot_hold_is_still_recorded(tmp_path):
    """Its host's own fields that cannot be saved are left out, and only
    those: the commit's outcome is on disk, and later commits are saved too."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("a", [1.0])
    assert log.started("a")
    log.end(
        "a",
        "accepted",
        "",
        {"held_slot": np.int64(0), "when": pd.Timestamp("2026-11-29"), "plan_stamp": "s1"},
    )
    on_disk = {r["commit_id"]: r for r in json.loads(path.read_text())}
    assert on_disk["a"]["state"] == "accepted"
    assert on_disk["a"]["plan_stamp"] == "s1"
    assert "when" not in on_disk["a"]
    assert "held_slot" not in on_disk["a"]
    assert log.begin("b", [1.0])[1]
    assert "b" in {r["commit_id"] for r in json.loads(path.read_text())}


def test_an_outcome_kept_in_memory_when_the_disk_fails_keeps_its_fields(tmp_path):
    """The disk failing, not its fields: the outcome and its host's fields
    stay in memory, for a later save to write."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog(tmp_path / "participant_commits.json")
    log.begin("a", [1.0])
    assert log.started("a")
    log._save = lambda: False  # the disk is full
    log.end("a", "accepted", "", {"plan_stamp": "s1"})
    assert log.get("a")["state"] == "accepted"
    assert log.get("a")["plan_stamp"] == "s1"


def test_a_field_that_cannot_be_saved_never_outlasts_a_disk_failure(tmp_path):
    """Fields that cannot be saved, while the disk fails too: once the disk
    is back, commits are saved again, never refused for good."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("a", [1.0])
    assert log.started("a")
    save = log._save
    log._save = lambda: False  # the disk is full
    log.end("a", "accepted", "", {"held_slot": np.int64(0)})
    log._save = save  # and freed
    assert log.begin("b", [1.0])[1]
    on_disk = {r["commit_id"]: r for r in json.loads(path.read_text())}
    assert on_disk["a"]["state"] == "accepted"
    assert "b" in on_disk


def test_a_hosts_fields_never_replace_a_records_own(tmp_path):
    """A host's field named like one of the record's own is never written:
    annotating with one is refused, and an outcome leaves it out. The record
    is still read, pruned and read back as it was."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    r0 = log.begin("a", [1.0])[0]
    assert log.started("a")
    assert log.annotate("a", {"received_ts": "x", "plan_stamp": "s1"}) is False
    assert "plan_stamp" not in log.get("a")  # none of it added
    log.end("a", "accepted", "", {"received": "x", "updated": "x", "signatures": ["mine"]})
    assert [r["commit_id"] for r in log.records()] == ["a"]
    again = CommitLog(path).get("a")
    assert again["state"] == "accepted"
    assert again["signatures"] == []
    assert again["received"] == r0["received"]
    assert again["updated"] != "x"


def test_a_hosts_value_is_kept_as_it_was_saved(tmp_path):
    """A value its host changes after handing it over never reaches the
    record, so it can never make a later save fail; annotating with one
    that cannot be saved is refused."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("a", [1.0])
    assert log.started("a")
    info = {"prefix": "garage_"}
    log.end("a", "accepted", "", {"info": info})
    info["bad"] = np.int64(1)
    assert log.get("a")["info"] == {"prefix": "garage_"}
    assert log.begin("b", [1.0])[1]
    assert log.annotate("b", {"plan_stamp": np.int64(3)}) is False


def test_a_current_record_naming_no_commit_is_no_verdict():
    """A record with a state that names no commit says nothing of this one;
    only a first-draft answer (accepted, no state) names none."""
    from emhass.coordinator.remote import _a_record

    assert not _a_record({"state": "refused"}, "q")
    assert _a_record({"state": "refused", "commit_id": "q"}, "q")
    assert _a_record({"accepted": True}, "q")


def test_a_hosts_value_that_is_not_strict_json_is_left_out(tmp_path):
    """NaN or infinity anywhere in a host's field: that field is left out,
    the others kept, and the file stays strict JSON."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("a", [1.0])
    assert log.started("a")
    log.end("a", "accepted", "", {"info": {"v": float("nan")}, "plan_stamp": "s1"})
    text = path.read_text()
    assert "NaN" not in text
    a = {r["commit_id"]: r for r in json.loads(text)}["a"]
    assert a["plan_stamp"] == "s1"
    assert "info" not in a


@pytest.mark.parametrize("bad", [[{}], "mixed"])
def test_a_list_with_a_record_it_cannot_read_is_kept_aside(tmp_path, bad):
    """A list holding a record that cannot be read: the file is copied aside
    as it was, and the records that can be read are kept."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    if bad == "mixed":
        good = CommitLog(path)
        good.begin("a", [1.0])
        bad = [*json.loads(path.read_text()), {"commit_id": 3}]
    path.write_text(json.dumps(bad))
    log = CommitLog(path)
    aside = list(tmp_path.glob("participant_commits.json.corrupt-*"))
    assert len(aside) == 1
    assert json.loads(aside[0].read_text()) == bad
    assert [r["commit_id"] for r in log.records()] == [
        r["commit_id"] for r in bad if isinstance(r.get("commit_id"), str)
    ]
    assert log.begin("b", [1.0])[1]


def test_every_commit_since_the_last_that_ran_whole_outlives_its_keeping_time(tmp_path):
    """c ran whole, then a was cut off (its plan kept and stepped), then b
    was cut off before its plan was kept: until a resume decides, a may be
    what runs, so it is kept however old, and whole."""
    import time

    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    old = time.time() - 7200
    rec = lambda cid, state, **k: {  # noqa: E731
        "version": SCHEMA_VERSION,
        "commit_id": cid,
        "state": state,
        "reason": "",
        "plan_kw": [1.0],
        "horizon": None,
        "received_ts": old,
        "terms": None,
        "signatures": [],
        **k,
    }
    path.write_text(
        json.dumps(
            [
                rec("c", "accepted"),
                rec("a", "partial", interrupted=True),
                rec("b", "running", started=True, received_ts=time.time()),
            ]
        )
    )
    log = CommitLog(path, keep_s=3600)
    assert [r["commit_id"] for r in log.records()] == ["c", "a", "b"]
    assert log.get("a")["plan_kw"] == [1.0]


def test_the_plan_its_stepper_follows_is_kept_whole():
    """b ran after a, but the stepper still follows a: a keeps its plan, so
    describe's active commit can be counted by a coordinator."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    for cid in ("a", "b"):
        log.begin(cid, [1.0])
        assert log.started(cid)
        log.end(cid, "partial" if cid == "b" else "accepted", "")
    log.pinned = lambda: "a"
    log.records()  # pruned: a is before the latest that ran, yet kept whole
    assert log.get("a")["plan_kw"] == [1.0]
    log.pinned = lambda: "b"
    log.records()
    assert log.get("a")["plan_kw"] is None
    assert log.get("a")["plan_sha"]


def test_a_start_that_cannot_be_saved_is_undone_in_memory():
    """Its start not saved: not marked started, nor moved last, so no one
    sees it as the commit that runs."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    log.begin("a", [1.0])
    log.begin("b", [1.0])
    log._save = lambda: False
    assert not log.started("a")
    assert [r["commit_id"] for r in log.records()] == ["a", "b"]
    assert log.get("a")["started"] is False


def test_a_resume_that_could_not_read_is_tried_again_with_no_participant_api(monkeypatch):
    """The commit log unreadable at start-up: the resume is tried again in
    the background, served or not, and stops once it has run."""
    pending = iter([False])  # read after its own try: resumed
    ran = []

    async def params(conf):
        return {}

    monkeypatch.setattr(web_server, "RESUME_RETRY_S", 0.0)
    monkeypatch.setattr(participant_api, "resume_pending", lambda conf: next(pending))
    monkeypatch.setattr(participant_api, "read_params", params)
    monkeypatch.setattr(participant_api, "resume_steps", lambda *a: ran.append(1))
    asyncio.run(web_server._retry_resume())
    assert ran == [1]
    assert web_server._resume_retry["task"] is None


def test_a_duplicate_commit_to_a_participant_that_runs_no_plans_is_checked():
    """No commit callback: a second POST of the query with another plan is
    refused (409) even in the race, never handed the first one's record."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    service = ParticipantService(
        lambda: {"key": "fixed", "max_power_kw": 1.0}, lambda window: _Fixed(), None, log=log
    )
    service.handle("POST", "/v1/baseline", {"Query-Id": "q1"}, json.dumps(_HORIZON).encode())
    begin = log.begin

    def the_other_post_first(cid, plan_kw, horizon=None):
        begin(cid, [1.0000008, 0.0], horizon)  # valid, not the same
        return begin(cid, plan_kw, horizon)

    log.begin = the_other_post_first
    with time_machine.travel("2026-11-21T09:50:00+00:00"):
        status, problem = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 409
    assert "another plan_kw" in problem["detail"]


def test_a_resend_gets_the_same_answer_before_and_after_compaction():
    """One rule, kept plan or digest: an exact resend matches, a plan off by
    more than its rounding does not, either way."""
    from emhass.coordinator.remote import _plan_digest, _same_plan

    kept, compacted = (
        {"plan_kw": [1.0, 0.0]},
        {"plan_kw": None, "plan_sha": _plan_digest([1.0, 0.0])},
    )
    for plan, same in (([1.0, 0.0], True), ([1.0000006, 0.0], False)):
        assert _same_plan(np.array(plan), kept) is same
        assert _same_plan(np.array(plan), compacted) is same


def test_a_record_with_a_plan_it_cannot_read_is_kept_aside(tmp_path):
    """A record whose plan is not a list of numbers: the file is copied
    aside, and the record kept by its id without its plan, never left to
    fail every start."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    good = CommitLog(path)
    for cid in ("x", "y"):
        good.begin(cid, [1.0])
        assert good.started(cid)
        good.end(cid, "accepted", "")
    records = json.loads(path.read_text())
    records[0]["plan_kw"], records[0]["plan_sha"] = [None], None
    path.write_text(json.dumps(records))
    log = CommitLog(path)
    assert [r["commit_id"] for r in log.records()] == ["x", "y"]  # x known, without its plan
    assert log.get("x")["plan_lost"]
    assert log.get("y")["plan_kw"] == [1.0]
    assert list(tmp_path.glob("participant_commits.json.corrupt-*"))


def test_a_resume_retry_goes_on_after_a_failure(tmp_path, monkeypatch):
    """A resume that raises is not taken for one that ran: it stays pending,
    so the retry tries again (the real stepper's marker, not a stand-in)."""
    calls = []
    conf = {"data_path": str(tmp_path)}

    async def params(c):
        return {"retrieve_hass_conf": {}, "optim_conf": {}}

    def broken(c):
        calls.append(1)
        if len(calls) == 1:
            raise PermissionError("not now")
        return CommitLog(tmp_path / participant_api.COMMIT_LOG_FILE)

    from emhass.coordinator.remote import CommitLog

    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server, "RESUME_RETRY_S", 0.0)
    monkeypatch.setattr(participant_api, "read_params", params)
    monkeypatch.setattr(participant_api, "commit_log", broken)
    with pytest.raises(PermissionError):
        participant_api.resume_steps(conf, {"retrieve_hass_conf": {}, "optim_conf": {}}, logger)
    assert participant_api.resume_pending(conf)  # not taken for one that ran
    asyncio.run(web_server._retry_resume())
    assert calls == [1, 1]
    assert not participant_api.resume_pending(conf)


def test_a_resume_retry_goes_on_while_its_params_file_is_absent(tmp_path, monkeypatch):
    """No params file at one try (being saved, say): the retry goes on, and
    resumes once the file is there."""
    reads, resumed = [], []
    conf = {"data_path": str(tmp_path)}

    async def params(c):
        reads.append(1)
        return None if len(reads) < 3 else {"retrieve_hass_conf": {}, "optim_conf": {}}

    def resume(*a):
        resumed.append(1)

    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server, "RESUME_RETRY_S", 0.0)
    monkeypatch.setattr(participant_api, "read_params", params)
    monkeypatch.setattr(participant_api, "resume_steps", resume)
    monkeypatch.setattr(participant_api, "resume_pending", lambda c: not resumed)
    asyncio.run(web_server._retry_resume())
    assert reads == [1, 1, 1]
    assert resumed == [1]


def test_a_resume_that_keeps_failing_never_stops_the_participant_api(data_path, monkeypatch):
    """A committed plan that cannot be resumed, every time: the participant
    API is still built and serves, and the resume stays pending."""
    from emhass.coordinator.remote import CommitLog

    def broken(self, running=False):
        raise OSError("the data folder is failing")

    monkeypatch.setattr(CommitLog, "latest_known", broken)
    ec = _conf(data_path)
    for _ in range(2):
        service = participant_api.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
        assert service is not None
    assert participant_api.resume_pending(ec)


def test_a_plan_whose_stepping_cannot_start_is_not_taken_for_followed(monkeypatch):
    """follow failing to start its thread leaves nothing taken for followed,
    so a later resume tries again rather than "stepping it already"."""
    stepper = participant_api.PlanStepper()

    class NoThread:
        def __init__(self, *a, **k):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    import types

    fake = types.SimpleNamespace(Thread=NoThread, Lock=threading.Lock, Event=threading.Event)
    monkeypatch.setattr(participant_api, "threading", fake)  # this module's threads only
    res = pd.DataFrame(
        {"P_deferrable0": [1.0]}, index=pd.date_range(_now(), periods=1, freq="30min")
    )
    params = {"retrieve_hass_conf": {"optimization_time_step": 30}, "optim_conf": {}}
    with pytest.raises(RuntimeError):
        stepper.follow("c1", "s1", {}, params, res, logger)
    assert stepper.view()[1] is None


def test_a_commit_whose_stepping_cannot_start_is_stepped_by_the_next_resume(data_path, monkeypatch):
    """Accepted, but its stepping could not start: the next resume, with the
    same params, is not skipped as already done, so it steps the commit."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    ec = _conf(data_path)

    async def accepted(*a, **k):
        return "accepted", ""

    monkeypatch.setattr(pa, "publish_commit", accepted)
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    stepper = pa.plan_stepper(ec)
    assert not pa.resume_pending(ec)  # resumed with these params

    def no_thread(*a, **k):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(stepper, "follow", no_thread)
    service.log.begin("c1", [1.0], _HORIZON)
    service.log.started("c1")
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    hooked = []
    monkeypatch.setattr(pa, "resume_pending_hook", lambda: hooked.append(1))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert out[0] == "accepted"
    assert pa.resume_pending(ec)
    assert hooked == [1]
    service.log.end("c1", out[0], out[1], out[2])  # as the worker records it
    monkeypatch.undo()  # its thread starts now
    monkeypatch.setattr(pa, "_publish_now", lambda *a: ("accepted", ""))
    pa.resume_steps(ec, _params(ec, **GARAGE), logger)
    assert stepper.view()[1] == "c1"
    assert not pa.resume_pending(ec)
    stepper.stop()


def test_a_record_with_a_state_must_name_its_commit():
    """Any state at all, even null, makes it a current record: one naming no
    commit is no verdict on this one."""
    from emhass.coordinator.remote import _a_record

    assert not _a_record({"accepted": False, "state": None}, "q")
    assert _a_record({"accepted": False}, "q")


def test_describe_says_it_cannot_tell_while_a_commit_is_not_read_back():
    """A commit that may run, its plan not read back yet: describe answers
    503, never "runs no committed plan", so a coordinator holds its record."""
    from emhass.coordinator.remote import CommitLog, CommitUnknown

    def unknown():
        raise CommitUnknown("what it runs cannot be told now")

    service = ParticipantService(
        lambda: {}, lambda window: _Fixed(), None, log=CommitLog(), active=unknown
    )
    status, problem = service.handle("GET", "/v1/describe", {}, None)
    assert status == 503
    assert "cannot be told" in problem["detail"]


def test_an_accepted_commit_not_read_back_is_unknown_not_absent(tmp_path, monkeypatch):
    """After a restart, an accepted commit whose plan cannot be read back:
    what runs is unknown (CommitUnknown), not nothing."""
    from emhass.coordinator.remote import CommitLog, CommitUnknown

    conf = {"data_path": str(tmp_path)}
    log = CommitLog(tmp_path / participant_api.COMMIT_LOG_FILE)
    live = {"step_minutes": 30.0, "slots": 48, "start": _now().isoformat()}
    log.begin("c1", [1.0], live)
    assert log.started("c1")
    log.end("c1", "accepted", "")
    stepper = participant_api.PlanStepper()
    monkeypatch.setattr(participant_api, "plan_stepper", lambda c: stepper)
    stepper.resumed = None  # its resume could not read the plan back
    with pytest.raises(CommitUnknown):
        participant_api._known_active_commit(conf, log, stepper)
    stepper.resumed = b"resumed"
    assert participant_api._known_active_commit(conf, log, stepper) is None
    # its plan over: no reason to keep a coordinator out
    log._records["c1"]["horizon"] = {
        "step_minutes": 30.0,
        "slots": 2,
        "start": "2026-01-01T00:00:00+00:00",
    }
    stepper.resumed = None
    # its plan is over: reported as its record has it, never "runs none"
    assert participant_api._known_active_commit(conf, log, stepper)["commit_id"] == "c1"


def test_a_cut_off_commit_stays_cut_off_until_its_plan_runs(data_path, monkeypatch):
    """A commit read back as cut off keeps that mark until its stepping has
    started, so the plan before it is kept meanwhile."""
    import emhass.participant_api as pa
    from emhass.coordinator.remote import CommitLog

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    res = pd.DataFrame(
        {"P_deferrable0": 1000.0}, index=pd.date_range(_now(), periods=4, freq="30min")
    )
    path = pa.committed_plan_path(ec, "a")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(res.to_csv(index_label="timestamp"))
    plan_store.record(data_path, plan_store.serialize(res), "2026-10-24T22:00:01Z", "1.0")
    log = CommitLog(data_path / pa.COMMIT_LOG_FILE)
    log.begin("a", [1.0], _HORIZON)
    assert log.started("a")
    stamp = plan_store.stamp(plan_store.read(data_path))
    log.end("a", "partial", "", {"plan_stamp": stamp, "interrupted": True})
    monkeypatch.setattr(pa, "_commit_logs", {data_path / pa.COMMIT_LOG_FILE: log})
    stepper = pa.PlanStepper()

    def no_thread(*a, **k):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(stepper, "follow", no_thread)
    with pytest.raises(RuntimeError):
        pa._resume(ec, params, logger, stepper, None)
    assert log.get("a")["interrupted"] is True


def test_a_resume_retry_is_scheduled_when_its_params_cannot_be_read(monkeypatch):
    """The params unreadable at start-up: a retry is scheduled, not given up."""

    async def unreadable(conf):
        raise OSError("not now")

    started = []
    monkeypatch.setattr(web_server, "_web_workers", lambda: 1)
    monkeypatch.setattr(participant_api, "read_params", unreadable)

    async def fake_retry():
        started.append(1)

    monkeypatch.setattr(web_server, "_retry_resume", fake_retry)
    monkeypatch.setitem(web_server._resume_retry, "task", None)

    async def run():
        await web_server._resume_participant_steps()
        await asyncio.sleep(0)

    asyncio.run(run())
    assert started == [1]


def test_a_known_commit_whose_plan_cannot_be_read_is_kept_by_its_id(tmp_path):
    """Its plan damaged in the file: the commit is still known by its id (its
    state answered, not "no such commit"), and a resend of it is refused."""
    from emhass.coordinator.remote import CommitLog, _same_plan

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("q1", [1.0])
    assert log.started("q1")
    log.end("q1", "accepted", "")
    records = json.loads(path.read_text())
    records[0]["plan_kw"] = [None]
    path.write_text(json.dumps(records))
    again = CommitLog(path)
    q1 = again.get("q1")
    assert q1["state"] == "accepted"
    assert q1["plan_kw"] is None
    assert q1["plan_lost"]
    assert not _same_plan(np.array([1.0]), q1)
    assert list(tmp_path.glob("participant_commits.json.corrupt-*"))
    import shutil

    with mock.patch.object(shutil, "copy2", side_effect=AssertionError("copied aside again")):
        assert CommitLog(path).get("q1")["plan_lost"]  # read back as it was saved


def test_a_followed_commit_whose_record_lost_its_plan_is_unknown(data_path, monkeypatch):
    """Its plan file read back and stepped, but its record's plan lost: what
    it runs is unknown to a coordinator, never sent as no plan at all."""
    from emhass.coordinator.remote import CommitLog, CommitUnknown

    conf = {"data_path": data_path}
    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0", origin="commit:c1")
    log = CommitLog()
    log.begin("c1", [1.0], {"step_minutes": 30.0, "slots": 48, "start": _now().isoformat()})
    assert log.started("c1")
    log.end("c1", "accepted", "")
    log._records["c1"].update(plan_kw=None, plan_sha=None, plan_lost=True)
    stepper = participant_api.PlanStepper()
    stepper.following, stepper.resumed = "c1", b"resumed"
    stepper.stamp = plan_store.stamp(plan_store.read(data_path))  # its own plan, still
    monkeypatch.setattr(participant_api, "plan_stepper", lambda c: stepper)
    with pytest.raises(CommitUnknown):
        participant_api._known_active_commit(conf, log, stepper)
    log._records["c1"]["horizon"] = {
        "step_minutes": 30.0,
        "slots": 2,
        "start": "2026-01-01T00:00:00+00:00",
    }
    over = participant_api._known_active_commit(conf, log, stepper)  # its plan is over
    assert over["commit_id"] == "c1"  # reported, marked lost
    assert over["plan_lost"]


def test_a_plan_of_its_own_ends_a_commit_whose_plan_cannot_be_read(data_path, monkeypatch):
    """A plan of this EMHASS's own saved since the commit: the commit ends
    for good even when its own plan file cannot be read, never left
    pending (and describe 503) for ever."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    before = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(
        data_path, monkeypatch, [("b", "accepted", {"plan_stamp": before})]
    )
    plan_store.record(data_path, [], "2026-11-21T12:00:00Z", "1.0")  # its own run since
    pa.committed_plan_path(ec, "b").write_text("not a plan")
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert followed == []
    assert log.get("b")["superseded"]
    assert stepper.resumed is not None


def test_a_supersession_describe_sees_is_written_to_the_log(data_path):
    """describe finding a plan of this EMHASS's own since the followed commit
    records it, as the stepper's own end does: a later look never takes that
    commit for one that may still run."""
    from emhass.coordinator.remote import CommitLog

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    stamp = plan_store.stamp(plan_store.read(data_path))
    log = CommitLog()
    log.begin("x", [1.0])
    assert log.started("x")
    log.end("x", "accepted", "", {"plan_stamp": stamp})
    stepper = participant_api.PlanStepper()
    stepper.following, stepper.stamp = "x", stamp
    plan_store.record(data_path, [], "2026-11-21T12:00:00Z", "1.0")  # its own run
    assert participant_api._active_commit(log, stepper, data_path) is None
    assert log.get("x")["superseded"] is True


def test_an_empty_saved_plan_is_a_lost_plan(tmp_path):
    """A saved plan with no slots is no plan: kept by its id as lost, never
    reported as a plan that draws nothing."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("q1", [1.0])
    assert log.started("q1")
    log.end("q1", "accepted", "")
    path.write_text(path.read_text().replace('"plan_kw": [1.0]', '"plan_kw": []'))
    q1 = CommitLog(path).get("q1")
    assert q1["plan_kw"] is None
    assert q1["plan_lost"]


def test_a_record_whose_age_cannot_be_read_still_ages_out(tmp_path, monkeypatch):
    """A receipt time that is no number (NaN in a damaged file): the record is
    kept, by its id, and aged from when it was read back, so it is pruned in
    time rather than never."""
    import time

    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("q1", [1.0])
    assert log.started("q1")
    log.end("q1", "refused", "")
    log.begin("q2", [1.0])
    assert log.started("q2")
    log.end("q2", "accepted", "")
    records = json.loads(path.read_text())
    records[0]["received_ts"] = float("nan")
    path.write_text(json.dumps(records))
    again = CommitLog(path, keep_s=3600)
    assert again.get("q1")["state"] == "refused"
    later = time.time() + 7200
    monkeypatch.setattr(time, "time", lambda: later)
    assert [r["commit_id"] for r in again.records()] == ["q2"]


def test_a_resume_under_way_is_pending():
    """While a resume runs (it has not yet followed the commit), what runs is
    not settled: describe may not say "runs none" then."""
    stepper = participant_api.PlanStepper()
    stepper.resumed = b"key"
    conf = {"data_path": "x"}
    with mock.patch.object(participant_api, "plan_stepper", lambda c: stepper):
        assert not participant_api.resume_pending(conf)
        with stepper.resume_lock:
            assert participant_api.resume_pending(conf)


def test_a_coordinator_keeps_its_record_of_a_remote_whose_plan_was_lost():
    """A remote reports its active commit with plan_lost: the coordinator
    keeps what it saved of that commit, and holds its power from it, rather
    than taking the remote for one that runs nothing."""
    import types

    from emhass.coordinator import backend
    from emhass.coordinator.remote import commit_view

    url = "http://garage:5000/participant"
    saved_record = {
        **_record([2.0, 2.0]),
        "url": url,
        "steps": True,
        "max_power_kw": 10.0,
        "commit_id": "c1",
    }
    saved = {"garage": dict(saved_record)}
    lost = commit_view(
        {
            "commit_id": "c1",
            "state": "accepted",
            "plan_kw": None,
            "plan_lost": True,
            "horizon": saved_record["horizon"],
        }
    )
    assert lost["plan_lost"] is True
    assert lost["plan_kw"] is None
    rp = types.SimpleNamespace(
        key="garage", url=url, active_commit=lost, features=["plan_steps"], max_power_kw=10.0
    )
    window = _at("2026-11-21T10:30:00+00:00", 2)
    running = {}
    backend._heard(mock.MagicMock(fed_dry_run=True), running, saved, rp, window)
    assert saved["garage"] == saved_record  # kept as it was
    held = backend._carried(saved_record, window, True, 10.0)
    assert running["garage"].tolist() == held.tolist()


def test_a_commit_whose_plan_was_lost_is_answered_and_never_run_again(tmp_path):
    """Through the API: GET answers its state, and a resend of it gets 503
    (its plan cannot be compared, which is no proof of another plan): the
    coordinator then asks for its outcome, and it never runs twice."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("q1", list(_PLAN), _HORIZON)
    assert log.started("q1")
    log.end("q1", "accepted", "")
    path.write_text(path.read_text().replace('"plan_kw": [1.0, 0.0]', '"plan_kw": [null, 0.0]'))
    service = _service(lambda p, a: ("accepted", ""), log=CommitLog(path))
    status, record = service.handle("GET", "/v1/commit/q1", {}, None)
    assert status == 200
    assert record["state"] == "accepted"
    assert record["plan_lost"] is True
    status, problem = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 503
    assert "ask for its outcome" in problem["detail"]
    # sent for another horizon: a conflict, its plan lost or not
    other = {
        "version": SCHEMA_VERSION,
        "horizon": {**_HORIZON, "slots": 3},
        "plan_kw": [1.0, 0.0, 0.0],
        "query_id": "q1",
    }
    status, problem = service.handle("POST", "/v1/commit", {}, json.dumps(other).encode())
    assert status == 409
    assert "another horizon" in problem["detail"]


@pytest.mark.parametrize("runs_plans", [True, False])
def test_a_matching_duplicate_in_the_race_gets_the_existing_record(runs_plans):
    """Two POSTs of one commit with the same plan, the other recorded first:
    the second gets that record back, and is not run by this POST."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    ran = []
    commit = (lambda p, a: ran.append(1) or ("accepted", "")) if runs_plans else None
    service = ParticipantService(
        lambda: {"key": "fixed", "max_power_kw": 1.0}, lambda window: _Fixed(), commit, log=log
    )
    service.handle("POST", "/v1/baseline", {"Query-Id": "q1"}, json.dumps(_HORIZON).encode())
    begin = log.begin

    def the_other_post_first(cid, plan_kw, horizon=None):
        begin(cid, list(_PLAN), horizon)  # the same plan, recorded first
        return begin(cid, plan_kw, horizon)

    log.begin = the_other_post_first
    with time_machine.travel("2026-11-21T09:50:00+00:00"):
        status, record = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 202
    assert record["commit_id"] == "q1"
    assert record["state"] == "running"
    assert ran == []  # the first POST's record, not run again by this one


def _live_accepted_log():
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    log.begin("c1", [1.0], {"step_minutes": 30.0, "slots": 48, "start": _now().isoformat()})
    assert log.started("c1")
    log.end("c1", "accepted", "")
    return log


def test_a_resume_that_ends_while_describe_reads_is_still_unknown(tmp_path, monkeypatch):
    """A resume pending when describe starts and done by the time it checks:
    what runs is still unknown to that describe, never "runs none"."""
    from emhass.coordinator.remote import CommitUnknown

    conf = {"data_path": str(tmp_path)}
    log, stepper = _live_accepted_log(), participant_api.PlanStepper()
    read = {"done": False}

    def active(*a):  # the resume follows the commit and ends as the record is read
        read["done"] = True
        stepper.following = "c1"
        return None

    monkeypatch.setattr(participant_api, "resume_pending", lambda c: not read["done"])
    monkeypatch.setattr(participant_api, "_active_commit", active)
    with pytest.raises(CommitUnknown):
        participant_api._known_active_commit(conf, log, stepper)


def test_a_plan_its_stepper_ended_is_not_unknown_during_a_resume(tmp_path, monkeypatch):
    """The stepper knows the commit ended (its record could not say so): a
    resume under way is no reason to call what runs unknown."""
    conf = {"data_path": str(tmp_path)}
    log, stepper = _live_accepted_log(), participant_api.PlanStepper()
    stepper.following, stepper.superseded, stepper.resumed = "c1", True, b"key"
    monkeypatch.setattr(participant_api, "plan_stepper", lambda c: stepper)
    with stepper.resume_lock:
        assert participant_api._known_active_commit(conf, log, stepper) is None


@pytest.mark.parametrize("ids", [False, True])
def test_a_lost_plan_is_held_from_the_saved_record_only_when_it_is_that_commit(ids):
    """The coordinator's saved record is of another commit (a later commit's
    record was not saved): the lost plan is not held from it, and the record
    is dropped, so a later run that cannot reach the remote does not hold it
    either. With ids saved, a commit of the same horizon is told apart too."""
    import types

    from emhass.coordinator import backend

    url = "http://garage:5000/participant"
    saved_record = {**_record([2.0, 2.0]), "url": url, "steps": True, "max_power_kw": 10.0}
    horizon = saved_record["horizon"]
    if ids:
        saved_record["commit_id"] = "c1"  # same horizon, another commit
    else:
        horizon = {"step_minutes": 30.0, "slots": 2, "start": "2026-11-21T11:00:00+00:00"}
    saved = {"garage": dict(saved_record)}
    lost = {
        "commit_id": "c2",
        "state": "accepted",
        "plan_kw": None,
        "plan_lost": True,
        "horizon": horizon,
    }
    rp = types.SimpleNamespace(
        key="garage", url=url, active_commit=lost, features=["plan_steps"], max_power_kw=10.0
    )
    window = _at("2026-11-21T10:30:00+00:00", 2)
    assert backend._held_plan(rp, "garage", url, window, saved) is None
    running = {}
    backend._heard(mock.MagicMock(fed_dry_run=True), running, saved, rp, window)
    assert "garage" not in saved  # not what it runs: dropped
    assert backend._held_plan(None, "garage", url, window, saved) is None


def test_a_lost_plan_is_held_at_the_slot_its_remote_reports():
    """The remote reports the slot Home Assistant holds (held_slot): the
    coordinator holds that value from its saved record, and saves it."""
    import types

    from emhass.coordinator import backend

    url = "http://garage:5000/participant"
    saved_record = {
        **_record([2.0, 7.0]),
        "url": url,
        "steps": True,
        "max_power_kw": 10.0,
        "commit_id": "c1",
    }
    saved = {"garage": dict(saved_record)}
    lost = {
        "commit_id": "c1",
        "state": "accepted",
        "plan_kw": None,
        "plan_lost": True,
        "horizon": saved_record["horizon"],
        "held_slot": 0,
    }
    rp = types.SimpleNamespace(
        key="garage", url=url, active_commit=lost, features=["plan_steps"], max_power_kw=10.0
    )
    after = _at("2026-11-21T11:30:00+00:00", 2)  # past the plan's end
    assert backend._held_plan(rp, "garage", url, after, saved).tolist() == [2.0, 2.0]
    running = {}
    backend._heard(mock.MagicMock(fed_dry_run=True), running, saved, rp, after)
    assert saved["garage"]["held_slot"] == 0
    assert backend._held_plan(None, "garage", url, after, saved).tolist() == [2.0, 2.0]


@pytest.mark.parametrize("ts", [None, "x"])
def test_a_record_with_no_receipt_time_is_kept_by_its_id(tmp_path, ts):
    """No usable receipt time (null, not a number): kept by its id and
    state, and aged from when it was read back."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("q1", [1.0])
    assert log.started("q1")
    log.end("q1", "accepted", "")
    records = json.loads(path.read_text())
    records[0]["received_ts"] = ts
    path.write_text(json.dumps(records))
    q1 = CommitLog(path).get("q1")
    assert q1["state"] == "accepted"
    assert isinstance(q1["received_ts"], float)


@pytest.mark.parametrize("started", [None, "yes"])
def test_only_an_explicit_not_started_reads_back_as_never_run(tmp_path, started):
    """A running record read back: refused only if it says it never took the
    slot (started: false); a missing or unreadable mark may have published."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    CommitLog(path).begin("q1", [1.0])
    records = json.loads(path.read_text())
    records[0]["started"] = started
    path.write_text(json.dumps(records))
    q1 = CommitLog(path).get("q1")
    assert q1["state"] == "partial"
    assert q1["interrupted"]


def test_a_resume_left_pending_by_a_request_is_retried_in_the_background(monkeypatch):
    """A request's resume could not read what it needed: the bounded retry
    is scheduled from there too, one task at a time."""
    started = []

    async def fake_retry():
        started.append(1)

    monkeypatch.setattr(participant_api, "resume_pending", lambda c: True)
    monkeypatch.setattr(web_server, "emhass_conf", {"data_path": "x"})
    monkeypatch.setattr(web_server, "_retry_resume", fake_retry)
    monkeypatch.setitem(web_server._resume_retry, "task", None)

    async def run():
        web_server._ensure_resume_retry()
        web_server._ensure_resume_retry()  # one task at a time
        await asyncio.sleep(0)

    asyncio.run(run())
    assert started == [1]


def test_a_cut_off_commit_is_settled_only_by_its_first_publish(data_path, monkeypatch):
    """Resumed after a stop, a cut-off commit stays marked cut off once its
    stepping starts, and is settled only when a slot of it is published."""
    import emhass.participant_api as pa
    from emhass.coordinator.remote import CommitLog

    ec = _conf(data_path)
    res = pd.DataFrame(
        {"P_deferrable0": 1000.0}, index=pd.date_range(_now(), periods=4, freq="30min")
    )
    path = pa.committed_plan_path(ec, "a")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(res.to_csv(index_label="timestamp"))
    plan_store.record(data_path, plan_store.serialize(res), "2026-10-24T22:00:01Z", "1.0")
    log = CommitLog(data_path / pa.COMMIT_LOG_FILE)
    log.begin("a", [1.0], _HORIZON)
    assert log.started("a")
    stamp = plan_store.stamp(plan_store.read(data_path))
    log.end("a", "partial", "", {"plan_stamp": stamp, "interrupted": True})
    monkeypatch.setattr(pa, "_commit_logs", {data_path / pa.COMMIT_LOG_FILE: log})
    stepper = pa.PlanStepper()
    calls = {}
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: calls.update(k) or True)
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert log.get("a")["interrupted"] is True  # started, nothing published yet
    calls["on_published"]()
    assert log.get("a")["interrupted"] is False


def test_a_held_slot_the_remote_no_longer_reports_is_dropped():
    """The remote reports no held slot now (its last slot was published since):
    the coordinator's saved one is dropped, and the plan's last value held."""
    from emhass.coordinator import backend

    saved = {**_record([2.0, 7.0]), "held_slot": 0}
    assert "held_slot" not in backend._with_held_slot(saved, {"plan_lost": True})
    assert backend._with_held_slot(saved, {"held_slot": 1})["held_slot"] == 1


def _stepping_now(data_path):
    case = _StepperCase(data_path)
    case.res.index = pd.date_range(
        pd.Timestamp.now(tz="UTC").floor("30min"), periods=4, freq="30min"
    )
    plan_store.record(data_path, plan_store.serialize(case.res), "2026-11-21T10:00:00Z", "1.0")
    return case, plan_store.stamp(plan_store.read(data_path))


def test_on_published_is_called_once_after_the_first_accepted_publish(data_path):
    """The real stepper: refused publishes do not count; the first accepted
    one calls on_published, once."""
    from emhass.participant_api import PlanStepper

    case, stamp = _stepping_now(data_path)
    stepper = PlanStepper()
    stepper.RETRY_S = 0.05
    n, fired, done = {"pub": 0}, [], threading.Event()

    def publish(*a):
        n["pub"] += 1
        if n["pub"] < 3:
            return "partial", "refused"
        done.set()
        return "accepted", ""

    stepper.follow(
        "a",
        stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        publish=publish,
        now_first=True,
        on_published=lambda: fired.append(n["pub"]),
    )
    assert done.wait(5)
    threading.Event().wait(0.2)
    stepper.stop()
    assert stepper.join(5)
    assert fired == [3]


def test_on_published_is_never_called_for_another_generations_publish(data_path):
    """A publish recorded under another generation never calls it."""
    from emhass.participant_api import PlanStepper

    case, stamp = _stepping_now(data_path)
    stepper = PlanStepper()
    stepper.RETRY_S = 0.05
    stepper._published = (5, 0)  # another generation's
    fired = []
    stepper.follow(
        "a",
        stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        publish=lambda *a: ("partial", "no"),
        now_first=True,
        on_published=lambda: fired.append(1),
    )
    threading.Event().wait(0.4)
    stepper.stop()
    assert stepper.join(5)
    assert fired == []


def test_two_corrupt_files_in_one_second_are_both_kept_aside(tmp_path, monkeypatch):
    """Two corrupt versions recovered within one second: each copy kept, for
    the commit log and for the coordinator's commit file alike."""
    import time

    from emhass.coordinator import backend
    from emhass.coordinator.remote import CommitLog

    monkeypatch.setattr(time, "time", lambda: 1_800_000_000.0)
    path = tmp_path / "participant_commits.json"
    for bad in ("[{", "{"):
        path.write_text(bad)
        CommitLog(path)
    assert len(list(tmp_path.glob("participant_commits.json.corrupt-*"))) == 2
    opt = mock.MagicMock(fed_dry_run=False)
    commits = tmp_path / "coordinator_remote_commits.json"
    for bad in ('{"a": ', '{"b": '):
        commits.write_text(bad)
        backend._write_remote_commits(opt, {"shed": {"state": "committed"}})
    assert len(list(tmp_path.glob("coordinator_remote_commits.json.corrupt-*"))) == 2


def test_a_plan_whose_length_is_not_its_horizons_is_a_lost_plan(tmp_path):
    """A saved plan of another length than its horizon's slots is damaged:
    kept by its id as lost, never reported as the plan."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("q1", list(_PLAN), _HORIZON)
    assert log.started("q1")
    log.end("q1", "accepted", "")
    path.write_text(path.read_text().replace('"plan_kw": [1.0, 0.0]', '"plan_kw": [1.0]'))
    q1 = CommitLog(path).get("q1")
    assert q1["plan_kw"] is None
    assert q1["plan_lost"]


def test_a_lost_plan_is_never_held_from_a_record_saved_without_its_id():
    """A saved record with no commit id (saved before ids were kept) is not
    shown to be the lost commit, even with the same horizon: not held."""
    import types

    from emhass.coordinator import backend

    url = "http://garage:5000/participant"
    saved = {"garage": {**_record([2.0, 2.0]), "url": url, "steps": True, "max_power_kw": 10.0}}
    lost = {
        "commit_id": "c2",
        "state": "accepted",
        "plan_kw": None,
        "plan_lost": True,
        "horizon": saved["garage"]["horizon"],
    }
    rp = types.SimpleNamespace(
        key="garage", url=url, active_commit=lost, features=["plan_steps"], max_power_kw=10.0
    )
    window = _at("2026-11-21T10:30:00+00:00", 2)
    assert backend._held_plan(rp, "garage", url, window, saved) is None
    # and it is dropped: a commit it cannot be shown to be is never held later
    running = {}
    backend._heard(mock.MagicMock(fed_dry_run=True), running, saved, rp, window)
    assert "garage" not in saved
    assert "garage" not in running


def test_a_resumed_commit_is_unknown_until_it_is_published_again(tmp_path, monkeypatch):
    """A commit cut off by a stop and followed again: what runs is unknown
    until a slot of it is published again (Home Assistant may hold the plan
    before it); once published, it is reported."""
    from emhass.coordinator.remote import CommitUnknown

    conf = {"data_path": str(tmp_path)}
    log = _live_accepted_log()
    log._records["c1"]["interrupted"] = True
    stepper = participant_api.PlanStepper()
    stepper.following, stepper.resumed = "c1", b"key"
    monkeypatch.setattr(participant_api, "plan_stepper", lambda c: stepper)
    monkeypatch.setattr(participant_api, "_active_commit", lambda *a: log.get("c1"))
    with pytest.raises(CommitUnknown):
        participant_api._known_active_commit(conf, log, stepper)
    log._records["c1"]["interrupted"] = False  # published again
    assert participant_api._known_active_commit(conf, log, stepper)["commit_id"] == "c1"


def _ended_horizon():
    """A horizon of two slots that ended an hour ago."""
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=2)
    return {"step_minutes": 30.0, "slots": 2, "start": start.isoformat()}


def test_an_interrupted_commit_past_its_horizon_is_not_the_held_plan(tmp_path, monkeypatch):
    """A commit cut off before it published, its horizon over: not reported as
    what runs (Home Assistant never got it), so a coordinator does not carry
    it. The plan that ran whole before it is reported, and with none before
    it the answer is none: a replacement commit is not blocked by 503. A plan
    that did publish is still reported after its horizon."""
    import types

    from emhass.coordinator import backend
    from emhass.coordinator.remote import CommitLog, commit_view

    conf = {"data_path": str(tmp_path)}
    horizon = _ended_horizon()
    log = CommitLog()
    log.begin("a", [2.0, 2.0], horizon)
    assert log.started("a")
    log.end("a", "accepted", "")
    log.begin("b", [7.0, 9.0], horizon)
    assert log.started("b")
    log.end(
        "b", "partial", "EMHASS stopped while it was publishing this plan", {"interrupted": True}
    )
    stepper = participant_api.PlanStepper()
    stepper.following, stepper.resumed = "b", b"key"
    monkeypatch.setattr(participant_api, "plan_stepper", lambda c: stepper)
    monkeypatch.setattr(participant_api, "_active_commit", lambda *a: log.get("b"))
    held = participant_api._known_active_commit(conf, log, stepper)
    assert held["commit_id"] == "a"
    assert held["plan_kw"] == [2.0, 2.0]
    url = "http://garage:5000/participant"
    rp = types.SimpleNamespace(
        key="garage",
        url=url,
        active_commit=commit_view(held),
        features=["plan_steps"],
        max_power_kw=10.0,
    )
    # a window after the plan ended: Home Assistant keeps the last published value
    window = _at((pd.Timestamp(horizon["start"]) + pd.Timedelta(hours=2)).isoformat(), 2)
    saved, running = {}, {}
    backend._heard(mock.MagicMock(fed_dry_run=True), running, saved, rp, window)
    assert saved["garage"]["commit_id"] == "a"
    assert saved["garage"]["plan_kw"] == [2.0, 2.0]
    assert running["garage"].tolist() == [2.0, 2.0]  # the plan that was published, not b's 9

    # nothing ran whole before it: not reported, and not a 503
    only = CommitLog()
    only.begin("b", [7.0, 9.0], horizon)
    assert only.started("b")
    only.end("b", "partial", "", {"interrupted": True})
    monkeypatch.setattr(participant_api, "_active_commit", lambda *a: only.get("b"))
    assert participant_api._known_active_commit(conf, only, stepper) is None

    # its plan file cannot be read, and the commit was never confirmed published
    stepper.resumed = None
    monkeypatch.setattr(participant_api, "_active_commit", lambda *a: None)
    assert participant_api._known_active_commit(conf, only, stepper) is None
    monkeypatch.setattr(participant_api, "_active_commit", lambda *a: log.get("b"))
    stepper.resumed = b"key"
    assert participant_api._known_active_commit(conf, log, stepper)["commit_id"] == "a"

    # a plan that did publish is still the held plan after its horizon
    published = CommitLog()
    published.begin("a", [2.0, 2.0], horizon)
    assert published.started("a")
    published.end("a", "accepted", "")
    monkeypatch.setattr(participant_api, "_active_commit", lambda *a: published.get("a"))
    assert participant_api._known_active_commit(conf, published, stepper)["commit_id"] == "a"


@pytest.mark.parametrize("slots", [4, 1])  # 1: its current slot is its last
def test_a_settle_that_cannot_be_saved_is_tried_again_within_its_slot(data_path, slots):
    """on_published returning False (its record not saved) is called again
    within the same slot, the plan's final slot included, never by
    publishing again for it."""
    from emhass.participant_api import PlanStepper

    case, stamp = _stepping_now(data_path)
    # started a minute ago: its current slot has most of its time left
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta("1min")
    case.res = case.res.iloc[:slots]
    case.res.index = pd.date_range(start, periods=slots, freq="30min")
    stepper = PlanStepper()
    stepper.RETRY_S = 0.05
    pubs, calls, done = [], [], threading.Event()

    def publish(*a):
        pubs.append(1)
        return "accepted", ""

    def settle():
        calls.append(len(pubs))
        if len(calls) >= 3:
            done.set()
            return True
        return False  # not saved: tried again

    stepper.follow(
        "a",
        stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        publish=publish,
        now_first=True,
        on_published=settle,
    )
    done.wait(10)
    stepper.stop()
    assert stepper.join(5)
    assert done.is_set()  # within the slot, after its publish
    assert calls[:3] == [1, 1, 1]
    assert len(pubs) == 1  # never published again for it


def test_params_are_read_off_the_event_loop(tmp_path, monkeypatch):
    """read_params reads its file in a thread, not on the event loop."""
    threads = []
    monkeypatch.setattr(
        participant_api, "_read_params_now", lambda c: threads.append(threading.get_ident())
    )

    async def run():
        await participant_api.read_params({"data_path": str(tmp_path)})
        return threading.get_ident()

    loop_thread = asyncio.run(run())
    assert threads
    assert threads[0] != loop_thread


def test_an_unreadable_plan_file_after_its_horizon_keeps_the_held_power(tmp_path, monkeypatch):
    """The participant's plan file cannot be read and its horizon is over: it
    reports its commit as its record has it; the coordinator saves that and,
    when the remote cannot be reached next, still holds its final value."""
    import types

    from emhass.coordinator import backend
    from emhass.coordinator.remote import CommitLog, commit_view

    conf = {"data_path": str(tmp_path)}
    log = CommitLog()
    over = {"step_minutes": 30.0, "slots": 2, "start": "2026-01-01T00:00:00+00:00"}
    log.begin("c1", [2.0, 7.0], over)
    assert log.started("c1")
    log.end("c1", "accepted", "")
    stepper = participant_api.PlanStepper()
    stepper.resumed = None  # its plan file could not be read back
    monkeypatch.setattr(participant_api, "plan_stepper", lambda c: stepper)
    active = commit_view(participant_api._known_active_commit(conf, log, stepper))
    assert active["commit_id"] == "c1"
    assert active["plan_kw"] == [2.0, 7.0]
    url = "http://garage:5000/participant"
    rp = types.SimpleNamespace(
        key="garage", url=url, active_commit=active, features=["plan_steps"], max_power_kw=10.0
    )
    window = _at("2026-01-01T03:00:00+00:00", 2)
    saved, running = {}, {}
    backend._heard(mock.MagicMock(fed_dry_run=True), running, saved, rp, window)
    assert running["garage"].tolist() == [7.0, 7.0]  # its final value, held
    # its next baseline fails: the remote cannot be reached
    assert backend._held_plan(None, "garage", url, window, saved).tolist() == [7.0, 7.0]


def test_the_slot_recorded_is_the_row_publish_data_posted(data_path, monkeypatch):
    """A slot boundary passed while the publish was set up: the slot recorded
    as published is the row publish-data posted, by its own clock, not the
    one `now` picked before it."""
    import emhass.participant_api as pa

    case = _StepperCase(data_path)

    def posted_later(ec, params, res, lg, row_at=None):
        row_at.append(res.index[2])  # publish-data's clock: the next slot
        return "accepted", ""

    monkeypatch.setattr(pa, "_publish_now", posted_later)
    out = case.stepper.tick(
        case.gen,
        case.stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        None,
        None,
        pd.Timestamp("2026-11-21T10:40:00Z"),
    )
    assert out == "published"
    assert case.stepper._published == (case.gen, 2)
    # a publish that names no row: the slot `now` picks, as before
    assert case.tick("2026-11-21T10:40:00Z") == "published"
    assert case.stepper._published == (case.gen, 1)
    assert pa._row_slot(case.res.index, "2026-11-21T10:10:00Z") is None
    assert pa._row_slot(case.res.index, pd.Timestamp("2026-11-21T10:00:00")) is None  # naive


def test_publish_reports_the_row_publish_data_returned(data_path, monkeypatch):
    """`_publish` gives back the time of the row publish-data returned (the
    one it posted); a refused publish gives none."""
    import emhass.participant_api as pa

    case = _StepperCase(data_path)
    rh = mock.MagicMock()
    rh.close = mock.AsyncMock()
    monkeypatch.setattr(pa, "set_input_data_dict", mock.AsyncMock(return_value={"rh": rh}))
    monkeypatch.setattr(pa, "publish_data", mock.AsyncMock(return_value=case.res.iloc[[2]]))
    row_at = []
    out = asyncio.run(pa._publish(case.ec, case.params, case.res, logger, row_at=row_at))
    assert out == ("accepted", "")
    assert row_at == [case.res.index[2]]
    monkeypatch.setattr(pa, "publish_data", mock.AsyncMock(return_value=None))
    row_at = []
    out = asyncio.run(pa._publish(case.ec, case.params, case.res, logger, row_at=row_at))
    assert out[0] == "refused"
    assert row_at == []
    # the time budget ran out after a post: the row came back, entities were
    # not all posted, and that is not an accepted publish
    late = case.res.iloc[[2]]
    late.attrs["entities_not_posted"] = 3
    rh.post_data = mock.AsyncMock(return_value=mock.Mock(ok=True))

    async def budget_ran_out(idd, *a, **k):
        await idd["rh"].post_data()
        return late

    monkeypatch.setattr(pa, "publish_data", budget_ran_out)
    row_at = []
    out = asyncio.run(pa._publish(case.ec, case.params, case.res, logger, row_at=row_at))
    assert out[0] == "partial"
    assert row_at == []


def test_a_settle_never_holds_up_the_next_slots_publish(data_path):
    """A resume mid-slot whose record save stalls and then fails: the save
    runs off the publishing path, so the next slot is published on time (at
    its boundary, plus the stepper's one second)."""
    from emhass.participant_api import PlanStepper

    case, stamp = _stepping_now(data_path)
    nxt = pd.Timestamp.now(tz="UTC") + pd.Timedelta(seconds=5)
    case.res.index = pd.date_range(nxt - pd.Timedelta("30min"), periods=4, freq="30min")
    stepper = PlanStepper()
    stepper.RETRY_S = 0.05
    pubs, second, unstall = [], threading.Event(), threading.Event()

    def publish(*a):
        pubs.append(pd.Timestamp.now(tz="UTC"))
        if len(pubs) >= 2:
            second.set()
        return "accepted", ""

    def stalled():
        unstall.wait(20)  # a stalled data volume, past the next boundary
        return False  # and then not saved

    stepper.follow(
        "a",
        stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        publish=publish,
        now_first=True,
        on_published=stalled,
    )
    second.wait(10)
    unstall.set()
    stepper.stop()
    assert stepper.join(5)
    assert second.is_set()
    # on time: the boundary's one-second offset, and a scheduling tolerance
    assert nxt <= pubs[1] < nxt + pd.Timedelta(seconds=3)


def test_a_settle_is_tried_again_after_its_slot_and_plan_end(data_path):
    """A settle still not saved when the plan's final slot ends is tried
    again after it (a store that recovers late), never by publishing again."""
    from emhass.participant_api import PlanStepper

    case, stamp = _stepping_now(data_path)
    end = pd.Timestamp.now(tz="UTC") + pd.Timedelta(seconds=2)
    case.res = case.res.iloc[:1]
    case.res.index = pd.date_range(end - pd.Timedelta("30min"), periods=1, freq="30min")
    stepper = PlanStepper()
    stepper.RETRY_S = 0.2
    pubs, calls, done = [], [], threading.Event()

    def publish(*a):
        pubs.append(1)
        return "accepted", ""

    def settle():
        calls.append(pd.Timestamp.now(tz="UTC"))
        if calls[-1] > end:  # the store recovers only after the plan ended
            done.set()
            return True
        return False

    stepper.follow(
        "a",
        stamp,
        case.ec,
        case.params,
        case.res,
        logger,
        publish=publish,
        now_first=True,
        on_published=settle,
    )
    done.wait(10)
    stepper.stop()
    assert stepper.join(5)
    assert done.is_set()
    assert len(pubs) == 1


def test_a_settle_ends_with_a_newer_commit(data_path):
    """A settle that is never saved stops being tried once another commit is
    followed: it never runs on behind it."""
    from emhass.participant_api import PlanStepper

    case, stamp = _stepping_now(data_path)
    stepper = PlanStepper()
    stepper.RETRY_S = 0.05
    calls, tried = [], threading.Event()

    def settle():
        calls.append(1)
        tried.set()
        return False

    def publish(*a):
        return "accepted", ""

    kw = {"publish": publish, "now_first": True}
    stepper.follow("a", stamp, case.ec, case.params, case.res, logger, on_published=settle, **kw)
    assert tried.wait(10)
    stepper.follow("b", stamp, case.ec, case.params, case.res, logger, **kw)
    time.sleep(0.3)
    n = len(calls)
    time.sleep(0.3)
    stepper.stop()
    assert stepper.join(5)
    assert len(calls) == n  # not tried again once b is followed


def test_held_starts_from_the_row_the_commit_posted(data_path):
    """An accepted commit's held slot is the row its publish posted, not the
    slot the clock is in when it is followed (a boundary passed between)."""
    from emhass.coordinator.remote import CommitLog
    from emhass.participant_api import PlanStepper

    case, stamp = _stepping_now(data_path)
    # three slots, the plan ending in a moment: the clock is in its last slot
    end = pd.Timestamp.now(tz="UTC") + pd.Timedelta(seconds=1)
    case.res = case.res.iloc[:3]
    case.res.index = pd.date_range(end - pd.Timedelta("90min"), periods=3, freq="30min")
    horizon = {"step_minutes": 30.0, "slots": 3, "start": case.res.index[0].isoformat()}

    def held_slot(published_at):
        stepper = PlanStepper()
        stepper.log = log = CommitLog()
        log.begin("a", [1.0, 2.0, 3.0], horizon)
        assert log.started("a")
        log.end("a", "accepted", "")
        stepper.follow(
            "a",
            stamp,
            case.ec,
            case.params,
            case.res,
            logger,
            publish=lambda *a: ("refused", "not now"),  # nothing published after it
            published_at=published_at,
        )
        assert stepper.join(5)  # its plan's last slot under way: ended at once
        return log.get("a").get("held_slot", "never noted")

    assert held_slot(case.res.index[1]) == 1  # the row posted: held after the plan ends
    assert held_slot(None) == "never noted"  # its row not known: never the clock's slot


def test_a_service_that_cannot_be_started_is_logged_out_of_the_action_log(data_path, monkeypatch):
    """The participant API's own start-up failure is logged through its child
    logger, so it never reaches the action log."""
    import logging as _logging

    async def fails():
        raise RuntimeError("boom")

    seen = []

    class Seen(_logging.Handler):
        def emit(self, record):
            if "could not be started" in record.getMessage():
                seen.append(record.name)

    handler = Seen(_logging.WARNING)
    root = web_server.app.logger
    root.addHandler(handler)  # a child's records reach it by propagation
    web_server.participant_logger.addHandler(handler)
    monkeypatch.setattr(web_server.participant_logger, "propagate", False)
    monkeypatch.setattr(web_server, "_participant_service_for_params", fails)
    # Other test modules raise the "emhass" logger to CRITICAL; a warning must still be emitted.
    level = web_server.participant_logger.level
    web_server.participant_logger.setLevel(_logging.WARNING)
    params = _params(_conf(data_path), **GARAGE)
    try:
        status, body = _client_get(data_path, params, "/participant/v1/describe", token=TOKEN)
    finally:
        root.removeHandler(handler)
        web_server.participant_logger.removeHandler(handler)
        web_server.participant_logger.setLevel(level)
    assert status == 503
    assert "could not be started" in body["detail"]
    assert seen == [web_server.participant_logger.name]


def test_a_failed_follow_from_a_thread_starts_the_retry_on_the_loop(tmp_path, monkeypatch):
    """The hook the web server sets, called from a commit's worker thread,
    starts the background retry on the server's loop; after serving it is
    cleared."""
    import emhass.participant_api as pa

    started = []

    async def retry():
        started.append(1)

    monkeypatch.setattr(web_server, "_retry_resume", retry)
    monkeypatch.setattr(web_server, "_resume_retry", {"task": None})
    monkeypatch.setattr(web_server, "emhass_conf", {"data_path": tmp_path})
    monkeypatch.setattr(web_server, "is_connected", lambda: False)
    monkeypatch.setattr(pa, "resume_pending", lambda c: True)
    monkeypatch.setattr(pa, "read_params", mock.AsyncMock(return_value=None))
    monkeypatch.setattr(pa, "resume_pending_hook", None)

    async def run():
        await web_server._resume_participant_steps()
        started.clear()  # a retry scheduled at start-up, if any: not this one
        web_server._resume_retry["task"] = None
        t = threading.Thread(target=pa.resume_pending_hook)
        t.start()
        t.join()
        for _ in range(50):
            await asyncio.sleep(0.01)
            if started:
                break
        await web_server.after_serving()

    asyncio.run(run())
    assert started == [1]
    assert pa.resume_pending_hook is None


def test_a_resume_while_a_commit_runs_is_decided_once_it_ends(tmp_path, monkeypatch):
    """A commit still publishing: the resume waits for its outcome (it may
    be refused, and the plan before it then runs on) rather than counting
    as done."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog(tmp_path / participant_api.COMMIT_LOG_FILE)
    log.begin("c2", [1.0])
    assert log.started("c2")
    monkeypatch.setattr(participant_api, "commit_log", lambda conf: log)
    conf = {"data_path": str(tmp_path)}
    participant_api.resume_steps(conf, {"retrieve_hass_conf": {}, "optim_conf": {}}, logger)
    assert participant_api.resume_pending(conf)


def test_a_plan_value_too_large_for_a_float_is_kept_aside(tmp_path):
    """A damaged file with a huge integer in a plan: copied aside, never a
    crash at every start."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    CommitLog(path).begin("x", [1.0])
    path.write_text(path.read_text().replace("[1.0]", "[" + "9" * 400 + "]"))
    x = CommitLog(path).get("x")
    assert x["plan_kw"] is None  # known by its id, without its plan
    assert x["plan_lost"]
    assert list(tmp_path.glob("participant_commits.json.corrupt-*"))


def test_a_commit_sent_again_while_the_log_is_unreadable_is_told_to_wait(tmp_path, monkeypatch):
    """Sent again while its record cannot be read: it may have run, so 503,
    never a refusal (409) that a coordinator reads as "nothing ran"."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    CommitLog(path).begin("q1", list(_PLAN), _HORIZON)
    read = pathlib.Path.read_text

    def refused(self, *a, **k):
        if self == path:
            raise PermissionError("not now")
        return read(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "read_text", refused)
    service = _service(lambda p, a: ("accepted", ""), log=CommitLog(path))
    status, problem = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 503
    assert "cannot be read" in problem["detail"]


def test_a_commit_that_cannot_be_recorded_as_started_never_runs():
    """Its slot taken but its start not on disk: a restart would not know it
    ran, so it is dropped, the slot released, and the coordinator told."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    released, ran = [], []
    service = _service(
        lambda p, a: ran.append(1) or ("accepted", ""),
        begin=lambda: ("ok", lambda: released.append(1)),
        log=log,
    )
    log.started = lambda cid: False
    with time_machine.travel("2026-11-21T09:50:00+00:00"):
        status, problem = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 409
    assert "could not start" in problem["detail"]
    assert log.get("q1") is None
    assert released == [1]
    assert not ran


def test_describe_says_it_cannot_tell_while_its_commit_log_is_unreadable(tmp_path, monkeypatch):
    """describe never says "runs no committed plan" when its commit log cannot
    be read: 503, so a coordinator holds what it saved of this remote."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("a", [1.0])
    log.end("a", "accepted", "")
    read = pathlib.Path.read_text

    def refused(self, *a, **k):
        if self == path:
            raise PermissionError("not now")
        return read(self, *a, **k)

    monkeypatch.setattr(pathlib.Path, "read_text", refused)
    service = ParticipantService(lambda: {}, lambda window: _Fixed(), None, log=CommitLog(path))
    assert service.handle("GET", "/v1/describe", {}, None)[0] == 503
    monkeypatch.setattr(pathlib.Path, "read_text", read)
    status, d = service.handle("GET", "/v1/describe", {}, None)
    assert status == 200
    assert d["active_commit"]["commit_id"] == "a"


def test_a_refused_commit_keeps_only_its_plans_digest_even_with_none_that_ran():
    """A refused commit never runs: only its digest is kept, even in a log
    where no commit ever ran."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    for cid in ("a", "b"):
        log.begin(cid, [1.0] * 288)
        log.end(cid, "refused", "busy")
    log.begin("c", [3.0])  # still running: whole
    assert [r["plan_kw"] for r in log.records()] == [None, None, [3.0]]


def test_the_plan_before_an_interrupted_commit_is_kept_whole(tmp_path):
    """A commit cut off by a stop may have run nothing: the one that ran
    whole before it keeps its plan, which its host may still run."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    for cid, plan in (("a", [0.5]), ("b", [1.0])):
        log.begin(cid, plan)
        log.end(cid, "accepted", "")
    log.begin("c", [2.0])
    log.started("c")  # publishing when EMHASS stops
    after = CommitLog(path)
    assert after.get("c")["state"] == "partial"
    assert after.get("c")["interrupted"]
    assert after.get("b")["plan_kw"] == [1.0]
    assert after.get("c")["plan_kw"] == [2.0]
    assert after.get("a")["plan_kw"] is None


def test_a_superseded_commit_is_told_apart_by_its_digest_after_a_restart(tmp_path):
    """Read back after a restart, a record that keeps only its digest still
    answers a resend of its own plan, and refuses another."""
    from emhass.coordinator.remote import CommitLog

    path = tmp_path / "participant_commits.json"
    log = CommitLog(path)
    log.begin("q1", list(_PLAN), _HORIZON)
    log.end("q1", "accepted", "")
    log.begin("later", [0.0])
    log.end("later", "accepted", "")
    service = _service(lambda p, a: ("accepted", ""), log=CommitLog(path))
    assert service.log.get("q1")["plan_kw"] is None
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[0] == 200
    status, problem = service.handle("POST", "/v1/commit", {}, _commit_body([2.0, 0.0]))
    assert status == 409
    assert "another plan_kw" in problem["detail"]


def test_a_commits_verdict_is_taken_only_from_its_own_record():
    """A status answer naming another commit says nothing of this one: not
    known (it may run), never this commit's refusal."""
    from emhass.coordinator.remote import RemoteParticipant

    def transport(method, url, headers, data):
        if url.endswith("/v1/describe"):
            return 200, (
                b'{"version": 1, "kinds": ["price_response"], "max_power_kw": 1.0, '
                b'"features": ["commit_status"]}'
            )
        if method == "POST":
            return 202, json.dumps({"commit_id": "q", "state": "running"}).encode()
        return 200, json.dumps({"commit_id": "other", "state": "refused"}).encode()

    rp = RemoteParticipant(
        "r", "http://127.0.0.1:1", PlanWindow(30, 2, "x"), transport=transport, commit_wait_s=0.3
    )
    ok, why = rp.commit({"query_id": "q"}, np.zeros(2))
    assert ok is None, why


def test_a_duplicate_commit_with_another_plan_is_refused_even_in_the_race():
    """Two POSTs of one query_id with different plans: whichever records it
    second is refused (409), even when it loses the race to create the
    record, not handed the first plan's record."""
    from emhass.coordinator.remote import CommitLog

    log = CommitLog()
    service = _service(lambda p, a: ("accepted", ""), log=log)
    begin = log.begin

    def the_other_post_first(cid, plan_kw, horizon=None):
        begin(cid, [1.0000008, 0.0], horizon)  # the other POST's plan: valid, not the same
        return begin(cid, plan_kw, horizon)

    log.begin = the_other_post_first
    status, problem = service.handle("POST", "/v1/commit", {}, _commit_body())
    assert status == 409
    assert "another plan_kw" in problem["detail"]


def test_a_held_slot_holds_from_the_last_slot_published():
    """The final slot was not published (held_slot 0): Home Assistant holds
    the first slot's value through the final slot as after the plan's end,
    never the final slot's."""
    from emhass.coordinator.backend import _carried

    rec = {**_record([1.0, 4.0]), "held_slot": 0}
    assert _carried(rec, _at("2026-11-21T10:30:00+00:00", 2), True).tolist() == [1.0, 1.0]
    assert _carried(_record([1.0, 4.0]), _at("2026-11-21T10:30:00+00:00", 2), True).tolist() == [
        4.0,
        4.0,
    ]


def test_the_commit_file_is_written_without_a_file_lock_when_none_exists(tmp_path, monkeypatch):
    """No file-locking primitive: written under this process's lock alone,
    said once, rather than never recorded."""
    from emhass import forecast
    from emhass.coordinator import backend

    for name in ("_fcntl", "_msvcrt"):
        monkeypatch.delattr(forecast, name, raising=False)
    monkeypatch.setattr(backend, "_warned_no_file_lock", False)
    opt = mock.MagicMock(fed_dry_run=False)
    backend._write_remote_commits(opt, {"garage": {"state": "committed"}})
    backend._write_remote_commits(opt, {"shed": {"state": "committed"}})
    stored = json.loads((tmp_path / "coordinator_remote_commits.json").read_text())
    assert set(stored) == {"garage", "shed"}
    warnings = [c for c in opt.logger.warning.call_args_list if "no file lock" in str(c)]
    assert len(warnings) == 1


def test_a_remote_token_that_is_this_emhass_participant_token_is_sent():
    """Two EMHASS coordinating each other with one token: the remote expects
    the value this EMHASS's participant_token holds, which it already has."""
    site = [
        {"id": "grid"},
        {
            "id": "elsewhere",
            "parent": "grid",
            "solver": {"url": "http://elsewhere.example/x", "token_secret": "garage_token"},
        },
    ]

    async def build(secrets):
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        return await build_params(EMHASS_CONF, secrets, config, logger)

    out = asyncio.run(build({"participant_token": "shared", "garage_token": "shared"}))
    assert out["retrieve_hass_conf"]["remote_tokens"] == {"garage_token": "shared"}


def test_two_plans_saved_in_one_second_are_told_apart(data_path, monkeypatch):
    """A commit's plan and a plan of this EMHASS's own saved within the same
    second share a generated_at: each save has its own plan_id, so the later
    one supersedes the commit - on resume and while stepping - and a plan
    saved before plan ids is still known by its generated_at."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0", origin="commit:b")
    own = plan_store.stamp(plan_store.read(data_path))
    assert own != "2026-11-21T10:00:00Z"
    ec, stepper, followed, log = _resume_case(
        data_path, monkeypatch, [("b", "accepted", {"plan_stamp": own})]
    )
    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")  # the same second
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert followed == []
    assert stepper.view()[3]
    case = _StepperCase(data_path)
    case.stepper.following = "c"
    case.stamp = plan_store.stamp(plan_store.read(data_path))
    plan_store.record(data_path, [], plan_store.read(data_path)["generated_at"], "1.0")
    assert case.tick("2026-11-21T10:30:01Z") == "stop"
    assert case.stepper.superseded
    assert plan_store.stamp({"generated_at": "2026-11-21T10:00:00Z"}) == "2026-11-21T10:00:00Z"


def test_a_commit_refused_while_publishing_keeps_no_plan_to_resume(data_path, monkeypatch):
    """publish_commit refuses it (its inputs cannot be built): its kept plan
    is removed, so a restart - its final record not saved, read back as
    running - finds nothing of it to step, with a fresh log and stepper."""
    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer
    from emhass.coordinator.remote import CommitLog

    ec = _conf(data_path)

    async def refusing(*a, **k):
        return "refused", "EMHASS could not build its inputs to publish"

    monkeypatch.setattr(pa, "publish_commit", refusing)
    resume = pa._resume
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    service.log.begin("c1", [1.0], _HORIZON)
    service.log.started("c1")  # on disk: running, holding the slot
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert out[0] == "refused"
    assert not pa.committed_plan_path(ec, "c1").exists()
    # the final record never saved: a restart reads it back as running
    again = CommitLog(data_path / pa.COMMIT_LOG_FILE)
    assert again.get("c1")["state"] == "partial"
    monkeypatch.setattr(pa, "_commit_logs", {data_path / pa.COMMIT_LOG_FILE: again})
    stepper = pa.PlanStepper()
    followed = []
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: followed.append(a[:2]))
    resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert followed == []
    assert again.get("c1")["state"] == "refused"


def test_a_commits_stamp_is_its_own_snapshots_not_one_saved_after_it(data_path, monkeypatch):
    """A command-line run (which the live-optimization lock does not hold
    back) saves a plan right after the commit's: the commit is stamped with
    its own snapshot's id, as saved, never with the plan read back after."""
    import emhass.participant_api as pa

    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    res = _a_plan(ec, params)
    snapshot = pa._record_optim_snapshot

    own = []

    def then_a_local_run(*a, **k):
        stamp = snapshot(*a, **k)
        own.append(stamp)
        plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")  # the CLI's
        return stamp

    monkeypatch.setattr(pa, "_record_optim_snapshot", then_a_local_run)
    stamps = []
    (state, why), _ = _commit(ec, params, res, [], on_recorded=stamps.append, origin="commit:c1")
    assert state == "accepted", why
    latest = plan_store.read(data_path)
    assert stamps == own  # its own snapshot's, exactly, once
    assert own[0] is not None
    assert stamps[0] != plan_store.stamp(latest)  # the latest is the local plan
    assert latest.get("origin") is None


class _Kept:
    """A participant whose one answer carries a plan to publish (detail)."""

    key, max_power_kw, modulating, onoff = "fixed", 1.0, False, True

    def __init__(self, res):
        self._answer = Answer(np.array([1.0, 0.0]), 0.0, np.zeros(3), detail=res)

    def baseline(self):
        return self._answer

    def respond(self, query):
        return self._answer


def test_a_refusal_whose_final_record_is_not_saved_is_never_resumed(data_path, monkeypatch):
    """Through the service's own commit flow: publish_commit refuses it, and
    the final record cannot be saved (the disk still says running). A
    restart, with a fresh log and stepper, finds no plan of it to step and
    ends it as refused."""
    import emhass.participant_api as pa
    from emhass.coordinator.remote import CommitLog

    ec = _conf(data_path)
    disk_full = {"on": False}
    replace = state_files.os.replace

    def replacing(*a, **k):
        if disk_full["on"]:
            raise OSError("disk full")
        return replace(*a, **k)

    async def refusing(*a, **k):
        disk_full["on"] = True  # from here on, no record is saved
        return "refused", "EMHASS could not build its inputs to publish"

    monkeypatch.setattr(state_files.os, "replace", replacing)
    monkeypatch.setattr(pa, "publish_commit", refusing)
    resume = pa._resume
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    built = pa.make_service(ec, _params(ec, **GARAGE), TOKEN, logger)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    service = ParticipantService(
        lambda: {"key": "fixed", "max_power_kw": 1.0},
        lambda window: _Kept(res),
        built._commit,
        log=built.log,
    )
    body = json.dumps(_HORIZON).encode()
    assert service.handle("POST", "/v1/baseline", {"Query-Id": "q1"}, body)[0] == 200
    assert service.handle("POST", "/v1/commit", {}, _commit_body())[0] == 202
    status, record = _until_final(service)
    assert record["state"] == "refused"  # as the coordinator is told
    disk_full["on"] = False
    stored = json.loads((data_path / pa.COMMIT_LOG_FILE).read_text())
    assert [r["state"] for r in stored if r["commit_id"] == "q1"] == ["running"]
    # the restart
    again = CommitLog(data_path / pa.COMMIT_LOG_FILE)
    monkeypatch.setattr(pa, "_commit_logs", {data_path / pa.COMMIT_LOG_FILE: again})
    stepper = pa.PlanStepper()
    followed = []
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: followed.append(a[:2]))
    resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert followed == []
    assert again.get("q1")["state"] == "refused"


# --------------------------------------------------------------------------
# CodeRabbit's review of 855e4e04
# --------------------------------------------------------------------------


@pytest.mark.parametrize("reported", [None, "older"])
def test_what_a_remote_reports_never_overwrites_a_newer_commit(tmp_path, reported):
    """Run A reads the garage's record, asks the garage; run B commits it
    meanwhile. A's reconciliation - forgetting the record (the garage reports
    none) or replacing it with what it reported - leaves B's newer commit."""
    from emhass.coordinator import backend

    opt = mock.MagicMock(fed_dry_run=False)
    path = tmp_path / "coordinator_remote_commits.json"
    first = {**_record([7.0]), "url": "http://g", "steps": True, "max_power_kw": 8.0}
    path.write_text(json.dumps({"garage": first}))
    saved = backend._read_remote_commits(opt)  # what run A read
    newer = {**_record([0.0]), "state": "committed", "url": "http://g"}
    backend._write_remote_commits(opt, {"garage": newer})  # run B's commit
    # what it reports differs from what A read (A would write it)
    active = None if reported is None else _record([5.0])
    rp = mock.MagicMock(key="garage", url="http://g", active_commit=active, max_power_kw=8.0)
    rp.features = frozenset({"plan_steps"})
    backend._heard(opt, {}, saved, rp, _at("2026-11-21T10:00:00+00:00"))
    assert json.loads(path.read_text()) == {"garage": newer}
    # with nothing newer, the reconciliation is made
    saved = backend._read_remote_commits(opt)
    rp.active_commit = None
    backend._heard(opt, {}, saved, rp, _at("2026-11-21T10:00:00+00:00"))
    assert json.loads(path.read_text()) == {}


def test_a_naive_horizon_start_is_utc_for_the_participant(data_path):
    """A naive horizon start is UTC, as everywhere in EMHASS (and in
    _same_horizon), never this EMHASS's local time."""
    import time_machine as travel

    params = _params(_conf(data_path), **GARAGE)
    params["retrieve_hass_conf"]["time_zone"] = "Europe/Paris"
    check = participant_api.current_slot_check(params)
    with travel.travel(pd.Timestamp("2026-11-21T10:07:00Z").to_pydatetime(), tick=False):
        utc = _now()
        check(PlanWindow(30, 48, utc.tz_convert("UTC").tz_localize(None).isoformat()))
        with pytest.raises(WindowRefused):
            # the same wall-clock time read as Paris: an hour off
            check(PlanWindow(30, 48, utc.tz_convert("Europe/Paris").tz_localize(None).isoformat()))


def test_a_resume_takes_the_stamp_and_origin_from_one_read(data_path, monkeypatch):
    """A commit saving its own plan while a resume reads the plan store: the
    resume takes the stamp and the origin from one snapshot, so the commit is
    never recorded under another plan's stamp."""
    import emhass.participant_api as pa

    plan_store.record(data_path, [], "2026-11-21T10:00:00Z", "1.0")
    before = plan_store.stamp(plan_store.read(data_path))
    ec, stepper, followed, log = _resume_case(
        data_path, monkeypatch, [("b", "accepted", {"plan_stamp": before})]
    )
    plan_store.record(data_path, [], "2026-11-21T10:05:00Z", "1.0")  # of its own
    local = plan_store.stamp(plan_store.read(data_path))
    read = plan_store.read
    reads = []

    def then_the_commit_saves(path):
        out = read(path)
        reads.append(1)
        if len(reads) == 1:  # right after the resume's read: b saves its own
            plan_store.record(data_path, [], "2026-11-21T10:06:00Z", "1.0", origin="commit:b")
        return out

    monkeypatch.setattr(pa.plan_store, "read", then_the_commit_saves)
    pa._resume(ec, _params(ec, **GARAGE), logger, stepper, None)
    assert log.get("b")["plan_stamp"] != local  # never the local plan's stamp
    assert followed == []  # what it read: a plan of its own
    assert stepper.view()[3]


def test_a_remote_token_may_be_named_like_an_api_token():
    """A remote's token_secret called "garage_api_token" is that remote's
    token, not one of EMHASS's: it is sent. A token with the value of one of
    EMHASS's own secrets still is not."""
    site = [
        {"id": "grid"},
        {
            "id": "garage",
            "parent": "grid",
            "solver": {"url": "https://garage.lan/participant", "token_secret": "garage_api_token"},
        },
    ]

    async def build(secrets):
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        return await build_params(EMHASS_CONF, secrets, config, logger)

    out = asyncio.run(build({"long_lived_token": "HA", "garage_api_token": "G"}))
    assert out["retrieve_hass_conf"]["remote_tokens"] == {"garage_api_token": "G"}
    out = asyncio.run(build({"long_lived_token": "HA", "garage_api_token": "HA"}))
    assert "remote_tokens" not in out["retrieve_hass_conf"]


def test_the_web_servers_api_token_is_never_a_remotes_token_secret():
    """emhass_api_token is the web server's own token (and never among the
    secrets a site resolves): a site may not name it."""
    from emhass.coordinator.site import site_token_secret_usable

    assert not site_token_secret_usable("emhass_api_token")
    site = [
        {"id": "grid"},
        {
            "id": "garage",
            "parent": "grid",
            "solver": {"url": "https://garage.lan/participant", "token_secret": "emhass_api_token"},
        },
    ]
    assert "not one of EMHASS's secrets" in utils.site_problem(site)


def test_a_remote_token_with_the_api_tokens_value_is_never_sent(monkeypatch):
    """The web server's API token is kept out of the secrets (api_auth holds
    it): a remote token holding its value is still never sent."""
    from emhass import api_auth

    monkeypatch.setattr(api_auth, "current_token", lambda: "the-api-token-0123456789")
    site = [
        {"id": "grid"},
        {
            "id": "garage",
            "parent": "grid",
            "solver": {"url": "https://garage.lan/participant", "token_secret": "garage_api_token"},
        },
    ]

    async def build(secrets):
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        return await build_params(EMHASS_CONF, secrets, config, logger)

    out = asyncio.run(build({"garage_api_token": "the-api-token-0123456789"}))
    assert "remote_tokens" not in out["retrieve_hass_conf"]
    out = asyncio.run(build({"garage_api_token": "another-0123456789"}))
    assert out["retrieve_hass_conf"]["remote_tokens"] == {"garage_api_token": "another-0123456789"}


def test_a_remote_token_with_the_api_tokens_value_is_never_sent_from_the_command_line(
    tmp_path, monkeypatch
):
    """The command line does not load api_auth: the API token build_secrets
    read from the secrets file (and kept out of the secrets) is still never
    sent as a remote's token."""
    from emhass import api_auth

    monkeypatch.setattr(utils, "_own_api_tokens", set())
    monkeypatch.setattr(api_auth, "current_token", lambda: None)
    secrets_file = tmp_path / "secrets_emhass.yaml"
    secrets_file.write_text(
        "emhass_api_token: the-api-token-0123456789\n"
        "garage_api_token: the-api-token-0123456789\n"
        "shed_api_key: shed-token-0123456789\n"
    )
    site = [
        {"id": "grid"},
        {
            "id": "garage",
            "parent": "grid",
            "solver": {"url": "https://garage.lan/participant", "token_secret": "garage_api_token"},
        },
        {
            "id": "shed",
            "parent": "grid",
            "solver": {"url": "https://shed.lan/participant", "token_secret": "shed_api_key"},
        },
    ]

    async def build():
        _, secrets = await utils.build_secrets(
            EMHASS_CONF, logger, secrets_path=str(secrets_file), no_response=True
        )
        assert "emhass_api_token" not in secrets
        config = orjson.loads((root / "src/emhass/data/config_defaults.json").read_bytes())
        config["site"] = site
        return await build_params(EMHASS_CONF, secrets, config, logger)

    out = asyncio.run(build())
    assert out["retrieve_hass_conf"]["remote_tokens"] == {"shed_api_key": "shed-token-0123456789"}


# A text only a server could have put in an error (never written by EMHASS)
_SERVER_MARKER = "server-marker-9b2d"


def test_a_failed_publish_logs_the_type_only(data_path, monkeypatch, caplog):
    """Publishing the committed plan failed with an error that
    quotes the server: the log names its type, not its text."""
    import logging

    import emhass.participant_api as pa

    quiet = logging.getLogger("test_participant_marker")
    rh = mock.MagicMock()
    rh.post_data = mock.AsyncMock()
    rh.close = mock.AsyncMock()

    async def built(*a, **k):
        return {"rh": rh}

    async def raises(*a, **k):
        raise ValueError(f"reply said {_SERVER_MARKER}")

    monkeypatch.setattr(pa, "set_input_data_dict", built)
    monkeypatch.setattr(pa, "publish_data", raises)
    ec = _conf(data_path)
    params = _params(ec, **GARAGE)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    with caplog.at_level(logging.DEBUG, logger="test_participant_marker"):
        state, why = asyncio.run(pa._publish(ec, params, res, quiet))
    assert state == "refused"
    assert _SERVER_MARKER not in caplog.text
    assert "publishing the committed plan failed: ValueError" in caplog.text


def test_a_commit_that_raises_logs_the_type_only(data_path, monkeypatch, caplog):
    """The commit's own catch-all around publishing logs the error's
    type, not its text."""
    import logging

    import emhass.participant_api as pa
    from emhass.coordinator.interface import Answer

    quiet = logging.getLogger("test_participant_marker")
    ec = _conf(data_path)
    params = _params(ec, **GARAGE)

    async def raises(*a, **k):
        raise RuntimeError(f"Home Assistant said {_SERVER_MARKER}")

    monkeypatch.setattr(pa, "publish_commit", raises)
    stepper = pa.plan_stepper(ec)
    monkeypatch.setattr(stepper, "follow", lambda *a, **k: None)
    monkeypatch.setattr(pa, "_resume", lambda *a, **k: None)
    service = pa.make_service(ec, params, TOKEN, quiet)
    res = pd.DataFrame({"P_deferrable0": 1.0}, index=pd.date_range(_now(), periods=2, freq="30min"))
    with caplog.at_level(logging.DEBUG, logger="test_participant_marker"):
        out = service._commit(None, Answer(np.zeros(2), 0.0, np.zeros(3), detail=res), "c1")
    assert out[0] == "partial"
    assert _SERVER_MARKER not in caplog.text
    assert "publishing the committed plan failed (RuntimeError)" in caplog.text


def test_every_whole_file_writer_keeps_the_write_time_it_is_given(tmp_path):
    """The latest plan of a commit carries the kept plan's time in every folder layout."""
    ns = 1_700_000_000_000_000_000
    plain, whole, outside = tmp_path / "plain", tmp_path / "whole", tmp_path / "outside"
    asyncio.run(utils.replace_file(plain, "x", mtime_ns=ns))
    state_files.replace_whole_sync(whole, b"x", mtime_ns=ns)
    written = [plain, whole]
    if os.open in os.supports_dir_fd:  # replace_outside_private is POSIX only
        state_files.replace_outside_private(outside, b"x", mtime_ns=ns)
        written.append(outside)
    assert [path.stat().st_mtime_ns for path in written] == [ns] * len(written)
