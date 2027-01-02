"""A shared data folder: a start that stops early, the command line, the upgrade, writes
outside the private folder and the limits on what is read.

In a shared layout (data_path /share/emhass in the add-on, which other add-ons can
write) EMHASS keeps its own files in the private folder (DATA_PATH, /data) and reads
the data folder for input only (tests/test_data_folder_input_only.py). These tests
cover what has to hold around that:

- the layout is settled as soon as options.json has moved data_path, so a start that
  stops later (a config.json that is not JSON, say) never keeps EMHASS's files in the
  shared folder; a conf that was never settled is refused (503), not served;
- the command line without DATA_PATH keeps its files in /data/ when that folder exists;
- the latest results an older version left in the data folder are taken over once,
  read as data and checked, so publishing goes on after the upgrade;
- a write outside the private folder (config.json) is made through the opened folder
  and never lands in the private folder, whatever is swapped in meanwhile;
- the caps, the umask, the signing key's temporary name and the folder comparisons.

The tests marked POSIX need links, modes and folder descriptors; they also run in a
Linux container. Foreign files hold harmless markers.
"""

import asyncio
import contextlib
import logging
import os
import pathlib
import shutil
import stat
import sys
import uuid
from unittest.mock import AsyncMock, patch

import meteorjson as orjson
import pandas as pd
import pytest

from emhass import state_files, utils

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]
logger = logging.getLogger("data_folder_guards_test")
posix = pytest.mark.skipif(os.name == "nt", reason="POSIX links, modes and folder descriptors")
dir_fds = pytest.mark.skipif(not state_files._DIR_FDS, reason="folder descriptors (POSIX)")
SECRET = "GUARDS-SECRET-MARKER"


@pytest.fixture(autouse=True)
def _clean_state():
    state_files._keys.clear()
    saved = (state_files._no_follow_folders, getattr(state_files, "_private_folders", ()))
    yield
    state_files._no_follow_folders = saved[0]
    if hasattr(state_files, "_private_folders"):
        state_files._private_folders = saved[1]
    state_files._keys.clear()


def _run(coro):
    return asyncio.run(coro)


def _folders(tmp_path):
    share, private = tmp_path / "share" / "emhass", tmp_path / "data"
    share.mkdir(parents=True)
    private.mkdir()
    return share, private


def _shared(tmp_path) -> dict:
    share, private = _folders(tmp_path)
    conf = {"data_path": share, "private_path": private}
    assert state_files.settle_layout(conf) is True
    return conf


class _Recorder(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)

    def text(self, level=None) -> str:
        return "\n".join(
            r.getMessage() for r in self.records if level is None or r.levelno == level
        )


@pytest.fixture
def recorded():
    log = logging.getLogger("data_folder_guards_test.recorded")
    handler = _Recorder()
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    log.propagate = False
    try:
        yield log, handler
    finally:
        log.removeHandler(handler)


def _listing(folder: pathlib.Path) -> dict:
    out = {}
    for path in sorted(folder.rglob("*")):
        info = path.lstat()
        if path.is_symlink():
            what = ("link", os.readlink(path))
        elif path.is_dir():
            what = ("dir", None)
        else:
            what = ("file", path.read_bytes())
        out[str(path.relative_to(folder))] = (what, info.st_mtime_ns)
    return out


# A start that stops after options.json moved data_path


def _env(monkeypatch, tmp_path, private, config_text):
    (private / "options.json").write_text(
        orjson.dumps({"data_path": str(tmp_path / "share" / "emhass")}).decode()
    )
    (tmp_path / "secrets.yaml").write_text(
        "hass_url: http://127.0.0.1:9/\nlong_lived_token: " + SECRET + "x" * 30 + "\n"
    )
    (tmp_path / "config.json").write_text(config_text)
    for name, value in {
        "DATA_PATH": str(private) + os.sep,
        "OPTIONS_PATH": str(private / "options.json"),
        "CONFIG_PATH": str(tmp_path / "config.json"),
        "SECRETS_PATH": str(tmp_path / "secrets.yaml"),
        "LEGACY_CONFIG_PATH": str(tmp_path / "legacy_missing.yaml"),
    }.items():
        monkeypatch.setenv(name, value)


@contextlib.contextmanager
def _web(monkeypatch):
    from emhass import web_server

    for name in ("emhass_conf", "params_secrets", "injection_dict", "entity_path"):
        monkeypatch.setattr(web_server, name, {} if name != "entity_path" else pathlib.Path())
    monkeypatch.setattr(web_server, "continual_publish_thread", [])
    app_logger = web_server.app.logger
    saved = (app_logger.handlers[:], app_logger.level, app_logger.propagate)
    try:
        yield web_server
    finally:
        for handler in [h for h in app_logger.handlers if h not in saved[0]]:
            app_logger.removeHandler(handler)
            handler.close()
        app_logger.setLevel(saved[1])
        app_logger.propagate = saved[2]


def test_a_start_that_fails_on_a_bad_config_json_is_still_settled(tmp_path, monkeypatch):
    """options.json moves data_path to the shared folder, then config.json (which a writer
    of /share can replace in the add-on) is not JSON and the start stops: the layout is
    settled anyway, so EMHASS keeps nothing in the shared folder, and nothing appears
    there."""
    share, private = _folders(tmp_path)
    _env(monkeypatch, tmp_path, private, "{ this is not JSON")
    before = _listing(share)
    with _web(monkeypatch) as web_server:
        with pytest.raises(Exception):  # noqa: B017 - whatever build_config raises
            _run(web_server.initialize())
        conf = web_server.emhass_conf
        assert conf["input_path"] == share
        assert pathlib.Path(conf["data_path"]) == pathlib.Path(str(private) + os.sep)
        assert not state_files.layout_unsettled(conf)
        assert _listing(share) == before


@pytest.mark.parametrize(
    "path",
    [
        "/action/publish-data",
        "/action/dayahead-optim",
        "/api/v1/last-run",
        "/api/v1/plan",
        "/api/v1/dry-run/dayahead-optim",
        "/participant/v1/describe",
        "/healthz",
    ],
)
def test_a_conf_that_was_never_settled_is_refused(tmp_path, monkeypatch, path):
    """Fail closed: data folder shared, EMHASS's own files still there (settle_layout
    never ran): actions, publishing, plans, the run record and the participant API
    answer 503 with a fixed text, and nothing is read or written."""
    from emhass import web_server

    share, private = _folders(tmp_path)
    conf = {"data_path": share, "private_path": private}
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    before = _listing(share)
    client = web_server.app.test_client()
    method = (
        client.get if path.startswith(("/api/v1/last", "/api/v1/plan", "/healthz")) else client.post
    )
    response = _run(method(path))
    assert response.status_code == 503
    body = _run(response.get_data(as_text=True))
    assert state_files.LAYOUT_UNSETTLED_TEXT in body
    assert str(share) not in body
    assert _listing(share) == before


def test_a_settled_conf_is_not_refused(tmp_path, monkeypatch):
    from emhass import web_server

    conf = _shared(tmp_path)
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    response = _run(web_server.app.test_client().get("/api/v1/last-run"))
    assert response.status_code != 503


def test_before_serving_settles_a_conf_left_unsettled(tmp_path, monkeypatch, recorded):
    """initialize() stopped before the layout was settled: before_serving settles it."""
    from emhass import web_server

    log, _ = recorded
    share, private = _folders(tmp_path)
    conf = {"data_path": share, "private_path": private}
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server.app, "logger", log)
    monkeypatch.setattr(web_server, "initialize", AsyncMock(side_effect=RuntimeError("stop")))
    monkeypatch.setattr(web_server, "_configure_api_auth", AsyncMock())
    resumed = AsyncMock()
    monkeypatch.setattr(web_server, "_resume_participant_steps", resumed)
    monkeypatch.setattr(web_server, "_participant_service_for_params", AsyncMock())
    _run(web_server.before_serving())
    assert conf["input_path"] == share
    assert conf["data_path"] == private
    assert resumed.await_count == 1


def test_before_serving_refuses_a_conf_it_cannot_settle(tmp_path, monkeypatch, recorded):
    """Fail closed: settle_layout fails too: an ERROR, no participant plan resumed, and
    the routes answer 503."""
    from emhass import web_server

    log, handler = recorded
    share, private = _folders(tmp_path)
    conf = {"data_path": share, "private_path": private}
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server.app, "logger", log)
    monkeypatch.setattr(web_server, "initialize", AsyncMock(side_effect=RuntimeError("stop")))
    monkeypatch.setattr(web_server, "_configure_api_auth", AsyncMock())
    monkeypatch.setattr(state_files, "settle_layout", lambda c: (_ for _ in ()).throw(OSError()))
    resumed = AsyncMock()
    monkeypatch.setattr(web_server, "_resume_participant_steps", resumed)
    _run(web_server.before_serving())
    assert resumed.await_count == 0
    assert state_files.LAYOUT_UNSETTLED_TEXT in handler.text(logging.ERROR)
    assert state_files.layout_unsettled(conf)


@posix
def test_the_log_of_a_conf_never_settled_does_not_follow_a_link(tmp_path):
    """Whether a log file is opened without following a link is the conf's layout, not
    whether settle_layout ran."""
    share, private = _folders(tmp_path)
    conf = {"data_path": share, "private_path": private}
    guarded = private / "guarded.txt"
    guarded.write_text("keep")
    (share / "action_logs.txt").symlink_to(guarded)
    handler = state_files.log_file_handler(share / "action_logs.txt", conf, logger)
    assert handler is None
    assert guarded.read_text() == "keep"


@posix
@pytest.mark.parametrize("settled", [True, False])
def test_entity_metadata_in_a_shared_layout_is_not_read_through_a_link(tmp_path, settled):
    """The metadata read before an entity save never follows a link in a shared layout
    (settled or not): the secret a link points to is not merged into the new file."""
    from emhass.retrieve_hass import RetrieveHass

    share, private = _folders(tmp_path)
    conf = {"data_path": share, "private_path": private}
    if settled:
        state_files.settle_layout(conf)
    own = pathlib.Path(conf["data_path"]) / "entities"
    own.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text(orjson.dumps({"long_lived_token": SECRET}).decode())
    (own / "metadata.json").symlink_to(outside)
    rh = RetrieveHass(
        hass_url="http://x",
        long_lived_token="tok",
        freq=pd.Timedelta(minutes=30),
        time_zone="UTC",
        params="{}",
        emhass_conf=conf,
        logger=logger,
        get_data_from_file=True,
    )
    series = pd.Series(
        [1.0, 2.0],
        index=pd.date_range("2026-01-01", periods=2, freq="30min", tz="UTC"),
        name="P_PV",
    )
    _run(
        rh.post_data(
            series, 1, "sensor.p_pv", "power", "W", "PV", type_var="power", save_entities=True
        )
    )
    assert SECRET not in (own / "metadata.json").read_text()
    assert outside.read_text() == orjson.dumps({"long_lived_token": SECRET}).decode()


# The command line


def _cli_argv(tmp_path, data, *extra):
    config = tmp_path / "config.json"
    config.write_text("{}")
    return [
        "emhass",
        "--action",
        "publish-data",
        "--config",
        str(config),
        "--data",
        str(data),
        "--root",
        str(TEST_ROOT / "src" / "emhass"),
        "--secrets",
        str(tmp_path / "secrets_missing.yaml"),
        *extra,
    ]


def test_the_command_line_settles_a_data_folder_outside_the_private_folder(tmp_path, monkeypatch):
    """--data /share/emhass with DATA_PATH set: the actions get a settled conf, EMHASS's
    own files in the private folder (the log with --log2file too), nothing written in
    --data."""
    from emhass import command_line

    share, private = _folders(tmp_path)
    monkeypatch.setenv("DATA_PATH", str(private))
    monkeypatch.setattr(sys, "argv", _cli_argv(tmp_path, share, "--log2file", "True"))
    seen = {}

    async def fake_set_input(conf, *args, **kwargs):
        seen.update(conf)
        return False

    monkeypatch.setattr(command_line, "set_input_data_dict", fake_set_input)
    before = _listing(share)
    root_logger = logging.getLogger("emhass.command_line")
    handlers = root_logger.handlers[:]
    try:
        with pytest.raises(Exception, match="creating action objects"):
            _run(command_line.main())
    finally:
        for handler in [h for h in root_logger.handlers if h not in handlers]:
            root_logger.removeHandler(handler)
            handler.close()
    assert seen["input_path"] == share
    assert pathlib.Path(seen["data_path"]) == private
    assert (private / "logger_emhass.log").exists()
    assert _listing(share) == before


def test_the_command_line_stops_when_the_private_folder_is_missing(tmp_path, monkeypatch):
    from emhass import command_line

    share, private = _folders(tmp_path)
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "missing"))
    monkeypatch.setattr(sys, "argv", _cli_argv(tmp_path, share))
    called = AsyncMock(return_value=False)
    monkeypatch.setattr(command_line, "set_input_data_dict", called)
    assert _run(command_line.main()) is False
    assert called.await_count == 0
    assert not (tmp_path / "missing").exists()


def test_the_command_line_without_data_path_keeps_its_files_in_data(tmp_path, monkeypatch):
    """Without DATA_PATH the --data folder is the command line's own, as before (no other
    folder is picked, whatever the host has in /data): the default layout, nothing taken
    over, no input-only folder."""
    from emhass import command_line

    share, private = _folders(tmp_path)
    monkeypatch.delenv("DATA_PATH", raising=False)
    monkeypatch.setattr(sys, "argv", _cli_argv(tmp_path, share))
    seen = {}

    async def fake_set_input(conf, *args, **kwargs):
        seen.update(conf)
        return False

    took = []
    monkeypatch.setattr(command_line, "set_input_data_dict", fake_set_input)
    monkeypatch.setattr(
        state_files, "import_previous_results", lambda *a: took.append(a) or ([], [])
    )
    with pytest.raises(Exception, match="creating action objects"):
        _run(command_line.main())
    assert pathlib.Path(seen["data_path"]) == share
    assert pathlib.Path(seen["private_path"]) == share
    assert "input_path" not in seen
    assert took == []
    assert list(private.iterdir()) == []


def test_the_command_line_takes_over_the_latest_results_with_data_path_set(tmp_path, monkeypatch):
    """DATA_PATH set to another folder than --data: the command line takes over the latest
    results from --data once, as the web server does."""
    from emhass import command_line

    share, private = _folders(tmp_path)
    _old_results(share)
    monkeypatch.setenv("DATA_PATH", str(private) + os.sep)
    monkeypatch.setattr(sys, "argv", _cli_argv(tmp_path, share))
    monkeypatch.setattr(command_line, "set_input_data_dict", AsyncMock(return_value=False))
    with pytest.raises(Exception, match="creating action objects"):
        _run(command_line.main())
    assert (private / state_files.IMPORT_MARK_FILE).exists()
    assert sorted(p.name for p in private.iterdir() if p.suffix in (".csv", ".json")) == [
        "data_folder_import.json",
        "last_run.json",
        "opt_res_latest.csv",
        "plan_latest.json",
    ]


# The upgrade: the latest results taken over once


def _old_results(folder: pathlib.Path) -> dict:
    """What an earlier EMHASS left in its data folder after a run: the results CSV, the plan
    and the run record, made by the same writers."""
    from emhass import last_run, plan_store

    shutil.copy(TEST_ROOT / "data" / "opt_res_latest.csv", folder / "opt_res_latest.csv")
    frame = pd.read_csv(folder / "opt_res_latest.csv", index_col="timestamp")
    plan = plan_store.serialize(frame.head(4))
    with patch.object(plan_store, "_cache", None), patch.object(last_run, "_cache", None):
        stamp = last_run.record(
            folder, "dayahead-optim", {"solve": 1.5}, "Optimal", False, 2.0, "1"
        )
        plan_store.record(folder, plan, stamp, "1")
    return {
        name: (folder / name).read_bytes()
        for name in ("opt_res_latest.csv", "plan_latest.json", "last_run.json")
    }


def test_the_latest_results_are_taken_over_once_at_the_first_start(tmp_path, recorded):
    from emhass import last_run, plan_store

    log, handler = recorded
    conf = _shared(tmp_path)
    share, private = conf["input_path"], conf["data_path"]
    old = _old_results(share)
    before = _listing(share)
    imported, refused = state_files.import_previous_results(conf, log)
    assert sorted(imported) == ["last_run.json", "opt_res_latest.csv", "plan_latest.json"]
    assert refused == []
    assert _listing(share) == before  # read only
    assert orjson.loads((private / "last_run.json").read_bytes()) == orjson.loads(
        old["last_run.json"]
    )
    assert orjson.loads((private / "plan_latest.json").read_bytes()) == orjson.loads(
        old["plan_latest.json"]
    )
    with patch.object(plan_store, "_cache", None), patch.object(last_run, "_cache", None):
        assert last_run.read(private)["status"] == "ok"
        assert len(plan_store.read(private)["plan"]) == 4
    frame = pd.read_csv(private / "opt_res_latest.csv", index_col="timestamp")
    assert frame.shape == pd.read_csv(share / "opt_res_latest.csv", index_col="timestamp").shape
    assert "Took over opt_res_latest.csv" in handler.text(logging.INFO)
    # Once: a file placed after the first start is never taken over
    (private / "last_run.json").unlink()
    (share / "last_run.json").write_bytes(old["last_run.json"].replace(b'"ok"', b'"error"'))
    assert state_files.import_previous_results(conf, log) == ([], [])
    assert not (private / "last_run.json").exists()


def test_results_the_private_folder_has_are_not_replaced(tmp_path, recorded):
    log, _ = recorded
    conf = _shared(tmp_path)
    _old_results(conf["input_path"])
    (conf["data_path"] / "last_run.json").write_text('{"timestamp": "own"}')
    imported, _ = state_files.import_previous_results(conf, log)
    assert "last_run.json" not in imported
    assert (conf["data_path"] / "last_run.json").read_text() == '{"timestamp": "own"}'


@pytest.mark.parametrize(
    "name, content",
    [
        ("last_run.json", b"not json"),
        ("last_run.json", b'{"timestamp": 5}'),
        ("last_run.json", b'{"timestamp": "t", "status": "pwned"}'),
        ("last_run.json", b'{"timestamp": "t", "stage_times": {"a": "x"}}'),
        ("plan_latest.json", b'{"plan": "x", "generated_at": "t"}'),
        ("plan_latest.json", b'{"plan": [{"a": {"nested": 1}}], "generated_at": "t"}'),
        ("plan_latest.json", b'{"plan": []}'),
        ("plan_latest.json", b"\x80\x04pickle"),
        ("opt_res_latest.csv", b"no,timestamp,column\n1,2,3\n"),
        ("opt_res_latest.csv", b"timestamp,P_PV\nnot a date,1\n"),
        ("opt_res_latest.csv", b""),
    ],
)
def test_a_results_file_that_is_not_what_emhass_writes_is_refused(
    tmp_path, recorded, name, content
):
    log, handler = recorded
    conf = _shared(tmp_path)
    (conf["input_path"] / name).write_bytes(content)
    imported, refused = state_files.import_previous_results(conf, log)
    assert refused == [name]
    assert imported == []
    assert not (conf["data_path"] / name).exists()
    state_files.warn_leftover_files(conf, log, imported, refused)
    warning = handler.text(logging.WARNING)
    assert "NOT taken over" in warning
    assert name in warning
    # publish-data needs the results CSV only
    publish_hint = "Run an optimization before the next publish-data" in warning
    assert publish_hint == (name == "opt_res_latest.csv")


def test_a_results_file_over_its_cap_is_refused(tmp_path, recorded, monkeypatch):
    log, _ = recorded
    conf = _shared(tmp_path)
    _old_results(conf["input_path"])
    monkeypatch.setitem(state_files.IMPORTED_FILES, "opt_res_latest.csv", 100)
    _, refused = state_files.import_previous_results(conf, log)
    assert refused == ["opt_res_latest.csv"]
    assert not (conf["data_path"] / "opt_res_latest.csv").exists()


@posix
def test_a_link_in_place_of_a_results_file_is_refused(tmp_path, recorded):
    log, _ = recorded
    conf = _shared(tmp_path)
    secret = tmp_path / "params.json"
    secret.write_text('{"timestamp": "' + SECRET + '"}')
    (conf["input_path"] / "last_run.json").symlink_to(secret)
    _, refused = state_files.import_previous_results(conf, log)
    assert refused == ["last_run.json"]
    assert not (conf["data_path"] / "last_run.json").exists()


def test_nothing_is_taken_over_in_the_default_layout_or_unsettled(tmp_path, recorded):
    log, _ = recorded
    data = tmp_path / "data"
    data.mkdir()
    _old_results(data)
    assert state_files.import_previous_results({"data_path": data, "private_path": data}, log) == (
        [],
        [],
    )
    share, private = _folders(tmp_path / "x")
    _old_results(share)
    assert state_files.import_previous_results(
        {"data_path": share, "private_path": private}, log
    ) == (
        [],
        [],
    )
    assert list(private.iterdir()) == []


def test_publish_data_answers_after_the_upgrade(tmp_path, monkeypatch):
    """A data folder an earlier version filled, the first start of this version in the
    shared layout and no optimization since: publish-data reads the results CSV, and the
    plan and run record answer (400 and "no-run" without the import)."""
    from emhass import last_run, plan_store

    share, private = _folders(tmp_path)
    _old_results(share)
    (private / "options.json").write_text(orjson.dumps({"data_path": str(share)}).decode())
    (tmp_path / "secrets.yaml").write_text(
        "hass_url: http://127.0.0.1:9/\nlong_lived_token: " + "x" * 40 + "\n"
    )
    (tmp_path / "config.json").write_text("{}")
    for name, value in {
        "DATA_PATH": str(private) + os.sep,
        "OPTIONS_PATH": str(private / "options.json"),
        "CONFIG_PATH": str(tmp_path / "config.json"),
        "SECRETS_PATH": str(tmp_path / "secrets.yaml"),
        "LEGACY_CONFIG_PATH": str(tmp_path / "legacy_missing.yaml"),
    }.items():
        monkeypatch.setenv(name, value)
    with _web(monkeypatch) as web_server:
        _run(web_server.initialize())
        conf = web_server.emhass_conf
    assert conf["input_path"] == share
    with patch.object(plan_store, "_cache", None), patch.object(last_run, "_cache", None):
        assert last_run.read(conf["data_path"]) is not None
        assert plan_store.read(conf["data_path"]) is not None
    frame = pd.read_csv(pathlib.Path(conf["data_path"]) / "opt_res_latest.csv")
    assert len(frame) > 0
    assert (pathlib.Path(conf["data_path"]) / state_files.IMPORT_MARK_FILE).exists()


# Writes outside the private folder


@dir_fds
def test_a_write_outside_never_lands_in_the_private_folder_through_a_swapped_folder(tmp_path):
    """The parent of the resolved target is swapped for a link to the private folder
    between the resolving and the write (realpath stands still here): the folder is
    opened without following a link, so the write is refused and nothing lands."""
    share, private = _folders(tmp_path)
    state_files.register_private(private)
    guarded = private / "params.json"
    guarded.write_text("keep")
    (tmp_path / "share" / "y").symlink_to(private)
    with patch.object(
        state_files.os.path, "realpath", return_value=str(tmp_path / "share" / "y" / "params.json")
    ):
        with pytest.raises(state_files.SharedFolderWrite):
            state_files.replace_outside_private(share / "config.json", b"MARK")
    assert guarded.read_text() == "keep"
    assert [p.name for p in private.iterdir()] == ["params.json"]


@dir_fds
def test_a_write_outside_never_lands_below_the_private_folder_through_an_ancestor(tmp_path):
    """An ancestor of the target's folder is a link to the private folder: the opened
    folder is inside it (its .. chain reaches the private folder), so it is refused."""
    share, private = _folders(tmp_path)
    state_files.register_private(private)
    (private / "entities").mkdir()
    guarded = private / "entities" / "metadata.json"
    guarded.write_text("keep")
    (tmp_path / "share" / "p").symlink_to(private)
    with patch.object(
        state_files.os.path,
        "realpath",
        return_value=str(tmp_path / "share" / "p" / "entities" / "metadata.json"),
    ):
        with pytest.raises(state_files.SharedFolderWrite):
            state_files.replace_outside_private(share / "config.json", b"MARK")
    assert guarded.read_text() == "keep"


@dir_fds
def test_a_write_outside_follows_a_link_once_and_keeps_the_mode(tmp_path):
    """As before: a link at the path is followed (its target is replaced), the target's
    mode is kept, no temporary file is left."""
    share, private = _folders(tmp_path)
    state_files.register_private(private)
    real = tmp_path / "share" / "y"
    real.mkdir()
    (real / "config.json").write_text("{}")
    os.chmod(real / "config.json", 0o640)
    (share / "config.json").symlink_to(real / "config.json")
    state_files.replace_outside_private(share / "config.json", b'{"a": 1}')
    assert (real / "config.json").read_text() == '{"a": 1}'
    assert (share / "config.json").is_symlink()
    assert stat.S_IMODE((real / "config.json").stat().st_mode) == 0o640
    assert [p.name for p in real.iterdir()] == ["config.json"]


@dir_fds
def test_path_only_writers_go_through_the_opened_folder_outside_the_private_folder(tmp_path):
    from emhass import atomic_file

    share, private = _folders(tmp_path)
    state_files.register_private(private)
    calls = []
    real = state_files.replace_outside_private

    def spy(path, content, keep_owner=True, **options):
        calls.append(pathlib.Path(path).name)
        return real(path, content, keep_owner, **options)

    with patch.object(state_files, "replace_outside_private", spy):
        _run(utils.replace_file(share / "config.json", "{}"))
        atomic_file.atomic_write(share / "opt.csv", lambda s: s.write("a\n"))
        # inside the private folder (the default layout's data folder): as before
        _run(utils.replace_file(private / "own.json", "{}"))
    assert calls == ["config.json", "opt.csv"]
    assert (share / "config.json").read_text() == "{}"
    assert (private / "own.json").read_text() == "{}"


def test_a_link_from_outside_into_the_private_folder_is_refused_in_any_layout(tmp_path):
    """check_link_target uses the registered private folders, not the layout."""
    share, private = _folders(tmp_path)
    state_files.register_private(private)
    with pytest.raises(state_files.SharedFolderWrite):
        state_files.check_link_target(share / "config.json", private / "params.json")
    state_files.check_link_target(share / "config.json", share / "other.json")
    state_files.check_link_target(private / "a.json", private / "b.json")


def test_folders_are_compared_by_path_components(tmp_path):
    """/data2 is not inside /data."""
    private = tmp_path / "data"
    state_files.register_private(private)
    assert state_files._in_private(private / "x")
    assert not state_files._in_private(tmp_path / "data2" / "x")
    assert not state_files._inside(
        state_files._norm(private), state_files._norm(tmp_path / "data2")
    )
    state_files.note_layout({"data_path": tmp_path / "share", "private_path": private})
    assert state_files.writes_without_following(private / "x")
    assert not state_files.writes_without_following(tmp_path / "data2" / "x")


# Input folders inside the private folder


@dir_fds
def test_an_input_folder_that_is_inside_the_private_folder_is_not_read(tmp_path):
    """data_path /share/x/entities with /share/x swapped for a link to the private folder:
    the opened folder is the private folder's entities folder: refused, and it does not
    count as there."""
    private = tmp_path / "data"
    (private / "entities").mkdir(parents=True)
    (private / "entities" / "metadata.json").write_text('{"x": 1}')
    (tmp_path / "share").mkdir()
    (tmp_path / "share" / "x").symlink_to(private)
    conf = {"data_path": tmp_path / "share" / "x" / "entities", "private_path": private}
    assert state_files.settle_layout(conf)
    path = conf["input_path"] / "metadata.json"
    with pytest.raises(state_files.InputFileRefused):
        state_files.read_input(conf, path)
    assert state_files.input_file_exists(conf, path) is False


@dir_fds
def test_an_input_file_name_in_the_private_folder_is_not_seen_through_a_link(tmp_path):
    private = tmp_path / "data"
    private.mkdir()
    (private / "params.json").write_text("{}")
    (tmp_path / "share").mkdir()
    (tmp_path / "share" / "q").symlink_to(private)
    conf = {"data_path": tmp_path / "share" / "q", "private_path": private}
    state_files.settle_layout(conf)
    assert state_files.input_file_exists(conf, conf["input_path"] / "params.json") is False


def test_input_names_that_leave_the_data_folder_are_refused(tmp_path):
    conf = _shared(tmp_path)
    for name in ("..", "."):
        with pytest.raises(state_files.NotARegularFile) as caught:
            state_files.read_input(conf, str(conf["input_path"]) + os.sep + name)
        # refused as a name, before anything is opened
        assert "is not a file in the data folder" in str(caught.value)
        assert state_files.input_file_exists(conf, str(conf["input_path"]) + os.sep + name) is False
    with pytest.raises(state_files.NotARegularFile):
        state_files.read_input(conf, conf["data_path"] / "params.json")


@posix
def test_a_dangling_link_counts_as_there_and_is_refused_when_read(tmp_path):
    """input_file_exists looks the name up without following it: a link
    whose target is gone is there, and read_input refuses it, so the caller reports a
    file it did not read rather than a missing one."""
    conf = _shared(tmp_path)
    path = conf["input_path"] / "heat.csv"
    path.symlink_to(tmp_path / "gone.csv")
    assert state_files.input_file_exists(conf, path) is True
    with pytest.raises(state_files.InputFileRefused):
        state_files.read_input(conf, path)


@posix
def test_an_unreadable_input_file_is_refused_with_a_fixed_text(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root reads every file")
    conf = _shared(tmp_path)
    path = conf["input_path"] / "data_load_forecast.csv"
    path.write_text("a,b\n")
    os.chmod(path, 0)
    with pytest.raises(state_files.InputFileRefused) as caught:
        state_files.read_input(conf, path)
    assert "cannot be read" in str(caught.value)


# A refused CSV input in an action


def test_a_refused_input_file_stops_the_setup_with_a_fixed_text(tmp_path, recorded):
    from emhass import command_line

    log, handler = recorded
    with patch.object(
        command_line,
        "_set_input_data_dict",
        AsyncMock(side_effect=state_files.InputFileRefused("data_load_forecast.csv is a link")),
    ):
        out = _run(
            command_line.set_input_data_dict({}, "profit", "{}", None, "dayahead-optim", log)
        )
    assert out is False
    assert state_files.INPUT_REFUSED_TEXT in handler.text(logging.ERROR)


def test_a_folder_in_place_of_a_forecast_csv_is_refused_not_an_error(tmp_path):
    """The CSV forecast readers raise InputFileRefused (handled as above), not another
    exception that would be a 500."""
    conf = _shared(tmp_path)
    (conf["input_path"] / "data_load_forecast.csv").mkdir()
    with pytest.raises(state_files.InputFileRefused):
        state_files.input_source(conf, conf["input_path"] / "data_load_forecast.csv")


def test_the_action_route_answers_a_refused_input_file_with_a_400(tmp_path, monkeypatch):
    from emhass import web_server

    conf = _shared(tmp_path)
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(
        web_server,
        "_action_call_logged",
        AsyncMock(side_effect=state_files.InputFileRefused("x.csv is a link")),
    )
    response = _run(web_server.app.test_client().post("/action/dayahead-optim"))
    assert response.status_code == 400
    body = _run(response.get_data(as_text=True))
    assert state_files.INPUT_REFUSED_TEXT in body
    assert "x.csv" not in body


# The Solcast cache after the upgrade


def test_solcast_is_called_once_over_five_runs_with_an_old_cache_in_the_data_folder(tmp_path):
    """An older version kept the weather cache in the shared data folder: this version
    never reads it, saves the first fetched forecast signed in the private folder and
    reads that on the next runs: provider calls 1, 0, 0, 0, 0."""
    import re

    from emhass import connection_manager, forecast, retrieve_hass
    from emhass.forecast import Forecast
    from tests.http_test_server import HttpTestServer

    try:
        from tests.fixture_clock import fixture_clock
    except ImportError:  # no time_machine (the Linux container)
        fixture_clock = contextlib.nullcontext

    conf = _shared(tmp_path)
    conf.update(
        root_path=TEST_ROOT / "src/emhass",
        defaults_path=TEST_ROOT / "src/emhass/data/config_defaults.json",
        associations_path=TEST_ROOT / "src/emhass/data/associations.csv",
    )
    (conf["input_path"] / "weather_forecast_data.pkl").write_bytes(b"an older version's cache")
    counter = tmp_path / "counter"
    counter.mkdir()
    payload = orjson.loads(
        (TEST_ROOT / "data" / "test_response_solcast_get_method.json").read_bytes()
    )

    async def one():
        config = await utils.build_config(conf, logger, conf["defaults_path"])
        _, secrets = await utils.build_secrets(conf, logger, no_response=True)
        params = await utils.build_params(conf, secrets, config, logger)
        params["passed_data"] = {
            "weather_forecast_cache": False,
            "weather_forecast_cache_only": False,
        }
        params_json = orjson.dumps(params).decode()
        rhc, oc, pc = utils.get_yaml_parse(params_json, logger)
        rhc["solcast_api_key"] = "123456"
        rhc["solcast_rooftop_id"] = "123456"
        fcst = Forecast(rhc, oc, pc, params_json, conf, logger, get_data_from_file=True)
        async with HttpTestServer(https=("api.solcast.com.au",)) as server:
            server.get(
                re.compile(r"^https://api\.solcast\.com\.au/.*"), payload=payload, repeat=True
            )
            with server.intercept(connection_manager, forecast, retrieve_hass, utils):
                df = await fcst.get_weather_forecast(method="solcast")
            calls = len(server.requests)
            assert all(request.method == "GET" for request in server.requests)
        assert isinstance(df, pd.DataFrame)
        return calls

    calls = []
    # The call counter's folder (utils.private_temp_dir is made under the temp folder)
    with patch("tempfile.gettempdir", return_value=str(counter)):
        with fixture_clock():
            for _ in range(5):
                calls.append(_run(one()))
    assert calls == [1, 0, 0, 0, 0]
    assert (
        conf["input_path"] / "weather_forecast_data.pkl"
    ).read_bytes() == b"an older version's cache"
    cache = (conf["data_path"] / "weather_forecast_data.pkl").read_bytes()
    assert cache[-48:-32] == b"\n#EMHASS-SIG-1:\n"


# Caps, modes, the key


def test_a_pickle_over_the_cap_is_not_read(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    conf = {"data_path": data, "private_path": data}
    path = data / "house_mlf.pkl"
    path.write_bytes(state_files.dumps_signed({"m": 1}, state_files.KIND_MLFORECASTER, conf))
    assert state_files.load_trusted_now(path, state_files.KIND_MLFORECASTER, conf) == {"m": 1}
    # The cap is a bound a host can hold in memory, not a formality
    assert 64 << 20 <= state_files.PICKLE_MAX_BYTES <= 1 << 30
    monkeypatch.setattr(state_files, "PICKLE_MAX_BYTES", 10)
    with pytest.raises(state_files.UntrustedPickle):
        state_files.load_trusted_now(path, state_files.KIND_MLFORECASTER, conf)
    with pytest.raises(state_files.UntrustedPickle):
        _run(state_files.load_trusted_file(path, state_files.KIND_MLFORECASTER, conf))


def test_a_history_pickle_in_the_data_folder_has_its_own_cap(tmp_path, monkeypatch):
    conf = _shared(tmp_path)
    shutil.copy(TEST_ROOT / "data" / "long_train_data.pkl", conf["input_path"])
    assert _run(state_files.load_history(conf, "long_train_data.pkl")) is not None
    size = (conf["input_path"] / "long_train_data.pkl").stat().st_size
    monkeypatch.setattr(state_files, "HISTORY_MAX_BYTES", size - 1)
    monkeypatch.setattr(state_files, "INPUT_MAX_BYTES", size * 10)
    with pytest.raises(state_files.UntrustedPickle):
        _run(state_files.load_history(conf, "long_train_data.pkl"))


def test_the_battery_identification_read_is_capped(tmp_path, monkeypatch):
    from emhass import command_line

    path = tmp_path / "battery_identification.json"
    path.write_text('{"a": 1}')
    assert command_line._read_raw_battery_identification_json(path) == {"a": 1}
    monkeypatch.setattr(command_line, "_BATTERY_ID_MAX_BYTES", 4)
    assert command_line._read_raw_battery_identification_json(path) is None


@posix
def test_files_others_may_read_get_the_umask(tmp_path):
    """SHARED_MODE files (entities, records) keep 0666 less the umask; owner-only files
    are 0600 whatever the umask."""
    old = os.umask(0o027)
    try:
        state_files.replace_whole_sync(tmp_path / "shared.json", b"{}", state_files.SHARED_MODE)
        state_files.replace_whole_sync(tmp_path / "own.json", b"{}")
    finally:
        os.umask(old)
    assert stat.S_IMODE((tmp_path / "shared.json").stat().st_mode) == 0o640
    assert stat.S_IMODE((tmp_path / "own.json").stat().st_mode) == 0o600


def test_the_list_of_leftover_files_is_bounded(tmp_path, recorded):
    log, handler = recorded
    conf = _shared(tmp_path)
    for i in range(30):
        (conf["input_path"] / f"m{i:02d}_mlf.pkl").write_bytes(b"x")
    state_files.warn_leftover_files(conf, log)
    warning = handler.text(logging.WARNING)
    assert "m19_mlf.pkl" in warning
    assert "m20_mlf.pkl" not in warning
    assert "(and 10 more)" in warning


@posix
def test_the_signing_key_is_never_made_through_a_foreign_temporary_name(tmp_path, monkeypatch):
    private = tmp_path / "data"
    private.mkdir()
    guarded = tmp_path / "guarded"
    guarded.write_text("keep")
    fixed = uuid.UUID("12345678123456781234567812345678")
    monkeypatch.setattr(state_files.uuid, "uuid4", lambda: fixed)
    name = f"{state_files.KEY_FILE}.{os.getpid()}.{fixed.hex}.tmp"
    (private / name).symlink_to(guarded)
    with pytest.raises(state_files.SigningKeyUnusable):
        state_files.signing_key({"data_path": private, "private_path": private})
    assert guarded.read_text() == "keep"
    assert not (private / state_files.KEY_FILE).exists()


@posix
def test_a_token_folder_made_at_start_is_owner_only(tmp_path):
    """The API token's folder (DATA_PATH) made by api_auth is 0700."""
    from emhass import api_auth

    folder = tmp_path / "missing"
    api_auth._create_token(folder / "emhass_api_token", logger)
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700


def test_the_registered_private_folders_survive_an_unsettled_conf(tmp_path):
    """settle_layout and the start register the private folder; layout_unsettled
    tells a conf that was never settled."""
    share, private = _folders(tmp_path)
    conf = {"data_path": share, "private_path": private}
    assert state_files.layout_unsettled(conf)
    state_files.settle_layout(conf)
    assert not state_files.layout_unsettled(conf)
    assert state_files._norm(private) in state_files._private_folders
    assert not state_files.layout_unsettled({"data_path": private, "private_path": private})
    assert not state_files.layout_unsettled({})


def test_a_new_start_settles_from_the_paths_again(tmp_path, monkeypatch):
    """_setup_paths drops an input_path a conf kept from an earlier start in the process,
    so settle_layout decides from the paths of this start."""
    from emhass import web_server

    stale = {"input_path": tmp_path / "old-share", "data_path": tmp_path / "old"}
    monkeypatch.setattr(web_server, "emhass_conf", stale)
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "data"))
    _run(web_server._setup_paths())
    assert "input_path" not in web_server.emhass_conf
    assert web_server.emhass_conf["data_path"] == tmp_path / "data"
