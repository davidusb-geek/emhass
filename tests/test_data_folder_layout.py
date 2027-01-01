"""Where EMHASS's own files are trusted, decided from the configured folders only.

The data folder may be shared (data_path /share/emhass in the add-on, another add-on
can write it) while the private folder (DATA_PATH, /data) is EMHASS's alone. Whether
they are the same folder is decided from the two configured paths, never from the
disk, so a writer of the shared folder cannot change the answer with a link while
EMHASS reads a file. Every pickle and state file is opened without blocking and
refused unless it is a regular file; in a shared folder no link is followed out of
it, for reading, writing or deleting.

The tests marked POSIX need links and FIFOs; they also run in a Linux container. The
placed files hold a harmless marker: unpickling one only appends to a list here.
"""

import asyncio
import logging
import multiprocessing
import os
import pathlib
import pickle
import stat
import threading
import time
import types
from unittest.mock import AsyncMock, patch

import meteorjson as orjson
import pandas as pd
import pytest

from emhass import state_files, utils

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]
logger = logging.getLogger("data_folder_layout_test")
posix = pytest.mark.skipif(os.name == "nt", reason="POSIX links, FIFOs and modes")

MARKER_CALLS: list[str] = []


def _record_marker(tag):
    MARKER_CALLS.append(tag)
    return tag


class _Foreign:
    def __init__(self, tag):
        self.tag = tag

    def __reduce__(self):
        return (_record_marker, (self.tag,))


def _foreign(tag: str) -> bytes:
    return pickle.dumps(_Foreign(tag))


@pytest.fixture(autouse=True)
def _clean_state():
    MARKER_CALLS.clear()
    state_files._keys.clear()
    saved = state_files._no_follow_folders, getattr(state_files, "_private_folders", ())
    yield
    state_files._no_follow_folders = saved[0]
    if hasattr(state_files, "_private_folders"):
        state_files._private_folders = saved[1]
    state_files._keys.clear()
    MARKER_CALLS.clear()


def _run(coro):
    return asyncio.run(coro)


def _split(tmp_path) -> dict:
    data, private = tmp_path / "share" / "emhass", tmp_path / "data"
    data.mkdir(parents=True)
    private.mkdir(parents=True)
    return {"data_path": data, "private_path": private}


def _settled(tmp_path) -> dict:
    """A shared layout as the web server and the command line set it up at start:
    EMHASS's own files in the private folder, the data folder input only."""
    conf = _split(tmp_path)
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
    log = logging.getLogger("data_folder_layout_test.recorded")
    handler = _Recorder()
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    log.propagate = False
    try:
        yield log, handler
    finally:
        log.removeHandler(handler)


def _release_fifo(path):
    """Open the FIFO ``path`` for writing and close it, so a reader blocked on it returns."""
    try:
        os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
    except OSError:
        pass


def _with_timeout(fn, seconds=10, fifo=None):
    """Run fn in a thread; fail instead of hanging when it blocks. A reader blocked on
    ``fifo`` is released first, so a failing run does not hang the test session."""
    out = {}

    def target():
        try:
            out["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - reported below
            out["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    blocked = thread.is_alive()
    if blocked and fifo is not None:
        _release_fifo(fifo)
        thread.join(5)
    assert not blocked, "blocked"
    if "error" in out:
        raise out["error"]
    return out["value"]


# The layout, from the configured strings


@pytest.mark.parametrize(
    ("data", "private", "same"),
    [
        ("x/data", "x/data", True),
        ("x/data/", "x/data", True),
        ("x/./data", "x/data", True),
        ("x/share/emhass", "x/data", False),
        ("x/data/sub", "x/data", True),  # inside the private folder
        ("x/data-sub", "x/data", False),
        ("x/data", None, True),  # no private folder: the data folder is the private one
    ],
)
def test_the_layout_is_decided_from_the_configured_paths(tmp_path, data, private, same):
    conf = {"data_path": tmp_path / data}
    if private is not None:
        conf["private_path"] = tmp_path / private
    assert state_files.unsigned_allowed(conf) is same
    assert state_files.shared_layout(conf) is not same


def test_the_layout_does_not_look_at_the_disk(tmp_path):
    """Neither folder exists: the answer is the same, from the strings."""
    conf = {"data_path": tmp_path / "a", "private_path": tmp_path / "a"}
    with (
        patch("os.path.samefile", side_effect=AssertionError("disk")),
        patch("os.path.realpath", side_effect=AssertionError("disk")),
    ):
        assert state_files.unsigned_allowed(conf) is True
        assert state_files.unsigned_allowed({**conf, "private_path": tmp_path / "b"}) is False


def test_without_a_private_folder_the_data_folder_is_the_private_folder(tmp_path):
    """Scripts and library callers set data_path only: as before, their
    files load, params.json is kept there, and the key lasts across a restart."""
    conf = {"data_path": tmp_path}
    assert state_files.loads_trusted(pickle.dumps([1]), state_files.KIND_HISTORY, conf, "x") == [1]
    assert state_files.params_path(conf) == tmp_path / "params.json"
    _run(state_files.write_params(conf, None, {"x": 1}))
    assert _run(state_files.read_params(conf)) == {"x": 1}
    content = state_files.dumps_signed({"m": 1}, state_files.KIND_MLFORECASTER, conf)
    state_files._keys.clear()  # a restart
    assert state_files.loads_trusted(content, state_files.KIND_MLFORECASTER, conf, "m") == {"m": 1}
    assert (tmp_path / state_files.KEY_FILE).exists()
    assert state_files.shared_layout(conf) is False


def test_a_configured_private_folder_that_is_missing_is_not_replaced(tmp_path):
    conf = {"data_path": tmp_path, "private_path": tmp_path / "missing"}
    with pytest.raises(state_files.SigningKeyUnusable) as caught:
        state_files.dumps_signed({"m": 1}, state_files.KIND_MLFORECASTER, conf)
    assert "private folder" in str(caught.value)
    foreign = _foreign("m")
    with pytest.raises(state_files.UntrustedPickle):
        state_files.loads_trusted(foreign, state_files.KIND_MLFORECASTER, conf, "m")
    assert list(tmp_path.iterdir()) == []


def test_the_shipped_digest_is_only_trusted_as_history(tmp_path):
    conf = _split(tmp_path)
    content = (TEST_ROOT / "data" / "long_train_data.pkl").read_bytes()
    assert state_files.loads_trusted(content, state_files.KIND_HISTORY, conf, "l") is not None
    for kind in (
        state_files.KIND_MLFORECASTER,
        state_files.KIND_MLREGRESSOR,
        state_files.KIND_ADJUST_PV,
        state_files.KIND_WEATHER_CACHE,
    ):
        with pytest.raises(state_files.UntrustedPickle):
            state_files.loads_trusted(content, kind, conf, "l")


# Links, FIFOs and folders where a file should be


@posix
def test_folder_descriptors_are_used_on_posix():
    assert state_files._DIR_FDS is True


@posix
def test_a_data_folder_swapped_for_a_link_to_the_private_folder_is_still_shared(tmp_path):
    """A swap of the data folder: /share/emhass renamed away and a link to /data put in
    its place. Untagged files are still refused, wherever the link points."""
    private = tmp_path / "data"
    private.mkdir()
    (tmp_path / "share").mkdir()
    data = tmp_path / "share" / "emhass"
    data.symlink_to(private)
    (private / "long_train_data.pkl").write_bytes(_foreign("swap"))
    conf = {"data_path": data, "private_path": private}
    with pytest.raises(state_files.UntrustedPickle):
        state_files.load_trusted_now(data / "long_train_data.pkl", state_files.KIND_HISTORY, conf)
    assert MARKER_CALLS == []


def _fake_forecast(conf, drops=None):
    from emhass.forecast import Forecast

    fake = types.SimpleNamespace(
        emhass_conf=conf, logger=logger, dry_run=False, var_load="sensor.power_load_no_var_loads"
    )
    fake._drop_cache = (lambda path: drops.append(path)) if drops is not None else (lambda p: None)
    fake.get_cached_forecast_data = types.MethodType(Forecast.get_cached_forecast_data, fake)
    fake._get_load_forecast_typical = types.MethodType(Forecast._get_load_forecast_typical, fake)
    return fake


@posix
@pytest.mark.parametrize("layout", ["shared", "private"])
def test_a_fifo_in_place_of_the_typical_load_file_is_refused_at_once(tmp_path, layout):
    """The deterministic swap opened long_train_data.pkl as a FIFO and wrote the pickle
    into it after the folder check. A FIFO is refused before anything is read."""
    conf = _split(tmp_path)
    if layout == "private":
        conf["data_path"] = conf["private_path"]
    fifo = conf["data_path"] / "long_train_data.pkl"
    os.mkfifo(fifo)
    fake = _fake_forecast(conf)
    assert _with_timeout(lambda: _run(fake._get_load_forecast_typical()), fifo=fifo) is False
    assert MARKER_CALLS == []


@posix
def test_a_link_in_place_of_a_model_in_a_shared_folder_is_refused(tmp_path):
    """Even to a file EMHASS signed itself: in a shared folder a link is not followed."""
    from emhass import command_line

    conf = _split(tmp_path)
    elsewhere = tmp_path / "elsewhere_mlf.pkl"
    elsewhere.write_bytes(state_files.dumps_signed({"m": 1}, state_files.KIND_MLFORECASTER, conf))
    (conf["data_path"] / "house_mlf.pkl").symlink_to(elsewhere)
    inp = {"params": {"passed_data": {"model_type": "house"}}, "emhass_conf": conf}
    assert _run(command_line.forecast_model_predict(inp, logger)) is None
    with pytest.raises(state_files.UntrustedPickle) as caught:
        state_files.load_trusted_now(
            conf["data_path"] / "house_mlf.pkl", state_files.KIND_MLFORECASTER, conf
        )
    assert "not a regular file" in str(caught.value)


@posix
def test_a_link_in_place_of_a_model_in_the_private_folder_is_followed(tmp_path):
    """Default layout: as before, a link the owner made is read through."""
    folder = tmp_path / "data"
    folder.mkdir()
    conf = {"data_path": folder, "private_path": folder}
    (tmp_path / "real.pkl").write_bytes(pickle.dumps({"m": 2}))
    (folder / "house_mlf.pkl").symlink_to(tmp_path / "real.pkl")
    assert state_files.load_trusted_now(
        folder / "house_mlf.pkl", state_files.KIND_MLFORECASTER, conf
    ) == {"m": 2}


@posix
def test_a_folder_or_device_in_place_of_a_pickle_is_refused(tmp_path):
    conf = _split(tmp_path)
    (conf["data_path"] / "a_mlf.pkl").mkdir()
    for path in (conf["data_path"] / "a_mlf.pkl", pathlib.Path("/dev/null")):
        with pytest.raises(state_files.UntrustedPickle):
            state_files.load_trusted_now(path, state_files.KIND_MLFORECASTER, conf)


@posix
@pytest.mark.parametrize("name", [state_files.PARAMS_FILE, state_files.INJECTION_FILE])
def test_a_link_or_fifo_in_place_of_a_state_file_is_refused(tmp_path, name):
    conf = _split(tmp_path)
    target = conf["data_path"] / "placed.json"
    target.write_bytes(orjson.dumps({"params": {"x": 1}, "a": "b"}))
    (conf["private_path"] / name).symlink_to(target)
    reader = (
        state_files.read_params if name == state_files.PARAMS_FILE else state_files.read_injection
    )
    with pytest.raises(state_files.StateFileUnreadable):
        _run(reader(conf))
    (conf["private_path"] / name).unlink()
    os.mkfifo(conf["private_path"] / name)
    with pytest.raises(state_files.StateFileUnreadable):
        _with_timeout(lambda: _run(reader(conf)), fifo=conf["private_path"] / name)


# Every load path refuses a foreign file in a shared folder


def test_a_foreign_ml_fit_history_file_is_not_loaded(tmp_path):
    """get_data_from_file: <model_type>.pkl for the ML fit."""
    from emhass import command_line

    conf = _split(tmp_path)
    (conf["data_path"] / "house.pkl").write_bytes(_foreign("history"))
    ctx = types.SimpleNamespace(
        params={
            "passed_data": {
                "historic_days_to_retrieve": 9,
                "model_type": "house",
                "var_model": "sensor.x",
            }
        },
        emhass_conf=conf,
        get_data_from_file=True,
    )
    with pytest.raises(state_files.UntrustedPickle):
        _run(command_line._prepare_ml_fit_predict(ctx))
    assert MARKER_CALLS == []


def test_a_foreign_test_df_final_is_not_loaded_by_the_file_retrieval(tmp_path):
    from emhass import command_line

    conf = _split(tmp_path)
    (conf["data_path"] / "test_df_final.pkl").write_bytes(_foreign("df_final"))
    with pytest.raises(state_files.UntrustedPickle):
        _run(
            command_line._retrieve_from_file(
                conf, "test_df_final.pkl", types.SimpleNamespace(), {}, {}
            )
        )
    assert MARKER_CALLS == []


def test_a_foreign_test_df_final_is_not_loaded_for_the_ha_config(tmp_path):
    """set_input_data_dict reads the Home Assistant config from it with get_data_from_file."""
    from emhass import command_line

    conf = {
        **_split(tmp_path),
        "root_path": TEST_ROOT / "src/emhass/",
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "associations_path": TEST_ROOT / "src/emhass/data/associations.csv",
        "options_path": tmp_path / "options_missing.json",
        "secrets_path": tmp_path / "secrets_missing.yaml",
    }
    (conf["data_path"] / "test_df_final.pkl").write_bytes(_foreign("ha_config"))

    async def go():
        config = await utils.build_config(conf, logger, conf["defaults_path"])
        _, secrets = await utils.build_secrets(conf, logger, no_response=True)
        params = await utils.build_params(conf, secrets, config, logger)
        return await command_line.set_input_data_dict(
            conf,
            "profit",
            orjson.dumps(params).decode(),
            "{}",
            "publish-data",
            logger,
            get_data_from_file=True,
        )

    with pytest.raises(state_files.UntrustedPickle):
        _run(go())
    assert MARKER_CALLS == []


def test_a_foreign_test_df_final_is_not_loaded_for_the_load_forecast(tmp_path):
    from unittest.mock import MagicMock

    from emhass import forecast as forecast_module
    from emhass.forecast import Forecast

    conf = _split(tmp_path)
    (conf["data_path"] / "test_df_final.pkl").write_bytes(_foreign("load_forecast"))
    fcst = object.__new__(Forecast)
    fcst.emhass_conf = conf
    fcst.get_data_from_file = True
    fcst.logger = logger
    fcst.var_load = "sensor.load"
    fcst.time_zone = None
    fcst.freq = pd.Timedelta("30min")
    fcst.params = {}
    fcst.retrieve_hass_conf = {"hass_url": "http://h.invalid/", "long_lived_token": "t"}
    with patch.object(forecast_module, "RetrieveHass", MagicMock()):
        with pytest.raises(state_files.UntrustedPickle):
            _run(fcst._prepare_hass_load_data(3, "naive"))
    assert MARKER_CALLS == []


def test_the_ml_forecaster_load_method_refuses_a_foreign_model(tmp_path):
    from emhass.forecast import Forecast

    conf = _split(tmp_path)
    (conf["data_path"] / "house_mlf.pkl").write_bytes(_foreign("mlf_method"))
    fake = types.SimpleNamespace(
        emhass_conf=conf, logger=logger, params={"passed_data": {"model_type": "house"}}
    )
    assert _run(Forecast._load_mlf_model(fake, None, False)) is False
    assert MARKER_CALLS == []


def _adjust_pv(conf):
    from emhass import command_line

    refit = AsyncMock(return_value=False)
    forecast = pd.Series([1.0], name="p")
    with (
        patch.object(command_line, "_retrieve_and_fit_pv_model", refit),
        patch.object(command_line, "is_model_outdated", return_value=False),
    ):
        out = _run(
            command_line.adjust_pv_forecast(
                logger, types.SimpleNamespace(), forecast, False, {}, {}, None, conf, None
            )
        )
    return refit, out, forecast


def test_a_foreign_adjusted_pv_model_is_not_loaded_and_is_fitted_again(tmp_path):
    conf = _split(tmp_path)
    (conf["data_path"] / "adjust_pv_regressor.pkl").write_bytes(_foreign("adjust"))
    refit, out, forecast = _adjust_pv(conf)
    assert refit.await_count == 1
    assert out is forecast
    assert MARKER_CALLS == []


def test_an_adjusted_pv_model_signed_as_another_kind_is_fitted_again(tmp_path):
    conf = _split(tmp_path)
    path = conf["data_path"] / "adjust_pv_regressor.pkl"
    path.write_bytes(state_files.dumps_signed({"m": 1}, state_files.KIND_MLFORECASTER, conf))
    refit, out, forecast = _adjust_pv(conf)
    assert refit.await_count == 1
    assert out is forecast


# The signing key


@pytest.mark.parametrize(
    "content", [b"", b"00" * 16, b"00" * 31, b"00" * 33, b"zz" * 32, bytes(range(64))]
)
def test_a_key_file_that_is_not_a_key_is_refused_without_waiting(tmp_path, content, recorded):
    log, handler = recorded
    conf = _split(tmp_path)
    key = conf["private_path"] / state_files.KEY_FILE
    key.write_bytes(content)
    start = time.monotonic()
    with pytest.raises(state_files.SigningKeyUnusable) as caught:
        state_files.signing_key(conf)
    assert isinstance(caught.value, pickle.UnpicklingError)  # the callers' fallbacks run
    assert str(caught.value) == state_files.KEY_UNUSABLE_TEXT
    tagged = pickle.dumps({"m": 1}) + state_files._TRAILER_MAGIC + b"\0" * 32
    with pytest.raises(state_files.UntrustedPickle):
        state_files.loads_trusted(tagged, state_files.KIND_WEATHER_CACHE, conf, "w")
    saved = _run(
        state_files.save_signed(
            {"m": 1}, state_files.KIND_MLFORECASTER, conf, conf["data_path"] / "m_mlf.pkl", log
        )
    )
    assert saved is False
    assert not (conf["data_path"] / "m_mlf.pkl").exists()
    assert "Delete the file and restart EMHASS" in handler.text(logging.ERROR)
    assert time.monotonic() - start < 0.5
    assert key.read_bytes() == content  # never replaced
    assert state_files._keys == {}  # nothing unusable is kept


def test_a_folder_in_place_of_the_key_is_refused(tmp_path, recorded):
    log, handler = recorded
    conf = _split(tmp_path)
    (conf["private_path"] / state_files.KEY_FILE).mkdir()
    assert state_files.ensure_signing_key(conf, log) is False
    assert state_files.KEY_UNUSABLE_TEXT in handler.text(logging.ERROR)


def test_a_good_key_is_made_once_and_kept(tmp_path, recorded):
    log, _ = recorded
    conf = _split(tmp_path)
    assert state_files.ensure_signing_key(conf, log) is True
    key = conf["private_path"] / state_files.KEY_FILE
    assert len(bytes.fromhex(key.read_text())) == 32
    first = key.read_bytes()
    state_files._keys.clear()
    assert state_files.ensure_signing_key(conf, log) is True
    assert key.read_bytes() == first
    assert [p.name for p in conf["private_path"].iterdir()] == [state_files.KEY_FILE]


@posix
def test_a_link_in_place_of_the_key_is_refused(tmp_path):
    conf = _split(tmp_path)
    (tmp_path / "k").write_text("00" * 32)
    (conf["private_path"] / state_files.KEY_FILE).symlink_to(tmp_path / "k")
    with pytest.raises(state_files.SigningKeyUnusable):
        state_files.signing_key(conf)


def _make_key_in(folder: str, barrier, results) -> None:
    from emhass import state_files as sf

    barrier.wait(60)
    results.put(sf.signing_key({"data_path": folder, "private_path": folder}).hex())


def test_one_key_when_processes_create_it_at_the_same_moment(tmp_path):
    """Eight processes, released together by a barrier, all end up with the one key."""
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(8)
    results = ctx.Queue()
    procs = [
        ctx.Process(target=_make_key_in, args=(str(tmp_path), barrier, results)) for _ in range(8)
    ]
    for proc in procs:
        proc.start()
    try:
        keys = [results.get(timeout=120) for _ in procs]
    finally:
        for proc in procs:
            proc.join(60)
            if proc.is_alive():
                proc.terminate()
    assert len(set(keys)) == 1
    assert [p.name for p in tmp_path.iterdir()] == [state_files.KEY_FILE]
    assert (tmp_path / state_files.KEY_FILE).read_text() == keys[0]


# Writing into a shared data folder


# The entities folder at start-up


def _entities_conf(tmp_path):
    conf = _split(tmp_path)
    ent = conf["data_path"] / "entities"
    return conf, ent


def test_start_up_empties_the_entities_folder_but_not_folders_in_it(tmp_path, recorded):
    log, handler = recorded
    conf, ent = _entities_conf(tmp_path)
    ent.mkdir()
    (ent / "sensor.a.json").write_text("{}")
    (ent / "metadata.json").write_text("{}")
    (ent / "keep").mkdir()
    assert state_files.empty_entities_folder(conf, log) == ent
    assert [p.name for p in ent.iterdir()] == ["keep"]
    assert handler.records == []  # a folder is left alone, not tried and skipped


def test_an_entity_file_that_cannot_be_deleted_does_not_stop_start_up(tmp_path, recorded):
    """A file turned into a folder between the listing and the delete."""
    log, handler = recorded
    conf, ent = _entities_conf(tmp_path)
    ent.mkdir()
    (ent / "sensor.a.json").write_text("{}")
    (ent / "sensor.b.json").write_text("{}")
    real_unlink = os.unlink

    def unlink(path, *args, **kwargs):
        if str(path).endswith("sensor.a.json"):
            raise IsADirectoryError(21, "Is a directory")
        return real_unlink(path, *args, **kwargs)

    with patch.object(state_files.os, "unlink", unlink):
        assert state_files.empty_entities_folder(conf, log) == ent
    assert [p.name for p in ent.iterdir()] == ["sensor.a.json"]
    assert "could not be deleted" in handler.text(logging.WARNING)


@posix
@pytest.mark.parametrize("layout", ["shared", "private_is_data"])
def test_start_up_does_not_empty_the_folder_an_entities_link_points_to(tmp_path, layout, recorded):
    """A shared folder with entities -> /data: and start-up deleted params.json, the API token,
    the signing key and options.json."""
    log, handler = recorded
    conf, ent = _entities_conf(tmp_path)
    if layout == "private_is_data":
        conf["data_path"] = conf["private_path"] / "sub"
        conf["data_path"].mkdir()
        ent = conf["data_path"] / "entities"
    guarded = tmp_path / "guarded"
    guarded.mkdir()
    for name in ("params.json", "emhass_api_token", "data_signing.key", "options.json"):
        (guarded / name).write_text("x")
    ent.symlink_to(guarded)
    state_files.empty_entities_folder(conf, log)
    assert sorted(p.name for p in guarded.iterdir()) == [
        "data_signing.key",
        "emhass_api_token",
        "options.json",
        "params.json",
    ]
    assert not os.path.lexists(ent)  # the link itself is gone
    assert "was a link" in handler.text(logging.WARNING)


@posix
def test_start_up_removes_links_in_the_entities_folder_not_their_targets(tmp_path, recorded):
    log, _ = recorded
    conf, ent = _entities_conf(tmp_path)
    ent.mkdir()
    (conf["private_path"] / "params.json").write_text("x")
    (ent / "sensor.a.json").symlink_to(conf["private_path"] / "params.json")
    (ent / "sub").symlink_to(conf["private_path"])
    state_files.empty_entities_folder(conf, log)
    assert list(ent.iterdir()) == []
    assert (conf["private_path"] / "params.json").read_text() == "x"


# The web server's start: folders, key, the split layout


def test_the_private_folder_is_the_one_data_path_names(tmp_path, monkeypatch):
    from emhass import web_server

    monkeypatch.setattr(web_server, "emhass_conf", {})
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "data"))
    _run(web_server._setup_paths())
    assert web_server.emhass_conf["private_path"] == pathlib.Path(tmp_path / "data")
    assert web_server.emhass_conf["data_path"] == pathlib.Path(tmp_path / "data")


def test_a_missing_data_path_falls_back_with_its_private_folder(tmp_path, monkeypatch):
    from emhass import web_server

    missing = tmp_path / "missing"
    conf = {"data_path": missing, "private_path": missing}
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    root = tmp_path / "root"
    # "/data/" stands for a folder that is not there either
    with patch.object(web_server, "Path", side_effect=lambda p: pathlib.Path(tmp_path / "nodata")):
        web_server._validate_data_path(root)
    assert conf["data_path"] == root / "data/"
    assert conf["private_path"] == conf["data_path"]


def test_a_missing_private_folder_is_made_when_data_path_is_moved(tmp_path, monkeypatch, recorded):
    """DATA_PATH names a folder that is not there while options.json moves
    data_path: the folder is made (owner only) rather than every action failing."""
    from emhass import web_server

    log, handler = recorded
    share = tmp_path / "share"
    share.mkdir()
    conf = {"data_path": share, "private_path": tmp_path / "missing"}
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server.app, "logger", log)
    web_server._validate_data_path(tmp_path)
    assert (tmp_path / "missing").is_dir()
    assert conf["data_path"] == tmp_path / "missing"
    assert conf["input_path"] == share
    assert "DATA_PATH names did not exist" in handler.text(logging.WARNING)
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / "missing").stat().st_mode) & 0o077 == 0


def test_a_private_folder_that_cannot_be_made_stops_start_up_with_its_cause(
    tmp_path, monkeypatch, recorded
):
    from emhass import web_server

    log, _ = recorded
    share = tmp_path / "share"
    share.mkdir()
    (tmp_path / "file").write_text("x")
    conf = {"data_path": share, "private_path": tmp_path / "file" / "sub"}
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server.app, "logger", log)
    with pytest.raises(web_server.PrivateFolderUnusable) as caught:
        web_server._validate_data_path(tmp_path)
    assert "DATA_PATH" in str(caught.value)
    assert str(tmp_path) not in str(caught.value)
    assert "input_path" not in conf  # nothing was moved to a folder that is not there


def _start_conf(tmp_path, data, private) -> dict:
    return {
        "data_path": data,
        "private_path": private,
        "config_path": tmp_path / "config.json",
        "options_path": tmp_path / "options_missing.json",
        "secrets_path": tmp_path / "secrets_missing.yaml",
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "associations_path": TEST_ROOT / "src/emhass/data/associations.csv",
        "legacy_config_path": tmp_path / "legacy_missing.yaml",
        "root_path": TEST_ROOT / "src/emhass/",
    }


def test_start_up_removes_old_pickles_from_both_folders(tmp_path, monkeypatch):
    from emhass import web_server

    folders = _split(tmp_path)
    conf = _start_conf(tmp_path, folders["data_path"], folders["private_path"])
    for folder in (conf["data_path"], conf["private_path"]):
        (folder / "params.pkl").write_bytes(b"old")
        (folder / "injection_dict.pkl").write_bytes(b"old")
    _, secrets = _run(utils.build_secrets(dict(conf), logger, no_response=True))
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server, "params_secrets", secrets)
    config = _run(utils.build_config(conf, logger, str(conf["defaults_path"]), None, None))
    _run(web_server._build_and_save_params(config, "profit", "INFO", conf["config_path"]))
    for folder in (conf["data_path"], conf["private_path"]):
        assert not (folder / "params.pkl").exists()
        assert not (folder / "injection_dict.pkl").exists()


@pytest.fixture
def split_web(tmp_path, monkeypatch):
    """The real app with the data folder apart from the private folder."""
    from emhass import web_server

    folders = _split(tmp_path)
    conf = _start_conf(tmp_path, folders["data_path"], folders["private_path"])
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    return types.SimpleNamespace(
        ws=web_server, conf=conf, client=web_server.app.test_client(), **folders
    )


def test_foreign_state_files_in_the_shared_folder_are_not_read(split_web):
    """params.json and injection_dict.json placed in /share/emhass: EMHASS reads the
    ones in the private folder only."""
    web = split_web
    (web.data_path / "params.json").write_bytes(
        state_files.params_content(None, {"optim_conf": {"costfun": "placed"}})
    )
    (web.data_path / "injection_dict.json").write_bytes(b'{"table1": "<script>placed</script>"}')
    _run(state_files.write_params(web.conf, None, {"optim_conf": {"costfun": "cost"}}))
    _run(web.ws._save_injection_dict({"table1": "<table>own</table>"}, web.data_path))
    assert (web.private_path / "injection_dict.json").exists()

    params, costfun = _run(web.ws._load_params(web.conf, logger))
    assert costfun == "cost"

    async def page(path):
        return await (await web.client.get(path)).get_data(as_text=True)

    index = _run(page("/"))
    assert "<table>own</table>" in index
    assert "placed" not in index
    assert "placed" not in _run(page("/configuration"))


def _post_config(web, body: bytes):
    async def go():
        r = await web.client.post(
            "/set-config", data=body, headers={"Content-Type": "application/json"}
        )
        return r.status_code, await r.get_data(as_text=True)

    return _run(go())


def test_set_config_saves_params_in_the_private_folder(split_web, monkeypatch):
    web = split_web
    _, secrets = _run(utils.build_secrets(dict(web.conf), logger, no_response=True))
    monkeypatch.setattr(web.ws, "params_secrets", secrets)
    assert _post_config(web, b'{"battery_minimum_state_of_charge": 0.3}')[0] == 200
    assert (web.private_path / "params.json").exists()
    assert not (web.data_path / "params.json").exists()


def test_set_config_takes_back_a_saved_model_type_it_would_refuse_as_new(split_web, monkeypatch):
    """The configuration saved back as /get-config returned it."""
    web = split_web
    _, secrets = _run(utils.build_secrets(dict(web.conf), logger, no_response=True))
    monkeypatch.setattr(web.ws, "params_secrets", secrets)
    _run(
        state_files.write_params(
            web.conf, None, {"optim_conf": {"model_type": "Load forecast (house+EV): v2"}}
        )
    )
    old = b'{"model_type": "Load forecast (house+EV): v2"}'
    assert _post_config(web, old)[0] == 200
    status, body = _post_config(web, b'{"model_type": "x:y"}')
    assert status == 400
    assert "model_type" in body


# Saves of each kind are signed with their own kind


class _FakeForecaster:
    def __init__(self, data, model_type, *args, **kwargs):
        self.model_type = model_type

    async def fit(self, split_date_delta=None, perform_backtest=False):
        return pd.DataFrame(), None


def _has_trailer(content: bytes) -> bool:
    return content[-state_files._TRAILER_LEN : -state_files._TAG_LEN] == state_files._TRAILER_MAGIC


def test_a_fitted_ml_forecaster_is_saved_signed(tmp_path):
    from emhass import command_line

    conf = _settled(tmp_path)
    inp = {
        "params": {
            "passed_data": {
                "model_type": "house",
                "var_model": "sensor.x",
                "sklearn_model": "KNeighborsRegressor",
                "num_lags": 2,
                "split_date_delta": "48h",
                "perform_backtest": False,
            }
        },
        "emhass_conf": conf,
        "df_input_data": pd.DataFrame(),
    }
    with patch.object(command_line, "MLForecaster", _FakeForecaster):
        _run(command_line.forecast_model_fit(inp, logger))
    path = conf["data_path"] / "house_mlf.pkl"
    assert _has_trailer(path.read_bytes())
    loaded = state_files.load_trusted_now(path, state_files.KIND_MLFORECASTER, conf)
    assert loaded.model_type == "house"


class _Tunable:
    model_type = "house"

    async def tune(self, **kwargs):
        return pd.DataFrame()


def test_a_tuned_ml_forecaster_is_saved_signed(tmp_path):
    from emhass import command_line

    conf = _settled(tmp_path)
    path = conf["data_path"] / "house_mlf.pkl"
    path.write_bytes(state_files.dumps_signed(_Tunable(), state_files.KIND_MLFORECASTER, conf))
    inp = {
        "params": {
            "passed_data": {"model_type": "house", "n_trials": 1, "split_date_delta": "48h"}
        },
        "emhass_conf": conf,
        "df_input_data": pd.DataFrame(),
    }
    path.write_bytes(b"unsigned placeholder")
    with patch.object(state_files, "load_trusted_file", AsyncMock(return_value=_Tunable())):
        try:
            _run(command_line.forecast_model_tune(inp, logger))
        except Exception:  # noqa: BLE001 - what the stand-in lacks after the save
            pass
    content = path.read_bytes()
    assert _has_trailer(content)
    assert isinstance(
        state_files.loads_trusted(content, state_files.KIND_MLFORECASTER, conf, "m"), _Tunable
    )


class _FakeRegressor:
    def __init__(self, *args, **kwargs):
        self.model_type = args[1]

    async def fit(self, date_features=None):
        return True


def test_a_fitted_ml_regressor_is_saved_signed(tmp_path):
    from emhass import command_line

    conf = _settled(tmp_path)
    inp = {
        "params": {
            "passed_data": {
                "model_type": "house",
                "regression_model": "LinearRegression",
                "features": ["a"],
                "target": "b",
                "timestamp": "ts",
                "date_features": [],
            }
        },
        "emhass_conf": conf,
        "df_input_data": pd.DataFrame(),
    }
    with patch.object(command_line, "MLRegressor", _FakeRegressor):
        _run(command_line.regressor_model_fit(inp, logger))
    content = (conf["data_path"] / "house_mlr.pkl").read_bytes()
    assert _has_trailer(content)
    with pytest.raises(state_files.UntrustedPickle):
        state_files.loads_trusted(content, state_files.KIND_MLFORECASTER, conf, "m")


def test_a_fitted_adjusted_pv_model_is_saved_signed(tmp_path):
    from emhass.forecast import Forecast

    conf = _settled(tmp_path)
    index = pd.date_range("2026-01-01", periods=40, freq="30min", tz="UTC")
    x = pd.DataFrame({"a": range(40), "b": [v % 7 for v in range(40)]}, index=index, dtype=float)
    y = pd.Series([2.0 * v for v in range(40)], index=index, name="y")
    fake = types.SimpleNamespace(
        emhass_conf=conf,
        logger=logger,
        dry_run=False,
        data_adjust_pv=x.assign(y=y),
        x_adjust_pv=x,
        y_adjust_pv=y,
    )
    _run(Forecast.adjust_pv_forecast_fit(fake, n_splits=2, regression_model="LinearRegression"))
    path = conf["data_path"] / "adjust_pv_regressor.pkl"
    assert _has_trailer(path.read_bytes())
    model = state_files.load_trusted_now(path, state_files.KIND_ADJUST_PV, conf)
    assert hasattr(model, "predict")
    with pytest.raises(state_files.UntrustedPickle):
        state_files.load_trusted_now(path, state_files.KIND_MLREGRESSOR, conf)


def test_the_weather_cache_is_saved_signed_and_a_refused_one_dropped(tmp_path):
    from emhass.forecast import Forecast

    conf = _settled(tmp_path)
    cache = conf["data_path"] / "weather_forecast_data.pkl"
    df = pd.DataFrame(
        {"temp_air": [1.0, 2.0]},
        index=pd.date_range("2026-01-01", periods=2, freq="30min", tz="UTC"),
    )
    fake = types.SimpleNamespace(emhass_conf=conf, logger=logger, dry_run=False)
    try:
        _run(Forecast.set_cached_forecast_data(fake, cache, df))
    except Exception:  # noqa: BLE001 - the trimming after the save needs a real Forecast
        pass
    assert _has_trailer(cache.read_bytes())
    loaded = state_files.load_trusted_now(cache, state_files.KIND_WEATHER_CACHE, conf)
    assert loaded.equals(df)
    with pytest.raises(state_files.UntrustedPickle):
        state_files.load_trusted_now(cache, state_files.KIND_MLFORECASTER, conf)

    # a cache whose tag does not match (signed as another kind) is refused and dropped
    cache.write_bytes(state_files.dumps_signed(df, state_files.KIND_MLFORECASTER, conf))
    drops: list = []
    forecast = _fake_forecast(conf, drops)
    assert _run(forecast.get_cached_forecast_data(str(cache))) is None
    assert drops == [str(cache)]
    assert MARKER_CALLS == []
    assert forecast._weather_cache_refused is True  # the refetched one is saved


# model_type


@pytest.mark.parametrize(
    "value",
    [
        ("W" + chr(0xE4) + "rmepumpe"),
        "heat pump (v2)",
        "load+pv",
        "house#1",
        "_x",
        "a" * 128,
        (chr(0x17B) + chr(0xD3) + chr(0x141) + "W 2"),
    ],
)
def test_plain_model_names_in_any_script_are_accepted(value):
    assert utils.validate_model_type(value) == value


@pytest.mark.parametrize(
    "value",
    [
        "<b>x",
        "x<b>",
        "a" * 129,
        "x&y",
        'x"y',
        "x'y",
        "x`y",
        "a/b",
        "a\\b",
        "x:y",
        "-x",
        ".x",
        "a..b",
        "x ",
        ("x" + chr(0x202E) + "y"),
        ("x" + chr(0x200B) + "y"),
        ("x" + chr(0xA0) + "y"),
        "x\ny",
        "",
        5,
    ],
)
def test_markup_path_and_control_characters_are_refused(value):
    with pytest.raises(utils.RuntimeParamError) as caught:
        utils.validate_model_type(value)
    if isinstance(value, str) and value:
        assert value not in str(caught.value)


def _check(value, set_type: str, log, runtime: bool, method: str | None = None):
    params = {"optim_conf": {"load_forecast_method": method} if method else {}}
    runtimeparams = {"model_type": value} if runtime else {}
    utils.check_model_type(value, set_type, runtimeparams, params, log)


@pytest.mark.parametrize("set_type", ["forecast-model-fit", "regressor-model-predict"])
def test_a_runtime_model_type_with_markup_is_refused_where_it_is_used(set_type, recorded):
    log, _ = recorded
    with pytest.raises(utils.RuntimeParamError):
        _check("<b>x</b>", set_type, log, runtime=True)
    with pytest.raises(utils.RuntimeParamError):
        _check("x:y", "dayahead-optim", log, runtime=True, method="mlforecaster")


def test_a_runtime_model_type_an_action_does_not_use_keeps_only_the_path_rule(recorded):
    log, handler = recorded
    _check("x:y", "dayahead-optim", log, runtime=True)
    _check("x:y", "dayahead-optim", log, runtime=True, method="typical")
    assert handler.records == []
    for value in ("../x", ".x", "a/b"):
        with pytest.raises(utils.RuntimeParamError):
            _check(value, "dayahead-optim", log, runtime=True)


@pytest.mark.parametrize("set_type", ["dayahead-optim", "publish-data", "weather-forecast-cache"])
def test_a_saved_model_type_never_fails_an_action_that_does_not_use_it(set_type, recorded):
    log, handler = recorded
    for value in ("Load forecast (house+EV)", ("heizung_w" + chr(0xE4) + "rme"), "x:y", "a/b"):
        _check(value, set_type, log, runtime=False)
    assert handler.records == []


@pytest.mark.parametrize("value", ["x:y", "-x", "house(1)?"])
def test_a_saved_model_type_that_worked_still_works_with_a_warning(value, recorded):
    log, handler = recorded
    _check(value, "forecast-model-predict", log, runtime=False)
    assert "saved model_type" in handler.text(logging.WARNING)
    assert value not in handler.text()


@pytest.mark.parametrize("value", ["a/b", "..", "x\ny"])
def test_a_saved_model_type_with_a_path_is_still_refused_where_used(value, recorded):
    log, _ = recorded
    with pytest.raises(utils.RuntimeParamError):
        _check(value, "forecast-model-fit", log, runtime=False)


def test_a_plain_saved_model_type_runs_without_a_warning(recorded):
    log, handler = recorded
    _check(("W" + chr(0xE4) + "rmepumpe (v2)"), "forecast-model-fit", log, runtime=False)
    assert handler.records == []


def test_set_config_refuses_a_model_type_with_markup_or_too_long():
    for value in ("<b>x", "a" * 129, "x:y"):
        assert utils.config_value_faults({"model_type": value})
    assert utils.config_value_faults({"model_type": ("W" + chr(0xE4) + "rmepumpe")}) == []
    # unchanged from the saved value: the older rule only
    assert utils.config_value_faults({"model_type": "x:y"}, saved_model_type="x:y") == []
    assert utils.config_value_faults({"model_type": "a/b"}, saved_model_type="a/b")


def test_start_up_says_once_that_the_saved_model_type_is_not_a_plain_name(recorded):
    log, handler = recorded
    utils.saved_model_type_warning({"optim_conf": {"model_type": "Load (house+EV): v2"}}, log)
    assert "model_type setting is not a plain name" in handler.text(logging.WARNING)
    assert "house+EV" not in handler.text()
    handler.records.clear()
    utils.saved_model_type_warning({"optim_conf": {"model_type": "long_train_data"}}, log)
    assert handler.records == []


# The request's own log lines, past the cap


def _full_log():
    from emhass import web_server

    # A literal bound: a wrong cap fails here at once instead of filling memory
    assert web_server.REQUEST_LOG_MAX_CHARS == 1 << 20
    log = web_server._RequestLog()
    line = "INFO - x - " + "y" * 989  # 1000 characters
    for _ in range(1100):
        if log.chars + len(line) > web_server.REQUEST_LOG_MAX_CHARS:
            break
        log.add("INFO", line)
    log.add("INFO", "y" * (web_server.REQUEST_LOG_MAX_CHARS - log.chars))
    assert log.chars == web_server.REQUEST_LOG_MAX_CHARS
    return web_server, log


def test_past_the_cap_ordinary_lines_are_dropped():
    ws, log = _full_log()
    count, chars = len(log.records), log.chars
    log.add("INFO", "INFO - x - one more")
    assert (len(log.records), log.chars, log.extra) == (count, chars, 0)


def test_past_the_cap_errors_and_action_lines_are_kept_cut_short():
    ws, log = _full_log()
    log.add("ERROR", "ERROR - x - " + "e" * 5000)
    log.add("INFO", "INFO - x -  >> Performing optimization " + "z" * 5000)
    assert log.extra == 2
    assert len(log.records[-2]) == len(log.records[-1]) == ws.REQUEST_LOG_LINE_MAX
    assert log.records[-2].startswith("ERROR - x - e")
    assert " >> Performing" in log.records[-1]


def test_past_the_extra_lines_the_latest_error_takes_the_last_place():
    ws, log = _full_log()
    for n in range(ws.REQUEST_LOG_MAX_EXTRA):
        log.add("INFO", f"INFO - x -  >> step {n}")
    count = len(log.records)
    log.add("ERROR", "ERROR - x - the late error")
    assert len(log.records) == count
    assert log.extra == ws.REQUEST_LOG_MAX_EXTRA
    assert log.lines()[-1] == "ERROR - x - the late error"


def test_a_dry_runs_lines_do_not_reach_the_requests_lines():
    from emhass import web_server

    log = web_server._RequestLog()
    # The app logger's own level, as initialize() sets it: test_web_server.py sets the
    # "emhass" logger to CRITICAL at import, which app.logger would otherwise inherit
    app_logger = web_server.app.logger
    saved = app_logger.level
    app_logger.setLevel(logging.INFO)
    token = web_server._request_log.set(log)
    try:
        dry = web_server._dry_run_log.set([])
        try:
            web_server.app.logger.error("dry error")
        finally:
            web_server._dry_run_log.reset(dry)
        web_server.app.logger.error("own error")
    finally:
        web_server._request_log.reset(token)
        app_logger.setLevel(saved)
    assert [line for line in log.lines() if "error" in line] == [
        f"ERROR - {web_server.app.logger.name} - own error"
    ]


def test_the_request_log_is_closed_and_unset_when_the_request_ends():
    from emhass import web_server

    seen = {}

    async def inner(name):
        seen["log"] = web_server._request_log.get()
        raise RuntimeError("boom")

    with patch.object(web_server, "_action_call_logged", inner):
        with pytest.raises(RuntimeError):
            _run(web_server.action_call("publish-data"))
    assert seen["log"] is not None
    assert seen["log"].closed is True
    assert web_server._request_log.get() is None


# Runtime parameters in the log line


def test_credentials_and_the_location_are_masked_in_nested_objects_and_lists():
    from emhass import web_server

    runtime = {
        "solcast_api_key": "S",
        "Latitude": 1.5,
        "hass_url": "http://h.invalid",
        "emhass_api_token": "T",
        "my_token_value": "T2",
        "nested": {"influxdb_password": "P", "ok": 1},
        "listed": [{"apikey_x": "K"}, {"ok": 2}],
        "time_zone": "Europe/Paris",
        "solar_forecast_kwp": 5,
    }
    out = web_server._redacted_params(runtime)
    text = str(out)
    for secret in ("'S'", "1.5", "h.invalid", "'T'", "'T2'", "'P'", "'K'"):
        assert secret not in text
    assert out["nested"]["ok"] == 1
    assert out["listed"][1] == {"ok": 2}
    assert out["time_zone"] == "Europe/Paris"
    assert out["solar_forecast_kwp"] == 5


def test_an_authorization_header_value_in_the_runtime_parameters_is_masked():
    from emhass import web_server

    out = web_server._redacted_params({"Authorization": "Bearer X", "my_credential": "Y"})
    assert out == {"Authorization": "***", "my_credential": "***"}


def test_the_dry_run_route_masks_runtime_secrets_like_the_action_route(caplog, tmp_path):
    """The dry-run route logged them with api_auth.redacted."""
    from emhass import web_server

    async def go():
        client = web_server.app.test_client()
        return await client.post(
            "/api/v1/dry-run/dayahead-optim",
            json={"solcast_api_key": "FAKE-SOLCAST-42", "nested": {"influxdb_password": "FAKE-PW"}},
        )

    with (
        caplog.at_level(logging.INFO, logger=web_server.app.logger.name),
        patch.object(web_server, "emhass_conf", {"data_path": tmp_path, "private_path": tmp_path}),
        patch.object(web_server, "_load_params", AsyncMock(return_value=(None, None))),
    ):
        _run(go())
    assert "Passed runtime parameters" in caplog.text
    assert "FAKE-SOLCAST-42" not in caplog.text
    assert "FAKE-PW" not in caplog.text


# Log files: in the private folder of a shared layout, never through a link


@posix
def test_the_action_log_is_not_written_or_emptied_through_a_link(tmp_path, monkeypatch):
    """action_logs.txt -> the signing key: neither emptied nor appended to through it."""
    from emhass import web_server

    conf = _settled(tmp_path)
    key = conf["private_path"] / state_files.KEY_FILE
    state_files.signing_key(conf)
    before = key.read_bytes()
    link = conf["data_path"] / web_server.action_log_str
    link.symlink_to(key)
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    _run(web_server.clear_file_log())
    assert key.read_bytes() == before
    with pytest.raises(state_files.NotARegularFile):
        state_files.DataFolderFileHandler(str(link), True)
    assert key.read_bytes() == before
    assert link.is_symlink()


@posix
def test_the_start_up_log_handler_does_not_follow_a_link_in_a_shared_layout(tmp_path, recorded):
    log, handler = recorded
    conf = _settled(tmp_path)
    key = conf["private_path"] / state_files.KEY_FILE
    key.write_text("ab" * 32)
    (conf["data_path"] / "action_logs.txt").symlink_to(key)
    assert state_files.log_file_handler(conf["data_path"] / "action_logs.txt", conf, log) is None
    assert "logging to the console only" in handler.text(logging.ERROR)
    assert key.read_text() == "ab" * 32


@posix
def test_a_fifo_in_place_of_a_log_is_refused_at_once(tmp_path):
    conf = _settled(tmp_path)
    fifo = conf["data_path"] / "action_logs.txt"
    os.mkfifo(fifo)
    with pytest.raises(state_files.NotARegularFile):
        _with_timeout(lambda: state_files.DataFolderFileHandler(str(fifo), True), fifo=fifo)
    with pytest.raises(state_files.NotARegularFile):
        _with_timeout(lambda: state_files.empty_log_file(fifo), fifo=fifo)
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode)
    # with a reader on it the open itself works: the regular-file check refuses it
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(state_files.NotARegularFile):
            _with_timeout(lambda: state_files.DataFolderFileHandler(str(fifo), True), fifo=fifo)
    finally:
        os.close(reader)


@pytest.mark.parametrize("layout", ["shared", "default"])
def test_a_folder_in_place_of_a_log_file_is_logged_and_start_up_goes_on(tmp_path, layout, recorded):
    """A folder named action_logs.txt or logger_emhass.log stopped start-up."""
    log, handler = recorded
    conf = _settled(tmp_path) if layout == "shared" else {"data_path": tmp_path}
    for name in ("action_logs.txt", "logger_emhass.log"):
        (conf["data_path"] / name).mkdir()
        assert state_files.log_file_handler(conf["data_path"] / name, conf, log) is None
    assert handler.text(logging.ERROR).count("logging to the console only") == 2
    logger_obj, ch = utils.get_logger("data_folder_log_test", conf, save_to_file=True)
    try:
        assert isinstance(ch, logging.StreamHandler)
        assert not isinstance(ch, logging.FileHandler)
    finally:
        logger_obj.removeHandler(ch)


def test_the_action_log_in_a_private_data_folder_is_opened_as_before(tmp_path):
    path = tmp_path / "action_logs.txt"
    handler = state_files.DataFolderFileHandler(str(path), False)
    try:
        handler.emit(logging.LogRecord("x", logging.INFO, __file__, 1, "line one", None, None))
    finally:
        handler.close()
    assert "line one" in path.read_text()
    state_files.empty_log_file(path)
    assert path.read_text() == ""
    state_files.empty_log_file(tmp_path / "missing.txt")  # nothing to empty


# Leftovers, the start-up list, and the command line


def test_stale_temporary_files_in_the_private_folder_are_removed(tmp_path):
    conf = _split(tmp_path)
    old = conf["private_path"] / "params.json.1.abc.tmp"
    new = conf["private_path"] / "params.json.2.def.tmp"
    other = conf["private_path"] / "other.tmp"
    for path in (old, new, other):
        path.write_text("x")
    past = time.time() - state_files.STALE_TEMPORARY_S - 10
    os.utime(old, (past, past))
    os.utime(other, (past, past))
    state_files.remove_legacy_files(conf, logger)
    assert not old.exists()
    assert new.exists()
    assert other.exists()


def test_start_up_names_what_the_data_folder_no_longer_holds(tmp_path, recorded):
    """By name only: nothing is opened (a FIFO does not hold it), nothing followed, and
    only printable ASCII names are logged."""
    log, handler = recorded
    conf = _settled(tmp_path)
    data = conf["input_path"]
    for name in (
        "old_mlf.pkl",
        "old_mlr.pkl",
        "weather_forecast_data.pkl",
        "opt_res_latest.csv",
        "action_logs.txt",
        "data_load_forecast.csv",
        "long_train_data.pkl",
        "other.pkl",
    ):
        (data / name).write_bytes(b"x")
    (data / "entities").mkdir()
    expected = [
        "action_logs.txt",
        "entities",
        "old_mlf.pkl",
        "old_mlr.pkl",
        "opt_res_latest.csv",
        "weather_forecast_data.pkl",
    ]
    if os.name != "nt":
        (data / "bad\x1b[31m_mlf.pkl").write_bytes(b"x")
        os.mkfifo(data / "fifo_mlf.pkl")
        (data / "link_mlr.pkl").symlink_to(conf["private_path"] / "nothing")
        expected += ["bad\x1b[31m_mlf.pkl", "fifo_mlf.pkl", "link_mlr.pkl"]
    names = _with_timeout(lambda: state_files.leftover_files(conf))
    assert names == sorted(expected)
    _with_timeout(lambda: state_files.warn_leftover_files(conf, log))
    text = handler.text(logging.WARNING)
    assert "old_mlf.pkl" in text
    assert "forecast-model-fit" in text
    assert "entities" in text
    assert "\x1b" not in text
    assert "data_load_forecast.csv" not in text
    handler.records.clear()
    state_files.warn_leftover_files({"data_path": data, "private_path": data}, log)
    assert handler.records == []


def test_the_command_line_keeps_its_key_where_data_path_says(tmp_path, monkeypatch):
    from emhass import command_line

    app = tmp_path / "app"
    monkeypatch.setattr(command_line, "_package_root", lambda: app)
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "private"))
    share = tmp_path / "share"
    inside = tmp_path / "private" / "sub"
    # With DATA_PATH set: the DATA_PATH folder, for --data and for <config folder>/data
    # alike, outside DATA_PATH or inside it
    assert command_line.cli_private_path(share, True) == tmp_path / "private"
    assert command_line.cli_private_path(share / "data", False) == tmp_path / "private"
    assert command_line.cli_private_path(inside, True) == tmp_path / "private"
    assert command_line.cli_private_path(inside, False) == tmp_path / "private"
    # The one exception: <config folder>/data in the installation (/app/data), not --data
    assert command_line.cli_private_path(app / "data", False) == app / "data"
    assert command_line.cli_private_path(app / "data", True) == tmp_path / "private"
    # Strings, not the disk: a spelling that climbs out of the installation is outside it
    climbs = pathlib.Path(str(app) + os.sep + ".." + os.sep + "share" + os.sep + "data")
    assert command_line.cli_private_path(climbs, False) == tmp_path / "private"
    assert command_line.cli_private_path(tmp_path / "app2" / "data", False) == tmp_path / "private"
    monkeypatch.delenv("DATA_PATH")
    # No DATA_PATH: the data folder, as before (a checkout, a pip install, a Linux host
    # with an unrelated /data); the Docker image sets DATA_PATH=/data/
    assert command_line.cli_private_path(share, True) == share
    assert command_line.cli_private_path(share / "data", False) == share / "data"
    assert not hasattr(command_line, "CLI_DEFAULT_PRIVATE")


def _listing(folder: pathlib.Path) -> dict:
    """Every entry under ``folder``: its kind, bytes (or link target) and mtime."""
    out = {}
    for path in sorted(folder.rglob("*")):
        info = path.lstat()
        if path.is_symlink():
            what = ("link", os.readlink(path))
        elif path.is_dir():
            what = ("dir", None)
        elif stat.S_ISREG(info.st_mode):
            what = ("file", path.read_bytes())
        else:
            what = ("other", None)
        out[str(path.relative_to(folder))] = (what, info.st_mtime_ns)
    return out


def test_a_start_in_the_shared_layout_leaves_the_data_folder_as_it_was(tmp_path, monkeypatch):
    """The whole start with data_path=/share/emhass in options.json, every path a temp
    one: EMHASS's files (key, params.json, the action log, entities) are in the private
    folder, the data folder is not touched (links placed there stay as they are), and
    the start-up log names the saved model_type and the files no longer used there."""
    from emhass import web_server

    private, share = tmp_path / "data", tmp_path / "share" / "emhass"
    private.mkdir()
    share.mkdir(parents=True)
    (private / "options.json").write_text(orjson.dumps({"data_path": str(share)}).decode())
    (tmp_path / "secrets.yaml").write_text(
        "hass_url: http://127.0.0.1:9/\nlong_lived_token: " + "x" * 40 + "\n"
    )
    (tmp_path / "config.json").write_text('{"model_type": "Load (house+EV): v2"}')
    (share / "old_mlf.pkl").write_bytes(pickle.dumps({"m": 1}))
    (share / "data_load_forecast.csv").write_text("a,b\n")
    if os.name != "nt":
        (share / "entities").symlink_to(private)
        (private / "guarded.txt").write_text("keep")
        (share / "action_logs.txt").symlink_to(private / "guarded.txt")
    before = _listing(share)
    for name, value in {
        "DATA_PATH": str(private) + os.sep,
        "OPTIONS_PATH": str(private / "options.json"),
        "CONFIG_PATH": str(tmp_path / "config.json"),
        "SECRETS_PATH": str(tmp_path / "secrets.yaml"),
        "LEGACY_CONFIG_PATH": str(tmp_path / "legacy_missing.yaml"),
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("emhass_conf", "params_secrets", "injection_dict", "entity_path"):
        monkeypatch.setattr(web_server, name, {} if name != "entity_path" else pathlib.Path())
    monkeypatch.setattr(web_server, "continual_publish_thread", [])
    app_logger = web_server.app.logger
    saved = (app_logger.handlers[:], app_logger.level, app_logger.propagate)
    try:
        _run(web_server.initialize())
    finally:
        added = [h for h in app_logger.handlers if h not in saved[0]]
        for handler in added:
            app_logger.removeHandler(handler)
            handler.close()
        app_logger.setLevel(saved[1])
        app_logger.propagate = saved[2]
    conf = web_server.emhass_conf
    assert conf["input_path"] == share
    assert conf["data_path"] == conf["private_path"] == pathlib.Path(str(private) + os.sep)
    assert _listing(share) == before
    assert (private / state_files.KEY_FILE).exists()
    assert (private / "params.json").exists()
    log = (private / "action_logs.txt").read_text()
    assert "model_type setting is not a plain name" in log
    assert "old_mlf.pkl" in log
    assert "no longer reads or writes" in log
    assert "data_load_forecast.csv" not in log
    assert "house+EV" not in log
    if os.name != "nt":
        assert (private / "guarded.txt").read_text() == "keep"


def _export_input(conf):
    from unittest.mock import MagicMock

    index = pd.date_range("2026-01-01", periods=48, freq="30min", tz="UTC")
    rh = MagicMock()
    rh.use_influxdb = True
    rh.time_zone = index.tz
    rh.get_data = AsyncMock(return_value=True)
    rh.df_final = pd.DataFrame({"sensor.a": [float(v) for v in range(48)]}, index=index)
    params = {
        "passed_data": {
            "sensor_list": ["sensor.a"],
            "csv_filename": "export.csv",
            "start_time": "2026-01-01",
            "end_time": "2026-01-01",
            "resample_freq": "1h",
        }
    }
    return {"params": params, "rh": rh, "emhass_conf": conf}


@pytest.mark.parametrize("layout", ["shared", "default"])
def test_an_export_to_csv_is_written_where_emhass_keeps_its_files(tmp_path, layout):
    from emhass import command_line

    conf = _settled(tmp_path) if layout == "shared" else {"data_path": tmp_path}
    before = _listing(conf["input_path"]) if layout == "shared" else None
    assert _run(command_line.export_influxdb_to_csv(_export_input(conf), logger)) is True
    assert (conf["data_path"] / "export.csv").read_text().startswith("timestamp,")
    if layout == "shared":
        assert _listing(conf["input_path"]) == before


@posix
def test_an_export_to_csv_replaces_a_link_in_the_private_folder(tmp_path):
    from emhass import command_line

    conf = _settled(tmp_path)
    target = conf["private_path"] / "options.json"
    target.write_text("{}")
    (conf["data_path"] / "export.csv").symlink_to(target)
    assert _run(command_line.export_influxdb_to_csv(_export_input(conf), logger)) is True
    assert target.read_text() == "{}"
    assert not (conf["data_path"] / "export.csv").is_symlink()


def test_an_export_to_csv_called_as_the_web_server_calls_it_is_written(tmp_path):
    """The web server calls it without input_data_dict (its direct mode)."""
    from emhass import command_line

    conf = {
        **_settled(tmp_path),
        "root_path": TEST_ROOT / "src/emhass/",
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "associations_path": TEST_ROOT / "src/emhass/data/associations.csv",
        "options_path": tmp_path / "options_missing.json",
        "secrets_path": tmp_path / "secrets_missing.yaml",
    }
    fake = _export_input(conf)

    async def go():
        config = await utils.build_config(conf, logger, conf["defaults_path"])
        _, secrets = await utils.build_secrets(conf, logger, no_response=True)
        params = await utils.build_params(conf, secrets, config, logger)
        with patch.object(command_line, "RetrieveHass", lambda *a, **k: fake["rh"]):
            return await command_line.export_influxdb_to_csv(
                None,
                logger,
                conf,
                orjson.dumps(params).decode(),
                orjson.dumps(fake["params"]["passed_data"]).decode(),
            )

    assert _run(go()) is True
    assert (conf["data_path"] / "export.csv").exists()
    assert not (conf["input_path"] / "export.csv").exists()
