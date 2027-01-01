"""A data folder that is not the private folder is input only.

In a shared layout (data_path /share/emhass in the add-on, which other add-ons can
write) EMHASS keeps every file of its own in the private folder (DATA_PATH, /data):
models, caches, results, entities, plans, the coordinator's and participant's
records, debug files and logs. The data folder is only read, for the CSV files a
user puts there and the shipped history pickles, by name through a folder
descriptor, never through a link, never blocking, a regular file of a bounded size.
Nothing is written there. In the default layout (the data folder is the private
folder) nothing changes.

The tests marked POSIX need links and FIFOs; they also run in a Linux container.
"""

import asyncio
import contextlib
import hashlib
import io
import json
import logging
import os
import pathlib
import pickle
import shutil
import stat
import threading
import types
from unittest.mock import patch

import meteorjson as orjson
import pandas as pd
import pytest

from emhass import atomic_file, state_files, utils

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]
logger = logging.getLogger("data_folder_input_only_test")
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


def _shared(tmp_path, copy_inputs=False) -> dict:
    """A shared layout as the web server and the command line settle it at start."""
    share, private = tmp_path / "share" / "emhass", tmp_path / "data"
    share.mkdir(parents=True)
    private.mkdir()
    if copy_inputs:
        shutil.copytree(TEST_ROOT / "data", share, dirs_exist_ok=True)
    conf = {"data_path": share, "private_path": private}
    assert state_files.settle_layout(conf) is True
    return conf


def _with_timeout(fn, seconds=10, fifo=None):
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
    if blocked and fifo is not None:  # release it, so a failing run does not hang the session
        try:
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
        except OSError:
            pass
        thread.join(5)
    assert not blocked, "blocked"
    if "error" in out:
        raise out["error"]
    return out["value"]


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
            what = ("file", hashlib.sha256(path.read_bytes()).hexdigest())
        else:
            what = ("other", None)
        out[str(path.relative_to(folder))] = (what, info.st_mtime_ns)
    return out


# The layout


def test_a_shared_layout_keeps_emhass_files_in_the_private_folder(tmp_path):
    conf = _shared(tmp_path)
    assert conf["data_path"] == tmp_path / "data"
    assert conf["input_path"] == tmp_path / "share" / "emhass"
    assert state_files.shared_layout(conf)
    assert state_files.unsigned_allowed(conf)
    assert state_files.input_dir(conf) == conf["input_path"]
    assert state_files.writes_without_following(conf["data_path"] / "opt_res_latest.csv")
    assert not state_files.writes_without_following(conf["input_path"] / "x.csv")
    # a second call changes nothing
    again = dict(conf)
    assert state_files.settle_layout(again) is True
    assert again == conf


@pytest.mark.parametrize(
    ("data", "private"),
    [("x/data", "x/data"), ("x/data/emhass", "x/data"), ("x/data", None)],
)
def test_the_default_layout_and_a_folder_inside_the_private_one_are_left_alone(
    tmp_path, data, private
):
    """data_path /data/emhass is private, as before (its models load)."""
    conf = {"data_path": tmp_path / data}
    if private is not None:
        conf["private_path"] = tmp_path / private
    assert state_files.settle_layout(conf) is False
    assert "input_path" not in conf
    assert conf["data_path"] == tmp_path / data
    assert state_files.unsigned_allowed(conf)
    assert state_files._no_follow_folders == ()


def test_a_sibling_whose_name_starts_like_the_private_folder_is_shared(tmp_path):
    conf = {"data_path": tmp_path / "data-x", "private_path": tmp_path / "data"}
    assert state_files.settle_layout(conf) is True


# Input files, read by name


def test_an_input_file_is_read_from_the_data_folder(tmp_path):
    conf = _shared(tmp_path)
    (conf["input_path"] / "data_load_forecast.csv").write_bytes(b"a,1\n")
    source = state_files.input_source(conf, conf["input_path"] / "data_load_forecast.csv")
    assert isinstance(source, io.BytesIO)
    assert source.read() == b"a,1\n"
    with pytest.raises(FileNotFoundError):
        state_files.read_input(conf, conf["input_path"] / "missing.csv")
    # a path that is not a file in the data folder is not read there
    with pytest.raises(state_files.NotARegularFile):
        state_files.read_input(conf, conf["data_path"] / "params.json")


def test_in_the_default_layout_the_path_goes_to_pandas_as_before(tmp_path):
    conf = {"data_path": tmp_path}
    path = tmp_path / "data_load_forecast.csv"
    assert state_files.input_source(conf, path) is path


def test_an_input_file_over_the_cap_is_refused(tmp_path):
    conf = _shared(tmp_path)
    (conf["input_path"] / "big.csv").write_bytes(b"x" * 101)

    def no_read(*args):
        raise AssertionError("read although the open file is already over the cap")

    with patch.object(state_files.os, "read", no_read):
        with pytest.raises(state_files.NotARegularFile):
            state_files.read_input(conf, conf["input_path"] / "big.csv", max_size=100)
    assert state_files.read_input(conf, conf["input_path"] / "big.csv", max_size=101)


def test_an_input_file_that_grows_past_the_cap_while_read_is_refused(tmp_path):
    """The cap holds on the bytes read, not only on the size fstat saw at the open."""
    conf = _shared(tmp_path)
    (conf["input_path"] / "grows.csv").write_bytes(b"x" * 101)
    real_fstat = os.fstat

    def small(fd):
        info = list(real_fstat(fd))
        info[stat.ST_SIZE] = 1  # what it was when it was opened
        return os.stat_result(info)

    with patch.object(state_files.os, "fstat", small):
        with pytest.raises(state_files.NotARegularFile):
            state_files.read_input(conf, conf["input_path"] / "grows.csv", max_size=100)


def test_a_file_that_grows_past_the_cap_while_read_is_refused_by_any_reader(tmp_path):
    """read_regular_file (state files, keys, the Windows input path) holds the cap on the
    bytes read too."""
    (tmp_path / "grows.json").write_bytes(b"x" * 101)
    real_fstat = os.fstat

    def small(fd):
        info = list(real_fstat(fd))
        info[stat.ST_SIZE] = 1
        return os.stat_result(info)

    with patch.object(state_files.os, "fstat", small):
        with pytest.raises(state_files.NotARegularFile):
            state_files.read_regular_file(tmp_path / "grows.json", nofollow=True, max_size=100)


def test_a_folder_in_place_of_an_input_file_is_refused(tmp_path):
    conf = _shared(tmp_path)
    (conf["input_path"] / "data_load_forecast.csv").mkdir()
    with pytest.raises(state_files.NotARegularFile):
        state_files.read_input(conf, conf["input_path"] / "data_load_forecast.csv")


@posix
@pytest.mark.parametrize("target", ["params.json", "data_signing.key", "emhass_api_token"])
def test_a_link_in_place_of_an_input_file_is_refused(tmp_path, target):
    conf = _shared(tmp_path)
    (conf["private_path"] / target).write_text("SECRET")
    (conf["input_path"] / "data_load_forecast.csv").symlink_to(conf["private_path"] / target)
    with pytest.raises(state_files.NotARegularFile):
        state_files.read_input(conf, conf["input_path"] / "data_load_forecast.csv")


@posix
def test_a_fifo_in_place_of_an_input_file_is_refused_at_once(tmp_path):
    conf = _shared(tmp_path)
    fifo = conf["input_path"] / "data_weather_forecast.csv"
    os.mkfifo(fifo)
    with pytest.raises(state_files.NotARegularFile):
        _with_timeout(lambda: state_files.read_input(conf, fifo), fifo=fifo)


@posix
@pytest.mark.parametrize("to", ["private", "elsewhere"])
def test_a_data_folder_swapped_for_a_link_is_not_read_through(tmp_path, to):
    """/share/emhass swapped for a link. Reads are refused; EMHASS's own
    files are not there anyway."""
    share, private = tmp_path / "share" / "emhass", tmp_path / "data"
    share.parent.mkdir()
    private.mkdir()
    other = private if to == "private" else tmp_path / "other"
    other.mkdir(exist_ok=True)
    (other / "data_load_forecast.csv").write_text("a,1\n")
    share.symlink_to(other)
    conf = {"data_path": share, "private_path": private}
    state_files.settle_layout(conf)
    with pytest.raises(state_files.NotARegularFile):
        state_files.read_input(conf, share / "data_load_forecast.csv")


@posix
def test_a_data_folder_that_turns_out_to_be_the_private_folder_is_not_read(tmp_path):
    """A parent of the data folder redirected so that the data folder is the private
    folder (no link in the last part): refused by the folder's identity."""
    private = tmp_path / "data"
    private.mkdir()
    (private / "data_load_forecast.csv").write_text("a,1\n")
    (tmp_path / "share").symlink_to(tmp_path)
    conf = {"data_path": tmp_path / "share" / "data", "private_path": private}
    assert state_files.settle_layout(conf) is True
    with pytest.raises(state_files.NotARegularFile):
        state_files.read_input(conf, conf["input_path"] / "data_load_forecast.csv")


def test_the_forecast_csv_methods_read_the_data_folder(tmp_path):
    from emhass.forecast import Forecast

    conf = _shared(tmp_path, copy_inputs=True)
    fake = types.SimpleNamespace(emhass_conf=conf, forecast_dates=pd.date_range("2025", periods=2))
    out = Forecast._get_load_forecast_csv(fake, conf["input_path"] / "data_load_forecast.csv")
    assert out is not None
    with pytest.raises(state_files.NotARegularFile):
        Forecast._get_load_forecast_csv(fake, conf["data_path"] / "data_load_forecast.csv")


# The regressor's CSV file


def _regressor_csv(conf, name):
    from emhass import command_line

    return command_line._read_regressor_csv(conf, name, logger)


def test_the_regressor_csv_is_read_from_the_data_folder(tmp_path):
    conf = _shared(tmp_path)
    (conf["input_path"] / "heat.csv").write_text("t,a,b\n2025-01-01,1,2\n")
    assert list(_regressor_csv(conf, "heat.csv").columns) == ["t", "a", "b"]
    assert _regressor_csv(conf, "missing.csv") is None


def test_an_exported_csv_in_the_private_folder_is_found_but_nothing_else_there(tmp_path):
    """export-influxdb-to-csv writes into the private folder in a shared layout; the
    regressor finds that file, but no other kind of file there (params.json)."""
    conf = _shared(tmp_path)
    (conf["data_path"] / "export.csv").write_text("t,a\n1,2\n")
    (conf["data_path"] / "params.json").write_text('{"x": "SECRET"}')
    assert list(_regressor_csv(conf, "export.csv").columns) == ["t", "a"]
    assert _regressor_csv(conf, "params.json") is None


@posix
def test_the_private_csv_fallback_does_not_follow_a_link(tmp_path):
    conf = _shared(tmp_path)
    (conf["data_path"] / "params.json").write_text('{"token": "SECRET"}')
    (conf["data_path"] / "export.csv").symlink_to(conf["data_path"] / "params.json")
    assert _regressor_csv(conf, "export.csv") is None


@posix
def test_a_link_in_place_of_the_regressor_csv_is_refused(tmp_path):
    conf = _shared(tmp_path)
    (conf["private_path"] / "params.json").write_text('{"token": "SECRET"}')
    (conf["input_path"] / "heat.csv").symlink_to(conf["private_path"] / "params.json")
    assert _regressor_csv(conf, "heat.csv") is None


def test_the_regressor_csv_in_the_default_layout_is_read_as_before(tmp_path):
    conf = {"data_path": tmp_path}
    (tmp_path / "heat.csv").write_text("t,a\n1,2\n")
    assert list(_regressor_csv(conf, "heat.csv").columns) == ["t", "a"]


# History pickles


def test_a_history_pickle_in_the_private_folder_comes_first(tmp_path):
    conf = _shared(tmp_path)
    (conf["data_path"] / "long_train_data.pkl").write_bytes(pickle.dumps(("own", 0, 0, 0)))
    (conf["input_path"] / "long_train_data.pkl").write_bytes(pickle.dumps(_Foreign("x")))
    assert _run(state_files.load_history(conf, "long_train_data.pkl"))[0] == "own"
    assert MARKER_CALLS == []


def test_the_shipped_history_pickle_is_read_from_the_data_folder(tmp_path):
    conf = _shared(tmp_path)
    shutil.copy(TEST_ROOT / "data" / "long_train_data.pkl", conf["input_path"])
    data = _run(state_files.load_history(conf, "long_train_data.pkl"))
    assert isinstance(data[0], pd.DataFrame)


def test_a_foreign_history_pickle_in_the_data_folder_is_refused(tmp_path):
    conf = _shared(tmp_path)
    (conf["input_path"] / "test_df_final.pkl").write_bytes(pickle.dumps(_Foreign("x")))
    with pytest.raises(state_files.UntrustedPickle):
        _run(state_files.load_history(conf, "test_df_final.pkl"))
    assert MARKER_CALLS == []
    with pytest.raises(FileNotFoundError):
        _run(state_files.load_history(conf, "missing.pkl"))


def test_an_untagged_pickle_is_trusted_only_in_emhass_own_folder(tmp_path):
    """With the conf settled, a model read from the data folder by path
    is not trusted because the conf's own folder is private."""
    conf = _shared(tmp_path)
    for folder in (conf["input_path"], tmp_path):
        (folder / "house_mlf.pkl").write_bytes(pickle.dumps(_Foreign("by-path")))
        with pytest.raises(state_files.UntrustedPickle):
            state_files.load_trusted_now(
                folder / "house_mlf.pkl", state_files.KIND_MLFORECASTER, conf
            )
    (conf["data_path"] / "house_mlf.pkl").write_bytes(pickle.dumps({"own": 1}))
    assert state_files.load_trusted_now(
        conf["data_path"] / "house_mlf.pkl", state_files.KIND_MLFORECASTER, conf
    ) == {"own": 1}
    assert MARKER_CALLS == []


def test_a_refused_typical_load_file_gives_no_forecast_and_no_error(tmp_path):
    """The typical load forecast handles the refusal (False)."""
    from emhass.forecast import Forecast

    conf = _shared(tmp_path)
    (conf["input_path"] / "long_train_data.pkl").write_bytes(pickle.dumps(_Foreign("typ")))
    fake = types.SimpleNamespace(emhass_conf=conf, logger=logger, var_load="sensor.x")
    out = _run(Forecast._get_load_forecast_typical(fake))
    assert out is False
    assert MARKER_CALLS == []


# EMHASS's writes in the private folder


def test_a_whole_file_write_leaves_no_temporary_file_when_it_fails(tmp_path):
    (tmp_path / "target").mkdir()  # os.replace cannot put a file there
    with pytest.raises(OSError):
        state_files.replace_whole_sync(tmp_path / "target", b"x")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["target"]
    state_files.replace_whole_sync(tmp_path / "ok", b"y")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ok", "target"]
    if os.name != "nt":
        assert stat.S_IMODE((tmp_path / "ok").stat().st_mode) == 0o600


@posix
def test_a_foreign_temporary_name_is_never_written_through(tmp_path):
    """The temporary file is created exclusively without following a link: a link already
    at that name (its random part made known here) makes the write fail, not follow."""
    guarded = tmp_path / "guarded"
    guarded.write_text("keep")
    fixed = types.SimpleNamespace(hex="0" * 32)
    path = tmp_path / "metadata.json"
    (tmp_path / f".metadata.json.{os.getpid()}.{fixed.hex}.tmp").symlink_to(guarded)
    with patch.object(state_files.uuid, "uuid4", lambda: fixed):
        with pytest.raises(OSError):
            state_files.replace_whole_sync(path, b"{}", state_files.SHARED_MODE)
    assert guarded.read_text() == "keep"
    assert not path.exists()


@posix
@pytest.mark.parametrize("writer", ["replace_file", "atomic_write", "whole", "save_signed"])
def test_writes_in_the_private_folder_replace_a_link_never_follow_it(tmp_path, writer):
    conf = _shared(tmp_path)
    guarded = tmp_path / "guarded"
    guarded.write_text("keep")
    path = conf["data_path"] / "opt_res_latest.csv"
    path.symlink_to(guarded)
    if writer == "replace_file":
        _run(utils.replace_file(path, "a,b\n"))
    elif writer == "atomic_write":
        atomic_file.atomic_write(path, lambda f: f.write("a,b\n"))
    elif writer == "whole":
        state_files.replace_whole_sync(path, b"a,b\n", state_files.SHARED_MODE)
    else:
        assert _run(state_files.save_signed([1], state_files.KIND_MLFORECASTER, conf, path, logger))
    assert guarded.read_text() == "keep"
    assert not path.is_symlink()


def test_nothing_is_saved_into_a_shared_folder_by_a_conf_that_was_not_settled(tmp_path):
    """A hand-made conf with EMHASS's files in a shared folder: the signed save is
    refused (one ERROR), nothing is written there."""
    conf = {"data_path": tmp_path / "share", "private_path": tmp_path / "data"}
    conf["data_path"].mkdir()
    conf["private_path"].mkdir()
    path = conf["data_path"] / "house_mlf.pkl"
    assert not _run(state_files.save_signed([1], state_files.KIND_MLFORECASTER, conf, path, logger))
    assert list(conf["data_path"].iterdir()) == []
    # nor by a settled conf, into the data folder by path
    settled = _shared(tmp_path / "s")
    path = settled["input_path"] / "house_mlf.pkl"
    assert not _run(
        state_files.save_signed([1], state_files.KIND_MLFORECASTER, settled, path, logger)
    )
    assert list(settled["input_path"].iterdir()) == []


@posix
@pytest.mark.parametrize("writer", ["replace_file", "atomic_write"])
@pytest.mark.parametrize("settled", [True, False])
def test_a_link_from_outside_into_the_private_folder_is_not_written_through(
    tmp_path, writer, settled
):
    """/share/config.json, or any file outside the private folder, as a link to
    /data/params.json: the generic writers refuse to follow it there."""
    conf = {"data_path": tmp_path / "share", "private_path": tmp_path / "data"}
    conf["data_path"].mkdir()
    conf["private_path"].mkdir()
    if settled:
        state_files.settle_layout(conf)
    else:
        state_files.note_layout(conf)
    guarded = conf["private_path"] / "params.json"
    guarded.write_text("keep")
    link = tmp_path / "share" / "config.json"
    link.symlink_to(guarded)
    with pytest.raises(state_files.SharedFolderWrite):
        if writer == "replace_file":
            _run(utils.replace_file(link, "{}"))
        else:
            atomic_file.atomic_write(link, lambda f: f.write("{}"))
    assert guarded.read_text() == "keep"


@posix
def test_the_default_layout_still_writes_through_a_link(tmp_path):
    """As before: only EMHASS's own user can put a link there."""
    conf = {"data_path": tmp_path / "d"}
    conf["data_path"].mkdir()
    state_files.settle_layout(conf)
    guarded = tmp_path / "real.csv"
    guarded.write_text("old")
    (conf["data_path"] / "opt_res_latest.csv").symlink_to(guarded)
    _run(utils.replace_file(conf["data_path"] / "opt_res_latest.csv", "new"))
    assert guarded.read_text() == "new"


@posix
def test_the_coordinators_records_never_follow_a_foreign_temporary_name(tmp_path):
    """coordinator_remote_commits.json.tmp and the .lock were predictable."""
    from emhass.coordinator import backend

    guarded = tmp_path / "guarded"
    guarded.write_text("keep")
    path = tmp_path / backend.REMOTE_COMMITS_FILE
    (tmp_path / (path.name + ".tmp")).symlink_to(guarded)
    opt = types.SimpleNamespace(emhass_conf={"data_path": tmp_path}, logger=logger)
    with patch.object(backend, "_remote_commits_path", lambda o: path):
        backend._write_remote_commits(opt, {"first": {"plan": 1}})
    assert json.loads(path.read_text()) == {"first": {"plan": 1}}
    assert guarded.read_text() == "keep"
    path.with_name(path.name + ".lock").unlink()
    path.with_name(path.name + ".lock").symlink_to(guarded)
    with patch.object(backend, "_remote_commits_path", lambda o: path):
        backend._write_remote_commits(opt, {"second": {"plan": 2}})  # refused, logged
    assert guarded.read_text() == "keep"
    assert "second" not in json.loads(path.read_text())


@posix
def test_the_participant_commit_log_never_follows_a_foreign_temporary_name(tmp_path):
    from emhass.coordinator.remote import CommitLog

    guarded = tmp_path / "guarded"
    guarded.write_text("keep")
    path = tmp_path / "participant_commits.json"
    (tmp_path / "participant_commits.json.tmp").symlink_to(guarded)
    log = CommitLog(path)
    assert log._save() is True
    assert guarded.read_text() == "keep"
    assert json.loads(path.read_text()) == []


@posix
def test_a_fifo_in_place_of_the_entity_metadata_is_treated_as_corrupt(tmp_path):
    """The metadata read never blocks and reads only a regular file."""
    from emhass.retrieve_hass import _METADATA_MAX_BYTES

    fifo = tmp_path / "metadata.json"
    os.mkfifo(fifo)
    with pytest.raises(state_files.NotARegularFile):
        _with_timeout(
            lambda: state_files.read_regular_file(
                fifo, nofollow=True, max_size=_METADATA_MAX_BYTES
            ),
            fifo=fifo,
        )


# Start-up: the legacy files are the one thing removed from the data folder


def test_only_the_two_legacy_pickles_are_removed_from_the_data_folder(tmp_path):
    conf = _shared(tmp_path)
    for name in ("params.pkl", "injection_dict.pkl", "opt_res_latest.csv", "house_mlf.pkl"):
        (conf["input_path"] / name).write_bytes(b"old")
    state_files.remove_legacy_files(conf, logger)
    assert sorted(p.name for p in conf["input_path"].iterdir()) == [
        "house_mlf.pkl",
        "opt_res_latest.csv",
    ]


# A whole cycle in each layout


async def _params(conf, **optim):
    config = await utils.build_config(conf, logger, conf["defaults_path"])
    _, secrets = await utils.build_secrets(conf, logger, no_response=True)
    params = await utils.build_params(conf, secrets, config, logger)
    params["optim_conf"].update({"set_use_pv": True, **optim})
    return params


async def _cycle(conf):
    """dayahead + MPC (CSV forecast inputs), publish with entities, ML fit and predict."""
    from emhass import command_line

    params = await _params(
        conf,
        weather_forecast_method="csv",
        load_forecast_method="csv",
        load_cost_forecast_method="csv",
        production_price_forecast_method="csv",
    )
    params_json = orjson.dumps(params).decode()
    done = []
    for action, runtime, run in (
        ("dayahead-optim", None, command_line.dayahead_forecast_optim),
        ("naive-mpc-optim", {"prediction_horizon": 48}, command_line.naive_mpc_optim),
    ):
        idd = await command_line.set_input_data_dict(
            conf,
            "profit",
            params_json,
            orjson.dumps(runtime).decode() if runtime else None,
            action,
            logger,
            get_data_from_file=True,
        )
        assert isinstance(idd, dict), action
        res = await run(idd, logger)
        assert isinstance(res, pd.DataFrame), action
        done.append(action)
    idd = await command_line.set_input_data_dict(
        conf, "profit", params_json, None, "publish-data", logger, get_data_from_file=True
    )
    # what continual publish does: entity files saved, nothing posted
    await command_line.publish_data(idd, logger, entity_save=True, dont_post=True)
    await idd["rh"].close()
    done.append("publish-data")
    ml_runtime = {
        "historic_days_to_retrieve": 9,
        "model_type": "long_train_data",
        "var_model": "sensor.power_load_no_var_loads",
        "sklearn_model": "KNeighborsRegressor",
        "num_lags": 48,
        "split_date_delta": "48h",
        "perform_backtest": False,
    }
    for action, run in (
        ("forecast-model-fit", command_line.forecast_model_fit),
        ("forecast-model-predict", command_line.forecast_model_predict),
    ):
        idd = await command_line.set_input_data_dict(
            conf,
            "profit",
            params_json,
            orjson.dumps(ml_runtime).decode(),
            action,
            logger,
            get_data_from_file=True,
        )
        assert isinstance(idd, dict), action
        out = await run(idd, logger)
        assert out is not None, action
        assert out is not False, action
        done.append(action)
    return done


def _conf_for(tmp_path, layout):
    common = {
        "root_path": TEST_ROOT / "src/emhass/",
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "associations_path": TEST_ROOT / "src/emhass/data/associations.csv",
        "config_path": tmp_path / "config_missing.json",
        "options_path": tmp_path / "options_missing.json",
        "secrets_path": tmp_path / "secrets_missing.yaml",
    }
    if layout == "shared":
        return {**common, **_shared(tmp_path, copy_inputs=True)}
    data = tmp_path / "data"
    shutil.copytree(TEST_ROOT / "data", data)
    return {**common, "data_path": data, "private_path": data}


@pytest.mark.parametrize("layout", ["shared", "default"])
def test_a_whole_cycle_writes_nothing_into_a_shared_data_folder(tmp_path, layout):
    try:  # the fixture data's clock (tests/fixture_clock.py)
        from tests.fixture_clock import fixture_clock
    except ImportError:  # no time_machine (the Linux container): today's clock
        fixture_clock = contextlib.nullcontext

    conf = _conf_for(tmp_path, layout)
    own = conf["data_path"]
    before = _listing(conf["input_path"]) if layout == "shared" else None
    with fixture_clock():
        done = _run(_cycle(conf))
    assert done == [
        "dayahead-optim",
        "naive-mpc-optim",
        "publish-data",
        "forecast-model-fit",
        "forecast-model-predict",
    ]
    if layout == "shared":
        assert _listing(conf["input_path"]) == before  # byte for byte, names and times
    # EMHASS's own files are where it keeps them, in either layout
    for name in (
        "opt_res_latest.csv",
        "last_run.json",
        "plan_latest.json",
        "long_train_data_mlf.pkl",
        "entities/metadata.json",
        "entities/sensor.p_pv_forecast.json",
    ):
        assert (own / name).exists(), name


# The data folder's own files, the caps and the folder checks


def test_a_runtime_ml_load_forecast_method_makes_model_type_a_plain_name(tmp_path):
    """The saved method is not the ML forecaster; the request's own method is."""
    params = {"optim_conf": {"load_forecast_method": "naive"}}
    runtime = {"load_forecast_method": "mlforecaster", "model_type": "<b>x"}
    with pytest.raises(utils.RuntimeParamError):
        utils.check_model_type("<b>x", "dayahead-optim", runtime, params, logger)
    runtime["load_forecast_method"] = "naive"
    utils.check_model_type("<b>x", "dayahead-optim", runtime, params, logger)  # path rule only


@pytest.mark.parametrize(
    "content",
    [b"[1, 2]", b'{"params": [1]}', b'{"config_path": null}', b'"text"'],
)
def test_a_params_file_of_another_shape_is_unreadable(tmp_path, content):
    conf = {"data_path": tmp_path, "private_path": tmp_path}
    (tmp_path / "params.json").write_bytes(content)
    with pytest.raises(state_files.StateFileUnreadable):
        _run(state_files.read_params(conf))


def test_a_key_file_larger_than_a_key_is_refused(tmp_path):
    conf = {"data_path": tmp_path, "private_path": tmp_path}
    (tmp_path / state_files.KEY_FILE).write_bytes(b"ab" * 32 + b" " * 5000)
    with pytest.raises(state_files.SigningKeyUnusable):
        state_files.signing_key(conf)


def test_runtime_parameters_nested_deeper_than_any_setting_are_not_logged():
    from emhass import web_server

    deep = "SECRET-DEEP"
    for _ in range(12):
        deep = {"x": deep}
    out = web_server._redacted_params({"a": deep})
    assert "SECRET-DEEP" not in str(out)


def test_a_model_type_too_long_in_bytes_for_a_file_name_is_refused():
    assert utils.model_type_fault("\u5bb6" * 66) is None  # 198 bytes
    assert "bytes" in utils.model_type_fault("\u5bb6" * 67)  # 201 bytes
    assert utils.model_type_fault("a" * 128) is None


@posix
def test_a_saved_file_name_the_file_system_cannot_hold_is_a_400_not_a_500(tmp_path):
    with pytest.raises(utils.RuntimeParamError):
        utils.data_file_path(tmp_path, "a" * 300 + "_mlf.pkl")
