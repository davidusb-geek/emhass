"""A data folder reached through a link: a linked parent folder, or the folder itself a
link. EMHASS names its result and model files through the real folder (utils.data_file_path
resolves it), so the private folder is known both as written and as resolved: a full
optimization and a model fit save their files there, from the command line and from the
web server, in the default and the shared layout. In a shared layout a write to the
resolved path still goes through the writer that never follows a link. The real folder
is the one found at the start: a link repointed later does not make its new target
EMHASS's own folder.

Also here: the two legacy pickles are never deleted through a link in place of a shared
data folder, and the branches for a system without O_NOFOLLOW or folder descriptors
(Windows) refuse a link, run here on POSIX with those switched off.

POSIX only (links); they also run in a Linux container.
"""

import asyncio
import contextlib
import logging
import os
import pathlib
import shutil
import sys
from unittest.mock import patch

import meteorjson as orjson
import pytest

from emhass import atomic_file, state_files, utils

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]
logger = logging.getLogger("data_folder_links_test")
posix = pytest.mark.skipif(os.name == "nt", reason="POSIX links")
pytestmark = posix

ML_RUNTIME = {
    "historic_days_to_retrieve": 9,
    "model_type": "long_train_data",
    "var_model": "sensor.power_load_no_var_loads",
    "sklearn_model": "KNeighborsRegressor",
    "num_lags": 48,
    "split_date_delta": "48h",
    "perform_backtest": False,
}
# Forecasts from the CSV files in the data folder: nothing is fetched
CONFIG = {
    "weather_forecast_method": "csv",
    "load_forecast_method": "csv",
    "load_cost_forecast_method": "csv",
    "production_price_forecast_method": "csv",
    "set_use_pv": True,
}
RESULTS = ("opt_res_latest.csv", "last_run.json", "plan_latest.json")
MODEL = "long_train_data_mlf.pkl"


@pytest.fixture(autouse=True)
def _clean_state():
    state_files._keys.clear()
    saved = (state_files._no_follow_folders, state_files._private_folders)
    yield
    state_files._no_follow_folders, state_files._private_folders = saved
    state_files._keys.clear()


@contextlib.contextmanager
def _fixture_clock():
    try:  # the fixture data's clock (tests/fixture_clock.py)
        from tests.fixture_clock import fixture_clock
    except ImportError:  # no time_machine (the Linux container): today's clock
        fixture_clock = contextlib.nullcontext
    with fixture_clock():
        yield


def _layout(tmp_path, link: str, layout: str) -> dict:
    """The folders: the private folder named through a link (``parent``: its parent is a
    link; ``folder``: it is a link itself) and, in a shared layout, a plain data folder
    for input. The inputs (the repository's data folder) are in the folder read for
    input."""
    real = tmp_path / "real"
    (real / "data").mkdir(parents=True)
    if link == "parent":
        (tmp_path / "plink").symlink_to(real, target_is_directory=True)
        named = tmp_path / "plink" / "data"
    else:
        (tmp_path / "dlink").symlink_to(real / "data", target_is_directory=True)
        named = tmp_path / "dlink"
    share = tmp_path / "share" / "emhass"
    share.mkdir(parents=True)
    inputs = share if layout == "shared" else real / "data"
    shutil.copytree(TEST_ROOT / "data", inputs, dirs_exist_ok=True)
    for name in (*RESULTS, MODEL):
        (inputs / name).unlink(missing_ok=True)
    before = {p.name: p.read_bytes() for p in share.iterdir() if p.is_file()}
    (tmp_path / "config.json").write_text(orjson.dumps(CONFIG).decode())
    (tmp_path / "secrets.yaml").write_text(
        "hass_url: http://127.0.0.1:9/\nlong_lived_token: " + "x" * 40 + "\n"
    )
    return {
        "named": named,
        "real": real / "data",
        "share": share,
        "layout": layout,
        "share_before": before,
    }


def _env(monkeypatch, tmp_path, folders, data_path_env: bool) -> None:
    env = {
        "OPTIONS_PATH": str(tmp_path / "options.json"),
        "CONFIG_PATH": str(tmp_path / "config.json"),
        "SECRETS_PATH": str(tmp_path / "secrets.yaml"),
        "LEGACY_CONFIG_PATH": str(tmp_path / "legacy_missing.yaml"),
    }
    if data_path_env:
        env["DATA_PATH"] = str(folders["named"]) + os.sep
    else:
        monkeypatch.delenv("DATA_PATH", raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)


def _from_file(module):
    """module.set_input_data_dict with the history and the Home Assistant config read
    from the data folder's files (no Home Assistant here)."""
    real = module.set_input_data_dict

    async def from_file(*args, **kwargs):
        kwargs.pop("get_data_from_file", None)
        return await real(*args[:6], get_data_from_file=True, **kwargs)

    return from_file


def _assert_saved(folders, names) -> None:
    """``names`` are in the real private folder, whole; the shared data folder holds
    nothing new."""
    for name in names:
        path = folders["real"] / name
        assert path.is_file(), name
        assert not path.is_symlink(), name
        assert path.stat().st_size > 0, name
    if "opt_res_latest.csv" in names:
        assert (folders["real"] / "opt_res_latest.csv").read_text().startswith("timestamp,")
    after = {p.name: p.read_bytes() for p in folders["share"].iterdir() if p.is_file()}
    assert after == folders["share_before"]


SAVED = {"optimization": RESULTS, "model-fit": (MODEL,)}
cases = pytest.mark.parametrize(
    ("link", "layout", "action"),
    [
        (link, layout, action)
        for link in ("parent", "folder")
        for layout in ("default", "shared")
        for action in ("optimization", "model-fit")
    ],
)


# The command line


async def _cli(argv):
    from emhass import command_line

    with patch.object(sys, "argv", ["emhass", *argv]):
        return await command_line.main()


@cases
def test_the_command_line_saves_in_a_linked_data_folder(
    tmp_path, monkeypatch, link, layout, action
):
    """A full day-ahead optimization, or a model fit. Default layout: DATA_PATH unset,
    --data the linked folder. Shared layout: DATA_PATH the linked folder, --data a plain
    folder read for input only."""
    from emhass import command_line

    folders = _layout(tmp_path, link, layout)
    _env(monkeypatch, tmp_path, folders, data_path_env=layout == "shared")
    data = folders["share"] if layout == "shared" else folders["named"]
    common = ["--config", str(tmp_path / "config.json"), "--data", str(data), "--debug", "False"]
    monkeypatch.setattr(command_line, "set_input_data_dict", _from_file(command_line))
    if action == "optimization":
        argv = ["--action", "dayahead-optim", "--costfun", "profit", *common]
    else:
        runtime = orjson.dumps(ML_RUNTIME).decode()
        argv = ["--action", "forecast-model-fit", "--runtimeparams", runtime, *common]
    with _fixture_clock():
        res = asyncio.run(_cli(argv))
    assert res is not None
    # the run settled the layout asked for (a shared layout notes its private folder)
    assert bool(state_files._no_follow_folders) is (layout == "shared")
    _assert_saved(folders, SAVED[action])


# The web server


@pytest.fixture
def web(monkeypatch):
    """web_server with its module state and logging restored after the test."""
    from emhass import web_server

    for name in ("emhass_conf", "params_secrets", "injection_dict", "entity_path"):
        monkeypatch.setattr(web_server, name, {} if name != "entity_path" else pathlib.Path())
    monkeypatch.setattr(web_server, "continual_publish_thread", [])
    monkeypatch.setattr(web_server, "set_input_data_dict", _from_file(web_server))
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


@cases
def test_the_web_server_saves_in_a_linked_data_folder(
    tmp_path, monkeypatch, web, link, layout, action
):
    """DATA_PATH the linked folder; in the shared layout options.json moves data_path to a
    plain folder, read for input only."""
    folders = _layout(tmp_path, link, layout)
    _env(monkeypatch, tmp_path, folders, data_path_env=True)
    if layout == "shared":
        (tmp_path / "options.json").write_text(
            orjson.dumps({"data_path": str(folders["share"])}).decode()
        )

    async def run():
        await web.initialize()
        client = web.app.test_client()
        if action == "optimization":
            r = await client.post("/action/dayahead-optim", json={})
        else:
            r = await client.post("/action/forecast-model-fit", json=ML_RUNTIME)
        return r.status_code, await r.get_data(as_text=True)

    with _fixture_clock():
        status, text = asyncio.run(run())
    assert state_files.shared_layout(web.emhass_conf) is (layout == "shared")
    assert status < 300, (status, text[-500:])
    _assert_saved(folders, SAVED[action])


# The folder lists


@pytest.mark.parametrize("link", ["parent", "folder"])
def test_the_private_folder_is_known_as_written_and_as_resolved(tmp_path, link):
    folders = _layout(tmp_path, link, "shared")
    conf = {"data_path": folders["share"], "private_path": folders["named"]}
    assert state_files.settle_layout(conf) is True
    named, real = state_files._norm(folders["named"]), state_files._norm(folders["real"])
    assert state_files._private_folders == (named, real)
    assert state_files._no_follow_folders == (named, real)
    resolved = utils.data_file_path(conf["data_path"], "opt_res_latest.csv")
    assert resolved == folders["real"] / "opt_res_latest.csv"
    # written through the writer that never follows a link, not refused as outside
    assert state_files.writes_without_following(resolved)
    assert not state_files.guards_outside_writes(resolved)
    # the layout decisions stay on the strings
    assert state_files.unsigned_allowed(conf)
    assert state_files.shared_layout(conf)


@pytest.mark.parametrize("link", ["parent", "folder"])
def test_an_untagged_model_in_a_linked_private_folder_still_loads(tmp_path, link):
    """As before this version: a model an older EMHASS saved in its own folder, named
    through the real folder (utils.data_file_path), is EMHASS's own file."""
    import pickle

    folders = _layout(tmp_path, link, "default")
    conf = {"data_path": folders["named"], "private_path": folders["named"]}
    state_files.settle_layout(conf)
    (folders["real"] / "old_mlf.pkl").write_bytes(pickle.dumps({"OLD": 1}))
    path = utils.data_file_path(conf["data_path"], "old_mlf.pkl")
    assert path.parent == folders["real"]
    assert state_files._own_file(path, conf)
    loaded = asyncio.run(state_files.load_trusted_file(path, state_files.KIND_MLFORECASTER, conf))
    assert loaded == {"OLD": 1}
    # an untagged file outside EMHASS's folder is still not its own
    assert not state_files._own_file(folders["share"] / "old_mlf.pkl", conf)


def test_a_model_named_through_the_linked_folder_as_written_is_own(tmp_path):
    """The written form counts as well as the resolved one."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "dlink").symlink_to(real, target_is_directory=True)
    conf = {"data_path": tmp_path / "dlink", "private_path": tmp_path / "dlink"}
    state_files.settle_layout(conf)
    assert state_files._own_file(tmp_path / "dlink" / "old_mlf.pkl", conf)
    assert state_files._own_file(real / "old_mlf.pkl", conf)


def test_a_data_path_only_caller_behind_a_link_loads_its_untagged_model(tmp_path):
    """A library or test caller with ``data_path`` only (macOS /var/folders -> /private/var,
    Windows 8.3 temp paths) never called settle_layout; utils.data_file_path resolves the
    folder, and load_trusted_file still recognises it as EMHASS's own folder."""
    import pickle

    folders = _layout(tmp_path, "parent", "default")
    conf = {"data_path": folders["named"]}
    (folders["real"] / "old_mlf.pkl").write_bytes(pickle.dumps({"OLD": 1}))
    path = utils.data_file_path(conf["data_path"], "old_mlf.pkl")
    assert path.parent == folders["real"]
    assert state_files._own_file(path, conf)
    loaded = asyncio.run(state_files.load_trusted_file(path, state_files.KIND_MLFORECASTER, conf))
    assert loaded == {"OLD": 1}
    assert not state_files._own_file(folders["share"] / "old_mlf.pkl", conf)


def test_an_untagged_model_behind_a_link_repointed_after_the_start_is_refused(tmp_path):
    """DATA_PATH a link to one folder at the start, pointed at another folder later: the
    private folder stays the real folder found at the start, so an untagged model in the
    new target is not EMHASS's own file and is not loaded. One in the first folder loads
    as before, named as written (before the change) or through the real folder."""
    import pickle

    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    link = tmp_path / "dlink"
    link.symlink_to(first, target_is_directory=True)
    conf = {"data_path": link, "private_path": link}
    state_files.settle_layout(conf)
    kind = state_files.KIND_MLFORECASTER
    (first / "old_mlf.pkl").write_bytes(pickle.dumps({"OLD": 1}))
    for path in (link / "old_mlf.pkl", utils.data_file_path(link, "old_mlf.pkl")):
        assert asyncio.run(state_files.load_trusted_file(path, kind, conf)) == {"OLD": 1}
    link.unlink()
    link.symlink_to(second, target_is_directory=True)
    (second / "old_mlf.pkl").write_bytes(pickle.dumps({"NOT EMHASS'S": 1}))
    path = utils.data_file_path(link, "old_mlf.pkl")
    assert path.parent == second
    assert not state_files._own_file(path, conf)
    with pytest.raises(state_files.UntrustedPickle, match="not signed by this EMHASS"):
        asyncio.run(state_files.load_trusted_file(path, kind, conf))
    # the folder found at the start is still EMHASS's own
    loaded = asyncio.run(state_files.load_trusted_file(first / "old_mlf.pkl", kind, conf))
    assert loaded == {"OLD": 1}


def test_repointing_registered_data_link_without_private_path_is_still_refused(tmp_path):
    """When a private folder is registered, a conf with ``data_path`` only pointing at it
    still uses the registered forms (never a fresh resolution), so repointing that link
    after registration refuses an untagged pickle in the new target; a ``data_path``-only
    caller on a different folder still resolves its own folder."""
    import pickle

    first, second, other = tmp_path / "first", tmp_path / "second", tmp_path / "other"
    first.mkdir()
    second.mkdir()
    other.mkdir()
    link = tmp_path / "dlink"
    link.symlink_to(first, target_is_directory=True)
    other_link = tmp_path / "olink"
    other_link.symlink_to(other, target_is_directory=True)
    state_files.register_private(link)
    conf = {"data_path": link}  # no private_path key
    kind = state_files.KIND_MLFORECASTER
    (first / "old_mlf.pkl").write_bytes(pickle.dumps({"OLD": 1}))
    assert asyncio.run(
        state_files.load_trusted_file(utils.data_file_path(link, "old_mlf.pkl"), kind, conf)
    ) == {"OLD": 1}
    link.unlink()
    link.symlink_to(second, target_is_directory=True)
    (second / "old_mlf.pkl").write_bytes(pickle.dumps({"NOT EMHASS'S": 1}))
    repointed = utils.data_file_path(link, "old_mlf.pkl")
    assert repointed.parent == second
    assert not state_files._own_file(repointed, conf)
    with pytest.raises(state_files.UntrustedPickle, match="not signed by this EMHASS"):
        asyncio.run(state_files.load_trusted_file(repointed, kind, conf))
    # A data-only caller using a different folder outside the registered one still loads
    (other / "own_mlf.pkl").write_bytes(pickle.dumps({"OTHER": 1}))
    other_conf = {"data_path": other_link}
    other_path = utils.data_file_path(other_link, "own_mlf.pkl")
    assert state_files._own_file(other_path, other_conf)
    assert asyncio.run(state_files.load_trusted_file(other_path, kind, other_conf)) == {"OTHER": 1}


def test_a_folder_without_a_link_is_registered_once(tmp_path):
    state_files.register_private(tmp_path)
    assert state_files._private_folders == (state_files._norm(tmp_path),)


def test_a_write_to_the_resolved_path_in_a_shared_layout_never_follows_a_link(tmp_path):
    """A link at the results file in the real private folder is replaced, its target kept."""
    folders = _layout(tmp_path, "parent", "shared")
    conf = {"data_path": folders["share"], "private_path": folders["named"]}
    state_files.settle_layout(conf)
    outside = tmp_path / "outside.csv"
    outside.write_text("OUTSIDE")
    target = utils.data_file_path(conf["data_path"], "opt_res_latest.csv")
    target.symlink_to(outside)
    atomic_file.atomic_write(target, lambda stream: stream.write("timestamp,P_Load\n"))
    assert outside.read_text() == "OUTSIDE"
    assert not target.is_symlink()
    assert target.read_text() == "timestamp,P_Load\n"


@pytest.mark.parametrize("dir_fds", [True, False], ids=["folder-descriptors", "paths"])
def test_a_link_from_outside_into_the_resolved_private_folder_is_still_refused(
    tmp_path, monkeypatch, dir_fds
):
    """The resolved entry makes the real folder private too: a link placed outside that
    leads into it is not written through. ``paths``: without folder descriptors (Windows)
    only the resolved entry refuses it."""
    monkeypatch.setattr(state_files, "_DIR_FDS", dir_fds and state_files._DIR_FDS)
    folders = _layout(tmp_path, "parent", "default")
    state_files.register_private(folders["named"])
    secret = folders["real"] / "params.json"
    secret.write_text("PRIVATE")
    link = folders["share"] / "config.json"
    link.symlink_to(secret)
    with pytest.raises(state_files.SharedFolderWrite):
        asyncio.run(utils.replace_file(link, "{}"))
    with pytest.raises(state_files.SharedFolderWrite):
        atomic_file.atomic_write(link, lambda stream: stream.write("{}"))
    assert secret.read_text() == "PRIVATE"


# The legacy pickles


def _guarded(tmp_path) -> pathlib.Path:
    guarded = tmp_path / "guarded"
    guarded.mkdir()
    for name in ("params.pkl", "injection_dict.pkl"):
        (guarded / name).write_bytes(b"NOT EMHASS'S")
    return guarded


@pytest.mark.parametrize("dir_fds", [True, False], ids=["folder-descriptors", "paths"])
def test_the_legacy_pickles_are_not_deleted_through_a_linked_shared_data_folder(
    tmp_path, monkeypatch, caplog, dir_fds
):
    """data_path a link to another folder: its params.pkl and injection_dict.pkl stay;
    those in the private folder are deleted. ``paths``: the rule for a system without
    folder descriptors (Windows)."""
    monkeypatch.setattr(state_files, "_DIR_FDS", dir_fds and state_files._DIR_FDS)
    guarded = _guarded(tmp_path)
    share = tmp_path / "share"
    share.mkdir()
    (share / "emhass").symlink_to(guarded, target_is_directory=True)
    private = tmp_path / "data"
    private.mkdir()
    for name in ("params.pkl", "injection_dict.pkl"):
        (private / name).write_bytes(b"old")
    conf = {"data_path": share / "emhass", "private_path": private}
    assert state_files.settle_layout(conf) is True
    with caplog.at_level(logging.WARNING, logger=logger.name):
        state_files.remove_legacy_files(conf, logger)
    assert sorted(p.name for p in guarded.iterdir()) == ["injection_dict.pkl", "params.pkl"]
    assert not (private / "params.pkl").exists()
    assert not (private / "injection_dict.pkl").exists()
    assert "The data folder is a link or not a folder" in caplog.text
    assert (
        "Delete params.pkl and injection_dict.pkl in that folder by hand: params.pkl can "
        "hold the Home Assistant token"
    ) in caplog.text


def test_the_legacy_pickles_are_deleted_in_a_plain_shared_data_folder(tmp_path):
    share, private = tmp_path / "share" / "emhass", tmp_path / "data"
    share.mkdir(parents=True)
    private.mkdir()
    for name in ("params.pkl", "injection_dict.pkl", "keep.csv"):
        (share / name).write_bytes(b"old")
    conf = {"data_path": share, "private_path": private}
    state_files.settle_layout(conf)
    state_files.remove_legacy_files(conf, logger)
    assert sorted(p.name for p in share.iterdir()) == ["keep.csv"]


@pytest.mark.skipif(not state_files._DIR_FDS, reason="folder descriptors")
def test_a_shared_folder_swapped_for_a_link_after_its_open_is_not_followed(tmp_path, monkeypatch):
    """The legacy pickles are removed through the opened folder: a data folder moved away
    and replaced by a link to another folder once it is open leads nowhere else."""
    guarded = _guarded(tmp_path)
    share, private = tmp_path / "share" / "emhass", tmp_path / "data"
    share.mkdir(parents=True)
    private.mkdir()
    (share / "params.pkl").write_bytes(b"old")
    conf = {"data_path": share, "private_path": private}
    state_files.settle_layout(conf)
    real_unlink = os.unlink
    swapped = []

    def unlink(path, *args, **kwargs):
        named = os.fspath(path)
        in_share = kwargs.get("dir_fd") is not None or named.startswith(str(share))
        if not swapped and in_share and os.path.basename(named) == "params.pkl":
            swapped.append(named)
            share.rename(tmp_path / "share" / "moved")
            share.symlink_to(guarded, target_is_directory=True)
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    state_files.remove_legacy_files(conf, logger)
    assert swapped
    assert (guarded / "params.pkl").read_bytes() == b"NOT EMHASS'S"
    assert not (tmp_path / "share" / "moved" / "params.pkl").exists()


def test_a_link_in_place_of_a_legacy_pickle_in_the_shared_folder_is_removed_itself(tmp_path):
    guarded = _guarded(tmp_path)
    share, private = tmp_path / "share" / "emhass", tmp_path / "data"
    share.mkdir(parents=True)
    private.mkdir()
    (share / "params.pkl").symlink_to(guarded / "params.pkl")
    conf = {"data_path": share, "private_path": private}
    state_files.settle_layout(conf)
    state_files.remove_legacy_files(conf, logger)
    assert not os.path.lexists(share / "params.pkl")
    assert (guarded / "params.pkl").read_bytes() == b"NOT EMHASS'S"


def test_the_legacy_pickles_in_a_linked_private_folder_are_deleted(tmp_path):
    """The private folder is EMHASS's own, a link to it included (as before)."""
    real = tmp_path / "real"
    real.mkdir()
    for name in ("params.pkl", "injection_dict.pkl"):
        (real / name).write_bytes(b"old")
    (tmp_path / "dlink").symlink_to(real, target_is_directory=True)
    conf = {"data_path": tmp_path / "dlink", "private_path": tmp_path / "dlink"}
    state_files.settle_layout(conf)
    state_files.remove_legacy_files(conf, logger)
    assert list(real.iterdir()) == []


# Without O_NOFOLLOW or folder descriptors (the Windows branches), on POSIX


@pytest.fixture
def outside_link(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("TARGET")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    return link, target


def test_without_o_nofollow_a_log_file_link_is_refused(monkeypatch, outside_link):
    link, target = outside_link
    monkeypatch.setattr(state_files, "_O_NOFOLLOW", 0)
    with pytest.raises(state_files.NotARegularFile):
        state_files._open_log_fd(str(link), os.O_WRONLY | os.O_APPEND)
    with pytest.raises(state_files.NotARegularFile):
        state_files.empty_log_file(link)
    assert target.read_text() == "TARGET"


def test_without_o_nofollow_a_link_is_not_read_where_links_are_refused(monkeypatch, outside_link):
    link, _ = outside_link
    monkeypatch.setattr(state_files, "_O_NOFOLLOW", 0)
    with pytest.raises(state_files.NotARegularFile):
        state_files.read_regular_file(link, nofollow=True)
    assert state_files.read_regular_file(link, nofollow=False) == b"TARGET"


@pytest.mark.parametrize("writer", ["replace_file", "atomic_write"])
def test_without_folder_descriptors_a_link_into_the_private_folder_is_refused(
    tmp_path, monkeypatch, writer
):
    """The plain branch of utils.replace_file and atomic_write (no folder descriptors):
    check_link_target refuses a link outside the private folder that leads into it."""
    monkeypatch.setattr(state_files, "_DIR_FDS", False)
    private, outside = tmp_path / "data", tmp_path / "share"
    private.mkdir()
    outside.mkdir()
    state_files.register_private(private)
    secret = private / "params.json"
    secret.write_text("PRIVATE")
    link = outside / "config.json"
    link.symlink_to(secret)
    assert not state_files.guards_outside_writes(link)
    with pytest.raises(state_files.SharedFolderWrite):
        if writer == "replace_file":
            asyncio.run(utils.replace_file(link, "{}"))
        else:
            atomic_file.atomic_write(link, lambda stream: stream.write("{}"))
    assert secret.read_text() == "PRIVATE"
    # a link outside that leads outside is still followed, as before
    other = outside / "other.json"
    other.write_text("OLD")
    link.unlink()
    link.symlink_to(other)
    if writer == "replace_file":
        asyncio.run(utils.replace_file(link, "NEW"))
    else:
        atomic_file.atomic_write(link, lambda stream: stream.write("NEW"))
    assert other.read_text() == "NEW"
    assert link.is_symlink()
