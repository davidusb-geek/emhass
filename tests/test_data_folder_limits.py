"""A shared data folder: the example results file, the take-over's header and plan
stamps, and the in-place write of config.json.

- The image's entrypoint copies the example results file the repository ships into
  the DATA_PATH folder (/data) when it has none. At the one-time take-over a private
  copy of that example (known by SHA-256 digests compiled into EMHASS) counts as absent,
  so the results the older version left in the shared folder replace it; publish-data
  warns when the results file is the example.
- The take-over refuses a results CSV whose header line holds a double quote (EMHASS
  never quotes a column name; a quoted name can hold a line end and make pandas read a
  much longer header than the line checked), and a plan stamped later than now.
- config.json written in place: a link swapped in just before the open and a folder
  below the private folder reached through a link are refused; a FIFO, a
  socket, a folder, a file with a second name and a missing file are refused with the
  fixed text on /set-config, the file is never created, and a stop between the write
  and the cut never leaves an empty config.json.

The tests marked POSIX need links, FIFOs, sockets and folder descriptors; they also run in
a Linux container. Foreign files hold harmless markers.
"""

import asyncio
import errno
import hashlib
import logging
import os
import pathlib
import shutil
import socket
import tempfile
import threading
import time
from datetime import UTC, datetime, timedelta

import meteorjson as orjson
import pandas as pd
import pytest

from emhass import state_files, utils

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]
SHIPPED = TEST_ROOT / "data" / "opt_res_latest.csv"
posix = pytest.mark.skipif(os.name == "nt", reason="POSIX links, FIFOs and sockets")
dir_fds = pytest.mark.skipif(not state_files._DIR_FDS, reason="folder descriptors (POSIX)")
MARKER = b'{"LIMITS_MARKER": 1}'


@pytest.fixture(autouse=True)
def _clean_state():
    state_files._keys.clear()
    saved = (state_files._no_follow_folders, state_files._private_folders)
    yield
    state_files._no_follow_folders, state_files._private_folders = saved
    state_files._keys.clear()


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
    log = logging.getLogger("data_folder_limits_test.recorded")
    handler = _Recorder()
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    log.propagate = False
    try:
        yield log, handler
    finally:
        log.removeHandler(handler)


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


def _user_results() -> bytes:
    """The last results of a user's own optimization, as EMHASS writes them: the shipped
    file's rows and columns with other numbers."""
    frame = pd.read_csv(SHIPPED, index_col="timestamp")
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column] * 0.5 + 1.0
    return frame.to_csv(index_label="timestamp").encode("utf-8")


# The example results file


def test_the_shipped_results_digests_match_the_file():
    raw = SHIPPED.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    for content in (raw, lf, lf.replace(b"\n", b"\r\n")):
        assert hashlib.sha256(content).hexdigest() in state_files.SHIPPED_RESULTS_SHA256
        assert state_files.is_shipped_results(content)
    assert not state_files.is_shipped_results(lf.replace(b"Optimal", b"Optimax", 1))
    assert not state_files.is_shipped_results(_user_results())


def test_a_private_copy_of_the_example_is_replaced_at_the_take_over(tmp_path, recorded):
    """What the image's entrypoint leaves in the private folder (DATA_PATH) before the
    first start of this version: the example. The results the older version left in the
    shared folder replace it."""
    log, handler = recorded
    conf = _shared(tmp_path)
    share, private = conf["input_path"], conf["data_path"]
    shutil.copy(SHIPPED, private / "opt_res_latest.csv")
    (share / "opt_res_latest.csv").write_bytes(_user_results())
    imported, refused = state_files.import_previous_results(conf, log)
    assert imported == ["opt_res_latest.csv"]
    assert refused == []
    taken = pd.read_csv(private / "opt_res_latest.csv", index_col="timestamp")
    user = pd.read_csv(share / "opt_res_latest.csv", index_col="timestamp")
    pd.testing.assert_frame_equal(taken, user)
    assert "replaces the example file EMHASS ships" in handler.text(logging.INFO)


def test_a_private_results_file_that_is_not_the_example_is_kept(tmp_path, recorded):
    log, _ = recorded
    conf = _shared(tmp_path)
    own = SHIPPED.read_bytes().replace(b"Optimal", b"Optimax", 1)
    (conf["data_path"] / "opt_res_latest.csv").write_bytes(own)
    (conf["input_path"] / "opt_res_latest.csv").write_bytes(_user_results())
    imported, _ = state_files.import_previous_results(conf, log)
    assert imported == []
    assert (conf["data_path"] / "opt_res_latest.csv").read_bytes() == own


@pytest.mark.parametrize("shared", [None, b"timestamp,foo\n2026-11-26 00:00:00+08:00,1\n"])
def test_the_example_stays_when_the_shared_folder_has_nothing_to_take_over(
    tmp_path, recorded, shared
):
    log, _ = recorded
    conf = _shared(tmp_path)
    shutil.copy(SHIPPED, conf["data_path"] / "opt_res_latest.csv")
    if shared is not None:
        (conf["input_path"] / "opt_res_latest.csv").write_bytes(shared)
    imported, refused = state_files.import_previous_results(conf, log)
    assert imported == []
    assert refused == ([] if shared is None else ["opt_res_latest.csv"])
    assert (conf["data_path"] / "opt_res_latest.csv").read_bytes() == SHIPPED.read_bytes()


def test_publish_data_after_the_upgrade_publishes_the_users_last_results(tmp_path, monkeypatch):
    """A shared folder an earlier version filled (the user's own results), the shipped
    example already in the private folder (as the entrypoint copies it), the first start of
    this version, no optimization since: publish-data publishes the user's last results, not
    the example's (not the example's 2254.23 W)."""
    from emhass import command_line

    share, private = _folders(tmp_path)
    (share / "opt_res_latest.csv").write_bytes(_user_results())
    shutil.copy(
        TEST_ROOT / "data" / "test_df_final.pkl", share
    )  # the history get_data_from_file reads
    shutil.copy(SHIPPED, private / "opt_res_latest.csv")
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
    from emhass import web_server

    for name in ("emhass_conf", "params_secrets", "injection_dict", "entity_path"):
        monkeypatch.setattr(web_server, name, {} if name != "entity_path" else pathlib.Path())
    monkeypatch.setattr(web_server, "continual_publish_thread", [])
    app_logger = web_server.app.logger
    saved = (app_logger.handlers[:], app_logger.level, app_logger.propagate)
    try:
        _run(web_server.initialize())
        conf = dict(web_server.emhass_conf)
    finally:
        for handler in [h for h in app_logger.handlers if h not in saved[0]]:
            app_logger.removeHandler(handler)
            handler.close()
        app_logger.setLevel(saved[1])
        app_logger.propagate = saved[2]
    assert pathlib.Path(conf["data_path"]) == private
    log = logging.getLogger("data_folder_limits_test.publish")

    async def publish():
        config = await utils.build_config(conf, log, conf["defaults_path"])
        _, secrets = await utils.build_secrets(conf, log, no_response=True)
        params = await utils.build_params(conf, secrets, config, log)
        idd = await command_line.set_input_data_dict(
            conf,
            "profit",
            orjson.dumps(params).decode(),
            None,
            "publish-data",
            log,
            get_data_from_file=True,
        )
        try:
            return await command_line.publish_data(idd, log, dont_post=True)
        finally:
            await idd["rh"].close()

    published = _run(publish())
    assert published is not None
    assert not published.empty
    user = pd.read_csv(share / "opt_res_latest.csv", index_col="timestamp")
    example = pd.read_csv(SHIPPED, index_col="timestamp")
    row = published.iloc[0]
    when = published.index[0]
    stamp = next(t for t in user.index if pd.Timestamp(t) == when)
    assert row["P_Load"] == pytest.approx(user.loc[stamp, "P_Load"])
    assert row["P_Load"] != pytest.approx(example.loc[stamp, "P_Load"])


def test_publish_data_warns_when_the_results_file_is_the_example(tmp_path, recorded):
    """The example EMHASS ships is no plan for this installation: publish-data says so
    (a warning, so the demo flow that publishes it keeps working)."""
    from emhass import command_line

    log, handler = recorded
    shutil.copy(SHIPPED, tmp_path / "opt_res_latest.csv")
    idd = {
        "emhass_conf": {"data_path": tmp_path, "private_path": tmp_path},
        "retrieve_hass_conf": {"time_zone": "Europe/Paris"},
    }
    frame = command_line._load_opt_res_latest(idd, log, save_data_to_file=False)
    assert frame is not None
    assert not frame.empty
    assert command_line.SHIPPED_RESULTS_TEXT in handler.text(logging.WARNING)
    handler.records.clear()
    (tmp_path / "opt_res_latest.csv").write_bytes(_user_results())
    assert command_line._load_opt_res_latest(idd, log, save_data_to_file=False) is not None
    assert command_line.SHIPPED_RESULTS_TEXT not in handler.text()


# The header line


def _place_csv(conf: dict, content: bytes | str) -> None:
    if isinstance(content, str):
        content = content.encode("utf-8")
    (conf["input_path"] / "opt_res_latest.csv").write_bytes(content)


def test_a_quoted_name_across_a_line_end_is_refused_at_once(tmp_path, recorded, monkeypatch):
    """timestamp,P_Load,"x<line end>",a,a,...: the line checked is short, the header
    pandas would read has 100,000 names (tens of seconds in pandas). Refused before pandas parses it."""
    log, _ = recorded
    conf = _shared(tmp_path)
    content = (
        'timestamp,P_Load,"x\n",'
        + ",".join(["a"] * 100_000)
        + "\n"
        + "2026-11-26 00:00:00+08:00"
        + ",1" * 100_002
        + "\n"
    )
    _place_csv(conf, content)

    def refuse(*args, **kwargs):
        raise AssertionError("pandas parsed a CSV the header check should have refused")

    monkeypatch.setattr(pd, "read_csv", refuse)
    started = time.monotonic()
    imported, refused = state_files.import_previous_results(conf, log)
    assert (imported, refused) == ([], ["opt_res_latest.csv"])
    assert time.monotonic() - started < 5


@pytest.mark.parametrize(
    "header",
    ['timestamp,"P_Load",P_PV', 'timestamp,P_Load,P_PV,"optim_status"', 'timestamp,P_Load,P"x'],
    ids=["quoted-name", "quoted-last", "quote-inside"],
)
def test_a_double_quote_anywhere_in_the_header_line_is_refused(tmp_path, recorded, header):
    log, _ = recorded
    conf = _shared(tmp_path)
    _place_csv(conf, header + "\n2026-11-26 00:00:00+08:00,1,2,Optimal\n")
    assert state_files.import_previous_results(conf, log) == ([], ["opt_res_latest.csv"])


def test_a_quote_in_a_value_below_the_header_is_still_taken(tmp_path, recorded):
    log, _ = recorded
    conf = _shared(tmp_path)
    _place_csv(conf, 'timestamp,P_Load,optim_status\n2026-11-26 00:00:00+08:00,1,"Opt, imal"\n')
    assert state_files.import_previous_results(conf, log) == (["opt_res_latest.csv"], [])


# The plan's stamp


def _stamp(delta: timedelta) -> str:
    return (datetime.now(UTC) + delta).isoformat(timespec="seconds").replace("+00:00", "Z")


@pytest.mark.parametrize(
    "stamp, taken",
    [
        (timedelta(minutes=-10), True),
        (timedelta(minutes=1), True),  # within the clock skew allowed
        (timedelta(minutes=10), False),
        ("2099-01-01T00:00:00Z", False),
        ("not a time", False),
    ],
    ids=["past", "skew", "ten-minutes-ahead", "2099", "junk"],
)
def test_a_plan_stamped_in_the_future_is_refused(tmp_path, recorded, stamp, taken):
    """The stamp is made when the test runs (a long suite runs it well after collection)."""
    when = _stamp(stamp) if isinstance(stamp, timedelta) else stamp
    log, _ = recorded
    conf = _shared(tmp_path)
    (conf["input_path"] / "plan_latest.json").write_bytes(
        orjson.dumps({"plan": [{"timestamp": "t", "P_Load": 1.0}], "generated_at": when})
    )
    imported, refused = state_files.import_previous_results(conf, log)
    expected = (["plan_latest.json"], []) if taken else ([], ["plan_latest.json"])
    assert (imported, refused) == expected
    assert (conf["data_path"] / "plan_latest.json").exists() == taken


# config.json in place


def _in_place_setup(tmp_path):
    private = tmp_path / "data"
    private.mkdir()
    guarded = private / "params.json"
    guarded.write_bytes(b"ORIGINAL")
    state_files.register_private(str(private) + os.sep)
    share = tmp_path / "share"
    share.mkdir()
    return guarded, share / "config.json"


@dir_fds
def test_a_link_swapped_in_just_before_the_open_is_not_followed(tmp_path, monkeypatch):
    """config.json is a regular file through every check and becomes a link to
    params.json right before the file is opened."""
    guarded, config = _in_place_setup(tmp_path)
    config.write_bytes(b"REGULAR")
    real_open = os.open

    def swap_then_open(path, flags, *args, **kwargs):
        if os.path.basename(str(path)) == "config.json" and flags & os.O_WRONLY:
            os.unlink(config)
            os.symlink(guarded, config)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", swap_then_open)
    with pytest.raises(OSError):
        state_files.write_in_place_outside_private(config, MARKER)
    monkeypatch.undo()
    assert guarded.read_bytes() == b"ORIGINAL"


@dir_fds
def test_a_folder_below_the_private_folder_reached_through_a_link_is_refused(tmp_path):
    """share/up links to the private folder's parent, so share/up/data/sub is a
    folder inside the private folder (not the private folder itself)."""
    guarded, _ = _in_place_setup(tmp_path)
    private = guarded.parent
    (private / "sub").mkdir()
    inside = private / "sub" / "config.json"
    inside.write_bytes(b"ORIGINAL")
    (tmp_path / "share" / "up").symlink_to(tmp_path)
    with pytest.raises(state_files.SharedFolderWrite):
        state_files.write_in_place_outside_private(
            tmp_path / "share" / "up" / "data" / "sub" / "config.json", MARKER
        )
    assert inside.read_bytes() == b"ORIGINAL"


def _within(fn, seconds=10, fifo=None):
    """Run ``fn`` in a thread; fail (not hang) if it does not return in ``seconds``. A FIFO
    a writer is blocked on is opened for reading meanwhile, so the thread ends."""
    out = {}

    def target():
        try:
            out["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - handed to the test
            out["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    blocked = thread.is_alive()
    if blocked and fifo is not None:
        fd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        thread.join(5)
        os.close(fd)
    assert not blocked, "the in-place write waited on the file"
    if "error" in out:
        raise out["error"]
    return out.get("value")


@posix
def test_a_fifo_without_a_reader_is_refused_with_the_fixed_refusal(tmp_path):
    _, config = _in_place_setup(tmp_path)
    os.mkfifo(config)
    with pytest.raises(state_files.SharedFolderWrite, match="not a regular file"):
        _within(lambda: state_files.write_in_place_outside_private(config, MARKER), fifo=config)


@posix
def test_a_fifo_with_a_reader_is_refused_and_gets_nothing(tmp_path):
    _, config = _in_place_setup(tmp_path)
    os.mkfifo(config)
    reader = os.open(config, os.O_RDONLY | os.O_NONBLOCK)
    try:
        with pytest.raises(state_files.SharedFolderWrite, match="not a regular file"):
            _within(lambda: state_files.write_in_place_outside_private(config, MARKER))
        try:
            got = os.read(reader, 100)  # no writer left: end of file
        except BlockingIOError:
            got = b""
        assert got == b""  # nothing was written into it
    finally:
        os.close(reader)


@posix
def test_a_socket_is_refused_with_the_fixed_refusal():
    # Keep sun_path below macOS's 104-byte AF_UNIX limit (pytest's tmp_path exceeds it).
    with tempfile.TemporaryDirectory(dir="/tmp" if os.path.isdir("/tmp") else None) as raw_tmp:
        _, config = _in_place_setup(pathlib.Path(raw_tmp))
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            server.bind(str(config))
            with pytest.raises(state_files.SharedFolderWrite, match="not a regular file"):
                _within(lambda: state_files.write_in_place_outside_private(config, MARKER))
        finally:
            server.close()


def test_a_folder_is_refused_with_the_fixed_refusal(tmp_path):
    _, config = _in_place_setup(tmp_path)
    config.mkdir()
    with pytest.raises(state_files.SharedFolderWrite, match="not a regular file"):
        state_files.write_in_place_outside_private(config, MARKER)
    assert list(config.iterdir()) == []


def test_a_missing_file_is_not_created(tmp_path):
    """On every platform a missing config.json gives FileNotFoundError and
    the file is not created."""
    _, config = _in_place_setup(tmp_path)
    with pytest.raises(FileNotFoundError):
        state_files.write_in_place_outside_private(config, MARKER)
    assert not config.exists()


def test_a_file_with_a_second_name_is_refused(tmp_path):
    """A hard link at config.json to a file elsewhere is not written through."""
    _, config = _in_place_setup(tmp_path)
    other = tmp_path / "other.json"
    other.write_bytes(b"OTHER")
    os.link(other, config)
    with pytest.raises(state_files.SharedFolderWrite, match="another name"):
        state_files.write_in_place_outside_private(config, MARKER)
    assert other.read_bytes() == b"OTHER"


@pytest.mark.parametrize("old", [b'{"a": "' + b"x" * 500 + b'"}', b"{}"], ids=["longer", "shorter"])
def test_a_stop_between_the_write_and_the_cut_leaves_a_whole_config(tmp_path, monkeypatch, old):
    """A stop between the write and the cut never leaves an empty file.
    It leaves the new content behind a NUL first byte, which does
    not parse (never a mix that parses); the next save writes the new configuration."""
    _, config = _in_place_setup(tmp_path)
    monkeypatch.setattr(state_files, "_IN_PLACE_SETTLE_S", 0)
    config.write_bytes(old)
    new = orjson.dumps({"battery_minimum_state_of_charge": 0.25, "n": 1})

    def stopped(fd, length):
        raise OSError(errno.EIO, "stopped here")

    monkeypatch.setattr(os, "ftruncate", stopped)
    with pytest.raises(OSError, match="stopped here"):
        state_files.write_in_place_outside_private(config, new)
    monkeypatch.undo()
    left = config.read_bytes()
    assert left[:1] == b"\x00"
    assert left[1 : len(new)] == new[1:]
    with pytest.raises(orjson.JSONDecodeError):
        orjson.loads(left)
    state_files.write_in_place_outside_private(config, new)
    assert config.read_bytes() == new


def test_an_empty_or_cut_config_json_starts_as_before(tmp_path):
    """An empty config.json (what a stop between truncate and write could leave) is
    read as it always was: build_config raises; JSON followed by spaces reads."""
    conf = {
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "config_path": tmp_path / "config.json",
        "legacy_config_path": tmp_path / "legacy_missing.yaml",
    }
    log = logging.getLogger("data_folder_limits_test.config")
    conf["config_path"].write_bytes(b"")
    with pytest.raises(orjson.JSONDecodeError):
        _run(utils.build_config(conf, log, conf["defaults_path"], conf["config_path"]))
    conf["config_path"].write_bytes(b'{"battery_minimum_state_of_charge": 0.25}' + b" " * 300)
    config = _run(utils.build_config(conf, log, conf["defaults_path"], conf["config_path"]))
    assert config["battery_minimum_state_of_charge"] == 0.25


# /set-config answers every refusal with the fixed text


def _busy_rename_over(name: str):
    real = os.replace

    def replace(src, dst, *args, **kwargs):
        if os.path.basename(str(dst)) == name:
            raise OSError(errno.EBUSY, "Device or resource busy")
        return real(src, dst, *args, **kwargs)

    return replace


def _set_config(tmp_path, monkeypatch, config):
    from emhass import web_server

    private = tmp_path / "data"
    conf = {
        "data_path": private,
        "private_path": private,
        "config_path": config,
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "associations_path": TEST_ROOT / "src/emhass/data/associations.csv",
        "legacy_config_path": tmp_path / "legacy_missing.yaml",
        "root_path": TEST_ROOT / "src/emhass/",
    }
    log = logging.getLogger("data_folder_limits_test.set_config")
    _, secrets = _run(utils.build_secrets(conf, log, no_response=True))
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server, "params_secrets", secrets)
    client = web_server.app.test_client()

    async def post():
        r = await client.post(
            "/set-config",
            data=b'{"battery_minimum_state_of_charge": 0.25}',
            headers={"Content-Type": "application/json"},
        )
        return r.status_code, await r.get_data(as_text=True)

    return _within(lambda: _run(post()), seconds=30, fifo=config if config.exists() else None)


def _refused(status, text, guarded, reason):
    """Exactly the fixed text and the fixed reason."""
    from emhass import web_server

    assert status == 403, (status, text)
    body = orjson.loads(text)
    assert body == [web_server.CONFIG_NOT_SAVED_TEXT, reason], body
    assert os.sep not in body[1], body
    assert "/" not in body[1], body
    assert guarded.read_bytes() == b"ORIGINAL"
    assert not (guarded.parent / "params.json.tmp").exists()


def test_set_config_answers_a_folder_with_the_fixed_text(tmp_path, monkeypatch):
    guarded, config = _in_place_setup(tmp_path)
    config.mkdir()
    _refused(
        *_set_config(tmp_path, monkeypatch, config),
        guarded,
        "config.json was not written: a folder",
    )
    assert config.is_dir()
    assert list(config.iterdir()) == []


def test_set_config_answers_a_missing_file_in_place_with_the_fixed_text(tmp_path, monkeypatch):
    """config.json cannot be renamed over (EBUSY) and is not there for the in-place write:
    a fixed 403, and no config.json is made."""
    guarded, config = _in_place_setup(tmp_path)
    monkeypatch.setattr(os, "replace", _busy_rename_over("config.json"))
    _refused(
        *_set_config(tmp_path, monkeypatch, config),
        guarded,
        "config.json was not written: not there",
    )
    assert not config.exists()


@posix
def test_set_config_answers_a_fifo_in_place_with_the_fixed_text(tmp_path, monkeypatch):
    guarded, config = _in_place_setup(tmp_path)
    os.mkfifo(config)
    monkeypatch.setattr(os, "replace", _busy_rename_over("config.json"))
    _refused(
        *_set_config(tmp_path, monkeypatch, config),
        guarded,
        "config.json was not written: it is not a regular file",
    )
