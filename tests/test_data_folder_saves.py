"""A shared data folder: publish-data on the example results file, the in-place
write of config.json, and the take-over's handling of what the private folder holds.

- In a shared layout publish-data answers the example results file EMHASS ships as
  earlier versions answered there with no results file (they read the configured data
  folder): the fixed "run an optimization task first" error, a 400 on the web server. In
  the default layout the example is still published, with a warning (earlier versions
  published it from that folder).
- config.json written in place: its first byte is made a NUL before anything else
  changes and the real first byte is written last, so no stop leaves, and no step shows,
  a file that parses as JSON unless it is the old or the new configuration. A file with
  no name left (replaced on the host), a read-only file and a missing folder get the
  fixed refusal with their own reason.
- The take-over replaces a private copy of the example with a 0600 regular file, and
  leaves a link, a FIFO or a folder at that name alone.

The tests marked POSIX need links, FIFOs, modes and folder descriptors; they also run in
a Linux container. Foreign files hold harmless markers.
"""

import asyncio
import errno
import json
import logging
import os
import pathlib
import pickle
import shutil
import stat
import sys
import threading

import meteorjson as orjson
import pandas as pd
import pytest

from emhass import state_files, utils

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]
SHIPPED = TEST_ROOT / "data" / "opt_res_latest.csv"
posix = pytest.mark.skipif(os.name == "nt", reason="POSIX links, FIFOs and modes")
dir_fds = pytest.mark.skipif(not state_files._DIR_FDS, reason="folder descriptors (POSIX)")
MARKER = b'{"SAVES_MARKER": 1}'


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
    log = logging.getLogger("data_folder_saves_test.recorded")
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


def _example_lf() -> bytes:
    return SHIPPED.read_bytes().replace(b"\r\n", b"\n")


def _user_results() -> bytes:
    frame = pd.read_csv(SHIPPED, index_col="timestamp")
    for column in frame.columns:
        if pd.api.types.is_numeric_dtype(frame[column]):
            frame[column] = frame[column] * 0.5 + 1.0
    return frame.to_csv(index_label="timestamp").encode("utf-8")


# publish-data on the example


@pytest.mark.parametrize("line_ends", ["LF", "CRLF"])
def test_publish_data_in_a_shared_layout_answers_the_example_as_no_results_file(
    tmp_path, recorded, line_ends
):
    from emhass import command_line

    log, handler = recorded
    conf = _shared(tmp_path)
    example = _example_lf() if line_ends == "LF" else _example_lf().replace(b"\n", b"\r\n")
    (conf["data_path"] / "opt_res_latest.csv").write_bytes(example)
    idd = {"emhass_conf": conf, "retrieve_hass_conf": {"time_zone": "Europe/Paris"}}
    assert command_line._load_opt_res_latest(idd, log, save_data_to_file=False) is None
    assert handler.text(logging.ERROR) == command_line.NO_RESULTS_TEXT
    assert command_line.NO_RESULTS_TEXT == "File not found error, run an optimization task first."
    assert command_line.SHIPPED_RESULTS_TEXT not in handler.text()
    # the user's own results are published as before
    handler.records.clear()
    (conf["data_path"] / "opt_res_latest.csv").write_bytes(_user_results())
    frame = command_line._load_opt_res_latest(idd, log, save_data_to_file=False)
    assert frame is not None
    assert not frame.empty
    assert handler.text(logging.ERROR) == ""


def test_publish_data_in_the_default_layout_publishes_the_example_with_a_warning(
    tmp_path, recorded
):
    """Earlier versions published the example from the data folder; test_main_publish_data
    does that through the command line. Kept, with the warning."""
    from emhass import command_line

    log, handler = recorded
    shutil.copy(SHIPPED, tmp_path / "opt_res_latest.csv")
    for conf in ({"data_path": tmp_path}, {"data_path": tmp_path, "private_path": tmp_path}):
        assert not state_files.shared_layout(conf)
        handler.records.clear()
        idd = {"emhass_conf": conf, "retrieve_hass_conf": {"time_zone": "Europe/Paris"}}
        frame = command_line._load_opt_res_latest(idd, log, save_data_to_file=False)
        assert frame is not None
        assert not frame.empty
        assert command_line.SHIPPED_RESULTS_TEXT in handler.text(logging.WARNING)
        assert handler.text(logging.ERROR) == ""


def _start_shared(tmp_path, monkeypatch, shared_results: bytes | None):
    """A shared layout as the image leaves it before the first start of this version:
    the example in the private folder (the entrypoint's copy), the configured folder
    with ``shared_results`` or nothing."""
    share, private = _folders(tmp_path)
    if shared_results is not None:
        (share / "opt_res_latest.csv").write_bytes(shared_results)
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
    return share, private


@pytest.mark.parametrize(
    "shared_results",
    [None, b"timestamp,foo\n2026-11-26 00:00:00+08:00,1\n"],
    ids=["new-install", "shared-file-refused"],
)
def test_publish_data_on_the_web_server_answers_the_example_as_before(
    tmp_path, monkeypatch, shared_results
):
    """A new image install in the shared layout, and one whose shared
    results file the take-over refused: earlier versions answered publish-data with a
    400 (no results file there, or an incomplete one), never the example's numbers.
    Still a 400 with the same no-results text, and nothing is published."""
    from emhass import command_line, web_server

    share, private = _start_shared(tmp_path, monkeypatch, shared_results)
    for name in ("emhass_conf", "params_secrets", "injection_dict", "entity_path"):
        monkeypatch.setattr(web_server, name, {} if name != "entity_path" else pathlib.Path())
    monkeypatch.setattr(web_server, "continual_publish_thread", [])
    posted = []

    async def no_post(*args, **kwargs):
        posted.append(args)
        raise AssertionError("publish-data posted the example's values")

    from emhass import retrieve_hass

    monkeypatch.setattr(retrieve_hass.RetrieveHass, "post_data", no_post)

    async def ha_config(self):  # no Home Assistant here
        self.ha_config = {"currency": "EUR", "unit_system": {"temperature": "\u00b0C"}}
        return True

    monkeypatch.setattr(retrieve_hass.RetrieveHass, "get_ha_config", ha_config)
    app_logger = web_server.app.logger
    saved = (app_logger.handlers[:], app_logger.level, app_logger.propagate)

    async def start_and_publish():
        await web_server.initialize()
        client = web_server.app.test_client()
        r = await client.post("/action/publish-data", json={})
        return r.status_code, await r.get_data(as_text=True)

    try:
        status, text = _run(start_and_publish())
    finally:
        for handler in [h for h in app_logger.handlers if h not in saved[0]]:
            app_logger.removeHandler(handler)
            handler.close()
        app_logger.setLevel(saved[1])
        app_logger.propagate = saved[2]
    assert status == 400, (status, text)
    assert command_line.NO_RESULTS_TEXT in text
    assert command_line.SHIPPED_RESULTS_TEXT not in text
    assert posted == []
    assert state_files.is_shipped_results((private / "opt_res_latest.csv").read_bytes())


# The take-over and what the private folder holds


@posix
def test_a_private_example_at_0644_becomes_a_0600_regular_file(tmp_path, recorded):
    """The replace goes through replace_whole_sync (0600, never through a link),
    not an open of the existing file that keeps its mode."""
    log, _ = recorded
    old = os.umask(0o022)
    try:
        conf = _shared(tmp_path)
        target = conf["data_path"] / "opt_res_latest.csv"
        target.write_bytes(_example_lf())
        os.chmod(target, 0o644)
        (conf["input_path"] / "opt_res_latest.csv").write_bytes(_user_results())
        imported, refused = state_files.import_previous_results(conf, log)
    finally:
        os.umask(old)
    assert (imported, refused) == (["opt_res_latest.csv"], [])
    info = os.lstat(target)
    assert stat.S_ISREG(info.st_mode)
    assert stat.S_IMODE(info.st_mode) == 0o600
    assert target.read_bytes() == _checked(_user_results())


def _checked(raw: bytes) -> bytes:
    return state_files._checked_results_csv(raw)


@posix
def test_a_private_link_to_a_copy_of_the_example_is_kept(tmp_path, recorded):
    """A link at the private results file is never read through, so it does
    not count as the example; it is left as it is and nothing is taken over."""
    log, _ = recorded
    conf = _shared(tmp_path)
    copy = tmp_path / "example-copy.csv"
    copy.write_bytes(_example_lf())
    link = conf["data_path"] / "opt_res_latest.csv"
    os.symlink(copy, link)
    (conf["input_path"] / "opt_res_latest.csv").write_bytes(_user_results())
    imported, refused = state_files.import_previous_results(conf, log)
    assert (imported, refused) == ([], [])
    assert link.is_symlink()
    assert os.readlink(link) == str(copy)
    assert copy.read_bytes() == _example_lf()


@pytest.mark.parametrize("kind", ["fifo", "folder"])
def test_a_private_fifo_or_folder_at_the_results_name_is_kept(tmp_path, recorded, kind):
    """What cannot be read as a regular file is not the example: kept, nothing
    taken over, nothing refused."""
    if kind == "fifo" and not hasattr(os, "mkfifo"):
        pytest.skip("POSIX FIFOs")
    log, _ = recorded
    conf = _shared(tmp_path)
    at = conf["data_path"] / "opt_res_latest.csv"
    if kind == "fifo":
        os.mkfifo(at)
    else:
        at.mkdir()
    (conf["input_path"] / "opt_res_latest.csv").write_bytes(_user_results())
    imported, refused = state_files.import_previous_results(conf, log)
    assert (imported, refused) == ([], [])
    mode = os.lstat(at).st_mode
    assert stat.S_ISFIFO(mode) if kind == "fifo" else stat.S_ISDIR(mode)


def test_a_header_that_does_not_start_with_timestamp_is_refused_before_pandas(monkeypatch):
    """The cheap check refuses it; pandas is
    never asked to parse it."""

    def refuse(*args, **kwargs):
        raise AssertionError("pandas parsed a CSV the header check should have refused")

    monkeypatch.setattr(pd, "read_csv", refuse)
    for raw in (b"P_Load,timestamp\n1,2026-11-26 00:00:00+08:00\n", b"x,P_Load\n1,2\n"):
        with pytest.raises(state_files.ImportRefused):
            state_files._results_header(raw)
        with pytest.raises(state_files.ImportRefused):
            state_files._checked_results_csv(raw)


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


def _doc(n: int, size: int) -> bytes:
    """A configuration of about ``size`` bytes, as EMHASS writes it (indented JSON). Two
    of them differ all along (the first key, every character of the text, the last key),
    so a mix of two of the same length parses as a third configuration."""
    body = {
        "n": n,
        "battery_minimum_state_of_charge": 0.25,
        "text": chr(ord("u") + n) * max(0, size - 90),
        "end": n,
    }
    return orjson.dumps(body, option=orjson.OPT_INDENT_2)


def test_a_mix_of_two_configurations_would_parse():
    """What the stop and reader tests look for exists: half of one configuration and half
    of the other, of the same length, parse as neither."""
    old, new = _doc(1, 600), _doc(2, 600)
    mix = new[: len(new) // 2] + old[len(old) // 2 :]
    assert len(old) == len(new)
    assert _parses(mix) not in (None, _parses(old), _parses(new))


def _parses(raw: bytes):
    """The document if both readers EMHASS and a user would use take it, else None."""
    try:
        a = orjson.loads(raw)
    except orjson.JSONDecodeError:
        a = None
    try:
        b = json.loads(raw.decode("utf-8", errors="strict"))
    except (ValueError, UnicodeDecodeError):
        b = None
    assert (a is None) == (b is None), raw[:40]
    return a


# same length, shorter, longer, and a file over 1 MiB shrinking
CASES = {
    "same-length": (_doc(1, 600), _doc(2, 600)),
    "shrinking": (_doc(1, 900), _doc(2, 200)),
    "growing": (_doc(1, 200), _doc(2, 900)),
}


@pytest.mark.parametrize("case", list(CASES))
def test_a_stop_after_any_byte_leaves_the_old_the_new_or_an_unparsable_file(
    tmp_path, monkeypatch, case
):
    """A stop after every number of bytes written, and at every
    other step (the cut, each sync, the pause), leaves the old file, the new one or a file
    that does not parse: never a mix that parses. A stop leaves no empty file either."""
    old, new = CASES[case]
    assert len(old) == len(new) if case == "same-length" else len(old) != len(new)
    _, config = _in_place_setup(tmp_path)
    monkeypatch.setattr(state_files, "_IN_PLACE_SETTLE_S", 0)
    real_write = os.write
    total = len(new) + 1  # the NUL, then the content from its second byte, then the first
    seen = set()
    for budget in range(total + 1):
        config.write_bytes(old)
        left = {"n": budget}

        def write(fd, data, left=left):
            if left["n"] <= 0:
                raise OSError(errno.EIO, "stopped here")
            n = real_write(fd, bytes(data[: left["n"]]))
            left["n"] -= n
            return n

        monkeypatch.setattr(os, "write", write)
        try:
            state_files.write_in_place_outside_private(config, new)
            stopped = False
        except OSError as exc:
            assert "stopped here" in str(exc)
            stopped = True
        finally:
            monkeypatch.setattr(os, "write", real_write)
        raw = config.read_bytes()
        doc = _parses(raw)
        assert raw, "an empty config.json"
        if doc is None:
            seen.add("unparsable")
        elif raw == old:
            seen.add("old")
        else:
            assert raw == new, (budget, raw[:60])
            seen.add("new")
        assert stopped == (raw != new)
    assert seen == {"old", "unparsable", "new"}
    for step in ("ftruncate", "fsync", "sleep"):
        target = state_files.time if step == "sleep" else os
        for nth in range(3 if step == "fsync" else 1):
            config.write_bytes(old)
            calls = {"n": 0}
            real = getattr(target, step)

            def stop(*args, real=real, calls=calls, nth=nth):
                if calls["n"] == nth:
                    raise OSError(errno.EIO, "stopped here")
                calls["n"] += 1
                return real(*args)

            monkeypatch.setattr(target, step, stop)
            with pytest.raises(OSError, match="stopped here"):
                state_files.write_in_place_outside_private(config, new)
            monkeypatch.setattr(target, step, real)
            raw = config.read_bytes()
            if step == "fsync" and nth == 2:  # the last sync: everything is written
                assert raw == new
            else:
                assert raw, (step, nth, raw[:40])
                assert _parses(raw) is None, (step, nth, raw[:40])
    state_files.write_in_place_outside_private(config, new)
    assert config.read_bytes() == new


def test_a_stop_in_a_file_over_1_mib_leaves_an_unparsable_file(tmp_path, monkeypatch):
    """A file over 1 MiB: a stop between the write and the cut of
    a larger file left the new document followed by the old tail. Now the same as any
    size: unparsable until the last byte is written."""
    _, config = _in_place_setup(tmp_path)
    monkeypatch.setattr(state_files, "_IN_PLACE_SETTLE_S", 0)
    old = _doc(1, (1 << 20) + 4096)
    new = _doc(2, 300)

    def stopped(fd, length):
        raise OSError(errno.EIO, "stopped here")

    config.write_bytes(old)
    monkeypatch.setattr(os, "ftruncate", stopped)
    with pytest.raises(OSError, match="stopped here"):
        state_files.write_in_place_outside_private(config, new)
    monkeypatch.undo()
    raw = config.read_bytes()
    assert raw[:1] == b"\x00"
    assert _parses(raw) is None
    state_files.write_in_place_outside_private(config, new)
    assert config.read_bytes() == new


def test_the_steps_of_the_in_place_write_come_in_order(tmp_path, monkeypatch):
    """The first byte made a NUL and synced, the pause, the rest from offset 1, the cut,
    a sync, the first byte, a sync: what the two tests above rely on."""
    _, config = _in_place_setup(tmp_path)
    old, new = CASES["shrinking"]
    config.write_bytes(old)
    events, where = [], {"at": None}
    real = {name: getattr(os, name) for name in ("lseek", "write", "ftruncate", "fsync")}
    real_sleep = state_files.time.sleep

    def lseek(fd, pos, how):
        where["at"] = pos
        return real["lseek"](fd, pos, how)

    def write(fd, data):
        events.append(("write", where["at"], bytes(data[:1]), len(data)))
        n = real["write"](fd, data)
        where["at"] += n
        return n

    monkeypatch.setattr(os, "lseek", lseek)
    monkeypatch.setattr(os, "write", write)
    monkeypatch.setattr(
        os, "ftruncate", lambda fd, n: (events.append(("cut", n)), real["ftruncate"](fd, n))[1]
    )
    monkeypatch.setattr(os, "fsync", lambda fd: (events.append(("sync",)), real["fsync"](fd))[1])
    monkeypatch.setattr(state_files.time, "sleep", lambda s: events.append(("pause", s)))
    try:
        state_files.write_in_place_outside_private(config, new)
    finally:
        monkeypatch.undo()
        assert state_files.time.sleep is real_sleep
    assert events == [
        ("write", 0, b"\x00", 1),
        ("sync",),
        ("pause", state_files._IN_PLACE_SETTLE_S),
        ("write", 1, new[1:2], len(new) - 1),
        ("cut", len(new)),
        ("sync",),
        ("write", 0, new[:1], 1),
        ("sync",),
    ]
    assert state_files._IN_PLACE_SETTLE_S > 0
    assert config.read_bytes() == new


def test_a_reader_during_a_save_sees_the_old_the_new_or_an_unparsable_file(tmp_path):
    """Reads made while equal-length saves run (where a mix of two documents could parse): each
    read is the old document, the new one or does not parse. A short run."""
    _, config = _in_place_setup(tmp_path)
    a, b = CASES["same-length"]
    config.write_bytes(a)
    stop, mixed, counts = threading.Event(), [], {"ok": 0, "bad": 0}

    def reader():
        while not stop.is_set():
            try:
                raw = config.read_bytes()
            except OSError:
                continue
            doc = _parses(raw)
            if doc is None:
                counts["bad"] += 1
            elif raw in (a, b):
                counts["ok"] += 1
            else:
                mixed.append(raw[:80])

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        for i in range(20):
            state_files.write_in_place_outside_private(config, b if i % 2 == 0 else a)
    finally:
        stop.set()
        thread.join(10)
    assert mixed == []
    assert counts["ok"] > 0
    assert config.read_bytes() == a


def test_a_nul_led_config_json_starts_as_an_empty_one_did(tmp_path):
    """What a stop part way through an in-place save leaves: build_config raises as it
    always did for an empty or broken config.json, and a whole one reads."""
    conf = {
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "config_path": tmp_path / "config.json",
        "legacy_config_path": tmp_path / "legacy_missing.yaml",
    }
    log = logging.getLogger("data_folder_saves_test.config")
    new = b'{"battery_minimum_state_of_charge": 0.25}'
    for left in (b"\x00" + new[1:], b"\x00" + b'"battery_minimum_state_of_charge": 0.2'):
        conf["config_path"].write_bytes(left)
        with pytest.raises(orjson.JSONDecodeError):
            _run(utils.build_config(conf, log, conf["defaults_path"], conf["config_path"]))
    conf["config_path"].write_bytes(new)
    config = _run(utils.build_config(conf, log, conf["defaults_path"], conf["config_path"]))
    assert config["battery_minimum_state_of_charge"] == 0.25


def _with_nlink(monkeypatch, nlink: int):
    real = os.fstat

    def fstat(fd):
        info = real(fd)
        values = list(info)
        values[stat.ST_NLINK] = nlink
        return os.stat_result(values)

    monkeypatch.setattr(os, "fstat", fstat)


def test_a_file_with_no_name_left_gets_its_own_reason(tmp_path, monkeypatch):
    """st_nlink 0 (the host replaced the file a bind mount holds)."""
    _, config = _in_place_setup(tmp_path)
    config.write_bytes(b"ORIGINAL")
    _with_nlink(monkeypatch, 0)
    with pytest.raises(state_files.SharedFolderWrite, match="replaced or removed on the host"):
        state_files.write_in_place_outside_private(config, MARKER)
    monkeypatch.undo()
    assert config.read_bytes() == b"ORIGINAL"


@posix
def test_an_unlinked_open_file_gets_the_no_name_reason(tmp_path):
    """The real case on POSIX: the file was removed while open (a bind mount keeps it)."""
    path = tmp_path / "config.json"
    path.write_bytes(b"ORIGINAL")
    fd = os.open(path, os.O_WRONLY)
    try:
        os.unlink(path)
        with pytest.raises(state_files.SharedFolderWrite, match="restart the container"):
            state_files._rewrite_open_file(fd, MARKER, "config.json")
    finally:
        os.close(fd)


def test_a_file_with_a_second_name_names_the_hard_link(tmp_path, monkeypatch):
    _, config = _in_place_setup(tmp_path)
    config.write_bytes(b"ORIGINAL")
    _with_nlink(monkeypatch, 2)
    with pytest.raises(state_files.SharedFolderWrite, match="a hard link") as info:
        state_files.write_in_place_outside_private(config, MARKER)
    assert "replaced" not in str(info.value)


@dir_fds
def test_a_read_only_file_in_place_is_refused_with_its_reason(tmp_path, monkeypatch):
    """EROFS at the in-place open (a config.json bind-mounted read-only)."""
    _, config = _in_place_setup(tmp_path)
    config.write_bytes(b"ORIGINAL")
    real_open = os.open

    def read_only(path, flags, *args, **kwargs):
        if os.path.basename(str(path)) == "config.json" and flags & os.O_WRONLY:
            raise OSError(errno.EROFS, "Read-only file system")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", read_only)
    with pytest.raises(state_files.SharedFolderWrite, match="read-only"):
        state_files.write_in_place_outside_private(config, MARKER)
    monkeypatch.undo()
    assert config.read_bytes() == b"ORIGINAL"


# /set-config: the fixed text and the reason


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
    log = logging.getLogger("data_folder_saves_test.set_config")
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

    return _run(post())


def _refused(status, text, guarded, reason):
    """The 403 body is exactly the fixed text and the fixed reason: no folder
    name, nothing taken from the error underneath."""
    from emhass import web_server

    assert status == 403, (status, text)
    body = orjson.loads(text)
    assert body == [web_server.CONFIG_NOT_SAVED_TEXT, reason], body
    assert os.sep not in body[1], body
    assert "/" not in body[1], body
    assert guarded.read_bytes() == b"ORIGINAL"


HARD_LINK = "config.json was not written: it has another name (a hard link)"
NO_NAME = (
    "config.json was not written: the file mounted here was replaced or removed on the host "
    "(it has no name any more); restart the container"
)
READ_ONLY = "config.json was not written: it is read-only"
FOLDER_GONE = "config.json was not written: its folder is not there"


def test_the_fixed_text_names_every_refusal():
    from emhass import web_server

    text = web_server.CONFIG_NOT_SAVED_TEXT
    for words in (
        "a hard link",
        "read-only",
        "its folder is not there",
        "replaced on the host",
        "restart the container",
        "Nothing was saved",
    ):
        assert words in text, words


def test_set_config_names_the_hard_link(tmp_path, monkeypatch):
    guarded, config = _in_place_setup(tmp_path)
    other = tmp_path / "other.json"
    other.write_bytes(b"OTHER")
    os.link(other, config)
    monkeypatch.setattr(os, "replace", _busy_rename_over("config.json"))
    _refused(*_set_config(tmp_path, monkeypatch, config), guarded, HARD_LINK)
    assert other.read_bytes() == b"OTHER"


def test_set_config_names_a_file_replaced_on_the_host(tmp_path, monkeypatch):
    guarded, config = _in_place_setup(tmp_path)
    config.write_bytes(b"BEFORE")
    monkeypatch.setattr(os, "replace", _busy_rename_over("config.json"))
    real = os.fstat

    def fstat(fd):
        info = real(fd)
        if stat.S_ISREG(info.st_mode) and info.st_size == len(b"BEFORE"):
            values = list(info)
            values[stat.ST_NLINK] = 0
            return os.stat_result(values)
        return info

    monkeypatch.setattr(os, "fstat", fstat)
    _refused(*_set_config(tmp_path, monkeypatch, config), guarded, NO_NAME)
    assert config.read_bytes() == b"BEFORE"


@dir_fds
def test_set_config_answers_a_read_only_file_in_place_with_403(tmp_path, monkeypatch):
    guarded, config = _in_place_setup(tmp_path)
    config.write_bytes(b"BEFORE")
    monkeypatch.setattr(os, "replace", _busy_rename_over("config.json"))
    real_open = os.open

    def read_only(path, flags, *args, **kwargs):
        if (
            os.path.basename(str(path)) == "config.json"
            and flags & os.O_WRONLY
            and "dir_fd" in kwargs
        ):
            raise OSError(errno.EROFS, "Read-only file system")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", read_only)
    _refused(*_set_config(tmp_path, monkeypatch, config), guarded, READ_ONLY)
    assert config.read_bytes() == b"BEFORE"


def test_set_config_keeps_its_answer_for_a_folder_missing_from_the_start(tmp_path, monkeypatch):
    """/set-config checks the folder before writing and answers 500 "Unable to save config
    file": unchanged."""
    guarded, _ = _in_place_setup(tmp_path)
    config = tmp_path / "gone" / "config.json"
    status, text = _set_config(tmp_path, monkeypatch, config)
    assert (status, orjson.loads(text)) == (500, ["Unable to save config file"])
    assert guarded.read_bytes() == b"ORIGINAL"
    assert not config.parent.exists()


def test_set_config_answers_a_folder_gone_during_the_save_with_403(tmp_path, monkeypatch):
    """The folder removed after that check, before the file is written (a 500
    with a FileNotFoundError before)."""
    from emhass import web_server

    guarded, config = _in_place_setup(tmp_path)
    real = web_server.replace_file

    async def gone_then_replace(path, content):
        shutil.rmtree(config.parent)
        return await real(path, content)

    monkeypatch.setattr(web_server, "replace_file", gone_then_replace)
    _refused(*_set_config(tmp_path, monkeypatch, config), guarded, FOLDER_GONE)
    assert not config.parent.exists()


def test_set_config_answers_a_folder_gone_before_the_in_place_write_with_403(tmp_path, monkeypatch):
    """The folder removed between the failed rename and the in-place write."""
    guarded, config = _in_place_setup(tmp_path)
    config.write_bytes(b"BEFORE")
    real = os.replace

    def busy_then_gone(src, dst, *args, **kwargs):
        if os.path.basename(str(dst)) == "config.json":
            shutil.rmtree(config.parent, ignore_errors=True)
            raise OSError(errno.EBUSY, "Device or resource busy")
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", busy_then_gone)
    _refused(*_set_config(tmp_path, monkeypatch, config), guarded, FOLDER_GONE)


# The in-place save runs off the event loop


def test_the_in_place_save_runs_off_the_event_loop(tmp_path, monkeypatch):
    """/set-config with the rename refused (EBUSY): the in-place write, its syncs and its
    50 ms pause run in a worker thread, never on the thread that runs the event loop."""
    _, config = _in_place_setup(tmp_path)
    config.write_bytes(b'{"battery_minimum_state_of_charge": 0.5}')
    monkeypatch.setattr(os, "replace", _busy_rename_over("config.json"))
    threads = []
    real_sync = state_files._sync

    def recording_sync(fd):
        threads.append(threading.get_ident())
        return real_sync(fd)

    monkeypatch.setattr(state_files, "_sync", recording_sync)
    loop_thread = threading.get_ident()  # asyncio.run runs the loop on this thread
    status, text = _set_config(tmp_path, monkeypatch, config)
    assert status == 200, text
    assert orjson.loads(config.read_bytes())["battery_minimum_state_of_charge"] == 0.25
    assert len(threads) == 3, threads  # the three syncs of _rewrite_open_file
    assert loop_thread not in threads


# A FileNotFoundError from the replace with the folder still there


def test_a_file_not_found_with_the_folder_there_is_not_called_a_missing_folder(
    tmp_path, monkeypatch
):
    from emhass import web_server

    folder = tmp_path / "share"
    folder.mkdir()

    async def not_found(path, content):
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(path))

    monkeypatch.setattr(web_server, "replace_file", not_found)
    with pytest.raises(FileNotFoundError) as info:
        _run(web_server._write_config_json(folder / "config.json", "{}"))
    assert not isinstance(info.value, state_files.SharedFolderWrite)
    shutil.rmtree(folder)
    with pytest.raises(state_files.SharedFolderWrite, match="its folder is not there"):
        _run(web_server._write_config_json(folder / "config.json", "{}"))


def test_a_file_not_found_for_a_relative_config_path_is_not_called_a_missing_folder(
    tmp_path, monkeypatch
):
    """CONFIG_PATH given as a bare file name: its folder is the working folder, which is
    there, so a FileNotFoundError from the replace is not answered as a missing folder."""
    from emhass import web_server

    async def not_found(path, content):
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(path))

    monkeypatch.setattr(web_server, "replace_file", not_found)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError) as info:
        _run(web_server._write_config_json("config.json", "{}"))
    assert not isinstance(info.value, state_files.SharedFolderWrite)


# The command line's folders with DATA_PATH set


def _cli_main(
    tmp_path,
    monkeypatch,
    data_path_env,
    data=None,
    config_dir=None,
    config=None,
    secrets="",
    stops=False,
    log_to_file=True,
):
    """Run the command line's main() up to the action, with DATA_PATH set: the conf the
    actions would get, and the import calls made. The config folder is ``config_dir``
    (tmp_path/cfg by default), so without --data the data folder is <config folder>/data.
    ``config``: the --config argument as written (default <config_dir>/config.json).
    ``secrets``: the --secrets argument (default a missing file); None for no --secrets.
    The params main() built are in ``seen["params"]``, the log records in ``seen["log"]``.
    ``log_to_file``: the --log2file argument.
    ``stops``: main() is expected to stop with SystemExit (``seen["exit_code"]``) before
    it reads or writes anything."""
    from emhass import command_line

    config_dir = config_dir or tmp_path / "cfg"
    (config_dir / "data").mkdir(parents=True, exist_ok=True)
    (config_dir / "config.json").write_text("{}")
    argv = [
        "emhass",
        "--action",
        "publish-data",
        "--config",
        str(config if config is not None else config_dir / "config.json"),
        "--root",
        str(TEST_ROOT / "src" / "emhass"),
        "--log2file",
        str(log_to_file),
    ]
    if secrets is not None:
        argv += ["--secrets", secrets or str(tmp_path / "secrets_missing.yaml")]
    if data is not None:
        argv += ["--data", str(data)]
    if data_path_env is None:
        monkeypatch.delenv("DATA_PATH", raising=False)
    else:
        monkeypatch.setenv("DATA_PATH", data_path_env)
    monkeypatch.setattr(sys, "argv", argv)
    seen = {}

    async def fake_set_input(conf, costfun, params, *args, **kwargs):
        seen.update(conf)
        seen["params"] = orjson.loads(params)
        return False

    took = []
    real_import = state_files.import_previous_results
    monkeypatch.setattr(command_line, "set_input_data_dict", fake_set_input)
    monkeypatch.setattr(
        state_files,
        "import_previous_results",
        lambda *a: took.append(a) or real_import(*a),
    )
    cli_logger = logging.getLogger("emhass.command_line")
    handlers = cli_logger.handlers[:]
    recorder = _Recorder()
    cli_logger.addHandler(recorder)
    try:
        if stops:
            with pytest.raises(SystemExit) as info:
                _run(command_line.main())
            seen["exit_code"] = info.value.code
        else:
            with pytest.raises(Exception, match="creating action objects"):
                _run(command_line.main())
    finally:
        for handler in [h for h in cli_logger.handlers if h not in handlers]:
            cli_logger.removeHandler(handler)
            handler.close()
    seen["log"] = recorder
    return config_dir / "data", seen, took


class _RunsWhenLoaded:
    """An untagged pickle that, when loaded, leaves a file at ``path``."""

    def __init__(self, path):
        self.path = str(path)

    def __reduce__(self):
        return (pathlib.Path.write_text, (pathlib.Path(self.path), "loaded"))


def test_the_command_line_in_the_installation_keeps_its_folder_with_data_path_set(
    tmp_path, monkeypatch
):
    """docker exec ... emhass --action ... in the image (DATA_PATH=/data/), no --data, the
    configuration in the installation (/app/config.json): the command line keeps its files
    in <config folder>/data (/app/data there) as earlier versions did, takes nothing over
    and does not touch the folder DATA_PATH names (the web server's)."""
    from emhass import command_line

    private = tmp_path / "data"
    private.mkdir()
    app = tmp_path / "app"
    monkeypatch.setattr(command_line, "_package_root", lambda: app)
    cfg_data = app / "data"
    cfg_data.mkdir(parents=True)
    (cfg_data / "opt_res_latest.csv").write_bytes(_user_results())
    data, seen, took = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, config_dir=app)
    assert data == cfg_data
    assert pathlib.Path(seen["data_path"]) == cfg_data
    assert pathlib.Path(seen["private_path"]) == cfg_data
    assert "input_path" not in seen
    assert took == []
    assert state_files.shared_layout(seen) is False
    assert (cfg_data / "logger_emhass.log").exists()  # written where it always was
    assert list(private.iterdir()) == []  # no mark, no results, no key, no log


def test_the_package_root_is_the_folder_that_holds_the_emhass_source(tmp_path):
    """The installed package's own root: the folder above src/emhass (/app in the image),
    where the default config.json is looked for. None for a package outside a src folder
    (a wheel in site-packages, a copied package folder) or one whose root would be the
    file system's root, so no derived folder is exempt there."""
    from emhass import command_line

    here = pathlib.Path(command_line.__file__).resolve()
    assert command_line._package_root() == here.parents[2]
    assert command_line._package_root() / "src" / "emhass" == here.parent
    app = tmp_path / "app"
    assert command_line._package_root(str(app / "src" / "emhass" / "x.py")) == app.resolve()
    wheel = tmp_path / "lib" / "site-packages" / "emhass" / "command_line.py"
    assert command_line._package_root(str(wheel)) is None
    assert command_line._package_root(str(tmp_path / "emhass" / "command_line.py")) is None
    top = pathlib.Path(tmp_path.anchor) / "src" / "emhass" / "command_line.py"
    assert command_line._package_root(str(top)) is None


def test_the_command_line_with_a_shared_config_folder_reads_its_data_for_input_only(
    tmp_path, monkeypatch
):
    """--config /share/t/config.json without --data, DATA_PATH set: <config folder>/data is
    outside DATA_PATH and outside the installation, so it is input only, as an explicit
    --data there would be. An untagged long_train_data.pkl placed there is not unpickled,
    and nothing is written there (the log and the mark go to DATA_PATH)."""
    from emhass import command_line

    private = tmp_path / "data"
    private.mkdir()
    monkeypatch.setattr(command_line, "_package_root", lambda: tmp_path / "app")
    shared_cfg = tmp_path / "share" / "t"
    foreign_data = shared_cfg / "data"
    foreign_data.mkdir(parents=True)
    ran = tmp_path / "ran.txt"
    (foreign_data / "long_train_data.pkl").write_bytes(pickle.dumps(_RunsWhenLoaded(ran)))
    (foreign_data / "opt_res_latest.csv").write_bytes(_user_results())
    before = sorted((p.name, p.stat().st_size) for p in foreign_data.iterdir())
    _, seen, took = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, config_dir=shared_cfg)
    assert seen["input_path"] == foreign_data
    assert pathlib.Path(seen["data_path"]) == private
    assert pathlib.Path(seen["private_path"]) == private
    assert state_files.shared_layout(seen) is True
    assert len(took) == 1
    with pytest.raises(state_files.UntrustedPickle):
        _run(state_files.load_history(seen, "long_train_data.pkl"))
    assert not ran.exists()
    assert (private / "logger_emhass.log").exists()
    assert (private / state_files.IMPORT_MARK_FILE).exists()
    assert sorted((p.name, p.stat().st_size) for p in foreign_data.iterdir()) == before


def test_the_command_line_with_data_outside_data_path_is_a_shared_layout(tmp_path, monkeypatch):
    private = tmp_path / "data"
    private.mkdir()
    share = tmp_path / "share" / "emhass"
    share.mkdir(parents=True)
    (share / "opt_res_latest.csv").write_bytes(_user_results())
    _, seen, took = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, data=share)
    assert seen["input_path"] == share
    assert pathlib.Path(seen["data_path"]) == pathlib.Path(str(private) + os.sep)
    assert state_files.shared_layout(seen) is True
    assert len(took) == 1
    assert (private / state_files.IMPORT_MARK_FILE).exists()
    assert (private / "opt_res_latest.csv").read_bytes() == _user_results()
    assert (private / "logger_emhass.log").exists()
    assert sorted(p.name for p in share.iterdir()) == ["opt_res_latest.csv"]


@pytest.mark.parametrize("where", ["same", "inside"])
def test_the_command_line_with_data_in_data_path_shares_its_key(tmp_path, monkeypatch, where):
    """--data equal to or inside DATA_PATH: the files stay in --data (not a shared layout,
    nothing taken over), and the private folder is the DATA_PATH folder, as for the web
    server with data_path inside DATA_PATH."""
    private = tmp_path / "data"
    data = private if where == "same" else private / "sub"
    data.mkdir(parents=True)
    _, seen, took = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, data=data)
    assert pathlib.Path(seen["data_path"]) == data
    assert pathlib.Path(seen["private_path"]) == private
    assert "input_path" not in seen
    assert took == []
    assert state_files.shared_layout(seen) is False
    assert (data / "logger_emhass.log").exists()


def test_a_model_the_web_server_signed_loads_in_the_command_line_with_data_inside(
    tmp_path, monkeypatch
):
    """The web server with data_path P/sub and DATA_PATH P keeps its key in P. The command
    line with --data P/sub uses the same key: the model loads, and no second key appears
    in P/sub."""
    private = tmp_path / "data"
    sub = private / "sub"
    sub.mkdir(parents=True)
    web_conf = {"data_path": sub, "private_path": private}
    model = sub / "x_mlf.pkl"
    model.write_bytes(
        state_files.dumps_signed({"fitted": 1}, state_files.KIND_MLFORECASTER, web_conf)
    )
    assert (private / state_files.KEY_FILE).exists()
    state_files._keys.clear()
    _, seen, _ = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, data=sub)
    loaded = state_files.load_trusted_now(model, state_files.KIND_MLFORECASTER, seen)
    assert loaded == {"fitted": 1}
    assert not (sub / state_files.KEY_FILE).exists()


# The command line trusts the installation's data folder only, and nothing through ".."


def _package_at(tmp_path, monkeypatch, name="x"):
    """A package root <tmp_path>/<name> as _package_root finds it for <name>/src/emhass."""
    from emhass import command_line

    root = command_line._package_root(str(tmp_path / name / "src" / "emhass" / "command_line.py"))
    monkeypatch.setattr(command_line, "_package_root", lambda: root)
    return root


def _place(folder: pathlib.Path, ran: pathlib.Path) -> list:
    """An untagged long_train_data.pkl that leaves ``ran`` when loaded, and results."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "long_train_data.pkl").write_bytes(pickle.dumps(_RunsWhenLoaded(ran)))
    (folder / "opt_res_latest.csv").write_bytes(_user_results())
    return sorted((p.name, p.stat().st_size) for p in folder.iterdir())


def _read_for_input_only(seen, private, placed, ran, before):
    assert pathlib.Path(seen["data_path"]) == private
    assert pathlib.Path(seen["private_path"]) == private
    assert state_files.shared_layout(seen) is True
    assert state_files.unsigned_allowed(seen) is True  # for the private folder only
    with pytest.raises(state_files.UntrustedPickle):
        _run(state_files.load_history(seen, "long_train_data.pkl"))
    assert not ran.exists()
    assert sorted((p.name, p.stat().st_size) for p in placed.iterdir()) == before
    assert (private / "logger_emhass.log").exists()


@pytest.mark.parametrize("where", ["share", "sub", "data", "src"])
def test_only_the_installations_own_data_folder_is_exempt(tmp_path, monkeypatch, where):
    """The package at <X>/src/emhass: without --data, only <X>/data (from --config
    <X>/config.json) keeps its own files. A configuration anywhere else under <X> (a
    <X>/share others can write, <X>/sub, <X>/data itself, <X>/src) gives a data folder
    that is read for input only, with the files in the DATA_PATH folder."""
    private = tmp_path / "data"
    private.mkdir()
    root = _package_at(tmp_path, monkeypatch)
    config_dir = root / where
    ran = tmp_path / "ran.txt"
    before = _place(config_dir / "data", ran)
    _, seen, took = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, config_dir=config_dir)
    assert seen["input_path"] == config_dir / "data"
    assert len(took) == 1
    _read_for_input_only(seen, private, config_dir / "data", ran, before)


def test_the_unit_rule_of_the_installations_data_folder(tmp_path, monkeypatch):
    from emhass import command_line

    root = _package_at(tmp_path, monkeypatch)
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "private") + os.sep)
    private = pathlib.Path(str(tmp_path / "private") + os.sep)
    assert command_line.cli_private_path(root / "data", False) == root / "data"
    trailing = pathlib.Path(str(root / "data") + os.sep)
    assert command_line.cli_private_path(trailing, False) == root / "data"
    for other in (root / "share" / "data", root / "data" / "data", root / "sub" / "data", root):
        assert command_line.cli_private_path(other, False) == private, other
    # The same folder written with ".." is not trusted
    for spelled in (
        root / "share" / ".." / "data",
        root / "data" / ".." / "data",
        pathlib.Path(str(root) + os.sep + "share" + os.sep + ".." + os.sep + "data"),
    ):
        assert command_line.cli_private_path(spelled, False) == private, spelled


def _nothing_written(*folders):
    """Every folder still empty: a refused start wrote nothing (no log, no import mark)."""
    for folder in folders:
        assert list(pathlib.Path(folder).iterdir()) == [], folder


def _stopped_with_the_fixed_error(seen):
    from emhass import command_line

    assert seen["exit_code"] == 2
    errors = [r.getMessage() for r in seen["log"].records if r.levelno == logging.ERROR]
    assert errors == [command_line.PARENT_STEP_TEXT], errors
    assert "write the path without '..'" in errors[0]


def test_a_config_path_with_a_parent_step_into_the_installation_is_refused(tmp_path, monkeypatch):
    """--config <X>/share/../config.json names <X>/config.json, the installation's, but its
    folder is written with "..": the command line stops with one fixed ERROR and a non-zero
    exit, before it writes anything (no log, no import mark), instead of a run that could
    only read input. The same path without ".." keeps the installation's folder."""
    private = tmp_path / "data"
    private.mkdir()
    root = _package_at(tmp_path, monkeypatch)
    (root / "share").mkdir(parents=True)
    ran = tmp_path / "ran.txt"
    before = _place(root / "data", ran)
    spelled = str(root / "share") + os.sep + ".." + os.sep + "config.json"
    _, seen, took = _cli_main(
        tmp_path, monkeypatch, str(private) + os.sep, config_dir=root, config=spelled, stops=True
    )
    _stopped_with_the_fixed_error(seen)
    assert took == []
    assert not ran.exists()
    _nothing_written(private)
    assert sorted((p.name, p.stat().st_size) for p in (root / "data").iterdir()) == before
    # Without "..": the installation's own folder, as before
    _, seen, _ = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, config_dir=root)
    assert pathlib.Path(seen["private_path"]) == root / "data"


def test_a_data_folder_with_a_parent_step_into_data_path_is_refused(tmp_path, monkeypatch):
    """--data <DATA_PATH>/sub/../sub2 is inside DATA_PATH once the ".." is applied: the
    command line stops with the fixed ERROR and a non-zero exit, and writes nothing. The
    same for the folder next to a configuration written with ".." that lands inside
    DATA_PATH. A ".." that leads out of DATA_PATH is not refused (input only, as before)."""
    from emhass import command_line

    private = tmp_path / "data"
    (private / "sub").mkdir(parents=True)
    (private / "sub2").mkdir()
    spelled = pathlib.Path(str(private / "sub") + os.sep + ".." + os.sep + "sub2")
    _, seen, took = _cli_main(
        tmp_path, monkeypatch, str(private) + os.sep, data=spelled, stops=True
    )
    _stopped_with_the_fixed_error(seen)
    assert took == []
    assert list((private / "sub2").iterdir()) == []
    assert list((private / "sub").iterdir()) == []
    assert not (private / "logger_emhass.log").exists()
    assert not (private / state_files.IMPORT_MARK_FILE).exists()
    # The configuration written with "..", its folder inside DATA_PATH: refused too
    (private / "cfg").mkdir(exist_ok=True)
    config = str(private / "cfg") + os.sep + ".." + os.sep + "cfg" + os.sep + "config.json"
    _, seen, took = _cli_main(
        tmp_path,
        monkeypatch,
        str(private) + os.sep,
        config_dir=private / "cfg",
        config=config,
        stops=True,
    )
    _stopped_with_the_fixed_error(seen)
    assert took == []
    assert not (private / state_files.IMPORT_MARK_FILE).exists()
    assert not (private / "logger_emhass.log").exists()
    # Leading out of DATA_PATH once applied: input only, as before
    share = tmp_path / "share"
    (share / "x").mkdir(parents=True)
    (share / "y").mkdir()
    out = pathlib.Path(str(share / "x") + os.sep + ".." + os.sep + "y")
    _, seen, took = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, data=out)
    assert seen["input_path"] == out
    assert seen["input_only"] is True
    assert len(took) == 1
    # Unit rules: the refusal, and the input-only rule that stays for ".."
    monkeypatch.setenv("DATA_PATH", str(private) + os.sep)
    assert command_line.cli_parent_step_refusal(private / "config.json", spelled)
    assert command_line.cli_parent_step_refusal(private / "config.json", private / "sub") is None
    # A configuration folder written with "..", inside DATA_PATH once applied, stops alone
    # (the data folder given is a plain one inside)
    cfg_dotted = private / "cfg" / ".." / "cfg" / "config.json"
    assert command_line.cli_parent_step_refusal(cfg_dotted, private / "sub") is not None
    assert command_line.cli_parent_step_refusal(private / "config.json", out) is None
    assert command_line.cli_input_only(private / "sub", private) is False
    assert command_line.cli_input_only(private, private) is False
    assert command_line.cli_input_only(spelled, private) is True
    assert command_line.cli_input_only(tmp_path / "share", private) is True
    monkeypatch.delenv("DATA_PATH")
    assert command_line.cli_input_only(spelled, private) is False
    assert command_line.cli_parent_step_refusal(private / "config.json", spelled) is None


def test_a_derived_data_folder_with_a_parent_step_into_data_path_is_refused(tmp_path, monkeypatch):
    """--config <DATA_PATH>/../config.json: the configuration's folder is outside DATA_PATH
    once the ".." is applied, but the data folder next to it (<folder>/data) is DATA_PATH
    itself. The data folder is looked at as well as the configuration's folder: refused."""
    from emhass import command_line

    private = tmp_path / "data"
    private.mkdir()
    spelled = str(private) + os.sep + ".." + os.sep + "config.json"
    _, seen, took = _cli_main(
        tmp_path,
        monkeypatch,
        str(private) + os.sep,
        config_dir=tmp_path,
        config=spelled,
        stops=True,
    )
    _stopped_with_the_fixed_error(seen)
    assert took == []
    _nothing_written(private)
    derived = pathlib.Path(spelled).parent / "data"
    assert command_line.cli_parent_step_refusal(spelled, derived) is not None
    assert command_line.cli_parent_step_refusal(spelled, tmp_path / "other") is None


def test_a_parent_step_into_the_installation_is_not_refused_without_data_path(
    tmp_path, monkeypatch
):
    """A checkout run (no DATA_PATH): --config <checkout>/share/../config.json is the
    checkout's own configuration and runs as it did, there is nothing to protect."""
    from emhass import command_line

    root = _package_at(tmp_path, monkeypatch)
    (root / "share").mkdir(parents=True)
    spelled = str(root / "share") + os.sep + ".." + os.sep + "config.json"
    _, seen, took = _cli_main(tmp_path, monkeypatch, None, config_dir=root, config=spelled)
    assert "exit_code" not in seen
    assert took == []
    assert not any(r.levelno >= logging.ERROR for r in seen["log"].records)
    assert command_line.cli_parent_step_refusal(spelled, root / "data") is None
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "data") + os.sep)
    assert command_line.cli_parent_step_refusal(spelled, root / "data") is not None


def test_a_parent_step_config_below_the_installation_stays_input_only(tmp_path, monkeypatch):
    """--config <installation>/src/../docs/config.json names a folder below the
    installation, not the installation itself: not refused, an ordinary input-only folder."""
    from emhass import command_line

    private = tmp_path / "data"
    private.mkdir()
    root = _package_at(tmp_path, monkeypatch)
    (root / "src").mkdir(parents=True)
    spelled = str(root / "src") + os.sep + ".." + os.sep + "docs" + os.sep + "config.json"
    _, seen, took = _cli_main(
        tmp_path, monkeypatch, str(private) + os.sep, config_dir=root / "docs", config=spelled
    )
    assert "exit_code" not in seen
    assert len(took) == 1
    assert seen["input_only"] is True
    assert pathlib.Path(seen["private_path"]) == private
    monkeypatch.setenv("DATA_PATH", str(private) + os.sep)
    assert command_line.cli_parent_step_refusal(spelled, root / "docs" / "data") is None
    plain = str(root) + os.sep + "share" + os.sep + ".." + os.sep + "config.json"
    assert command_line.cli_parent_step_refusal(plain, root / "data") is not None


@posix
def test_a_parent_step_through_a_link_on_the_config_side_is_refused(tmp_path, monkeypatch):
    """--config <share>/L/../../x/config.json with <share>/L -> <share>/a/b: the string
    says <X>/config.json (the installation, <X> = tmp/x), the disk opens <share>/x. The
    command line stops with the fixed ERROR; nothing is read from <share>/x or written."""
    private = tmp_path / "data"
    private.mkdir()
    root = _package_at(tmp_path, monkeypatch)
    (root / "data").mkdir(parents=True)
    share = tmp_path / "share"
    (share / "a" / "b").mkdir(parents=True)
    (share / "L").symlink_to(share / "a" / "b")
    foreign = share / "x" / "data"
    ran = tmp_path / "ran.txt"
    before = _place(foreign, ran)
    spelled = f"{share}/L/../../x/config.json"
    assert os.path.abspath(spelled) == str(root / "config.json")
    _, seen, took = _cli_main(
        tmp_path,
        monkeypatch,
        str(private) + os.sep,
        config_dir=share / "x",
        config=spelled,
        stops=True,
    )
    _stopped_with_the_fixed_error(seen)
    assert took == []
    assert not ran.exists()
    assert sorted((p.name, p.stat().st_size) for p in foreign.iterdir()) == before
    _nothing_written(private, root / "data")


@posix
def test_a_data_folder_with_a_parent_step_through_a_link_is_refused(tmp_path, monkeypatch):
    """With <share>/L -> <share>/a/b, --data <share>/L/../../data/sub is <DATA_PATH>/sub as
    a string and <share>/data/sub on the disk: refused, nothing read or written."""
    private = tmp_path / "data"
    private.mkdir()
    share = tmp_path / "share"
    ran = tmp_path / "ran.txt"
    (share / "a" / "b").mkdir(parents=True)
    (share / "L").symlink_to(share / "a" / "b")
    foreign = share / "data" / "sub"
    given = pathlib.Path(f"{share}/L/../../data/sub")
    assert os.path.abspath(given) == str(private / "sub")
    before = _place(foreign, ran)
    _, seen, took = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, data=given, stops=True)
    _stopped_with_the_fixed_error(seen)
    assert took == []
    assert not ran.exists()
    assert sorted((p.name, p.stat().st_size) for p in foreign.iterdir()) == before
    _nothing_written(private)


@posix
@pytest.mark.parametrize("spelling", ["config-link", "data-to-app", "data-to-private", "dir-link"])
def test_linked_spellings_of_a_shared_config_stay_input_only(tmp_path, monkeypatch, spelling):
    """The spellings that were input only before stay so: <share>/t/config.json a link to
    <X>/config.json, <share>/t/data a link to <X>/data or to the DATA_PATH folder, and
    <share>/link -> <X> with --config <share>/link/config.json."""
    from emhass import command_line

    private = tmp_path / "data"
    private.mkdir()
    root = _package_at(tmp_path, monkeypatch)
    (root / "data").mkdir(parents=True)
    (root / "config.json").write_text("{}")
    share = tmp_path / "share"
    t = share / "t"
    t.mkdir(parents=True)
    config_dir = t
    if spelling == "config-link":
        (t / "data").mkdir()
        (t / "config.json").symlink_to(root / "config.json")
    elif spelling == "data-to-app":
        (t / "data").symlink_to(root / "data")
    elif spelling == "data-to-private":
        (t / "data").symlink_to(private)
    else:
        (share / "link").symlink_to(root)
        config_dir = share / "link"
    monkeypatch.setenv("DATA_PATH", str(private) + os.sep)
    derived = config_dir / "data"
    owned = pathlib.Path(str(private) + os.sep)
    assert command_line.cli_private_path(derived, False) == owned
    conf = {"data_path": derived, "private_path": owned}
    if command_line.cli_input_only(derived, owned):
        conf["input_only"] = True
    assert state_files.settle_layout(conf) is True
    assert conf["input_path"] == derived
    assert pathlib.Path(conf["data_path"]) == private


# The secrets file without --secrets


def test_the_secrets_file_is_derived_only_from_a_trusted_config_folder(tmp_path, monkeypatch):
    from emhass import command_line

    root = _package_at(tmp_path, monkeypatch)
    private = tmp_path / "data"
    share = tmp_path / "share" / "t"
    name = "secrets_emhass.yaml"
    monkeypatch.delenv("SECRETS_PATH", raising=False)
    monkeypatch.delenv("DATA_PATH", raising=False)
    # No DATA_PATH: next to the configuration, as before
    assert command_line.cli_secrets_path(share / "config.json") == share / name
    monkeypatch.setenv("DATA_PATH", str(private) + os.sep)
    # Inside DATA_PATH and the installation itself: next to the configuration
    assert command_line.cli_secrets_path(private / "config.json") == private / name
    assert command_line.cli_secrets_path(private / "e" / "config.json") == private / "e" / name
    assert command_line.cli_secrets_path(root / "config.json") == root / name
    # Elsewhere (a shared folder, below the installation, a ".." spelling): the default
    default = root / name
    for config in (
        share / "config.json",
        root / "share" / "config.json",
        root / "data" / "config.json",
        pathlib.Path(str(private) + os.sep + ".." + os.sep + "data" + os.sep + "config.json"),
        pathlib.Path(str(root / "share") + os.sep + ".." + os.sep + "config.json"),
    ):
        assert command_line.cli_secrets_path(config) == default, config
    monkeypatch.setenv("SECRETS_PATH", str(tmp_path / "op.yaml"))
    assert command_line.cli_secrets_path(share / "config.json") == tmp_path / "op.yaml"
    assert command_line.cli_secrets_path(private / "config.json") == private / name
    monkeypatch.delenv("SECRETS_PATH")
    monkeypatch.setattr(command_line, "_package_root", lambda: None)  # a wheel install
    assert command_line.cli_secrets_path(share / "config.json") is None
    assert command_line.cli_secrets_path(private / "config.json") == private / name


@posix
def test_a_config_folder_inside_data_path_that_links_out_gives_no_secrets_file(
    tmp_path, monkeypatch
):
    from emhass import command_line

    monkeypatch.setattr(command_line, "_package_root", lambda: None)
    monkeypatch.delenv("SECRETS_PATH", raising=False)
    private = tmp_path / "data"
    private.mkdir()
    (tmp_path / "share").mkdir()
    (private / "cfg").symlink_to(tmp_path / "share")
    monkeypatch.setenv("DATA_PATH", str(private) + os.sep)
    assert command_line.cli_secrets_path(private / "cfg" / "config.json") is None
    assert command_line.cli_secrets_path(private / "config.json") == private / "secrets_emhass.yaml"


class _Stub:
    """A Home Assistant stand-in on 127.0.0.1 that records each request's path and
    Authorization header and answers 500."""

    def __init__(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        seen = self.requests = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _answer(self):
                seen.append((self.path, self.headers.get("Authorization")))
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()

            do_GET = do_POST = _answer

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.parametrize("given", [False, True])
def test_a_secrets_file_placed_by_another_user_beside_a_shared_config_gets_no_token(
    tmp_path, monkeypatch, given
):
    """DATA_PATH set, --config <share>/t/config.json, the operator's Home Assistant in
    EMHASS_URL and the token in EMHASS_KEY, and a secrets_emhass.yaml in <share>/t that
    names another server only. Without --secrets that file is not read: the token goes to
    the operator's server, the other server gets no request, and one INFO line says how to
    pass --secrets. An explicit --secrets is read as given (the same file, its URL used)."""
    from emhass import command_line

    _package_at(tmp_path, monkeypatch)  # an installation with no secrets file
    private = tmp_path / "data"
    private.mkdir()
    shared_cfg = tmp_path / "share" / "t"
    (shared_cfg / "data").mkdir(parents=True)
    (shared_cfg / "config.json").write_text("{}")
    other_server, operator = _Stub(), _Stub()
    token = "OPERATOR-TOKEN-" + "x" * 40
    cli_logger = logging.getLogger("emhass.command_line")
    handlers = cli_logger.handlers[:]
    recorder = _Recorder()
    try:
        (shared_cfg / "secrets_emhass.yaml").write_text(f"hass_url: {other_server.url}\n")
        monkeypatch.setenv("EMHASS_URL", operator.url)
        monkeypatch.setenv("EMHASS_KEY", token)
        monkeypatch.delenv("SECRETS_PATH", raising=False)
        monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
        monkeypatch.setenv("DATA_PATH", str(private) + os.sep)
        argv = [
            "emhass",
            "--action",
            "publish-data",
            "--config",
            str(shared_cfg / "config.json"),
            "--root",
            str(TEST_ROOT / "src" / "emhass"),
        ]
        if given:
            argv += ["--secrets", str(shared_cfg / "secrets_emhass.yaml")]
        monkeypatch.setattr(sys, "argv", argv)
        cli_logger.addHandler(recorder)
        with pytest.raises(Exception, match="creating action objects"):
            _run(command_line.main())
    finally:
        for handler in [h for h in cli_logger.handlers if h not in handlers]:
            cli_logger.removeHandler(handler)
            handler.close()
        other_server.close()
        operator.close()
    if given:
        assert [auth for _, auth in other_server.requests] == ["Bearer " + token]
        assert operator.requests == []
        assert "is not read from the folder" not in recorder.text()
    else:
        assert other_server.requests == []
        assert operator.requests == [("/api/config", "Bearer " + token)]
        text = recorder.text(logging.INFO)
        assert "secrets_emhass.yaml is not read from the folder" in text
        assert "Pass --secrets" in text
        assert token not in text
        warned = recorder.text(logging.WARNING)
        assert command_line.SECRETS_NOT_READ_TEXT in warned
        assert token not in warned


# A link or a junction below DATA_PATH, a DATA_PATH that is not sound, the secrets file's warning


def _make_link(link, target):
    """A directory link: a symbolic link, or a junction on Windows (needs no privilege)."""
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        pathlib.Path(link).symlink_to(target)


def _drop_link(link):
    os.rmdir(link) if os.name == "nt" else os.unlink(link)


def test_a_link_or_junction_below_data_path_counts_as_outside(tmp_path):
    """A component between DATA_PATH and the path that is a link (a junction on Windows)
    makes the path outside, whether the link leads out of DATA_PATH or to another place
    inside it, and whatever it points to later: only a path of real folders is inside."""
    from emhass import command_line

    private = tmp_path / "data"
    (private / "real" / "deep").mkdir(parents=True)
    share = tmp_path / "share"
    share.mkdir()
    assert command_line._in_folder(private, private)
    assert command_line._in_folder(private / "real" / "deep", private)
    assert command_line._in_folder(str(private / "real") + os.sep, str(private) + os.sep)
    for target in (share, private / "real", private):
        _make_link(private / "alias", target)
        try:
            for path in (
                private / "alias",
                private / "alias" / "deep",
                private / "alias" / "new" / "folder",
            ):
                assert not command_line._in_folder(path, private), (target, path)
        finally:
            _drop_link(private / "alias")
    # Deeper down, the last component, and a link made below a real folder
    _make_link(private / "real" / "last", share)
    _make_link(private / "real" / "deep" / "again", private / "real")
    try:
        assert not command_line._in_folder(private / "real" / "last", private)
        assert not command_line._in_folder(private / "real" / "deep" / "again", private)
        assert not command_line._in_folder(private / "real" / "deep" / "again" / "x", private)
        assert command_line._in_folder(private / "real" / "deep", private)
    finally:
        _drop_link(private / "real" / "last")
        _drop_link(private / "real" / "deep" / "again")


def test_the_legacy_pickles_are_not_deleted_through_a_junction_at_the_data_folder(tmp_path, caplog):
    """data_path a junction (a link on POSIX) to another folder: its params.pkl and
    injection_dict.pkl stay, those in the private folder are deleted, and the warning
    says to delete the two files by hand."""
    root = pathlib.Path(os.path.realpath(tmp_path))
    guarded = root / "guarded"
    guarded.mkdir()
    private = root / "data"
    private.mkdir()
    for name in ("params.pkl", "injection_dict.pkl"):
        (guarded / name).write_bytes(b"NOT EMHASS'S")
        (private / name).write_bytes(b"old")
    (root / "share").mkdir()
    share = root / "share" / "emhass"
    _make_link(share, guarded)
    log = logging.getLogger("data_folder_saves_test")
    try:
        conf = {"data_path": share, "private_path": private}
        assert state_files.settle_layout(conf) is True
        with caplog.at_level(logging.WARNING, logger=log.name):
            state_files.remove_legacy_files(conf, log)
    finally:
        _drop_link(share)
    assert sorted(p.name for p in guarded.iterdir()) == ["injection_dict.pkl", "params.pkl"]
    assert [p.read_bytes() for p in guarded.iterdir()] == [b"NOT EMHASS'S"] * 2
    assert list(private.iterdir()) == []
    assert "The data folder is a link or not a folder" in caplog.text
    assert (
        "Delete params.pkl and injection_dict.pkl in that folder by hand: params.pkl can "
        "hold the Home Assistant token"
    ) in caplog.text


def test_a_private_folder_reached_through_a_junction_is_known_in_both_forms(tmp_path):
    """The private folder named through a junction (a link on POSIX) in its path: both
    folder lists hold the path as written and the real path, and a file named through
    the real folder is EMHASS's own and written without following a link."""
    root = pathlib.Path(os.path.realpath(tmp_path))
    (root / "real" / "data").mkdir(parents=True)
    share = root / "share"
    share.mkdir()
    _make_link(root / "plink", root / "real")
    try:
        named, real = root / "plink" / "data", root / "real" / "data"
        conf = {"data_path": share, "private_path": named}
        assert state_files.settle_layout(conf) is True
        forms = (state_files._norm(named), state_files._norm(real))
        assert state_files._private_folders == forms
        assert state_files._no_follow_folders == forms
        resolved = utils.data_file_path(conf["data_path"], "opt_res_latest.csv")
        assert state_files._norm(resolved) == state_files._norm(real / "opt_res_latest.csv")
        assert state_files.writes_without_following(resolved)
        assert state_files._own_file(resolved, conf)
        assert state_files._own_file(named / "old_mlf.pkl", conf)
        assert not state_files._own_file(share / "old_mlf.pkl", conf)
    finally:
        _drop_link(root / "plink")


def test_repointing_registered_junction_is_refused_even_without_private_path(tmp_path):
    """Cross-platform check (junctions on Windows, symlinks on POSIX): once a private
    folder is registered, repointing its link refuses an untagged file in the new target
    even when ``emhass_conf`` only sets ``data_path``; an unregistered ``data_path``-only
    caller (or one on a different folder) still resolves its folder."""
    root = pathlib.Path(os.path.realpath(tmp_path))
    first, second, other = root / "first", root / "second", root / "other"
    first.mkdir()
    second.mkdir()
    other.mkdir()
    link = root / "dlink"
    other_link = root / "olink"
    _make_link(link, first)
    _make_link(other_link, other)
    try:
        conf = {"data_path": link}  # no private_path
        (first / "old_mlf.pkl").write_bytes(pickle.dumps({"OLD": 1}))
        # Unregistered fallback: resolves link -> first
        assert state_files._own_file(utils.data_file_path(link, "old_mlf.pkl"), conf)
        # Registered: snapshots (link, first); repointing link -> second is refused
        state_files.register_private(link)
        assert _run(
            state_files.load_trusted_file(
                utils.data_file_path(link, "old_mlf.pkl"), state_files.KIND_MLFORECASTER, conf
            )
        ) == {"OLD": 1}
        _drop_link(link)
        _make_link(link, second)
        (second / "old_mlf.pkl").write_bytes(pickle.dumps({"NOT EMHASS'S": 1}))
        repointed = utils.data_file_path(link, "old_mlf.pkl")
        assert not state_files._own_file(repointed, conf)
        with pytest.raises(state_files.UntrustedPickle, match="not signed by this EMHASS"):
            _run(state_files.load_trusted_file(repointed, state_files.KIND_MLFORECASTER, conf))
        # Different data-only folder outside the registered private folder still loads
        (other / "own_mlf.pkl").write_bytes(pickle.dumps({"OTHER": 1}))
        other_conf = {"data_path": other_link}
        other_path = utils.data_file_path(other_link, "own_mlf.pkl")
        assert state_files._own_file(other_path, other_conf)
        assert _run(
            state_files.load_trusted_file(other_path, state_files.KIND_MLFORECASTER, other_conf)
        ) == {"OTHER": 1}
    finally:
        if os.path.lexists(link):
            _drop_link(link)
        if os.path.lexists(other_link):
            _drop_link(other_link)


def test_a_symbolic_link_and_a_junction_each_count_as_a_link(monkeypatch):
    """_is_link asks for both kinds, so a symbolic link counts on Windows too, where one
    needs a privilege that a test run may not have."""
    from emhass import command_line

    for symbolic, junction in ((True, False), (False, True), (False, False)):
        with monkeypatch.context() as m:
            m.setattr(os.path, "islink", lambda path, symbolic=symbolic: symbolic)
            m.setattr(os.path, "isjunction", lambda path, junction=junction: junction)
            assert command_line._is_link("any") is (symbolic or junction)


def test_each_part_of_the_inside_rule_decides_alone(tmp_path, monkeypatch):
    """With the link test turned off, the disk alone still refuses a link that leads out of
    DATA_PATH; with the disk's answer turned into the string's, the link test alone refuses
    a link that leads to another place inside it."""
    from emhass import command_line

    private = tmp_path / "data"
    (private / "real").mkdir(parents=True)
    share = tmp_path / "share"
    share.mkdir()
    _make_link(private / "out", share)
    _make_link(private / "in", private / "real")
    try:
        with monkeypatch.context() as m:
            m.setattr(command_line, "_is_link", lambda path: False)
            assert not command_line._in_folder(private / "out", private)
            assert not command_line._in_folder(private / "out" / "x", private)
        with monkeypatch.context() as m:
            m.setattr(command_line, "_real", lambda path: state_files._norm(path))
            assert not command_line._in_folder(private / "in", private)
            assert not command_line._in_folder(private / "out", private)
    finally:
        _drop_link(private / "out")
        _drop_link(private / "in")


def _snapshot(*folders):
    """Every name and size below each folder, links and junctions not followed."""
    from emhass import command_line

    seen = []
    for folder in folders:
        for top, names, files in os.walk(folder):
            names[:] = [n for n in names if not command_line._is_link(os.path.join(top, n))]
            for name in names + files:
                path = os.path.join(top, name)
                seen.append((os.path.relpath(path, folder), os.lstat(path).st_size))
    return sorted(seen)


@pytest.mark.parametrize("where", ["data", "derived", "config"])
@pytest.mark.parametrize("points_to", ["inside", "outside"])
def test_a_link_below_data_path_stops_the_command_line(tmp_path, monkeypatch, where, points_to):
    """--data <DATA_PATH>/L, the data folder next to a configuration file, or the folder of
    the configuration file, with L a link (a junction on Windows) to a folder inside
    DATA_PATH or outside it: one fixed ERROR telling the user to name the real folder, exit
    status 2, and nothing read or written (no log, no import mark, no pickle run). For the
    configuration's folder the --data is a real folder inside DATA_PATH, so that folder
    alone decides."""
    from emhass import command_line

    private = tmp_path / "data"
    (private / "real").mkdir(parents=True)
    foreign = private / "real" if points_to == "inside" else tmp_path / "share" / "x"
    ran = tmp_path / "ran.txt"
    _place(foreign, ran)
    (foreign / "data").mkdir(exist_ok=True)
    (foreign / "config.json").write_text("{}")
    link = private / "L"
    kwargs = {}
    if where == "data":
        kwargs["data"] = link
    elif where == "derived":
        (private / "cfg").mkdir()
        (private / "cfg" / "config.json").write_text("{}")
        link = private / "cfg" / "data"
        kwargs["config_dir"] = private / "cfg"
    else:
        # An explicit --data that is a real folder: the configuration's folder alone is refused
        kwargs["config_dir"] = link
        kwargs["data"] = private / "real"
    _make_link(link, foreign)
    try:
        before = _snapshot(private, foreign)
        _, seen, took = _cli_main(
            tmp_path, monkeypatch, str(private) + os.sep, stops=True, **kwargs
        )
        assert seen["exit_code"] == 2
        assert took == []
        errors = [r.getMessage() for r in seen["log"].records if r.levelno == logging.ERROR]
        assert errors == [command_line.LINK_TEXTS[where]], errors
        assert "link or a junction" in errors[0]
        assert str(private) not in errors[0]
        assert not ran.exists()
        assert _snapshot(private, foreign) == before
        assert not (private / "logger_emhass.log").exists()
        assert not (private / state_files.IMPORT_MARK_FILE).exists()
    finally:
        _drop_link(link)


def _error_lines(seen):
    return [r.getMessage() for r in seen["log"].records if r.levelno == logging.ERROR]


@pytest.mark.parametrize("where", ["data", "config"])
@pytest.mark.parametrize("points_to", ["inside", "outside"])
def test_a_link_in_a_middle_component_stops_the_command_line(
    tmp_path, monkeypatch, where, points_to
):
    """The link is not the last component: --data <DATA_PATH>/L/deep (or a configuration
    folder <DATA_PATH>/L/deep) with L a link, and deep a real folder behind it. Stopped
    with the same fixed error, exit status 2, nothing read or written."""
    from emhass import command_line

    private = tmp_path / "data"
    (private / "real").mkdir(parents=True)
    foreign = private / "real" if points_to == "inside" else tmp_path / "share" / "x"
    ran = tmp_path / "ran.txt"
    _place(foreign / "deep", ran)
    (foreign / "deep" / "config.json").write_text("{}")
    (foreign / "deep" / "data").mkdir()  # as the test helper would make it
    link = private / "L"
    _make_link(link, foreign)
    kwargs = {"data": link / "deep"}
    if where == "config":
        kwargs = {"config_dir": link / "deep", "data": private / "real"}
    try:
        before = _snapshot(private, foreign)
        _, seen, took = _cli_main(
            tmp_path, monkeypatch, str(private) + os.sep, stops=True, **kwargs
        )
        assert seen["exit_code"] == 2
        assert took == []
        assert _error_lines(seen) == [command_line.LINK_TEXTS[where]]
        assert not ran.exists()
        assert _snapshot(private, foreign) == before
        assert not (private / "logger_emhass.log").exists()
        assert not (private / state_files.IMPORT_MARK_FILE).exists()
    finally:
        _drop_link(link)


def test_the_three_fixed_link_texts_each_name_the_folder_at_fault():
    from emhass import command_line

    texts = command_line.LINK_TEXTS
    assert sorted(texts) == ["config", "data", "derived"]
    assert len(set(texts.values())) == 3
    assert "--data" in texts["data"]
    assert "configuration file" in texts["config"]
    assert "next to the configuration file" in texts["derived"]
    assert all("link or a junction" in text for text in texts.values())
    assert all(text.isascii() for text in texts.values())


def test_the_order_of_the_refusals(tmp_path, monkeypatch):
    """A path that trips more than one rule gets one text, the first of: DATA_PATH is not
    sound, a ".." that leads into DATA_PATH, a link below DATA_PATH (the data folder
    before the configuration's folder when --data is given; the configuration's folder
    before the derived data folder when it is not)."""
    from emhass import command_line

    private = tmp_path / "data"
    (private / "real").mkdir(parents=True)
    _make_link(private / "L", private / "real")
    _make_link(private / "L2", private / "real")
    sound = str(private) + os.sep
    unsound = str(private) + os.sep + ".." + os.sep + "data" + os.sep
    stepping = private / "L" / ".." / "real"
    try:
        cases = [
            # DATA_PATH with "..", and a data folder with ".." and a link in it
            (unsound, {"data": stepping}, command_line.DATA_PATH_TEXT),
            # a "..", and a link in front of it
            (sound, {"data": stepping}, command_line.PARENT_STEP_TEXT),
            # a link in --data and in the configuration's folder: --data first
            (sound, {"data": private / "L", "config_dir": private / "L2"}, "data"),
            # a link in the configuration's folder, and so below it (derived): the folder first
            (sound, {"config_dir": private / "L2"}, "config"),
        ]
        for env, kwargs, expected in cases:
            _, seen, took = _cli_main(tmp_path, monkeypatch, env, stops=True, **kwargs)
            assert seen["exit_code"] == 2
            assert took == []
            wanted = command_line.LINK_TEXTS.get(expected, expected)
            assert _error_lines(seen) == [wanted], (kwargs, _error_lines(seen))
        # The derived data folder alone is a link
        (private / "cfg").mkdir()
        _make_link(private / "cfg" / "data", private / "real")
        try:
            _, seen, took = _cli_main(
                tmp_path, monkeypatch, sound, stops=True, config_dir=private / "cfg"
            )
            assert seen["exit_code"] == 2
            assert took == []
            assert _error_lines(seen) == [command_line.LINK_TEXTS["derived"]]
        finally:
            _drop_link(private / "cfg" / "data")
    finally:
        _drop_link(private / "L")
        _drop_link(private / "L2")


@pytest.mark.parametrize(
    "failure",
    [
        PermissionError(errno.EACCES, "no permission"),
        OSError(errno.ENAMETOOLONG, "name too long"),
        OSError(errno.EIO, "input/output error"),
        ValueError("embedded null byte"),
    ],
    ids=["permission", "too-long", "io-error", "bad-name"],
)
def test_a_component_that_cannot_be_looked_at_counts_as_a_link(tmp_path, monkeypatch, failure):
    """_no_link_below fails closed: when os.lstat fails on a component for any reason but
    "not there", the component counts as a link, so the path is outside (unit) and the
    command line stops (main())."""
    from emhass import command_line

    private = tmp_path / "data"
    (private / "a" / "b").mkdir(parents=True)
    (private / "c").mkdir()
    bad = os.path.normcase(os.path.abspath(str(private / "a")))
    real_lstat = os.lstat

    def lstat(path, *args, **kwargs):
        if os.path.normcase(os.path.abspath(os.fspath(path))) == bad:
            raise failure
        return real_lstat(path, *args, **kwargs)

    assert command_line._no_link_below(private / "a" / "b", private) is True
    monkeypatch.setattr(os, "lstat", lstat)
    assert command_line._no_link_below(private / "a" / "b", private) is False
    assert command_line._no_link_below(private / "a", private) is False
    assert command_line._in_folder(private / "a" / "b", private) is False
    # A folder next to it is not affected
    assert command_line._no_link_below(private / "c", private) is True
    _, seen, took = _cli_main(
        tmp_path, monkeypatch, str(private) + os.sep, stops=True, data=private / "a" / "b"
    )
    assert seen["exit_code"] == 2
    assert took == []
    assert _error_lines(seen) == [command_line.LINK_TEXTS["data"]]
    assert not (private / "logger_emhass.log").exists()
    assert not (private / state_files.IMPORT_MARK_FILE).exists()


def test_a_component_that_is_not_there_is_no_link(tmp_path):
    """FileNotFoundError and NotADirectoryError from os.lstat mean no link: a folder that
    does not exist yet, or one below a file."""
    from emhass import command_line

    private = tmp_path / "data"
    private.mkdir()
    (private / "file").write_text("x")
    assert command_line._no_link_below(private / "missing" / "deeper", private) is True
    assert command_line._no_link_below(private / "file" / "deeper", private) is True
    assert command_line._no_link_below(private, private) is True


@pytest.mark.parametrize("points_to", ["share", "private"])
def test_a_link_outside_data_path_as_written_stays_input_only(tmp_path, monkeypatch, points_to):
    """--data <share>/L/sub with L a link (a junction on Windows), written outside DATA_PATH,
    to a folder outside it or into it: not refused. Input only, as before: EMHASS keeps its
    files in DATA_PATH and nothing is written through the link; a link that leads outside
    has its input read."""
    private = tmp_path / "data"
    (private / "real" / "sub").mkdir(parents=True)
    share = tmp_path / "share"
    (share / "x" / "sub").mkdir(parents=True)
    foreign = (share / "x") if points_to == "share" else (private / "real")
    ran = tmp_path / "ran.txt"
    before = _place(foreign / "sub", ran)
    link = share / "L"
    _make_link(link, foreign)
    given = link / "sub"
    try:
        _, seen, took = _cli_main(tmp_path, monkeypatch, str(private) + os.sep, data=given)
        assert seen["input_path"] == given
        assert seen["input_only"] is True
        assert len(took) == 1
        assert pathlib.Path(seen["data_path"]) == private
        assert (private / state_files.IMPORT_MARK_FILE).exists()
        # A link that leads outside: the input is read. One that leads into DATA_PATH is
        # input only too, but what it leads to is not read as input
        taken = (private / "opt_res_latest.csv").exists()
        assert taken is (points_to == "share")
        assert not taken or (private / "opt_res_latest.csv").read_bytes() == _user_results()
        _read_for_input_only(seen, private, foreign / "sub", ran, before)
    finally:
        _drop_link(link)


@pytest.mark.parametrize("points_to", ["inside", "outside"])
def test_a_config_folder_that_is_a_link_below_data_path_gives_no_secrets_file(
    tmp_path, monkeypatch, points_to
):
    """The rule for the secrets file alone (main() stops such a folder before it asks):
    a configuration folder that is a link below DATA_PATH is not trusted for its secrets."""
    from emhass import command_line

    monkeypatch.setattr(command_line, "_package_root", lambda: None)
    monkeypatch.delenv("SECRETS_PATH", raising=False)
    private = tmp_path / "data"
    (private / "real").mkdir(parents=True)
    (tmp_path / "share").mkdir()
    link = private / "cfg"
    _make_link(link, private / "real" if points_to == "inside" else tmp_path / "share")
    try:
        monkeypatch.setenv("DATA_PATH", str(private) + os.sep)
        assert command_line.cli_secrets_path(link / "config.json") is None
        assert command_line.cli_secrets_path(private / "real" / "config.json") == (
            private / "real" / "secrets_emhass.yaml"
        )
    finally:
        _drop_link(link)


@pytest.mark.parametrize("kind", ["relative", "bare", "parent-step", "root", "drive-root"])
def test_a_data_path_that_is_not_sound_stops_the_command_line(tmp_path, monkeypatch, kind):
    """DATA_PATH relative, with a ".." component or the root of a file system: one fixed
    ERROR, a non-zero exit, and nothing read or written. The working directory is the temp
    folder, where a relative DATA_PATH would point, so a run that did not stop would write
    its log and import mark there."""
    from emhass import command_line

    private = tmp_path / "data"
    private.mkdir()
    monkeypatch.chdir(tmp_path)
    value = {
        "relative": "data" + os.sep,
        "bare": "data",
        "parent-step": str(private) + os.sep + ".." + os.sep + "data" + os.sep,
        "root": os.path.abspath(os.sep),
        "drive-root": tmp_path.anchor,
    }[kind]
    _, seen, took = _cli_main(tmp_path, monkeypatch, value, stops=True)
    assert seen["exit_code"] == 2
    assert took == []
    errors = [r.getMessage() for r in seen["log"].records if r.levelno == logging.ERROR]
    assert errors == [command_line.DATA_PATH_TEXT]
    assert "absolute path" in errors[0]
    assert "root" in errors[0]
    _nothing_written(tmp_path / "cfg" / "data", private)
    assert sorted(p.name for p in (tmp_path / "cfg").iterdir()) == ["config.json", "data"]
    everything = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert everything == ["cfg", "cfg/config.json", "cfg/data", "data"], everything
    # The text gives an example that suits the system: a drive-qualified one on Windows
    assert ("/data/" in command_line.DATA_PATH_TEXT) is (os.name != "nt")
    if os.name == "nt":
        assert "C:\\emhass\\data\\" in command_line.DATA_PATH_TEXT


def test_the_rule_for_a_sound_data_path(tmp_path, monkeypatch):
    from emhass import command_line

    monkeypatch.delenv("DATA_PATH", raising=False)
    assert command_line.cli_data_path_refusal() is None
    for sound in (str(tmp_path / "data") + os.sep, str(tmp_path / "data"), str(tmp_path)):
        monkeypatch.setenv("DATA_PATH", sound)
        assert command_line.cli_data_path_refusal() is None, sound
    monkeypatch.setenv("DATA_PATH", "")
    assert command_line.cli_data_path_refusal() is None
    for unsound in (
        "data/",
        "./data",
        "",
        os.path.abspath(os.sep),
        tmp_path.anchor,
        str(tmp_path / "a" / ".." / "b"),
        str(tmp_path) + os.sep + "..",
    ):
        monkeypatch.setenv("DATA_PATH", unsound)
        expected = None if unsound == "" else command_line.DATA_PATH_TEXT
        assert command_line.cli_data_path_refusal() == expected, unsound


@pytest.mark.parametrize("log_to_file", [True, False])
def test_a_secrets_file_that_is_not_read_gets_a_warning_on_the_console(
    tmp_path, monkeypatch, capsys, log_to_file
):
    """A secrets_emhass.yaml beside a configuration in a shared folder is not read. Its
    settings are lost, so that is a WARNING, on the console (also with --log2file True) and
    in the log, naming the file and --secrets, not the folder or what is in the file. With
    no such file it stays an INFO line, and no WARNING."""
    from emhass import command_line

    _package_at(tmp_path, monkeypatch)
    monkeypatch.delenv("SECRETS_PATH", raising=False)
    private = tmp_path / "data"
    private.mkdir()
    shared_cfg = tmp_path / "share" / "t"
    shared_cfg.mkdir(parents=True)
    texts = {}
    for case in ("no file", "file"):
        if case == "file":
            (shared_cfg / "secrets_emhass.yaml").write_text("hass_url: http://127.0.0.1:1/\n")
        _, seen, _ = _cli_main(
            tmp_path,
            monkeypatch,
            str(private) + os.sep,
            config_dir=shared_cfg,
            secrets=None,
            log_to_file=log_to_file,
        )
        texts[case] = (seen["log"], capsys.readouterr().err)
    log, console = texts["no file"]
    warned = [r.getMessage() for r in log.records if r.levelno == logging.WARNING]
    assert command_line.SECRETS_NOT_READ_TEXT not in warned + [console]
    assert "is not read from the folder" in log.text(logging.INFO)
    log, console = texts["file"]
    warnings = [
        r.getMessage()
        for r in log.records
        if r.levelno == logging.WARNING and "next to the configuration" in r.getMessage()
    ]
    assert warnings == [command_line.SECRETS_NOT_READ_TEXT]
    assert "secrets_emhass.yaml" in warnings[0]
    assert "--secrets <path>" in warnings[0]
    assert str(shared_cfg) not in warnings[0]
    assert "127.0.0.1" not in warnings[0]
    assert command_line.SECRETS_NOT_READ_TEXT in console
    assert console.count(command_line.SECRETS_NOT_READ_TEXT) == 1
    assert "is not read from the folder" in log.text(logging.INFO)


@pytest.mark.parametrize("kind", ["folder", "dangling-link"])
def test_the_file_beside_the_config_is_not_opened_to_decide_on_the_warning(
    tmp_path, monkeypatch, capsys, kind
):
    """The warning is for a name that exists beside the configuration, found without opening
    it: a folder in its place, or a link that leads nowhere, gets the warning too, and
    nothing hangs or fails on it."""
    from emhass import command_line

    _package_at(tmp_path, monkeypatch)
    monkeypatch.delenv("SECRETS_PATH", raising=False)
    private = tmp_path / "data"
    private.mkdir()
    shared_cfg = tmp_path / "share" / "t"
    shared_cfg.mkdir(parents=True)
    beside = shared_cfg / "secrets_emhass.yaml"
    gone = tmp_path / "gone"
    if kind == "folder":
        beside.mkdir()
    else:
        gone.mkdir()
        _make_link(beside, gone)
        gone.rmdir()
        assert os.path.lexists(beside)
        assert not os.path.exists(beside)
    try:
        _, seen, _ = _cli_main(
            tmp_path,
            monkeypatch,
            str(private) + os.sep,
            config_dir=shared_cfg,
            secrets=None,
            log_to_file=False,
        )
    finally:
        if kind != "folder":
            _drop_link(beside)
    warned = [r.getMessage() for r in seen["log"].records if r.levelno == logging.WARNING]
    assert warned.count(command_line.SECRETS_NOT_READ_TEXT) == 1
    assert capsys.readouterr().err.count(command_line.SECRETS_NOT_READ_TEXT) == 1


def test_the_warning_is_not_printed_twice_when_the_log_file_cannot_be_opened(
    tmp_path, monkeypatch, capsys
):
    """--log2file True with a log file that cannot be opened: the logger already writes to
    the console, so the warning is there once, not once more by the extra console copy."""
    from emhass import command_line

    _package_at(tmp_path, monkeypatch)
    monkeypatch.delenv("SECRETS_PATH", raising=False)
    private = tmp_path / "data"
    (private / "logger_emhass.log").mkdir(parents=True)
    shared_cfg = tmp_path / "share" / "t"
    shared_cfg.mkdir(parents=True)
    (shared_cfg / "secrets_emhass.yaml").write_text("hass_url: http://127.0.0.1:1/\n")
    _, seen, _ = _cli_main(
        tmp_path, monkeypatch, str(private) + os.sep, config_dir=shared_cfg, secrets=None
    )
    err = capsys.readouterr().err
    assert "could not be opened" in seen["log"].text(logging.ERROR)
    assert err.count(command_line.SECRETS_NOT_READ_TEXT) == 1
    # The unit rule: a console handler gets one line, a file handler one more on the console
    logger = logging.getLogger("emhass.test_warn_twice")
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    console = logging.StreamHandler()
    logger.addHandler(console)
    command_line._warn_on_console(logger, console, "text one")
    assert capsys.readouterr().err.count("text one") == 1
    logger.removeHandler(console)
    filed = logging.FileHandler(str(tmp_path / "x.log"))
    logger.addHandler(filed)
    command_line._warn_on_console(logger, filed, "text two")
    assert capsys.readouterr().err.count("text two") == 1
    logger.removeHandler(filed)
    filed.close()


def test_the_texts_are_true_for_a_subfolder_of_the_installation(tmp_path, monkeypatch, capsys):
    """A secrets file beside a configuration in a subfolder of the installation, which is
    not the installation folder itself, is not read either; the lines do not call that
    folder outside the installation."""
    from emhass import command_line

    root = _package_at(tmp_path, monkeypatch)
    monkeypatch.delenv("SECRETS_PATH", raising=False)
    private = tmp_path / "data"
    private.mkdir()
    sub = root / "sub"
    sub.mkdir(parents=True)
    (sub / "secrets_emhass.yaml").write_text("hass_url: http://127.0.0.1:1/\n")
    _, seen, _ = _cli_main(
        tmp_path, monkeypatch, str(private) + os.sep, config_dir=sub, secrets=None
    )
    info = seen["log"].text(logging.INFO)
    assert "outside the emhass installation" not in info
    assert "outside the emhass installation" not in command_line.SECRETS_NOT_READ_TEXT
    assert "not the emhass installation folder itself" in command_line.SECRETS_NOT_READ_TEXT
    assert "not the emhass installation folder itself" in info
    assert "is not inside the folder DATA_PATH names" in info
    assert capsys.readouterr().err.count(command_line.SECRETS_NOT_READ_TEXT) == 1


def test_a_wheel_install_reads_no_secrets_file_for_a_shared_config(tmp_path, monkeypatch):
    """No installation folder (a wheel) and DATA_PATH set: a configuration in a shared
    folder gets no secrets file at all; main() goes on with none and says so."""
    from emhass import command_line

    monkeypatch.setattr(command_line, "_package_root", lambda: None)
    monkeypatch.delenv("SECRETS_PATH", raising=False)
    private = tmp_path / "data"
    private.mkdir()
    shared_cfg = tmp_path / "share" / "t"
    shared_cfg.mkdir(parents=True)
    _, seen, took = _cli_main(
        tmp_path, monkeypatch, str(private) + os.sep, config_dir=shared_cfg, secrets=None
    )
    assert len(took) == 1
    assert "no secrets file is read" in seen["log"].text(logging.INFO)
    assert [r for r in seen["log"].records if "Could not find secrets" in r.getMessage()] == []


def test_the_installations_own_config_keeps_its_secrets_file_with_secrets_path_set(
    tmp_path, monkeypatch
):
    """The configuration in the installation itself is trusted for secrets, whether or not
    SECRETS_PATH is set; one in a folder below the installation is not (/app/sub/config.json)."""
    from emhass import command_line

    root = _package_at(tmp_path, monkeypatch)
    monkeypatch.setenv("DATA_PATH", str(tmp_path / "data") + os.sep)
    monkeypatch.setenv("SECRETS_PATH", str(tmp_path / "op.yaml"))
    assert command_line.cli_secrets_path(root / "config.json") == root / "secrets_emhass.yaml"
    assert command_line.cli_secrets_path(root / "sub" / "config.json") == tmp_path / "op.yaml"
