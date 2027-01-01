"""A shared data folder: config.json written in place, the limits of the one-time
take-over, and checks the earlier tests left open.

- A config.json that cannot be replaced whole (a file bind-mounted on its own, where
  renaming over it fails with EBUSY) is written in place: a link there is refused and
  never followed, so a link flipped after any check cannot land the save in the private
  folder; /set-config answers that refusal with a fixed text.
- The one-time take-over of the latest results (state_files.import_previous_results)
  checks the CSV header before pandas parses anything, makes its mark before reading,
  caps the results CSV at 8 MiB, refuses a run record stamped in the future and a table
  that is not a results table, and writes what it takes over owner only.
- The entities publish-data reads, the lines that decide an action's status, the
  Windows input check and an import on a conf that was never settled.

The tests marked POSIX need links, modes and folder descriptors; they also run in a
Linux container. Foreign files hold harmless markers.
"""

import asyncio
import errno
import logging
import os
import pathlib
import shutil
import stat
import time
from datetime import UTC, datetime, timedelta

import meteorjson as orjson
import pandas as pd
import pytest

from emhass import state_files, utils

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]
posix = pytest.mark.skipif(os.name == "nt", reason="POSIX links, modes and folder descriptors")
dir_fds = pytest.mark.skipif(not state_files._DIR_FDS, reason="folder descriptors (POSIX)")
MARKER = "CHECKS-FILE-MARKER"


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
    log = logging.getLogger("data_folder_checks_test.recorded")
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


# config.json written in place


def _in_place_setup(tmp_path):
    """A private folder (registered) with params.json, a regular file outside it standing
    for a file bind-mounted on its own, and the path of config.json in a shared folder."""
    private = tmp_path / "data"
    private.mkdir()
    guarded = private / "params.json"
    guarded.write_text("ORIGINAL")
    state_files.register_private(str(private) + os.sep)
    mounted = tmp_path / "mnt" / "single.txt"
    mounted.parent.mkdir()
    mounted.write_text("MOUNTED")
    share = tmp_path / "share"
    share.mkdir()
    return guarded, mounted, share / "config.json"


def _busy_rename_over(name: str):
    """os.replace that fails with EBUSY when it renames over ``name``, as renaming over
    a mount point does."""
    real = os.replace

    def replace(src, dst, *args, **kwargs):
        if os.path.basename(str(dst)) == name:
            raise OSError(errno.EBUSY, "Device or resource busy")
        return real(src, dst, *args, **kwargs)

    return replace


def test_a_config_json_that_cannot_be_renamed_over_is_written_in_place(tmp_path, monkeypatch):
    """The fallback still does its job: a regular file that cannot be replaced is
    rewritten in place (same file), shorter content truncates it."""
    from emhass import web_server

    _, _, config = _in_place_setup(tmp_path)
    config.write_text('{"old": "a much longer configuration than the new one"}')
    before = os.stat(config)
    monkeypatch.setattr(os, "replace", _busy_rename_over("config.json"))
    _run(web_server._write_config_json(config, '{"new": 1}'))
    assert config.read_text() == '{"new": 1}'
    if os.name == "posix":
        assert os.stat(config).st_ino == before.st_ino


@posix
def test_a_link_at_config_json_is_never_written_through_in_place(tmp_path, monkeypatch):
    """config.json a link to a file that cannot be renamed over (a file bind-mounted on
    its own): the rename fails with EBUSY and the in-place write refuses the link
    instead of following it."""
    from emhass import web_server

    guarded, mounted, config = _in_place_setup(tmp_path)
    config.symlink_to(mounted)
    monkeypatch.setattr(os, "replace", _busy_rename_over("single.txt"))
    with pytest.raises(state_files.SharedFolderWrite):
        _run(web_server._write_config_json(config, '{"' + MARKER + '": 1}'))
    assert mounted.read_text() == "MOUNTED"
    assert guarded.read_text() == "ORIGINAL"


@posix
def test_a_link_flipped_into_the_private_folder_after_the_check_is_not_followed(
    tmp_path, monkeypatch
):
    """A link swapped in during the save, made deterministic: config.json links to a file that
    cannot be renamed over; right after a check of where the link points, it is
    flipped to params.json in the private folder. The save never lands there."""
    from emhass import web_server

    guarded, mounted, config = _in_place_setup(tmp_path)
    config.symlink_to(mounted)
    monkeypatch.setattr(os, "replace", _busy_rename_over("single.txt"))
    real_check = state_files.check_link_target
    calls = {"n": 0}

    def check_then_flip(path, target):
        real_check(path, target)
        calls["n"] += 1
        if calls["n"] == 2:  # the in-place write's own check, if it makes one
            os.unlink(config)
            os.symlink(guarded, config)

    monkeypatch.setattr(state_files, "check_link_target", check_then_flip)
    with pytest.raises(state_files.SharedFolderWrite):
        _run(web_server._write_config_json(config, '{"' + MARKER + '": 2}'))
    assert guarded.read_text() == "ORIGINAL"
    assert mounted.read_text() == "MOUNTED"


@dir_fds
def test_the_in_place_write_never_writes_in_the_private_folder(tmp_path):
    """The folder is opened without following a link in its place and compared with the
    private folder, from the descriptor: the private folder itself, a link to it, and a
    folder reached through an ancestor link to it are refused."""
    guarded, _, _ = _in_place_setup(tmp_path)
    private = guarded.parent
    share = tmp_path / "share"
    (share / "sub").symlink_to(private)
    (share / "up").symlink_to(tmp_path)
    payload = MARKER.encode()
    for path in (guarded, share / "sub" / "params.json", share / "up" / "data" / "params.json"):
        with pytest.raises(state_files.SharedFolderWrite):
            state_files.write_in_place_outside_private(path, payload)
        assert guarded.read_text() == "ORIGINAL"


@posix
def test_the_in_place_write_refuses_what_is_not_a_regular_file(tmp_path):
    _, _, config = _in_place_setup(tmp_path)
    payload = MARKER.encode()
    os.mkfifo(config)
    with pytest.raises(OSError):  # a FIFO without a reader: never waited on
        state_files.write_in_place_outside_private(config, payload)
    os.unlink(config)
    config.mkdir()
    with pytest.raises(OSError):
        state_files.write_in_place_outside_private(config, payload)


@posix
def test_set_config_answers_a_link_into_the_private_folder_with_a_fixed_text(tmp_path, monkeypatch):
    """/share/config.json placed as a link to /data/params.json gives a
    fixed 403, not a generic 500, and nothing is saved."""
    from emhass import web_server

    guarded, _, config = _in_place_setup(tmp_path)
    config.symlink_to(guarded)
    private = guarded.parent
    conf = {
        "data_path": private,
        "private_path": private,
        "config_path": config,
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "associations_path": TEST_ROOT / "src/emhass/data/associations.csv",
        "legacy_config_path": tmp_path / "legacy_missing.yaml",
        "root_path": TEST_ROOT / "src/emhass/",
    }
    log = logging.getLogger("data_folder_checks_test")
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

    status, text = _run(post())
    assert status == 403
    # exactly the fixed text and the fixed reason
    assert orjson.loads(text) == [
        web_server.CONFIG_NOT_SAVED_TEXT,
        "config.json was not written: it is a link into EMHASS's private folder",
    ]
    assert guarded.read_text() == "ORIGINAL"
    assert config.is_symlink()


# The one-time take-over: the results CSV header


def _rows(n: int = 3) -> str:
    return "".join(f"2026-11-26 {h:02d}:00:00+08:00,1.5,0.5,Optimal\n" for h in range(n))


def _place_csv(conf: dict, content: bytes | str) -> None:
    if isinstance(content, str):
        content = content.encode("utf-8")
    (conf["input_path"] / "opt_res_latest.csv").write_bytes(content)


def _no_pandas_parse(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("pandas parsed a CSV the header check should have refused")

    monkeypatch.setattr(pd, "read_csv", refuse)


def _wide_header(columns: int) -> str:
    return "timestamp,P_Load," + ",".join(f"c{k}" for k in range(columns - 1)) + "\n"


def test_a_wide_header_is_refused_before_pandas_parses_it(tmp_path, recorded, monkeypatch):
    log, _ = recorded
    conf = _shared(tmp_path)
    head = _wide_header(300_000)
    _place_csv(conf, head + "2026-11-26 00:00:00+08:00" + ",1" * 300_000 + "\n")
    assert len(head) < state_files.IMPORTED_FILES["opt_res_latest.csv"]
    _no_pandas_parse(monkeypatch)
    started = time.monotonic()
    imported, refused = state_files.import_previous_results(conf, log)
    assert refused == ["opt_res_latest.csv"]
    assert imported == []
    assert time.monotonic() - started < 5
    assert not (conf["data_path"] / "opt_res_latest.csv").exists()


@pytest.mark.parametrize(
    "header",
    [
        "timestamp," + ",".join(["P_Load"] * 900),  # one name, many times
        "timestamp,P_Load,P_PV,P_PV",
        "timestamp,P_Load,timestamp",
    ],
    ids=["one-name-900-times", "a-name-twice", "timestamp-twice"],
)
def test_a_header_with_a_name_twice_is_refused_before_pandas_parses_it(
    tmp_path, recorded, monkeypatch, header
):
    log, _ = recorded
    conf = _shared(tmp_path)
    _place_csv(conf, header + "\n" + "2026-11-26 00:00:00+08:00" + ",1" * header.count(",") + "\n")
    _no_pandas_parse(monkeypatch)
    _, refused = state_files.import_previous_results(conf, log)
    assert refused == ["opt_res_latest.csv"]


def test_the_column_cap_is_checked_on_the_header(tmp_path, recorded):
    log, _ = recorded
    conf = _shared(tmp_path)
    cap = state_files._IMPORT_COLUMNS_MAX
    row = "2026-11-26 00:00:00+08:00" + ",1" * cap + "\n"
    _place_csv(conf, _wide_header(cap) + row)
    imported, _ = state_files.import_previous_results(conf, log)
    assert imported == ["opt_res_latest.csv"]  # the cap itself is taken
    conf = _shared(tmp_path / "over")
    _place_csv(conf, _wide_header(cap + 1) + row[:-1] + ",1\n")
    _, refused = state_files.import_previous_results(conf, log)
    assert refused == ["opt_res_latest.csv"]


@pytest.mark.parametrize(
    "content",
    [
        "timestamp,foo,bar\n2026-11-26 00:00:00+08:00,1,2\n",  # other columns
        "P_Load,timestamp\n1,2026-11-26 00:00:00+08:00\n",  # timestamp not first
        "timestamp,P_Load," + "x" * 201 + "\n2026-11-26 00:00:00+08:00,1,2\n",
        "timestamp,P_Load,\n2026-11-26 00:00:00+08:00,1,2\n",  # an empty name
        "timestamp,P_Load,P\x07\n2026-11-26 00:00:00+08:00,1,2\n",  # a control character
        "timestamp,P_Load",  # no line ends the header
        "\ufefftimestamp,P_Load\n2026-11-26 00:00:00+08:00,1\n",
    ],
    ids=[
        "other-columns",
        "timestamp-second",
        "long-name",
        "empty-name",
        "control",
        "no-eol",
        "bom",
    ],
)
def test_a_table_that_is_not_a_results_table_is_refused(tmp_path, recorded, content):
    log, _ = recorded
    conf = _shared(tmp_path)
    _place_csv(conf, content)
    imported, refused = state_files.import_previous_results(conf, log)
    assert refused == ["opt_res_latest.csv"]
    assert imported == []


@pytest.mark.parametrize(
    "content",
    [
        "timestamp,P_Load,P_PV,optim_status\n" + _rows(),
        "timestamp,optim_status\n2026-11-26 00:00:00+08:00,Infeasible\n",  # a failed run
        "timestamp,P_Load,P_PV,optim_status\r\n" + _rows().replace("\n", "\r\n"),
    ],
    ids=["results", "status-only", "crlf"],
)
def test_results_tables_emhass_writes_are_taken_over(tmp_path, recorded, content):
    log, _ = recorded
    conf = _shared(tmp_path)
    _place_csv(conf, content)
    imported, refused = state_files.import_previous_results(conf, log)
    assert imported == ["opt_res_latest.csv"]
    assert refused == []


def test_the_shipped_results_file_is_taken_over(tmp_path, recorded):
    log, _ = recorded
    conf = _shared(tmp_path)
    shutil.copy(TEST_ROOT / "data" / "opt_res_latest.csv", conf["input_path"])
    imported, _ = state_files.import_previous_results(conf, log)
    assert imported == ["opt_res_latest.csv"]


def test_a_week_of_five_minute_results_fits_the_cap_and_more_does_not(tmp_path, recorded):
    """The 8 MiB cap holds a large honest file (a week at 5-minute steps, 100 columns)
    with room to spare; a file over the cap is refused."""
    log, _ = recorded
    index = pd.date_range("2026-11-20", periods=7 * 24 * 12, freq="5min", tz="Australia/Perth")
    names = ["P_Load", *(f"P_deferrable{k}" for k in range(99))]
    frame = pd.DataFrame(
        {name: [1234.5678901234 + k for k in range(len(index))] for name in names}, index=index
    )
    content = frame.to_csv(index_label="timestamp").encode()
    cap = state_files.IMPORTED_FILES["opt_res_latest.csv"]
    assert cap == 8 << 20
    assert 2 << 20 < len(content) < cap // 2 + (1 << 20)
    conf = _shared(tmp_path)
    _place_csv(conf, content)
    assert state_files.import_previous_results(conf, log)[0] == ["opt_res_latest.csv"]
    conf = _shared(tmp_path / "over")
    _place_csv(conf, content + content[content.index(b"\n") + 1 :] * 3)
    assert len((conf["input_path"] / "opt_res_latest.csv").read_bytes()) > cap
    assert state_files.import_previous_results(conf, log)[1] == ["opt_res_latest.csv"]


def test_the_row_cap_and_the_text_values_are_checked(tmp_path, recorded, monkeypatch):
    """Rows over the cap, a table with no rows, a long text value."""
    log, _ = recorded
    monkeypatch.setattr(state_files, "_IMPORT_ROWS_MAX", 3)
    for k, content in enumerate(
        [
            "timestamp,P_Load,P_PV,optim_status\n" + _rows(4),
            "timestamp,P_Load,P_PV,optim_status\n",
            "timestamp,P_Load,optim_status\n2026-11-26 00:00:00+08:00,1," + "x" * 1001 + "\n",
        ]
    ):
        conf = _shared(tmp_path / str(k))
        _place_csv(conf, content)
        assert state_files.import_previous_results(conf, log) == ([], ["opt_res_latest.csv"])
    conf = _shared(tmp_path / "ok")
    _place_csv(conf, "timestamp,P_Load,P_PV,optim_status\n" + _rows(3))
    assert state_files.import_previous_results(conf, log)[0] == ["opt_res_latest.csv"]


# The mark


def test_an_import_stopped_part_way_through_is_not_tried_again(tmp_path, recorded, monkeypatch):
    """The mark is made before anything is read: a start killed while parsing (out of
    memory, say) does not import again at the next start."""
    log, _ = recorded
    conf = _shared(tmp_path)
    _place_csv(conf, "timestamp,P_Load,P_PV,optim_status\n" + _rows())

    def out_of_memory(raw):
        raise MemoryError

    monkeypatch.setitem(state_files._IMPORT_CHECKS, "opt_res_latest.csv", out_of_memory)
    with pytest.raises(MemoryError):
        state_files.import_previous_results(conf, log)
    assert (conf["data_path"] / state_files.IMPORT_MARK_FILE).exists()
    monkeypatch.undo()
    assert state_files.import_previous_results(conf, log) == ([], [])
    assert not (conf["data_path"] / "opt_res_latest.csv").exists()


def test_a_mark_another_worker_made_meanwhile_stops_the_import(tmp_path, recorded, monkeypatch):
    """Two workers starting at once: the mark is made exclusively, so only one imports."""
    log, _ = recorded
    conf = _shared(tmp_path)
    _place_csv(conf, "timestamp,P_Load,P_PV,optim_status\n" + _rows())
    mark = conf["data_path"] / state_files.IMPORT_MARK_FILE
    real_lexists = os.path.lexists

    def lexists_then_other_worker(path):
        found = real_lexists(path)
        if str(path) == str(mark) and not found:
            mark.write_bytes(b"{}")  # the other worker, between the look and the make
        return found

    monkeypatch.setattr(os.path, "lexists", lexists_then_other_worker)
    assert state_files.import_previous_results(conf, log) == ([], [])
    monkeypatch.undo()
    assert not (conf["data_path"] / "opt_res_latest.csv").exists()


@posix
def test_what_is_taken_over_is_owner_only(tmp_path, recorded):
    """The files taken over and the mark are 0600, as EMHASS's own files
    in the private folder, whatever the umask."""
    log, _ = recorded
    conf = _shared(tmp_path)
    _place_csv(conf, "timestamp,P_Load,P_PV,optim_status\n" + _rows())
    (conf["input_path"] / "last_run.json").write_text(
        orjson.dumps({"timestamp": _stamp(timedelta(hours=-1)), "status": "ok"}).decode()
    )
    old = os.umask(0o022)
    try:
        imported, _ = state_files.import_previous_results(conf, log)
    finally:
        os.umask(old)
    assert sorted(imported) == ["last_run.json", "opt_res_latest.csv"]
    for name in (*imported, state_files.IMPORT_MARK_FILE):
        assert stat.S_IMODE(os.stat(conf["data_path"] / name).st_mode) == 0o600, name


def test_an_import_on_a_conf_never_settled_writes_nothing_anywhere(tmp_path, recorded):
    """A shared conf that was not settled keeps EMHASS's files in the shared
    folder; the import makes no mark and takes nothing over, in either folder."""
    log, _ = recorded
    share, private = _folders(tmp_path)
    _place_csv({"input_path": share}, "timestamp,P_Load,P_PV,optim_status\n" + _rows())
    before = _listing(share)
    conf = {"data_path": share, "private_path": private}
    assert state_files.import_previous_results(conf, log) == ([], [])
    assert _listing(share) == before
    assert list(private.iterdir()) == []


# The run record and the plan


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
def test_a_run_record_stamped_in_the_future_is_refused(tmp_path, recorded, stamp, taken):
    """A run record that has not happened yet would keep /healthz answering ok. The stamp
    is made when the test runs (a long suite runs it well after collection)."""
    when = _stamp(stamp) if isinstance(stamp, timedelta) else stamp
    log, _ = recorded
    assert state_files.IMPORT_CLOCK_SKEW_S == 300
    conf = _shared(tmp_path)
    (conf["input_path"] / "last_run.json").write_text(
        orjson.dumps({"timestamp": when, "status": "ok"}).decode()
    )
    imported, refused = state_files.import_previous_results(conf, log)
    assert (imported, refused) == ((["last_run.json"], []) if taken else ([], ["last_run.json"]))


def test_the_run_record_and_the_plan_keep_only_what_emhass_writes(tmp_path, recorded):
    log, _ = recorded
    made = _stamp(timedelta(hours=-1))
    conf = _shared(tmp_path)
    (conf["input_path"] / "last_run.json").write_text(
        orjson.dumps(
            {"timestamp": _stamp(timedelta(hours=-1)), "status": "ok", "injected": MARKER}
        ).decode()
    )
    (conf["input_path"] / "plan_latest.json").write_text(
        orjson.dumps(
            {"plan": [{"timestamp": "t", "P_Load": 1.0}], "generated_at": made, "extra": MARKER}
        ).decode()
    )
    imported, _ = state_files.import_previous_results(conf, log)
    assert sorted(imported) == ["last_run.json", "plan_latest.json"]
    record = orjson.loads((conf["data_path"] / "last_run.json").read_bytes())
    plan = orjson.loads((conf["data_path"] / "plan_latest.json").read_bytes())
    assert "injected" not in record
    assert record["status"] == "ok"
    assert plan == {"plan": [{"timestamp": "t", "P_Load": 1.0}], "generated_at": made}


def test_a_refused_plan_alone_does_not_ask_for_an_optimization_before_publishing(
    tmp_path, recorded
):
    log, handler = recorded
    conf = _shared(tmp_path)
    (conf["input_path"] / "plan_latest.json").write_bytes(b"not json")
    imported, refused = state_files.import_previous_results(conf, log)
    state_files.warn_leftover_files(conf, log, imported, refused)
    text = handler.text(logging.WARNING)
    assert "plan_latest.json" in text
    assert "publish-data" not in text


# A pickle over the cap gets its own text


def test_a_pickle_over_the_cap_is_named_too_large(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    conf = {"data_path": data, "private_path": data}
    path = data / "house_mlf.pkl"
    path.write_bytes(state_files.dumps_signed({"m": 1}, state_files.KIND_MLFORECASTER, conf))
    monkeypatch.setattr(state_files, "PICKLE_MAX_BYTES", 10)
    for load in (
        lambda: state_files.load_trusted_now(path, state_files.KIND_MLFORECASTER, conf),
        lambda: _run(state_files.load_trusted_file(path, state_files.KIND_MLFORECASTER, conf)),
    ):
        with pytest.raises(state_files.UntrustedPickle, match="larger than 512 MiB"):
            load()


# The Windows input check and the entities publish-data reads


def test_an_input_folder_that_is_a_registered_private_folder_is_not_read(tmp_path):
    """The private folder registered for this process is avoided even when the caller
    names no folder to avoid (on Windows by path, elsewhere from the descriptor)."""
    private = tmp_path / "data"
    private.mkdir()
    (private / "data_load_forecast.csv").write_text("timestamp,x\n")
    state_files.register_private(str(private) + os.sep)
    with pytest.raises(state_files.NotARegularFile):
        state_files._read_by_name(private, "data_load_forecast.csv", None, 1 << 20)


def test_publish_reads_saved_entities_from_the_private_folder_only(tmp_path):
    """Entities placed in the input folder are never what publish-data posts: with none
    in the private folder it falls back to the results CSV."""
    from emhass import command_line

    share, private = _folders(tmp_path)
    (share / "entities").mkdir()
    (share / "entities" / "sensor.p_pv_forecast.json").write_text("{}")
    (share / "entities" / "metadata.json").write_text("{}")
    conf = {"data_path": share, "private_path": private}
    assert state_files.settle_layout(conf)
    handler = _Recorder()
    log = logging.getLogger("data_folder_checks_test.saved_entities")
    log.addHandler(handler)
    log.setLevel(logging.DEBUG)
    try:
        out = _run(
            command_line._publish_from_saved_entities(
                {"emhass_conf": conf}, log, {"passed_data": {"publish_prefix": "all"}}
            )
        )
    finally:
        log.removeHandler(handler)
    assert out is None
    assert any(
        str(private) in r.getMessage() and "No saved entity" in r.getMessage()
        for r in handler.records
    )


# Which request lines decide an action's status


def _with_request_log(lines, coro_fn):
    from emhass import web_server

    async def go():
        log = web_server._RequestLog()
        for level, text in lines:
            log.add(level, text)
        token = web_server._request_log.set(log)
        try:
            return await coro_fn()
        finally:
            web_server._request_log.reset(token)

    return asyncio.run(go())


def test_the_request_lines_start_at_the_last_action_line():
    from emhass import web_server

    lines = [
        ("INFO", "INFO - web_server -  >> Obtaining params: "),
        ("ERROR", "ERROR - web_server - early"),
        ("INFO", "INFO - web_server -  >> Setting input data dict"),
        ("ERROR", "ERROR - web_server - late"),
    ]
    got = _with_request_log(lines, lambda: web_server.grab_log(" >> "))
    assert got == ["INFO - web_server -  >> Setting input data dict", "ERROR - web_server - late"]


def test_an_error_before_the_action_line_does_not_fail_the_action():
    from emhass import web_server

    lines = [
        ("ERROR", "ERROR - web_server - before the action line"),
        ("INFO", "INFO - web_server -  >> Performing dayahead optimization"),
        ("INFO", "INFO - web_server - fine"),
    ]
    assert _with_request_log(lines, lambda: web_server.check_file_log(" >> ")) is False
    lines.append(("ERROR", "ERROR - web_server - after the action line"))
    assert _with_request_log(lines, lambda: web_server.check_file_log(" >> ")) is True
