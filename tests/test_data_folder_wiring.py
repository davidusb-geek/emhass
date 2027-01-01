"""The private data folder where it meets the action log's size limit, the metadata
thread of the saved entities, the configuration save, the image's entrypoint and the docs.

- The action log's handler (web_server._ActionLogHandler, which cuts the file back once it
  passes its limit) is made by state_files.log_file_handler at every start, a second
  start in one process included: in a shared layout it opens the file, to append and to
  cut, never through a link.
- post_data reads and writes metadata.json on the metadata thread (run_metadata_io),
  through state_files: a regular file only, in a shared layout never through a link, a
  new temporary file then a rename; in the platform's encoding, as the publish of the
  saved entities reads it. A file it cannot read or parse is set aside as corrupt; a
  set-aside or an index write that cannot be made (a folder at either name) is logged and
  the publish goes on.
- The publish reads metadata.json as before, a link followed, and counts one that is not
  a regular file as none.
- /set-config compares config.json with params.json in the private folder, also when
  data_path is a folder inside it.
- The image's entrypoint copies the example results and history files into the DATA_PATH
  folder, and the image's ENV settings are read as docker applies them.
- The docs say what a shared layout does not hold on Windows.

The tests marked POSIX need links; they also run in a Linux container.
"""

import asyncio
import errno
import json
import locale
import logging
import os
import pathlib
import shlex
import shutil
import subprocess
import threading

import meteorjson as orjson
import pandas as pd
import pytest

from emhass import state_files

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]
logger = logging.getLogger("data_folder_wiring_test")
posix = pytest.mark.skipif(os.name == "nt", reason="POSIX links")
OTHER_TEXT = "WIRING-OTHER-FILE-MARKER\n" * 400


@pytest.fixture(autouse=True)
def _clean_state():
    state_files._keys.clear()
    saved = (state_files._no_follow_folders, state_files._private_folders)
    yield
    state_files._no_follow_folders, state_files._private_folders = saved
    state_files._keys.clear()


def _shared(tmp_path) -> dict:
    share, private = tmp_path / "share" / "emhass", tmp_path / "data"
    share.mkdir(parents=True)
    private.mkdir()
    conf = {"data_path": share, "private_path": private}
    assert state_files.settle_layout(conf) is True
    return conf


# The action log


@pytest.fixture
def web_logging(monkeypatch):
    """web_server with its logging restored after the test."""
    from emhass import web_server

    app_logger = web_server.app.logger
    db_logger = logging.getLogger("emhass.database")
    saved = (list(app_logger.handlers), app_logger.level, app_logger.propagate)
    saved_db = (list(db_logger.handlers), db_logger.level, db_logger.propagate)
    yield web_server
    for handler in list(app_logger.handlers):
        if handler not in saved[0]:
            app_logger.removeHandler(handler)
            handler.close()
    for handler in saved[0]:
        if handler not in app_logger.handlers:
            app_logger.addHandler(handler)
    app_logger.setLevel(saved[1])
    app_logger.propagate = saved[2]
    db_logger.handlers[:] = saved_db[0]
    db_logger.setLevel(saved_db[1])
    db_logger.propagate = saved_db[2]


def _action_log_handlers(web_server, path) -> list:
    return [
        handler
        for handler in web_server.app.logger.handlers
        if isinstance(handler, logging.FileHandler)
        and handler.baseFilename == os.path.abspath(path)
    ]


def test_every_start_gives_the_action_log_one_handler_that_never_follows_a_link(
    tmp_path, monkeypatch, web_logging
):
    """A second start in one process (python -m emhass.web_server runs initialize() twice)
    replaces the handler; the one left cuts the file back and opens it, to append and to
    cut, as state_files opens a log file in a shared layout."""
    web_server = web_logging
    conf = _shared(tmp_path)
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server, "ACTION_LOG_MAX_BYTES", 4096)
    monkeypatch.setattr(web_server, "ACTION_LOG_KEEP_BYTES", 1024)
    opened = []
    real_open = state_files._open_log_fd

    def recording(path, flags):
        opened.append((os.path.basename(path), flags))
        return real_open(path, flags)

    monkeypatch.setattr(state_files, "_open_log_fd", recording)
    for _ in range(2):
        asyncio.run(web_server._configure_logging("INFO"))
    path = conf["data_path"] / web_server.action_log_str
    handlers = _action_log_handlers(web_server, path)
    assert len(handlers) == 1
    handler = handlers[0]
    assert isinstance(handler, web_server._ActionLogHandler)
    assert isinstance(handler, state_files.DataFolderFileHandler)
    assert handler._no_follow is True
    for number in range(200):
        web_server.app.logger.info("line %04d %s", number, "x" * 40)
    handler.flush()
    assert 0 < path.stat().st_size <= 4096
    assert path.read_text().splitlines()[-1].endswith("line 0199 " + "x" * 40)
    # emptied at each start, appended and cut, each through state_files
    mine = [flags for name, flags in opened if name == web_server.action_log_str]
    access = os.O_RDWR | os.O_WRONLY
    appends = [f for f in mine if f & access == os.O_WRONLY and f & os.O_APPEND]
    empties = [f for f in mine if f & access == os.O_WRONLY and not f & (os.O_APPEND | os.O_CREAT)]
    cuts = [f for f in mine if f & access == os.O_RDWR]
    assert len(empties) == 2, mine  # clear_file_log at each of the two starts
    assert appends, mine  # the handler's own open
    assert cuts, mine
    assert not (conf["input_path"] / web_server.action_log_str).exists()


@posix
def test_a_link_in_place_of_the_action_log_is_neither_written_nor_cut(
    tmp_path, monkeypatch, web_logging
):
    web_server = web_logging
    conf = _shared(tmp_path)
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    other_file = tmp_path / "other.txt"
    other_file.write_text(OTHER_TEXT)
    path = conf["data_path"] / web_server.action_log_str
    # At start: the console only
    path.symlink_to(other_file)
    asyncio.run(web_server._configure_logging("INFO"))
    assert _action_log_handlers(web_server, path) == []
    web_server.app.logger.info("a line")
    assert other_file.read_text() == OTHER_TEXT
    # Swapped in after the start: the cut that follows the next record is refused
    path.unlink()
    asyncio.run(web_server._configure_logging("INFO"))
    (handler,) = _action_log_handlers(web_server, path)
    web_server.app.logger.info("first")
    path.unlink()
    path.symlink_to(other_file)
    monkeypatch.setattr(web_server, "ACTION_LOG_MAX_BYTES", 1)
    monkeypatch.setattr(web_server, "ACTION_LOG_KEEP_BYTES", 1)
    web_server.app.logger.info("second")
    handler.flush()
    assert other_file.read_text() == OTHER_TEXT
    with pytest.raises(state_files.NotARegularFile):
        handler.open_for_update()


# metadata.json of the saved entities


def _retrieve_hass(conf):
    from emhass.retrieve_hass import RetrieveHass

    return RetrieveHass(
        hass_url="http://emhass.invalid",
        long_lived_token="tok",
        freq=pd.Timedelta(minutes=30),
        time_zone="UTC",
        params="{}",
        emhass_conf=conf,
        logger=logger,
        get_data_from_file=True,
    )


def _series(name="P_PV"):
    return pd.Series(
        [1.0, 2.0],
        index=pd.date_range("2026-01-01", periods=2, freq="30min", tz="UTC"),
        name=name,
    )


def _publish(conf, entity_id, unit="W", name="P_PV"):
    rh = _retrieve_hass(conf)
    asyncio.run(
        rh.post_data(
            _series(name),
            1,
            entity_id,
            "power",
            unit,
            "PV",
            type_var="power",
            save_entities=True,
            dont_post=True,
        )
    )


def test_post_data_reads_and_writes_the_metadata_on_its_own_thread_through_state_files(
    tmp_path, monkeypatch
):
    from emhass import retrieve_hass

    conf = _shared(tmp_path)
    calls = []
    real_read, real_write = state_files.read_regular_file, state_files.replace_whole_sync

    def read(path, **kwargs):
        calls.append(("read", os.path.basename(path), kwargs, threading.current_thread().name))
        return real_read(path, **kwargs)

    def write(path, content, *args):
        calls.append(("write", os.path.basename(path), {}, threading.current_thread().name))
        return real_write(path, content, *args)

    plain_opens = []
    real_builtin_open = open

    def builtin_open(file, *args, **kwargs):
        plain_opens.append(os.path.basename(str(file)))
        return real_builtin_open(file, *args, **kwargs)

    monkeypatch.setattr(state_files, "read_regular_file", read)
    monkeypatch.setattr(state_files, "replace_whole_sync", write)
    monkeypatch.setattr("builtins.open", builtin_open)
    for entity_id in ("sensor.first", "sensor.second"):
        _publish(conf, entity_id)
    monkeypatch.undo()
    metadata_calls = [call for call in calls if call[1] == "metadata.json"]
    # one read and one write for each publish, the read never through a link
    assert [call[0] for call in metadata_calls] == ["read", "write", "read", "write"]
    assert all(call[2].get("nofollow") is True for call in metadata_calls if call[0] == "read")
    assert all(call[3].startswith(retrieve_hass.METADATA_THREAD_NAME) for call in metadata_calls), (
        metadata_calls
    )
    assert "metadata.json" not in plain_opens
    # each entity file is written whole through state_files, never by a plain open
    entity_writes = [call for call in calls if call[0] == "write" and call[1] != "metadata.json"]
    assert [call[1] for call in entity_writes] == ["sensor.first.json", "sensor.second.json"]
    assert not any(name.startswith("sensor.") for name in plain_opens), plain_opens
    entities = conf["data_path"] / "entities"
    metadata = orjson.loads((entities / "metadata.json").read_bytes())
    assert set(metadata) == {"sensor.first", "sensor.second", "lowest_time_step"}
    assert sorted(p.name for p in entities.iterdir()) == [
        "metadata.json",
        "sensor.first.json",
        "sensor.second.json",
    ]
    assert not (conf["input_path"] / "entities").exists()


def test_the_metadata_is_written_as_the_publish_of_the_saved_entities_reads_it(tmp_path):
    """In the platform's encoding (a currency sign is not UTF-8 on Windows)."""
    from emhass import command_line

    encoding = locale.getpreferredencoding(False)
    try:
        "\u20ac".encode(encoding)
    except UnicodeEncodeError:
        pytest.skip("the platform's encoding has no currency sign")
    conf = _shared(tmp_path)
    _publish(conf, "sensor.unit_load_cost", unit="\u20ac/kWh", name="unit_load_cost")
    entities = conf["data_path"] / "entities"
    raw = (entities / "metadata.json").read_bytes()
    assert "\u20ac/kWh" in raw.decode(encoding)
    metadata = asyncio.run(command_line._read_saved_metadata(entities))
    assert metadata["sensor.unit_load_cost"]["unit_of_measurement"] == "\u20ac/kWh"


@posix
def test_the_publish_follows_a_link_in_place_of_the_metadata_and_post_data_does_not(
    tmp_path,
):
    """The publish of the saved entities reads the private folder's metadata.json, which
    only EMHASS writes: read as before, a link followed, in a shared layout too
    (command_line._read_saved_metadata). post_data, in a shared layout, never reads it
    through a link (read_metadata_text with nofollow)."""
    from emhass import command_line, retrieve_hass

    conf = _shared(tmp_path)
    entities = conf["private_path"] / "entities"
    entities.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text('{"WIRING": 1}')
    link = entities / "metadata.json"
    link.symlink_to(outside)
    assert asyncio.run(command_line._read_saved_metadata(entities)) == {"WIRING": 1}
    assert retrieve_hass.read_metadata_text(link) == '{"WIRING": 1}'
    with pytest.raises(state_files.NotARegularFile):
        retrieve_hass.read_metadata_text(link, state_files.shared_layout(conf))


def test_the_publish_asks_for_a_link_to_be_followed_in_so_many_words(tmp_path, monkeypatch):
    """_read_saved_metadata passes nofollow=False itself, not by the default."""
    from emhass import command_line

    seen = []

    def read(path, *args, **kwargs):
        seen.append((os.path.basename(path), args, kwargs))
        return None

    monkeypatch.setattr(command_line, "retrieve_hass_read_metadata_text", read)
    assert asyncio.run(command_line._read_saved_metadata(tmp_path)) is None
    assert seen == [("metadata.json", (False,), {})]


def _not_a_file(path: pathlib.Path, kind: str) -> None:
    if kind == "folder":
        path.mkdir()
    else:
        os.mkfifo(path)


@pytest.mark.parametrize(
    "kind",
    ["folder", pytest.param("fifo", marks=posix)],
)
def test_a_metadata_json_that_is_not_a_file_counts_as_none_for_the_publish(tmp_path, kind, caplog):
    """A folder or a FIFO in place of metadata.json: publish_json logs that it cannot
    find the file and returns False, and the continual publish keeps its time step, as
    when there is no metadata.json."""
    from emhass import command_line

    entities = tmp_path / "entities"
    entities.mkdir()
    _not_a_file(entities / "metadata.json", kind)
    (entities / "sensor.wiring.json").write_text("{}")
    with caplog.at_level(logging.ERROR, logger=logger.name):
        published = asyncio.run(
            command_line.publish_json("sensor.wiring.json", {}, entities, logger)
        )
    assert published is False
    assert "unable to locate metadata.json" in caplog.text
    freq = pd.Timedelta(minutes=30)
    assert asyncio.run(command_line._publish_and_update_freq({}, entities, logger, freq)) == freq
    assert asyncio.run(command_line._in_publish_order(["b", "a"], entities)) == ["b", "a"]


def _corrupt_then_saved(metadata_path: pathlib.Path) -> None:
    """save_metadata_entry set the file aside as corrupt and wrote a fresh index."""
    from emhass import retrieve_hass

    retrieve_hass.save_metadata_entry(
        metadata_path, "sensor.wiring", {"name": "sensor.wiring"}, 30, logger
    )
    assert (metadata_path.parent / "metadata_corrupt.json").exists()
    saved = orjson.loads(metadata_path.read_bytes())
    assert saved == {"sensor.wiring": {"name": "sensor.wiring"}, "lowest_time_step": 30}


@pytest.mark.parametrize(
    "content",
    [b"[]", b'"text"', b"{not json"],
    ids=["list", "string", "broken"],
)
def test_a_metadata_json_that_is_not_an_object_is_set_aside(tmp_path, content):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_bytes(content)
    _corrupt_then_saved(metadata_path)
    assert (tmp_path / "metadata_corrupt.json").read_bytes() == content


def test_a_metadata_json_that_does_not_decode_is_set_aside(tmp_path):
    undecodable = b'{"a": "\x81\xff"}'
    try:
        undecodable.decode(locale.getpreferredencoding(False))
    except UnicodeDecodeError:
        pass
    else:
        pytest.skip("these bytes decode in this platform's encoding")
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_bytes(undecodable)
    _corrupt_then_saved(metadata_path)


def test_a_metadata_json_over_the_size_cap_is_set_aside(tmp_path, monkeypatch):
    from emhass import retrieve_hass

    monkeypatch.setattr(retrieve_hass, "_METADATA_MAX_BYTES", 16)
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_bytes(orjson.dumps({"sensor.old": {"name": "x" * 64}}))
    _corrupt_then_saved(metadata_path)


def test_a_folder_in_place_of_the_metadata_json_is_set_aside(tmp_path):
    metadata_path = tmp_path / "metadata.json"
    metadata_path.mkdir()
    _corrupt_then_saved(metadata_path)
    assert (tmp_path / "metadata_corrupt.json").is_dir()


def _saved_without_raising(metadata_path: pathlib.Path, caplog) -> None:
    from emhass import retrieve_hass

    with caplog.at_level(logging.ERROR, logger=logger.name):
        retrieve_hass.save_metadata_entry(
            metadata_path, "sensor.wiring", {"name": "sensor.wiring"}, 30, logger
        )


def test_a_corrupt_metadata_json_that_cannot_be_set_aside_still_gets_a_fresh_index(
    tmp_path, caplog
):
    """A folder at metadata_corrupt.json: the set-aside fails, is logged, and the fresh
    index replaces the corrupt file."""
    metadata_path = tmp_path / "metadata.json"
    metadata_path.write_bytes(b"{not json")
    (tmp_path / "metadata_corrupt.json").mkdir()
    (tmp_path / "metadata_corrupt.json" / "kept.txt").write_text("kept")
    _saved_without_raising(metadata_path, caplog)
    assert "could not be set aside as metadata_corrupt.json" in caplog.text
    saved = orjson.loads(metadata_path.read_bytes())
    assert saved == {"sensor.wiring": {"name": "sensor.wiring"}, "lowest_time_step": 30}
    assert (tmp_path / "metadata_corrupt.json" / "kept.txt").read_text() == "kept"


# What cannot be renamed over metadata_corrupt.json: a regular file (POSIX: a folder is
# not renamed over a file) and a folder that is not empty (also on Windows)
_CORRUPT_KINDS = ["folder", pytest.param("file", marks=posix)]


def _corrupt_beside(folder: pathlib.Path, kind: str) -> pathlib.Path:
    corrupt = folder / "metadata_corrupt.json"
    if kind == "file":
        corrupt.write_text("old")
    else:
        corrupt.mkdir()
        (corrupt / "old.txt").write_text("old")
    return corrupt


def _unchanged(corrupt: pathlib.Path, kind: str) -> bool:
    if kind == "file":
        return corrupt.read_text() == "old"
    return (corrupt / "old.txt").read_text() == "old"


@pytest.mark.parametrize("kind", _CORRUPT_KINDS)
def test_a_folder_at_the_metadata_json_beside_a_corrupt_one_is_logged_not_raised(
    tmp_path, caplog, kind
):
    """A folder at metadata.json and a metadata_corrupt.json it cannot be renamed over:
    neither the set-aside nor the index write can be made; both are logged and the call
    returns (the publish that saved the entity file goes on)."""
    metadata_path = tmp_path / "metadata.json"
    metadata_path.mkdir()
    (metadata_path / "inner.txt").write_text("inner")
    corrupt = _corrupt_beside(tmp_path, kind)
    _saved_without_raising(metadata_path, caplog)
    assert "could not be set aside as metadata_corrupt.json" in caplog.text
    assert "metadata.json of the saved entities could not be written" in caplog.text
    assert (metadata_path / "inner.txt").read_text() == "inner"
    assert _unchanged(corrupt, kind)
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EACCES, "Permission denied"),
        IsADirectoryError(errno.EISDIR, "Is a directory"),
        OSError(errno.ENOSPC, "No space left on device"),
        OSError(errno.EROFS, "Read-only file system"),
    ],
    ids=["permission", "folder", "full-disk", "read-only"],
)
def test_any_os_error_on_the_index_write_is_logged_not_raised(tmp_path, caplog, monkeypatch, error):
    """Any OS error on the index write, not only a folder at the name: a permission
    error, a full or read-only disk is logged and the call returns, the old index left
    as it was."""
    metadata_path = tmp_path / "metadata.json"
    old = orjson.dumps({"sensor.old": {"name": "sensor.old"}, "lowest_time_step": 60})
    metadata_path.write_bytes(old)
    tried = []

    def refused(path, data, *args, **kwargs):
        tried.append(pathlib.Path(path))
        raise error

    monkeypatch.setattr(state_files, "replace_whole_sync", refused)
    _saved_without_raising(metadata_path, caplog)
    assert tried == [metadata_path]
    assert (
        f"metadata.json of the saved entities could not be written ({type(error).__name__})"
        in caplog.text
    )
    assert "sensor.wiring" in caplog.text
    assert metadata_path.read_bytes() == old
    assert not (tmp_path / "metadata_corrupt.json").exists()


@pytest.mark.parametrize("kind", _CORRUPT_KINDS)
def test_post_data_saves_the_entity_file_when_the_metadata_cannot_be_written(tmp_path, kind):
    """The publish with entity_save goes on (no exception, so no 500)."""
    conf = _shared(tmp_path)
    entities = conf["data_path"] / "entities"
    entities.mkdir()
    (entities / "metadata.json").mkdir()
    (entities / "metadata.json" / "inner.txt").write_text("inner")
    corrupt = _corrupt_beside(entities, kind)
    _publish(conf, "sensor.wiring")
    assert orjson.loads((entities / "sensor.wiring.json").read_bytes())
    assert (entities / "metadata.json" / "inner.txt").read_text() == "inner"
    assert _unchanged(corrupt, kind)


# /set-config: config.json against params.json


def test_config_json_is_compared_with_params_json_in_the_private_folder(tmp_path, monkeypatch):
    """With data_path a folder inside the private folder, params.json is in the private
    folder, not in data_path: a config.json edited by hand since is seen as newer."""
    from emhass import web_server

    private = tmp_path / "data"
    inside = private / "emhass"
    inside.mkdir(parents=True)
    config_path = tmp_path / "config.json"
    conf = {"data_path": inside, "private_path": private, "config_path": config_path}
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    asyncio.run(state_files.write_params(conf, config_path, {"retrieve_hass_conf": {}}))
    assert state_files.params_path(conf) == private / "params.json"
    assert not (inside / "params.json").exists()
    config_path.write_text("{}")
    built = state_files.params_path(conf).stat().st_mtime_ns
    os.utime(config_path, ns=(built + 10**9, built + 10**9))
    assert web_server._config_json_is_newer() is True
    os.utime(config_path, ns=(built - 10**9, built - 10**9))
    assert web_server._config_json_is_newer() is False


# The image's entrypoint


def _entrypoint_script() -> str:
    """The bash -c script of the Dockerfile's ENTRYPOINT (exec form, continued lines)."""
    text = (TEST_ROOT / "Dockerfile").read_text(encoding="utf-8").replace("\r\n", "\n")
    start = text.index("\nENTRYPOINT [") + len("\nENTRYPOINT ")
    joined = text[start:].replace("\\\n", "")
    command, _ = json.JSONDecoder().raw_decode(joined)
    assert command[:4] == ["/usr/bin/tini", "--", "/bin/bash", "-c"]
    return command[4]


def _instructions(text: str):
    """The Dockerfile's instructions as (NAME, arguments): continued lines joined, comment
    lines left out (inside a continued instruction too), leading white space dropped and
    the name upper-cased, as docker reads them."""
    lines = text.replace("\r\n", "\n").split("\n")
    index = 0
    while index < len(lines):
        line = lines[index].lstrip()
        index += 1
        if not line or line.startswith("#"):
            continue
        parts = [line]
        while parts[-1].rstrip().endswith("\\") and index < len(lines):
            parts[-1] = parts[-1].rstrip()[:-1]
            while index < len(lines) and lines[index].strip().startswith("#"):
                index += 1
            if index < len(lines):
                parts.append(lines[index])
                index += 1
        name, _, arguments = " ".join(parts).partition(" ")
        yield name.upper(), arguments.strip()


def _image_env(text: str | None = None) -> dict[str, str]:
    """The variables the image's ENV instructions set: every ENV of the last build stage
    (and of the stages it is built FROM), wherever it is in the file, an ENV after the
    ENTRYPOINT included; the last setting kept. Both forms docker takes: ``ENV a=1 b=2``
    and the older ``ENV name value``."""
    if text is None:
        text = (TEST_ROOT / "Dockerfile").read_text(encoding="utf-8")
    stages: dict[str, dict[str, str]] = {}
    env: dict[str, str] = {}
    for name, arguments in _instructions(text):
        if name == "FROM":
            words = arguments.split()
            words = [w for w in words if not w.startswith("--")]  # --platform=...
            env = dict(stages.get(words[0].lower(), {})) if words else {}
            if len(words) == 3 and words[1].upper() == "AS":
                stages[words[2].lower()] = env
            continue
        if name != "ENV":
            continue
        tokens = shlex.split(arguments)
        assert tokens, "an ENV without a variable"
        if "=" not in tokens[0]:  # ENV name value (the rest of the line is the value)
            env[tokens[0]] = " ".join(tokens[1:])
            continue
        for token in tokens:
            variable, equals, value = token.partition("=")
            assert equals, f"an ENV setting this test cannot read: {token!r}"
            assert variable, f"an ENV setting this test cannot read: {token!r}"
            env[variable] = value
    return env


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        ("\nENV DATA_PATH=/share/\n", "/share/"),
        ("\nenv DATA_PATH=/share/\n", "/share/"),
        ("\n    ENV DATA_PATH=/share/\n", "/share/"),
        ("\nENV DATA_PATH /share/\n", "/share/"),
        ("\nENV OTHER=1 \\\n    # a comment\n    DATA_PATH=/share/\n", "/share/"),
    ],
    ids=["after-the-entrypoint", "lower-case", "indented", "older-form", "continued"],
)
def test_the_image_env_reader_sees_every_setting_docker_applies(extra, expected):
    text = (TEST_ROOT / "Dockerfile").read_text(encoding="utf-8") + extra
    assert _image_env(text)["DATA_PATH"] == expected


def test_the_image_env_reader_starts_again_at_a_new_build_stage():
    text = "FROM a AS one\nENV DATA_PATH=/data/\nFROM one AS two\nFROM other\nENV X=1\n"
    assert _image_env(text) == {"X": "1"}
    assert _image_env(text.replace("FROM other\n", ""))["DATA_PATH"] == "/data/"


def test_the_image_sets_data_path_to_the_private_folder():
    # The command line in the image keeps its files in /data/, data_path read only
    assert _image_env().get("DATA_PATH") == "/data/"


def test_the_entrypoint_copies_the_example_results_into_the_data_path_folder():
    """The history pickle too: load_history reads the private folder, then data_path,
    never the literal /data."""
    script = _entrypoint_script()
    assert script.startswith('set -e && results_dir="${DATA_PATH:-/data}" && ')
    for name, kind in (("long_train_data.pkl", "PKL"), ("opt_res_latest.csv", "CSV")):
        assert f'if [ ! -f "$results_dir/{name}" ]' in script
        assert (
            f'mkdir -p -m 700 "$results_dir" && cp /app/data/{name} "$results_dir/" '
            f"|| echo 'Initializing data: the default {kind} file could not be copied into "
            "the DATA_PATH folder';"
        ) in " ".join(script.split())
    assert "/data/" not in script.replace("/app/data/", "")
    # The copy the take-over and publish-data recognise
    shipped = (TEST_ROOT / "data" / "opt_res_latest.csv").read_bytes()
    assert state_files.is_shipped_results(shipped)


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="runs the script with bash"
)
@pytest.mark.parametrize("data_path", ["new/private/", "existing", None])
def test_the_entrypoint_script_copies_into_the_data_path_folder(tmp_path, data_path):
    """The script run with bash, its fixed folders moved under tmp_path and gunicorn
    left out: the example lands in the DATA_PATH folder, made owner only when it is not
    there, and in /data without DATA_PATH."""
    app_data, fixed = tmp_path / "image" / "files", tmp_path / "fixed"
    app_data.mkdir(parents=True)
    fixed.mkdir()
    for name in ("opt_res_latest.csv", "long_train_data.pkl"):
        shutil.copy(TEST_ROOT / "data" / name, app_data / name)
    script = _entrypoint_script()
    script = script.replace("/app/data/", f"{app_data}/").replace(" /data/", f" {fixed}/")
    script = script.replace("${DATA_PATH:-/data}", f"${{DATA_PATH:-{fixed}}}")
    script = script[: script.index("exec /app/.venv/bin/gunicorn")] + "true"
    assert "/data" not in script.replace(str(tmp_path), "")
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin")}
    target = fixed
    if data_path is not None:
        target = tmp_path / data_path
        if data_path == "existing":
            target.mkdir()
        env["DATA_PATH"] = str(target) + "/"
    made = not target.exists()
    subprocess.run(["bash", "-c", script], env=env, check=True, capture_output=True, timeout=30)
    for name in ("opt_res_latest.csv", "long_train_data.pkl"):
        assert (target / name).read_bytes() == (app_data / name).read_bytes(), name
        if target != fixed:
            assert not (fixed / name).exists(), name
    if made:
        assert (target.stat().st_mode & 0o777) == 0o700
    # Files already there are left as they are
    copied = target / "opt_res_latest.csv"
    copied.write_bytes(b"timestamp,P_Load\n")
    (target / "long_train_data.pkl").write_bytes(b"own history")
    subprocess.run(["bash", "-c", script], env=env, check=True, capture_output=True, timeout=30)
    assert copied.read_bytes() == b"timestamp,P_Load\n"
    assert (target / "long_train_data.pkl").read_bytes() == b"own history"


def _started_script(tmp_path):
    """The entrypoint script with its fixed folders under tmp_path and gunicorn replaced
    by an echo; the image's two files in place."""
    app_data, fixed = tmp_path / "image" / "files", tmp_path / "fixed"
    app_data.mkdir(parents=True)
    for name in ("opt_res_latest.csv", "long_train_data.pkl"):
        shutil.copy(TEST_ROOT / "data" / name, app_data / name)
    script = _entrypoint_script()
    script = script.replace("/app/data/", f"{app_data}/")
    script = script.replace("${DATA_PATH:-/data}", f"${{DATA_PATH:-{fixed}}}")
    script = script[: script.index("exec /app/.venv/bin/gunicorn")] + "echo WIRING-STARTED"
    assert "/data" not in script.replace(str(tmp_path), "")
    return script, app_data, fixed


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="runs the script with bash"
)
def test_the_entrypoint_script_goes_on_when_the_examples_cannot_be_copied(tmp_path):
    """A DATA_PATH folder that cannot be made (below a regular file): the script says so
    with its fixed lines and goes on."""
    script, _, fixed = _started_script(tmp_path)
    blocker = tmp_path / "a-file"
    blocker.write_text("x")
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "DATA_PATH": f"{blocker}/sub/"}
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, timeout=30)
    assert done.returncode == 0
    out = done.stdout.decode()
    for kind in ("PKL", "CSV"):
        assert (
            f"Initializing data: the default {kind} file could not be copied into the "
            "DATA_PATH folder" in out
        )
    assert out.rstrip().endswith("WIRING-STARTED")
    assert not fixed.exists()


@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None, reason="runs the script with bash"
)
@pytest.mark.parametrize("fixed_state", ["missing", "a-file"])
def test_the_entrypoint_script_does_not_need_the_default_folder_with_data_path_set(
    tmp_path, fixed_state
):
    """/data missing or not a folder, DATA_PATH a usable folder: both files land there and
    the start goes on."""
    script, app_data, fixed = _started_script(tmp_path)
    if fixed_state == "a-file":
        fixed.write_text("x")
    target = tmp_path / "custom"
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "DATA_PATH": f"{target}/"}
    done = subprocess.run(["bash", "-c", script], env=env, capture_output=True, timeout=30)
    assert done.returncode == 0, done
    assert done.stdout.decode().rstrip().endswith("WIRING-STARTED")
    for name in ("opt_res_latest.csv", "long_train_data.pkl"):
        assert (target / name).read_bytes() == (app_data / name).read_bytes(), name
    assert (target.stat().st_mode & 0o777) == 0o700
    assert fixed.exists() is (fixed_state == "a-file")


# The docs


def test_the_docs_say_what_a_shared_layout_does_not_hold_on_windows():
    text = (TEST_ROOT / "docs" / "mlregressor.md").read_text(encoding="utf-8")
    section = text[text.index("#### Change data_path") : text.index("#### Where your files are")]
    assert "On Windows this layout is weaker, though EMHASS runs it the same way." in section
    assert "The folder checks are made on the paths" in section
    assert "they can be raced" in section
    assert "Mode `0600` (owner only) is POSIX only" in section
    assert "the API token file (`emhass_api_token`)" in section
    auth = (TEST_ROOT / "docs" / "api_authentication.md").read_text(encoding="utf-8")
    assert "On Windows the file gets the permissions of its folder" in auth
