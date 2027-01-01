"""The files EMHASS keeps for itself, and the few it reads from the data folder.

Three settings name folders:

- ``emhass_conf["data_path"]``: where EMHASS keeps its own files (models, caches,
  results, entities, plans, logs, the coordinator's and participant's records).
- ``emhass_conf["private_path"]``: the folder the ``DATA_PATH`` environment
  variable names (``/data`` by default), where the generated API token,
  ``params.json`` and the data signing key live. The add-on's ``data_path``
  option never moves it. The web server and the command line always set it.
- ``emhass_conf["input_path"]``: the data folder a user configured, when it is
  not the private folder. Without it, the data folder is ``data_path``.

Default layout: the data folder is the private folder (as configured, compared as
strings, never on the disk). Nothing changes there.

Shared layout: the data folder is elsewhere, for example ``/share/emhass`` in the
Home Assistant add-on, which every add-on that maps ``/share`` can write. At start
(``settle_layout``) EMHASS then keeps all its own files in the private folder
(``data_path`` becomes the private folder) and uses the data folder for input only:
the CSV files a user puts there and the shipped history pickles, opened by name
through a folder descriptor without following a link (``read_input``). Nothing is
written there. EMHASS's writes in the private folder go through a new temporary
file, created exclusively without following a link, then ``os.replace``.

Models and the weather cache are pickles. Each one EMHASS writes ends with a tag,
an HMAC-SHA256 over the pickle and its kind, keyed by a random key kept in the
private folder. ``pickle.loads`` ignores bytes after the pickle, so a version
without this module still reads them. An untagged pickle is loaded only from the
private folder; the history pickles that ship with EMHASS are recognised by their
SHA-256 wherever they are. A caller that sets no private folder (a script or library
caller with ``data_path`` only) has the data folder as its private folder, as before.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import hmac
import io
import logging
import os
import pathlib
import pickle
import secrets
import stat
import time
import uuid

import meteorjson as orjson

PARAMS_FILE = "params.json"
INJECTION_FILE = "injection_dict.json"
LEGACY_PARAMS_FILE = "params.pkl"
LEGACY_INJECTION_FILE = "injection_dict.pkl"
KEY_FILE = "data_signing.key"
ENTITIES_FOLDER = "entities"

# The kinds of pickle EMHASS writes; a tag made for one kind is not valid for another.
KIND_MLFORECASTER = "mlforecaster"
KIND_MLREGRESSOR = "mlregressor"
KIND_ADJUST_PV = "adjust-pv"
KIND_WEATHER_CACHE = "weather-cache"
KIND_HISTORY = "history"  # (df, days_list, var_list, ha_config) tuples

_TRAILER_MAGIC = b"\n#EMHASS-SIG-1:\n"
_TAG_LEN = 32
_TRAILER_LEN = len(_TRAILER_MAGIC) + _TAG_LEN
_KEY_FILE_MAX = 4096

# The history pickles in the repository's data folder (the Docker image copies
# long_train_data.pkl into /data for the "typical" load forecast). Kept in step
# with the files by tests/test_data_folder_files.py. Only loaded as KIND_HISTORY.
SHIPPED_PICKLE_SHA256 = frozenset(
    {
        "94a484f646608ab157cb50a4742d3f2e75fa6d8ac731eed121c52b377d190ec0",  # long_train_data.pkl
        "1f0ef806eb77af751075fd2cd394e7b9cc4d5211d7a15da0591bb61a96c6ac8d",  # test_df_final.pkl
    }
)

# The example results file the repository ships (data/opt_res_latest.csv), which the
# Docker image's entrypoint copies into the DATA_PATH folder (/data) when it has none:
# the current one (unchanged since 2024-06-03), the same with CRLF line ends (a Windows
# checkout), and the earlier ones (2022-2023). Not the results of an optimization: the one-time
# take-over treats a private copy of it as absent, and publish-data answers as with no
# results file in a shared layout (as earlier versions did there) and warns about it in
# the default one.
# Kept in step with the file by tests/test_data_folder_limits.py.
SHIPPED_RESULTS_SHA256 = frozenset(
    {
        "5533e1939b842080489096595b008aa0ac9283d48b90988f47c16335a4812bad",  # 2024-06-03
        "8d5119c3c1c34f3c59bf2ad46d9b843e457ddc2849665d31d3835af7a235319e",  # same, CRLF
        "1d730e2d5cd82fa88e04b74b1e9bb549c0c0260986b5d055b71bf46a201cce92",  # 2023-01-27
        "33e212032e799d13fbc4f5f870162952ef2e88a8aee7500bb0740918f4df338b",  # 2022-05-23
        "90563b67d38c0a7b467b2ec41305f84fd61e5c874d592f4468e6a8c31cafaf9e",  # 2022-05-23
        "99faa68c90ad842223cfd2026c8cbabb494aa4bb0b39e853860ae4c2355cd4d4",  # 2022-05-19
        "0bfbd9419ebb0ee6180285e7850051e0bf927137fdf2e02a386619c478c76142",  # 2022-05-19
        "9071208012961547d8a34841b4268c048a116e1d93fce0c4e7985337d1ce5e12",  # 2022-05-19
        "2fa217a561e1c2ff7b270e8785a5089d80d40606bb57ba51746ed2dd71d81241",  # 2022-05-19
    }
)
# The most bytes read to compare a results file with the shipped example (its largest
# version is 7 kB)
_SHIPPED_RESULTS_MAX = 64 << 10


def is_shipped_results(content: bytes) -> bool:
    """True when ``content`` is the example results file the repository ships."""
    return (
        len(content) <= _SHIPPED_RESULTS_MAX
        and hashlib.sha256(content).hexdigest() in SHIPPED_RESULTS_SHA256
    )


REPLACE_RETRIES = 20

_O_BINARY = getattr(os, "O_BINARY", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
# Folder file descriptors: every POSIX system EMHASS runs on (not Windows)
_DIR_FDS = (
    os.name == "posix" and _O_DIRECTORY != 0 and _O_NOFOLLOW != 0 and os.open in os.supports_dir_fd
)

logger = logging.getLogger(__name__)


class StateFileUnreadable(Exception):
    """A state file is there but is not what EMHASS wrote (not JSON, not the expected shape)."""


class UntrustedPickle(pickle.UnpicklingError):
    """A pickle in the data folder that EMHASS will not load. An UnpicklingError, so the
    code that already falls back on a corrupt file (refit, refetch) does the same here."""


class SigningKeyUnusable(UntrustedPickle):
    """The signing key cannot be read or made: nothing signed is loaded or saved."""


class NotARegularFile(OSError):
    """A link, folder, FIFO or device where EMHASS expects one of its own files."""


class FileTooLarge(NotARegularFile):
    """A file over the most bytes its reader takes."""


class InputFileRefused(NotARegularFile):
    """An input file in a shared data folder that EMHASS does not read: not a regular
    file, a link, too large, unreadable, or its folder is EMHASS's private folder."""


INPUT_REFUSED_TEXT = (
    "An input file in the data folder was not read (a link, not a regular file, too "
    "large or unreadable). Put a plain CSV file there"
)
LAYOUT_UNSETTLED_TEXT = (
    "EMHASS did not finish starting with a data_path outside its private folder, so it "
    "runs no actions and serves no plans until it is restarted. See the start-up log"
)

KEY_UNUSABLE_TEXT = (
    "EMHASS's data signing key (data_signing.key in the folder DATA_PATH names) is not "
    "usable, so saved models and the weather cache are neither loaded nor saved. Delete "
    "the file and restart EMHASS; models then have to be fitted again"
)
NO_PRIVATE_FOLDER_TEXT = (
    "EMHASS's private folder (the folder DATA_PATH names) is missing, not a folder or not "
    "writable, so saved models and the weather cache are neither loaded nor saved"
)


# Folders


def _norm(path) -> str:
    """``path`` as a comparable string: absolute and normalised, without touching the disk."""
    return os.path.normcase(os.path.abspath(str(path)))


def data_dir(emhass_conf: dict) -> pathlib.Path:
    """The folder EMHASS keeps its own files in (the private folder in a shared layout)."""
    return pathlib.Path(emhass_conf["data_path"])


def input_dir(emhass_conf: dict) -> pathlib.Path:
    """The data folder a user configured: where EMHASS reads input CSV files."""
    folder = emhass_conf.get("input_path")
    return pathlib.Path(folder if folder is not None else emhass_conf["data_path"])


_said_no_private = False


def _private(emhass_conf: dict) -> str:
    """The private folder as a comparable string. A caller that sets none (a script or
    library caller with ``data_path`` only) has its data folder as the private folder,
    as before this module (said once, at INFO)."""
    global _said_no_private
    private = emhass_conf.get("private_path")
    if private is None:
        if not _said_no_private:
            _said_no_private = True
            logger.info(
                "No private folder is set: the data folder is EMHASS's private folder, where "
                "params.json and the data signing key are kept"
            )
        private = emhass_conf["data_path"]
    return _norm(private)


def private_dir(emhass_conf: dict) -> pathlib.Path:
    """The private folder: ``private_path``, else the data folder (_private)."""
    return pathlib.Path(_private(emhass_conf))


def _within(path: str, private: str) -> bool:
    """``path`` is the private folder or lexically inside it (strings only)."""
    return path == private or path.startswith(private.rstrip(os.sep) + os.sep)


def unsigned_allowed(emhass_conf: dict) -> bool:
    """Whether an untagged pickle EMHASS keeps may be loaded: only when the folder it keeps
    its files in is the private folder or inside it, as configured (the strings, not the
    disk)."""
    return _within(_norm(data_dir(emhass_conf)), _private(emhass_conf))


def shared_layout(emhass_conf: dict) -> bool:
    """The data folder is not the private folder nor inside it, as configured (a link to
    the private folder counts as shared: the disk is never asked here). A start that found
    the data folder's path not to be trusted as inside the private folder (the command
    line, see command_line.cli_input_only: it is written with a ``..``, has a link or a
    junction below the private folder, or is not inside it on the disk) sets ``input_only``,
    and the layout is then shared whatever the strings say. (The command line stops, before
    this, for a ``..`` or a link below the private folder in a path written inside it: see
    command_line.cli_link_refusal.)"""
    if emhass_conf.get("input_only"):
        return True
    return not _within(_norm(input_dir(emhass_conf)), _private(emhass_conf))


def settle_layout(emhass_conf: dict) -> bool:
    """At start (web server, command line): in a shared layout, keep EMHASS's own files in
    the private folder and the configured data folder as ``input_path``. True when the
    layout is shared. Calling it again changes nothing."""
    if emhass_conf.get("private_path") is not None:
        register_private(emhass_conf["private_path"])
    if emhass_conf.get("input_path") is None and shared_layout(emhass_conf):
        emhass_conf["input_path"] = pathlib.Path(emhass_conf["data_path"])
        emhass_conf["data_path"] = pathlib.Path(emhass_conf["private_path"])
    note_layout(emhass_conf)
    return shared_layout(emhass_conf)


def layout_unsettled(emhass_conf: dict) -> bool:
    """A conf whose data folder is shared but which still keeps EMHASS's own files there:
    settle_layout did not run (a start that failed before it, a hand-made conf). The web
    server refuses actions, publishing and plans for it (fail closed). False for a conf
    without the folders at all (nothing is kept anywhere yet)."""
    try:
        return shared_layout(emhass_conf) and not unsigned_allowed(emhass_conf)
    except (KeyError, TypeError):
        return False


# The private folder of a shared layout, for utils.replace_file and
# atomic_file.atomic_write, which only get a path: they write there without following
# a link. Set at start by settle_layout.
_no_follow_folders: tuple[str, ...] = ()

# The private folder of this process (the folder DATA_PATH names), registered as soon as
# the web server or the command line knows it, before anything can fail. A write from
# outside it never lands in it, whatever the layout and whether or not settle_layout ran
# (check_link_target, replace_outside_private). One folder: the latest registered (a
# process runs one EMHASS; a test that sets up another conf replaces it), as written and,
# when a link in its path leads elsewhere, as resolved once at registration (not again
# later). Both folder lists hold the two forms; shared_layout and unsigned_allowed still
# compare the strings only. _own_file uses the two forms kept here (_registered_forms),
# never a fresh resolution, so a link repointed after the start changes nothing.
_private_folders: tuple[str, ...] = ()


def _as_written_and_resolved(folder) -> tuple[str, ...]:
    """``folder`` as written and, when a link or a junction leads elsewhere, also the real
    path it resolves to at the time of the call. Only register_private and note_layout
    call it, at start, so the folder lists keep the real path found then and nothing
    resolves the folder again later. A file the code names through the real path
    (utils.data_file_path resolves the folder) is then in that folder too."""
    written = _norm(folder)
    try:
        resolved = _norm(os.path.realpath(str(folder)))
    except (OSError, ValueError):
        return (written,)
    return (written,) if resolved == written else (written, resolved)


def register_private(folder) -> None:
    global _private_folders
    _private_folders = _as_written_and_resolved(folder)


def note_layout(emhass_conf: dict) -> None:
    global _no_follow_folders
    _no_follow_folders = (
        _as_written_and_resolved(_private(emhass_conf)) if shared_layout(emhass_conf) else ()
    )


def _in_private(path) -> bool:
    """``path`` is lexically in a registered private folder (strings only). A link or a
    junction in ``path`` is not followed, so a path is judged by where it is written, not
    where it leads. The callers are the writers of EMHASS's own files in the private folder
    (a name in it, or the data folder), utils.replace_file and atomic_write (config.json
    among them), and check_link_target, which passes the real path a link leads to."""
    target = _norm(path)
    return any(_inside(folder, target) for folder in (*_private_folders, *_no_follow_folders))


def check_link_target(path, target) -> None:
    """A write to ``path`` that would follow a link into a private folder from outside it
    (``target`` is where it resolves to) is refused: SharedFolderWrite. A link placed in a
    folder others can write must not reach EMHASS's private files. A check on paths: the
    writes themselves go through replace_outside_private, which checks the opened folder."""
    if _in_private(target) and not _in_private(path):
        raise SharedFolderWrite(
            f"{os.path.basename(str(path))} was not written: it is a link into EMHASS's "
            "private folder"
        )


def _inside(folder: str, path: str) -> bool:
    """``path`` is ``folder`` or inside it, compared by path components (so /data2 is not
    inside /data). Strings only."""
    try:
        return os.path.commonpath([folder, path]) == folder
    except ValueError:  # another drive on Windows
        return False


def writes_without_following(path) -> bool:
    """Whether ``path`` is in the private folder of a shared layout, where EMHASS's
    writes never follow a link."""
    target = _norm(path)
    return any(_inside(folder, target) for folder in _no_follow_folders)


def guards_outside_writes(path) -> bool:
    """Whether a path-only writer (utils.replace_file, atomic_write) writes ``path``
    through replace_outside_private: on a system with folder descriptors, once a private
    folder is registered, for a path that is not lexically in one."""
    return _DIR_FDS and bool(_private_folders) and not _in_private(path)


def params_path(emhass_conf: dict) -> pathlib.Path:
    return private_dir(emhass_conf) / PARAMS_FILE


def injection_path(emhass_conf: dict) -> pathlib.Path:
    return private_dir(emhass_conf) / INJECTION_FILE


# Reading


def read_regular_file(path, *, nofollow: bool, max_size: int | None = None) -> bytes:
    """The bytes of ``path``, refused (NotARegularFile) unless it is a regular file.

    Opened without blocking, so a FIFO cannot hold the reader, and checked on the
    open file. With ``nofollow`` a link in place of the file is refused too.
    FileNotFoundError and PermissionError pass through."""
    path = str(path)
    flags = os.O_RDONLY | _O_BINARY | _O_CLOEXEC | _O_NONBLOCK
    if nofollow:
        if _O_NOFOLLOW == 0 and os.path.islink(path):  # Windows
            raise NotARegularFile(f"{os.path.basename(path)} is a link")
        flags |= _O_NOFOLLOW
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise
    except PermissionError as exc:
        if os.name == "nt" and os.path.isdir(path):  # Windows says so for a folder
            raise NotARegularFile(f"{os.path.basename(path)} is a folder") from exc
        raise
    except IsADirectoryError as exc:
        raise NotARegularFile(f"{os.path.basename(path)} is a folder") from exc
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK, errno.ENXIO):
            raise NotARegularFile(f"{os.path.basename(path)} is not a regular file") from exc
        raise
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise NotARegularFile(f"{os.path.basename(path)} is not a regular file")
        if max_size is not None and info.st_size > max_size:
            raise FileTooLarge(f"{os.path.basename(path)} is too large")
        chunks, size = [], 0
        while chunk := os.read(fd, 1 << 20):
            size += len(chunk)
            if max_size is not None and size > max_size:  # it grew while being read
                raise FileTooLarge(f"{os.path.basename(path)} is too large")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _read_state_file(path: pathlib.Path, name: str) -> bytes | None:
    try:
        return read_regular_file(path, nofollow=True)
    except FileNotFoundError:
        return None
    except NotARegularFile as exc:
        raise StateFileUnreadable(f"{name} is not a regular file") from exc


# Input files in a shared data folder

# The largest input file read from a shared data folder
INPUT_MAX_BYTES = 128 << 20


_O_PATH = getattr(os, "O_PATH", 0)
# More folders above one than any real file system has: refused rather than walked
_WALK_MAX = 4096


def _folder_ids(folders) -> set[tuple[int, int]]:
    """(st_dev, st_ino) of each of ``folders`` that exists."""
    ids = set()
    for folder in folders:
        try:
            info = os.stat(folder)
        except (OSError, ValueError):
            continue
        ids.add((info.st_dev, info.st_ino))
    return ids


def _private_ids(extra=None) -> set[tuple[int, int]]:
    folders = [*_private_folders, *_no_follow_folders]
    if extra is not None:
        folders.append(extra)
    return _folder_ids(folders)


def _fd_within(dfd: int, ids: set[tuple[int, int]]) -> bool:
    """Whether the folder open as ``dfd`` is one of the folders ``ids`` or inside one:
    its own (dev, ino) and those of every folder above it, found by opening ``..`` from
    the descriptor (never a path, so a link swapped in meanwhile changes nothing). A
    walk that cannot go on counts as inside (refused)."""
    if not ids:
        return False
    cur = os.dup(dfd)
    try:
        info = os.fstat(cur)
        for _ in range(_WALK_MAX):
            if (info.st_dev, info.st_ino) in ids:
                return True
            try:
                parent = os.open(
                    "..", (_O_PATH or os.O_RDONLY) | _O_DIRECTORY | _O_CLOEXEC, dir_fd=cur
                )
            except OSError:
                return True
            os.close(cur)
            cur = parent
            above = os.fstat(cur)
            if (above.st_dev, above.st_ino) == (info.st_dev, info.st_ino):
                return False  # the root
            info = above
        return True
    finally:
        os.close(cur)


def _read_by_name(folder, name: str, avoid, max_size: int) -> bytes:
    """The bytes of the regular file ``name`` in ``folder``: the folder and the file are
    opened without following a link, the file without blocking. ``avoid``: a folder
    that ``folder`` must not turn out to be, nor be inside (the private folder; the
    registered private folders are avoided too). Raises FileNotFoundError,
    NotARegularFile or another OSError."""
    if not _DIR_FDS:  # Windows: the same rules, on paths (racy)
        if os.path.islink(folder):
            raise NotARegularFile("the data folder is a link")
        real = _norm(os.path.realpath(folder))
        avoided = [*_private_folders, *([_norm(os.path.realpath(avoid))] if avoid else [])]
        if any(_inside(private, real) for private in avoided):
            raise NotARegularFile("the data folder is the private folder")
        return read_regular_file(os.path.join(folder, name), nofollow=True, max_size=max_size)
    dfd = _open_input_folder(folder)
    try:
        if _fd_within(dfd, _private_ids(avoid)):
            raise NotARegularFile("the data folder is the private folder")
        flags = os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC
        try:
            fd = os.open(name, flags, dir_fd=dfd)
        except (FileNotFoundError, PermissionError):
            raise
        except OSError as exc:
            raise NotARegularFile(f"{name} is not a regular file") from exc
    finally:
        os.close(dfd)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise NotARegularFile(f"{name} is not a regular file")
        if info.st_size > max_size:
            raise FileTooLarge(f"{name} is too large")
        chunks, size = [], 0
        while chunk := os.read(fd, 1 << 20):
            size += len(chunk)
            if size > max_size:
                raise FileTooLarge(f"{name} is too large")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _open_input_folder(folder) -> int:
    """The data folder opened as a descriptor, without following a link in its place.
    FileNotFoundError, or NotARegularFile for a link or anything not a folder."""
    try:
        return os.open(folder, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise NotARegularFile("the data folder is a link or not a folder") from exc


def _input_name(emhass_conf: dict, path) -> str:
    """The name of ``path`` in the data folder; NotARegularFile when it is not one."""
    path = str(path)
    name = os.path.basename(path)
    if name in ("", ".", "..") or _norm(os.path.dirname(path) or ".") != _norm(
        input_dir(emhass_conf)
    ):
        raise NotARegularFile(f"{name or path} is not a file in the data folder")
    return name


def read_input(emhass_conf: dict, path, max_size: int = INPUT_MAX_BYTES) -> bytes:
    """The bytes of the input file ``path``, a file in the data folder. In a shared
    layout it is opened by name, never through a link, never blocking, a regular file
    of at most ``max_size`` bytes. Raises FileNotFoundError, NotARegularFile, OSError."""
    if not shared_layout(emhass_conf):
        return read_regular_file(path, nofollow=False)
    avoid = private_dir(emhass_conf)
    name = os.path.basename(str(path))
    try:
        name = _input_name(emhass_conf, path)
        return _read_by_name(input_dir(emhass_conf), name, avoid, max_size)
    except FileNotFoundError:
        raise
    except InputFileRefused:
        raise
    except NotARegularFile as exc:
        raise InputFileRefused(str(exc)) from exc
    except PermissionError as exc:
        raise InputFileRefused(f"{name} cannot be read") from exc


def input_source(emhass_conf: dict, path):
    """What pandas reads an input CSV file from: ``path`` itself in the default layout
    (as before), the file's bytes read with read_input in a shared layout (which raises
    InputFileRefused for a file it does not read)."""
    if not shared_layout(emhass_conf):
        return path
    return io.BytesIO(read_input(emhass_conf, path))


def input_file_exists(emhass_conf: dict, path) -> bool:
    """Whether the input file ``path`` is there (in a shared layout: as a name in the data
    folder, whatever it is, looked up through the opened folder without following a
    link; read_input decides whether it can be read). False when the data folder is a
    link, not a folder, or the private folder or inside it."""
    if not shared_layout(emhass_conf):
        return os.path.isfile(path)
    try:
        name = _input_name(emhass_conf, path)
    except NotARegularFile:
        return False
    folder = input_dir(emhass_conf)
    if not _DIR_FDS:
        return os.path.lexists(os.path.join(folder, name))
    try:
        dfd = _open_input_folder(folder)
    except OSError:
        return False
    try:
        if _fd_within(dfd, _private_ids(private_dir(emhass_conf))):
            return False
        os.stat(name, dir_fd=dfd, follow_symlinks=False)
    except OSError:
        return False
    finally:
        os.close(dfd)
    return True


# Private files


# The mode of a file others may read as before (less the umask)
SHARED_MODE = 0o666


def replace_whole_sync(
    path, content: bytes, mode: int = 0o600, before_replace=None, mtime_ns: int | None = None
) -> None:
    """Write ``content`` to ``path``, replacing it whole: a new temporary file (a random
    name, created exclusively, never through a link), then ``os.replace``, which
    replaces a link in place of the file rather than following it. The temporary file
    is removed when anything fails. ``before_replace`` runs before every replace attempt;
    raising from it leaves ``path`` as it was. ``mtime_ns``, when given, is set as the
    file's write time."""
    path = pathlib.Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    fd = os.open(
        tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC | _O_BINARY, mode
    )
    try:
        try:
            view = memoryview(content)
            while view:
                view = view[os.write(fd, view) :]
            if os.name == "posix" and not mode & 0o077:
                os.fchmod(fd, mode)  # owner only, whatever the umask or an inherited ACL
        finally:
            os.close(fd)
        if mtime_ns is not None:
            os.utime(tmp, ns=(mtime_ns, mtime_ns))
        _replace_retrying(tmp, path, before_replace)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_private_sync(path: pathlib.Path, content: bytes) -> None:
    """Write ``content`` to ``path`` with mode 0600, replacing it whole (replace_whole_sync)."""
    replace_whole_sync(path, content, 0o600)


def _replace_retrying(src, dst, before_replace=None) -> None:
    for attempt in range(REPLACE_RETRIES + 1):
        if before_replace is not None:
            before_replace()
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            # Windows: a reader holds the file open for a moment (runs in a thread)
            if os.name != "nt" or attempt == REPLACE_RETRIES:
                raise
            time.sleep(0.05)


def _open_write_folder(folder: str, name: str) -> int:
    """The folder of a file EMHASS writes outside its private folder, opened as a
    descriptor without following a link in its place. SharedFolderWrite when it is a
    link or not a folder."""
    try:
        dfd = os.open(folder, (_O_PATH or os.O_RDONLY) | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise SharedFolderWrite(f"{name} was not written: its folder changed") from exc
    if not stat.S_ISDIR(os.fstat(dfd).st_mode):  # O_PATH opens a link itself
        os.close(dfd)
        raise SharedFolderWrite(f"{name} was not written: its folder changed")
    return dfd


def _keep_owner_and_mode(dfd: int, name: str, fd: int, keep_owner: bool) -> None:
    """Give the new file the mode (and with ``keep_owner`` the owner) of the regular file
    ``name`` it replaces in the folder ``dfd``, as an in-place rewrite kept them. Best
    effort."""
    try:
        old = os.stat(name, dir_fd=dfd, follow_symlinks=False)
    except OSError:
        return
    if not stat.S_ISREG(old.st_mode):
        return
    if keep_owner:
        try:
            os.fchown(fd, old.st_uid, old.st_gid)
        except OSError:
            pass
    try:
        os.fchmod(fd, stat.S_IMODE(old.st_mode) & 0o777)
    except OSError:
        pass


def replace_outside_private(
    path,
    content: bytes,
    keep_owner: bool = True,
    before_replace=None,
    mtime_ns: int | None = None,
) -> None:
    """Replace the file ``path``, outside every private folder, with ``content``, whole.

    As before, a link at ``path`` is followed once (its target is the file replaced).
    The target's folder is then opened as a descriptor without following a link, and
    refused (SharedFolderWrite) when it is a private folder or inside one: its own
    (dev, ino) and those above it are compared, from the descriptor. The temporary file
    is created in that folder through the descriptor (exclusively, never through a
    link) and renamed over the file there, so a folder or link swapped in meanwhile is
    never written through. ``before_replace``, when given, is called after the temporary
    file is written, immediately before the rename; raising from it leaves the file as
    it was. ``mtime_ns``, when given, is set as the file's write time. POSIX with folder
    descriptors only (guards_outside_writes)."""
    target = os.path.realpath(str(path))
    check_link_target(path, target)
    folder, name = os.path.split(target)
    dfd = _open_write_folder(folder, os.path.basename(str(path)))
    try:
        if _fd_within(dfd, _private_ids()):
            raise SharedFolderWrite(
                f"{os.path.basename(str(path))} was not written: its folder is EMHASS's "
                "private folder or inside it"
            )
        tmp = f".{name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        fd = os.open(
            tmp,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC,
            SHARED_MODE,
            dir_fd=dfd,
        )
        try:
            try:
                view = memoryview(content)
                while view:
                    view = view[os.write(fd, view) :]
                _keep_owner_and_mode(dfd, name, fd, keep_owner)
                if mtime_ns is not None:
                    os.utime(fd, ns=(mtime_ns, mtime_ns))
            finally:
                os.close(fd)
            if before_replace is not None:
                before_replace()
            os.replace(tmp, name, src_dir_fd=dfd, dst_dir_fd=dfd)
        except BaseException:
            try:
                os.unlink(tmp, dir_fd=dfd)
            except OSError:
                pass
            raise
    finally:
        os.close(dfd)


# The first byte of a file rewritten in place while it is rewritten (_rewrite_open_file):
# no JSON document starts with a NUL, in any encoding a reader decodes it with
_IN_PLACE_INVALID = b"\x00"
# The pause after that byte is written, before the rest of the file changes
_IN_PLACE_SETTLE_S = 0.05


def write_in_place_outside_private(path, content: bytes) -> None:
    """Write ``content`` over the file ``path`` in place, for a file that cannot be
    replaced whole: a file bind-mounted on its own (renaming over it fails with EBUSY).

    Only an existing regular file with one name is written; anything else is refused
    with SharedFolderWrite: a link at ``path`` (never followed, even one pointing
    elsewhere in the same shared folder: a bind-mounted file is a regular file, not a
    link), a folder, a FIFO, a socket, a device, a file with a second (hard) link.
    With folder descriptors (POSIX) the folder holding the file is opened without
    following a link in its place (a folder link there is refused wherever it points,
    into /share too) and refused when it is a private folder or inside one, compared
    from the descriptor (so a link higher up the path that leads into the private
    folder is refused as well), and the file is opened through it with O_NOFOLLOW, so a
    link swapped in after any check is never written through. Without folder descriptors (Windows) the same checks are made
    on paths (racy), as for the other writes there. FileNotFoundError when the file is
    not there (it is never created).

    The file is first made unparsable (its first byte), then the rest of the new content
    is written, the file cut to its length and the first byte written last
    (_rewrite_open_file): a stop or an error part way through, at any file size, leaves
    a config.json that does not parse (as an empty one did before), never a mix of the
    old and new configurations that parses. A read made meanwhile sees the old file,
    the new one or one that does not parse."""
    name = os.path.basename(str(path))
    if not _DIR_FDS:
        if os.path.islink(path):
            raise SharedFolderWrite(f"{name} was not written: it is a link")
        check_link_target(path, os.path.realpath(path))
        try:
            f = open(path, "r+b")  # noqa: SIM115 - never creates the file
        except (IsADirectoryError, PermissionError) as exc:
            if os.path.isdir(path):  # Windows answers PermissionError for a folder
                raise SharedFolderWrite(
                    f"{name} was not written: it is not a regular file"
                ) from exc
            raise
        with f:
            _rewrite_open_file(f.fileno(), content, name)
        return
    folder = os.path.dirname(os.path.abspath(str(path)))
    dfd = _open_write_folder(folder, name)
    try:
        if _fd_within(dfd, _private_ids()):
            raise SharedFolderWrite(
                f"{name} was not written: its folder is EMHASS's private folder or inside it"
            )
        try:
            fd = os.open(name, os.O_WRONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC, dir_fd=dfd)
        except FileNotFoundError:
            raise
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.EMLINK):
                raise SharedFolderWrite(f"{name} was not written: it is a link") from exc
            if exc.errno == errno.EROFS:  # mounted read-only (docker run -v ...:ro)
                raise SharedFolderWrite(f"{name} was not written: it is read-only") from exc
            # ENXIO: a FIFO without a reader, a socket; EISDIR: a folder
            if exc.errno in (errno.ENXIO, errno.EISDIR, errno.ENODEV, errno.EOPNOTSUPP):
                raise SharedFolderWrite(
                    f"{name} was not written: it is not a regular file"
                ) from exc
            raise
    finally:
        os.close(dfd)
    try:
        _rewrite_open_file(fd, content, name)
    finally:
        os.close(fd)


def _write_at(fd: int, offset: int, data: bytes) -> None:
    os.lseek(fd, offset, os.SEEK_SET)
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


_SYNC_UNSUPPORTED = {
    getattr(errno, code) for code in ("EINVAL", "ENOTSUP", "EOPNOTSUPP") if hasattr(errno, code)
}


def _sync(fd: int) -> None:
    """fsync, so what was written so far reaches the disk before the next step; skipped
    where the file system has no fsync."""
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _SYNC_UNSUPPORTED:
            raise


def _rewrite_open_file(fd: int, content: bytes, name: str) -> None:
    """Write ``content`` over the open regular file ``fd`` in place, so that no state of
    the file on the way, seen by a reader or left by a stop, parses as JSON unless it is
    the old content or the new one:

    1. the first byte becomes _IN_PLACE_INVALID (a NUL: no JSON document starts with
       it), synced, then a pause of _IN_PLACE_SETTLE_S so that a read that began before
       (and took the old first byte) has ended;
    2. the new content from its second byte on is written from offset 1;
    3. the file is cut to the new length, synced;
    4. the new first byte is written, synced.

    Until step 4 the first byte is the NUL, whatever the sizes (a file over 1 MiB too):
    a stop or an error at any point before it leaves a file that does not parse, which
    EMHASS reads at start as it always read an empty or broken config.json. After step 4
    the file is the new content. Only a single read that lasts from before step 1 until
    after step 2 begins (longer than the pause) can see a mix (docs/mlregressor.md states the limit)."""
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode):
        raise SharedFolderWrite(f"{name} was not written: it is not a regular file")
    if info.st_nlink == 0:
        raise SharedFolderWrite(
            f"{name} was not written: the file mounted here was replaced or removed on the "
            "host (it has no name any more); restart the container"
        )
    if info.st_nlink > 1:
        raise SharedFolderWrite(f"{name} was not written: it has another name (a hard link)")
    if not content:
        os.ftruncate(fd, 0)
        return
    _write_at(fd, 0, _IN_PLACE_INVALID)
    _sync(fd)
    time.sleep(_IN_PLACE_SETTLE_S)
    _write_at(fd, 1, content[1:])
    os.ftruncate(fd, len(content))
    _sync(fd)
    _write_at(fd, 0, content[:1])
    _sync(fd)


async def write_private(path: pathlib.Path, content: bytes) -> None:
    await asyncio.to_thread(_write_private_sync, path, content)


def params_content(config_path, params: dict) -> bytes:
    """What ``params.json`` holds: the params and the config.json they were built with.
    Raises orjson.JSONEncodeError for params that are not data."""
    return orjson.dumps(
        {"config_path": str(config_path) if config_path else None, "params": params}
    )


async def write_params(emhass_conf: dict, config_path, params: dict) -> None:
    await write_private(params_path(emhass_conf), params_content(config_path, params))


def _read_params_sync(emhass_conf: dict) -> dict | None:
    content = _read_state_file(params_path(emhass_conf), PARAMS_FILE)
    if content is None:
        return None
    try:
        saved = orjson.loads(content)
    except orjson.JSONDecodeError as exc:
        raise StateFileUnreadable(f"{PARAMS_FILE} is not valid JSON") from exc
    if not isinstance(saved, dict) or not isinstance(saved.get("params"), dict):
        raise StateFileUnreadable(f"{PARAMS_FILE} does not hold a configuration")
    return saved["params"]


async def read_params(emhass_conf: dict) -> dict | None:
    """The saved params, or None when there are none.
    Raises StateFileUnreadable and OSError."""
    return await asyncio.to_thread(_read_params_sync, emhass_conf)


def read_params_now(emhass_conf: dict) -> dict | None:
    """read_params, for code that is not async."""
    return _read_params_sync(emhass_conf)


# The servers each stored database login and remote solver token may go to (see
# emhass.server_pins). Kept in the private folder, never in a data folder moved to /share.
PINS_FILE = "server_pins.json"
PINS_MAX_BYTES = 1 << 20
PINS_VERSION = 1


def pins_path(emhass_conf: dict) -> pathlib.Path:
    return private_dir(emhass_conf) / PINS_FILE


def read_pins_now(emhass_conf: dict) -> dict | None:
    """The record of confirmed servers, or None when there is none.

    Raises StateFileUnreadable when the file as a whole cannot be used: a link, a folder or
    not a regular file, larger than PINS_MAX_BYTES, not JSON, or not the shape of version
    1 (an object with the int "version" 1, a bool "config_from_share" and an object
    "pins"), or when it cannot be opened. Single entries are never checked here."""
    path = pins_path(emhass_conf)
    try:
        content = read_regular_file(path, nofollow=True, max_size=PINS_MAX_BYTES)
    except FileNotFoundError:
        return None
    except FileTooLarge as exc:
        raise StateFileUnreadable(f"{PINS_FILE} is too large") from exc
    except NotARegularFile as exc:
        raise StateFileUnreadable(f"{PINS_FILE} is not a regular file") from exc
    except OSError as exc:
        raise StateFileUnreadable(f"{PINS_FILE} cannot be opened") from exc
    try:
        record = orjson.loads(content)
    except orjson.JSONDecodeError as exc:
        raise StateFileUnreadable(f"{PINS_FILE} is not valid JSON") from exc
    version = record.get("version") if isinstance(record, dict) else None
    if (
        not isinstance(record, dict)
        or isinstance(version, bool)
        or not isinstance(version, int)
        or version != PINS_VERSION
        or not isinstance(record.get("config_from_share"), bool)
        or not isinstance(record.get("pins"), dict)
    ):
        raise StateFileUnreadable(f"{PINS_FILE} does not hold a record of servers")
    return record


def pins_content(record: dict) -> bytes:
    """What ``server_pins.json`` holds for ``record``. ValueError when it would be larger
    than PINS_MAX_BYTES (it could not be read back)."""
    content = orjson.dumps(record, option=orjson.OPT_SORT_KEYS)
    if len(content) > PINS_MAX_BYTES:
        raise ValueError(f"{PINS_FILE} would be too large")
    return content


def write_pins(emhass_conf: dict, record: dict) -> None:
    """Replace ``server_pins.json`` whole, mode 0600 (replace_whole_sync). Raises
    ValueError for a record over PINS_MAX_BYTES and OSError when it cannot be written."""
    _write_private_sync(pins_path(emhass_conf), pins_content(record))


async def write_injection(emhass_conf: dict, injection_dict: dict) -> None:
    """Save the results page's parts: a dict of HTML strings."""
    content = orjson.dumps({str(k): str(v) for k, v in injection_dict.items()})
    await write_private(injection_path(emhass_conf), content)


def _read_injection_sync(emhass_conf: dict) -> dict | None:
    content = _read_state_file(injection_path(emhass_conf), INJECTION_FILE)
    if content is None:
        return None
    try:
        saved = orjson.loads(content)
    except orjson.JSONDecodeError as exc:
        raise StateFileUnreadable(f"{INJECTION_FILE} is not valid JSON") from exc
    if not isinstance(saved, dict) or not all(isinstance(v, str) for v in saved.values()):
        raise StateFileUnreadable(f"{INJECTION_FILE} does not hold a results page")
    return saved


async def read_injection(emhass_conf: dict) -> dict | None:
    """The saved results page's parts, None when there are none.
    Raises StateFileUnreadable for a file that is not a dict of strings."""
    return await asyncio.to_thread(_read_injection_sync, emhass_conf)


def remove_legacy_files(emhass_conf: dict, logger: logging.Logger) -> None:
    """Delete the pickled params and results page an older version left in the data
    folder (and the private folder). Neither is read any more; params.pkl holds the Home
    Assistant token in clear. Only these two names are removed (unlink never follows a
    link in place of the file): the one change EMHASS makes in a shared data folder. A
    data folder outside the private folder is opened without following a link in its
    place (on Windows: left alone when it is a link, judged on the path), so a link
    there never leads the deletion into another folder."""
    remove_stale_temporaries(emhass_conf)
    private = _private(emhass_conf)
    folders = [private_dir(emhass_conf), input_dir(emhass_conf)]
    seen = set()
    for folder in folders:
        if _norm(folder) in seen:
            continue
        seen.add(_norm(folder))
        outside = not _within(_norm(folder), private)
        for name in (LEGACY_PARAMS_FILE, LEGACY_INJECTION_FILE):
            try:
                if outside:
                    _unlink_in_folder(folder, name)
                else:
                    (folder / name).unlink()  # a link is removed, not followed
            except FileNotFoundError:
                continue
            except NotARegularFile:
                logger.warning(
                    "The data folder is a link or not a folder, so %s and %s, which this "
                    "version no longer reads, were not deleted there. Delete %s and %s "
                    "in that folder by hand: %s can hold the Home Assistant token",
                    LEGACY_PARAMS_FILE,
                    LEGACY_INJECTION_FILE,
                    LEGACY_PARAMS_FILE,
                    LEGACY_INJECTION_FILE,
                    LEGACY_PARAMS_FILE,
                )
                break
            except OSError as exc:
                logger.warning(
                    "Could not delete %s, which this version no longer reads (%s)",
                    name,
                    type(exc).__name__,
                )
                continue
            logger.info(
                "Deleted %s from an older version: this version keeps that state as JSON in "
                "the private folder",
                name,
            )


def _unlink_in_folder(folder, name: str) -> None:
    """Remove ``name`` (a link in its place is removed itself) from ``folder``, opened
    without following a link in its place. NotARegularFile when ``folder`` is a link or
    not a folder; FileNotFoundError when either is missing."""
    if not _DIR_FDS:  # Windows: the same rule, on the path (racy)
        if os.path.islink(folder) or getattr(os.path, "isjunction", lambda _: False)(folder):
            raise NotARegularFile("the data folder is a link")
        os.unlink(os.path.join(folder, name))
        return
    try:
        dfd = os.open(folder, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise NotARegularFile("the data folder is a link or not a folder") from exc
        raise
    try:
        os.unlink(name, dir_fd=dfd)
    finally:
        os.close(dfd)


STALE_TEMPORARY_S = 3600


def remove_stale_temporaries(emhass_conf: dict) -> None:
    """Best effort: delete the temporary files of params.json, injection_dict.json,
    server_pins.json and the key that a killed process left in the private folder (older
    than an hour, so a worker writing one right now keeps it)."""
    try:
        folder = private_dir(emhass_conf)
        for name in (PARAMS_FILE, INJECTION_FILE, KEY_FILE, PINS_FILE):
            for pattern in (f"{name}.*.tmp", f".{name}.*.tmp"):
                for leftover in folder.glob(pattern):
                    if time.time() - leftover.lstat().st_mtime > STALE_TEMPORARY_S:
                        leftover.unlink()
    except OSError:
        pass


class SharedFolderWrite(OSError):
    """A write into a data folder that is not the private folder: EMHASS makes none."""


async def write_data_file(emhass_conf: dict, path, content: bytes) -> None:
    """Replace the file ``path`` in the folder EMHASS keeps its files in with ``content``,
    whole. In a shared layout that is the private folder: never through a link. A path
    outside it, or a conf that keeps EMHASS's files in a shared data folder (one
    settle_layout did not settle), gets SharedFolderWrite: nothing is written there."""
    if shared_layout(emhass_conf):
        if not _own_file(path, emhass_conf):
            raise SharedFolderWrite(
                "EMHASS writes nothing into a data folder that is not its private folder"
            )
        await asyncio.to_thread(replace_whole_sync, path, content)
    else:
        from emhass.utils import replace_file  # noqa: PLC0415 - utils imports this module

        await replace_file(path, content)


def empty_entities_folder(emhass_conf: dict, log: logging.Logger) -> pathlib.Path:
    """Delete the files in EMHASS's entities folder (start-up). A link in place of the
    folder is removed, never listed; a link inside it is removed itself; folders in it
    are left alone. A file that cannot be removed is skipped (one warning)."""
    ent_path = data_dir(emhass_conf) / ENTITIES_FOLDER
    if _DIR_FDS:
        return _empty_entities_by_fd(ent_path, log)
    try:
        if os.path.islink(ent_path):
            os.unlink(ent_path)
            log.warning("entities was a link; the link was removed")
            return ent_path
        entries = list(os.scandir(ent_path))
    except FileNotFoundError:
        return ent_path
    except OSError as exc:
        log.warning("The entities folder could not be emptied (%s)", type(exc).__name__)
        return ent_path
    skipped = 0
    for entry in entries:
        try:
            if not entry.is_dir(follow_symlinks=False):
                os.unlink(entry.path)
        except FileNotFoundError:
            continue
        except OSError:
            skipped += 1  # turned into a folder meanwhile, say
    if skipped:
        log.warning("%d entries in the entities folder could not be deleted", skipped)
    return ent_path


def _empty_entities_by_fd(ent_path: pathlib.Path, log: logging.Logger) -> pathlib.Path:
    """empty_entities_folder through a folder descriptor: the folder is opened without
    following a link (a link in its place is removed), listed and emptied by name in
    that descriptor, so a folder swapped for a link meanwhile is never emptied."""
    try:
        dfd = os.open(ent_path, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC)
    except FileNotFoundError:
        return ent_path
    except OSError as exc:
        if os.path.islink(ent_path):
            try:
                os.unlink(ent_path)
            except OSError:
                pass
            log.warning("entities was a link; the link was removed")
        else:
            log.warning("The entities folder could not be emptied (%s)", type(exc).__name__)
        return ent_path
    skipped = 0
    try:
        with os.scandir(dfd) as entries:
            names = [e.name for e in entries if not e.is_dir(follow_symlinks=False)]
        for name in names:
            try:
                os.unlink(name, dir_fd=dfd)
            except FileNotFoundError:
                continue
            except OSError:
                skipped += 1  # turned into a folder meanwhile, say
    except OSError as exc:
        log.warning("The entities folder could not be emptied (%s)", type(exc).__name__)
    finally:
        os.close(dfd)
    if skipped:
        log.warning("%d entries in the entities folder could not be deleted", skipped)
    return ent_path


# Log files


def _open_log_fd(path: str, flags: int) -> int:
    """Open the log file ``path`` without following a link and without blocking; anything
    that is not a regular file is refused: NotARegularFile."""
    flags |= _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC | _O_BINARY
    refused = NotARegularFile(f"{os.path.basename(path)} is not a regular file")
    if _O_NOFOLLOW == 0 and os.path.islink(path):  # Windows
        raise refused
    try:
        fd = os.open(path, flags, 0o600)
    except FileNotFoundError:
        raise
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.EMLINK, errno.ENXIO, errno.EISDIR):
            raise refused from exc
        raise
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise refused
    return fd


class DataFolderFileHandler(logging.FileHandler):
    """A FileHandler for a log file EMHASS keeps (the action log, the command line's log).
    With ``no_follow`` (the private folder of a shared layout) the file is opened without
    following a link, and only a regular file is written."""

    def __init__(
        self, filename, no_follow: bool, mode="a", encoding=None, delay=False, errors=None
    ):
        self._no_follow = no_follow
        super().__init__(filename, mode=mode, encoding=encoding, delay=delay, errors=errors)

    def _open(self):
        if not self._no_follow:
            return super()._open()
        flags = os.O_WRONLY | os.O_CREAT | (os.O_APPEND if "a" in self.mode else os.O_TRUNC)
        fd = _open_log_fd(self.baseFilename, flags)
        return os.fdopen(fd, "a", encoding=self.encoding, errors=self.errors)

    def open_for_update(self):
        """The log file opened again, binary, for reading and writing in place (to cut
        it back), the way _open opens it: with ``no_follow`` never through a link, and
        only a regular file (NotARegularFile)."""
        if not self._no_follow:
            return open(self.baseFilename, "rb+")
        return os.fdopen(_open_log_fd(self.baseFilename, os.O_RDWR), "rb+")


def empty_log_file(path) -> None:
    """Empty the log file ``path`` without following a link. Nothing when it does not exist."""
    try:
        fd = _open_log_fd(str(path), os.O_WRONLY)
    except FileNotFoundError:
        return
    try:
        os.ftruncate(fd, 0)
    finally:
        os.close(fd)


def log_file_handler(path, emhass_conf: dict, log: logging.Logger, handler_class=None):
    """A DataFolderFileHandler (or ``handler_class``, a subclass of it) for ``path``, or
    None (one ERROR, the log goes to the console only) when the file cannot be opened: a
    folder in its place, say."""
    # Any shared layout, settled or not: the decision is the conf's, not module state
    no_follow = shared_layout(emhass_conf)
    try:
        return (handler_class or DataFolderFileHandler)(str(path), no_follow)
    except OSError as exc:
        log.error(
            "The log file %s could not be opened (%s); logging to the console only",
            os.path.basename(str(path)),
            type(exc).__name__,
        )
        return None


# Signed pickles

_keys: dict[str, bytes] = {}


def _read_key(path: pathlib.Path) -> bytes | None:
    """The key in ``path``; None when there is no file. Raises SigningKeyUnusable for a
    file that is not a key: empty, too short or long, not hex, a link, a folder, unreadable."""
    try:
        text = read_regular_file(path, nofollow=True, max_size=_KEY_FILE_MAX)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SigningKeyUnusable(KEY_UNUSABLE_TEXT) from exc
    try:
        key = bytes.fromhex(text.decode("ascii").strip())
    except ValueError:  # UnicodeDecodeError is one
        key = b""
    if len(key) != 32:
        raise SigningKeyUnusable(KEY_UNUSABLE_TEXT)
    return key


def _make_key(path: pathlib.Path) -> bytes:
    """Create the key file once. Two processes starting together both end up with
    the one that was linked first: a key is never replaced."""
    key = secrets.token_bytes(32)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC, 0o600)
    except OSError as exc:
        raise SigningKeyUnusable(NO_PRIVATE_FOLDER_TEXT) from exc
    try:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(key.hex())
        os.chmod(tmp, 0o600)
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        except (OSError, NotImplementedError):
            # A file system without hard links: create it exclusively, in one write
            try:
                fd2 = os.open(
                    path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC, 0o600
                )
            except FileExistsError:
                pass
            else:
                try:
                    os.write(fd2, key.hex().encode("ascii"))
                finally:
                    os.close(fd2)
    finally:
        os.remove(tmp)
    # No waiting: a key made by another process is complete once it is visible
    found = _read_key(path)
    if found is None:
        raise SigningKeyUnusable(KEY_UNUSABLE_TEXT)
    return found


def signing_key(emhass_conf: dict) -> bytes:
    """This EMHASS's key. Raises SigningKeyUnusable (an UntrustedPickle) when the key
    file is not a key or the private folder is missing."""
    path = private_dir(emhass_conf) / KEY_FILE
    cache_key = _norm(path)
    key = _keys.get(cache_key)
    if key is None:
        if not os.path.isdir(private_dir(emhass_conf)):
            raise SigningKeyUnusable(NO_PRIVATE_FOLDER_TEXT)
        key = _read_key(path) or _make_key(path)
        _keys[cache_key] = key  # only a usable key is kept
    return key


def ensure_signing_key(emhass_conf: dict, log: logging.Logger) -> bool:
    """Read or make the key at start, so the first request does not, and say plainly
    when it cannot be used. False when it cannot."""
    try:
        signing_key(emhass_conf)
    except SigningKeyUnusable as exc:
        log.error("%s", exc)
        return False
    return True


def _tag(key: bytes, kind: str, payload: bytes) -> bytes:
    return hmac.new(key, kind.encode("ascii") + b"\0" + payload, hashlib.sha256).digest()


def dumps_signed(obj, kind: str, emhass_conf: dict) -> bytes:
    """``obj`` pickled, with this EMHASS's tag for ``kind`` after it.
    Raises SigningKeyUnusable."""
    payload = pickle.dumps(obj, pickle.HIGHEST_PROTOCOL)
    return payload + _TRAILER_MAGIC + _tag(signing_key(emhass_conf), kind, payload)


async def save_signed(obj, kind: str, emhass_conf: dict, path, log: logging.Logger) -> bool:
    """Pickle ``obj``, sign it and write it to ``path`` (write_data_file), whole.
    A key that cannot be used, or a file that cannot be written, is logged with a
    fixed text and the save is skipped: False."""
    name = os.path.basename(str(path))
    try:
        content = dumps_signed(obj, kind, emhass_conf)
    except SigningKeyUnusable as exc:
        log.error("%s was not saved: %s", name, exc)
        return False
    try:
        await write_data_file(emhass_conf, path, content)
    except (NotARegularFile, SharedFolderWrite) as exc:
        log.error("%s was not saved: %s", name, exc)
        return False
    except OSError as exc:
        log.error("%s could not be saved (%s)", name, type(exc).__name__)
        return False
    return True


def loads_trusted(content: bytes, kind: str, emhass_conf: dict, name: str, unsigned_ok=None):
    """Unpickle ``content``, read from the file ``name``, if EMHASS may.

    Raises UntrustedPickle (an UnpicklingError) with a fixed message naming the file
    when it may not: a tag that does not match (or a key that cannot be used), or no
    tag where untagged files are not trusted (``unsigned_ok``; by default: anywhere but
    the private folder) and content that is not one of the shipped history pickles."""
    name = os.path.basename(str(name))
    if len(content) >= _TRAILER_LEN and content[-_TRAILER_LEN:-_TAG_LEN] == _TRAILER_MAGIC:
        payload, tag = content[:-_TRAILER_LEN], content[-_TAG_LEN:]
        if not hmac.compare_digest(tag, _tag(signing_key(emhass_conf), kind, payload)):
            raise UntrustedPickle(
                f"{name} was not loaded: its signature does not match this EMHASS's key"
            )
        return pickle.loads(payload)
    if unsigned_ok is None:
        unsigned_ok = unsigned_allowed(emhass_conf)
    if unsigned_ok or (
        kind == KIND_HISTORY and hashlib.sha256(content).hexdigest() in SHIPPED_PICKLE_SHA256
    ):
        return pickle.loads(content)
    raise UntrustedPickle(
        f"{name} was not loaded: it is not signed by this EMHASS, and it is not in EMHASS's "
        "private folder"
    )


def _registered_forms(folder: str) -> tuple[str, ...]:
    """``folder`` (a comparable string) and, when it is a registered private folder or
    inside one, the same place under the real path found when that folder was registered
    (register_private, note_layout). Nothing is resolved here."""
    forms = [folder]
    for registered in (_private_folders, _no_follow_folders):
        if len(registered) != 2:
            continue
        written, resolved = registered
        if _inside(written, folder):
            rest = os.path.relpath(folder, written)
            forms.append(resolved if rest == os.curdir else os.path.join(resolved, rest))
    return tuple(dict.fromkeys(forms))


def _own_file(path, emhass_conf: dict) -> bool:
    """Whether ``path`` is in the folder EMHASS keeps its files in, and that folder is the
    private folder (or inside it): only there is an untagged pickle trusted. Whether that
    folder is the private one is decided by strings, as unsigned_allowed. Once a private
    folder is registered, neither ``path`` nor that folder is resolved here: ``path`` is in
    that folder as configured or in the real folder found at start (utils.data_file_path
    names files through the real folder), whether or not ``emhass_conf`` carries
    ``private_path``, so a link repointed after registration leads to a folder that is not
    EMHASS's own. Only when no folder is registered, or for a ``data_path``-only caller
    using a different folder outside the registered one, is ``data_path`` also accepted as
    it resolves now."""
    if not unsigned_allowed(emhass_conf):
        return False
    folder = _norm(os.path.dirname(str(path)) or ".")
    own_dir = _norm(data_dir(emhass_conf))
    registered = bool(_private_folders or _no_follow_folders)
    if not registered or (emhass_conf.get("private_path") is None and not _in_private(own_dir)):
        forms = _as_written_and_resolved(own_dir)
    else:
        forms = _registered_forms(own_dir)
    return any(_within(folder, own) for own in forms)


# The largest pickle EMHASS reads from its own folder (models, the weather cache): far
# above any model it fits, so a larger file is not one it wrote
PICKLE_MAX_BYTES = 512 << 20
PICKLE_TOO_LARGE = "it is larger than 512 MiB, the most EMHASS reads for a model or cache"


def load_trusted_now(path, kind: str, emhass_conf: dict):
    """Read the file ``path`` that EMHASS keeps and unpickle it with loads_trusted. A file
    that is not a regular one (or, in a shared layout, a link) is refused:
    UntrustedPickle. An untagged file is trusted only in EMHASS's own private folder
    (_own_file). FileNotFoundError passes through."""
    name = os.path.basename(str(path))
    try:
        content = read_regular_file(
            path, nofollow=shared_layout(emhass_conf), max_size=PICKLE_MAX_BYTES
        )
    except FileTooLarge as exc:
        raise UntrustedPickle(f"{name} was not loaded: {PICKLE_TOO_LARGE}") from exc
    except NotARegularFile as exc:
        raise UntrustedPickle(f"{name} was not loaded: it is not a regular file") from exc
    return loads_trusted(content, kind, emhass_conf, name, _own_file(path, emhass_conf))


async def load_trusted_file(path, kind: str, emhass_conf: dict):
    """load_trusted_now, read in a thread. The unpickling runs in the caller."""
    name = os.path.basename(str(path))
    try:
        content = await asyncio.to_thread(
            read_regular_file,
            path,
            nofollow=shared_layout(emhass_conf),
            max_size=PICKLE_MAX_BYTES,
        )
    except FileTooLarge as exc:
        raise UntrustedPickle(f"{name} was not loaded: {PICKLE_TOO_LARGE}") from exc
    except NotARegularFile as exc:
        raise UntrustedPickle(f"{name} was not loaded: it is not a regular file") from exc
    return loads_trusted(content, kind, emhass_conf, name, _own_file(path, emhass_conf))


# The largest history pickle read from a shared data folder
HISTORY_MAX_BYTES = 64 << 20


async def load_history(emhass_conf: dict, name: str):
    """A history pickle (long_train_data.pkl, test_df_final.pkl, the ML fit's file):
    from the folder EMHASS keeps its files in, as before. In a shared layout, when it is
    not there, from the data folder, where only a shipped one (by its SHA-256) or one
    signed by this EMHASS is loaded. FileNotFoundError when it is in neither.
    Raises UntrustedPickle."""
    name = os.path.basename(str(name))
    try:
        return await load_trusted_file(data_dir(emhass_conf) / name, KIND_HISTORY, emhass_conf)
    except FileNotFoundError:
        if not shared_layout(emhass_conf):
            raise
    path = input_dir(emhass_conf) / name
    try:
        content = await asyncio.to_thread(read_input, emhass_conf, path, HISTORY_MAX_BYTES)
    except NotARegularFile as exc:
        raise UntrustedPickle(f"{name} was not loaded: it is not a regular file") from exc
    return loads_trusted(content, KIND_HISTORY, emhass_conf, name, unsigned_ok=False)


# Files an older EMHASS kept in the data folder, which a shared layout no longer uses
_LEFTOVER_SUFFIXES = ("_mlf.pkl", "_mlr.pkl")
_LEFTOVER_PREFIXES = ("opt_res_", "debug-", "cached-open-meteo-")
_LEFTOVER_NAMES = frozenset(
    {
        "adjust_pv_regressor.pkl",
        "weather_forecast_data.pkl",
        "action_logs.txt",
        "logger_emhass.log",
        "last_run.json",
        "plan_latest.json",
        "battery_identification.json",
        "coordinator_remote_commits.json",
        "participant_commits.json",
        "participant_plans",
        ENTITIES_FOLDER,
        INJECTION_FILE,
        PARAMS_FILE,
        KEY_FILE,
    }
)
_LISTED_MAX = 20


def _leftover(name: str) -> bool:
    return (
        name in _LEFTOVER_NAMES
        or name.endswith(_LEFTOVER_SUFFIXES)
        or (name.startswith(_LEFTOVER_PREFIXES) and name.endswith((".csv", ".json")))
    )


def leftover_files(emhass_conf: dict) -> list[str]:
    """The names in a shared data folder of files EMHASS kept there before and no longer
    reads or writes there (by name only: nothing is opened or followed). Empty in the
    default layout."""
    if not shared_layout(emhass_conf):
        return []
    try:
        with os.scandir(input_dir(emhass_conf)) as entries:
            return sorted(e.name for e in entries if _leftover(e.name))
    except OSError:
        return []


def warn_leftover_files(
    emhass_conf: dict,
    log: logging.Logger,
    imported: list[str] | None = None,
    refused: list[str] | None = None,
) -> None:
    """At start in a shared layout: name what EMHASS no longer reads from or writes to the
    data folder, and what to do. ``imported``, ``refused``: the results files the one-time
    import (import_previous_results) took over and did not."""
    names = leftover_files(emhass_conf)
    if not names and not refused:
        return
    # Names a writer of the folder chose: printable ASCII only, and a bounded list
    shown = [n for n in names if n.isascii() and n.isprintable()][:_LISTED_MAX]
    more = len(names) - len(shown)
    if refused:
        taken = (
            "These results files were NOT taken over from the data folder: "
            + ", ".join(refused)
            + " (a link, not a regular file, too large or not what EMHASS writes). "
            + (
                "Run an optimization before the next publish-data. "
                if "opt_res_latest.csv" in refused
                else "The next optimization makes them again. "
            )
        )
    elif imported:
        taken = (
            "These results files were taken over once, read as data: " + ", ".join(imported) + ". "
        )
    else:
        taken = ""
    log.warning(
        "The data folder is not EMHASS's private folder (the folder DATA_PATH names), so "
        "EMHASS now keeps its models, caches, results, entities, plans and logs there and "
        "no longer reads or writes these files in the data folder: %s%s. Fit the ML models "
        "again (forecast-model-fit, regressor-model-fit). %sThe rest is made again on its "
        "own. The data folder is still read for input CSV files. These files can be deleted",
        ", ".join(shown) if shown else "(names not shown)",
        f" (and {more} more)" if more > 0 else "",
        taken,
    )


def leftover_in_data_folder(emhass_conf: dict, name: str) -> bool:
    """Whether a shared data folder still holds ``name`` from an older version (by name,
    through the folder descriptor; nothing is read). False in the default layout."""
    if not shared_layout(emhass_conf):
        return False
    return input_file_exists(emhass_conf, input_dir(emhass_conf) / name)


# One-time import of the latest results from a shared data folder

IMPORT_MARK_FILE = "data_folder_import.json"
# What publish-data, /api/v1/last-run, /api/v1/plan and /healthz read, and the most bytes
# taken from each
# (opt_res_latest.csv: a week at 5-minute steps, 2016 rows, with 100 columns of 20
# characters is about 4 MiB; EMHASS's usual file, a day or two at 30 minutes, is tens of kB)
IMPORTED_FILES = {
    "opt_res_latest.csv": 8 << 20,
    "plan_latest.json": 32 << 20,
    "last_run.json": 1 << 20,
}
_IMPORT_ROWS_MAX = 200_000
_IMPORT_COLUMNS_MAX = 1000
_IMPORT_TEXT_MAX = 1000
_IMPORT_NAME_MAX = 200
# The header line of the results CSV: the timestamp and up to _IMPORT_COLUMNS_MAX names
# of up to _IMPORT_NAME_MAX characters (4 bytes each in UTF-8) with commas, and room for
# quotes (a header with a quote is refused, see _results_header)
_IMPORT_HEADER_MAX = (_IMPORT_COLUMNS_MAX + 1) * (4 * _IMPORT_NAME_MAX + 3)
# A results table has the load forecast, or only the status of a failed optimization
_IMPORT_RESULTS_COLUMNS = ("P_Load", "optim_status")
# A run record stamped later than now by more than this is refused (clock skew allowed)
IMPORT_CLOCK_SKEW_S = 300


class ImportRefused(ValueError):
    """A results file in the data folder that is not what EMHASS writes."""


def _short_text(value, limit: int = _IMPORT_TEXT_MAX) -> bool:
    return isinstance(value, str) and len(value) <= limit


def _number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _scalar(value) -> bool:
    return value is None or isinstance(value, bool) or _number(value) or _short_text(value)


def _results_header(raw: bytes) -> list[str]:
    """The column names on the first line of a results CSV, checked before pandas parses
    anything (parsing a header of very many or repeated names costs time and memory far
    beyond the file's size): at most _IMPORT_COLUMNS_MAX names after "timestamp", which
    comes first, each a short printable text, no name twice, and the load forecast or
    the optimization status among them (a table of other columns is not a results file)."""
    import csv  # noqa: PLC0415 - only at the first start of a shared layout

    end = raw.find(b"\n", 0, _IMPORT_HEADER_MAX + 1)
    if end < 0:
        raise ImportRefused("not a results table")
    head = raw[:end]
    # EMHASS never quotes a column name; a quoted name can hold a line end, and pandas
    # would then read a longer header than the line checked here
    if head.count(b",") > _IMPORT_COLUMNS_MAX or b'"' in head:
        raise ImportRefused("not a results table")
    try:
        names = next(csv.reader([head.rstrip(b"\r").decode("utf-8")]))
    except (UnicodeDecodeError, csv.Error, StopIteration) as exc:
        raise ImportRefused("not a results table") from exc
    if (
        not names
        or names[0] != "timestamp"
        or len(names) - 1 > _IMPORT_COLUMNS_MAX
        or len(set(names)) != len(names)
        or not all(n and _short_text(n, _IMPORT_NAME_MAX) and n.isprintable() for n in names)
        or not any(n in names for n in _IMPORT_RESULTS_COLUMNS)
    ):
        raise ImportRefused("not a results table")
    return names


def _checked_results_csv(raw: bytes) -> bytes:
    """opt_res_latest.csv: a CSV table with a timestamp index of dates and plain columns,
    written back as EMHASS writes it. The header is checked first (_results_header)."""
    names = _results_header(raw)
    import pandas as pd  # noqa: PLC0415 - only at the first start of a shared layout

    try:
        frame = pd.read_csv(io.BytesIO(raw), index_col="timestamp")
        if ["timestamp", *frame.columns] != names:  # what pandas read is the header checked
            raise ImportRefused("not a results table")
        if pd.api.types.is_numeric_dtype(frame.index):  # dates are text in EMHASS's file
            raise ImportRefused("not a results table")
        pd.to_datetime(frame.index, utc=True)
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
    ) as exc:
        raise ImportRefused("not a results table") from exc
    if not 0 < len(frame) <= _IMPORT_ROWS_MAX:  # the columns: _results_header
        raise ImportRefused("not a results table")
    for column in frame.columns:
        values = frame[column]
        if not pd.api.types.is_numeric_dtype(values) and not all(
            _scalar(v) for v in values if v == v
        ):
            raise ImportRefused("not a results table")
    return frame.to_csv(index_label="timestamp").encode("utf-8")


_LAST_RUN_FIELDS = {
    "status": lambda v: v in ("ok", "infeasible", "error"),
    "timestamp": lambda v: _short_text(v, 64),
    "action": lambda v: _short_text(v, 64),
    "stage_times": lambda v: (
        isinstance(v, dict)
        and len(v) <= 64
        and all(_short_text(k, 64) and (_number(x) or x is None) for k, x in v.items())
    ),
    "duration_total_seconds": lambda v: _number(v) or v is None,
    "emhass_version": lambda v: _short_text(v, 64),
    "schema_version": lambda v: _short_text(v, 64),
    "infeasible": lambda v: isinstance(v, bool),
    "error_message": lambda v: v is None or _short_text(v, 200),
}


def _checked_last_run(raw: bytes) -> bytes:
    """last_run.json: the fields EMHASS writes, each of its type, nothing else kept."""
    try:
        data = orjson.loads(raw)
    except orjson.JSONDecodeError as exc:
        raise ImportRefused("not a run record") from exc
    if not isinstance(data, dict) or not _short_text(data.get("timestamp"), 64):
        raise ImportRefused("not a run record")
    # A run that has not happened yet would keep /healthz answering ok
    if _future_or_junk(data["timestamp"]):
        raise ImportRefused("not a run record")
    out = {}
    for key, ok in _LAST_RUN_FIELDS.items():
        if key in data:
            if not ok(data[key]):
                raise ImportRefused("not a run record")
            out[key] = data[key]
    return orjson.dumps(out, option=orjson.OPT_INDENT_2)


def _checked_plan(raw: bytes) -> bytes:
    """plan_latest.json: a list of rows of plain values and the plan's stamps; the time it
    was made (generated_at) is a time, not later than now beyond the clock skew allowed
    (as for the run record: EMHASS stamps a plan when it makes it)."""
    try:
        data = orjson.loads(raw)
    except orjson.JSONDecodeError as exc:
        raise ImportRefused("not a plan") from exc
    if not isinstance(data, dict):
        raise ImportRefused("not a plan")
    plan = data.get("plan")
    if not isinstance(plan, list) or len(plan) > _IMPORT_ROWS_MAX:
        raise ImportRefused("not a plan")
    for row in plan:
        if (
            not isinstance(row, dict)
            or len(row) > _IMPORT_COLUMNS_MAX
            or not all(_short_text(k, 200) and _scalar(v) for k, v in row.items())
        ):
            raise ImportRefused("not a plan")
    out = {"plan": plan}
    for key in ("emhass_schema_version", "generated_at", "plan_id", "origin"):
        if key in data:
            if not _short_text(data[key], 200):
                raise ImportRefused("not a plan")
            out[key] = data[key]
    if "generated_at" not in out or _future_or_junk(out["generated_at"]):
        raise ImportRefused("not a plan")
    return orjson.dumps(out)


def _future_or_junk(value) -> bool:
    """True when ``value`` is not a time, or a time later than now by more than the clock
    skew allowed (IMPORT_CLOCK_SKEW_S)."""
    from emhass.last_run import instant  # noqa: PLC0415 - only at the first start

    stamp = instant(value)
    return stamp is None or stamp.timestamp() > time.time() + IMPORT_CLOCK_SKEW_S


_IMPORT_CHECKS = {
    "opt_res_latest.csv": _checked_results_csv,
    "plan_latest.json": _checked_plan,
    "last_run.json": _checked_last_run,
}


def _private_example(path: pathlib.Path) -> bool:
    """True when the private folder's results file is the example the repository ships
    (the image's entrypoint copies it into the DATA_PATH folder when it has none): the
    take-over counts it as absent, so the last results of the older version replace it.
    Compared with SHA-256 digests compiled into EMHASS, never with a file read at run
    time."""
    if path.name != "opt_res_latest.csv":
        return False
    try:
        content = read_regular_file(path, nofollow=True, max_size=_SHIPPED_RESULTS_MAX)
    except OSError:
        return False
    return is_shipped_results(content)


def import_previous_results(emhass_conf: dict, log: logging.Logger) -> tuple[list[str], list[str]]:
    """At the first start of a settled shared layout: take over the latest results an
    older version left in the data folder (IMPORTED_FILES), once, so publish-data, the
    plan and run record routes and /healthz keep answering until the next optimization.

    Each file is read through the input reader (by name, never through a link, a regular
    file only, capped), parsed as data (CSV or JSON, never a pickle), checked for the
    shape EMHASS writes and written to the private folder as EMHASS writes it. A file
    the private folder already has is left alone, except the example results file the
    repository ships (SHIPPED_RESULTS_SHA256), which the image's entrypoint copies into
    the DATA_PATH folder and which counts as absent. The import happens once: a mark file
    in the private folder, made before anything is read, records it, so a file placed
    later is never taken over and a start stopped part way through does not retry.
    Returns the names taken over and those refused (the start-up warning names them)."""
    if not shared_layout(emhass_conf) or layout_unsettled(emhass_conf):
        return [], []
    own = data_dir(emhass_conf)
    mark = own / IMPORT_MARK_FILE
    if not os.path.isdir(own) or os.path.lexists(mark):
        return [], []
    # The mark first, made exclusively: a start stopped part way through (killed, out
    # of memory) does not import again at the next start, and of two workers starting
    # at once only the one that made it imports
    try:
        fd = os.open(
            mark,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC | _O_BINARY,
            0o600,
        )
    except FileExistsError:
        return [], []
    except OSError as exc:
        log.warning(
            "The import mark could not be saved (%s); nothing taken over", type(exc).__name__
        )
        return [], []
    try:
        os.write(fd, b'{"started": true}')
    finally:
        os.close(fd)
    imported, refused = [], []
    for name, cap in IMPORTED_FILES.items():
        example = os.path.lexists(own / name) and _private_example(own / name)
        if os.path.lexists(own / name) and not example:
            continue
        try:
            raw = read_input(emhass_conf, input_dir(emhass_conf) / name, cap)
            content = _IMPORT_CHECKS[name](raw)
        except FileNotFoundError:
            continue
        except (OSError, ImportRefused):
            refused.append(name)
            continue
        try:
            replace_whole_sync(own / name, content)  # 0600, as EMHASS's own files there
        except OSError as exc:
            log.warning("%s could not be taken over (%s)", name, type(exc).__name__)
            refused.append(name)
            continue
        imported.append(name)
        log.info(
            "Took over %s from the data folder once (read as data and checked); EMHASS "
            "keeps it in its private folder from now on%s",
            name,
            " (it replaces the example file EMHASS ships)" if example else "",
        )
    try:
        replace_whole_sync(mark, orjson.dumps({"imported": imported, "refused": refused}))
    except OSError as exc:
        log.warning("The import mark could not be saved (%s)", type(exc).__name__)
    return imported, refused
