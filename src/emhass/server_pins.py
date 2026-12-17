"""The servers a stored login or token may be sent to.

EMHASS keeps logins apart from the configuration: the InfluxDB and VictoriaMetrics
login and the remote solver tokens come from the add-on options, the secrets file or
the environment, while config.json only names the servers. config.json may be a file
others can write (a ``config_path`` under ``/share``, or a ``/share/config.json`` taken
up at start), so a changed server there must not receive a stored login on its own.

This module keeps one small record, ``server_pins.json`` in the private folder (the
folder ``DATA_PATH`` names), of the server or servers each stored login and token may
go to. Every place that sends one reads the record when it is used (``refusal``) and
does not contact a server the record does not allow. The record changes only:

1. at the first web-server start that gets through ``build_secrets`` (``open_start``
   creates it, with a note of the logins and tokens stored then);
2. at start, for a login or token seen for the first time (``settle``): its server is
   trusted, except in the add-on when config.json came from ``/share``: a
   ``/share/config.json`` taken up (moved or read in place), a config.json that is a link
   into ``/share`` or reaches it by another path, or a config_path under ``/share`` after
   the first start. There it is kept as "no server yet". The first start is the first
   ``settle`` that completes after the record was made, whichever worker or later start
   runs it (the note in the record says so until then), and with config_path under
   ``/share`` it trusts only the logins and tokens the note lists. These ``/share`` rules
   hold in the add-on only (``in_addon``), where other add-ons can write ``/share``;
3. when a Home Assistant administrator on the add-on's ingress confirms a named server
   (``confirm``), or rebuilds a record that cannot be read;
4. when someone deletes the file and restarts EMHASS (the next start is a first one).

A configuration save never changes it. The command line only reads it.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import pathlib
import posixpath
import re
import shutil
import stat
import tempfile
import time

import orjson

from emhass import state_files, utils
from emhass.coordinator.site import _SITE_DEVICE, _SITE_ROOT, site_token_secret_usable

# The database pins: key -> (name as stored_db_logins gives it, setting prefix, default port)
_DBS = {
    "influxdb": ("InfluxDB", "influxdb", 8086),
    "victoriametrics": ("VictoriaMetrics", "victoriametrics", 8428),
}
_DB_LABELS = {"influxdb": "InfluxDB login", "victoriametrics": "VictoriaMetrics login"}
REMOTE_PREFIX = "remote_token:"
ITEM_REMOTE_PREFIX = "remote:"
REBUILD_KEY = "rebuild"

MAX_ORIGINS = 32
MAX_ORIGIN_LEN = 300
_MAX_HOST_LEN = 1024
_MAX_PORT_TEXT = 64
_MAX_CA_LEN = 4096
# A remote origin, a database host, port or CA file path is shown whole up to this length
# (an origin is never longer); a longer one is cut where it is shown and cannot be
# confirmed on the configuration page
_SHOWN_MAX = MAX_ORIGIN_LEN
# The record's note of a start that has not completed yet (see settle)
FIRST_START = "first_start"
# The ids a remote site element may have (coordinator.site): the configuration page
# lists and confirms a remote only by such an id, and not by one the site refuses for a
# remote (a device's name, the main meter's, or "solar")
_PLAIN_ID = re.compile(r"[a-z][a-z0-9_]{0,31}")
_REFUSED_REMOTE_IDS = frozenset({_SITE_ROOT, "solar"})
# The largest /share/config.json the add-on moves into /config
_SHARE_CONFIG_MAX = 16 << 20

# Where the add-on keeps config.json, and the location older versions used. Module
# constants, so a test can point them into a folder of its own.
ADDON_CONFIG_PATH = pathlib.Path("/config/config.json")
SHARE_FOLDER = pathlib.Path("/share")
LEGACY_SHARE_CONFIG = SHARE_FOLDER / "config.json"

# How long a start waits for a configuration save to finish (web_server's wait)
CONFIG_SAVE_LOCK_WAIT_S = 5.0

_HOW_TO_CONFIRM = (
    "A Home Assistant administrator can confirm the server in the box on the EMHASS "
    "configuration page opened from the Home Assistant sidebar; outside the add-on, delete "
    "server_pins.json in the DATA_PATH folder and restart EMHASS"
)
HELD_NO_FOLDER = (
    "The stored {label} is not sent: EMHASS has no private folder here to read its "
    "confirmed servers from"
)
HELD_UNREADABLE = (
    "The stored {label} is not sent: server_pins.json in the DATA_PATH folder cannot be "
    "read. In the add-on, a Home Assistant administrator can rebuild it on the EMHASS "
    "configuration page opened from the sidebar; elsewhere, delete it and restart EMHASS"
)
HELD_MISSING = (
    "The stored {label} is not sent: server_pins.json in the DATA_PATH folder is missing, "
    "so no server is confirmed for it. It is written at start: restart EMHASS once the "
    "folder can be written"
)
HELD_NOT_CONFIRMED = (
    "The stored {label} is not sent to {named}: no server has been confirmed for it yet. "
    + _HOW_TO_CONFIRM
)
HELD_MALFORMED = (
    "The stored {label} is not sent to {named}: its confirmed server in server_pins.json "
    "cannot be read. " + _HOW_TO_CONFIRM
)
HELD_MOVED = (
    "The stored {label} is not sent to {named}: the confirmed server is {confirmed}. "
    + _HOW_TO_CONFIRM
)
HELD_BAD_URL = (
    "The stored {label} is not sent: its URL has a user name, '%', '\\' or a non-ASCII "
    "character in the server part, which EMHASS does not send a token through"
)
PINS_NOT_WRITTEN = (
    "server_pins.json in the DATA_PATH folder could not be updated ({reason}), so a stored "
    "database login or remote solver token without a confirmed server is held until a "
    "start writes it. Restart EMHASS once there is space"
)
PINS_UNREADABLE = (
    "server_pins.json in the DATA_PATH folder cannot be read ({reason}), so every stored "
    "database login and remote solver token is held. In the add-on, a Home Assistant "
    "administrator can rebuild it with the button on the EMHASS configuration page opened "
    "from the sidebar; elsewhere, delete it and restart EMHASS"
)
LOCK_BUSY_REASON = "the configuration lock was busy"
FIRST_START_PINNED = (
    "Stored logins and tokens are kept with their servers: {pinned}. A later change of "
    "these servers in config.json is held until it is confirmed"
)
_SHARE_HELD = (
    "Every stored database login and remote solver token is held until a Home Assistant "
    "administrator confirms its server on the EMHASS configuration page opened from the "
    "sidebar, since other add-ons can write /share"
)
LEGACY_ADOPTED = (
    "/share/config.json was moved to /config/config.json and is used as the "
    "configuration. " + _SHARE_HELD
)
LEGACY_NOT_MOVED = (
    "/share/config.json was not moved to /config/config.json: {reason}. EMHASS runs with "
    "the default configuration. " + _SHARE_HELD
)
LEGACY_GONE = "it is no longer there"
LEGACY_NOT_REGULAR = "it is a link, a folder, not a regular file or too large"
LEGACY_MOVE_FAILED = (
    "/share/config.json could not be moved to /config/config.json ({reason}); it is read "
    "where it is and used as the configuration. " + _SHARE_HELD
)
LEGACY_NOT_REMOVED = (
    "/share/config.json was copied to /config/config.json and is used as the "
    "configuration, but it could not be removed from /share ({reason}). " + _SHARE_HELD
)
LEGACY_LEFT = (
    "/share/config.json was left where it is: something is at /config/config.json already "
    "(it is read as config.json if it is a file). " + _SHARE_HELD
)
LEGACY_ADOPTED_IN_PLACE = (
    "/share/config.json is read where it is and used as the configuration (this add-on "
    "has no /config folder). " + _SHARE_HELD
)
LEGACY_STORED = "a database login or remote solver token is stored"
LEGACY_RECORD_UNREADABLE = "server_pins.json in the DATA_PATH folder cannot be read"
LEGACY_NOT_ADOPTED = (
    "/share/config.json was not moved to /config/config.json: {reason}, and other "
    "add-ons can write /share. EMHASS runs with the "
    "default configuration. To use that file, move it to /addon_configs/<add-on "
    "folder>/config.json, or set config_path to /share/config.json in the add-on options, "
    "then restart"
)
LEGACY_NOT_MARKED = (
    "/share/config.json was not used because server_pins.json could not be written; "
    "EMHASS runs with the default configuration until a restart writes it"
)
LEGACY_NOT_WEB_SERVER = (
    "/share/config.json was not moved to /config/config.json: only a start of the EMHASS "
    "web server takes it up. This run uses the default configuration"
)
CONFIG_IN_SHARE = (
    "config.json is read from /share, which other add-ons and file-sharing add-ons can "
    "write. After the first start of this version, a database or remote solver server "
    "that changes there, and a login or token first stored while config.json is there, is "
    "held until a Home Assistant administrator confirms it on the EMHASS configuration "
    "page opened from the sidebar. Keep "
    "config.json in /addon_configs/<add-on folder> (the default config_path) to avoid this"
)
CONFIG_LINKED_TO_SHARE = (
    "config.json is a link, or its path is relative or leads into /share through a link, "
    "and other add-ons and file-sharing add-ons can write /share. Every stored database login and remote solver "
    "token without a confirmed server is held until a Home Assistant administrator "
    "confirms it on the EMHASS configuration page opened from the sidebar. Keep config.json "
    "as a file of its own in /addon_configs/<add-on folder> (the default config_path) to "
    "avoid this"
)
CONFIRM_REFUSED = (
    "Only a Home Assistant administrator in the EMHASS web UI opened from the Home "
    "Assistant sidebar can confirm a server. Nothing was changed"
)
CONFIRM_STALE = (
    "The configuration changed since the page was loaded. Reload the page and check the "
    "server again. Nothing was changed"
)
CONFIRM_UNKNOWN = (
    "There is nothing to confirm for this login or token now. Reload the page. Nothing was changed"
)
CONFIRM_CANNOT = "the server named cannot be confirmed: {why}. Nothing was changed"
CANNOT_SHOW_WHOLE = (
    "it is too long to be shown whole here (a host, port or CA file path over "
    f"{_SHOWN_MAX} characters)"
)
CONFIRM_RECORD_UNREADABLE = (
    "server_pins.json cannot be read, so single servers cannot be confirmed: rebuild it "
    "first. Nothing was changed"
)
CONFIRM_NOT_WRITTEN = "server_pins.json could not be written. Nothing was changed"
REBUILD_NOT_NEEDED = (
    "server_pins.json can be read, so there is nothing to rebuild. Nothing was changed"
)
REBUILD_REMOVE_BY_HAND = (
    "server_pins.json in the DATA_PATH folder is a folder or a link: remove it by hand, "
    "then reload the page. Nothing was changed"
)


# Process state. _pin_aware: this process is a web server (initialize ran), so a missing
# record holds every login rather than allowing it. _deferred: the private folder did not
# exist yet when open_start ran (a folder made later at start), so the record is created
# when settle runs, marked as coming from /share when _deferred_from_share.
# _said_unreadable: open_start already logged that the record cannot be read at this
# start. Whether a start is the first one is kept in the record (FIRST_START), not here.
_pin_aware = False
_deferred = False
_deferred_from_share = False
_said_unreadable = False


def _clear_start_state() -> None:
    global _deferred, _deferred_from_share, _said_unreadable
    _deferred = False
    _deferred_from_share = False
    _said_unreadable = False


def mark_pin_aware() -> None:
    """A web-server start begins (initialize): nothing a start before it in this process
    decided carries over."""
    global _pin_aware
    _pin_aware = True
    _clear_start_state()


def reset_process_state() -> None:
    """For tests: a process that never started a web server."""
    global _pin_aware
    _pin_aware = False
    _clear_start_state()


# The configuration save lock


def config_save_slot(emhass_conf: dict) -> pathlib.Path:
    """The lock file that lets one configuration save, start-up record or confirmation at
    a time write config.json, params.json and server_pins.json, across all Gunicorn
    workers. Named after the private folder (the data folder of a default layout)."""
    folder = emhass_conf.get("private_path") or emhass_conf["data_path"]
    key = hashlib.sha256(str(pathlib.Path(folder).resolve()).encode()).hexdigest()
    return utils.private_temp_dir(folder) / f"emhass-config-save-{key[:16]}.lock"


@contextlib.contextmanager
def config_save_lock(emhass_conf: dict, wait_s: float):
    """Take the configuration save lock, waiting up to ``wait_s``. Yields True when it
    was taken, False when it was busy or its file could not be opened."""
    try:
        slot = open(config_save_slot(emhass_conf), "a+")  # noqa: SIM115 - closed below
    except (OSError, KeyError, TypeError):
        yield False
        return
    try:
        deadline = time.monotonic() + wait_s
        taken = utils.try_lock_file(slot)
        while not taken and time.monotonic() < deadline:
            time.sleep(0.05)
            taken = utils.try_lock_file(slot)
        if not taken:
            yield False
            return
        try:
            yield True
        finally:
            utils.unlock_file(slot)
    finally:
        slot.close()


# Values


def norm_db(conf, prefix: str, default_port: int) -> dict:
    """The server of a database as the readers use it, read the way
    utils.db_endpoint_changes reads it: the host stripped and lower-cased, the port an int
    when it is a valid port, the SSL settings as db_tls_setting takes them. Applying it to
    its own output changes nothing."""
    conf = conf if isinstance(conf, dict) else {}
    port = conf.get(f"{prefix}_port", default_port)
    # A port that is not valid is kept as its text (db_endpoint_changes compares it
    # stripped), so applying this again gives the same entry
    return {
        "host": str(conf.get(f"{prefix}_host", "localhost")).strip().lower(),
        "port": int(port) if utils.is_valid_db_port(port) else str(port),
        "use_ssl": utils.db_tls_setting(conf, f"{prefix}_use_ssl"),
        "verify_ssl": utils.db_tls_setting(conf, f"{prefix}_verify_ssl"),
    }


def valid_db_entry(entry) -> bool:
    """A database pin as norm_db makes it, within the lengths the record keeps."""
    if not isinstance(entry, dict) or set(entry) != {"host", "port", "use_ssl", "verify_ssl"}:
        return False
    host, port = entry["host"], entry["port"]
    verify = entry["verify_ssl"]
    return (
        isinstance(host, str)
        and 1 <= len(host) <= _MAX_HOST_LEN
        and (
            (isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535)
            or (isinstance(port, str) and len(port) <= _MAX_PORT_TEXT)
        )
        and isinstance(entry["use_ssl"], bool)
        and (
            isinstance(verify, bool)
            or (isinstance(verify, str) and 1 <= len(verify) <= _MAX_CA_LEN)
        )
    )


def _db_cannot(entry) -> str:
    """Why a named database server cannot be kept (valid_db_entry is False)."""
    too_long = (
        len(entry["host"]) > _MAX_HOST_LEN
        or (isinstance(entry["port"], str) and len(entry["port"]) > _MAX_PORT_TEXT)
        or (isinstance(entry["verify_ssl"], str) and len(entry["verify_ssl"]) > _MAX_CA_LEN)
    )
    return "too long" if too_long else "it names no host"


def pin_as_conf(pin: dict, prefix: str) -> dict:
    return {
        f"{prefix}_host": pin["host"],
        f"{prefix}_port": pin["port"],
        f"{prefix}_use_ssl": pin["use_ssl"],
        f"{prefix}_verify_ssl": pin["verify_ssl"],
    }


def db_moved(pin: dict, conf, name: str, prefix: str, port: int) -> bool:
    """Whether ``conf`` sends the login somewhere ``pin`` does not: the rule a save is held
    to (utils.db_endpoint_changes)."""
    conf = conf if isinstance(conf, dict) else {}
    return bool(utils.db_endpoint_changes(pin_as_conf(pin, prefix), conf, [(name, prefix, port)]))


# scheme://server part, as urllib.request takes the host (everything up to / ? #)
_URL_SERVER_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*)://([^/?#]*)")


def remote_origin(url) -> str | None:
    """``scheme://host:port`` of a remote solver URL, or None when EMHASS does not send a
    token there: not http(s), no host, a port that does not parse, or a server part with
    a user name ('@'), '%', a backslash, a control character or any non-ASCII character
    (which the standard library could read differently from this check). The host is
    lower-cased (ASCII), a trailing dot is kept, an IPv6 address keeps its brackets and
    the port is the one given, else 80 or 443."""
    if not isinstance(url, str):
        return None
    match = _URL_SERVER_RE.match(url)
    if match is None:
        return None
    scheme, server = match.group(1).lower(), match.group(2)
    if scheme not in ("http", "https") or not server:
        return None
    if any(not ("!" <= c <= "~") or c in "@%\\" for c in server):
        return None
    if server.startswith("["):
        end = server.find("]")
        if end < 0:
            return None
        host, rest = server[: end + 1], server[end + 1 :]
        if rest and not rest.startswith(":"):
            return None
        port_text = rest[1:]
    else:
        host, _, port_text = server.partition(":")
        if ":" in port_text:
            return None
    if not host or host == "[]":
        return None
    if port_text:
        if not port_text.isdigit():
            return None
        port = int(port_text)
        if not 1 <= port <= 65535:
            return None
    else:
        port = 443 if scheme == "https" else 80
    origin = f"{scheme}://{host.lower()}:{port}"
    return origin if len(origin) <= MAX_ORIGIN_LEN else None


def valid_remote_entry(entry) -> bool:
    return (
        isinstance(entry, list)
        and 1 <= len(entry) <= MAX_ORIGINS
        and len(set(map(str, entry))) == len(entry)
        and all(isinstance(o, str) and remote_origin(o) == o for o in entry)
    )


def remote_allowed(pin_list, url) -> bool:
    """The URL's origin is confirmed, or it is https:// at a host and port confirmed
    for http://."""
    origin = remote_origin(url)
    if origin is None or not isinstance(pin_list, list):
        return False
    if origin in pin_list:
        return True
    return origin.startswith("https://") and "http://" + origin[len("https://") :] in pin_list


def token_value(value) -> str | None:
    """The token as it is sent (a text), or None when none would be: not set, a bool, not
    a text or a number, falsy (0 included) or blank."""
    if value is None or isinstance(value, bool) or not isinstance(value, str | int | float):
        return None
    if not value:
        return None
    text = str(value)
    return text if text.strip() else None


def stored_tokens(params_secrets, params) -> set[str]:
    """The names of the remote solver tokens that are stored: every secret a token_secret
    may name that holds a token, and every token params hand on. More than are sent."""
    names = {
        name
        for name, value in (params_secrets if isinstance(params_secrets, dict) else {}).items()
        if site_token_secret_usable(name) and token_value(value) is not None
    }
    conf = (params or {}).get("retrieve_hass_conf") if isinstance(params, dict) else None
    tokens = conf.get("remote_tokens") if isinstance(conf, dict) else None
    if isinstance(tokens, dict):
        names |= {
            name
            for name, value in tokens.items()
            if isinstance(name, str) and token_value(value) is not None
        }
    return names


def _remote_elements(params) -> list[tuple[str, str, object]]:
    """(element id, token name, url) of each site element that names a token."""
    optim = (params or {}).get("optim_conf") if isinstance(params, dict) else None
    site = optim.get("site") if isinstance(optim, dict) else None
    found = []
    for element in site if isinstance(site, list) else []:
        solver = element.get("solver") if isinstance(element, dict) else None
        name = solver.get("token_secret") if isinstance(solver, dict) else None
        if site_token_secret_usable(name):
            found.append((str(element.get("id")), name, solver.get("url")))
    return found


def _shared_ids(params) -> set[str]:
    """The element ids more than one site element has, compared as text (such a site is
    not used). The configuration page neither lists nor confirms a remote by such an id:
    it could not tell which element, URL and token it stands for."""
    optim = (params or {}).get("optim_conf") if isinstance(params, dict) else None
    site = optim.get("site") if isinstance(optim, dict) else None
    seen, shared = set(), set()
    for element in site if isinstance(site, list) else []:
        if isinstance(element, dict):
            element_id = str(element.get("id"))
            if element_id in seen:
                shared.add(element_id)
            seen.add(element_id)
    return shared


def _listed_elements(params) -> list[tuple[str, str, object]]:
    """The remote elements the configuration page lists and confirms: those whose id is a
    short lower-case name, as a site that is used has, that no other element has. Any
    other (a site refused for it, so never used) stays held, with no row."""
    shared = _shared_ids(params)
    return [
        element
        for element in _remote_elements(params)
        if _PLAIN_ID.fullmatch(element[0])
        and not _SITE_DEVICE.fullmatch(element[0])
        and element[0] not in _REFUSED_REMOTE_IDS
        and element[0] not in shared
    ]


def _origins_of(elements, name: str) -> list[str]:
    origins = []
    for _, token, url in elements:
        origin = remote_origin(url) if token == name else None
        if origin is not None and origin not in origins and len(origins) < MAX_ORIGINS:
            origins.append(origin)
    return origins


# How servers are shown (log, refusal texts, the configuration page)


def _escaped(text) -> str:
    return "".join(c if c.isascii() and c.isprintable() else f"\\u{ord(c):04x}" for c in str(text))


def _show(text) -> str:
    """``text`` with non-ASCII and control characters escaped. Up to _SHOWN_MAX
    characters it is shown whole (a remote origin always is); anything longer is cut in
    the middle, so its end (the domain, the port, the file name) stays in view."""
    shown = _escaped(text)
    if len(shown) <= _SHOWN_MAX:
        return shown
    head = (_SHOWN_MAX - 3) // 2
    return shown[:head] + "..." + shown[-(_SHOWN_MAX - 3 - head) :]


def _shown_whole(text) -> bool:
    return len(_escaped(text)) <= _SHOWN_MAX


def display_db(entry, detail: bool = False) -> str:
    """A database server as shown: its URL, the CA file it names (always: a confirmed
    plain http server keeps it, and https with that CA file at the same host and port
    needs no new confirmation), and for https (or with ``detail``) whether its
    certificate is checked. The host, the port and the CA file path are each shown whole
    up to _SHOWN_MAX characters (see _db_confirmable)."""
    if entry is None:
        return "no server yet"
    if not valid_db_entry(entry):
        return "unknown"
    scheme = "https" if entry["use_ssl"] else "http"
    text = f"{scheme}://{_show(entry['host'])}:{_show(entry['port'])}"
    if isinstance(entry["verify_ssl"], str):
        text += f" (CA file {_show(entry['verify_ssl'])})"
    elif entry["verify_ssl"] is False and (entry["use_ssl"] or detail):
        text += " (certificate not checked)"
    return text


def _db_confirmable(entry) -> tuple[bool, str | None]:
    """Whether a named database server may be confirmed: it is one the record can keep,
    and the page shows it whole. (True, None), or (False, why not)."""
    if not valid_db_entry(entry):
        return False, _db_cannot(entry)
    parts = [entry["host"], entry["port"]]
    if isinstance(entry["verify_ssl"], str):
        parts.append(entry["verify_ssl"])
    if not all(_shown_whole(part) for part in parts):
        return False, CANNOT_SHOW_WHOLE
    return True, None


def display_remote(entry) -> str:
    if entry is None:
        return "no server yet"
    if not valid_remote_entry(entry):
        return "unknown"
    return ", ".join(_show(o) for o in entry)


def _change_id(key: str, named) -> str:
    return hashlib.sha256(orjson.dumps([key, named], option=orjson.OPT_SORT_KEYS)).hexdigest()[:16]


# Reading the record


class _Unreadable(Exception):
    pass


def _read(emhass_conf: dict) -> dict | None:
    """The record, None when there is none. _Unreadable when it cannot be used."""
    try:
        return state_files.read_pins_now(emhass_conf)
    except state_files.StateFileUnreadable as exc:
        raise _Unreadable(str(exc)) from exc
    except (OSError, ValueError) as exc:
        raise _Unreadable("it cannot be opened") from exc


def _has_folder(emhass_conf) -> bool:
    return isinstance(emhass_conf, dict) and (
        emhass_conf.get("private_path") is not None or emhass_conf.get("data_path") is not None
    )


def refusal(emhass_conf, kind: str, conf_or_url, token_name: str | None = None) -> str | None:
    """Why a stored login or token is not sent now, or None when it may be. ``kind`` is
    "influxdb" or "victoriametrics" (``conf_or_url`` the retrieve_hass_conf naming the
    server) or "remote" (the remote solver's URL and ``token_name`` its token's name).
    Reads the record each time it is called."""
    remote = kind == "remote"
    label = "token of this remote solver" if remote else _DB_LABELS[kind]
    if not _has_folder(emhass_conf):
        return HELD_NO_FOLDER.format(label=label)
    try:
        record = _read(emhass_conf)
    except _Unreadable:
        return HELD_UNREADABLE.format(label=label)
    if record is None:
        return HELD_MISSING.format(label=label) if _pin_aware else None
    pins = record["pins"]
    if remote:
        origin = remote_origin(conf_or_url)
        if origin is None:
            return HELD_BAD_URL.format(label=label)
        key, named = REMOTE_PREFIX + str(token_name), _show(origin)
        entry = pins.get(key, None) if key in pins else _MISSING
        if entry is _MISSING or entry is None:
            return HELD_NOT_CONFIRMED.format(label=label, named=named)
        if not valid_remote_entry(entry):
            return HELD_MALFORMED.format(label=label, named=named)
        if remote_allowed(entry, conf_or_url):
            return None
        return HELD_MOVED.format(label=label, named=named, confirmed=display_remote(entry))
    name, prefix, port = _DBS[kind]
    named = display_db(norm_db(conf_or_url, prefix, port))
    entry = pins[kind] if kind in pins else _MISSING
    if entry is _MISSING or entry is None:
        return HELD_NOT_CONFIRMED.format(label=label, named=named)
    if not valid_db_entry(entry):
        return HELD_MALFORMED.format(label=label, named=named)
    if db_moved(entry, conf_or_url, name, prefix, port):
        confirmed = display_db(entry)
        if confirmed == named:  # only the certificate setting differs
            named = display_db(norm_db(conf_or_url, prefix, port), detail=True)
            confirmed = display_db(entry, detail=True)
        return HELD_MOVED.format(label=label, named=named, confirmed=confirmed)
    return None


_MISSING = object()


# Start-up


def _write(emhass_conf: dict, record: dict, logger: logging.Logger) -> bool:
    """write_pins, saying PINS_NOT_WRITTEN when it fails. True when written."""
    try:
        state_files.write_pins(emhass_conf, record)
    except ValueError:
        logger.error(PINS_NOT_WRITTEN.format(reason="it would be too large"))
        return False
    except OSError as exc:
        reason = exc.strerror or type(exc).__name__
        logger.error(PINS_NOT_WRITTEN.format(reason=reason))
        return False
    return True


def _new_record(config_from_share: bool, first_start: dict | None = None) -> dict:
    record = {
        "version": state_files.PINS_VERSION,
        "config_from_share": config_from_share,
        "pins": {},
    }
    if first_start is not None:
        record[FIRST_START] = first_start
    return record


def _stored_keys(params_secrets, params) -> list[str]:
    """The record keys of the stored logins and tokens."""
    keys = {prefix for _, prefix, _ in _db_logins(params_secrets)}
    keys |= {REMOTE_PREFIX + name for name in stored_tokens(params_secrets, params)}
    return sorted(keys)


def _first_start_note(emhass_conf: dict, params_secrets, params=None) -> dict:
    """The note a new record carries until the first settle completes: the logins and
    tokens stored when it was made, and whether config.json was then named under /share
    (see settle)."""
    return {
        "stored": _stored_keys(params_secrets, params or {}),
        "share": _share_reach(emhass_conf.get("config_path")) == "path",
    }


def _first_start_keys(note) -> set[str] | None:
    """The keys a first-start note lists, or None when there is no usable note."""
    if not isinstance(note, dict) or not isinstance(note.get("share"), bool):
        return None
    stored = note.get("stored")
    if not isinstance(stored, list) or not all(isinstance(key, str) for key in stored):
        return None
    return set(stored)


def _something_stored(params_secrets) -> bool:
    return bool(utils.stored_db_logins(params_secrets or {})) or bool(
        stored_tokens(params_secrets, {})
    )


def _as_posix(path) -> pathlib.PurePosixPath:
    text = re.sub(r"^/+", "/", pathlib.PurePath(str(path)).as_posix())
    return pathlib.PurePosixPath(posixpath.normpath(text))


def _in_share(config_path) -> bool:
    """``config_path`` names a place in /share, compared as normalised POSIX paths."""
    return _as_posix(config_path).is_relative_to(_as_posix(SHARE_FOLDER))


def _share_reach(config_path) -> str | None:
    """Whether config.json is read from /share: "path" when ``config_path`` names a place
    in /share; "link" when config.json is a link (wherever it leads), or its path leads
    into /share only once links, "..", a relative path or the like are followed; None
    otherwise. A path that cannot be resolved counts as "link"."""
    if config_path is None or str(config_path) == "":
        return None
    if _in_share(config_path):
        return "path"
    try:
        text = os.fspath(config_path)
        if os.path.islink(text):
            return "link"
        real = pathlib.Path(os.path.realpath(text))
        share = pathlib.Path(os.path.realpath(os.fspath(SHARE_FOLDER)))
    except (OSError, ValueError, TypeError):
        return "link"
    return "link" if real == share or share in real.parents else None


def in_addon() -> bool:
    """EMHASS runs as the Home Assistant add-on: the Supervisor gives it SUPERVISOR_TOKEN
    (the same test the web server makes before an ingress administrator may confirm).
    Only there do other add-ons write /share."""
    return bool(os.environ.get("SUPERVISOR_TOKEN", "").strip())


def _legacy_now(legacy: str | None) -> str | None:
    """The case that moves /share/config.json, checked again just before the move: another
    Gunicorn worker may have moved the file since the case was noted."""
    if legacy == "share_with_config_dir":
        if ADDON_CONFIG_PATH.is_file():
            return "config_present"
        if not LEGACY_SHARE_CONFIG.is_file():
            return "none_config_dir"
    return legacy


def _legacy_as_before(emhass_conf: dict, legacy: str | None, logger) -> None:
    """Outside the add-on: /share/config.json is handled as in earlier versions (moved
    into the /config folder when there is one, else read where it is), and nothing marks
    the record, so deleting server_pins.json and restarting gives a first start."""
    legacy = _legacy_now(legacy)
    if legacy in ("config_present", "none_config_dir"):
        emhass_conf["config_path"] = ADDON_CONFIG_PATH
    elif legacy == "share_with_config_dir":
        try:
            shutil.move(str(LEGACY_SHARE_CONFIG), str(ADDON_CONFIG_PATH))
            logger.info(
                "Moved legacy config from %s to %s and using it for config_path.",
                LEGACY_SHARE_CONFIG,
                ADDON_CONFIG_PATH,
            )
            emhass_conf["config_path"] = ADDON_CONFIG_PATH
        except Exception as exc:  # noqa: BLE001 - read in place, as before
            logger.warning(
                "Failed to move /share/config.json to /config/config.json (%s); it is "
                "read where it is",
                type(exc).__name__,
            )
            emhass_conf["config_path"] = LEGACY_SHARE_CONFIG
    elif legacy == "share_no_config_dir":
        logger.warning(
            "Directory %s does not exist, keeping legacy config_path: %s.",
            ADDON_CONFIG_PATH.parent,
            LEGACY_SHARE_CONFIG,
        )
        emhass_conf["config_path"] = LEGACY_SHARE_CONFIG


def open_start(
    emhass_conf: dict,
    params_secrets: dict,
    legacy: str | None,
    logger: logging.Logger,
    options_read: bool = False,
) -> None:
    """At a web-server start, at the end of build_secrets: decide where config.json is
    read from in the add-on's legacy case (``legacy``, see utils.build_secrets), and
    create the record when there is none, under the configuration save lock, before the
    configuration is built (so a start that fails later has written it)."""
    addon = options_read and in_addon()
    if not addon:
        # Nothing else writes /share here: the legacy file is used as before, and a new
        # record is not marked as coming from /share
        _legacy_as_before(emhass_conf, legacy, logger)
        legacy = None
    if not _pin_aware:
        # Not a web-server start (a script or a test calling build_secrets): the record is
        # left alone, and in the add-on nothing is moved
        _legacy_without_record(emhass_conf, legacy, logger, LEGACY_NOT_WEB_SERVER)
    else:
        with config_save_lock(emhass_conf, CONFIG_SAVE_LOCK_WAIT_S) as taken:
            if not taken:
                logger.error(PINS_NOT_WRITTEN.format(reason=LOCK_BUSY_REASON))
                _legacy_without_record(emhass_conf, legacy, logger, LEGACY_NOT_MARKED)
            else:
                _open_start_locked(emhass_conf, params_secrets, legacy, logger)
    if addon:
        # "path", "link" or False: what settle holds at this start (never stored)
        reach = _share_reach(emhass_conf.get("config_path"))
        emhass_conf["config_in_share_addon"] = reach or False
        if reach and _something_stored(params_secrets):
            logger.warning(CONFIG_IN_SHARE if reach == "path" else CONFIG_LINKED_TO_SHARE)
    else:
        emhass_conf.pop("config_in_share_addon", None)


def _legacy_without_record(emhass_conf: dict, legacy: str | None, logger, why: str) -> None:
    """The legacy cases when the record is not written: nothing is moved, and
    /share/config.json is read in place only where there is no /config folder. ``why``
    is the warning given when a file there is left where it is."""
    if legacy in ("config_present", "none_config_dir"):
        emhass_conf["config_path"] = ADDON_CONFIG_PATH
    elif legacy == "share_with_config_dir":
        emhass_conf["config_path"] = ADDON_CONFIG_PATH
        logger.warning(why)
    elif legacy == "share_no_config_dir":
        emhass_conf["config_path"] = LEGACY_SHARE_CONFIG


def _is_regular(path) -> bool:
    """``path`` is a regular file itself (not a link, a folder or anything else)."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def _move_share_config() -> tuple[str, str | None]:
    """Move /share/config.json to /config/config.json: its bytes, read only from a regular
    file and never through a link, written in full to a new file in /config and only then
    given the name config.json (never over anything there), then the /share file removed.
    A start that stops part way leaves no config.json, or a whole one. (outcome, the
    error's name): "moved", "kept" (copied, not removed), "present" (something is at
    /config/config.json), "refused" (not a regular file or too large), "gone" or "failed"
    (nothing written)."""
    try:
        content = state_files.read_regular_file(
            LEGACY_SHARE_CONFIG, nofollow=True, max_size=_SHARE_CONFIG_MAX
        )
    except (state_files.NotARegularFile, state_files.FileTooLarge):
        return "refused", None
    except FileNotFoundError:
        return "gone", None
    except OSError as exc:
        return "failed", type(exc).__name__
    if os.path.lexists(ADDON_CONFIG_PATH):
        return "present", None
    folder = os.fspath(ADDON_CONFIG_PATH.parent)
    try:
        handle, temporary = tempfile.mkstemp(dir=folder, prefix=".config.json.", suffix=".tmp")
    except OSError as exc:
        return "failed", type(exc).__name__
    try:
        try:
            with os.fdopen(handle, "wb") as target:
                target.write(content)
                target.flush()
                os.fsync(target.fileno())
            outcome = _name_without_replacing(temporary, os.fspath(ADDON_CONFIG_PATH))
        except OSError as exc:
            return "failed", type(exc).__name__
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
    if outcome is not None:
        return outcome, None
    try:
        os.unlink(LEGACY_SHARE_CONFIG)
    except OSError as exc:
        return "kept", type(exc).__name__
    return "moved", None


def _name_without_replacing(temporary: str, name: str) -> str | None:
    """Give the whole file ``temporary`` the name ``name``, never over anything there:
    a hard link (the temporary is removed by the caller), or a rename where links are
    not supported (Windows renames never replace; elsewhere it runs under the
    configuration save lock, after the check for a file there). "present" when something
    is there, None when named."""
    try:
        os.link(temporary, name)
        return None
    except FileExistsError:
        return "present"
    except OSError:
        pass  # no hard links on this file system
    if os.path.lexists(name):
        return "present"
    try:
        os.rename(temporary, name)
    except FileExistsError:
        return "present"
    return None


def _adopt_share_config(emhass_conf: dict, logger) -> None:
    """Take up /share/config.json once the record is marked, and say what happened."""
    outcome, reason = _move_share_config()
    if outcome == "failed":
        # read where it is, as before
        emhass_conf["config_path"] = LEGACY_SHARE_CONFIG
        logger.warning(LEGACY_MOVE_FAILED.format(reason=reason))
        return
    emhass_conf["config_path"] = ADDON_CONFIG_PATH
    if outcome == "moved":
        logger.warning(LEGACY_ADOPTED)
    elif outcome == "kept":
        logger.warning(LEGACY_NOT_REMOVED.format(reason=reason))
    elif outcome == "present":
        logger.warning(LEGACY_LEFT)
    else:
        why = LEGACY_GONE if outcome == "gone" else LEGACY_NOT_REGULAR
        logger.warning(LEGACY_NOT_MOVED.format(reason=why))


def _open_start_locked(emhass_conf: dict, params_secrets: dict, legacy, logger) -> None:
    global _deferred, _deferred_from_share, _said_unreadable
    # Under the lock: another worker may have moved /share/config.json since
    legacy = _legacy_now(legacy)
    try:
        record = _read(emhass_conf)
        unreadable = None
    except _Unreadable as exc:
        record, unreadable = None, str(exc)
    if unreadable is not None:
        logger.error(PINS_UNREADABLE.format(reason=unreadable))
        _said_unreadable = True
    write_failed = False
    # An add-on without a /config folder and without /share/config.json when the case was
    # decided, or whose config_path option was refused, still reads CONFIG_PATH
    # (/share/config.json) later at this start. A file written there in between is not
    # trusted: a new record is marked as coming from /share
    new_from_share = legacy in ("none_no_config_dir", "config_option_refused") and (
        _share_reach(emhass_conf.get("config_path")) is not None
    )
    if legacy in ("config_present", "none_config_dir"):
        emhass_conf["config_path"] = ADDON_CONFIG_PATH
    elif legacy == "share_with_config_dir":
        if unreadable is not None:
            emhass_conf["config_path"] = ADDON_CONFIG_PATH
            logger.warning(LEGACY_NOT_ADOPTED.format(reason=LEGACY_RECORD_UNREADABLE))
        elif record is not None and _something_stored(params_secrets):
            emhass_conf["config_path"] = ADDON_CONFIG_PATH
            logger.warning(LEGACY_NOT_ADOPTED.format(reason=LEGACY_STORED))
        elif not _is_regular(LEGACY_SHARE_CONFIG):
            emhass_conf["config_path"] = ADDON_CONFIG_PATH
            logger.warning(LEGACY_NOT_ADOPTED.format(reason=LEGACY_NOT_REGULAR))
        else:
            marked = dict(record) if record is not None else _new_record(True)
            marked["config_from_share"] = True
            if not _write(emhass_conf, marked, logger):
                write_failed = True
                emhass_conf["config_path"] = ADDON_CONFIG_PATH
                logger.warning(LEGACY_NOT_MARKED)
            else:
                record = marked
                # Only now that the mark is on disk: a later start knows where it came from
                _adopt_share_config(emhass_conf, logger)
    elif legacy == "share_no_config_dir":
        # Without /config the add-on reads and saves /share/config.json at every start
        emhass_conf["config_path"] = LEGACY_SHARE_CONFIG
        if unreadable is None and record is None:
            if _write(emhass_conf, _new_record(True), logger):
                record = _new_record(True)
            else:
                write_failed = True  # pin-aware with no record: every login is held
            logger.warning(LEGACY_ADOPTED_IN_PLACE)
    if unreadable is None and record is None and not write_failed:
        try:
            folder_there = os.path.isdir(state_files.private_dir(emhass_conf))
        except (KeyError, TypeError):
            folder_there = False
        if not folder_there:
            # made later at start: the record is created by settle
            _deferred, _deferred_from_share = True, new_from_share
        else:
            note = None if new_from_share else _first_start_note(emhass_conf, params_secrets)
            _write(emhass_conf, _new_record(new_from_share, note), logger)


def _db_logins(params_secrets) -> list[tuple[str, str, int]]:
    return utils.stored_db_logins(params_secrets if isinstance(params_secrets, dict) else {})


def settle(emhass_conf: dict, params_secrets: dict, params: dict, logger: logging.Logger) -> None:
    """At a web-server start, with the configuration save lock held, after params are
    built: give each stored login and token seen for the first time its entry, and say
    which ones are held. Existing entries are never changed here.

    A new entry gets the server config.json names, except in the add-on when config.json
    came from /share: never when the record is marked as coming from there or config.json
    reaches /share through a link or the like; with config_path under /share, only at the
    first start, for a login or token the record's note lists. The first start is the
    first settle that completes after the record was made (the note is dropped then), so
    another worker, or a start after one that failed, applies the same rule, and a login
    or token stored after the record was made is not trusted there."""
    try:
        record = _read(emhass_conf)
    except _Unreadable as exc:
        if not _said_unreadable:  # open_start said it already at this start
            logger.error(PINS_UNREADABLE.format(reason=str(exc)))
        return
    if record is None and _deferred:
        note = (
            None if _deferred_from_share else _first_start_note(emhass_conf, params_secrets, params)
        )
        new = _new_record(_deferred_from_share, note)
        if _write(emhass_conf, new, logger):
            record = new
    if record is None:
        return  # PINS_NOT_WRITTEN was said when it could not be written
    note = record.get(FIRST_START)
    first_keys = _first_start_keys(note)
    first = first_keys is not None
    in_share = emhass_conf.get("config_in_share_addon") or False

    def trusted(key: str) -> bool:
        if record["config_from_share"] or in_share == "link":
            return False
        if not in_share:
            return True
        return first and key in first_keys and note["share"]

    conf = (params or {}).get("retrieve_hass_conf") or {}
    elements = _remote_elements(params)
    listed = _listed_elements(params)
    pins = dict(record["pins"])
    added = []
    for _, prefix, port in _db_logins(params_secrets):
        if prefix in pins:
            continue
        entry = norm_db(conf, prefix, port) if trusted(prefix) else None
        pins[prefix] = entry if valid_db_entry(entry) else None
        if pins[prefix] is not None:
            added.append(f"{_DB_LABELS[prefix]}: {display_db(pins[prefix])}")
    for name in sorted(stored_tokens(params_secrets, params)):
        key = REMOTE_PREFIX + name
        if key in pins:
            continue
        origins = _origins_of(elements, name) if trusted(key) else []
        pins[key] = origins or None
        if origins:
            users = ", ".join(f"'{_show(i)}'" for i, token, _ in listed if token == name)
            label = f"token of remote solver {users}" if users else "token of a remote solver"
            added.append(f"{label}: {display_remote(origins)}")
    if pins != record["pins"] or FIRST_START in record:
        new = dict(record)
        new["pins"] = pins
        new.pop(FIRST_START, None)  # this start completes the first one
        if _write(emhass_conf, new, logger):
            record = new
            if first and added:
                level = logging.WARNING if in_share else logging.INFO
                logger.log(level, FIRST_START_PINNED.format(pinned="; ".join(added)))
    for line in _held_lines(emhass_conf, params_secrets, params):
        logger.warning(line)


def _held_lines(emhass_conf, params_secrets, params) -> list[str]:
    """What each sink would say now: every stored database login, and every remote solver
    whose token is stored and that the page lists (an element with an id another element
    has, or one that is not a short lower-case name, belongs to a site that is not used:
    nothing is sent for it)."""
    conf = (params or {}).get("retrieve_hass_conf") or {}
    lines = []
    for _, prefix, _ in _db_logins(params_secrets):
        held = refusal(emhass_conf, prefix, conf)
        if held:
            lines.append(held)
    tokens = stored_tokens(params_secrets, params)
    for element_id, name, url in _listed_elements(params):
        if name in tokens:
            held = refusal(emhass_conf, "remote", url, token_name=name)
            if held:
                lines.append(f"site: the remote solver '{_show(element_id)}': {held}")
    return lines


# What the configuration page shows and confirms


def _label_remote(element_id: str, name: str, elements) -> str:
    label = f"token of remote solver '{_show(element_id)}'"
    others = [i for i, token, _ in elements if token == name and i != element_id]
    if others:
        label += " (also used by " + ", ".join(f"'{_show(i)}'" for i in others) + ")"
    return label


def _items(record, unreadable: bool, params_secrets, params) -> list[dict]:
    conf = (params or {}).get("retrieve_hass_conf") or {}
    pins = record["pins"] if record is not None else {}
    items = []
    for name, prefix, port in _db_logins(params_secrets):
        named = norm_db(conf, prefix, port)
        entry = pins.get(prefix) if prefix in pins else None
        shown = display_db(named) if valid_db_entry(named) else _show(str(named["host"]))
        if unreadable:
            confirmed = "unknown"
        elif entry is not None and valid_db_entry(entry):
            if not db_moved(entry, conf, name, prefix, port):
                continue
            confirmed = display_db(entry)
            if confirmed == shown:  # only the certificate setting differs
                confirmed, shown = display_db(entry, detail=True), display_db(named, detail=True)
        else:
            confirmed = display_db(entry)  # no server yet, or unknown
        can_confirm, cannot = _db_confirmable(named)
        items.append(
            {
                "key": prefix,
                "label": _DB_LABELS[prefix],
                "confirmed": confirmed,
                "named": shown,
                "change": _change_id(prefix, named),
                "can_confirm": can_confirm,
                "cannot": cannot,
            }
        )
    tokens = stored_tokens(params_secrets, params)
    elements = _listed_elements(params)
    for element_id, name, url in elements:
        if name not in tokens:
            continue
        origin = remote_origin(url)
        if origin is None:
            continue  # never sent: said in the log, nothing to confirm
        key = REMOTE_PREFIX + name
        entry = pins.get(key) if key in pins else None
        if unreadable:
            confirmed = "unknown"
        elif entry is not None and valid_remote_entry(entry):
            if remote_allowed(entry, url):
                continue
            confirmed = display_remote(entry)
        else:
            confirmed = display_remote(entry)
        item_key = ITEM_REMOTE_PREFIX + element_id
        items.append(
            {
                "key": item_key,
                "label": _label_remote(element_id, name, elements),
                "confirmed": confirmed,
                "named": _show(origin),
                # bound to the token too: the page never shows which token it is
                "change": _change_id(item_key, [origin, name]),
                "can_confirm": True,  # an origin is at most MAX_ORIGIN_LEN, shown whole
                "cannot": None,
            }
        )
    return items


def _rebuilt_pins(params_secrets, params) -> tuple[dict, list]:
    """The pins a rebuild writes, and the canonical list its change id is made from. The
    token names are in that list, so two remotes swapping their tokens change it; only
    the change id, a digest, leaves EMHASS."""
    conf = (params or {}).get("retrieve_hass_conf") or {}
    # as the page lists them: an element whose id another element has, or that is not a
    # short lower-case name, is left out, and a database server not shown whole stays
    # without a server
    elements = _listed_elements(params)
    pins, canonical = {}, []
    for _, prefix, port in _db_logins(params_secrets):
        named = norm_db(conf, prefix, port)
        pins[prefix] = named if _db_confirmable(named)[0] else None
        canonical.append([prefix, pins[prefix]])
    for name in sorted(stored_tokens(params_secrets, params)):
        origins = _origins_of(elements, name)
        pins[REMOTE_PREFIX + name] = origins or None
        users = sorted(i for i, token, _ in elements if token == name)
        canonical.append([ITEM_REMOTE_PREFIX + ",".join(users), origins or None, name])
    canonical.sort(key=lambda pair: orjson.dumps(pair, option=orjson.OPT_SORT_KEYS))
    return pins, canonical


def _state(emhass_conf) -> tuple[dict | None, bool]:
    """(record, unreadable as a whole): missing counts as unreadable in a web server."""
    try:
        record = _read(emhass_conf)
    except _Unreadable:
        return None, True
    return record, record is None and _pin_aware


def pending(emhass_conf: dict, params_secrets: dict, params: dict) -> dict:
    """The held logins and tokens the configuration page lists: {"items": [{key, label,
    confirmed, named, change, can_confirm, cannot}], "record_unreadable",
    "rebuild_change"}. Servers, ports, element ids and labels only. ``can_confirm`` is
    False, with ``cannot`` saying why, for a server the page cannot show whole."""
    if not _has_folder(emhass_conf):
        return {"items": [], "record_unreadable": True, "rebuild_change": None}
    record, unreadable = _state(emhass_conf)
    if record is None and not unreadable:
        return {"items": [], "record_unreadable": False, "rebuild_change": None}
    rebuild_change = None
    if unreadable:
        rebuild_change = _change_id(REBUILD_KEY, _rebuilt_pins(params_secrets, params)[1])
    return {
        "items": _items(record, unreadable, params_secrets, params),
        "record_unreadable": unreadable,
        "rebuild_change": rebuild_change,
    }


def _path_is_folder_or_link(emhass_conf) -> bool:
    path = state_files.pins_path(emhass_conf)
    return os.path.islink(path) or os.path.isdir(path)


def confirm(
    emhass_conf: dict,
    params_secrets: dict,
    params: dict,
    key,
    change,
    logger: logging.Logger,
) -> tuple[int, str | None]:
    """Confirm the server named for the item ``key`` (or rebuild the record), called with
    the configuration save lock held by an administrator's request. (HTTP status, a fixed
    text to answer with, or None when it was done)."""
    if not isinstance(key, str) or not isinstance(change, str):
        return 400, CONFIRM_UNKNOWN
    record, unreadable = _state(emhass_conf)
    if key == REBUILD_KEY:
        if not unreadable:
            return 400, REBUILD_NOT_NEEDED
        pins, canonical = _rebuilt_pins(params_secrets, params)
        if change != _change_id(REBUILD_KEY, canonical):
            return 409, CONFIRM_STALE
        if _path_is_folder_or_link(emhass_conf):
            return 409, REBUILD_REMOVE_BY_HAND
        new = _new_record(True)
        new["pins"] = pins
        if not _write_confirmed(emhass_conf, new, logger):
            return 500, CONFIRM_NOT_WRITTEN
        logger.warning(
            "Rebuilt server_pins.json from the current configuration: %s",
            _rebuild_summary(new, params_secrets, params),
        )
        return 200, None
    if unreadable:
        return 400, CONFIRM_RECORD_UNREADABLE
    item = next((i for i in _items(record, False, params_secrets, params) if i["key"] == key), None)
    if item is None:
        return 400, CONFIRM_UNKNOWN
    if change != item["change"]:
        return 409, CONFIRM_STALE
    if not item["can_confirm"]:
        return 400, CONFIRM_CANNOT.format(why=item["cannot"])
    pins = dict(record["pins"])
    conf = (params or {}).get("retrieve_hass_conf") or {}
    if key in _DBS:
        _, prefix, port = _DBS[key]
        named = norm_db(conf, prefix, port)
        if not valid_db_entry(named):
            return 400, CONFIRM_CANNOT.format(why=_db_cannot(named))
        pins[key] = named
    else:
        # The one element the item was made from (its URL and token are what the change
        # id covers, and what is written). Checked again here, though _items listed it
        element_id = key[len(ITEM_REMOTE_PREFIX) :]
        found = [e for e in _listed_elements(params) if e[0] == element_id]
        if len(found) != 1:
            return 400, CONFIRM_UNKNOWN
        _, name, url = found[0]
        origin = remote_origin(url)
        if origin is None or name not in stored_tokens(params_secrets, params):
            return 400, CONFIRM_UNKNOWN
        if change != _change_id(key, [origin, name]):
            return 409, CONFIRM_STALE
        pin_key = REMOTE_PREFIX + name
        entry = pins.get(pin_key)
        if valid_remote_entry(entry):
            if len(entry) >= MAX_ORIGINS:
                return 400, CONFIRM_CANNOT.format(why="too many servers for one token")
            pins[pin_key] = [*entry, origin]
        else:
            pins[pin_key] = [origin]
    new = dict(record)
    new["pins"] = pins
    # An administrator has looked at the servers now: a later start is not a first one,
    # so a login or token without a server there stays held until confirmed
    new.pop(FIRST_START, None)
    try:
        state_files.pins_content(new)
    except ValueError:
        return 400, CONFIRM_CANNOT.format(why="too long")
    if not _write_confirmed(emhass_conf, new, logger):
        return 500, CONFIRM_NOT_WRITTEN
    logger.info(
        "Confirmed %s for the %s (it was %s)", item["named"], item["label"], item["confirmed"]
    )
    return 200, None


def _confirmed_items(record, params_secrets, params) -> list[dict]:
    """The logins and tokens ``record`` allows now, as items (for the rebuild's log line)."""
    held = {i["key"] for i in _items(record, False, params_secrets, params)}
    conf = (params or {}).get("retrieve_hass_conf") or {}
    shown = []
    for _, prefix, port in _db_logins(params_secrets):
        if prefix not in held:
            shown.append(
                {"label": _DB_LABELS[prefix], "named": display_db(norm_db(conf, prefix, port))}
            )
    tokens = stored_tokens(params_secrets, params)
    elements = _listed_elements(params)
    for element_id, name, url in elements:
        origin = remote_origin(url)
        if origin is None or name not in tokens:
            continue
        if ITEM_REMOTE_PREFIX + element_id not in held:
            shown.append(
                {"label": _label_remote(element_id, name, elements), "named": _show(origin)}
            )
    return shown


def _rebuild_summary(record, params_secrets, params) -> str:
    """What a rebuilt record allows and holds, for its log line: labels and servers, and a
    count of the tokens no listed remote names (kept with no server)."""
    parts = [
        f"{item['label']}: {item['named']}"
        for item in _confirmed_items(record, params_secrets, params)
    ]
    parts += [
        f"{item['label']}: no server yet ({item['named']} is held)"
        for item in _items(record, False, params_secrets, params)
    ]
    named = {name for _, name, _ in _listed_elements(params)}
    unnamed = [
        key
        for key, entry in record["pins"].items()
        if key.startswith(REMOTE_PREFIX)
        and entry is None
        and key[len(REMOTE_PREFIX) :] not in named
    ]
    if unnamed:
        parts.append(f"{len(unnamed)} remote solver token(s) no listed remote names: no server yet")
    return "; ".join(parts) or "nothing stored"


def _write_confirmed(emhass_conf, record, logger) -> bool:
    try:
        state_files.write_pins(emhass_conf, record)
    except (OSError, ValueError) as exc:
        logger.error("server_pins.json could not be written (%s)", type(exc).__name__)
        return False
    return True
