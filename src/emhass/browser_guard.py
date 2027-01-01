"""Browser-side protections for the EMHASS web server.

Two parts, attached with ``install(app)`` after the access-control hook:

**Server names and origins** (``before_request`` and ``before_websocket``). A browser
treats a response as part of the origin of the name it asked for, whatever address that
name resolved to (DNS rebinding), so EMHASS checks the name it is reached by. With access
control on the browser holds no credentials for an unknown name; while access control is
off, or whenever the operator lists names in ``EMHASS_ALLOWED_HOSTS``, a request is
refused with ``403`` unless:

- its ``Host`` is an IP address, ``localhost``, a name without a dot (``emhass``,
  a Docker service name), a name under a suffix only the local network resolves (``.local``,
  ``.lan``, ``.home``, ``.home.arpa``, ``.internal``, ``.localdomain``,
  ``.localhost``), or a name in ``EMHASS_ALLOWED_HOSTS``; and
- when it changes something (any method but GET, HEAD and OPTIONS, and every
  WebSocket handshake) and carries an ``Origin`` header, that origin is this
  server (same host and port as ``Host``) or its host is in
  ``EMHASS_ALLOWED_HOSTS``. Browsers send ``Origin`` on such requests, also over
  plain HTTP where they leave out ``Sec-Fetch-Site``.

A client that sends no ``Origin`` (curl, Home Assistant's ``rest_command``,
Node-RED, scripts) is judged by ``Host`` alone. ``/healthz``, the participant API
(which has a token of its own) and requests from Home Assistant's ingress proxy
(recognised by socket, see ``api_auth.is_trusted_ingress_request``) are not
checked. ``X-Forwarded-Host`` is never read: a page's script can set it.

The refusal is a fixed text that names the setting and never repeats a header.

**Response headers** (``after_request``). Every response from the app says who may frame it
(``frame-ancestors``): by default only EMHASS's own origin, with
``X-Frame-Options: SAMEORIGIN`` as well. ``EMHASS_FRAME_ANCESTORS`` can list
origins (``scheme://host[:port]``) and the word ``same-host``, which lets a page on
any port of the host name EMHASS was reached by frame it (a Home Assistant iframe
card on ``http://host:8123`` framing ``http://host:5000``; such a page can also get
a signed-in user to click EMHASS's buttons), for local and listed names only.
``*`` on its own lets any page frame EMHASS. Every response from the app also carries a
Content-Security-Policy that keeps the pages to their own origin for scripts,
styles, images, connections and forms. The pages still need inline scripts (the
Plotly charts are stored as HTML with inline script, and three handlers are
inline), so the policy allows inline script and does not by itself stop injected
markup from running; it stops such script from loading code or sending data to
another origin with fetch, images or forms. A response that already sets a policy
(``/api-token``) keeps it.

Both settings are read from the environment, or from the add-on's options.json
(``emhass_allowed_hosts``, ``emhass_frame_ancestors``) when it sets them, which
then wins, as it does for ``emhass_api_token``. An options value without a usable
entry is reported; for ``emhass_frame_ancestors`` it means EMHASS's own origin only,
for ``emhass_allowed_hosts`` the environment's value is used instead.
"""

from __future__ import annotations

import functools
import ipaddress
import logging
import os
import pathlib
import re
import time

import meteorjson as orjson
from quart import Quart, Response, request, websocket

from emhass import api_auth

ALLOWED_HOSTS_ENV = "EMHASS_ALLOWED_HOSTS"
FRAME_ANCESTORS_ENV = "EMHASS_FRAME_ANCESTORS"
# The same settings under the names an add-on would give them in options.json.
OPTION_NAMES = {
    ALLOWED_HOSTS_ENV: "emhass_allowed_hosts",
    FRAME_ANCESTORS_ENV: "emhass_frame_ancestors",
}

# Suffixes that are not delegated in public DNS, so no public name server answers for a
# name under them; only the local network (mDNS, the router, the operator's own
# resolver) answers for them.
LOCAL_SUFFIXES = ("localhost", "local", "lan", "home.arpa", "internal", "localdomain", "home")

# Endpoints this guard never refuses: the health check (container and uptime
# probes, which may use any name), and the participant API, which checks a
# token of its own whether access control is on or off.
EXEMPT_ENDPOINTS = frozenset({"healthz"}) | api_auth.OWN_TOKEN_ENDPOINTS

SAFE_METHODS = api_auth.SAFE_METHODS

# Refusals are logged as a count, at most once per this many seconds, never with
# the name or origin that was refused.
REFUSAL_LOG_INTERVAL_S = 60.0

# One label of a host name: letters, digits, hyphen and underscore (Docker and
# Compose names can hold underscores).
_LABEL = re.compile(r"[a-z0-9_](?:[a-z0-9_-]{0,61}[a-z0-9_])?\Z")
# A host name a CSP source can carry (host-char is letter, digit or hyphen).
_CSP_HOST = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\Z")
# One origin in EMHASS_FRAME_ANCESTORS: scheme://host[:port], host may start
# with "*." and the port may be "*".
_FRAME_SOURCE = re.compile(
    r"https?://(\*\.)?([a-z0-9_-]+(?:\.[a-z0-9_-]+)*|\[[0-9a-f:.]+\])(?::([0-9]{1,5}|\*))?\Z"
)
# The word in EMHASS_FRAME_ANCESTORS that lets pages on other ports of the same host frame EMHASS.
SAME_HOST = "same-host"
# An Origin header as browsers send it: scheme://host[:port], nothing else.
_ORIGIN = re.compile(
    r"(https?)://(\[[0-9a-f:.]+\]|[a-z0-9_.-]+)(?::([0-9]{1,5}))?\Z", re.IGNORECASE
)
_SCHEME_PREFIX = re.compile(r"https?://", re.IGNORECASE)

CSP_BASE = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

_HOST_REFUSED = (
    "EMHASS >> Refused: this server name is not allowed. EMHASS answers to IP addresses, "
    "localhost, names without a dot, names under .local, .lan, .home, .home.arpa, .internal, "
    ".localdomain and .localhost, and the names listed in EMHASS_ALLOWED_HOSTS "
    "(add-on option emhass_allowed_hosts). Add the name you use there, or open EMHASS by its "
    "IP address.\n"
)
_ORIGIN_REFUSED = (
    "EMHASS >> Refused: this change was sent by a page on another origin. If that page is "
    "EMHASS itself (for example behind a reverse proxy that changes the Host header or drops "
    "the port), add the host name from the browser's address bar to EMHASS_ALLOWED_HOSTS "
    "(add-on option emhass_allowed_hosts).\n"
)

_refusals: dict = {"count": 0, "since": None}

# Values from options.json, set by load_options() at start-up.
_options: dict[str, str] = {}


def _setting(env_name: str) -> str:
    """A setting from options.json when that sets it, else from the environment."""
    return _options.get(env_name) or os.environ.get(env_name, "")


def load_options(options_path: pathlib.Path | str | None, logger: logging.Logger) -> None:
    """Read ``emhass_allowed_hosts`` and ``emhass_frame_ancestors`` from options.json.

    A value may be a string (comma or space separated) or a list of strings. A file that
    is missing, unreadable or not a JSON object, and a value that is absent or empty, leave
    the environment in charge (the access-control setup reports such a file itself). A value
    of another type, or one with no usable entry, gets a warning that names the setting, never
    the value. Such an ``emhass_frame_ancestors`` means EMHASS's own origin only, whatever the
    environment says; such an ``emhass_allowed_hosts`` is ignored and the environment's list
    applies, so it can neither replace a good list nor turn the name check off."""
    _options.clear()
    if not options_path:
        return
    try:
        options = orjson.loads(pathlib.Path(options_path).read_bytes())
    except (OSError, orjson.JSONDecodeError):
        return
    if not isinstance(options, dict):
        return
    for env_name, option in OPTION_NAMES.items():
        value = options.get(option)
        if value is None:
            continue
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            value = " ".join(value)
        if isinstance(value, str) and not value.strip():
            continue
        usable = isinstance(value, str) and _usable(env_name, value)
        if usable:
            _options[env_name] = value
            continue
        problem = (
            "has no usable entry" if isinstance(value, str) else "is not text or a list of text"
        )
        if env_name == FRAME_ANCESTORS_ENV:
            # The operator asked for a frame rule here: an unusable one gets the strictest rule,
            # never a wider one from the environment (such as "*").
            _options[env_name] = "self"
            logger.warning(
                "%s in the options %s; only EMHASS's own origin may show EMHASS in a frame "
                "(%s from the environment is not used).",
                option,
                problem,
                env_name,
            )
        else:
            # Ignoring an unusable list never allows more: the environment's list, or none.
            logger.warning(
                "%s in the options %s; ignored, so %s from the environment applies (when set).",
                option,
                problem,
                env_name,
            )


def _usable(env_name: str, value: str) -> bool:
    """True when a value of this setting has at least one entry EMHASS can use."""
    if env_name == ALLOWED_HOSTS_ENV:
        entries, everything, _ = _parse_allowed_hosts(value)
        return everything or bool(entries)
    # every entry is same-host, self, none, an origin, or ignored ("*" alone is one entry, not
    # ignored)
    return len(_split_list(value)) > _parse_frame_ancestors(value)[3]


def _split_list(value: str) -> list[str]:
    return [item for item in re.split(r"[,\s]+", value.strip()) if item]


def _normalise_name(name: str) -> str | None:
    """A host (no port) in lower case without a trailing dot, or None when it is not a
    host name or an IP address. Browsers send names in ASCII (punycode); anything else is
    refused before lower-casing, which could map a non-ASCII letter to an ASCII one."""
    if not name.isascii() or "%" in name:
        return None  # non-ASCII, or an IPv6 zone id (a browser never sends one)
    name = name.strip().lower()
    if name.startswith("[") and name.endswith("]"):
        try:
            return str(ipaddress.IPv6Address(name[1:-1]))
        except ValueError:
            return None
    try:
        return str(ipaddress.ip_address(name))
    except ValueError:
        pass
    if name.endswith("."):
        name = name[:-1]
    if not name or len(name) > 253:
        return None
    if not all(_LABEL.match(label) for label in name.split(".")):
        return None
    return name


def split_host_header(value: str, padded_port: bool = True) -> tuple[str, int | None] | None:
    """``(host, port)`` from a Host header value, or None when it is malformed.

    A port with leading zeros (``host:05000``) is read as its number: browsers, curl, requests
    and aiohttp send the port without them, but Python's urllib copies them from the URL as
    typed. ``padded_port=False`` (for the operator's entries) refuses such a port."""
    value = value.strip()
    port_text = None
    if value.startswith("["):
        end = value.find("]")
        if end < 0:
            return None
        name, rest = value[: end + 1], value[end + 1 :]
        if rest:
            if not rest.startswith(":"):
                return None
            port_text = rest[1:]
    elif value.count(":") == 1:
        name, port_text = value.split(":")
    else:
        name = value  # no port, or a bare IPv6 address that a browser would never send
    port = None
    if port_text is not None:
        if not port_text.isascii() or not port_text.isdigit() or len(port_text) > 5:
            return None
        if not padded_port and port_text.startswith("0"):
            return None
        port = int(port_text)
        if not 1 <= port <= 65535:
            return None
    host = _normalise_name(name)
    return None if host is None else (host, port)


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def _numeric_top_label(name: str) -> bool:
    """True for a name whose last label is all digits: a browser reads such a name as an IPv4
    address (``0.0.1`` is 0.0.0.1), so as an entry it would never match a Host."""
    return name.rsplit(".", 1)[-1].isdigit()


def is_local_name(host: str) -> bool:
    """True for a (normalised) host that is an IP address or a name only the local network resolves."""
    if _is_ip(host) or "." not in host:
        return True
    return any(host == suffix or host.endswith("." + suffix) for suffix in LOCAL_SUFFIXES)


def _parse_host_entry(item: str) -> tuple[str, bool, int | None] | None:
    """``(name, covers_subdomains, port)`` for one EMHASS_ALLOWED_HOSTS entry, or None.

    Accepted: ``name``, ``name:port``, ``.name`` or ``*.name`` (the name and every name
    below it), each optionally written as an origin (``https://name[:port]/``). A port is
    written without leading zeros, as browsers write it."""
    if not item.isascii():
        return None
    text = item
    scheme = _SCHEME_PREFIX.match(text)
    if scheme:
        text = text[scheme.end() :]
        if text.endswith("/"):
            text = text[:-1]
    suffix = False
    if text.startswith("*."):
        suffix, text = True, text[2:]
    elif text.startswith("."):
        suffix, text = True, text[1:]
    parsed = split_host_header(text, padded_port=False) if text else None
    if parsed is None:
        return None
    if _is_ip(parsed[0]) and not suffix:
        return parsed[0], suffix, parsed[1]
    if _is_ip(parsed[0]) or _numeric_top_label(parsed[0]):
        return None  # "*.10.0.0.1", "*.0.0.1", "0.0.1": no Host a browser sends ends that way
    return parsed[0], suffix, parsed[1]


@functools.lru_cache(maxsize=16)
def _parse_allowed_hosts(value: str) -> tuple[tuple, bool, int]:
    """(entries, star, ignored) for a raw EMHASS_ALLOWED_HOSTS value (cached on the text)."""
    if value.strip() == "*":
        return (), True, 0
    entries, ignored = [], 0
    for item in _split_list(value):
        entry = _parse_host_entry(item)
        if entry is None:
            ignored += 1
        else:
            entries.append(entry)
    return tuple(entries), False, ignored


def allowed_hosts() -> tuple[tuple, bool]:
    """The operator's ``EMHASS_ALLOWED_HOSTS`` entries as ``(name, covers_subdomains, port)``
    and whether the setting is ``*`` (any name; only on its own). Entries that are not host
    names are ignored, which only narrows what is allowed."""
    entries, everything, _ = _parse_allowed_hosts(_setting(ALLOWED_HOSTS_ENV))
    return entries, everything


def _listed(host: str, entries: tuple, port: int | None = None, check_port: bool = False) -> bool:
    """True when ``host`` is a listed name. With ``check_port`` (an Origin), an entry that
    names a port also needs that port."""
    for name, suffix, entry_port in entries:
        match = host == name or (suffix and host.endswith("." + name))
        if match and (not check_port or entry_port is None or entry_port == port):
            return True
    return False


def guard_active() -> bool:
    """The name and origin checks run while access control is off, or when the operator
    listed at least one usable name (or ``*``)."""
    if api_auth.auth_disabled():
        return True
    entries, everything = allowed_hosts()
    return everything or bool(entries)


def host_allowed(host_header: str | None) -> bool:
    if host_header is None:
        return True  # an HTTP/1.0 client; a browser always sends Host
    parsed = split_host_header(host_header)
    if parsed is None:
        return False  # malformed, or present but empty
    entries, everything = allowed_hosts()
    return everything or is_local_name(parsed[0]) or _listed(parsed[0], entries)


_DEFAULT_PORTS = {"http": 80, "https": 443}


def _parse_origin(origin: str) -> tuple[str, str, int] | None:
    """``(scheme, host, port)`` for an Origin header in the exact form browsers send."""
    match = _ORIGIN.match(origin)
    if match is None:
        return None  # "null" (sandboxed frames, file pages), paths, user info, spaces
    scheme = match.group(1).lower()
    host = _normalise_name(match.group(2))
    port_text = match.group(3)
    if host is None:
        return None
    if port_text is None:
        return scheme, host, _DEFAULT_PORTS[scheme]
    if port_text.startswith("0") or int(port_text) > 65535:
        return None
    return scheme, host, int(port_text)


def origin_allowed(origin: str, host_header: str | None) -> bool:
    """True when ``origin`` (an Origin header) is this server or a host the operator listed."""
    entries, everything = allowed_hosts()
    if everything:
        return True
    parsed_origin = _parse_origin(origin)
    if parsed_origin is None:
        return False
    scheme, origin_host, origin_port = parsed_origin
    if host_header:
        parsed = split_host_header(host_header)
        if parsed is not None:
            host, port = parsed
            if host == origin_host and (port or _DEFAULT_PORTS[scheme]) == origin_port:
                return True
    return _listed(origin_host, entries, origin_port, check_port=True)


def _note_refusal() -> None:
    _refusals["count"] += 1
    now = time.monotonic()
    since = _refusals["since"]
    if since is not None and now - since < REFUSAL_LOG_INTERVAL_S:
        return
    # The server's own log, never app.logger: its handler writes the action log, which a
    # caller without credentials must not be able to fill (as web_server._note_malformed_request).
    logging.getLogger("uvicorn.error").warning(
        "%d request(s) refused since the last report because of their server name or origin "
        "(see %s in the documentation)",
        _refusals["count"],
        ALLOWED_HOSTS_ENV,
    )
    _refusals.update(count=0, since=now)


def _refused(text: str) -> Response:
    response = Response(text, status=403, content_type="text/plain")
    response.headers["Cache-Control"] = "no-store"
    return response


def _host_header(scope, headers) -> str | None:
    """The Host value, or None when the client sent none (Quart reports a missing Host as an
    empty one, so presence is read from the raw ASGI headers)."""
    raw = scope.get("headers") if isinstance(scope, dict) else None
    if raw is not None and not any(name.lower() == b"host" for name, _ in raw):
        return None
    return headers.get("Host")


def _refusal(scope, headers, check_origin: bool) -> Response | None:
    host = _host_header(scope, headers)
    if not host_allowed(host):
        _note_refusal()
        return _refused(_HOST_REFUSED)
    if check_origin:
        origins = headers.getlist("Origin")
        if origins and (len(origins) > 1 or not origin_allowed(origins[0], host)):
            _note_refusal()
            return _refused(_ORIGIN_REFUSED)
    return None


async def check_host_and_origin():
    """before_request hook. Returns None to let the request through."""
    if request.endpoint in EXEMPT_ENDPOINTS or not guard_active():
        return None
    if api_auth.is_trusted_ingress_request():
        return None
    return _refusal(request.scope, request.headers, check_origin=request.method not in SAFE_METHODS)


async def check_websocket_host_and_origin():
    """before_websocket hook. EMHASS has no WebSocket route today; this keeps a later one
    from being open to every page (WebSockets are not bound by the same-origin policy, so
    the Origin of every handshake is checked)."""
    if websocket.endpoint in EXEMPT_ENDPOINTS or not guard_active():
        return None
    if api_auth.is_trusted_ingress_request(websocket.scope):
        return None
    return _refusal(websocket.scope, websocket.headers, check_origin=True)


def _frame_source(item: str) -> str | None:
    """One origin entry of EMHASS_FRAME_ANCESTORS in the form a CSP source takes, or None."""
    if item.endswith("/"):
        item = item[:-1]  # an origin copied from the address bar
    match = _FRAME_SOURCE.match(item)
    if match is None:
        return None
    wildcard, host, port = match.groups()
    if host.startswith("["):
        if wildcard or _normalise_name(host) is None:
            return None
    elif _numeric_top_label(host) and (wildcard or not _is_ip(host)):
        return None  # "*.0.0.1", "0.0.1": a browser reads these as IPv4 addresses
    if port not in (None, "*") and (port.startswith("0") or not 1 <= int(port) <= 65535):
        return None  # 0, above the TCP range, or padded (it would reach the header as written)
    return item


@functools.lru_cache(maxsize=16)
def _parse_frame_ancestors(value: str) -> tuple[str, bool, tuple, int]:
    """(mode, same host, listed origins, ignored entries) for a raw EMHASS_FRAME_ANCESTORS
    value (cached on the text). mode is "any" (``*`` on its own), "self" (unset, ``self``,
    ``none``, or no usable entry: own origin only) or "list" (``same-host`` and/or origins)."""
    if value.strip() == "*":
        return "any", False, (), 0
    same_host, extra, ignored = False, [], 0
    for item in _split_list(value):
        item = item.lower()
        if item == SAME_HOST:
            same_host = True
        elif item in ("self", "'self'", "none", "'none'"):
            # EMHASS's own origin is always allowed; "none" is read as self (the ingress
            # panel frames EMHASS from that origin)
            continue
        elif (source := _frame_source(item)) is not None:
            if source not in extra:
                extra.append(source)
        else:
            ignored += 1
    if not same_host and not extra:
        return "self", False, (), ignored
    return "list", same_host, tuple(extra), ignored


def _same_host_sources(host_header: str | None) -> list[str]:
    """For ``same-host``: any port of the host name this request came by, as CSP sources (a
    Home Assistant iframe card on ``http://host:8123`` may frame ``http://host:5000``). Only for
    a name of a local class (an IP address, a name without a dot, a local suffix) or one listed
    in ``EMHASS_ALLOWED_HOSTS``: a name EMHASS knows nothing about is never written into the
    header, whether the name check is on or off. Empty for a Host that is missing or malformed,
    and for one a CSP source cannot carry (an IPv6 address, a name with ``_``)."""
    if not host_header:
        return []
    parsed = split_host_header(host_header)
    if parsed is None or not _CSP_HOST.match(parsed[0]):
        return []
    host = parsed[0]
    if not (is_local_name(host) or _listed(host, allowed_hosts()[0])):
        return []
    return [f"http://{host}:*", f"https://{host}:*"]


def _frame_rule(host_header: str | None) -> tuple[str, bool, bool]:
    """(sources, own origin only, whether the sources depend on the Host) for a request with
    this Host. With ``same-host`` they always do, also for a Host that is not named."""
    mode, same_host, extra, _ = _parse_frame_ancestors(_setting(FRAME_ANCESTORS_ENV))
    if mode == "any":
        return "*", False, False
    if mode == "self":
        return "'self'", True, False
    host_sources = _same_host_sources(host_header) if same_host else []
    sources = ["'self'"]
    for source in (*host_sources, *extra):
        if source not in sources:
            sources.append(source)
    return " ".join(sources), len(sources) == 1, same_host


def frame_ancestors(host_header: str | None = None) -> tuple[str, bool]:
    """The ``frame-ancestors`` sources for a request with this Host, and whether they are
    EMHASS's own origin only (then ``X-Frame-Options: SAMEORIGIN`` is sent as well).
    Entries in ``EMHASS_FRAME_ANCESTORS`` other than ``same-host``, ``self`` and
    ``scheme://host[:port]`` are ignored; ``*`` counts only as the whole setting."""
    sources, own_origin_only, _ = _frame_rule(host_header)
    return sources, own_origin_only


async def add_browser_headers(response):
    """after_request hook: framing rule and Content-Security-Policy on every response from the app."""
    sources, own_origin_only, by_host = _frame_rule(request.headers.get("Host"))
    if own_origin_only and "X-Frame-Options" not in response.headers:
        response.headers["X-Frame-Options"] = "SAMEORIGIN"
    if "Content-Security-Policy" not in response.headers:
        response.headers["Content-Security-Policy"] = f"{CSP_BASE}; frame-ancestors {sources}"
        if by_host:
            # The pages send no Cache-Control: a shared cache must not hand this header, which
            # depends on the Host, to a request made by another name.
            _vary_on_host(response)
    return response


def _vary_on_host(response) -> None:
    """Add ``Host`` to the response's ``Vary``, keeping every name already there, also from
    more than one ``Vary`` line (they are merged into one)."""
    names: list[str] = []
    for line in response.headers.getlist("Vary"):
        for name in line.split(","):
            name = name.strip()
            if name and name.lower() not in [known.lower() for known in names]:
                names.append(name)
    if "host" not in [name.lower() for name in names]:
        names.append("Host")
    response.headers["Vary"] = ", ".join(names)


def _source(env_name: str) -> str:
    """Where a setting came from, for start-up lines (never its value)."""
    return f"{OPTION_NAMES[env_name]} in the options" if env_name in _options else env_name


def log_status(logger: logging.Logger) -> None:
    """Start-up notes: entries of the two settings that were ignored (counted, not repeated),
    whether the name check is on, so an operator knows where a 403 comes from, and who may
    frame EMHASS, so a blank iframe card can be traced to the setting."""
    hosts_value = _setting(ALLOWED_HOSTS_ENV)
    entries, everything, ignored_hosts = _parse_allowed_hosts(hosts_value)
    frame_mode, same_host, frame_origins, ignored_frames = _parse_frame_ancestors(
        _setting(FRAME_ANCESTORS_ENV)
    )
    for count, setting, shape in (
        (ignored_hosts, ALLOWED_HOSTS_ENV, "a host name, .name or *.name, with an optional port"),
        (ignored_frames, FRAME_ANCESTORS_ENV, "same-host, self or scheme://host[:port]"),
    ):
        if count:
            logger.warning(
                "%d entr(ies) of %s ignored: each must be %s.", count, _source(setting), shape
            )
    if hosts_value.strip() and not entries and not everything:
        logger.warning(
            "%s has no usable entry, so it does not turn the server name check on.",
            _source(ALLOWED_HOSTS_ENV),
        )
    if frame_mode == "any":
        logger.warning(
            "%s is *: any page may show EMHASS in a frame.", _source(FRAME_ANCESTORS_ENV)
        )
    elif frame_mode == "self":
        logger.info(
            "Frames: only EMHASS's own origin may show EMHASS in a frame (see %s).",
            _source(FRAME_ANCESTORS_ENV),
        )
    else:
        logger.info(
            "Frames: EMHASS's own origin%s and %d origin(s) from %s may show EMHASS in a frame.",
            ", pages on any port of the same host (local and listed names)" if same_host else "",
            len(frame_origins),
            _source(FRAME_ANCESTORS_ENV),
        )
    if not guard_active():
        return
    if everything:
        logger.warning("%s is *: EMHASS answers to any server name.", _source(ALLOWED_HOSTS_ENV))
        return
    logger.info(
        "Server name check is on: IP addresses, localhost, names without a dot, local names and "
        "%d name(s) from %s are answered; others get 403.",
        len(entries),
        _source(ALLOWED_HOSTS_ENV),
    )


def install(app: Quart) -> None:
    app.before_request(check_host_and_origin)
    app.before_websocket(check_websocket_host_and_origin)
    app.after_request(add_browser_headers)
