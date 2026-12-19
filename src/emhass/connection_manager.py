import asyncio
import functools
import logging
import os
import traceback
import unicodedata
import urllib.parse

import aiohttp

from emhass.websocket_client import AsyncWebSocketClient, ConnectionError

try:  # installed with aiohttp, through yarl
    import idna
except ImportError:  # pragma: no cover
    idna = None

_global_client: AsyncWebSocketClient | None = None
_lock = asyncio.Lock()

# The Supervisor proxy URL, the only URL that may receive the Supervisor token (compared
# without a trailing slash). The proxy is HTTP only, so there is no https form.
SUPERVISOR_URLS = frozenset({"http://supervisor/core/api"})

SUPERVISOR_TOKEN_REFUSED = (
    "The Supervisor token is only sent to the Supervisor, and the Home Assistant URL is "
    "another host, so the token will not be sent. Give a long-lived access token for that "
    "URL in the add-on options (long_lived_token), the secrets file or --key, not in "
    "SUPERVISOR_TOKEN."
)

NO_WEBSOCKET_TOKEN = (
    "No Home Assistant token is set for this URL, so the WebSocket connection is not opened."
)


def is_supervisor_url(url: str | None) -> bool:
    """True when ``url`` is the Supervisor proxy, or unset (which means the Supervisor)."""
    if url is None or not str(url).strip() or str(url).strip() == "empty":
        return True
    return str(url).strip().rstrip("/").lower() in SUPERVISOR_URLS


def canonical_supervisor_url(url: str | None) -> str | None:
    """The Supervisor proxy URL in the exact form the request code builds on.

    The Supervisor URL written with other case, spaces or a trailing slash is returned as
    ``http://supervisor/core/api``. Anything else, including an unset or ``"empty"`` URL, is
    returned unchanged.
    """
    if url is None:
        return None
    normalised = str(url).strip().rstrip("/").lower()
    return normalised if normalised in SUPERVISOR_URLS else url


# A Supervisor token at least this long is also found inside a longer value ("Bearer <token>",
# the token with a stray character around it). A shorter one is only compared whole, so a short
# stand-in token cannot match a value by accident.
MIN_CONTAINED_TOKEN = 16


def holds_supervisor_token(token: str | None) -> bool:
    """True when ``token`` is the Supervisor token, or holds it with something around it.

    A copy changed inside (a character inserted, other case, cut short) is not found.
    Writing one takes the token itself, so it gives nothing away.
    """
    supervisor_token = os.getenv("SUPERVISOR_TOKEN", "").strip()
    if not supervisor_token:
        return False
    value = str(token or "")
    if value.strip() == supervisor_token:
        return True
    return len(supervisor_token) >= MIN_CONTAINED_TOKEN and supervisor_token in value


def is_supervisor_request_url(url: str | None) -> bool:
    """True when ``url`` is the Supervisor proxy's base URL or a path under it.

    For a full request URL, where ``is_supervisor_url`` compares base URLs. Unset is not the
    Supervisor here: a request URL is always given in full.
    """
    if url is None:
        return False
    value = str(url).strip().lower()
    return any(value == base or value.startswith(base + "/") for base in SUPERVISOR_URLS)


def is_supervisor_token_for_another_host(hass_url: str | None, token: str | None) -> bool:
    """True when ``token`` holds the Supervisor token and ``hass_url`` is not the Supervisor proxy.

    The Supervisor token is only for the Supervisor proxy and must never be sent to another host.
    """
    return holds_supervisor_token(token) and not is_supervisor_url(hass_url)


# The default hass_url, which is also the example in the docs and in
# secrets_emhass(example).yaml. RFC 2606 reserves .invalid for names that are sure to be
# invalid.
PLACEHOLDER_HASS_URL = "https://homeassistant.invalid:8123/"
# The example the docs and the example secrets file used before, a DuckDNS name.
# Existing installs may still have it set.
OLD_PLACEHOLDER_HASS_URL = "https://myhass.duckdns.org/"
# Both are treated as unset and never get a Home Assistant token. Only these two names
# and names under them match, not every .invalid name.
_PLACEHOLDER_HOSTS = ("homeassistant.invalid", "myhass.duckdns.org")
# The token build_secrets uses when none is set. It is an example, not a secret.
PLACEHOLDER_TOKEN = "thatverylongtokenhere"

PLACEHOLDER_URL_REFUSED = (
    f"hass_url is still the example from the docs ({PLACEHOLDER_HASS_URL} or the older "
    f"{OLD_PLACEHOLDER_HASS_URL}), so nothing is sent there, and no Home Assistant token. "
    "Set hass_url to your own Home Assistant URL (EMHASS_URL, the add-on option hass_url, "
    "the secrets file or --url)."
)

HASS_REDIRECT_REFUSED = (
    "Home Assistant's URL answered with a redirect, which EMHASS does not follow. Set "
    "hass_url to the address Home Assistant answers on directly (for example https:// "
    "instead of http:// when a proxy redirects http to https)."
)


def error_type(exc: BaseException) -> str:
    """An error for a log line: its type, and the HTTP status where it carries one. Never
    its text, which can quote what a server sent."""
    status = getattr(exc, "status", None)
    if isinstance(status, int) and not isinstance(status, bool):
        return f"{type(exc).__name__} (HTTP {status})"
    return type(exc).__name__


def error_frames(exc: BaseException) -> str:
    """Where an error was raised, for a DEBUG line: the stack frames only, not the
    error's text."""
    return "".join(traceback.format_tb(exc.__traceback__))


# Timeouts for every REST call to Home Assistant or the Supervisor (aiohttp's default is
# 300 s in total, per call). Connecting is local network work; sock_read is the longest
# silence between two reads (the first byte of the reply included), total the whole call
# including reading the body.
HASS_TIMEOUT = aiohttp.ClientTimeout(total=60, sock_connect=10, sock_read=30)
# A history request makes the recorder read a whole day of one sensor's states before the
# first byte, which can take a minute or more on a Raspberry Pi with a large database and
# eight requests at once. So the reply may be silent for the whole call; the total still
# bounds a server that sends it slowly.
HASS_HISTORY_TIMEOUT = aiohttp.ClientTimeout(total=120, sock_connect=10, sock_read=120)

REST_TIMED_OUT = (
    "Home Assistant did not answer {what} in time, so it failed (EMHASS waits at most "
    "{total:.0f} s for the call, {connect:.0f} s to connect and {read:.0f} s between two "
    "parts of the reply)."
)


def rest_timed_out(what: str, timeout: aiohttp.ClientTimeout) -> str:
    """The fixed text for a REST call to Home Assistant that ran out of time; ``what``
    names the call ("the configuration request", "the post to sensor.x")."""
    return REST_TIMED_OUT.format(
        what=what, total=timeout.total, connect=timeout.sock_connect, read=timeout.sock_read
    )


# The most a REST reply may hold once decompressed. EMHASS asks for the history without
# attributes (about 175 bytes a row): a day of one sensor reporting every second is about
# 14 MiB, so a history reply gets 32 MiB, about twice that. The configuration and one
# entity's state are kilobytes; 1 MiB leaves room for large attribute sets.
MAX_HISTORY_REPLY_BYTES = 32 * 2**20
MAX_SMALL_REPLY_BYTES = 2**20
_READ_CHUNK = 2**16

# Sent with every REST call to Home Assistant and the Supervisor except the history
# requests: the configuration, a state, a post and the Supervisor's /config are asked for
# uncompressed, so their size on the wire is their size in memory. The history requests
# ask for gzip only (HISTORY_COMPRESSION), so a large history moves about ten times fewer
# bytes. aiohttp's own default would also list deflate, and br or zstd when their modules
# are importable; an aiohttp server such as Home Assistant then picks deflate. read_bounded
# counts every reply, compressed or not, once decompressed, and also bounds a server that
# compresses a reply in another way than it was asked to.
NO_COMPRESSION = {"Accept-Encoding": "identity"}
HISTORY_COMPRESSION = {"Accept-Encoding": "gzip"}

REPLY_TOO_BIG = (
    "Home Assistant's reply to the {what} request is larger than {limit} MiB once "
    "decompressed, so it is not used."
)


async def read_bounded(response: aiohttp.ClientResponse, limit: int) -> bytearray | None:
    """The response body, decompressed, or None when it is larger than ``limit`` bytes.

    ``limit`` counts the decompressed bytes. aiohttp decompresses a compressed body as
    it is read (the history is asked for gzip, see HISTORY_COMPRESSION), so a few
    kilobytes on the wire can be megabytes here; reading stops as soon as the limit is
    passed, so the memory used by one reply stays within about twice the limit (the body
    and its copy while the buffer grows); the history path reads up to eight replies at
    once. aiohttp 3.14.5 or later decompresses in bounded pieces (pyproject's floor); an
    older one decompresses each piece it receives at once.
    """
    body = bytearray()
    async for chunk in response.content.iter_chunked(_READ_CHUNK):
        body += chunk
        if len(body) > limit:
            return None
    return body


HASS_URL_UNSET_REFUSED = (
    "hass_url is not set, so the Home Assistant token is not sent anywhere. Set hass_url to "
    "your own Home Assistant URL (EMHASS_URL, the add-on option hass_url, the secrets file "
    "or --url)."
)


# Full stops that IDNA (UTS 46) maps to "." in a host name.
_FULL_STOPS = str.maketrans({"\u3002": ".", "\uff0e": ".", "\uff61": "."})


def _idna_2003(name: str) -> bytes:
    """Python's own IDNA codec, which websockets and urllib use for a host name."""
    return name.encode("idna")


# How the clients turn a host name into a DNS name: aiohttp (through yarl) uses the
# idna package's UTS 46 mapping, websockets and urllib use Python's IDNA 2003 codec.
_ENCODERS = [_idna_2003]
if idna is not None:
    _ENCODERS.append(functools.partial(idna.encode, uts46=True))


def _simplify(text: str) -> str:
    """NFKC, the other full stops as ".", and no invisible format characters."""
    text = unicodedata.normalize("NFKC", text).translate(_FULL_STOPS)
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _dns_names(host: str) -> set[str]:
    """The DNS names a client may turn ``host`` into, lower case and without a final dot."""
    names = set()
    for form in {host, urllib.parse.unquote(host)}:
        for text in {form, _simplify(form)}:
            names.add(text.casefold())
            for encode in _ENCODERS:
                try:
                    names.add(encode(text).decode("ascii").lower())
                except ValueError:  # UnicodeError is one
                    pass  # no client can use this name either
    return {name.rstrip(".") for name in names}


def is_placeholder_hass_url(url: str | None) -> bool:
    """True when ``url`` points at one of the example hosts or a name under one.

    The host is taken from the URL as given (so percent-encoded characters in the
    user part cannot move it), then compared in every form the HTTP, WebSocket and
    urllib clients may turn it into: percent-decoded, NFKC, the other full stops,
    without invisible characters, case-folded, and through both IDNA encoders. An
    unparsable URL that names the host counts as a match.
    """
    if url is None:
        return False
    text = str(url).strip()
    if not text or text == "empty":
        return False
    for candidate in (text, _simplify(text)):
        if "://" not in candidate and not candidate.startswith("//"):
            candidate = "//" + candidate
        try:
            host = urllib.parse.urlsplit(candidate).hostname or ""
        except ValueError:
            decoded = _simplify(urllib.parse.unquote(text)).casefold()
            if any(example in decoded for example in _PLACEHOLDER_HOSTS):
                return True
            continue
        if any(
            name == example or name.endswith("." + example)
            for name in _dns_names(host)
            for example in _PLACEHOLDER_HOSTS
        ):
            return True
    return False


def is_refused_placeholder(hass_url: str | None, token: str | None) -> bool:
    """True when ``hass_url`` is an example host and ``token`` is not the example token.

    The example URL with the example token is an install with nothing set, which keeps its
    old behaviour. Any other token there means one was set without a URL (and has been or
    must be dropped), so nothing is sent to the example host.
    """
    return is_placeholder_hass_url(hass_url) and str(token or "").strip() != PLACEHOLDER_TOKEN


def is_real_token(token: str | None) -> bool:
    """True for a token someone set: not empty, not "empty" and not the example token."""
    return str(token or "").strip() not in ("", "empty", PLACEHOLDER_TOKEN)


def is_unset_hass_url(url: str | None) -> bool:
    """True when ``url`` is not set: None, blank or "empty"."""
    return url is None or str(url).strip() in ("", "empty")


def is_token_for_placeholder(hass_url: str | None, token: str | None) -> bool:
    """True when a real token (not empty and not the example one) would go to an example host."""
    return is_real_token(token) and is_placeholder_hass_url(hass_url)


async def _create_and_start_client(
    hass_url: str, token: str, logger: logging.Logger | None
) -> AsyncWebSocketClient:
    """Helper to create and start a new WebSocket client."""
    # Every WebSocket client is created here, so these checks cover them all. Reconnects
    # reuse the URL and token checked here, which nothing changes afterwards, and the
    # client never follows a redirect (websocket_client._ws_connect), so the token is only
    # sent to the host of this URL.
    if is_refused_placeholder(hass_url, token):
        if logger:
            logger.error(PLACEHOLDER_URL_REFUSED)
        raise ConnectionError(PLACEHOLDER_URL_REFUSED)
    if is_supervisor_token_for_another_host(hass_url, token):
        if logger:
            logger.error(SUPERVISOR_TOKEN_REFUSED)
        raise ConnectionError(SUPERVISOR_TOKEN_REFUSED)
    # An empty token can never authenticate, so don't open a connection just to send it.
    if not str(token or "").strip() or str(token).strip() == "empty":
        if logger:
            logger.error(NO_WEBSOCKET_TOKEN)
        raise ConnectionError(NO_WEBSOCKET_TOKEN)
    if logger:
        logger.debug(f"Creating new WebSocket client for {hass_url}")
    client = AsyncWebSocketClient(hass_url=hass_url, long_lived_token=token, logger=logger)
    try:
        await asyncio.wait_for(client.startup(), timeout=15.0)
        if logger:
            logger.info("WebSocket client started successfully")
        return client
    except TimeoutError:
        if logger:
            logger.error("WebSocket startup timed out")
        raise ConnectionError("WebSocket startup timed out") from None
    except Exception as e:
        if logger:
            # The type only: a close reason or an error text can quote the server
            logger.error(f"WebSocket startup failed: {type(e).__name__}")
        raise


async def _reconnect_client(client: AsyncWebSocketClient, logger: logging.Logger | None) -> None:
    """Helper to reconnect an existing WebSocket client."""
    if logger:
        logger.debug("WebSocket client exists but not connected, attempting reconnect")
    try:
        await asyncio.wait_for(client.reconnect(), timeout=15.0)
        if logger:
            logger.info("WebSocket client reconnected successfully")
    except TimeoutError:
        if logger:
            logger.error("WebSocket reconnect timed out")
        raise ConnectionError("WebSocket reconnect timed out") from None
    except Exception as e:
        if logger:
            logger.error(f"WebSocket reconnect failed: {type(e).__name__}")
        raise


async def get_websocket_client(
    hass_url: str, token: str, logger: logging.Logger | None = None
) -> AsyncWebSocketClient:
    """
    Get or create a global WebSocket client connection.

    :param hass_url: The Home Assistant URL
    :type hass_url: str
    :param token: Long-lived token for authentication
    :type token: str
    :param logger: Logger instance for logging
    :type logger: logging.Logger | None
    :return: Connected AsyncWebSocketClient instance
    :rtype: AsyncWebSocketClient
    :raises ConnectionError: If connection cannot be established
    """
    global _global_client
    async with _lock:
        if _global_client is None:
            # Logic extracted to helper
            _global_client = await _create_and_start_client(hass_url, token, logger)
        elif not _global_client.connected:
            # Logic extracted to helper
            try:
                await _reconnect_client(_global_client, logger)
            except Exception:
                # Ensure global is reset if reconnect fails
                _global_client = None
                raise
        elif logger:
            logger.debug("Using existing connected WebSocket client")
    return _global_client


async def close_global_connection():
    """
    Close the global WebSocket connection if it exists.
    """
    global _global_client

    async with _lock:
        if _global_client is not None:
            try:
                await _global_client.shutdown()
            except Exception:
                # Ignore errors during shutdown
                pass
            finally:
                _global_client = None


def is_connected() -> bool:
    """
    Check if the global WebSocket client is connected.

    :return: True if connected, False otherwise
    :rtype: bool
    """
    return _global_client is not None and _global_client.connected
