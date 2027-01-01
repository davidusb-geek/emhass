import asyncio
import inspect
import logging
import ssl
import time
import urllib.parse as urlparse
from typing import Any

import meteorjson as orjson
import websockets

logger = logging.getLogger(__name__)

# websockets 15 and later connect through a proxy taken from the environment by default.
# The token goes in the first message, so never route it through a proxy. The REST calls
# (aiohttp) do not use environment proxies either.
_NO_PROXY = {"proxy": None} if "proxy" in inspect.signature(websockets.connect).parameters else {}

REDIRECTS_NOT_REFUSABLE = (
    "The installed websockets library cannot refuse a redirect, so the WebSocket connection "
    "is not opened: a redirect would carry the token to another host. Install websockets "
    "16.0 or later."
)

REDIRECT_NOT_FOLLOWED = (
    "Home Assistant's URL answered the WebSocket connection with a redirect, which is not "
    "followed: it could carry the token to another host. Set hass_url to the URL Home "
    "Assistant answers on directly."
)


def _without_redirects(connect):
    """``connect`` with every redirect refused, or None when it cannot refuse one.

    The token goes in the first message after the handshake, so following a redirect could
    hand it to another host. websockets' client asks ``process_redirect`` whether to follow
    one; its legacy client never asks, and follows redirects to other hosts.
    """
    if not callable(getattr(connect, "process_redirect", None)):
        return None

    class _ConnectWithoutRedirects(connect):
        def process_redirect(self, exc):
            # The 30x answer is raised as it is: never followed.
            return exc

    return _ConnectWithoutRedirects


_ws_connect = _without_redirects(websockets.connect)

# The largest message accepted from Home Assistant. retrieve_hass asks for one sensor's
# 5-minute statistics at a time, 30 days per request: about 1.5 MB at about 175 bytes a
# row (start, end, mean, min, max, last_reset, state, sum), so the limit is about five
# times the largest reply it asks for. Parsing a message
# takes up to about 27 times its size in memory (nested empty lists or objects; a real
# statistics reply about 16 times), so one message costs at most about 220 MB here.
MAX_MESSAGE_BYTES = 8 * 2**20
# Frames buffered before reading pauses (websockets' default is 16, up to 16 messages of
# MAX_MESSAGE_BYTES each waiting while one is parsed).
MAX_QUEUED_FRAMES = 2
# Seconds a request waits for its reply (the client's request_timeout)
REQUEST_TIMEOUT = 30.0

MESSAGE_TOO_BIG = (
    f"Home Assistant sent a WebSocket message larger than {MAX_MESSAGE_BYTES // 2**20} MiB, "
    "or a message in too many fragments, so EMHASS closed the connection."
)

# websockets' close code for a message over max_size (or in too many fragments)
_CLOSE_MESSAGE_TOO_BIG = 1009


class WebSocketError(Exception):
    pass


class AuthenticationError(WebSocketError):
    pass


class ConnectionError(WebSocketError):
    pass


class RequestError(WebSocketError):
    def __init__(self, code: str, message: str):
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


class AsyncWebSocketClient:
    def __init__(
        self,
        hass_url: str,
        long_lived_token: str,
        logger: logging.Logger | None = None,
        ping_interval: int = 30,
        reconnect_delay: int = 5,
        max_reconnect_attempts: int = 5,
    ):
        self.hass_url = hass_url
        self.token = long_lived_token.strip()
        self.logger = logger or logging.getLogger("AsyncWebSocketClient")
        self.ping_interval = ping_interval
        self.reconnect_delay = reconnect_delay
        self.max_reconnect_attempts = max_reconnect_attempts
        self.request_timeout = REQUEST_TIMEOUT

        self._ws = None
        self._connected = False
        self._authenticated = False
        self._id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._lock = asyncio.Lock()
        self._ping_task: asyncio.Task | None = None
        self._recv_task: asyncio.Task | None = None
        self._reconnects = 0

    @property
    def websocket_url(self) -> str:
        # For supervisor API, use the dedicated websocket endpoint
        if self.hass_url.startswith("http://supervisor/core/api"):
            return "ws://supervisor/core/websocket"
        else:
            # Standard Home Assistant instance
            parsed = urlparse.urlparse(self.hass_url)
            ws_scheme = "wss" if parsed.scheme == "https" else "ws"
            return f"{ws_scheme}://{parsed.netloc}/api/websocket"

    @property
    def connected(self) -> bool:
        return self._connected and self._authenticated

    def _get_ssl_context(self) -> ssl.SSLContext | None:
        if self.websocket_url.startswith("wss://"):
            return True  # Use Python's secure defaults
        return None

    def _next_id(self) -> int:
        self._id += 1
        return self._id

    async def startup(self):
        """Connect and authenticate."""
        await self._connect()

    async def shutdown(self):
        """Cleanly close connection."""
        async with self._lock:
            await self._cleanup()

    async def reconnect(self):
        """Force a reconnect."""
        async with self._lock:
            await self._reconnect_locked()

    async def _reconnect_locked(self):
        """Reconnect while the caller holds ``_lock``."""
        await self._cleanup()
        await asyncio.sleep(1)
        try:
            await asyncio.wait_for(self._connect(), timeout=10.0)
        except TimeoutError as e:
            self.logger.error("Reconnection timed out")
            raise ConnectionError("Reconnection timed out") from e
        except Exception as e:
            self.logger.error(f"Reconnection failed: {type(e).__name__}")
            raise

    async def _connect(self):
        """Internal connect/authenticate and start background tasks."""
        if _ws_connect is None:
            self.logger.error(REDIRECTS_NOT_REFUSABLE)
            raise ConnectionError(REDIRECTS_NOT_REFUSABLE)
        ssl_ctx = self._get_ssl_context()
        try:
            self._ws = await _ws_connect(
                self.websocket_url,
                ssl=ssl_ctx,
                ping_interval=None,
                max_size=MAX_MESSAGE_BYTES,
                max_queue=MAX_QUEUED_FRAMES,
                # No permessage-deflate: a message must cost its size on the wire, not a
                # thousandth of it, to reach the size limit.
                compression=None,
                **_NO_PROXY,
            )
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if isinstance(status, int) and 300 <= status < 400:
                self.logger.error(REDIRECT_NOT_FOLLOWED)
            raise
        # Authenticate
        msg = await asyncio.wait_for(self._ws.recv(), timeout=5.0)
        data = orjson.loads(msg)
        if data.get("type") != "auth_required":
            raise AuthenticationError("No auth_required")
        auth = orjson.dumps({"type": "auth", "access_token": self.token}).decode()
        await self._ws.send(auth)
        resp = orjson.loads(await asyncio.wait_for(self._ws.recv(), timeout=5.0))
        if resp.get("type") != "auth_ok":
            raise AuthenticationError("Invalid auth")
        self._authenticated = True
        self._connected = True
        self._recv_task = asyncio.create_task(self._receiver())
        self._ping_task = asyncio.create_task(self._ping_loop())
        self._reconnects = 0
        self.logger.info("Connected and authenticated")

    async def _cleanup(self):
        """Stop tasks and close ws."""
        self._connected = False
        self._authenticated = False
        if self._ping_task:
            self._ping_task.cancel()
        if self._recv_task:
            self._recv_task.cancel()
        if self._ws:
            await self._ws.close()
            self._ws = None
        for fut in self._pending.values():
            if not fut.done():
                fut.set_exception(ConnectionError("Connection closed"))
        self._pending.clear()

    async def _ping_loop(self):
        """Keep alive ping loop."""
        try:
            while self.connected:
                await asyncio.sleep(self.ping_interval)
                await self._ws.send(orjson.dumps({"id": self._next_id(), "type": "ping"}).decode())
        except Exception:
            pass

    async def _receiver(self):
        """Receive messages and route to pending futures."""
        try:
            while self.connected:
                msg = await self._ws.recv()
                data = orjson.loads(msg)
                # Not kept while the next message is read and parsed: only the reply
                # handed to its request stays, so one parsed message is held at a time.
                msg = None
                self._route(data)
                data = None
        except Exception as e:
            sent = getattr(e, "sent", None)
            if getattr(sent, "code", None) == _CLOSE_MESSAGE_TOO_BIG:
                self.logger.error(MESSAGE_TOO_BIG)
            else:
                # The type only: a close reason or an error text can quote the server
                self.logger.error(f"Receiver error: {type(e).__name__}")
            self._connected = False
            # Cancel pending futures
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("Connection lost"))
            self._pending.clear()

    def _route(self, data: Any) -> None:
        """Hand a message to the request it answers; anything else is dropped."""
        if not isinstance(data, dict):
            return
        mid = data.get("id")
        # Request ids are positive integers; any other id (a list, say) answers nothing
        known = isinstance(mid, int) and not isinstance(mid, bool)
        fut = self._pending.pop(mid, None) if known else None
        # A request that timed out has no future left, or a cancelled one
        if fut is None or fut.done():
            return
        if data.get("type") == "result" and not data.get("success", True):
            err = data.get("error")
            err = err if isinstance(err, dict) else {}
            fut.set_exception(RequestError(err.get("code", ""), err.get("message", "")))
        else:
            fut.set_result(data.get("result", None))

    async def send(self, msg_type: str, **kwargs) -> Any:
        """Send a command and await its response, for at most ``request_timeout`` seconds.

        :raises TimeoutError: when no response came in time; a late one is dropped.
        """
        mid = None
        try:
            async with asyncio.timeout(self.request_timeout):
                async with self._lock:
                    if not self.connected:
                        await self._reconnect_locked()
                    mid = self._next_id()
                    payload = {"id": mid, "type": msg_type, **kwargs}
                    fut = asyncio.get_running_loop().create_future()
                    self._pending[mid] = fut
                    await self._ws.send(orjson.dumps(payload).decode())
                return await fut
        finally:
            if mid is not None:
                self._pending.pop(mid, None)

    # Convenience API methods:
    async def get_config(self) -> dict[str, Any]:
        return await self.send("get_config")

    async def get_states(self) -> list[dict[str, Any]]:
        return await self.send("get_states")

    async def get_state(self, entity_id: str) -> dict[str, Any] | None:
        states = await self.get_states()
        return next((s for s in states if s["entity_id"] == entity_id), None)

    async def call_service(
        self, domain: str, service: str, service_data: dict = None, target: dict = None
    ):
        return await self.send(
            "call_service",
            domain=domain,
            service=service,
            service_data=service_data or {},
            target=target or {},
        )

    async def get_history(self, **kwargs):
        return await self.send("history/history_during_period", **kwargs)

    async def get_statistics(self, **kwargs):
        return await self.send("recorder/statistics_during_period", **kwargs)

    async def ping_time(self) -> float:
        start = time.perf_counter()
        await self.send("ping")
        return (time.perf_counter() - start) * 1000
