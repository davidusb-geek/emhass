"""Browser-side protections: server names (DNS rebinding), origins of changes, framing and the
Content-Security-Policy. The environment variable names are written out here, not imported, so
these tests fail (rather than error) on a build without the protections."""

import ast
import asyncio
import json
import logging
import os
import pathlib
import re
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
from quart import Quart, Response, websocket
from werkzeug.datastructures import Headers

from emhass import api_auth, state_files, utils, web_server

from .api_auth_support import ADMIN, BEARER, SUPERVISOR, TOKEN, AuthSupportBase

try:
    from emhass import browser_guard
except ImportError:  # a build without the protections: the tests below fail there
    browser_guard = None

ALLOWED_HOSTS = "EMHASS_ALLOWED_HOSTS"
FRAME_ANCESTORS = "EMHASS_FRAME_ANCESTORS"
ADDON_OPTION = "(add-on option emhass_allowed_hosts)"
HOST_REFUSED = "this server name is not allowed"
ORIGIN_REFUSED = "sent by a page on another origin"
# Names under reserved test suffixes (RFC 2606/6761): never resolved here, only sent as headers.
REBIND = "rebind.example:5000"
LAN_IP = "192.0.2.60:5000"
POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors "
)


class GuardBase(AuthSupportBase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        for name in (ALLOWED_HOSTS, FRAME_ANCESTORS):
            os.environ.pop(name, None)
        if browser_guard is not None:
            browser_guard._options.clear()
            browser_guard._refusals.update(count=0, since=None)

    async def asyncTearDown(self):
        if browser_guard is not None:
            browser_guard._options.clear()
        await super().asyncTearDown()

    def auth_off(self):
        os.environ[api_auth.DISABLE_ENV] = "true"

    async def text(self, response):
        return await response.get_data(as_text=True)


class TestServerNamesWithAuthOff(GuardBase):
    """While access control is off, a name a remote site could point at EMHASS is refused."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.auth_off()

    async def test_a_rebinding_name_cannot_read_or_change_anything(self):
        for method, path, kwargs in (
            ("GET", "/api/v1/last-run", {}),
            ("GET", "/", {}),
            ("GET", "/get-config", {}),
            ("GET", "/static/script.js", {}),
            ("POST", "/action/publish-data", {"json": {}}),
            ("POST", "/set-config", {"json": {}}),
            ("GET", "/no-such-page", {}),  # 404: no endpoint
            ("GET", "/action/publish-data", {}),  # 405: no endpoint either
            ("GET", "/login", {}),
            ("POST", "/login", {"form": {"token": "x"}}),
            ("GET", "/logout", {}),
            ("POST", "/logout", {}),
        ):
            with self.subTest(method=method, path=path):
                response = await self.send(method, path, headers={"Host": REBIND}, **kwargs)
                self.assertEqual(response.status_code, 403)
                body = await self.text(response)
                self.assertIn(HOST_REFUSED, body)
                self.assertIn(ALLOWED_HOSTS, body)
                self.assertIn(ADDON_OPTION, body)
                self.assertNotIn("rebind", body)  # the refused name is never repeated
                self.assertEqual(response.mimetype, "text/plain")
                self.assertEqual(response.headers.get("Cache-Control"), "no-store")
        self.mock_action.assert_not_awaited()

    async def test_names_a_remote_site_cannot_take_over_are_served(self):
        for host in (
            LAN_IP,
            "192.0.2.60",
            "[::1]:5000",
            "[fe80::1]:5000",
            "localhost:5000",
            "LOCALHOST.",
            "emhass.localhost:5000",
            "emhass:5000",
            "a0d7b954-emhass:5000",
            "emhass_emhass_1:5000",
            "homeassistant.local:5000",
            "homeassistant.local.:5000",
            "nas.lan",
            "box.home.arpa:5000",
            "home.arpa",  # a suffix on its own
            "emhass.internal",
            "emhass.localdomain",
            "emhass.home",
        ):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, 200)
                response = await self.send(
                    "POST", "/action/publish-data", headers={"Host": host}, json={}
                )
                self.assertEqual(response.status_code, 200)

    async def test_public_and_lookalike_names_are_refused(self):
        for host in (
            "emhass.example.com",
            "emhass.example.com:5000",
            "local.example",  # "local" as a first label is not the suffix
            "evil.local.example",
            "localhost.example",
            "192.0.2.60.example",
            "evil.example.",
            "evil.notlocal",  # a suffix counts only after a dot
            "evilhome.arpa",
            "evil.nothome",
            "60.2.0.192.in-addr.arpa",  # .arpa is public DNS; only .home.arpa is local
            "rebind.arpa",
            "a" * 63 + "." + "b" * 63 + "." + "c" * 63 + "." + "d" * 62 + ".local",  # 254 long
            "",  # present but empty
            "a b",  # malformed
            "emhass:50x0",
            "emhass:123456",
            "-bad-.example",
        ):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, 403)

    def test_a_request_without_host_is_judged_by_nothing_else(self):
        # HTTP/1.0 clients may leave Host out; browsers always send it. The test client always
        # sets one, so this is checked on the function the hook uses.
        self.assertTrue(browser_guard.host_allowed(None))
        self.assertFalse(browser_guard.host_allowed(""))
        self.assertFalse(browser_guard.host_allowed("rebind.example"))

    async def test_an_http_1_0_request_without_host_is_served(self):
        # straight through ASGI: the test client always adds a Host
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.0",
            "method": "GET",
            "scheme": "http",
            "path": "/api/v1/last-run",
            "raw_path": b"/api/v1/last-run",
            "query_string": b"",
            "root_path": "",
            "headers": [],
            "client": ("192.0.2.10", 40000),
            "server": ("0.0.0.0", 5000),
        }
        sent = []
        delivered = []
        done = asyncio.Event()

        async def receive():
            if delivered:  # stay connected until the full response body has gone out
                await done.wait()
                await asyncio.sleep(0)
                return {"type": "http.disconnect"}
            delivered.append(1)
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                done.set()

        await asyncio.wait_for(web_server.app(scope, receive, send), 30)
        self.assertEqual(sent[0]["status"], 200)
        # an empty Host is not a missing one
        scope["headers"] = [(b"host", b"")]
        sent.clear()
        delivered.clear()
        done.clear()
        await asyncio.wait_for(web_server.app(scope, receive, send), 30)
        self.assertEqual(sent[0]["status"], 403)

    async def test_the_refusal_text_fits_both_modes_and_names_every_local_suffix(self):
        response = await self.send("GET", "/", headers={"Host": REBIND})
        body = await self.text(response)
        self.assertNotIn("authentication is off", body)
        for suffix in (".local", ".lan", ".home", ".home.arpa", ".internal", ".localdomain"):
            self.assertIn(suffix, body)
        self.assertIn(".localhost", body)

    async def test_listed_names_are_served(self):
        os.environ[ALLOWED_HOSTS] = "emhass.example.com, .example.org  [2001:db8::5]"
        for host, expected in (
            ("emhass.example.com", 200),
            ("EMHASS.example.com:8443", 200),
            ("example.org", 200),
            ("deep.sub.example.org:5000", 200),
            ("[2001:db8::5]:5000", 200),
            ("badexample.org", 403),
            ("emhass.example.com.evil.example", 403),
            ("other.example.com", 403),
            ("sub.emhass.example.com", 403),  # an entry without a dot covers that name only
            (LAN_IP, 200),  # the defaults still hold next to a list
        ):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, expected)

    async def test_entries_written_as_origins_or_wildcards_are_understood(self):
        os.environ[ALLOWED_HOSTS] = "https://emhass.example.com/, *.example.org, HTTP://box.example"
        for host, expected in (
            ("emhass.example.com", 200),
            ("example.org", 200),
            ("deep.example.org", 200),
            ("box.example:5000", 200),
            ("badexample.org", 403),
        ):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, expected)

    async def test_forwarded_host_headers_are_not_read(self):
        # a rebound page's own script can add these to a same-origin request
        os.environ[ALLOWED_HOSTS] = "emhass.example.com"
        for name in ("X-Forwarded-Host", "Forwarded", "X-Original-Host", "X-Host"):
            value = "host=emhass.example.com" if name == "Forwarded" else "emhass.example.com"
            with self.subTest(header=name):
                response = await self.send(
                    "POST",
                    "/action/publish-data",
                    headers={"Host": REBIND, name: value},
                    json={},
                )
                self.assertEqual(response.status_code, 403)
        self.mock_action.assert_not_awaited()

    async def test_a_star_turns_the_name_check_off(self):
        os.environ[ALLOWED_HOSTS] = " * "
        response = await self.send("GET", "/api/v1/last-run", headers={"Host": REBIND})
        self.assertEqual(response.status_code, 200)
        # only on its own: a star inside a list is not a name, and is ignored
        os.environ[ALLOWED_HOSTS] = "emhass.example.com, *"
        response = await self.send("GET", "/api/v1/last-run", headers={"Host": REBIND})
        self.assertEqual(response.status_code, 403)

    async def test_entries_that_are_not_names_are_ignored(self):
        os.environ[ALLOWED_HOSTS] = "http://emhass.example.com/path, example.com;x, *.192.0.2.1, ,"
        for host in ("example.com;x", "emhass.example.com", "x.192.0.2.1"):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, 403)

    async def test_health_check_and_participant_api_are_not_checked(self):
        response = await self.send("GET", "/healthz", headers={"Host": REBIND})
        self.assertNotEqual(response.status_code, 403)
        response = await self.send(
            "POST", "/participant/v1/status", headers={"Host": REBIND}, json={}
        )
        self.assertNotIn(HOST_REFUSED, await self.text(response))

    async def test_home_assistant_ingress_is_not_checked(self):
        os.environ["SUPERVISOR_TOKEN"] = "x"  # the add-on: ingress listener on 8099
        response = await self.send(
            "POST",
            "/action/publish-data",
            port=8099,
            peer=SUPERVISOR,
            headers={
                "Host": "homeassistant.example.com:8123",
                "Origin": "https://homeassistant.example.com:8123",
                **ADMIN,
            },
            json={},
        )
        self.assertEqual(response.status_code, 200)
        # the same headers on the ingress port from anyone else are refused
        response = await self.send("GET", "/api/v1/last-run", port=8099, headers={"Host": REBIND})
        self.assertEqual(response.status_code, 403)

    def test_malformed_host_headers(self):
        for value in (
            "[::1",
            "[::1]x",
            "[::1]:",
            "a:b:c",
            "host:",
            ":5000",
            "h\u00e9.example",
            "\u212aemhass",
            "",
        ):
            with self.subTest(value=value):
                self.assertIsNone(browser_guard.split_host_header(value))
        self.assertEqual(browser_guard.split_host_header("[::1]:5000"), ("::1", 5000))
        self.assertEqual(browser_guard.split_host_header("Box.Lan."), ("box.lan", None))

    def test_ports_outside_the_tcp_range_and_zone_ids_are_malformed(self):
        for value in (
            "host:0",
            "host:65536",
            "host:99999",
            "[::1]:0",
            "[fe80::1%25eth0]",
            "[fe80::1%eth0]:5000",
            "fe80::1%eth0",
        ):
            with self.subTest(value=value):
                self.assertIsNone(browser_guard.split_host_header(value))
        self.assertEqual(browser_guard.split_host_header("host:1"), ("host", 1))
        self.assertEqual(browser_guard.split_host_header("host:65535"), ("host", 65535))
        # at most five digits, so a padded port is not read as a short one
        for value in ("host:000005000", "host:0005000", "host:005000"):
            with self.subTest(value=value):
                self.assertIsNone(browser_guard.split_host_header(value))

    async def test_a_host_with_a_port_outside_the_tcp_range_is_refused(self):
        for host in ("localhost:0", "192.0.2.60:65536", "emhass:99999", "[fe80::1%25eth0]:5000"):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, 403)

    async def test_a_padded_port_in_host_is_read_as_its_number(self):
        """Browsers, curl, requests and aiohttp send the port without leading zeros; Python's
        urllib copies them from the URL as typed, so such a Host is still answered."""
        self.assertEqual(browser_guard.split_host_header("localhost:00080"), ("localhost", 80))
        self.assertEqual(browser_guard.split_host_header("[::1]:05000"), ("::1", 5000))
        self.assertIsNone(browser_guard.split_host_header("localhost:00080", padded_port=False))
        self.assertEqual(
            browser_guard.split_host_header("localhost:80", padded_port=False), ("localhost", 80)
        )
        for host in ("192.0.2.60:05000", "localhost:00080", "[::1]:05000"):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, 200)

    def test_entries_with_a_padded_port_are_ignored(self):
        for entry in (
            "emhass.example.com:08443",
            "https://emhass.example.com:0443/",
            "*.example.org:05000",
            "192.0.2.7:080",
        ):
            with self.subTest(entry=entry):
                self.assertEqual(browser_guard._parse_allowed_hosts(entry), ((), False, 1))
        self.assertEqual(
            browser_guard._parse_allowed_hosts("emhass.example.com:8443")[0],
            (("emhass.example.com", False, 8443),),
        )

    def test_entries_a_browser_could_never_send_are_ignored(self):
        for entry in (
            "emhass.example.com:0",
            "emhass.example.com:99999",
            "*.0.0.1",
            ".0.0.1",
            "0.0.1",
            "*.example.123",
            "*.10.0.0.1",
            "[fe80::1%25eth0]",
        ):
            with self.subTest(entry=entry):
                self.assertIsNone(browser_guard._parse_host_entry(entry))
        for entry, parsed in (
            ("10.0.0.1", ("10.0.0.1", False, None)),
            ("10.0.0.1:5000", ("10.0.0.1", False, 5000)),
            ("*.123.example", ("123.example", True, None)),
            ("emhass.example.com:65535", ("emhass.example.com", False, 65535)),
        ):
            with self.subTest(entry=entry):
                self.assertEqual(browser_guard._parse_host_entry(entry), parsed)

    async def test_refusals_are_logged_as_a_count_without_the_name(self):
        # on the server's own log, never on app.logger (its handler writes the action log, which
        # a caller without credentials must not be able to fill)
        with self.assertNoLogs(web_server.app.logger, level="WARNING"):
            with self.assertLogs("uvicorn.error", level="WARNING") as logs:
                await self.send("GET", "/", headers={"Host": "secret-looking.example"})
        text = "\n".join(logs.output)
        self.assertIn(ALLOWED_HOSTS, text)
        self.assertNotIn("secret-looking", text)
        # at most once a minute: the next refusal is only counted
        with self.assertNoLogs("uvicorn.error", level="WARNING"):
            await self.send("GET", "/", headers={"Host": "secret-looking.example"})
        self.assertEqual(browser_guard._refusals["count"], 1)
        # a refusal for the Origin is counted and logged the same way, naming neither the
        # Origin nor the Host, in the line or in the answer
        browser_guard._refusals.update(count=0, since=None)
        with self.assertNoLogs(web_server.app.logger, level="WARNING"):
            with self.assertLogs("uvicorn.error", level="WARNING") as logs:
                response = await self.send(
                    "POST",
                    "/action/publish-data",
                    headers={
                        "Host": "own-name-marker.local:5000",
                        "Origin": "http://origin-marker.example",
                    },
                    json={},
                )
        self.assertEqual(response.status_code, 403)
        body = await self.text(response)
        self.assertIn(ORIGIN_REFUSED, body)
        text = "\n".join(logs.output)
        self.assertEqual(len(logs.output), 1)
        self.assertIn(ALLOWED_HOSTS, text)
        for marker in ("origin-marker", "own-name-marker"):
            self.assertNotIn(marker, text)
            self.assertNotIn(marker, body)
        self.assertEqual(browser_guard._refusals["count"], 0)


class TestOriginOfChangesWithAuthOff(GuardBase):
    """While access control is off, a change sent by a page on another origin is refused, also
    over plain HTTP where browsers leave out Sec-Fetch-Site."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.auth_off()

    async def post(self, host, origin=None, path="/action/publish-data", method="POST", **extra):
        headers = {"Host": host, **extra}
        if origin is not None:
            headers["Origin"] = origin
        return await self.send(method, path, headers=headers, json={})

    async def test_origin_must_be_this_server(self):
        for host, origin, expected in (
            (LAN_IP, None, 200),  # curl, rest_command, Node-RED
            (LAN_IP, "http://192.0.2.60:5000", 200),
            ("emhass.local:5000", "http://EMHASS.local:5000", 200),
            ("emhass.lan", "http://emhass.lan", 200),
            ("emhass.lan:80", "http://emhass.lan", 200),
            ("emhass.lan", "https://emhass.lan", 200),  # a TLS proxy that passes Host on
            ("emhass.lan:80", "https://emhass.lan", 403),  # port 443 is not port 80
            (LAN_IP, "http://192.0.2.60:8123", 403),  # another port, same host
            (LAN_IP, "http://attacker.example", 403),
            (LAN_IP, "http://203.0.113.5", 403),  # another IP literal
            (LAN_IP, "null", 403),
            (LAN_IP, "", 403),
            (LAN_IP, "http://192.0.2.60:5000/path", 403),
            (LAN_IP, "http://192.0.2.60:5000/", 403),  # browsers never add a slash
            (LAN_IP, "ftp://192.0.2.60:5000", 403),
            (LAN_IP, "http://192.0.2.60:99999", 403),
            # spellings no browser sends
            (LAN_IP, "http://user@192.0.2.60:5000", 403),
            (LAN_IP, "http://192.0.2.60:5000#@x", 403),
            (LAN_IP, "http://192.0.2.60:05000", 403),
            (LAN_IP, "http://192.0.2.60:5000\t", 403),
            (LAN_IP, " http://192.0.2.60:5000", 403),
        ):
            with self.subTest(host=host, origin=origin):
                response = await self.post(host, origin)
                self.assertEqual(response.status_code, expected)
                if expected == 403:
                    body = await self.text(response)
                    self.assertIn(ORIGIN_REFUSED, body)
                    self.assertIn(ALLOWED_HOSTS, body)
                    self.assertIn(ADDON_OPTION, body)
                    self.assertNotIn("attacker", body)
                    self.assertEqual(response.headers.get("Cache-Control"), "no-store")

    async def test_every_method_that_changes_something_is_checked(self):
        for method in ("POST", "PUT", "DELETE", "PATCH", "PROPFIND"):
            with self.subTest(method=method):
                response = await self.post(LAN_IP, "http://attacker.example", method=method)
                self.assertEqual(response.status_code, 403)
                self.assertIn(ORIGIN_REFUSED, await self.text(response))
        self.mock_action.assert_not_awaited()

    async def test_two_origin_headers_are_refused(self):
        headers = Headers([("Host", LAN_IP), ("Origin", "http://192.0.2.60:5000")])
        headers.add("Origin", "http://attacker.example")
        response = await self.send("POST", "/action/publish-data", headers=headers, json={})
        self.assertEqual(response.status_code, 403)

    async def test_a_proxy_that_rewrites_host_works_once_its_name_is_listed(self):
        # nginx's default: Host is the upstream, Origin is what the browser shows
        response = await self.post("127.0.0.1:5000", "https://emhass.example.com")
        self.assertEqual(response.status_code, 403)
        # X-Forwarded-Host is not read for the origin either: a page's script can set it
        response = await self.post(
            "127.0.0.1:5000",
            "https://emhass.example.com",
            **{"X-Forwarded-Host": "emhass.example.com"},
        )
        self.assertEqual(response.status_code, 403)
        os.environ[ALLOWED_HOSTS] = "emhass.example.com"
        response = await self.post("127.0.0.1:5000", "https://emhass.example.com")
        self.assertEqual(response.status_code, 200)

    async def test_a_proxy_that_drops_the_port_works_once_the_name_is_listed(self):
        # nginx proxy_set_header Host $host on a non-default port
        response = await self.post("emhass.lan", "http://emhass.lan:8080")
        self.assertEqual(response.status_code, 403)
        os.environ[ALLOWED_HOSTS] = "emhass.lan"
        response = await self.post("emhass.lan", "http://emhass.lan:8080")
        self.assertEqual(response.status_code, 200)

    async def test_a_listed_port_is_kept_for_origins(self):
        os.environ[ALLOWED_HOSTS] = "emhass.example.com:8443"
        for origin, expected in (
            ("https://emhass.example.com:8443", 200),
            ("https://emhass.example.com", 403),
            ("http://emhass.example.com:9000", 403),
        ):
            with self.subTest(origin=origin):
                response = await self.post("127.0.0.1:5000", origin)
                self.assertEqual(response.status_code, expected)
        # an Origin port outside 1-65535 is not a browser's Origin, also for a name listed without a port
        os.environ[ALLOWED_HOSTS] = "emhass.example.com"
        for origin in ("https://emhass.example.com:65536", "https://emhass.example.com:99999"):
            with self.subTest(origin=origin):
                response = await self.post("127.0.0.1:5000", origin)
                self.assertEqual(response.status_code, 403)
        # the server name itself is judged without the port
        response = await self.send(
            "GET", "/api/v1/last-run", headers={"Host": "emhass.example.com"}
        )
        self.assertEqual(response.status_code, 200)

    async def test_a_star_turns_the_origin_check_off_too(self):
        os.environ[ALLOWED_HOSTS] = "*"
        response = await self.post(LAN_IP, "http://attacker.example")
        self.assertEqual(response.status_code, 200)

    async def test_reads_are_not_judged_by_origin(self):
        response = await self.send(
            "GET",
            "/api/v1/last-run",
            headers={"Host": LAN_IP, "Origin": "http://attacker.example"},
        )
        self.assertEqual(response.status_code, 200)

    async def test_cross_site_fetch_metadata_is_still_refused(self):
        response = await self.send(
            "POST",
            "/action/publish-data",
            headers={"Host": LAN_IP, "Sec-Fetch-Site": "cross-site"},
            json={},
        )
        self.assertEqual(response.status_code, 403)
        self.mock_action.assert_not_awaited()


class TestAuthOnIsUnchangedUnlessNamesAreListed(GuardBase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        await self.enable()

    async def test_any_name_with_the_token(self):
        response = await self.send(
            "POST",
            "/action/publish-data",
            headers={
                "Host": "emhass.example.com",
                "Origin": "https://emhass.example.com",
                **BEARER,
            },
            json={},
        )
        self.assertEqual(response.status_code, 200)

    async def test_without_credentials_a_rebinding_name_gets_nothing(self):
        response = await self.send("GET", "/api/v1/last-run", headers={"Host": REBIND})
        self.assertEqual(response.status_code, 401)

    async def test_an_explicit_list_applies_with_auth_on(self):
        os.environ[ALLOWED_HOSTS] = "emhass.example.com"
        headers = {"Host": "other.example.com", **BEARER}
        response = await self.send("GET", "/api/v1/last-run", headers=headers)
        self.assertEqual(response.status_code, 403)
        self.assertNotIn("authentication is off", await self.text(response))
        headers["Host"] = "emhass.example.com"
        response = await self.send("GET", "/api/v1/last-run", headers=headers)
        self.assertEqual(response.status_code, 200)

    async def test_a_list_without_a_usable_entry_does_not_turn_the_check_on(self):
        os.environ[ALLOWED_HOSTS] = "http://emhass.example.com/path, example.com;x"
        response = await self.send(
            "GET", "/api/v1/last-run", headers={"Host": "emhass.example.com", **BEARER}
        )
        self.assertEqual(response.status_code, 200)
        logger = logging.getLogger("test_browser_guard_unusable")
        with self.assertLogs(logger, level="WARNING") as logs:
            browser_guard.log_status(logger)
        self.assertIn("no usable entry", "\n".join(logs.output))

    async def test_the_login_form_works_with_a_list_by_name_and_by_ip(self):
        os.environ[ALLOWED_HOSTS] = "emhass.example.com"
        for host in ("emhass.example.com:5000", LAN_IP):
            with self.subTest(host=host):
                response = await self.send(
                    "POST",
                    "/login",
                    headers={"Host": host, "Origin": f"http://{host}"},
                    form={"token": TOKEN},
                )
                self.assertEqual(response.status_code, 303)
                self.assertIn("emhass_session", response.headers.get("Set-Cookie", ""))
        # a form posted from an opaque origin (sandboxed frame, data: page) is still refused
        response = await self.send(
            "POST", "/login", headers={"Host": LAN_IP, "Origin": "null"}, form={"token": TOKEN}
        )
        self.assertEqual(response.status_code, 403)
        # ... and so is a name that is not allowed, also for /login and /logout
        for path in ("/login", "/logout"):
            with self.subTest(path=path):
                response = await self.send("POST", path, headers={"Host": REBIND})
                self.assertEqual(response.status_code, 403)

    async def test_the_login_page_lets_the_browser_send_its_origin(self):
        # with no-referrer, Chromium sends "Origin: null" on the form post, which the origin
        # check refuses; same-origin keeps the referrer away from other sites
        response = await self.send("GET", "/login")
        html = await self.text(response)
        self.assertIn('<meta name="referrer" content="same-origin">', html)
        self.assertNotIn("no-referrer", html)


def csp_directives(value):
    out = {}
    for part in value.split(";"):
        words = part.split()
        if words:
            out[words[0]] = words[1:]
    return out


class TestFramingAndPolicyHeaders(GuardBase):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        await self.enable()

    async def test_every_response_carries_the_policy_and_frames_only_from_its_own_origin(self):
        cases = [
            ("GET", "/", {"Accept": "text/html"}),  # redirect to the login page
            ("GET", "/login", {}),
            ("GET", "/logout", {}),
            ("GET", "/healthz", {}),
            ("GET", "/api/v1/last-run", {}),  # 401
            ("GET", "/api/v1/last-run", BEARER),
            ("GET", "/static/script.js", BEARER),
            ("GET", "/", BEARER),
            ("GET", "/configuration", BEARER),
            ("GET", "/no-such-page", BEARER),  # 404
        ]
        expected = POLICY + "'self'"
        for method, path, headers in cases:
            with self.subTest(path=path, headers=sorted(headers)):
                response = await self.send(method, path, headers={"Host": LAN_IP, **headers})
                self.assertEqual(response.headers.get("Content-Security-Policy"), expected)
                self.assertEqual(response.headers.get("X-Frame-Options"), "SAMEORIGIN")
                # the header does not depend on the Host, so caches need not tell names apart
                self.assertNotIn("host", response.headers.get("Vary", "").lower())

    async def test_same_host_frames_are_allowed_only_when_asked_for(self):
        os.environ[FRAME_ANCESTORS] = "same-host"
        for host, sources in (
            ("192.0.2.60:5000", "http://192.0.2.60:* https://192.0.2.60:*"),
            (
                "homeassistant.local:5000",
                "http://homeassistant.local:* https://homeassistant.local:*",
            ),
            ("EMHASS:5000", "http://emhass:* https://emhass:*"),
            ("localhost", "http://localhost:* https://localhost:*"),
        ):
            with self.subTest(host=host):
                response = await self.send("GET", "/login", headers={"Host": host})
                self.assertEqual(
                    response.headers["Content-Security-Policy"], POLICY + "'self' " + sources
                )
                # X-Frame-Options cannot name other ports; browsers use frame-ancestors
                self.assertNotIn("X-Frame-Options", response.headers)
                # the header names the Host: a cache must keep one copy per name
                self.assertIn("Host", response.headers.get("Vary", ""))

    async def test_same_host_never_names_a_host_emhass_does_not_know(self):
        """With access control on and no list the name check is off, so any Host is served;
        such a name is still not written into the header (it is not a local name or listed)."""
        for value in ("same-host", "same-host http://ha.example:8123"):
            os.environ[FRAME_ANCESTORS] = value
            for host in ("evil.example.com", "evil.example.com:5000", "EMHASS.EXAMPLE.COM."):
                with self.subTest(value=value, host=host):
                    response = await self.send("GET", "/login", headers={"Host": host})
                    self.assertEqual(response.status_code, 200)
                    csp = response.headers["Content-Security-Policy"]
                    self.assertNotIn("example.com", csp)
                    # the header still depends on the Host (a local name gets more sources)
                    self.assertIn("Host", response.headers.get("Vary", ""))
        os.environ[FRAME_ANCESTORS] = "same-host"
        os.environ[ALLOWED_HOSTS] = "*"  # any name answered, but still none named
        response = await self.send("GET", "/login", headers={"Host": "evil.example.com"})
        self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")
        self.assertEqual(response.headers.get("X-Frame-Options"), "SAMEORIGIN")

    async def test_same_host_names_a_listed_public_name(self):
        os.environ[FRAME_ANCESTORS] = "same-host"
        os.environ[ALLOWED_HOSTS] = "emhass.example.com, .example.org"
        for host, sources in (
            ("emhass.example.com", "http://emhass.example.com:* https://emhass.example.com:*"),
            ("deep.example.org:8443", "http://deep.example.org:* https://deep.example.org:*"),
        ):
            with self.subTest(host=host):
                response = await self.send("GET", "/login", headers={"Host": host})
                self.assertEqual(
                    response.headers["Content-Security-Policy"], POLICY + "'self' " + sources
                )

    async def test_hosts_a_policy_cannot_name_frame_only_from_their_own_origin(self):
        os.environ[FRAME_ANCESTORS] = "same-host"
        for host in ("[::1]:5000", "emhass_emhass_1:5000", "a b", "x;y", ""):
            with self.subTest(host=host):
                response = await self.send("GET", "/healthz", headers={"Host": host})
                self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")
                self.assertEqual(response.headers.get("X-Frame-Options"), "SAMEORIGIN")

    async def test_a_name_the_check_refuses_is_not_named_as_a_frame_source(self):
        os.environ[FRAME_ANCESTORS] = "same-host"
        os.environ[ALLOWED_HOSTS] = "emhass.example.com"  # turns the name check on
        response = await self.send("GET", "/login", headers={"Host": REBIND})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")
        # a refused name on an endpoint the check skips is not named either
        response = await self.send("GET", "/healthz", headers={"Host": REBIND})
        self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")

    async def test_self_keeps_frames_to_the_own_origin(self):
        for value in (None, "", "self", " 'self' ", "SELF", "self, 'self'", "junk"):
            with self.subTest(value=value):
                if value is None:
                    os.environ.pop(FRAME_ANCESTORS, None)
                else:
                    os.environ[FRAME_ANCESTORS] = value
                response = await self.send("GET", "/login", headers={"Host": LAN_IP})
                self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")
                self.assertEqual(response.headers.get("X-Frame-Options"), "SAMEORIGIN")

    async def test_same_host_can_be_combined_with_listed_origins(self):
        os.environ[FRAME_ANCESTORS] = "self, http://ha.example:8123 SAME-HOST"
        logger = logging.getLogger("test_browser_guard_combined")
        with self.assertLogs(logger, level="INFO") as logs:
            browser_guard.log_status(logger)
        # "self" in a list is understood, not counted as an ignored entry
        self.assertFalse(any("ignored" in line for line in logs.output), logs.output)
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        self.assertEqual(
            csp_directives(response.headers["Content-Security-Policy"])["frame-ancestors"],
            [
                "'self'",
                "http://192.0.2.60:*",
                "https://192.0.2.60:*",
                "http://ha.example:8123",
            ],
        )
        self.assertNotIn("X-Frame-Options", response.headers)

    async def test_the_pages_only_load_their_own_scripts_and_styles(self):
        """The policy allows scripts and styles from EMHASS only: no page may reference another
        origin for them (relative URLs only, so ingress keeps working)."""
        for path in ("/", "/configuration", "/login"):
            response = await self.send("GET", path, headers=BEARER)
            self.assertIn("Content-Security-Policy", response.headers)
            html = await self.text(response)
            refs = re.findall(r"<script[^>]*\ssrc=\"([^\"]*)\"", html)
            refs += re.findall(r"<link[^>]*\shref=\"([^\"]*)\"", html)
            for ref in refs:
                with self.subTest(path=path, ref=ref):
                    self.assertNotRegex(ref, r"^(?:[a-z]+:)?//|^/")

    async def test_listed_origins_may_frame_emhass(self):
        os.environ[FRAME_ANCESTORS] = (
            "http://192.0.2.60:8123/, https://HA.example.com https://*.example.net:*"
        )
        response = await self.send("GET", "/login", headers={"Host": "[::1]:5000"})
        csp = csp_directives(response.headers["Content-Security-Policy"])
        self.assertEqual(
            csp["frame-ancestors"],
            [
                "'self'",
                "http://192.0.2.60:8123",
                "https://ha.example.com",
                "https://*.example.net:*",
            ],
        )
        # X-Frame-Options cannot name origins; browsers that know frame-ancestors use it instead
        self.assertNotIn("X-Frame-Options", response.headers)
        # listed origins do not bring the same-host sources with them
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        self.assertEqual(
            csp_directives(response.headers["Content-Security-Policy"])["frame-ancestors"],
            [
                "'self'",
                "http://192.0.2.60:8123",
                "https://ha.example.com",
                "https://*.example.net:*",
            ],
        )
        self.assertNotIn("Host", response.headers.get("Vary", ""))

    async def test_frame_ancestor_entries_cannot_change_the_policy(self):
        os.environ[FRAME_ANCESTORS] = (
            "http://ok.example; script-src * 'unsafe-eval', 'none', javascript:x, "
            "http://a.example/x, http://digits.example:\u0665\u0660"
        )
        response = await self.send("GET", "/login", headers={"Host": "[::1]:5000"})
        value = response.headers["Content-Security-Policy"]
        self.assertEqual(value, POLICY + "'self'")
        self.assertTrue(value.isascii())

    async def test_vary_host_is_sent_whenever_same_host_is_on(self):
        os.environ[FRAME_ANCESTORS] = "same-host"
        for host in (LAN_IP, "evil.example.com", "[::1]:5000", "emhass_box:5000"):
            with self.subTest(host=host):
                response = await self.send("GET", "/login", headers={"Host": host})
                self.assertEqual(response.headers.getlist("Vary"), ["Host"])
        os.environ[FRAME_ANCESTORS] = "http://ha.example:8123"  # listed origins only
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        self.assertEqual(response.headers.getlist("Vary"), [])

    async def test_same_host_is_matched_as_a_whole_entry(self):
        for value in ("xsame-host", "same-host;", "same-hostx", "same_host", "'same-host'"):
            with self.subTest(value=value):
                os.environ[FRAME_ANCESTORS] = value
                response = await self.send("GET", "/login", headers={"Host": LAN_IP})
                self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")
                self.assertEqual(response.headers.get("X-Frame-Options"), "SAMEORIGIN")
                self.assertEqual(response.headers.getlist("Vary"), [])
        # an origin whose host is the word is that origin only, not the same-host rule
        os.environ[FRAME_ANCESTORS] = "http://same-host:8123"
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        self.assertEqual(
            response.headers["Content-Security-Policy"], POLICY + "'self' http://same-host:8123"
        )
        self.assertEqual(response.headers.getlist("Vary"), [])

    async def test_padded_frame_ports_are_ignored(self):
        os.environ[FRAME_ANCESTORS] = (
            "http://a.example:08443 https://b.example:0443 http://10.0.0.1:080 http://c.example:8443"
        )
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        csp = csp_directives(response.headers["Content-Security-Policy"])
        self.assertEqual(csp["frame-ancestors"], ["'self'", "http://c.example:8443"])

    def test_quoted_self_is_not_counted_as_ignored(self):
        logger = logging.getLogger("test_browser_guard_quoted_self")
        for value in ("'self'", "self 'self'", "'SELF', http://ha.example:8123"):
            with self.subTest(value=value):
                os.environ[FRAME_ANCESTORS] = value
                with self.assertLogs(logger, level="INFO") as logs:
                    browser_guard.log_status(logger)
                self.assertNotIn("ignored", "\n".join(logs.output))
        os.environ[FRAME_ANCESTORS] = "'self' 'unsafe-inline'"
        with self.assertLogs(logger, level="INFO") as logs:
            browser_guard.log_status(logger)
        self.assertIn(f"1 entr(ies) of {FRAME_ANCESTORS} ignored", "\n".join(logs.output))

    async def test_frame_entries_a_browser_could_never_match_are_ignored(self):
        os.environ[FRAME_ANCESTORS] = (
            "http://a.example:0 http://b.example:65536 http://c.example:99999 http://*.0.0.1 "
            "http://0.0.1 https://*.10.0.0.1 http://[fe80::1%25eth0] http://*.[::1] "
            "http://d.example:65535 http://10.0.0.1:1"
        )
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        csp = csp_directives(response.headers["Content-Security-Policy"])
        self.assertEqual(
            csp["frame-ancestors"], ["'self'", "http://d.example:65535", "http://10.0.0.1:1"]
        )

    async def test_a_star_counts_only_on_its_own(self):
        os.environ[FRAME_ANCESTORS] = "http://ok.example *"
        response = await self.send("GET", "/login", headers={"Host": "[::1]:5000"})
        csp = csp_directives(response.headers["Content-Security-Policy"])
        self.assertEqual(csp["frame-ancestors"], ["'self'", "http://ok.example"])

    def test_ignored_entries_are_counted_at_start_up_not_repeated(self):
        os.environ[FRAME_ANCESTORS] = "http://ok.example, javascript:zzz-secret-looking"
        os.environ[ALLOWED_HOSTS] = "fine.example, bad/zzz-secret-looking"
        logger = logging.getLogger("test_browser_guard_status")
        with self.assertLogs(logger, level="INFO") as logs:
            browser_guard.log_status(logger)
        text = "\n".join(logs.output)
        self.assertIn(f"1 entr(ies) of {ALLOWED_HOSTS} ignored", text)
        self.assertIn(f"1 entr(ies) of {FRAME_ANCESTORS} ignored", text)
        self.assertIn("Server name check is on", text)
        self.assertNotIn("zzz-secret-looking", text)

    def test_the_frame_rule_in_force_is_named_at_start_up(self):
        """A blank iframe card can be traced to the setting from the log."""
        logger = logging.getLogger("test_browser_guard_frames")
        for value, level, expected in (
            (None, "INFO", "Frames: only EMHASS's own origin may show EMHASS in a frame"),
            ("self", "INFO", "Frames: only EMHASS's own origin may show EMHASS in a frame"),
            (
                "same-host http://ha.example:8123",
                "INFO",
                "Frames: EMHASS's own origin, pages on any port of the same host (local and "
                "listed names) and 1 origin(s) from EMHASS_FRAME_ANCESTORS",
            ),
            (
                "http://ha.example:8123",
                "INFO",
                "Frames: EMHASS's own origin and 1 origin(s) from EMHASS_FRAME_ANCESTORS",
            ),
            ("*", "WARNING", "EMHASS_FRAME_ANCESTORS is *: any page may show EMHASS in a frame"),
        ):
            with self.subTest(value=value):
                if value is None:
                    os.environ.pop(FRAME_ANCESTORS, None)
                else:
                    os.environ[FRAME_ANCESTORS] = value
                with self.assertLogs(logger, level="INFO") as logs:
                    browser_guard.log_status(logger)
                lines = [line for line in logs.output if expected in line]
                self.assertEqual(len(lines), 1, logs.output)
                self.assertTrue(lines[0].startswith(level + ":"))
                self.assertNotIn("ha.example", "\n".join(logs.output))

    async def test_a_star_lets_any_page_frame_emhass(self):
        os.environ[FRAME_ANCESTORS] = "*"
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "*")
        self.assertNotIn("X-Frame-Options", response.headers)


class TestSettingsFromAddonOptions(GuardBase):
    """The add-on can pass both settings in options.json; there they replace the environment."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.auth_off()
        self.logger = logging.getLogger("test_browser_guard_options")

    def write_options(self, options):
        path = self.dir / "options.json"
        path.write_text(json.dumps(options), encoding="utf-8")
        return path

    async def test_options_are_read_and_win_over_the_environment(self):
        os.environ[ALLOWED_HOSTS] = "env.example.com"
        path = self.write_options(
            {
                "emhass_allowed_hosts": ["emhass.example.com", ".example.org"],
                "emhass_frame_ancestors": "https://ha.example.com",
            }
        )
        browser_guard.load_options(path, self.logger)
        for host, expected in (
            ("emhass.example.com", 200),
            ("deep.example.org", 200),
            ("env.example.com", 403),
        ):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, expected)
        response = await self.send("GET", "/api/v1/last-run", headers={"Host": "[::1]:5000"})
        self.assertEqual(
            response.headers["Content-Security-Policy"], POLICY + "'self' https://ha.example.com"
        )

    async def test_empty_or_missing_options_leave_the_environment_in_charge(self):
        os.environ[ALLOWED_HOSTS] = "env.example.com"
        for path in (
            self.write_options({"emhass_allowed_hosts": "", "emhass_frame_ancestors": None}),
            self.dir / "missing.json",
            None,
        ):
            with self.subTest(path=path):
                browser_guard.load_options(path, self.logger)
                response = await self.send(
                    "GET", "/api/v1/last-run", headers={"Host": "env.example.com"}
                )
                self.assertEqual(response.status_code, 200)

    def test_a_value_of_another_type_is_ignored_without_repeating_it(self):
        path = self.write_options({"emhass_allowed_hosts": {"zzz-secret-looking": 1}})
        with self.assertLogs(self.logger, level="WARNING") as logs:
            browser_guard.load_options(path, self.logger)
        text = "\n".join(logs.output)
        self.assertIn("emhass_allowed_hosts", text)
        self.assertNotIn("zzz-secret-looking", text)
        self.assertEqual(browser_guard._options, {})

    async def test_a_list_with_items_that_are_not_text_is_ignored(self):
        os.environ[ALLOWED_HOSTS] = "env.example.com"
        path = self.write_options(
            {
                "emhass_allowed_hosts": ["emhass.example.com", 7],
                "emhass_frame_ancestors": ["same-host", None, ["zzz-secret-looking"]],
            }
        )
        with self.assertLogs(self.logger, level="WARNING") as logs:
            browser_guard.load_options(path, self.logger)
        text = "\n".join(logs.output)
        self.assertIn("emhass_allowed_hosts in the options is not text", text)
        self.assertIn("emhass_frame_ancestors in the options is not text", text)
        self.assertNotIn("zzz-secret-looking", text)
        # the frame rule falls to EMHASS's own origin; the host list is dropped
        self.assertEqual(browser_guard._options, {FRAME_ANCESTORS: "self"})
        # the environment's host list stays in charge, and no item of the list was joined into it
        for host, expected in (("env.example.com", 200), ("emhass.example.com", 403)):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, expected)

    def test_a_file_that_is_not_an_object_leaves_the_environment_in_charge(self):
        for content in (
            b"[]",
            b'["emhass_allowed_hosts"]',
            b'"x"',
            b"5",
            b"null",
            b"not json",
            b"\xff\xfe",
        ):
            with self.subTest(content=content):
                path = self.dir / "options.json"
                path.write_bytes(content)
                browser_guard.load_options(path, self.logger)  # does not raise
                self.assertEqual(browser_guard._options, {})
        browser_guard.load_options(self.dir, self.logger)  # a folder
        self.assertEqual(browser_guard._options, {})

    def test_a_reload_forgets_values_the_file_no_longer_sets(self):
        path = self.write_options(
            {"emhass_allowed_hosts": "a.example.com", "emhass_frame_ancestors": "same-host"}
        )
        browser_guard.load_options(path, self.logger)
        self.assertEqual(set(browser_guard._options), {ALLOWED_HOSTS, FRAME_ANCESTORS})
        for later in ({"emhass_allowed_hosts": "b.example.com"}, {}, None):
            with self.subTest(later=later):
                if later is None:
                    browser_guard.load_options(None, self.logger)
                    expected = {}
                else:
                    browser_guard.load_options(self.write_options(later), self.logger)
                    expected = {ALLOWED_HOSTS: later["emhass_allowed_hosts"]} if later else {}
                self.assertEqual(browser_guard._options, expected)

    def test_start_up_lines_say_where_a_setting_came_from(self):
        self.write_options({"emhass_allowed_hosts": "*", "emhass_frame_ancestors": "*"})
        browser_guard.load_options(self.dir / "options.json", self.logger)
        with self.assertLogs(self.logger, level="INFO") as logs:
            browser_guard.log_status(self.logger)
        text = "\n".join(logs.output)
        self.assertIn("emhass_allowed_hosts in the options is *: EMHASS answers to any", text)
        self.assertIn("emhass_frame_ancestors in the options is *: any page may show", text)

    def test_the_frames_line_names_the_options_when_they_set_it(self):
        for value, expected in (
            ("self", "(see emhass_frame_ancestors in the options)"),
            (["same-host"], "from emhass_frame_ancestors in the options may show"),
            ("http://ha.example:8123", "1 origin(s) from emhass_frame_ancestors in the options"),
        ):
            with self.subTest(value=value):
                os.environ[FRAME_ANCESTORS] = "http://env.example:8123"
                browser_guard.load_options(
                    self.write_options({"emhass_frame_ancestors": value}), self.logger
                )
                with self.assertLogs(self.logger, level="INFO") as logs:
                    browser_guard.log_status(self.logger)
                frames = [line for line in logs.output if "Frames:" in line]
                self.assertEqual(len(frames), 1, logs.output)
                self.assertIn(expected, frames[0])
                self.assertNotIn(FRAME_ANCESTORS, frames[0])
        # without the option the line names the environment variable
        browser_guard.load_options(self.write_options({}), self.logger)
        for value in ("self", "same-host"):
            with self.subTest(env=value):
                os.environ[FRAME_ANCESTORS] = value
                with self.assertLogs(self.logger, level="INFO") as logs:
                    browser_guard.log_status(self.logger)
                frames = [line for line in logs.output if "Frames:" in line]
                self.assertIn(FRAME_ANCESTORS, frames[0])
                self.assertNotIn("in the options", frames[0])

    async def test_an_option_without_a_usable_entry_leaves_the_environment_in_charge(self):
        os.environ.pop(api_auth.DISABLE_ENV, None)
        await self.enable()  # access control on: only the environment's list turns the check on
        os.environ[ALLOWED_HOSTS] = "emhass.example.com"
        os.environ[FRAME_ANCESTORS] = "http://ha.example:8123"
        path = self.write_options(
            {
                "emhass_allowed_hosts": "bad/zzz-secret-looking, x;zzz-secret-looking",
                "emhass_frame_ancestors": ["javascript:zzz-secret-looking", "same_host"],
            }
        )
        with self.assertLogs(self.logger, level="WARNING") as logs:
            browser_guard.load_options(path, self.logger)
        text = "\n".join(logs.output)
        self.assertIn("emhass_allowed_hosts in the options has no usable entry", text)
        self.assertIn(
            "emhass_frame_ancestors in the options has no usable entry; only EMHASS's own origin",
            text,
        )
        self.assertIn(ALLOWED_HOSTS, text)
        self.assertNotIn("zzz-secret-looking", text)
        self.assertNotIn("same_host", text)
        self.assertEqual(browser_guard._options, {FRAME_ANCESTORS: "self"})
        # the name check stays on with the environment's list; the frame rule is the strict
        # one, not the environment's origin
        for host, expected in (("emhass.example.com", 200), ("other.example.com", 403)):
            with self.subTest(host=host):
                response = await self.send(
                    "GET", "/api/v1/last-run", headers={"Host": host, **BEARER}
                )
                self.assertEqual(response.status_code, expected)
        response = await self.send("GET", "/login", headers={"Host": "emhass.example.com"})
        self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")
        self.assertEqual(response.headers["X-Frame-Options"], "SAMEORIGIN")
        with self.assertLogs(self.logger, level="INFO") as logs:
            browser_guard.log_status(self.logger)
        text = "\n".join(logs.output)
        self.assertIn(f"1 name(s) from {ALLOWED_HOSTS} are answered", text)
        self.assertIn(
            "Frames: only EMHASS's own origin may show EMHASS in a frame "
            "(see emhass_frame_ancestors in the options)",
            text,
        )
        # a value with one usable entry is used, and its other entries are counted
        browser_guard.load_options(
            self.write_options({"emhass_frame_ancestors": "'self' javascript:x"}), self.logger
        )
        self.assertEqual(browser_guard._options, {FRAME_ANCESTORS: "'self' javascript:x"})

    async def test_same_host_from_the_options(self):
        browser_guard.load_options(
            self.write_options({"emhass_frame_ancestors": ["same-host"]}), self.logger
        )
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        self.assertEqual(
            response.headers["Content-Security-Policy"],
            POLICY + "'self' http://192.0.2.60:* https://192.0.2.60:*",
        )

    async def test_an_unusable_frame_option_is_self_even_with_a_star_in_the_environment(self):
        """A frame value in options.json that EMHASS cannot use gets the strict rule; it never
        hands over to a wider rule from the environment."""
        os.environ[FRAME_ANCESTORS] = "*"
        for value in (
            "sefl",
            "same_host",
            "https://ha.example.com/zzz-path",
            ["xsame-host", "same-host;"],
            5,
            {"same-host": True},
            ["same-host", 1],
        ):
            with self.subTest(value=value):
                with self.assertLogs(self.logger, level="WARNING") as logs:
                    browser_guard.load_options(
                        self.write_options({"emhass_frame_ancestors": value}), self.logger
                    )
                text = "\n".join(logs.output)
                self.assertIn("only EMHASS's own origin may show EMHASS in a frame", text)
                self.assertIn(f"({FRAME_ANCESTORS} from the environment is not used)", text)
                for part in ("sefl", "same_host", "zzz-path", "xsame"):
                    self.assertNotIn(part, text)
                self.assertEqual(browser_guard._options, {FRAME_ANCESTORS: "self"})
                response = await self.send("GET", "/login", headers={"Host": LAN_IP})
                self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")
                self.assertEqual(response.headers["X-Frame-Options"], "SAMEORIGIN")
                with self.assertLogs(self.logger, level="INFO") as logs:
                    browser_guard.log_status(self.logger)
                text = "\n".join(logs.output)
                self.assertIn("Frames: only EMHASS's own origin", text)
                self.assertNotIn("is *", text)
        # an empty value is not set: the environment applies
        browser_guard.load_options(self.write_options({"emhass_frame_ancestors": " "}), self.logger)
        self.assertEqual(browser_guard._options, {})
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "*")

    async def test_none_is_read_as_self(self):
        """CSP's 'none' would also refuse EMHASS's own origin (the ingress panel); EMHASS reads
        it as self, without counting it as an ignored entry."""
        for value in ("none", "'none'", "NONE", "self, none"):
            for where in ("env", "options"):
                with self.subTest(value=value, where=where):
                    if where == "env":
                        os.environ[FRAME_ANCESTORS] = value
                        browser_guard.load_options(None, self.logger)
                    else:
                        os.environ[FRAME_ANCESTORS] = "*"
                        browser_guard.load_options(
                            self.write_options({"emhass_frame_ancestors": value}), self.logger
                        )
                        self.assertEqual(browser_guard._options, {FRAME_ANCESTORS: value})
                    response = await self.send("GET", "/login", headers={"Host": LAN_IP})
                    self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")
                    self.assertEqual(response.headers["X-Frame-Options"], "SAMEORIGIN")
                    with self.assertLogs(self.logger, level="INFO") as logs:
                        browser_guard.log_status(self.logger)
                    text = "\n".join(logs.output)
                    self.assertIn("Frames: only EMHASS's own origin", text)
                    self.assertNotIn("ignored", text)
        # next to an origin, none adds nothing and takes nothing away
        browser_guard.load_options(None, self.logger)
        os.environ[FRAME_ANCESTORS] = "none http://ha.example:8123"
        response = await self.send("GET", "/login", headers={"Host": LAN_IP})
        self.assertEqual(
            response.headers["Content-Security-Policy"], POLICY + "'self' http://ha.example:8123"
        )

    async def test_an_unusable_host_option_keeps_the_environment_list(self):
        """For the host list the fallback is the safe direction: the environment's list, or
        none (which never turns the check off)."""
        os.environ[ALLOWED_HOSTS] = "env.example.com"
        for value in ("bad/name", 5, ["ok.example.com", 2]):
            with self.subTest(value=value):
                browser_guard.load_options(
                    self.write_options({"emhass_allowed_hosts": value}), self.logger
                )
                self.assertEqual(browser_guard._options, {})
                for host, expected in (("env.example.com", 200), ("ok.example.com", 403)):
                    response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                    self.assertEqual(response.status_code, expected)

    # The options an add-on writes for itself. Both settings are optional text there ("str?"
    # with no default), so options.json has no key for them until the user fills one in.
    ADDON_OPTIONS = {
        "hass_url": "empty",
        "data_path": "default",
        "config_path": "default",
        "server_ip": "0.0.0.0",
        "remote_solver_tokens": [],
    }

    async def test_an_addon_that_leaves_both_options_unset_keeps_the_strict_frame_rule(self):
        """Only EMHASS's own origin may frame it until the user asks for more: same-host is
        never switched on by an add-on install that does not set the option."""
        browser_guard.load_options(self.write_options(dict(self.ADDON_OPTIONS)), self.logger)
        self.assertEqual(browser_guard._options, {})
        for host in (LAN_IP, "homeassistant.local:5000", "emhass:5000", "localhost:5000"):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.headers["Content-Security-Policy"], POLICY + "'self'")
                self.assertEqual(response.headers["X-Frame-Options"], "SAMEORIGIN")
                self.assertNotIn("host", response.headers.get("Vary", "").lower())
        with self.assertLogs(self.logger, level="INFO") as logs:
            browser_guard.log_status(self.logger)
        frames = [line for line in logs.output if "Frames:" in line]
        self.assertEqual(len(frames), 1, logs.output)
        self.assertIn("Frames: only EMHASS's own origin may show EMHASS in a frame", frames[0])

    async def test_text_values_as_the_addon_writes_them(self):
        """What a user types into the add-on's two text options reaches EMHASS as one string."""
        for value, sources, same_host in (
            ("same-host", "'self' http://192.0.2.60:* https://192.0.2.60:*", True),
            ("http://homeassistant.local:8123", "'self' http://homeassistant.local:8123", False),
            (
                "same-host, http://homeassistant.local:8123",
                "'self' http://192.0.2.60:* https://192.0.2.60:* http://homeassistant.local:8123",
                True,
            ),
        ):
            with self.subTest(value=value):
                browser_guard.load_options(
                    self.write_options({**self.ADDON_OPTIONS, "emhass_frame_ancestors": value}),
                    self.logger,
                )
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": LAN_IP})
                self.assertEqual(response.headers["Content-Security-Policy"], POLICY + sources)
                self.assertNotIn("X-Frame-Options", response.headers)
                self.assertEqual("Host" in response.headers.get("Vary", ""), same_host)
        browser_guard.load_options(
            self.write_options(
                {**self.ADDON_OPTIONS, "emhass_allowed_hosts": "emhass.example.com, *.tail.invalid"}
            ),
            self.logger,
        )
        for host, expected in (
            ("emhass.example.com", 200),
            ("pi.tail.invalid:5000", 200),
            ("other.example.com", 403),
        ):
            with self.subTest(host=host):
                response = await self.send("GET", "/api/v1/last-run", headers={"Host": host})
                self.assertEqual(response.status_code, expected)


class TestDocsDescribeTheAddonOptions(unittest.TestCase):
    """docs/api_authentication.md tells add-on users how to set the two options, and keeps
    EMHASS's own origin as the framing default."""

    DOC = pathlib.Path(__file__).resolve().parents[1] / "docs" / "api_authentication.md"

    def setUp(self):
        self.text = " ".join(self.DOC.read_text(encoding="utf-8").split())

    def has(self, fragment):
        # a plain truth test, so a failure names the fragment and not the whole page
        return fragment in self.text

    def test_the_add_on_options_are_described_as_available_in_an_add_on_that_offers_them(self):
        for option in ("emhass_allowed_hosts", "emhass_frame_ancestors"):
            self.assertTrue(self.has(f"`{option}`"), option)
        for stale in (
            "cannot set this yet",
            "does not offer these options yet",
            "cannot set it until",
        ):
            self.assertFalse(self.has(stale), stale)
        # each place that sends add-on users to the option says it needs an add-on that offers it
        self.assertGreaterEqual(self.text.count("add-on version that"), 3)
        # and no add-on version is named
        self.assertIsNone(re.search(r"add-on (?:version )?v?\d+\.\d+", self.text))

    def test_the_add_on_options_are_described_as_optional_and_unset_unless_filled_in(self):
        self.assertTrue(
            self.has("where they are optional and unset unless you fill them in"),
            "optional and unset",
        )
        # the Configuration sentence names both options
        match = re.search(r"Add-on users set (.*?) in the add-on \*\*Configuration\*\*", self.text)
        self.assertIsNotNone(match, "the add-on Configuration sentence")
        for option in ("emhass_allowed_hosts", "emhass_frame_ancestors"):
            self.assertIn(f"`{option}`", match.group(1), option)

    def test_the_framing_default_is_emhass_own_origin(self):
        for fragment in (
            "By default every page (every HTTP response from the app) carries "
            "`Content-Security-Policy: ... frame-ancestors 'self'` and `X-Frame-Options: SAMEORIGIN`",
            "do not carry these headers.",
            "`self` (or an empty value) is the default",
            "Only EMHASS's own origin may frame it by default.",
        ):
            self.assertTrue(self.has(fragment), fragment)


class TestStartUpReadsTheOptions(GuardBase):
    """The settings in options.json reach the guard through the real start-up path
    (before_serving -> initialize), with OPTIONS_PATH pointing at a file in a temp folder."""

    async def test_before_serving_loads_the_options(self):
        await self.enable()
        options = self.dir / "options.json"
        options.write_text(
            json.dumps(
                {
                    "emhass_allowed_hosts": ["emhass.example.com"],
                    "emhass_frame_ancestors": "same-host",
                }
            ),
            encoding="utf-8",
        )
        env = {
            "DATA_PATH": str(self.data) + os.sep,
            "OPTIONS_PATH": str(options),
            "CONFIG_PATH": str(self.dir / "config.json"),
            "SECRETS_PATH": str(self.dir / "secrets_emhass.yaml"),
            "LEGACY_CONFIG_PATH": str(self.dir / "no-legacy.yaml"),
        }
        saved = (web_server.emhass_conf, web_server.params_secrets)
        web_server.params_secrets = dict(saved[1])
        try:
            with (
                mock.patch.dict(os.environ, env),
                # stop start-up right after the step that reads the guard's options
                mock.patch.object(
                    web_server,
                    "_build_configuration",
                    mock.AsyncMock(side_effect=RuntimeError("stop here")),
                ),
                mock.patch.object(web_server, "_resume_participant_steps", mock.AsyncMock()),
                mock.patch.object(web_server, "_participant_service_for_params", mock.AsyncMock()),
                self.assertLogs(web_server.app.logger, level="INFO") as logs,
            ):
                await web_server.before_serving()
        finally:
            web_server.emhass_conf, web_server.params_secrets = saved
        text = "\n".join(logs.output)
        self.assertIn("1 name(s) from emhass_allowed_hosts in the options", text)
        self.assertIn("pages on any port of the same host", text)
        # the list turned the name check on, and the listed name may frame by any port
        response = await self.send("GET", "/login", headers={"Host": REBIND})
        self.assertEqual(response.status_code, 403)
        response = await self.send("GET", "/login", headers={"Host": "emhass.example.com"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.headers["Content-Security-Policy"],
            POLICY + "'self' http://emhass.example.com:* https://emhass.example.com:*",
        )

    async def test_options_are_loaded_even_if_the_step_before_raises(self):
        """load_options sits in the finally of the start-up path: a start-up whose secrets
        step fails still leaves the settings from options.json in force."""
        options = self.dir / "options.json"
        options.write_text(json.dumps({"emhass_allowed_hosts": ["emhass.example.com"]}), "utf-8")
        env = {
            "DATA_PATH": str(self.data) + os.sep,
            "OPTIONS_PATH": str(options),
            "CONFIG_PATH": str(self.dir / "config.json"),
            "SECRETS_PATH": str(self.dir / "secrets_emhass.yaml"),
            "LEGACY_CONFIG_PATH": str(self.dir / "no-legacy.yaml"),
        }
        saved = (web_server.emhass_conf, web_server.params_secrets)
        web_server.params_secrets = dict(saved[1])
        try:
            with (
                mock.patch.dict(os.environ, env),
                mock.patch.object(
                    web_server,
                    "_setup_secrets",
                    mock.AsyncMock(side_effect=RuntimeError("secrets failed")),
                ),
                mock.patch.object(web_server, "_resume_participant_steps", mock.AsyncMock()),
                mock.patch.object(web_server, "_participant_service_for_params", mock.AsyncMock()),
            ):
                # before_serving logs the failure and carries on
                await web_server.before_serving()
        finally:
            web_server.emhass_conf, web_server.params_secrets = saved
        self.assertEqual(browser_guard._options.get("EMHASS_ALLOWED_HOSTS"), "emhass.example.com")


class TestHooksComeAfterAccessControl(unittest.TestCase):
    """The access-control hook must run first: an unauthenticated request under an unlisted
    Host then gets 401 from it, not 403 from the guard."""

    def test_access_control_is_registered_before_the_guard(self):
        for funcs in (web_server.app.before_request_funcs, web_server.app.before_websocket_funcs):
            hooks = funcs[None]
            auth = [i for i, f in enumerate(hooks) if f.__module__ == api_auth.__name__]
            guard = [i for i, f in enumerate(hooks) if f.__module__ == browser_guard.__name__]
            self.assertTrue(auth and guard)
            self.assertLess(max(auth), min(guard))


class TestWebSocketHandshakes(unittest.IsolatedAsyncioTestCase):
    """WebSockets are not bound by the same-origin policy, so a later WebSocket route gets the
    same name check, and its handshake's Origin is always checked."""

    async def asyncSetUp(self):
        self.env = mock.patch.dict(os.environ, {api_auth.DISABLE_ENV: "true"})
        self.env.start()
        for name in (ALLOWED_HOSTS, FRAME_ANCESTORS, api_auth.INGRESS_PORT_ENV, "SUPERVISOR_TOKEN"):
            os.environ.pop(name, None)
        self.app = Quart("ws_guard_test")
        browser_guard.install(self.app)

        @self.app.websocket("/ws")
        async def ws():
            await websocket.accept()
            await websocket.send("hello")

        # a WebSocket route under an endpoint name the guard exempts
        @self.app.websocket("/ws-exempt", endpoint="healthz")
        async def ws_exempt():
            await websocket.accept()
            await websocket.send("exempt")

    async def asyncTearDown(self):
        self.env.stop()

    async def handshake(self, headers, path="/ws", port=5000, peer="192.0.2.10"):
        client = self.app.test_client()
        scope = {"server": ("0.0.0.0", port), "client": (peer, 40000)}
        try:
            async with client.websocket(path, headers=headers, scope_base=scope) as ws:
                return await ws.receive()
        except Exception as e:  # the refusal arrives as an HTTP response to the handshake
            response = getattr(e, "response", None)
            return getattr(response, "status_code", type(e).__name__)

    async def test_handshakes(self):
        for headers, expected in (
            ({"Host": LAN_IP}, "hello"),
            ({"Host": LAN_IP, "Origin": "http://192.0.2.60:5000"}, "hello"),
            ({"Host": REBIND}, 403),
            ({"Host": LAN_IP, "Origin": "http://attacker.example"}, 403),
            ({"Host": LAN_IP, "Origin": "null"}, 403),
        ):
            with self.subTest(headers=headers):
                self.assertEqual(await self.handshake(headers), expected)

    async def test_an_exempt_endpoint_is_not_checked(self):
        foreign = {"Host": REBIND, "Origin": "http://attacker.example"}
        self.assertEqual(await self.handshake(foreign, path="/ws-exempt"), "exempt")
        self.assertEqual(await self.handshake(foreign), 403)

    async def test_a_trusted_ingress_handshake_is_not_checked(self):
        """Home Assistant's ingress proxy is recognised by socket (listener port and peer), not
        by any header, so its handshake passes whatever Host and Origin it carries."""
        os.environ[api_auth.INGRESS_PORT_ENV] = "8099"
        foreign = {"Host": REBIND, "Origin": "http://attacker.example"}
        for port, peer, expected in (
            (8099, SUPERVISOR, "hello"),  # the ingress listener, the Supervisor's address
            (8099, "192.0.2.10", 403),  # the ingress listener, another peer
            (5000, SUPERVISOR, 403),  # the Supervisor's address on the other listener
        ):
            with self.subTest(port=port, peer=peer):
                self.assertEqual(await self.handshake(foreign, port=port, peer=peer), expected)


class TestVaryIsMerged(unittest.IsolatedAsyncioTestCase):
    """Vary: Host is added to the names a response already varies on, from every Vary line."""

    async def asyncSetUp(self):
        self.env = mock.patch.dict(os.environ, {FRAME_ANCESTORS: "same-host"})
        self.env.start()
        for name in (ALLOWED_HOSTS, api_auth.DISABLE_ENV):
            os.environ.pop(name, None)
        browser_guard._options.clear()
        self.app = Quart("vary_guard_test")
        browser_guard.install(self.app)

        @self.app.route("/vary/<int:case>")
        async def vary(case):
            response = Response("x")
            for line in (
                [],
                ["Accept-Encoding"],
                ["Accept-Encoding", "Cookie, accept-encoding"],
                ["Origin, host"],
                ["*"],
                ["Accept-Encoding,, Cookie ,"],
            )[case]:
                response.headers.add("Vary", line)
            return response

    async def asyncTearDown(self):
        self.env.stop()

    async def vary(self, case):
        client = self.app.test_client()
        response = await client.get(f"/vary/{case}", headers={"Host": LAN_IP})
        return response.headers.getlist("Vary")

    async def test_names_already_there_are_kept(self):
        for case, expected in (
            (0, ["Host"]),
            (1, ["Accept-Encoding, Host"]),
            (2, ["Accept-Encoding, Cookie, Host"]),
            (3, ["Origin, host"]),
            (4, ["*, Host"]),
            (5, ["Accept-Encoding, Cookie, Host"]),
        ):
            with self.subTest(case=case):
                self.assertEqual(await self.vary(case), expected)

    async def test_without_same_host_vary_is_left_alone(self):
        os.environ[FRAME_ANCESTORS] = "self"
        self.assertEqual(await self.vary(2), ["Accept-Encoding", "Cookie, accept-encoding"])
        self.assertEqual(await self.vary(0), [])


class FakeForecaster(SimpleNamespace):
    pass


def figure_trace_types(html):
    """The trace types of every Plotly.newPlot call in `html` (one set per figure)."""
    decoder = json.JSONDecoder()
    pos = 0
    while (call := html.find("Plotly.newPlot(", pos)) >= 0:
        rest = html[call + len("Plotly.newPlot(") :].lstrip()
        _, end = decoder.raw_decode(rest)
        rest = rest[end:].lstrip()[1:].lstrip()
        traces, _ = decoder.raw_decode(rest)
        yield {trace.get("type") for trace in traces}
        pos = call + 1


class TestChartsDrawUnderThePolicy(unittest.TestCase):
    """plotly.js builds its WebGL traces ("scattergl") with Function(), which the policy refuses
    (no 'unsafe-eval'). plotly.express picks WebGL above 1000 points unless told otherwise, so
    every chart must be pinned to SVG."""

    UTILS = pathlib.Path(utils.__file__)

    def test_every_plotly_express_call_is_pinned_to_svg(self):
        tree = ast.parse(self.UTILS.read_text(encoding="utf-8"))
        calls, webgl = [], []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            func = node.func
            express = (
                isinstance(func.value, ast.Name)
                and func.value.id == "px"
                and func.attr.startswith(("line", "scatter", "area"))
            )
            pandas_plot = func.attr == "plot"
            if express or pandas_plot:
                calls.append(node)
                modes = [
                    kw.value.value
                    for kw in node.keywords
                    if kw.arg == "render_mode" and isinstance(kw.value, ast.Constant)
                ]
                with self.subTest(line=node.lineno):
                    self.assertEqual(modes, ["svg"])
            if func.attr in ("Scattergl", "Scatterpolargl", "Splom", "Heatmapgl"):
                webgl.append(node.lineno)
        self.assertEqual(webgl, [])
        self.assertGreaterEqual(len(calls), 9)

    def frame(self, rows=432, cols=3):
        index = pd.date_range("2026-01-01", periods=rows, freq="30min", tz="UTC")
        return pd.DataFrame(
            np.random.default_rng(1).random((rows, cols)),
            index=index,
            columns=[f"c{i}" for i in range(cols)],
        )

    def assert_no_webgl(self, injection_dict):
        figures = 0
        for key, value in injection_dict.items():
            for types in figure_trace_types(str(value)):
                figures += 1
                with self.subTest(key=key):
                    self.assertNotIn("scattergl", types)
                    self.assertTrue(types)
        self.assertIn("scatter", next(figure_trace_types(injection_dict["figure_0"])))
        self.assertGreaterEqual(figures, 1)

    def test_forecaster_fit_and_tune_charts_are_svg_above_1000_points(self):
        mlf = FakeForecaster(model_type="load_forecast", var_model="sensor.power_load")
        df = self.frame()  # 9 days at 30 minutes, three series: 1296 points
        self.assert_no_webgl(utils.get_injection_dict_forecast_model_fit(df, mlf))
        self.assert_no_webgl(utils.get_injection_dict_forecast_model_tune(df, mlf))

    def test_calibration_chart_is_svg_above_1000_points(self):
        result = {
            "plot": self.frame(cols=4),
            "table": pd.DataFrame({"method": ["naive"], "test_mae": [1.0], "val_mae": [2.0]}),
            "val_window": ("2026-01-01", "2026-01-09"),
            "caveats": "none",
        }
        self.assert_no_webgl(utils.get_injection_dict_forecast_calibration(result))

    def test_the_mode_bar_has_no_share_button(self):
        html = utils.get_injection_dict_forecast_model_fit(
            self.frame(rows=10), FakeForecaster(model_type="m", var_model="v")
        )["figure_0"]
        self.assertIn('"showSendToCloud": false', html)
        self.assertIn('"sendDataToCloud"', html)  # in modeBarButtonsToRemove


class TestResultsStoredBeforeTheUpgrade(GuardBase):
    """A results page stored with WebGL traces is drawn as SVG when it is served."""

    async def store_results(self, stored):
        """Save the results page as EMHASS keeps it: injection_dict.json in the private
        folder (state_files), the file / and /template read."""
        await state_files.write_injection(web_server.emhass_conf, stored)
        self.assertEqual(
            await state_files.read_injection(web_server.emhass_conf),
            {key: str(value) for key, value in stored.items()},
        )

    async def asyncSetUp(self):
        await super().asyncSetUp()
        await self.enable()
        fig = pd.DataFrame(
            {"a": range(1200)}, index=pd.date_range("2026-01-01", periods=1200, freq="30min")
        ).plot(render_mode="webgl")
        stored = {
            "figure_0": utils._fig_to_html(fig, include_plotlyjs=False),
            "title": "<h2>x</h2>",
        }
        self.assertIn('"type":"scattergl"', stored["figure_0"])
        await self.store_results(stored)

    async def test_index_and_template_serve_svg_traces(self):
        for path in ("/", "/template"):
            with self.subTest(path=path):
                response = await self.send("GET", path, headers=BEARER)
                self.assertEqual(response.status_code, 200)
                html = await self.text(response)
                self.assertEqual(list(figure_trace_types(html)), [{"scatter"}])

    def test_only_the_figure_data_is_changed(self):
        stored = {
            "figure_0": 'lib "type":"scattergl" lib Plotly.newPlot("x", [{"type":"scattergl"}])',
            "table": '"type":"scattergl"',  # no figure call: left alone
            "bars": 'Plotly.newPlot("y", [{"type":"bar"}], {"template":{"data":{"scattergl":'
            '[{"type":"scattergl"}]}}})',  # only a template entry: left alone
            "n": 3,
        }
        self.assertEqual(
            web_server._charts_without_webgl(stored),
            {
                "figure_0": 'lib "type":"scattergl" lib Plotly.newPlot("x", [{"type":"scatter"}])',
                "table": '"type":"scattergl"',
                "bars": stored["bars"],
                "n": 3,
            },
        )

    def chart(self, columns=3):
        index = pd.date_range("2026-01-01", periods=1200, freq="30min")
        fig = pd.DataFrame({f"c{i}": range(1200) for i in range(columns)}, index=index).plot(
            render_mode="webgl"
        )
        fig.layout.template = "presentation"  # its data holds scattergl entries of its own
        return utils._fig_to_html(fig, include_plotlyjs=False)

    def test_every_webgl_trace_of_a_figure_is_rewritten_and_nothing_after_it(self):
        html = self.chart(columns=3)
        self.assertEqual(list(figure_trace_types(html)), [{"scattergl"}])
        rewritten = web_server._svg_traces(html)
        self.assertEqual(list(figure_trace_types(rewritten)), [{"scatter"}])
        scatter = '"type":"scatter"'
        self.assertEqual(rewritten.count(scatter) - html.count(scatter), 3)
        # the layout's template (after the trace list) keeps its scattergl entry as it was
        decoder = json.JSONDecoder()
        call = html.index("Plotly.newPlot(") + len("Plotly.newPlot(")
        start = html.index("[", decoder.raw_decode(html, html.index('"', call))[1])
        traces_end = decoder.raw_decode(html, start)[1]
        tail = html[traces_end:]
        self.assertEqual(tail.count('"type":"scattergl"'), 1)
        self.assertTrue(rewritten.endswith(tail))
        self.assertEqual(rewritten[:start], html[:start])
        self.assertEqual(len(rewritten), len(html) - 3 * len("gl"))

    def test_a_library_text_that_looks_like_a_call_does_not_stop_the_rewrite(self):
        # plotly.js 6 (pyproject allows plotly>=6.0.0) carries this help text for Mapbox, so an
        # inlined library holds "Plotly.newPlot(" before the real call of the first figure
        library = (
            'noAccessTokenErrorMsg:["Missing Mapbox access token.",'
            "\"  Plotly.newPlot(gd, data, layout, { mapboxAccessToken: 'my-access-token' });\"]"
        )
        # a text whose id is not followed by a comma is not a call, even if a list comes later
        not_a_call = 'Plotly.newPlot("a") and then, [{"type":"scattergl"}]'
        self.assertEqual(web_server._svg_traces(not_a_call), not_a_call)
        for prefix in (library, "Plotly.newPlot(", 'Plotly.newPlot("x" Plotly.newPlot('):
            with self.subTest(prefix=prefix[:30]):
                html = "<script>" + prefix + "</script>" + self.chart(columns=2)
                rewritten = web_server._svg_traces(html)
                self.assertTrue(rewritten.startswith("<script>" + prefix + "</script>"))
                self.assertEqual(list(figure_trace_types(rewritten[len(prefix) :])), [{"scatter"}])

    def test_a_list_after_an_id_without_a_comma_is_not_a_call(self):
        for text in (
            'Plotly.newPlot("a" [{"type":"scattergl"}], {})',
            'Plotly.newPlot("a"[{"type":"scattergl"}], {})',
            'Plotly.newPlot("a";[{"type":"scattergl"}], {})',
        ):
            with self.subTest(text=text):
                self.assertEqual(web_server._svg_traces(text), text)
        self.assertEqual(
            web_server._svg_traces('Plotly.newPlot( "a" ,\n [{"type":"scattergl"}], {})'),
            'Plotly.newPlot( "a" ,\n [{"type":"scatter"}], {})',
        )

    def test_only_a_string_id_and_a_trace_list_make_a_call(self):
        """plotly.py writes Plotly.newPlot("<id>", [<traces>], ...); other shapes are skipped."""
        for text in (
            'Plotly.newPlot(1, [{"type":"scattergl"}])',
            'Plotly.newPlot(gd, [{"type":"scattergl"}])',
            'Plotly.newPlot(["a"], [{"type":"scattergl"}])',
            'Plotly.newPlot("a", {"data": [{"type":"scattergl"}]})',
        ):
            with self.subTest(text=text):
                self.assertEqual(web_server._svg_traces(text), text)

    def test_an_id_that_is_not_json_is_not_a_call(self):
        """The id must parse as a JSON string; a text that only looks like one is skipped, and
        a call that starts inside it is still found."""
        bad_escape = 'Plotly.newPlot("a\\qb", [{"type":"scattergl"}])'
        self.assertEqual(web_server._svg_traces(bad_escape), bad_escape)
        # a raw newline makes the outer id invalid JSON; the call inside it is a real one
        nested = 'Plotly.newPlot("\nPlotly.newPlot(", [x"  , [{"type":"scattergl"}])'
        self.assertEqual(web_server._svg_traces(nested), nested.replace('"scattergl"', '"scatter"'))

    def test_the_rewrite_stops_after_eight_texts_that_are_not_calls(self):
        """Only texts whose JSON parse failed count: the ones turned down by the character
        checks before a parse cost nothing and never use up the limit."""
        chart = self.chart(columns=1)
        for failing in ('Plotly.newPlot("a",[x ', 'Plotly.newPlot("a", [{"type": oops '):
            for decoys, rewritten in ((7, True), (8, False)):
                with self.subTest(failing=failing, decoys=decoys):
                    prefix = failing * decoys
                    out = web_server._svg_traces(prefix + chart)
                    self.assertTrue(out.startswith(prefix))
                    types = list(figure_trace_types(out[len(prefix) :]))
                    self.assertEqual(types, [{"scatter"}] if rewritten else [{"scattergl"}])
                    if not rewritten:
                        self.assertEqual(out, prefix + chart)
        # texts the character checks turn down do not count, however many there are
        for cheap in (
            "Plotly.newPlot(gd, data) ",
            "Plotly.newPlot( ",
            'Plotly.newPlot("a", 5) ',
            'Plotly.newPlot("a" [ ',
        ):
            with self.subTest(cheap=cheap):
                prefix = cheap * 50
                out = web_server._svg_traces(prefix + chart)
                self.assertTrue(out.startswith(prefix))
                self.assertEqual(list(figure_trace_types(out[len(prefix) :])), [{"scatter"}])
        # calls that parse do not count: many real calls in one value are all rewritten
        many = 'Plotly.newPlot("a", [{"type":"scattergl"}], {}) ' * 50
        self.assertEqual(web_server._svg_traces(many), many.replace("scattergl", "scatter"))

    def test_decoys_between_calls_leave_every_call_rewritten(self):
        """(decoy + call) x 12: a library text before each figure, as an inlined plotly.js 6
        bundle per figure would give, never stops the rewrite."""
        call = 'Plotly.newPlot("a", [{"type":"scattergl","x":[1]}], {}) '
        for decoy in (
            "Plotly.newPlot(gd, data, layout, { mapboxAccessToken: 'my-access-token' }); ",
            "Plotly.newPlot( ",
            'Plotly.newPlot("a", 5) ',
        ):
            with self.subTest(decoy=decoy[:20]):
                value = (decoy + call) * 12
                out = web_server._svg_traces(value)
                self.assertEqual(out, value.replace('"scattergl"', '"scatter"'))
                self.assertEqual(out.count('[{"type":"scatter",'), 12)

    def test_failed_parses_count_over_the_whole_value(self):
        """The count of failed parses is never reset by a call that parses: (7 failed parses +
        one call) x 2000 would otherwise cost quadratic time again (about 2 s at 0.4 MB)."""
        good = 'Plotly.newPlot("a",[{"type":"scattergl"}])'
        unit = 'Plotly.newPlot("a",[x' * 7 + good
        value = unit * 2000
        start = time.perf_counter()
        out = web_server._svg_traces(value)
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 0.1, f"{elapsed:.3f} s for {len(value)} characters")
        # the first unit's call is rewritten; the eighth failure (next unit) ends the rewrite
        first = unit.replace("scattergl", "scatter")
        self.assertEqual(out, first + value[len(unit) :])

    def test_a_call_rewritten_before_the_limit_is_kept(self):
        """Reaching the limit serves the rest as it is, not the whole value as stored."""
        good = 'Plotly.newPlot("a", [{"type":"scattergl"}], {}) '
        decoys = 'Plotly.newPlot("b",[x ' * 8
        for after in ("", good):
            with self.subTest(after=bool(after)):
                value = good + decoys + after
                out = web_server._svg_traces(value)
                self.assertEqual(out, good.replace("scattergl", "scatter") + decoys + after)

    async def test_a_value_cut_off_after_the_call_text_is_served_as_it_is(self):
        """A value that ends right after "Plotly.newPlot(" or after the id and comma is left
        as it is, also when served."""
        mark = '<div>"type":"scattergl"</div><script>'
        for tail in (
            "Plotly.newPlot(",
            "Plotly.newPlot(  ",
            'Plotly.newPlot("a",',
            'Plotly.newPlot("a" , \n',
        ):
            with self.subTest(tail=tail):
                value = mark + tail
                self.assertEqual(web_server._svg_traces(value), value)
                stored = {"figure_0": value}
                await self.store_results(stored)
                for path in ("/", "/template"):
                    response = await self.send("GET", path, headers=BEARER)
                    self.assertEqual(response.status_code, 200)
                    self.assertIn(tail.rstrip(), await self.text(response))

    def test_the_cost_stays_small_for_texts_that_are_not_calls(self):
        """A failed JSON parse costs time in proportion to its position in the value, so many
        texts that are not calls once took time quadratic in the size (3 MB: minutes, on the
        event loop of every GET of / and /template)."""
        mark = '"type":"scattergl"'
        shapes = {
            "bare": lambda n: mark + "Plotly.newPlot(" * n,
            "newline": lambda n: mark + "Plotly.newPlot(\n" * n,
            "help text": lambda n: mark + "Plotly.newPlot(gd, data, layout) " * n,
            "unterminated id": lambda n: mark + 'Plotly.newPlot("' + "Plotly.newPlot(" * n,
            "id without comma": lambda n: mark + 'Plotly.newPlot("a" ' * n,
            "bad traces": lambda n: mark + 'Plotly.newPlot("a",[x' * n,
            "deep traces": lambda n: mark + ('Plotly.newPlot("a",' + "[" * 900) * (n // 60),
            "deep id": lambda n: mark + ("Plotly.newPlot(1," + "[" * 900) * (n // 60),
        }
        for name, make in shapes.items():
            for size in (300_000, 3_000_000):
                value = make(size // 15)
                with self.subTest(shape=name, size=size):
                    self.assertGreater(len(value), size * 0.9)
                    start = time.perf_counter()
                    out = web_server._svg_traces(value)
                    elapsed = time.perf_counter() - start
                    self.assertEqual(out, value)
                    self.assertLess(elapsed, 0.1, f"{elapsed:.3f} s for {len(value)} characters")

    async def test_a_value_nested_too_deep_to_parse_is_served_as_it_is(self):
        deep = 'Plotly.newPlot("x", ' + "[" * 100000 + "]" * 100000 + ') "type":"scattergl"'
        self.assertEqual(web_server._svg_traces(deep), deep)
        stored = {"figure_0": deep + self.chart(columns=1)}
        await self.store_results(stored)
        for path in ("/", "/template"):
            with self.subTest(path=path):
                response = await self.send("GET", path, headers=BEARER)
                self.assertEqual(response.status_code, 200)
                self.assertIn('"type":"scatter"', await self.text(response))


if __name__ == "__main__":
    unittest.main()
