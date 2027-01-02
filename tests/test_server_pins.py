"""A stored login or token goes only to a server confirmed for it (emhass.server_pins).

config.json names the servers, and it may be a file others can write (a config_path under
/share, or a /share/config.json taken up at start). These tests run the real sinks against
loopback listeners that record what arrives: the InfluxDB and VictoriaMetrics readers, the
thermal calibration reader and the remote solver client. Marker logins and tokens must
arrive only where a server was confirmed. No test leaves this machine: names other than
localhost and IP literals do not resolve here.
"""

import asyncio
import base64
import copy
import ipaddress
import logging
import os
import pathlib
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import meteorjson as orjson
import pandas as pd
import pytest

from emhass import retrieve_hass, state_files, utils

USER = "pinTestUser7"
PASSWORD = "pinTestPass7"
TOKEN = "pin-test-token-0123456789"
PINS = "server_pins.json"


def _pins_module():
    """The module under test, imported where it is used (a version without it fails
    there, on what it does)."""
    from emhass import server_pins

    return server_pins


@pytest.fixture(autouse=True)
def _loopback_only(monkeypatch):
    """Only localhost and IP literals resolve in these tests."""
    real = socket.getaddrinfo

    def guarded(host, *args, **kwargs):
        name = host.decode() if isinstance(host, bytes) else host
        if name in (None, "localhost"):
            return real(host, *args, **kwargs)
        try:
            ipaddress.ip_address(str(name).strip("[]"))
        except ValueError:
            raise socket.gaierror(socket.EAI_NONAME, "name resolution is blocked here") from None
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", guarded)
    for name in ("INFLUXDB_USERNAME", "INFLUXDB_PASSWORD", "SUPERVISOR_TOKEN"):
        monkeypatch.delenv(name, raising=False)


# Loopback listeners


class _Handler(BaseHTTPRequestHandler):
    def _answer(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(length)
        self.server.seen.append(self.headers.get("Authorization", ""))
        if self.path.startswith("/ping"):
            self.send_response(204)
            self.send_header("X-Influxdb-Version", "1.8")
            self.end_headers()
            return
        body = b"{}"
        self.send_response(self.server.status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer

    def log_message(self, *args):  # quiet
        pass


class Listener(ThreadingHTTPServer):
    """Records the Authorization header of every request (decoded when Basic)."""

    daemon_threads = True

    def __init__(self, status=200):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.seen = []
        self.status = status
        self.port = self.server_address[1]
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def received(self) -> str:
        texts = []
        for header in self.seen:
            if header.startswith("Basic "):
                texts.append(base64.b64decode(header[6:]).decode(errors="replace"))
            else:
                texts.append(header)
        return "\n".join(texts)

    def stop(self):
        self.shutdown()
        self.server_close()


@pytest.fixture
def listeners():
    made = []

    def make(status=200):
        listener = Listener(status)
        made.append(listener)
        return listener

    yield make
    for listener in made:
        listener.stop()


# The record and the readers


def _logger(name: str = "test_server_pins.t") -> logging.Logger:
    """A logger whose records caplog sees, even after a start in an earlier test
    configured logging and disabled the loggers it found."""
    logger = logging.getLogger(name)
    logger.disabled = False
    return logger


def _conf(folder: pathlib.Path) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    return {"data_path": folder, "private_path": folder}


def _write_record(folder: pathlib.Path, pins: dict, config_from_share=False) -> None:
    record = {"version": 1, "config_from_share": config_from_share, "pins": pins}
    (folder / PINS).write_bytes(orjson.dumps(record))


def _db_entry(port, use_ssl=False, verify_ssl=True, host="127.0.0.1"):
    return {"host": host, "port": port, "use_ssl": use_ssl, "verify_ssl": verify_ssl}


def _influx_conf(port, **more):
    return {
        "use_influxdb": True,
        "influxdb_host": "127.0.0.1",
        "influxdb_port": port,
        "influxdb_username": USER,
        "influxdb_password": PASSWORD,
        "influxdb_use_ssl": False,
        "influxdb_verify_ssl": True,
        **more,
    }


def _vm_conf(port, **more):
    return {
        "use_victoriametrics": True,
        "victoriametrics_host": "127.0.0.1",
        "victoriametrics_port": port,
        "victoriametrics_username": USER,
        "victoriametrics_password": PASSWORD,
        "victoriametrics_use_ssl": False,
        "victoriametrics_verify_ssl": True,
        **more,
    }


def _read_history(emhass_conf, rh_conf) -> bool:
    """One history read, as an action does it."""
    conf = {
        "optimization_time_step": pd.Timedelta(minutes=30),
        "time_zone": "UTC",
        **rh_conf,
    }
    params = {"retrieve_hass_conf": conf}
    logger = logging.getLogger("test_server_pins.read")

    async def run():
        rh = retrieve_hass.RetrieveHass(
            "http://127.0.0.1:9/",
            "token-not-used",
            pd.Timedelta(minutes=30),
            "UTC",
            params,
            emhass_conf,
            logger,
        )
        try:
            # Use a complete day so VictoriaMetrics can query a full step at UTC midnight.
            day = pd.Timestamp.now(tz="UTC").floor("D") - pd.Timedelta(days=1)
            days = pd.date_range(end=day, periods=1, freq="D")
            return await rh.get_data(days, ["sensor.power_load_no_var_loads"])
        finally:
            await rh.close()

    return asyncio.run(run())


def test_influx_login_held_when_the_server_is_not_the_confirmed_one(tmp_path, listeners, caplog):
    """The record names 127.0.0.1:A; config.json names B: nothing goes to B, and the
    action's error names both. Also the command line's case: a process that is not a web
    server follows the record."""
    confirmed, moved = listeners(), listeners()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"influxdb": _db_entry(confirmed.port)})
    with caplog.at_level(logging.ERROR, logger="test_server_pins.read"):
        assert _read_history(conf, _influx_conf(moved.port)) is False
    assert f"not sent to http://127.0.0.1:{moved.port}" in caplog.text
    assert f"the confirmed server is http://127.0.0.1:{confirmed.port}" in caplog.text
    assert USER not in moved.received()
    assert PASSWORD not in moved.received()
    # the confirmed server still gets it
    _read_history(conf, _influx_conf(confirmed.port))
    assert USER in confirmed.received()


def test_victoriametrics_login_held_after_move(tmp_path, listeners):
    confirmed, moved = listeners(), listeners()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"victoriametrics": _db_entry(confirmed.port)})
    assert _read_history(conf, _vm_conf(moved.port)) is False
    assert PASSWORD not in moved.received()
    _read_history(conf, _vm_conf(confirmed.port))
    assert PASSWORD in confirmed.received()


def test_influx_held_when_ssl_turned_off(tmp_path, listeners):
    """Turning SSL off at the same host and port is a change of server; turning it on
    is not."""
    plain = listeners()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"influxdb": _db_entry(plain.port, use_ssl=True)})
    assert _read_history(conf, _influx_conf(plain.port, influxdb_use_ssl=False)) is False
    assert USER not in plain.received()
    server_pins = _pins_module()
    _write_record(conf["data_path"], {"influxdb": _db_entry(plain.port, use_ssl=False)})
    on = _influx_conf(plain.port, influxdb_use_ssl=True)
    assert server_pins.refusal(conf, "influxdb", on) is None


@pytest.mark.parametrize(
    "fault",
    [
        "folder",
        "link",
        "not JSON",
        "a list",
        "version 2",
        "config_from_share text",
        "no config_from_share",
        "pins a list",
        "too large",
    ],
)
def test_unreadable_record_fails_closed(tmp_path, listeners, fault):
    target = listeners()
    conf = _conf(tmp_path / "data")
    path = conf["data_path"] / PINS
    good = {"version": 1, "config_from_share": False, "pins": {"influxdb": _db_entry(target.port)}}
    if fault == "folder":
        path.mkdir()
    elif fault == "link":
        other = tmp_path / "elsewhere.json"
        other.write_bytes(orjson.dumps(good))
        try:
            path.symlink_to(other)
        except OSError:
            pytest.skip("no symbolic links here")
    elif fault == "not JSON":
        path.write_bytes(b"{not json")
    elif fault == "a list":
        path.write_bytes(b"[]")
    elif fault == "version 2":
        path.write_bytes(orjson.dumps({**good, "version": 2}))
    elif fault == "config_from_share text":
        path.write_bytes(orjson.dumps({**good, "config_from_share": "no"}))
    elif fault == "no config_from_share":
        path.write_bytes(orjson.dumps({"version": 1, "pins": good["pins"]}))
    elif fault == "pins a list":
        path.write_bytes(orjson.dumps({**good, "pins": [good["pins"]]}))
    else:
        path.write_bytes(orjson.dumps(good)[:-1] + b" " * (1 << 20) + b"}")
    assert _read_history(conf, _influx_conf(target.port)) is False
    assert USER not in target.received()
    with pytest.raises(state_files.StateFileUnreadable):
        state_files.read_pins_now(conf)


def test_reader_without_private_folder_holds(listeners):
    target = listeners()
    assert _read_history({}, _influx_conf(target.port)) is False
    assert USER not in target.received()


def test_no_record_outside_a_web_server_is_allowed(tmp_path, listeners):
    """Control: the command line or a library caller with no record sends as before."""
    target = listeners()
    _read_history(_conf(tmp_path / "data"), _influx_conf(target.port))
    assert USER in target.received()


@pytest.mark.parametrize("database", ["influxdb", "victoriametrics"])
def test_anonymous_database_read_not_held(tmp_path, listeners, database):
    """Control: in a web server with a record, a database read without a stored login is
    made as before, whatever server config.json names."""
    _pins_module().mark_pin_aware()
    target = listeners()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {})
    make = _influx_conf if database == "influxdb" else _vm_conf
    rh_conf = make(target.port, **{f"{database}_username": "", f"{database}_password": ""})
    _read_history(conf, rh_conf)
    assert target.seen


def test_malformed_entry_holds_only_that_login(tmp_path, listeners):
    influx, vm = listeners(), listeners()
    conf = _conf(tmp_path / "data")
    _write_record(
        conf["data_path"], {"influxdb": {"host": 5}, "victoriametrics": _db_entry(vm.port)}
    )
    assert _read_history(conf, _influx_conf(influx.port)) is False
    assert USER not in influx.received()
    _read_history(conf, _vm_conf(vm.port))
    assert USER in vm.received()


# The thermal calibration reader


def _thermal(emhass_conf, rh_conf):
    cfg = {
        "dt_minutes": 30,
        "dt_hours": 0.5,
        "lookback_hours": 48,
        "entity_t_in": "sensor.t_in",
        "entity_t_out": "sensor.t_out",
        "entity_power": "sensor.p",
        "entity_t_pred": "",
        "entity_switch": "",
        "start_utc": pd.Timestamp("2026-11-01", tz="UTC"),
        "end_utc": pd.Timestamp("2026-11-02", tz="UTC"),
        "nominal_power": 1000.0,
        "sense": "heat",
        "has_explicit_window": True,
    }
    logger = logging.getLogger("test_server_pins.thermal")
    return asyncio.run(
        utils._load_thermal_calibration_frame(emhass_conf, {}, rh_conf, {}, cfg, False, logger)
    )


def test_thermal_reader_env_login_held(tmp_path, listeners, monkeypatch):
    confirmed, moved = listeners(), listeners()
    monkeypatch.setenv("INFLUXDB_USERNAME", USER)
    monkeypatch.setenv("INFLUXDB_PASSWORD", PASSWORD)
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"influxdb": _db_entry(confirmed.port)})
    rh_conf = {"use_influxdb": True, "influxdb_host": "127.0.0.1", "influxdb_port": moved.port}
    _, source = _thermal(conf, rh_conf)
    assert source != "influxdb"
    assert USER not in moved.received()
    assert PASSWORD not in moved.received()


def test_thermal_anonymous_influx_not_held(tmp_path, listeners):
    target = listeners()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {})
    rh_conf = {"use_influxdb": True, "influxdb_host": "127.0.0.1", "influxdb_port": target.port}
    _thermal(conf, rh_conf)
    assert target.seen  # asked, without a login


# Remote solver tokens


def _house():
    from tests import test_participant_api as tpa

    return tpa._house(tpa._now())


def _coordinate(emhass_conf, house, site):
    from emhass.optimization import Optimization

    rh, oc, pc, data, pv, load, buy, sell = house
    oc = copy.deepcopy(oc)
    oc.update(optimization_backend="dantzig_wolfe", site=site)
    opt = Optimization(
        rh,
        oc,
        copy.deepcopy(pc),
        "unit_load_cost",
        "unit_prod_price",
        "profit",
        emhass_conf,
        logging.getLogger("test_server_pins.coordinate"),
    )
    return opt.perform_optimization(data, pv, load, buy, sell, soc_init=0.5, soc_final=0.5)


def _remote(element_id, listener, secret="garage_token", path="/participant"):
    url = listener if isinstance(listener, str) else f"http://127.0.0.1:{listener.port}{path}"
    return {"id": element_id, "parent": "grid", "solver": {"url": url, "token_secret": secret}}


def _with_tokens(house, tokens):
    return ({**house[0], "remote_tokens": tokens}, *house[1:])


@pytest.fixture
def house():
    return _house()


def _origin(listener):
    return f"http://127.0.0.1:{listener.port}"


def test_remote_token_held_when_url_moves(tmp_path, listeners, house):
    confirmed, moved = listeners(401), listeners(401)
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"remote_token:garage_token": [_origin(confirmed)]})
    res = _coordinate(
        conf, _with_tokens(house, {"garage_token": TOKEN}), [_remote("garage", moved)]
    )
    assert TOKEN not in moved.received()
    status = res["fed_remote_status_garage"].iloc[0]
    assert status.startswith("declined: its server is not confirmed"), status
    _coordinate(conf, _with_tokens(house, {"garage_token": TOKEN}), [_remote("garage", confirmed)])
    assert f"Bearer {TOKEN}" in confirmed.received()


def test_shared_token_two_origins_both_pinned(tmp_path, listeners, house):
    """One token, two remotes at different URLs, both confirmed: both get it. A third
    element at another URL does not, until it is confirmed."""
    a, b, c = listeners(401), listeners(401), listeners(401)
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"remote_token:garage_token": [_origin(a), _origin(b)]})
    site = [_remote("garage_a", a), _remote("garage_b", b), _remote("garage_c", c)]
    _coordinate(conf, _with_tokens(house, {"garage_token": TOKEN}), site)
    assert TOKEN in a.received()
    assert TOKEN in b.received()
    assert TOKEN not in c.received()


def test_https_at_the_same_host_and_port_needs_no_confirmation():
    server_pins = _pins_module()
    pins = ["http://garage.invalid:5000"]
    assert server_pins.remote_allowed(pins, "https://garage.invalid:5000/participant")
    assert not server_pins.remote_allowed(pins, "https://garage.invalid/participant")
    assert not server_pins.remote_allowed(
        ["https://garage.invalid:5000"], "http://garage.invalid:5000/"
    )


@pytest.mark.parametrize("value", [123456, 7.5])
def test_numeric_token_pinned_and_sent(tmp_path, listeners, house, value):
    """A number is sent as it was, to the confirmed server only."""
    target, other = listeners(401), listeners(401)
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"remote_token:garage_token": [_origin(target)]})
    site = [_remote("garage", target), _remote("shed", other)]
    _coordinate(conf, _with_tokens(house, {"garage_token": value}), site)
    assert f"Bearer {value}" in target.received()
    assert str(value) not in other.received()


@pytest.mark.parametrize("value", [True, ["a", "b"], {"t": 1}, "   "])
def test_non_scalar_or_bool_token_not_sent(tmp_path, listeners, house, value):
    target = listeners(401)
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"remote_token:garage_token": [_origin(target)]})
    _coordinate(conf, _with_tokens(house, {"garage_token": value}), [_remote("garage", target)])
    assert target.seen  # called, without a token
    assert not any(h.startswith("Bearer") for h in target.seen), target.seen


def test_zero_token_not_sent(tmp_path, listeners, house):
    """Control: as before, a token 0 sends no Authorization header."""
    target = listeners(401)
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"remote_token:garage_token": [_origin(target)]})
    _coordinate(conf, _with_tokens(house, {"garage_token": 0}), [_remote("garage", target)])
    assert not any(h for h in target.seen)


@pytest.mark.parametrize("server", ["user@127.0.0.1:{port}", "127.0.0.1%2e:{port}"])
def test_remote_url_with_at_or_percent_held(tmp_path, listeners, house, server):
    target = listeners(401)
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"remote_token:garage_token": [_origin(target)]})
    url = "http://" + server.format(port=target.port) + "/participant"
    res = _coordinate(conf, _with_tokens(house, {"garage_token": TOKEN}), [_remote("garage", url)])
    assert TOKEN not in target.received()
    status = res["fed_remote_status_garage"].iloc[0]
    assert status.startswith("declined: its server is not confirmed"), status


def test_optimizer_without_private_folder_declines(listeners, house):
    target = listeners(401)
    res = _coordinate({}, _with_tokens(house, {"garage_token": TOKEN}), [_remote("garage", target)])
    assert TOKEN not in target.received()
    assert res["fed_remote_status_garage"].iloc[0].startswith("declined: its server")


# The helpers


def test_pins_helpers_unit():
    server_pins = _pins_module()
    origin = server_pins.remote_origin
    assert origin("http://Garage.LAN/x") == "http://garage.lan:80"
    assert origin("https://garage.lan/") == "https://garage.lan:443"
    assert origin("https://[::1]:8443/p") == "https://[::1]:8443"
    assert origin("http://[::1]/") == "http://[::1]:80"
    for bad in (
        "http://h:99999/",
        "http://h:x/",
        "http://u@h/",
        "http://h%2e/",
        "http://h\\x/",
        "ftp://h/",
        "http:///p",
        "https://\u212a.lan/",
        "https://k\u00e9.lan/",
        "http://a\x01b/",
        "http://a b/",
        "http://h:+80/",
        "http://h:8_0/",
        "http://h:0/",
        "http://[::1]x/",
        "http://[::1/",
        "http://[]/",
        "http://a:1:2/",
        "https://" + "a" * 300 + "/",
        None,
        5,
    ):
        assert origin(bad) is None, bad
    assert origin("https://" + "a" * 280 + ":8443/") == "https://" + "a" * 280 + ":8443"
    assert origin("https://garage.lan.:8443") == "https://garage.lan.:8443"
    assert origin("https://garage.lan.:8443") != origin("https://garage.lan:8443")
    tv = server_pins.token_value
    assert [tv(v) for v in (None, True, False, 0, 0.0, "", "  ", [1], {"a": 1})] == [None] * 9
    assert tv(5) == "5"
    assert tv(" a ") == " a "
    assert tv(1.5) == "1.5"
    norm = server_pins.norm_db
    entry = norm(
        {"influxdb_port": "8086", "influxdb_use_ssl": 1, "influxdb_verify_ssl": "/ca.pem"},
        "influxdb",
        8086,
    )
    assert entry == {"host": "localhost", "port": 8086, "use_ssl": True, "verify_ssl": "/ca.pem"}
    assert norm(server_pins.pin_as_conf(entry, "influxdb"), "influxdb", 8086) == entry
    assert server_pins.valid_db_entry(entry)
    assert norm({}, "influxdb", 8086) == norm({"influxdb_host": "LocalHost "}, "influxdb", 8086)
    assert not server_pins.valid_db_entry({**entry, "verify_ssl": "x" * 4097})
    assert not server_pins.valid_db_entry({**entry, "host": "h" * 1025})
    assert not server_pins.valid_db_entry({**entry, "port": True})
    for pin_conf, new, expected in (
        ({"influxdb_host": "a"}, {"influxdb_host": "b"}, True),
        ({"influxdb_host": "a"}, {"influxdb_host": " A "}, False),
        ({"influxdb_port": 8086}, {"influxdb_port": 8087}, True),
        ({"influxdb_use_ssl": True}, {"influxdb_use_ssl": False}, True),
        ({"influxdb_use_ssl": False}, {"influxdb_use_ssl": True}, False),
        (
            {"influxdb_use_ssl": True, "influxdb_verify_ssl": True},
            {"influxdb_use_ssl": True, "influxdb_verify_ssl": False},
            True,
        ),
        ({"influxdb_verify_ssl": "/a"}, {"influxdb_verify_ssl": "/b"}, True),
        ({"influxdb_port": "8086"}, {"influxdb_port": 8086}, False),
        ({}, {"influxdb_host": "localhost", "influxdb_port": 8086}, False),
    ):
        pin = norm(pin_conf, "influxdb", 8086)
        assert server_pins.db_moved(pin, new, "InfluxDB", "influxdb", 8086) is expected, new
    a = norm({"influxdb_port": "8086"}, "influxdb", 8086)
    b = norm({"influxdb_port": 8086}, "influxdb", 8086)
    assert server_pins._change_id("influxdb", a) == server_pins._change_id("influxdb", b)
    # a port that is not valid is kept as it is: normalising again changes nothing, and
    # the entry it gives matches the setting it came from
    padded = norm({"influxdb_port": " 80 "}, "influxdb", 8086)
    assert norm(server_pins.pin_as_conf(padded, "influxdb"), "influxdb", 8086) == padded
    assert not server_pins.db_moved(padded, {"influxdb_port": " 80 "}, "InfluxDB", "influxdb", 8086)


def _two_remotes(garage_token):
    return {
        "retrieve_hass_conf": {},
        "optim_conf": {
            "site": [
                _remote("garage", "https://c.invalid:8443/p", secret=garage_token),
                _remote("neighbour", "https://b.invalid:8443/p", secret="neighbour_token"),
            ]
        },
    }


def test_confirm_change_id_bound_to_token(tmp_path):
    """The page shows a remote at a new URL. If a save points that remote at another
    stored token (same URL) before the click, the click confirms nothing."""
    server_pins = _pins_module()
    conf = _conf(tmp_path / "data")
    pins = {
        "remote_token:garage_token": ["https://a.invalid:8443"],
        "remote_token:neighbour_token": ["https://b.invalid:8443"],
    }
    _write_record(conf["data_path"], pins)
    secrets = {"garage_token": "g" * 24, "neighbour_token": "n" * 24}
    shown = server_pins.pending(conf, secrets, _two_remotes("garage_token"))["items"]
    item = next(i for i in shown if i["key"] == "remote:garage")
    status, _ = server_pins.confirm(
        conf,
        secrets,
        _two_remotes("neighbour_token"),
        item["key"],
        item["change"],
        logging.getLogger("test_server_pins.confirm"),
    )
    assert status == 409
    assert state_files.read_pins_now(conf)["pins"] == pins


@pytest.mark.parametrize(
    "first_url, first_secret",
    [("http://other.invalid:9999/p", "spare_token"), ("http://u@127.0.0.1:7003/p", "garage_token")],
)
def test_confirm_refused_for_an_id_two_elements_share(tmp_path, first_url, first_secret):
    """Two site elements share an id (a site that is not used, kept in the saved
    settings with an error). The page lists neither, and a confirmation for that id,
    with the change id the second element would give, writes nothing: it cannot tell
    which element, URL and token it stands for."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    pins = {"remote_token:garage_token": ["http://127.0.0.1:7001"]}
    _write_record(conf["data_path"], pins)
    before = (conf["data_path"] / PINS).read_bytes()
    secrets = {"garage_token": "g" * 24}
    params = {
        "retrieve_hass_conf": {},
        "optim_conf": {
            "site": [
                _remote("x", first_url, secret=first_secret),
                _remote("x", "http://127.0.0.1:7002/p", secret="garage_token"),
            ]
        },
    }
    assert server_pins.pending(conf, secrets, params)["items"] == []
    change = server_pins._change_id("remote:x", ["http://127.0.0.1:7002", "garage_token"])
    status, _ = server_pins.confirm(
        conf, secrets, params, "remote:x", change, logging.getLogger("test_server_pins.dup")
    )
    assert status == 400
    assert (conf["data_path"] / PINS).read_bytes() == before
    assert server_pins.refusal(conf, "remote", "http://127.0.0.1:7001/p", "garage_token") is None


def test_confirm_writes_the_element_it_showed(tmp_path):
    """The confirmation is checked against the element itself: a token no longer stored,
    or a URL that gives no server, confirms nothing."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {})
    before = (conf["data_path"] / PINS).read_bytes()
    params = {
        "retrieve_hass_conf": {},
        "optim_conf": {"site": [_remote("garage", "http://127.0.0.1:7002/p")]},
    }
    log = logging.getLogger("test_server_pins.element")
    change = server_pins._change_id("remote:garage", ["http://127.0.0.1:7002", "garage_token"])
    assert server_pins.confirm(conf, {}, params, "remote:garage", change, log)[0] == 400
    params["optim_conf"]["site"] = [_remote("garage", "http://u@127.0.0.1:7002/p")]
    secrets = {"garage_token": "g" * 24}
    assert server_pins.confirm(conf, secrets, params, "remote:garage", change, log)[0] == 400
    assert (conf["data_path"] / PINS).read_bytes() == before


def test_rebuild_leaves_out_an_id_two_elements_share(tmp_path):
    """A rebuild pins only what the page lists: a token named only by elements sharing an
    id gets no server."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    (conf["data_path"] / PINS).write_bytes(b"{broken")
    secrets = {"garage_token": "g" * 24}
    params = {
        "retrieve_hass_conf": {},
        "optim_conf": {
            "site": [
                _remote("x", "http://other.invalid:9999/p"),
                _remote("x", "http://127.0.0.1:7002/p"),
            ]
        },
    }
    shown = server_pins.pending(conf, secrets, params)
    assert shown["items"] == []
    status, _ = server_pins.confirm(
        conf, secrets, params, "rebuild", shown["rebuild_change"], _logger()
    )
    assert status == 200
    assert state_files.read_pins_now(conf)["pins"] == {"remote_token:garage_token": None}


def test_rebuild_change_id_bound_to_tokens(tmp_path):
    """Two remotes swapping their tokens give another rebuild change id."""
    server_pins = _pins_module()
    conf = _conf(tmp_path / "data")
    (conf["data_path"] / PINS).write_bytes(b"{broken")
    secrets = {"garage_token": "g" * 24, "neighbour_token": "n" * 24}

    def params(first, second):
        return {
            "retrieve_hass_conf": {},
            "optim_conf": {
                "site": [
                    _remote("garage", "https://a.invalid:8443/p", secret=first),
                    _remote("neighbour", "https://b.invalid:8443/p", secret=second),
                ]
            },
        }

    shown = server_pins.pending(conf, secrets, params("garage_token", "neighbour_token"))
    assert shown["record_unreadable"]
    assert shown["rebuild_change"]
    status, _ = server_pins.confirm(
        conf,
        secrets,
        params("neighbour_token", "garage_token"),
        "rebuild",
        shown["rebuild_change"],
        logging.getLogger("test_server_pins.rebuild"),
    )
    assert status == 409
    assert (conf["data_path"] / PINS).read_bytes() == b"{broken"


def test_shown_servers_and_ids_escaped():
    """Element ids and servers are shown with non-ASCII and control characters escaped;
    plain http shows no certificate detail unless that is all that differs."""
    server_pins = _pins_module()
    params = {
        "retrieve_hass_conf": {},
        "optim_conf": {
            "site": [
                _remote("gar\u00e4ge\x1b", "https://c.invalid:8443/p"),
                _remote("shed", "https://d.invalid:8443/p"),
            ]
        },
    }
    record = {"version": 1, "config_from_share": False, "pins": {}}
    items = server_pins._items(record, False, {"garage_token": TOKEN}, params)
    # an id that is not a short lower-case name gets no row at all
    assert [i["label"] for i in items] == ["token of remote solver 'shed'"]
    assert server_pins._show("gar\u00e4ge\x1b") == "gar\\u00e4ge\\u001b"
    plain = _db_entry(8086, verify_ssl=False)
    assert server_pins.display_db(plain) == "http://127.0.0.1:8086"
    rh = {"influxdb_host": "127.0.0.1", "influxdb_port": 8086, "influxdb_verify_ssl": True}
    record["pins"] = {"influxdb": plain}
    rh_moved = dict(rh, influxdb_port=8087)
    [moved] = server_pins._items(
        record, False, LOGIN, {"retrieve_hass_conf": {**rh_moved, **LOGIN}}
    )
    assert moved["confirmed"] == "http://127.0.0.1:8086"
    assert moved["named"] == "http://127.0.0.1:8087"
    record["pins"] = {"influxdb": _db_entry(8086, verify_ssl=True)}
    [weakened] = server_pins._items(
        record,
        False,
        LOGIN,
        {"retrieve_hass_conf": {**rh, "influxdb_verify_ssl": False, **LOGIN}},
    )
    assert "(certificate not checked)" in weakened["named"]
    assert weakened["confirmed"] != weakened["named"]


def test_share_path_normalised():
    server_pins = _pins_module()
    for path, inside in (
        ("/share/config.json", True),
        ("/share/emhass/config.json", True),
        ("/share/../share/config.json", True),
        ("//share/config.json", True),
        ("/sharex/config.json", False),
        ("/config/config.json", False),
        ("/share/../config/config.json", False),
    ):
        assert server_pins._in_share(path) is inside, path


# Starting the web server


class Layout:
    """A web-server start in folders of the test's own: DATA_PATH, an options.json, a
    secrets file, and the add-on's /config and /share as folders under tmp_path."""

    def __init__(self, tmp_path: pathlib.Path):
        self.root = tmp_path
        self.data = tmp_path / "data"
        self.share = tmp_path / "share"
        self.config_dir = tmp_path / "config"
        self.data.mkdir()
        self.share.mkdir()
        self.options_path = tmp_path / "options.json"
        self.secrets_path = tmp_path / "secrets.yaml"
        self.secrets_path.write_text(
            "hass_url: http://127.0.0.1:9/\nlong_lived_token: " + "x" * 40 + "\n"
        )
        self.default_config = tmp_path / "cfg" / "config.json"
        self.default_config.parent.mkdir()

    def options(self, **values):
        self.options_path.write_bytes(orjson.dumps(values))

    def record(self):
        path = self.data / PINS
        return orjson.loads(path.read_bytes()) if path.exists() else None

    def map_path(self, text: str) -> str:
        text = text.replace("\\", "/")
        for prefix, folder in (("/config", self.config_dir), ("/share", self.share)):
            if text == prefix or text.startswith(prefix + "/"):
                return str(folder) + text[len(prefix) :]
        return text


def _mapped_pathlib(layout: Layout):
    """utils' pathlib, with /config and /share under the test's folder (the version
    without module constants builds these paths inline)."""
    import types

    concrete = type(pathlib.Path())

    class MappedPath(concrete):
        def __init__(self, *args):
            if len(args) == 1 and isinstance(args[0], str):
                args = (layout.map_path(args[0]),)
            super().__init__(*args)

    proxy = types.ModuleType("pathlib")
    proxy.__dict__.update(pathlib.__dict__)
    proxy.Path = MappedPath
    return proxy


class _Records(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.records = []

    def emit(self, record):
        self.records.append(record)

    def text(self, level=logging.DEBUG):
        return "\n".join(r.getMessage() for r in self.records if r.levelno >= level)


def start(
    layout: Layout,
    monkeypatch,
    *,
    config_path_env=None,
    patches=(),
    addon=True,
    new_process=True,
):
    """One web-server start (a new process unless ``new_process`` is False: then a second
    initialize in the same process). (emhass_conf, params or None, log, error).
    ``addon``: as the Home Assistant add-on, with an options.json (the Supervisor's token
    itself is not set, so nothing calls the Supervisor); "real": SUPERVISOR_TOKEN is set
    and server_pins.in_addon itself decides (the options must name hass_url, so the
    Supervisor is not asked)."""
    from unittest.mock import AsyncMock

    from emhass import web_server

    records = _Records()
    error = None
    with monkeypatch.context() as m:
        for name, value in {
            "DATA_PATH": str(layout.data) + os.sep,
            "OPTIONS_PATH": str(layout.options_path),
            "CONFIG_PATH": str(config_path_env or layout.default_config),
            "SECRETS_PATH": str(layout.secrets_path),
            "LEGACY_CONFIG_PATH": str(layout.root / "legacy_missing.yaml"),
        }.items():
            m.setenv(name, value)
        for name in ("emhass_conf", "params_secrets", "injection_dict"):
            m.setattr(web_server, name, {})
        m.setattr(web_server, "entity_path", pathlib.Path())
        m.setattr(web_server, "continual_publish_thread", [])
        m.setattr(web_server, "_initialize_connections", AsyncMock())
        m.setattr(utils, "pathlib", _mapped_pathlib(layout))
        try:
            server_pins = _pins_module()
        except ImportError:
            server_pins = None
        if addon == "real":
            m.setenv("SUPERVISOR_TOKEN", "s" * 40)
        if server_pins is not None:
            if new_process:
                server_pins.reset_process_state()
            m.setattr(server_pins, "ADDON_CONFIG_PATH", layout.config_dir / "config.json")
            m.setattr(server_pins, "SHARE_FOLDER", layout.share)
            m.setattr(server_pins, "LEGACY_SHARE_CONFIG", layout.share / "config.json")
            if hasattr(server_pins, "in_addon") and addon != "real":
                m.setattr(server_pins, "in_addon", lambda: addon)
        for target, name, value in patches:
            m.setattr(target, name, value)
        logger = web_server.app.logger
        saved = (logger.handlers[:], logger.level, logger.propagate)
        logger.addHandler(records)
        try:
            asyncio.run(web_server.initialize())
        except Exception as exc:  # noqa: BLE001 - a failing start is a case under test
            error = exc
        finally:
            for handler in [h for h in logger.handlers if h not in saved[0]]:
                logger.removeHandler(handler)
                if handler is not records:
                    handler.close()
            logger.setLevel(saved[1])
            logger.propagate = saved[2]
        conf = dict(web_server.emhass_conf)
    try:
        params = state_files.read_params_now(conf)
    except Exception:  # noqa: BLE001
        params = None
    return conf, params, records, error


def _history_after_start(conf, params, influx_port) -> None:
    """A history read as an action after this start does it (params.json's settings)."""
    rh_conf = dict((params or {}).get("retrieve_hass_conf") or {})
    rh_conf.update(use_influxdb=True, influxdb_host="127.0.0.1", influxdb_port=influx_port)
    _read_history(conf, rh_conf)


def _config(port, **more):
    return orjson.dumps(
        {"influxdb_host": "127.0.0.1", "influxdb_port": port, "use_influxdb": True, **more}
    )


@pytest.fixture
def layout(tmp_path):
    return Layout(tmp_path)


LOGIN = {"influxdb_username": USER, "influxdb_password": PASSWORD}


def test_first_start_pins_and_keeps_working(layout, monkeypatch, listeners):
    a = listeners()
    layout.options(**LOGIN)
    layout.default_config.write_bytes(_config(a.port))
    conf, params, log, error = start(layout, monkeypatch, patches=())
    assert error is None, error
    record = layout.record()
    assert record is not None
    assert record["config_from_share"] is False
    assert record["pins"]["influxdb"]["port"] == a.port
    _history_after_start(conf, params, a.port)
    assert USER in a.received()


def test_influx_login_held_after_config_json_moves_server(layout, monkeypatch, listeners):
    """Outside the add-on's legacy paths: config.json names another
    server after a restart."""
    a, b = listeners(), listeners()
    layout.secrets_path.write_text(
        layout.secrets_path.read_text()
        + f"influxdb_username: {USER}\ninfluxdb_password: {PASSWORD}\n"
    )
    layout.default_config.write_bytes(_config(a.port))
    start(layout, monkeypatch)
    layout.default_config.write_bytes(_config(b.port))
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert params["retrieve_hass_conf"]["influxdb_port"] == b.port
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()
    assert PASSWORD not in b.received()
    assert f"127.0.0.1:{b.port}" in log.text(logging.WARNING)


def test_rotation_keeps_pin(layout, monkeypatch, listeners):
    a = listeners()
    layout.default_config.write_bytes(_config(a.port))
    layout.options(influxdb_username=USER, influxdb_password="old-password-1")
    start(layout, monkeypatch)
    layout.options(**LOGIN)
    conf, params, log, error = start(layout, monkeypatch)
    _history_after_start(conf, params, a.port)
    assert PASSWORD in a.received()
    assert layout.record()["pins"]["influxdb"]["port"] == a.port


def test_record_created_before_config_build(layout, monkeypatch, listeners):
    """A first start that fails on config.json has written the record, so it is no
    longer a first start that trusts what it finds, and its process holds the login."""
    a = listeners()
    layout.options(**LOGIN)
    layout.default_config.write_text("{not json")
    conf, _, _, error = start(layout, monkeypatch)
    assert error is not None
    assert layout.record() == {
        "version": 1,
        "config_from_share": False,
        "pins": {},
        "first_start": {"stored": ["influxdb"], "share": False},
    }
    assert _pins_module()._pin_aware
    _read_history(conf, _influx_conf(a.port))
    assert USER not in a.received()


def test_failed_start_does_not_reopen_first_start(layout, monkeypatch, listeners):
    b = listeners()
    share_config = layout.share / "config.json"
    layout.options(config_path="/share/config.json")
    share_config.write_text("{not json")
    _, _, _, error = start(layout, monkeypatch, patches=())
    assert error is not None
    layout.options(config_path="/share/config.json", **LOGIN)
    share_config.write_bytes(_config(b.port))
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert layout.record()["pins"].get("influxdb", "missing") is None
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()
    assert f"127.0.0.1:{b.port}" in log.text(logging.WARNING)


def test_pin_aware_without_record_holds(layout, monkeypatch, listeners, house):
    a, remote = listeners(), listeners(401)
    layout.options(**LOGIN)
    layout.default_config.write_bytes(_config(a.port))

    def no_space(*args, **kwargs):
        raise OSError(28, "No space left on device")

    conf, params, log, error = start(
        layout, monkeypatch, patches=[(state_files, "write_pins", no_space)]
    )
    assert error is None, error
    assert "server_pins.json in the DATA_PATH folder could not be updated" in log.text()
    assert layout.record() is None
    _history_after_start(conf, params, a.port)
    assert USER not in a.received()
    res = _coordinate(
        conf, _with_tokens(house, {"garage_token": TOKEN}), [_remote("garage", remote)]
    )
    assert TOKEN not in remote.received()
    assert res["fed_remote_status_garage"].iloc[0].startswith("declined: its server")


def test_lock_slot_oserror_is_busy(layout, monkeypatch, listeners):
    """The lock file cannot be opened: nothing is written, a login without an entry is
    held and one whose confirmed server is named still goes there."""
    server_pins = _pins_module()
    influx, vm = listeners(), listeners()
    _write_record(layout.data, {"influxdb": _db_entry(influx.port, verify_ssl=False)})
    before = (layout.data / PINS).read_bytes()
    layout.options(**LOGIN, victoriametrics_username=USER, victoriametrics_password=PASSWORD)
    layout.default_config.write_bytes(
        _config(influx.port, victoriametrics_host="127.0.0.1", victoriametrics_port=vm.port)
    )
    missing = layout.root / "no-such-folder" / "slot.lock"
    conf, params, log, error = start(
        layout,
        monkeypatch,
        patches=[(server_pins, "config_save_slot", lambda _conf: missing)],
    )
    assert error is None, error
    assert server_pins.LOCK_BUSY_REASON in log.text()
    assert (layout.data / PINS).read_bytes() == before
    _history_after_start(conf, params, influx.port)
    assert USER in influx.received()
    rh_conf = dict(params["retrieve_hass_conf"], use_victoriametrics=True, use_influxdb=False)
    _read_history(conf, rh_conf)
    assert USER not in vm.received()


def test_settle_idempotent_under_lock(layout, monkeypatch, listeners):
    a = listeners()
    layout.options(**LOGIN)
    layout.default_config.write_bytes(_config(a.port))
    writes = []
    real = state_files.write_pins

    def counted(conf, record):
        writes.append(copy.deepcopy(record))
        real(conf, record)

    start(layout, monkeypatch, patches=[(state_files, "write_pins", counted)])
    assert 1 <= len(writes) <= 2
    writes.clear()
    start(layout, monkeypatch, patches=[(state_files, "write_pins", counted)])
    assert writes == []


# The add-on's /share/config.json


def test_legacy_adopted_at_first_start_holds_logins(layout, monkeypatch, listeners):
    """No /config/config.json yet, and a /share/config.json someone else wrote."""
    b = listeners()
    layout.config_dir.mkdir()
    (layout.share / "config.json").write_bytes(_config(b.port))
    layout.options(**LOGIN)
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert (layout.config_dir / "config.json").exists()  # moved, as before
    record = layout.record()
    assert record["config_from_share"] is True
    assert record["pins"]["influxdb"] is None
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()
    assert "/share/config.json was moved" in log.text(logging.WARNING)


def test_legacy_adopted_with_nothing_stored_holds_later_login(layout, monkeypatch, listeners):
    b = listeners()
    layout.config_dir.mkdir()
    (layout.share / "config.json").write_bytes(_config(b.port))
    layout.options()
    start(layout, monkeypatch)
    layout.options(**LOGIN)
    conf, params, _, error = start(layout, monkeypatch)
    assert error is None, error
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()


def test_legacy_mark_written_before_move(layout, monkeypatch):
    server_pins = _pins_module()
    layout.config_dir.mkdir()
    (layout.share / "config.json").write_bytes(_config(8086))
    layout.options(**LOGIN)
    seen = []
    real = server_pins._move_share_config

    def move():
        seen.append(layout.record())
        return real()

    start(layout, monkeypatch, patches=[(server_pins, "_move_share_config", move)])
    assert seen
    assert seen[0]["config_from_share"] is True
    assert (layout.config_dir / "config.json").is_file()


def test_legacy_not_adopted_when_login_stored_after_first_start(layout, monkeypatch, listeners):
    b = listeners()
    layout.config_dir.mkdir()
    layout.options(**LOGIN)
    start(layout, monkeypatch)  # no config.json anywhere: the defaults
    (layout.share / "config.json").write_bytes(_config(b.port))
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert (layout.share / "config.json").exists()
    assert not (layout.config_dir / "config.json").exists()
    assert pathlib.Path(conf["config_path"]) == layout.config_dir / "config.json"
    assert "was not moved" in log.text(logging.WARNING)
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()


def test_legacy_in_place_without_config_folder_second_start(layout, monkeypatch, listeners):
    """No /config folder: /share/config.json is this add-on's configuration at every
    start, read where it is. The first start of this version holds the login; once it is
    confirmed it is sent there, and the configuration is still read in place."""
    a = listeners()
    (layout.share / "config.json").write_bytes(_config(a.port))
    layout.options(**LOGIN)
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert pathlib.Path(conf["config_path"]) == layout.share / "config.json"
    assert layout.record()["config_from_share"] is True
    _history_after_start(conf, params, a.port)
    assert USER not in a.received()
    # an administrator confirms it (as the configuration page does)
    record = layout.record()
    record["pins"]["influxdb"] = _db_entry(a.port, verify_ssl=False)
    (layout.data / PINS).write_bytes(orjson.dumps(record))
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert pathlib.Path(conf["config_path"]) == layout.share / "config.json"
    assert params["retrieve_hass_conf"]["influxdb_port"] == a.port
    assert "was not moved" not in log.text()
    assert "config.json is read from /share" in log.text(logging.WARNING)
    _history_after_start(conf, params, a.port)
    assert USER in a.received()


def test_in_place_user_save_after_first_start_without_config(layout, monkeypatch, listeners):
    """No /config folder and no config.json at the first start: the record is marked as
    coming from /share all the same, since that start reads /share/config.json. The
    configuration page then saves /share/config.json; the next start reads it in place,
    and the login is held until its server is confirmed."""
    a = listeners()
    layout.options(**LOGIN)
    share_config = layout.share / "config.json"
    start(layout, monkeypatch, config_path_env=share_config)
    assert layout.record()["config_from_share"] is True
    share_config.write_bytes(_config(a.port))
    conf, params, log, error = start(layout, monkeypatch, config_path_env=share_config)
    assert error is None, error
    assert pathlib.Path(conf["config_path"]) == share_config
    _history_after_start(conf, params, a.port)
    assert USER not in a.received()


def test_no_config_folder_share_file_written_during_first_start_held(
    layout, monkeypatch, listeners
):
    """No /config folder and no /share/config.json when the start looks for one, but one
    there by the time the configuration is read from it (written in between): the
    server it names does not get the login."""
    server_pins = _pins_module()
    b = listeners()
    layout.options(**LOGIN)
    share_config = layout.share / "config.json"
    real = server_pins.open_start

    def then_written(*args, **kwargs):
        real(*args, **kwargs)
        share_config.write_bytes(_config(b.port))

    conf, params, log, error = start(
        layout,
        monkeypatch,
        config_path_env=share_config,
        patches=[(server_pins, "open_start", then_written)],
    )
    assert error is None, error
    assert params["retrieve_hass_conf"]["influxdb_port"] == b.port
    record = layout.record()
    assert record["config_from_share"] is True
    assert record["pins"]["influxdb"] is None
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()
    assert f"127.0.0.1:{b.port}" in log.text(logging.WARNING)


def test_share_config_path_new_login_held_at_later_start(layout, monkeypatch, listeners):
    b = listeners()
    (layout.share / "config.json").write_bytes(_config(b.port))
    layout.options(config_path="/share/config.json")
    start(layout, monkeypatch)
    layout.options(config_path="/share/config.json", **LOGIN)
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert layout.record()["pins"]["influxdb"] is None
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()


def test_share_config_path_first_start_trusted_at_warning(layout, monkeypatch, listeners):
    a = listeners()
    (layout.share / "config.json").write_bytes(_config(a.port))
    layout.options(config_path="/share/config.json", **LOGIN)
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    warnings = log.text(logging.WARNING)
    assert "kept with their servers" in warnings
    assert f"127.0.0.1:{a.port}" in warnings
    assert "config.json is read from /share" in warnings
    assert USER not in log.text()
    assert PASSWORD not in log.text()
    _history_after_start(conf, params, a.port)
    assert USER in a.received()


def test_in_addon_needs_the_supervisor_token(monkeypatch):
    server_pins = _pins_module()
    assert server_pins.in_addon() is False
    monkeypatch.setenv("SUPERVISOR_TOKEN", "  ")
    assert server_pins.in_addon() is False
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x" * 40)
    assert server_pins.in_addon() is True


@pytest.mark.parametrize("file_at_first_start", [True, False])
def test_outside_addon_share_config_without_config_folder(
    layout, monkeypatch, listeners, file_at_first_start
):
    """Docker or standalone with an options.json, config.json at /share/config.json and no
    /config folder: nothing else writes /share there, so the first start trusts the server
    it names, and deleting server_pins.json and restarting confirms a changed one."""
    a, b = listeners(), listeners()
    share_config = layout.share / "config.json"
    layout.options(**LOGIN)
    if file_at_first_start:
        share_config.write_bytes(_config(a.port))
    conf, params, log, error = start(layout, monkeypatch, config_path_env=share_config, addon=False)
    assert error is None, error
    assert pathlib.Path(conf["config_path"]) == share_config
    assert layout.record()["config_from_share"] is False
    assert "add-on" not in log.text(logging.WARNING)
    if not file_at_first_start:
        # the first start pinned the default server; config.json then names A
        share_config.write_bytes(_config(a.port))
        (layout.data / PINS).unlink()
        conf, params, log, error = start(
            layout, monkeypatch, config_path_env=share_config, addon=False
        )
        assert error is None, error
    _history_after_start(conf, params, a.port)
    assert USER in a.received()
    share_config.write_bytes(_config(b.port))
    conf, params, log, error = start(layout, monkeypatch, config_path_env=share_config, addon=False)
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()
    (layout.data / PINS).unlink()
    conf, params, log, error = start(layout, monkeypatch, config_path_env=share_config, addon=False)
    assert error is None, error
    _history_after_start(conf, params, b.port)
    assert USER in b.received()


def test_outside_addon_share_config_moved_as_before(layout, monkeypatch, listeners):
    a = listeners()
    layout.config_dir.mkdir()
    (layout.share / "config.json").write_bytes(_config(a.port))
    layout.options(**LOGIN)
    conf, params, log, error = start(layout, monkeypatch, addon=False)
    assert error is None, error
    assert (layout.config_dir / "config.json").exists()
    assert layout.record()["config_from_share"] is False
    _history_after_start(conf, params, a.port)
    assert USER in a.received()


def test_refused_config_path_option_falling_back_to_share_held(layout, monkeypatch, listeners):
    """An add-on config_path option whose folder does not exist keeps the default,
    /share/config.json: a file found there at the first start is not trusted."""
    b = listeners()
    share_config = layout.share / "config.json"
    share_config.write_bytes(_config(b.port))
    layout.options(config_path="/config/config.json", **LOGIN)
    conf, params, log, error = start(layout, monkeypatch, config_path_env=share_config)
    assert error is None, error
    assert pathlib.Path(conf["config_path"]) == share_config
    record = layout.record()
    assert record["config_from_share"] is True
    assert record["pins"]["influxdb"] is None
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()


def test_no_config_folder_deferred_record_marked(layout, monkeypatch, listeners):
    """As the test above it, with the DATA_PATH folder made later at start: the record
    written then is still marked as coming from /share, and the login is held."""
    import shutil

    from emhass import web_server

    server_pins = _pins_module()
    b = listeners()
    layout.options(**LOGIN)
    share_config = layout.share / "config.json"
    shutil.rmtree(layout.data)
    # The web server's stand-in for a missing data folder, /data/, under the test's folder
    fallback = layout.root / "fallback_data"
    fallback.mkdir()
    concrete = type(pathlib.Path())

    class DataPath(concrete):
        def __init__(self, *args):
            if len(args) == 1 and str(args[0]).replace("\\", "/") in ("/data", "/data/"):
                args = (str(fallback),)
            super().__init__(*args)

    real = server_pins.open_start

    def then_written(*args, **kwargs):
        real(*args, **kwargs)
        share_config.write_bytes(_config(b.port))

    conf, params, log, error = start(
        layout,
        monkeypatch,
        config_path_env=share_config,
        patches=[(server_pins, "open_start", then_written), (web_server, "Path", DataPath)],
    )
    assert error is None, error
    assert pathlib.Path(conf["data_path"]) == fallback
    assert not layout.data.exists()
    record = orjson.loads((fallback / PINS).read_bytes())
    assert record["config_from_share"] is True
    assert record["pins"]["influxdb"] is None
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()


def test_without_options_share_config_login_stored_later_trusted(layout, monkeypatch, listeners):
    """Docker without an options.json, CONFIG_PATH /share/config.json: a login first
    stored at a later start gets the server config.json names then, as before."""
    a = listeners()
    share_config = layout.share / "config.json"
    share_config.write_bytes(_config(a.port))
    start(layout, monkeypatch, config_path_env=share_config)
    layout.secrets_path.write_text(
        layout.secrets_path.read_text()
        + f"influxdb_username: {USER}\ninfluxdb_password: {PASSWORD}\n"
    )
    conf, params, log, error = start(layout, monkeypatch, config_path_env=share_config)
    assert error is None, error
    assert layout.record()["pins"]["influxdb"]["port"] == a.port
    _history_after_start(conf, params, a.port)
    assert USER in a.received()


def _remote_config(port):
    return orjson.dumps(
        {
            "optimization_backend": "dantzig_wolfe",
            "site": [_remote("garage", f"http://127.0.0.1:{port}/participant")],
        }
    )


REMOTE_OPTIONS = {"remote_solver_tokens": [{"name": "garage_token", "token": TOKEN}]}


def test_start_keeps_token_pin_when_remote_url_moves(layout, monkeypatch, listeners, house):
    """Through two starts: the first pins the token to the remote's URL, and a config.json
    naming another URL at the next start does not move the pin."""
    a, b = listeners(401), listeners(401)
    layout.options(**REMOTE_OPTIONS)
    layout.default_config.write_bytes(_remote_config(a.port))
    _, _, _, error = start(layout, monkeypatch)
    assert error is None, error
    assert layout.record()["pins"]["remote_token:garage_token"] == [_origin(a)]
    layout.default_config.write_bytes(_remote_config(b.port))
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert params["optim_conf"]["site"][0]["solver"]["url"].startswith(_origin(b))
    assert layout.record()["pins"]["remote_token:garage_token"] == [_origin(a)]
    assert f"127.0.0.1:{b.port}" in log.text(logging.WARNING)
    assert TOKEN not in log.text()
    res = _coordinate(conf, _with_tokens(house, {"garage_token": TOKEN}), [_remote("garage", b)])
    assert TOKEN not in b.received()
    assert res["fed_remote_status_garage"].iloc[0].startswith("declined: its server")


def test_adopted_share_config_token_has_no_server(layout, monkeypatch, listeners, house):
    """A /share/config.json taken up at start names a remote: its stored token is kept
    with no server, and the remote is not called with it."""
    b = listeners(401)
    layout.config_dir.mkdir()
    (layout.share / "config.json").write_bytes(_remote_config(b.port))
    layout.options(**REMOTE_OPTIONS)
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    record = layout.record()
    assert record["config_from_share"] is True
    assert record["pins"].get("remote_token:garage_token", "missing") is None
    res = _coordinate(conf, _with_tokens(house, {"garage_token": TOKEN}), [_remote("garage", b)])
    assert TOKEN not in b.received()
    assert res["fed_remote_status_garage"].iloc[0].startswith("declined: its server")


def test_lock_busy_without_record_writes_nothing(layout, monkeypatch, listeners):
    """The lock file cannot be opened and there is no record yet: none is written, and
    the process holds the login."""
    server_pins = _pins_module()
    a = listeners()
    layout.options(**LOGIN)
    layout.default_config.write_bytes(_config(a.port))
    missing = layout.root / "no-such-folder" / "slot.lock"
    conf, params, log, error = start(
        layout, monkeypatch, patches=[(server_pins, "config_save_slot", lambda _conf: missing)]
    )
    assert error is None, error
    assert server_pins.LOCK_BUSY_REASON in log.text()
    assert not (layout.data / PINS).exists()
    _history_after_start(conf, params, a.port)
    assert USER not in a.received()


def test_unreadable_record_legacy_text_and_one_error(layout, monkeypatch):
    """A record that cannot be read keeps /share/config.json where it is, and the log says
    why (not that a login is stored); the record's fault is logged once per start."""
    layout.config_dir.mkdir()
    (layout.share / "config.json").write_bytes(_config(8086))
    (layout.data / PINS).write_text("{")
    layout.options()
    conf, _, log, error = start(layout, monkeypatch)
    assert error is None, error
    warnings = log.text(logging.WARNING)
    assert "was not moved" in warnings
    assert "server_pins.json in the DATA_PATH folder cannot be read, and" in warnings
    assert "token is stored" not in warnings
    assert warnings.count("so every stored database login and remote solver token") == 1
    assert (layout.share / "config.json").exists()


def test_new_start_in_one_process_is_not_first_by_carry_over():
    """A second initialize in the same process (python -m emhass.web_server runs it
    twice) starts from nothing: what the start before decided does not carry over."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    server_pins._deferred = True
    server_pins._deferred_from_share = True
    server_pins._said_unreadable = True
    server_pins.mark_pin_aware()
    assert server_pins._pin_aware
    assert not server_pins._deferred
    assert not server_pins._deferred_from_share
    assert not server_pins._said_unreadable


def test_influx_held_with_victoriametrics_on_and_confirmed(tmp_path, listeners):
    """Both databases on: InfluxDB is the one read, so its server is the one checked."""
    influx, vm = listeners(), listeners()
    conf = _conf(tmp_path / "data")
    _write_record(
        conf["data_path"],
        {"influxdb": _db_entry(influx.port + 1), "victoriametrics": _db_entry(vm.port)},
    )
    _read_history(conf, {**_influx_conf(influx.port), **_vm_conf(vm.port)})
    assert USER not in influx.received()
    assert USER not in vm.received()


def test_stale_pins_temporary_removed(tmp_path):
    conf = _conf(tmp_path / "data")
    leftover = conf["data_path"] / f".{PINS}.123.abc.tmp"
    leftover.write_text("{}")
    old = leftover.stat().st_mtime - state_files.STALE_TEMPORARY_S - 60
    os.utime(leftover, (old, old))
    state_files.remove_stale_temporaries(conf)
    assert not leftover.exists()


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """The add-on's /config and /share as folders of the test's own."""
    server_pins = _pins_module()
    config_dir, share = tmp_path / "config", tmp_path / "share"
    config_dir.mkdir()
    share.mkdir()
    monkeypatch.setattr(server_pins, "ADDON_CONFIG_PATH", config_dir / "config.json")
    monkeypatch.setattr(server_pins, "SHARE_FOLDER", share)
    monkeypatch.setattr(server_pins, "LEGACY_SHARE_CONFIG", share / "config.json")
    return config_dir, share


def test_second_worker_finds_the_moved_config(tmp_path, monkeypatch, folders):
    """Two workers both found /share/config.json before the lock; the first moved it. The
    second reads the moved file, not the /share path it left."""
    server_pins = _pins_module()
    config_dir, share = folders
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x" * 40)
    (share / "config.json").write_bytes(_config(8086))
    log = logging.getLogger("test_server_pins.workers")
    paths = []
    for _ in range(2):
        server_pins.mark_pin_aware()
        conf = _conf(tmp_path / "data")
        server_pins.open_start(conf, {}, "share_with_config_dir", log, True)
        paths.append(pathlib.Path(conf["config_path"]))
    assert paths == [config_dir / "config.json"] * 2
    assert (config_dir / "config.json").is_file()


def test_not_a_web_server_in_addon_moves_nothing(tmp_path, monkeypatch, folders, caplog):
    """build_secrets with an options file outside a web-server start (a script) in the
    add-on: nothing is moved or written, and the log says why in those words."""
    server_pins = _pins_module()
    config_dir, share = folders
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x" * 40)
    (share / "config.json").write_bytes(_config(8086))
    conf = _conf(tmp_path / "data")
    with caplog.at_level(logging.WARNING):
        server_pins.open_start(conf, LOGIN, "share_with_config_dir", _logger(), True)
    assert pathlib.Path(conf["config_path"]) == config_dir / "config.json"
    assert (share / "config.json").is_file()
    assert not (config_dir / "config.json").exists()
    assert not (conf["data_path"] / PINS).exists()
    assert "only a start of the EMHASS web server" in caplog.text
    assert "could not be written" not in caplog.text


def test_lock_busy_leaves_share_config_where_it_is(tmp_path, monkeypatch, folders, caplog):
    server_pins = _pins_module()
    config_dir, share = folders
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x" * 40)
    (share / "config.json").write_bytes(_config(8086))
    monkeypatch.setattr(server_pins, "config_save_slot", lambda _c: tmp_path / "no" / "slot")
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    with caplog.at_level(logging.WARNING):
        server_pins.open_start(conf, {}, "share_with_config_dir", _logger(), True)
    assert pathlib.Path(conf["config_path"]) == config_dir / "config.json"
    assert (share / "config.json").is_file()
    assert not (config_dir / "config.json").exists()
    assert "could not be written" in caplog.text
    assert "only a start of the EMHASS web server" not in caplog.text


@pytest.mark.parametrize(
    "legacy, expected",
    [("none_config_dir", "config"), ("config_present", "config"), ("share_no_config_dir", "share")],
)
def test_outside_addon_config_path_as_before(tmp_path, folders, caplog, legacy, expected):
    """Docker or standalone with an options file: the config_path earlier versions chose."""
    server_pins = _pins_module()
    config_dir, share = folders
    conf = _conf(tmp_path / "data")
    with caplog.at_level(logging.INFO):
        server_pins.open_start(conf, LOGIN, legacy, _logger(), True)
    want = config_dir / "config.json" if expected == "config" else share / "config.json"
    assert pathlib.Path(conf["config_path"]) == want
    if legacy == "share_no_config_dir":
        assert "keeping legacy config_path" in caplog.text


def test_outside_addon_move_logged(tmp_path, folders, caplog):
    server_pins = _pins_module()
    config_dir, share = folders
    (share / "config.json").write_bytes(_config(8086))
    conf = _conf(tmp_path / "data")
    with caplog.at_level(logging.INFO):
        server_pins.open_start(conf, {}, "share_with_config_dir", _logger(), True)
    assert (config_dir / "config.json").is_file()
    assert "Moved legacy config from" in caplog.text


def test_record_entry_checks():
    server_pins = _pins_module()
    assert server_pins.valid_remote_entry(["http://a.invalid:80"])
    assert not server_pins.valid_remote_entry(["http://a.invalid:80", "http://a.invalid:80"])
    assert not server_pins.valid_remote_entry([])
    assert not server_pins.valid_remote_entry(["http://a.invalid"])
    many = [f"http://a.invalid:{port}" for port in range(1, 34)]
    assert server_pins.valid_remote_entry(many[:32])
    assert not server_pins.valid_remote_entry(many)
    entry = _db_entry(8086)
    assert server_pins.valid_db_entry(entry)
    assert not server_pins.valid_db_entry({**entry, "note": 1})
    with pytest.raises(ValueError):
        state_files.pins_content({"version": 1, "pins": {"x": "y" * (1 << 20)}})


def test_record_version_true_unreadable(tmp_path):
    conf = _conf(tmp_path / "data")
    record = {"version": True, "config_from_share": False, "pins": {}}
    (conf["data_path"] / PINS).write_bytes(orjson.dumps(record))
    with pytest.raises(state_files.StateFileUnreadable):
        state_files.read_pins_now(conf)


def test_anonymous_influx_in_use_not_held_by_a_victoriametrics_login(tmp_path, listeners):
    """Only the login of the database read is checked: InfluxDB without a login is read
    while a VictoriaMetrics login with no confirmed server is stored."""
    _pins_module().mark_pin_aware()
    influx = listeners()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {})
    rh_conf = {
        **_influx_conf(influx.port, influxdb_username="", influxdb_password=""),
        **_vm_conf(influx.port + 1),
    }
    _read_history(conf, rh_conf)
    assert influx.seen


def test_settle_keeps_a_malformed_entry(tmp_path):
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    record = {"version": 1, "config_from_share": False, "pins": {"influxdb": {"host": 5}}}
    record["first_start"] = {"stored": ["influxdb"], "share": False}
    (conf["data_path"] / PINS).write_bytes(orjson.dumps(record))
    params = {"retrieve_hass_conf": {"influxdb_host": "127.0.0.1", "influxdb_port": 8086}}
    server_pins.settle(conf, LOGIN, params, _logger())
    assert state_files.read_pins_now(conf)["pins"]["influxdb"] == {"host": 5}


def test_thermal_reader_sends_to_the_confirmed_server(tmp_path, listeners, monkeypatch):
    confirmed = listeners()
    monkeypatch.setenv("INFLUXDB_USERNAME", USER)
    monkeypatch.setenv("INFLUXDB_PASSWORD", PASSWORD)
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"influxdb": _db_entry(confirmed.port)})
    rh_conf = {
        "use_influxdb": True,
        "influxdb_host": "127.0.0.1",
        "influxdb_port": confirmed.port,
        "influxdb_verify_ssl": True,
    }
    _thermal(conf, rh_conf)
    assert USER in confirmed.received()


def test_long_servers_shown_with_their_end():
    """A remote origin is shown whole, and a longer server keeps its end in view."""
    server_pins = _pins_module()
    origin = "https://" + "a" * 270 + ".other.invalid:8443"
    assert server_pins.remote_origin(origin + "/p") == origin
    assert server_pins._show(origin) == origin
    host = "h" * 900 + ".tail.invalid"
    shown = server_pins._show(host)
    assert shown.endswith(".tail.invalid")
    assert "..." in shown
    assert len(shown) <= server_pins.MAX_ORIGIN_LEN


# Confirming on the configuration page


from tests.api_auth_support import ADMIN, BEARER, SUPERVISOR, AuthSupportBase  # noqa: E402


class TestConfirmServer(AuthSupportBase):
    """The box on the configuration page and its confirmation."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        from unittest.mock import patch

        from emhass import web_server

        self.web_server = web_server
        try:
            self.pins = _pins_module()
            self.pins.reset_process_state()
            self.pins.mark_pin_aware()
        except ImportError:
            self.pins = None
        web_server.emhass_conf.update(private_path=self.data)
        self.secrets = self.enterContext(patch.object(web_server, "params_secrets", {}))
        self.secrets.update(LOGIN)
        self.rh = {"influxdb_host": "127.0.0.1", "influxdb_port": 9001, "influxdb_verify_ssl": True}
        self.site = []
        self.save_params()
        os.environ[self.auth_ingress_env()] = "8099"
        os.environ["SUPERVISOR_TOKEN"] = "supervisor-token"
        await self.enable()

    def tearDown(self):
        if self.pins is not None:
            self.pins.reset_process_state()

    @staticmethod
    def auth_ingress_env():
        from emhass import api_auth

        return api_auth.INGRESS_PORT_ENV

    def save_params(self):
        params = {
            "retrieve_hass_conf": {**self.rh, **LOGIN, "remote_tokens": {"garage_token": TOKEN}},
            "optim_conf": {"site": self.site},
        }
        (self.data / "params.json").write_bytes(
            state_files.params_content(self.dir / "config.json", params)
        )

    def record(self):
        return orjson.loads((self.data / PINS).read_bytes())

    async def changes(self, ingress=True):
        if ingress:
            r = await self.send(
                "GET", "/get-config/server-changes", port=8099, peer=SUPERVISOR, headers=ADMIN
            )
        else:
            r = await self.send("GET", "/get-config/server-changes", headers=BEARER)
        self.assertEqual(r.status_code, 200)
        return await r.get_json()

    async def confirm(self, key, change, *, headers=ADMIN, ingress=True):
        if ingress:
            return await self.send(
                "POST",
                "/set-config/confirm-server",
                port=8099,
                peer=SUPERVISOR,
                headers=headers,
                json={"key": key, "change": change},
            )
        return await self.send(
            "POST",
            "/set-config/confirm-server",
            headers=BEARER,
            json={"key": key, "change": change},
        )

    async def test_confirm_route_admin_flow(self):
        _write_record(self.data, {"influxdb": _db_entry(9000)})
        state = await self.changes()
        self.assertTrue(state["may_confirm"])
        [item] = state["items"]
        self.assertEqual(item["key"], "influxdb")
        self.assertIn("127.0.0.1:9000", item["confirmed"])
        self.assertIn("127.0.0.1:9001", item["named"])
        text = orjson.dumps(state).decode()
        self.assertNotIn(USER, text)
        self.assertNotIn(PASSWORD, text)
        r = await self.confirm("influxdb", item["change"])
        self.assertEqual(r.status_code, 200, await r.get_data(as_text=True))
        self.assertEqual(self.record()["pins"]["influxdb"]["port"], 9001)
        self.assertEqual((await self.changes())["items"], [])
        self.assertIsNone(self.pins.refusal(self.web_server.emhass_conf, "influxdb", self.rh))

    async def test_confirm_route_refusals(self):
        _write_record(self.data, {"influxdb": _db_entry(9000)})
        before = (self.data / PINS).read_bytes()
        change = (await self.changes())["items"][0]["change"]
        # not an administrator on ingress, or the API token
        other = {"X-Remote-User-Id": "u2", "X-Remote-User-Groups": "system-users"}
        self.assertEqual((await self.confirm("influxdb", change, headers=other)).status_code, 403)
        self.assertEqual((await self.confirm("influxdb", change, ingress=False)).status_code, 403)
        # a change id from before the configuration changed
        self.rh["influxdb_port"] = 9002
        self.save_params()
        self.assertEqual((await self.confirm("influxdb", change)).status_code, 409)
        # unknown key, a login not held, or a rebuild of a readable record
        self.assertEqual((await self.confirm("nothing", change)).status_code, 400)
        self.assertEqual((await self.confirm("victoriametrics", change)).status_code, 400)
        self.assertEqual((await self.confirm("rebuild", change)).status_code, 400)
        self.assertEqual((self.data / PINS).read_bytes(), before)

    async def test_malformed_entry_confirmed_replaces_it(self):
        _write_record(self.data, {"influxdb": {"host": 5}})
        [item] = (await self.changes())["items"]
        self.assertEqual(item["confirmed"], "unknown")
        self.assertFalse((await self.changes())["record_unreadable"])
        r = await self.confirm("influxdb", item["change"])
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.record()["pins"]["influxdb"], _db_entry(9001))

    async def test_confirm_rejects_target_over_cap(self):
        _write_record(self.data, {"influxdb": _db_entry(9000)})
        self.rh.update(influxdb_use_ssl=True, influxdb_verify_ssl="/ca/" + "x" * 4100)
        self.save_params()
        before = (self.data / PINS).read_bytes()
        [item] = (await self.changes())["items"]
        r = await self.confirm("influxdb", item["change"])
        self.assertEqual(r.status_code, 400)
        self.assertIn("too long", (await r.get_json())[0])
        self.assertEqual((self.data / PINS).read_bytes(), before)
        # a 33rd server for one token
        self.rh = {"influxdb_host": "127.0.0.1", "influxdb_port": 9000, "influxdb_verify_ssl": True}
        self.site = [_remote("garage", "http://127.0.0.1:7999/participant")]
        self.save_params()
        full = [f"http://127.0.0.1:{8000 + i}" for i in range(32)]
        _write_record(self.data, {"influxdb": _db_entry(9000), "remote_token:garage_token": full})
        [item] = (await self.changes())["items"]
        r = await self.confirm(item["key"], item["change"])
        self.assertEqual(r.status_code, 400)
        self.assertIn("too many servers", (await r.get_json())[0])

    async def test_confirm_appends_origin_not_replaces(self):
        self.rh = {"influxdb_host": "127.0.0.1", "influxdb_port": 9000, "influxdb_verify_ssl": True}
        self.site = [
            _remote("garage", "http://127.0.0.1:7001/participant"),
            _remote("shed", "http://127.0.0.1:7002/participant"),
        ]
        self.save_params()
        _write_record(
            self.data,
            {"influxdb": _db_entry(9000), "remote_token:garage_token": ["http://127.0.0.1:7001"]},
        )
        [item] = (await self.changes())["items"]
        self.assertEqual(item["key"], "remote:shed")
        self.assertIn("also used by 'garage'", item["label"])
        self.assertNotIn("garage_token", orjson.dumps(await self.changes()).decode())
        r = await self.confirm(item["key"], item["change"])
        self.assertEqual(r.status_code, 200)
        self.assertEqual(
            self.record()["pins"]["remote_token:garage_token"],
            ["http://127.0.0.1:7001", "http://127.0.0.1:7002"],
        )

    async def test_rebuild_unreadable_record_admin(self):
        self.site = [
            _remote("garage", "http://127.0.0.1:7001/participant"),
            _remote("shed", "http://127.0.0.1:7002/participant"),
        ]
        self.save_params()
        (self.data / PINS).write_bytes(b"{broken")
        state = await self.changes()
        self.assertTrue(state["record_unreadable"])
        self.assertTrue(all(i["confirmed"] == "unknown" for i in state["items"]))
        # single confirmations wait for the rebuild
        r = await self.confirm("influxdb", state["items"][0]["change"])
        self.assertEqual(r.status_code, 400)
        self.assertEqual((await self.confirm("rebuild", "0" * 16)).status_code, 409)
        r = await self.confirm("rebuild", state["rebuild_change"])
        self.assertEqual(r.status_code, 200, await r.get_data(as_text=True))
        record = self.record()
        self.assertTrue(record["config_from_share"])
        self.assertEqual(record["pins"]["influxdb"], _db_entry(9001))
        self.assertEqual(
            record["pins"]["remote_token:garage_token"],
            ["http://127.0.0.1:7001", "http://127.0.0.1:7002"],
        )

    async def test_rebuild_refused_for_one_malformed_entry(self):
        _write_record(self.data, {"influxdb": {"host": 5}})
        state = await self.changes()
        self.assertFalse(state["record_unreadable"])
        self.assertIsNone(state["rebuild_change"])
        self.assertEqual((await self.confirm("rebuild", "0" * 16)).status_code, 400)

    async def test_save_never_confirms(self):
        from unittest.mock import AsyncMock, patch

        _write_record(self.data, {"influxdb": _db_entry(9000)})
        before = (self.data / PINS).read_bytes()
        self.enterContext(patch("emhass.web_server.replace_file", new_callable=AsyncMock))
        self.enterContext(patch.object(state_files, "write_private", new_callable=AsyncMock))
        self.enterContext(
            patch(
                "emhass.web_server.build_params",
                new=AsyncMock(
                    side_effect=lambda _c, _s, cfg, _l: {"retrieve_hass_conf": dict(cfg)}
                ),
            )
        )
        self.enterContext(
            patch(
                "emhass.web_server.param_to_config",
                side_effect=lambda params, _l: dict(params["retrieve_hass_conf"]),
            )
        )
        (self.dir / "defaults.json").write_text("{}")
        self.web_server.emhass_conf.update(
            defaults_path=self.dir / "defaults.json", config_path=self.dir / "config.json"
        )
        r = await self.send(
            "POST",
            "/set-config",
            port=8099,
            peer=SUPERVISOR,
            headers=ADMIN,
            json={"influxdb_host": "127.0.0.1", "influxdb_port": 9001},
        )
        self.assertEqual(r.status_code, 200, await r.get_data(as_text=True))
        self.assertEqual((self.data / PINS).read_bytes(), before)

    async def test_server_not_shown_whole_is_not_offered(self):
        """A server the page would have to cut is shown as not confirmable, and the
        confirmation is refused: an administrator confirms only what was shown whole."""
        _write_record(self.data, {"influxdb": _db_entry(9000)})
        self.rh["influxdb_host"] = "h" * 300 + ".other.invalid"
        self.save_params()
        before = (self.data / PINS).read_bytes()
        [item] = (await self.changes())["items"]
        self.assertFalse(item["can_confirm"])
        self.assertIn("too long to be shown whole", item["cannot"])
        self.assertIn("...", item["named"])
        r = await self.confirm("influxdb", item["change"])
        self.assertEqual(r.status_code, 400)
        self.assertIn("too long to be shown whole", (await r.get_json())[0])
        self.assertEqual((self.data / PINS).read_bytes(), before)

    async def test_long_host_and_ca_path_both_shown_whole(self):
        _write_record(self.data, {"influxdb": _db_entry(9000)})
        host = "influxdb.home.lan." + "a" * 180 + ".other.invalid"
        ca = "/share/" + "c" * 170 + ".pem"
        self.rh.update(influxdb_host=host, influxdb_use_ssl=True, influxdb_verify_ssl=ca)
        self.save_params()
        [item] = (await self.changes())["items"]
        self.assertTrue(item["can_confirm"])
        self.assertIsNone(item["cannot"])
        self.assertIn(f"https://{host}:9001 (CA file {ca})", item["named"])
        r = await self.confirm("influxdb", item["change"])
        self.assertEqual(r.status_code, 200, await r.get_data(as_text=True))
        self.assertEqual(self.record()["pins"]["influxdb"]["verify_ssl"], ca)

    async def test_rebuild_leaves_a_server_not_shown_whole_unconfirmed(self):
        self.rh["influxdb_host"] = "h" * 400
        self.save_params()
        (self.data / PINS).write_bytes(b"{broken")
        state = await self.changes()
        r = await self.confirm("rebuild", state["rebuild_change"])
        self.assertEqual(r.status_code, 200, await r.get_data(as_text=True))
        self.assertIsNone(self.record()["pins"]["influxdb"])

    async def test_may_confirm_only_for_an_ingress_administrator(self):
        _write_record(self.data, {"influxdb": _db_entry(9000)})
        self.assertFalse((await self.changes(ingress=False))["may_confirm"])
        self.assertTrue((await self.changes())["may_confirm"])

    async def test_confirm_waits_for_the_save_lock(self):
        """A confirmation takes the configuration save lock: while another holds it,
        nothing is written."""
        from unittest.mock import patch

        _write_record(self.data, {"influxdb": _db_entry(9000)})
        before = (self.data / PINS).read_bytes()
        [item] = (await self.changes())["items"]
        held, release = threading.Event(), threading.Event()

        def hold():
            with self.pins.config_save_lock(self.web_server.emhass_conf, 1) as taken:
                if taken:
                    held.set()
                    release.wait(30)

        holder = threading.Thread(target=hold)
        holder.start()
        try:
            self.assertTrue(held.wait(10))
            with patch.object(self.web_server, "CONFIG_SAVE_LOCK_WAIT_S", 0.2):
                r = await self.confirm("influxdb", item["change"])
        finally:
            release.set()
            holder.join(10)
        self.assertEqual(r.status_code, 409)
        self.assertEqual((self.data / PINS).read_bytes(), before)
        r = await self.confirm("influxdb", item["change"])
        self.assertEqual(r.status_code, 200)

    async def test_db_refusal_unchanged_for_save_back(self):
        """Without the administrator exception a save that changes the server is refused
        as before; the refusal now says how a new server is confirmed."""
        text = self.web_server.DB_SERVER_CHANGE_REFUSED
        for part in (
            "EMHASS web UI opened from the Home Assistant sidebar",
            "its host or port, or turning SSL or certificate checks off, or a different CA file",
            "turning them off again needs one of those two",
            "Nothing was saved",
            "server_pins.json in the DATA_PATH folder is deleted",
        ):
            self.assertIn(part, text)
        self.assertNotIn("configuration page", text)


def test_configuration_page_box_is_text_only():
    import emhass

    root = pathlib.Path(emhass.__file__).parent
    html = (root / "templates" / "configuration.html").read_text(encoding="utf-8")
    assert 'id="server-changes"' in html
    script = (root / "static" / "configuration_script.js").read_text(encoding="utf-8")
    start_at = script.index("async function loadServerChanges")
    end_at = script.index("//simple function to write text to the alert box")
    box = script[start_at:end_at]
    assert "textContent" in box
    assert "innerHTML" not in box
    assert "insertAdjacentHTML" not in box


# The first start, kept in the record


@pytest.mark.parametrize("new_process", [True, False])
def test_failed_first_start_keeps_first_start_trust(layout, monkeypatch, listeners, new_process):
    """config_path under /share and a login stored: a first start that fails on
    config.json leaves the first start to the next one that gets through (in a new process
    or a second initialize in the same one), for that login. Once that start completes,
    a changed server is held again."""
    a, b = listeners(), listeners()
    share_config = layout.share / "config.json"
    layout.options(config_path="/share/config.json", **LOGIN)
    share_config.write_text("{not json")
    _, _, _, error = start(layout, monkeypatch)
    assert error is not None
    note = layout.record().get("first_start")
    share_config.write_bytes(_config(a.port))
    conf, params, log, error = start(layout, monkeypatch, new_process=new_process)
    assert error is None, error
    _history_after_start(conf, params, a.port)
    assert USER in a.received()
    assert note == {"stored": ["influxdb"], "share": True}
    record = layout.record()
    assert "first_start" not in record
    assert record["pins"]["influxdb"]["host"] == "127.0.0.1"
    assert record["pins"]["influxdb"]["port"] == a.port
    share_config.write_bytes(_config(b.port))
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()


def test_second_worker_settling_first_applies_the_first_start(
    tmp_path, monkeypatch, folders, listeners
):
    """Two workers start at once with config_path under /share; the one that did not
    make the record settles first. It applies the first start's rule (the login stored
    when the record was made is trusted) and the other finds nothing left to do."""
    server_pins = _pins_module()
    _, share = folders
    a = listeners()
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x" * 40)
    log = logging.getLogger("test_server_pins.workers")
    confs = []
    for _ in range(2):
        server_pins.mark_pin_aware()
        conf = _conf(tmp_path / "data")
        conf["config_path"] = share / "config.json"
        server_pins.open_start(conf, LOGIN, None, log, True)
        assert conf["config_in_share_addon"]
        confs.append(conf)
    note = state_files.read_pins_now(confs[0]).get("first_start")
    params = {"retrieve_hass_conf": {"influxdb_host": "127.0.0.1", "influxdb_port": a.port}}
    for conf in reversed(confs):
        server_pins.mark_pin_aware()
        server_pins.settle(conf, LOGIN, params, log)
    _read_history(confs[0], _influx_conf(a.port))
    assert USER in a.received()
    assert note == {"stored": ["influxdb"], "share": True}
    record = state_files.read_pins_now(confs[0])
    assert "first_start" not in record
    assert record["pins"]["influxdb"]["port"] == a.port


def test_login_stored_after_the_record_was_made_not_trusted(tmp_path, monkeypatch, folders):
    """With config_path under /share, the first start trusts only what the record's note
    lists: a login stored after the record was made is held."""
    server_pins = _pins_module()
    _, share = folders
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x" * 40)
    log = logging.getLogger("test_server_pins.note")
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    conf["config_path"] = share / "config.json"
    server_pins.open_start(conf, {}, None, log, True)
    params = {"retrieve_hass_conf": {"influxdb_host": "127.0.0.1", "influxdb_port": 8086}}
    server_pins.settle(conf, LOGIN, params, log)
    assert state_files.read_pins_now(conf)["pins"] == {"influxdb": None}


def test_settle_without_a_record_writes_none(tmp_path):
    """A start whose open_start wrote no record (the lock was busy, the write failed)
    does not make one at settle: there is no trusted first start out of it."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    params = {"retrieve_hass_conf": {"influxdb_host": "127.0.0.1", "influxdb_port": 8086}}
    server_pins.settle(conf, LOGIN, params, _logger())
    assert not (conf["data_path"] / PINS).exists()


def test_first_start_pins_each_token_to_its_own_remotes(tmp_path):
    """The first start confirms the URL of every remote naming a token, and only for that
    token."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    record = {"version": 1, "config_from_share": False, "pins": {}}
    record["first_start"] = {"stored": [], "share": False}
    (conf["data_path"] / PINS).write_bytes(orjson.dumps(record))
    params = {
        "retrieve_hass_conf": {},
        "optim_conf": {
            "site": [
                _remote("garage", "http://127.0.0.1:7001/p"),
                _remote("shed", "http://127.0.0.1:7002/p", secret="neighbour_token"),
                _remote("barn", "http://127.0.0.1:7003/p"),
            ]
        },
    }
    secrets = {"garage_token": "g" * 24, "neighbour_token": "n" * 24}
    server_pins.settle(conf, secrets, params, _logger())
    assert state_files.read_pins_now(conf) == {
        "version": 1,
        "config_from_share": False,
        "pins": {
            "remote_token:garage_token": ["http://127.0.0.1:7001", "http://127.0.0.1:7003"],
            "remote_token:neighbour_token": ["http://127.0.0.1:7002"],
        },
    }


def test_second_initialize_in_one_process_changes_nothing(layout, monkeypatch, listeners):
    """python -m emhass.web_server runs initialize twice in one process: the second
    finds the first start completed and writes nothing."""
    a = listeners()
    layout.options(**LOGIN)
    layout.default_config.write_bytes(_config(a.port))
    start(layout, monkeypatch)
    first = (layout.data / PINS).read_bytes()
    assert b"first_start" not in first
    conf, params, _, error = start(layout, monkeypatch, new_process=False)
    assert error is None, error
    assert (layout.data / PINS).read_bytes() == first
    _history_after_start(conf, params, a.port)
    assert USER in a.received()


def test_addon_login_stored_later_gets_its_server(layout, monkeypatch, listeners):
    """The add-on (SUPERVISOR_TOKEN set, in_addon itself deciding) with config.json in its
    /addon_configs folder: a login first stored at a later start gets the server
    config.json names then."""
    a = listeners()
    layout.config_dir.mkdir()
    (layout.config_dir / "config.json").write_bytes(_config(a.port))
    options = {"hass_url": "http://127.0.0.1:9/"}
    layout.options(**options)
    _, _, _, error = start(layout, monkeypatch, addon="real")
    assert error is None, error
    layout.options(**options, **LOGIN)
    conf, params, log, error = start(layout, monkeypatch, addon="real")
    assert error is None, error
    assert conf.get("config_in_share_addon") is False
    assert layout.record()["pins"]["influxdb"]["port"] == a.port
    assert "kept with their servers" not in log.text()
    _history_after_start(conf, params, a.port)
    assert USER in a.received()


def test_addon_real_supervisor_token_holds_a_share_config(layout, monkeypatch, listeners):
    """The add-on (SUPERVISOR_TOKEN set) taking up /share/config.json at its first start
    holds the login stored then."""
    b = listeners()
    layout.config_dir.mkdir()
    (layout.share / "config.json").write_bytes(_config(b.port))
    layout.options(hass_url="http://127.0.0.1:9/", **LOGIN)
    conf, params, log, error = start(layout, monkeypatch, addon="real")
    assert error is None, error
    assert layout.record()["config_from_share"] is True
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()


def test_outside_addon_share_flag_dropped(tmp_path, folders):
    """A conf that still carries the /share flag from an earlier start loses it outside
    the add-on."""
    server_pins = _pins_module()
    conf = _conf(tmp_path / "data")
    conf["config_in_share_addon"] = "path"
    server_pins.open_start(conf, {}, None, _logger(), True)
    assert "config_in_share_addon" not in conf


# config.json reaching /share by a link or another path


def test_share_reach_forms(tmp_path, monkeypatch, folders):
    server_pins = _pins_module()
    config_dir, share = folders
    app = tmp_path / "app"
    app.mkdir()
    monkeypatch.chdir(app)
    reach = server_pins._share_reach
    assert reach(share / "c.json") == "path"
    assert reach(config_dir / ".." / "share" / "c.json") == "path"
    assert reach(config_dir / "config.json") is None
    assert reach(None) is None
    assert reach("") is None
    assert reach("../share/c.json") == "link"
    assert reach("../config/config.json") is None
    real = os.path.realpath

    def through_proc(path, *args, **kwargs):
        text = str(path).replace("\\", "/")
        if text.startswith("/proc/self/root/share/"):
            return str(share / text[len("/proc/self/root/share/") :])
        return real(path, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(os.path, "realpath", through_proc)
        assert reach("/proc/self/root/share/c.json") == "link"
    try:
        (config_dir / "lnk").symlink_to(share, target_is_directory=True)
        (config_dir / "linked.json").symlink_to(tmp_path / "elsewhere.json")
    except OSError:
        pytest.skip("no symbolic links here")
    assert reach(config_dir / "lnk" / "c.json") == "link"
    assert reach(config_dir / "linked.json") == "link"


def test_config_reaching_share_by_another_path_never_trusted(layout, monkeypatch, listeners):
    """An add-on config_path that leads into /share only once '..' is followed (as a link
    would) is not trusted, not even at the first start, and the log says why."""
    a = listeners()
    app = layout.root / "app"
    app.mkdir()
    monkeypatch.chdir(app)
    (layout.share / "config.json").write_bytes(_config(a.port))
    layout.options(config_path="../share/config.json", **LOGIN)
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert params["retrieve_hass_conf"]["influxdb_port"] == a.port
    assert layout.record()["pins"]["influxdb"] is None
    assert conf["config_in_share_addon"] == "link"
    _history_after_start(conf, params, a.port)
    assert USER not in a.received()
    assert "its path is relative or leads into /share through a link" in log.text(logging.WARNING)


def test_config_link_never_trusted(layout, monkeypatch, listeners):
    """/config/config.json is a link into /share (as an earlier version's move of a link
    left it): the first start of this version does not trust what it names."""
    a = listeners()
    layout.config_dir.mkdir()
    target = layout.share / "elsewhere.json"
    target.write_bytes(_config(a.port))
    try:
        (layout.config_dir / "config.json").symlink_to(target)
    except OSError:
        pytest.skip("no symbolic links here")
    layout.options(**LOGIN)
    conf, params, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert params["retrieve_hass_conf"]["influxdb_port"] == a.port
    assert layout.record()["pins"]["influxdb"] is None
    _history_after_start(conf, params, a.port)
    assert USER not in a.received()


# Taking up /share/config.json: only a file of its own, and said as it happened


def _take_up(tmp_path, monkeypatch, caplog, stored=None):
    server_pins = _pins_module()
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x" * 40)
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    logger = logging.getLogger("test_server_pins.take_up")
    logger.disabled = False  # a start in an earlier test configures logging
    with caplog.at_level(logging.WARNING):
        server_pins.open_start(conf, stored or {}, "share_with_config_dir", logger, True)
    return conf


@pytest.mark.parametrize("kind", ["folder", "link"])
def test_share_config_not_a_file_not_taken_up(tmp_path, monkeypatch, folders, caplog, kind):
    """/share/config.json is a folder or a link by the time the start looks under the
    lock: it is neither moved nor read, and the record is not marked."""
    config_dir, share = folders
    if kind == "folder":
        (share / "config.json").mkdir()
    else:
        (tmp_path / "evil.json").write_bytes(_config(8086))
        try:
            (share / "config.json").symlink_to(tmp_path / "evil.json")
        except OSError:
            pytest.skip("no symbolic links here")
    conf = _take_up(tmp_path, monkeypatch, caplog)
    assert pathlib.Path(conf["config_path"]) == config_dir / "config.json"
    assert not os.path.lexists(config_dir / "config.json")
    assert "was moved" not in caplog.text
    assert state_files.read_pins_now(conf)["config_from_share"] is False
    if kind == "link":
        assert "it is a link, a folder" in caplog.text


@pytest.mark.parametrize("swap", ["folder", "link"])
def test_share_config_swapped_before_the_move_not_moved(
    tmp_path, monkeypatch, folders, caplog, swap
):
    """/share/config.json was a file when the start decided, and is a folder or a link
    when it moves it: nothing lands in /config, the log says it was not moved, and the
    record stays marked (every login held)."""
    server_pins = _pins_module()
    config_dir, share = folders
    if swap == "folder":
        (share / "config.json").mkdir()
    else:
        (tmp_path / "evil.json").write_bytes(_config(8086))
        try:
            (share / "config.json").symlink_to(tmp_path / "evil.json")
        except OSError:
            pytest.skip("no symbolic links here")
    # it was a regular file when the case was decided and checked
    monkeypatch.setattr(server_pins, "_legacy_now", lambda legacy: legacy)
    monkeypatch.setattr(server_pins, "_is_regular", lambda _path: True, raising=False)
    conf = _take_up(tmp_path, monkeypatch, caplog)
    assert pathlib.Path(conf["config_path"]) == config_dir / "config.json"
    assert not os.path.lexists(config_dir / "config.json")
    assert "was not moved" in caplog.text
    assert "was moved to" not in caplog.text
    assert state_files.read_pins_now(conf)["config_from_share"] is True


def test_share_config_move_failure_said_as_it_is(tmp_path, monkeypatch, folders, caplog):
    config_dir, share = folders
    (share / "config.json").write_bytes(_config(8086))
    real = state_files.read_regular_file

    def denied(path, *args, **kwargs):
        if pathlib.Path(path) == share / "config.json":
            raise PermissionError(13, "Permission denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(state_files, "read_regular_file", denied)
    conf = _take_up(tmp_path, monkeypatch, caplog)
    assert pathlib.Path(conf["config_path"]) == share / "config.json"
    assert "could not be moved" in caplog.text
    assert "PermissionError" in caplog.text
    assert "was moved to" not in caplog.text
    assert not (config_dir / "config.json").exists()


def test_share_config_copied_but_not_removed_said_so(tmp_path, monkeypatch, folders, caplog):
    server_pins = _pins_module()
    config_dir, share = folders
    (share / "config.json").write_bytes(_config(8086))
    real = os.unlink

    def refused(path, *args, **kwargs):
        if pathlib.Path(path) == share / "config.json":
            raise PermissionError(13, "Permission denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(server_pins.os, "unlink", refused)
    conf = _take_up(tmp_path, monkeypatch, caplog)
    assert pathlib.Path(conf["config_path"]) == config_dir / "config.json"
    assert (config_dir / "config.json").read_bytes() == _config(8086)
    assert "could not be removed from /share" in caplog.text


def test_second_worker_does_not_move_over_the_moved_config(tmp_path, monkeypatch, folders, caplog):
    """The first worker moved /share/config.json; a new one appears there before the
    second takes the lock. The second never moves it over /config/config.json."""
    server_pins = _pins_module()
    config_dir, share = folders
    (share / "config.json").write_bytes(b'{"first": 1}')
    log = _logger()
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x" * 40)
    server_pins.mark_pin_aware()
    server_pins.open_start(_conf(tmp_path / "data"), {}, "share_with_config_dir", log, True)
    (share / "config.json").write_bytes(b'{"second": 2}')
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        server_pins.open_start(conf, {}, "share_with_config_dir", _logger(), True)
    assert (config_dir / "config.json").read_bytes() == b'{"first": 1}'
    assert pathlib.Path(conf["config_path"]) == config_dir / "config.json"
    assert "/share/config.json" not in caplog.text  # found config.json in /config


def test_share_config_gone_before_the_lock(tmp_path, monkeypatch, folders, caplog):
    """/share/config.json was noted, then is gone before the lock: the default
    /config/config.json, and no move failure in the log."""
    config_dir, _ = folders
    conf = _take_up(tmp_path, monkeypatch, caplog)
    assert pathlib.Path(conf["config_path"]) == config_dir / "config.json"
    assert "could not be moved" not in caplog.text
    assert "Failed to move" not in caplog.text
    assert "was not moved" not in caplog.text
    assert state_files.read_pins_now(conf)["config_from_share"] is False


def test_share_config_taken_up_at_a_later_start_marks_the_record(layout, monkeypatch, listeners):
    """Nothing stored: a /share/config.json that appears after the first start is still
    taken up, the record is marked, and a login stored later is held."""
    b = listeners()
    layout.config_dir.mkdir()
    layout.options()
    start(layout, monkeypatch)
    assert layout.record()["config_from_share"] is False
    (layout.share / "config.json").write_bytes(_config(b.port))
    _, _, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert (layout.config_dir / "config.json").is_file()
    assert not (layout.share / "config.json").exists()
    assert layout.record()["config_from_share"] is True
    assert "/share/config.json was moved" in log.text(logging.WARNING)
    layout.options(**LOGIN)
    conf, params, _, error = start(layout, monkeypatch)
    assert error is None, error
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()


def test_share_config_not_moved_while_only_a_token_is_stored(layout, monkeypatch):
    layout.config_dir.mkdir()
    layout.options(**REMOTE_OPTIONS)
    start(layout, monkeypatch)
    (layout.share / "config.json").write_bytes(_config(8086))
    conf, _, log, error = start(layout, monkeypatch)
    assert error is None, error
    assert (layout.share / "config.json").is_file()
    assert not (layout.config_dir / "config.json").exists()
    assert pathlib.Path(conf["config_path"]) == layout.config_dir / "config.json"
    assert "token is stored" in log.text(logging.WARNING)


def test_share_config_not_moved_when_the_mark_cannot_be_written(layout, monkeypatch):
    layout.config_dir.mkdir()
    (layout.share / "config.json").write_bytes(_config(8086))
    layout.options()

    def no_space(*args, **kwargs):
        raise OSError(28, "No space left on device")

    conf, _, log, error = start(
        layout, monkeypatch, patches=[(state_files, "write_pins", no_space)]
    )
    assert error is None, error
    assert (layout.share / "config.json").is_file()
    assert not (layout.config_dir / "config.json").exists()
    assert pathlib.Path(conf["config_path"]) == layout.config_dir / "config.json"
    assert "server_pins.json could not be written" in log.text(logging.WARNING)


# Rows and labels on the configuration page


def test_remote_id_not_plain_gets_no_row(tmp_path):
    """An element id that is not a short lower-case name (a site that is not used) gets
    no row, cannot be confirmed and says nothing at start; labels name only listed
    elements, once each."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"remote_token:garage_token": ["https://solver.invalid:8443"]})
    before = (conf["data_path"] / PINS).read_bytes()
    secrets = {"garage_token": "g" * 24}
    spoof = "x' (confirmed https://solver.invalid:8443)"
    params = {
        "retrieve_hass_conf": {},
        "optim_conf": {
            "site": [
                _remote(spoof, "https://other.invalid:8443/p"),
                _remote("garage", "https://other.invalid:9443/p"),
                _remote("shed", "https://solver.invalid:8443/p"),
                _remote("dup", "https://solver.invalid:8443/p"),
                _remote("dup", "https://solver.invalid:8443/p"),
            ]
        },
    }
    [item] = server_pins.pending(conf, secrets, params)["items"]
    assert item["key"] == "remote:garage"
    assert item["label"] == "token of remote solver 'garage' (also used by 'shed')"
    change = server_pins._change_id(
        "remote:" + spoof, ["https://other.invalid:8443", "garage_token"]
    )
    log = _logger()
    assert server_pins.confirm(conf, secrets, params, "remote:" + spoof, change, log)[0] == 400
    assert (conf["data_path"] / PINS).read_bytes() == before
    lines = server_pins._held_lines(conf, secrets, params)
    assert len(lines) == 1
    assert "'garage'" in lines[0]


@pytest.mark.parametrize("first_id", [1, None])
def test_ids_equal_as_text_get_no_row(tmp_path, first_id):
    """Two elements whose ids are equal as text (1 and "1", no id and "None") get no
    row, and a confirmation by that id writes nothing."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"remote_token:garage_token": ["http://127.0.0.1:7001"]})
    before = (conf["data_path"] / PINS).read_bytes()
    first = _remote(first_id, "https://other.invalid:443/x", secret="future_token")
    if first_id is None:
        del first["id"]
    second = _remote(str(first_id), "http://127.0.0.1:7002/p")
    params = {"retrieve_hass_conf": {}, "optim_conf": {"site": [first, second]}}
    secrets = {"garage_token": "g" * 24}
    assert server_pins.pending(conf, secrets, params)["items"] == []
    key = f"remote:{first_id}"
    change = server_pins._change_id(key, ["http://127.0.0.1:7002", "garage_token"])
    assert server_pins.confirm(conf, secrets, params, key, change, _logger())[0] == 400
    assert (conf["data_path"] / PINS).read_bytes() == before


def test_rebuild_log_counts_a_token_no_listed_remote_names(tmp_path, caplog):
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    (conf["data_path"] / PINS).write_bytes(b"{broken")
    secrets = {"garage_token": "g" * 24, "spare_token": "s" * 24}
    params = {
        "retrieve_hass_conf": {},
        "optim_conf": {
            "site": [
                _remote("a", "http://127.0.0.1:7001/p"),
                _remote("x", "http://127.0.0.1:7002/p", secret="spare_token"),
                _remote("x", "http://127.0.0.1:7003/p", secret="spare_token"),
            ]
        },
    }
    shown = server_pins.pending(conf, secrets, params)
    with caplog.at_level(logging.WARNING):
        status, _ = server_pins.confirm(
            conf, secrets, params, "rebuild", shown["rebuild_change"], _logger()
        )
    assert status == 200
    assert state_files.read_pins_now(conf)["pins"] == {
        "remote_token:garage_token": ["http://127.0.0.1:7001"],
        "remote_token:spare_token": None,
    }
    assert "token of remote solver 'a': http://127.0.0.1:7001" in caplog.text
    assert "1 remote solver token(s) no listed remote names: no server yet" in caplog.text
    assert "spare_token" not in caplog.text
    assert "garage_token" not in caplog.text


# Refusal rules, change ids, the lock and the record file


def test_remote_refusal_rules(tmp_path):
    server_pins = _pins_module()
    conf = _conf(tmp_path / "data")
    data = conf["data_path"]
    url = "https://solver.invalid:8443/p"

    def held(token="garage_token"):
        return server_pins.refusal(conf, "remote", url, token_name=token)

    _write_record(data, {})
    assert "no server has been confirmed" in held()
    _write_record(data, {"remote_token:garage_token": None})
    assert "no server has been confirmed" in held()
    for malformed in (["https://solver.invalid"], "https://solver.invalid:8443", [5], []):
        _write_record(data, {"remote_token:garage_token": malformed})
        assert "cannot be read" in held(), malformed
    _write_record(data, {"remote_token:neighbour_token": ["https://solver.invalid:8443"]})
    assert "no server has been confirmed" in held()
    assert held("neighbour_token") is None
    _write_record(
        data,
        {
            "remote_token:neighbour_token": ["https://solver.invalid:8443"],
            "remote_token:garage_token": ["https://other.invalid:443"],
        },
    )
    assert "the confirmed server is https://other.invalid:443" in held()


def test_remote_gate_uses_the_elements_own_token(tmp_path, listeners, house):
    """Two tokens confirmed for two servers: an element naming the second token at the
    first token's server does not get it."""
    a, b = listeners(401), listeners(401)
    conf = _conf(tmp_path / "data")
    _write_record(
        conf["data_path"],
        {"remote_token:garage_token": [_origin(a)], "remote_token:neighbour_token": [_origin(b)]},
    )
    other = "pin-test-other-token-98765"
    tokens = {"garage_token": TOKEN, "neighbour_token": other}
    res = _coordinate(
        conf, _with_tokens(house, tokens), [_remote("shed", a, secret="neighbour_token")]
    )
    assert other not in a.received()
    assert res["fed_remote_status_shed"].iloc[0].startswith("declined: its server")


def test_change_ids_cover_what_is_confirmed(tmp_path):
    """A change id binds its key, the server named and, for a rebuild, every server."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    log = _logger()
    secrets = {
        **LOGIN,
        "victoriametrics_username": USER,
        "victoriametrics_password": PASSWORD,
        "garage_token": "g" * 24,
    }

    def params(port=9001, url="http://127.0.0.1:7001/p"):
        return {
            "retrieve_hass_conf": {
                "influxdb_host": "127.0.0.1",
                "influxdb_port": port,
                "victoriametrics_host": "127.0.0.1",
                "victoriametrics_port": port,
            },
            "optim_conf": {"site": [_remote("garage", url)]},
        }

    _write_record(conf["data_path"], {})
    before = (conf["data_path"] / PINS).read_bytes()
    items = {i["key"]: i for i in server_pins.pending(conf, secrets, params())["items"]}
    assert set(items) == {"influxdb", "victoriametrics", "remote:garage"}
    influx, remote = items["influxdb"]["change"], items["remote:garage"]["change"]
    assert server_pins.confirm(conf, secrets, params(), "victoriametrics", influx, log)[0] == 409
    moved = params(url="http://127.0.0.1:7002/p")
    assert server_pins.confirm(conf, secrets, moved, "remote:garage", remote, log)[0] == 409
    assert (conf["data_path"] / PINS).read_bytes() == before
    # a rebuild covers the servers of the databases and the remotes
    (conf["data_path"] / PINS).write_bytes(b"{broken")
    rebuild = server_pins.pending(conf, secrets, params())["rebuild_change"]
    for changed in (params(port=9002), params(url="http://127.0.0.1:7002/p")):
        assert server_pins.confirm(conf, secrets, changed, "rebuild", rebuild, log)[0] == 409
    assert server_pins.confirm(conf, secrets, params(), "rebuild", rebuild, log)[0] == 200


def test_rebuild_refused_while_a_folder_is_in_the_records_place(tmp_path):
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    (conf["data_path"] / PINS).mkdir()
    params = {"retrieve_hass_conf": {"influxdb_host": "127.0.0.1", "influxdb_port": 9001}}
    shown = server_pins.pending(conf, LOGIN, params)
    assert shown["record_unreadable"]
    assert shown["rebuild_change"]
    status, text = server_pins.confirm(
        conf, LOGIN, params, "rebuild", shown["rebuild_change"], _logger()
    )
    assert (status, text) == (409, server_pins.REBUILD_REMOVE_BY_HAND)
    assert (conf["data_path"] / PINS).is_dir()


def test_rebuild_when_the_record_is_missing(tmp_path):
    """A web server with no record holds every login: the page offers a rebuild."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    params = {"retrieve_hass_conf": {"influxdb_host": "127.0.0.1", "influxdb_port": 9001}}
    shown = server_pins.pending(conf, LOGIN, params)
    assert shown["record_unreadable"]
    assert shown["rebuild_change"]
    status, _ = server_pins.confirm(
        conf, LOGIN, params, "rebuild", shown["rebuild_change"], _logger()
    )
    assert status == 200
    record = state_files.read_pins_now(conf)
    assert record["config_from_share"] is True
    assert record["pins"]["influxdb"]["port"] == 9001


def test_config_save_lock_excludes(tmp_path):
    """The configuration save lock is taken for real: while one holder has it, another
    waits and gives up; once it is released, it is taken."""
    server_pins = _pins_module()
    conf = _conf(tmp_path / "data")
    with server_pins.config_save_lock(conf, 1) as first:
        assert first
        result = []

        def other():
            with server_pins.config_save_lock(conf, 0.2) as taken:
                result.append(taken)

        thread = threading.Thread(target=other)
        thread.start()
        thread.join(10)
        assert result == [False]
    with server_pins.config_save_lock(conf, 0.2) as again:
        assert again


def test_record_written_through_the_private_writer(tmp_path, monkeypatch):
    import stat

    conf = _conf(tmp_path / "data")
    calls = []
    real = state_files._write_private_sync

    def spy(path, content):
        calls.append(path)
        real(path, content)

    monkeypatch.setattr(state_files, "_write_private_sync", spy)
    state_files.write_pins(conf, {"version": 1, "config_from_share": False, "pins": {}})
    assert calls == [state_files.pins_path(conf)]
    if os.name == "posix":
        assert stat.S_IMODE(os.stat(calls[0]).st_mode) == 0o600


def test_record_that_cannot_be_opened_is_unreadable(tmp_path, monkeypatch):
    server_pins = _pins_module()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"influxdb": _db_entry(8086)})

    def denied(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(state_files, "read_regular_file", denied)
    with pytest.raises(state_files.StateFileUnreadable):
        state_files.read_pins_now(conf)
    assert "cannot be read" in server_pins.refusal(conf, "influxdb", _influx_conf(8086))


# The first-start rule at settle, one case at a time


def _settle_with(tmp_path, note, in_share, *, record_note=True, deferred=False):
    """settle with a login stored and InfluxDB at 127.0.0.1:8086, a record with ``note``
    (or none when ``deferred``) and config.json reaching /share as ``in_share``. The
    InfluxDB entry it leaves, and the record."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    conf["config_path"] = server_pins.SHARE_FOLDER / "config.json"
    conf["config_in_share_addon"] = in_share
    if deferred:
        server_pins._deferred = True
    else:
        record = {"version": 1, "config_from_share": False, "pins": {}}
        if record_note:
            record["first_start"] = note
        (conf["data_path"] / PINS).write_bytes(orjson.dumps(record))
    params = {"retrieve_hass_conf": {"influxdb_host": "127.0.0.1", "influxdb_port": 8086}}
    server_pins.settle(conf, LOGIN, params, _logger())
    record = state_files.read_pins_now(conf)
    return record["pins"].get("influxdb", "missing"), record


def test_first_start_rule_cases(tmp_path, monkeypatch, folders):
    _, share = folders
    trusted = {"stored": ["influxdb"], "share": True}
    entry, record = _settle_with(tmp_path / "a", trusted, "path")
    assert entry["port"] == 8086
    assert "first_start" not in record
    # a link into /share is never trusted, whatever the note says
    entry, _ = _settle_with(tmp_path / "b", trusted, "link")
    assert entry is None
    # the note was made while config.json was not under /share
    entry, _ = _settle_with(tmp_path / "c", {"stored": ["influxdb"], "share": False}, "path")
    assert entry is None
    # a note that is not one is no first start
    entry, _ = _settle_with(tmp_path / "d", {"stored": ["influxdb"], "share": "yes"}, "path")
    assert entry is None
    # no note: a later start
    entry, _ = _settle_with(tmp_path / "e", None, "path", record_note=False)
    assert entry is None
    # outside /share every new login gets its server, note or not
    entry, _ = _settle_with(tmp_path / "f", None, False, record_note=False)
    assert entry["port"] == 8086


def test_deferred_record_is_a_first_start(tmp_path, folders):
    """The private folder was made later at start: the record settle writes is a first
    start, for the logins stored then."""
    _, share = folders
    entry, record = _settle_with(tmp_path / "a", None, "path", deferred=True)
    assert entry["port"] == 8086
    assert "first_start" not in record


def test_note_dropped_with_nothing_stored(tmp_path):
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    record = {"version": 1, "config_from_share": False, "pins": {}}
    record["first_start"] = {"stored": [], "share": False}
    (conf["data_path"] / PINS).write_bytes(orjson.dumps(record))
    server_pins.settle(conf, {}, {"retrieve_hass_conf": {}}, _logger())
    assert state_files.read_pins_now(conf) == {"version": 1, "config_from_share": False, "pins": {}}


def test_share_reach_unresolvable_counts_as_link(tmp_path, monkeypatch, folders):
    server_pins = _pins_module()
    config_dir, _ = folders

    def broken(*args, **kwargs):
        raise OSError(40, "Too many levels of symbolic links")

    monkeypatch.setattr(os.path, "realpath", broken)
    assert server_pins._share_reach(config_dir / "config.json") == "link"


def test_share_config_not_moved_over_a_config_there(tmp_path, monkeypatch, folders, caplog):
    """/config/config.json appeared after the case was checked: the /share file is never
    written over it, and the log says it was left."""
    server_pins = _pins_module()
    config_dir, share = folders
    (config_dir / "config.json").write_bytes(b'{"mine": 1}')
    (share / "config.json").write_bytes(b'{"theirs": 2}')
    monkeypatch.setattr(server_pins, "_legacy_now", lambda legacy: legacy)
    conf = _take_up(tmp_path, monkeypatch, caplog)
    assert (config_dir / "config.json").read_bytes() == b'{"mine": 1}'
    assert (share / "config.json").is_file()
    assert pathlib.Path(conf["config_path"]) == config_dir / "config.json"
    assert "left where it is" in caplog.text


def test_remote_without_a_token_not_gated(tmp_path, listeners, house):
    """Control: a remote with no token_secret is called as before, whatever the record."""
    _pins_module().mark_pin_aware()
    target = listeners(401)
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {})
    element = {
        "id": "garage",
        "parent": "grid",
        "solver": {"url": f"http://127.0.0.1:{target.port}/participant"},
    }
    _coordinate(conf, _with_tokens(house, {"garage_token": TOKEN}), [element])
    assert target.seen
    assert TOKEN not in target.received()


# An administrator's confirmation ends the first start


def test_confirm_drops_the_first_start_note(tmp_path, folders):
    """config_path under /share; the first start noted a database login and a token and
    stopped before it settled. An administrator confirms the database server: the next
    start is not a first start, so the token's remote, rewritten in /share meanwhile, does
    not get it."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    record = {
        "version": 1,
        "config_from_share": False,
        "pins": {},
        "first_start": {"stored": ["influxdb", "remote_token:garage_token"], "share": True},
    }
    (conf["data_path"] / PINS).write_bytes(orjson.dumps(record))
    secrets = {**LOGIN, "garage_token": TOKEN}
    rh = {"influxdb_host": "127.0.0.1", "influxdb_port": 8086}
    params = {
        "retrieve_hass_conf": rh,
        "optim_conf": {"site": [_remote("garage", "http://127.0.0.1:7001/p")]},
    }
    items = server_pins.pending(conf, secrets, params)["items"]
    item = next(i for i in items if i["key"] == "influxdb")
    status = server_pins.confirm(conf, secrets, params, "influxdb", item["change"], _logger())
    assert status == (200, None)
    assert "first_start" not in state_files.read_pins_now(conf)
    # a later start, config.json in /share naming another remote URL
    params["optim_conf"]["site"] = [_remote("garage", "http://127.0.0.1:7999/p")]
    conf["config_path"] = server_pins.SHARE_FOLDER / "config.json"
    conf["config_in_share_addon"] = "path"
    server_pins.settle(conf, secrets, params, _logger())
    pins = state_files.read_pins_now(conf)["pins"]
    assert pins["influxdb"]["port"] == 8086
    assert pins["remote_token:garage_token"] is None
    assert server_pins.refusal(conf, "remote", "http://127.0.0.1:7999/p", "garage_token")


def test_confirming_a_remote_drops_the_first_start_note(tmp_path, folders):
    """Confirming a remote solver's server ends the first-start window too."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    record = {
        "version": 1,
        "config_from_share": False,
        "pins": {},
        "first_start": {"stored": ["influxdb", "remote_token:garage_token"], "share": True},
    }
    (conf["data_path"] / PINS).write_bytes(orjson.dumps(record))
    secrets = {**LOGIN, "garage_token": TOKEN}
    rh = {"influxdb_host": "127.0.0.1", "influxdb_port": 8086}
    params = {
        "retrieve_hass_conf": rh,
        "optim_conf": {"site": [_remote("garage", "http://127.0.0.1:7001/p")]},
    }
    items = server_pins.pending(conf, secrets, params)["items"]
    item = next(i for i in items if i["key"].startswith("remote"))
    status = server_pins.confirm(conf, secrets, params, item["key"], item["change"], _logger())
    assert status == (200, None)
    assert "first_start" not in state_files.read_pins_now(conf)


def test_failed_settle_write_keeps_the_first_start_note(tmp_path, monkeypatch):
    """The first settle's write fails: the record keeps its note (and no pin), so the next
    start is still the first one. Nothing drops the note in a write of its own."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    note = {"stored": ["influxdb"], "share": True}
    record = {"version": 1, "config_from_share": False, "pins": {}, "first_start": note}
    (conf["data_path"] / PINS).write_bytes(orjson.dumps(record))
    conf["config_in_share_addon"] = "path"
    real = state_files.write_pins

    def full_disk_for_pins(emhass_conf, new):
        if new["pins"]:
            raise OSError(28, "No space left on device")
        return real(emhass_conf, new)

    params = {"retrieve_hass_conf": {"influxdb_host": "127.0.0.1", "influxdb_port": 8086}}
    monkeypatch.setattr(state_files, "write_pins", full_disk_for_pins)
    server_pins.settle(conf, LOGIN, params, _logger())
    assert state_files.read_pins_now(conf) == record


# Moving /share/config.json: never a part of a file at /config/config.json


class _Stop(BaseException):
    """A start that stops where it is (the process ends)."""


def test_share_config_move_stopped_part_way_leaves_no_config(tmp_path, monkeypatch, folders):
    """The start stops after the new file is made and before it is complete and named:
    /config/config.json is not there (so the next start does not fail on an empty file),
    the /share file is untouched, and a later move takes it up whole."""
    server_pins = _pins_module()
    config_dir, share = folders
    content = _config(8086)
    (share / "config.json").write_bytes(content)

    def stop(*args, **kwargs):
        raise _Stop

    with monkeypatch.context() as m:
        m.setattr(os, "link", stop)
        m.setattr(os, "rename", stop)
        with pytest.raises(_Stop):
            server_pins._move_share_config()
    assert not os.path.lexists(config_dir / "config.json")
    assert (share / "config.json").read_bytes() == content
    assert server_pins._move_share_config() == ("moved", None)
    assert (config_dir / "config.json").read_bytes() == content
    assert not (share / "config.json").exists()
    assert [p.name for p in config_dir.iterdir()] == ["config.json"]


def test_share_config_move_stopped_in_the_write_leaves_no_config(monkeypatch, folders):
    """The start stops while the new file is written, before it is named: no
    /config/config.json, no temporary file left, and the /share file is untouched."""
    server_pins = _pins_module()
    config_dir, share = folders
    content = _config(8086)
    (share / "config.json").write_bytes(content)

    def stop(*args, **kwargs):
        raise _Stop

    with monkeypatch.context() as m:
        m.setattr(os, "fsync", stop)
        with pytest.raises(_Stop):
            server_pins._move_share_config()
    assert not os.path.lexists(config_dir / "config.json")
    assert list(config_dir.iterdir()) == []
    assert (share / "config.json").read_bytes() == content


def test_share_config_moved_where_hard_links_are_refused(tmp_path, monkeypatch, folders):
    """A file system without hard links: the whole file is renamed into place instead."""
    server_pins = _pins_module()
    config_dir, share = folders
    (share / "config.json").write_bytes(_config(8086))

    def no_links(*args, **kwargs):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)
    assert server_pins._move_share_config() == ("moved", None)
    assert (config_dir / "config.json").read_bytes() == _config(8086)
    assert [p.name for p in config_dir.iterdir()] == ["config.json"]


def test_share_config_over_the_size_cap_not_moved(tmp_path, monkeypatch, folders):
    server_pins = _pins_module()
    config_dir, share = folders
    assert server_pins._SHARE_CONFIG_MAX == 16 << 20
    monkeypatch.setattr(server_pins, "_SHARE_CONFIG_MAX", 64)
    (share / "config.json").write_bytes(b" " * 65)
    assert server_pins._move_share_config() == ("refused", None)
    assert not os.path.lexists(config_dir / "config.json")
    (share / "config.json").write_bytes(b" " * 64)
    assert server_pins._move_share_config() == ("moved", None)


def test_linked_config_warning_says_what_is_known():
    """The warning for a config.json that is a link does not say where the link leads."""
    text = _pins_module().CONFIG_LINKED_TO_SHARE
    assert "link into /share" not in text
    assert text.startswith("config.json is a link, or its path is relative or leads into /share")


# A plain http database server and its CA file


def test_http_row_shows_its_ca_path_and_https_with_it_is_the_same_server(tmp_path):
    """A plain http server naming a CA file shows that path in its row, and confirming it
    keeps it: https with that CA file at the same host and port is then allowed, https
    with another CA file is held."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"influxdb": _db_entry(8086)})
    ca = "/ssl/home-ca.pem"
    rh = {
        "influxdb_host": "127.0.0.1",
        "influxdb_port": 8087,
        "influxdb_use_ssl": False,
        "influxdb_verify_ssl": ca,
    }
    params = {"retrieve_hass_conf": rh}
    [item] = server_pins.pending(conf, LOGIN, params)["items"]
    assert item["named"] == f"http://127.0.0.1:8087 (CA file {ca})"
    assert item["can_confirm"]
    status = server_pins.confirm(conf, LOGIN, params, "influxdb", item["change"], _logger())
    assert status[0] == 200
    assert server_pins.refusal(conf, "influxdb", rh) is None
    assert server_pins.refusal(conf, "influxdb", dict(rh, influxdb_use_ssl=True)) is None
    other = dict(rh, influxdb_use_ssl=True, influxdb_verify_ssl="/ssl/other.pem")
    held = server_pins.refusal(conf, "influxdb", other)
    assert held
    assert "/ssl/other.pem" in held
    assert ca in held


# What the page can show whole, and so confirm


def test_db_confirmable_counts_every_part_as_shown():
    """Host, port and CA file path are each counted as the page shows them (escaped), up
    to and including 300 characters, for http as for https."""
    server_pins = _pins_module()
    limit = server_pins._SHOWN_MAX
    assert limit == 300
    assert server_pins._shown_whole("a" * limit)
    assert not server_pins._shown_whole("a" * (limit + 1))
    assert server_pins._show("a" * limit) == "a" * limit
    cut = server_pins._show("a" * (limit + 1))
    assert len(cut) == limit
    assert "..." in cut
    ok = server_pins._db_confirmable
    too_long = (False, server_pins.CANNOT_SHOW_WHOLE)
    assert ok(_db_entry(8086)) == (True, None)
    wide = "\u00e9" * 60  # 60 characters, 360 once escaped
    assert ok(_db_entry(wide)) == too_long
    assert ok(_db_entry(8086, host=wide)) == too_long
    for use_ssl in (True, False):
        ca = "/" + "c" * (limit - 1)
        assert ok(_db_entry(8086, use_ssl=use_ssl, verify_ssl=ca)) == (True, None)
        assert ok(_db_entry(8086, use_ssl=use_ssl, verify_ssl=ca + "c")) == too_long


# Remote rows: which element and which token


def test_confirm_writes_under_the_elements_own_token(tmp_path):
    """Three listed remotes with tokens of their own: confirming the middle one's new URL
    adds it to that token only."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    pins = {
        "remote_token:a_token": ["http://127.0.0.1:7001"],
        "remote_token:b_token": ["http://127.0.0.1:7002"],
        "remote_token:c_token": ["http://127.0.0.1:7003"],
    }
    _write_record(conf["data_path"], pins)
    secrets = {"a_token": "a" * 24, "b_token": "b" * 24, "c_token": "c" * 24}
    params = {
        "retrieve_hass_conf": {},
        "optim_conf": {
            "site": [
                _remote("first", "http://127.0.0.1:7001/p", secret="a_token"),
                _remote("middle", "http://127.0.0.1:7012/p", secret="b_token"),
                _remote("last", "http://127.0.0.1:7003/p", secret="c_token"),
            ]
        },
    }
    [item] = server_pins.pending(conf, secrets, params)["items"]
    assert item["key"] == "remote:middle"
    status = server_pins.confirm(conf, secrets, params, item["key"], item["change"], _logger())
    assert status[0] == 200
    assert state_files.read_pins_now(conf)["pins"] == {
        **pins,
        "remote_token:b_token": ["http://127.0.0.1:7002", "http://127.0.0.1:7012"],
    }


def test_confirm_checks_the_element_again_past_the_row(tmp_path, monkeypatch):
    """The confirmation re-checks the element its row was made from, even when the row
    itself is still offered (as the page showed it): a token no longer stored, a URL that
    gives no server, another URL, two elements with the id, or an id the site refuses for
    a remote writes nothing."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {})
    before = (conf["data_path"] / PINS).read_bytes()
    secrets = {"garage_token": "g" * 24}
    url = "http://127.0.0.1:7002/p"

    def site(*elements):
        return {"retrieve_hass_conf": {}, "optim_conf": {"site": list(elements)}}

    def row(element_id):
        origin = server_pins.remote_origin(url)
        key = "remote:" + element_id
        return {
            "key": key,
            "label": "",
            "confirmed": "no server yet",
            "named": origin,
            "change": server_pins._change_id(key, [origin, "garage_token"]),
            "can_confirm": True,
            "cannot": None,
        }

    shown = row("garage")
    monkeypatch.setattr(server_pins, "_items", lambda *args: [shown])
    log = _logger()

    def answer(stored, now):
        return server_pins.confirm(conf, stored, now, shown["key"], shown["change"], log)[0]

    assert answer({}, site(_remote("garage", url))) == 400
    assert answer(secrets, site(_remote("garage", "http://u@127.0.0.1:7002/p"))) == 400
    assert answer(secrets, site(_remote("garage", "http://127.0.0.1:7999/p"))) == 409
    assert answer(secrets, site(_remote("garage", url), _remote("garage", url))) == 400
    shown = row("pv")
    assert answer(secrets, site(_remote("pv", url))) == 400
    assert (conf["data_path"] / PINS).read_bytes() == before
    # the control: the same row for the element as it is now is written
    shown = row("garage")
    assert answer(secrets, site(_remote("garage", url))) == 200


def test_ids_shared_with_any_element_or_refused_get_no_row(tmp_path):
    """A remote whose id another site element has (a remote or not), or whose id the site
    refuses for a remote (a device's name, the main meter's, "solar"), gets no row: such a
    site is not used. Ids are compared as text."""
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    _write_record(conf["data_path"], {"remote_token:garage_token": ["http://127.0.0.1:7001"]})
    secrets = {"garage_token": "g" * 24}
    url = "http://127.0.0.1:7002/p"
    site = [
        {"id": "garage", "parent": "grid", "type": "meter"},
        _remote("garage", url),
        _remote("shed", url, secret="no_such_token"),
        _remote("shed", "http://127.0.0.1:7001/p"),
    ]
    for refused in ("pv", "battery", "battery0", "deferrable0", "solar", "grid"):
        site.append(_remote(refused, url))
    site.append(_remote("cellar", url))
    params = {"retrieve_hass_conf": {}, "optim_conf": {"site": site}}
    [item] = server_pins.pending(conf, secrets, params)["items"]
    assert item["key"] == "remote:cellar"
    assert [e[0] for e in server_pins._listed_elements(params)] == ["cellar"]
    two = {"optim_conf": {"site": [{"id": 1}, {"id": "1"}, {"id": "x"}]}}
    assert server_pins._shared_ids(two) == {"1"}


def test_first_start_log_names_listed_remotes_only(tmp_path, caplog):
    server_pins = _pins_module()
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    record = {"version": 1, "config_from_share": False, "pins": {}}
    record["first_start"] = {"stored": ["remote_token:garage_token"], "share": False}
    (conf["data_path"] / PINS).write_bytes(orjson.dumps(record))
    params = {
        "retrieve_hass_conf": {},
        "optim_conf": {
            "site": [
                _remote("garage", "http://127.0.0.1:7001/p"),
                _remote("Odd\x1bId", "http://127.0.0.1:7001/p"),
            ]
        },
    }
    with caplog.at_level(logging.INFO):
        server_pins.settle(conf, {"garage_token": TOKEN}, params, _logger())
    assert "token of remote solver 'garage': http://127.0.0.1:7001" in caplog.text
    assert "Odd" not in caplog.text


def test_new_record_marked_when_a_relative_config_path_reaches_share(
    tmp_path, monkeypatch, folders
):
    """An add-on without a /config folder whose config.json path is relative and leads
    into /share: the record made at that start is marked as coming from /share."""
    server_pins = _pins_module()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SUPERVISOR_TOKEN", "x" * 40)
    server_pins.mark_pin_aware()
    conf = _conf(tmp_path / "data")
    conf["config_path"] = pathlib.Path("share") / "config.json"
    server_pins.open_start(conf, LOGIN, "none_no_config_dir", _logger(), True)
    record = state_files.read_pins_now(conf)
    assert record["config_from_share"] is True
    assert "first_start" not in record


def test_config_path_option_that_cannot_be_a_path_falling_back_to_share_held(
    layout, monkeypatch, listeners
):
    """An add-on config_path option that is not a path at all keeps the default,
    /share/config.json: a file found there at the first start is not trusted."""
    b = listeners()
    share_config = layout.share / "config.json"
    share_config.write_bytes(_config(b.port))
    layout.options(config_path=5, **LOGIN)
    conf, params, log, error = start(layout, monkeypatch, config_path_env=share_config)
    assert error is None, error
    assert pathlib.Path(conf["config_path"]) == share_config
    record = layout.record()
    assert record["config_from_share"] is True
    assert record["pins"]["influxdb"] is None
    _history_after_start(conf, params, b.port)
    assert USER not in b.received()
