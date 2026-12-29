"""The data folder is data, not code: no pickle EMHASS did not write is loaded from it.

EMHASS used to unpickle params.pkl, injection_dict.pkl, model files and the weather
cache from the data folder on ordinary requests, and the add-on can move that folder
to /share, where other add-ons can write. params.pkl also held the Home Assistant
token in clear. Now the params and the results page are JSON in the private folder
(mode 0600), and a pickle in a data folder other than the private folder is only
loaded with this EMHASS's tag (state_files).

The foreign files here hold a harmless marker: unpickling one calls _record_marker,
which only appends to a list in this module.
"""

import asyncio
import hashlib
import logging
import os
import pathlib
import pickle
import stat
import types
from unittest.mock import AsyncMock, MagicMock, patch

import meteorjson as orjson
import pandas as pd
import pytest

from emhass import utils

TEST_ROOT = pathlib.Path(__file__).resolve().parents[1]
logger = logging.getLogger("data_folder_test")

MARKER_CALLS: list[str] = []


def _record_marker(tag):
    MARKER_CALLS.append(tag)
    return tag


class _Foreign:
    """Unpickles by calling _record_marker."""

    def __init__(self, tag):
        self.tag = tag

    def __reduce__(self):
        return (_record_marker, (self.tag,))


def _foreign(tag: str) -> bytes:
    return pickle.dumps(_Foreign(tag))


@pytest.fixture(autouse=True)
def _no_marker():
    MARKER_CALLS.clear()
    yield
    MARKER_CALLS.clear()


def _shared_conf(tmp_path) -> dict:
    """A data folder apart from the private folder, as with data_path /share in the add-on."""
    data = tmp_path / "share"
    private = tmp_path / "private"
    data.mkdir(parents=True)
    private.mkdir(parents=True)
    return {"data_path": data, "private_path": private}


# The web server


@pytest.fixture
def web(tmp_path, monkeypatch):
    """The real app on scratch paths, with the action log file as _configure_logging
    sets it up, so the shared file exists as in production."""
    from emhass import web_server

    data = tmp_path / "data"
    data.mkdir()
    conf = {
        "data_path": data,
        "config_path": tmp_path / "config.json",
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "associations_path": TEST_ROOT / "src/emhass/data/associations.csv",
        "legacy_config_path": tmp_path / "legacy_missing.yaml",
        "root_path": TEST_ROOT / "src/emhass/",
    }
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    handler = logging.FileHandler(str(data / web_server.action_log_str))
    handler.setFormatter(logging.Formatter("%(levelname)s - %(name)s - %(message)s"))
    handler.addFilter(web_server._not_from_a_dry_run)
    saved_level = web_server.app.logger.level
    web_server.app.logger.addHandler(handler)
    web_server.app.logger.setLevel(logging.INFO)
    try:
        yield types.SimpleNamespace(
            ws=web_server,
            conf=conf,
            data=data,
            client=web_server.app.test_client(),
            log=lambda: (data / web_server.action_log_str).read_text(errors="replace"),
        )
    finally:
        web_server.app.logger.removeHandler(handler)
        handler.close()
        web_server.app.logger.setLevel(saved_level)


def _run(coro):
    return asyncio.run(coro)


def test_the_index_page_does_not_unpickle_a_foreign_results_file(web):
    (web.data / "injection_dict.pkl").write_bytes(_foreign("index"))

    async def go():
        return await web.client.get("/")

    response = _run(go())
    assert response.status_code == 200
    assert MARKER_CALLS == []


def test_the_template_page_does_not_unpickle_a_foreign_results_file(web):
    (web.data / "injection_dict.pkl").write_bytes(_foreign("template"))

    async def go():
        return await web.client.get("/template")

    _run(go())
    assert MARKER_CALLS == []


def test_the_configuration_page_does_not_unpickle_a_foreign_params_file(web):
    (web.data / "params.pkl").write_bytes(_foreign("configuration"))

    async def go():
        return await web.client.get("/configuration")

    response = _run(go())
    assert response.status_code == 200
    assert MARKER_CALLS == []


def test_an_action_does_not_unpickle_a_foreign_params_file(web):
    (web.data / "params.pkl").write_bytes(_foreign("action"))

    async def go():
        return await web.client.post("/action/publish-data", json={})

    response = _run(go())
    assert response.status_code == 400  # no configuration saved
    assert MARKER_CALLS == []


def test_the_participant_api_does_not_unpickle_a_foreign_params_file(tmp_path):
    from emhass import participant_api

    (tmp_path / "params.pkl").write_bytes(_foreign("participant"))
    try:
        _run(participant_api.read_params({"data_path": tmp_path}))
    except participant_api.ConfigUnreadable:
        pass
    assert MARKER_CALLS == []


def _start_conf(tmp_path, data, private) -> dict:
    return {
        "data_path": data,
        "private_path": private,
        "config_path": tmp_path / "config.json",
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "associations_path": TEST_ROOT / "src/emhass/data/associations.csv",
        "legacy_config_path": tmp_path / "legacy_missing.yaml",
        "root_path": TEST_ROOT / "src/emhass/",
    }


def _start(web_server, conf, monkeypatch):
    """What initialize() saves at start-up, on these paths."""
    _, secrets = _run(utils.build_secrets(dict(conf), logger, no_response=True))
    secrets["long_lived_token"] = "a-fake-ha-token-for-this-test-only-0123456789"
    monkeypatch.setattr(web_server, "emhass_conf", conf)
    monkeypatch.setattr(web_server, "params_secrets", secrets)
    config = _run(utils.build_config(conf, logger, str(conf["defaults_path"]), None, None))
    return _run(web_server._build_and_save_params(config, "profit", "INFO", conf["config_path"]))


def test_start_up_keeps_params_as_json_in_the_private_folder_and_removes_params_pkl(
    tmp_path, monkeypatch
):
    from emhass import web_server

    data, private = tmp_path / "share", tmp_path / "private"
    data.mkdir()
    private.mkdir()
    (data / "params.pkl").write_bytes(b"old")
    (data / "injection_dict.pkl").write_bytes(b"old")
    conf = _start_conf(tmp_path, data, private)
    params = _start(web_server, conf, monkeypatch)

    saved = orjson.loads((private / "params.json").read_bytes())
    assert saved["params"] == orjson.loads(orjson.dumps(params))
    assert not (data / "params.pkl").exists()
    assert not (data / "injection_dict.pkl").exists()
    assert not (data / "params.json").exists()
    # the token is in the private folder only
    for path in data.rglob("*"):
        assert b"a-fake-ha-token-for-this-test-only" not in path.read_bytes()


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_params_json_is_readable_by_its_owner_only(tmp_path, monkeypatch):
    from emhass import web_server

    data = tmp_path / "data"
    data.mkdir()
    conf = _start_conf(tmp_path, data, data)
    _start(web_server, conf, monkeypatch)
    mode = stat.S_IMODE((data / "params.json").stat().st_mode)
    assert mode == 0o600


def test_a_saved_config_and_results_page_are_read_back(web, monkeypatch):
    from emhass import state_files

    conf = {**web.conf, "private_path": web.data}
    monkeypatch.setattr(web.ws, "emhass_conf", conf)
    _run(state_files.write_params(conf, conf["config_path"], {"optim_conf": {"costfun": "cost"}}))
    _run(web.ws._save_injection_dict({"table1": "<table>t</table>"}, web.data))

    params, costfun = _run(web.ws._load_params(conf, logger))
    assert costfun == "cost"
    assert orjson.loads(params) == {"optim_conf": {"costfun": "cost"}}

    async def go():
        return await (await web.client.get("/")).get_data(as_text=True)

    assert "<table>t</table>" in _run(go())


def test_a_results_file_that_is_not_strings_is_ignored(web, monkeypatch):
    """Read, found not to be a results page, and left out with a warning."""
    conf = {**web.conf, "private_path": web.data}
    monkeypatch.setattr(web.ws, "emhass_conf", conf)
    (web.data / "injection_dict.json").write_bytes(b'{"table1": {"nested": "NESTED-VALUE"}}')

    async def go():
        r = await web.client.get("/")
        return r.status_code, await r.get_data(as_text=True)

    status, body = _run(go())
    assert status == 200
    assert "NESTED-VALUE" not in body
    assert "The data container file is unreadable or incomplete" in web.log()


# Models and caches in the data folder


def _mlf_input(conf, model_type="foreign"):
    return {
        "params": {"passed_data": {"model_type": model_type}},
        "emhass_conf": conf,
        "df_input_data": pd.DataFrame(),
    }


def test_a_foreign_ml_forecaster_in_a_shared_data_folder_is_not_loaded(tmp_path):
    from emhass import command_line

    conf = _shared_conf(tmp_path)
    (conf["data_path"] / "foreign_mlf.pkl").write_bytes(_foreign("mlf"))
    try:
        result = _run(command_line.forecast_model_predict(_mlf_input(conf), logger))
    except Exception:  # noqa: BLE001 - what the action does after loading it
        result = "raised"
    assert MARKER_CALLS == []
    assert result is None


def test_a_foreign_ml_forecaster_is_not_tuned(tmp_path):
    from emhass import command_line

    conf = _shared_conf(tmp_path)
    (conf["data_path"] / "foreign_mlf.pkl").write_bytes(_foreign("tune"))
    try:
        result = _run(command_line.forecast_model_tune(_mlf_input(conf), logger))
    except Exception:  # noqa: BLE001
        result = "raised"
    assert MARKER_CALLS == []
    assert result == (None, None)


def test_a_foreign_ml_regressor_in_a_shared_data_folder_is_not_loaded(tmp_path):
    from emhass import command_line

    conf = _shared_conf(tmp_path)
    (conf["data_path"] / "foreign_mlr.pkl").write_bytes(_foreign("mlr"))
    try:
        result = _run(command_line.regressor_model_predict(_mlf_input(conf), logger))
    except Exception:  # noqa: BLE001
        result = "raised"
    assert MARKER_CALLS == []
    assert result is False


def _fake_forecast(conf):
    from emhass.forecast import Forecast

    fake = types.SimpleNamespace(
        emhass_conf=conf,
        logger=logger,
        dry_run=False,
        weather_forecast_method="open-meteo",
        var_load="sensor.power_load_no_var_loads",
        forecast_dates=pd.date_range("2026-01-01", periods=4, freq="30min", tz="UTC"),
    )
    fake._drop_cache = lambda path: None
    fake.get_cached_forecast_data = types.MethodType(Forecast.get_cached_forecast_data, fake)
    fake._get_load_forecast_typical = types.MethodType(Forecast._get_load_forecast_typical, fake)
    return fake


def test_a_foreign_weather_cache_in_a_shared_data_folder_is_not_loaded(tmp_path):
    conf = _shared_conf(tmp_path)
    cache = conf["data_path"] / "weather_forecast_data.pkl"
    cache.write_bytes(_foreign("weather"))
    fake = _fake_forecast(conf)
    assert _run(fake.get_cached_forecast_data(str(cache))) is None
    assert MARKER_CALLS == []


def test_a_foreign_typical_load_file_in_a_shared_data_folder_is_not_loaded(tmp_path):
    conf = _shared_conf(tmp_path)
    (conf["data_path"] / "long_train_data.pkl").write_bytes(_foreign("typical"))
    fake = _fake_forecast(conf)
    try:
        result = _run(fake._get_load_forecast_typical())
    except Exception:  # noqa: BLE001 - what the action does after loading it
        result = "raised"
    assert MARKER_CALLS == []
    assert result is False


def test_the_shipped_typical_load_file_is_loaded_from_a_shared_data_folder(tmp_path):
    from emhass import state_files

    conf = _shared_conf(tmp_path)
    content = (TEST_ROOT / "data" / "long_train_data.pkl").read_bytes()
    data, _, _, _ = state_files.loads_trusted(
        content, state_files.KIND_HISTORY, conf, "long_train_data.pkl"
    )
    assert isinstance(data, pd.DataFrame)
    assert not data.empty


@pytest.mark.parametrize("name", ["long_train_data.pkl", "test_df_final.pkl"])
def test_the_shipped_pickle_digests_match_the_files(name):
    from emhass import state_files

    digest = hashlib.sha256((TEST_ROOT / "data" / name).read_bytes()).hexdigest()
    assert digest in state_files.SHIPPED_PICKLE_SHA256


def test_a_model_emhass_signed_loads_from_a_shared_data_folder(tmp_path):
    from emhass import state_files

    conf = _shared_conf(tmp_path)
    content = state_files.dumps_signed({"model": 1}, state_files.KIND_MLFORECASTER, conf)
    assert state_files.loads_trusted(content, state_files.KIND_MLFORECASTER, conf, "m") == {
        "model": 1
    }
    # an EMHASS without the tag reads the same file: pickle ignores what follows
    assert pickle.loads(content) == {"model": 1}
    # the key is in the private folder, not the data folder
    assert (conf["private_path"] / state_files.KEY_FILE).exists()
    assert not (conf["data_path"] / state_files.KEY_FILE).exists()


def test_a_tag_for_another_kind_or_another_key_is_refused(tmp_path):
    from emhass import state_files

    conf = _shared_conf(tmp_path)
    content = state_files.dumps_signed({"model": 1}, state_files.KIND_MLFORECASTER, conf)
    with pytest.raises(state_files.UntrustedPickle):
        state_files.loads_trusted(content, state_files.KIND_WEATHER_CACHE, conf, "m")
    other = _shared_conf(tmp_path / "other")
    with pytest.raises(state_files.UntrustedPickle):
        state_files.loads_trusted(content, state_files.KIND_MLFORECASTER, other, "m")


def test_a_foreign_payload_with_a_copied_tag_is_refused(tmp_path):
    from emhass import state_files

    conf = _shared_conf(tmp_path)
    content = state_files.dumps_signed({"model": 1}, state_files.KIND_MLFORECASTER, conf)
    trailer = content[len(pickle.dumps({"model": 1}, pickle.HIGHEST_PROTOCOL)) :]
    foreign_with_trailer = _foreign("copied") + trailer
    with pytest.raises(state_files.UntrustedPickle):
        state_files.loads_trusted(foreign_with_trailer, state_files.KIND_MLFORECASTER, conf, "m")
    assert MARKER_CALLS == []


def test_an_untagged_pickle_still_loads_when_the_data_folder_is_the_private_folder(tmp_path):
    from emhass import state_files

    conf = {"data_path": tmp_path, "private_path": tmp_path}
    assert state_files.loads_trusted(pickle.dumps([1, 2]), state_files.KIND_HISTORY, conf, "x") == [
        1,
        2,
    ]
    # a script or library caller with data_path only: that folder is its private one
    assert state_files.loads_trusted(
        pickle.dumps([3]), state_files.KIND_HISTORY, {"data_path": tmp_path}, "x"
    ) == [3]
    # but not a folder beside the private one
    beside = pickle.dumps([4])
    with pytest.raises(state_files.UntrustedPickle):
        state_files.loads_trusted(
            beside,
            state_files.KIND_HISTORY,
            {"data_path": tmp_path / "share", "private_path": tmp_path / "data"},
            "x",
        )


def test_the_refusal_names_the_file_and_the_fix_and_nothing_else(tmp_path):
    from emhass import state_files

    conf = _shared_conf(tmp_path)
    payload = pickle.dumps("x") + b"secret-looking-bytes"
    with pytest.raises(state_files.UntrustedPickle) as caught:
        state_files.loads_trusted(
            payload,
            state_files.KIND_MLFORECASTER,
            conf,
            conf["data_path"] / "house_mlf.pkl",
        )
    text = str(caught.value)
    assert "house_mlf.pkl" in text
    assert "not signed by this EMHASS" in text
    assert "secret-looking-bytes" not in text
    assert str(tmp_path) not in text


def test_one_key_when_two_processes_create_it_together(tmp_path):
    from emhass import state_files

    conf = {"data_path": tmp_path, "private_path": tmp_path}
    state_files._keys.clear()
    first = state_files._make_key(tmp_path / state_files.KEY_FILE)
    second = state_files._make_key(tmp_path / state_files.KEY_FILE)
    assert first == second == state_files.signing_key(conf)
    assert [p.name for p in tmp_path.iterdir()] == [state_files.KEY_FILE]


class _FakeRegressor:
    """Stands in for MLRegressor: fits at once, and pickles."""

    def __init__(self, *args, **kwargs):
        self.model_type = args[1]

    async def fit(self, date_features=None):
        return True


def test_a_fitted_model_is_saved_signed(tmp_path):
    from emhass import command_line, state_files

    conf = _shared_conf(tmp_path)
    state_files.settle_layout(conf)  # as the web server does at start
    input_data_dict = {
        "params": {
            "passed_data": {
                "model_type": "house",
                "regression_model": "LinearRegression",
                "features": ["a"],
                "target": "b",
                "timestamp": "ts",
                "date_features": [],
            }
        },
        "emhass_conf": conf,
        "df_input_data": pd.DataFrame(),
    }
    with patch.object(command_line, "MLRegressor", _FakeRegressor):
        _run(command_line.regressor_model_fit(input_data_dict, logger))
    saved = conf["data_path"] / "house_mlr.pkl"
    loaded = state_files.loads_trusted(
        saved.read_bytes(), state_files.KIND_MLREGRESSOR, conf, saved
    )
    assert isinstance(loaded, _FakeRegressor)
    assert loaded.model_type == "house"


# The action log: each request's status and error lines are its own


def _fake_input_data_dict():
    rh = MagicMock()
    rh.close = AsyncMock()
    return {"retrieve_hass_conf": {}, "rh": rh}


def test_a_concurrent_requests_error_does_not_fail_this_one(web):
    """A's own lines hold no error; B logs one while A is running. The two are ordered
    by events, each wait bounded, so the test cannot hang."""
    state = {}

    async def publish(input_data_dict, log):
        if not state["a_started"].is_set():
            state["a_started"].set()
            await asyncio.wait_for(state["b_logged"].wait(), 10)
        else:
            log.error("B could not publish")
            state["b_logged"].set()
        return None

    async def both():
        state["a_started"], state["b_logged"] = asyncio.Event(), asyncio.Event()
        a = asyncio.create_task(web.client.post("/action/publish-data", json={"who": "A-request"}))
        await asyncio.wait_for(state["a_started"].wait(), 10)
        b = asyncio.create_task(
            web.client.post("/action/publish-data", json={"who": "B-request-value"})
        )
        ra, rb = await asyncio.wait_for(asyncio.gather(a, b), 30)
        return ra.status_code, await ra.get_data(as_text=True), rb.status_code

    with (
        patch.object(web.ws, "_load_params", AsyncMock(return_value=("{}", "profit"))),
        patch.object(
            web.ws, "set_input_data_dict", AsyncMock(side_effect=lambda *a: _fake_input_data_dict())
        ),
        patch.object(web.ws, "publish_data", publish),
    ):
        status_a, body_a, status_b = _run(both())
    assert status_b == 400  # its own error
    assert status_a == 200
    assert "B-request-value" not in body_a


def test_an_error_body_holds_only_this_requests_lines(web):
    """Another request's lines land in the shared file after this request's own action
    line, as they do when the two run at the same time."""

    async def publish(input_data_dict, log):
        with open(web.data / web.ws.action_log_str, "a", encoding="utf-8") as shared:
            shared.write(
                "INFO - emhass.web_server - Passed runtime parameters: {'x': 'ANOTHER-REQUEST'}\n"
            )
        log.error("this request failed")

    async def go():
        r = await web.client.post("/action/publish-data", json={})
        return r.status_code, await r.get_data(as_text=True)

    with (
        patch.object(web.ws, "_load_params", AsyncMock(return_value=("{}", "profit"))),
        patch.object(
            web.ws, "set_input_data_dict", AsyncMock(side_effect=lambda *a: _fake_input_data_dict())
        ),
        patch.object(web.ws, "publish_data", publish),
    ):
        status, body = _run(go())
    assert status == 400
    assert "this request failed" in body
    assert "ANOTHER-REQUEST" not in body


@pytest.mark.parametrize(
    "key",
    ["solcast_api_key", "long_lived_token", "influxdb_password", "victoriametrics_password"],
)
def test_runtime_secrets_are_not_written_to_the_action_log(web, key):
    async def go():
        r = await web.client.post("/action/publish-data", json={key: "FAKE-SECRET-77", "n": 1})
        return r.status_code

    with (
        patch.object(web.ws, "_load_params", AsyncMock(return_value=("{}", "profit"))),
        patch.object(
            web.ws, "set_input_data_dict", AsyncMock(side_effect=lambda *a: _fake_input_data_dict())
        ),
        patch.object(web.ws, "publish_data", AsyncMock(return_value=None)),
    ):
        _run(go())
    log = web.log()
    assert "Passed runtime parameters" in log
    assert "FAKE-SECRET-77" not in log


def test_an_unknown_action_name_is_refused_before_anything_runs(web):
    setup = AsyncMock(side_effect=lambda *a: _fake_input_data_dict())

    async def go():
        r = await web.client.post("/action/x%0AERROR - forged line", json={})
        return r.status_code, await r.get_data(as_text=True)

    with (
        patch.object(web.ws, "_load_params", AsyncMock(return_value=("{}", "profit"))),
        patch.object(web.ws, "set_input_data_dict", setup),
    ):
        status, body = _run(go())
    assert status == 400
    assert "forged" not in body
    setup.assert_not_called()
    assert not any(line.startswith("ERROR - forged") for line in web.log().splitlines())


def test_a_background_task_does_not_grow_a_finished_requests_lines():
    from emhass import web_server

    log = web_server._RequestLog()
    log.add("INFO", "INFO - x - one")
    log.closed = True
    log.add("ERROR", "ERROR - x - after the request")
    assert log.lines() == ["INFO - x - one"]


def test_a_requests_lines_are_bounded_and_keep_its_errors():
    from emhass import web_server

    log = web_server._RequestLog()
    chunk = "INFO - x - " + "y" * 1000
    for _ in range(2000):
        log.add("INFO", chunk)
    log.add("ERROR", "ERROR - x - late error")
    assert log.chars <= web_server.REQUEST_LOG_MAX_CHARS
    assert log.lines()[-1] == "ERROR - x - late error"


# model_type


@pytest.mark.parametrize(
    "value",
    [
        '<a href="https:evil.invalid">x</a>',
        "<b>bold</b>",
        "a&amp;b",
        "x'y",
        " leading",
        "trailing ",
        "..x",
        "a..b",
        "",
        "-x" * 100,
        "line\nbreak",
    ],
)
def test_model_type_markup_and_odd_names_are_refused(value):
    with pytest.raises(utils.RuntimeParamError) as caught:
        utils.validate_model_type(value)
    assert value not in str(caught.value) or value == ""


@pytest.mark.parametrize(
    "value", ["long_train_data", "heating_hours_degreeday", "my model.v2", "_x-1", "a" * 128]
)
def test_ordinary_model_types_are_kept(value):
    assert utils.validate_model_type(value) == value


def test_set_config_refuses_a_model_type_with_markup():
    faults = utils.config_value_faults({"model_type": "<img src=x onerror=alert(1)>"})
    assert any("model_type" in f for f in faults)


def test_a_runtime_model_type_with_markup_is_refused_and_a_saved_one_warned_about(caplog):
    conf = {
        "data_path": TEST_ROOT / "data",
        "root_path": TEST_ROOT / "src/emhass/",
        "defaults_path": TEST_ROOT / "src/emhass/data/config_defaults.json",
        "associations_path": TEST_ROOT / "src/emhass/data/associations.csv",
    }

    async def go(runtime: dict, saved_model_type=None):
        config = await utils.build_config(conf, logger, conf["defaults_path"])
        _, secrets = await utils.build_secrets(conf, logger, no_response=True)
        params = await utils.build_params(conf, secrets, config, logger)
        params["passed_data"] = {}
        if saved_model_type is not None:
            params["optim_conf"]["model_type"] = saved_model_type
        params_json = orjson.dumps(params).decode()
        rhc, oc, pc = utils.get_yaml_parse(params_json, logger)
        await utils.treat_runtimeparams(
            orjson.dumps(runtime).decode(),
            params_json,
            rhc,
            oc,
            pc,
            "forecast-model-fit",
            logger,
            conf,
        )

    with pytest.raises(utils.RuntimeParamError):
        _run(go({"model_type": "<a href=https:x.invalid>y"}))
    # a saved value that worked before keeps working (it is shown escaped), with a warning
    with caplog.at_level(logging.WARNING, logger=logger.name):
        _run(go({}, saved_model_type="<b>y"))
    assert "saved model_type" in caplog.text
    assert "<b>y" not in caplog.text
    with pytest.raises(utils.RuntimeParamError):
        _run(go({}, saved_model_type="a/b"))


def test_the_plot_axis_title_shows_a_model_type_as_text():
    mlf = types.SimpleNamespace(model_type="<a href=x>y</a>", var_model="sensor.x")
    index = pd.date_range("2024-01-01", periods=3, freq="30min", tz="UTC")
    df = pd.DataFrame({"train": [1.0, 2.0, 3.0]}, index=index)
    for builder in (
        utils.get_injection_dict_forecast_model_fit,
        utils.get_injection_dict_forecast_model_tune,
    ):
        figure = builder(df, mlf)["figure_0"]
        assert "&lt;a href=x&gt;" in figure
