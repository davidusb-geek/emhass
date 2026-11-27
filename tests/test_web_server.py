import asyncio
import logging
import os
import pathlib
import runpy
import sys
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import meteorjson as orjson
import pandas as pd

from emhass import web_server

from .snapshot_state_support import isolated_snapshot_state

# Disable logging propagation to avoid spamming console during tests
logging.getLogger("quart.app").setLevel(logging.CRITICAL)
logging.getLogger("emhass").setLevel(logging.CRITICAL)


class TestWebServer(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # Create a test client
        self.client = web_server.app.test_client()
        # Mock the global emhass_conf in web_server module
        self.mock_conf = {
            "data_path": pathlib.Path("/tmp/emhass/data"),
            "config_path": pathlib.Path("/tmp/emhass/config.json"),
            "defaults_path": pathlib.Path("/tmp/emhass/defaults.json"),
            "associations_path": pathlib.Path("/tmp/emhass/assoc.csv"),
            "legacy_config_path": pathlib.Path("/tmp/emhass/legacy.yaml"),
            "root_path": pathlib.Path("/tmp/emhass/root"),
        }
        # Each patch is undone after the test, even if setup fails part-way.
        self.enterContext(patch.object(web_server, "emhass_conf", self.mock_conf))
        self.enterContext(
            patch.object(
                web_server,
                "params_secrets",
                {"hass_url": "http://localhost", "long_lived_token": "token"},
            )
        )
        # Restoring the log handlers prevents 'MagicMock' level errors in subsequent tests
        self.enterContext(
            patch.object(web_server.app.logger, "handlers", web_server.app.logger.handlers[:])
        )
        # params.json and injection_dict.json are written through this (state_files)
        self.mock_write_private = self.enterContext(
            patch("emhass.state_files.write_private", new_callable=AsyncMock)
        )

    def test_mark_safe(self):
        self.assertEqual(web_server.mark_safe(None), "")
        self.assertEqual(web_server.mark_safe("<b>test</b>"), "<b>test</b>")

    def _private_folder_with(self, name: str, content: bytes) -> pathlib.Path:
        """A temporary private folder (the default layout) holding the saved file
        ``name``, read by the page as the web server reads it (state_files)."""
        folder = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.mock_conf["data_path"] = folder
        self.mock_conf["private_path"] = folder
        (folder / name).write_bytes(content)
        return folder

    async def test_index(self):
        # The saved results page (injection_dict.json) is rendered into the page
        self._private_folder_with(
            "injection_dict.json",
            orjson.dumps({"table1": "<table>the saved results table</table>"}),
        )
        response = await self.client.get("/")
        self.assertEqual(response.status_code, 200)
        result = await response.get_data(as_text=True)
        self.assertIn("EMHASS", result)
        self.assertIn("<table>the saved results table</table>", result)

    async def test_configuration(self):
        # The saved params (params.json) are what the page is rendered with
        saved = {"some": "param"}
        self._private_folder_with(
            "params.json", orjson.dumps({"config_path": "/config", "params": saved})
        )
        rendered = []
        real_get_template = web_server.templates.get_template

        class Recording:  # the real template, its render arguments recorded
            def __init__(self, template):
                self.template = template

            def render(self, *args, **kwargs):
                rendered.append(kwargs)
                return self.template.render(*args, **kwargs)

        def get_template(name):
            return Recording(real_get_template(name))

        self.enterContext(patch.object(web_server.templates, "get_template", get_template))
        response = await self.client.get("/configuration")
        self.assertEqual(response.status_code, 200)
        self.assertEqual([kwargs["config"] for kwargs in rendered], [saved])

    async def test_template_action(self):
        self._private_folder_with(
            "injection_dict.json", orjson.dumps({"table1": "<table>the saved results data</table>"})
        )
        response = await self.client.get("/template")
        self.assertEqual(response.status_code, 200)
        result = await response.get_data(as_text=True)
        self.assertIn("<table>the saved results data</table>", result)

    @patch("emhass.web_server.build_config")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_get_config(self, mock_p2c, mock_build_params, mock_build_config):
        mock_build_config.return_value = {"some": "config"}
        mock_build_params.return_value = {"some": "params"}
        mock_p2c.return_value = {"final": "config"}
        response = await self.client.get("/get-config")
        self.assertEqual(response.status_code, 200)
        data = await response.get_json()
        self.assertEqual(data, {"final": "config"})

    @patch("emhass.web_server.build_config")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_config_get_defaults(self, mock_p2c, mock_build_params, mock_build_config):
        mock_build_config.return_value = {"default": "config"}
        mock_build_params.return_value = {"default": "params"}
        mock_p2c.return_value = {"final": "default"}
        response = await self.client.get("/get-config/defaults")
        self.assertEqual(response.status_code, 200)
        data = await response.get_json()
        self.assertEqual(data, {"final": "default"})

    @patch("emhass.web_server.build_legacy_config_params")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_json_convert(self, mock_p2c, mock_build_params, mock_legacy):
        mock_legacy.return_value = None
        mock_build_params.return_value = {"converted": "params"}
        mock_p2c.return_value = {"converted": "config"}
        # Test successful conversion
        yaml_data = b"foo: bar"
        response = await self.client.post("/get-json", data=yaml_data)
        self.assertEqual(response.status_code, 200)
        data = await response.get_data()
        self.assertEqual(orjson.loads(data), {"converted": "config"})
        # Test invalid YAML: refused with 400 (test_api_auth checks the log)
        response = await self.client.post("/get-json", data=b": - invalid")
        self.assertEqual(response.status_code, 400)

    @patch("emhass.web_server.replace_file", new_callable=AsyncMock)
    @patch("emhass.web_server.aiofiles.open")
    @patch("os.path.exists")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_parameter_set(
        self, mock_p2c, mock_build_params, mock_exists, mock_file, mock_replace
    ):
        mock_exists.return_value = True
        f_defaults = AsyncMock()
        f_defaults.read.return_value = orjson.dumps({"default": 1})
        f_write = AsyncMock()
        mock_file.return_value.__aenter__.side_effect = [f_defaults, f_write, f_write]
        mock_build_params.return_value = {"new": "params"}
        mock_p2c.return_value = {"new": "config"}
        response = await self.client.post("/set-config", json={"some": "data"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_replace.call_count, 1)  # config.json
        self.assertEqual(self.mock_write_private.call_count, 1)  # params.json

    @patch("emhass.web_server.aiofiles.open")
    @patch("os.path.exists")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_parameter_set_rejects_invalid_heat_topology(
        self, mock_p2c, mock_build_params, mock_exists, mock_file
    ):
        """An invalid heat_topology is rejected at save time with the compiler's
        field-precise error, instead of failing at the next optimization run."""
        mock_exists.return_value = True
        f_defaults = AsyncMock()
        f_defaults.read.return_value = orjson.dumps({"default": 1})
        mock_file.return_value.__aenter__.return_value = f_defaults
        bad_topology = {
            "sources": [{"id": "hp", "type": "not_a_real_type", "nominal_power": 1000}],
            "storage": [{"id": "dhw", "volume": 0.2}],
            "flows": [{"from": "hp", "to": "dhw"}],
        }
        response = await self.client.post("/set-config", json={"heat_topology": bad_topology})
        self.assertEqual(response.status_code, 400)
        body = await response.get_json()
        self.assertIn("heat_topology is invalid", body[0])
        self.assertIn("not_a_real_type", body[0])
        # Validation failure must stop the save before any config is built
        mock_build_params.assert_not_called()
        mock_p2c.assert_not_called()

    @patch("emhass.web_server.replace_file", new_callable=AsyncMock)
    @patch("emhass.web_server.aiofiles.open")
    @patch("os.path.exists")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_parameter_set_accepts_an_empty_heat_topology(
        self, mock_p2c, mock_build_params, mock_exists, mock_file, mock_replace
    ):
        """An empty text box means "no topology": null, "", "null" and {} all
        save, so the stricter type check does not lock out zero-config users."""
        mock_exists.return_value = True
        mock_build_params.return_value = {"new": "params"}
        mock_p2c.return_value = {"new": "config"}
        for empty in (None, "", "null", {}):
            with self.subTest(value=empty):
                f_defaults = AsyncMock()
                f_defaults.read.return_value = orjson.dumps({"default": 1})
                f_write = AsyncMock()
                mock_file.return_value.__aenter__.side_effect = [f_defaults, f_write, f_write]
                response = await self.client.post("/set-config", json={"heat_topology": empty})
                self.assertEqual(response.status_code, 200)

    @patch("emhass.web_server.replace_file", new_callable=AsyncMock)
    @patch("emhass.web_server.aiofiles.open")
    @patch("os.path.exists")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_parameter_set_accepts_valid_heat_topology(
        self, mock_p2c, mock_build_params, mock_exists, mock_file, mock_replace
    ):
        """A valid heat_topology compiles cleanly and the save proceeds."""
        mock_exists.return_value = True
        f_defaults = AsyncMock()
        f_defaults.read.return_value = orjson.dumps({"default": 1})
        f_write = AsyncMock()
        mock_file.return_value.__aenter__.side_effect = [f_defaults, f_write, f_write]
        mock_build_params.return_value = {"new": "params"}
        mock_p2c.return_value = {"new": "config"}
        good_topology = {
            "sources": [{"id": "boiler", "type": "gas", "efficiency": 0.9, "nominal_power": 10000}],
            "storage": [
                {
                    "id": "tank",
                    "volume": 0.1,
                    "start_temperature": 35,
                    "min_temperature": [25] * 4,
                    "max_temperature": [60] * 4,
                }
            ],
            "flows": [{"from": "boiler", "to": "tank"}],
        }
        response = await self.client.post("/set-config", json={"heat_topology": good_topology})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(mock_replace.call_count, 1)  # config.json
        self.assertEqual(self.mock_write_private.call_count, 1)  # params.json

    @patch("emhass.web_server.set_input_data_dict")
    @patch("emhass.web_server.perfect_forecast_optim")
    @patch("emhass.web_server._save_injection_dict")
    @patch("emhass.web_server.get_injection_dict")
    @patch("emhass.web_server._load_params_and_runtime")
    async def test_action_perfect_optim(
        self, mock_load, mock_get_inject, mock_save, mock_optim, mock_set_input
    ):
        mock_load.return_value = ({"optim_conf": {}}, "profit", "{}")
        mock_set_input.return_value = {"retrieve_hass_conf": {"continual_publish": False}}
        mock_optim.return_value = pd.DataFrame()
        mock_get_inject.return_value = {}
        response = await self.client.post("/action/perfect-optim", json={})
        self.assertEqual(response.status_code, 200)
        mock_optim.assert_called_once()

    @patch("emhass.web_server.grab_log", new_callable=AsyncMock)
    @patch("emhass.web_server.set_input_data_dict")
    @patch("emhass.web_server.perfect_forecast_optim", new_callable=AsyncMock)
    @patch("emhass.web_server._load_params_and_runtime")
    async def test_action_optim_inverter_refusal_is_400(
        self, mock_load, mock_optim, mock_set_input, mock_grab
    ):
        """An optimizer refusal above one inverter (#1150) is a bad request, not a 500."""
        from emhass.utils import InverterConfigError

        mock_load.return_value = ({"optim_conf": {}}, "profit", "{}")
        mock_set_input.return_value = {"retrieve_hass_conf": {"continual_publish": False}}
        mock_optim.side_effect = InverterConfigError(
            "number_of_inverters=2: perfect-optim has no PV history per inverter"
        )
        mock_grab.return_value = ["ERROR perfect-optim has no PV history per inverter"]
        response = await self.client.post("/action/perfect-optim", json={})
        self.assertEqual(response.status_code, 400)
        self.assertIn("no PV history per inverter", await response.get_data(as_text=True))
        # counterfactual: any other error is still not turned into a 400
        mock_optim.side_effect = RuntimeError("solver crashed")
        response = await self.client.post("/action/perfect-optim", json={})
        self.assertEqual(response.status_code, 500)

    @patch("emhass.web_server.set_input_data_dict", new_callable=AsyncMock)
    @patch("emhass.web_server.perfect_forecast_optim", new_callable=AsyncMock)
    @patch("emhass.web_server._load_params", new_callable=AsyncMock)
    async def test_dry_run_inverter_refusal_is_400(self, mock_params, mock_optim, mock_set_input):
        """A dry run answers an optimizer refusal above one inverter (#1150) with a 400."""
        from emhass.utils import InverterConfigError

        mock_params.return_value = ("{}", "profit")
        mock_set_input.return_value = {"retrieve_hass_conf": {}}
        mock_optim.side_effect = InverterConfigError(
            "number_of_inverters=2: perfect-optim has no PV history per inverter"
        )
        response = await self.client.post("/api/v1/dry-run/perfect-optim", json={})
        self.assertEqual(response.status_code, 400)
        body = await response.get_json()
        self.assertEqual(body["status"], "not-run")
        self.assertIsNone(body["plan"])
        # counterfactual: any other error is still a 500
        mock_optim.side_effect = RuntimeError("solver crashed")
        response = await self.client.post("/api/v1/dry-run/perfect-optim", json={})
        self.assertEqual(response.status_code, 500)

    @patch("emhass.web_server.export_influxdb_to_csv")
    @patch("emhass.web_server._load_params_and_runtime")
    async def test_action_export_csv(self, mock_load, mock_export):
        mock_load.return_value = ({}, "profit", "{}")
        mock_export.return_value = True
        response = await self.client.post("/action/export-influxdb-to-csv", json={})
        self.assertEqual(response.status_code, 200)

    @patch("emhass.web_server.grab_log")
    @patch("emhass.web_server.export_influxdb_to_csv")
    @patch("emhass.web_server._load_params_and_runtime")
    async def test_action_export_csv_failure(self, mock_load, mock_export, mock_grab_log):
        mock_load.return_value = ({}, "profit", "{}")
        mock_export.return_value = False
        mock_grab_log.return_value = ["Error log"]
        response = await self.client.post("/action/export-influxdb-to-csv", json={})
        # App returns 400 for failures in this specific action
        self.assertEqual(response.status_code, 400)

    @patch("emhass.web_server.weather_forecast_cache", new_callable=AsyncMock)
    @patch("emhass.web_server._load_params_and_runtime", new_callable=AsyncMock)
    async def test_action_weather_cache_400_never_returns_other_requests_log(
        self, mock_load, mock_cache
    ):
        """Both 400 paths answer with a request-specific message, not the shared log's tail.

        The action log is shared and holds every request's runtime parameters, which can include
        API keys. The log below has another request's (fake) credentials after this request's
        marker, as happens when two requests overlap.
        """
        from emhass.utils import SocFractionError

        mock_load.return_value = ({}, "profit", "{}")
        interleaved_log = (
            "INFO - emhass.web_server -  >> Performing weather forecast, try to caching result\n"
            "INFO - emhass.web_server - Passed runtime parameters: "
            "{'solcast_api_key': 'FAKE-KEY-123', 'long_lived_token': 'FAKE-TOKEN-456'}\n"
            "ERROR - emhass.web_server - another request failed\n"
        )
        for label, effect, expected in (
            ("returned False", False, "Weather forecast failed"),
            ("SOC fraction", SocFractionError("soc_init=65 is above 1"), "soc_init=65 is above 1"),
        ):
            with self.subTest(label), tempfile.TemporaryDirectory() as tmp:
                mock_cache.side_effect = effect if isinstance(effect, Exception) else None
                mock_cache.return_value = effect
                self.mock_conf["data_path"] = pathlib.Path(tmp)
                (pathlib.Path(tmp) / web_server.action_log_str).write_text(interleaved_log)
                response = await self.client.post("/action/weather-forecast-cache", json={})
                body = await response.get_data(as_text=True)
                self.assertEqual(response.status_code, 400)
                self.assertIn(expected, body)
                for secret in ("FAKE-KEY-123", "FAKE-TOKEN-456", "another request failed"):
                    self.assertNotIn(secret, body)

    @patch("emhass.web_server.weather_forecast_cache", new_callable=AsyncMock)
    @patch("emhass.web_server._load_params_and_runtime", new_callable=AsyncMock)
    async def test_action_weather_cache_transport_failure_is_not_hidden(
        self, mock_load, mock_cache
    ):
        """A raised provider or network failure is a server error (500), not a 200 or a 400 result."""
        import aiohttp

        mock_load.return_value = ({}, "profit", "{}")
        mock_cache.side_effect = aiohttp.ClientConnectionError("provider unreachable")
        response = await self.client.post("/action/weather-forecast-cache", json={})
        self.assertEqual(response.status_code, 500)

    @patch("emhass.web_server.weather_forecast_cache", new_callable=AsyncMock)
    @patch("emhass.web_server._load_params_and_runtime", new_callable=AsyncMock)
    async def test_action_weather_cache_success_is_200(self, mock_load, mock_cache):
        mock_load.return_value = ({}, "profit", "{}")
        mock_cache.return_value = True
        response = await self.client.post("/action/weather-forecast-cache", json={})
        self.assertEqual(response.status_code, 200)

    @patch("emhass.web_server.grab_log", new_callable=AsyncMock)
    @patch("emhass.web_server.export_influxdb_to_csv", new_callable=AsyncMock)
    @patch("emhass.web_server._load_params_and_runtime", new_callable=AsyncMock)
    async def test_action_export_csv_soc_fraction_is_400(self, mock_load, mock_export, mock_grab):
        from emhass.utils import SocFractionError

        mock_load.return_value = ({}, "profit", "{}")
        mock_export.side_effect = SocFractionError("soc_init=65 is above 1")
        mock_grab.return_value = ["ERROR soc_init=65 is above 1"]
        response = await self.client.post("/action/export-influxdb-to-csv", json={})
        self.assertEqual(response.status_code, 400)

    @patch("emhass.web_server.grab_log", new_callable=AsyncMock)
    @patch("emhass.web_server.export_influxdb_to_csv", new_callable=AsyncMock)
    @patch("emhass.web_server._load_params_and_runtime", new_callable=AsyncMock)
    async def test_action_export_csv_inverter_config_error_is_400(
        self, mock_load, mock_export, mock_grab
    ):
        from emhass.utils import InverterConfigError

        mock_load.return_value = ({}, "profit", "{}")
        mock_export.side_effect = InverterConfigError("number_of_inverters=2 is not supported")
        mock_grab.return_value = ["ERROR number_of_inverters=2 is not supported"]
        response = await self.client.post("/action/export-influxdb-to-csv", json={})
        self.assertEqual(response.status_code, 400)

    @patch("emhass.web_server.weather_forecast_cache", new_callable=AsyncMock)
    @patch("emhass.web_server._load_params_and_runtime", new_callable=AsyncMock)
    async def test_action_weather_cache_inverter_config_error_is_400(self, mock_load, mock_cache):
        from emhass.utils import InverterConfigError

        mock_load.return_value = ({}, "profit", "{}")
        mock_cache.side_effect = InverterConfigError("inverter_ac_output_max must be a list")
        response = await self.client.post("/action/weather-forecast-cache", json={})
        self.assertEqual(response.status_code, 400)
        self.assertIn("inverter_ac_output_max", await response.get_data(as_text=True))

    @patch("emhass.web_server.set_input_data_dict")
    @patch("emhass.web_server.forecast_model_fit")
    @patch("emhass.web_server.get_injection_dict_forecast_model_fit")
    @patch("emhass.web_server._save_injection_dict")
    @patch("emhass.web_server._load_params_and_runtime")
    async def test_action_forecast_model_fit(
        self, mock_load, mock_save, mock_get_inject, mock_fit, mock_set_input
    ):
        mock_load.return_value = ({}, "profit", "{}")
        mock_set_input.return_value = {"retrieve_hass_conf": {"continual_publish": False}}
        mock_fit.return_value = (pd.DataFrame(), None, MagicMock())
        mock_get_inject.return_value = {}
        response = await self.client.post("/action/forecast-model-fit", json={})
        self.assertEqual(response.status_code, 200)
        mock_fit.assert_called_once()

    @patch("emhass.web_server.set_input_data_dict")
    @patch("emhass.web_server.forecast_model_predict")
    @patch("emhass.web_server._save_injection_dict")
    @patch("emhass.web_server._load_params_and_runtime")
    async def test_action_forecast_model_predict(
        self, mock_load, mock_save, mock_predict, mock_set_input
    ):
        mock_load.return_value = ({}, "profit", "{}")
        mock_set_input.return_value = {"retrieve_hass_conf": {"continual_publish": False}}
        # Success
        mock_predict.return_value = pd.DataFrame({"col": [1, 2]})
        response = await self.client.post("/action/forecast-model-predict", json={})
        self.assertEqual(response.status_code, 200)
        # Fail
        mock_predict.return_value = None
        # Mock check_file_log to return False, simulating no error in log, but code returns 400
        with patch("emhass.web_server.check_file_log", new=AsyncMock(return_value=False)):
            response = await self.client.post("/action/forecast-model-predict", json={})
            self.assertEqual(response.status_code, 400)

    @patch("emhass.web_server.set_input_data_dict")
    @patch("emhass.web_server.forecast_model_tune")
    @patch("emhass.web_server.get_injection_dict_forecast_model_tune")
    @patch("emhass.web_server._save_injection_dict")
    @patch("emhass.web_server._load_params_and_runtime")
    async def test_action_forecast_model_tune(
        self, mock_load, mock_save, mock_get_inject, mock_tune, mock_set_input
    ):
        mock_load.return_value = ({}, "profit", "{}")
        mock_set_input.return_value = {"retrieve_hass_conf": {"continual_publish": False}}
        mock_get_inject.return_value = {}
        # Success case
        mock_tune.return_value = (pd.DataFrame(), MagicMock())
        response = await self.client.post("/action/forecast-model-tune", json={})
        self.assertEqual(response.status_code, 200)
        # Fail case
        mock_tune.return_value = (None, None)
        with patch("emhass.web_server.check_file_log", new=AsyncMock(return_value=False)):
            response = await self.client.post("/action/forecast-model-tune", json={})
            self.assertEqual(response.status_code, 400)

    @patch("emhass.web_server.set_input_data_dict")
    @patch("emhass.web_server.regressor_model_fit")
    @patch("emhass.web_server._load_params_and_runtime")
    async def test_action_regressor_model_fit(self, mock_load, mock_fit, mock_set_input):
        mock_load.return_value = ({}, "profit", "{}")
        mock_set_input.return_value = {"retrieve_hass_conf": {"continual_publish": False}}
        mock_fit.return_value = True
        response = await self.client.post("/action/regressor-model-fit", json={})
        self.assertEqual(response.status_code, 200)

    @patch("emhass.web_server.set_input_data_dict")
    @patch("emhass.web_server.regressor_model_predict")
    @patch("emhass.web_server._load_params_and_runtime")
    async def test_action_regressor_model_predict(self, mock_load, mock_predict, mock_set_input):
        mock_load.return_value = ({}, "profit", "{}")
        mock_set_input.return_value = {"retrieve_hass_conf": {"continual_publish": False}}
        mock_predict.return_value = True
        response = await self.client.post("/action/regressor-model-predict", json={})
        self.assertEqual(response.status_code, 200)

    @patch("emhass.web_server.aiofiles.open")
    async def test_check_file_log(self, mock_file):
        # Mock the path object in global config
        mock_path = MagicMock()
        web_server.emhass_conf["data_path"] = mock_path
        # Configure file path behavior
        mock_file_path = MagicMock()
        mock_path.__truediv__.return_value = mock_file_path
        # Case 1: File exists and has error
        mock_file_path.exists.return_value = True
        f = AsyncMock()
        # FIX: The split logic in check_file_log splits on " ".
        # "ERROR: problem" -> ["ERROR:", "problem"]. "ERROR:" != "ERROR"
        # "ERROR - problem" -> ["ERROR", "-", "problem"]. "ERROR" == "ERROR"
        f.read.return_value = "INFO: normal\nERROR - bad things\n"
        mock_file.return_value.__aenter__.return_value = f
        self.assertTrue(await web_server.check_file_log())
        # Case 2: File exists, no error
        f.read.return_value = "INFO: normal\n"
        self.assertFalse(await web_server.check_file_log())
        # Case 3: File missing
        mock_file_path.exists.return_value = False
        result = await web_server.check_file_log()
        self.assertFalse(result)

    @patch("emhass.web_server.aiofiles.open")
    async def test_grab_log(self, mock_file):
        mock_path = MagicMock()
        web_server.emhass_conf["data_path"] = mock_path
        mock_file_path = MagicMock()
        mock_path.__truediv__.return_value = mock_file_path
        mock_file_path.exists.return_value = True
        f = AsyncMock()
        f.read.return_value = "INFO: step 1\nINFO: step 2\n"
        mock_file.return_value.__aenter__.return_value = f
        lines = await web_server.grab_log("step 1")
        self.assertIn("INFO: step 2", lines)

    @patch("emhass.web_server.aiofiles.open")
    async def test_clear_file_log(self, mock_file):
        mock_path = MagicMock()
        web_server.emhass_conf["data_path"] = mock_path
        # the data folder is the private folder: the file is emptied as before
        self.enterContext(patch("emhass.state_files.shared_layout", return_value=False))
        mock_file_path = MagicMock()
        mock_path.__truediv__.return_value = mock_file_path
        mock_file_path.exists.return_value = True
        f = AsyncMock()
        mock_file.return_value.__aenter__.return_value = f
        await web_server.clear_file_log()
        f.write.assert_called_with("")

    @patch("emhass.web_server._configure_api_auth", new_callable=AsyncMock)
    @patch("emhass.web_server.initialize")
    async def test_before_serving(self, mock_init, _mock_auth):
        # Happy path
        await web_server.before_serving()
        mock_init.assert_called_once()
        # Error path
        mock_init.side_effect = Exception("init failed")
        # Should not raise
        await web_server.before_serving()

    @patch("emhass.web_server.is_connected")
    @patch("emhass.web_server.close_global_connection")
    async def test_after_serving(self, mock_close, mock_is_conn):
        # Connected
        mock_is_conn.return_value = True
        await web_server.after_serving()
        mock_close.assert_called_once()
        # Not connected
        mock_is_conn.return_value = False
        mock_close.reset_mock()
        await web_server.after_serving()
        mock_close.assert_not_called()

    @patch("pathlib.Path.exists")
    @patch("emhass.web_server.aiofiles.open")
    @patch("emhass.web_server.set_input_data_dict", new_callable=AsyncMock)
    @patch("emhass.web_server.dayahead_forecast_optim", new_callable=AsyncMock)
    @patch("emhass.web_server.get_injection_dict")
    @patch("emhass.web_server.app.logger")
    async def test_action_malformed_json(
        self,
        mock_logger,
        mock_get_inject,
        mock_optim,
        mock_set_input,
        mock_file,
        mock_path_exists,
    ):
        """
        Test that sending malformed JSON (e.g. Python syntax 'False' instead of 'false')
        triggers a logged error and proceeds with empty runtime parameters.
        """
        mock_path_exists.return_value = True
        # the saved params, read from params.json as the web server reads it
        self._private_folder_with(
            "params.json", orjson.dumps({"config_path": "/config", "params": {"optim_conf": {}}})
        )

        # Mock .read() for everything
        def aiofiles_side_effect(file, mode="r", *args, **kwargs):
            context_mock = AsyncMock()
            file_handle = AsyncMock()
            context_mock.__aenter__.return_value = file_handle
            log_content = (
                "2024-01-01 12:00:00,000 INFO >> Obtaining params\n"
                "2024-01-01 12:00:01,000 INFO >> Setting input data dict\n"
                "2024-01-01 12:00:02,000 INFO >> Performing optimization..."
            )
            file_handle.read.return_value = log_content
            return context_mock

        mock_file.side_effect = aiofiles_side_effect
        mock_set_input.return_value = {
            "params": {},
            "retrieve_hass_conf": {"continual_publish": False},
        }
        mock_optim.return_value = MagicMock()
        mock_get_inject.return_value = {
            "optim_status": "Optimal",
            "table1": "<div>Table</div>",
            "div1": "<div>Plot1</div>",
            "div2": "<div>Plot2</div>",
        }
        # Execute Test
        response = await self.client.post(
            "/action/dayahead-optim",
            data='{"perform_backtest": False}',
            headers={"Content-Type": "application/json"},
        )
        # Assertions
        self.assertEqual(response.status_code, 200)
        log_found = False
        for call in mock_logger.error.call_args_list:
            args, _ = call
            if args and "Error parsing runtime params JSON" in str(args[0]):
                log_found = True
                break
        self.assertTrue(log_found, "Expected error log message not found")
        # Verify downstream call received empty string/dict for runtime params
        call_args = mock_set_input.call_args
        # runtimeparams is the 4th argument (index 3)
        self.assertEqual(call_args[0][3], "{}")

    @patch("pathlib.Path.exists")
    @patch("emhass.web_server.aiofiles.open")
    @patch("emhass.web_server.set_input_data_dict", new_callable=AsyncMock)
    @patch("emhass.web_server.dayahead_forecast_optim", new_callable=AsyncMock)
    @patch("emhass.web_server.get_injection_dict")
    @patch("emhass.web_server.app.logger")
    async def test_action_valid_json(
        self,
        mock_logger,
        mock_get_inject,
        mock_optim,
        mock_set_input,
        mock_file,
        mock_path_exists,
    ):
        """Test that sending valid JSON works correctly."""
        mock_path_exists.return_value = True
        self._private_folder_with(
            "params.json", orjson.dumps({"config_path": "/config", "params": {"optim_conf": {}}})
        )

        # Reuse side effect
        def aiofiles_side_effect(file, mode="r", *args, **kwargs):
            context_mock = AsyncMock()
            file_handle = AsyncMock()
            context_mock.__aenter__.return_value = file_handle
            file_handle.read.return_value = "INFO >> Success"
            return context_mock

        mock_file.side_effect = aiofiles_side_effect
        mock_set_input.return_value = {
            "params": {},
            "retrieve_hass_conf": {"continual_publish": False},
        }
        mock_optim.return_value = MagicMock()
        mock_get_inject.return_value = {"optim_status": "Optimal"}
        # Execute Test with valid JSON
        valid_json_str = '{"perform_backtest": false}'
        response = await self.client.post(
            "/action/dayahead-optim",
            data=valid_json_str,
            headers={"Content-Type": "application/json"},
        )
        self.assertEqual(response.status_code, 200)
        # Verify no error was logged
        self.assertFalse(mock_logger.error.called)
        # Verify runtime params were passed correctly
        call_args = mock_set_input.call_args
        actual_arg = call_args[0][3]
        # Compare as dictionaries to ignore whitespace differences (e.g. " : " vs ":")
        self.assertEqual(orjson.loads(actual_arg), orjson.loads(valid_json_str))

    @patch("os.getenv")
    async def test_setup_paths(self, mock_getenv):
        # Configure env vars
        env_vars = {
            "DATA_PATH": "/env/data",
            "CONFIG_PATH": "/env/config.json",
            "OPTIONS_PATH": "/env/options.json",
            "ROOT_PATH": "/env/root",
            "DEFAULTS_PATH": "/env/defaults.json",
            "ASSOCIATIONS_PATH": "/env/assoc.csv",
            "LEGACY_CONFIG_PATH": "/env/legacy.yaml",
        }
        mock_getenv.side_effect = lambda key, default=None: env_vars.get(key, default)
        # Run the helper
        paths = await web_server._setup_paths()
        # Unpack results
        (config_path, options_path, defaults_path, assoc_path, legacy_path, root_path) = paths
        # Assertions: Compare against pathlib objects to handle OS separators automatically
        self.assertEqual(config_path, pathlib.Path("/env/config.json"))
        self.assertEqual(web_server.emhass_conf["data_path"], pathlib.Path("/env/data"))
        self.assertEqual(web_server.emhass_conf["root_path"], pathlib.Path("/env/root"))

    @patch("pathlib.Path.mkdir")
    @patch("os.path.isdir")
    def test_validate_data_path(self, mock_isdir, mock_mkdir):
        root = pathlib.Path("/root")
        # Case 1: Path exists (the default layout: DATA_PATH names it)
        web_server.emhass_conf["data_path"] = pathlib.Path("/existing/data")
        web_server.emhass_conf["private_path"] = pathlib.Path("/existing/data")
        web_server.emhass_conf.pop("input_path", None)
        mock_isdir.return_value = True
        web_server._validate_data_path(root)
        self.assertEqual(web_server.emhass_conf["data_path"], pathlib.Path("/existing/data"))
        # Case 2: Path missing, fallback to /data/ exists
        web_server.emhass_conf["data_path"] = pathlib.Path("/missing/data")
        web_server.emhass_conf["private_path"] = pathlib.Path("/missing/data")
        # isdir: the data folder -> False, /data/ -> True, then the private folder -> True
        mock_isdir.side_effect = [False, True, True]
        web_server._validate_data_path(root)
        self.assertEqual(web_server.emhass_conf["data_path"], pathlib.Path("/data"))
        # the private folder was the data folder, so it follows it
        self.assertEqual(web_server.emhass_conf["private_path"], pathlib.Path("/data"))
        # Case 3: Path missing, fallback missing -> create root/data
        web_server.emhass_conf["data_path"] = pathlib.Path("/missing/data")
        web_server.emhass_conf["private_path"] = pathlib.Path("/missing/data")
        mock_isdir.side_effect = [False, False, True]
        web_server._validate_data_path(root)
        self.assertEqual(web_server.emhass_conf["data_path"], root / "data/")
        self.assertEqual(web_server.emhass_conf["private_path"], root / "data/")
        mock_mkdir.assert_called()

    @patch("emhass.web_server.get_websocket_client")
    async def test_initialize_connections(self, mock_ws_client):
        # Re-enable logging for this test so assertLogs can capture output
        logger = logging.getLogger("emhass")
        original_level = logger.level
        logger.setLevel(logging.INFO)
        try:
            # Case 1: Websocket Enabled - Success
            params = {"retrieve_hass_conf": {"use_websocket": True}}
            await web_server._initialize_connections(params)
            mock_ws_client.assert_called()
            # Case 2: Websocket Enabled - Failure
            mock_ws_client.side_effect = ConnectionError("Connection fail")
            with self.assertRaises(ConnectionError):
                await web_server._initialize_connections(params)
            # Case 3: InfluxDB Enabled
            mock_ws_client.reset_mock()
            params = {"retrieve_hass_conf": {"use_websocket": False, "use_influxdb": True}}
            with self.assertLogs("emhass", level="INFO") as cm:
                await web_server._initialize_connections(params)
            self.assertTrue(any("InfluxDB mode enabled" in log for log in cm.output))
            mock_ws_client.assert_not_called()
            # Case 4: Neither (REST API)
            params = {"retrieve_hass_conf": {"use_websocket": False, "use_influxdb": False}}
            with self.assertLogs("emhass", level="INFO") as cm:
                await web_server._initialize_connections(params)
            self.assertTrue(any("using REST API" in log for log in cm.output))
        finally:
            # Restore original logging level
            logger.setLevel(original_level)

    @patch("emhass.web_server.build_config", new_callable=AsyncMock)
    @patch("os.getenv")
    async def test_build_configuration(self, mock_getenv, mock_build_config):
        # Setup paths
        c_path = pathlib.Path("config.json")
        l_path = pathlib.Path("legacy.yaml")
        d_path = pathlib.Path("defaults.json")
        # Test 1: Success Path
        mock_build_config.return_value = {"costfun": "profit", "logging_level": "WARNING"}
        # Mock getenv to return 'DEBUG' for LOGGING_LEVEL to trigger the debug branch
        mock_getenv.side_effect = lambda key, default=None: (
            "DEBUG" if key == "LOGGING_LEVEL" else default
        )
        config, costfun, log_level = await web_server._build_configuration(c_path, l_path, d_path)
        self.assertEqual(config["costfun"], "profit")
        self.assertEqual(log_level, "DEBUG")  # Overridden by env
        self.assertEqual(web_server.app.logger.level, logging.DEBUG)
        # Test 2: Failure Path (build_config returns False)
        mock_build_config.return_value = False
        with self.assertRaises(Exception) as context:
            await web_server._build_configuration(c_path, l_path, d_path)
        self.assertIn("Failed to find default config", str(context.exception))

    @patch("emhass.web_server.build_secrets", new_callable=AsyncMock)
    @patch("os.getenv")
    async def test_setup_secrets(self, mock_getenv, mock_build_secrets):
        mock_getenv.return_value = "/mock/secrets.yaml"
        # Return a mock emhass_conf and mock secrets dict
        mock_build_secrets.return_value = (
            web_server.emhass_conf,
            {"server_ip": "192.168.1.100", "test_key": "123"},
        )
        args = {"url": "http://ha", "key": "abc", "no_response": True}
        options_path = pathlib.Path("/mock/options.json")
        server_ip = await web_server._setup_secrets(args, options_path)
        self.assertEqual(server_ip, "192.168.1.100")
        self.assertEqual(web_server.params_secrets["test_key"], "123")
        # Ensure the global emhass_conf was updated with the secrets path
        self.assertEqual(web_server.emhass_conf["secrets_path"], pathlib.Path("/mock/secrets.yaml"))

    @patch("pathlib.Path.exists")
    @patch("emhass.web_server.aiofiles.open")
    async def test_load_injection_dict(self, mock_aio_open, mock_exists):
        # Test 1: File doesn't exist
        mock_exists.return_value = False
        result = await web_server._load_injection_dict()
        self.assertIsNone(result)
        # Test 2: File exists, read and parsed from the private folder
        mock_exists.return_value = True
        mock_data = {"test_injection": "data"}
        with tempfile.TemporaryDirectory() as tmp:
            folder = pathlib.Path(tmp)
            web_server.emhass_conf["data_path"] = folder
            web_server.emhass_conf["private_path"] = folder
            (folder / "injection_dict.json").write_bytes(orjson.dumps(mock_data))
            result = await web_server._load_injection_dict()
            self.assertEqual(result, mock_data)
            # Test 3: not a results page: treated as not there yet
            (folder / "injection_dict.json").write_bytes(b"[1, 2]")
            self.assertIsNone(await web_server._load_injection_dict())

    @patch("os.path.exists")
    @patch("emhass.web_server.replace_file", new_callable=AsyncMock)
    @patch("emhass.web_server.build_params", new_callable=AsyncMock)
    async def test_build_and_save_params(self, mock_build_params, mock_replace, mock_os_exists):
        config = {"some": "config"}
        c_path = pathlib.Path("/config.json")
        # Test 1: Success Path
        mock_build_params.return_value = {"optim_conf": {}}
        mock_os_exists.return_value = True
        params = await web_server._build_and_save_params(config, "cost", "INFO", c_path)
        self.assertEqual(params["optim_conf"]["costfun"], "cost")
        self.assertEqual(params["optim_conf"]["logging_level"], "INFO")
        self.mock_write_private.assert_called_once()
        # Test 2: build_params fails
        mock_build_params.return_value = False
        with self.assertRaises(Exception) as context:
            await web_server._build_and_save_params(config, "cost", "INFO", c_path)
        self.assertIn("error has occurred while building params", str(context.exception))
        # Test 3: data_path missing
        mock_build_params.return_value = {"optim_conf": {}}
        mock_os_exists.return_value = False
        with self.assertRaises(Exception) as context:
            await web_server._build_and_save_params(config, "cost", "INFO", c_path)
        self.assertIn("missing", str(context.exception))

    @patch("emhass.web_server.clear_file_log", new_callable=AsyncMock)
    @patch("emhass.web_server._ActionLogHandler")
    @patch("emhass.web_server.app.logger")
    async def test_configure_logging(self, mock_logger, mock_file_handler, mock_clear_log):
        # We test a few logging levels to ensure the if/elif block is fully covered
        levels_to_test = {
            "DEBUG": logging.DEBUG,
            "INFO": logging.INFO,
            "WARNING": logging.WARNING,
            "ERROR": logging.ERROR,
            "UNKNOWN": logging.DEBUG,  # The else block defaults to DEBUG
        }
        for level_str, expected_level in levels_to_test.items():
            await web_server._configure_logging(level_str)
            # Verify the patched logger received the correct setLevel call
            mock_logger.setLevel.assert_called_with(expected_level)
        # Ensure clear_file_log was called during setup
        self.assertEqual(mock_clear_log.call_count, len(levels_to_test))
        # Ensure file handler was attached
        self.assertTrue(mock_file_handler.called)
        # Ensure propagate was set to False on the mock, sparing our real logger!
        self.assertFalse(mock_logger.propagate)

    def test_cleanup_entities(self):
        # Notice this is a normal `def`, not `async def`, because _cleanup_entities is synchronous
        with tempfile.TemporaryDirectory() as tmp:
            data = pathlib.Path(tmp)
            web_server.emhass_conf["data_path"] = data
            web_server.emhass_conf["private_path"] = data
            # Test 1: Directory doesn't exist
            ent_path = web_server._cleanup_entities()
            self.assertEqual(ent_path, data / "entities")
            self.assertFalse(ent_path.exists())
            # Test 2: Directory exists, has files: both removed
            ent_path.mkdir()
            (ent_path / "sensor1.json").write_text("{}")
            (ent_path / "sensor2.json").write_text("{}")
            web_server._cleanup_entities()
            self.assertEqual(list(ent_path.iterdir()), [])

    @patch("emhass.web_server.aiofiles.open")
    @patch("os.path.exists")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_parameter_set_rejects_heat_topology_missing_id(
        self, mock_p2c, mock_build_params, mock_exists, mock_file
    ):
        """A source entry without an `id` must return the clean 400 validation
        message like any other invalid topology - not an unhandled 500 from an
        internal KeyError."""
        mock_exists.return_value = True
        f_defaults = AsyncMock()
        f_defaults.read.return_value = orjson.dumps({"default": 1})
        mock_file.return_value.__aenter__.return_value = f_defaults
        bad_topology = {
            "sources": [{"type": "gas", "efficiency": 0.9, "nominal_power": 1000}],
            "storage": [{"id": "dhw", "volume": 0.2}],
            "flows": [],
        }
        response = await self.client.post("/set-config", json={"heat_topology": bad_topology})
        self.assertEqual(response.status_code, 400)
        body = await response.get_json()
        self.assertIn("heat_topology is invalid", body[0])
        self.assertIn("id", body[0])
        mock_build_params.assert_not_called()
        mock_p2c.assert_not_called()

    @patch("emhass.web_server.aiofiles.open")
    @patch("os.path.exists")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_parameter_set_rejects_heat_topology_missing_efficiency(
        self, mock_p2c, mock_build_params, mock_exists, mock_file
    ):
        """A fuel source without `efficiency` must return the 400 validation message,
        not a 500 from a KeyError escaping the ValueError-only handler."""
        mock_exists.return_value = True
        f_defaults = AsyncMock()
        f_defaults.read.return_value = orjson.dumps({"default": 1})
        mock_file.return_value.__aenter__.return_value = f_defaults
        bad_topology = {
            "sources": [{"id": "gas", "type": "gas", "nominal_power": 20000}],
            "storage": [{"id": "dhw", "volume": 0.2}],
            "flows": [{"from": "gas", "to": "dhw"}],
        }
        response = await self.client.post("/set-config", json={"heat_topology": bad_topology})
        self.assertEqual(response.status_code, 400)
        body = await response.get_json()
        self.assertIn("heat_topology is invalid", body[0])
        self.assertIn("efficiency", body[0])
        mock_build_params.assert_not_called()

    @patch("emhass.web_server.aiofiles.open")
    @patch("os.path.exists")
    @patch("emhass.web_server.build_params")
    @patch("emhass.web_server.param_to_config")
    async def test_parameter_set_rejects_malformed_list_entries(
        self, mock_p2c, mock_build_params, mock_exists, mock_file
    ):
        """A string where a flow, consumer or group object is expected, or a
        non-string source type, must return the 400 validation message, not a
        500 from an AttributeError."""
        mock_exists.return_value = True
        f_defaults = AsyncMock()
        f_defaults.read.return_value = orjson.dumps({"default": 1})
        mock_file.return_value.__aenter__.return_value = f_defaults
        storage = [{"id": "dhw", "volume": 0.2}]
        gas = {"id": "gas", "type": "gas", "nominal_power": 20000, "efficiency": 0.9}
        for bad in (
            {"sources": [gas], "storage": storage, "flows": ["x"]},
            {"sources": [gas], "storage": storage, "consumers": ["x"]},
            {"sources": [gas], "storage": storage, "actuator_groups": ["x"]},
            {
                "sources": [{**gas, "type": 5}],
                "storage": storage,
                "flows": [{"from": "gas", "to": "dhw"}],
            },
            {
                "sources": [gas],
                "storage": storage,
                "flows": [{"from": "gas", "to": "dhw"}],
                "actuator_groups": [{"flows": [["gas"]], "mutual_exclusion": True}],
            },
            # Not an object at all: a list, or a JSON topology quoted as a string.
            [{"id": "gas"}],
            '{"sources": []}',
            # A number too large for a float (OverflowError in the compiler).
            {
                "sources": [{**gas, "nominal_power": 10**400}],
                "storage": storage,
                "flows": [{"from": "gas", "to": "dhw"}],
            },
            # A misspelled top-level key: it would compile to zero loads and
            # replace the configured ones.
            {"source": [gas]},
        ):
            with self.subTest(topology=bad):
                response = await self.client.post("/set-config", json={"heat_topology": bad})
                self.assertEqual(response.status_code, 400)
                body = await response.get_json()
                self.assertIn("heat_topology is invalid", body[0])
        mock_build_params.assert_not_called()


class TestAPIV1LastRun(unittest.IsolatedAsyncioTestCase):
    """Integration tests for GET /api/v1/last-run (AC-3)."""

    async def asyncSetUp(self):
        self.client = web_server.app.test_client()
        self.tmp_path = pathlib.Path(tempfile.mkdtemp())
        self.enterContext(patch.object(web_server, "emhass_conf", {"data_path": self.tmp_path}))
        self.enterContext(isolated_snapshot_state())

    async def test_api_v1_last_run_no_run(self):
        """GET before any optim returns 200 with status='no-run' and nullable fields."""
        import json

        from emhass import last_run

        last_run._cache = None

        resp = await self.client.get("/api/v1/last-run")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
        body = json.loads(await resp.get_data())
        self.assertEqual(body["status"], "no-run")
        self.assertIsNone(body["timestamp"])
        self.assertIsNone(body["action"])
        self.assertIsNone(body["stage_times"])
        self.assertIsNone(body["duration_total_seconds"])
        self.assertIsNone(body["infeasible"])
        self.assertIsNone(body["error_message"])
        self.assertIn("emhass_version", body)
        self.assertIn("schema_version", body)

    async def test_api_v1_last_run_after_record(self):
        """After last_run.record() runs, GET returns the snapshot with status='ok'."""
        import json

        from emhass import last_run

        last_run._cache = None
        last_run.record(
            self.tmp_path,
            action="naive-mpc-optim",
            stage_times={"pv_forecast": 1.2, "load_forecast": 0.5},
            optim_status="Optimal",
            infeasible=False,
            duration_total_seconds=3.7,
            schema_version="1.0",
        )

        resp = await self.client.get("/api/v1/last-run")
        self.assertEqual(resp.status_code, 200)
        body = json.loads(await resp.get_data())
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["action"], "naive-mpc-optim")
        self.assertEqual(body["stage_times"], {"pv_forecast": 1.2, "load_forecast": 0.5})
        self.assertEqual(body["duration_total_seconds"], 3.7)
        self.assertFalse(body["infeasible"])

    async def test_api_v1_last_run_infeasible(self):
        """Infeasible solver result is surfaced as status='infeasible' with infeasible flag."""
        import json

        from emhass import last_run

        last_run._cache = None
        last_run.record(
            self.tmp_path,
            action="dayahead-optim",
            stage_times={"optim_solve": 2.1},
            optim_status="Infeasible",
            infeasible=True,
            duration_total_seconds=2.5,
            schema_version="1.0",
        )

        resp = await self.client.get("/api/v1/last-run")
        self.assertEqual(resp.status_code, 200)
        body = json.loads(await resp.get_data())
        self.assertEqual(body["status"], "infeasible")
        self.assertEqual(body["action"], "dayahead-optim")
        self.assertIs(body["infeasible"], True)
        self.assertIsNone(body["error_message"])

    async def test_api_v1_last_run_error(self):
        """Unknown / non-Optimal-non-Infeasible status is surfaced as status='error'."""
        import json

        from emhass import last_run

        last_run._cache = None
        last_run.record(
            self.tmp_path,
            action="perfect-optim",
            stage_times={},
            optim_status="Unknown",
            infeasible=False,
            duration_total_seconds=0.5,
            schema_version="1.0",
            error_message="Solver failed to converge",
        )

        resp = await self.client.get("/api/v1/last-run")
        self.assertEqual(resp.status_code, 200)
        body = json.loads(await resp.get_data())
        self.assertEqual(body["status"], "error")
        self.assertEqual(body["error_message"], "Solver failed to converge")


class TestAPIV1Plan(unittest.IsolatedAsyncioTestCase):
    """Integration tests for GET /api/v1/plan (AC-6)."""

    async def asyncSetUp(self):
        self.client = web_server.app.test_client()
        self.tmp_path = pathlib.Path(tempfile.mkdtemp())
        self.enterContext(patch.object(web_server, "emhass_conf", {"data_path": self.tmp_path}))
        self.enterContext(isolated_snapshot_state())

    async def test_api_v1_plan_no_run(self):
        """GET before any optim returns 200 with status='no-run' and null plan."""
        import json

        resp = await self.client.get("/api/v1/plan")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("Cache-Control"), "no-store")
        body = json.loads(await resp.get_data())
        self.assertEqual(body["status"], "no-run")
        self.assertIsNone(body["generated_at"])
        self.assertIsNone(body["plan"])
        self.assertIn("emhass_schema_version", body)

    async def test_api_v1_plan_after_record(self):
        """After plan_store.record() runs, GET returns the plan with status='ok'."""
        import json

        from emhass import plan_store

        plan_store.record(
            self.tmp_path,
            plan=[{"timestamp": "2026-06-17T00:00:00Z", "P_Load": 100.0}],
            generated_at="2026-06-17T00:00:05Z",
            schema_version="1.0",
        )

        resp = await self.client.get("/api/v1/plan")
        self.assertEqual(resp.status_code, 200)
        body = json.loads(await resp.get_data())
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["generated_at"], "2026-06-17T00:00:05Z")
        self.assertEqual(body["emhass_schema_version"], "1.0")
        self.assertEqual(body["plan"][0]["P_Load"], 100.0)


class TestHealthVerdict(unittest.TestCase):
    """Unit tests for the pure _health_verdict helper (AC-4). Recency-only."""

    def test_no_run_is_degraded_503(self):
        self.assertEqual(web_server._health_verdict(has_run=False, stale=False), ("degraded", 503))

    def test_stale_run_is_degraded_503(self):
        self.assertEqual(web_server._health_verdict(has_run=True, stale=True), ("degraded", 503))

    def test_fresh_run_is_ok_200(self):
        self.assertEqual(web_server._health_verdict(has_run=True, stale=False), ("ok", 200))


class TestHealthz(unittest.IsolatedAsyncioTestCase):
    """Integration tests for GET /healthz (AC-4)."""

    async def asyncSetUp(self):
        self.client = web_server.app.test_client()
        self.enterContext(
            patch.object(web_server, "emhass_conf", {"data_path": pathlib.Path(tempfile.mkdtemp())})
        )
        # before_serving may not run under test_client(); set boot_ts explicitly
        self.enterContext(patch.dict(web_server.app.config, {"boot_ts": "2026-05-29T08:00:00Z"}))

    def _snap(self, status="ok", ts="2026-05-29T09:55:00Z"):
        return {
            "status": status,
            "timestamp": ts,
            "action": "dayahead-optim",
            "stage_times": {},
            "duration_total_seconds": 1.0,
            "emhass_version": "0.17.5",
            "schema_version": "1.0",
            "infeasible": status == "infeasible",
            "error_message": None,
        }

    @patch("emhass.web_server.last_run.emhass_version", return_value="0.17.5")
    @patch("emhass.web_server.last_run.read")
    async def test_ok_when_run_exists(self, mock_read, _mock_ver):
        mock_read.return_value = self._snap()
        resp = await self.client.get("/healthz")
        self.assertEqual(resp.status_code, 200)
        body = await resp.get_json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["last_run_ts"], "2026-05-29T09:55:00Z")
        self.assertEqual(body["last_run_status"], "ok")
        self.assertEqual(body["boot_ts"], "2026-05-29T08:00:00Z")

    @patch("emhass.web_server.last_run.emhass_version", return_value="0.17.5")
    @patch("emhass.web_server.last_run.read", return_value=None)
    async def test_no_run_is_degraded_503(self, _mock_read, _mock_ver):
        resp = await self.client.get("/healthz")
        self.assertEqual(resp.status_code, 503)
        body = await resp.get_json()
        self.assertEqual(body["status"], "degraded")
        self.assertIsNone(body["last_run_ts"])
        self.assertIsNone(body["last_run_status"])

    @patch("emhass.web_server.last_run.emhass_version", return_value="0.17.5")
    @patch("emhass.web_server.last_run.is_recent", return_value=False)
    @patch("emhass.web_server.last_run.read")
    async def test_stale_with_threshold_is_503(self, mock_read, _mock_recent, _mock_ver):
        mock_read.return_value = self._snap(ts="2020-01-01T00:00:00Z")
        resp = await self.client.get("/healthz?max_age_seconds=60")
        self.assertEqual(resp.status_code, 503)
        body = await resp.get_json()
        self.assertEqual(body["status"], "degraded")

    @patch("emhass.web_server.last_run.emhass_version", return_value="0.17.5")
    @patch("emhass.web_server.last_run.is_recent", return_value=True)
    @patch("emhass.web_server.last_run.read")
    async def test_fresh_with_threshold_is_200(self, mock_read, _mock_recent, _mock_ver):
        mock_read.return_value = self._snap()
        resp = await self.client.get("/healthz?max_age_seconds=999999")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual((await resp.get_json())["status"], "ok")

    @patch("emhass.web_server.last_run.emhass_version", return_value="0.17.5")
    @patch("emhass.web_server.last_run.read")
    async def test_infeasible_last_run_is_still_healthy(self, mock_read, _mock_ver):
        # correctness != health: an infeasible solve must NOT flip to 503
        mock_read.return_value = self._snap(status="infeasible")
        resp = await self.client.get("/healthz")
        self.assertEqual(resp.status_code, 200)
        body = await resp.get_json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["last_run_status"], "infeasible")

    @patch("emhass.web_server.last_run.emhass_version", return_value="0.17.5")
    @patch("emhass.web_server.last_run.read")
    async def test_invalid_threshold_is_ignored(self, mock_read, _mock_ver):
        mock_read.return_value = self._snap()
        resp = await self.client.get("/healthz?max_age_seconds=abc")
        self.assertEqual(resp.status_code, 200)  # graceful-ignore, falls back to existence check
        self.assertEqual((await resp.get_json())["status"], "ok")

    @patch("emhass.web_server.last_run.emhass_version", return_value="0.17.5")
    @patch("emhass.web_server.last_run.read")
    async def test_versions_block_and_headers(self, mock_read, _mock_ver):
        mock_read.return_value = self._snap()
        resp = await self.client.get("/healthz")
        body = await resp.get_json()
        self.assertEqual(set(body["versions"].keys()), {"emhass", "python", "schema_version"})
        self.assertEqual(body["versions"]["emhass"], "0.17.5")
        self.assertEqual(resp.headers["Cache-Control"], "no-store")
        self.assertEqual(resp.headers["Content-Type"], "application/json")


class TestBootTs(unittest.IsolatedAsyncioTestCase):
    """Proves before_serving captures an ISO-8601 Z boot_ts even if init fails (AC-4).

    Calls before_serving() directly with a failing initialize() rather than running
    the real lifespan: this tests Decision #3 (boot_ts is set before the try block, so
    it survives an init failure) without invoking the real logging setup, which would
    mutate global "emhass" logger state and leak into other tests.
    """

    @patch("emhass.web_server._configure_api_auth", new_callable=AsyncMock)
    @patch("emhass.web_server.initialize", new_callable=AsyncMock)
    async def test_before_serving_sets_boot_ts_even_if_initialize_fails(
        self, mock_init, _mock_auth
    ):
        mock_init.side_effect = RuntimeError("init boom")
        # before_serving sets boot_ts; patch.dict removes it again afterwards
        self.enterContext(patch.dict(web_server.app.config))
        web_server.app.config.pop("boot_ts", None)
        await web_server.before_serving()  # before_serving catches the init error and continues
        boot_ts = web_server.app.config.get("boot_ts")
        self.assertIsNotNone(boot_ts)
        self.assertRegex(boot_ts, r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


class TestHealthzSchema(unittest.TestCase):
    """The /healthz response JSON Schema doc exists and is well-formed (AC-4)."""

    def test_schema_file_is_valid_json_with_required_props(self):
        import json
        from pathlib import Path

        schema_path = Path(__file__).resolve().parents[1] / "docs" / "api" / "healthz.schema.json"
        self.assertTrue(schema_path.exists(), f"missing {schema_path}")
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertIn("$schema", schema)
        top_level = {"status", "boot_ts", "last_run_ts", "last_run_status", "versions"}
        version_keys = {"emhass", "python", "schema_version"}
        props = schema["properties"]
        for key in top_level:
            self.assertIn(key, props)
        self.assertEqual(set(props["versions"]["properties"].keys()), version_keys)
        # required must list the contract keys, else a property is silently optional
        self.assertTrue(top_level.issubset(schema["required"]))
        self.assertTrue(version_keys.issubset(props["versions"]["required"]))


class TestThermalCalibrationAndUiMetadata(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = web_server.app.test_client()
        self.enterContext(
            patch.dict(web_server.emhass_conf, {"data_path": pathlib.Path("/tmp/test_data")})
        )

    @patch("emhass.web_server._save_injection_dict", new_callable=AsyncMock)
    @patch("emhass.web_server.get_injection_dict_thermal_calibration", return_value={"title": "ok"})
    @patch("emhass.web_server.compute_thermal_model_calibration", new_callable=AsyncMock)
    @patch("emhass.web_server._load_params_and_runtime", new_callable=AsyncMock)
    async def test_action_thermal_model_calibration_success_and_error(
        self, mock_load, mock_calib, mock_inj, mock_save
    ):
        mock_load.return_value = ("{}", "profit", "{}")
        mock_calib.return_value = {"best_params": {}}
        resp = await self.client.post("/action/thermal-model-calibration", json={})
        self.assertEqual(resp.status_code, 200)
        mock_save.assert_awaited_once()

        mock_calib.side_effect = ValueError("bad sense")
        resp_err = await self.client.post("/action/thermal-model-calibration", json={})
        self.assertEqual(resp_err.status_code, 400)
        self.assertIn("bad sense", await resp_err.get_data(as_text=True))

    @patch("emhass.web_server.last_run.read")
    def test_attach_ui_metadata_populates_load_history_quantiles_and_stages(self, mock_read):
        idx = pd.date_range("2026-11-19 00:00", periods=4, freq="30min", tz="UTC")
        opt_res = pd.DataFrame({"P_PV": [0.0, 100.0, 200.0, 0.0]}, index=idx)
        df_hist = pd.DataFrame(
            {"sensor.power_load_no_var_loads_positive": [400.0, 420.0, 410.0, 430.0]},
            index=idx - pd.Timedelta(days=1),
        )

        class _Fcst:
            last_pv_quantiles = {
                "p50": pd.Series([0.0, 100.0, 200.0, 0.0], index=idx),
                "p10": [0.0, 70.0, 140.0, 0.0],
                "p90": None,
                "bias": 0.3,
                "source": "solcast",
            }

        # Persisted snapshot from a different action must not override current stage_times
        mock_read.return_value = {
            "status": "ok",
            "action": "old-action",
            "stage_times": {"pv_forecast": 9.9},
            "duration_total_seconds": 9.9,
        }
        web_server._attach_ui_metadata(
            opt_res,
            {
                "optim_conf": {
                    "set_use_pv": True,
                    "set_nodischarge_to_grid": True,
                    "is_electric_load": [True, False],
                },
                "retrieve_hass_conf": {"optimization_time_step": pd.Timedelta(minutes=15)},
                "df_input_data": df_hist,
                "fcst": _Fcst(),
                "stage_times": {"pv_forecast": 0.1, "optim_solve.build": 0.05, "optim_solve": 0.2},
            },
            action_name="dayahead-optim",
        )
        meta = opt_res.attrs["emhass_ui_meta"]
        self.assertEqual(meta["optimization_time_step_hours"], 0.25)
        self.assertEqual(meta["last_run"]["action"], "dayahead-optim")
        self.assertAlmostEqual(meta["last_run"]["duration_total_seconds"], 0.3, places=4)
        self.assertIsNotNone(meta["load_history_series"])
        self.assertEqual(len(meta["pv_quantiles"]["timestamps"]), 4)
        self.assertIsNone(meta["pv_quantiles"]["p90"])

        # Matching persisted snapshot is reused; numeric step in minutes is also converted
        mock_read.return_value = {
            "status": "ok",
            "action": "dayahead-optim",
            "stage_times": {"pv_forecast": 0.1},
            "duration_total_seconds": 0.12,
        }
        web_server._attach_ui_metadata(
            opt_res,
            {
                "optim_conf": {},
                "retrieve_hass_conf": {"optimization_time_step": 30},
                "stage_times": {"pv_forecast": 0.1},
            },
            action_name="dayahead-optim",
        )
        meta2 = opt_res.attrs["emhass_ui_meta"]
        self.assertEqual(meta2["optimization_time_step_hours"], 0.5)
        self.assertEqual(meta2["last_run"]["duration_total_seconds"], 0.12)


class TestRuntimeParametersLog(unittest.IsolatedAsyncioTestCase):
    """The runtime parameters are logged as JSON, so they can be pasted back into
    the web UI to replay a run (#468)."""

    BODY = {
        "load_cost_forecast": [0.3091, 0.3287],
        "prediction_horizon": 32,
        "soc_init": 0.43,
        "set_use_battery": True,
        "def_total_hours": [0],
        "sensor_power_load_no_var_loads": "sensor.küche_load",
        "list_hp_periods": None,
    }

    async def logged_params(self, body):
        logger = logging.getLogger("test_runtime_parameters_log")
        with patch.object(
            web_server, "_load_params", AsyncMock(return_value=({"optim_conf": {}}, "profit"))
        ):
            async with web_server.app.test_request_context(
                "/action/naive-mpc-optim", method="POST", json=body
            ):
                with self.assertLogs(logger, level="INFO") as logs:
                    await web_server._load_params_and_runtime(
                        web_server.request, web_server.emhass_conf, logger
                    )
        prefix = "Passed runtime parameters: "
        lines = [r.getMessage() for r in logs.records if r.getMessage().startswith(prefix)]
        self.assertEqual(len(lines), 1)
        return lines[0].removeprefix(prefix)

    async def test_runtime_parameters_are_logged_as_json(self):
        logged = await self.logged_params(self.BODY)
        self.assertEqual(orjson.loads(logged), self.BODY)
        self.assertIn('"set_use_battery": true', logged)
        self.assertIn('"sensor.küche_load"', logged)

    async def test_json_log_line_stays_one_escaped_line(self):
        hostile = "x\r\nERROR - forged\x1b[31m\x7f  \x85\t\x00‮"
        logged = await self.logged_params({"note": hostile})
        self.assertEqual(orjson.loads(logged), {"note": hostile})
        for special in ("\r", "\n", "\x1b", "\x7f", " ", " ", "\x85", "\t", "\x00"):
            self.assertNotIn(special, logged)
        self.assertNotIn("‮", logged)


class TestContinualPublishStart(unittest.IsolatedAsyncioTestCase):
    """The continual_publish loop starts only when it is on in the saved
    configuration; a runtime false still skips it for that run."""

    RUN_ONLY = "continual_publish is set for this run only"

    async def started(self, saved: bool, runtime: bool) -> bool:
        params = orjson.dumps({"retrieve_hass_conf": {"continual_publish": saved}}).decode()
        rh = MagicMock()
        rh.close = AsyncMock()
        input_data_dict = {"retrieve_hass_conf": {"continual_publish": runtime}, "rh": rh}
        with (
            patch.object(
                web_server,
                "_load_params_and_runtime",
                AsyncMock(return_value=(params, "profit", "{}")),
            ),
            patch.object(
                web_server, "set_input_data_dict", AsyncMock(return_value=input_data_dict)
            ),
            patch.object(
                web_server, "_handle_action_dispatch", AsyncMock(return_value=("ok", 200))
            ),
            patch.object(web_server, "check_file_log", AsyncMock(return_value=False)),
            patch.object(web_server, "continual_publish_thread", []),
            patch.object(web_server.app, "add_background_task") as add_task,
        ):
            async with web_server.app.test_request_context(
                "/action/publish-data", method="POST", json={}
            ):
                response = await web_server._action_call_unlocked("publish-data")
        self.assertEqual(response.status_code, 200)
        return add_task.called

    async def test_a_runtime_true_does_not_start_the_loop(self):
        self.assertFalse(await self.started(saved=False, runtime=True))

    async def test_a_runtime_false_skips_the_loop(self):
        self.assertFalse(await self.started(saved=True, runtime=False))

    async def test_the_saved_setting_starts_the_loop(self):
        self.assertTrue(await self.started(saved=True, runtime=True))

    async def logged(self, saved: bool, runtime: bool) -> str:
        with self.assertLogs(web_server.app.logger, level="INFO") as cm:
            await self.started(saved=saved, runtime=runtime)
        return "\n".join(cm.output)

    async def test_a_runtime_true_says_the_loop_needs_the_saved_setting(self):
        self.assertEqual((await self.logged(saved=False, runtime=True)).count(self.RUN_ONLY), 1)

    async def test_no_run_only_line_when_the_saved_setting_is_on(self):
        self.assertNotIn(self.RUN_ONLY, await self.logged(saved=True, runtime=True))

    def test_the_saved_setting_is_off_when_absent(self):
        for params in ({}, {"retrieve_hass_conf": {}}, {"retrieve_hass_conf": None}):
            with self.subTest(params=params):
                self.assertFalse(web_server._saved_continual_publish(orjson.dumps(params).decode()))


class TestLaunchAddressLog(unittest.IsolatedAsyncioTestCase):
    """The start-up log names the address the server listens on."""

    async def run_initialize(self, server_ip, gunicorn, ip_env=None):
        env = {"PORT": "5000", "LOGGING_LEVEL": "INFO"}
        if ip_env is not None:
            env["IP"] = ip_env
        modules = {"gunicorn": MagicMock()} if gunicorn else {}
        # initialize() sets the level of the app's own logger
        original_level = web_server.app.logger.level
        paths = (pathlib.Path("c.json"),) * 6
        with (
            patch.dict(sys.modules, modules),
            patch.dict(os.environ, env),
            patch.dict(web_server.params_secrets, {"hass_url": "http://ha.invalid:8123"}),
            patch.dict(web_server.emhass_conf, {"config_path": "c", "data_path": "d"}),
            patch.object(web_server, "entity_path", pathlib.Path()),
            patch.object(web_server, "injection_dict", {}),
            patch.object(web_server, "continual_publish_thread", []),
            patch.object(web_server, "_setup_paths", AsyncMock(return_value=paths)),
            patch.object(web_server, "_setup_secrets", AsyncMock(return_value=server_ip)),
            patch.object(web_server.api_auth, "log_status"),
            patch.object(
                web_server, "_build_configuration", AsyncMock(return_value=({}, "profit", "INFO"))
            ),
            patch.object(web_server, "_validate_data_path"),
            patch.object(web_server, "_load_injection_dict", AsyncMock(return_value={})),
            patch.object(web_server, "_build_and_save_params", AsyncMock(return_value={})),
            patch.object(web_server, "_configure_logging", AsyncMock()),
            patch.object(web_server, "_cleanup_entities", return_value=pathlib.Path()),
            patch.object(web_server, "_initialize_connections", AsyncMock()),
        ):
            if not gunicorn:
                sys.modules.pop("gunicorn", None)
            if ip_env is None:
                os.environ.pop("IP", None)
            try:
                with self.assertLogs(web_server.app.logger, level="INFO") as cm:
                    await web_server.initialize({})
            finally:
                web_server.app.logger.setLevel(original_level)
        return [r.getMessage() for r in cm.records if "Launching" in r.getMessage()], [
            r.getMessage() for r in cm.records if r.levelno == logging.WARNING
        ]

    async def test_gunicorn_logs_the_ip_env_bind(self):
        launch, warnings = await self.run_initialize("192.0.2.5", gunicorn=True, ip_env="0.0.0.0")
        self.assertEqual(launch, ["Launching the emhass webserver at: http://0.0.0.0:5000"])
        self.assertTrue(any("server_ip is 192.0.2.5" in w for w in warnings), warnings)

    async def test_gunicorn_default_has_no_warning(self):
        launch, warnings = await self.run_initialize("0.0.0.0", gunicorn=True, ip_env="0.0.0.0")
        self.assertEqual(launch, ["Launching the emhass webserver at: http://0.0.0.0:5000"])
        self.assertFalse(any("server_ip" in w for w in warnings), warnings)

    async def test_gunicorn_ip_env_with_server_ip_unset_has_no_warning(self):
        # server_ip falls back to 0.0.0.0 when it is not set
        launch, warnings = await self.run_initialize("0.0.0.0", gunicorn=True, ip_env="127.0.0.1")
        self.assertEqual(launch, ["Launching the emhass webserver at: http://127.0.0.1:5000"])
        self.assertFalse(any("server_ip" in w for w in warnings), warnings)

    async def test_gunicorn_ip_env_equal_to_server_ip_has_no_warning(self):
        launch, warnings = await self.run_initialize("192.0.2.5", gunicorn=True, ip_env="192.0.2.5")
        self.assertEqual(launch, ["Launching the emhass webserver at: http://192.0.2.5:5000"])
        self.assertFalse(any("server_ip" in w for w in warnings), warnings)

    async def test_gunicorn_without_ip_env_listens_on_all_interfaces(self):
        launch, warnings = await self.run_initialize("192.0.2.5", gunicorn=True)
        self.assertEqual(launch, ["Launching the emhass webserver at: http://0.0.0.0:5000"])
        self.assertTrue(any("server_ip is 192.0.2.5" in w for w in warnings), warnings)

    async def test_gunicorn_empty_ip_env_listens_on_all_interfaces(self):
        launch, _ = await self.run_initialize("0.0.0.0", gunicorn=True, ip_env="")
        self.assertEqual(launch, ["Launching the emhass webserver at: http://0.0.0.0:5000"])

    async def test_run_directly_logs_server_ip(self):
        launch, warnings = await self.run_initialize("127.0.0.1", gunicorn=False)
        self.assertEqual(launch, ["Launching the emhass webserver at: http://127.0.0.1:5000"])
        self.assertFalse(any("server_ip" in w for w in warnings), warnings)

    async def test_initialize_logs_development_version_when_unknown(self):
        with patch("emhass.web_server.last_run.emhass_version", return_value="unknown"):
            launch, _ = await self.run_initialize("127.0.0.1", gunicorn=False)
        self.assertEqual(launch, ["Launching the emhass webserver at: http://127.0.0.1:5000"])


GUNICORN_CONF = pathlib.Path(web_server.__file__).parents[2] / "gunicorn.conf.py"


class TestNoRestartByRequestCount(unittest.TestCase):
    """The request count takes requests without credentials too, so by default
    it restarts nothing."""

    def test_no_request_limit_unless_asked_for(self):
        with patch.dict(os.environ):
            os.environ.pop("MAX_REQUESTS", None)
            self.assertEqual(runpy.run_path(str(GUNICORN_CONF))["max_requests"], 0)
            os.environ["MAX_REQUESTS"] = "500"
            self.assertEqual(runpy.run_path(str(GUNICORN_CONF))["max_requests"], 500)

    def test_the_uvicorn_worker_gets_a_limit_it_never_reaches(self):
        try:  # gunicorn cannot be imported on Windows
            from gunicorn.arbiter import Arbiter  # noqa: F401
            from gunicorn.config import Config
        except ImportError as exc:
            self.skipTest(f"gunicorn is not importable here: {exc}")
        # not part of the skip: the container starts with this worker class
        from uvicorn.workers import UvicornWorker

        with patch.dict(os.environ):
            os.environ.pop("MAX_REQUESTS", None)
            conf = runpy.run_path(str(GUNICORN_CONF))
        # the worker takes over uvicorn's loggers; give them back afterwards
        for name in ("uvicorn.error", "uvicorn.access"):
            logger = logging.getLogger(name)
            self.enterContext(patch.object(logger, "handlers", logger.handlers[:]))
            self.enterContext(patch.object(logger, "propagate", logger.propagate))
            self.addCleanup(logger.setLevel, logger.level)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Config()
            cfg.set("max_requests", conf["max_requests"])
            cfg.set("max_requests_jitter", conf["max_requests_jitter"])
            cfg.set("worker_tmp_dir", tmp)
            worker = UvicornWorker(1, os.getpid(), [], None, 30, cfg, cfg.logger_class(cfg))
            try:
                # uvicorn stops a worker once its request count reaches this
                self.assertEqual(worker.config.limit_max_requests, sys.maxsize)
            finally:
                worker.tmp.close()


class TestActionLogStaysShort(unittest.TestCase):
    """The action log is read whole after every action, and only a start of the
    server empties it: its handler keeps the end of it."""

    def setUp(self):
        self.enterContext(patch.object(web_server, "ACTION_LOG_MAX_BYTES", 4000))
        self.enterContext(patch.object(web_server, "ACTION_LOG_KEEP_BYTES", 1000))
        self.path = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory())) / "log.txt"
        self.handler = web_server._ActionLogHandler(str(self.path))
        self.handler.setFormatter(logging.Formatter("%(levelname)s - %(message)s"))
        self.addCleanup(self.handler.close)
        self.logger = logging.Logger("action-log-test")
        self.logger.addHandler(self.handler)

    def test_a_short_log_is_left_alone(self):
        for number in range(20):
            self.logger.info("line %03d", number)
        lines = self.path.read_text().splitlines()
        self.assertEqual(lines, [f"INFO - line {n:03d}" for n in range(20)])

    def test_past_the_limit_only_whole_lines_from_the_end_are_kept(self):
        sizes = []
        for number in range(2000):
            self.logger.info("line %04d", number)
            sizes.append(self.path.stat().st_size)
        self.assertLessEqual(max(sizes), 4000 + len("INFO - line 0000\r\n"))
        self.assertLess(min(sizes[1000:]), 1100)  # it was cut back, more than once
        content = self.path.read_bytes()
        self.assertNotIn(b"\x00", content)  # appended at the new end, no hole left behind
        lines = content.decode().splitlines()
        numbers = [int(line.removeprefix("INFO - line ")) for line in lines]
        # every line kept is whole, in order, and the run ends with the last record
        self.assertEqual(numbers, list(range(numbers[0], 2000)))
        self.assertGreater(numbers[0], 0)

    def test_a_newest_record_longer_than_what_is_kept_is_kept_whole(self):
        for number in range(200):
            self.logger.info("line %04d", number)
        self.logger.info(" >> Performing x...")
        self.logger.error("x" * 6000)
        lines = self.path.read_text().splitlines()
        # the record whole, and its action's line with whole lines before it
        self.assertEqual(lines[-1], "ERROR - " + "x" * 6000)
        self.assertEqual(lines[-2], "INFO -  >> Performing x...")
        numbers = [int(line.removeprefix("INFO - line ")) for line in lines[:-2]]
        self.assertEqual(numbers, list(range(numbers[0], 200)))
        self.assertLessEqual(len("\n".join(lines[:-1]).encode()) + 2, 1000)
        self.logger.info("after")  # the next record cuts it, as any other
        self.assertEqual(self.path.read_text().splitlines(), ["INFO - after"])

    def test_a_long_record_in_a_short_log_keeps_all_before_it(self):
        self.logger.info("first")
        self.logger.error("x" * 6000)
        self.assertEqual(
            self.path.read_text().splitlines(), ["INFO - first", "ERROR - " + "x" * 6000]
        )

    def test_a_cut_that_fails_loses_no_record(self):
        # The cut opens the file again (open_for_update, never through a link in a shared
        # layout); that open fails
        with patch.object(
            web_server._ActionLogHandler, "open_for_update", side_effect=OSError("no")
        ):
            for number in range(600):
                self.logger.info("line %04d", number)
        self.assertEqual(len(self.path.read_text().splitlines()), 600)
        self.logger.info("line 0600")  # the next record cuts it
        lines = self.path.read_text().splitlines()
        self.assertLess(len(lines), 600)
        self.assertEqual(lines[-1], "INFO - line 0600")


class TestActionLogReaders(unittest.IsolatedAsyncioTestCase):
    """A read that overlaps a cut of the log can see bytes that do not decode."""

    async def test_undecodable_bytes_do_not_stop_a_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = pathlib.Path(tmp) / web_server.action_log_str
            log_file.write_bytes(
                # \x81 decodes neither as UTF-8 nor as cp1252 (Windows' default)
                b"INFO - web_server -  >> Performing x...\n\x81\xff\nERROR - web_server - boom\n"
            )
            with patch.object(web_server, "emhass_conf", {"data_path": pathlib.Path(tmp)}):
                self.assertTrue(await web_server.check_file_log())
                self.assertTrue(await web_server.check_file_log(" >> Performing x"))
                lines = await web_server.grab_log(" >> Performing x")
        self.assertEqual(len(lines), 3)
        self.assertEqual(lines[-1], "ERROR - web_server - boom")


class TestActionLogCutsAreKnown(unittest.IsolatedAsyncioTestCase):
    """A cut of the action log can take an action's line, or its error, with an older
    record. The readers must still see the action's lines and report its error."""

    def setUp(self):
        self.enterContext(patch.object(web_server, "ACTION_LOG_MAX_BYTES", 4000))
        self.enterContext(patch.object(web_server, "ACTION_LOG_KEEP_BYTES", 1000))
        tmp = pathlib.Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(web_server, "emhass_conf", {"data_path": tmp}))
        self.path = tmp / web_server.action_log_str
        self.handler = web_server._ActionLogHandler(str(self.path))
        self.handler.setFormatter(logging.Formatter("%(levelname)s - %(name)s - %(message)s"))
        self.addCleanup(self.handler.close)
        self.logger = web_server.app.logger
        self.enterContext(patch.object(self.logger, "handlers", [self.handler]))
        self.enterContext(patch.object(self.logger, "propagate", False))
        self.addCleanup(self.logger.setLevel, self.logger.level)
        self.set_level(logging.INFO)

    def set_level(self, level):
        self.logger.setLevel(level)
        self.handler.setLevel(level)

    async def test_a_long_multi_line_error_is_kept_whole_with_its_action_line(self):
        for number in range(150):
            self.logger.info("line %04d", number)
        self.logger.info(" >> Performing dayahead-optim...")
        self.logger.error("failed:\n" + "\n".join(f"row {n:02d} " + "v" * 40 for n in range(40)))
        lines = self.path.read_text().splitlines()
        self.assertIn("ERROR - emhass.web_server - failed:", lines)
        self.assertIn("INFO - emhass.web_server -  >> Performing dayahead-optim...", lines)
        self.assertTrue(await web_server.check_file_log(" >> "))
        log = await web_server.grab_log(" >> ")
        self.assertTrue(log[0].endswith(" >> Performing dayahead-optim..."))

    async def test_an_error_after_a_long_record_is_still_reported(self):
        self.logger.info(" >> Obtaining params: ")
        self.logger.info("Passed runtime parameters: " + "p" * 6000)
        self.logger.error("Unable to read the runtime parameters")
        # the long record went, and the action's line with it
        self.assertEqual(
            self.path.read_text().splitlines(),
            ["ERROR - emhass.web_server - Unable to read the runtime parameters"],
        )
        self.assertTrue(await web_server.check_file_log(" >> Obtaining params: "))
        self.assertEqual(
            await web_server.grab_log(" >> Obtaining params: "),
            ["ERROR - emhass.web_server - Unable to read the runtime parameters"],
        )

    async def test_an_error_cut_by_later_lines_is_still_reported(self):
        self.cut_after_an_error(" >> Performing x...")
        self.assertFalse(
            any(line.startswith("ERROR") for line in self.path.read_text().splitlines())
        )
        self.assertTrue(await web_server.check_file_log(" >> "))
        self.assertTrue(await web_server.check_file_log(" >> Performing x..."))
        # the next action starts clean
        self.logger.info(" >> Performing y...")
        self.logger.info("fine")
        self.assertFalse(await web_server.check_file_log(" >> "))

    async def test_at_warning_level_an_old_error_fails_no_later_action(self):
        self.set_level(logging.WARNING)
        self.logger.error("an old error")
        for number in range(400):
            self.logger.warning("warning %04d", number)
        self.logger.info(" >> Performing x...")  # not written at this level
        self.assertFalse(await web_server.check_file_log(" >> "))
        self.assertEqual(await web_server.grab_log(" >> "), [])

    async def test_a_request_s_own_text_is_not_taken_for_an_action_line(self):
        self.set_level(logging.WARNING)
        self.logger.warning("Rejected runtime parameter: %r", "x >> y")
        self.logger.error("an error")
        for number in range(400):
            self.logger.warning("warning %04d", number)
        # a later action, whose own " >> " lines are not written at this level
        self.logger.info(" >> Obtaining params: ")
        self.assertFalse(await web_server.check_file_log(" >> "))

    def cut_after_an_error(self, action_line):
        self.logger.info(action_line)
        self.logger.error("boom")
        for number in range(400):
            self.logger.info("after the error %04d", number)

    async def test_a_ref_that_matches_no_action_line_is_left_as_it_was(self):
        # weather-forecast-cache's line is worded otherwise than the ref asked for later
        self.cut_after_an_error(" >> Performing weather forecast, try to caching result")
        ref = " >> Performing weather-forecast-cache..."
        self.assertFalse(await web_server.check_file_log(ref))
        self.assertEqual(await web_server.grab_log(ref), [])
        self.assertTrue(await web_server.check_file_log(" >> "))

    async def test_a_closed_handler_still_tracks_what_it_writes(self):
        self.cut_after_an_error(" >> Performing a...")
        self.assertTrue(await web_server.check_file_log(" >> "))
        self.handler.close()  # still attached: the next record opens the file again
        self.logger.info(" >> Performing b...")
        self.logger.info("fine")
        self.assertFalse(await web_server.check_file_log(" >> "))

    async def test_a_second_start_replaces_the_handler_of_the_file(self):
        # python -m emhass.web_server runs initialize() twice
        with patch.object(web_server.log, "default_handler", logging.NullHandler()):
            await web_server._configure_logging("INFO")
            await web_server._configure_logging("INFO")
        handlers = [h for h in self.logger.handlers if isinstance(h, logging.FileHandler)]
        for handler in handlers:
            self.addCleanup(handler.close)
        self.assertEqual(len(handlers), 1)
        self.assertIsNot(handlers[0], self.handler)
        self.cut_after_an_error(" >> Performing x...")
        lines = self.path.read_text().splitlines()
        self.assertEqual(lines.count("INFO - emhass.web_server - after the error 0399"), 1)
        self.assertTrue(await web_server.check_file_log(" >> "))


def _scope(path="/healthz", host=b"emhass.local:5000", kind="http"):
    scope = {
        "type": kind,
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http" if kind == "http" else "ws",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"x",
        "root_path": "",
        "headers": [] if host is None else [(b"host", host)],
        "client": ("192.0.2.10", 40000),
        "server": ("192.0.2.1", 5000),
    }
    return scope


class TestMalformedRequestsAreRefused(unittest.IsolatedAsyncioTestCase):
    """Requests Quart cannot take in get a 400 before they reach it."""

    async def asyncSetUp(self):
        self.enterContext(
            patch.dict(web_server._malformed_log, {"count": 0, "last": float("-inf")})
        )

    async def call(self, app, scope):
        sent = []
        messages = [{"type": "http.request", "body": b"", "more_body": False}]

        async def receive():
            if messages:
                return messages.pop()
            await asyncio.sleep(0)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        await asyncio.wait_for(app(scope, receive, send), 10)
        return sent

    async def test_what_quart_fails_on_is_named(self):
        for scope, problem in [
            (_scope(path=""), "the request has no path"),
            (_scope(path="http://["), "the request target is not a valid URL"),
            (_scope(path="x://["), "the request target is not a valid URL"),
            (_scope(path="http://[::1"), "the request target is not a valid URL"),
            (_scope(path="x://\uff20"), "the request target is not a valid URL"),
            (_scope(path="x://a\uff0fb"), "the request target is not a valid URL"),
            (_scope(host=b"a..b"), "the Host header is not a valid host name"),
            (_scope(host=b"a..b:5000"), "the Host header is not a valid host name"),
            (_scope(host=b"x" * 64 + b".example"), "the Host header is not a valid host name"),
        ]:
            with self.subTest(path=scope["path"], host=scope["headers"]):
                self.assertEqual(web_server._malformed_request(scope), problem)

    async def test_a_long_non_ascii_host_is_left_to_werkzeug_and_costs_nothing(self):
        # werkzeug takes it as an empty host; IDNA on it would take a quarter second
        scope = _scope(host=b"\xe9" * 200_000)
        started = time.perf_counter()
        self.assertIsNone(web_server._malformed_request(scope))
        self.assertLess(time.perf_counter() - started, 0.05)

    async def test_ordinary_targets_pass(self):
        for path in ("/healthz", "/", "http://emhass.local/healthz", "*", "x:"):
            with self.subTest(path=path):
                self.assertIsNone(web_server._malformed_request(_scope(path=path)))

    async def test_refusals_stay_out_of_the_action_log_and_are_counted(self):
        wrapped = web_server._refusing_malformed_requests(AsyncMock())
        with self.assertNoLogs(web_server.app.logger):
            with self.assertLogs("uvicorn.error", "WARNING") as first:
                await self.call(wrapped, _scope(path=""))
            with self.assertNoLogs("uvicorn.error"):  # within the minute: counted only
                for _ in range(5):
                    await self.call(wrapped, _scope(host=b"a..b"))
            web_server._malformed_log["last"] -= web_server.MALFORMED_LOG_INTERVAL_S
            with self.assertLogs("uvicorn.error", "WARNING") as later:
                await self.call(wrapped, _scope(path="http://["))
        self.assertIn("refused 1 malformed", first.output[0])
        self.assertIn("refused 6 malformed", later.output[0])
        self.assertIn("not a valid URL", later.output[0])

    async def test_ordinary_requests_pass(self):
        for host in (
            b"emhass.local:5000",
            b"192.0.2.1",
            b"[2001:db8::1]:5000",
            b"homeassistant",
            b"x" * 63 + b".example",
            b"",
            None,
        ):
            with self.subTest(host=host):
                self.assertIsNone(web_server._malformed_request(_scope(host=host)))

    async def test_a_malformed_request_never_reaches_the_app(self):
        inner = AsyncMock()
        wrapped = web_server._refusing_malformed_requests(inner)
        sent = await self.call(wrapped, _scope(path=""))
        inner.assert_not_awaited()
        self.assertEqual(sent[0]["type"], "http.response.start")
        self.assertEqual(sent[0]["status"], 400)
        self.assertEqual(sent[1]["body"], b"EMHASS >> Bad request: the request has no path.\n")
        headers = dict(sent[0]["headers"])
        self.assertEqual(int(headers[b"content-length"]), len(sent[1]["body"]))
        self.assertEqual(headers[b"x-content-type-options"], b"nosniff")

    async def test_a_malformed_websocket_is_closed(self):
        inner = AsyncMock()
        wrapped = web_server._refusing_malformed_requests(inner)
        sent = await self.call(wrapped, _scope(host=b"a..b", kind="websocket"))
        inner.assert_not_awaited()
        self.assertEqual(sent, [{"type": "websocket.close", "code": 1008}])

    async def test_everything_else_goes_through_unchanged(self):
        inner = AsyncMock()
        wrapped = web_server._refusing_malformed_requests(inner)
        scope = _scope()
        await self.call(wrapped, scope)
        inner.assert_awaited_once()
        self.assertIs(inner.await_args.args[0], scope)
        lifespan = {"type": "lifespan"}
        await self.call(wrapped, lifespan)
        self.assertIs(inner.await_args.args[0], lifespan)

    async def test_the_app_is_served_through_it(self):
        for scope in (_scope(host=b"a..b"), _scope(path="http://[")):
            with self.subTest(path=scope["path"]):
                sent = await self.call(web_server.app, scope)
                self.assertEqual(sent[0]["status"], 400)


class TestActionLogHandlerIsUsed(unittest.IsolatedAsyncioTestCase):
    async def test_the_server_logs_actions_through_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(web_server, "emhass_conf", {"data_path": pathlib.Path(tmp)}),
                patch.object(web_server.app.logger, "handlers", web_server.app.logger.handlers[:]),
                patch.object(web_server.app.logger, "level", web_server.app.logger.level),
                patch.object(web_server.app.logger, "propagate", False),
            ):
                await web_server._configure_logging("INFO")
                added = [
                    h
                    for h in web_server.app.logger.handlers
                    if isinstance(h, web_server._ActionLogHandler)
                ]
                try:
                    self.assertEqual(len(added), 1)
                    self.assertEqual(
                        pathlib.Path(added[0].baseFilename),
                        pathlib.Path(tmp) / web_server.action_log_str,
                    )
                finally:
                    for handler in added:
                        handler.close()


if __name__ == "__main__":
    unittest.main()
