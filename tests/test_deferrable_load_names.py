"""Optional names for deferrable loads (issue #1500): a named load publishes under its
name instead of sensor.p_deferrable<N>."""

import asyncio
import logging
import pathlib

import orjson
import pytest

from emhass import utils

ROOT = pathlib.Path(__file__).parents[1]
EMHASS_CONF = {
    "data_path": ROOT / "data",
    "root_path": ROOT / "src/emhass",
    "defaults_path": ROOT / "src/emhass/data/config_defaults.json",
    "associations_path": ROOT / "src/emhass/data/associations.csv",
}
LOGGER = logging.getLogger(__name__)


def _passed_data(runtimeparams: dict, set_type: str = "publish-data") -> dict:
    async def _run():
        config = await utils.build_config(EMHASS_CONF, LOGGER, EMHASS_CONF["defaults_path"])
        _, secrets = await utils.build_secrets(EMHASS_CONF, LOGGER, no_response=True)
        params = await utils.build_params(EMHASS_CONF, secrets, config, LOGGER)
        params_json = orjson.dumps(params).decode()
        rh_conf, optim_conf, plant_conf = utils.get_yaml_parse(params_json, LOGGER)
        result = await utils.treat_runtimeparams(
            orjson.dumps(runtimeparams).decode(),
            params_json,
            rh_conf,
            optim_conf,
            plant_conf,
            set_type,
            LOGGER,
            EMHASS_CONF,
        )
        return orjson.loads(result[0])["passed_data"]

    return asyncio.run(_run())


def _ids(passed_data: dict, key: str) -> list[str]:
    return [entry["entity_id"] for entry in passed_data[key]]


def test_without_names_the_numbered_sensors_stay():
    passed = _passed_data({})
    assert _ids(passed, "custom_deferrable_forecast_id") == [
        "sensor.p_deferrable0",
        "sensor.p_deferrable1",
    ]


def test_a_named_load_publishes_every_sensor_under_its_name():
    passed = _passed_data({"deferrable_load_names": ["Boiler", ""]})
    assert _ids(passed, "custom_deferrable_forecast_id") == [
        "sensor.p_boiler",
        "sensor.p_deferrable1",
    ]
    assert _ids(passed, "custom_deferrable_state_id")[0] == "sensor.p_boiler_state"
    assert _ids(passed, "custom_predicted_temperature_id")[0] == "sensor.temp_predicted_boiler"
    assert _ids(passed, "custom_heating_demand_id")[0] == "sensor.heating_demand_boiler"
    assert passed["custom_deferrable_forecast_id"][0]["friendly_name"] == "Boiler"


def test_ids_sent_by_the_request_win_over_the_names():
    custom = [
        {"entity_id": f"sensor.mine{k}", "unit_of_measurement": "W", "friendly_name": "m"}
        for k in range(2)
    ]
    passed = _passed_data(
        {"deferrable_load_names": ["Boiler", "Pump"], "custom_deferrable_forecast_id": custom}
    )
    assert _ids(passed, "custom_deferrable_forecast_id") == ["sensor.mine0", "sensor.mine1"]
    assert _ids(passed, "custom_deferrable_state_id")[1] == "sensor.p_pump_state"


@pytest.mark.parametrize(
    "name,slug",
    [("EV Charger", "ev_charger"), ("  Wärmepumpe #2! ", "warmepumpe_2")],
)
def test_names_become_entity_ids(name, slug):
    assert utils.load_name_slug(name) == slug


@pytest.mark.parametrize(
    "names",
    [
        ["Boiler", "boiler!"],  # the same sensor twice
        ["deferrable1", ""],  # the default name of another load
        ["Load forecast", ""],  # a built-in sensor
        ["Pump", "Pump state"],  # one load's command sensor is another's power sensor
        ["!!!", ""],
        ["x" * 65, ""],
    ],
)
def test_bad_names_are_refused(names):
    with pytest.raises(utils.RuntimeParamError, match="deferrable_load_names"):
        _passed_data({"deferrable_load_names": names})
    assert utils.deferrable_load_name_faults(
        {"deferrable_load_names": names}, {"number_of_deferrable_loads": 2}
    )


def test_a_bad_name_does_not_stop_an_action_that_publishes_nothing():
    passed = _passed_data({"deferrable_load_names": ["a", "a"]}, "forecast-model-fit")
    assert _ids(passed, "custom_deferrable_forecast_id")[0] == "sensor.p_deferrable0"
