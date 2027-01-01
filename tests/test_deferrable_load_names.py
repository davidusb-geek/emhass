"""Optional names for deferrable loads (issue #1500): a named load publishes under its
name instead of sensor.p_deferrable<N>."""

import asyncio
import logging
import pathlib

import meteorjson as orjson
import pytest

from emhass import utils
from tests.test_heat_topology_configured_loads import TOPOLOGY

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


@pytest.mark.parametrize(
    "name",
    [
        "Load forecast custom model",
        "pv_forecast_inverter0",
        "PV curtailment inverter1",
        "pv spill inverter2",
        "Hybrid inverter inverter12",
    ],
)
def test_names_of_other_sensors_are_reserved_at_any_inverter_count(name):
    with pytest.raises(ValueError, match="deferrable_load_names"):
        utils.deferrable_load_slugs({"deferrable_load_names": [name]}, 1)


@pytest.mark.parametrize("extend,refused", [(False, True), (True, False)])
def test_a_save_judges_the_names_over_the_loads_a_run_has(extend, refused):
    # No flat loads and one topology load: only replace mode gives load 0 the name
    topology = {**TOPOLOGY, "extend_deferrable_loads": extend}
    stored = {
        "number_of_deferrable_loads": 0,
        "deferrable_load_names": ["!!!"],
        "heat_topology": topology,
    }
    faults = utils.stored_config_faults(stored, utils.compile_heat_topology(topology), None, None)
    assert any("deferrable_load_names" in fault for fault in faults) is refused


@pytest.mark.parametrize(
    "load_index,slug", [(0, "boiler"), (1, None), (2, None), (-1, None), (10**18, None)]
)
def test_a_calibration_index_outside_the_names_has_no_slug(load_index, slug):
    optim_conf = {"deferrable_load_names": ["Boiler", ""]}
    assert utils._calibration_load_slug(optim_conf, load_index) == slug
