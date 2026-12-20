import asyncio
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from emhass import web_server

_NODE = shutil.which("node")
_JS_PATH = Path("src/emhass/static/setup.js").resolve()

pytestmark = pytest.mark.skipif(_NODE is None, reason="node is not installed")

# Mirrors the shape of /get-config: scalars for one battery, fractions for the SOC limits.
_CONFIG = {
    "set_use_pv": False,
    "set_use_battery": False,
    "weather_forecast_method": "open-meteo",
    "sensor_power_photovoltaics": "sensor.power_photovoltaics",
    "sensor_power_load_no_var_loads": "sensor.power_load_no_var_loads",
    "battery_nominal_energy_capacity": 5000,
    "battery_charge_power_max": 1000,
    "battery_discharge_power_max": 1000,
    "battery_minimum_state_of_charge": 0.3,
    "battery_maximum_state_of_charge": 0.9,
    "load_cost_forecast_method": "hp_hc_periods",
    "load_peak_hours_cost": 0.19,
    "load_offpeak_hours_cost": 0.14,
    "photovoltaic_production_sell_price": 0.14,
}


def _run(expression: str):
    """Evaluate a JS expression with the wizard module loaded; returns its JSON value."""
    script = (
        f"const w = require({json.dumps(str(_JS_PATH))});"
        f"const config = {json.dumps(_CONFIG)};"
        f"console.log(JSON.stringify({expression}));"
    )
    done = subprocess.run([_NODE, "-e", script], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_no_equipment_asks_only_the_common_steps():
    ids = _run("w.visibleSteps(w.initialAnswers(config), config).map(s => s.id)")
    assert ids == ["welcome", "installation", "consumption", "prices", "review"]


def test_equipment_adds_its_steps():
    ids = _run(
        "w.visibleSteps({...w.initialAnswers(config), set_use_pv: true, set_use_battery: true},"
        " config).map(s => s.id)"
    )
    assert ids == [
        "welcome",
        "installation",
        "solar",
        "battery",
        "consumption",
        "prices",
        "review",
    ]


def test_prices_step_is_skipped_for_another_tariff_method():
    ids = _run(
        "w.visibleSteps(w.initialAnswers(config), {...config, load_cost_forecast_method: 'csv'})"
        ".map(s => s.id)"
    )
    assert "prices" not in ids


def test_percentages_are_shown_and_saved_as_fractions():
    answers = _run("w.initialAnswers(config)")
    assert answers["battery_minimum_state_of_charge"] == 30
    patch = _run(
        "w.buildConfigPatch({...w.initialAnswers(config), set_use_battery: true,"
        " battery_minimum_state_of_charge: 15}, config)"
    )
    assert patch["battery_minimum_state_of_charge"] == 0.15
    assert patch["battery_maximum_state_of_charge"] == 0.9


def test_patch_leaves_out_the_fields_of_equipment_the_user_does_not_have():
    patch = _run("w.buildConfigPatch(w.initialAnswers(config), config)")
    assert patch["set_use_pv"] is False
    assert patch["set_use_battery"] is False
    assert "battery_nominal_energy_capacity" not in patch
    assert "sensor_power_photovoltaics" not in patch


def test_review_lists_only_what_changes():
    rows = _run(
        "w.changedRows(config, w.buildConfigPatch({...w.initialAnswers(config),"
        " set_use_pv: true}, config))"
    )
    assert [r["label"] for r in rows if r["label"] != "Solar power sensor"] == [
        "I have solar panels (PV)"
    ]
    assert rows[0]["before"] == "No"
    assert rows[0]["after"] == "Yes"


def test_dynamic_contract_adds_the_price_info_and_drops_the_fixed_prices():
    answers = "{...w.initialAnswers(config), dynamic_contract: true}"
    ids = _run(f"w.visibleSteps({answers}, config).map(s => s.id)")
    assert ids == ["welcome", "installation", "consumption", "prices", "dynamic", "review"]
    patch = _run(f"w.buildConfigPatch({answers}, config)")
    # only the sell price is asked; the answer itself is not a config key
    assert "load_peak_hours_cost" not in patch
    assert "load_offpeak_hours_cost" not in patch
    assert "photovoltaic_production_sell_price" in patch
    assert "dynamic_contract" not in patch
    # a hidden price field is not validated either
    problems = _run(
        f"w.validateStep(w.STEPS.find(s => s.id === 'prices'),"
        f" {{...{answers}, load_peak_hours_cost: NaN}})"
    )
    assert problems == []


def test_fixed_contract_does_not_show_the_dynamic_step():
    ids = _run("w.visibleSteps(w.initialAnswers(config), config).map(s => s.id)")
    assert "dynamic" not in ids
    patch = _run("w.buildConfigPatch(w.initialAnswers(config), config)")
    assert "load_peak_hours_cost" in patch


def test_every_field_has_a_tip():
    missing = _run("w.STEPS.flatMap(s => s.fields).filter(f => !f.tip).map(f => f.key)")
    assert missing == []


def test_rest_commands_name_the_token_secret_but_never_a_token():
    yaml_text = _run("w.restCommandYaml('http://192.168.1.5:5000')")
    assert yaml_text.startswith("rest_command:\n  emhass_dayahead:\n")
    assert "url: http://192.168.1.5:5000/action/dayahead-optim" in yaml_text
    assert "url: http://192.168.1.5:5000/action/publish-data" in yaml_text
    assert yaml_text.count("authorization: !secret emhass_bearer") == 2
    assert "Bearer" not in yaml_text
    assert "emhass_bearer" in _run("w.SECRETS_YAML")


def test_home_assistant_is_pointed_at_the_address_the_page_was_opened_on():
    def base(hostname, host, pathname="/setup"):
        loc = {"protocol": "http:", "hostname": hostname, "host": host, "pathname": pathname}
        return _run(f"w.emhassBaseUrl({json.dumps(loc)})")

    assert base("192.168.1.5", "192.168.1.5:5000") == "http://192.168.1.5:5000"
    assert base("localhost", "localhost:5000") == "http://localhost:5000"
    assert (
        base("ha.local", "ha.local:8123", "/api/hassio_ingress/x/setup") == "http://localhost:5000"
    )


def test_battery_limits_are_validated():
    problems = _run(
        "w.validateStep(w.STEPS.find(s => s.id === 'battery'),"
        " {...w.initialAnswers(config), battery_minimum_state_of_charge: 95})"
    )
    assert problems == ["The lowest battery level must be below the highest one."]


def test_empty_sensor_name_and_non_numbers_are_refused():
    sensor = _run(
        "w.validateStep(w.STEPS.find(s => s.id === 'consumption'),"
        " {...w.initialAnswers(config), sensor_power_load_no_var_loads: '  '})"
    )
    assert sensor == ["Home power sensor: this cannot be empty."]
    capacity = _run(
        "w.validateStep(w.STEPS.find(s => s.id === 'battery'),"
        " {...w.initialAnswers(config), battery_nominal_energy_capacity: NaN})"
    )
    assert capacity == ["Capacity: enter a number."]


def test_setup_page_is_served():
    async def fetch():
        response = await web_server.app.test_client().get("/setup")
        return response.status_code, await response.get_data(as_text=True)

    status, html = asyncio.run(fetch())
    assert status == 200
    assert 'id="wizard-step"' in html
    assert "static/setup.js" in html
