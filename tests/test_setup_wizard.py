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
    "optimization_time_step": 30,
    "number_of_deferrable_loads": 2,
    "nominal_power_of_deferrable_loads": [3000.0, 750.0],
    "operating_hours_of_each_deferrable_load": [4, 0],
    "start_timesteps_of_each_deferrable_load": [0, 0],
    "end_timesteps_of_each_deferrable_load": [0, 0],
    "surface_tilt": [30],
    "surface_azimuth": [205],
    "modules_per_string": [16],
    "continual_publish": False,
    "scheduler_enabled": False,
    "scheduler_dayahead_time": "05:30",
    "scheduler_mpc_interval": 0,
    "sensor_battery_state_of_charge": "sensor.battery_state_of_charge",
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
    assert ids == [
        "welcome",
        "installation",
        "consumption",
        "prices",
        "device",
        "schedule",
        "review",
    ]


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
        "device",
        "schedule",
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


def test_dynamic_contract_asks_for_the_price_sensor_and_sets_the_sensor_method():
    answers = (
        "{...w.initialAnswers(config), dynamic_contract: true, feed_in_from_sensor: true,"
        " load_cost_forecast_sensor: ' sensor.nordpool '}"
    )
    ids = _run(f"w.visibleSteps({answers}, config).map(s => s.id)")
    # the sell price comes from the same sensor, so the prices step is not asked
    assert ids == [
        "welcome",
        "installation",
        "consumption",
        "dynamic",
        "device",
        "schedule",
        "review",
    ]
    patch = _run(f"w.buildConfigPatch({answers}, config)")
    assert patch["load_cost_forecast_method"] == "sensor"
    assert patch["load_cost_forecast_sensor"] == "sensor.nordpool"
    assert patch["production_price_forecast_method"] == "sensor"
    assert patch["production_price_forecast_sensor"] == "sensor.nordpool"
    for key in ("load_peak_hours_cost", "load_offpeak_hours_cost", "dynamic_contract"):
        assert key not in patch
    # the sensor is required
    problems = _run(
        f"w.validateStep(w.STEPS.find(s => s.id === 'dynamic'),"
        f" {{...{answers}, load_cost_forecast_sensor: ''}})"
    )
    assert len(problems) == 1


def test_dynamic_contract_with_a_fixed_sell_price_still_asks_for_it():
    answers = (
        "{...w.initialAnswers(config), dynamic_contract: true, feed_in_from_sensor: false,"
        " load_cost_forecast_sensor: 'sensor.nordpool'}"
    )
    ids = _run(f"w.visibleSteps({answers}, config).map(s => s.id)")
    assert ids == [
        "welcome",
        "installation",
        "consumption",
        "dynamic",
        "prices",
        "device",
        "schedule",
        "review",
    ]
    patch = _run(f"w.buildConfigPatch({answers}, config)")
    assert patch["load_cost_forecast_method"] == "sensor"
    # the fixed sell price only counts with the constant method, whatever the saved one is
    assert patch["production_price_forecast_method"] == "constant"
    csv_config = "{...config, production_price_forecast_method: 'csv'}"
    csv_patch = _run(f"w.buildConfigPatch({answers}, {csv_config})")
    assert csv_patch["production_price_forecast_method"] == "constant"
    assert "photovoltaic_production_sell_price" in patch
    assert "load_peak_hours_cost" not in patch


def test_a_price_sensor_in_the_settings_starts_as_a_dynamic_contract():
    sensor_config = "{...config, load_cost_forecast_method: 'sensor', production_price_forecast_method: 'sensor'}"
    assert _run(f"w.initialAnswers({sensor_config}).dynamic_contract") is True
    # unticking it goes back to the fixed prices
    patch = _run(
        f"w.buildConfigPatch({{...w.initialAnswers({sensor_config}), dynamic_contract: false}},"
        f" {sensor_config})"
    )
    assert patch["load_cost_forecast_method"] == "hp_hc_periods"
    assert patch["production_price_forecast_method"] == "constant"
    assert "load_peak_hours_cost" in patch
    # the review names the changed price source
    rows = _run("w.changedRows(config, {load_cost_forecast_method: 'sensor'})")
    assert rows[0]["label"] == "Electricity price source"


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


def test_consumption_step_warns_against_the_raw_total():
    callout = _run("w.STEPS.find(s => s.id === 'consumption').callout.join(' ')")
    assert "raw total" in callout
    assert "loads that EMHASS controls" in callout
    assert "counted twice" in callout
    assert "battery" in callout
    label = _run("w.STEPS.find(s => s.id === 'consumption').fields[0].label")
    assert "without the loads EMHASS controls" in label


def test_the_template_sensor_example_is_folded_away():
    assert _run("w.STEPS.find(s => s.id === 'consumption').collapse")
    # the dynamic price example stays open
    assert _run("w.STEPS.find(s => s.id === 'dynamic').collapse ?? null") is None


def test_connection_banner_messages():
    ok = _run(
        "w.haStatusMessage({state:'connected', time_zone:'Europe/Amsterdam', latitude:52.1, longitude:4.5})"
    )
    assert ok["kind"] == "ok"
    assert "Europe/Amsterdam" in ok["text"]
    assert "52.1, 4.5" in ok["text"]
    assert _run("w.haStatusMessage({state:'not_configured'})")["kind"] == "warn"
    # an unreadable answer is shown as unreachable, never as connected
    assert "could not be reached" in _run("w.haStatusMessage(null)")["text"]


def test_power_pickers_list_watts_and_kilowatts_and_say_how_the_sign_works():
    fields = _run(
        "w.STEPS.flatMap(s => s.fields).filter(f => f.entity && !['load_cost_forecast_sensor', 'production_price_forecast_sensor', 'sensor_battery_state_of_charge'].includes(f.key)).map(f => [f.entity.unit, !!f.signNote])"
    )
    assert fields
    assert all(f == ["W,kW", True] for f in fields)


def test_the_starter_device_changes_only_the_first_device():
    patch = _run(
        "(() => { const c = config;"
        "const a = w.initialAnswers(c); Object.assign(a, {starter_load: true, starter_power: 1800,"
        "starter_hours: 2});"
        "return w.buildConfigPatch(a, c); })()"
    )
    assert patch["nominal_power_of_deferrable_loads"] == [1800, 750.0]
    assert patch["operating_hours_of_each_deferrable_load"] == [2, 0]
    # a time window moves with every new plan, so the wizard leaves it alone
    assert "start_timesteps_of_each_deferrable_load" not in patch
    assert "end_timesteps_of_each_deferrable_load" not in patch
    # nothing about devices is saved when the user skips the step
    skipped = _run(
        "(() => { const c = config;return w.buildConfigPatch(w.initialAnswers(c), c); })()"
    )
    assert "nominal_power_of_deferrable_loads" not in skipped


def test_the_starter_automation_calls_the_two_rest_commands():
    rest = _run("w.restCommandYaml('http://localhost:5000')")
    for dynamic in ("false", "true"):
        automation = _run(f"w.automationYaml({dynamic})")
        for name in ("emhass_dayahead", "emhass_publish"):
            assert f"rest_command.{name}" in automation
            assert f"{name}:" in rest
    assert 'at: "05:30:00"' in _run("w.automationYaml(false)")
    # with dynamic prices: one plan at 13:30 (tomorrow's prices), shared every quarter of an hour
    dynamic = _run("w.automationYaml(true)")
    assert 'at: "13:30:00"' in dynamic
    assert 'minutes: "/15"' in dynamic
    # the plan itself is never made more than once a day
    assert dynamic.count("rest_command.emhass_dayahead") == 1


def test_the_scheduler_is_off_until_it_is_chosen():
    patch = _run("w.buildConfigPatch(w.initialAnswers(config), config)")
    assert patch["scheduler_enabled"] is False
    assert "scheduler_dayahead_time" not in patch
    assert "continual_publish" not in patch


def test_the_scheduler_also_keeps_the_values_up_to_date():
    answers = "{...w.initialAnswers(config), scheduler_enabled: true}"
    patch = _run(f"w.buildConfigPatch({answers}, config)")
    assert patch["scheduler_enabled"] is True
    assert patch["scheduler_dayahead_time"] == "05:30"
    assert patch["continual_publish"] is True
    # only asked with a battery, so the wizard leaves it alone here
    assert "scheduler_mpc_interval" not in patch
    rows = _run(f"w.changedRows(config, w.buildConfigPatch({answers}, config))")
    assert {
        "label": "Keep the values in Home Assistant up to date between plans",
        "before": "No",
        "after": "Yes",
    } in rows


def test_the_suggested_plan_time_waits_for_dynamic_prices():
    def suggested(dynamic, **config):
        answers = json.dumps({"dynamic_contract": dynamic})
        return _run(f"w.suggestedPlanTime({answers}, {{...config, ...{json.dumps(config)}}})")

    assert suggested(False) == "05:30"
    assert suggested(True) == "13:30"
    # a time that was chosen before stays
    assert suggested(True, scheduler_dayahead_time="14:15") == "14:15"
    assert suggested(True, scheduler_enabled=True) == "05:30"


def test_the_scheduler_needs_a_time_unless_mpc_runs_are_scheduled():
    def problems(interval):
        return _run(
            "w.validateStep(w.STEPS.find(s => s.id === 'schedule'), "
            f"{{...w.initialAnswers({{...config, scheduler_mpc_interval: {interval}}}), "
            f"scheduler_enabled: true, mpc_on: {str(interval > 0).lower()}, scheduler_dayahead_time: ''}})"
        )

    assert len(problems(0)) == 1
    assert problems(30) == []


def test_the_last_page_says_when_the_scheduler_runs():
    text = " ".join(_run("w.scheduleSummary({...config, scheduler_dayahead_time: '13:30'})"))
    assert "Every day at 13:30" in text
    assert "minutes" not in text
    both = " ".join(_run("w.scheduleSummary({...config, scheduler_mpc_interval: 30})"))
    assert "every 30 minutes" in both


def _mpc_patch(answers, config=None):
    """The patch with a battery and the scheduler on, and these answers and settings."""
    settings = f"{{...config, ...{json.dumps(config or {})}}}"
    given = {"set_use_battery": True, "scheduler_enabled": True, **answers}
    return _run(
        f"w.buildConfigPatch({{...w.initialAnswers({settings}), ...{json.dumps(given)}}}, {settings})"
    )


def test_updates_during_the_day_are_asked_with_a_battery_only():
    def keys(battery):
        return _run(
            "w.visibleFields(w.STEPS.find(s => s.id === 'schedule'), {...w.initialAnswers(config), "
            f"scheduler_enabled: true, mpc_on: true, set_use_battery: {battery}}}).map(f => f.key)"
        )

    asked = {"mpc_on", "scheduler_mpc_interval", "sensor_battery_state_of_charge"}
    assert asked <= set(keys("true"))
    assert not asked & set(keys("false"))


def test_updates_during_the_day_save_the_interval_and_the_battery_sensor():
    patch = _mpc_patch({"mpc_on": True, "sensor_battery_state_of_charge": "sensor.my_soc"})
    assert patch["scheduler_mpc_interval"] == 30
    assert patch["sensor_battery_state_of_charge"] == "sensor.my_soc"
    assert "mpc_on" not in patch
    as_list = _mpc_patch(
        {"mpc_on": True, "sensor_battery_state_of_charge": "sensor.my_soc"},
        {"sensor_battery_state_of_charge": ["sensor.old"]},
    )
    assert as_list["sensor_battery_state_of_charge"] == ["sensor.my_soc"]


def test_turning_the_updates_off_clears_the_interval():
    assert (
        _mpc_patch({"mpc_on": False}, {"scheduler_mpc_interval": 15})["scheduler_mpc_interval"] == 0
    )
    assert "scheduler_mpc_interval" not in _mpc_patch({"mpc_on": False})


def test_scheduled_updates_can_be_turned_off_without_a_battery():
    settings = {"scheduler_mpc_interval": 30}
    patch = _mpc_patch({"mpc_on": False, "set_use_battery": False}, settings)
    assert patch["scheduler_mpc_interval"] == 0
    kept = _mpc_patch({"mpc_on": True, "set_use_battery": False}, settings)
    assert kept["scheduler_mpc_interval"] == 30
    assert "sensor_battery_state_of_charge" not in kept


def test_the_sensors_of_several_batteries_are_left_alone():
    patch = _mpc_patch(
        {"mpc_on": True},
        {"number_of_batteries": 2, "sensor_battery_state_of_charge": ["sensor.a", "sensor.b"]},
    )
    assert patch["scheduler_mpc_interval"] == 30
    assert "sensor_battery_state_of_charge" not in patch


def test_updates_are_suggested_only_without_devices_to_schedule():
    def suggested(starter, **config):
        return _run(
            f"w.suggestedMpc({{starter_load: {starter}, starter_power: 2000, starter_hours: 2}}, {{...config, ...{json.dumps(config)}}})"
        )

    assert suggested("false", number_of_deferrable_loads=0) is True
    assert suggested("true", number_of_deferrable_loads=0) is False
    assert suggested("false") is False
    assert suggested("false", sensor_deferrable_loads=["switch.pump", ""]) is True
    # a choice already in the settings stays
    assert suggested("false", scheduler_mpc_interval=15) is True
    assert suggested("false", number_of_deferrable_loads=0, scheduler_enabled=True) is False


def test_updates_with_a_device_to_schedule_come_with_a_warning():
    def warning(**config):
        return _run(
            "w.mpcWarning({scheduler_enabled: true, set_use_battery: true}, "
            f"{{...config, ...{json.dumps(config)}}})"
        )

    assert "3000 W for 4 h" in " ".join(warning()["lines"])
    assert warning(number_of_deferrable_loads=0) is None
    # a sensor shows how long the device has run, except for one with a power profile
    assert warning(sensor_deferrable_loads=["switch.pump", ""]) is None
    assert warning(sensor_deferrable_loads=["", "switch.pump"]) is not None
    profile = {"nominal_power_of_deferrable_loads": [[100, 2000], 750.0]}
    assert warning(sensor_deferrable_loads=["switch.pump", ""], **profile) is not None


def test_the_example_device_can_be_taken_out_of_the_plan():
    answers = "{...w.initialAnswers(config), no_devices: true}"
    patch = _run(f"w.buildConfigPatch({answers}, config)")
    assert patch["number_of_deferrable_loads"] == 0
    # the other device settings stay, for when a device is added later
    assert "nominal_power_of_deferrable_loads" not in patch
    rows = _run(f"w.changedRows(config, w.buildConfigPatch({answers}, config))")
    assert {
        "label": "Device to schedule",
        "before": "device 0 (3000 W for 4 h)",
        "after": "none",
    } in rows
    # updates during the day are then suggested, without the warning
    assert _run(f"w.suggestedMpc({answers}, config)") is True
    ready = answers[:-1] + ", scheduler_enabled: true, set_use_battery: true}"
    assert _run(f"w.mpcWarning({ready}, config)") is None


def test_no_devices_also_removes_the_groups_that_name_them():
    config = "{...config, deferrable_load_groups: [{names: ['deferrable0'], max_power: 3000}]}"
    patch = f"w.buildConfigPatch({{...w.initialAnswers({config}), no_devices: true}}, {config})"
    assert _run(patch)["deferrable_load_groups"] == []
    row = {"label": "Groups of devices with a shared limit", "before": "1", "after": "none"}
    assert row in _run(f"w.changedRows({config}, {patch})")
    assert "deferrable_load_groups" not in _run(
        f"w.buildConfigPatch(w.initialAnswers({config}), {config})"
    )


def test_no_devices_is_asked_only_when_there_are_devices():
    def keys(extra="", config="config"):
        return _run(
            "w.visibleFields(w.STEPS.find(s => s.id === 'device'), "
            f"{{...w.initialAnswers({config}){extra}}}).map(f => f.key)"
        )

    assert keys() == ["starter_load", "no_devices"]
    assert "no_devices" not in keys(config="{...config, number_of_deferrable_loads: 0}")
    assert "no_devices" not in keys(", starter_load: true")
    assert keys(", no_devices: true") == ["no_devices"]


def test_prices_may_be_negative():
    answers = "{...w.initialAnswers(config), load_peak_hours_cost: -0.05, photovoltaic_production_sell_price: -0.01}"
    step = "w.STEPS.find(s => s.id === 'prices')"
    assert _run(f"w.validateStep({step}, {answers})") == []


def test_values_kept_per_battery_are_not_asked_nor_replaced():
    config = "{...config, set_use_battery: true, battery_charge_power_max: [1000, 2000]}"
    answers = f"{{...w.initialAnswers({config}), set_use_battery: true}}"
    step = "w.STEPS.find(s => s.id === 'battery')"
    keys = _run(f"w.visibleFields({step}, {answers}).map(f => f.key)")
    assert "battery_charge_power_max" not in keys
    assert "battery_nominal_energy_capacity" in keys
    assert _run(f"w.validateStep({step}, {answers})") == []
    assert "battery_charge_power_max" not in _run(f"w.buildConfigPatch({answers}, {config})")


def test_save_refuses_when_a_setting_it_writes_was_changed_elsewhere():
    answers = "{...w.initialAnswers(config), photovoltaic_production_sell_price: 0.3}"
    patch = f"w.buildConfigPatch({answers}, config)"
    clash = _run(
        f"w.changedKeys({patch}, config, {{...config, photovoltaic_production_sell_price: 0.5}})"
    )
    assert clash == ["photovoltaic_production_sell_price"]


def test_save_goes_ahead_when_only_other_settings_changed_elsewhere():
    patch = "w.buildConfigPatch(w.initialAnswers(config), config)"
    assert _run(f"w.changedKeys({patch}, config, {{...config, some_other_setting: 1}})") == []


def test_open_meteo_asks_for_the_panel_angle_direction_and_number_of_panels():
    step = "w.STEPS.find(s => s.id === 'solar')"
    answers = (
        "{...w.initialAnswers(config), set_use_pv: true, weather_forecast_method: 'open-meteo'}"
    )
    keys = _run(f"w.visibleFields({step}, {answers}).map(f => f.key)")
    assert {"surface_tilt", "surface_azimuth", "modules_per_string"} <= set(keys)
    # the settings hold a list of one roof: the page shows its value and saves a list again
    assert _run(f"({answers}).surface_tilt") == _run("config.surface_tilt[0]")
    patch = _run(f"w.buildConfigPatch({{...{answers}, surface_tilt: 40}}, config)")
    assert patch["surface_tilt"] == [40]


def test_other_weather_methods_leave_the_panel_settings_alone():
    step = "w.STEPS.find(s => s.id === 'solar')"
    answers = "{...w.initialAnswers(config), set_use_pv: true, weather_forecast_method: 'solcast'}"
    assert "surface_tilt" not in _run(f"w.visibleFields({step}, {answers}).map(f => f.key)")
    assert "surface_tilt" not in _run(f"w.buildConfigPatch({answers}, config)")


def test_several_roofs_are_kept_as_they_are():
    config = "{...config, surface_tilt: [30, 20], surface_azimuth: [180, 90], modules_per_string: [8, 8]}"
    answers = f"{{...w.initialAnswers({config}), set_use_pv: true, weather_forecast_method: 'open-meteo'}}"
    step = "w.STEPS.find(s => s.id === 'solar')"
    keys = _run(f"w.visibleFields({step}, {answers}).map(f => f.key)")
    assert not {"surface_tilt", "surface_azimuth", "modules_per_string"} & set(keys)
    assert "surface_tilt" not in _run(f"w.buildConfigPatch({answers}, {config})")


def test_choosing_the_weather_method_redraws_the_step():
    # the panel fields depend on the method, so the page must redraw when it changes
    step = "w.STEPS.find(s => s.id === 'solar')"
    assert _run(f"{step}.fields.find(f => f.key === 'weather_forecast_method').rerender") is True


def test_solcast_and_forecast_solar_explain_what_goes_in_the_secrets():
    solcast = _run("w.secretsHelp({weather_forecast_method: 'solcast'})")
    assert "solcast_api_key:" in solcast["example"]
    assert "solcast_rooftop_id:" in solcast["example"]
    solar = _run("w.secretsHelp({weather_forecast_method: 'solar.forecast'})")
    assert "solar_forecast_kwp:" in solar["example"]
    assert _run("w.secretsHelp({weather_forecast_method: 'open-meteo'})") is None


def test_forecast_solar_asks_for_the_panel_angle_but_not_the_number_of_panels():
    step = "w.STEPS.find(s => s.id === 'solar')"
    answers = (
        "{...w.initialAnswers(config), set_use_pv: true, weather_forecast_method: 'solar.forecast'}"
    )
    keys = _run(f"w.visibleFields({step}, {answers}).map(f => f.key)")
    assert {"surface_tilt", "surface_azimuth"} <= set(keys)
    assert "modules_per_string" not in keys


def test_open_meteo_is_suggested_while_no_weather_method_is_set():
    assert (
        _run("w.initialAnswers({...config, weather_forecast_method: ''}).weather_forecast_method")
        == "open-meteo"
    )
    assert (
        _run(
            "w.initialAnswers({...config, weather_forecast_method: 'solcast'}).weather_forecast_method"
        )
        == "solcast"
    )


def test_a_fractional_number_of_panels_is_refused():
    step = "w.STEPS.find(s => s.id === 'solar')"
    answers = "{...w.initialAnswers(config), set_use_pv: true, weather_forecast_method: 'open-meteo', modules_per_string: 16.5}"
    assert any("whole number" in p for p in _run(f"w.validateStep({step}, {answers})"))


def test_two_different_price_sensors_in_the_settings_are_left_alone():
    config = (
        "{...config, load_cost_forecast_method: 'sensor', load_cost_forecast_sensor: 'sensor.in',"
        " production_price_forecast_method: 'sensor', production_price_forecast_sensor: 'sensor.out'}"
    )
    answers = f"w.initialAnswers({config})"
    assert _run(f"{answers}.separate_feed_in") is True
    patch = _run(f"w.buildConfigPatch({answers}, {config})")
    assert patch["load_cost_forecast_method"] == "sensor"
    assert "production_price_forecast_sensor" not in patch
    assert "production_price_forecast_method" not in patch


def test_the_same_price_sensor_for_both_is_still_the_same_sensor():
    config = (
        "{...config, load_cost_forecast_method: 'sensor', load_cost_forecast_sensor: 'sensor.in',"
        " production_price_forecast_method: 'sensor', production_price_forecast_sensor: 'sensor.in'}"
    )
    answers = f"w.initialAnswers({config})"
    assert _run(f"{answers}.separate_feed_in") is False


def test_same_price_sensor_with_different_attributes_is_preserved():
    config = (
        "{...config, load_cost_forecast_method: 'sensor', load_cost_forecast_sensor: 'sensor.prices',"
        " load_cost_forecast_sensor_attributes: ['import_today'],"
        " production_price_forecast_method: 'sensor', production_price_forecast_sensor: 'sensor.prices',"
        " production_price_forecast_sensor_attributes: ['export_today']}"
    )
    answers = f"w.initialAnswers({config})"
    assert _run(f"{answers}.separate_feed_in") is True
    patch = _run(f"w.buildConfigPatch({answers}, {config})")
    assert "production_price_forecast_method" not in patch
    assert "production_price_forecast_sensor" not in patch
    # switching to the shared sensor copies the import attributes too
    same = f"{{...{answers}, change_feed_in: true, export_price_source: 'same_sensor'}}"
    same_patch = _run(f"w.buildConfigPatch({same}, {config})")
    assert same_patch["production_price_forecast_method"] == "sensor"
    assert same_patch["production_price_forecast_sensor"] == "sensor.prices"
    assert same_patch["production_price_forecast_sensor_attributes"] == ["import_today"]
    rows = _run(f"w.changedRows({config}, {json.dumps(same_patch)})")
    assert any(r["label"] == "Attributes for the price for energy you send back" for r in rows)
    # changing import attributes elsewhere after opening triggers a save clash
    fresh_config = f"{{...{config}, load_cost_forecast_sensor_attributes: ['other_today']}}"
    assert "load_cost_forecast_sensor_attributes" in _run(
        f"w.changedKeys({json.dumps(same_patch)}, {config}, {fresh_config})"
    )
    # changing import attributes elsewhere after opening triggers a save clash
    fresh_config = f"{{...{config}, load_cost_forecast_sensor_attributes: ['other_today']}}"
    assert "load_cost_forecast_sensor_attributes" in _run(
        f"w.changedKeys({json.dumps(same_patch)}, {config}, {fresh_config})"
    )


def test_feed_in_from_sensor_copies_import_attributes():
    config = (
        "{...config, load_cost_forecast_method: 'sensor', load_cost_forecast_sensor: 'sensor.in',"
        " load_cost_forecast_sensor_attributes: ['custom_today', 'custom_tomorrow'],"
        " production_price_forecast_method: 'constant'}"
    )
    answers = f"{{...w.initialAnswers({config}), feed_in_from_sensor: true}}"
    patch = _run(f"w.buildConfigPatch({answers}, {config})")
    assert patch["production_price_forecast_method"] == "sensor"
    assert patch["production_price_forecast_sensor"] == "sensor.in"
    assert patch["production_price_forecast_sensor_attributes"] == [
        "custom_today",
        "custom_tomorrow",
    ]


def test_export_price_sensor_with_non_sensor_import_is_preserved_unless_changed():
    for method in ("hp_hc_periods", "csv"):
        config = (
            f"{{...config, load_cost_forecast_method: '{method}',"
            " production_price_forecast_method: 'sensor',"
            " production_price_forecast_sensor: 'sensor.export_price'}"
        )
        answers = f"w.initialAnswers({config})"
        assert _run(f"{answers}.separate_feed_in") is True
        patch = _run(f"w.buildConfigPatch({answers}, {config})")
        assert "production_price_forecast_method" not in patch
        assert "production_price_forecast_sensor" not in patch
        assert "photovoltaic_production_sell_price" not in patch
    # explicitly opting in replaces the export sensor with the fixed sell price
    for method in ("hp_hc_periods", "csv"):
        non_sensor_config = (
            f"{{...config, load_cost_forecast_method: '{method}',"
            " production_price_forecast_method: 'sensor',"
            " production_price_forecast_sensor: 'sensor.export_price'}"
        )
        non_sensor_answers = f"w.initialAnswers({non_sensor_config})"
        assert "prices" in _run(
            f"w.visibleSteps({non_sensor_answers}, {non_sensor_config}).map(s => s.id)"
        )
        price_keys = _run(
            f"w.visibleFields(w.STEPS.find(s => s.id === 'prices'), {non_sensor_answers}, {non_sensor_config}).map(f => f.key)"
        )
        if method == "csv":
            assert "load_peak_hours_cost" not in price_keys
            assert "load_offpeak_hours_cost" not in price_keys
        else:
            assert "load_peak_hours_cost" in price_keys
            assert "load_offpeak_hours_cost" in price_keys
        replace_patch = _run(
            f"w.buildConfigPatch({{...{non_sensor_answers}, change_fixed_feed_in: true,"
            f" photovoltaic_production_sell_price: 0.08}}, {non_sensor_config})"
        )
        assert replace_patch["production_price_forecast_method"] == "constant"
        assert replace_patch["photovoltaic_production_sell_price"] == 0.08
        if method == "csv":
            assert "load_peak_hours_cost" not in replace_patch
            assert "load_offpeak_hours_cost" not in replace_patch
    # CSV import without a separate export sensor keeps the prices step hidden
    csv_only = "{...config, load_cost_forecast_method: 'csv'}"
    assert "prices" not in _run(
        f"w.visibleSteps(w.initialAnswers({csv_only}), {csv_only}).map(s => s.id)"
    )


def test_unticking_dynamic_contract_still_preserves_separate_export_sensor():
    config = (
        "{...config, load_cost_forecast_method: 'sensor', load_cost_forecast_sensor: 'sensor.in',"
        " production_price_forecast_method: 'sensor', production_price_forecast_sensor: 'sensor.out'}"
    )
    patch = _run(
        f"w.buildConfigPatch({{...w.initialAnswers({config}), dynamic_contract: false}}, {config})"
    )
    assert patch["load_cost_forecast_method"] == "hp_hc_periods"
    assert "production_price_forecast_method" not in patch
    assert "production_price_forecast_sensor" not in patch


def test_separate_export_sensor_can_be_changed_when_user_opts_in():
    config = (
        "{...config, load_cost_forecast_method: 'sensor', load_cost_forecast_sensor: 'sensor.in',"
        " production_price_forecast_method: 'sensor', production_price_forecast_sensor: 'sensor.out'}"
    )
    step = "w.STEPS.find(s => s.id === 'dynamic')"
    # 1. Pick a different export sensor
    sep = f"{{...w.initialAnswers({config}), change_feed_in: true, export_price_source: 'separate_sensor', production_price_forecast_sensor: ' sensor.out_new '}}"
    sep_patch = _run(f"w.buildConfigPatch({sep}, {config})")
    assert sep_patch["production_price_forecast_method"] == "sensor"
    assert sep_patch["production_price_forecast_sensor"] == "sensor.out_new"
    sep_rows = _run(f"w.changedRows({config}, {json.dumps(sep_patch)})")
    assert sep_rows == [
        {
            "label": "Export price sensor",
            "before": "sensor.out",
            "after": "sensor.out_new",
        }
    ]
    # empty export sensor is refused when editing it
    empty_sep = f"{{...w.initialAnswers({config}), change_feed_in: true, export_price_source: 'separate_sensor', production_price_forecast_sensor: '  '}}"
    problems = _run(f"w.validateStep({step}, {empty_sep})")
    assert len(problems) == 1
    assert "Export price sensor" in problems[0]
    # 2. Switch to sharing the import sensor
    same = f"{{...w.initialAnswers({config}), change_feed_in: true, export_price_source: 'same_sensor'}}"
    same_patch = _run(f"w.buildConfigPatch({same}, {config})")
    assert same_patch["production_price_forecast_method"] == "sensor"
    assert same_patch["production_price_forecast_sensor"] == "sensor.in"
    # 3. Switch to a fixed sell price (shows the prices step)
    fixed = f"{{...w.initialAnswers({config}), change_feed_in: true, export_price_source: 'constant', photovoltaic_production_sell_price: 0.05}}"
    assert "prices" in _run(f"w.visibleSteps({fixed}, {config}).map(s => s.id)")
    fixed_patch = _run(f"w.buildConfigPatch({fixed}, {config})")
    assert fixed_patch["production_price_forecast_method"] == "constant"
    assert fixed_patch["photovoltaic_production_sell_price"] == 0.05


def test_dry_run_outcome_reports_each_case_clearly():
    ok = _run("w.dryRunOutcome(200, {status: 'ok', plan: [{}, {}, {}], warnings: [], errors: []})")
    assert ok["kind"] == "success"
    assert "3-step plan" in ok["messages"][0]
    assert "No existing live plan was replaced" in ok["messages"][0]

    infeasible = _run(
        "w.dryRunOutcome(200, {status: 'infeasible', plan: [], run_record: {error_message: 'infeasible'}, warnings: [], errors: []})"
    )
    assert infeasible["kind"] == "error"
    assert "no feasible plan" in infeasible["messages"][0]
    assert "left untouched" in infeasible["messages"][0]

    no_cache = _run(
        "w.dryRunOutcome(400, {status: 'not-run', plan: null, warnings: ['Dry run: no usable Open-Meteo forecast has been saved, and a dry run calls no forecast service.'], errors: ['The inputs could not be built']})"
    )
    assert no_cache["kind"] == "warn"
    assert "No saved weather forecast" in no_cache["messages"][0]
    assert "left untouched" in no_cache["messages"][0]

    busy = _run(
        "w.dryRunOutcome(429, {status: 'not-run', plan: null, warnings: [], errors: ['Another dry run is running']})"
    )
    assert busy["kind"] == "warn"
    assert "Another dry run" in busy["messages"][0]

    ha_down = _run(
        "w.dryRunOutcome(400, {status: 'not-run', plan: null, warnings: [], errors: ['Unable to obtain configuration from Home Assistant']})"
    )
    assert ha_down["kind"] == "error"
    assert any("cannot reach Home Assistant" in m for m in ha_down["messages"])


def test_csv_weather_method_has_an_option():
    step = "w.STEPS.find(s => s.id === 'solar')"
    assert "csv" in _run(
        f"{step}.fields.find(f => f.key === 'weather_forecast_method').options.map(o => o.value)"
    )


def test_device_hours_must_fit_the_time_step():
    step = "w.STEPS.find(s => s.id === 'device')"
    base = "{...w.initialAnswers(config), starter_load: true, time_step_minutes: 30, starter_hours: %s}"
    assert _run(f"w.validateStep({step}, {base % 1.5})") == []
    problems = _run(f"w.validateStep({step}, {base % 0.25})")
    assert len(problems) == 1
    assert "30 minutes" in problems[0]


def test_skipped_device_step_shows_the_devices_already_planned():
    note = _run(
        "w.deviceNote({number_of_deferrable_loads: 2, nominal_power_of_deferrable_loads: [3000, 750],"
        " operating_hours_of_each_deferrable_load: [4, 0]})"
    )
    assert "device 0 (3000 W for 4 h)" in note
    assert "device 1" not in note
    assert "no devices" in _run("w.deviceNote({number_of_deferrable_loads: 0})")


def test_a_device_with_a_power_profile_is_an_existing_device():
    config = (
        "{number_of_deferrable_loads: 1, nominal_power_of_deferrable_loads: [[1000, 1000]],"
        " operating_hours_of_each_deferrable_load: [0]}"
    )
    assert "device 0 (a power profile)" in _run(f"w.deviceNote({config})")
    assert _run(f"w.starterSummary({config})") == "a power profile"


def test_enabling_the_first_device_when_none_are_active_is_a_change():
    config = (
        "{number_of_deferrable_loads: 0, nominal_power_of_deferrable_loads: [3000],"
        " operating_hours_of_each_deferrable_load: [4]}"
    )
    assert _run(f"w.starterSummary({config})") == "none"
    rows = _run(
        f"w.changedRows({config}, w.starterPatch({{starter_power: 3000, starter_hours: 4}}, {config}))"
    )
    assert rows == [{"label": "Device to schedule", "before": "none", "after": "3000 W for 4 h"}]


def _hints(*lines):
    return _run(f"w.optimizationHints({json.dumps(list(lines))})")


def test_failed_first_run_hints_name_the_likely_cause():
    unreachable = _hints(
        "ERROR - web_server - Unable to obtain configuration from Home Assistant at: http://x/api/config",
        "ERROR - web_server - Error details: ClientConnectorDNSError",
    )
    assert len(unreachable) == 1
    assert "cannot reach Home Assistant" in unreachable[0]
    # a refused token is not reported as an unreachable Home Assistant
    refused = _hints(
        "ERROR - web_server - Unable to obtain configuration from Home Assistant at: http://x",
        "ERROR - web_server - Error details: ClientResponseError, HTTP 401",
    )
    assert len(refused) == 1
    assert "token" in refused[0]
    history = _hints("WARNING - web_server - Skipped 2 of 2 days due to missing history data")
    assert len(history) == 1
    assert "history" in history[0]
    gaps = _hints(
        "WARNING - x - 5 of 9 recorded states of sensor.a are not numbers; read as missing values"
    )
    assert "gaps" in gaps[0]
    number = _hints(
        "ERROR - x - None of the recorded states of sensor.a in the requested days is a number"
    )
    assert len(number) == 1
    assert "plain number" in number[0]
    assert "Solcast" in _hints("ERROR - x - Solcast error: Issue with request, check API key")[0]
    assert (
        "weather forecast"
        in _hints("ERROR - x - Failed to fetch weather forecast from Open-Meteo")[0]
    )
    assert _hints("ERROR - x - something nobody has seen before") == []


def test_the_reply_of_a_failed_run_is_read_as_log_lines():
    assert _run('w.logLines(\'["a", "b", 3]\')') == ["a", "b"]
    assert _run("w.logLines('plain\\ntext')") == ["plain", "text"]


def test_the_device_step_explains_the_switching_automation():
    details = _run("w.STEPS.find(s => s.id === 'device').details")
    assert "sensor.p_deferrable0" in details["example"]
    assert "automation" in details["summary"]
    assert (
        _run("w.STEPS.find(s => s.id === 'device').details.visible({starter_load: false})") is False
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
    assert sensor == [
        "Home power sensor (without the loads EMHASS controls): this cannot be empty."
    ]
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


def test_the_wizard_name_is_the_configuration_pages_name():
    """The wizard's device name is deferrable_load_names[0] (#1500): read back and saved."""
    assert _run(
        "(() => { const c = {deferrable_load_names: ['Boiler', 'Pump']};"
        "const a = w.initialAnswers(c); const before = a.starter_name; a.starter_name = 'Heater';"
        "return [before, w.starterPatch(a, c).deferrable_load_names,"
        "'deferrable_load_names' in w.starterPatch(w.initialAnswers(c), c)]; })()"
    ) == ["Boiler", ["Heater", "Pump"], False]
