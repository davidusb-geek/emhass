import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RP = REPO / "src" / "emhass" / "static" / "data" / "runtime_params.json"
# Config surfaces a runtime-only key must NOT appear in (see test_keys_disjoint_from_config).
PARAM_DEFINITIONS = REPO / "src" / "emhass" / "static" / "data" / "param_definitions.json"
CONFIG_DEFAULTS = REPO / "src" / "emhass" / "data" / "config_defaults.json"

VALID_INPUT = {
    "int",
    "float",
    "boolean",
    "string",
    "object",
    "select",
    "time",
    "array.int",
    "array.float",
    "array.boolean",
    "array.string",
    "array.time",
    "array.object",
    "array.array.float",
}
VALID_UNIT = {
    "W",
    "Wh",
    "kWh",
    "¤/kWh",
    "€",
    "%",
    "fraction",
    "°C",
    "°",
    "min",
    "h",
    "days",
    "timesteps",
    "count",
    "s",
    "none",
}
# Locked by the AC-2b completeness scan of treat_runtimeparams (utils.py):
# the runtime-only optimization knobs that are in NEITHER param_definitions.json
# NOR config_defaults.json. adjusted_pv_model_max_age / open_meteo_cache_max_age
# were dropped after the scan found them to be config params (Bucket C).
EXPECTED_KEYS = {
    "prediction_horizon",
    "first_time_step_effective_time",
    "first_time_step_elapsed_import",
    "soc_init",
    "soc_final",
    "soc_target",
    "soc_target_timestep",
    "battery_discharge_availability",
    "soc_floor",
    "current_period_peak",
    "capacity_charge_window",
    "capacity_charge_consideration",
    "capacity_charge_current_interval_history",
    "operating_timesteps_of_each_deferrable_load",
    "alpha",
    "beta",
    "weather_forecast_cache",
    "weather_forecast_cache_only",
    "def_current_state",
    "def_current_power",
    "def_current_operating_timesteps",
    "def_load_config",
    "shared_thermal_tanks",
    "shared_tank_start_temperatures",
    # Publish routing keys (issue #1231)
    "custom_pv_forecast_id",
    "custom_load_forecast_id",
    "custom_pv_curtailment_id",
    "custom_hybrid_inverter_id",
    "custom_batt_forecast_id",
    "custom_batt_soc_forecast_id",
    "custom_grid_forecast_id",
    "custom_cost_fun_id",
    "custom_optim_status_id",
    "custom_unit_load_cost_id",
    "custom_unit_prod_price_id",
    "custom_deferrable_forecast_id",
    "custom_deferrable_state_id",
    "custom_predicted_temperature_id",
    "custom_heating_demand_id",
    "publish_prefix",
    "entity_save",
}


def _entries():
    data = json.loads(RP.read_text(encoding="utf-8"))
    for section, params in data.items():
        assert isinstance(params, dict), f"section {section} is not an object"
        yield from params.items()


class TestRuntimeParams(unittest.TestCase):
    def test_file_parses(self):
        self.assertTrue(RP.exists(), f"missing {RP}")
        json.loads(RP.read_text(encoding="utf-8"))

    def test_required_fields(self):
        for key, val in _entries():
            for field in ("friendly_name", "Description", "input", "default_value", "unit"):
                self.assertIn(field, val, f"{key} missing {field}")

    def test_input_and_unit_enums(self):
        for key, val in _entries():
            self.assertIn(val["input"], VALID_INPUT, f"{key} bad input {val['input']!r}")
            self.assertIn(val["unit"], VALID_UNIT, f"{key} bad unit {val['unit']!r}")

    def test_no_applies_to(self):
        # applicability lives in the openapi operations (AM-1b), not the data file
        for key, val in _entries():
            self.assertNotIn("applies_to", val, f"{key} must not carry applies_to")

    def test_expected_keys_present(self):
        keys = {
            k for _s, params in json.loads(RP.read_text(encoding="utf-8")).items() for k in params
        }
        missing = EXPECTED_KEYS - keys
        self.assertEqual(missing, set(), f"missing expected keys: {missing}")

    def test_keys_disjoint_from_config(self):
        # Runtime-only contract: a runtime_params.json key must appear in NEITHER
        # param_definitions.json (the config/GUI form surface) NOR config_defaults.json.
        # Overlap means the key is a config parameter overridable at runtime (a Bucket-C
        # key), not a runtime-only knob, so it must not live here. Guards future drift.
        runtime_keys = {
            k for _s, params in json.loads(RP.read_text(encoding="utf-8")).items() for k in params
        }
        param_def = json.loads(PARAM_DEFINITIONS.read_text(encoding="utf-8"))
        config_keys = {k for _s, params in param_def.items() for k in params}
        config_keys |= set(json.loads(CONFIG_DEFAULTS.read_text(encoding="utf-8")).keys())
        overlap = runtime_keys & config_keys
        self.assertEqual(overlap, set(), f"runtime-only keys must not be config params: {overlap}")

    def test_publish_routing_defaults_match_utils(self):
        import asyncio
        import logging
        import tempfile

        import pandas as pd
        import pytz

        from emhass import utils

        with tempfile.TemporaryDirectory() as tmp:
            emhass_conf = {
                "data_path": Path(tmp),
                "root_path": REPO / "src" / "emhass",
                "associations_path": REPO / "src" / "emhass" / "data" / "associations.csv",
            }
            retrieve_hass_conf = {
                "optimization_time_step": pd.to_timedelta(30, "minutes"),
                "time_zone": pytz.UTC,
                "method_ts_round": "nearest",
            }
            optim_conf = {
                "number_of_deferrable_loads": 1,
                "delta_forecast_daily": pd.Timedelta(days=1),
                "weather_forecast_method": "scrapper",
                "load_forecast_method": "naive",
                "load_cost_forecast_method": "hp_hc_periods",
                "production_price_forecast_method": "constant",
                "outdoor_temperature_forecast_method": "csv",
            }
            params = {
                "retrieve_hass_conf": dict(retrieve_hass_conf),
                "optim_conf": dict(optim_conf),
                "plant_conf": {},
            }
            result = asyncio.run(
                utils.treat_runtimeparams(
                    "{}",
                    params,
                    retrieve_hass_conf,
                    optim_conf,
                    {},
                    "publish-data",
                    logging.getLogger("test_runtime_params"),
                    emhass_conf,
                )
            )
            out_params = json.loads(result[0])
        passed = out_params["passed_data"]
        section = json.loads(RP.read_text(encoding="utf-8"))["Publish routing"]
        single_keys = {
            "custom_pv_forecast_id",
            "custom_load_forecast_id",
            "custom_pv_curtailment_id",
            "custom_hybrid_inverter_id",
            "custom_batt_forecast_id",
            "custom_batt_soc_forecast_id",
            "custom_grid_forecast_id",
            "custom_cost_fun_id",
            "custom_optim_status_id",
            "custom_unit_load_cost_id",
            "custom_unit_prod_price_id",
        }
        list_keys = {
            "custom_deferrable_forecast_id",
            "custom_deferrable_state_id",
            "custom_predicted_temperature_id",
            "custom_heating_demand_id",
        }
        self.assertEqual(set(section), single_keys | list_keys | {"publish_prefix", "entity_save"})
        for key in single_keys:
            self.assertEqual(section[key]["input"], "object", key)
            self.assertEqual(section[key]["default_value"], passed[key], key)
        for key in list_keys:
            self.assertEqual(section[key]["input"], "array.object", key)
            self.assertEqual(section[key]["default_value"], passed[key][0], key)
        self.assertEqual(section["publish_prefix"]["input"], "string")
        self.assertEqual(section["publish_prefix"]["default_value"], passed["publish_prefix"])
        self.assertEqual(section["entity_save"]["input"], "boolean")
        self.assertIs(section["entity_save"]["default_value"], False)


if __name__ == "__main__":
    unittest.main()
