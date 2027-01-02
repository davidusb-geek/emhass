#!/usr/bin/env python3
"""Generate src/emhass/static/openapi.json from the EMHASS route map + schema sources.

Stdlib only. Run: python scripts/generate_openapi.py
"""

import argparse
import json
import os
import re
from pathlib import Path

# HTML/UI + framework routes excluded from the JSON-API contract.
# `/static/{filename}` is Quart's auto-registered asset endpoint (not an API surface);
# the others are the browser config/landing/template pages.
SKIP = {
    "/",
    "/index",
    "/template",
    "/configuration",
    "/setup",
    "/ha-entities",
    "/ha-status",
    "/static/{filename}",
    "/login",
    "/logout",
    "/api-token",
}

# path -> set of documented methods (used by both the guard and the path assembly).
CURATED = {
    "/get-config": {"GET"},
    "/get-config/defaults": {"GET"},
    "/get-config/server-changes": {"GET"},
    "/set-config": {"POST"},
    "/set-config/confirm-server": {"POST"},
    "/get-json": {"POST"},
    "/action/{action_name}": {"POST"},
    "/api/v1/last-run": {"GET"},
    "/api/v1/plan": {"GET"},
    "/api/v1/dry-run/{action_name}": {"POST"},
    "/healthz": {"GET"},
    "/participant/v1/{op}": {"GET", "POST"},
    # served by the same route as /participant/v1/{op} (its path takes a slash)
    "/participant/v1/commit/{commit_id}": {"GET"},
}

# documented paths served by another path's route: kept while that one is live
SERVED_BY = {"/participant/v1/commit/{commit_id}": "/participant/v1/{op}"}

_ATOMIC = {
    "string": {"type": "string"},
    "int": {"type": "integer"},
    "float": {"type": "number"},
    "boolean": {"type": "boolean"},
    "time": {"type": "string"},
    "object": {"type": "object"},
}


def _base_schema(base: str, param: dict) -> dict:
    if base == "select":
        return {"type": "string", "enum": list(param.get("select_options", []))}
    if base in _ATOMIC:
        return dict(_ATOMIC[base])
    raise SystemExit(
        f"generate_openapi: unknown input base type {base!r} (param input={param.get('input')!r})"
    )


def _input_to_schema(input_str: str, param: dict, scalar_default: bool = False) -> dict:
    """Map a param_definitions `input` string + param dict to an OpenAPI schema.

    For array.* inputs, the param `default_value` is the per-element scalar template,
    so it is placed on items.default; scalars get `default` directly. title/description/
    x-unit annotate the outermost property.

    `scalar_default` is True for an array.* param whose shipped default in
    config_defaults.json is a plain scalar (so /get-config returns a scalar until a list is
    saved, and a list or a scalar is accepted). The property is then
    `{"anyOf": [<element schema>, <array schema>]}`, with the annotations on the outer
    object and the element default where it is for a plain array.
    """
    parts = input_str.split(".")
    leaf = _base_schema(parts[-1], param)
    dv = param.get("default_value", None)
    if dv is not None:
        leaf["default"] = dv
    if param.get("minimum") is not None:
        leaf["minimum"] = param["minimum"]
    if param.get("maximum") is not None:
        leaf["maximum"] = param["maximum"]
    schema = leaf
    for _ in parts[:-1]:  # one wrap per leading "array"
        schema = {"type": "array", "items": schema}
    if scalar_default and len(parts) == 2 and parts[0] == "array":
        element = {key: value for key, value in leaf.items() if key != "default"}
        schema = {"anyOf": [element, schema]}
    if "schema" in param:
        # The param's own JSON schema, when `input` (which drives the web UI's
        # widget) is too coarse to describe it, e.g. a list of objects (site).
        schema = json.loads(json.dumps(param["schema"]))
    if param.get("friendly_name"):
        schema["title"] = param["friendly_name"]
    desc = (param.get("Description") or "").strip()
    unit = param.get("unit")
    if unit and unit not in ("none", ""):
        schema["x-unit"] = unit
        desc = (desc + f" (unit: {unit})").strip()
    if desc:
        schema["description"] = desc
    return schema


def _has_scalar_default(config_defaults: dict, key: str) -> bool:
    """True when config_defaults.json ships a plain (non-null, non-list, non-object) value."""
    value = config_defaults.get(key)
    return value is not None and not isinstance(value, list | dict)


def build_config_component(param_defs: dict, config_defaults: dict) -> dict:
    """Flatten param_definitions sections into a single OpenAPI object schema.

    `config_defaults` (config_defaults.json) decides which array.* params also accept a
    scalar: those whose shipped default is a scalar, see `_input_to_schema`.

    Raises if a param key appears in more than one section (don't silently overwrite).
    """
    props: dict = {}
    for params in param_defs.values():
        for key, param in params.items():
            if key in props:
                raise SystemExit(f"generate_openapi: duplicate param key {key!r} across sections")
            props[key] = _input_to_schema(
                param["input"], param, _has_scalar_default(config_defaults, key)
            )
    return {"type": "object", "properties": props}


def _normalise_path(rule: str) -> str:
    """Convert a Werkzeug rule to OpenAPI path style: ``<x>`` / ``<conv:x>`` -> ``{x}``."""
    return re.sub(r"<(?:[^:<>]+:)?([^<>]+)>", r"{\1}", rule)


def discovered_routes() -> set[tuple[str, str]]:
    """Return {(path, METHOD)} from the live Quart url_map. Normalises <x> -> {x}."""
    # importing the web server configures API access control: never let that write a token file
    os.environ["EMHASS_API_TOKEN_AUTOGENERATE"] = "false"
    from emhass.web_server import app

    out: set[tuple[str, str]] = set()
    for rule in app.url_map.iter_rules():
        path = _normalise_path(rule.rule)
        for method in rule.methods or set():
            if method in ("HEAD", "OPTIONS"):
                continue
            out.add((path, method))
    return out


def assert_no_undocumented(routes: set, curated: dict, skip: set) -> None:
    for path, method in routes:
        if path in skip:
            continue
        if path not in curated or method not in curated[path]:
            raise SystemExit(
                f"generate_openapi: undocumented route {method} {path} — add to CURATED or SKIP"
            )


_REPO = Path(__file__).resolve().parents[1]
_PARAM_DEFS = _REPO / "src" / "emhass" / "static" / "data" / "param_definitions.json"
_CONFIG_DEFAULTS = _REPO / "src" / "emhass" / "data" / "config_defaults.json"
_RUNTIME_PARAMS = _REPO / "src" / "emhass" / "static" / "data" / "runtime_params.json"
_LAST_RUN_SCHEMA = _REPO / "docs" / "api" / "v1" / "last-run.schema.json"
_PLAN_SCHEMA = _REPO / "docs" / "api" / "v1" / "plan.schema.json"
_DRY_RUN_SCHEMA = _REPO / "docs" / "api" / "v1" / "dry-run.schema.json"
_HEALTHZ_SCHEMA = _REPO / "docs" / "api" / "healthz.schema.json"
_OUT = _REPO / "src" / "emhass" / "static" / "openapi.json"

_FORECAST_INPUT_FIELDS = (
    (
        "pv_power_forecast",
        "PV power forecast",
        "W",
        "External PV power forecast (list per timestep or ISO timestamp mapping). "
        "With number_of_inverters > 1, accepts per-inverter nested lists or mappings. "
        "A string list literal is not accepted together with pv_power_forecast_p10.",
    ),
    (
        "pv_power_forecast_p10",
        "PV power forecast (P10)",
        "W",
        "Optional P10 companion forecast aligned with pv_power_forecast.",
    ),
    (
        "load_power_forecast",
        "Load power forecast",
        "W",
        "External load power forecast (list per timestep or ISO timestamp mapping).",
    ),
    (
        "load_cost_forecast",
        "Load cost forecast",
        "¤/kWh",
        "External electricity import price forecast (list per timestep or ISO timestamp mapping).",
    ),
    (
        "prod_price_forecast",
        "Production price forecast",
        "¤/kWh",
        "External electricity export price forecast (list per timestep or ISO timestamp mapping).",
    ),
    (
        "outdoor_temperature_forecast",
        "Outdoor temperature forecast",
        "°C",
        "External outdoor temperature forecast (list per timestep or ISO timestamp mapping).",
    ),
)


def _scalar_or_lists(type_: str, depth: int, nullable: bool = True, scalar: bool = True) -> dict:
    """A scalar, or lists nested up to `depth` levels."""
    options = [{"type": type_}] if scalar else []
    items: dict = {"type": [type_, "null"] if nullable else type_}
    for _ in range(depth):
        options.append({"type": "array", "items": items})
        items = {"anyOf": [items, {"type": "array", "items": items}]}
    return {"anyOf": options}


# Request forms the runtime parser accepts that are wider than the web UI's widget type:
# key -> (JSON type, list nesting depth). One level covers one value per battery or load,
# two levels cover one series per battery or load, and the capacity keys take one entry per
# capacity tariff component. soc_init and soc_final reject null entries. soc_floor and the
# capacity masks and history reject a bare number.
_RUNTIME_WIRE_TYPES = {
    "soc_init": ("number", 1, False),
    "soc_final": ("number", 1, False),
    "soc_target": ("number", 1),
    "soc_target_timestep": ("integer", 1),
    "battery_discharge_energy_max": ("number", 1),
    "battery_availability": ("number", 2),
    "battery_discharge_availability": ("number", 2),
    "def_availability": ("number", 2),
    "soc_floor": ("number", 2, True, False),
    "current_period_peak": ("number", 1),
}
# One list for a single capacity tariff component, or one list per component where null
# leaves that component unset.
_CAPACITY_SERIES_KEYS = (
    "capacity_charge_window",
    "capacity_charge_consideration",
    "capacity_charge_current_interval_history",
)
# Declared as "object" for the web UI, sent as a list with one object per load or tank.
_OBJECT_LIST_KEYS = ("def_load_config", "shared_thermal_tanks")
_PER_INVERTER_FORECASTS = ("pv_power_forecast", "pv_power_forecast_p10")
# One value per deferrable load, one value for every load, or a JSON list string.
_PER_LOAD_STATE_KEYS = (
    "def_current_state",
    "def_current_on_timesteps",
    "def_current_off_timesteps",
    "def_current_power",
    "def_current_operating_timesteps",
)
# Keys where an explicit null means the same as leaving the key out, on every action.
# soc_target is not one of them: the day-ahead and perfect runs convert it to a number.
_NULLABLE_RUNTIME_KEYS = (
    "first_time_step_effective_time",
    "first_time_step_elapsed_import",
    "prediction_horizon",
    "soc_target_timestep",
    "battery_availability",
    "battery_discharge_availability",
    "def_availability",
    "battery_discharge_energy_max",
    "soc_floor",
    "current_period_peak",
    *_CAPACITY_SERIES_KEYS,
)


def _web_actions() -> list[str]:
    """Return sorted action names accepted by POST /action/{action_name}."""
    os.environ["EMHASS_API_TOKEN_AUTOGENERATE"] = "false"
    from emhass.web_server import WEB_ACTIONS

    return sorted(WEB_ACTIONS)


def build_runtime_params_component(runtime_params: dict) -> dict:
    """Build the OpenAPI RuntimeParams object schema from runtime_params.json and forecast keys."""
    props: dict = {}
    for params in runtime_params.values():
        for key, param in params.items():
            if key in props:
                raise SystemExit(
                    f"generate_openapi: duplicate runtime param key {key!r} across sections"
                )
            schema = _input_to_schema(param["input"], param)
            annotations = {
                name: value
                for name, value in schema.items()
                if name in ("title", "description", "x-unit", "externalDocs")
            }
            if key in _RUNTIME_WIRE_TYPES:
                schema = _scalar_or_lists(*_RUNTIME_WIRE_TYPES[key]) | annotations
            elif key in _CAPACITY_SERIES_KEYS:
                series = {"type": "array", "items": {"type": "number"}}
                per_component = {"type": "array", "items": {"anyOf": [series, {"type": "null"}]}}
                schema = {"anyOf": [series, per_component]} | annotations
            elif key in _OBJECT_LIST_KEYS:
                schema = {"type": "array", "items": {"type": "object"}} | annotations
            elif key in _PER_LOAD_STATE_KEYS:
                item = schema["items"]
                forms = [item, {"type": "array", "items": item}, {"type": "string"}]
                schema = {"anyOf": forms} | annotations
            if key in _NULLABLE_RUNTIME_KEYS:
                if "anyOf" not in schema:
                    outer = {*annotations, "default"}
                    value = {k: v for k, v in schema.items() if k not in outer}
                    schema = {"anyOf": [value]} | {k: v for k, v in schema.items() if k in outer}
                schema["anyOf"] = [*schema["anyOf"], {"type": "null"}]
            props[key] = schema
    for key, title, unit, desc in _FORECAST_INPUT_FIELDS:
        if key in props:
            raise SystemExit(f"generate_openapi: forecast key {key!r} duplicates a runtime param")
        props[key] = {
            "anyOf": [
                {"type": "array", "items": {"type": "number"}},
                {"type": "object", "additionalProperties": {"type": "number"}},
            ],
            "title": title,
            "x-unit": unit,
            "description": f"{desc} (unit: {unit})",
        }
    for key in _PER_INVERTER_FORECASTS:
        flat = props[key]["anyOf"]
        props[key]["anyOf"] = [*flat, {"type": "array", "items": {"anyOf": list(flat)}}]
    # The parser also reads a string holding a list literal, such as "[1, 2, 3]", except for
    # the P10 pair: pv_power_forecast_p10, and pv_power_forecast when both are sent.
    pv_without_string = list(props["pv_power_forecast"]["anyOf"])
    for key, *_ in _FORECAST_INPUT_FIELDS:
        if key == "pv_power_forecast_p10":
            continue
        props[key]["anyOf"] = [*props[key]["anyOf"], {"type": "string"}]
    return {
        "type": "object",
        "additionalProperties": True,
        "description": (
            "Runtime parameters passed to POST /action/{action_name}. Includes the "
            "runtime-only optimization keys from runtime_params.json and the per-call "
            "forecast inputs. Any configuration key from Config may also be overridden "
            "at runtime, so additionalProperties remains true."
        ),
        "properties": props,
        "dependentSchemas": {
            "pv_power_forecast_p10": {
                "properties": {"pv_power_forecast": {"anyOf": pv_without_string}}
            }
        },
    }


_PARTICIPANT_API = (
    "https://github.com/davidusb-geek/emhass/blob/master/"
    "src/emhass/static/participant-api/participant-api.v1.json"
)
_PLAN_OUTPUT_DOC = "https://github.com/davidusb-geek/emhass/blob/master/docs/plan_output_schema.md"


_RETRY_AFTER_HEADER = {
    "Retry-After": {
        "description": "Seconds to wait before retrying the request.",
        "schema": {"type": "integer"},
    }
}


def _load_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("$schema", None)  # not meaningful inside an openapi component
    data.pop("$id", None)
    return data


def _schema_version() -> str:
    from emhass.command_line import EMHASS_SCHEMA_VERSION

    return EMHASS_SCHEMA_VERSION


_HTTP_METHODS = ("get", "put", "post", "delete", "options", "head", "patch", "trace")


def build_spec(routes: set | None = None) -> dict:
    # `routes` lets the caller pass an already-discovered set (avoids importing
    # emhass.web_server twice per generation); falls back to discovery when called standalone.
    if routes is None:
        routes = discovered_routes()
    param_defs = json.loads(_PARAM_DEFS.read_text(encoding="utf-8"))
    config_defaults = json.loads(_CONFIG_DEFAULTS.read_text(encoding="utf-8"))
    runtime_params = json.loads(_RUNTIME_PARAMS.read_text(encoding="utf-8"))
    components = {
        "Config": build_config_component(param_defs, config_defaults),
        "RuntimeParams": build_runtime_params_component(runtime_params),
        "LastRun": _load_json(_LAST_RUN_SCHEMA),
        "Plan": _load_json(_PLAN_SCHEMA),
        "DryRun": _load_json(_DRY_RUN_SCHEMA),
        "Healthz": _load_json(_HEALTHZ_SCHEMA),
    }
    config_ref = {"$ref": "#/components/schemas/Config"}

    def json_ct(schema: dict) -> dict:
        return {"content": {"application/json": {"schema": schema}}}

    paths = {
        "/get-config": {
            "get": {
                "summary": "Current config",
                "responses": {"200": {"description": "Config JSON", **json_ct(config_ref)}},
            }
        },
        "/get-config/defaults": {
            "get": {
                "summary": "Default config",
                "responses": {"200": {"description": "Default config JSON", **json_ct(config_ref)}},
            }
        },
        "/set-config": {
            "post": {
                "summary": "Save config",
                "requestBody": json_ct(config_ref),
                "responses": {
                    "200": {"description": "Saved"},
                    "400": {"description": "Empty/invalid config"},
                    "409": {"description": "Another save is running; nothing was saved, retry"},
                    "500": {"description": "Save failure"},
                },
            }
        },
        "/get-config/server-changes": {
            "get": {
                "summary": "Stored logins and tokens held until their server is confirmed",
                "description": (
                    "Each stored database login or remote solver token whose server in "
                    "config.json is not the one confirmed for it (kept in server_pins.json in "
                    "the DATA_PATH folder): its label, the confirmed and the named server, and a "
                    "change id. Servers, ports and element ids only, never a login or a token."
                ),
                "responses": {
                    "200": {
                        "description": "The held items",
                        **json_ct(
                            {
                                "type": "object",
                                "properties": {
                                    "items": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "key": {"type": "string"},
                                                "label": {"type": "string"},
                                                "confirmed": {"type": "string"},
                                                "named": {"type": "string"},
                                                "change": {"type": "string"},
                                                "can_confirm": {"type": "boolean"},
                                                "cannot": {"type": ["string", "null"]},
                                            },
                                        },
                                    },
                                    "may_confirm": {"type": "boolean"},
                                    "record_unreadable": {"type": "boolean"},
                                    "rebuild_change": {"type": ["string", "null"]},
                                },
                            }
                        ),
                    },
                    "500": {"description": "The saved settings cannot be read"},
                },
            }
        },
        "/set-config/confirm-server": {
            "post": {
                "summary": "Confirm the server named for a held login or token",
                "description": (
                    "Only a Home Assistant administrator in the web UI opened from the Home "
                    "Assistant sidebar. key is an item's key and change its change id; key "
                    "rebuild with rebuild_change rebuilds a server_pins.json that cannot be read."
                ),
                "requestBody": json_ct(
                    {
                        "type": "object",
                        "required": ["key", "change"],
                        "properties": {"key": {"type": "string"}, "change": {"type": "string"}},
                    }
                ),
                "responses": {
                    "200": {"description": "Confirmed (or rebuilt)"},
                    "400": {"description": "Nothing to confirm for this key, or not confirmable"},
                    "403": {"description": "Not an administrator on ingress"},
                    "409": {
                        "description": "The configuration changed since the page was loaded, "
                        "another save is running, or a folder or link is in the record's place"
                    },
                    "415": {"description": "The body is not declared as JSON"},
                    "500": {"description": "server_pins.json could not be written"},
                },
            }
        },
        "/get-json": {
            "post": {
                "summary": "Convert legacy YAML config to JSON",
                "requestBody": {"content": {"text/plain": {"schema": {"type": "string"}}}},
                "responses": {
                    "200": {"description": "Config JSON", **json_ct(config_ref)},
                    "400": {"description": "YAML parse failure"},
                    "500": {"description": "Conversion failure"},
                },
            }
        },
        "/action/{action_name}": {
            "post": {
                "summary": "Run an EMHASS action",
                # externalDocs belongs on the Operation Object in OpenAPI 3.1
                # (not on a Response Object — strict validators reject the latter).
                "externalDocs": {
                    "description": "Plan output field reference",
                    "url": _PLAN_OUTPUT_DOC,
                },
                "parameters": [
                    {
                        "name": "action_name",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string", "enum": _web_actions()},
                    }
                ],
                "requestBody": json_ct({"$ref": "#/components/schemas/RuntimeParams"}),
                "responses": {
                    "200": {
                        "description": "Optimization plan",
                        "content": {"application/json": {"schema": {"type": "object"}}},
                    },
                    "400": {"description": "Action failure"},
                    "429": {
                        "description": (
                            "Only for the live optimization actions naive-mpc-optim, "
                            "dayahead-optim and perfect-optim: another live optimization is "
                            "already running. This request was rejected and not run (it is not "
                            "queued and does not replace the running one); retry after the "
                            "delay in Retry-After."
                        ),
                        "headers": _RETRY_AFTER_HEADER,
                    },
                    "503": {
                        "description": (
                            "Only for the live optimization actions naive-mpc-optim, "
                            "dayahead-optim and perfect-optim: the live optimization lock "
                            "could not be opened. The request failed closed and was not run; "
                            "retry after the delay in Retry-After."
                        ),
                        "headers": _RETRY_AFTER_HEADER,
                    },
                },
            }
        },
        "/api/v1/last-run": {
            "get": {
                "summary": "Most recent run metadata",
                "responses": {
                    "200": {
                        "description": "Last-run envelope",
                        **json_ct({"$ref": "#/components/schemas/LastRun"}),
                    }
                },
            }
        },
        "/api/v1/plan": {
            "get": {
                "summary": "Latest optimization plan",
                "responses": {
                    "200": {
                        "description": "Plan envelope",
                        **json_ct({"$ref": "#/components/schemas/Plan"}),
                    }
                },
            }
        },
        "/participant/v1/{op}": {
            "get": {
                "parameters": [
                    {
                        "name": "op",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string", "enum": ["describe"]},
                    }
                ],
                "summary": "describe: this EMHASS's devices, served to a coordinator (opt-in)",
                "description": (
                    "The participant API (draft), off unless participant_api is set; every call "
                    "presents the participant_token secret as a bearer token."
                ),
                "externalDocs": {"url": _PARTICIPANT_API, "description": "participant-api.v1.json"},
                "security": [{"participantToken": []}],
                "responses": {
                    "200": {"description": "Its description (describe)"},
                    "401": {"description": "No or a wrong token"},
                    "404": {"description": "participant_api is not set"},
                    "503": {
                        "description": "No participant_token, params.pkl unreadable,"
                        " or more than one web worker (WEB_CONCURRENCY)"
                    },
                },
            },
            "post": {
                "parameters": [
                    {
                        "name": "op",
                        "in": "path",
                        "required": True,
                        "schema": {"type": "string", "enum": ["baseline", "query", "commit"]},
                    }
                ],
                "summary": "baseline, query or commit (participant API, opt-in)",
                "description": (
                    "Queries have no effect; a commit publishes the chosen plan, saves it as the "
                    "latest results and records it for /api/v1/plan."
                ),
                "externalDocs": {"url": _PARTICIPANT_API, "description": "participant-api.v1.json"},
                "security": [{"participantToken": []}],
                "requestBody": {
                    "required": True,
                    "description": (
                        "baseline and query: a horizon and prices; commit: the chosen "
                        "answer. Bodies are participant-api.v1.json (externalDocs)."
                    ),
                    **json_ct({"type": "object", "additionalProperties": True}),
                },
                "responses": {
                    "200": {"description": "An answer, or a commit's record (one sent again)"},
                    "202": {
                        "description": "A commit taken: it runs now; its outcome is at "
                        "GET /participant/v1/commit/{id}"
                    },
                    "400": {"description": "Not a query or commit of this API"},
                    "401": {"description": "No or a wrong token"},
                    "404": {"description": "participant_api is not set"},
                    "408": {"description": "The body did not arrive within 30 s"},
                    "409": {
                        "description": "A horizon it cannot plan, a plan it did not give, or a "
                        "commit that could not start (the live-optimization lock unavailable, its "
                        "record not saved): nothing ran"
                    },
                    "413": {"description": "A body over 1 MiB"},
                    "429": {
                        "description": "A commit while a live optimization runs; retry after "
                        "the delay in Retry-After",
                        "headers": _RETRY_AFTER_HEADER,
                    },
                    "503": {
                        "description": "No participant_token, params.pkl unreadable, or more "
                        "than one web worker (WEB_CONCURRENCY); retry after Retry-After",
                        "headers": _RETRY_AFTER_HEADER,
                    },
                },
            },
        },
        "/participant/v1/commit/{commit_id}": {
            "parameters": [
                {
                    "name": "commit_id",
                    "in": "path",
                    "required": True,
                    "description": "The commit's id: the query_id its POST named",
                    "schema": {"type": "string"},
                }
            ],
            "get": {
                "summary": "A commit's outcome (participant API, opt-in)",
                "description": (
                    "The record of a commit (CommitResult in participant-api.v1.json): running, "
                    "accepted, refused or partial. Asked for after a commit's answer, or after "
                    "none came, to learn whether it ran."
                ),
                "externalDocs": {"url": _PARTICIPANT_API, "description": "participant-api.v1.json"},
                "security": [{"participantToken": []}],
                "responses": {
                    "200": {"description": "Its record: it ended (accepted, refused or partial)"},
                    "202": {"description": "Its record: still running"},
                    "401": {"description": "No or a wrong token"},
                    "404": {
                        "description": "No commit of that id (never received, or forgotten), "
                        "or participant_api is not set"
                    },
                    "503": {
                        "description": "No participant_token, params.pkl unreadable,"
                        " or more than one web worker (WEB_CONCURRENCY)"
                    },
                },
            },
        },
        "/api/v1/dry-run/{action_name}": {
            "post": {
                "summary": "Solve an optimization and return the plan, writing nothing",
                "description": (
                    "Takes the body of POST /action/{action_name}. Solves as that action "
                    "does, and writes no results file, entity, plan, last-run record, cache "
                    "or model, publishes nothing, and calls no forecast service: it plans "
                    "with the forecasts in the body or those live runs saved. An EMHASS "
                    "without this route answers 404, so it never runs a live solve instead."
                ),
                "externalDocs": {
                    "description": "Plan output field reference",
                    "url": _PLAN_OUTPUT_DOC,
                },
                "parameters": [
                    {
                        "name": "action_name",
                        "in": "path",
                        "required": True,
                        "schema": {
                            "type": "string",
                            "enum": ["perfect-optim", "dayahead-optim", "naive-mpc-optim"],
                        },
                    }
                ],
                "requestBody": json_ct({"type": "object", "additionalProperties": True}),
                "responses": {
                    "200": {
                        "description": "The solver ran; status says how",
                        **json_ct({"$ref": "#/components/schemas/DryRun"}),
                    },
                    "400": {
                        "description": "Refused, or stopped before the solver",
                        **json_ct({"$ref": "#/components/schemas/DryRun"}),
                    },
                    "413": {
                        "description": "The body is over MAX_CONTENT_LENGTH (16 MB)",
                        **json_ct({"$ref": "#/components/schemas/DryRun"}),
                    },
                    "429": {
                        "description": "Another dry run is running; retry after Retry-After",
                        **json_ct({"$ref": "#/components/schemas/DryRun"}),
                    },
                    "500": {
                        "description": "The run failed",
                        **json_ct({"$ref": "#/components/schemas/DryRun"}),
                    },
                },
            }
        },
        "/healthz": {
            "get": {
                "summary": "Liveness/readiness probe",
                "responses": {
                    "200": {
                        "description": "Ready",
                        **json_ct({"$ref": "#/components/schemas/Healthz"}),
                    },
                    "503": {
                        "description": "Not ready",
                        **json_ct({"$ref": "#/components/schemas/Healthz"}),
                    },
                },
            }
        },
    }

    # filter CURATED paths down to what actually exists in url_map (e.g. /healthz pre-AC-4)
    live = {p for p, _ in routes}
    paths = {p: v for p, v in paths.items() if p in live or SERVED_BY.get(p) in live}

    # Access control (emhass.api_auth): every operation but the health check needs the token.
    for path, item in paths.items():
        for method, op in item.items():
            if method not in _HTTP_METHODS:  # a path's own keys (its parameters)
                continue
            if path == "/healthz":
                op["security"] = []
                continue
            op.setdefault("responses", {}).setdefault(
                "401", {"$ref": "#/components/responses/Unauthorized"}
            )
            op["responses"].setdefault("503", {"$ref": "#/components/responses/AuthUnavailable"})

    return {
        "openapi": "3.1.0",
        "info": {
            "title": "EMHASS API",
            "version": _schema_version(),
            "description": (
                "Machine-readable contract for the EMHASS JSON API. `default` values are "
                "sourced from param_definitions.json (the maintainer-declared source of "
                "truth); runtime currently loads config_defaults.json, which is kept aligned "
                "but not enforced in code.\n\n"
                "Authentication: every operation except `/healthz` needs `Authorization: Bearer "
                "<token>`, where the token is `EMHASS_API_TOKEN` or `emhass_api_token` (options.json, "
                "secrets file), or the token EMHASS generated into `<data folder>/emhass_api_token` "
                "when none is configured. With no usable token the server answers 503. Home Assistant "
                "add-on users reach the web UI through ingress, which needs no token. "
                "The participant API (`/participant/v1/...`, opt-in) is the exception: it takes "
                "the `participant_token` secret as its bearer token instead (participantToken), "
                "never the API token, and is not served through ingress. "
                "See docs/api_authentication.md."
            ),
        },
        "security": [{"bearerAuth": []}],
        "paths": paths,
        "components": {
            "schemas": components,
            "securitySchemes": {
                "bearerAuth": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "The EMHASS API token, sent as `Authorization: Bearer <token>`.",
                },
                "participantToken": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "The participant_token secret (participant API only)",
                },
            },
            "responses": {
                "Unauthorized": {
                    "description": "No valid token. The `WWW-Authenticate: Bearer` header says how to authenticate.",
                    "headers": {"WWW-Authenticate": {"schema": {"type": "string"}}},
                    "content": {"text/plain": {"schema": {"type": "string"}}},
                },
                "AuthUnavailable": {
                    "description": (
                        "API access control is not usable: no token is configured and none can be "
                        "generated, or a token source cannot be read. Nothing was run."
                    ),
                    "content": {"text/plain": {"schema": {"type": "string"}}},
                },
            },
        },
    }


def generate() -> dict:
    routes = discovered_routes()
    assert_no_undocumented(routes, CURATED, SKIP)
    return build_spec(routes)


def main(argv=None) -> int:
    argparse.ArgumentParser(description="Generate EMHASS openapi.json").parse_args(argv)
    spec = generate()
    _OUT.write_text(json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {_OUT.relative_to(_REPO)} ({len(spec['paths'])} paths)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
