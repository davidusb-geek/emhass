"""
Home Battery Sizing & Techno-Economic ROI Analysis Engine for EMHASS.

Provides both the backend engine for the WebUI Advanced View (`POST /action/battery-techno-economic`)
and the reusable library core for `scripts/battery_techno_economic_analysis.py`.
"""

from __future__ import annotations

import asyncio
import copy
import html
import logging
import math
import pathlib
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import meteorjson as orjson
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytz
from plotly.subplots import make_subplots
from scipy.optimize import brentq

from emhass import last_run, state_files
from emhass.optimization import Optimization
from emhass.retrieve_hass import RetrieveHass
from emhass.utils import (
    RuntimeParamError,
    _fig_to_html,
    _parse_json_dict,
    get_days_list,
    get_yaml_parse,
)

NO_BATTERY_NAME = "No Battery"
COL_YEAR1_ROI = "Year-1 ROI"
COL_STATIC_PAYBACK = "Static Payback"
COL_ESCALATED_PAYBACK = "Escalated Payback"
COL_DISC_PAYBACK = "Disc. Payback"
COL_SENSITIVITY_CASE = "Sensitivity Case"
PLOTLY_LINES_MARKERS = "lines+markers"
NA_PV_ONLY_SIM = "N/A (PV-only sim)"

# Default study configuration dictionary (reused by CLI and WebUI defaults)
DEFAULT_STUDY_CONFIG: dict[str, Any] = {
    "study_title": "EcoFlow STREAM AC 5000 — Home Battery Techno-Economic & ROI Analysis",
    "study_subtitle": "5 kWp PV System • AC-Coupled LFP Battery Sizing & Arbitrage Study",
    "currency_symbol": "€",
    "data_source": {
        # "auto" | "influxdb" | "victoriametrics" | "websocket" | "hass" | "offline_demo"
        "backend": "influxdb",
        "historic_days": 365,
        "use_cached_history": True,
        "output_subdir": "battery_techno_economic",
        "cache_filename": "influx_1y_prepared.pkl",
        "results_filename": "scenarios_1y_results.pkl",
        "pv_sensor": None,
        "load_sensor": None,
        "influxdb_host": None,
        "influxdb_port": None,
        "influxdb_database": None,
        "influxdb_measurement": None,
        "influxdb_use_ssl": None,
        "influxdb_verify_ssl": None,
    },
    "system_overrides": {
        "include_deferrable_loads": False,
        "inverter_is_hybrid": False,
        "set_nodischarge_to_grid": True,
        "compare_grid_arbitrage": True,
        "lookahead_days": 2,
        "photovoltaic_production_sell_price": 0.04,
        "load_peak_hours_cost": None,
        "load_offpeak_hours_cost": None,
    },
    "financial": {
        "elec_inflation_rate": 0.02,
        "discount_rate": 0.03,
        "annual_degradation_rate": 0.015,
        "horizon_warranty_years": 10,
        "horizon_lifetime_years": 15,
        "horizon_plot_years": 20,
    },
    "batteries": [
        {
            "key": "ecoflow_5kwh",
            "name": "EcoFlow 5 kWh",
            "capex": 1699.0,
            "nominal_capacity_wh": 5024.0,
            "charge_power_max_w": 2500.0,
            "discharge_power_max_w": 2500.0,
            "soc_min": 0.10,
            "soc_max": 1.00,
            "ac_rte": 0.75,
            "nocharge_from_grid": True,
            "inverter_is_hybrid": None,
            "warranty_years": 10,
            "rated_cycles": 10000,
        },
        {
            "key": "ecoflow_10kwh",
            "name": "EcoFlow 10 kWh",
            "capex": 2798.0,
            "nominal_capacity_wh": 10048.0,
            "charge_power_max_w": 2500.0,
            "discharge_power_max_w": 2500.0,
            "soc_min": 0.10,
            "soc_max": 1.00,
            "ac_rte": 0.75,
            "nocharge_from_grid": True,
            "inverter_is_hybrid": None,
            "warranty_years": 10,
            "rated_cycles": 10000,
        },
    ],
    "sensitivity": {
        "rte_grid": [0.65, 0.70, 0.75, 0.80, 0.85, 0.90],
        "tariff_multiplier_grid": [0.85, 1.00, 1.15, 1.30, 1.45, 1.60],
        "shared_circuit_power_w": 800.0,
        "promo_capex_discount": 0.20,
    },
}

CANDIDATE_COLOR_PAIRS: list[tuple[str, str]] = [
    ("#0ea5e9", "#38bdf8"),
    ("#10b981", "#34d399"),
    ("#8b5cf6", "#a78bfa"),
    ("#f59e0b", "#fbbf24"),
    ("#ec4899", "#f472b6"),
    ("#14b8a6", "#2dd4bf"),
]
BASELINE_COLOR = "#64748b"

ALLOWED_WEB_BACKENDS = frozenset(
    {"auto", "influxdb", "victoriametrics", "websocket", "hass", "offline_demo"}
)
MAX_WEB_BATTERY_CANDIDATES = 6
MAX_WEB_HISTORIC_DAYS = 730

DISALLOWED_WEB_KEYS = frozenset(
    {
        "output_subdir",
        "cache_filename",
        "results_filename",
        "influxdb_host",
        "influxdb_port",
        "influxdb_username",
        "influxdb_password",
        "victoriametrics_host",
        "hass_url",
        "long_lived_token",
    }
)

# Plain-language hover tooltip explanations for non-specialist users
HEADER_TOOLTIP_PREFIXES: list[tuple[str, str]] = [
    (
        "Usable Cap",
        "Usable battery storage capacity (kWh) inside your Min-to-Max SoC operating window.",
    ),
    (
        "Self-Cons",
        "PV Self-Consumption: % of your rooftop solar energy used directly at home or stored in the battery instead of exported to the grid.",
    ),
    (
        "SelfCons",
        "PV Self-Consumption: % of your rooftop solar energy used directly at home or stored in the battery instead of exported to the grid.",
    ),
    (
        "Autarky",
        "Self-Sufficiency (Autarky): % of your household electricity consumption covered by your own solar + solar-charged battery (100% = zero grid reliance).",
    ),
    (
        "RTE Losses",
        "Round-Trip Efficiency Losses: Electrical energy (kWh/yr) lost as heat during AC-to-DC charging and DC-to-AC discharging.",
    ),
    (
        "PV Chg Share",
        "Share of battery charging energy sourced from excess rooftop solar rather than off-peak grid power.",
    ),
    (
        "Cycles/yr (EFC)",
        "Equivalent Full Cycles per year: Total battery energy discharged divided by nominal pack capacity (two 50% discharges = 1 EFC).",
    ),
    (
        "Cycles ",
        "Equivalent Full Cycles in that month (PV = PV-Only mode, Arb = TOU Grid Arbitrage mode).",
    ),
    (
        "Cycle Horizon",
        "Estimated years of operation before reaching the manufacturer's rated cycle life at this yearly cycling rate.",
    ),
    (
        "CAPEX",
        "Upfront purchase / installation price of the battery system (or incremental cost ΔCAPEX on Marginal rows).",
    ),
    (
        COL_YEAR1_ROI,
        "First-Year Simple Return: Year-1 electricity bill savings divided by the battery purchase cost (CAPEX).",
    ),
    (
        COL_STATIC_PAYBACK,
        "Simple Payback: CAPEX divided by Year-1 bill savings, ignoring future electricity inflation or battery capacity fade.",
    ),
    (
        COL_ESCALATED_PAYBACK,
        "Realistic Nominal Payback: Years until cumulative bill savings recover CAPEX, factoring in annual tariff inflation and battery fade.",
    ),
    (
        COL_DISC_PAYBACK,
        "Discounted Payback: Years until future savings—discounted to today's money at your Discount Rate—recover CAPEX.",
    ),
    (
        "NPV",
        "Net Present Value: Total profit in today's money after subtracting CAPEX and discounting future yearly savings. NPV > 0 means the battery beats earning your Discount Rate.",
    ),
    (
        "IRR",
        "Internal Rate of Return: Effective annualized % return earned on the battery investment over its service life (comparable to an annual interest rate).",
    ),
    (
        "Net Profit",
        "Total un-discounted cash profit earned over the service life after fully paying back CAPEX (plus total % gain on CAPEX).",
    ),
    (
        "LCOS",
        "Levelized Cost of Storage: Battery hardware CAPEX per discounted kWh delivered over its service life. Profitable when lower than your avoided grid tariff spread.",
    ),
]


def _match_header_tooltip(col_str: str) -> str | None:
    for prefix, tip in HEADER_TOOLTIP_PREFIXES:
        if col_str.startswith(prefix) or f" {prefix}" in col_str:
            return tip
    return None


def render_table_with_header_tooltips(
    df: pd.DataFrame,
    table_class: str = "mystyle",
) -> str:
    """Render a DataFrame to escaped HTML and attach plain-language `i` hover tooltips to matching headers."""
    raw_html = df.to_html(classes=table_class, index=False, escape=True, border=0)
    for col in df.columns:
        col_str = str(col)
        matched_tip = _match_header_tooltip(col_str)
        if matched_tip:
            escaped_col = html.escape(col_str)
            escaped_tip = html.escape(matched_tip, quote=True)
            target_th = f"<th>{escaped_col}</th>"
            replacement_th = (
                f'<th><span class="th-with-tip">{escaped_col}'
                f'<button type="button" class="info-tip info-tip-down" '
                f'aria-label="{escaped_tip}" data-tip="{escaped_tip}">i</button></span></th>'
            )
            raw_html = raw_html.replace(target_th, replacement_th, 1)
    return raw_html


@dataclass(frozen=True)
class BatteryScenario:
    """Expanded simulation scenario built from a battery candidate entry."""

    key: str
    candidate_key: str
    candidate_name: str
    label: str
    mode: str  # "baseline" | "pv_only" | "arbitrage"
    color: str
    use_battery: bool
    capex_eur: float
    nominal_capacity_wh: float
    charge_power_max_w: float
    discharge_power_max_w: float
    soc_min: float
    soc_max: float
    ac_rte: float
    nocharge_from_grid: bool
    inverter_is_hybrid: bool
    warranty_years: int = 10
    rated_cycles: int = 10000


@dataclass(frozen=True)
class FinancialAssumptions:
    """Multi-year DCF financial & battery degradation assumptions."""

    currency: str = "€"
    pv_sell_price_eur_kwh: float = 0.04
    elec_inflation_rate: float = 0.02
    discount_rate: float = 0.03
    annual_degradation_rate: float = 0.015
    horizon_warranty_years: int = 10
    horizon_lifetime_years: int = 15
    horizon_plot_years: int = 20

    @classmethod
    def from_study_config(
        cls, study_cfg: dict[str, Any], sell_price: float
    ) -> FinancialAssumptions:
        fin = study_cfg.get("financial", {})
        return cls(
            currency=str(study_cfg.get("currency_symbol", "€")),
            pv_sell_price_eur_kwh=float(sell_price),
            elec_inflation_rate=float(fin.get("elec_inflation_rate", 0.02)),
            discount_rate=float(fin.get("discount_rate", 0.03)),
            annual_degradation_rate=float(fin.get("annual_degradation_rate", 0.015)),
            horizon_warranty_years=int(fin.get("horizon_warranty_years", 10)),
            horizon_lifetime_years=int(fin.get("horizon_lifetime_years", 15)),
            horizon_plot_years=int(fin.get("horizon_plot_years", 20)),
        )


def deep_merge_study_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge a user study config override dictionary onto DEFAULT_STUDY_CONFIG."""
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge_study_config(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _require_finite_number(
    val: Any, field: str, *, low: float | None = None, high: float | None = None
) -> float:
    if isinstance(val, bool) or not isinstance(val, int | float) or not math.isfinite(float(val)):
        raise RuntimeParamError(f"{field} must be a finite number")
    fval = float(val)
    if low is not None and fval < low:
        raise RuntimeParamError(f"{field} must be >= {low}")
    if high is not None and fval > high:
        raise RuntimeParamError(f"{field} must be <= {high}")
    return fval


def _require_bool(val: Any, field: str) -> bool:
    if not isinstance(val, bool):
        raise RuntimeParamError(f"{field} must be a boolean")
    return val


def _allocate_unique_candidate_key(base_key: str, seen_keys: set[str]) -> str:
    """Reserve and return a unique candidate key, trying numeric suffixes until unused."""
    clean_base = "".join(ch.lower() if ch.isalnum() else "_" for ch in base_key).strip("_")
    if not clean_base or clean_base == "no_battery":
        clean_base = "batt"
    cand_key = clean_base
    suffix = 2
    while cand_key in seen_keys:
        cand_key = f"{clean_base}_{suffix}"
        suffix += 1
    seen_keys.add(cand_key)
    return cand_key


def _apply_optional_numeric_fields(
    rt: dict[str, Any],
    target: dict[str, Any],
    specs: list[tuple[str, str, float, float, bool]],
) -> None:
    for rt_key, dst_key, low, high, as_int in specs:
        if rt_key in rt and rt[rt_key] is not None:
            num = _require_finite_number(rt[rt_key], rt_key, low=low, high=high)
            target[dst_key] = int(num) if as_int else num


def _apply_optional_bool_fields(
    rt: dict[str, Any],
    target: dict[str, Any],
    keys: tuple[str, ...],
) -> None:
    for key in keys:
        if key in rt and rt[key] is not None:
            target[key] = _require_bool(rt[key], key)


def _validate_webui_top_level(rt: dict[str, Any], cfg: dict[str, Any]) -> None:
    if "study_title" in rt and rt["study_title"] is not None:
        if not isinstance(rt["study_title"], str) or len(rt["study_title"]) > 120:
            raise RuntimeParamError("study_title must be a string up to 120 characters")
        if rt["study_title"].strip():
            cfg["study_title"] = rt["study_title"].strip()

    if "currency_symbol" in rt and rt["currency_symbol"] is not None:
        if not isinstance(rt["currency_symbol"], str) or not (
            1 <= len(rt["currency_symbol"].strip()) <= 6
        ):
            raise RuntimeParamError("currency_symbol must be a 1-6 character string")
        cfg["currency_symbol"] = rt["currency_symbol"].strip()

    if "backend" in rt and rt["backend"] is not None:
        raw_backend = str(rt["backend"]).strip().lower()
        backend_lookup = {b: b for b in ALLOWED_WEB_BACKENDS}
        if raw_backend not in backend_lookup:
            raise RuntimeParamError(
                f"backend must be one of {', '.join(sorted(ALLOWED_WEB_BACKENDS))}"
            )
        cfg["data_source"]["backend"] = backend_lookup[raw_backend]

    _apply_optional_numeric_fields(
        rt,
        cfg["data_source"],
        [("historic_days", "historic_days", 7.0, float(MAX_WEB_HISTORIC_DAYS), True)],
    )
    _apply_optional_bool_fields(rt, cfg["data_source"], ("use_cached_history",))


def _validate_webui_single_battery(
    item: Any,
    idx: int,
    default_warranty: int,
    seen_keys: set[str],
) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise RuntimeParamError(f"batteries[{idx}] must be an object")
    raw_name = str(item.get("name") or f"Battery {idx + 1}").strip()[:60]
    name = raw_name or f"Battery {idx + 1}"
    cand_key = _allocate_unique_candidate_key(str(item.get("key") or name), seen_keys)

    cap_wh = _require_finite_number(
        item.get("nominal_capacity_wh"),
        f"batteries[{idx}].nominal_capacity_wh",
        low=100.0,
        high=500000.0,
    )
    capex = _require_finite_number(
        item.get("capex"), f"batteries[{idx}].capex", low=1.0, high=500000.0
    )
    p_chg = _require_finite_number(
        item.get("charge_power_max_w", 2500.0),
        f"batteries[{idx}].charge_power_max_w",
        low=50.0,
        high=100000.0,
    )
    p_dis = _require_finite_number(
        item.get("discharge_power_max_w", p_chg),
        f"batteries[{idx}].discharge_power_max_w",
        low=50.0,
        high=100000.0,
    )
    s_min = _require_finite_number(
        item.get("soc_min", 0.10), f"batteries[{idx}].soc_min", low=0.0, high=0.95
    )
    s_max = _require_finite_number(
        item.get("soc_max", 1.00), f"batteries[{idx}].soc_max", low=0.05, high=1.0
    )
    if s_max <= s_min + 0.02:
        raise RuntimeParamError(f"batteries[{idx}].soc_max must exceed soc_min by at least 0.02")
    rte = _require_finite_number(
        item.get("ac_rte", 0.75), f"batteries[{idx}].ac_rte", low=0.25, high=1.0
    )
    w_yr = int(
        _require_finite_number(
            item.get("warranty_years", default_warranty),
            f"batteries[{idx}].warranty_years",
            low=1,
            high=30,
        )
    )
    r_cyc = int(
        _require_finite_number(
            item.get("rated_cycles", 10000),
            f"batteries[{idx}].rated_cycles",
            low=200,
            high=50000,
        )
    )
    hyb = item.get("inverter_is_hybrid")
    if hyb is not None:
        hyb = _require_bool(hyb, f"batteries[{idx}].inverter_is_hybrid")
    no_chg = _require_bool(
        item.get("nocharge_from_grid", True), f"batteries[{idx}].nocharge_from_grid"
    )
    return {
        "key": cand_key,
        "name": name,
        "capex": capex,
        "nominal_capacity_wh": cap_wh,
        "charge_power_max_w": p_chg,
        "discharge_power_max_w": p_dis,
        "soc_min": s_min,
        "soc_max": s_max,
        "ac_rte": rte,
        "nocharge_from_grid": no_chg,
        "inverter_is_hybrid": hyb,
        "warranty_years": w_yr,
        "rated_cycles": r_cyc,
    }


def validate_and_build_webui_study_config(rt: dict[str, Any]) -> dict[str, Any]:
    """
    Validate an untrusted HTTP runtimeparams dictionary for `action/battery-techno-economic`
    and map it onto a clean `study_cfg` without accepting any filesystem paths or DB hosts.
    """
    if not isinstance(rt, dict):
        raise RuntimeParamError("runtimeparams must be a JSON object")

    bad = [k for k in sorted(DISALLOWED_WEB_KEYS) if k in rt]
    if bad:
        raise RuntimeParamError(
            f"Connection and filesystem settings cannot be overridden at runtime ({', '.join(bad)})"
        )

    cfg = copy.deepcopy(DEFAULT_STUDY_CONFIG)
    cfg["study_title"] = "Home Battery Sizing & Techno-Economic ROI Analysis"
    cfg["study_subtitle"] = "EMHASS Historical Chained-LP Simulation & Lifecycle DCF"
    cfg["data_source"]["backend"] = "auto"

    _validate_webui_top_level(rt, cfg)
    _apply_optional_numeric_fields(
        rt,
        cfg["system_overrides"],
        [
            ("pv_sell_price", "photovoltaic_production_sell_price", -1.0, 5.0, False),
            ("load_peak_hours_cost", "load_peak_hours_cost", -1.0, 10.0, False),
            ("load_offpeak_hours_cost", "load_offpeak_hours_cost", -1.0, 10.0, False),
            ("lookahead_days", "lookahead_days", 1.0, 3.0, True),
        ],
    )
    _apply_optional_bool_fields(
        rt,
        cfg["system_overrides"],
        ("compare_grid_arbitrage", "include_deferrable_loads", "inverter_is_hybrid"),
    )
    _apply_optional_numeric_fields(
        rt,
        cfg["financial"],
        [
            ("elec_inflation_rate", "elec_inflation_rate", -0.20, 0.30, False),
            ("discount_rate", "discount_rate", 0.0, 0.30, False),
            ("annual_degradation_rate", "annual_degradation_rate", 0.0, 0.20, False),
            ("horizon_warranty_years", "horizon_warranty_years", 1.0, 25.0, True),
            ("horizon_lifetime_years", "horizon_lifetime_years", 2.0, 30.0, True),
        ],
    )

    if "shared_circuit_power_w" in rt:
        raw_shared = rt["shared_circuit_power_w"]
        cfg["sensitivity"]["shared_circuit_power_w"] = (
            None
            if raw_shared in (None, 0)
            else _require_finite_number(
                raw_shared, "shared_circuit_power_w", low=100.0, high=25000.0
            )
        )

    if "batteries" in rt and rt["batteries"] is not None:
        raw_batts = rt["batteries"]
        if not isinstance(raw_batts, list) or not (
            1 <= len(raw_batts) <= MAX_WEB_BATTERY_CANDIDATES
        ):
            raise RuntimeParamError(
                f"batteries must be a list of 1 to {MAX_WEB_BATTERY_CANDIDATES} candidate objects"
            )
        seen_keys: set[str] = {"no_battery"}
        default_w = int(cfg["financial"]["horizon_warranty_years"])
        cfg["batteries"] = [
            _validate_webui_single_battery(item, idx, default_w, seen_keys)
            for idx, item in enumerate(raw_batts)
        ]

    return cfg


def _disambiguate_candidate_names(batteries: list[dict[str, Any]]) -> list[str]:
    """Preserve duplicate candidate names as valid while disambiguating display labels."""
    raw_names = [
        str(b.get("name") or b.get("key") or f"Battery {idx + 1}").strip() or f"Battery {idx + 1}"
        for idx, b in enumerate(batteries)
    ]
    totals = Counter(raw_names)
    seen_counts: dict[str, int] = {}
    out: list[str] = []
    for nm in raw_names:
        if totals[nm] > 1:
            occ = seen_counts.get(nm, 0) + 1
            seen_counts[nm] = occ
            out.append(f"{nm} (#{occ})")
        else:
            out.append(nm)
    return out


def build_scenarios_from_config(study_cfg: dict[str, Any]) -> list[BatteryScenario]:
    """Expand `study_cfg['batteries']` into baseline + PV-Only (+ optional Arbitrage) scenarios."""
    sys_ov = study_cfg.get("system_overrides", {})
    default_hybrid = bool(sys_ov.get("inverter_is_hybrid", False))
    compare_arb = bool(sys_ov.get("compare_grid_arbitrage", True))

    scenarios: list[BatteryScenario] = [
        BatteryScenario(
            key="no_battery",
            candidate_key="no_battery",
            candidate_name=NO_BATTERY_NAME,
            label=f"{NO_BATTERY_NAME} (Baseline)",
            mode="baseline",
            color=BASELINE_COLOR,
            use_battery=False,
            capex_eur=0.0,
            nominal_capacity_wh=0.0,
            charge_power_max_w=0.0,
            discharge_power_max_w=0.0,
            soc_min=0.10,
            soc_max=1.00,
            ac_rte=1.0,
            nocharge_from_grid=True,
            inverter_is_hybrid=default_hybrid,
        )
    ]

    batteries = list(study_cfg.get("batteries", []))
    display_names = _disambiguate_candidate_names(batteries)
    seen_keys: set[str] = {"no_battery"}

    for idx, (b, cand_name) in enumerate(zip(batteries, display_names)):
        raw_key = str(b.get("key") or cand_name or f"battery_{idx + 1}")
        cand_key = _allocate_unique_candidate_key(raw_key, seen_keys)
        c_pv, c_arb = CANDIDATE_COLOR_PAIRS[idx % len(CANDIDATE_COLOR_PAIRS)]
        is_hyb = (
            default_hybrid if b.get("inverter_is_hybrid") is None else bool(b["inverter_is_hybrid"])
        )
        common_kwargs: dict[str, Any] = {
            "candidate_key": cand_key,
            "candidate_name": cand_name,
            "use_battery": True,
            "capex_eur": float(b["capex"]),
            "nominal_capacity_wh": float(b["nominal_capacity_wh"]),
            "charge_power_max_w": float(b.get("charge_power_max_w", 2500.0)),
            "discharge_power_max_w": float(
                b.get("discharge_power_max_w", b.get("charge_power_max_w", 2500.0))
            ),
            "soc_min": float(b.get("soc_min", 0.10)),
            "soc_max": float(b.get("soc_max", 1.00)),
            "ac_rte": float(b.get("ac_rte", 0.75)),
            "inverter_is_hybrid": is_hyb,
            "warranty_years": int(b.get("warranty_years", 10)),
            "rated_cycles": int(b.get("rated_cycles", 10000)),
        }

        if compare_arb:
            scenarios.append(
                BatteryScenario(
                    key=f"{cand_key}_pv_only",
                    label=f"{cand_name} (PV-Only)",
                    mode="pv_only",
                    color=c_pv,
                    nocharge_from_grid=True,
                    **common_kwargs,
                )
            )
            scenarios.append(
                BatteryScenario(
                    key=f"{cand_key}_arbitrage",
                    label=f"{cand_name} (PV + Grid Arbitrage)",
                    mode="arbitrage",
                    color=c_arb,
                    nocharge_from_grid=False,
                    **common_kwargs,
                )
            )
        else:
            no_chg_grid = bool(b.get("nocharge_from_grid", True))
            mode_tag = "pv_only" if no_chg_grid else "arbitrage"
            suffix_lbl = "PV-Only" if no_chg_grid else "PV + Grid Arbitrage"
            scenarios.append(
                BatteryScenario(
                    key=f"{cand_key}_{mode_tag}",
                    label=f"{cand_name} ({suffix_lbl})",
                    mode=mode_tag,
                    color=c_pv,
                    nocharge_from_grid=no_chg_grid,
                    **common_kwargs,
                )
            )
    return scenarios


def primary_candidate_scenarios(scenarios: list[BatteryScenario]) -> list[BatteryScenario]:
    """Return one primary scenario per unique battery candidate (preferring PV-Only if both exist)."""
    by_cand: dict[str, BatteryScenario] = {}
    for s in scenarios:
        if not s.use_battery:
            continue
        if s.candidate_key not in by_cand or s.mode == "pv_only":
            by_cand[s.candidate_key] = s
    return list(by_cand.values())


def generate_synthetic_year_data(
    retrieve_hass_conf: dict[str, Any],
    days: int = 365,
) -> pd.DataFrame:
    """Generate a realistic 5 kWp PV + residential load dataset for offline validation & demos."""
    rng = np.random.default_rng(42)
    tz = retrieve_hass_conf["time_zone"]
    freq = retrieve_hass_conf["optimization_time_step"]
    end_ts = pd.Timestamp.now(tz=tz).floor(freq)
    n_steps = int(days * pd.Timedelta(days=1) / freq)
    idx = pd.date_range(end=end_ts - freq, periods=n_steps, freq=freq, tz=tz)

    doy = idx.dayofyear.to_numpy(dtype=float)
    hour = idx.hour.to_numpy(dtype=float) + idx.minute.to_numpy(dtype=float) / 60.0

    seasonal = 0.55 + 0.45 * np.cos(2.0 * np.pi * (doy - 172.0) / 365.25)
    day_len = 8.5 + 7.5 * seasonal
    sunrise = 12.5 - day_len / 2.0
    sunset = 12.5 + day_len / 2.0
    in_sun = (hour > sunrise) & (hour < sunset)
    solar_phase = np.where(in_sun, np.pi * (hour - sunrise) / day_len, 0.0)
    clear_sky_w = 4600.0 * (0.38 + 0.62 * seasonal) * np.sin(solar_phase) ** 1.6

    n_days_arr = int(np.ceil(n_steps / 48)) + 2
    daily_cloud = rng.beta(2.2, 1.4, size=n_days_arr)
    day_idx = np.minimum((np.arange(n_steps) // 48), n_days_arr - 1)
    cloud_step = np.clip(
        daily_cloud[day_idx] * (0.75 + 0.25 * seasonal) + rng.normal(0, 0.08, n_steps),
        0.08,
        1.05,
    )
    pv_w = np.where(in_sun, np.clip(clear_sky_w * cloud_step, 0.0, 5000.0), 0.0)

    winter_factor = 1.30 - 0.50 * seasonal
    base_w = 320.0 * winter_factor
    morning_peak = 650.0 * np.exp(-0.5 * ((hour - 7.5) / 1.1) ** 2)
    lunch_peak = 400.0 * np.exp(-0.5 * ((hour - 12.5) / 1.0) ** 2)
    evening_peak = 1150.0 * winter_factor * np.exp(-0.5 * ((hour - 19.5) / 1.6) ** 2)
    weekend_boost = np.where(idx.dayofweek >= 5, 1.12, 1.0)
    noise_w = rng.gamma(shape=2.0, scale=95.0, size=n_steps)
    load_w = np.clip(
        (base_w + morning_peak + lunch_peak + evening_peak) * weekend_boost + noise_w,
        140.0,
        7500.0,
    )

    var_pv = str(retrieve_hass_conf["sensor_power_photovoltaics"])
    var_load_pos = str(retrieve_hass_conf["sensor_power_load_no_var_loads"]) + "_positive"
    return pd.DataFrame({var_pv: pv_w, var_load_pos: load_w}, index=idx)


def _compute_unit_load_cost_series(
    index: pd.DatetimeIndex,
    site_tz: Any,
    optim_conf: dict[str, Any],
) -> np.ndarray:
    """Compute `unit_load_cost` over a multi-month DatetimeIndex using configured HP/HC periods."""
    offpeak_cost = float(optim_conf.get("load_offpeak_hours_cost", 0.1419))
    if optim_conf.get("load_cost_forecast_method") == "constant":
        return np.full(len(index), offpeak_cost, dtype=float)

    peak_cost = float(optim_conf.get("load_peak_hours_cost", 0.1907))
    schedule_tz_name = str(optim_conf.get("tariff_schedule_time_zone") or "").strip()
    try:
        schedule_tz = pytz.timezone(schedule_tz_name) if schedule_tz_name else site_tz
    except pytz.UnknownTimeZoneError:
        schedule_tz = site_tz

    schedule_index = index.tz_convert(schedule_tz)
    costs = np.full(len(index), offpeak_cost, dtype=float)
    periods = optim_conf.get("load_peak_hour_periods") or {}
    if isinstance(periods, dict):
        for period_hp in periods.values():
            if isinstance(period_hp, list) and len(period_hp) >= 2:
                idx_peak = schedule_index.indexer_between_time(
                    period_hp[0]["start"], period_hp[1]["end"]
                )
                costs[idx_peak] = peak_cost
    return costs


def attach_tariff_forecasts(
    df: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
    optim_conf: dict[str, Any],
    plant_conf: dict[str, Any] | None = None,
    params: Any = None,
    emhass_conf: dict[str, pathlib.Path] | None = None,
    logger: logging.Logger | None = None,
) -> pd.DataFrame:
    """Clean PV/Load columns and attach `unit_load_cost` and `unit_prod_price` columns."""
    del plant_conf, params, emhass_conf, logger
    var_pv = str(retrieve_hass_conf["sensor_power_photovoltaics"])
    var_load_pos = str(retrieve_hass_conf["sensor_power_load_no_var_loads"]) + "_positive"

    missing_cols = [c for c in (var_pv, var_load_pos) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Prepared DataFrame is missing required columns: {missing_cols}")

    out = df.copy()
    site_tz = retrieve_hass_conf["time_zone"]
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index, utc=True).tz_convert(site_tz)
    elif out.index.tz is None:
        out.index = out.index.tz_localize("UTC").tz_convert(site_tz)
    else:
        out.index = out.index.tz_convert(site_tz)

    out[var_pv] = pd.to_numeric(out[var_pv], errors="coerce").fillna(0.0).clip(lower=0.0)
    out[var_load_pos] = (
        pd.to_numeric(out[var_load_pos], errors="coerce").fillna(0.0).clip(lower=0.0)
    )
    out["unit_load_cost"] = _compute_unit_load_cost_series(out.index, site_tz, optim_conf)
    out["unit_prod_price"] = float(optim_conf.get("photovoltaic_production_sell_price", 0.04))
    return out


def _configure_scenario_optim_and_plant(
    scenario: BatteryScenario,
    base_optim_conf: dict[str, Any],
    base_plant_conf: dict[str, Any],
    lookahead_days: int,
    nodischarge_to_grid: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    optim_conf = copy.deepcopy(base_optim_conf)
    plant_conf = copy.deepcopy(base_plant_conf)

    optim_conf["set_use_battery"] = scenario.use_battery
    optim_conf["delta_forecast_daily"] = pd.Timedelta(days=max(1, int(lookahead_days)))
    plant_conf["inverter_is_hybrid"] = scenario.inverter_is_hybrid

    if scenario.use_battery:
        one_way_eff = math.sqrt(scenario.ac_rte)
        optim_conf["set_nocharge_from_grid"] = scenario.nocharge_from_grid
        optim_conf["set_nodischarge_to_grid"] = nodischarge_to_grid
        optim_conf["battery_soc_final_reward_factor"] = one_way_eff

        plant_conf["number_of_batteries"] = 1
        plant_conf["battery_nominal_energy_capacity"] = scenario.nominal_capacity_wh
        plant_conf["battery_charge_power_max"] = scenario.charge_power_max_w
        plant_conf["battery_discharge_power_max"] = scenario.discharge_power_max_w
        plant_conf["battery_minimum_state_of_charge"] = scenario.soc_min
        plant_conf["battery_maximum_state_of_charge"] = scenario.soc_max
        plant_conf["battery_target_state_of_charge"] = scenario.soc_min
        plant_conf["battery_charge_efficiency"] = one_way_eff
        plant_conf["battery_discharge_efficiency"] = one_way_eff
    return optim_conf, plant_conf


def _make_silent_solver_logger(logger: Any) -> logging.Logger:
    silent_logger = logging.getLogger(f"{getattr(logger, 'name', 'emhass')}.roi_solver")
    silent_logger.setLevel(logging.ERROR)
    silent_logger.propagate = False
    if not silent_logger.handlers:
        silent_logger.addHandler(logging.NullHandler())
    return silent_logger


def _solve_receding_window(
    active_opt: Optimization,
    scenario: BatteryScenario,
    data_window: pd.DataFrame,
    pv_w: np.ndarray,
    load_w: np.ndarray,
    cost_w: np.ndarray,
    price_w: np.ndarray,
    current_soc: float,
    active_def_end: list[int] | None,
) -> pd.DataFrame:
    if scenario.use_battery:
        return active_opt.perform_optimization(
            data_window,
            pv_w,
            load_w,
            cost_w,
            price_w,
            soc_init=current_soc,
            soc_final=scenario.soc_min,
            def_end_timestep=active_def_end,
        )
    return active_opt.perform_optimization(
        data_window,
        pv_w,
        load_w,
        cost_w,
        price_w,
        def_end_timestep=active_def_end,
    )


def run_yearly_receding_horizon_scenario(
    df_year: pd.DataFrame,
    scenario: BatteryScenario,
    retrieve_hass_conf: dict[str, Any],
    base_optim_conf: dict[str, Any],
    base_plant_conf: dict[str, Any],
    emhass_conf: dict[str, pathlib.Path],
    logger: Any,
    lookahead_days: int = 2,
    nodischarge_to_grid: bool = True,
) -> pd.DataFrame:
    """
    Simulate the full historical dataset for a scenario via chained receding-horizon optimization.

    Uses a multi-day lookahead window (default 48h), commits 24h per step, and carries SoC
    strictly forward across days so midnight boundaries conserve 100% of stored energy.
    """
    freq: pd.Timedelta = retrieve_hass_conf["optimization_time_step"]
    steps_per_day = int(round(24.0 / (freq.total_seconds() / 3600.0)))
    lookahead_steps = steps_per_day * max(1, int(lookahead_days))

    var_pv = retrieve_hass_conf["sensor_power_photovoltaics"]
    var_load_pos = retrieve_hass_conf["sensor_power_load_no_var_loads"] + "_positive"

    optim_conf, plant_conf = _configure_scenario_optim_and_plant(
        scenario, base_optim_conf, base_plant_conf, lookahead_days, nodischarge_to_grid
    )
    num_def = int(optim_conf.get("number_of_deferrable_loads", 0))
    def_end_override = [steps_per_day] * num_def if num_def > 0 else None
    silent_logger = _make_silent_solver_logger(logger)

    opt = Optimization(
        retrieve_hass_conf,
        optim_conf,
        plant_conf,
        "unit_load_cost",
        "unit_prod_price",
        "profit",
        emhass_conf,
        silent_logger,
    )

    n_total = len(df_year)
    p_pv_all = df_year[var_pv].to_numpy(dtype=float)
    p_load_all = df_year[var_load_pos].to_numpy(dtype=float)
    cost_all = df_year["unit_load_cost"].to_numpy(dtype=float)
    price_all = df_year["unit_prod_price"].to_numpy(dtype=float)

    committed_chunks: list[pd.DataFrame] = []
    current_soc = scenario.soc_min
    start_idx = 0

    while start_idx < n_total:
        end_lookahead = min(start_idx + lookahead_steps, n_total)
        commit_len = min(steps_per_day, n_total - start_idx)
        window_len = end_lookahead - start_idx

        active_opt = opt
        active_def_end = def_end_override
        if window_len != lookahead_steps:
            tail_optim_conf = copy.deepcopy(optim_conf)
            tail_optim_conf["delta_forecast_daily"] = window_len * freq
            active_opt = Optimization(
                retrieve_hass_conf,
                tail_optim_conf,
                plant_conf,
                "unit_load_cost",
                "unit_prod_price",
                "profit",
                emhass_conf,
                silent_logger,
            )
            active_def_end = [min(steps_per_day, window_len)] * num_def if num_def > 0 else None

        data_window = df_year.iloc[start_idx:end_lookahead]
        res_window = _solve_receding_window(
            active_opt,
            scenario,
            data_window,
            p_pv_all[start_idx:end_lookahead],
            p_load_all[start_idx:end_lookahead],
            cost_all[start_idx:end_lookahead],
            price_all[start_idx:end_lookahead],
            current_soc,
            active_def_end,
        )
        if "P_grid" not in res_window.columns:
            raise RuntimeError(
                f"Optimization failed at index {start_idx} ({data_window.index[0]}) "
                f"for scenario {scenario.label}: status={res_window.get('optim_status', 'unknown')}"
            )

        committed = res_window.iloc[:commit_len].copy()
        if scenario.use_battery:
            current_soc = float(committed["SOC_opt"].iloc[-1])
        committed_chunks.append(committed)
        start_idx += commit_len

    full_res = pd.concat(committed_chunks, axis=0)
    if not scenario.use_battery:
        full_res["P_batt"] = 0.0
        full_res["SOC_opt"] = 0.0
    return full_res


def _total_load_array(res: pd.DataFrame) -> np.ndarray:
    total = res["P_Load"].to_numpy(dtype=float).copy()
    for col in res.columns:
        if col.startswith("P_deferrable"):
            total += res[col].to_numpy(dtype=float)
    return total


def compute_annual_metrics(
    res: pd.DataFrame,
    scenario: BatteryScenario,
    dt_hours: float,
    offpeak_cost: float,
) -> dict[str, Any]:
    """Extract annualized energy balance, battery utilization, and cash-flow KPIs."""
    n_steps = len(res)
    simulated_days = (n_steps * dt_hours) / 24.0
    annual_scale = 365.25 / simulated_days if simulated_days > 0 else 1.0
    w_to_kwh = dt_hours / 1000.0

    p_pv = res["P_PV"].to_numpy(dtype=float)
    p_load = _total_load_array(res)
    p_grid_pos = res["P_grid_pos"].to_numpy(dtype=float)
    p_grid_neg = res["P_grid_neg"].to_numpy(dtype=float)
    p_batt = res["P_batt"].to_numpy(dtype=float)
    unit_cost = res["unit_load_cost"].to_numpy(dtype=float)
    unit_price = res["unit_prod_price"].to_numpy(dtype=float)

    p_batt_dis = np.maximum(p_batt, 0.0)
    p_batt_chg = np.maximum(-p_batt, 0.0)

    p_pv_direct = np.minimum(p_pv, p_load)
    p_pv_surplus = np.maximum(p_pv - p_load, 0.0)
    p_chg_from_pv = np.minimum(p_batt_chg, p_pv_surplus)
    p_chg_from_grid = np.maximum(p_batt_chg - p_chg_from_pv, 0.0)

    is_peak = unit_cost > (offpeak_cost + 1e-5)
    p_import_hp = np.where(is_peak, p_grid_pos, 0.0)
    p_import_hc = np.where(~is_peak, p_grid_pos, 0.0)

    pv_kwh = float(np.sum(p_pv) * w_to_kwh * annual_scale)
    load_kwh = float(np.sum(p_load) * w_to_kwh * annual_scale)
    import_kwh = float(np.sum(p_grid_pos) * w_to_kwh * annual_scale)
    import_hp_kwh = float(np.sum(p_import_hp) * w_to_kwh * annual_scale)
    import_hc_kwh = float(np.sum(p_import_hc) * w_to_kwh * annual_scale)
    export_kwh = float(np.sum(-p_grid_neg) * w_to_kwh * annual_scale)

    pv_direct_kwh = float(np.sum(p_pv_direct) * w_to_kwh * annual_scale)
    batt_chg_kwh = float(np.sum(p_batt_chg) * w_to_kwh * annual_scale)
    batt_chg_pv_kwh = float(np.sum(p_chg_from_pv) * w_to_kwh * annual_scale)
    batt_chg_grid_kwh = float(np.sum(p_chg_from_grid) * w_to_kwh * annual_scale)
    batt_dis_kwh = float(np.sum(p_batt_dis) * w_to_kwh * annual_scale)

    cap_kwh = scenario.nominal_capacity_wh / 1000.0
    usable_cap_kwh = cap_kwh * (scenario.soc_max - scenario.soc_min)
    one_way_eff = math.sqrt(scenario.ac_rte)
    if scenario.use_battery and cap_kwh > 0:
        soc_end = float(res["SOC_opt"].iloc[-1])
        delta_stored_dc_kwh = (soc_end - scenario.soc_min) * cap_kwh * annual_scale
        delta_stored_ac_kwh = delta_stored_dc_kwh * one_way_eff
        batt_loss_kwh = max(0.0, batt_chg_kwh - batt_dis_kwh - delta_stored_ac_kwh)
        realized_rte_pct = (
            100.0 * (batt_dis_kwh + delta_stored_ac_kwh) / batt_chg_kwh
            if batt_chg_kwh > 1e-6
            else 0.0
        )
        efc_nominal = (batt_dis_kwh / one_way_eff) / cap_kwh
        efc_usable = batt_dis_kwh / (usable_cap_kwh * one_way_eff) if usable_cap_kwh > 0 else 0.0
        years_to_rated_cycles = (
            scenario.rated_cycles / efc_nominal if efc_nominal > 1e-6 else float("inf")
        )
        pv_share_of_charge_pct = (
            100.0 * batt_chg_pv_kwh / batt_chg_kwh if batt_chg_kwh > 1e-6 else 100.0
        )
    else:
        delta_stored_ac_kwh = 0.0
        batt_loss_kwh = 0.0
        realized_rte_pct = 0.0
        efc_nominal = 0.0
        efc_usable = 0.0
        years_to_rated_cycles = float("inf")
        pv_share_of_charge_pct = 0.0

    self_consumption_pct = 100.0 * (pv_kwh - export_kwh) / pv_kwh if pv_kwh > 1e-6 else 0.0
    pv_backed_dis_kwh = (
        batt_dis_kwh * (batt_chg_pv_kwh / batt_chg_kwh) if batt_chg_kwh > 1e-6 else 0.0
    )
    autarky_pct = (
        100.0 * min(load_kwh, pv_direct_kwh + pv_backed_dis_kwh) / load_kwh
        if load_kwh > 1e-6
        else 0.0
    )

    import_cost_hp_eur = float(np.sum(p_import_hp * unit_cost) * w_to_kwh * annual_scale)
    import_cost_hc_eur = float(np.sum(p_import_hc * unit_cost) * w_to_kwh * annual_scale)
    import_cost_total_eur = import_cost_hp_eur + import_cost_hc_eur
    export_revenue_eur = float(np.sum((-p_grid_neg) * unit_price) * w_to_kwh * annual_scale)
    delta_soc_credit_eur = delta_stored_ac_kwh * offpeak_cost
    net_bill_eur = import_cost_total_eur - export_revenue_eur - delta_soc_credit_eur
    zero_import_pct = 100.0 * float(np.mean(p_grid_pos <= 1.0))

    return {
        "key": scenario.key,
        "candidate_key": scenario.candidate_key,
        "candidate_name": scenario.candidate_name,
        "mode": scenario.mode,
        "label": scenario.label,
        "capex_eur": scenario.capex_eur,
        "nominal_cap_kwh": cap_kwh,
        "usable_cap_kwh": usable_cap_kwh,
        "rated_cycles": scenario.rated_cycles,
        "warranty_years": scenario.warranty_years,
        "simulated_days": simulated_days,
        "annual_scale": annual_scale,
        "pv_kwh": pv_kwh,
        "load_kwh": load_kwh,
        "pv_direct_kwh": pv_direct_kwh,
        "import_kwh": import_kwh,
        "import_hp_kwh": import_hp_kwh,
        "import_hc_kwh": import_hc_kwh,
        "export_kwh": export_kwh,
        "batt_chg_kwh": batt_chg_kwh,
        "batt_chg_pv_kwh": batt_chg_pv_kwh,
        "batt_chg_grid_kwh": batt_chg_grid_kwh,
        "batt_dis_kwh": batt_dis_kwh,
        "batt_loss_kwh": batt_loss_kwh,
        "realized_rte_pct": realized_rte_pct,
        "pv_share_of_charge_pct": pv_share_of_charge_pct,
        "efc_nominal": efc_nominal,
        "efc_usable": efc_usable,
        "years_to_rated_cycles": years_to_rated_cycles,
        "self_consumption_pct": self_consumption_pct,
        "autarky_pct": autarky_pct,
        "zero_import_pct": zero_import_pct,
        "import_cost_hp_eur": import_cost_hp_eur,
        "import_cost_hc_eur": import_cost_hc_eur,
        "import_cost_total_eur": import_cost_total_eur,
        "export_revenue_eur": export_revenue_eur,
        "net_bill_eur": net_bill_eur,
    }


def _solve_irr(cashflows: np.ndarray) -> float | None:
    """Solve annualized IRR (%), expanding the upper rate bracket when IRR exceeds +200%."""
    if cashflows[0] >= 0 or np.sum(cashflows[1:]) <= 0:
        return None
    years = np.arange(len(cashflows), dtype=float)

    def npv_at_rate(r: float) -> float:
        return float(np.sum(cashflows / ((1.0 + r) ** years)))

    try:
        low = -0.50
        f_low = npv_at_rate(low)
        if not math.isfinite(f_low) or f_low <= 0.0:
            low = -0.90
            f_low = npv_at_rate(low)
        if not math.isfinite(f_low) or f_low <= 0.0:
            return None

        high = 2.00
        f_high = npv_at_rate(high)
        while f_high > 0.0 and high < 1024.0:
            high *= 2.0
            f_high = npv_at_rate(high)
        if not math.isfinite(f_high) or f_high > 0.0:
            return None

        root = brentq(npv_at_rate, low, high, xtol=1e-6)
        return 100.0 * float(root)
    except (ValueError, RuntimeError, OverflowError, ZeroDivisionError):
        return None


def _interpolated_payback_years(cumulative_cf: np.ndarray) -> float | None:
    for y in range(1, len(cumulative_cf)):
        if cumulative_cf[y] >= 0.0:
            prev = cumulative_cf[y - 1]
            curr = cumulative_cf[y]
            frac = (-prev) / (curr - prev) if (curr - prev) > 1e-9 else 0.0
            return (y - 1) + float(frac)
    return None


def compute_roi_projection(
    capex_eur: float,
    year1_savings_eur: float,
    year1_discharged_kwh: float,
    efc_nominal: float,
    rated_cycles: int,
    fin: FinancialAssumptions,
    label: str = "",
) -> dict[str, Any]:
    """Compute multi-year nominal/discounted cash-flow series, payback, NPV, IRR, and LCOS."""
    n_years = max(
        fin.horizon_plot_years,
        fin.horizon_lifetime_years,
        fin.horizon_warranty_years,
        30,
    )
    years = np.arange(0, n_years + 1, dtype=float)

    cycle_fade_rate = (efc_nominal / rated_cycles) * 0.40 if rated_cycles > 0 else 0.0
    effective_deg_rate = max(fin.annual_degradation_rate, cycle_fade_rate)

    annual_cf = np.zeros(n_years + 1, dtype=float)
    annual_cf[0] = -capex_eur
    discharged_y = np.zeros(n_years + 1, dtype=float)

    for y in range(1, n_years + 1):
        soh_factor = max(0.50, (1.0 - effective_deg_rate) ** (y - 1))
        price_factor = (1.0 + fin.elec_inflation_rate) ** (y - 1)
        annual_cf[y] = year1_savings_eur * soh_factor * price_factor
        discharged_y[y] = year1_discharged_kwh * soh_factor

    discount_factors = 1.0 / ((1.0 + fin.discount_rate) ** years)
    discounted_cf = annual_cf * discount_factors

    cum_nominal = np.cumsum(annual_cf)
    cum_discounted = np.cumsum(discounted_cf)

    static_payback_yr = capex_eur / year1_savings_eur if year1_savings_eur > 1e-6 else None
    nominal_payback_yr = _interpolated_payback_years(cum_nominal)
    discounted_payback_yr = _interpolated_payback_years(cum_discounted)

    w_yr = fin.horizon_warranty_years
    l_yr = fin.horizon_lifetime_years

    npv_w = float(cum_discounted[w_yr])
    npv_l = float(cum_discounted[l_yr])
    net_profit_w = float(cum_nominal[w_yr])
    net_profit_l = float(cum_nominal[l_yr])

    irr_w = _solve_irr(annual_cf[: w_yr + 1])
    irr_l = _solve_irr(annual_cf[: l_yr + 1])

    year1_roi_pct = 100.0 * year1_savings_eur / capex_eur if capex_eur > 0 else 0.0
    total_roi_w_pct = 100.0 * net_profit_w / capex_eur if capex_eur > 0 else 0.0
    total_roi_l_pct = 100.0 * net_profit_l / capex_eur if capex_eur > 0 else 0.0

    disc_kwh_w = float(np.sum(discharged_y[1 : w_yr + 1] * discount_factors[1 : w_yr + 1]))
    disc_kwh_l = float(np.sum(discharged_y[1 : l_yr + 1] * discount_factors[1 : l_yr + 1]))
    lcos_capex_w = capex_eur / disc_kwh_w if disc_kwh_w > 1e-6 else float("inf")
    lcos_capex_l = capex_eur / disc_kwh_l if disc_kwh_l > 1e-6 else float("inf")

    plot_slice = fin.horizon_plot_years + 1
    return {
        "label": label,
        "capex_eur": capex_eur,
        "year1_savings_eur": year1_savings_eur,
        "monthly_savings_eur": year1_savings_eur / 12.0,
        "year1_roi_pct": year1_roi_pct,
        "static_payback_yr": static_payback_yr,
        "nominal_payback_yr": nominal_payback_yr,
        "discounted_payback_yr": discounted_payback_yr,
        "npv_10_eur": npv_w,
        "npv_15_eur": npv_l,
        "net_profit_10_eur": net_profit_w,
        "net_profit_15_eur": net_profit_l,
        "irr_10_pct": irr_w,
        "irr_15_pct": irr_l,
        "total_roi_10_pct": total_roi_w_pct,
        "total_roi_15_pct": total_roi_l_pct,
        "lcos_capex_10_eur_kwh": lcos_capex_w,
        "lcos_capex_15_eur_kwh": lcos_capex_l,
        "effective_deg_rate": effective_deg_rate,
        "years_plot": years[:plot_slice],
        "cum_nominal_plot": cum_nominal[:plot_slice],
        "cum_discounted_plot": cum_discounted[:plot_slice],
        "annual_cf_plot": annual_cf[:plot_slice],
    }


def compute_marginal_projections(
    scenarios: list[BatteryScenario],
    metrics_by_key: dict[str, dict[str, Any]],
    fin: FinancialAssumptions,
) -> list[dict[str, Any]]:
    """Compute consecutive marginal step-up ROI (e.g., 5 kWh -> 10 kWh -> 15 kWh) per operating mode."""
    marginal_rows: list[dict[str, Any]] = []
    for mode in ("pv_only", "arbitrage"):
        mode_scs = sorted(
            [s for s in scenarios if s.use_battery and s.mode == mode],
            key=lambda x: (x.nominal_capacity_wh, x.capex_eur),
        )
        mode_lbl = "PV-Only" if mode == "pv_only" else "Arbitrage"
        for i in range(1, len(mode_scs)):
            prev_s, curr_s = mode_scs[i - 1], mode_scs[i]
            d_capex = curr_s.capex_eur - prev_s.capex_eur
            if d_capex <= 0 or curr_s.nominal_capacity_wh <= prev_s.nominal_capacity_wh:
                continue
            m_prev = metrics_by_key[prev_s.key]
            m_curr = metrics_by_key[curr_s.key]
            d_sav = m_prev["net_bill_eur"] - m_curr["net_bill_eur"]
            d_dis = max(0.0, m_curr["batt_dis_kwh"] - m_prev["batt_dis_kwh"])
            delta_kwh = (curr_s.nominal_capacity_wh - prev_s.nominal_capacity_wh) / 1000.0
            lbl = (
                f"Marginal +{delta_kwh:.1f} kWh "
                f"({prev_s.candidate_name} → {curr_s.candidate_name}, {mode_lbl})"
            )
            proj = compute_roi_projection(
                d_capex,
                d_sav,
                d_dis,
                m_curr["efc_nominal"],
                curr_s.rated_cycles,
                fin,
                label=lbl,
            )
            proj["mode"] = mode
            marginal_rows.append(proj)
    return marginal_rows


def _monthly_scenario_frame(
    res: pd.DataFrame,
    sc: BatteryScenario,
    w_to_kwh: float,
) -> pd.DataFrame:
    p_pv = res["P_PV"]
    p_load = pd.Series(_total_load_array(res), index=res.index)
    p_imp = res["P_grid_pos"]
    p_exp = -res["P_grid_neg"]
    p_dis = res["P_batt"].clip(lower=0.0)
    p_chg = (-res["P_batt"]).clip(lower=0.0)
    p_pv_dir = np.minimum(p_pv, p_load)
    p_chg_pv = np.minimum(p_chg, (p_pv - p_load).clip(lower=0.0))
    bill_step = (p_imp * res["unit_load_cost"] - p_exp * res["unit_prod_price"]) * w_to_kwh

    months_idx = res.index.month
    pv_m = (p_pv * w_to_kwh).groupby(months_idx).sum()
    load_m = (p_load * w_to_kwh).groupby(months_idx).sum()
    exp_m = (p_exp * w_to_kwh).groupby(months_idx).sum()
    dis_m = (p_dis * w_to_kwh).groupby(months_idx).sum()
    chg_m = (p_chg * w_to_kwh).groupby(months_idx).sum()
    pv_dir_m = (p_pv_dir * w_to_kwh).groupby(months_idx).sum()
    chg_pv_m = (p_chg_pv * w_to_kwh).groupby(months_idx).sum()
    bill_m = bill_step.groupby(months_idx).sum()

    pv_share = (chg_pv_m / chg_m.replace(0, np.nan)).fillna(0.0)
    autarky_m = (
        100.0 * np.minimum(load_m, pv_dir_m + dis_m * pv_share) / load_m.replace(0, np.nan)
    ).fillna(0.0)
    self_cons_m = (100.0 * (pv_m - exp_m) / pv_m.replace(0, np.nan)).fillna(0.0)
    cap_kwh = sc.nominal_capacity_wh / 1000.0
    one_way = math.sqrt(sc.ac_rte) if sc.ac_rte > 0 else 1.0
    efc_m = (dis_m / one_way / cap_kwh) if cap_kwh > 0 else pd.Series(0.0, index=pv_m.index)

    return pd.DataFrame(
        {
            "pv_kwh": pv_m,
            "load_kwh": load_m,
            "bill_eur": bill_m,
            "autarky_pct": autarky_m,
            "self_cons_pct": self_cons_m,
            "efc": efc_m,
        }
    )


def _build_monthly_row(
    month_num: int,
    month_name: str,
    m_base: pd.DataFrame,
    monthly_by_key: dict[str, pd.DataFrame],
    primaries: list[BatteryScenario],
    batt_scenarios: list[BatteryScenario],
    currency: str,
) -> dict[str, Any]:
    base_bill = float(m_base.loc[month_num, "bill_eur"])
    row: dict[str, Any] = {
        "Month": month_name,
        "month_num": month_num,
        "PV (kWh)": m_base.loc[month_num, "pv_kwh"],
        "Load (kWh)": m_base.loc[month_num, "load_kwh"],
        "Autarky Base (%)": m_base.loc[month_num, "autarky_pct"],
    }
    for sc in primaries:
        row[f"Autarky {sc.candidate_name} (%)"] = monthly_by_key[sc.key].loc[
            month_num, "autarky_pct"
        ]
    row["SelfCons Base (%)"] = m_base.loc[month_num, "self_cons_pct"]
    for sc in primaries:
        row[f"SelfCons {sc.candidate_name} (%)"] = monthly_by_key[sc.key].loc[
            month_num, "self_cons_pct"
        ]
    for sc in batt_scenarios:
        short_mode = "PV" if sc.mode == "pv_only" else "Arb"
        row[f"Cycles {sc.candidate_name} ({short_mode})"] = monthly_by_key[sc.key].loc[
            month_num, "efc"
        ]
    row[f"Bill Base ({currency})"] = base_bill
    for sc in batt_scenarios:
        short_mode = "PV" if sc.mode == "pv_only" else "Arb"
        row[f"Bill {sc.candidate_name} {short_mode} ({currency})"] = monthly_by_key[sc.key].loc[
            month_num, "bill_eur"
        ]
    for sc in batt_scenarios:
        short_mode = "PV" if sc.mode == "pv_only" else "Arb"
        b_val = float(monthly_by_key[sc.key].loc[month_num, "bill_eur"])
        row[f"Savings {sc.candidate_name} {short_mode} ({currency})"] = base_bill - b_val
    return row


def compute_monthly_breakdown(
    scenarios: list[BatteryScenario],
    results_by_key: dict[str, pd.DataFrame],
    dt_hours: float,
    currency: str = "€",
) -> pd.DataFrame:
    """Aggregate monthly energy, bill, savings, autarky, and cycle metrics dynamically across scenarios."""
    w_to_kwh = dt_hours / 1000.0
    monthly_by_key = {
        sc.key: _monthly_scenario_frame(results_by_key[sc.key], sc, w_to_kwh) for sc in scenarios
    }
    m_base = monthly_by_key["no_battery"]
    primaries = primary_candidate_scenarios(scenarios)
    batt_scenarios = [sc for sc in scenarios if sc.use_battery]
    month_names = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    rows = [
        _build_monthly_row(
            int(m),
            month_names[int(m) - 1],
            m_base,
            monthly_by_key,
            primaries,
            batt_scenarios,
            currency,
        )
        for m in m_base.index
    ]
    return pd.DataFrame(rows)


def simulate_fast_pv_battery_sensitivity(
    df_year: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
    cap_wh: float,
    power_max_w: float,
    ac_rte: float,
    tariff_mult: float,
    pv_sell_eur_kwh: float,
    soc_min: float = 0.10,
    soc_max: float = 1.00,
) -> tuple[float, float]:
    """Fast TOU-aware PV-self-consumption yearly simulator for 2D sensitivity sweeps."""
    freq: pd.Timedelta = retrieve_hass_conf["optimization_time_step"]
    dt_h = freq.total_seconds() / 3600.0
    w_to_kwh = dt_h / 1000.0
    annual_scale = 365.25 / ((len(df_year) * dt_h) / 24.0)

    var_pv = retrieve_hass_conf["sensor_power_photovoltaics"]
    var_load_pos = retrieve_hass_conf["sensor_power_load_no_var_loads"] + "_positive"

    p_pv = df_year[var_pv].to_numpy(dtype=float)
    p_load = df_year[var_load_pos].to_numpy(dtype=float)
    cost = df_year["unit_load_cost"].to_numpy(dtype=float) * tariff_mult

    surplus_base = np.maximum(p_pv - p_load, 0.0)
    deficit_base = np.maximum(p_load - p_pv, 0.0)
    bill_base = float(np.sum(deficit_base * cost - surplus_base * pv_sell_eur_kwh) * w_to_kwh)

    eff_one = math.sqrt(ac_rte)
    min_wh = cap_wh * soc_min
    max_wh = cap_wh * soc_max
    stored_wh = min_wh
    is_hp = cost > (float(np.min(cost)) + 1e-5)

    n = len(p_pv)
    chg_w = np.zeros(n, dtype=float)
    dis_w = np.zeros(n, dtype=float)
    hp_net_def_wh = np.where(is_hp, deficit_base * dt_h, 0.0)
    pv_surplus_wh = surplus_base * eff_one * dt_h

    for t in range(n):
        diff = p_pv[t] - p_load[t]
        if diff > 0.0:
            max_accept_ac_w = min(power_max_w, diff, (max_wh - stored_wh) / (eff_one * dt_h))
            if max_accept_ac_w > 0.0:
                chg_w[t] = max_accept_ac_w
                stored_wh += max_accept_ac_w * eff_one * dt_h
        elif diff < 0.0:
            avail_wh = stored_wh - min_wh
            if not is_hp[t] and avail_wh > 0.0:
                end_look = min(n, t + 24)
                upcoming_hp_wh = float(np.sum(hp_net_def_wh[t + 1 : end_look])) / eff_one
                upcoming_pv_wh = float(np.sum(pv_surplus_wh[t + 1 : end_look]))
                avail_wh = max(0.0, avail_wh - max(0.0, upcoming_hp_wh - upcoming_pv_wh))
            max_deliver_ac_w = min(power_max_w, -diff, avail_wh * eff_one / dt_h)
            if max_deliver_ac_w > 0.0:
                dis_w[t] = max_deliver_ac_w
                stored_wh -= (max_deliver_ac_w / eff_one) * dt_h

    imp_batt = np.maximum(deficit_base - dis_w, 0.0)
    exp_batt = np.maximum(surplus_base - chg_w, 0.0)
    bill_batt = float(np.sum(imp_batt * cost - exp_batt * pv_sell_eur_kwh) * w_to_kwh)
    savings_eur = (bill_base - bill_batt) * annual_scale
    discharged_kwh = float(np.sum(dis_w) * w_to_kwh * annual_scale)
    return savings_eur, discharged_kwh


def _calibrate_candidate_fast_sim(
    df_year: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
    sc: BatteryScenario,
    metrics_by_key: dict[str, dict[str, Any]],
    sell_price: float,
) -> tuple[float, float] | None:
    """Calibrate the fast PV-only simulator against LP savings; return None for arbitrage-only scenarios."""
    if not sc.nocharge_from_grid:
        return None
    lp_sav = metrics_by_key["no_battery"]["net_bill_eur"] - metrics_by_key[sc.key]["net_bill_eur"]
    lp_dis = metrics_by_key[sc.key]["batt_dis_kwh"]
    p_lim = min(sc.charge_power_max_w, sc.discharge_power_max_w)
    fb_sav, fb_dis = simulate_fast_pv_battery_sensitivity(
        df_year,
        retrieve_hass_conf,
        sc.nominal_capacity_wh,
        p_lim,
        sc.ac_rte,
        1.0,
        sell_price,
        sc.soc_min,
        sc.soc_max,
    )
    c_sav = lp_sav / fb_sav if fb_sav > 1e-6 else 1.0
    c_dis = lp_dis / fb_dis if fb_dis > 1e-6 else 1.0
    return c_sav, c_dis


def _set_candidate_sensitivity_cells(
    row: dict[str, Any],
    sc: BatteryScenario,
    fin: FinancialAssumptions,
    sav: float | str,
    r_proj: dict[str, Any] | None,
) -> None:
    cur = fin.currency
    if r_proj is None or isinstance(sav, str):
        row[f"{sc.candidate_name} Sav ({cur}/yr)"] = NA_PV_ONLY_SIM
        row[f"{sc.candidate_name} Payback (yr)"] = NA_PV_ONLY_SIM
        row[f"{sc.candidate_name} {fin.horizon_warranty_years}y NPV ({cur})"] = NA_PV_ONLY_SIM
        row[f"{sc.candidate_name} {fin.horizon_lifetime_years}y NPV ({cur})"] = NA_PV_ONLY_SIM
        return
    row[f"{sc.candidate_name} Sav ({cur}/yr)"] = sav
    row[f"{sc.candidate_name} Payback (yr)"] = r_proj["nominal_payback_yr"]
    row[f"{sc.candidate_name} {fin.horizon_warranty_years}y NPV ({cur})"] = r_proj["npv_10_eur"]
    row[f"{sc.candidate_name} {fin.horizon_lifetime_years}y NPV ({cur})"] = r_proj["npv_15_eur"]


def _evaluate_physical_sensitivity_row(
    case_name: str,
    p_override: float | None,
    rte_override: float | None,
    t_mult: float,
    sell_v: float,
    capex_mult: float,
    df_year: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
    primaries: list[BatteryScenario],
    metrics_by_key: dict[str, dict[str, Any]],
    cal_map: dict[str, tuple[float, float] | None],
    fin: FinancialAssumptions,
) -> dict[str, Any]:
    row: dict[str, Any] = {COL_SENSITIVITY_CASE: case_name}
    for sc in primaries:
        cal_pair = cal_map[sc.key]
        if cal_pair is None:
            _set_candidate_sensitivity_cells(row, sc, fin, NA_PV_ONLY_SIM, None)
            continue
        m = metrics_by_key[sc.key]
        p_w = (
            p_override
            if p_override is not None
            else min(sc.charge_power_max_w, sc.discharge_power_max_w)
        )
        rte_v = rte_override if rte_override is not None else sc.ac_rte
        raw_s, raw_d = simulate_fast_pv_battery_sensitivity(
            df_year,
            retrieve_hass_conf,
            sc.nominal_capacity_wh,
            p_w,
            rte_v,
            t_mult,
            sell_v,
            sc.soc_min,
            sc.soc_max,
        )
        sav = raw_s * cal_pair[0]
        dis = raw_d * cal_pair[1]
        r = compute_roi_projection(
            sc.capex_eur * capex_mult, sav, dis, m["efc_nominal"], sc.rated_cycles, fin
        )
        _set_candidate_sensitivity_cells(row, sc, fin, sav, r)
    return row


def build_sensitivity_table(
    df_year: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
    scenarios: list[BatteryScenario],
    metrics_by_key: dict[str, dict[str, Any]],
    study_cfg: dict[str, Any],
    fin: FinancialAssumptions,
) -> pd.DataFrame:
    """Build Table 4 dynamically across all primary battery candidates."""
    primaries = primary_candidate_scenarios(scenarios)
    base_bill = metrics_by_key["no_battery"]["net_bill_eur"]
    sens_cfg = study_cfg.get("sensitivity", {})
    shared_w = sens_cfg.get("shared_circuit_power_w", 800.0)
    promo_disc = float(sens_cfg.get("promo_capex_discount", 0.20))
    cur = fin.currency

    cal_map = {
        sc.key: _calibrate_candidate_fast_sim(
            df_year, retrieve_hass_conf, sc, metrics_by_key, fin.pv_sell_price_eur_kwh
        )
        for sc in primaries
    }

    def _with_infl(rate: float) -> FinancialAssumptions:
        return FinancialAssumptions(
            currency=cur,
            pv_sell_price_eur_kwh=fin.pv_sell_price_eur_kwh,
            elec_inflation_rate=rate,
            discount_rate=fin.discount_rate,
            annual_degradation_rate=fin.annual_degradation_rate,
            horizon_warranty_years=fin.horizon_warranty_years,
            horizon_lifetime_years=fin.horizon_lifetime_years,
            horizon_plot_years=fin.horizon_plot_years,
        )

    dcf_cases: list[tuple[str, FinancialAssumptions]] = [
        (
            f"Base Case (+{fin.elec_inflation_rate * 100:.0f}%/yr elec, {fin.pv_sell_price_eur_kwh * 100:.0f} c{cur} export)",
            fin,
        ),
        ("Flat Electricity Prices (0%/yr inflation)", _with_infl(0.0)),
        ("High Electricity Inflation (+4%/yr)", _with_infl(0.04)),
        ("High Electricity Inflation (+6%/yr)", _with_infl(0.06)),
    ]

    rows: list[dict[str, Any]] = []
    for case_name, f_assump in dcf_cases:
        row: dict[str, Any] = {COL_SENSITIVITY_CASE: case_name}
        for sc in primaries:
            m = metrics_by_key[sc.key]
            sav = base_bill - m["net_bill_eur"]
            r = compute_roi_projection(
                sc.capex_eur, sav, m["batt_dis_kwh"], m["efc_nominal"], sc.rated_cycles, f_assump
            )
            _set_candidate_sensitivity_cells(row, sc, fin, sav, r)
        rows.append(row)

    phys_specs: list[tuple[str, float | None, float | None, float, float, float]] = [
        (
            "Higher Round-Trip Efficiency (85% AC RTE)",
            None,
            0.85,
            1.0,
            fin.pv_sell_price_eur_kwh,
            1.0,
        ),
        (
            "Lower Round-Trip Efficiency (70% AC RTE)",
            None,
            0.70,
            1.0,
            fin.pv_sell_price_eur_kwh,
            1.0,
        ),
    ]
    if shared_w:
        phys_specs.append(
            (
                f"Shared Circuit Group Limit ({shared_w:.0f} W max)",
                float(shared_w),
                None,
                1.0,
                fin.pv_sell_price_eur_kwh,
                1.0,
            )
        )
    phys_specs.extend(
        [
            (f"Zero Feed-in Tariff (0 c{cur}/kWh export)", None, None, 1.0, 0.0, 1.0),
            ("Retail Electricity Tariff +25%", None, None, 1.25, fin.pv_sell_price_eur_kwh, 1.0),
            (
                f"{promo_disc * 100:.0f}% Hardware Promo (-{promo_disc * 100:.0f}% CAPEX)",
                None,
                None,
                1.0,
                fin.pv_sell_price_eur_kwh,
                1.0 - promo_disc,
            ),
        ]
    )

    for case_name, p_override, rte_override, t_mult, sell_v, capex_mult in phys_specs:
        rows.append(
            _evaluate_physical_sensitivity_row(
                case_name,
                p_override,
                rte_override,
                t_mult,
                sell_v,
                capex_mult,
                df_year,
                retrieve_hass_conf,
                primaries,
                metrics_by_key,
                cal_map,
                fin,
            )
        )

    return pd.DataFrame(rows)


def fmt_yr(val: float | None) -> str:
    return f"{val:.1f} yr" if val is not None and math.isfinite(val) else ">25 yr"


def fmt_pct(val: float | None) -> str:
    return f"{val:+.1f}%" if val is not None and math.isfinite(val) else "N/A"


def _build_table1_energy(
    scenarios: list[BatteryScenario],
    metrics_by_key: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    t1_rows = []
    for sc in scenarios:
        m = metrics_by_key[sc.key]
        cyc_life_str = (
            f"{m['years_to_rated_cycles']:.0f} yr"
            if math.isfinite(m["years_to_rated_cycles"]) and m["years_to_rated_cycles"] < 500
            else "—"
        )
        t1_rows.append(
            {
                "Scenario": sc.label,
                "Usable Cap (kWh)": round(m["usable_cap_kwh"], 2),
                "PV Prod (kWh)": round(m["pv_kwh"], 0),
                "Load (kWh)": round(m["load_kwh"], 0),
                "Grid Import (kWh)": round(m["import_kwh"], 0),
                "Import HP / HC (kWh)": f"{m['import_hp_kwh']:.0f} / {m['import_hc_kwh']:.0f}",
                "Grid Export (kWh)": round(m["export_kwh"], 0),
                "Self-Cons (%)": round(m["self_consumption_pct"], 1),
                "Autarky (%)": round(m["autarky_pct"], 1),
                "Batt Chg / Dis (kWh)": f"{m['batt_chg_kwh']:.0f} / {m['batt_dis_kwh']:.0f}",
                "RTE Losses (kWh)": round(m["batt_loss_kwh"], 0),
                "PV Chg Share (%)": round(m["pv_share_of_charge_pct"], 1),
                "Cycles/yr (EFC)": round(m["efc_nominal"], 1),
                "Cycle Horizon": cyc_life_str,
            }
        )
    return pd.DataFrame(t1_rows)


def _format_roi_table_row(
    label: str,
    capex_txt: str,
    imp_txt: str,
    exp_txt: str,
    bill_txt: str,
    sav: float,
    r: dict[str, Any],
    fin: FinancialAssumptions,
) -> dict[str, str]:
    cur = fin.currency
    w_yr = fin.horizon_warranty_years
    l_yr = fin.horizon_lifetime_years
    return {
        "Scenario": label,
        f"CAPEX ({cur})": capex_txt,
        f"Import Cost ({cur}/yr)": imp_txt,
        f"Export Rev ({cur}/yr)": exp_txt,
        f"Net Bill ({cur}/yr)": bill_txt,
        f"Savings ({cur}/yr)": f"{sav:+.1f} {cur} ({sav / 12.0:+.1f}/mo)",
        COL_YEAR1_ROI: f"{r['year1_roi_pct']:.1f}%",
        COL_STATIC_PAYBACK: fmt_yr(r["static_payback_yr"]),
        COL_ESCALATED_PAYBACK: fmt_yr(r["nominal_payback_yr"]),
        COL_DISC_PAYBACK: fmt_yr(r["discounted_payback_yr"]),
        f"{w_yr}y NPV ({cur})": f"{r['npv_10_eur']:+.0f} {cur}",
        f"{l_yr}y NPV ({cur})": f"{r['npv_15_eur']:+.0f} {cur}",
        f"{l_yr}y IRR": fmt_pct(r["irr_15_pct"]),
        f"{l_yr}y Net Profit": f"{r['net_profit_15_eur']:+.0f} {cur} ({r['total_roi_15_pct']:+.0f}%)",
        f"{l_yr}y LCOS ({cur}/kWh)": f"{r['lcos_capex_15_eur_kwh']:.3f}",
    }


def _build_table2_financial(
    scenarios: list[BatteryScenario],
    metrics_by_key: dict[str, dict[str, Any]],
    roi_by_key: dict[str, dict[str, Any]],
    marginal_rows: list[dict[str, Any]],
    fin: FinancialAssumptions,
) -> pd.DataFrame:
    cur = fin.currency
    w_yr = fin.horizon_warranty_years
    l_yr = fin.horizon_lifetime_years
    base_bill = metrics_by_key["no_battery"]["net_bill_eur"]
    t2_rows: list[dict[str, str]] = []

    for sc in scenarios:
        m = metrics_by_key[sc.key]
        if not sc.use_battery:
            t2_rows.append(
                {
                    "Scenario": sc.label,
                    f"CAPEX ({cur})": f"0 {cur}",
                    f"Import Cost ({cur}/yr)": f"{m['import_cost_total_eur']:.1f} {cur}",
                    f"Export Rev ({cur}/yr)": f"{m['export_revenue_eur']:.1f} {cur}",
                    f"Net Bill ({cur}/yr)": f"{m['net_bill_eur']:.1f} {cur}",
                    f"Savings ({cur}/yr)": "—",
                    COL_YEAR1_ROI: "—",
                    COL_STATIC_PAYBACK: "—",
                    COL_ESCALATED_PAYBACK: "—",
                    COL_DISC_PAYBACK: "—",
                    f"{w_yr}y NPV ({cur})": "—",
                    f"{l_yr}y NPV ({cur})": "—",
                    f"{l_yr}y IRR": "—",
                    f"{l_yr}y Net Profit": "—",
                    f"{l_yr}y LCOS ({cur}/kWh)": "—",
                }
            )
        else:
            t2_rows.append(
                _format_roi_table_row(
                    sc.label,
                    f"{sc.capex_eur:,.0f} {cur}",
                    f"{m['import_cost_total_eur']:.1f} {cur}",
                    f"{m['export_revenue_eur']:.1f} {cur}",
                    f"{m['net_bill_eur']:.1f} {cur}",
                    base_bill - m["net_bill_eur"],
                    roi_by_key[sc.key],
                    fin,
                )
            )

    for r_marg in marginal_rows:
        t2_rows.append(
            _format_roi_table_row(
                r_marg["label"],
                f"+{r_marg['capex_eur']:,.0f} {cur}",
                "—",
                "—",
                "—",
                r_marg["year1_savings_eur"],
                r_marg,
                fin,
            )
        )
    return pd.DataFrame(t2_rows)


def _format_sensitivity_cell(col: str, val: Any, cur: str) -> tuple[str, str]:
    out_col = col.replace(" (yr)", "") if "Payback" in col else col
    if isinstance(val, str):
        return out_col, val
    if "Payback" in col:
        return out_col, fmt_yr(None if pd.isna(val) else float(val))
    if "Sav" in col:
        return out_col, f"{float(val):.1f} {cur}"
    return out_col, f"{float(val):+.0f} {cur}"


def _build_table4_sensitivity_formatted(df_sensitivity: pd.DataFrame, cur: str) -> pd.DataFrame:
    t4_rows = []
    for _, row in df_sensitivity.iterrows():
        fmt_row: dict[str, str] = {COL_SENSITIVITY_CASE: str(row[COL_SENSITIVITY_CASE])}
        for col in df_sensitivity.columns:
            if col != COL_SENSITIVITY_CASE:
                k, v = _format_sensitivity_cell(col, row[col], cur)
                fmt_row[k] = v
        t4_rows.append(fmt_row)
    return pd.DataFrame(t4_rows)


def build_formatted_tables(
    scenarios: list[BatteryScenario],
    metrics_by_key: dict[str, dict[str, Any]],
    roi_by_key: dict[str, dict[str, Any]],
    marginal_rows: list[dict[str, Any]],
    df_monthly: pd.DataFrame,
    df_sensitivity: pd.DataFrame,
    fin: FinancialAssumptions,
) -> dict[str, pd.DataFrame]:
    """Assemble clean DataFrames for terminal display, CSV export, and WebUI rendering."""
    df_t3 = df_monthly.drop(columns=["month_num"]).copy()
    for col in df_t3.columns:
        if col != "Month":
            df_t3[col] = df_t3[col].round(1)

    return {
        "table1_energy_kpis": _build_table1_energy(scenarios, metrics_by_key),
        "table2_financial_roi": _build_table2_financial(
            scenarios, metrics_by_key, roi_by_key, marginal_rows, fin
        ),
        "table3_monthly_breakdown": df_t3,
        "table4_sensitivity": _build_table4_sensitivity_formatted(df_sensitivity, fin.currency),
    }


def _create_fig1_cashflow(
    batt_scenarios: list[BatteryScenario],
    roi_by_key: dict[str, dict[str, Any]],
    fin: FinancialAssumptions,
) -> go.Figure:
    cur = fin.currency
    fig1 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            f"Nominal Cumulative Cash Flow (+{fin.elec_inflation_rate * 100:.1f}%/yr tariff escalation)",
            f"Discounted Cumulative Cash Flow (NPV @ {fin.discount_rate * 100:.1f}% discount rate)",
        ),
        horizontal_spacing=0.08,
    )
    for sc in batt_scenarios:
        r = roi_by_key[sc.key]
        dash = "solid" if sc.nocharge_from_grid else "dot"
        fig1.add_trace(
            go.Scatter(
                x=r["years_plot"],
                y=r["cum_nominal_plot"],
                mode=PLOTLY_LINES_MARKERS,
                name=sc.label,
                line={"color": sc.color, "width": 3, "dash": dash},
                hovertemplate=f"Year %{{x}}<br>Cumulative: %{{y:,.0f}} {cur}<extra>{html.escape(sc.label)}</extra>",
            ),
            row=1,
            col=1,
        )
        fig1.add_trace(
            go.Scatter(
                x=r["years_plot"],
                y=r["cum_discounted_plot"],
                mode=PLOTLY_LINES_MARKERS,
                name=sc.label,
                showlegend=False,
                line={"color": sc.color, "width": 3, "dash": dash},
                hovertemplate=f"Year %{{x}}<br>NPV: %{{y:,.0f}} {cur}<extra>{html.escape(sc.label)}</extra>",
            ),
            row=1,
            col=2,
        )
    for col_idx in (1, 2):
        fig1.add_hline(
            y=0, line_dash="dash", line_color="#ef4444", line_width=1.5, row=1, col=col_idx
        )
        fig1.add_vline(
            x=fin.horizon_warranty_years,
            line_dash="dot",
            line_color="#f59e0b",
            annotation_text=f"{fin.horizon_warranty_years}y Warranty",
            annotation_position="top left",
            row=1,
            col=col_idx,
        )
        fig1.add_vline(
            x=fin.horizon_lifetime_years,
            line_dash="dot",
            line_color="#6366f1",
            annotation_text=f"{fin.horizon_lifetime_years}y Life",
            annotation_position="top left",
            row=1,
            col=col_idx,
        )
        fig1.update_xaxes(title_text="Years Since Installation", row=1, col=col_idx)
        fig1.update_yaxes(title_text=f"Cumulative Net Cash Flow ({cur})", row=1, col=col_idx)
    fig1.update_layout(
        title=f"Cumulative Cash Flow, Payback & Net Present Value (0–{fin.horizon_plot_years} Years)",
        template="plotly_white",
        height=500,
        legend={"orientation": "h", "y": -0.18},
    )
    return fig1


def _create_fig2_monthly(
    batt_scenarios: list[BatteryScenario],
    primaries: list[BatteryScenario],
    df_monthly: pd.DataFrame,
    cur: str,
) -> go.Figure:
    fig2 = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            f"Monthly Net Electricity Bill by Scenario ({cur}/month)",
            f"Monthly Bill Savings vs Baseline ({cur}/month) & Equivalent Full Cycles",
        ),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
        vertical_spacing=0.14,
    )
    months = df_monthly["Month"]
    fig2.add_trace(
        go.Bar(
            x=months,
            y=df_monthly[f"Bill Base ({cur})"],
            name=NO_BATTERY_NAME,
            marker_color=BASELINE_COLOR,
        ),
        row=1,
        col=1,
    )
    for sc in batt_scenarios:
        short_mode = "PV" if sc.mode == "pv_only" else "Arb"
        bill_col = f"Bill {sc.candidate_name} {short_mode} ({cur})"
        sav_col = f"Savings {sc.candidate_name} {short_mode} ({cur})"
        dash = "solid" if sc.nocharge_from_grid else "dot"
        fig2.add_trace(
            go.Bar(x=months, y=df_monthly[bill_col], name=sc.label, marker_color=sc.color),
            row=1,
            col=1,
        )
        fig2.add_trace(
            go.Scatter(
                x=months,
                y=df_monthly[sav_col],
                mode=PLOTLY_LINES_MARKERS,
                name=f"Savings {sc.label}",
                line={"color": sc.color, "width": 3, "dash": dash},
            ),
            row=2,
            col=1,
            secondary_y=False,
        )
    for sc in primaries:
        short_mode = "PV" if sc.mode == "pv_only" else "Arb"
        cyc_col = f"Cycles {sc.candidate_name} ({short_mode})"
        fig2.add_trace(
            go.Bar(
                x=months,
                y=df_monthly[cyc_col],
                name=f"{sc.candidate_name} EFC/mo",
                marker_color=sc.color,
                opacity=0.22,
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
    fig2.update_yaxes(title_text=f"Net Monthly Bill ({cur})", row=1, col=1)
    fig2.update_yaxes(title_text=f"Monthly Savings ({cur})", row=2, col=1, secondary_y=False)
    fig2.update_yaxes(title_text="Cycles / Month (EFC)", row=2, col=1, secondary_y=True)
    fig2.update_layout(
        title="Monthly Electricity Bill, Savings Seasonality & Cycling Profile",
        barmode="group",
        template="plotly_white",
        height=720,
        legend={"orientation": "h", "y": -0.14},
    )
    return fig2


def _create_fig3_energy(
    scenarios: list[BatteryScenario],
    metrics_by_key: dict[str, dict[str, Any]],
    fin: FinancialAssumptions,
) -> go.Figure:
    cur = fin.currency
    fig3 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Annual PV Generation Allocation (kWh/yr)",
            "Annual Household Load Supply Breakdown (kWh/yr)",
        ),
        horizontal_spacing=0.10,
    )
    sc_labels = [s.label for s in scenarios]
    pv_direct_arr = [metrics_by_key[s.key]["pv_direct_kwh"] for s in scenarios]
    pv_export_arr = [metrics_by_key[s.key]["export_kwh"] for s in scenarios]
    load_from_batt = [metrics_by_key[s.key]["batt_dis_kwh"] for s in scenarios]
    pv_to_batt_useful: list[float] = []
    pv_to_batt_loss: list[float] = []
    load_from_hc: list[float] = []
    load_from_hp: list[float] = []

    for s in scenarios:
        m = metrics_by_key[s.key]
        pv_share = m["pv_share_of_charge_pct"] / 100.0 if m["batt_chg_kwh"] > 1e-6 else 0.0
        pv_useful = m["batt_dis_kwh"] * pv_share
        pv_to_batt_useful.append(pv_useful)
        pv_to_batt_loss.append(max(0.0, m["batt_chg_pv_kwh"] - pv_useful))
        load_from_hc.append(max(0.0, m["import_hc_kwh"] - m["batt_chg_grid_kwh"]))
        load_from_hp.append(m["import_hp_kwh"])

    fig3.add_trace(
        go.Bar(x=sc_labels, y=pv_direct_arr, name="Direct PV to Load", marker_color="#f59e0b"),
        row=1,
        col=1,
    )
    fig3.add_trace(
        go.Bar(
            x=sc_labels, y=pv_to_batt_useful, name="PV → Battery → Load", marker_color="#10b981"
        ),
        row=1,
        col=1,
    )
    fig3.add_trace(
        go.Bar(
            x=sc_labels, y=pv_to_batt_loss, name="PV Battery RTE Losses", marker_color="#fb7185"
        ),
        row=1,
        col=1,
    )
    fig3.add_trace(
        go.Bar(
            x=sc_labels,
            y=pv_export_arr,
            name=f"PV Exported ({fin.pv_sell_price_eur_kwh * 100:.1f} c{cur}/kWh)",
            marker_color="#94a3b8",
        ),
        row=1,
        col=1,
    )
    fig3.add_trace(
        go.Bar(
            x=sc_labels, y=pv_direct_arr, name="Direct PV", marker_color="#f59e0b", showlegend=False
        ),
        row=1,
        col=2,
    )
    fig3.add_trace(
        go.Bar(
            x=sc_labels, y=load_from_batt, name="Battery Discharge to Load", marker_color="#0ea5e9"
        ),
        row=1,
        col=2,
    )
    fig3.add_trace(
        go.Bar(
            x=sc_labels, y=load_from_hc, name="Grid Off-Peak HC to Load", marker_color="#6366f1"
        ),
        row=1,
        col=2,
    )
    fig3.add_trace(
        go.Bar(x=sc_labels, y=load_from_hp, name="Grid Peak HP to Load", marker_color="#ef4444"),
        row=1,
        col=2,
    )
    fig3.update_yaxes(title_text="Energy (kWh / year)", row=1, col=1)
    fig3.update_yaxes(title_text="Energy (kWh / year)", row=1, col=2)
    fig3.update_layout(
        title="Annual Energy Balance: PV Generation Fate & Household Load Supply",
        barmode="stack",
        template="plotly_white",
        height=540,
        legend={"orientation": "h", "y": -0.24},
    )
    return fig3


def _create_fig4_autarky(
    primaries: list[BatteryScenario],
    df_monthly: pd.DataFrame,
) -> go.Figure:
    months = df_monthly["Month"]
    fig4 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Monthly Self-Sufficiency / Autarky Rate (%)",
            "Monthly PV Self-Consumption Rate (%)",
        ),
        horizontal_spacing=0.08,
    )
    autarky_traces = [
        ("Autarky Base (%)", "SelfCons Base (%)", NO_BATTERY_NAME, BASELINE_COLOR)
    ] + [
        (
            f"Autarky {sc.candidate_name} (%)",
            f"SelfCons {sc.candidate_name} (%)",
            sc.candidate_name,
            sc.color,
        )
        for sc in primaries
    ]
    for col_a, col_sc, lbl, clr in autarky_traces:
        fig4.add_trace(
            go.Scatter(
                x=months,
                y=df_monthly[col_a],
                mode=PLOTLY_LINES_MARKERS,
                name=lbl,
                line={"color": clr, "width": 3},
            ),
            row=1,
            col=1,
        )
        fig4.add_trace(
            go.Scatter(
                x=months,
                y=df_monthly[col_sc],
                mode=PLOTLY_LINES_MARKERS,
                name=lbl,
                showlegend=False,
                line={"color": clr, "width": 3},
            ),
            row=1,
            col=2,
        )
    fig4.update_yaxes(title_text="Autarky (%)", range=[0, 105], row=1, col=1)
    fig4.update_yaxes(title_text="PV Self-Consumption (%)", range=[0, 105], row=1, col=2)
    fig4.update_layout(
        title="Monthly Autarky (Self-Sufficiency) & PV Self-Consumption Jumps",
        template="plotly_white",
        height=460,
        legend={"orientation": "h", "y": -0.18},
    )
    return fig4


def _create_fig5_soc_heatmaps(
    batt_scenarios: list[BatteryScenario],
    results_by_key: dict[str, pd.DataFrame],
) -> go.Figure:
    n_hm = len(batt_scenarios)
    hm_cols = min(2, max(1, n_hm))
    hm_rows = math.ceil(n_hm / hm_cols)
    fig5 = make_subplots(
        rows=hm_rows,
        cols=hm_cols,
        subplot_titles=tuple(f"{s.label} — SoC (%)" for s in batt_scenarios),
        vertical_spacing=0.14 if hm_rows > 1 else 0.1,
        horizontal_spacing=0.07,
    )
    for idx, sc in enumerate(batt_scenarios):
        r_idx = (idx // hm_cols) + 1
        c_idx = (idx % hm_cols) + 1
        res_k = results_by_key[sc.key]
        tmp_hm = pd.DataFrame(
            {
                "date": res_k.index.strftime("%Y-%m-%d"),
                "tod": res_k.index.hour + res_k.index.minute / 60.0,
                "soc_pct": res_k["SOC_opt"].to_numpy(dtype=float) * 100.0,
            }
        )
        piv = tmp_hm.pivot_table(index="tod", columns="date", values="soc_pct", aggfunc="mean")
        show_bar = idx == (hm_cols - 1)
        fig5.add_trace(
            go.Heatmap(
                x=piv.columns,
                y=piv.index,
                z=piv.to_numpy(),
                zmin=sc.soc_min * 100.0,
                zmax=sc.soc_max * 100.0,
                colorscale="Viridis",
                colorbar={"title": "SoC (%)"} if show_bar else None,
                showscale=show_bar,
                hovertemplate="Date: %{x}<br>Hour: %{y:.1f}h<br>SoC: %{z:.1f}%<extra></extra>",
            ),
            row=r_idx,
            col=c_idx,
        )
        fig5.update_yaxes(title_text="Local Hour", row=r_idx, col=c_idx)
    fig5.update_layout(
        title="Full-Year Battery State-of-Charge Carpet Heatmaps",
        template="plotly_white",
        height=370 * hm_rows,
    )
    return fig5


def _select_representative_days(
    base_df: pd.DataFrame, dt_hours: float
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    daily_pv = base_df["P_PV"].resample("D").sum() * (dt_hours / 1000.0)
    valid_days = daily_pv[daily_pv.index <= base_df.index[-1] - pd.Timedelta(days=3)]
    if len(valid_days) < 15:
        d0 = base_df.index[0]
        return d0, d0, d0
    top_pv = valid_days.nlargest(10)
    summer_day = top_pv.index[min(2, len(top_pv) - 1)]
    winter_candidates = valid_days[valid_days > 0.5]
    winter_day = (
        winter_candidates.nsmallest(10).index[0]
        if len(winter_candidates) >= 1
        else valid_days.index[0]
    )
    shoulder_day = (valid_days - float(valid_days.median())).abs().nsmallest(5).index[0]
    return summer_day, shoulder_day, winter_day


def _create_fig6_seasonal_dispatch(
    batt_scenarios: list[BatteryScenario],
    primaries: list[BatteryScenario],
    results_by_key: dict[str, pd.DataFrame],
    dt_hours: float,
) -> go.Figure:
    base_df = results_by_key["no_battery"]
    summer_day, shoulder_day, winter_day = _select_representative_days(base_df, dt_hours)

    fig6 = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            f"Sunny High-PV 72h Power Dispatch ({summer_day.strftime('%Y-%m-%d')})",
            "Sunny High-PV 72h Battery SoC (%)",
            f"Shoulder / Median-PV 72h Power Dispatch ({shoulder_day.strftime('%Y-%m-%d')})",
            "Shoulder / Median-PV 72h Battery SoC (%)",
            f"Cloudy Low-PV 72h Power Dispatch ({winter_day.strftime('%Y-%m-%d')})",
            "Cloudy Low-PV 72h Battery SoC (%)",
        ),
        vertical_spacing=0.10,
        horizontal_spacing=0.07,
    )
    for row_i, start_day in enumerate([summer_day, shoulder_day, winter_day], start=1):
        end_day = start_day + pd.Timedelta(days=3)
        show_leg = row_i == 1
        ref_slice = base_df.loc[start_day:end_day]
        fig6.add_trace(
            go.Scatter(
                x=ref_slice.index,
                y=ref_slice["P_PV"],
                name="PV Power (W)",
                showlegend=show_leg,
                fill="tozeroy",
                line={"color": "#f59e0b", "width": 1.8},
            ),
            row=row_i,
            col=1,
        )
        fig6.add_trace(
            go.Scatter(
                x=ref_slice.index,
                y=_total_load_array(ref_slice),
                name="Home Load (W)",
                showlegend=show_leg,
                line={"color": "#1e293b", "width": 2},
            ),
            row=row_i,
            col=1,
        )
        for sc in primaries:
            r_sc = results_by_key[sc.key].loc[start_day:end_day]
            fig6.add_trace(
                go.Scatter(
                    x=r_sc.index,
                    y=r_sc["P_batt"],
                    name=f"{sc.candidate_name} P_batt (W)",
                    showlegend=show_leg,
                    line={"color": sc.color, "width": 1.8},
                ),
                row=row_i,
                col=1,
            )
        for sc in batt_scenarios:
            r_sc = results_by_key[sc.key].loc[start_day:end_day]
            dash = "solid" if sc.nocharge_from_grid else "dot"
            fig6.add_trace(
                go.Scatter(
                    x=r_sc.index,
                    y=r_sc["SOC_opt"] * 100.0,
                    name=f"{sc.label} SoC",
                    showlegend=show_leg,
                    line={"color": sc.color, "width": 2.2, "dash": dash},
                ),
                row=row_i,
                col=2,
            )
        fig6.update_yaxes(title_text="Power (W)", row=row_i, col=1)
        fig6.update_yaxes(title_text="SoC (%)", range=[0, 105], row=row_i, col=2)

    fig6.update_layout(
        title="Representative 72-Hour Seasonal Dispatch Profiles (Sunny / Shoulder / Cloudy)",
        template="plotly_white",
        height=880,
        legend={"orientation": "h", "y": -0.08},
    )
    return fig6


def _create_fig7_duration_cycles(
    scenarios: list[BatteryScenario],
    primaries: list[BatteryScenario],
    results_by_key: dict[str, pd.DataFrame],
    dt_hours: float,
) -> go.Figure:
    fig7 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Annual Grid Power Duration Curve (+Import / -Export, W)",
            "Daily Equivalent Full Cycles Distribution (Days / Year)",
        ),
        horizontal_spacing=0.09,
    )
    for sc in [scenarios[0], *primaries]:
        res_k = results_by_key[sc.key]
        sorted_grid = np.sort(res_k["P_grid"].to_numpy(dtype=float))[::-1]
        pct_year = np.linspace(0.0, 100.0, len(sorted_grid))
        fig7.add_trace(
            go.Scatter(
                x=pct_year,
                y=sorted_grid,
                mode="lines",
                name=sc.label,
                line={"color": sc.color, "width": 2.5},
            ),
            row=1,
            col=1,
        )
    fig7.add_hline(y=0, line_dash="dash", line_color="#94a3b8", row=1, col=1)

    for sc in primaries:
        res_k = results_by_key[sc.key]
        one_way = math.sqrt(sc.ac_rte) if sc.ac_rte > 0 else 1.0
        cap_kwh = sc.nominal_capacity_wh / 1000.0
        daily_dis_kwh = res_k["P_batt"].clip(lower=0.0).resample("D").sum() * (dt_hours / 1000.0)
        fig7.add_trace(
            go.Histogram(
                x=(daily_dis_kwh / one_way) / cap_kwh,
                nbinsx=25,
                name=f"{sc.candidate_name} Daily EFC",
                marker_color=sc.color,
                opacity=0.65,
            ),
            row=1,
            col=2,
        )
    fig7.update_xaxes(title_text="% of Annual Hours", row=1, col=1)
    fig7.update_yaxes(title_text="Net Grid Power P_grid (W)", row=1, col=1)
    fig7.update_xaxes(title_text="Daily Equivalent Full Cycles (EFC / day)", row=1, col=2)
    fig7.update_yaxes(title_text="Number of Days", row=1, col=2)
    fig7.update_layout(
        title="Grid Power Duration Curve (Zero-Grid Plateau) & Daily Cycling Histogram",
        barmode="overlay",
        template="plotly_white",
        height=480,
        legend={"orientation": "h", "y": -0.18},
    )
    return fig7


def _compute_candidate_sensitivity_matrix(
    df_year: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
    sc: BatteryScenario,
    metrics_by_key: dict[str, dict[str, Any]],
    rte_grid: list[float],
    mult_grid: list[float],
    fin: FinancialAssumptions,
) -> tuple[np.ndarray, list[list[str]]] | None:
    cal_pair = _calibrate_candidate_fast_sim(
        df_year, retrieve_hass_conf, sc, metrics_by_key, fin.pv_sell_price_eur_kwh
    )
    if cal_pair is None:
        return None
    cur = fin.currency
    efc_sc = metrics_by_key[sc.key]["efc_nominal"]
    p_lim = min(sc.charge_power_max_w, sc.discharge_power_max_w)
    z_mat = np.zeros((len(rte_grid), len(mult_grid)), dtype=float)
    txt_mat: list[list[str]] = []
    for i, rte_v in enumerate(rte_grid):
        row_t: list[str] = []
        for j, mult_v in enumerate(mult_grid):
            rs, rd = simulate_fast_pv_battery_sensitivity(
                df_year,
                retrieve_hass_conf,
                sc.nominal_capacity_wh,
                p_lim,
                rte_v,
                mult_v,
                fin.pv_sell_price_eur_kwh,
                sc.soc_min,
                sc.soc_max,
            )
            r_proj = compute_roi_projection(
                sc.capex_eur,
                rs * cal_pair[0],
                rd * cal_pair[1],
                efc_sc,
                sc.rated_cycles,
                fin,
            )
            z_mat[i, j] = r_proj["npv_15_eur"]
            row_t.append(
                f"{r_proj['npv_15_eur']:+.0f}{cur}<br>({fmt_yr(r_proj['nominal_payback_yr'])})"
            )
        txt_mat.append(row_t)
    return z_mat, txt_mat


def _create_fig8_sensitivity_grid(
    df_year: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
    study_cfg: dict[str, Any],
    primaries: list[BatteryScenario],
    metrics_by_key: dict[str, dict[str, Any]],
    fin: FinancialAssumptions,
    offpeak_cost: float,
    peak_cost: float,
) -> go.Figure:
    cur = fin.currency
    sens_cfg = study_cfg.get("sensitivity", {})
    rte_grid = [float(x) for x in sens_cfg.get("rte_grid", [0.65, 0.70, 0.75, 0.80, 0.85, 0.90])]
    mult_grid = [
        float(x)
        for x in sens_cfg.get("tariff_multiplier_grid", [0.85, 1.00, 1.15, 1.30, 1.45, 1.60])
    ]

    n_p = len(primaries)
    s_cols = min(2, max(1, n_p))
    s_rows = math.ceil(n_p / s_cols)
    fig8 = make_subplots(
        rows=s_rows,
        cols=s_cols,
        subplot_titles=tuple(
            f"{sc.candidate_name} ({sc.capex_eur:,.0f} {cur}) — {fin.horizon_lifetime_years}y NPV & Payback"
            for sc in primaries
        ),
        horizontal_spacing=0.09,
        vertical_spacing=0.14 if s_rows > 1 else 0.1,
    )

    matrices = [
        _compute_candidate_sensitivity_matrix(
            df_year, retrieve_hass_conf, sc, metrics_by_key, rte_grid, mult_grid, fin
        )
        for sc in primaries
    ]
    z_abs = max([100.0, *(float(np.max(np.abs(m[0]))) for m in matrices if m is not None)])
    x_labels = [f"{m * 100:.0f}% Tariff<br>(HP {peak_cost * m:.2f}{cur})" for m in mult_grid]
    y_labels = [f"{r * 100:.0f}% RTE" for r in rte_grid]
    first_supported = next((idx for idx, m in enumerate(matrices) if m is not None), -1)

    for idx, mat_pair in enumerate(matrices):
        r_idx = (idx // s_cols) + 1
        c_idx = (idx % s_cols) + 1
        if mat_pair is None:
            na_txt = [[NA_PV_ONLY_SIM for _ in x_labels] for _ in y_labels]
            fig8.add_trace(
                go.Heatmap(
                    x=x_labels,
                    y=y_labels,
                    z=np.zeros((len(y_labels), len(x_labels)), dtype=float),
                    text=na_txt,
                    texttemplate="%{text}",
                    colorscale=[[0.0, "#e2e8f0"], [1.0, "#e2e8f0"]],
                    showscale=False,
                    hoverinfo="skip",
                ),
                row=r_idx,
                col=c_idx,
            )
            continue

        show_bar = idx == first_supported
        fig8.add_trace(
            go.Heatmap(
                x=x_labels,
                y=y_labels,
                z=mat_pair[0],
                text=mat_pair[1],
                texttemplate="%{text}",
                zmin=-z_abs,
                zmax=z_abs,
                colorscale="RdYlGn",
                showscale=show_bar,
                colorbar={"title": f"{fin.horizon_lifetime_years}y NPV ({cur})"}
                if show_bar
                else None,
            ),
            row=r_idx,
            col=c_idx,
        )
    fig8.update_layout(
        title=(
            f"{fin.horizon_lifetime_years}-Year NPV & Payback Sensitivity Grid: "
            f"AC Round-Trip Efficiency vs Retail Tariff Level (Off-Peak base {offpeak_cost:.4f} {cur}/kWh)"
        ),
        template="plotly_white",
        height=520 * s_rows,
    )
    return fig8


def create_all_figures(
    df_year: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
    study_cfg: dict[str, Any],
    scenarios: list[BatteryScenario],
    results_by_key: dict[str, pd.DataFrame],
    metrics_by_key: dict[str, dict[str, Any]],
    roi_by_key: dict[str, dict[str, Any]],
    df_monthly: pd.DataFrame,
    fin: FinancialAssumptions,
    dt_hours: float,
    offpeak_cost: float,
    peak_cost: float,
) -> dict[str, go.Figure]:
    """Create the 8 interactive Plotly visualization figures dynamically for N battery candidates."""
    batt_scenarios = [s for s in scenarios if s.use_battery]
    primaries = primary_candidate_scenarios(scenarios)
    return {
        "fig1_cashflow_payback": _create_fig1_cashflow(batt_scenarios, roi_by_key, fin),
        "fig2_monthly_seasonality": _create_fig2_monthly(
            batt_scenarios, primaries, df_monthly, fin.currency
        ),
        "fig3_energy_allocation": _create_fig3_energy(scenarios, metrics_by_key, fin),
        "fig4_autarky_self_consumption": _create_fig4_autarky(primaries, df_monthly),
        "fig5_soc_carpet_heatmaps": _create_fig5_soc_heatmaps(batt_scenarios, results_by_key),
        "fig6_seasonal_dispatch": _create_fig6_seasonal_dispatch(
            batt_scenarios, primaries, results_by_key, dt_hours
        ),
        "fig7_duration_and_cycles": _create_fig7_duration_cycles(
            scenarios, primaries, results_by_key, dt_hours
        ),
        "fig8_roi_sensitivity_grid": _create_fig8_sensitivity_grid(
            df_year,
            retrieve_hass_conf,
            study_cfg,
            primaries,
            metrics_by_key,
            fin,
            offpeak_cost,
            peak_cost,
        ),
    }


def run_study_on_prepared_dataframe(
    df_year: pd.DataFrame,
    study_cfg: dict[str, Any],
    retrieve_hass_conf: dict[str, Any],
    optim_conf: dict[str, Any],
    plant_conf: dict[str, Any],
    emhass_conf: dict[str, pathlib.Path],
    logger: logging.Logger,
    data_source_label: str = "influxdb",
) -> dict[str, Any]:
    """Synchronous CPU-bound solver & analytics pipeline (safe to run via asyncio.to_thread)."""
    sys_ov = study_cfg["system_overrides"]
    freq: pd.Timedelta = retrieve_hass_conf["optimization_time_step"]
    dt_hours = freq.total_seconds() / 3600.0
    offpeak_cost = float(optim_conf["load_offpeak_hours_cost"])
    peak_cost = float(optim_conf["load_peak_hours_cost"])
    sell_price = float(optim_conf["photovoltaic_production_sell_price"])

    fin = FinancialAssumptions.from_study_config(study_cfg, sell_price=sell_price)
    scenarios = build_scenarios_from_config(study_cfg)

    lookahead_days = int(sys_ov.get("lookahead_days", 2))
    nodischarge_to_grid = bool(sys_ov.get("set_nodischarge_to_grid", True))

    results_by_key: dict[str, pd.DataFrame] = {}
    metrics_by_key: dict[str, dict[str, Any]] = {}

    for sc in scenarios:
        res_df = run_yearly_receding_horizon_scenario(
            df_year,
            sc,
            retrieve_hass_conf,
            optim_conf,
            plant_conf,
            emhass_conf,
            logger,
            lookahead_days=lookahead_days,
            nodischarge_to_grid=nodischarge_to_grid,
        )
        results_by_key[sc.key] = res_df
        metrics_by_key[sc.key] = compute_annual_metrics(res_df, sc, dt_hours, offpeak_cost)

    base_bill = metrics_by_key["no_battery"]["net_bill_eur"]
    roi_by_key: dict[str, dict[str, Any]] = {}
    for sc in scenarios:
        if sc.use_battery:
            m = metrics_by_key[sc.key]
            roi_by_key[sc.key] = compute_roi_projection(
                sc.capex_eur,
                base_bill - m["net_bill_eur"],
                m["batt_dis_kwh"],
                m["efc_nominal"],
                sc.rated_cycles,
                fin,
                label=sc.label,
            )

    marginal_rows = compute_marginal_projections(scenarios, metrics_by_key, fin)
    df_monthly = compute_monthly_breakdown(
        scenarios, results_by_key, dt_hours, currency=fin.currency
    )
    df_sensitivity = build_sensitivity_table(
        df_year, retrieve_hass_conf, scenarios, metrics_by_key, study_cfg, fin
    )
    tables = build_formatted_tables(
        scenarios, metrics_by_key, roi_by_key, marginal_rows, df_monthly, df_sensitivity, fin
    )
    figs = create_all_figures(
        df_year,
        retrieve_hass_conf,
        study_cfg,
        scenarios,
        results_by_key,
        metrics_by_key,
        roi_by_key,
        df_monthly,
        fin,
        dt_hours,
        offpeak_cost,
        peak_cost,
    )

    return {
        "study_config": study_cfg,
        "data_source": data_source_label,
        "df_year": df_year,
        "scenarios": scenarios,
        "results": results_by_key,
        "metrics": metrics_by_key,
        "roi": roi_by_key,
        "marginal_roi": marginal_rows,
        "tables": tables,
        "figures": figs,
        "fin": fin,
        "peak_cost": peak_cost,
        "offpeak_cost": offpeak_cost,
    }


def clear_deferrable_load_settings(opt_c: dict[str, Any]) -> None:
    """Clear deferrable-load arrays, groups, and dependent thermal blocks on a config/optim dict."""
    opt_c["number_of_deferrable_loads"] = 0
    for list_key in (
        "nominal_power_of_deferrable_loads",
        "minimum_power_of_deferrable_loads",
        "operating_hours_of_each_deferrable_load",
        "treat_deferrable_load_as_semi_cont",
        "set_deferrable_load_single_constant",
        "set_deferrable_startup_penalty",
        "deferrable_load_max_cost",
        "set_deferrable_max_startups",
        "def_minimum_on_time",
        "def_minimum_off_time",
        "start_timesteps_of_each_deferrable_load",
        "end_timesteps_of_each_deferrable_load",
        "is_electric_load",
        "cost_forecast_per_deferrable_load",
        "deferrable_load_groups",
    ):
        opt_c[list_key] = []
    opt_c.pop("def_load_config", None)
    opt_c.pop("shared_thermal_tanks", None)
    opt_c.pop("heat_topology", None)


def _apply_study_overrides_to_parsed_confs(
    study_cfg: dict[str, Any],
    retrieve_hass_conf: dict[str, Any],
    optim_conf: dict[str, Any],
    plant_conf: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Apply `system_overrides` onto parsed EMHASS configuration dicts without mutating caller dicts."""
    rh_c = copy.deepcopy(retrieve_hass_conf)
    opt_c = copy.deepcopy(optim_conf)
    plt_c = copy.deepcopy(plant_conf)

    sys_ov = study_cfg.get("system_overrides", {})
    if sys_ov.get("photovoltaic_production_sell_price") is not None:
        opt_c["photovoltaic_production_sell_price"] = float(
            sys_ov["photovoltaic_production_sell_price"]
        )
        opt_c["production_price_forecast_method"] = "constant"
    if sys_ov.get("load_peak_hours_cost") is not None:
        opt_c["load_peak_hours_cost"] = float(sys_ov["load_peak_hours_cost"])
    if sys_ov.get("load_offpeak_hours_cost") is not None:
        opt_c["load_offpeak_hours_cost"] = float(sys_ov["load_offpeak_hours_cost"])

    if not sys_ov.get("include_deferrable_loads", False):
        clear_deferrable_load_settings(opt_c)

    opt_c["set_nodischarge_to_grid"] = bool(sys_ov.get("set_nodischarge_to_grid", True))
    plt_c["inverter_is_hybrid"] = bool(sys_ov.get("inverter_is_hybrid", False))
    return rh_c, opt_c, plt_c


def _resolve_active_backend(req_backend: str, rh_base: dict[str, Any]) -> str:
    if req_backend != "auto":
        return req_backend
    if rh_base.get("use_influxdb"):
        return "influxdb"
    if rh_base.get("use_victoriametrics"):
        return "victoriametrics"
    if rh_base.get("use_websocket"):
        return "websocket"
    return "hass"


def build_history_cache_provenance(
    backend: str,
    retrieve_hass_conf: dict[str, Any],
) -> dict[str, Any]:
    """Build provenance metadata sidecar for a cached historical PV & load DataFrame."""
    freq: pd.Timedelta = retrieve_hass_conf["optimization_time_step"]
    return {
        "schema": 1,
        "backend": str(backend).lower(),
        "pv_sensor": str(retrieve_hass_conf["sensor_power_photovoltaics"]),
        "load_sensor": str(retrieve_hass_conf["sensor_power_load_no_var_loads"]),
        "optimization_time_step_seconds": int(round(freq.total_seconds())),
        "time_zone": str(retrieve_hass_conf["time_zone"]),
        "load_negative": bool(retrieve_hass_conf.get("load_negative", False)),
        "set_zero_min": bool(retrieve_hass_conf.get("set_zero_min", True)),
    }


def history_cache_meta_path(cache_path: pathlib.Path) -> pathlib.Path:
    return cache_path.with_suffix(cache_path.suffix + ".meta.json")


def write_history_cache_provenance(
    cache_path: pathlib.Path,
    backend: str,
    retrieve_hass_conf: dict[str, Any],
) -> None:
    prov = build_history_cache_provenance(backend, retrieve_hass_conf)
    history_cache_meta_path(cache_path).write_bytes(orjson.dumps(prov, option=orjson.OPT_INDENT_2))


def is_valid_history_cache_provenance(
    cache_path: pathlib.Path,
    expected_backend: str,
    retrieve_hass_conf: dict[str, Any],
) -> bool:
    """Validate that `<cache_path>.meta.json` exists and matches backend, sensors, and sampling config."""
    meta_file = history_cache_meta_path(cache_path)
    if not meta_file.is_file():
        return False
    try:
        meta = orjson.loads(meta_file.read_bytes())
    except Exception:
        return False
    if not isinstance(meta, dict):
        return False
    expected = build_history_cache_provenance(expected_backend, retrieve_hass_conf)
    return all(meta.get(k) == val for k, val in expected.items())


def _dataframe_matches_sampling_and_sensors(
    df: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
) -> bool:
    var_pv = str(retrieve_hass_conf["sensor_power_photovoltaics"])
    var_load_pos = str(retrieve_hass_conf["sensor_power_load_no_var_loads"]) + "_positive"
    if var_pv not in df.columns or var_load_pos not in df.columns:
        return False
    if not isinstance(df.index, pd.DatetimeIndex) or len(df.index) < 2:
        return False
    freq: pd.Timedelta = retrieve_hass_conf["optimization_time_step"]
    diffs = df.index.to_series().diff().dropna()
    if diffs.empty:
        return False
    median_sec = float(diffs.median().total_seconds())
    return abs(median_sec - freq.total_seconds()) <= 1.0


def _read_single_cached_dataframe(
    cpath: pathlib.Path,
    rh_conf: dict[str, Any],
    emhass_conf: dict[str, Any],
) -> pd.DataFrame | None:
    if cpath.suffix.lower() == ".csv":
        cached_df = pd.read_csv(cpath, index_col=0)
        cached_df.index = pd.to_datetime(cached_df.index, utc=True).tz_convert(rh_conf["time_zone"])
        return cached_df
    loaded = state_files.load_trusted_now(cpath, state_files.KIND_HISTORY, emhass_conf)
    return loaded if isinstance(loaded, pd.DataFrame) else None


def _try_load_cached_history(
    cache_candidates: list[pathlib.Path],
    days: int,
    expected_backend: str,
    rh_conf: dict[str, Any],
    emhass_conf: dict[str, Any],
    logger: logging.Logger,
) -> pd.DataFrame | None:
    freq: pd.Timedelta = rh_conf["optimization_time_step"]
    needed_steps = int(days * pd.Timedelta(days=1) / freq)

    for cpath in cache_candidates:
        if not cpath.is_file():
            continue
        if not is_valid_history_cache_provenance(cpath, expected_backend, rh_conf):
            continue
        try:
            cached_df = _read_single_cached_dataframe(cpath, rh_conf, emhass_conf)
        except Exception:
            continue
        if cached_df is None or cached_df.empty or len(cached_df) < int(needed_steps * 0.85):
            continue
        if not _dataframe_matches_sampling_and_sensors(cached_df, rh_conf):
            continue
        df_slice = (
            cached_df.copy()
            if abs(len(cached_df) - needed_steps) <= 96
            else cached_df.iloc[-needed_steps:].copy()
        )
        logger.info(
            "Battery sizing & ROI: reusing cached history from %s (%d rows)",
            cpath.name,
            len(df_slice),
        )
        return df_slice
    return None


async def _retrieve_live_history(
    active_backend: str,
    days: int,
    rh_conf: dict[str, Any],
    parsed_params: dict[str, Any],
    emhass_conf: dict[str, Any],
    cache_dir: pathlib.Path,
    logger: logging.Logger,
) -> pd.DataFrame | None:
    params_for_rh = copy.deepcopy(parsed_params)
    rh_section = params_for_rh.setdefault("retrieve_hass_conf", {})
    rh_section["use_influxdb"] = active_backend == "influxdb"
    rh_section["use_victoriametrics"] = active_backend == "victoriametrics"
    rh_section["use_websocket"] = active_backend == "websocket"

    var_pv = rh_conf["sensor_power_photovoltaics"]
    var_load = rh_conf["sensor_power_load_no_var_loads"]
    try:
        async with RetrieveHass(
            rh_conf["hass_url"],
            rh_conf["long_lived_token"],
            rh_conf["optimization_time_step"],
            rh_conf["time_zone"],
            params_for_rh,
            emhass_conf,
            logger,
        ) as rh:
            ok = await rh.get_data(get_days_list(days), [var_load, var_pv])
            if not ok or getattr(rh, "df_final", None) is None or rh.df_final.empty:
                return None
            prep_ok = rh.prepare_data(
                var_load,
                load_negative=rh_conf["load_negative"],
                set_zero_min=rh_conf["set_zero_min"],
                var_replace_zero=[var_pv],
                var_interp=[var_pv, var_load],
            )
            if not prep_ok or rh.df_final.empty:
                return None
            df_raw = rh.df_final.copy()
            try:
                cache_dir.mkdir(parents=True, exist_ok=True)
                out_csv = cache_dir / f"webui_history_{days}d.csv"
                df_raw.to_csv(out_csv)
                write_history_cache_provenance(out_csv, active_backend, rh_conf)
            except OSError:
                pass
            return df_raw
    except Exception as exc:
        logger.warning(
            "Battery sizing & ROI: live %s retrieval unavailable (%s), falling back to synthetic demo",
            active_backend,
            type(exc).__name__,
        )
        return None


async def compute_battery_techno_economic(
    emhass_conf: dict[str, Any],
    params: dict[str, Any] | str | None,
    runtimeparams: str | dict[str, Any] | None,
    logger: logging.Logger,
    get_data_from_file: bool = False,
) -> dict[str, Any]:
    """
    WebUI / API entry point for `POST /action/battery-techno-economic`.

    Validates runtime overrides, retrieves historical PV & load data from the configured
    backend (or provenance-verified cache, gracefully falling back to the synthetic benchmark
    when no live DB/HA is reachable), runs the chained receding-horizon LP study off the event
    loop, and records run telemetry in `last_run`.
    """
    t0 = time.perf_counter()
    rt = _parse_json_dict(
        runtimeparams,
        logger=logger,
        warn_msg="Ignoring malformed JSON runtimeparams in battery-techno-economic",
    )
    study_cfg = validate_and_build_webui_study_config(rt)

    parsed_params = (
        _parse_json_dict(params, logger=logger, warn_msg="Malformed params JSON")
        if isinstance(params, str)
        else copy.deepcopy(params or {})
    )
    rh_base, opt_base, plt_base = get_yaml_parse(parsed_params, logger)
    rh_conf, opt_conf, plt_conf = _apply_study_overrides_to_parsed_confs(
        study_cfg, rh_base, opt_base, plt_base
    )

    ds = study_cfg["data_source"]
    days = int(ds.get("historic_days", 365))
    req_backend = str(ds.get("backend", "auto")).lower()
    use_cached = bool(ds.get("use_cached_history", True))
    data_dir = pathlib.Path(emhass_conf["data_path"])
    cache_dir = data_dir / "battery_techno_economic"

    df_raw: pd.DataFrame | None = None
    source_used = "offline_demo"

    if get_data_from_file or req_backend == "offline_demo":
        df_raw = generate_synthetic_year_data(rh_conf, days=days)
    else:
        active_backend = _resolve_active_backend(req_backend, rh_base)
        if use_cached:
            cache_candidates = [
                cache_dir / f"webui_history_{days}d.csv",
                cache_dir / f"webui_history_{days}d.pkl",
                cache_dir / "influx_1y_prepared.csv",
                cache_dir / "influx_1y_prepared.pkl",
            ]
            df_raw = _try_load_cached_history(
                cache_candidates, days, active_backend, rh_conf, emhass_conf, logger
            )
            if df_raw is not None:
                source_used = "cached_history"

        if df_raw is None:
            df_raw = await _retrieve_live_history(
                active_backend, days, rh_conf, parsed_params, emhass_conf, cache_dir, logger
            )
            if df_raw is not None:
                source_used = active_backend

        if df_raw is None:
            if req_backend not in ("auto", "offline_demo"):
                logger.warning(
                    "Battery sizing & ROI: requested backend %r returned no data; falling back to synthetic benchmark",
                    req_backend,
                )
            df_raw = generate_synthetic_year_data(rh_conf, days=days)
            source_used = "offline_demo"

    t_retrieve = time.perf_counter() - t0
    df_year = attach_tariff_forecasts(df_raw, rh_conf, opt_conf)

    t_solve_start = time.perf_counter()
    study_out = await asyncio.to_thread(
        run_study_on_prepared_dataframe,
        df_year,
        study_cfg,
        rh_conf,
        opt_conf,
        plt_conf,
        emhass_conf,
        logger,
        source_used,
    )
    t_solve = time.perf_counter() - t_solve_start
    total_elapsed = time.perf_counter() - t0

    try:
        last_run.record(
            data_dir,
            action="battery-techno-economic",
            stage_times={
                "history_prep": round(t_retrieve, 4),
                "optim_solve": round(t_solve, 4),
            },
            optim_status="Optimal",
            infeasible=False,
            duration_total_seconds=total_elapsed,
            schema_version="1.1",
        )
    except Exception:
        pass

    return study_out


def _format_marginal_takeaway(
    best_sc: BatteryScenario,
    marginal_rows: list[dict[str, Any]],
    l_yr: int,
    cur: str,
) -> str:
    best_mode_margs = [m for m in marginal_rows if m.get("mode") == best_sc.mode]
    if not best_mode_margs:
        return ""
    top_m = best_mode_margs[-1]
    m_npv = float(top_m["npv_15_eur"])
    m_lbl_esc = html.escape(str(top_m["label"]))
    pay_esc = html.escape(fmt_yr(top_m["nominal_payback_yr"]))
    if m_npv >= 0.0:
        return (
            f" Stepping up ({m_lbl_esc}) is also NPV-positive "
            f"(<strong>{m_npv:+,.0f} {cur}</strong>, marginal payback <strong>{pay_esc}</strong>)."
        )
    return (
        f" Stepping up ({m_lbl_esc}) shows diminishing marginal returns "
        f"({l_yr}y marginal NPV <strong>{m_npv:+,.0f} {cur}</strong>, payback <strong>{pay_esc}</strong>)."
    )


def _format_arbitrage_takeaway(
    best_sc: BatteryScenario,
    pv_by_cand: dict[str, BatteryScenario],
    arb_by_cand: dict[str, BatteryScenario],
    metrics: dict[str, dict[str, Any]],
    roi: dict[str, dict[str, Any]],
    l_yr: int,
    cur: str,
) -> str:
    if best_sc.candidate_key not in pv_by_cand or best_sc.candidate_key not in arb_by_cand:
        return ""
    pv_sc = pv_by_cand[best_sc.candidate_key]
    arb_sc = arb_by_cand[best_sc.candidate_key]
    arb_gain = float(roi[arb_sc.key]["year1_savings_eur"]) - float(
        roi[pv_sc.key]["year1_savings_eur"]
    )
    arb_npv_delta = float(roi[arb_sc.key]["npv_15_eur"]) - float(roi[pv_sc.key]["npv_15_eur"])
    extra_cyc = float(metrics[arb_sc.key]["efc_nominal"]) - float(metrics[pv_sc.key]["efc_nominal"])
    meaningful_gain = max(15.0, 0.01 * best_sc.capex_eur)
    if arb_npv_delta >= meaningful_gain and arb_gain >= meaningful_gain * 0.5:
        return (
            f" TOU grid arbitrage improves savings by <strong>{arb_gain:+,.1f} {cur}/yr</strong> "
            f"({arb_npv_delta:+,.0f} {cur} {l_yr}y NPV vs PV-Only, {extra_cyc:+.0f} cycles/yr) — "
            "enable grid charging (<code>set_nocharge_from_grid: false</code>)."
        )
    if extra_cyc > 20.0 and arb_gain < meaningful_gain:
        return (
            f" TOU grid arbitrage adds +{extra_cyc:.0f} extra cycles/yr for only "
            f"{arb_gain:+,.1f} {cur}/yr — prefer PV-Only (<code>set_nocharge_from_grid: true</code>)."
        )
    return ""


def build_sizing_takeaway_html(
    scenarios: list[BatteryScenario],
    metrics: dict[str, dict[str, Any]],
    roi: dict[str, dict[str, Any]],
    marginal_rows: list[dict[str, Any]],
    fin: FinancialAssumptions,
) -> str:
    """Build a dynamic executive sizing takeaway ranking all evaluated scenarios (PV-Only & Arbitrage)."""
    batt_scs = [s for s in scenarios if s.use_battery]
    if not batt_scs:
        return ""

    cur = html.escape(fin.currency)
    l_yr = fin.horizon_lifetime_years
    disc_pct = fin.discount_rate * 100.0
    pv_by_cand = {s.candidate_key: s for s in batt_scs if s.mode == "pv_only"}
    arb_by_cand = {s.candidate_key: s for s in batt_scs if s.mode == "arbitrage"}

    best_sc = max(batt_scs, key=lambda s: float(roi[s.key]["npv_15_eur"]))
    r_best = roi[best_sc.key]
    best_npv = float(r_best["npv_15_eur"])
    be_capex = max(0.0, best_sc.capex_eur + best_npv)
    best_lbl_esc = html.escape(best_sc.label)
    pay_esc = html.escape(fmt_yr(r_best["nominal_payback_yr"]))
    irr_esc = html.escape(fmt_pct(r_best["irr_15_pct"]))

    if best_npv >= 0.0:
        verdict = (
            f"Best {l_yr}-year NPV scenario is <strong>{best_lbl_esc}</strong> "
            f"(<strong>{best_npv:+,.0f} {cur}</strong> NPV at {disc_pct:.1f}% discount rate, "
            f"escalated payback <strong>{pay_esc}</strong>, "
            f"{l_yr}y IRR <strong>{irr_esc}</strong>, "
            f"NPV=0 break-even CAPEX ≈ <strong>{be_capex:,.0f} {cur}</strong>)."
        )
    else:
        verdict = (
            f"At current CAPEX and a {disc_pct:.1f}% discount rate, no scenario reaches positive {l_yr}-year NPV — "
            f"closest is <strong>{best_lbl_esc}</strong> "
            f"({l_yr}y NPV <strong>{best_npv:+,.0f} {cur}</strong>, "
            f"escalated payback <strong>{pay_esc}</strong>, "
            f"{l_yr}y IRR <strong>{irr_esc}</strong>; "
            f"target CAPEX ≤ <strong>{be_capex:,.0f} {cur}</strong> to break even in NPV terms)."
        )

    marg_tip = _format_marginal_takeaway(best_sc, marginal_rows, l_yr, cur)
    arb_tip = _format_arbitrage_takeaway(best_sc, pv_by_cand, arb_by_cand, metrics, roi, l_yr, cur)
    return (
        f'<p class="muted-hint"><strong>Sizing takeaway:</strong> {verdict}{marg_tip}{arb_tip}</p>'
    )


def get_injection_dict_battery_roi(study_out: dict[str, Any]) -> dict[str, str]:
    """Build WebUI `injection_dict` HTML cards, responsive Plotly charts, and styled tables."""
    fin: FinancialAssumptions = study_out["fin"]
    cur = html.escape(fin.currency)
    l_yr = fin.horizon_lifetime_years
    metrics = study_out["metrics"]
    roi = study_out["roi"]
    scenarios: list[BatteryScenario] = study_out["scenarios"]
    marginal_rows: list[dict[str, Any]] = study_out["marginal_roi"]
    tables: dict[str, pd.DataFrame] = study_out["tables"]
    figs: dict[str, go.Figure] = study_out["figures"]
    df_year: pd.DataFrame = study_out["df_year"]

    source_map = {
        "influxdb": "InfluxDB v1 History",
        "victoriametrics": "VictoriaMetrics History",
        "websocket": "Home Assistant Long-Term Statistics (WebSocket)",
        "hass": "Home Assistant Recorder History",
        "cached_history": "Cached Historical Dataset",
        "offline_demo": "Offline Synthetic Benchmark (no live HA/DB history connected)",
    }
    raw_src = str(study_out.get("data_source", "offline_demo"))
    source_label = html.escape(source_map.get(raw_src, raw_src))

    m_base = metrics["no_battery"]
    primaries = primary_candidate_scenarios(scenarios)

    start_str = html.escape(df_year.index[0].strftime("%Y-%m-%d"))
    end_str = html.escape(df_year.index[-1].strftime("%Y-%m-%d"))

    badges = [
        f'<span class="method-badge method-load">Source: <strong>{source_label}</strong> ({start_str} → {end_str}, {m_base["simulated_days"]:.0f}d)</span>',
        f'<span class="method-badge method-costfun">Baseline Bill: <strong>{m_base["net_bill_eur"]:,.0f} {cur}/yr</strong> (Autarky {m_base["autarky_pct"]:.1f}%)</span>',
    ]

    for sc in primaries:
        r_sc = roi[sc.key]
        badges.append(
            f'<span class="method-badge method-pv">{html.escape(sc.candidate_name)}: '
            f"<strong>{r_sc['year1_savings_eur']:+.0f} {cur}/yr</strong> "
            f"({html.escape(fmt_yr(r_sc['nominal_payback_yr']))}, {l_yr}y NPV {r_sc['npv_15_eur']:+.0f} {cur})</span>"
        )

    for r_m in [m for m in marginal_rows if m.get("mode") == "pv_only"]:
        badges.append(
            f'<span class="method-badge method-bias">{html.escape(r_m["label"])}: '
            f"<strong>{r_m['year1_savings_eur']:+.0f} {cur}/yr</strong> ({html.escape(fmt_yr(r_m['nominal_payback_yr']))})</span>"
        )

    rec_note = build_sizing_takeaway_html(scenarios, metrics, roi, marginal_rows, fin)

    demo_warning = (
        '<p class="muted-hint"><strong>Note:</strong> Showing offline synthetic 5 kWp household benchmark. '
        "Enable InfluxDB, VictoriaMetrics, or Home Assistant WebSocket statistics in Configuration for your real meter history.</p>"
        if raw_src == "offline_demo"
        else ""
    )

    glossary_items = [
        (
            "Autarky",
            "Self-Sufficiency: % of home load covered by your own solar + solar-charged battery.",
        ),
        (
            "Self-Cons",
            "PV Self-Consumption: % of solar generation kept on-site instead of exported.",
        ),
        (
            "EFC",
            "Equivalent Full Cycles/yr: yearly discharged energy divided by battery capacity.",
        ),
        (
            "NPV",
            "Net Present Value: total profit in today's money after subtracting CAPEX and discounting future savings (NPV > 0 beats your Discount Rate).",
        ),
        (
            "IRR",
            "Internal Rate of Return: effective annualized % return on the battery investment.",
        ),
        (
            "LCOS",
            "Levelized Cost of Storage: battery CAPEX per discounted kWh delivered over its lifetime.",
        ),
        (
            "Marginal Row",
            "Tests whether upgrading to the next larger battery size pays for its own extra cost (ΔSavings vs ΔCAPEX).",
        ),
    ]
    glossary_chips = "".join(
        f'<span class="glossary-chip">{html.escape(term)} '
        f'<button type="button" class="info-tip info-tip-down" '
        f'aria-label="{html.escape(desc, quote=True)}" data-tip="{html.escape(desc, quote=True)}">i</button></span>'
        for term, desc in glossary_items
    )
    glossary_bar = (
        '<div class="roi-glossary-row">'
        '<span class="roi-glossary-label">Metrics guide (hover <strong>i</strong> here or on table headers):</span>'
        f"{glossary_chips}"
        "</div>"
    )

    summary_banner = (
        '<div class="analytics-explainer-card">'
        f"<h4>{html.escape(str(study_out['study_config'].get('study_title', 'Battery Sizing & ROI Summary')))}</h4>"
        f'<div class="plot-method-badges">{"".join(badges)}</div>'
        f"{rec_note}{demo_warning}{glossary_bar}"
        "</div>"
    )

    return {
        "title": "<h2>Home Battery Sizing &amp; Techno-Economic ROI Analysis</h2>",
        "subsubtitle0": summary_banner,
        "figure_0": _fig_to_html(figs["fig1_cashflow_payback"], include_plotlyjs=True),
        "figure_roi_monthly": _fig_to_html(
            figs["fig2_monthly_seasonality"], include_plotlyjs=False
        ),
        "figure_roi_dispatch": _fig_to_html(figs["fig6_seasonal_dispatch"], include_plotlyjs=False),
        "figure_roi_energy": _fig_to_html(figs["fig3_energy_allocation"], include_plotlyjs=False),
        "figure_roi_autarky": _fig_to_html(
            figs["fig4_autarky_self_consumption"], include_plotlyjs=False
        ),
        "figure_roi_soc_heatmap": _fig_to_html(
            figs["fig5_soc_carpet_heatmaps"], include_plotlyjs=False
        ),
        "figure_roi_duration": _fig_to_html(
            figs["fig7_duration_and_cycles"], include_plotlyjs=False
        ),
        "figure_roi_sensitivity": _fig_to_html(
            figs["fig8_roi_sensitivity_grid"], include_plotlyjs=False
        ),
        "subsubtitle1": "<h4>Table 1 — Annual Energy Balance &amp; Battery Utilization KPIs</h4>",
        "table1": render_table_with_header_tooltips(tables["table1_energy_kpis"]),
        "subsubtitle2": "<h4>Table 2 — Financial Breakdown, Payback, NPV, IRR &amp; Marginal Step-Up ROI</h4>",
        "table2": render_table_with_header_tooltips(tables["table2_financial_roi"]),
        "subsubtitle3": "<h4>Table 3 — Monthly Seasonality Breakdown (Jan–Dec)</h4>",
        "table3": render_table_with_header_tooltips(tables["table3_monthly_breakdown"]),
        "subsubtitle4": "<h4>Table 4 — Sensitivity Analysis Matrix</h4>",
        "table4": render_table_with_header_tooltips(tables["table4_sensitivity"]),
    }
