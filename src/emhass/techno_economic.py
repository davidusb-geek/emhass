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
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import brentq

from emhass import last_run, state_files
from emhass.forecast import Forecast
from emhass.optimization import Optimization
from emhass.retrieve_hass import RetrieveHass
from emhass.utils import (
    RuntimeParamError,
    _fig_to_html,
    _parse_json_dict,
    get_days_list,
    get_yaml_parse,
)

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
        "Year-1 ROI",
        "First-Year Simple Return: Year-1 electricity bill savings divided by the battery purchase cost (CAPEX).",
    ),
    (
        "Static Payback",
        "Simple Payback: CAPEX divided by Year-1 bill savings, ignoring future electricity inflation or battery capacity fade.",
    ),
    (
        "Escalated Payback",
        "Realistic Nominal Payback: Years until cumulative bill savings recover CAPEX, factoring in annual tariff inflation and battery fade.",
    ),
    (
        "Disc. Payback",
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


def render_table_with_header_tooltips(
    df: pd.DataFrame,
    table_class: str = "mystyle",
) -> str:
    """Render a DataFrame to escaped HTML and attach plain-language `i` hover tooltips to matching headers."""
    raw_html = df.to_html(classes=table_class, index=False, escape=True, border=0)
    for col in df.columns:
        col_str = str(col)
        matched_tip: str | None = None
        for prefix, tip in HEADER_TOOLTIP_PREFIXES:
            if col_str.startswith(prefix) or f" {prefix}" in col_str:
                matched_tip = tip
                break
        if matched_tip:
            escaped_col = html.escape(col_str)
            escaped_tip = html.escape(matched_tip, quote=True)
            target_th = f"<th>{escaped_col}</th>"
            replacement_th = (
                f'<th><span class="th-with-tip">{escaped_col}'
                f'<span class="info-tip info-tip-down" tabindex="0" role="note" '
                f'aria-label="{escaped_tip}" data-tip="{escaped_tip}">i</span></span></th>'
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


def validate_and_build_webui_study_config(rt: dict[str, Any]) -> dict[str, Any]:
    """
    Validate an untrusted HTTP runtimeparams dictionary for `action/battery-techno-economic`
    and map it onto a clean `study_cfg` without accepting any filesystem paths or DB hosts.
    """
    if not isinstance(rt, dict):
        raise RuntimeParamError("runtimeparams must be a JSON object")

    disallowed_web_keys = {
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
    bad = [k for k in sorted(disallowed_web_keys) if k in rt]
    if bad:
        raise RuntimeParamError(
            f"Connection and filesystem settings cannot be overridden at runtime ({', '.join(bad)})"
        )

    cfg = copy.deepcopy(DEFAULT_STUDY_CONFIG)
    cfg["study_title"] = "Home Battery Sizing & Techno-Economic ROI Analysis"
    cfg["study_subtitle"] = "EMHASS Historical Chained-LP Simulation & Lifecycle DCF"
    cfg["data_source"]["backend"] = "auto"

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

    if "historic_days" in rt and rt["historic_days"] is not None:
        days = int(
            _require_finite_number(
                rt["historic_days"], "historic_days", low=7, high=MAX_WEB_HISTORIC_DAYS
            )
        )
        cfg["data_source"]["historic_days"] = days

    if "use_cached_history" in rt and rt["use_cached_history"] is not None:
        cfg["data_source"]["use_cached_history"] = _require_bool(
            rt["use_cached_history"], "use_cached_history"
        )

    sys_ov = cfg["system_overrides"]
    if "pv_sell_price" in rt and rt["pv_sell_price"] is not None:
        sys_ov["photovoltaic_production_sell_price"] = _require_finite_number(
            rt["pv_sell_price"], "pv_sell_price", low=-1.0, high=5.0
        )
    if "load_peak_hours_cost" in rt and rt["load_peak_hours_cost"] is not None:
        sys_ov["load_peak_hours_cost"] = _require_finite_number(
            rt["load_peak_hours_cost"], "load_peak_hours_cost", low=-1.0, high=10.0
        )
    if "load_offpeak_hours_cost" in rt and rt["load_offpeak_hours_cost"] is not None:
        sys_ov["load_offpeak_hours_cost"] = _require_finite_number(
            rt["load_offpeak_hours_cost"], "load_offpeak_hours_cost", low=-1.0, high=10.0
        )
    if "compare_grid_arbitrage" in rt and rt["compare_grid_arbitrage"] is not None:
        sys_ov["compare_grid_arbitrage"] = _require_bool(
            rt["compare_grid_arbitrage"], "compare_grid_arbitrage"
        )
    if "include_deferrable_loads" in rt and rt["include_deferrable_loads"] is not None:
        sys_ov["include_deferrable_loads"] = _require_bool(
            rt["include_deferrable_loads"], "include_deferrable_loads"
        )
    if "inverter_is_hybrid" in rt and rt["inverter_is_hybrid"] is not None:
        sys_ov["inverter_is_hybrid"] = _require_bool(rt["inverter_is_hybrid"], "inverter_is_hybrid")
    if "lookahead_days" in rt and rt["lookahead_days"] is not None:
        sys_ov["lookahead_days"] = int(
            _require_finite_number(rt["lookahead_days"], "lookahead_days", low=1, high=3)
        )

    fin = cfg["financial"]
    if "elec_inflation_rate" in rt and rt["elec_inflation_rate"] is not None:
        fin["elec_inflation_rate"] = _require_finite_number(
            rt["elec_inflation_rate"], "elec_inflation_rate", low=-0.20, high=0.30
        )
    if "discount_rate" in rt and rt["discount_rate"] is not None:
        fin["discount_rate"] = _require_finite_number(
            rt["discount_rate"], "discount_rate", low=0.0, high=0.30
        )
    if "annual_degradation_rate" in rt and rt["annual_degradation_rate"] is not None:
        fin["annual_degradation_rate"] = _require_finite_number(
            rt["annual_degradation_rate"], "annual_degradation_rate", low=0.0, high=0.20
        )
    if "horizon_warranty_years" in rt and rt["horizon_warranty_years"] is not None:
        fin["horizon_warranty_years"] = int(
            _require_finite_number(
                rt["horizon_warranty_years"], "horizon_warranty_years", low=1, high=25
            )
        )
    if "horizon_lifetime_years" in rt and rt["horizon_lifetime_years"] is not None:
        fin["horizon_lifetime_years"] = int(
            _require_finite_number(
                rt["horizon_lifetime_years"], "horizon_lifetime_years", low=2, high=30
            )
        )

    if "shared_circuit_power_w" in rt:
        if rt["shared_circuit_power_w"] is None or rt["shared_circuit_power_w"] == 0:
            cfg["sensitivity"]["shared_circuit_power_w"] = None
        else:
            cfg["sensitivity"]["shared_circuit_power_w"] = _require_finite_number(
                rt["shared_circuit_power_w"], "shared_circuit_power_w", low=100.0, high=25000.0
            )

    if "batteries" in rt and rt["batteries"] is not None:
        raw_batts = rt["batteries"]
        if not isinstance(raw_batts, list) or not (
            1 <= len(raw_batts) <= MAX_WEB_BATTERY_CANDIDATES
        ):
            raise RuntimeParamError(
                f"batteries must be a list of 1 to {MAX_WEB_BATTERY_CANDIDATES} candidate objects"
            )
        cleaned_batts: list[dict[str, Any]] = []
        seen_keys: set[str] = set()
        for idx, item in enumerate(raw_batts):
            if not isinstance(item, dict):
                raise RuntimeParamError(f"batteries[{idx}] must be an object")
            name = str(item.get("name") or f"Battery {idx + 1}").strip()[:60]
            if not name:
                name = f"Battery {idx + 1}"
            base_key = (
                "".join(ch.lower() if ch.isalnum() else "_" for ch in name).strip("_")
                or f"batt_{idx + 1}"
            )
            cand_key = base_key if base_key not in seen_keys else f"{base_key}_{idx + 1}"
            seen_keys.add(cand_key)

            cap_wh = _require_finite_number(
                item.get("nominal_capacity_wh"),
                f"batteries[{idx}].nominal_capacity_wh",
                low=100.0,
                high=500000.0,
            )
            capex = _require_finite_number(
                item.get("capex"),
                f"batteries[{idx}].capex",
                low=1.0,
                high=500000.0,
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
                item.get("soc_min", 0.10),
                f"batteries[{idx}].soc_min",
                low=0.0,
                high=0.95,
            )
            s_max = _require_finite_number(
                item.get("soc_max", 1.00),
                f"batteries[{idx}].soc_max",
                low=0.05,
                high=1.0,
            )
            if s_max <= s_min + 0.02:
                raise RuntimeParamError(
                    f"batteries[{idx}].soc_max must exceed soc_min by at least 0.02"
                )
            rte = _require_finite_number(
                item.get("ac_rte", 0.75),
                f"batteries[{idx}].ac_rte",
                low=0.25,
                high=1.0,
            )
            w_yr = int(
                _require_finite_number(
                    item.get("warranty_years", fin["horizon_warranty_years"]),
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
            no_chg = item.get("nocharge_from_grid", True)
            no_chg = _require_bool(no_chg, f"batteries[{idx}].nocharge_from_grid")

            cleaned_batts.append(
                {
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
            )
        cfg["batteries"] = cleaned_batts

    return cfg


def build_scenarios_from_config(study_cfg: dict[str, Any]) -> list[BatteryScenario]:
    """Expand `study_cfg['batteries']` into baseline + PV-Only (+ optional Arbitrage) scenarios."""
    sys_ov = study_cfg.get("system_overrides", {})
    default_hybrid = bool(sys_ov.get("inverter_is_hybrid", False))
    compare_arb = bool(sys_ov.get("compare_grid_arbitrage", True))

    scenarios: list[BatteryScenario] = [
        BatteryScenario(
            key="no_battery",
            candidate_key="no_battery",
            candidate_name="No Battery",
            label="No Battery (Baseline)",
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

    for idx, b in enumerate(study_cfg["batteries"]):
        cand_key = str(b.get("key") or f"battery_{idx + 1}")
        cand_name = str(b.get("name") or cand_key)
        c_pv, c_arb = CANDIDATE_COLOR_PAIRS[idx % len(CANDIDATE_COLOR_PAIRS)]
        is_hyb = (
            default_hybrid if b.get("inverter_is_hybrid") is None else bool(b["inverter_is_hybrid"])
        )
        capex = float(b["capex"])
        cap_wh = float(b["nominal_capacity_wh"])
        p_chg = float(b.get("charge_power_max_w", 2500.0))
        p_dis = float(b.get("discharge_power_max_w", p_chg))
        s_min = float(b.get("soc_min", 0.10))
        s_max = float(b.get("soc_max", 1.00))
        rte = float(b.get("ac_rte", 0.75))
        w_yr = int(b.get("warranty_years", 10))
        r_cyc = int(b.get("rated_cycles", 10000))

        if compare_arb:
            scenarios.append(
                BatteryScenario(
                    key=f"{cand_key}_pv_only",
                    candidate_key=cand_key,
                    candidate_name=cand_name,
                    label=f"{cand_name} (PV-Only)",
                    mode="pv_only",
                    color=c_pv,
                    use_battery=True,
                    capex_eur=capex,
                    nominal_capacity_wh=cap_wh,
                    charge_power_max_w=p_chg,
                    discharge_power_max_w=p_dis,
                    soc_min=s_min,
                    soc_max=s_max,
                    ac_rte=rte,
                    nocharge_from_grid=True,
                    inverter_is_hybrid=is_hyb,
                    warranty_years=w_yr,
                    rated_cycles=r_cyc,
                )
            )
            scenarios.append(
                BatteryScenario(
                    key=f"{cand_key}_arbitrage",
                    candidate_key=cand_key,
                    candidate_name=cand_name,
                    label=f"{cand_name} (PV + Grid Arbitrage)",
                    mode="arbitrage",
                    color=c_arb,
                    use_battery=True,
                    capex_eur=capex,
                    nominal_capacity_wh=cap_wh,
                    charge_power_max_w=p_chg,
                    discharge_power_max_w=p_dis,
                    soc_min=s_min,
                    soc_max=s_max,
                    ac_rte=rte,
                    nocharge_from_grid=False,
                    inverter_is_hybrid=is_hyb,
                    warranty_years=w_yr,
                    rated_cycles=r_cyc,
                )
            )
        else:
            no_chg_grid = bool(b.get("nocharge_from_grid", True))
            mode_tag = "pv_only" if no_chg_grid else "arbitrage"
            suffix_lbl = "PV-Only" if no_chg_grid else "PV + Grid Arbitrage"
            scenarios.append(
                BatteryScenario(
                    key=f"{cand_key}_{mode_tag}",
                    candidate_key=cand_key,
                    candidate_name=cand_name,
                    label=f"{cand_name} ({suffix_lbl})",
                    mode=mode_tag,
                    color=c_pv,
                    use_battery=True,
                    capex_eur=capex,
                    nominal_capacity_wh=cap_wh,
                    charge_power_max_w=p_chg,
                    discharge_power_max_w=p_dis,
                    soc_min=s_min,
                    soc_max=s_max,
                    ac_rte=rte,
                    nocharge_from_grid=no_chg_grid,
                    inverter_is_hybrid=is_hyb,
                    warranty_years=w_yr,
                    rated_cycles=r_cyc,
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

    var_pv = retrieve_hass_conf["sensor_power_photovoltaics"]
    var_load_pos = retrieve_hass_conf["sensor_power_load_no_var_loads"] + "_positive"
    return pd.DataFrame({var_pv: pv_w, var_load_pos: load_w}, index=idx)


def attach_tariff_forecasts(
    df: pd.DataFrame,
    retrieve_hass_conf: dict[str, Any],
    optim_conf: dict[str, Any],
    plant_conf: dict[str, Any],
    params: Any,
    emhass_conf: dict[str, pathlib.Path],
    logger: logging.Logger,
) -> pd.DataFrame:
    """Clean PV/Load columns and attach `unit_load_cost` and `unit_prod_price` columns."""
    var_pv = retrieve_hass_conf["sensor_power_photovoltaics"]
    var_load_pos = retrieve_hass_conf["sensor_power_load_no_var_loads"] + "_positive"

    missing_cols = [c for c in (var_pv, var_load_pos) if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Prepared DataFrame is missing required columns: {missing_cols}")

    out = df.copy()
    out[var_pv] = pd.to_numeric(out[var_pv], errors="coerce").fillna(0.0).clip(lower=0.0)
    out[var_load_pos] = (
        pd.to_numeric(out[var_load_pos], errors="coerce").fillna(0.0).clip(lower=0.0)
    )

    # Ensure WebUI CSV-configured instances fall back cleanly to hp_hc_periods / constant across multi-month spans
    tariff_optim = copy.deepcopy(optim_conf)
    if tariff_optim.get("load_cost_forecast_method") not in ("hp_hc_periods", "constant"):
        tariff_optim["load_cost_forecast_method"] = "hp_hc_periods"
    if tariff_optim.get("production_price_forecast_method") != "constant":
        tariff_optim["production_price_forecast_method"] = "constant"

    fcst = Forecast(
        retrieve_hass_conf,
        tariff_optim,
        plant_conf,
        params,
        emhass_conf,
        logger,
        get_data_from_file=True,
    )
    out = fcst.get_load_cost_forecast(out)
    out = fcst.get_prod_price_forecast(out)
    return out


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
    dt_hours = freq.total_seconds() / 3600.0
    steps_per_day = int(round(24.0 / dt_hours))
    lookahead_steps = steps_per_day * max(1, int(lookahead_days))

    var_pv = retrieve_hass_conf["sensor_power_photovoltaics"]
    var_load_pos = retrieve_hass_conf["sensor_power_load_no_var_loads"] + "_positive"

    optim_conf = copy.deepcopy(base_optim_conf)
    plant_conf = copy.deepcopy(base_plant_conf)

    optim_conf["set_use_battery"] = scenario.use_battery
    optim_conf["delta_forecast_daily"] = pd.Timedelta(days=max(1, int(lookahead_days)))
    plant_conf["inverter_is_hybrid"] = scenario.inverter_is_hybrid

    num_def = int(optim_conf.get("number_of_deferrable_loads", 0))
    def_end_override = [steps_per_day] * num_def if num_def > 0 else None

    one_way_eff = math.sqrt(scenario.ac_rte)
    if scenario.use_battery:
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

    # Use a silent child logger inside the 365-day solver loop so concurrent WebUI logs stay clean
    silent_logger = logging.getLogger(f"{getattr(logger, 'name', 'emhass')}.roi_solver")
    silent_logger.setLevel(logging.ERROR)
    silent_logger.propagate = False
    if not silent_logger.handlers:
        silent_logger.addHandler(logging.NullHandler())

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

        data_window = df_year.iloc[start_idx:end_lookahead]
        pv_w = p_pv_all[start_idx:end_lookahead]
        load_w = p_load_all[start_idx:end_lookahead]
        cost_w = cost_all[start_idx:end_lookahead]
        price_w = price_all[start_idx:end_lookahead]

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

        if scenario.use_battery:
            res_window = active_opt.perform_optimization(
                data_window,
                pv_w,
                load_w,
                cost_w,
                price_w,
                soc_init=current_soc,
                soc_final=scenario.soc_min,
                def_end_timestep=active_def_end,
            )
        else:
            res_window = active_opt.perform_optimization(
                data_window,
                pv_w,
                load_w,
                cost_w,
                price_w,
                def_end_timestep=active_def_end,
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
        soc_start = scenario.soc_min
        soc_end = float(res["SOC_opt"].iloc[-1])
        delta_stored_dc_kwh = (soc_end - soc_start) * cap_kwh * annual_scale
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
    if cashflows[0] >= 0 or np.sum(cashflows[1:]) <= 0:
        return None
    years = np.arange(len(cashflows), dtype=float)

    def npv_at_rate(r: float) -> float:
        return float(np.sum(cashflows / ((1.0 + r) ** years)))

    try:
        if npv_at_rate(-0.50) * npv_at_rate(2.00) > 0:
            if npv_at_rate(-0.90) * npv_at_rate(2.00) > 0:
                return None
            root = brentq(npv_at_rate, -0.90, 2.00, xtol=1e-6)
        else:
            root = brentq(npv_at_rate, -0.50, 2.00, xtol=1e-6)
        return 100.0 * float(root)
    except (ValueError, RuntimeError):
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
        fin.horizon_plot_years, fin.horizon_lifetime_years, fin.horizon_warranty_years, 30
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


def compute_monthly_breakdown(
    scenarios: list[BatteryScenario],
    results_by_key: dict[str, pd.DataFrame],
    dt_hours: float,
    currency: str = "€",
) -> pd.DataFrame:
    """Aggregate monthly energy, bill, savings, autarky, and cycle metrics dynamically across scenarios."""
    w_to_kwh = dt_hours / 1000.0

    def _monthly_series(res: pd.DataFrame, sc: BatteryScenario) -> pd.DataFrame:
        p_pv = res["P_PV"]
        p_load = pd.Series(_total_load_array(res), index=res.index)
        p_imp = res["P_grid_pos"]
        p_exp = -res["P_grid_neg"]
        p_dis = res["P_batt"].clip(lower=0.0)
        p_chg = (-res["P_batt"]).clip(lower=0.0)
        p_pv_dir = np.minimum(p_pv, p_load)
        p_chg_pv = np.minimum(p_chg, (p_pv - p_load).clip(lower=0.0))

        bill_step = (p_imp * res["unit_load_cost"] - p_exp * res["unit_prod_price"]) * w_to_kwh
        tmp = pd.DataFrame(
            {
                "pv_kwh": p_pv * w_to_kwh,
                "load_kwh": p_load * w_to_kwh,
                "export_kwh": p_exp * w_to_kwh,
                "dis_kwh": p_dis * w_to_kwh,
                "chg_kwh": p_chg * w_to_kwh,
                "pv_dir_kwh": p_pv_dir * w_to_kwh,
                "chg_pv_kwh": p_chg_pv * w_to_kwh,
                "bill_eur": bill_step,
            },
            index=res.index,
        )
        grp = tmp.groupby(tmp.index.month).sum()
        pv_share = (grp["chg_pv_kwh"] / grp["chg_kwh"].replace(0, np.nan)).fillna(0.0)
        grp["autarky_pct"] = (
            100.0
            * np.minimum(grp["load_kwh"], grp["pv_dir_kwh"] + grp["dis_kwh"] * pv_share)
            / grp["load_kwh"].replace(0, np.nan)
        ).fillna(0.0)
        grp["self_cons_pct"] = (
            100.0 * (grp["pv_kwh"] - grp["export_kwh"]) / grp["pv_kwh"].replace(0, np.nan)
        ).fillna(0.0)
        cap_kwh = sc.nominal_capacity_wh / 1000.0
        one_way = math.sqrt(sc.ac_rte) if sc.ac_rte > 0 else 1.0
        grp["efc"] = (grp["dis_kwh"] / one_way / cap_kwh) if cap_kwh > 0 else 0.0
        return grp

    monthly_by_key = {sc.key: _monthly_series(results_by_key[sc.key], sc) for sc in scenarios}
    m_base = monthly_by_key["no_battery"]
    primaries = primary_candidate_scenarios(scenarios)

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
    rows = []
    for m in m_base.index:
        row: dict[str, Any] = {
            "Month": month_names[int(m) - 1],
            "month_num": int(m),
            "PV (kWh)": m_base.loc[m, "pv_kwh"],
            "Load (kWh)": m_base.loc[m, "load_kwh"],
            "Autarky Base (%)": m_base.loc[m, "autarky_pct"],
        }
        for sc in primaries:
            row[f"Autarky {sc.candidate_name} (%)"] = monthly_by_key[sc.key].loc[m, "autarky_pct"]
        row["SelfCons Base (%)"] = m_base.loc[m, "self_cons_pct"]
        for sc in primaries:
            row[f"SelfCons {sc.candidate_name} (%)"] = monthly_by_key[sc.key].loc[
                m, "self_cons_pct"
            ]
        for sc in scenarios:
            if sc.use_battery:
                short_mode = "PV" if sc.mode == "pv_only" else "Arb"
                row[f"Cycles {sc.candidate_name} ({short_mode})"] = monthly_by_key[sc.key].loc[
                    m, "efc"
                ]
        row[f"Bill Base ({currency})"] = m_base.loc[m, "bill_eur"]
        for sc in scenarios:
            if sc.use_battery:
                short_mode = "PV" if sc.mode == "pv_only" else "Arb"
                row[f"Bill {sc.candidate_name} {short_mode} ({currency})"] = monthly_by_key[
                    sc.key
                ].loc[m, "bill_eur"]
        for sc in scenarios:
            if sc.use_battery:
                short_mode = "PV" if sc.mode == "pv_only" else "Arb"
                b_val = monthly_by_key[sc.key].loc[m, "bill_eur"]
                row[f"Savings {sc.candidate_name} {short_mode} ({currency})"] = (
                    m_base.loc[m, "bill_eur"] - b_val
                )
        rows.append(row)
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
    offpeak_threshold = float(np.min(cost)) + 1e-5
    is_hp = cost > offpeak_threshold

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
            need_w = -diff
            avail_wh = stored_wh - min_wh
            if not is_hp[t] and avail_wh > 0.0:
                end_look = min(n, t + 24)
                upcoming_hp_wh = float(np.sum(hp_net_def_wh[t + 1 : end_look])) / eff_one
                upcoming_pv_wh = float(np.sum(pv_surplus_wh[t + 1 : end_look]))
                reserve_wh = max(0.0, upcoming_hp_wh - upcoming_pv_wh)
                avail_wh = max(0.0, avail_wh - reserve_wh)
            max_deliver_ac_w = min(power_max_w, need_w, avail_wh * eff_one / dt_h)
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
) -> tuple[float, float]:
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

    dcf_cases: list[tuple[str, FinancialAssumptions]] = [
        (
            f"Base Case (+{fin.elec_inflation_rate * 100:.0f}%/yr elec, {fin.pv_sell_price_eur_kwh * 100:.0f} c{cur} export)",
            fin,
        ),
        (
            "Flat Electricity Prices (0%/yr inflation)",
            FinancialAssumptions(
                currency=cur,
                pv_sell_price_eur_kwh=fin.pv_sell_price_eur_kwh,
                elec_inflation_rate=0.0,
                discount_rate=fin.discount_rate,
                annual_degradation_rate=fin.annual_degradation_rate,
                horizon_warranty_years=fin.horizon_warranty_years,
                horizon_lifetime_years=fin.horizon_lifetime_years,
                horizon_plot_years=fin.horizon_plot_years,
            ),
        ),
        (
            "High Electricity Inflation (+4%/yr)",
            FinancialAssumptions(
                currency=cur,
                pv_sell_price_eur_kwh=fin.pv_sell_price_eur_kwh,
                elec_inflation_rate=0.04,
                discount_rate=fin.discount_rate,
                annual_degradation_rate=fin.annual_degradation_rate,
                horizon_warranty_years=fin.horizon_warranty_years,
                horizon_lifetime_years=fin.horizon_lifetime_years,
                horizon_plot_years=fin.horizon_plot_years,
            ),
        ),
        (
            "High Electricity Inflation (+6%/yr)",
            FinancialAssumptions(
                currency=cur,
                pv_sell_price_eur_kwh=fin.pv_sell_price_eur_kwh,
                elec_inflation_rate=0.06,
                discount_rate=fin.discount_rate,
                annual_degradation_rate=fin.annual_degradation_rate,
                horizon_warranty_years=fin.horizon_warranty_years,
                horizon_lifetime_years=fin.horizon_lifetime_years,
                horizon_plot_years=fin.horizon_plot_years,
            ),
        ),
    ]

    rows: list[dict[str, Any]] = []
    for case_name, f_assump in dcf_cases:
        row: dict[str, Any] = {"Sensitivity Case": case_name}
        for sc in primaries:
            m = metrics_by_key[sc.key]
            sav = base_bill - m["net_bill_eur"]
            r = compute_roi_projection(
                sc.capex_eur, sav, m["batt_dis_kwh"], m["efc_nominal"], sc.rated_cycles, f_assump
            )
            row[f"{sc.candidate_name} Sav ({cur}/yr)"] = sav
            row[f"{sc.candidate_name} Payback (yr)"] = r["nominal_payback_yr"]
            row[f"{sc.candidate_name} {fin.horizon_warranty_years}y NPV ({cur})"] = r["npv_10_eur"]
            row[f"{sc.candidate_name} {fin.horizon_lifetime_years}y NPV ({cur})"] = r["npv_15_eur"]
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
        row = {"Sensitivity Case": case_name}
        for sc in primaries:
            m = metrics_by_key[sc.key]
            p_w = (
                p_override
                if p_override is not None
                else min(sc.charge_power_max_w, sc.discharge_power_max_w)
            )
            rte_v = rte_override if rte_override is not None else sc.ac_rte
            c_sav, c_dis = cal_map[sc.key]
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
            sav, dis = raw_s * c_sav, raw_d * c_dis
            r = compute_roi_projection(
                sc.capex_eur * capex_mult, sav, dis, m["efc_nominal"], sc.rated_cycles, fin
            )
            row[f"{sc.candidate_name} Sav ({cur}/yr)"] = sav
            row[f"{sc.candidate_name} Payback (yr)"] = r["nominal_payback_yr"]
            row[f"{sc.candidate_name} {fin.horizon_warranty_years}y NPV ({cur})"] = r["npv_10_eur"]
            row[f"{sc.candidate_name} {fin.horizon_lifetime_years}y NPV ({cur})"] = r["npv_15_eur"]
        rows.append(row)

    return pd.DataFrame(rows)


def fmt_yr(val: float | None) -> str:
    return f"{val:.1f} yr" if val is not None and math.isfinite(val) else ">25 yr"


def fmt_pct(val: float | None) -> str:
    return f"{val:+.1f}%" if val is not None and math.isfinite(val) else "N/A"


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
    cur = fin.currency
    w_yr = fin.horizon_warranty_years
    l_yr = fin.horizon_lifetime_years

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
    df_t1 = pd.DataFrame(t1_rows)

    base_bill = metrics_by_key["no_battery"]["net_bill_eur"]
    t2_rows = []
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
                    "Year-1 ROI": "—",
                    "Static Payback": "—",
                    "Escalated Payback": "—",
                    "Disc. Payback": "—",
                    f"{w_yr}y NPV ({cur})": "—",
                    f"{l_yr}y NPV ({cur})": "—",
                    f"{l_yr}y IRR": "—",
                    f"{l_yr}y Net Profit": "—",
                    f"{l_yr}y LCOS ({cur}/kWh)": "—",
                }
            )
        else:
            r = roi_by_key[sc.key]
            sav = base_bill - m["net_bill_eur"]
            t2_rows.append(
                {
                    "Scenario": sc.label,
                    f"CAPEX ({cur})": f"{sc.capex_eur:,.0f} {cur}",
                    f"Import Cost ({cur}/yr)": f"{m['import_cost_total_eur']:.1f} {cur}",
                    f"Export Rev ({cur}/yr)": f"{m['export_revenue_eur']:.1f} {cur}",
                    f"Net Bill ({cur}/yr)": f"{m['net_bill_eur']:.1f} {cur}",
                    f"Savings ({cur}/yr)": f"{sav:+.1f} {cur} ({sav / 12.0:+.1f}/mo)",
                    "Year-1 ROI": f"{r['year1_roi_pct']:.1f}%",
                    "Static Payback": fmt_yr(r["static_payback_yr"]),
                    "Escalated Payback": fmt_yr(r["nominal_payback_yr"]),
                    "Disc. Payback": fmt_yr(r["discounted_payback_yr"]),
                    f"{w_yr}y NPV ({cur})": f"{r['npv_10_eur']:+.0f} {cur}",
                    f"{l_yr}y NPV ({cur})": f"{r['npv_15_eur']:+.0f} {cur}",
                    f"{l_yr}y IRR": fmt_pct(r["irr_15_pct"]),
                    f"{l_yr}y Net Profit": f"{r['net_profit_15_eur']:+.0f} {cur} ({r['total_roi_15_pct']:+.0f}%)",
                    f"{l_yr}y LCOS ({cur}/kWh)": f"{r['lcos_capex_15_eur_kwh']:.3f}",
                }
            )

    for r_marg in marginal_rows:
        sav_m = r_marg["year1_savings_eur"]
        t2_rows.append(
            {
                "Scenario": r_marg["label"],
                f"CAPEX ({cur})": f"+{r_marg['capex_eur']:,.0f} {cur}",
                f"Import Cost ({cur}/yr)": "—",
                f"Export Rev ({cur}/yr)": "—",
                f"Net Bill ({cur}/yr)": "—",
                f"Savings ({cur}/yr)": f"{sav_m:+.1f} {cur} ({sav_m / 12.0:+.1f}/mo)",
                "Year-1 ROI": f"{r_marg['year1_roi_pct']:.1f}%",
                "Static Payback": fmt_yr(r_marg["static_payback_yr"]),
                "Escalated Payback": fmt_yr(r_marg["nominal_payback_yr"]),
                "Disc. Payback": fmt_yr(r_marg["discounted_payback_yr"]),
                f"{w_yr}y NPV ({cur})": f"{r_marg['npv_10_eur']:+.0f} {cur}",
                f"{l_yr}y NPV ({cur})": f"{r_marg['npv_15_eur']:+.0f} {cur}",
                f"{l_yr}y IRR": fmt_pct(r_marg["irr_15_pct"]),
                f"{l_yr}y Net Profit": f"{r_marg['net_profit_15_eur']:+.0f} {cur} ({r_marg['total_roi_15_pct']:+.0f}%)",
                f"{l_yr}y LCOS ({cur}/kWh)": f"{r_marg['lcos_capex_15_eur_kwh']:.3f}",
            }
        )
    df_t2 = pd.DataFrame(t2_rows)

    df_t3 = df_monthly.drop(columns=["month_num"]).copy()
    for col in df_t3.columns:
        if col != "Month":
            df_t3[col] = df_t3[col].round(1)

    t4_rows = []
    for _, row in df_sensitivity.iterrows():
        fmt_row: dict[str, str] = {"Sensitivity Case": str(row["Sensitivity Case"])}
        for col in df_sensitivity.columns:
            if col == "Sensitivity Case":
                continue
            val = row[col]
            if "Payback" in col:
                fmt_row[col.replace(" (yr)", "")] = fmt_yr(None if pd.isna(val) else float(val))
            elif "Sav" in col:
                fmt_row[col] = f"{float(val):.1f} {cur}"
            else:
                fmt_row[col] = f"{float(val):+.0f} {cur}"
        t4_rows.append(fmt_row)
    df_t4 = pd.DataFrame(t4_rows)

    return {
        "table1_energy_kpis": df_t1,
        "table2_financial_roi": df_t2,
        "table3_monthly_breakdown": df_t3,
        "table4_sensitivity": df_t4,
    }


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
    figs: dict[str, go.Figure] = {}
    cur = fin.currency
    batt_scenarios = [s for s in scenarios if s.use_battery]
    primaries = primary_candidate_scenarios(scenarios)

    # 1. Cumulative Cash Flow & Payback Trajectories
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
                mode="lines+markers",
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
                mode="lines+markers",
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
    figs["fig1_cashflow_payback"] = fig1

    # 2. Monthly Electricity Bill & Savings Seasonality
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
            name="No Battery",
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
                mode="lines+markers",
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
    figs["fig2_monthly_seasonality"] = fig2

    # 3. Annual Energy Allocation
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
    pv_to_batt_useful = []
    pv_to_batt_loss = []
    pv_export_arr = [metrics_by_key[s.key]["export_kwh"] for s in scenarios]
    load_from_batt = [metrics_by_key[s.key]["batt_dis_kwh"] for s in scenarios]
    load_from_hc = []
    load_from_hp = []

    for s in scenarios:
        m = metrics_by_key[s.key]
        pv_share = m["pv_share_of_charge_pct"] / 100.0 if m["batt_chg_kwh"] > 1e-6 else 0.0
        pv_useful = m["batt_dis_kwh"] * pv_share
        pv_loss = max(0.0, m["batt_chg_pv_kwh"] - pv_useful)
        pv_to_batt_useful.append(pv_useful)
        pv_to_batt_loss.append(pv_loss)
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
    figs["fig3_energy_allocation"] = fig3

    # 4. Monthly Autarky & Self-Consumption
    fig4 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Monthly Self-Sufficiency / Autarky Rate (%)",
            "Monthly PV Self-Consumption Rate (%)",
        ),
        horizontal_spacing=0.08,
    )
    autarky_traces = [("Autarky Base (%)", "SelfCons Base (%)", "No Battery", BASELINE_COLOR)] + [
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
                mode="lines+markers",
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
                mode="lines+markers",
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
    figs["fig4_autarky_self_consumption"] = fig4

    # 5. Full-Year Battery SoC Carpet Heatmaps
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
    figs["fig5_soc_carpet_heatmaps"] = fig5

    # 6. Representative 72-Hour Seasonal Dispatch Profiles
    base_df = results_by_key["no_battery"]
    daily_pv = base_df["P_PV"].resample("D").sum() * (dt_hours / 1000.0)
    valid_days = daily_pv[daily_pv.index <= base_df.index[-1] - pd.Timedelta(days=3)]
    if len(valid_days) >= 15:
        summer_day = valid_days.nlargest(10).index[min(2, len(valid_days.nlargest(10)) - 1)]
        winter_candidates = valid_days[valid_days > 0.5]
        winter_day = (
            winter_candidates.nsmallest(10).index[0]
            if len(winter_candidates) >= 1
            else valid_days.index[0]
        )
        shoulder_day = (valid_days - float(valid_days.median())).abs().nsmallest(5).index[0]
    else:
        summer_day = winter_day = shoulder_day = base_df.index[0]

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
    figs["fig6_seasonal_dispatch"] = fig6

    # 7. Grid Power Duration Curves & Daily Equivalent Full Cycles Distribution
    fig7 = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Annual Grid Power Duration Curve (+Import / -Export, W)",
            "Daily Equivalent Full Cycles Distribution (Days / Year)",
        ),
        horizontal_spacing=0.09,
    )
    duration_scs = [scenarios[0], *primaries]
    for sc in duration_scs:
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
        daily_efc = (daily_dis_kwh / one_way) / cap_kwh
        fig7.add_trace(
            go.Histogram(
                x=daily_efc,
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
    figs["fig7_duration_and_cycles"] = fig7

    # 8. 2D ROI Sensitivity Heatmaps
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

    matrices: list[tuple[np.ndarray, list[list[str]]]] = []
    z_abs = 100.0
    for sc in primaries:
        c_sav, c_dis = _calibrate_candidate_fast_sim(
            df_year, retrieve_hass_conf, sc, metrics_by_key, fin.pv_sell_price_eur_kwh
        )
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
                    sc.capex_eur, rs * c_sav, rd * c_dis, efc_sc, sc.rated_cycles, fin
                )
                z_mat[i, j] = r_proj["npv_15_eur"]
                row_t.append(
                    f"{r_proj['npv_15_eur']:+.0f}{cur}<br>({fmt_yr(r_proj['nominal_payback_yr'])})"
                )
            txt_mat.append(row_t)
        z_abs = max(z_abs, float(np.max(np.abs(z_mat))))
        matrices.append((z_mat, txt_mat))

    x_labels = [f"{m * 100:.0f}% Tariff<br>(HP {peak_cost * m:.2f}{cur})" for m in mult_grid]
    y_labels = [f"{r * 100:.0f}% RTE" for r in rte_grid]

    for idx, (z_mat, txt_mat) in enumerate(matrices):
        r_idx = (idx // s_cols) + 1
        c_idx = (idx % s_cols) + 1
        show_bar = idx == (s_cols - 1)
        fig8.add_trace(
            go.Heatmap(
                x=x_labels,
                y=y_labels,
                z=z_mat,
                text=txt_mat,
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
    figs["fig8_roi_sensitivity_grid"] = fig8

    return figs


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
            sav = base_bill - m["net_bill_eur"]
            roi_by_key[sc.key] = compute_roi_projection(
                sc.capex_eur,
                sav,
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
        opt_c["number_of_deferrable_loads"] = 0
        opt_c["nominal_power_of_deferrable_loads"] = []
        opt_c["minimum_power_of_deferrable_loads"] = []
        opt_c["operating_hours_of_each_deferrable_load"] = []
        opt_c["treat_deferrable_load_as_semi_cont"] = []
        opt_c["set_deferrable_load_single_constant"] = []
        opt_c["set_deferrable_startup_penalty"] = []
        opt_c["deferrable_load_max_cost"] = []
        opt_c["set_deferrable_max_startups"] = []
        opt_c["def_minimum_on_time"] = []
        opt_c["def_minimum_off_time"] = []
        opt_c["start_timesteps_of_each_deferrable_load"] = []
        opt_c["end_timesteps_of_each_deferrable_load"] = []
        opt_c["is_electric_load"] = []
        opt_c["cost_forecast_per_deferrable_load"] = []
        opt_c.pop("def_load_config", None)
        opt_c.pop("shared_thermal_tanks", None)
        opt_c["deferrable_load_groups"] = []

    opt_c["set_nodischarge_to_grid"] = bool(sys_ov.get("set_nodischarge_to_grid", True))
    plt_c["inverter_is_hybrid"] = bool(sys_ov.get("inverter_is_hybrid", False))
    return rh_c, opt_c, plt_c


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
    backend (or cached dataset, gracefully falling back to the synthetic benchmark when no
    live DB/HA is reachable), runs the chained receding-horizon LP study off the event loop,
    and records run telemetry in `last_run`.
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
    cache_candidates = [
        cache_dir / f"webui_history_{days}d.csv",
        cache_dir / f"webui_history_{days}d.pkl",
        cache_dir / "influx_1y_prepared.csv",
        cache_dir / "influx_1y_prepared.pkl",
    ]

    df_raw: pd.DataFrame | None = None
    source_used = "offline_demo"

    if get_data_from_file or req_backend == "offline_demo":
        df_raw = generate_synthetic_year_data(rh_conf, days=days)
        source_used = "offline_demo"
    else:
        # 1. Check matching local history cache if enabled
        if use_cached:
            for cpath in cache_candidates:
                if cpath.is_file():
                    try:
                        if cpath.suffix.lower() == ".csv":
                            cached_df = pd.read_csv(cpath, index_col=0)
                            cached_df.index = pd.to_datetime(cached_df.index, utc=True).tz_convert(
                                rh_conf["time_zone"]
                            )
                        else:
                            cached_df = state_files.load_trusted_now(
                                cpath, state_files.KIND_HISTORY, emhass_conf
                            )
                        if isinstance(cached_df, pd.DataFrame) and not cached_df.empty:
                            freq = rh_conf["optimization_time_step"]
                            needed_steps = int(days * pd.Timedelta(days=1) / freq)
                            if len(cached_df) >= int(needed_steps * 0.85):
                                # Preserve full 1-year cached frame when within +/-2 days of requested span
                                if abs(len(cached_df) - needed_steps) <= 96:
                                    df_raw = cached_df.copy()
                                else:
                                    df_raw = cached_df.iloc[-needed_steps:].copy()
                                source_used = "cached_history"
                                logger.info(
                                    "Battery sizing & ROI: reusing cached history from %s (%d rows)",
                                    cpath.name,
                                    len(df_raw),
                                )
                                break
                    except Exception:
                        continue

        # 2. Live retrieval via RetrieveHass if not satisfied by cache
        if df_raw is None:
            params_for_rh = copy.deepcopy(parsed_params)
            rh_section = params_for_rh.setdefault("retrieve_hass_conf", {})
            if req_backend == "auto":
                if rh_base.get("use_influxdb"):
                    active_backend = "influxdb"
                elif rh_base.get("use_victoriametrics"):
                    active_backend = "victoriametrics"
                elif rh_base.get("use_websocket"):
                    active_backend = "websocket"
                else:
                    active_backend = "hass"
            else:
                active_backend = req_backend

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
                    days_list = get_days_list(days)
                    ok = await rh.get_data(days_list, [var_load, var_pv])
                    if ok and getattr(rh, "df_final", None) is not None and not rh.df_final.empty:
                        prep_ok = rh.prepare_data(
                            var_load,
                            load_negative=rh_conf["load_negative"],
                            set_zero_min=rh_conf["set_zero_min"],
                            var_replace_zero=[var_pv],
                            var_interp=[var_pv, var_load],
                        )
                        if prep_ok and not rh.df_final.empty:
                            df_raw = rh.df_final.copy()
                            source_used = active_backend
                            try:
                                cache_dir.mkdir(parents=True, exist_ok=True)
                                df_raw.to_csv(cache_dir / f"webui_history_{days}d.csv")
                            except OSError:
                                pass
            except Exception as exc:
                logger.warning(
                    "Battery sizing & ROI: live %s retrieval unavailable (%s), falling back to synthetic demo",
                    active_backend,
                    type(exc).__name__,
                )

        # 3. Graceful fallback to offline synthetic demo (same pattern as thermal-model-calibration)
        if df_raw is None:
            if req_backend not in ("auto", "offline_demo"):
                logger.warning(
                    "Battery sizing & ROI: requested backend %r returned no data; falling back to synthetic benchmark",
                    req_backend,
                )
            df_raw = generate_synthetic_year_data(rh_conf, days=days)
            source_used = "offline_demo"

    t_retrieve = time.perf_counter() - t0
    df_year = attach_tariff_forecasts(
        df_raw, rh_conf, opt_conf, plt_conf, parsed_params, emhass_conf, logger
    )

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


def build_sizing_takeaway_html(
    scenarios: list[BatteryScenario],
    metrics: dict[str, dict[str, Any]],
    roi: dict[str, dict[str, Any]],
    marginal_rows: list[dict[str, Any]],
    fin: FinancialAssumptions,
) -> str:
    """Build a dynamic executive sizing takeaway adapting to all user-configured parameters & results."""
    cur = html.escape(fin.currency)
    l_yr = fin.horizon_lifetime_years
    disc_pct = fin.discount_rate * 100.0
    batt_scs = [s for s in scenarios if s.use_battery]
    if not batt_scs:
        return ""

    primaries = primary_candidate_scenarios(scenarios)
    pv_by_cand = {s.candidate_key: s for s in scenarios if s.use_battery and s.mode == "pv_only"}
    arb_by_cand = {s.candidate_key: s for s in scenarios if s.use_battery and s.mode == "arbitrage"}

    best_sc = max(primaries, key=lambda s: float(roi[s.key]["npv_15_eur"]))
    r_best = roi[best_sc.key]
    best_npv = float(r_best["npv_15_eur"])
    be_capex = max(0.0, best_sc.capex_eur + best_npv)
    best_name_esc = html.escape(best_sc.candidate_name)

    if best_npv >= 0.0:
        verdict = (
            f"Best {l_yr}-year NPV candidate is <strong>{best_name_esc}</strong> "
            f"(<strong>{best_npv:+,.0f} {cur}</strong> NPV at {disc_pct:.1f}% discount rate, "
            f"escalated payback <strong>{html.escape(fmt_yr(r_best['nominal_payback_yr']))}</strong>, "
            f"{l_yr}y IRR <strong>{html.escape(fmt_pct(r_best['irr_15_pct']))}</strong>, "
            f"NPV=0 break-even CAPEX ≈ <strong>{be_capex:,.0f} {cur}</strong>)."
        )
    else:
        verdict = (
            f"At current CAPEX and a {disc_pct:.1f}% discount rate, no candidate reaches positive {l_yr}-year NPV — "
            f"closest is <strong>{best_name_esc}</strong> "
            f"({l_yr}y NPV <strong>{best_npv:+,.0f} {cur}</strong>, "
            f"escalated payback <strong>{html.escape(fmt_yr(r_best['nominal_payback_yr']))}</strong>, "
            f"{l_yr}y IRR <strong>{html.escape(fmt_pct(r_best['irr_15_pct']))}</strong>; "
            f"target CAPEX ≤ <strong>{be_capex:,.0f} {cur}</strong> to break even in NPV terms)."
        )

    marg_tip = ""
    best_mode_margs = [m for m in marginal_rows if m.get("mode") == best_sc.mode]
    if best_mode_margs:
        top_m = best_mode_margs[-1]
        m_npv = float(top_m["npv_15_eur"])
        m_lbl_esc = html.escape(str(top_m["label"]))
        if m_npv >= 0.0:
            marg_tip = (
                f" Stepping up ({m_lbl_esc}) is also NPV-positive "
                f"(<strong>{m_npv:+,.0f} {cur}</strong>, marginal payback "
                f"<strong>{html.escape(fmt_yr(top_m['nominal_payback_yr']))}</strong>)."
            )
        else:
            marg_tip = (
                f" Stepping up ({m_lbl_esc}) shows diminishing marginal returns "
                f"({l_yr}y marginal NPV <strong>{m_npv:+,.0f} {cur}</strong>, payback "
                f"<strong>{html.escape(fmt_yr(top_m['nominal_payback_yr']))}</strong>)."
            )

    arb_tip = ""
    if best_sc.candidate_key in pv_by_cand and best_sc.candidate_key in arb_by_cand:
        pv_sc = pv_by_cand[best_sc.candidate_key]
        arb_sc = arb_by_cand[best_sc.candidate_key]
        arb_gain = float(roi[arb_sc.key]["year1_savings_eur"]) - float(
            roi[pv_sc.key]["year1_savings_eur"]
        )
        arb_npv_delta = float(roi[arb_sc.key]["npv_15_eur"]) - float(roi[pv_sc.key]["npv_15_eur"])
        extra_cyc = float(metrics[arb_sc.key]["efc_nominal"]) - float(
            metrics[pv_sc.key]["efc_nominal"]
        )
        meaningful_gain = max(15.0, 0.01 * best_sc.capex_eur)
        if arb_npv_delta >= meaningful_gain and arb_gain >= meaningful_gain * 0.5:
            arb_tip = (
                f" TOU grid arbitrage improves savings by <strong>{arb_gain:+,.1f} {cur}/yr</strong> "
                f"({arb_npv_delta:+,.0f} {cur} {l_yr}y NPV, {extra_cyc:+.0f} cycles/yr) — "
                "enable grid charging (<code>set_nocharge_from_grid: false</code>)."
            )
        elif extra_cyc > 20.0 and arb_gain < meaningful_gain:
            arb_tip = (
                f" TOU grid arbitrage adds +{extra_cyc:.0f} extra cycles/yr for only "
                f"{arb_gain:+,.1f} {cur}/yr — prefer PV-Only (<code>set_nocharge_from_grid: true</code>)."
            )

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
        ("EFC", "Equivalent Full Cycles/yr: yearly discharged energy divided by battery capacity."),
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
        f'<span class="info-tip info-tip-down" tabindex="0" role="note" '
        f'aria-label="{html.escape(desc, quote=True)}" data-tip="{html.escape(desc, quote=True)}">i</span></span>'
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
