#!/usr/bin/env python3
"""
Generic Home Battery Sizing & Techno-Economic ROI Analysis CLI Tool for EMHASS.

Thin CLI & standalone HTML-report wrapper around `emhass.techno_economic`.
Simulates 1 year (or any historical window) of real household PV and load data retrieved
from InfluxDB v1, VictoriaMetrics, Home Assistant WebSocket Long-Term Statistics, or the
Home Assistant REST API, and compares a No-Battery baseline against any number of
user-defined battery candidates using EMHASS's native CVXPY Optimization engine.

How to customize:
  1. Edit `STUDY_CONFIG` right below (all parameters live in one dictionary), OR
  2. Export a template via `--dump-study-config my_study.yaml`, edit it, and run with
     `--study-config my_study.yaml`, OR
  3. Pass quick CLI overrides (`--days`, `--pv-sell-price`, `--ac-rte`, `--backend`, etc.).
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import pathlib
import pickle
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import yaml
from tabulate import tabulate

from emhass.retrieve_hass import RetrieveHass
from emhass.techno_economic import (
    DEFAULT_STUDY_CONFIG,
    BatteryScenario,
    FinancialAssumptions,
    attach_tariff_forecasts,
    build_sizing_takeaway_html,
    deep_merge_study_config,
    fmt_pct,
    fmt_yr,
    generate_synthetic_year_data,
    primary_candidate_scenarios,
    render_table_with_header_tooltips,
    run_study_on_prepared_dataframe,
)
from emhass.utils import (
    build_config,
    build_params,
    build_secrets,
    get_days_list,
    get_logger,
    get_root,
    get_yaml_parse,
)

# ==============================================================================
# USER-EDITABLE STUDY CONFIGURATION DICTIONARY
# Modify this dictionary directly (or pass a JSON/YAML file via --study-config)
# to evaluate any battery brand, capacity, power rating, tariff, or data source.
# ==============================================================================
STUDY_CONFIG: dict[str, Any] = copy.deepcopy(DEFAULT_STUDY_CONFIG)


def load_study_config(args: argparse.Namespace) -> dict[str, Any]:
    """Build the active study configuration dictionary from STUDY_CONFIG + optional file + CLI flags."""
    cfg = copy.deepcopy(STUDY_CONFIG)

    if args.study_config:
        cfg_path = pathlib.Path(args.study_config)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Study config file not found: {cfg_path}")
        raw_text = cfg_path.read_text(encoding="utf-8")
        user_dict = (
            json.loads(raw_text) if cfg_path.suffix.lower() == ".json" else yaml.safe_load(raw_text)
        )
        if not isinstance(user_dict, dict):
            raise ValueError(f"Study config file {cfg_path} must contain a mapping/dictionary.")
        cfg = deep_merge_study_config(cfg, user_dict)

    ds = cfg["data_source"]
    sys_ov = cfg["system_overrides"]
    fin = cfg["financial"]

    if args.backend is not None:
        ds["backend"] = args.backend
    if args.days is not None:
        ds["historic_days"] = args.days
    if args.influx_host is not None:
        ds["influxdb_host"] = args.influx_host
    if args.influx_port is not None:
        ds["influxdb_port"] = args.influx_port
    if args.influx_db is not None:
        ds["influxdb_database"] = args.influx_db
    if args.influx_measurement is not None:
        ds["influxdb_measurement"] = args.influx_measurement
    if args.influx_ssl:
        ds["influxdb_use_ssl"] = True
    if args.influx_no_verify_ssl:
        ds["influxdb_verify_ssl"] = False
    if args.pv_sensor is not None:
        ds["pv_sensor"] = args.pv_sensor
    if args.load_sensor is not None:
        ds["load_sensor"] = args.load_sensor

    if args.pv_sell_price is not None:
        sys_ov["photovoltaic_production_sell_price"] = args.pv_sell_price
    if args.include_deferrables:
        sys_ov["include_deferrable_loads"] = True
    if args.no_arbitrage_comparison:
        sys_ov["compare_grid_arbitrage"] = False

    if args.elec_inflation is not None:
        fin["elec_inflation_rate"] = args.elec_inflation
    if args.discount_rate is not None:
        fin["discount_rate"] = args.discount_rate
    if args.degradation_rate is not None:
        fin["annual_degradation_rate"] = args.degradation_rate

    for b in cfg["batteries"]:
        if args.ac_rte is not None:
            b["ac_rte"] = args.ac_rte
        if args.power_max_w is not None:
            b["charge_power_max_w"] = args.power_max_w
            b["discharge_power_max_w"] = args.power_max_w
        if args.soc_min is not None:
            b["soc_min"] = args.soc_min
        if args.soc_max is not None:
            b["soc_max"] = args.soc_max

    if not cfg.get("batteries"):
        raise ValueError("study_config['batteries'] must contain at least one battery candidate.")
    return cfg


def _load_raw_yaml(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        loaded = yaml.safe_load(f)
    return loaded if isinstance(loaded, dict) else {}


async def load_emhass_configuration(
    emhass_conf: dict[str, pathlib.Path],
    study_cfg: dict[str, Any],
    args: argparse.Namespace,
    logger: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load EMHASS config + secrets_emhass.yaml + study_cfg overrides."""
    config_source = (
        emhass_conf["config_path"]
        if emhass_conf["config_path"].is_file()
        else emhass_conf["defaults_path"]
    )
    config = await build_config(emhass_conf, logger, config_source)

    raw_secrets = _load_raw_yaml(emhass_conf["secrets_path"])
    forwarded_keys = (
        "influxdb_host",
        "influxdb_port",
        "influxdb_database",
        "influxdb_measurement",
        "influxdb_retention_policy",
        "influxdb_use_ssl",
        "influxdb_verify_ssl",
        "victoriametrics_host",
        "victoriametrics_port",
        "victoriametrics_database",
        "victoriametrics_use_ssl",
        "victoriametrics_verify_ssl",
        "sensor_power_photovoltaics",
        "sensor_power_load_no_var_loads",
    )
    for k in forwarded_keys:
        if k in raw_secrets and raw_secrets[k] not in (None, ""):
            config[k] = raw_secrets[k]

    ds = study_cfg["data_source"]
    sys_ov = study_cfg["system_overrides"]

    backend = str(ds.get("backend", "influxdb")).lower()
    config["use_influxdb"] = backend == "influxdb"
    config["use_victoriametrics"] = backend == "victoriametrics"
    config["use_websocket"] = backend == "websocket"

    for db_key in (
        "influxdb_host",
        "influxdb_port",
        "influxdb_database",
        "influxdb_measurement",
        "influxdb_use_ssl",
        "influxdb_verify_ssl",
    ):
        if ds.get(db_key) is not None:
            config[db_key] = ds[db_key]

    if ds.get("pv_sensor"):
        config["sensor_power_photovoltaics"] = ds["pv_sensor"]
    if ds.get("load_sensor"):
        config["sensor_power_load_no_var_loads"] = ds["load_sensor"]

    if sys_ov.get("photovoltaic_production_sell_price") is not None:
        config["photovoltaic_production_sell_price"] = float(
            sys_ov["photovoltaic_production_sell_price"]
        )
        config["production_price_forecast_method"] = "constant"
    if sys_ov.get("load_peak_hours_cost") is not None:
        config["load_peak_hours_cost"] = float(sys_ov["load_peak_hours_cost"])
    if sys_ov.get("load_offpeak_hours_cost") is not None:
        config["load_offpeak_hours_cost"] = float(sys_ov["load_offpeak_hours_cost"])

    if not sys_ov.get("include_deferrable_loads", False):
        config["number_of_deferrable_loads"] = 0
        config["nominal_power_of_deferrable_loads"] = []
        config["minimum_power_of_deferrable_loads"] = []
        config["operating_hours_of_each_deferrable_load"] = []
        config["treat_deferrable_load_as_semi_cont"] = []
        config["set_deferrable_load_single_constant"] = []
        config["set_deferrable_startup_penalty"] = []
        config["deferrable_load_max_cost"] = []
        config["set_deferrable_max_startups"] = []
        config["def_minimum_on_time"] = []
        config["def_minimum_off_time"] = []
        config["start_timesteps_of_each_deferrable_load"] = []
        config["end_timesteps_of_each_deferrable_load"] = []
        config["is_electric_load"] = []
        config["cost_forecast_per_deferrable_load"] = []

    config["set_nodischarge_to_grid"] = bool(sys_ov.get("set_nodischarge_to_grid", True))
    config["inverter_is_hybrid"] = bool(sys_ov.get("inverter_is_hybrid", False))

    pv_sensor = config["sensor_power_photovoltaics"]
    load_sensor = config["sensor_power_load_no_var_loads"]
    config["sensor_replace_zero"] = [pv_sensor]
    config["sensor_linear_interp"] = [pv_sensor, load_sensor]

    options_path = (
        str(emhass_conf["options_path"]) if emhass_conf["options_path"].is_file() else None
    )
    _, secrets = await build_secrets(
        emhass_conf,
        logger,
        options_path=options_path,
        secrets_path=str(emhass_conf["secrets_path"]),
        no_response=True,
    )
    if args.influx_user is not None:
        secrets["influxdb_username"] = args.influx_user
    if args.influx_password is not None:
        secrets["influxdb_password"] = args.influx_password

    params = await build_params(emhass_conf, secrets, config, logger)
    retrieve_hass_conf, optim_conf, plant_conf = get_yaml_parse(params, logger)
    return retrieve_hass_conf, optim_conf, plant_conf, params


async def retrieve_or_load_year_data(
    retrieve_hass_conf: dict[str, Any],
    optim_conf: dict[str, Any],
    plant_conf: dict[str, Any],
    params: dict[str, Any],
    emhass_conf: dict[str, pathlib.Path],
    study_cfg: dict[str, Any],
    cache_path: pathlib.Path,
    refresh_data: bool,
    synthetic_demo: bool,
    logger: Any,
) -> pd.DataFrame:
    """Retrieve historical PV + Load data from the configured backend (or local cache) and attach tariffs."""
    var_pv = retrieve_hass_conf["sensor_power_photovoltaics"]
    var_load = retrieve_hass_conf["sensor_power_load_no_var_loads"]
    ds = study_cfg["data_source"]
    days = int(ds.get("historic_days", 365))
    backend = str(ds.get("backend", "influxdb")).lower()

    if synthetic_demo:
        logger.warning(
            f"Running in --synthetic-demo mode ({days}-day synthetic PV & load profiles)."
        )
        df = generate_synthetic_year_data(retrieve_hass_conf, days=days)
    elif cache_path.is_file() and not refresh_data:
        logger.info(f"Loading cached prepared dataset from {cache_path}")
        with open(cache_path, "rb") as f:
            df = pickle.load(f)
    else:
        logger.info(
            f"Querying {days} days via backend={backend!r} for sensors [{var_load!r}, {var_pv!r}]..."
        )
        async with RetrieveHass(
            retrieve_hass_conf["hass_url"],
            retrieve_hass_conf["long_lived_token"],
            retrieve_hass_conf["optimization_time_step"],
            retrieve_hass_conf["time_zone"],
            params,
            emhass_conf,
            logger,
        ) as rh:
            days_list = get_days_list(days)
            var_list = [var_load, var_pv]
            ok = await rh.get_data(days_list, var_list)
            if not ok or getattr(rh, "df_final", None) is None or rh.df_final.empty:
                host = str(retrieve_hass_conf.get("influxdb_host", "localhost"))
                port = retrieve_hass_conf.get("influxdb_port", 8086)
                db = retrieve_hass_conf.get("influxdb_database", "homeassistant")
                addon_hint = (
                    f"\nNote: {host!r} is an internal Home Assistant Supervisor Docker hostname "
                    "and only resolves inside HA OS add-ons, not from an external PC. "
                    "Use your HA LAN/VPN IP or DuckDNS hostname instead (and ensure port 8086/tcp "
                    "is exposed in the InfluxDB add-on Network settings)."
                    if backend == "influxdb" and host.endswith("-influxdb")
                    else ""
                )
                raise ConnectionError(
                    f"Could not retrieve {days}-day history via backend={backend!r} "
                    f"(InfluxDB target {host}:{port}/{db}).{addon_hint}\n"
                    "Verify your connection settings in secrets_emhass.yaml, STUDY_CONFIG['data_source'], or CLI flags."
                )
            prepared = rh.prepare_data(
                var_load,
                load_negative=retrieve_hass_conf["load_negative"],
                set_zero_min=retrieve_hass_conf["set_zero_min"],
                var_replace_zero=retrieve_hass_conf["sensor_replace_zero"],
                var_interp=retrieve_hass_conf["sensor_linear_interp"],
            )
            if not prepared:
                raise ValueError(
                    f"Data preparation failed. Retrieved columns: {list(rh.df_final.columns)}. "
                    f"Expected {var_load!r} and {var_pv!r}."
                )
            df = rh.df_final.copy()

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(df, f)
        logger.info(f"Saved prepared dataset cache to {cache_path}")

    return attach_tariff_forecasts(
        df, retrieve_hass_conf, optim_conf, plant_conf, params, emhass_conf, logger
    )


async def execute_techno_economic_study(
    study_cfg: dict[str, Any],
    emhass_conf: dict[str, pathlib.Path],
    args: argparse.Namespace,
    logger: Any,
) -> dict[str, Any]:
    """Execute full retrieval + receding-horizon optimization study from CLI / script callers."""
    ds = study_cfg["data_source"]
    out_dir = emhass_conf["data_path"] / str(ds.get("output_subdir", "battery_techno_economic"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / str(ds.get("cache_filename", "influx_1y_prepared.pkl"))

    retrieve_hass_conf, optim_conf, plant_conf, params = await load_emhass_configuration(
        emhass_conf, study_cfg, args, logger
    )
    df_year = await retrieve_or_load_year_data(
        retrieve_hass_conf,
        optim_conf,
        plant_conf,
        params,
        emhass_conf,
        study_cfg,
        cache_path,
        refresh_data=args.refresh_data,
        synthetic_demo=args.synthetic_demo,
        logger=logger,
    )

    source_lbl = "offline_demo" if args.synthetic_demo else str(ds.get("backend", "influxdb"))
    study_out = await asyncio.to_thread(
        run_study_on_prepared_dataframe,
        df_year,
        study_cfg,
        retrieve_hass_conf,
        optim_conf,
        plant_conf,
        emhass_conf,
        logger,
        source_lbl,
    )
    study_out["out_dir"] = out_dir
    return study_out


def export_html_dashboard(
    output_html: pathlib.Path,
    study_cfg: dict[str, Any],
    df_year: pd.DataFrame,
    scenarios: list[BatteryScenario],
    tables: dict[str, pd.DataFrame],
    figs: dict[str, go.Figure],
    metrics_by_key: dict[str, dict[str, Any]],
    roi_by_key: dict[str, dict[str, Any]],
    marginal_rows: list[dict[str, Any]],
    fin: FinancialAssumptions,
    peak_cost: float,
    offpeak_cost: float,
    is_synthetic: bool,
) -> None:
    """Render a standalone self-contained HTML report for offline viewing & sharing."""
    cur = fin.currency
    l_yr = fin.horizon_lifetime_years
    m_base = metrics_by_key["no_battery"]
    primaries = primary_candidate_scenarios(scenarios)
    arb_by_cand = {s.candidate_key: s for s in scenarios if s.use_battery and s.mode == "arbitrage"}

    start_str = df_year.index[0].strftime("%Y-%m-%d")
    end_str = df_year.index[-1].strftime("%Y-%m-%d")
    backend_name = str(study_cfg["data_source"].get("backend", "influxdb")).upper()
    banner_html = (
        "<div class='banner-warn'>SYNTHETIC DEMO DATA — Connect a live historical backend (InfluxDB / VictoriaMetrics / HA WebSocket) and run without --synthetic-demo for real household history.</div>"
        if is_synthetic
        else f"<div class='banner-ok'>Historical Dataset ({backend_name}): {start_str} → {end_str} ({m_base['simulated_days']:.1f} days, {len(df_year):,} timesteps)</div>"
    )

    kpi_cards = [
        f"""<div class="card">
          <div class="kpi-title">Current Baseline (No Battery)</div>
          <div class="kpi-val">{m_base["net_bill_eur"]:,.0f} {cur}/yr</div>
          <div class="kpi-sub">PV: {m_base["pv_kwh"]:,.0f} kWh • Load: {m_base["load_kwh"]:,.0f} kWh<br>Autarky: {m_base["autarky_pct"]:.1f}% • Self-Cons: {m_base["self_consumption_pct"]:.1f}%</div>
        </div>"""
    ]
    for sc in primaries:
        m_sc = metrics_by_key[sc.key]
        r_sc = roi_by_key[sc.key]
        arb_note = ""
        if sc.candidate_key in arb_by_cand and arb_by_cand[sc.candidate_key].key != sc.key:
            r_arb = roi_by_key[arb_by_cand[sc.candidate_key].key]
            arb_delta = r_arb["year1_savings_eur"] - r_sc["year1_savings_eur"]
            arb_note = f" • Arbitrage Δ: {arb_delta:+.1f} {cur}/yr"
        kpi_cards.append(
            f"""<div class="card">
              <div class="kpi-title">{sc.candidate_name} ({sc.capex_eur:,.0f} {cur})</div>
              <div class="kpi-val">{r_sc["year1_savings_eur"]:+.0f} {cur}/yr <span style="font-size:0.95rem;color:{sc.color}">({fmt_yr(r_sc["nominal_payback_yr"])})</span></div>
              <div class="kpi-sub">{l_yr}y NPV: {r_sc["npv_15_eur"]:+.0f} {cur} • IRR: {fmt_pct(r_sc["irr_15_pct"])}<br>Autarky: {m_sc["autarky_pct"]:.1f}%{arb_note}</div>
            </div>"""
        )
    for r_m in [m for m in marginal_rows if m.get("mode") == "pv_only"]:
        kpi_cards.append(
            f"""<div class="card">
              <div class="kpi-title">{r_m["label"]} (+{r_m["capex_eur"]:,.0f} {cur})</div>
              <div class="kpi-val">{r_m["year1_savings_eur"]:+.0f} {cur}/yr <span style="font-size:0.95rem;color:var(--muted)">({fmt_yr(r_m["nominal_payback_yr"])})</span></div>
              <div class="kpi-sub">{l_yr}y Marginal NPV: {r_m["npv_15_eur"]:+.0f} {cur}<br>{l_yr}y Marginal IRR: {fmt_pct(r_m["irr_15_pct"])}</div>
            </div>"""
        )

    fig_divs = []
    for idx, (_, fig) in enumerate(figs.items()):
        include_js = "cdn" if idx == 0 else False
        fig_html = pio.to_html(fig, full_html=False, include_plotlyjs=include_js)
        fig_divs.append(f"<div class='card chart-card'>{fig_html}</div>")

    takeaway_html = build_sizing_takeaway_html(
        scenarios, metrics_by_key, roi_by_key, marginal_rows, fin
    )
    takeaway_box = f'<div class="takeaway-box">{takeaway_html}</div>' if takeaway_html else ""

    def _df_html(df: pd.DataFrame) -> str:
        return render_table_with_header_tooltips(df, table_class="data-table")

    title_str = str(study_cfg.get("study_title", "Home Battery Techno-Economic & ROI Analysis"))
    sub_prefix = str(study_cfg.get("study_subtitle", "EMHASS Battery Sizing Study"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_str}</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #475569;
    --border: #e2e8f0; --accent: #0284c7; --green: #059669;
  }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); margin: 0; padding: 24px 32px; line-height: 1.5;
  }}
  .container {{ max-width: 1440px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px 0; font-size: 1.85rem; }}
  h2 {{ margin: 28px 0 12px 0; font-size: 1.3rem; border-bottom: 2px solid var(--border); padding-bottom: 6px; }}
  .subtitle {{ color: var(--muted); margin-bottom: 16px; font-size: 0.96rem; }}
  .banner-ok {{ background: #ecfdf5; border: 1px solid #10b981; color: #065f46; padding: 10px 16px; border-radius: 8px; margin-bottom: 14px; font-weight: 500; }}
  .banner-warn {{ background: #fffbeb; border: 1px solid #f59e0b; color: #92400e; padding: 10px 16px; border-radius: 8px; margin-bottom: 14px; font-weight: 600; }}
  .takeaway-box {{ background: #eff6ff; border: 1px solid #bae6fd; border-left: 4px solid #0284c7; color: #0f172a; padding: 10px 16px; border-radius: 8px; margin-bottom: 20px; font-size: 0.92rem; }}
  .takeaway-box p {{ margin: 0; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); gap: 16px; margin-bottom: 24px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.04); }}
  .kpi-title {{ font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 600; }}
  .kpi-val {{ font-size: 1.65rem; font-weight: 700; margin: 6px 0 4px 0; color: var(--text); }}
  .kpi-sub {{ font-size: 0.86rem; color: var(--muted); }}
  .chart-card {{ margin-bottom: 22px; padding: 14px 16px; }}
  .table-wrap {{ overflow-x: auto; }}
  table.data-table {{ width: 100%; border-collapse: collapse; font-size: 0.87rem; }}
  table.data-table th {{ background: #f1f5f9; color: #1e293b; text-align: right; padding: 10px 12px; border-bottom: 2px solid var(--border); white-space: nowrap; }}
  table.data-table th:first-child, table.data-table td:first-child {{ text-align: left; font-weight: 600; }}
  table.data-table td {{ text-align: right; padding: 9px 12px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  table.data-table tr:hover {{ background: #f8fafc; }}
  .th-with-tip {{ display: inline-flex; align-items: center; gap: 4px; }}
  .info-tip {{
    position: relative; display: inline-flex; align-items: center; justify-content: center;
    width: 16px; height: 16px; border-radius: 999px; background: #e0f2fe; border: 1px solid #0284c7;
    color: #0284c7; font-family: Georgia, serif; font-style: italic; font-size: 11px; font-weight: 700;
    cursor: help;
  }}
  .info-tip:hover {{ background: #0284c7; color: #fff; }}
  .info-tip::after {{
    content: attr(data-tip); position: absolute; top: calc(100% + 7px); left: 50%; transform: translateX(-50%);
    width: max-content; max-width: 260px; padding: 8px 10px; border-radius: 8px; background: #0f172a;
    color: #f8fafc; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-style: normal; font-size: 12px; font-weight: 500; line-height: 1.4; text-align: left;
    white-space: normal; box-shadow: 0 8px 20px rgba(0,0,0,0.3); opacity: 0; visibility: hidden;
    pointer-events: none; z-index: 100;
  }}
  th:nth-last-child(-n+3) .info-tip::after {{ left: auto; right: 0; transform: none; }}
  .info-tip:hover::after, .info-tip:focus-visible::after {{ opacity: 1; visibility: visible; }}
</style>
</head>
<body>
<div class="container">
  <h1>{title_str}</h1>
  <div class="subtitle">
    {sub_prefix} •
    HP {peak_cost:.4f} {cur}/kWh / HC {offpeak_cost:.4f} {cur}/kWh / PV Sell {fin.pv_sell_price_eur_kwh:.4f} {cur}/kWh •
    DCF: +{fin.elec_inflation_rate * 100:.1f}%/yr tariff escalation, {fin.discount_rate * 100:.1f}% discount rate, ≥{fin.annual_degradation_rate * 100:.1f}%/yr fade
  </div>
  {banner_html}
  {takeaway_box}

  <div class="kpi-grid">{"".join(kpi_cards)}</div>

  <h2>Table 1 — Annual Energy Balance & Battery Utilization KPIs</h2>
  <div class="card table-wrap">{_df_html(tables["table1_energy_kpis"])}</div>

  <h2>Table 2 — Financial Breakdown, Payback, NPV, IRR & Marginal Step-Up ROI</h2>
  <div class="card table-wrap">{_df_html(tables["table2_financial_roi"])}</div>

  <h2>Interactive Visualizations</h2>
  {"".join(fig_divs)}

  <h2>Table 3 — Monthly Seasonality Breakdown (Jan–Dec)</h2>
  <div class="card table-wrap">{_df_html(tables["table3_monthly_breakdown"])}</div>

  <h2>Table 4 — Sensitivity Analysis Matrix</h2>
  <div class="card table-wrap">{_df_html(tables["table4_sensitivity"])}</div>
</div>
</body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(html, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generic Home Battery Sizing & Techno-Economic ROI Analysis Tool for EMHASS."
    )
    parser.add_argument(
        "--study-config",
        type=str,
        default=None,
        help="Path to a custom study configuration YAML or JSON file (merged over STUDY_CONFIG)",
    )
    parser.add_argument(
        "--dump-study-config",
        type=str,
        default=None,
        help="Export STUDY_CONFIG to the given .yaml or .json path and exit",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["influxdb", "victoriametrics", "websocket", "hass"],
        default=None,
        help="Override historical retrieval backend",
    )
    parser.add_argument(
        "--days", type=int, default=None, help="Override historical days to retrieve"
    )
    parser.add_argument(
        "--ac-rte",
        type=float,
        default=None,
        help="Override AC round-trip efficiency 0..1 for all batteries",
    )
    parser.add_argument(
        "--power-max-w",
        type=float,
        default=None,
        help="Override max charge/discharge power (W) for all batteries",
    )
    parser.add_argument(
        "--soc-min",
        type=float,
        default=None,
        help="Override minimum battery SoC 0..1 for all batteries",
    )
    parser.add_argument(
        "--soc-max",
        type=float,
        default=None,
        help="Override maximum battery SoC 0..1 for all batteries",
    )
    parser.add_argument(
        "--pv-sell-price", type=float, default=None, help="Override PV surplus sell price per kWh"
    )
    parser.add_argument(
        "--elec-inflation",
        type=float,
        default=None,
        help="Override annual retail electricity price escalation",
    )
    parser.add_argument(
        "--discount-rate", type=float, default=None, help="Override annual discount rate for NPV"
    )
    parser.add_argument(
        "--degradation-rate",
        type=float,
        default=None,
        help="Override minimum annual capacity fade rate",
    )
    parser.add_argument(
        "--include-deferrables",
        action="store_true",
        help="Include configured EMHASS deferrable loads in the study",
    )
    parser.add_argument(
        "--no-arbitrage-comparison",
        action="store_true",
        help="Skip automatic PV-Only vs TOU Arbitrage dual comparison",
    )
    parser.add_argument("--influx-host", type=str, default=None, help="Override InfluxDB v1 host")
    parser.add_argument("--influx-port", type=int, default=None, help="Override InfluxDB v1 port")
    parser.add_argument(
        "--influx-db", type=str, default=None, help="Override InfluxDB v1 database name"
    )
    parser.add_argument(
        "--influx-user", type=str, default=None, help="Override InfluxDB v1 username"
    )
    parser.add_argument(
        "--influx-password", type=str, default=None, help="Override InfluxDB v1 password"
    )
    parser.add_argument(
        "--influx-measurement", type=str, default=None, help="Override InfluxDB v1 measurement"
    )
    parser.add_argument(
        "--influx-ssl", action="store_true", help="Enable HTTPS for InfluxDB connection"
    )
    parser.add_argument(
        "--influx-no-verify-ssl",
        action="store_true",
        help="Disable TLS cert hostname check for InfluxDB",
    )
    parser.add_argument(
        "--pv-sensor", type=str, default=None, help="Override PV power sensor entity_id"
    )
    parser.add_argument(
        "--load-sensor",
        type=str,
        default=None,
        help="Override household load power sensor entity_id",
    )
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Force fresh database retrieval, ignoring local cache",
    )
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run on synthetic 1-year data for offline verification",
    )
    parser.add_argument(
        "--save-images", action="store_true", help="Export static PNG figures via kaleido"
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open generated HTML dashboard in default browser",
    )
    return parser.parse_args()


async def async_main() -> int:
    args = parse_args()

    if args.dump_study_config:
        dump_path = pathlib.Path(args.dump_study_config)
        dump_path.parent.mkdir(parents=True, exist_ok=True)
        if dump_path.suffix.lower() == ".json":
            dump_path.write_text(
                json.dumps(STUDY_CONFIG, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        else:
            dump_path.write_text(
                yaml.safe_dump(STUDY_CONFIG, sort_keys=False, allow_unicode=True),
                encoding="utf-8",
            )
        print(f"Exported default study configuration dictionary to: {dump_path}")
        return 0

    root = pathlib.Path(str(get_root(__file__, num_parent=2)))
    emhass_conf: dict[str, pathlib.Path] = {
        "data_path": root / "data/",
        "root_path": root / "src/emhass/",
        "docs_path": root / "docs/",
        "config_path": root / "config.json",
        "options_path": root / "options.json",
        "secrets_path": root / "secrets_emhass.yaml",
        "defaults_path": root / "src/emhass/data/config_defaults.json",
        "associations_path": root / "src/emhass/data/associations.csv",
    }
    logger, _ = get_logger(__name__, emhass_conf, save_to_file=False)

    study_cfg = load_study_config(args)

    try:
        study_out = await execute_techno_economic_study(study_cfg, emhass_conf, args, logger)
    except ConnectionError as exc:
        logger.error(str(exc))
        return 2

    out_dir: pathlib.Path = study_out["out_dir"]
    tables: dict[str, pd.DataFrame] = study_out["tables"]
    figs: dict[str, go.Figure] = study_out["figures"]

    title_banner = str(
        study_cfg.get("study_title", "BATTERY TECHNO-ECONOMIC & ROI SUMMARY")
    ).upper()
    print("\n" + "=" * 110)
    print(title_banner)
    print("=" * 110)
    for title, key in [
        ("TABLE 1: Annual Energy Balance & Technical KPIs", "table1_energy_kpis"),
        ("TABLE 2: Financial Breakdown & ROI Comparison", "table2_financial_roi"),
        ("TABLE 3: Monthly Breakdown (Jan–Dec)", "table3_monthly_breakdown"),
        ("TABLE 4: Sensitivity Matrix", "table4_sensitivity"),
    ]:
        print(f"\n### {title}\n")
        print(tabulate(tables[key], headers="keys", tablefmt="github", showindex=False))

    md_sections = [f"# {study_cfg.get('study_title', 'Battery Techno-Economic Summary')}\n"]
    for name, df_t in tables.items():
        df_t.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
        md_sections.append(
            f"## {name}\n\n"
            + tabulate(df_t, headers="keys", tablefmt="github", showindex=False)
            + "\n"
        )
    (out_dir / "summary_report.md").write_text("\n".join(md_sections), encoding="utf-8")

    res_filename = str(study_cfg["data_source"].get("results_filename", "scenarios_1y_results.pkl"))
    with open(out_dir / res_filename, "wb") as f:
        pickle.dump(
            {
                "study_config": study_cfg,
                "results": study_out["results"],
                "metrics": study_out["metrics"],
                "roi": study_out["roi"],
                "marginal_roi": study_out["marginal_roi"],
            },
            f,
        )

    dashboard_path = out_dir / "battery_roi_dashboard.html"
    export_html_dashboard(
        dashboard_path,
        study_cfg,
        study_out["df_year"],
        study_out["scenarios"],
        tables,
        figs,
        study_out["metrics"],
        study_out["roi"],
        study_out["marginal_roi"],
        study_out["fin"],
        study_out["peak_cost"],
        study_out["offpeak_cost"],
        is_synthetic=args.synthetic_demo,
    )
    logger.info(f"Interactive HTML dashboard written to: {dashboard_path}")

    if args.save_images:
        img_dir = out_dir / "figures"
        img_dir.mkdir(parents=True, exist_ok=True)
        for name, fig in figs.items():
            fig.write_image(img_dir / f"{name}.png", width=1400, height=750, scale=2)
        logger.info(f"Static PNG charts saved to: {img_dir}")

    if args.open_browser:
        import webbrowser

        webbrowser.open(dashboard_path.as_uri())

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
