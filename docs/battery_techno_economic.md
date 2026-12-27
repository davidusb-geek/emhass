# Battery Sizing & Techno-Economic ROI Analysis

Before purchasing a home battery—or expanding an existing pack—the hardest question to answer accurately is **whether the investment pays back on your actual household consumption and solar surplus**, and **which capacity (`5 kWh` vs `10 kWh` vs `15 kWh`) gives the best return**.

Simple spreadsheet calculators overestimate battery savings because they ignore:

1. **Opposite summer–winter seasonality:** In summer, PV surplus is abundant, but overnight household base load is often too small to empty a large pack; in winter, household load is high, but PV surplus is already absorbed by direct daytime load or the first few kWh of storage.
2. **Real AC-to-AC round-trip efficiency (`ac_rte`):** Every kWh cycled through an AC-coupled inverter/charger loses 15%–25% as heat, which both reduces avoided grid imports and can wipe out narrow off-peak to peak (`HC → HP`) tariff spreads.
3. **Opportunity cost of exported PV:** Storing 1 kWh of solar surplus forfeits the feed-in tariff you would otherwise earn exporting it.

EMHASS provides an official techno-economic simulation tool available **directly in the Web UI Advanced View** (under the **Battery Sizing & ROI** tab, right beside **Thermal Model Tuning**), via the REST endpoint `POST /action/battery-techno-economic`, and via the standalone CLI wrapper `scripts/battery_techno_economic_analysis.py`. It replays **one full year (or 30–730 days) of your real Home Assistant history** through EMHASS's native CVXPY optimizer across any number of candidate batteries, producing four comparison tables and eight interactive charts.

---

## Prerequisites & Historical Data Sources

The script connects through EMHASS's standard `RetrieveHass` pipeline (`config.json` / `config_defaults.json` + `secrets_emhass.yaml`) and supports four historical backends via `data_source["backend"]`:

| Backend | Setting | Typical Retention & Notes |
|---|---|---|
| **InfluxDB v1** *(default)* | `"influxdb"` | Ideal for 1+ year of 30-minute power data (`GROUP BY time(30m) FILL(previous)`). Note: when running from an external PC rather than inside Home Assistant OS, set `influxdb_host` to your Home Assistant LAN/VPN IP or external hostname (not the internal Supervisor slug `a0d7b954-influxdb`) and expose TCP port `8086` in the InfluxDB add-on Network settings. |
| **VictoriaMetrics** | `"victoriametrics"` | Fast PromQL/MetricsQL range queries over long histories (`use_victoriametrics`). |
| **Home Assistant WebSocket** | `"websocket"` | Uses Home Assistant Long-Term Statistics (`recorder/statistics_during_period`) over your standard `hass_url` when your PV and load sensors carry `state_class: measurement`. |
| **Home Assistant REST API** | `"hass"` | Standard recorder history (suitable only for short windows unless your recorder `purge_keep_days` covers a full year). |

```{tip}
After the first retrieval, the cleaned dataset is cached locally in `data/battery_techno_economic/influx_1y_prepared.pkl`. Subsequent runs with different battery capacities, efficiencies, CAPEX prices, or export tariffs reuse the cache in seconds without touching your database. Pass `--refresh-data` whenever you want to pull fresh history.
```

---

## Quick Start

### Method 1 — Web UI Advanced View (Recommended)

1. Open the EMHASS Web UI (`http://localhost:5000` or the Home Assistant sidebar) and switch from **Basic** to **Advanced** mode in the top toolbar.
2. Select the **Battery Sizing & ROI** tab (located right next to **Thermal Model Tuning**).
3. Pick your **History Source** (`Auto` uses your configured InfluxDB / VictoriaMetrics / Home Assistant WebSocket connection, or falls back cleanly to an offline synthetic benchmark), **History Window** (`30` to `730` days; default `365`), financial parameters (PV sell price, annual tariff inflation, discount rate, capacity fade), and edit or add (`+ Add Candidate`) up to **6 battery candidates** to compare side-by-side.
4. Click **Run Battery Sizing & ROI Analysis**. All KPI badges, 8 interactive Plotly charts, and 4 summary tables render directly in the Results tabs (`All`, `Schedule`, `Analytics`, `Tables`).

You can also trigger the same calculation programmatically via REST:

```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" \
  -H "Content-Type: application/json" \
  -X POST http://localhost:5000/action/battery-techno-economic \
  -d '{
    "backend": "auto",
    "historic_days": 365,
    "pv_sell_price": 0.04,
    "compare_grid_arbitrage": true,
    "batteries": [
      {"name": "Pack 5 kWh", "nominal_capacity_wh": 5024, "capex": 1699, "charge_power_max_w": 2500, "ac_rte": 0.75},
      {"name": "Pack 10 kWh", "nominal_capacity_wh": 10048, "capex": 2798, "charge_power_max_w": 2500, "ac_rte": 0.75}
    ]
  }'
```

### Method 2 — Standalone CLI Script

From the repository root (inside your virtual environment), first install the standalone script dependencies (`tabulate`, plus `kaleido` if you plan to export static PNG charts with `--save-images`), then run the tool:

```bash
pip install -r scripts/requirements.txt
python scripts/battery_techno_economic_analysis.py --open-browser
```

To test the full pipeline offline before connecting a database, run the built-in 365-day synthetic household benchmark:

```bash
python scripts/battery_techno_economic_analysis.py --synthetic-demo --open-browser
```

### 3. Customize via `STUDY_CONFIG` or an external YAML/JSON file

All CLI defaults live in a single user-editable dictionary (`STUDY_CONFIG`) at the top of `scripts/battery_techno_economic_analysis.py` (backed by `emhass.techno_economic.DEFAULT_STUDY_CONFIG`). You can either edit that dictionary directly or export a standalone YAML/JSON copy:

```bash
# Export a starter YAML configuration file
python scripts/battery_techno_economic_analysis.py --dump-study-config my_battery_study.yaml

# Edit my_battery_study.yaml, then run the study
python scripts/battery_techno_economic_analysis.py --study-config my_battery_study.yaml
```

---

## Study Configuration Dictionary Reference

Below is the structure of `DEFAULT_STUDY_CONFIG` (or `--study-config` YAML/JSON). You can list **1, 2, 3, or more** battery candidates of different capacities, power limits, efficiencies, topologies (AC-coupled vs hybrid DC-coupled), and prices:

```python
DEFAULT_STUDY_CONFIG = {
    "study_title": "EcoFlow STREAM AC 5000 — Home Battery Techno-Economic & ROI Analysis",
    "study_subtitle": "5 kWp PV System • AC-Coupled LFP Battery Sizing & Arbitrage Study",
    "currency_symbol": "€",
    "data_source": {
        "backend": "influxdb",  # "influxdb" | "victoriametrics" | "websocket" | "hass"
        "historic_days": 365,
        "output_subdir": "battery_techno_economic",
        "cache_filename": "influx_1y_prepared.pkl",
        "results_filename": "scenarios_1y_results.pkl",
        "pv_sensor": None,  # None = inherit sensor_power_photovoltaics
        "load_sensor": None,  # None = inherit sensor_power_load_no_var_loads
        "influxdb_host": None,  # Optional host/port/db/SSL overrides
        "influxdb_port": None,
        "influxdb_database": None,
        "influxdb_use_ssl": None,
        "influxdb_verify_ssl": None,
    },
    "system_overrides": {
        "include_deferrable_loads": False,  # False = pure battery LP; True = include deferrables
        "inverter_is_hybrid": False,
        "set_nodischarge_to_grid": True,
        "compare_grid_arbitrage": True,  # Evaluates both PV-Only and TOU Grid Arbitrage
        "lookahead_days": 2,  # 48h receding-horizon window, committing 24h/step
        "photovoltaic_production_sell_price": 0.04,
        "load_peak_hours_cost": None,  # None = inherit from EMHASS config
        "load_offpeak_hours_cost": None,
    },
    "financial": {
        "elec_inflation_rate": 0.02,  # +2.0%/yr annual electricity tariff escalation
        "discount_rate": 0.03,  # 3.0%/yr discount rate for NPV & LCOS
        "annual_degradation_rate": 0.015,  # 1.5%/yr calendar fade floor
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
            "ac_rte": 0.75,  # Split symmetrically: sqrt(0.75) charge & discharge
            "nocharge_from_grid": True,  # Used when compare_grid_arbitrage is False
            "inverter_is_hybrid": None,  # Optional per-candidate hybrid override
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
```

### Common CLI Overrides

For quick what-if checks (such as testing a `0 c€/kWh` zero-export contract or a higher round-trip efficiency) without editing the dictionary:

```bash
# Re-evaluate using cached 1-year data with zero feed-in tariff (pure self-consumption)
python scripts/battery_techno_economic_analysis.py --pv-sell-price 0.0

# Override AC round-trip efficiency to 85% and tariff inflation to 4%/yr
python scripts/battery_techno_economic_analysis.py --ac-rte 0.85 --elec-inflation 0.04

# Export high-resolution static PNG charts alongside the interactive HTML report
python scripts/battery_techno_economic_analysis.py --save-images
```

---

## Simulation & Financial Methodology

### Chained Receding-Horizon Yearly Optimization

Standard `perfect-optim` solves each calendar day independently with a fixed initial and final state of charge (`battery_target_state_of_charge`, default `0.60`), which resets energy at midnight and blocks realistic overnight discharge.

Instead, `battery_techno_economic_analysis.py` executes a **chained 48-hour receding-horizon loop** (`lookahead_days: 2`) across all 365 days:

- On each day $d$, `Optimization.perform_optimization` solves a 48-hour LP using EMHASS's parameterized CVXPY problem (`self.prob` is compiled once and updated via `cp.Parameter` across all 365 days).
- Only the **first 24 hours** are committed, and the realized state of charge at the end of hour 24 becomes `soc_init` of day $d+1$, guaranteeing strict physical energy conservation from day 1 to day 365.
- Terminal energy at the end of each 48-hour window is valued at its discharge-adjusted import tariff (`battery_soc_final_reward_factor = sqrt(ac_rte)` above `soc_min`), so the solver naturally holds evening solar surplus to cover night and morning loads without artificial midnight grid charging.

### Multi-Year DCF & Degradation Model

For each battery scenario—and automatically for **each consecutive marginal step-up** (for example, the incremental `+1,099 €` moving from `5 kWh` to `10 kWh`)—the financial engine projects cash flows over `horizon_warranty_years` (default 10 years) and `horizon_lifetime_years` (default 15 years):

$$
\text{CF}_0 = -\text{CAPEX}, \qquad
\text{CF}_y = S_1 \cdot \max\!\bigl(0.50,\; (1 - d_{\text{eff}})^{y-1}\bigr) \cdot (1 + i_{\text{elec}})^{y-1}
$$

where $S_1$ is the annualized Year-1 electricity bill reduction, $i_{\text{elec}}$ is `elec_inflation_rate`, and the effective annual capacity fade $d_{\text{eff}}$ combines calendar aging with cycle wear toward 60% SOH at `rated_cycles`:

$$
d_{\text{eff}} = \max\!\left(d_{\text{calendar}},\; 0.40 \cdot \frac{\text{EFC}_{\text{yr}}}{N_{\text{rated}}}\right)
$$

---

## Understanding the Generated Tables & Charts

- **Web UI & REST action (`POST /action/battery-techno-economic`):** Persists the rendered KPI summary banner, all four tables, and all eight interactive Plotly figures directly for the Web UI Results page (`GET /template`) without writing standalone report files.
- **Standalone CLI (`scripts/battery_techno_economic_analysis.py`):** Writes report artifacts to `data/<output_subdir>/` (`data/battery_techno_economic/` by default, configurable via `data_source["output_subdir"]`):
  - `battery_roi_dashboard.html` — self-contained offline interactive Plotly dashboard with KPI cards, all four tables, and all eight interactive figures.
  - `summary_report.md` and `table1_energy_kpis.csv` … `table4_sensitivity.csv`.

### Summary Tables

1. **Table 1 — Annual Energy Balance & Technical KPIs:** Annual PV production, load, Peak/Off-Peak grid imports, exports, **PV Self-Consumption (%)**, **Self-Sufficiency / Autarky (%)**, battery charge/discharge kWh, conversion heat losses, share of charging sourced from PV vs grid arbitrage, **Equivalent Full Cycles (`EFC/yr`)**, and years to reach `rated_cycles`.
2. **Table 2 — Financial Breakdown, Payback, NPV, IRR & Marginal Step-Up ROI:** Annual import cost, export credit, net bill, annual & monthly savings, Year-1 ROI, Static / Escalated / Discounted Payback, 10-year & 15-year **NPV**, **IRR**, **Nominal Net Profit**, **CAPEX-LCOS (`¤/kWh` discharged)**, plus **Marginal Step-Up rows** isolating whether jumping to the next battery tier pays for its own incremental cost.
3. **Table 3 — Monthly Breakdown (Jan–Dec):** Monthly PV, load, autarky, self-consumption, EFC cycles, net bills, and monthly savings per candidate.
4. **Table 4 — Sensitivity Matrix:** Payback and NPV sensitivity across electricity inflation (`0%` to `+6%/yr`), higher/lower AC RTE (`85%` vs `70%`), shared-circuit power caps (`800 W`), zero feed-in tariff (`0 c¤/kWh`), `+25%` retail tariffs, and `-20%` hardware promotions. Note that the physical perturbation rows and the 2D sensitivity heatmap (`Figure 8`) use a fast calibrated **PV-only** yearly simulator rather than running a separate 365-day CVXPY optimization for every grid point, and do not model grid-charging arbitrage (arbitrage-only configurations report `N/A (PV-only sim)` on those rows; run the full LP via Table 1 & Table 2 to compare TOU grid arbitrage outcomes).

### Interactive Visualizations (`battery_roi_dashboard.html`)

1. **Cumulative Cash Flow & Payback (0–20 Years):** Nominal and discounted (NPV) trajectories showing exact break-even intersections against warranty and service-life markers.
2. **Monthly Bill & Savings Seasonality:** Grouped monthly bills alongside monthly savings curves and monthly cycle bars.
3. **Annual Energy Balance Stacked Breakdown:** Side-by-side fate of PV generation (Direct Use, Battery Useful Output, RTE Losses, Grid Export) and household load supply (Direct PV, Battery, Grid HC, Grid HP).
4. **Monthly Autarky & Self-Consumption Curves:** Seasonal jumps in self-sufficiency and solar absorption across battery sizes.
5. **Full-Year Battery SoC Carpet Heatmaps (`365 Days × 24 Hours`):** 2D color maps of state of charge across the entire year, immediately revealing summer midday saturation and winter idle periods.
6. **Representative 72-Hour Seasonal Dispatches:** High-PV summer, median shoulder, and cloudy winter 3-day windows comparing `P_PV`, `P_Load`, `P_batt`, and `SOC_opt`.
7. **Grid Power Duration Curves & Daily Cycle Histogram:** Sorted annual `P_grid` curves (highlighting the `P_grid = 0 W` autarky plateau) and the distribution of daily full cycles.
8. **2D NPV & Payback Sensitivity Grid:** Heatmap across **AC Round-Trip Efficiency × Retail Electricity Tariff Level** for every battery candidate.

---

## Practical Interpretation Tips

- **Always check the Marginal Step-Up row before buying a larger pack:** A `10 kWh` system can show positive overall savings only because the *first* `5 kWh` does 80% of the work. If the `Marginal +5 kWh` row shows a payback above 15–20 years, the smaller pack is the economically optimal size.
- **Watch out for low-margin TOU grid arbitrage:** When `compare_grid_arbitrage` is `True`, compare `Cycles/yr (EFC)` and `Savings` between `PV-Only` and `PV + Grid Arbitrage`. If your Peak/Off-Peak tariff ratio is close to $1 / \text{RTE}$ (for example, `0.1907 / 0.1419 = 1.34×` vs `1 / 0.75 = 1.33×`), unconstrained grid charging can double annual cycles and heat losses for only a few euros per year—in live operation, keep `set_nocharge_from_grid: true` or add a small `weight_battery_discharge` (`0.02`–`0.04` ¤/kWh).
- **Avoid shared-circuit power caps (`800 W`) when possible:** Compare the base case against the `Shared Circuit Group Limit (800 W)` row in Table 4 to quantify how much solar peak shaving and evening peak coverage is lost without a dedicated breaker circuit.
