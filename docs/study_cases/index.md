# 📁 Study Cases

Walkthroughs and studies for common EMHASS configurations and related control
experiments. Each page is tagged by Diátaxis mode so you can pick the entry point
that fits your needs.

## Tutorials — start here if you're new

| Configuration | Page |
|---------------|------|
| No PV, two deferrable loads | [Basic — no PV](basic_no_pv.md) |
| PV + two deferrable loads | [Basic — PV](basic_pv.md) |
| PV + battery + deferrable loads | [Basic — PV + Battery](basic_pv_battery.md) |

## How-to guides — task-oriented

| Goal | Page |
|------|------|
| Run rolling-horizon control with naive-mpc-optim | [MPC walkthrough](mpc.md) |
| End-to-end heat-pump scenario combining PV/Batt/thermal_battery | [Heat-pump walkthrough](heat_pump_walkthrough.md) |
| Domestic hot water with a deadline-driven temperature profile | [DHW walkthrough](dhw_walkthrough.md) |
| Hybrid heating: heat pump + gas boiler, DHW tank + buffer feeding the house | [Hybrid heating walkthrough](hybrid_heating_walkthrough.md) |
| EV charging as a deferrable load | [EV as deferrable](ev.md) |
| Two EMHASS in one home (federated), or limits behind the meter | [Coordinated walkthrough](coordinated_home.md) |
| Size a home battery & evaluate 10–15 year ROI on 1 year of real history | [Battery sizing & ROI](../battery_techno_economic.md) |

## Reference

| Lookup | Page |
|--------|------|
| Config blueprints for common archetypes | [Reference Configurations](reference_configs.md) |
| Legacy CLI command equivalents | [Legacy CLI commands](legacy_cli.md) |

## Explanation

| Topic | Page |
|-------|------|
| Hard-learned wisdom: forecast quality, SOC semantics, infeasibility triage | [Good Practices](good_practices.md) |
| How forecast quality changed deterministic, rolling, and quantile battery control | [Forecast-to-MPC study](chance_constrained_mpc.md) |

```{toctree}
:maxdepth: 1
:hidden: true

basic_no_pv
basic_pv
basic_pv_battery
mpc
heat_pump_walkthrough
dhw_walkthrough
hybrid_heating_walkthrough
ev
coordinated_home
good_practices
chance_constrained_mpc
reference_configs
legacy_cli
```
