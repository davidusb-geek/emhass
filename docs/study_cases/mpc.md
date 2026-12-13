# Rolling-horizon control with naive-mpc-optim

> **Type:** How-To Guide — task-oriented, follow when you need a live, continuously-updated optimization plan instead of a static day-ahead schedule.

The `dayahead-optim` action normally computes one local calendar-day schedule once per day. Because `delta_forecast_daily` follows the configured timezone, that civil day can contain 23, 24, or 25 elapsed hours across a daylight-saving transition. By contrast, `prediction_horizon` is a timestep count: the 48-step/30-minute examples below are a fixed 24-hour rolling horizon. For systems where forecasts and state change throughout the day (especially battery SOC, EV state, dynamic prices), you want **Model Predictive Control**: re-run the optimization on a rolling window every N minutes, using the latest measurements as the new initial state.

EMHASS implements this with the `naive-mpc-optim` action. This page walks through wiring it up.

Only one live optimization request is accepted at a time by `/action/*` (`naive-mpc-optim`,
`dayahead-optim` and `perfect-optim`). An overlapping request receives HTTP 429 with
`Retry-After: 2` and **is not run**: the request that arrived first keeps running and the
newer one is rejected, so a 429 is not an updated plan. Callers should skip a tick while a
request is outstanding, then send a fresh optimization with current inputs rather than
queueing an old body. A once-a-day `dayahead-optim` or `perfect-optim` call that receives 429
should be retried after a few seconds, because it will not be sent again by itself. If the
lock file itself cannot be opened (for example a read-only temporary directory), the request
is also not run and receives HTTP 503 with `Retry-After: 2`: without the lock an overlapping
run could not be excluded. Other actions (for example `publish-data`) and dry runs are not
affected.

Limits of this guard:

- The lock is a file in the host's temporary directory, keyed by the data folder. It covers
  all web server workers (`WEB_CONCURRENCY`) of one container or host. Containers that share a
  data folder but not a temporary directory, direct Python calls and the command line are
  not covered.
- `opt_res_latest.csv`, `last_run.json` and `plan_latest.json` are each replaced atomically, so
  a reader never sees a partial file. They are three files, so a reader can briefly see
  one from the new run and another from the previous run, and `entity_save` files written
  for `continual_publish` are likewise per entity. Replacement gives atomic visibility, not
  durability: the files are not `fsync`ed, so after a power loss or operating system crash a
  file may be the previous version, empty or truncated (depending on the file system), or
  absent if it had never been written. A killed process can leave a `.tmp` file behind.
- If writing `last_run.json` or `plan_latest.json` fails (for example a full disk), the
  worker that ran the optimization keeps serving its newer in-memory result until a later
  write succeeds or a newer file appears; other workers only see the older file.

## Scenario

| Component | Value |
|-----------|-------|
| PV | 5 kWp |
| Battery | 5 kWh nominal, defaults: `battery_minimum_state_of_charge: 0.3`, `battery_maximum_state_of_charge: 0.9` |
| Deferrable loads | as previous tutorials |
| MPC re-run cadence | every 30 minutes |
| Prediction horizon | 24 h (number of timesteps = `24 × 60 / optimization_time_step`; with the default 30-minute step, that is 48) |

## Configuration

In addition to the parameters from [Basic — PV + Battery](basic_pv_battery.md), MPC needs runtime parameters per call. The following keys go into the request body, not the static config:

| Runtime key | Value |
|-------------|-------|
| `prediction_horizon` | number of timesteps to plan ahead |
| `soc_init` | current battery SOC, fraction of nominal capacity (read from your battery sensor) |
| `soc_final` | soft end-of-horizon SOC target (see note below) |
| `def_total_hours` | remaining required operating hours per deferrable load |

For the full list of runtime keys, see [Passing data](../passing_data.md).

```{note}
In `naive-mpc-optim`, `soc_init` and `soc_final` are resolved independently. If one is omitted, EMHASS uses `battery_target_state_of_charge` (default `0.6`) for that value only; it does **not** copy the other. Send the measured `soc_init`; omit `soc_final` only if you want the configured target. `soc_final` is a soft target, so a plan can end away from it. Ending at the current SOC, at the minimum (`soc_final = 0` is raised to it) and at the configured target are different requests: see [Terminal targets in rolling MPC](good_practices.md#terminal-targets-in-rolling-mpc). For defaults per action, `soc_target` and `soc_floor`, see [Battery SOC inputs](../passing_data.md#battery-soc-inputs-defaults-and-how-binding-they-are).
```

## Run

REST (recommended for HA `rest_command` automation):

```yaml
rest_command:
  emhass_mpc:
    url: http://localhost:5000/action/naive-mpc-optim
    method: POST
    timeout: 120
    headers:
      authorization: !secret emhass_bearer
      content-type: application/json
    payload: >
      {
        "prediction_horizon": 48,
        "soc_init": {{ states('sensor.battery_soc') | float / 100 }},
        "def_total_hours": [
          {{ states('sensor.water_heater_remaining_hours') }},
          {{ states('sensor.pool_pump_remaining_hours') }}
        ]
      }
```

(`soc_final` is omitted here, so each run targets `battery_target_state_of_charge` at the end of its horizon; see the note above. Adjust the literal `48` if your `optimization_time_step` is not 30 minutes.)

Trigger it every 30 minutes:

```yaml
automation:
  - alias: EMHASS MPC every 30 min
    trigger:
      - platform: time_pattern
        minutes: "/30"
    action:
      - service: rest_command.emhass_mpc
      - service: shell_command.emhass_publish_data
```

For the matching `shell_command.emhass_publish_data`, see [Automations](../automations.md).

## Output

After each MPC run, `publish-data` publishes the same sensors as after `dayahead-optim` (`sensor.p_deferrable0`, `sensor.soc_batt_forecast` with one battery, `sensor.soc_batt_forecast_battery{k}` with several, etc.), but the schedule covering the prediction horizon replaces the previous one. Your HA automations follow the current state of `sensor.p_deferrable*` to switch real loads on/off; they don't care whether the underlying schedule came from `dayahead-optim` or `naive-mpc-optim`.

The first optimization step of each run is set by `method_ts_round`. `nearest` (default) rounds on the UTC timeline and the result is then shown in the configured time zone, so the local clock time of the first step depends on the zone's UTC offset. The examples assume a zone whose UTC offset is a whole number of optimization steps, such as Australia/Sydney with a 30-minute step: a run at 12:20 plans from 12:30 with `nearest`, and from 12:00 with `first`. In a fractional-offset zone such as Asia/Kathmandu (+05:45) the same 12:20 run plans from 12:15 with `nearest`; `first` and `last` stay on the local clock (12:00 and 12:30). Plain price lists, `end_timesteps_of_each_deferrable_load` and other step-indexed inputs start at that first step, so set `method_ts_round` to `first` when you build them from your own clock, or send timestamped mappings (see [Step indices and other positional inputs](../passing_data.md#step-indices-and-other-positional-inputs)).

The plan-cycle behavior with a 30-minute re-run cadence and a 24 h horizon: at minute 0 the optimizer plans 24 h forward; at minute 30 it plans 24 h forward from the new "now"; at minute 60 again; and so on. Each plan **partially overlaps** the previous one for the next 23.5 h, but the new plan reflects the latest SOC, latest `def_total_hours`, latest forecast.

## Interpretation

- MPC's main advantage over day-ahead is **resilience to forecast error**: when actual PV generation diverges from the morning forecast, the next MPC iteration corrects course immediately.
- MPC's main cost is solver time × frequency. With CVXPY/HiGHS the solve is typically 0.1 – 0.5 s; running every 30 min is well within budget. Running every 1 min is overkill for most homes. See [Good Practices](good_practices.md).
- For deferrable loads with strict windows (EV must charge by 07:00), pass `start_timesteps_of_each_deferrable_load` / `end_timesteps_of_each_deferrable_load` per load in the runtime payload. See [EV walkthrough](ev.md).

## See also

- Tutorial: [Basic — PV + Battery](basic_pv_battery.md) (the static day-ahead version)
- Reference: [Passing data](../passing_data.md) for the full runtime params list
- Reference: [Automations](../automations.md) for `shell_command` / `rest_command` patterns
- How-to: [Heat-pump walkthrough](heat_pump_walkthrough.md)
- How-to: [EV walkthrough](ev.md)
- Explanation: [Good Practices](good_practices.md)
- Explanation: [Advanced math model](../advanced_math_model.md)

## Optional intra-step replanning

The ordinary MPC examples use equal-length steps. To keep the native grid but execute only the remaining portion of the first step, follow the [runtime contract](../passing_data.md#shortened-first-timestep-mpc). Keep the same number of forecast rows and update the remaining first-row forecasts, effective-instant SOC and remaining load energy. Do not interpret the first power row as a full-step energy quantity.
