# Coordinated backend (opt-in)

By default, EMHASS plans every device together in one optimization (`optimization_backend: cvxpy`). The coordinated backend plans each device on its own, and a **coordinator** makes the plans agree at the meter. It can also plan together with other EMHASS installations in the same home (a *federated* setup).

**Setting up two EMHASS?** Follow the [coordinated walkthrough](study_cases/coordinated_home.md). This page is the reference.

| Use it when you want | Stay with the default when |
| --- | --- |
| Limits behind the meter held: a sub-panel, a breaker, a shared cable | Only the main meter has a limit |
| Several EMHASS planned as one home | One EMHASS runs everything |
| Each device's share of the saving | You only need the plan, as fast as possible |

The plan comes back in the same `opt_res` columns, so publishing and automations do not change.

## Enable it

There is nothing extra to install. Set the backend:

```json
"optimization_backend": "dantzig_wolfe"
```

Every device (the battery, `deferrable0`, `deferrable1`, ...) is then planned on its own, on the main meter. Add a `site` to describe the wiring behind it.

## The site

`site` is one list that describes the home: the main meter, the panels and breakers behind it, the devices, and any other EMHASS.

- Every element has a unique `id`.
- Every element except the main meter and the limits has a `parent`: `grid` (the main meter) or a node.
- Powers are in watts.
- A device you leave out is planned on its own, on the main meter.

```json
"site": [
  {"id": "grid", "max_import": 9000, "max_export": 5000},
  {"id": "inverter", "parent": "grid", "type": "hybrid_inverter", "max_import": 4000, "max_export": 4000,
   "efficiency_import": 0.97, "efficiency_export": 0.97},
  {"id": "garage", "parent": "grid", "type": "panel", "max_import": 7400, "max_export": 0},
  {"id": "heat", "type": "breaker", "parent": "garage", "max_import": 3500},
  {"id": "l1", "type": "limit", "max_import": 5000},
  {"id": "pv", "parent": "inverter"},
  {"id": "battery0", "parent": "inverter", "limits": ["l1"]},
  {"id": "deferrable0", "parent": "garage", "group": "loads"},
  {"id": "deferrable1", "parent": "garage", "group": "loads"},
  {"id": "deferrable2", "parent": "heat", "limits": ["l1"]}
]
```

| Element | Recognised by | Keys |
| --- | --- | --- |
| Main meter | `id: "grid"` | `max_import`, `max_export`. They set `maximum_power_from_grid` and `maximum_power_to_grid` |
| Node | any other `id` | An inverter, panel, breaker or meter. See [Nodes](#nodes) |
| Limit | `type: "limit"` | `max_import`, `max_export`: a cap on what its devices draw or supply together, wherever they are wired (a phase, a shared cable, a contract) |
| Device | a device name: `pv`, `battery0` (or `battery`), `deferrable0`, ... | `parent`, `group`, `limits` (the ids of the limits it counts against). `pv` takes only a `parent` |
| Remote solver | `solver: {"url": ..., "token_secret": ...}` | Another EMHASS. `parent`, `limits`. See [Remote solvers](#remote-solvers) |

A `site` has at most 64 elements, of which at most 16 are nodes and limits. Its JSON schema is in `openapi.json`, under `Config`.

### Nodes

| Key | Meaning |
| --- | --- |
| `parent` | `grid` or another node. Nodes can nest to any depth |
| `type` | `hybrid_inverter`, `inverter`, `panel`, `breaker` or `meter` |
| `max_import`, `max_export` | Limits on the connection to the parent. `max_export: 0` means no backfeed |
| `efficiency_import`, `efficiency_export` | For a converter. 1 by default |

### Groups

Devices with the same `group` are planned together, and share one saving.

- A group's devices must have the same `parent`.
- A limit must hold all of a group's devices, or none.

### Site sent with a request

`site` can be sent with a request, like any runtime parameter. It replaces the configured one for that run, so the run plans without the configured remote solvers, and does not count any plan they still run.

If it is not valid, the configured `site` is used, with its remote solvers. A request's `site` that names a remote solver is not valid.

### How site relates to other EMHASS settings

**Main meter and hybrid inverter.** `site` also sets EMHASS's own keys for these, so the default solver plans with the same values. If they disagree, `site` wins and the log warns you.

- `grid` sets `maximum_power_from_grid` and `maximum_power_to_grid`.
- A `hybrid_inverter` node on the main meter that holds only the PV and the battery sets `inverter_is_hybrid`, `inverter_ac_output_max`, `inverter_ac_input_max` and both `inverter_efficiency_*`.
- If `site` has no node, EMHASS's inverter keys describe the hybrid inverter as before.

**Every other node and limit** is held by the coordinator only. The default solver does not hold them.

**`deferrable_load_groups`** still works:

| Its loads are | What happens |
| --- | --- |
| All in one `group` | Held exactly as by the default solver, including `mutual_exclusion`, `weights` and a per-step `max_power` |
| In different groups | `max_power` is held as a limit. `mutual_exclusion`, `weights` or a per-step `max_power` falls back |
| Together with a battery | Falls back |

Across different groups, the coordinator counts a load's average power in each step. A semi-continuous load that runs for part of a step can then exceed `max_power` while it is on. Such a plan falls back.

## Remote solvers

A remote solver is another EMHASS that plans its own part of the home, such as a garage. The main EMHASS is the coordinator. The other one is a **participant**.

### On the coordinator

Add the participant to `site`:

```json
{"id": "garage_emhass", "parent": "garage",
 "solver": {"url": "http://emhass-garage:5000/participant", "token_secret": "garage_token",
            "trusted_network": true}}
```

| Key | Meaning |
| --- | --- |
| `url` | The participant's address, ending in `/participant` |
| `token_secret` | The *name* of the secret that holds the participant's token. Lower case letters, digits and `_`. EMHASS's own secrets, such as `long_lived_token`, are refused |
| `trusted_network` | `true` allows the token to travel over plain `http://` to another machine, where others on the network could read it. `https://` is recommended and does not need it |

Remote solvers are accepted from the configuration only, never from a request.

### On the participant

Set `participant_api`, and a `participant_token` secret of at least 16 characters:

```json
"participant_api": {"publish_prefix": "garage_"}
```

`publish_prefix` keeps the sensors of two EMHASS on one Home Assistant apart. It renames the participant's sensors, so update any automation that reads them. With a Home Assistant of its own, use `{"key": "garage"}` instead to keep the names. `key` is the participant's name in the coordinator's log.

A participant plans its battery and its deferrable loads, within its own `maximum_power_from_grid` and `maximum_power_to_grid`. It needs:

- the same `optimization_time_step` as the coordinator;
- one web worker (`WEB_CONCURRENCY`, 1 by default);
- `continual_publish` off;
- no hybrid inverter, and none of the options in [What falls back](#what-falls-back).

Do not run its own optimizations while it is coordinated. One that is running makes it refuse its part, and a finished one replaces the plan it was given.

### Where the tokens go

| Installation | Participant | Coordinator |
| --- | --- | --- |
| Add-on, **Configuration** tab | **Participant token** (`participant_token`) | **Remote solver tokens** (`remote_solver_tokens`): one `name` and `token` for each participant |
| Docker, `secrets_emhass.yaml` | `participant_token: "..."` | One line for each participant, such as `garage_token: "..."` |

`name` is what `token_secret` refers to. An entry with an invalid name is skipped, and the log says which. The participant's own `emhass_api_token` is never shared.

### Confirmed addresses

A token is sent only to an address confirmed for it, kept in `server_pins.json` in the data folder (`DATA_PATH`).

- **First address:** confirmed automatically at start. The exception is an add-on whose `config.json` comes from `/share`: there, or after `server_pins.json` was rebuilt, a token stored after the first start waits for you to confirm it.
- **Changed address:** held until you confirm it. Until then the status is `declined: its server is not confirmed`. Changing only `http://` to `https://` needs no confirmation.
- **To confirm, on the add-on:** a Home Assistant administrator opens EMHASS from the sidebar and confirms it on the configuration page.
- **To confirm, elsewhere:** delete `server_pins.json` and restart EMHASS.

An address with a user name, `%`, `\` or a non-ASCII character in its server part never gets a token.

### What happens in a run

1. The coordinator asks each participant for its best plan at given prices. This changes nothing on the participant. It is not told the rest of the home's load, unless it lists `best_response` among its `kinds`.
2. When the whole plan is made, the coordinator sends each participant its part (a *commit*). Only a plan that starts now is sent. A dry run or another day's plan is not.
3. The participant publishes its part, slot by slot, until a newer plan replaces it or it ends. It continues after a restart. When the plan ends, Home Assistant keeps the last value published.

If something goes wrong, a plan is still made:

| Case | What the coordinator does |
| --- | --- |
| A participant does not answer | Plans without it |
| It refuses its part | Plans the home again without it |
| It is not known whether it took its part | Keeps its part in the plan, as `uncertain` |
| It still runs an earlier plan | Counts that plan as load that cannot move |
| The home cannot be planned again | The default solver plans around the participants that are already running |

In the last case, the default solver holds the main meter's limits but not those in `site`. `P_Load` then includes what the participants draw. What they supply is used in this order:

1. It meets the home's load.
2. The rest is planned as generation, up to what the export limit leaves beside the home's own PV. This needs one non-hybrid inverter, no curtailment and `set_total_pv_sell` off.
3. Anything left goes to the grid unplanned, possibly beyond the export limit. The log says so.

### Participant API

Any solver that serves this API can be a participant, not only EMHASS. The schema is [participant-api.v1.json](https://github.com/davidusb-geek/emhass/blob/master/src/emhass/static/participant-api/participant-api.v1.json), with the query and answer schemas beside it.

It is served on port 5000, not through Home Assistant ingress. Every call carries `participant_token` as a bearer token.

| Call, under `/participant/v1/` | What it does |
| --- | --- |
| `GET describe` | Says what it can do, and which commit it runs |
| `POST baseline` | Its plan without coordination |
| `POST query` | Its best plan at given prices |
| `POST commit` | Run this plan. The only call with an effect |
| `GET commit/<id>` | The outcome: `running`, `accepted`, `refused` or `partial` |

| Answer | Meaning |
| --- | --- |
| 202 | Commit received. It is published next |
| 401 | Wrong token |
| 404 | `participant_api` is not set, or no commit has that `<id>` |
| 408, 413 | The body took over 30 s to arrive, or is over 1 MiB |
| 409 | It cannot plan this horizon, or the commit did not run, including for a reason that gives 503 on the other calls |
| 429 | It is running an optimization of its own |
| 503 | No valid `participant_token` or more than one web worker (409 for a commit), or an unexpected error |

**For developers:**

- **Versions.** The major version is in every path and body. Within it, the API only grows. New abilities are listed in `features` and used only when both sides have them, so an older and a newer EMHASS work together.
- **Horizon.** Each call names its first slot (`start`), which must be the current one.
- **Commits run once,** even if sent twice. The coordinator asks for the outcome for up to 30 s after the commit's answer, if the participant lists `commit_status`.
- **Stepping.** A participant that lists `plan_steps` publishes its plan slot by slot. Any other is assumed to hold the first value.
- **Bounds.** A call takes at most 30 s, and an answer is at most 1 MiB. Redirects are not followed.
- **Errors.** Answers and records name an error's type, never its text or a file path. The participant's log has the type at WARNING and the stack frames at DEBUG.

These files are kept in the data folder:

| File | On | Holds |
| --- | --- | --- |
| `coordinator_remote_commits.json` | Coordinator | What it last sent to each participant |
| `participant_commits.json` | Participant | Its commits, for 48 hours, and the last one that ran |
| `participant_plans/` | Participant | The plans it was sent, to continue after a restart |

## What falls back

A plan is always published. If the coordinator cannot make one, the default solver does, and the plan says why in `backend_fallback_reason`.

```{warning}
The default solver holds the main meter's limits and a hybrid inverter on it. It does not hold the other nodes and limits in `site`.
```

These options cannot be split per device yet, so they always fall back:

| Area | Option |
| --- | --- |
| Cost function | `costfun: self-consumption`, `set_total_pv_sell` |
| Prices and charges | `cost_forecast_per_deferrable_load`, `set_deferrable_startup_penalty`, `deferrable_load_max_cost`, capacity charges |
| Grid | `maximum_power_from_grid` or `maximum_power_to_grid` as a list |
| Battery | `set_nocharge_from_grid`, `set_battery_first_priority`, `battery_soc_final_reward_factor`, more than one battery |
| Battery, at runtime | `soc_target`, `soc_floor`, `battery_availability`, `battery_discharge_availability`, `battery_discharge_energy_max` |
| Inverter | More than one (`number_of_inverters`) |
| Hybrid inverter, or PV and battery on one node | `set_nodischarge_to_grid`, `inverter_stress_cost`, a rating given only by `pv_inverter_model`, or the battery in a group with other devices |
| Loads | `is_electric_load: false`, and at runtime `def_availability` |
| PV, at runtime | `p_pv_plants` |
| Thermal | `heat_topology`, shared thermal tanks, `internal_gains_factor`, or `thermal_inertia_time_constant` without `q_input_initial` |
| Groups | A group on two parents, a limit on part of a group, and the `deferrable_load_groups` cases [above](#how-site-relates-to-other-emhass-settings) |

The coordinator also falls back when its plan would exceed a limit by more than 0.001 kWh in total. The reason then gives the excess energy.

## Outputs

The coordinator adds these columns to the usual ones.

**Did it work?** These are present whenever a coordinator backend is set:

| Column | Meaning |
| --- | --- |
| `backend_requested` | The configured `optimization_backend` |
| `backend_used` | The backend that made the plan. `cvxpy` means it fell back |
| `backend_fallback_reason` | Why it fell back. Empty if it did not |

**Other EMHASS:**

| Column | Meaning |
| --- | --- |
| `fed_remote_status_<id>` | What became of its part. See the next table |
| `fed_remote_power_<id>` | Its planned power (W, positive = drawn) |
| `fed_remote_last_commit_<id>` | The state of the *earlier* plan it ran when this run began: `accepted`, `partial: ...` or `running` |

| Status | Meaning |
| --- | --- |
| `committed` | It took its part and runs it |
| `uncertain: ...` | It may be running its part, so the plan keeps it |
| `refused: ...` | It did not take its part, for the reason given |
| `unreachable` | It did not answer |
| `unauthorized` | Wrong token |
| `declined: ...` | It was not asked, or cannot plan this horizon, for the reason given |
| `planned (dry run)` | Nothing was sent |
| `planned without (not live: ...)` | The plan does not start now, so nothing was asked |

A status that ends in `(its last plan is held)` means that it still runs an earlier plan, which this one counts. To fix a status, see [If something is wrong](study_cases/coordinated_home.md#if-something-is-wrong).

**Power and prices:**

| Column | Meaning |
| --- | --- |
| `fed_node_power_<id>` | A node's power to its parent (W). Negative = drawn from the parent |
| `fed_meter_price` | The price of one more kWh at the main meter (currency/kWh) |
| `fed_local_price_<id>` | The price of one more kWh at a node, or at `inverter` for a hybrid inverter set with EMHASS's own keys |
| `fed_limit_price_<id>` | What a limit adds to the price while it is reached. For `deferrable_load_groups`, the id is its loads (`deferrable0+deferrable1`) |

A node's price follows its parent's, adjusted for efficiency, until the node reaches a limit. Then the two separate. Behind a hybrid inverter that is clipping PV, the price falls to zero, so the battery stores what the inverter cannot pass.

**Saving and solution quality:**

| Column | Meaning |
| --- | --- |
| `fed_share_<id>` | The share of the saving over the horizon (currency), the same in every row: one for `solar`, and one for each device, group and other EMHASS. One battery is `fed_share_battery` |
| `fed_lower_bound` | No plan can cost less than this |
| `fed_gap` | The plan's cost minus that bound. It is often large for a good plan |
| `fed_iterations` | The number of rounds |
| `fed_stop_reason` | Why it stopped: `converged`, `stalled`, `no new proposals`, `iteration cap` or `time limit` (`lp_solver_timeout`) |

`optim_status` is `Optimal` when the plan is proven within 0.1% of the bound. Otherwise it is `Optimal_Inaccurate`: a valid plan, published as usual, without that proof.

## Sharing the saving

The saving is measured against every device planning alone.

1. Each participant is first paid back any private cost the plan caused it, such as comfort, stored energy or a missed goal.
2. The rest is split between solar and the participants, by averaging two orders: solar first, and participants first (an Owen value).
3. Among the participants, each kWh shifted is valued at the average tariff the home meets as they all move together (Aumann-Shapley).

This needs a second plan without PV, which roughly doubles the solve time. If the split fails, the plan is still published, with a warning.

## How it works

The method is Dantzig-Wolfe decomposition:

1. Each participant answers one question: what is your cheapest plan at this price?
2. The coordinator combines the answers in a small linear programme that holds the tariff and every limit. This gives new prices.
3. The two steps repeat until the plans stop improving.
4. On/off devices are fixed to one of their own plans, and the others adjust around them. This includes semi-continuous loads, single blocks, power sequences, minimum powers and overshoot temperatures.

Some details:

- **Battery.** The coordinator plans it directly when only its limits and efficiencies matter. EMHASS's own model plans it when there is a state-of-charge penalty, a start outside the allowed range, or a negative import price.
- **Hybrid inverter.** The coordinator holds it, with the PV and battery on its DC side, its AC ratings and its efficiencies. The plan has `P_hybrid_inverter` (positive = DC to AC).
- **`set_nodischarge_to_grid`** is supported without a hybrid inverter: export is capped at the PV surplus.

The code is in `src/emhass/coordinator/`.

## Trial plans and checks

**Dry run.** To ask for a plan at trial prices without touching the live one, send the action's body to `/api/v1/dry-run/<action>`. It works with either backend, and never makes another EMHASS run anything. See [Dry run](dry_run.md).

```bash
curl -H "Authorization: Bearer $EMHASS_API_TOKEN" -X POST http://localhost:5000/api/v1/dry-run/naive-mpc-optim -H 'Content-Type: application/json' \
  -d '{"load_cost_forecast": [...], "prod_price_forecast": [...]}'
```

**Benchmark.** To compare the cost of both backends on EMHASS's study cases and a set of synthetic days:

```bash
python scripts/federated_benchmark.py
```

The default solver is solved exactly unless you give `--mip-gap`.

## Not available yet

A second coordinator, ADMM, is planned. `optimization_backend` accepts only `cvxpy` and `dantzig_wolfe`. A request or a save with `admm` is refused, and an older configuration that has it runs the default solver.
