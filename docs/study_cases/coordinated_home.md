# Two EMHASS in one home: coordinated walkthrough

> **Type:** How-To Guide — follow it to make two EMHASS installations (a *federated* setup) plan one home together.

You will connect a main EMHASS to a second one in the garage. The main one then plans the whole home, and keeps the garage within its wiring limit. You need EMHASS 0.21.0 or later on both.

For every option, see [Reference: coordinated backend](../coordinated_backend.md).

## Why coordinate?

Take a house with an old 30 A feeder to the garage. It can carry 5.76 kW continuously.

![Line diagram: the grid feeds a house panel with a 3 kW water heater, planned by the main EMHASS. An old wire, limited to 5.76 kW, feeds the garage, with a 7 kW EV charger planned by the main EMHASS and a 1.1 kW heater planned by the garage EMHASS](../images/coordinated_home.svg)

Electricity is cheap from 01:00 to 04:00, so every device wants those hours:

| 01:00 to 04:00 | EV | Garage feeder (limit 5.76 kW) |
|---|---|---|
| Default solver | 7 kW | **At least 7 kW: overloaded** |
| Coordinated | 4.66 to 5.76 kW | **5.76 kW: full, never over** |

The default solver knows only the main meter's limit. The coordinated backend also knows the garage's, and moves the rest of the EV's charge to the next cheapest hours.

**Use it when** you have:

- a limit behind the main meter, such as a sub-panel, a breaker or a shared cable;
- a second EMHASS in the same home;
- a need to know each device's share of the saving.

**Stay with the default when** one EMHASS runs everything and only the main meter has a limit. It is faster. Check also that you use none of the [options that fall back](../coordinated_backend.md#what-falls-back).

```{warning}
EMHASS plans within the ratings you give it. It is not a safety device. Breakers, and an electrician's load calculation, still decide what may be installed.
```

## How it works

1. The main EMHASS (the **coordinator**) asks the garage EMHASS (a **participant**) what it would do at given prices.
2. It adjusts the prices until all the plans fit within every limit.
3. It sends the garage its part of the plan. The garage publishes that part to its own Home Assistant, slot by slot.

## Before you start

- Both EMHASS work on their own, with the same `optimization_time_step`.
- The main EMHASS can reach the garage EMHASS on port 5000. Home Assistant ingress does not work for this.
- The garage EMHASS uses one web worker (the default) and has `continual_publish` off.
- One Home Assistant runs one EMHASS add-on. The second EMHASS is an add-on on another Home Assistant, or runs in Docker.

## Step 1: Create a token

The main EMHASS uses this token to prove who it is to the garage. Make a random one of at least 16 characters:

```bash
openssl rand -hex 24
```

## Step 2: Set up the garage EMHASS

**Store the token** as `participant_token`:

- **Add-on:** on the add-on's **Configuration** tab, fill in **Participant token**.
- **Docker:** add it to `secrets_emhass.yaml`:

  ```yaml
  participant_token: "paste-the-token-here"
  ```

**Let it be coordinated.** On the EMHASS configuration page, set **Serve this EMHASS to a coordinator** (`participant_api`):

```json
{"publish_prefix": "garage_"}
```

The prefix renames the garage's sensors: `sensor.p_deferrable0` becomes `sensor.garage_p_deferrable0`. **Change every garage automation that reads the old names**, or its devices will not follow the new plan.

If the garage has its own Home Assistant, you can keep the old names. Use this instead:

```json
{"key": "garage"}
```

**Restart it**, then check from another machine that it answers:

```bash
curl -H "Authorization: Bearer paste-the-token-here" http://garage-ha.local:5000/participant/v1/describe
```

Expected: a JSON description. `401` means a wrong token, `404` that `participant_api` is not set, and `503` that the token is missing or too short, or that there is more than one web worker.

From now on, do not run optimizations on the garage EMHASS yourself. They would replace the plan it was given.

## Step 3: Set up the main EMHASS

**Store the same token**, under a name of your choice, here `garage_token`:

- **Add-on:** on the add-on's **Configuration** tab, under **Remote solver tokens**, add an entry with the name `garage_token` and the token.
- **Docker:** add it to `secrets_emhass.yaml`:

  ```yaml
  garage_token: "paste-the-token-here"
  ```

**Choose the backend.** On the EMHASS configuration page, set **Optimization backend** to `dantzig_wolfe`.

**Describe the home.** Set **Site** to a list of what is wired where. Powers are in watts:

```json
[
  {"id": "grid", "max_import": 19200, "max_export": 5000},
  {"id": "garage", "parent": "grid", "type": "panel", "max_import": 5760, "max_export": 0},
  {"id": "deferrable0", "parent": "grid"},
  {"id": "deferrable1", "parent": "garage"},
  {"id": "garage_emhass", "parent": "garage",
   "solver": {"url": "http://garage-ha.local:5000/participant",
              "token_secret": "garage_token",
              "trusted_network": true}}
]
```

| Entry | Meaning |
|---|---|
| `grid` | The main meter and its limits |
| `garage` | The garage panel. `max_export: 0` means it never feeds power back to the house |
| `deferrable0` | The water heater, on the main panel |
| `deferrable1` | The EV: planned by the main EMHASS, but wired in the garage |
| `garage_emhass` | The other EMHASS: its address, and the *name* of its token |

`trusted_network: true` allows the token to travel unencrypted over `http://`. Use it only on a network you control. With `https://` you do not need it.

**Restart the main EMHASS** so that it reads the token.

## Step 4: Run and check

Run EMHASS as before, for example with `naive-mpc-optim` and then `publish-data`. The main EMHASS keeps its sensor names, so its automations do not change.

Open the main EMHASS page and look at two things in the **Data Tables** tab:

| Column | Expected |
|---|---|
| `backend_used` | `dantzig_wolfe` |
| `fed_remote_status_garage_emhass` | `committed` |

The **Federated Coordinator** tab shows the power through each panel. Negative means drawn from the panel above:

![Garage feeder power over a day: it draws exactly 5760 W from 01:00 to 04:00, and less in the other hours](../images/coordinated_garage_feeder.png)

The same tab shows a price for the garage. It rises above the meter's price while the feeder is full.

## If something is wrong

**`backend_used` is `cvxpy`.** The default solver made the plan, and the garage's limit was not held. `backend_fallback_reason` says why. See [What falls back](../coordinated_backend.md#what-falls-back).

**The columns are missing.** `optimization_backend` is not set to `dantzig_wolfe`.

**The garage is not `committed`.** Its status says why:

| Status | What to do |
|---|---|
| `unreachable` | Check that it is running, and the `url` in **Site** |
| `unauthorized` | Use the same token on both sides, then restart both |
| `declined: its server is not confirmed` | You changed its `url`. [Confirm the new address](#if-you-change-the-garages-address) |
| `declined: ...` (another reason) | Check that both use the same time step, that the garage uses no [option that falls back](../coordinated_backend.md#what-falls-back), and that you set `trusted_network` or use `https://` |
| `refused: ...` | It was running its own optimization, or has `continual_publish` on |
| `uncertain: ...` | Usually nothing. Its part stays in the plan, and the next run asks again |

`(its last plan is held)` after a status means that the garage still runs its previous plan, and that the new plan allows for it.

### If you change the garage's address

EMHASS sends a token only to an address it has confirmed. It confirms the first one by itself. After a change:

- **Add-on:** a Home Assistant administrator opens EMHASS from the sidebar and confirms the address on the configuration page. If your `config.json` is in `/share`, the first address needs this too.
- **Docker:** delete `server_pins.json` from the data folder (`/data`) and restart EMHASS.

## Try it without hardware

This demo runs the home above on one computer. You need Docker, Python 3.9 or later and about 5 GB of disk. Save [demo.sh](coordinated_demo/demo.sh) and [plan.py](coordinated_demo/plan.py) in a new folder, and open a terminal there.

1. Start a Home Assistant to receive the plans:

   ```bash
   docker network create emhass-demo
   docker run -d --name demo-ha --network emhass-demo -p 127.0.0.1:8123:8123 homeassistant/home-assistant:stable
   ```

2. Open `http://localhost:8123` and create an account. In your profile, under **Security**, create a long-lived access token. Then:

   ```bash
   export HA_TOKEN=paste-the-token-here
   ```

3. Start both EMHASS, wait about 15 seconds, and plan a day:

   ```bash
   bash demo.sh
   python3 plan.py
   ```

   Expected (the hours depend on when you run it):

   ```text
   backend_used: dantzig_wolfe
   garage_emhass: committed

   time   price  EV W  heater W  feeder W (limit 5760)
   ...
   01:00  0.08   4660     1100      5760
   01:30  0.08   4660     1100      5760
   02:00  0.08   5760        0      5760
   ```

4. Look around. Sign in at `http://localhost:5000/login` with the token in the file `api_token`.

5. Clean up:

   ```bash
   docker rm -f emhass-main emhass-garage demo-ha
   docker network rm emhass-demo
   ```

## See also

- Reference: [Coordinated backend](../coordinated_backend.md) (every option, column and fallback)
- Reference: [API authentication](../api_authentication.md)
- How-to: [MPC walkthrough](mpc.md)
- How-to: [EV as deferrable](ev.md)
