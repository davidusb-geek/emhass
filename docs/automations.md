# Home Assistant Automations

To automate EMHASS with Home Assistant, we will need to define some shell commands in the Home Assistant `configuration.yaml` file and some basic automations in the `automations.yaml` file.
In the next few paragraphs, we are going to consider the `dayahead-optim` optimization strategy, which is also the first that was implemented, and we will also cover how to publish the optimization  results.  
Additional optimization strategies were developed later, that can be used in combination with/replace the `dayahead-optim` strategy, such as MPC, or to expand the functionalities such as the Machine Learning method to predict your household consumption. Each of them has some specificities and features and will be considered in dedicated sections.

```{note}
Every call to the EMHASS API needs the API token: `Authorization: Bearer <token>`. The examples below show the
header. See [API authentication](api_authentication.md) for where to find the token and how to migrate existing automations.
```

## Built-in scheduler

The EMHASS web server (the add-on and Docker) can start the optimizations itself. You then need no `rest_command`, API token or automation to get a plan. It is off by default. Turn it on in the setup wizard (step "Run by itself"), on the configuration page or in `config.json`:
```json
{
  "scheduler_enabled": true,
  "scheduler_dayahead_time": "05:30",
  "scheduler_mpc_interval": 0,
  "continual_publish": true
}
```
- `scheduler_dayahead_time` is the local time of the daily `dayahead-optim`. Leave it empty to turn this run off.
- `scheduler_mpc_interval` is the number of minutes between two `naive-mpc-optim` runs. They run on multiples of the interval: 30 runs at every full and half hour. 0 turns them off.
- After each run EMHASS publishes the result. Keep `continual_publish` on to also update the published values between runs.

A saved change is used within half a minute, without a restart.

The setup wizard asks for the day-ahead time and turns `continual_publish` on for you. With a battery it also offers the MPC runs and asks for the battery level sensor. It suggests them only if no deferrable loads are planned, or if each of them has a sensor, because of the [hours a load has already run](#hours-a-load-has-already-run). A new installation has an example load in its settings: tick "I have no devices for EMHASS to schedule" in the wizard to take it out. Without a battery, set `scheduler_mpc_interval` on the configuration page.

What a scheduled run does:

- **Settings**: it uses the saved configuration only. To pass other [runtime parameters](passing_data.md), start the run through the API as described below. Prices can be read from a Home Assistant sensor, see `load_cost_forecast_method` and `production_price_forecast_method`.
- **MPC**: it plans the whole forecast window (`delta_forecast_daily`), up to 5760 time steps (four days at 1-minute steps). With a battery it starts from the charge that `sensor_battery_state_of_charge` reports, one sensor per battery. If that cannot be read, the run is skipped. For deferrable loads, see [the hours a load has already run](#hours-a-load-has-already-run).
- **Both runs are due together**: the MPC run starts directly after the day-ahead run, so the plan soon starts from the measured charge of the battery.
- **Another optimization is running**: an MPC run is skipped, and the day-ahead run waits for up to two hours. If you turn the run off meanwhile, it is dropped. An API call during a scheduled run gets the usual 429 answer.
- **A run fails**: the reason is in the log, nothing is published for that run, and the next run starts at its normal time.
- **EMHASS was not running**: a missed run is not made up for. After a restart, `continual_publish` starts again with the next run, scheduled or not.
- **Starting charge of the battery**: the day-ahead run assumes the target charge (`battery_target_state_of_charge`), as it does through the API. Only the MPC run reads the battery's sensor, so schedule MPC runs too if you have a battery.
- **Daylight saving time**: the day-ahead run starts once per calendar day. A time that the clock skips in spring runs an hour later.

If you turn the scheduler on, remove the automations that start the same optimizations. Keep the ones that switch your devices or battery: EMHASS only makes the plan.

### Hours a load has already run

Without more information, every scheduled MPC run plans the full `operating_hours_of_each_deferrable_load` again. A dishwasher that needs 2 hours and started at 10:00 would get 2 hours again at 10:30. Give EMHASS a sensor for each load to prevent this, with one entry per load:
```json
{
  "sensor_deferrable_loads": ["sensor.dishwasher_power", "switch.boiler"],
  "deferrable_load_reset_time": ["00:00", "17:00"]
}
```
- `sensor_deferrable_loads` is a power sensor in W, or a switch (any entity that is `on` or `off`). Leave an entry empty for a load without one: its full hours are planned in every run.
- `deferrable_load_reset_time` is the local time at which the count for that load starts again from zero, and before which the hours are planned. Empty means midnight.

Before each scheduled MPC run, EMHASS reads the history of these entities in Home Assistant since the last reset and plans only the rest. It measures what the device did, so a run you started by hand counts too.

- **When a load counts as running**: a switch while it is `on`, a power sensor above 10 % of the nominal power of the load. For a load with variable power (`treat_deferrable_load_as_semi_cont` false) a power sensor counts the energy instead: two hours at half the nominal power are one hour. An `overhead_power_of_deferrable_loads` is left out of that energy. Time in which the entity was unavailable does not count.
- **Rounding**: the time is rounded to the nearest whole time step (`optimization_time_step`). A load can therefore run up to half a step longer or shorter than its hours.
- **Before the reset**: the hours a load has left are planned before its next reset time, because the count starts again there. A cheaper moment after the reset is therefore not used for them. `start_timesteps_of_each_deferrable_load` and an earlier `end_timesteps_of_each_deferrable_load` still apply. If fewer time steps are left than the load needs, the steps that fit are planned and the log has a warning.
- **A reset time between two time steps**: the new day begins with the time step that holds the reset. With steps of 30 minutes and a reset at 16:50, hours of the new day can be planned from 16:30. Choose a time on a step boundary to prevent this.
- **A load that is done**: it is not planned again until its reset time, also not for the hours after the reset in the same plan. The first run after the reset plans the new hours.
- **A load that is running now**: the rest of its hours can still move to a cheaper moment, also with `set_deferrable_load_single_constant`, so the run can be split in two.
- **The history cannot be read**, or has no usable state since the reset: the run is skipped with the reason in the log, and the previous plan stays in use. The entities must be recorded by the Home Assistant recorder; this also holds if `use_influxdb`, `use_victoriametrics` or `use_websocket` is on.
- **Not measured**: loads with a power sequence and thermal loads. The day-ahead run and runs you start through the API do not use these sensors either. Pass [`def_current_operating_timesteps`](config.md) yourself there.

## Dayahead Optimization - Method 1) Add-on and docker standalone

We can use the `shell_command` integration in `configuration.yaml`:
```yaml
shell_command:
  dayahead_optim: "curl -H \"Authorization: Bearer YOUR_API_TOKEN\" -i -H \"Content-Type:application/json\" -X POST -d '{}' http://localhost:5000/action/dayahead-optim"
  publish_data: "curl -H \"Authorization: Bearer YOUR_API_TOKEN\" -i -H \"Content-Type:application/json\" -X POST -d '{}' http://localhost:5000/action/publish-data"
```
An alternative that will be useful when passing data at runtime (see dedicated section), we can use the the `rest_command` instead:
```yaml
rest_command:
  url: http://127.0.0.1:5000/action/dayahead-optim
  method: POST
  headers:
    authorization: !secret emhass_bearer
    content-type: application/json
  payload: >-
    {}
```

## Dayahead Optimization - Method 2) Legacy method using a Python virtual environment

In `configuration.yaml`:
```yaml
shell_command:
  dayahead_optim: ~/emhass/scripts/dayahead_optim.sh
  publish_data: ~/emhass/scripts/publish_data.sh
```
Create the file `dayahead_optim.sh` with the following content:
```bash
#!/bin/bash
. ~/emhassenv/bin/activate
emhass --action 'dayahead-optim' --config ~/emhass/config.json
```
And the file `publish_data.sh` with the following content:
```bash
#!/bin/bash
. ~/emhassenv/bin/activate
emhass --action 'publish-data' --config ~/emhass/config.json
```
Then specify user rights and make the files executables:
```bash
sudo chmod -R 755 ~/emhass/scripts/dayahead_optim.sh
sudo chmod -R 755 ~/emhass/scripts/publish_data.sh
sudo chmod +x ~/emhass/scripts/dayahead_optim.sh
sudo chmod +x ~/emhass/scripts/publish_data.sh
```

## Common for any installation method

### Options 1, Home Assistant automate publish

In `automations.yaml`:
```yaml
- alias: EMHASS day-ahead optimization
  trigger:
    platform: time
    at: '05:30:00'
  action:
  - service: shell_command.dayahead_optim
- alias: EMHASS publish data
  trigger:
  - minutes: /5
    platform: time_pattern
  action:
  - service: shell_command.publish_data
```
In these automations the day-ahead optimization is performed once a day, every day at 5:30am, and the data *(output of automation)* is published every 5 minutes.

### Option 2, EMHASS automated publish 

In `automations.yaml`:
```yaml
- alias: EMHASS day-ahead optimization
  trigger:
    platform: time
    at: '05:30:00'
  action:
  - service: shell_command.dayahead_optim
  - service: shell_command.publish_data
```
in configuration page/`config.json` 
```json
{
  "method_ts_round": "first",
  "continual_publish": true
}
```
In this automation, the day-ahead optimization is performed once a day, every day at 5:30am. 
If the `optimization_time_step` parameter is set to `30` *(default)* in the configuration, the results of the day-ahead optimization will generate one value *(for each entity)* for every 30 minutes of the forecast window: 48 values for an ordinary 24-hour window. The window is `delta_forecast_daily` local calendar days, so it has a different number of values only when it contains a daylight saving change, and then by the size of that change (46 or 50 values for a one-hour change, 47 or 49 for a 30-minute change as in Australia/Lord_Howe); a run after that day's change gets 48 again. See [`delta_forecast_daily`](config.md).

Setting the parameter `continual_publish` to `true` in the configuration page will allow EMHASS to store the optimization results as entities/sensors into separate json files. `continual_publish` will periodically (every `optimization_time_step` amount of minutes) run a publish, and publish the optimization results of each generated entities/sensors to Home Assistant. The current state of the sensor/entity being updated every time publish runs, selecting one of the stored values, by comparing the stored values' timestamps, the current timestamp and [`'method_ts_round': "first"`](https://emhass.readthedocs.io/en/latest/publish_data.html#the-publish-data-specificities) to select the optimal stored value for the current state.

option 1 and 2 are very similar, however, option 2 (`continual_publish`) will require a CPU thread to constantly be run inside of EMHASS, lowering efficiency. The reason why you may pick one over the other is explained in more detail below in [continual_publish](https://emhass.readthedocs.io/en/latest/publish_data.html#continual-publish-emhass-automation).

Lastly, we can link an EMHASS published entity/sensor's current state to a Home Assistant entity on/off switch, controlling a desired controllable load. Note that a fractional `operating_hours_of_each_deferrable_load` of a semi-continuous load ends with one step at a partial *average* power, so a plain on/off switch is ON for that whole step unless your automation limits the ON time (see [the math model page](advanced_math_model.md)); a remainder averaging below the 0.1 W threshold of the example does not switch it ON at all. 
For example, imagine that I want to control my water heater. I can use a published `deferrable` EMHASS entity to control my water heater's desired behavior. In this case, we could use an automation like the below, to control the desired water heater on and off:
  
on:
```yaml
automation:
- alias: Water Heater Optimized ON
  trigger:
  - minutes: /5
    platform: time_pattern
  condition:
  - condition: numeric_state
    entity_id: sensor.p_deferrable0
    above: 0.1
  action:
    - service: homeassistant.turn_on
      entity_id: switch.water_heater_switch
```
off:
```yaml
automation:
- alias: Water Heater Optimized OFF
  trigger:
  - minutes: /5
    platform: time_pattern
  condition:
  - condition: numeric_state
    entity_id: sensor.p_deferrable0
    below: 0.1
  action:
    - service: homeassistant.turn_off
      entity_id: switch.water_heater_switch
```
These automations will turn on and off the Home Assistant entity `switch.water_heater_switch` using the current state from the EMHASS entity `sensor.p_deferrable0`. `sensor.p_deferrable0`  being the entity generated from the EMHASS day-ahead optimization and published by examples above. The `sensor.p_deferrable0` entity's current state is updated every 30 minutes (or `optimization_time_step` minutes) via an automated publish option 1 or 2. *(selecting one of the stored data values)*