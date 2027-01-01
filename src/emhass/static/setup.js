"use strict";

// EMHASS setup wizard: asks a few plain questions and saves the answers with the same
// get-config / set-config endpoints the configuration page uses. Only the keys the wizard
// asks about change; everything else is sent back as it was read.

const REQUEST_TIMEOUT_MS = 15000;
// An optimization answers when it is done, which can take minutes on a small computer
const OPTIMIZATION_TIMEOUT_MS = 300000;

// When the daily plan is made: early in the morning, or after tomorrow's dynamic prices arrive
const DEFAULT_PLAN_TIME = "05:30";
const DYNAMIC_PLAN_TIME = "13:30";
const DEFAULT_MPC_MINUTES = 30;

const WEATHER_OPTIONS = [
  { value: "open-meteo", label: "Open-Meteo (free, no account needed)" },
  { value: "solcast", label: "Solcast (needs an API key in the secrets)" },
  { value: "solar.forecast", label: "Forecast.Solar (needs the kWp in the secrets)" },
  { value: "csv", label: "CSV file (your own forecast file)" },
];

// A field is { key, label, help, type: bool | number | text | time | select, unit, min, max, step, scale,
// visible, uiOnly }. scale: the page shows value * scale (battery limits are fractions in the
// config, % here). visible(answers): hide the field. uiOnly: an answer that steers the wizard
// and is not a configuration key, so it is never saved.
const STEPS = [
  {
    id: "welcome",
    title: "Welcome",
    intro:
      "This wizard asks a few questions about your home and saves them as your EMHASS settings. " +
      "It takes about five minutes. You can change everything later on the configuration page, " +
      "and nothing is saved until the last step.",
    fields: [],
  },
  {
    id: "installation",
    title: "What do you have?",
    intro: "EMHASS only plans for the equipment you tell it about.",
    fields: [
      { key: "set_use_pv", label: "I have solar panels (PV)", type: "bool",
        tip: "Tick this if you have solar panels. EMHASS then plans when to use, store or sell your solar power. Leave it off if you have none." },
      { key: "set_use_battery", label: "I have a home battery", type: "bool",
        tip: "Tick this if you have a home battery. EMHASS then plans when to charge and discharge it, based on the prices and your solar production." },
      {
        key: "dynamic_contract",
        label: "I have a dynamic electricity contract (the price changes during the day)",
        type: "bool",
        tip: "Tick this if your energy price changes per hour or per quarter. The wizard then asks for the Home Assistant sensor with your prices, and EMHASS reads the prices from it.",
        uiOnly: true,
      },
    ],
  },
  {
    id: "solar",
    title: "Solar panels",
    intro: "How should EMHASS predict your solar production?",
    visible: (a) => a.set_use_pv === true,
    fields: [
      {
        key: "weather_forecast_method",
        label: "Weather forecast",
        type: "select", rerender: true,
        tip: "How EMHASS predicts your solar production. Open-Meteo works straight away and is free. Solcast and Forecast.Solar are other services that need an account or key, which you add to your secrets file. With Solcast the panel angle and direction come from your Solcast account, so the wizard does not ask for them.",
        options: WEATHER_OPTIONS,
      },
      {
        key: "sensor_power_photovoltaics",
        label: "Solar power sensor",
        help: "The sensor with your current solar production. Only sensors that measure in watts (W) or kilowatts (kW) are listed.",
        signNote: "Production must be a positive number (0 at night). If your sensor shows production as negative, flip it with a template sensor.",
        tip: "The sensor in Home Assistant that shows how much power your panels produce right now, in watts. It is often named after your inverter. Not in the list? Pick \"Another sensor\" and type its name.",
        type: "text",
        entity: { domain: "sensor", unit: "W,kW" },
      },
      { key: "surface_tilt", label: "Panel tilt", type: "number", unit: "°", min: 0, max: 90, step: 1, list: true, visible: needsPanelAngles,
        tip: "The angle of your panels from flat: 0° is flat, 90° is upright. A normal roof is about 30° to 40°. Open-Meteo only gives the weather and Forecast.Solar needs the angle too, so EMHASS needs this to work out your solar production." },
      { key: "surface_azimuth", label: "Panel direction", type: "number", unit: "°", min: 0, max: 360, step: 1, list: true, visible: needsPanelAngles,
        tip: "The compass direction your panels face: 180° is south, 90° east, 270° west, 0° north. Use the direction the panels look at, not the direction of the roof ridge." },
      { key: "modules_per_string", label: "Panels in a row (string)", type: "number", integer: true, min: 1, step: 1, list: true, visible: openMeteo,
        tip: "How many solar panels are connected one after the other in a row (a string). Count the panels on one input of your inverter. With one row, this is simply the number of panels." },
    ],
  },
  {
    id: "battery",
    title: "Home battery",
    intro: "The limits EMHASS must respect when it plans charging and discharging.",
    visible: (a) => a.set_use_battery === true,
    fields: [
      { key: "battery_nominal_energy_capacity", label: "Capacity", type: "number", unit: "Wh", min: 1, step: 100,
        tip: "The total energy your battery can store, in watt-hours (Wh). 10 kWh is 10000 Wh. You find it in the battery's specification or app." },
      { key: "battery_charge_power_max", label: "Maximum charge power", type: "number", unit: "W", min: 1, step: 50,
        tip: "The most power the battery can take in while charging, in watts (W). See the battery's specification." },
      { key: "battery_discharge_power_max", label: "Maximum discharge power", type: "number", unit: "W", min: 1, step: 50,
        tip: "The most power the battery can deliver, in watts (W). See the battery's specification." },
      { key: "battery_minimum_state_of_charge", label: "Never discharge below", type: "number", unit: "%", min: 0, max: 100, step: 1, scale: 100,
        tip: "EMHASS will not plan the battery below this level. A higher value keeps a reserve and is gentler on the battery." },
      { key: "battery_maximum_state_of_charge", label: "Never charge above", type: "number", unit: "%", min: 0, max: 100, step: 1, scale: 100,
        tip: "EMHASS will not plan the battery above this level. 100% uses its whole capacity; a lower value can be gentler on the battery." },
    ],
  },
  {
    id: "consumption",
    title: "Home consumption",
    intro: "EMHASS needs the power your home uses, without the loads that EMHASS controls itself.",
    callout: [
      "Do not pick your raw total house consumption.",
      "The sensor must show your household consumption without the loads that EMHASS controls itself (for example an EV charger, heat pump or boiler that it schedules) and without your battery. EMHASS plans those loads and the battery itself and adds them back. If your sensor already contains them, they are counted twice and the plan will be wrong.",
      "Example: the house uses 3000 W in total, and 1800 W of that is an EV charger that EMHASS controls. The sensor must show 1200 W.",
      "If EMHASS controls no loads at all, leave that part out: your consumption without the battery is the right sensor.",
    ],
    fields: [
      {
        key: "sensor_power_load_no_var_loads",
        label: "Home power sensor (without the loads EMHASS controls)",
        help: "Household consumption without the battery and without the loads EMHASS controls, in watts. Only sensors that measure in watts (W) or kilowatts (kW) are listed.",
        signNote: "Consumption must be a positive number. Do not use a sensor that goes negative when you feed power back to the grid.",
        tip: "Take your household power, leave out the battery and subtract the power of every deferrable load you let EMHASS control. Picking the raw total, or the grid power, counts them twice. If you do not have this sensor yet, make it with a template sensor in Home Assistant (example below).",
        type: "text",
        entity: { domain: "sensor", unit: "W,kW" },
      },
    ],
    collapse: "No such sensor yet? Show how to create one",
    info: [
      "Create a template sensor in Home Assistant, then pick it above. It calculates: grid import - grid export + solar production - battery power - the loads that EMHASS controls.",
      "Replace the sensor names with yours and delete the lines you do not have (no solar, no battery, no controlled loads). The battery power must be positive while charging: if yours is positive while discharging, change the minus in front of it into a plus.",
    ],
    example:
      "template:\n  - sensor:\n      - name: \"House power for EMHASS\"\n        unit_of_measurement: \"W\"\n        device_class: power\n        state_class: measurement\n        availability: >\n          {{ has_value('sensor.grid_import_power') and has_value('sensor.grid_export_power')\n             and has_value('sensor.solar_power') and has_value('sensor.battery_power')\n             and has_value('sensor.ev_charger_power') }}\n        state: >\n          {{ (states('sensor.grid_import_power') | float(0)\n              - states('sensor.grid_export_power') | float(0)\n              + states('sensor.solar_power') | float(0)\n              - states('sensor.battery_power') | float(0)\n              - states('sensor.ev_charger_power') | float(0)) | round(0) }}\n",
  },
  {
    id: "prices",
    title: "Electricity prices",
    intro: "Use the same price for both if you pay a flat rate.",
    // With a dynamic contract the prices come from the sensor, so only a separate sell price is asked
    visible: (a, config) => {
      if (a.dynamic_contract === true) {
        if (a.separate_feed_in === true) {
          return a.change_feed_in === true && a.export_price_source === "constant";
        }
        return a.feed_in_from_sensor === false;
      }
      return ["hp_hc_periods", "sensor"].includes(config.load_cost_forecast_method) || a.separate_feed_in === true;
    },
    fields: [
      { key: "load_peak_hours_cost", label: "Price during peak hours", type: "number", unit: "per kWh", step: 0.0001, visible: usesPeakOffpeakPrices,
        tip: "What you pay per kWh during peak hours, including taxes and fees, in your own currency. If you pay one flat rate, use the same price for peak and off-peak." },
      { key: "load_offpeak_hours_cost", label: "Price during off-peak hours", type: "number", unit: "per kWh", step: 0.0001, visible: usesPeakOffpeakPrices,
        tip: "What you pay per kWh outside the peak hours, in the same currency. The peak hours themselves are set on the configuration page." },
      {
        key: "change_fixed_feed_in",
        label: "Replace my export price sensor with a fixed price",
        type: "bool",
        uiOnly: true,
        rerender: true,
        visible: (a) => a.dynamic_contract !== true && a.separate_feed_in === true,
        tip: "Leave this off to keep your existing export price sensor as it is. Turn it on only if you want to switch to a fixed price per kWh.",
      },
      { key: "photovoltaic_production_sell_price", label: "Price you get for energy you send back", type: "number", unit: "per kWh", step: 0.0001,
        visible: (a) => a.dynamic_contract === true || a.separate_feed_in !== true || a.change_fixed_feed_in === true,
        tip: "What you are paid per kWh for power you send back to the grid, in the same currency. Use 0 if you get nothing for it." },
    ],
  },
  {
    id: "dynamic",
    title: "Dynamic prices",
    intro: "EMHASS reads your prices from a sensor in Home Assistant, every time it makes a plan.",
    visible: (a) => a.dynamic_contract === true,
    fields: [
      {
        key: "load_cost_forecast_sensor",
        label: "Price sensor",
        help: "The sensor of your energy supplier or price integration with today's and tomorrow's prices.",
        tip: "The sensor must hold the prices as a list in an attribute, each entry with a start time and a price. Not in the list? Pick \"Another sensor\" and type its name.",
        type: "text",
        entity: { domain: "sensor" },
      },
      { key: "feed_in_from_sensor", label: "Use the same sensor for the price I get for energy I send back", type: "bool", uiOnly: true, rerender: true, visible: (a) => a.separate_feed_in !== true,
        tip: "Leave this on if you get the market price for the energy you send back. Turn it off if you get a fixed price: the wizard then asks for it." },
      {
        key: "change_feed_in",
        label: "Change the price setting for energy I send back",
        type: "bool",
        uiOnly: true,
        rerender: true,
        visible: (a) => a.separate_feed_in === true,
        tip: "Leave this off to keep your existing export price sensor as it is. Turn it on to pick another sensor, share your import sensor, or switch to a fixed price.",
      },
      {
        key: "export_price_source",
        label: "Price source for energy I send back",
        type: "select",
        uiOnly: true,
        rerender: true,
        visible: (a) => a.separate_feed_in === true && a.change_feed_in === true,
        options: [
          { value: "separate_sensor", label: "Another price sensor in Home Assistant" },
          { value: "same_sensor", label: "Same sensor as my import price" },
          { value: "constant", label: "Fixed price per kWh" },
        ],
        tip: "Choose whether to keep using a separate export sensor, reuse your import price sensor, or enter a fixed price on the next step.",
      },
      {
        key: "production_price_forecast_sensor",
        label: "Export price sensor",
        help: "The sensor with today's and tomorrow's prices for energy you send back to the grid.",
        tip: "The sensor must hold the prices as a list in an attribute, each entry with a start time and a price. Not in the list? Pick \"Another sensor\" and type its name.",
        type: "text",
        entity: { domain: "sensor" },
        visible: (a) => a.separate_feed_in === true && a.change_feed_in === true && a.export_price_source === "separate_sensor",
      },
    ],
    info: [
      "Tomorrow's prices often arrive around 13:00. Until they are there, EMHASS keeps the last known price.",
      "Prices that your automation passes in a request (load_cost_forecast and prod_price_forecast) still take priority over the sensor.",
    ],
    link: {
      href: "https://emhass.readthedocs.io/en/latest/passing_data.html",
      text: "Read how to pass prices to EMHASS",
    },
  },
  {
    id: "device",
    title: "A device to schedule (optional)",
    intro:
      "EMHASS can pick the cheapest or sunniest moments to run a device, for example a dishwasher, a heat pump or an EV charger. " +
      "Add one now and your first optimization gives you a real schedule.",
    fields: [
      { key: "starter_load", label: "Add a device for EMHASS to schedule", type: "bool", uiOnly: true, rerender: true, visible: (a) => a.no_devices !== true,
        tip: "Leave this off to keep the devices already in your settings (they are listed below). You can add or change devices later on the configuration page." },
      { key: "no_devices", label: "I have no devices for EMHASS to schedule", type: "bool", uiOnly: true, rerender: true, visible: (a) => a.has_devices === true && !starterOn(a),
        tip: "A new installation has an example device in its settings, and EMHASS counts its power in every plan. Tick this to plan without any devices. You can add one later." },
      { key: "starter_name", label: "Name of the device", type: "text", uiOnly: true, optional: true, visible: starterOn,
        tip: "A name like Boiler makes EMHASS publish this device as sensor.p_boiler. Leave it empty to keep the numbered sensor, sensor.p_deferrable0." },
      { key: "starter_power", label: "Power of the device", type: "number", uiOnly: true, unit: "W", min: 1, max: 100000, step: 1, visible: starterOn,
        tip: "How much power the device uses while it runs, in watts. A dishwasher is about 2000 W, a 16 A single-phase EV charger about 3700 W." },
      { key: "starter_hours", label: "Hours it has to run in total", type: "number", uiOnly: true, unit: "hours", min: 0.25, max: 24, step: 0.25, visible: starterOn,
        tip: "The total running time EMHASS has to find for it, not necessarily in one go. It must be a multiple of your time step (30 minutes unless you changed it), for example 2.5." },
    ],
    info: [
      "EMHASS plans this device itself, so your home power sensor from the previous step must not include its power.",
    ],
    details: {
      visible: starterOn,
      summary: "How does the device switch on and off? (needs one automation)",
      info: [
        "EMHASS only makes the plan. It does not switch anything itself. After the plan is published, Home Assistant has a sensor called sensor.p_deferrable0 with the power EMHASS wants right now: 0 when the device must be off, above 0 when it must run. If you give the device a name, the sensor uses it instead (Boiler becomes sensor.p_boiler): put that sensor name in the automation below.",
        "To act on it, create one automation in Home Assistant that turns your device on or off when that sensor changes. Replace switch.my_device with the switch or plug of your device. The sensor only exists after the first plan is published; the next steps show how that happens.",
      ],
      example:
        'alias: "EMHASS: switch the scheduled device"\ntrigger:\n  - platform: state\n    entity_id: sensor.p_deferrable0\naction:\n  - service: >\n      {{ \'homeassistant.turn_on\' if states(\'sensor.p_deferrable0\') | float(0) > 0.1\n         else \'homeassistant.turn_off\' }}\n    target:\n      entity_id: switch.my_device\nmode: single\n',
    },
  },
  {
    id: "schedule",
    title: "Run by itself",
    intro:
      "EMHASS can make a new plan every day and share it with Home Assistant, without any commands or automations for that in Home Assistant.",
    fields: [
      { key: "scheduler_enabled", label: "Let EMHASS make and share a plan every day", type: "bool", rerender: true,
        tip: "EMHASS then starts by itself at the time you choose, and keeps the values in Home Assistant up to date in between. Leave it off if you want Home Assistant to start EMHASS: the last page then shows the commands and the automation for that." },
      { key: "scheduler_dayahead_time", label: "Time to make the plan", type: "time", visible: schedulerOn,
        help: "With dynamic prices, choose a time after tomorrow's prices have arrived, often around 13:00.",
        tip: "The local time at which EMHASS makes the plan, once a day. A plan is not made up for if EMHASS was not running at that time." },
      { key: "mpc_on", label: "Also update the plan during the day (MPC)", type: "bool", uiOnly: true, rerender: true, visible: mpcAsked,
        tip: "The daily plan assumes your battery starts at its target level. With this on, EMHASS also makes a fresh plan several times a day, from the real battery level and the latest forecasts. This is called MPC (model predictive control)." },
      { key: "scheduler_mpc_interval", label: "Update the plan every", type: "number", integer: true, unit: "minutes", min: 1, max: 1440, step: 1, visible: mpcOn,
        tip: "30 means at every full and half hour. Every update takes some computing time, so use a longer interval on a small computer." },
      { key: "sensor_battery_state_of_charge", label: "Battery level sensor", type: "text", list: true, visible: (a) => mpcOn(a) && a.set_use_battery === true, entity: { domain: "sensor", unit: "%" },
        help: "The sensor with the current level of your battery in percent. Only sensors that measure in % are listed.",
        tip: "EMHASS starts every update from this level. If it cannot read the sensor, it skips that update and keeps the plan it has." },
    ],
    details: {
      visible: schedulerOn,
      summary: "Do you already have automations that start EMHASS?",
      info: [
        "Turn off the automations that start an optimization or publish-data once this is on. Otherwise both make plans, and they can replace each other's.",
        "Keep the automations that switch your devices or battery: EMHASS only makes the plan.",
      ],
    },
  },
  { id: "review", title: "Review and save", fields: [] },
];

const ALL_FIELDS = STEPS.flatMap((step) => step.fields);

// Open-Meteo gives the weather only: EMHASS calculates the production from the panel settings.
function openMeteo(answers) {
  return answers.weather_forecast_method === "open-meteo";
}

// Open-Meteo and Forecast.Solar both need the angle and direction of the panels.
function needsPanelAngles(answers) {
  return openMeteo(answers) || answers.weather_forecast_method === "solar.forecast";
}

// What to do in the secrets file for the weather services that need an account or a number.
function secretsHelp(answers) {
  const where = (names) =>
    `Add ${names} to your secrets file (secrets_emhass.yaml) and restart EMHASS. In the Home Assistant add-on there is no such file: fill in the matching add-on options instead (Settings > Add-ons > EMHASS > Configuration).`;
  if (answers.weather_forecast_method === "solcast") {
    return {
      title: "What to do for Solcast",
      lines: [
        "1. Make an account at solcast.com and add your solar panels there as a rooftop site. The free hobbyist plan is enough.",
        "2. Copy your API key (in your Solcast account settings) and the ID of your rooftop site.",
        `3. ${where("these two lines")} The add-on options are called optional_solcast_api_key and optional_solcast_rooftop_id. The panel angle and direction come from your Solcast site.`,
      ],
      example: 'solcast_api_key: "your-solcast-api-key"\nsolcast_rooftop_id: "your-rooftop-id"\n',
    };
  }
  if (answers.weather_forecast_method === "solar.forecast") {
    return {
      title: "What to do for Forecast.Solar",
      lines: [
        "1. Find the peak power of all your solar panels together in kW (kWp). It is on the data sheet or the installer's papers. For example 10 panels of 400 W is 4 kWp. Forecast.Solar needs no account.",
        `2. ${where("this line")} The add-on option is called optional_solar_forecast_kwp. Fill in the angle and direction of the panels below.`,
      ],
      example: "solar_forecast_kwp: 4\n",
    };
  }
  return null;
}

function starterOn(answers) {
  return answers.starter_load === true;
}

function schedulerOn(answers) {
  return answers.scheduler_enabled === true;
}

// The wizard offers updates during the day with a battery, as without one they add little, and
// while the settings have them on, so they can be turned off.
function mpcAsked(answers) {
  return schedulerOn(answers) && (answers.set_use_battery === true || answers.mpc_scheduled === true);
}

function mpcOn(answers) {
  return mpcAsked(answers) && answers.mpc_on === true;
}

// Whether to suggest updates during the day: a choice already in the settings stays. With devices
// to schedule it is not suggested, as every update plans their full hours again, unless a sensor
// shows how long each has run.
function suggestedMpc(answers, config) {
  if (Number(config.scheduler_mpc_interval) > 0) return true;
  if (config.scheduler_enabled === true) return false;
  return unmeasuredDevices({ ...config, ...devicePatch(answers, config) }).length === 0;
}

// The warning about updates during the day for devices EMHASS schedules without a sensor that
// shows how long they have run, or null without such devices.
function mpcWarning(answers, config) {
  const devices = unmeasuredDevices({ ...config, ...devicePatch(answers, config) });
  if (!mpcAsked(answers) || !devices.length) return null;
  return {
    title: "Be careful with updates during the day: your plan has a device to schedule",
    lines: [
      `Your settings plan ${devices.join(" and ")}. EMHASS does not know how long a device has already run today, so every update plans its full hours again. The device can then run much longer than you want.`,
      "Leave the updates off if EMHASS switches this device, or first set its power sensor or switch under sensor_deferrable_loads on the configuration page: EMHASS then plans only the hours that are left. This does not work for a device with a power profile.",
      "If you have no such device, go back to the step about devices and tick \"I have no devices for EMHASS to schedule\".",
    ],
  };
}

// The time to suggest for the daily plan. A time the user set stays; the default moves to after
// tomorrow's prices have arrived with a dynamic contract.
function suggestedPlanTime(answers, config) {
  const stored = config.scheduler_dayahead_time ?? DEFAULT_PLAN_TIME;
  if (config.scheduler_enabled === true || stored !== DEFAULT_PLAN_TIME) return stored;
  return answers.dynamic_contract === true ? DYNAMIC_PLAN_TIME : DEFAULT_PLAN_TIME;
}

function usesPeakOffpeakPrices(answers, config) {
  if (answers.dynamic_contract === true) return false;
  return !config || ["hp_hc_periods", "sensor"].includes(config.load_cost_forecast_method);
}

function visibleFields(step, answers, config) {
  return step.fields.filter((field) => !(answers.kept || []).includes(field.key) && (!field.visible || field.visible(answers, config)));
}

// The fields of a step that hold a value per battery, which the wizard leaves alone.
function keptFields(step, answers) {
  return step.fields.filter((field) => (answers.kept || []).includes(field.key) && (!field.visible || field.visible(answers)));
}

function fieldByKey(key) {
  return ALL_FIELDS.find((field) => field.key === key);
}

function visibleSteps(answers, config) {
  const steps = STEPS.filter((step) => !step.visible || step.visible(answers, config));
  // With a dynamic contract the explanation of the prices comes before the remaining price question
  const dynamic = steps.findIndex((step) => step.id === "dynamic");
  const prices = steps.findIndex((step) => step.id === "prices");
  if (dynamic > prices && prices >= 0) [steps[prices], steps[dynamic]] = [steps[dynamic], steps[prices]];
  return steps;
}

// The panel settings the wizard asks for when the settings hold one roof (a list of one value).
const ROOF_KEYS = ["surface_tilt", "surface_azimuth", "modules_per_string"];

// The value the settings hold for a field: the single item of a one-roof list.
function configValue(field, config) {
  const value = config[field.key];
  return field.list && Array.isArray(value) ? value[0] : value;
}

// The page value of a config value (a fraction becomes a percentage).
function toAnswer(field, value) {
  if (field.type === "number" && typeof value === "number") {
    return Math.round(value * (field.scale || 1) * 1e6) / 1e6;
  }
  return value;
}

// The log lines of a failed optimization (the reply body is a JSON list of them, or plain text).
function logLines(body) {
  try {
    const parsed = JSON.parse(body);
    if (Array.isArray(parsed)) return parsed.filter((line) => typeof line === "string");
  } catch (error) {
    // not JSON: use it as text
  }
  return String(body).split("\n").filter(Boolean);
}

// Plain-language tips for the common reasons a first optimization fails, from its log lines.
// Each pattern is a phrase EMHASS logs for that problem; more than one tip can apply.
function optimizationHints(lines) {
  const log = lines.join("\n");
  const has = (pattern) => pattern.test(log);
  const hints = [];
  const refused = has(/TOKEN\/KEY is invalid|HTTP 40[13]|Unauthorized/i);
  if (refused) {
    hints.push("Home Assistant refused the access token. Create a new long-lived access token in your Home Assistant profile and put it in the add-on options or your secrets file.");
  } else if (has(/Unable to obtain configuration from Home Assistant|Network error connecting to Home Assistant|Unable to access Home Assistant|Unable to read the states/i)) {
    hints.push("EMHASS cannot reach Home Assistant. Check the URL and token in the add-on options or the secrets file. The first step of the wizard shows whether the connection works.");
  }
  if (has(/None of the recorded states|must be a plain number/i)) {
    hints.push("The home power sensor reports something that is not a plain number, for example text or a unit inside the state. Pick a sensor whose state is only a number, in watts.");
  } else if (has(/history data|No history|history rows|stopped reporting|load history is rejected|not numbers|missing values|No live state|history of|history is not used/i)) {
    hints.push("The history of a sensor in Home Assistant is too short or has gaps. A new sensor needs a few days of recorded data, so wait a day or two. Also check that the sensor name is right, that it is not excluded from the Home Assistant recorder, and that it is not often unavailable or unknown.");
  }
  if (has(/Solcast/i)) {
    hints.push("Solcast did not give a forecast. Check the API key and rooftop ID in your secrets, and that you have not used up your daily limit.");
  } else if (has(/Open-Meteo|forecast\.solar/i)) {
    hints.push("The weather forecast could not be fetched. Check that EMHASS has internet access and try again in a minute. With Forecast.Solar, also check the kWp in your secrets.");
  }
  return hints;
}

// Interpret the JSON reply of POST /api/v1/dry-run/dayahead-optim for the setup wizard.
function dryRunOutcome(httpStatus, body) {
  const warnings = Array.isArray(body?.warnings) ? body.warnings.filter((line) => typeof line === "string") : [];
  const errors = Array.isArray(body?.errors) ? body.errors.filter((line) => typeof line === "string") : [];
  const status = body?.status;
  const hints = optimizationHints([...warnings, ...errors]);
  const noSavedForecast = warnings.some((line) => /Dry run: no usable .+ forecast has been saved/i.test(line));
  if (httpStatus === 200 && status === "ok") {
    const steps = Array.isArray(body?.plan) ? body.plan.length : null;
    const planText = steps === null ? "A plan solved cleanly" : `A ${steps}-step plan solved cleanly`;
    const messages = [
      `${planText} with your saved settings. No existing live plan was replaced and nothing was published.`,
    ];
    if (warnings.length) messages.push(`Note: ${warnings.join(" ")}`);
    return { kind: "success", messages };
  }
  if (httpStatus === 200 && (status === "infeasible" || status === "error")) {
    const reason = body?.run_record?.error_message || errors.join(" ");
    return {
      kind: "error",
      messages: [
        status === "infeasible"
          ? "The dry run found no feasible plan with your saved settings. Any existing live plan was left untouched."
          : "The dry run finished with a solver error. Any existing live plan was left untouched.",
        ...(hints.length ? hints : []),
        ...(reason ? [`Technical detail: ${reason}`] : []),
      ],
    };
  }
  if (httpStatus === 400 && noSavedForecast) {
    return {
      kind: "warn",
      messages: [
        "No saved weather forecast is available yet, so the dry run could not validate solar production. " +
          "Dry runs do not call external weather services; run a live optimization once to fetch and cache forecast data. " +
          "Any existing live plan was left untouched.",
      ],
    };
  }
  if (httpStatus === 429) {
    return {
      kind: "warn",
      messages: ["Another dry run is already running. Wait a moment and try again. Any existing live plan was left untouched."],
    };
  }
  return {
    kind: "error",
    messages: [
      "The dry run did not finish. Any existing live plan was left untouched.",
      ...(hints.length ? hints : ["Check the sensor names and the Home Assistant connection, then try again."]),
      ...(errors.length ? [`Technical detail: ${errors.slice(-2).join(" ")}`] : []),
    ],
  };
}

// Whether the settings configure a separate export tariff sensor that should be kept
// unless the user explicitly chooses to change it.
function hasSeparateFeedInSensor(config) {
  if (config.production_price_forecast_method !== "sensor") return false;
  const feedInSensor = String(config.production_price_forecast_sensor || "").trim();
  if (feedInSensor === "") return false;
  if (config.load_cost_forecast_method !== "sensor") return true;
  const loadSensor = String(config.load_cost_forecast_sensor || "").trim();
  if (feedInSensor !== loadSensor) return true;
  return (
    JSON.stringify(config.production_price_forecast_sensor_attributes) !==
    JSON.stringify(config.load_cost_forecast_sensor_attributes)
  );
}

// The text of the connection banner on the first step, from the /ha-status answer
// (null when the answer could not be read at all).
function haStatusMessage(status) {
  const state = status?.state;
  if (state === "connected") {
    const parts = ["Home Assistant is reachable."];
    if (status.time_zone) parts.push(`Time zone: ${status.time_zone}.`);
    if (typeof status.latitude === "number" && typeof status.longitude === "number") {
      parts.push(`Location: ${status.latitude}, ${status.longitude}.`);
    }
    return { kind: "ok", text: parts.join(" ") };
  }
  if (state === "not_configured") {
    return {
      kind: "warn",
      text: "No Home Assistant URL or token is set, so EMHASS cannot read your sensors. You can still finish the wizard; type the sensor names yourself. Add the URL and token in your add-on options or secrets file to fix this.",
    };
  }
  return {
    kind: "warn",
    text: "Home Assistant could not be reached. Check the URL and token in your add-on options or secrets file. You can still finish the wizard; type the sensor names yourself.",
  };
}

// The name of the first device in the settings, "" without one.
function firstLoadName(config) {
  const name = (config.deferrable_load_names || [])[0];
  return typeof name === "string" ? name : "";
}

// The power sensor of the first device, as EMHASS names it (load_name_slug in utils.py).
function starterSensor(name) {
  const slug = String(name).normalize("NFKD").replace(/[^\x00-\x7f]/g, "")
    .toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
  return `sensor.p_${slug || "deferrable0"}`;
}

function initialAnswers(config) {
  const answers = {};
  for (const field of ALL_FIELDS) {
    answers[field.key] = field.uiOnly ? false : toAnswer(field, configValue(field, config));
  }
  // The starter device starts from the first device in the settings
  const first = (key, fallback) => (Array.isArray(config[key]) && Number.isFinite(config[key][0]) ? config[key][0] : fallback);
  answers.has_devices = plannedDevices(config).length > 0;
  answers.starter_name = firstLoadName(config);
  answers.starter_power = first("nominal_power_of_deferrable_loads", 3000) || 3000;
  answers.starter_hours = first("operating_hours_of_each_deferrable_load", 2) || 2;
  answers.time_step_minutes = Number(config.optimization_time_step) || 30;
  answers.mpc_scheduled = Number(config.scheduler_mpc_interval) > 0;
  answers.scheduler_mpc_interval = Number(config.scheduler_mpc_interval) || DEFAULT_MPC_MINUTES;
  // Open-Meteo works without an account: suggest it while the settings hold no known method
  if (!WEATHER_OPTIONS.some((option) => option.value === answers.weather_forecast_method)) {
    answers.weather_forecast_method = "open-meteo";
  }
  // A price sensor in the settings means a dynamic contract
  answers.dynamic_contract = config.load_cost_forecast_method === "sensor";
  answers.feed_in_from_sensor = config.production_price_forecast_method === "sensor" || !answers.dynamic_contract;
  // Separate export sensor settings stay as they are unless the user opts in to change them
  answers.separate_feed_in = hasSeparateFeedInSensor(config);
  answers.change_feed_in = false;
  answers.change_fixed_feed_in = false;
  answers.export_price_source = "separate_sensor";
  // A number the settings hold per battery (a list) is kept as it is: the wizard asks for one value
  // (several roofs keep the three panel settings together, as their lists must stay the same length)
  const severalRoofs = ROOF_KEYS.some((key) => Array.isArray(config[key]) && config[key].length > 1);
  const severalBatteries = Number(config.number_of_batteries) > 1;
  answers.kept = ALL_FIELDS.filter((field) => {
    if (field.key === "sensor_battery_state_of_charge") return severalBatteries || (Array.isArray(config[field.key]) && config[field.key].length > 1);
    if (field.type !== "number" || field.uiOnly || !Array.isArray(config[field.key])) return false;
    return !field.list || severalRoofs;
  }).map((field) => field.key);
  return answers;
}

// Whether a number of hours is a whole number of optimization time steps.
function isWholeSteps(hours, minutes) {
  const steps = (hours * 60) / minutes;
  return Math.abs(steps - Math.round(steps)) < 1e-6;
}

// Plain-language problems with the answers of one step; an empty list means it is fine.
function validateStep(step, answers, config) {
  const problems = [];
  for (const field of visibleFields(step, answers, config)) {
    const value = answers[field.key];
    if (field.type === "number") {
      if (typeof value !== "number" || !Number.isFinite(value)) {
        problems.push(`${field.label}: enter a number.`);
      } else if (field.integer && !Number.isInteger(value)) {
        problems.push(`${field.label}: enter a whole number.`);
      } else if (field.min !== undefined && value < field.min) {
        problems.push(`${field.label}: must be at least ${field.min}.`);
      } else if (field.max !== undefined && value > field.max) {
        problems.push(`${field.label}: must be at most ${field.max}.`);
      } else if (field.key === "starter_hours" && !isWholeSteps(value, answers.time_step_minutes)) {
        problems.push(`${field.label}: use a multiple of your time step of ${answers.time_step_minutes} minutes, for example ${(answers.time_step_minutes * 5) / 60}.`);
      }
    } else if (field.type === "text" && !field.optional && !String(value || "").trim()) {
      problems.push(`${field.label}: this cannot be empty.`);
    }
  }
  // Without a time there is no daily plan; that is fine only when MPC runs are scheduled
  if (step.id === "schedule" && schedulerOn(answers) && !answers.scheduler_dayahead_time && !mpcOn(answers)) {
    problems.push("Time to make the plan: enter a time, for example 05:30.");
  }
  if (step.id === "battery" && problems.length === 0) {
    if (answers.battery_minimum_state_of_charge >= answers.battery_maximum_state_of_charge) {
      problems.push("The lowest battery level must be below the highest one.");
    }
  }
  return problems;
}

// The config keys to change: the yes/no answers, plus the fields of every step that applies.
function buildConfigPatch(answers, config) {
  const patch = {};
  for (const step of visibleSteps(answers, config)) {
    for (const field of visibleFields(step, answers, config)) {
      if (field.uiOnly) continue;
      let value = answers[field.key];
      if (field.type === "number") {
        value = Math.round((value / (field.scale || 1)) * 1e6) / 1e6;
        if (field.list && Array.isArray(config[field.key])) value = [value];
      } else if (field.type === "text") {
        value = String(value).trim();
        if (field.list && Array.isArray(config[field.key])) value = [value];
      }
      patch[field.key] = value;
    }
  }
  Object.assign(patch, priceMethodPatch(answers, config));
  Object.assign(patch, devicePatch(answers, config));
  // Keeps the published values up to date between two plans, as nothing else publishes them
  if (schedulerOn(answers)) patch.continual_publish = true;
  if (mpcAsked(answers) && !mpcOn(answers) && Number(config.scheduler_mpc_interval) > 0) patch.scheduler_mpc_interval = 0;
  return patch;
}

function copyImportAttributes(patch, config) {
  if (config.load_cost_forecast_sensor_attributes !== undefined) {
    patch.production_price_forecast_sensor_attributes = Array.isArray(config.load_cost_forecast_sensor_attributes)
      ? config.load_cost_forecast_sensor_attributes.slice()
      : config.load_cost_forecast_sensor_attributes;
  }
}

// The price methods: "sensor" for a dynamic contract, and back to the fixed prices when the
// settings read a sensor and the contract is not dynamic.
function priceMethodPatch(answers, config) {
  const sensor = String(answers.load_cost_forecast_sensor || "").trim();
  if (answers.dynamic_contract === true) {
    const patch = { load_cost_forecast_method: "sensor" };
    if (answers.separate_feed_in === true) {
      if (answers.change_feed_in !== true) {
        // leave the existing export tariff sensor and attributes untouched
      } else if (answers.export_price_source === "same_sensor") {
        patch.production_price_forecast_method = "sensor";
        patch.production_price_forecast_sensor = sensor;
        copyImportAttributes(patch, config);
      } else if (answers.export_price_source === "constant") {
        patch.production_price_forecast_method = "constant";
      } else {
        patch.production_price_forecast_method = "sensor";
        patch.production_price_forecast_sensor = String(answers.production_price_forecast_sensor || "").trim();
      }
    } else if (answers.feed_in_from_sensor === true) {
      patch.production_price_forecast_method = "sensor";
      patch.production_price_forecast_sensor = sensor;
      copyImportAttributes(patch, config);
    } else {
      // The fixed sell price asked for in the prices step is only used with the constant method
      patch.production_price_forecast_method = "constant";
    }
    return patch;
  }
  const patch = {};
  if (config.load_cost_forecast_method === "sensor") patch.load_cost_forecast_method = "hp_hc_periods";
  if (
    config.production_price_forecast_method === "sensor" &&
    (answers.separate_feed_in !== true || answers.change_fixed_feed_in === true)
  ) {
    patch.production_price_forecast_method = "constant";
  }
  return patch;
}

// The settings the wizard would write that another page changed since this one opened.
function changedKeys(patch, opened, fresh) {
  const keys = Object.keys(patch);
  if (
    "production_price_forecast_sensor_attributes" in patch &&
    !keys.includes("load_cost_forecast_sensor_attributes")
  ) {
    keys.push("load_cost_forecast_sensor_attributes");
  }
  return keys.filter((key) => JSON.stringify(fresh[key]) !== JSON.stringify(opened[key]));
}

// Settings the wizard writes without asking for them.
const DERIVED_LABELS = {
  deferrable_load_groups: "Groups of devices with a shared limit",
  continual_publish: "Keep the values in Home Assistant up to date between plans",
  load_cost_forecast_method: "Electricity price source",
  production_price_forecast_method: "Source of the price for energy you send back",
  production_price_forecast_sensor: "Sensor for the price for energy you send back",
  production_price_forecast_sensor_attributes: "Attributes for the price for energy you send back",
};

// The device settings to change: the starter device, no devices at all, or nothing.
function devicePatch(answers, config) {
  if (starterOn(answers)) return starterPatch(answers, config);
  if (answers.no_devices !== true) return {};
  // A group of devices names its members, so without devices it would be refused on save
  const groups = config.deferrable_load_groups;
  return { number_of_deferrable_loads: 0, ...(Array.isArray(groups) && groups.length ? { deferrable_load_groups: [] } : {}) };
}

// The first device of the per-device lists in the settings; the other devices stay as they are
// (EMHASS pads or trims the lists to number_of_deferrable_loads).
function starterPatch(answers, config) {
  const setFirst = (key, value) => {
    const list = Array.isArray(config[key]) ? config[key].slice() : [];
    list[0] = value;
    return list;
  };
  const name = String(answers.starter_name || "").trim();
  return {
    ...(name !== firstLoadName(config) ? { deferrable_load_names: setFirst("deferrable_load_names", name) } : {}),
    number_of_deferrable_loads: Math.max(1, Number(config.number_of_deferrable_loads) || 0),
    nominal_power_of_deferrable_loads: setFirst("nominal_power_of_deferrable_loads", answers.starter_power),
    operating_hours_of_each_deferrable_load: setFirst("operating_hours_of_each_deferrable_load", answers.starter_hours),
  };
}

const STARTER_KEYS = ["number_of_deferrable_loads", "deferrable_load_names", "nominal_power_of_deferrable_loads", "operating_hours_of_each_deferrable_load"];

// The first device in words, for the review table.
function starterSummary(config) {
  const power = (config.nominal_power_of_deferrable_loads || [])[0];
  const hours = (config.operating_hours_of_each_deferrable_load || [])[0];
  const count = Number(config.number_of_deferrable_loads);
  if (Number.isFinite(count) && count < 1) return "none";
  if (Array.isArray(power)) return "a power profile";
  const name = firstLoadName(config);
  return power > 0 && hours > 0 ? `${name ? `${name}: ` : ""}${power} W for ${hours} h` : "none";
}

// The planned devices of which the scheduler cannot see how long they have run today.
function unmeasuredDevices(config) {
  const sensors = config.sensor_deferrable_loads || [];
  const power = config.nominal_power_of_deferrable_loads || [];
  return plannedDevices(config, (i) => !sensors[i] || Array.isArray(power[i]));
}

// The devices the settings plan, in words; only those for which include(index) is true.
function plannedDevices(config, include = () => true) {
  const count = Number(config.number_of_deferrable_loads);
  const power = config.nominal_power_of_deferrable_loads || [];
  const hours = config.operating_hours_of_each_deferrable_load || [];
  const devices = [];
  for (let i = 0; i < (Number.isFinite(count) ? count : 0); i += 1) {
    if (!include(i)) continue;
    // a device can also have a power profile (a list) instead of one power
    if (Array.isArray(power[i])) devices.push(`device ${i} (a power profile)`);
    else if (power[i] > 0 && hours[i] > 0) devices.push(`device ${i} (${power[i]} W for ${hours[i]} h)`);
  }
  return devices;
}

const NO_DEVICES_NOTE = "EMHASS then plans without any devices. The devices in your settings are left out of the plan.";

// The devices the settings already plan, for the device step when the user adds none.
function deviceNote(config) {
  const devices = plannedDevices(config);
  return devices.length
    ? `Your settings already plan ${devices.join(" and ")}. Leave both boxes empty to keep this.`
    : "Your settings plan no devices at the moment, so the first optimization only plans the battery and the solar power.";
}

// What the save changes, as rows for the review step.
function changedRows(config, patch) {
  const rows = [];
  if (STARTER_KEYS.some((key) => key in patch)) {
    const none = patch.number_of_deferrable_loads === 0;
    const before = none ? plannedDevices(config).join(", ") || "none" : starterSummary(config);
    const after = starterSummary({ ...config, ...patch });
    if (before !== after) rows.push({ label: "Device to schedule", before, after });
  }
  const others = Object.keys(patch)
    .filter((key) => !STARTER_KEYS.includes(key))
    .filter((key) => JSON.stringify(config[key]) !== JSON.stringify(patch[key]))
    .map((key) => {
      const field = fieldByKey(key) || { label: DERIVED_LABELS[key], type: typeof patch[key] === "boolean" ? "bool" : "text" };
      const unit = field.unit && field.type === "number" ? ` ${field.unit}` : "";
      const yesNo = (value) => (value ? "Yes" : "No");
      const shown = (value) => (key === "deferrable_load_groups" ? String((value || []).length || "none") : field.type === "bool" ? yesNo(value) : `${toAnswer(field, value)}${unit}`);
      return { label: field.label, before: shown(config[key]), after: shown(patch[key]) };
    });
  return [...others, ...rows];
}

// What the built-in scheduler does with these settings, for the last page.
function scheduleSummary(config) {
  const lines = [];
  if (config.scheduler_dayahead_time) {
    lines.push(`Every day at ${config.scheduler_dayahead_time} it makes a new plan and shares it with Home Assistant.`);
  }
  if (Number(config.scheduler_mpc_interval) > 0) {
    const start = config.set_use_battery === true ? ", starting from the real level of your battery" : "";
    lines.push(`It also updates the plan every ${config.scheduler_mpc_interval} minutes${start}.`);
  }
  lines.push(
    "In between, it keeps the values in Home Assistant up to date. After a restart of EMHASS that starts again with the next plan, or when you run an optimization yourself.",
    "You do not have to add anything to configuration.yaml for this. If you already have automations that start an optimization or publish-data, turn those off."
  );
  return lines;
}

// Where Home Assistant can reach EMHASS: the address this page was opened on, except for
// "localhost" and the add-on's ingress page, which Home Assistant cannot use.
function emhassBaseUrl(location) {
  const local = ["localhost", "127.0.0.1", "[::1]"].includes(location.hostname);
  if (local || location.pathname.includes("hassio_ingress")) return "http://localhost:5000";
  return `${location.protocol}//${location.host}`;
}

// The rest commands for Home Assistant's configuration.yaml. The token is never written here:
// it comes from secrets.yaml.
function restCommandYaml(baseUrl) {
  const command = (name, action, extra = "") =>
    `  ${name}:\n    url: ${baseUrl}/action/${action}\n    method: POST\n${extra}` +
    "    headers:\n      authorization: !secret emhass_bearer\n      content-type: application/json\n" +
    '    payload: "{}"\n';
  return "rest_command:\n" + command("emhass_dayahead", "dayahead-optim", "    timeout: 120\n") + command("emhass_publish", "publish-data");
}

const SECRETS_YAML = 'emhass_bearer: "Bearer PASTE_YOUR_EMHASS_API_TOKEN_HERE"\n';

// A small automation that uses the two rest commands above. The plan is made once a day (a
// plan made again every few minutes would count the hours a device has to run from scratch
// each time); publishing only shares the existing plan. With dynamic prices the plan is made
// at 13:30, after tomorrow's prices have arrived, and shared every 15 minutes.
function automationYaml(dynamic) {
  return [
    'alias: "EMHASS: plan and publish"',
    "trigger:",
    "  - platform: time",
    `    at: "${dynamic ? DYNAMIC_PLAN_TIME : DEFAULT_PLAN_TIME}:00"`,
    "    id: plan",
    "  - platform: time_pattern",
    `    minutes: "/${dynamic ? 15 : 5}"`,
    "    id: publish",
    "action:",
    "  - choose:",
    "      - conditions:",
    "          - condition: trigger",
    "            id: plan",
    "        sequence:",
    "          - service: rest_command.emhass_dayahead",
    "      - conditions:",
    "          - condition: trigger",
    "            id: publish",
    "        sequence:",
    "          - service: rest_command.emhass_publish",
    "mode: single",
    "",
  ].join("\n");
}

async function requestJson(url, options, timeoutMs = REQUEST_TIMEOUT_MS) {
  const response = await fetch(url, { ...options, signal: AbortSignal.timeout?.(timeoutMs) });
  return response;
}

async function readProblem(response) {
  try {
    const body = await response.json();
    return Array.isArray(body) ? body.join(" ") : String(body);
  } catch (error) {
    // the reply was not JSON: say what the status was
    console.debug("The reply is not JSON", error);
    return `The server answered with status ${response.status}.`;
  }
}

if (typeof document !== "undefined") {
  const state = { config: null, opened: null, answers: null, index: 0, saved: false, saving: false, typed: new Set() };

  const el = (tag, attrs = {}, children = []) => {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(attrs)) {
      if (name === "text") node.textContent = value;
      else node.setAttribute(name, value);
    }
    for (const child of children) node.append(child);
    return node;
  };

  const alertBox = () => document.getElementById("wizard-alert");

  // A block of text to copy. Where the clipboard is not available (a page on plain http that is
  // not localhost), the text is selected so Ctrl+C works.
  function copyBlock(text, label) {
    const code = el("code", { text });
    const status = el("span", { class: "wizard-help", role: "status" });
    const button = el("button", { type: "button", class: "action-btn", text: "Copy" });
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(text);
        status.textContent = "Copied.";
      } catch (error) {
        // no clipboard access: select the text so Ctrl+C works
        console.debug("Copying failed", error);
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
        status.textContent = "Selected. Press Ctrl+C to copy.";
      }
    });
    return el("div", {}, [
      el("pre", { class: "wizard-example", tabindex: "0", "aria-label": label }, [code]),
      el("div", { class: "wizard-copy-row" }, [button, status]),
    ]);
  }

  function showAlert(messages, kind) {
    const box = alertBox();
    box.className = `alert wizard-alert wizard-alert-${kind}`;
    box.replaceChildren(...[messages].flat().map((message) => el("p", { text: message })));
    box.style.display = messages.length ? "block" : "none";
  }

  // Home Assistant sensors, read once per filter (a failed read is tried again next time).
  const entityLists = {};
  function loadEntities(filter) {
    const query = new URLSearchParams(filter).toString();
    entityLists[query] ??= requestJson(`ha-entities?${query}`, { method: "GET" })
      .then((response) => (response.ok ? response.json() : null))
      .then((body) => (body && Array.isArray(body.entities) && body.entities.length ? body.entities : null))
      .catch(() => null)
      .then((list) => {
        if (!list) delete entityLists[query];
        return list;
      });
    return entityLists[query];
  }

  // The connection check runs once; a failed request counts as "unreachable".
  let haStatus;
  function loadHaStatus() {
    haStatus ??= requestJson("ha-status", { method: "GET" })
      .then((response) => (response.ok ? response.json() : null))
      .catch(() => null);
    return haStatus;
  }

  function statusBanner() {
    const box = el("div", { class: "wizard-status", role: "status" }, [el("p", { text: "Checking the connection to Home Assistant…" })]);
    loadHaStatus().then((status) => {
      const { kind, text } = haStatusMessage(status);
      box.className = `wizard-status wizard-status-${kind}`;
      box.replaceChildren(el("p", { text }));
    });
    return box;
  }

  const OTHER_ENTITY = "__other__";
  const PLACEHOLDER_SENSORS = new Set(["sensor.power_photovoltaics", "sensor.power_load_no_var_loads", "sensor.battery_state_of_charge"]);
  const LOAD_NEGATIVE_WARNING =
    "Your settings have load_negative switched on, which means EMHASS expects this sensor to show consumption as a negative number. " +
    "A sensor that follows the advice above is positive, so switch load_negative off on the configuration page (Advanced settings) when you pick one.";

  const KW_WARNING =
    "This sensor reports in kW, but EMHASS expects watts (W). Pick a sensor in W, or make a template sensor that multiplies this one by 1000.";

  // A list of the matching Home Assistant sensors; a text box when the list cannot be read
  // or when the user picks "another sensor".
  function entityPicker(field, id, helpId) {
    const box = el("div", { class: "wizard-entity" });
    const set = (value) => {
      state.answers[field.key] = value;
    };
    // EMHASS expects watts: warn (never block) when the chosen sensor reports kilowatts
    const unitWarning = el("p", { class: "wizard-warning", role: "status" });
    const checkUnit = (list) => {
      const chosen = list.find((entity) => entity.entity_id === state.answers[field.key]);
      unitWarning.textContent = chosen?.unit === "kW" ? KW_WARNING : "";
      unitWarning.style.display = unitWarning.textContent ? "block" : "none";
    };
    const show = (control, ...extra) => {
      control.id = id;
      control.setAttribute("aria-describedby", helpId);
      box.replaceChildren(...extra, control);
      return control;
    };
    const typeIt = (note) => {
      const input = el("input", { type: "text", autocomplete: "off", spellcheck: "false" });
      input.value = state.answers[field.key] ?? "";
      input.addEventListener("input", (event) => {
        state.typed.add(field.key);
        set(event.target.value);
      });
      show(input);
      if (note) box.append(el("p", { class: "wizard-help", text: note }));
      return input;
    };
    show(el("select", { disabled: "" }, [el("option", { text: "Loading your Home Assistant sensors…" })]));
    loadEntities(field.entity).then((list) => {
      if (!list) {
        typeIt("Your sensors could not be read from Home Assistant (or none matched), so type the name, for example sensor.my_power.");
        return;
      }
      const currentValue = String(state.answers[field.key] || "").trim();
      const known = list.some((entity) => entity.entity_id === state.answers[field.key]);
      // A name typed in this wizard stays; any other name that is not among the sensors is most
      // likely the placeholder of a new install (keep non-placeholder configured sensors)
      if (!known && state.typed.has(field.key) && state.answers[field.key]) {
        typeIt("This sensor is not in the list. Check that the name is right.");
        return;
      }
      // The step may have been left while the sensors loaded: then the answer stays as it is
      if (!box.isConnected) return;
      const keepCurrent = !known && currentValue !== "" && !PLACEHOLDER_SENSORS.has(currentValue);
      if (!known && !keepCurrent) set("");
      const select = el("select");
      // The sensors matching the filter, and always the chosen one
      const fill = (query) => {
        const words = query.toLowerCase().split(/\s+/).filter(Boolean);
        const shown = list.filter(
          (entity) =>
            entity.entity_id === state.answers[field.key] ||
            words.every((word) => `${entity.name} ${entity.entity_id}`.toLowerCase().includes(word))
        );
        const options = [el("option", { value: "", text: shown.length || keepCurrent ? "Choose a sensor…" : "No sensor matches" })];
        if (keepCurrent) {
          options.push(el("option", { value: currentValue, text: `${currentValue} (current setting)` }));
        }
        options.push(
          ...shown.map((entity) =>
            el("option", { value: entity.entity_id, text: `${entity.name} (${entity.entity_id})${entity.unit === "kW" ? " - kW" : ""}` })
          ),
          el("option", { value: OTHER_ENTITY, text: "Another sensor (type the name)…" })
        );
        select.replaceChildren(...options);
        select.value = state.answers[field.key];
      };
      fill("");
      const filter =
        list.length > 8
          ? el("input", { type: "search", placeholder: `Type to filter ${list.length} sensors…`, "aria-label": "Filter the sensor list", autocomplete: "off" })
          : null;
      filter?.addEventListener("input", (event) => fill(event.target.value));
      select.addEventListener("change", (event) => {
        if (event.target.value === OTHER_ENTITY) {
          state.typed.add(field.key);
          set("");
          typeIt().focus();
        } else {
          set(event.target.value);
        }
        checkUnit(list);
      });
      show(select, ...(filter ? [filter] : []));
      box.append(unitWarning);
      checkUnit(list);
    });
    return box;
  }

  // A "?" button that shows the field's tip on hover, focus or click, and hides it on Escape.
  function tipButton(field, id) {
    const boxId = `${id}-tip`;
    const button = el("button", { type: "button", class: "wizard-tip", "aria-label": `More about: ${field.label}`, "aria-describedby": boxId, "aria-expanded": "false", text: "?" });
    const box = el("span", { class: "wizard-tipbox", id: boxId, role: "tooltip", text: field.tip });
    const wrap = el("span", { class: "wizard-tip-wrap" }, [button, box]);
    const setOpen = (open) => {
      wrap.classList.toggle("open", open);
      button.setAttribute("aria-expanded", String(open));
      // Keep the box inside the card: hang it from the right edge when it would stick out
      if (open) {
        const card = wrap.closest(".wizard-card") || document.body;
        box.classList.toggle("align-end", wrap.getBoundingClientRect().left + box.offsetWidth > card.getBoundingClientRect().right);
      }
    };
    button.addEventListener("click", () => setOpen(true));
    wrap.addEventListener("mouseenter", () => setOpen(true));
    wrap.addEventListener("mouseleave", () => setOpen(false));
    button.addEventListener("focus", () => setOpen(true));
    button.addEventListener("blur", () => setOpen(false));
    wrap.addEventListener("keydown", (event) => {
      if (event.key === "Escape") setOpen(false);
    });
    return wrap;
  }

  function fieldInput(field) {
    const id = `wizard-${field.key}`;
    const helpId = `${id}-help`;
    const value = state.answers[field.key];
    const onChange = (read) => (event) => {
      state.answers[field.key] = read(event.target);
    };
    let input;
    if (field.type === "bool") {
      input = el("input", { type: "checkbox", id });
      input.checked = value === true;
      input.addEventListener("change", (event) => {
        state.typed.add(field.key);
        state.answers[field.key] = event.target.checked;
        if (field.rerender) render();
      });
    } else if (field.type === "select") {
      input = el("select", { id }, field.options.map((o) => el("option", { value: o.value, text: o.label })));
      input.value = value;
      input.addEventListener("change", (event) => {
        state.answers[field.key] = event.target.value;
        if (field.rerender) render();
      });
    } else if (field.type === "number") {
      input = el("input", { type: "number", id, step: String(field.step || 1) });
      if (field.min !== undefined) input.min = String(field.min);
      if (field.max !== undefined) input.max = String(field.max);
      input.value = value ?? "";
      input.addEventListener("input", onChange((t) => (t.value === "" ? Number.NaN : Number(t.value))));
    } else if (field.type === "time") {
      input = el("input", { type: "time", id });
      input.value = value ?? "";
      input.addEventListener("input", (event) => {
        state.typed.add(field.key);
        state.answers[field.key] = event.target.value;
      });
    } else if (field.entity) {
      input = entityPicker(field, id, helpId);
    } else {
      input = el("input", { type: "text", id, autocomplete: "off", spellcheck: "false" });
      input.value = value ?? "";
      input.addEventListener("input", onChange((t) => t.value));
    }
    const unit = field.unit && field.type === "number" ? el("span", { class: "wizard-unit", text: field.unit }) : null;
    const label = el("label", { for: id, text: field.label });
    const tip = field.tip ? tipButton(field, id) : null;
    const labelRow = tip ? el("div", { class: "wizard-label-row" }, [label, tip]) : label;
    const boolChildren = [input, tip ? labelRow : label];
    const row =
      field.type === "bool"
        ? el("div", { class: "wizard-field wizard-field-bool" }, boolChildren)
        : el("div", { class: "wizard-field" }, [labelRow, el("div", { class: "wizard-control" }, unit ? [input, unit] : [input])]);
    if (field.help) {
      if (!field.entity) input.setAttribute("aria-describedby", helpId);
      row.append(el("p", { class: "wizard-help", id: helpId, text: field.help }));
      if (field.signNote) row.append(el("p", { class: "wizard-help", text: field.signNote }));
      if (field.key === "sensor_power_load_no_var_loads" && state.config.load_negative === true) {
        row.append(el("p", { class: "wizard-warning", role: "status", text: LOAD_NEGATIVE_WARNING }));
      }
    }
    return row;
  }

  function reviewTable() {
    const patch = buildConfigPatch(state.answers, state.config);
    const rows = changedRows(state.config, patch);
    if (!rows.length) {
      return el("p", { text: "Nothing changes: your answers match the settings you already have." });
    }
    const head = el("tr", {}, ["Setting", "Now", "After saving"].map((t) => el("th", { text: t })));
    const body = rows.map((r) => el("tr", {}, [r.label, r.before, r.after].map((t) => el("td", { text: t }))));
    return el("table", { class: "mystyle wizard-review" }, [el("thead", {}, [head]), el("tbody", {}, body)]);
  }

  // Back and Next stay off after saving and while a save is under way.
  function setNavDisabled() {
    document.getElementById("wizard-back").disabled = state.index === 0 || state.saved || state.saving;
    document.getElementById("wizard-next").disabled = state.saved || state.saving;
  }

  function render() {
    const steps = visibleSteps(state.answers, state.config);
    state.index = Math.min(state.index, steps.length - 1);
    const step = steps[state.index];
    const last = state.index === steps.length - 1;
    document.getElementById("wizard-progress").textContent = `Step ${state.index + 1} of ${steps.length}`;
    document.getElementById("wizard-bar").style.width = `${((state.index + 1) / steps.length) * 100}%`;

    if (step.id === "schedule" && !state.typed.has("scheduler_dayahead_time")) {
      state.answers.scheduler_dayahead_time = suggestedPlanTime(state.answers, state.opened);
    }
    if (step.id === "schedule" && !state.typed.has("mpc_on")) state.answers.mpc_on = suggestedMpc(state.answers, state.opened);

    const content = [el("h2", { text: step.title })];
    if (step.intro) content.push(el("p", { class: "wizard-intro", text: step.intro }));
    if (step.id === "welcome") content.push(statusBanner());
    if (step.callout) {
      const [title, ...lines] = step.callout;
      content.push(el("div", { class: "wizard-callout", role: "note" }, [el("strong", { text: title }), ...lines.map((line) => el("p", { text: line }))]));
    }
    for (const field of visibleFields(step, state.answers, state.config)) content.push(fieldInput(field));
    if (step.id === "dynamic" && state.answers.separate_feed_in === true && state.answers.change_feed_in !== true) {
      const exportSensor = String(state.config.production_price_forecast_sensor || "").trim();
      const note = exportSensor
        ? `Your settings read the price for energy you send back from ${exportSensor}. The wizard leaves that sensor as it is unless you tick the option above.`
        : "Your settings read the price for energy you send back from another sensor. The wizard leaves that sensor as it is.";
      content.push(el("p", { class: "wizard-help", text: note }));
    }
    if (step.id === "prices" && state.answers.dynamic_contract !== true && state.answers.separate_feed_in === true && state.answers.change_fixed_feed_in !== true) {
      const exportSensor = String(state.config.production_price_forecast_sensor || "").trim();
      content.push(el("p", { class: "wizard-help", text: `Your settings read the price for energy you send back from ${exportSensor}. The wizard leaves that sensor as it is unless you tick the option above.` }));
    }
    const secrets = step.id === "solar" ? secretsHelp(state.answers) : null;
    if (secrets) {
      content.push(
        el("div", { class: "wizard-callout", role: "note" }, [
          el("strong", { text: secrets.title }),
          ...secrets.lines.map((line) => el("p", { text: line })),
          copyBlock(secrets.example, "Lines for your secrets file"),
        ])
      );
    }
    const warning = step.id === "schedule" ? mpcWarning(state.answers, state.opened) : null;
    if (warning) {
      content.push(el("div", { class: "wizard-callout", role: "note" }, [el("strong", { text: warning.title }), ...warning.lines.map((line) => el("p", { text: line }))]));
    }
    const kept = keptFields(step, state.answers);
    if (kept.length) {
      content.push(el("p", { class: "wizard-help", text: `Kept as in your settings (they hold a value per battery or per roof): ${kept.map((field) => field.label).join(", ")}. Change them on the configuration page.` }));
    }
    if (step.id === "device" && !starterOn(state.answers)) {
      const noDevices = state.answers.no_devices === true;
      content.push(el("p", { text: noDevices ? NO_DEVICES_NOTE : deviceNote(state.config) }));
    }
    // Without devices the advice about their power has nothing to say
    const info = step.id === "device" && state.answers.no_devices === true ? [] : step.info || [];
    const extra = info.map((paragraph) => el("p", { text: paragraph }));
    if (step.example) extra.push(copyBlock(step.example, "Example"));
    // collapse: the extra explanation stays folded until the user asks for it
    if (step.collapse && extra.length) {
      content.push(el("details", { class: "wizard-details" }, [el("summary", { text: step.collapse }), ...extra]));
    } else {
      content.push(...extra);
    }
    if (step.details && (!step.details.visible || step.details.visible(state.answers))) {
      const { summary, info = [], example } = step.details;
      const body = info.map((paragraph) => el("p", { text: paragraph }));
      if (example) body.push(copyBlock(example, "Automation for Home Assistant (Settings > Automations > Edit in YAML)"));
      content.push(el("details", { class: "wizard-details" }, [el("summary", { text: summary }), ...body]));
    }
    if (step.link) {
      content.push(
        el("p", {}, [el("a", { href: step.link.href, target: "_blank", rel: "noopener noreferrer", text: step.link.text })])
      );
    }
    if (last) content.push(reviewTable());
    document.getElementById("wizard-step").replaceChildren(...content);

    document.getElementById("wizard-next").textContent = last ? "Save settings" : "Next";
    setNavDisabled();
    showAlert([], "error");
    document.getElementById("wizard-step").querySelector("input, select")?.focus();
  }

  // The last page when EMHASS starts by itself: nothing to add to Home Assistant for that.
  function scheduledHelp() {
    return [
      el("h3", { text: "EMHASS now runs by itself" }),
      ...scheduleSummary(state.config).map((text) => el("p", { text })),
      el("p", {}, [el("a", { href: "https://emhass.readthedocs.io/en/latest/automations.html#built-in-scheduler", target: "_blank", rel: "noopener noreferrer", text: "Read more about the built-in scheduler" })]),
    ];
  }

  // The last page when Home Assistant starts EMHASS: the commands and the automation for it.
  function homeAssistantHelp() {
    return [
      el("h3", { text: "Last step: let Home Assistant start EMHASS" }),
      el("p", { text: "EMHASS only plans when something asks it to. Home Assistant does that with two small commands. Paste them at the end of your configuration.yaml:" }),
      copyBlock(restCommandYaml(emhassBaseUrl(window.location)), "Rest commands for configuration.yaml"),
      el("p", { text: "They use a secret, so add this line to your secrets.yaml and replace the text after Bearer with your EMHASS API token:" }),
      copyBlock(SECRETS_YAML, "Line for secrets.yaml"),
      el("p", {}, [
        document.createTextNode("Not sure where your token is? "),
        el("a", { href: "https://emhass.readthedocs.io/en/latest/api_authentication.html", target: "_blank", rel: "noopener noreferrer", text: "Read where to find it" }),
        document.createTextNode("."),
      ]),
      el("p", { text: "Then restart Home Assistant. If Home Assistant reaches EMHASS at another address, change the address in the url lines first." }),
      el("h3", { text: "Make it run by itself" }),
      el("p", {
        text: `Add this automation in Home Assistant (Settings > Automations > Create > Edit in YAML). ${
          state.answers.dynamic_contract === true
            ? "Prices for tomorrow arrive around 13:00, so this automation makes the plan at 13:30 and shares it with Home Assistant every 15 minutes."
            : "It makes a new plan every morning at 05:30 and shares it with Home Assistant every 5 minutes. EMHASS plans once a day on purpose: a device then runs for exactly the hours you entered."
        }`,
      }),
      copyBlock(automationYaml(state.answers.dynamic_contract === true), "Automation for Home Assistant"),
      el("p", {}, [el("a", { href: "https://emhass.readthedocs.io/en/latest/automations.html", target: "_blank", rel: "noopener noreferrer", text: "See example automations" })]),
    ];
  }

  async function save() {
    if (state.saving) return;
    state.saving = true;
    setNavDisabled();
    let patch;
    try {
      // Read the settings again, so a change made elsewhere since the page opened is not undone
      const current = await requestJson("get-config", { method: "GET" });
      if (current.status !== 200) throw new Error(await readProblem(current));
      state.config = await current.json();
      // The time step may have changed elsewhere: the device hours must still fit it
      state.answers.time_step_minutes = Number(state.config.optimization_time_step) || 30;
      const device = visibleSteps(state.answers, state.config).findIndex((step) => step.id === "device");
      if (state.answers.starter_load === true && !isWholeSteps(state.answers.starter_hours, state.answers.time_step_minutes)) {
        state.index = device;
        render();
        showAlert([`The time step is now ${state.answers.time_step_minutes} minutes. Change the hours of the device to a multiple of it.`], "error");
        return;
      }
      // Something the wizard writes was changed elsewhere: do not guess which value is right
      patch = buildConfigPatch(state.answers, state.opened);
      const clash = changedKeys(patch, state.opened, state.config);
      if (clash.length) {
        showAlert([`These settings were changed elsewhere since this page opened: ${clash.join(", ")}. Nothing was saved. Reload the page and go through the wizard again.`], "error");
        return;
      }
      const response = await requestJson("set-config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...state.config, ...patch }),
      });
      if (response.status !== 200 && response.status !== 201) {
        showAlert([`The settings were not saved: ${await readProblem(response)}`], "error");
        return;
      }
    } catch (error) {
      showAlert([`Unable to save the settings: ${error.message}. Reload the page to check what is stored.`], "error");
      return;
    } finally {
      state.saving = false;
      setNavDisabled();
    }
    state.saved = true;
    state.config = { ...state.config, ...patch };
    document.getElementById("wizard-nav").hidden = true;
    document.getElementById("wizard-step").replaceChildren(
      el("h2", { text: "All set" }),
      el("p", { text: "Your settings are saved." }),
      ...(schedulerOn(state.answers) ? scheduledHelp() : homeAssistantHelp()),
      ...(state.answers.starter_load === true
        ? [el("p", { text: `${firstLoadName(state.config).trim() || "Your device"} is EMHASS device 0. After the first plan is published, Home Assistant has its planned power as ${starterSensor(firstLoadName(state.config))}: use it to switch the device on and off.` })]
        : []),
      el("h3", { text: "Try it now" }),
      el("div", { class: "wizard-callout", role: "note" }, [
        el("strong", { text: "Live optimization replaces an existing plan" }),
        el("p", {
          text:
            "\"Run first optimization\" generates a live day-ahead optimization plan and may replace an existing operational plan " +
            "(saved results, dashboard plan, and published plan state).",
        }),
        el("p", {
          text:
            "To check your settings without touching an existing plan or publishing anything, use \"Validate settings (dry run)\" first. " +
            "Dry runs do not call external weather services, so they need cached forecast data if solar forecasting is enabled.",
        }),
      ]),
      el("div", { class: "wizard-done-actions" }, [
        el("button", { type: "button", id: "wizard-dry-run", class: "action-btn", text: "Validate settings (dry run)" }),
        el("button", { type: "button", id: "wizard-run", class: "action-btn primary-action", text: "Run first optimization" }),
        el("a", { href: "./", class: "icon icon-btn", text: "Open the dashboard" }),
        el("a", { href: "configuration", class: "icon icon-btn", text: "All settings" }),
      ])
    );
    document.getElementById("wizard-dry-run").addEventListener("click", runDryRun);
    document.getElementById("wizard-run").addEventListener("click", runFirstOptimization);
    showAlert(["Settings saved."], "success");
  }

  function setDoneButtonsDisabled(disabled) {
    for (const id of ["wizard-dry-run", "wizard-run"]) {
      const button = document.getElementById(id);
      if (button) button.disabled = disabled;
    }
  }

  async function runDryRun() {
    setDoneButtonsDisabled(true);
    showAlert(["Running a dry-run validation (your live plan will not be changed)..."], "success");
    try {
      const response = await requestJson("api/v1/dry-run/dayahead-optim", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      }, OPTIMIZATION_TIMEOUT_MS);
      let body = null;
      try {
        body = await response.json();
      } catch (error) {
        console.debug("The dry-run reply is not JSON", error);
      }
      const outcome = dryRunOutcome(response.status, body);
      showAlert(outcome.messages, outcome.kind);
    } catch (error) {
      showAlert([`Unable to run the dry-run validation: ${error.message}. Any existing live plan was left untouched.`], "error");
    }
    setDoneButtonsDisabled(false);
  }

  async function runFirstOptimization() {
    setDoneButtonsDisabled(true);
    showAlert(["Running the optimization, this can take a moment..."], "success");
    try {
      const response = await requestJson("action/dayahead-optim", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      }, OPTIMIZATION_TIMEOUT_MS);
      if (response.status === 200 || response.status === 201) {
        window.location.href = "./";
        return;
      }
      const lines = logLines(await response.text());
      const hints = optimizationHints(lines);
      const technical = lines.filter((line) => line.startsWith("ERROR")).slice(-2).map((line) => line.replace(/^ERROR - [^-]*- /, ""));
      showAlert(
        [
          "The optimization did not finish.",
          ...(hints.length ? hints : ["Check the sensor names and the Home Assistant connection, then try again."]),
          ...(technical.length ? [`Technical detail: ${technical.join(" ")}`] : []),
        ],
        "error"
      );
    } catch (error) {
      showAlert([`Unable to run the optimization: ${error.message}.`], "error");
    }
    setDoneButtonsDisabled(false);
  }

  function next() {
    const steps = visibleSteps(state.answers, state.config);
    const step = steps[state.index];
    const problems = validateStep(step, state.answers, state.config);
    if (problems.length) {
      showAlert(problems, "error");
      return;
    }
    if (state.index === steps.length - 1) {
      void save();
      return;
    }
    state.index += 1;
    render();
  }

  window.addEventListener("DOMContentLoaded", async () => {
    try {
      const response = await requestJson("get-config", { method: "GET" });
      if (response.status !== 200) throw new Error(await readProblem(response));
      state.config = await response.json();
    } catch (error) {
      showAlert([`Unable to read the current settings: ${error.message}`], "error");
      document.getElementById("wizard-nav").hidden = true;
      return;
    }
    state.answers = initialAnswers(state.config);
    state.opened = structuredClone(state.config);
    document.getElementById("wizard-next").addEventListener("click", next);
    document.getElementById("wizard-back").addEventListener("click", () => {
      state.index = Math.max(0, state.index - 1);
      render();
    });
    render();
  });
}

if (typeof module !== "undefined") {
  module.exports = { emhassBaseUrl, restCommandYaml, SECRETS_YAML, automationYaml, STEPS, visibleSteps, visibleFields, initialAnswers, validateStep, buildConfigPatch, changedKeys, changedRows, secretsHelp, haStatusMessage, suggestedPlanTime, suggestedMpc, mpcWarning, scheduleSummary, starterPatch, optimizationHints, logLines, deviceNote, starterSummary, hasSeparateFeedInSensor, dryRunOutcome };
}
