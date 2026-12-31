// Run from repository root: node --test tests/ui/action-parameter-forms.test.cjs
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const SCRIPT_SRC = fs.readFileSync("src/emhass/static/script.js", "utf8");
const ADVANCED_HTML = fs.readFileSync("src/emhass/static/advanced.html", "utf8");

// Extract form controls (<input> and <select>) with their initial HTML values from advanced.html
function parseAdvancedControls(html) {
  const controls = {};
  const inputRe = /<input\b([^>]*?)\/?>/gi;
  let match;
  while ((match = inputRe.exec(html)) !== null) {
    const attrs = match[1];
    const idMatch = /\bid="([^"]+)"/.exec(attrs);
    if (!idMatch) continue;
    const typeMatch = /\btype="([^"]+)"/.exec(attrs);
    const valMatch = /\bvalue="([^"]*)"/.exec(attrs);
    const checked = /\bchecked\b/.test(attrs);
    const id = idMatch[1];
    controls[id] = makeControl(id, typeMatch ? typeMatch[1] : "text", valMatch ? valMatch[1] : "", checked);
  }
  const selectRe = /<select\b([^>]*)>([\s\S]*?)<\/select>/gi;
  while ((match = selectRe.exec(html)) !== null) {
    const attrs = match[1];
    const body = match[2];
    const idMatch = /\bid="([^"]+)"/.exec(attrs);
    if (!idMatch) continue;
    const id = idMatch[1];
    const optRe = /<option\b([^>]*)>([\s\S]*?)<\/option>/gi;
    let optMatch;
    let firstVal = "";
    let selectedVal = null;
    while ((optMatch = optRe.exec(body)) !== null) {
      const oAttrs = optMatch[1];
      const vMatch = /\bvalue="([^"]*)"/.exec(oAttrs);
      const val = vMatch ? vMatch[1] : optMatch[2].trim();
      if (firstVal === "") firstVal = val;
      if (/\bselected\b/.test(oAttrs)) selectedVal = val;
    }
    controls[id] = makeControl(id, "select-one", selectedVal !== null ? selectedVal : firstVal, false);
  }
  return controls;
}

function makeControl(id, type, value, checked) {
  const listeners = {};
  return {
    id,
    type,
    value,
    checked,
    dataset: {},
    style: {},
    textContent: "",
    innerHTML: "",
    listeners,
    classList: { add() {}, remove() {}, toggle() {}, contains: () => false },
    addEventListener(evt, fn) {
      if (!listeners[evt]) listeners[evt] = [];
      listeners[evt].push(fn);
    },
    emit(evt) {
      for (const fn of listeners[evt] || []) fn();
    },
  };
}

function setupHarness({ manualOverride = {}, prefillConfig = {}, getConfigStatus = 200 } = {}) {
  const nodes = parseAdvancedControls(ADVANCED_HTML);
  nodes.loader = makeControl("loader", "div", "", false);
  nodes.alert = makeControl("alert", "div", "", false);
  nodes["alert-text"] = makeControl("alert-text", "p", "", false);
  nodes["mlr-effective-order-hint"] = makeControl("mlr-effective-order-hint", "small", "", false);
  nodes.template = {
    innerHTML: "",
    getElementsByTagName: () => [],
    appendChild() {},
  };
  nodes["export-influxdb-section"] = makeControl("export-influxdb-section", "div", "", false);

  const posted = [];
  let configFetches = 0;
  const ctx = {
    window: {},
    console,
    Response,
    AbortSignal,
    document: {
      getElementById: (id) => nodes[id] || null,
      querySelectorAll: () => [],
    },
    fetch: async (url, options) => {
      if (url === "get-config") {
        configFetches += 1;
        return new Response("{}", { status: getConfigStatus });
      }
      if (url.startsWith("action/")) {
        posted.push({
          action: url.slice("action/".length),
          body: JSON.parse(options.body),
        });
        return new Response("OK", { status: 200 });
      }
      if (url === "template") {
        return new Response("<div>results</div>", { status: 200 });
      }
      return new Response("{}", { status: 200 });
    },
  };
  vm.createContext(ctx);
  vm.runInContext(SCRIPT_SRC, ctx);
  ctx.saveStorage = () => {};
  ctx.inputToJson = () => manualOverride;
  ctx.initActionParameterForms();
  if (prefillConfig !== null) {
    ctx.populateActionFormsFromConfig(prefillConfig);
  }
  return { ctx, nodes, posted, getConfigFetches: () => configFetches };
}

test("pre-filled defaults produce complete valid payloads once config prefill is ready", async () => {
  const h = setupHarness({ prefillConfig: {} });

  // 1. Standard dayahead & perfect send clean empty overrides by default,
  //    and both share publish_prefix + entity_save when configured
  assert.equal(await h.ctx.formAction("dayahead-optim", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), { action: "dayahead-optim", body: {} });

  assert.equal(await h.ctx.formAction("perfect-optim", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), { action: "perfect-optim", body: {} });

  h.nodes["optim-publish-prefix"].value = "perf_";
  h.nodes["optim-entity-save"].checked = true;
  assert.equal(await h.ctx.formAction("perfect-optim", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "perfect-optim",
    body: { publish_prefix: "perf_", entity_save: true },
  });
  h.nodes["optim-publish-prefix"].value = "";
  h.nodes["optim-entity-save"].checked = false;

  // 2. MPC sends pre-filled horizon and fractional SoC bounds
  assert.equal(await h.ctx.formAction("naive-mpc-optim", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "naive-mpc-optim",
    body: {
      prediction_horizon: 10,
      soc_init: 0.5,
      soc_final: 0.5,
    },
  });

  // 3. ML Forecaster Fit, Tune, Predict (unedited mlf-model-type is omitted so backend
  //    uses its saved model_type or default without re-triggering runtime-only plain-name rejection)
  assert.equal(await h.ctx.formAction("forecast-model-fit", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "forecast-model-fit",
    body: {
      var_model: "sensor.power_load_no_var_loads",
      sklearn_model: "KNeighborsRegressor",
      num_lags: 48,
      historic_days_to_retrieve: 20,
      split_date_delta: "48h",
      perform_backtest: false,
    },
  });

  assert.equal(await h.ctx.formAction("forecast-model-tune", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "forecast-model-tune",
    body: {
      var_model: "sensor.power_load_no_var_loads",
      split_date_delta: "48h",
      n_trials: 10,
    },
  });

  assert.equal(await h.ctx.formAction("forecast-model-predict", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "forecast-model-predict",
    body: {
      var_model: "sensor.power_load_no_var_loads",
      model_predict_publish: false,
      model_predict_entity_id: "sensor.p_load_forecast_custom_model",
      model_predict_unit_of_measurement: "W",
      model_predict_friendly_name: "Load Power Forecast custom ML model",
    },
  });

  assert.equal(await h.ctx.formAction("forecast-calibration", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "forecast-calibration",
    body: {
      var_model: "sensor.power_load_no_var_loads",
      calibration_days_to_retrieve: 90,
      calibration_test_days: 14,
      calibration_val_days: 14,
    },
  });

  // 4. ML Regressor Fit & Predict include all mandatory CSV/feature parameters
  assert.equal(await h.ctx.formAction("regressor-model-fit", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "regressor-model-fit",
    body: {
      csv_file: "heating_prediction.csv",
      model_type: "heating_hours_degreeday",
      regression_model: "AdaBoostRegressor",
      features: ["degreeday", "solar"],
      target: "hour",
      timestamp: "timestamp",
      date_features: ["month", "day_of_week"],
    },
  });

  assert.equal(await h.ctx.formAction("regressor-model-predict", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "regressor-model-predict",
    body: {
      model_type: "heating_hours_degreeday",
      new_values: [12.79, 4.766, 1, 2],
      csv_file: "heating_prediction.csv",
      mlr_predict_entity_id: "sensor.mlr_predict",
      mlr_predict_unit_of_measurement: "h",
      mlr_predict_friendly_name: "mlr predictor",
    },
  });

  // 5. Export InfluxDB to CSV includes sensor_list, csv_filename, and valid ISO start_time
  assert.equal(await h.ctx.formAction("export-influxdb-to-csv", "advanced"), true);
  const exportPost = h.posted.at(-1);
  assert.equal(exportPost.action, "export-influxdb-to-csv");
  assert.deepEqual(exportPost.body.sensor_list, [
    "sensor.power_load_no_var_loads",
    "sensor.power_photovoltaics",
  ]);
  assert.equal(exportPost.body.csv_filename, "influxdb_export.csv");
  assert.match(exportPost.body.start_time, /^\d{4}-\d{2}-\d{2} 00:00:00$/);
  assert.equal(exportPost.body.resample_freq, "1h");
  assert.equal(exportPost.body.handle_nan, "keep");
  assert.equal(exportPost.body.timestamp_col_name, "timestamp");
  assert.equal(exportPost.body.decimal_places, 2);
});

test("before /get-config prefill succeeds, untouched config-backed fields are omitted and export blocks recoverably", async () => {
  const h = setupHarness({ prefillConfig: null, getConfigStatus: 502 });

  // MPC omits untouched soc_init/soc_final so backend uses saved config.json battery_target_state_of_charge
  assert.equal(await h.ctx.formAction("naive-mpc-optim", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "naive-mpc-optim",
    body: { prediction_horizon: 10 },
  });

  // User-edited config-backed fields are still respected even before prefill
  h.nodes["mpc-soc-init"].value = "0.65";
  h.nodes["mpc-soc-init"].emit("input");
  assert.equal(await h.ctx.formAction("naive-mpc-optim", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "naive-mpc-optim",
    body: { prediction_horizon: 10, soc_init: 0.65 },
  });

  // Forecaster Fit & Calibration omit untouched config-backed sensor/model fields
  assert.equal(await h.ctx.formAction("forecast-model-fit", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "forecast-model-fit",
    body: {},
  });

  assert.equal(await h.ctx.formAction("forecast-calibration", "advanced"), true);
  assert.deepEqual(h.posted.at(-1), {
    action: "forecast-calibration",
    body: {
      calibration_days_to_retrieve: 90,
      calibration_test_days: 14,
      calibration_val_days: 14,
    },
  });

  // InfluxDB export has no backend fallback for sensor_list -> blocks recoverably and retries /get-config
  const countBefore = h.posted.length;
  assert.equal(await h.ctx.formAction("export-influxdb-to-csv", "advanced"), false);
  assert.equal(h.posted.length, countBefore);
  assert.equal(h.nodes.alert.style.display, "block");
  assert.match(h.nodes["alert-text"].textContent, /Configuration is still loading/);
  assert.ok(h.getConfigFetches() >= 1);

  // Explicitly editing Sensors List immediately unblocks export without waiting for /get-config
  h.nodes["export-sensor-list"].value = "sensor.explicit_load";
  h.nodes["export-sensor-list"].emit("input");
  assert.equal(await h.ctx.formAction("export-influxdb-to-csv", "advanced"), true);
  assert.deepEqual(h.posted.at(-1).body.sensor_list, ["sensor.explicit_load"]);
});

test("regressor effective feature order hint reflects add_date_features canonical calendar order", () => {
  const h = setupHarness();
  assert.equal(
    h.nodes["mlr-effective-order-hint"].textContent,
    "Effective order: degreeday, solar, month, day_of_week"
  );

  // Entering date features in reverse order displays backend's fixed canonical order (year -> ... -> hour)
  h.nodes["mlr-date-features"].value = "hour, day_of_week, year";
  h.nodes["mlr-date-features"].emit("input");
  assert.equal(
    h.nodes["mlr-effective-order-hint"].textContent,
    "Effective order: degreeday, solar, year, day_of_week, hour"
  );

  // Clearing timestamp omits date features from effective training vector
  h.nodes["mlr-timestamp"].value = "";
  h.nodes["mlr-timestamp"].emit("input");
  assert.equal(
    h.nodes["mlr-effective-order-hint"].textContent,
    "Effective order: degreeday, solar"
  );
});

test("populateActionFormsFromConfig syncs user sensors, battery SoC, and respects user edits", async () => {
  const h = setupHarness({ prefillConfig: null });

  // Simulate user editing export-csv-filename and mlf-num-lags before /get-config finishes
  h.nodes["export-csv-filename"].value = "my_custom_export";
  h.nodes["export-csv-filename"].emit("input");
  h.nodes["mlf-num-lags"].value = "24";
  h.nodes["mlf-num-lags"].emit("change");

  h.ctx.populateActionFormsFromConfig({
    sensor_power_load_no_var_loads: "sensor.house_load_w",
    sensor_power_photovoltaics: "sensor.roof_pv_w",
    set_use_battery: true,
    sensor_power_battery: "sensor.ecoflow_power",
    sensor_battery_state_of_charge: "sensor.ecoflow_soc",
    battery_target_state_of_charge: 0.35,
    number_of_deferrable_loads: 2,
    operating_hours_of_each_deferrable_load: [3, 1.5, 4],
    sklearn_model: "RandomForestRegressor",
    num_lags: 96,
    historic_days_to_retrieve: 3, // below 9-day minimum -> clamped to 9
  });

  // Unedited fields adopt config values
  assert.equal(h.nodes["mlf-var-model"].value, "sensor.house_load_w");
  assert.equal(h.nodes["calib-var-model"].value, "sensor.house_load_w");
  assert.equal(h.nodes["mlf-sklearn-model"].value, "RandomForestRegressor");
  assert.equal(h.nodes["mlf-historic-days"].value, "9");
  assert.equal(h.nodes["mpc-soc-init"].value, "0.35");
  assert.equal(h.nodes["mpc-soc-final"].value, "0.35");
  assert.equal(h.nodes["mpc-def-operating-hours"].value, "[3,1.5]");

  // User-edited fields are preserved
  assert.equal(h.nodes["mlf-num-lags"].value, "24");

  // Export normalizes missing .csv extension and includes battery + PV + load sensors
  assert.equal(await h.ctx.formAction("export-influxdb-to-csv", "advanced"), true);
  assert.deepEqual(h.posted.at(-1).body.sensor_list, [
    "sensor.house_load_w",
    "sensor.roof_pv_w",
    "sensor.ecoflow_power",
    "sensor.ecoflow_soc",
  ]);
  assert.equal(h.posted.at(-1).body.csv_filename, "my_custom_export.csv");
});

test("Runtime Parameters Override entries take precedence over pre-filled form values", async () => {
  const h = setupHarness({
    manualOverride: {
      prediction_horizon: 24,
      soc_init: 0.8,
      pv_power_forecast: [0, 100, 250],
    },
  });
  // Even if the form input has an invalid value for an overridden key, manual override wins
  h.nodes["mpc-soc-init"].value = "80";

  assert.equal(await h.ctx.formAction("naive-mpc-optim", "advanced"), true);
  assert.deepEqual(h.posted.at(-1).body, {
    prediction_horizon: 24,
    soc_init: 0.8,
    soc_final: 0.5,
    pv_power_forecast: [0, 100, 250],
  });
});

test("client-side validation blocks submission and shows clear alert when required fields are invalid", async () => {
  const h = setupHarness();

  // Percentage > 1 entered in SoC fraction box
  h.nodes["mpc-soc-init"].value = "50";
  assert.equal(await h.ctx.formAction("naive-mpc-optim", "advanced"), false);
  assert.equal(h.posted.length, 0);
  assert.equal(h.nodes.alert.style.display, "block");
  assert.match(h.nodes["alert-text"].textContent, /soc_init must be a fraction between 0 and 1/);

  // Empty sensor_list on InfluxDB export
  h.nodes["export-sensor-list"].value = "   ";
  assert.equal(await h.ctx.formAction("export-influxdb-to-csv", "advanced"), false);
  assert.equal(h.posted.length, 0);
  assert.match(h.nodes["alert-text"].textContent, /sensor_list/);

  // Date features specified without timestamp column on regressor fit
  h.nodes["mlr-timestamp"].value = "";
  assert.equal(await h.ctx.formAction("regressor-model-fit", "advanced"), false);
  assert.equal(h.posted.length, 0);
  assert.match(h.nodes["alert-text"].textContent, /Timestamp Column/);
});

test("mlf-model-type is omitted when unedited, sent/validated when edited, and overridden by manualData", async () => {
  const h = setupHarness({ prefillConfig: { model_type: "legacy saved model" } });
  assert.equal(h.nodes["mlf-model-type"].value, "legacy saved model");

  // Unedited prefilled mlf-model-type is omitted across fit, tune, and predict
  for (const act of ["forecast-model-fit", "forecast-model-tune", "forecast-model-predict"]) {
    assert.equal(await h.ctx.formAction(act, "advanced"), true);
    assert.equal(Object.prototype.hasOwnProperty.call(h.posted.at(-1).body, "model_type"), false, act);
  }

  // Editing mlf-model-type includes it in fit, tune, and predict
  h.nodes["mlf-model-type"].value = "custom_forecaster";
  h.nodes["mlf-model-type"].emit("input");
  for (const act of ["forecast-model-fit", "forecast-model-tune", "forecast-model-predict"]) {
    assert.equal(await h.ctx.formAction(act, "advanced"), true);
    assert.equal(h.posted.at(-1).body.model_type, "custom_forecaster", act);
  }

  // Clearing an edited mlf-model-type triggers required validation
  const beforeErr = h.posted.length;
  h.nodes["mlf-model-type"].value = "   ";
  h.nodes["mlf-model-type"].emit("input");
  assert.equal(await h.ctx.formAction("forecast-model-fit", "advanced"), false);
  assert.equal(h.posted.length, beforeErr);
  assert.match(h.nodes["alert-text"].textContent, /Model Type \(model_type\) is required/);

  // Explicit Runtime Parameters Override takes precedence even when edited form input is blank
  const hManual = setupHarness({
    prefillConfig: {},
    manualOverride: { model_type: "manual_override_model" },
  });
  hManual.nodes["mlf-model-type"].value = "";
  hManual.nodes["mlf-model-type"].emit("input");
  assert.equal(await hManual.ctx.formAction("forecast-model-fit", "advanced"), true);
  assert.equal(hManual.posted.at(-1).body.model_type, "manual_override_model");

  // Regressor controls stay unchanged and continue sending model_type when unedited
  assert.equal(await h.ctx.formAction("regressor-model-predict", "advanced"), true);
  assert.equal(h.posted.at(-1).body.model_type, "heating_hours_degreeday");
});

test("legacy associations.csv aliases in Runtime Parameters Override suppress canonical form keys", async () => {
  // days_to_retrieve -> historic_days_to_retrieve (assignRequiredInt)
  const hFit = setupHarness({
    prefillConfig: { historic_days_to_retrieve: 20 },
    manualOverride: { days_to_retrieve: 45 },
  });
  // Even if form historic-days were invalid, legacy alias suppresses canonical key & validation
  hFit.nodes["mlf-historic-days"].value = "2";
  assert.equal(await hFit.ctx.formAction("forecast-model-fit", "advanced"), true);
  const fitBody = hFit.posted.at(-1).body;
  assert.equal(fitBody.days_to_retrieve, 45);
  assert.equal(Object.prototype.hasOwnProperty.call(fitBody, "historic_days_to_retrieve"), false);

  // def_total_hours / def_start_timestep / def_end_timestep -> deferrable load lists (assignOptionalNumList)
  const hMpc = setupHarness({
    prefillConfig: {
      number_of_deferrable_loads: 2,
      operating_hours_of_each_deferrable_load: [2, 2],
    },
    manualOverride: {
      def_total_hours: [5, 1],
      def_start_timestep: [2, 0],
      def_end_timestep: [12, 8],
    },
  });
  hMpc.nodes["mpc-def-start-timesteps"].value = "[0, 0]";
  hMpc.nodes["mpc-def-end-timesteps"].value = "[10, 10]";
  assert.equal(await hMpc.ctx.formAction("naive-mpc-optim", "advanced"), true);
  const mpcBody = hMpc.posted.at(-1).body;
  assert.deepEqual(mpcBody.def_total_hours, [5, 1]);
  assert.deepEqual(mpcBody.def_start_timestep, [2, 0]);
  assert.deepEqual(mpcBody.def_end_timestep, [12, 8]);
  assert.equal(
    Object.prototype.hasOwnProperty.call(mpcBody, "operating_hours_of_each_deferrable_load"),
    false
  );
  assert.equal(
    Object.prototype.hasOwnProperty.call(mpcBody, "start_timesteps_of_each_deferrable_load"),
    false
  );
  assert.equal(
    Object.prototype.hasOwnProperty.call(mpcBody, "end_timesteps_of_each_deferrable_load"),
    false
  );
});

test("manual battery_target_state_of_charge / SOCtarget omits untouched SoC fields but keeps edited ones", async () => {
  for (const override of [{ battery_target_state_of_charge: 0.7 }, { SOCtarget: 0.7 }]) {
    const h = setupHarness({
      prefillConfig: { battery_target_state_of_charge: 0.4 },
      manualOverride: override,
    });
    assert.equal(await h.ctx.formAction("naive-mpc-optim", "advanced"), true);
    const body = h.posted.at(-1).body;
    assert.equal(Object.prototype.hasOwnProperty.call(body, "soc_init"), false);
    assert.equal(Object.prototype.hasOwnProperty.call(body, "soc_final"), false);

    // Explicitly editing one SoC field still sends only that edited field
    h.nodes["mpc-soc-final"].value = "0.85";
    h.nodes["mpc-soc-final"].emit("input");
    assert.equal(await h.ctx.formAction("naive-mpc-optim", "advanced"), true);
    const editedBody = h.posted.at(-1).body;
    assert.equal(Object.prototype.hasOwnProperty.call(editedBody, "soc_init"), false);
    assert.equal(editedBody.soc_final, 0.85);
  }
});

test("manual load sensor override omits untouched var_model in forecast and calibration builders", async () => {
  for (const override of [
    { sensor_power_load_no_var_loads: "sensor.manual_load" },
    { var_load: "sensor.manual_load" },
  ]) {
    const h = setupHarness({
      prefillConfig: { sensor_power_load_no_var_loads: "sensor.cfg_load" },
      manualOverride: override,
    });
    for (const act of [
      "forecast-model-fit",
      "forecast-model-tune",
      "forecast-model-predict",
      "forecast-calibration",
    ]) {
      assert.equal(await h.ctx.formAction(act, "advanced"), true);
      const body = h.posted.at(-1).body;
      assert.equal(Object.prototype.hasOwnProperty.call(body, "var_model"), false, act);
    }

    // Explicitly editing the target control preserves it
    h.nodes["mlf-var-model"].value = "sensor.explicit_target";
    h.nodes["mlf-var-model"].emit("input");
    assert.equal(await h.ctx.formAction("forecast-model-fit", "advanced"), true);
    assert.equal(h.posted.at(-1).body.var_model, "sensor.explicit_target");

    h.nodes["calib-var-model"].value = "sensor.explicit_calib";
    h.nodes["calib-var-model"].emit("input");
    assert.equal(await h.ctx.formAction("forecast-calibration", "advanced"), true);
    assert.equal(h.posted.at(-1).body.var_model, "sensor.explicit_calib");
  }
});

test("manual CSV schema override omits untouched sample timestamp and date_features", async () => {
  const h = setupHarness({
    prefillConfig: {},
    manualOverride: {
      csv_file: "custom.csv",
      features: ["temp", "wind"],
      target: "load",
    },
  });
  assert.equal(await h.ctx.formAction("regressor-model-fit", "advanced"), true);
  const body = h.posted.at(-1).body;
  assert.equal(body.csv_file, "custom.csv");
  assert.equal(Object.prototype.hasOwnProperty.call(body, "timestamp"), false);
  assert.equal(Object.prototype.hasOwnProperty.call(body, "date_features"), false);

  // Explicitly selecting date_features without timestamp still triggers validation
  const beforeErr = h.posted.length;
  h.nodes["mlr-date-features"].value = "month";
  h.nodes["mlr-date-features"].emit("input");
  assert.equal(await h.ctx.formAction("regressor-model-fit", "advanced"), false);
  assert.equal(h.posted.length, beforeErr);
  assert.match(
    h.nodes["alert-text"].textContent,
    /Timestamp Column \(timestamp\) is required when Date Features are specified/
  );
});
