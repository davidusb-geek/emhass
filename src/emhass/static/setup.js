"use strict";

// EMHASS setup wizard: asks a few plain questions and saves the answers with the same
// get-config / set-config endpoints the configuration page uses. Only the keys the wizard
// asks about change; everything else is sent back as it was read.

const REQUEST_TIMEOUT_MS = 15000;

const WEATHER_OPTIONS = [
  { value: "open-meteo", label: "Open-Meteo (free, no account needed)" },
  { value: "solcast", label: "Solcast (needs an API key in the secrets)" },
  { value: "solar.forecast", label: "Forecast.Solar (needs the kWp in the secrets)" },
];

// A field is { key, label, help, type: bool | number | text | select, unit, min, max, step, scale,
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
        tip: "Tick this if your energy price changes per hour or per quarter. It only changes what the wizard asks next and is not saved as a setting.",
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
        type: "select",
        tip: "How EMHASS predicts your solar production. Open-Meteo works straight away and is free. Solcast and Forecast.Solar are other services that need an account or key, which you add to your secrets file.",
        options: WEATHER_OPTIONS,
      },
      {
        key: "sensor_power_photovoltaics",
        label: "Solar power sensor",
        help: "The sensor with your current solar production. Only sensors that measure in watts (W) are listed.",
        tip: "The sensor in Home Assistant that shows how much power your panels produce right now, in watts. It is often named after your inverter. Not in the list? Pick \"Another sensor\" and type its name.",
        type: "text",
        entity: { domain: "sensor", unit: "W" },
      },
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
    intro: "EMHASS needs to know how much power your home uses.",
    fields: [
      {
        key: "sensor_power_load_no_var_loads",
        label: "Home power sensor",
        help: "The sensor with your household power, without the loads EMHASS controls. Only sensors that measure in watts (W) are listed.",
        tip: "The power your whole home uses right now, in watts, without the devices that EMHASS switches itself (for example a car charger it schedules). If you have no such sensor, you can make one with a template sensor in Home Assistant.",
        type: "text",
        entity: { domain: "sensor", unit: "W" },
      },
    ],
  },
  {
    id: "prices",
    title: "Electricity prices",
    intro: "Use the same price for both if you pay a flat rate.",
    visible: (a, config) => config.load_cost_forecast_method === "hp_hc_periods",
    fields: [
      { key: "load_peak_hours_cost", label: "Price during peak hours", type: "number", unit: "per kWh", min: 0, step: 0.0001, visible: notDynamic,
        tip: "What you pay per kWh during peak hours, including taxes and fees, in your own currency. If you pay one flat rate, use the same price for peak and off-peak." },
      { key: "load_offpeak_hours_cost", label: "Price during off-peak hours", type: "number", unit: "per kWh", min: 0, step: 0.0001, visible: notDynamic,
        tip: "What you pay per kWh outside the peak hours, in the same currency. The peak hours themselves are set on the configuration page." },
      { key: "photovoltaic_production_sell_price", label: "Price you get for energy you send back", type: "number", unit: "per kWh", min: 0, step: 0.0001,
        tip: "What you are paid per kWh for power you send back to the grid, in the same currency. Use 0 if you get nothing for it." },
    ],
  },
  {
    id: "dynamic",
    title: "Dynamic prices",
    visible: (a) => a.dynamic_contract === true,
    fields: [],
    info: [
      "A fixed price cannot describe a contract whose price changes during the day, so the wizard does not ask for one.",
      "EMHASS gets dynamic prices from your Home Assistant automation: every time the automation asks for an optimization, it passes the price list in the request. " +
        "Use load_cost_forecast for the price you pay and prod_price_forecast for the price you get for energy you send back. " +
        "Most dynamic price integrations offer a sensor with today's and tomorrow's prices that you can use for this.",
      "Until your automation passes prices, EMHASS uses the fixed prices in your settings.",
    ],
    example: '{\n  "load_cost_forecast": {\n    "2026-01-01T00:00:00+01:00": 0.20,\n    "2026-01-01T06:00:00+01:00": 0.15,\n    "2026-01-01T18:00:00+01:00": 0.30\n  }\n}',
    link: {
      href: "https://emhass.readthedocs.io/en/latest/passing_data.html",
      text: "Read how to pass prices to EMHASS",
    },
  },
  { id: "review", title: "Review and save", fields: [] },
];

const ALL_FIELDS = STEPS.flatMap((step) => step.fields);

function notDynamic(answers) {
  return answers.dynamic_contract !== true;
}

function visibleFields(step, answers) {
  return step.fields.filter((field) => !field.visible || field.visible(answers));
}

function fieldByKey(key) {
  return ALL_FIELDS.find((field) => field.key === key);
}

function visibleSteps(answers, config) {
  return STEPS.filter((step) => !step.visible || step.visible(answers, config));
}

// The page value of a config value (a fraction becomes a percentage).
function toAnswer(field, value) {
  if (field.type === "number" && typeof value === "number") {
    return Math.round(value * (field.scale || 1) * 1e6) / 1e6;
  }
  return value;
}

function initialAnswers(config) {
  const answers = {};
  for (const field of ALL_FIELDS) {
    answers[field.key] = field.uiOnly ? false : toAnswer(field, config[field.key]);
  }
  return answers;
}

// Plain-language problems with the answers of one step; an empty list means it is fine.
function validateStep(step, answers) {
  const problems = [];
  for (const field of visibleFields(step, answers)) {
    const value = answers[field.key];
    if (field.type === "number") {
      if (typeof value !== "number" || !Number.isFinite(value)) {
        problems.push(`${field.label}: enter a number.`);
      } else if (field.min !== undefined && value < field.min) {
        problems.push(`${field.label}: must be at least ${field.min}.`);
      } else if (field.max !== undefined && value > field.max) {
        problems.push(`${field.label}: must be at most ${field.max}.`);
      }
    } else if (field.type === "text" && !String(value || "").trim()) {
      problems.push(`${field.label}: this cannot be empty.`);
    }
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
    for (const field of visibleFields(step, answers)) {
      if (field.uiOnly) continue;
      let value = answers[field.key];
      if (field.type === "number") {
        value = Math.round((value / (field.scale || 1)) * 1e6) / 1e6;
      } else if (field.type === "text") {
        value = String(value).trim();
      }
      patch[field.key] = value;
    }
  }
  return patch;
}

// What the save changes, as rows for the review step.
function changedRows(config, patch) {
  return Object.keys(patch)
    .filter((key) => JSON.stringify(config[key]) !== JSON.stringify(patch[key]))
    .map((key) => {
      const field = fieldByKey(key);
      const unit = field.unit && field.type === "number" ? ` ${field.unit}` : "";
      const shown = (value) =>
        field.type === "bool"
          ? value
            ? "Yes"
            : "No"
          : `${toAnswer(field, value)}${unit}`;
      return { label: field.label, before: shown(config[key]), after: shown(patch[key]) };
    });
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

async function requestJson(url, options) {
  const response = await fetch(url, { ...options, signal: AbortSignal.timeout?.(REQUEST_TIMEOUT_MS) });
  return response;
}

async function readProblem(response) {
  try {
    const body = await response.json();
    return Array.isArray(body) ? body.join(" ") : String(body);
  } catch (_) {
    return `The server answered with status ${response.status}.`;
  }
}

if (typeof document !== "undefined") {
  const state = { config: null, answers: null, index: 0, saved: false };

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
      } catch (_) {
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
    box.replaceChildren(...[].concat(messages).map((message) => el("p", { text: message })));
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

  const OTHER_ENTITY = "__other__";

  // A list of the matching Home Assistant sensors; a text box when the list cannot be read
  // or when the user picks "another sensor".
  function entityPicker(field, id, helpId) {
    const box = el("div", { class: "wizard-entity" });
    const set = (value) => {
      state.answers[field.key] = value;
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
      input.addEventListener("input", (event) => set(event.target.value));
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
      const known = list.some((entity) => entity.entity_id === state.answers[field.key]);
      // A name that is not among the sensors is most likely the placeholder of a new install
      if (!known) set("");
      const select = el("select");
      // The sensors matching the filter, and always the chosen one
      const fill = (query) => {
        const words = query.toLowerCase().split(/\s+/).filter(Boolean);
        const shown = list.filter(
          (entity) =>
            entity.entity_id === state.answers[field.key] ||
            words.every((word) => `${entity.name} ${entity.entity_id}`.toLowerCase().includes(word))
        );
        select.replaceChildren(
          el("option", { value: "", text: shown.length ? "Choose a sensor…" : "No sensor matches" }),
          ...shown.map((entity) =>
            el("option", { value: entity.entity_id, text: `${entity.name} (${entity.entity_id})` })
          ),
          el("option", { value: OTHER_ENTITY, text: "Another sensor (type the name)…" })
        );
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
          set("");
          typeIt().focus();
        } else {
          set(event.target.value);
        }
      });
      show(select, ...(filter ? [filter] : []));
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
      input.addEventListener("change", onChange((t) => t.checked));
    } else if (field.type === "select") {
      input = el("select", { id }, field.options.map((o) => el("option", { value: o.value, text: o.label })));
      input.value = value;
      input.addEventListener("change", onChange((t) => t.value));
    } else if (field.type === "number") {
      input = el("input", { type: "number", id, step: String(field.step || 1) });
      if (field.min !== undefined) input.min = String(field.min);
      if (field.max !== undefined) input.max = String(field.max);
      input.value = value ?? "";
      input.addEventListener("input", onChange((t) => (t.value === "" ? NaN : Number(t.value))));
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
    const row =
      field.type === "bool"
        ? el("div", { class: "wizard-field wizard-field-bool" }, tip ? [input, labelRow] : [input, label])
        : el("div", { class: "wizard-field" }, [labelRow, el("div", { class: "wizard-control" }, unit ? [input, unit] : [input])]);
    if (field.help) {
      if (!field.entity) input.setAttribute("aria-describedby", helpId);
      row.append(el("p", { class: "wizard-help", id: helpId, text: field.help }));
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

  function render() {
    const steps = visibleSteps(state.answers, state.config);
    state.index = Math.min(state.index, steps.length - 1);
    const step = steps[state.index];
    const last = state.index === steps.length - 1;
    document.getElementById("wizard-progress").textContent = `Step ${state.index + 1} of ${steps.length}`;
    document.getElementById("wizard-bar").style.width = `${((state.index + 1) / steps.length) * 100}%`;

    const content = [el("h2", { text: step.title })];
    if (step.intro) content.push(el("p", { class: "wizard-intro", text: step.intro }));
    for (const field of visibleFields(step, state.answers)) content.push(fieldInput(field));
    for (const paragraph of step.info || []) content.push(el("p", { text: paragraph }));
    if (step.example) content.push(el("pre", { class: "wizard-example" }, [el("code", { text: step.example })]));
    if (step.link) {
      content.push(
        el("p", {}, [el("a", { href: step.link.href, target: "_blank", rel: "noopener noreferrer", text: step.link.text })])
      );
    }
    if (last) content.push(reviewTable());
    document.getElementById("wizard-step").replaceChildren(...content);

    document.getElementById("wizard-back").disabled = state.index === 0 || state.saved;
    const next = document.getElementById("wizard-next");
    next.textContent = last ? "Save settings" : "Next";
    next.disabled = state.saved;
    showAlert([], "error");
    document.getElementById("wizard-step").querySelector("input, select")?.focus();
  }

  async function save() {
    const patch = buildConfigPatch(state.answers, state.config);
    try {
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
    }
    state.saved = true;
    state.config = { ...state.config, ...patch };
    document.getElementById("wizard-nav").hidden = true;
    document.getElementById("wizard-step").replaceChildren(
      el("h2", { text: "All set" }),
      el("p", { text: "Your settings are saved." }),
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
      el("p", { text: "Then restart Home Assistant. In an automation, call emhass_dayahead once a day to make the plan and emhass_publish every few minutes to share it with Home Assistant. If Home Assistant reaches EMHASS at another address, change the address in the url lines." }),
      el("p", {}, [el("a", { href: "https://emhass.readthedocs.io/en/latest/automations.html", target: "_blank", rel: "noopener noreferrer", text: "See example automations" })]),
      el("h3", { text: "Try it now" }),
      el("p", { text: "Run a first optimization to see EMHASS plan your day." }),
      el("div", { class: "wizard-done-actions" }, [
        el("button", { type: "button", id: "wizard-run", class: "action-btn primary-action", text: "Run first optimization" }),
        el("a", { href: "./", class: "icon icon-btn", text: "Open the dashboard" }),
        el("a", { href: "configuration", class: "icon icon-btn", text: "All settings" }),
      ])
    );
    document.getElementById("wizard-run").addEventListener("click", runFirstOptimization);
    showAlert(["Settings saved."], "success");
  }

  async function runFirstOptimization() {
    const button = document.getElementById("wizard-run");
    button.disabled = true;
    showAlert(["Running the optimization, this can take a moment..."], "success");
    try {
      const response = await requestJson("action/dayahead-optim", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      if (response.status === 200 || response.status === 201) {
        window.location.href = "./";
        return;
      }
      showAlert(["The optimization did not finish. Check the sensor names and the Home Assistant connection, then try again."], "error");
    } catch (error) {
      showAlert([`Unable to run the optimization: ${error.message}.`], "error");
    }
    button.disabled = false;
  }

  function next() {
    const steps = visibleSteps(state.answers, state.config);
    const step = steps[state.index];
    const problems = validateStep(step, state.answers);
    if (problems.length) {
      showAlert(problems, "error");
      return;
    }
    if (state.index === steps.length - 1) {
      save();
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
    document.getElementById("wizard-next").addEventListener("click", next);
    document.getElementById("wizard-back").addEventListener("click", () => {
      state.index = Math.max(0, state.index - 1);
      render();
    });
    render();
  });
}

if (typeof module !== "undefined") {
  module.exports = { emhassBaseUrl, restCommandYaml, SECRETS_YAML, STEPS, visibleSteps, visibleFields, initialAnswers, validateStep, buildConfigPatch, changedRows };
}
