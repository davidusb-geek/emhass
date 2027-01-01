//configuration for dynamically processing index page
//loads either the basic or advance html

//used static files
//advanced.html : template html for displaying all the actions + runtime parameter input
//basic.html : template html for displaying a minimal view of actions

//on page reload get saved data
window.onload = async function () {
  initStaticMeta();
  try {
    await loadBasicOrAdvanced();
  } catch (error) {
    showViewError(error);
  }
  initStickyTables();
  initResultsTabs();
  initPlotlyViewportResize();
  initFloatingInfoTooltips();
  void refreshLastRunBanner();
  void loadSystemOverviewBadges();

  //add listener for basic and advanced html switch
  const switchBtn = document.getElementById("basicOrAdvanced");
  if (switchBtn) {
    switchBtn.addEventListener("click", () => SwitchBasicOrAdvanced());
  }
};

//action buttons of the advanced view
const ADVANCED_ACTION_IDS = [
  "dayahead-optim",
  "forecast-model-fit",
  "forecast-model-predict",
  "forecast-model-tune",
  "forecast-calibration",
  "regressor-model-fit",
  "regressor-model-predict",
  "export-influxdb-to-csv",
  "perfect-optim",
  "publish-data",
  "naive-mpc-optim",
];

//elements the view needs once loaded (loadButtons, the loader status, the saved inputs), per view
const VIEW_CONTROL_IDS = {
  basic: ["dayahead-optim-basic", "loader"],
  advanced: [...ADVANCED_ACTION_IDS, "input-plus", "input-minus", "input-select", "input-clear", "loader", "input-container"],
};
//id of the first element of each template, which identifies the displayed view
const VIEW_ROOT_ID = { basic: "basic", advanced: "advance" };

//add listeners to buttons (based on page)
async function loadButtons(page) {
  switch (page) {
    case "advanced": {
      ADVANCED_ACTION_IDS.forEach((id) =>
        document
          .getElementById(id)
          .addEventListener("click", () => formAction(id, "advanced"))
      );
      ["input-plus", "input-minus"].forEach((id) =>
        document
          .getElementById(id)
          .addEventListener("click", () => dictInputs(id))
      );
      document
        .getElementById("input-select")
        .addEventListener("change", () => getSavedData());
      document
        .getElementById("input-clear")
        .addEventListener("click", () => ClearInputData());
      
      // Check if InfluxDB is enabled and show/hide export section
      initActionParameterForms();
      void checkInfluxDBAndShowExport(); //not awaited: it handles its own errors and must not delay the view setup
      initAdvancedTabs();
      initRuntimePresets();
      const thermalCalibBtn = document.getElementById("thermal-model-calibration");
      if (thermalCalibBtn) {
        thermalCalibBtn.addEventListener("click", () => runThermalModelCalibration());
      }
      initBatteryRoiPanel();
      const batteryRoiBtn = document.getElementById("battery-techno-economic");
      if (batteryRoiBtn) {
        batteryRoiBtn.addEventListener("click", () => runBatteryTechnoEconomic());
      }
      break;
    }
    case "basic":
      document
        .getElementById("dayahead-optim-basic")
        .addEventListener("click", () => formAction("dayahead-optim", "basic"));
      break;
  }
  updateModeBadge(page);
}

const VIEW_ERROR_PREFIX = "Unable to load the page view: ";

//a template or export-check request still pending after this long fails instead of leaving the page waiting
//(browsers without AbortSignal.timeout keep waiting, as before). Written without `?.`: this page's script has no
//ES2020 syntax (optional chaining), and a parse error would break the whole page, not just the timeout.
const REQUEST_TIMEOUT_MS = 30000;

//fetch the basic or advanced html and replace the current view, only if it holds the controls it needs
async function loadView(page) {
  const file = page + ".html";
  const htmlData = await getHTMLData(file);
  const probe = document.createElement("template");
  probe.innerHTML = htmlData;
  const missing = VIEW_CONTROL_IDS[page].filter((id) => probe.content.querySelector(`#${id}`) === null);
  const root = probe.content.firstElementChild;
  if (root === null || root.id !== VIEW_ROOT_ID[page]) {
    missing.unshift(VIEW_ROOT_ID[page]);
  }
  if (missing.length) {
    throw new Error(`${file} is incomplete (missing ${missing.join(", ")})`);
  }
  document.getElementById("TabSelection").innerHTML = htmlData; //container element to house basic or advanced data
  await loadButtons(page); //load buttons based on basic or advanced
  if (document.getElementById("alert-text").textContent.includes(VIEW_ERROR_PREFIX)) {
    document.getElementById("alert").style.display = "none"; //only a failed earlier view load is recovered, not another action's error
  }
}

//on check present basic or advanced html inside form element
async function loadBasicOrAdvanced(RequestedPage) {
  //first check any function  arg
  if (arguments.length == 1) {
    switch (RequestedPage) {
      case "basic":
        await loadView("basic");
        if (testStorage()) {
          localStorage.setItem("TabSelection", "basic");
        } //remember mode (save to localStorage)
        return "basic"; //return basic to get saved data
      case "advanced":
        await loadView("advanced");
        if (testStorage()) {
          localStorage.setItem("TabSelection", "advanced");
        }
        getSavedData();
        return "advanced";
      default:
        await loadView("advanced");
        getSavedData();
        return "advanced";
    }
  }
  //then check localStorage
  if (testStorage()) {
    if (
      localStorage.getItem("TabSelection") !== null &&
      localStorage.getItem("TabSelection") === "advanced"
    ) {
      //if advance
      await loadView("advanced");
      getSavedData();
      return "advanced";
    } else {
      //else run basic (first time)
      await loadView("basic");
      return "basic";
    }
  } else {
    //if localStorage not supported, set to advanced page
    await loadView("advanced");
    return "advanced";
  }
}

//on button press, check current displayed page data and switch
let switching = false; //a click while a switch is still loading is ignored, so loads cannot overlap
async function SwitchBasicOrAdvanced() {
  if (switching) {
    return;
  }
  switching = true;
  try {
    const current = document.getElementById("TabSelection").firstElementChild;
    await loadBasicOrAdvanced(current && current.id === "basic" ? "advanced" : "basic");
  } catch (error) {
    showViewError(error); //the current view is left untouched
  } finally {
    switching = false;
  }
}

//report a failed view load in the alert box (the view's own status icons may not exist)
function showViewError(error) {
  document.getElementById("alert-text").textContent =
    "\r\n\u2022 " + VIEW_ERROR_PREFIX + error.message;
  document.getElementById("alert").style.display = "block";
  document.getElementById("alert").style.textAlign = "left";
}

//get html data from basic.html or advanced.html
async function getHTMLData(htmlFile) {
  //revalidate: the template changes with the release, and loadView checks it against this script
  const response = await fetch(`static/` + htmlFile, {
    cache: "no-cache",
    signal: AbortSignal.timeout && AbortSignal.timeout(REQUEST_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(`${htmlFile} request failed with HTTP ${response.status}`);
  }
  let blob = await response.blob(); //get data blob
  let htmlTemplateData = await new Response(blob).text(); //obtain html from blob
  return htmlTemplateData;
}

function resolveAdvancedActionData(action) {
  const manualData = inputToJson();
  if (manualData === 0) {
    showChangeStatus("remove"); //replace loading, show tick or cross with none
    return null;
  }
  const built = buildActionRequestData(action, manualData);
  if (built.errors.length > 0) {
    showChangeStatus("validation-error", built.errors);
    return null;
  }
  return built.data;
}

//function pushing data via post, triggered by button action
async function formAction(action, page) {
  let data = {};
  if (page !== "basic") {
    //dont try to get input data in basic mode
    const resolved = resolveAdvancedActionData(action);
    if (resolved === null) {
      return false;
    }
    data = resolved;
  }

  showChangeStatus("loading", {}); // show loading div for status
  let actionCompleted = false;
  try {
    const response = await fetch(`action/` + action, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(data),
    });
    if (response.ok) {
      actionCompleted = true;
      if (page !== "basic") {
        saveStorage();
      }
      await getTemplate();
      showChangeStatus(response.status, []);
      return true;
    }
    let errorPayload;
    try {
      errorPayload = await response.json();
    } catch (_) {
      errorPayload = [`Request failed with HTTP ${response.status}`];
    }
    if (!Array.isArray(errorPayload)) {
      errorPayload = [`Request failed with HTTP ${response.status}`];
    }
    showChangeStatus(response.status, errorPayload);
    return false;
  } catch (error) {
    const message = error.message || "Request failed";
    showChangeStatus("request-error", [actionCompleted
      ? `Action completed, but updating the results failed: ${message}`
      : message]);
    return false;
  } finally {
    document.getElementById("loader").classList.remove("loading");
  }
}

//function in control of status icons of post above
function showChangeStatus(status, logJson) {
  let loading = document.getElementById("loader"); //element showing statuses
  const alert = document.getElementById("alert");
  if (alert && (status === "loading" || (typeof status === "number" && status >= 200 && status < 300))) {
    alert.style.display = "none";
  }
  if (status === "remove") {
    //remove all
    loading.innerHTML = "";
    loading.classList.remove("loading");
  } else if (status === "loading") {
    //show loading logo
    loading.innerHTML = "";
    loading.classList.add("loading"); //append class with loading animation styling
  } else if (typeof status === "number" && status >= 200 && status < 300) {
    // Match response.ok: any successful HTTP response shows a tick.
    loading.classList.remove("loading");
    loading.innerHTML = `<p class=tick>&#x2713;</p>`;
  } else {
    //then show a cross
    loading.classList.remove("loading");
    loading.innerHTML = `<p class=cross>&#x292C;</p>`; //show cross icon to indicate an error
    if (logJson.length != 0 && document.getElementById("alert-text") !== null) {
      document.getElementById("alert-text").textContent =
        "\r\n\u2022 " + logJson.join("\r\n\u2022 "); //show received log data in alert box
      document.getElementById("alert").style.display = "block";
      document.getElementById("alert").style.textAlign = "left";
    }
  }
}

//get rendered html template with containing new table data
async function getTemplate() {
  //fetch data from webserver.py
  let htmlTemplateData = "";
  let response = await fetch(`template`, {
    method: "GET",
  });
  if (!response.ok) {
    throw new Error(`Template refresh failed with HTTP ${response.status}`);
  }
  let blob = await response.blob(); //get data blob
  htmlTemplateData = await new Response(blob).text(); //obtain html from blob
  let templateDiv = document.getElementById("template"); //get template container element to override
  clearStickyTables();
  resultsTemplateVersion += 1;
  templateDiv.innerHTML = htmlTemplateData; //override container inner html with new data
  syncLoadMethodBadge();
  let scripts = Array.from(templateDiv.getElementsByTagName("script")); //replace script tags manually
  for (const script of scripts) {
    let TempScript = document.createElement("script");
    TempScript.innerHTML = script.innerHTML;
    script.parentElement.appendChild(TempScript);
  }
  if (
    document.getElementById("results-tabs") &&
    !document.getElementById("stage-times-client-fallback") &&
    typeof document.createElement === "function" &&
    typeof templateDiv.appendChild === "function"
  ) {
    const fallbackDiv = document.createElement("div");
    fallbackDiv.id = "stage-times-client-fallback";
    fallbackDiv.className = "table_div";
    if (fallbackDiv.dataset) {
      fallbackDiv.dataset.plotKey = "figure_stage_times_client";
    }
    fallbackDiv.style.display = "none";
    templateDiv.appendChild(fallbackDiv);
  }
  if (typeof document.querySelectorAll === "function") {
    initStickyTables();
  }
  initResultsTabs();
  void refreshLastRunBanner();
}

let stickyTableCleanups = [];

function clearStickyTables() {
  stickyTableCleanups.forEach((cleanup) => cleanup());
  stickyTableCleanups = [];
}

function initStickyTables() {
  clearStickyTables();

  document.querySelectorAll("table.mystyle").forEach((table) => {
    const thead = table.querySelector("thead");
    if (!thead) return;
    const container = table.closest(".table_div");
    if (!container) return;

    // Fixed wrapper clips the clone to the container's visible horizontal area
    const wrapper = document.createElement("div");
    wrapper.className = "sticky-header-wrapper";
    document.body.appendChild(wrapper);

    // Clone table containing only the header
    const cloneTable = document.createElement("table");
    cloneTable.className = table.className;
    cloneTable.style.tableLayout = "fixed";
    cloneTable.appendChild(thead.cloneNode(true));
    wrapper.appendChild(cloneTable);

    // Sync wrapper position and column widths with the live table
    const syncGeometry = () => {
      const r = container.getBoundingClientRect();
      const tableRect = table.getBoundingClientRect();
      const left = r.left + container.clientLeft;
      wrapper.style.left = left + "px";
      wrapper.style.width = container.clientWidth + "px";
      cloneTable.style.width = tableRect.width + "px";
      cloneTable.style.margin = `0 0 0 ${tableRect.left - left + container.scrollLeft}px`;
      thead.querySelectorAll("th").forEach((th, i) => {
        const cloneTh = cloneTable.querySelectorAll("th")[i];
        if (cloneTh) {
          cloneTh.style.width = th.getBoundingClientRect().width + "px";
        }
      });
      syncHScroll();
      updateVisibility();
    };
    window.addEventListener("resize", syncGeometry, { passive: true });

    // Horizontal scroll: sync wrapper.scrollLeft — avoids transform stacking context,
    // so overflow:hidden clips correctly on both sides
    const syncHScroll = () => {
      wrapper.scrollLeft = container.scrollLeft;
      const firstTh = cloneTable.querySelector("thead th:first-child");
      if (firstTh) {
        firstTh.style.transform = `translateX(${wrapper.scrollLeft}px)`;
      }
    };
    container.addEventListener("scroll", syncHScroll, { passive: true });

    // Vertical scroll: toggle visibility only — no per-frame transform update
    let shown = null;
    const updateVisibility = () => {
      const shouldShow =
        thead.getBoundingClientRect().top <= 0 &&
        table.getBoundingClientRect().bottom > 0;
      if (shouldShow !== shown) {
        shown = shouldShow;
        wrapper.style.visibility = shouldShow ? "visible" : "hidden";
      }
    };
    window.addEventListener("scroll", updateVisibility, { passive: true });
    const frame = requestAnimationFrame(syncGeometry);
    stickyTableCleanups.push(() => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", syncGeometry);
      window.removeEventListener("scroll", updateVisibility);
      container.removeEventListener("scroll", syncHScroll);
      wrapper.remove();
    });
  });
}

//test localStorage support
function testStorage() {
  try {
    localStorage.setItem("test", { test: "123" });
    localStorage.removeItem("test");
    return true;
  } catch (error) {
    return false; //storage is unavailable or blocked
  }
}

//function gets saved data (if any)
function getSavedData() {
  dictInputs(); //check selected current (List or Box) is correct
  if (testStorage()) {
    //if local storage exists and works
    let selectElement = document.getElementById("input-select"); // select button element
    let input_container = document.getElementById("input-container"); // container div containing all dynamic input elements (Box/List)
    if (
      localStorage.getItem("input_container_content") &&
      localStorage.getItem("input_container_content") !== "{}"
    ) {
      //If items already stored in local storage, then override default
      if (selectElement.value == "Box") {
        //if Box is selected, show saved json data into box
        document.getElementById("text-area").value = localStorage.getItem(
          "input_container_content"
        );
      }
      if (selectElement.value == "List") {
        //if List is selected, show saved json data into box
        let storedJson = {};
        try {
          storedJson = JSON.parse(localStorage.getItem("input_container_content")) || {};
        } catch (error) {
          console.error("Ignoring invalid saved runtime data:", error); //the view is still usable without it
        }
        if (Object.keys(storedJson).length > 0) {
          input_container.innerHTML = "";
          for (const ikey in storedJson) {
            input_container.appendChild(
              createInputListDiv(ikey, JSON.stringify(storedJson[ikey]))
            ); //call function to present each key as an list div element (with saved values)
          }
        }
      }
    }
  }
}

//using localStorage, store json data from input-list(List)/text-area(from input-box) elements for saved state save on page refresh (will save state on successful post)
function saveStorage() {
  let data = JSON.stringify(inputToJson());
  if (testStorage() && data != "{}") {
    //don't bother saving if empty and/or storage don't exist
    localStorage.setItem("input_container_content", data);
  }
}

//function gets values from input-list/text-area(from input-box) elements and return json dict object
function inputToJson() {
  let input_container = document.getElementById("input-container"); //container
  let inputListArr = document.getElementsByClassName("input-list"); //list
  let inputTextArea = document.getElementById("text-area"); //box
  let input_container_child = null;
  input_container_child = input_container.firstElementChild; //work out which element is first inside container div
  let jsonReturnData = {};

  if (input_container_child == null) {
    //if no elements in container then return empty
    return jsonReturnData;
  }
  //if List return box json
  if (
    input_container_child.className == "input-list" &&
    inputListArr.length > 0
  ) {
    //if list is first and if list is greater then 0, otherwise give empty dict

    let jsonTempData = "{";
    for (let i = 0; i < inputListArr.length; i++) {
      let key = inputListArr[i].getElementsByClassName("input-key")[0].value;
      let value =
        inputListArr[i].getElementsByClassName("input-value")[0].value;
      //curate a string with list elements to parse into json later
      if (key !== "") {
        //key must not be empty
        if (i !== 0) {
          jsonTempData = jsonTempData.concat(",");
        } //add comma before every parameter, exuding the first
        jsonTempData = jsonTempData.concat('"' + key + '":' + value);
      }
    }
    jsonTempData = jsonTempData.concat("}");
    try {
      jsonReturnData = JSON.parse(jsonTempData);
    } catch (error) {
      //if json error, show in alert box
      document.getElementById("alert-text").textContent =
        "\r\n" +
        error +
        "\r\n" +
        "JSON Error: String values may not be wrapped in quotes";
      document.getElementById("alert").style.display = "block";
      document.getElementById("alert").style.textAlign = "center";
      return 0;
    }
  }
  //if Box return box json
  if (
    input_container_child.className == "input-box" &&
    inputTextArea.value != ""
  ) {
    //if Box is first and text is not empty, otherwise give empty dict
    try {
      jsonReturnData = JSON.parse(inputTextArea.value);
    } catch (error) {
      //if json error, show in alert box
      document.getElementById("alert-text").textContent = "\r\n" + error;
      document.getElementById("alert").style.display = "block";
      return 0;
    }
  }
  return jsonReturnData;
}

//function creates input list div element (and pass it values if given)
function createInputListDiv(ikey, ivalue) {
  let div = document.createElement("div");
  div.className = "input-list";
  div.innerHTML = `
                <input class="input-key" type="text" placeholder="pv_power_forecast" >
                <p>:</p>
                <input class="input-value" type="text" placeholder="[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 70, 141.22, 246.18, 513.5, 753.27, 1049.89, 1797.93, 1697.3, 3078.93, 1164.33, 1046.68, 1559.1, 2091.26, 1556.76, 1166.73, 1516.63, 1391.13, 1720.13, 820.75, 804.41, 251.63, 79.25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]" >
            `;

  if (ikey && ivalue) {
    //if value and key is provided (from local storage) then add as elements values
    div.getElementsByClassName("input-key")[0].value = String(ikey);
    div.getElementsByClassName("input-value")[0].value = String(ivalue);
  }

  return div;
}

//function assigned to control (add and remove) input (Box and List) elements
function dictInputs(action) {
  let input_container = document.getElementById("input-container"); // container div containing all dynamic input elements
  let selectElement = document.getElementById("input-select"); // select button
  let input_container_child = null;
  let input_container_child_name = null;
  if (input_container.children.length > 0) {
    input_container_child = input_container.firstElementChild; // figure out what is the first element inside of container (ie: "text-area" (input-box) or "input-list" (list))
    input_container_child_name = input_container.firstElementChild.className;
  }
  //if list is selected, remove text-area (from Box) element and replace (with input-list)
  if (selectElement.value == "List") {
    if (action == "input-plus" || input_container_child_name == "input-box") {
      //if plus button pressed, or Box element exists
      if (input_container_child_name == "input-box") {
        input_container_child.remove();
      }
      input_container.appendChild(createInputListDiv(false, false)); //call to createInputListDiv function to craft input-list element (with no values) and append inside container element
    }
    if (action == "input-minus") {
      //minus button pressed, remove input-list element
      if (input_container.children.length > 0) {
        let inputListArr = document.getElementsByClassName("input-list");
        let obj = inputListArr.item(inputListArr.length - 1);
        obj.innerHTML = "";
        obj.remove();
      }
    }
  }
  //if box is selected, remove input-list elements and replace (with text-area)
  if (selectElement.value == "Box") {
    if (
      input_container_child_name == "input-list" ||
      input_container_child === null
    ) {
      // if input list exists or no Box element
      input_container.innerHTML = ""; //remove input-list list elements via erasing container innerHTML
      let div = document.createElement("div"); //add input-box element
      div.className = "input-box";
      div.innerHTML = `
                <textarea id="text-area" rows="30" placeholder="{}"></textarea>
                `;
      input_container.appendChild(div); //append inside of container element
    }
  }
}

//clear stored input data from localStorage (if any), clear input elements
async function ClearInputData(id) {
  if (
    testStorage() &&
    localStorage.getItem("input_container_content") !== null
  ) {
    localStorage.setItem("input_container_content", "{}");
  }
  void ClearInputElements(); //not awaited: it only refreshes the shown fields
}

//clear input elements
async function ClearInputElements() {
  let selectElement = document.getElementById("input-select");
  let input_container = document.getElementById("input-container");
  if (selectElement.value == "Box") {
    document.getElementById("text-area").value = "{}";
  }
  if (selectElement.value == "List") {
    input_container.innerHTML = "";
  }
}

// //Run day ahead, then publish actions
// async function DayheadOptimPublish() {
//     response = await formAction("dayahead-optim", "basic")
//     if (response) { //if successful publish data
//         formAction("publish-data", "basic")
//     }
//}

// Check if InfluxDB is configured and show/hide export section
let influxChecks = 0; //only the newest check may update the export section
async function checkInfluxDBAndShowExport() {
  const thisCheck = ++influxChecks;
  try {
    // relative, like every other URL here: behind Home Assistant ingress the app is served under a prefix
    const response = await fetch("get-config", {
      signal: AbortSignal.timeout && AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
    if (response.ok) {
      const config = await response.json();
      if (thisCheck !== influxChecks) {
        return; //superseded by a newer check
      }
      renderSystemOverviewBadges(config);
      populateActionFormsFromConfig(config);
      const exportSection = document.getElementById("export-influxdb-section");
      if (exportSection) {
        // Show export if InfluxDB is configured (has host and port)
        // Users can export from InfluxDB even if use_influxdb is false for optimization
        const isInfluxDBConfigured = 
          config.influxdb_host && 
          config.influxdb_host !== "" && 
          config.influxdb_port;
        
        if (isInfluxDBConfigured) {
          exportSection.style.display = "block";
        } else {
          exportSection.style.display = "none";
        }
      }
    }
  } catch (error) {
    console.error("Error checking InfluxDB configuration:", error);
  }
}

function initStaticMeta() {
  const yearEl = document.getElementById("current-year");
  if (yearEl) {
    yearEl.textContent = String(new Date().getFullYear());
  }
}

function updateModeBadge(mode) {
  const labelEl = document.getElementById("mode-pill-label");
  if (labelEl) {
    labelEl.textContent = mode === "basic" ? "Basic" : "Advanced";
  }
}

function initAdvancedTabs() {
  const buttons = Array.prototype.slice.call(
    document.querySelectorAll(".action-tab-btn")
  );
  const panels = Array.prototype.slice.call(
    document.querySelectorAll(".action-tab-panel")
  );
  if (!buttons.length || !panels.length) {
    return;
  }
  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      const target = btn.dataset?.actionTab;
      buttons.forEach(function (b) {
        b.classList.toggle("active", b === btn);
      });
      panels.forEach(function (panel) {
        const match = panel.dataset?.actionPanel === target;
        panel.classList.toggle("active", match);
        panel.style.display = match ? "block" : "none";
      });
    });
  });
}

const RUNTIME_PRESETS = {
  mpc_horizon: {
    prediction_horizon: 10,
    soc_init: 0.45,
    soc_final: 0.5,
  },
  pv_quantiles: {
    pv_power_forecast: [0, 0, 120, 480, 1100, 1850, 2400, 2200, 1500, 700, 150, 0],
    pv_power_forecast_p10: [0, 0, 80, 320, 780, 1300, 1750, 1600, 1050, 460, 90, 0],
  },
  deferrable_window: {
    operating_hours_of_each_deferrable_load: [4, 2],
    start_timesteps_of_each_deferrable_load: [2, 0],
    end_timesteps_of_each_deferrable_load: [20, 16],
  },
  raw_json: {},
};

function initRuntimePresets() {
  const presetSelect = document.getElementById("runtime-preset-select");
  if (!presetSelect) {
    return;
  }
  presetSelect.addEventListener("change", function () {
    const key = presetSelect.value;
    if (!key || !Object.prototype.hasOwnProperty.call(RUNTIME_PRESETS, key)) {
      return;
    }
    const modeSelect = document.getElementById("input-select");
    if (modeSelect) {
      modeSelect.value = "Box";
      dictInputs();
      const box = document.getElementById("text-area");
      if (box) {
        box.value = JSON.stringify(RUNTIME_PRESETS[key], null, 2);
        saveStorage();
        if (key === "raw_json" && testStorage()) {
          localStorage.setItem("input_container_content", "{}");
        }
      }
    }
    presetSelect.value = "";
  });
}

const RESULTS_TAB_GROUPS = {
  schedule: [
    "title",
    "subsubtitle0",
    "figure_0",
    "figure_pv_forecast",
    "figure_thermal",
    "figure_1",
    "figure_battery_sources",
    "figure_2",
    "figure_calibration_metrics",
    "figure_thermal_lag_comparison",
    "figure_thermal_scatter",
    "figure_roi_monthly",
    "figure_roi_dispatch",
  ],
  analytics: [
    "analytics_intro",
    "figure_energy_pie",
    "figure_histograms",
    "figure_heatmap",
    "figure_load_effectiveness",
    "figure_roi_energy",
    "figure_roi_autarky",
    "figure_roi_soc_heatmap",
    "figure_roi_duration",
    "figure_roi_sensitivity",
  ],
  performance: ["figure_stage_times", "figure_stage_times_client"],
  tables: [
    "subsubtitle1",
    "table1",
    "subsubtitle2",
    "table2",
    "subsubtitle3",
    "table3",
    "subsubtitle4",
    "table4",
  ],
};

function getResultsTabForKey(plotKey) {
  if (!plotKey) {
    return "schedule";
  }
  if (plotKey.indexOf("figure_fed_") === 0) {
    return "federated";
  }
  for (const cat of Object.keys(RESULTS_TAB_GROUPS)) {
    if (RESULTS_TAB_GROUPS[cat].includes(plotKey)) {
      return cat;
    }
  }
  return "schedule";
}

function visibleEntityLength(word) {
  return String(word).replace(/&[a-zA-Z0-9#]+;/g, "_").length;
}

function wrapSvgTextSegment(segment, maxChars) {
  const clean = String(segment || "")
    .replace(/<br\s*\/?>/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!clean || visibleEntityLength(clean) <= maxChars) {
    return clean;
  }
  const words = clean.split(" ");
  const lines = [];
  let current = "";
  for (const word of words) {
    if (!current) {
      current = word;
    } else if (visibleEntityLength(current) + 1 + visibleEntityLength(word) <= maxChars) {
      current += " " + word;
    } else {
      lines.push(current);
      current = word;
    }
  }
  if (current) {
    lines.push(current);
  }
  return lines.join("<br>");
}

function formatResponsivePlotTitle(rawTitle, width, titleFontSize) {
  if (!rawTitle) {
    return "";
  }
  const mainCap = Math.max(20, Math.floor((width - 28) / (titleFontSize * 0.64)));
  const supCap = Math.max(26, Math.floor((width - 28) / (titleFontSize * 0.5)));
  const supMatch = /^(.*?)(?:<br\s*\/?>)?\s*<sup>([\s\S]*?)<\/sup>\s*$/i.exec(String(rawTitle));
  if (supMatch) {
    const mainWrapped = wrapSvgTextSegment(supMatch[1], mainCap);
    const supWrapped = wrapSvgTextSegment(supMatch[2], supCap).replaceAll("<br>", "</sup><br><sup>");
    return mainWrapped + "<br><sup>" + supWrapped + "</sup>";
  }
  return wrapSvgTextSegment(rawTitle, mainCap);
}

function getOriginalPlotState(plotDiv) {
  if (plotDiv._emhassPlotOrig) {
    return plotDiv._emhassPlotOrig;
  }
  const layout = plotDiv.layout || {};
  const rawTitle =
    typeof layout.title === "string"
      ? layout.title
      : (layout.title && typeof layout.title.text === "string" ? layout.title.text : "");
  const data = Array.isArray(plotDiv.data) ? plotDiv.data : [];
  const isTwoPie =
    data.length === 2 &&
    data[0] &&
    data[1] &&
    data[0].type === "pie" &&
    data[1].type === "pie";
  plotDiv._emhassPlotOrig = {
    rawTitle: rawTitle,
    height: typeof layout.height === "number" ? layout.height : 460,
    annotations: Array.isArray(layout.annotations)
      ? JSON.parse(JSON.stringify(layout.annotations))
      : null,
    pieDomains: isTwoPie
      ? [
          JSON.parse(JSON.stringify(data[0].domain || { x: [0, 0.45], y: [0, 1] })),
          JSON.parse(JSON.stringify(data[1].domain || { x: [0.55, 1], y: [0, 1] })),
        ]
      : null,
  };
  return plotDiv._emhassPlotOrig;
}

function adaptAndResizeSinglePlot(plotDiv) {
  const wrapper = typeof plotDiv.closest === "function" ? plotDiv.closest(".table_div") : null;
  if (wrapper && wrapper.style && wrapper.style.display === "none") {
    return;
  }
  const width = (wrapper && wrapper.clientWidth) || plotDiv.clientWidth || 0;
  if (width <= 0) {
    return;
  }
  const isMobile = width < 580;
  const orig = getOriginalPlotState(plotDiv);
  const titleFontSize = isMobile ? 13 : 15;
  const baseFontSize = isMobile ? 11 : 12;
  const legendFontSize = isMobile ? 10 : 11;
  const wrappedTitle = formatResponsivePlotTitle(orig.rawTitle, width, titleFontSize);

  let targetHeight = orig.height;
  if (orig.pieDomains) {
    targetHeight = isMobile ? 620 : orig.height;
  } else if (isMobile) {
    const data = Array.isArray(plotDiv.data) ? plotDiv.data : [];
    const legendTraces = data.filter(function (t) {
      return t && t.showlegend !== false && t.type !== "heatmap";
    }).length;
    const estLegendRows = Math.ceil(legendTraces / 2);
    const titleLines = wrappedTitle ? wrappedTitle.split(/<br\s*\/?>/i).length : 1;
    targetHeight = Math.min(
      600,
      Math.max(orig.height, 360 + estLegendRows * 22 + Math.max(0, titleLines - 1) * 18)
    );
  }

  // Size the DOM container directly instead of passing `height` in Plotly.relayout:
  // in Plotly.js, passing `height` without `width` in relayout implies `layout.width = _fullLayout.width`,
  // which locks the SVG to its initial desktop pixel width and makes Plots.resize() a no-op.
  if (plotDiv.style) {
    plotDiv.style.width = "100%";
    plotDiv.style.height = targetHeight + "px";
  }

  const currentSvgWidth = (plotDiv._fullLayout && plotDiv._fullLayout.width) || 0;
  const widthMismatch = Math.abs(currentSvgWidth - width) > 2;
  const stateKey = [isMobile ? "m" : "d", wrappedTitle, targetHeight].join("|");

  if (
    (plotDiv._emhassResponsiveKey !== stateKey || widthMismatch) &&
    typeof window.Plotly.relayout === "function"
  ) {
    plotDiv._emhassResponsiveKey = stateKey;
    const hasSubplots = Boolean(orig.annotations && orig.annotations.length);
    const patch = {
      autosize: true,
      "font.size": baseFontSize,
      "title.text": wrappedTitle,
      "title.font.size": titleFontSize,
      "title.x": 0.01,
      "title.xanchor": "left",
      "title.yref": "container",
      "title.y": 1,
      "title.yanchor": "top",
      "title.automargin": true,
      "title.pad": { t: 28, b: 10 },
      "legend.orientation": "h",
      "legend.yref": "container",
      "legend.y": 0,
      "legend.yanchor": "bottom",
      "legend.xref": "paper",
      "legend.x": 0,
      "legend.xanchor": "left",
      "legend.bgcolor": "rgba(0, 0, 0, 0)",
      "legend.font.size": legendFontSize,
      "margin.l": isMobile ? 44 : 56,
      "margin.r": isMobile ? 12 : 18,
      "margin.t": hasSubplots && !isMobile ? 88 : 64,
      "margin.b": 48,
    };
    const xAxisLayout = (plotDiv.layout && plotDiv.layout.xaxis) || {};
    if (!orig.pieDomains) {
      patch["xaxis.automargin"] = true;
      patch["yaxis.automargin"] = true;
      if (plotDiv.layout && plotDiv.layout.yaxis2) {
        patch["yaxis2.automargin"] = true;
      }
      if (xAxisLayout.tickmode !== "array") {
        patch["xaxis.nticks"] = isMobile ? 6 : 0;
      }
    }
    if (orig.pieDomains && typeof window.Plotly.restyle === "function") {
      const domains = isMobile
        ? [
            { x: [0, 1], y: [0.53, 0.92] },
            { x: [0, 1], y: [0.02, 0.41] },
          ]
        : orig.pieDomains;
      window.Plotly.restyle(plotDiv, { domain: domains }, [0, 1]);
      if (orig.annotations && orig.annotations.length === 2) {
        patch.annotations = isMobile
          ? [
              Object.assign({}, orig.annotations[0], {
                x: 0.5,
                xanchor: "center",
                y: 0.94,
                yanchor: "bottom",
                yshift: 4,
              }),
              Object.assign({}, orig.annotations[1], {
                x: 0.5,
                xanchor: "center",
                y: 0.43,
                yanchor: "bottom",
                yshift: 4,
              }),
            ]
          : JSON.parse(JSON.stringify(orig.annotations));
      }
    }
    if (plotDiv.layout) {
      delete plotDiv.layout.width;
      delete plotDiv.layout.height;
    }
    window.Plotly.relayout(plotDiv, patch);
  } else {
    if (plotDiv.layout) {
      delete plotDiv.layout.width;
      delete plotDiv.layout.height;
    }
    window.Plotly.Plots.resize(plotDiv);
  }
}

let plotlyResizeBound = false;
let plotlyResizeTimer = null;
let plotlyContainerObserver = null;

function initPlotlyViewportResize() {
  if (
    plotlyResizeBound ||
    typeof window === "undefined" ||
    typeof window.addEventListener !== "function"
  ) {
    return;
  }
  plotlyResizeBound = true;
  let lastObservedWidth = 0;
  const schedulePlotResize = function () {
    if (plotlyResizeTimer !== null) {
      clearTimeout(plotlyResizeTimer);
    }
    plotlyResizeTimer = setTimeout(function () {
      plotlyResizeTimer = null;
      const templateDiv = document.getElementById("template");
      if (templateDiv) {
        resizeVisiblePlotlyPlots(templateDiv);
      }
    }, 80);
  };
  window.addEventListener("resize", schedulePlotResize, { passive: true });
  window.addEventListener("orientationchange", schedulePlotResize, { passive: true });
  if (window.visualViewport && typeof window.visualViewport.addEventListener === "function") {
    window.visualViewport.addEventListener("resize", schedulePlotResize, { passive: true });
  }
  if (typeof ResizeObserver === "function") {
    const templateDiv = document.getElementById("template");
    if (templateDiv) {
      plotlyContainerObserver = new ResizeObserver(function (entries) {
        const w = entries && entries[0] && entries[0].contentRect ? Math.round(entries[0].contentRect.width) : 0;
        if (w > 0 && Math.abs(w - lastObservedWidth) > 1) {
          lastObservedWidth = w;
          schedulePlotResize();
        }
      });
      plotlyContainerObserver.observe(templateDiv);
    }
  }
}

function resizeVisiblePlotlyPlots(container) {
  if (!container) {
    return;
  }
  const plotlyDivs = container.querySelectorAll(".js-plotly-plot");
  if (typeof window !== "undefined" && window.Plotly?.Plots && plotlyDivs.length) {
    for (const plotDiv of plotlyDivs) {
      try {
        adaptAndResizeSinglePlot(plotDiv);
      } catch (_err) {
        // ignore detached or hidden plots
      }
    }
  }
}

let activeResultsTab = "schedule";
let resultsTemplateVersion = 0;
let lastSpecialReportVersion = -1;
let lastRunRequestSeq = 0;
let lastRunAbortController = null;

function initResultsTabs() {
  const tabBar = document.getElementById("results-tabs");
  const templateDiv = document.getElementById("template");
  if (
    !tabBar ||
    !templateDiv ||
    typeof tabBar.querySelectorAll !== "function" ||
    typeof templateDiv.querySelectorAll !== "function"
  ) {
    return;
  }
  const items = Array.prototype.slice.call(
    templateDiv.querySelectorAll(".table_div[data-plot-key]")
  );
  const counts = {
    schedule: 0,
    analytics: 0,
    federated: 0,
    performance: 0,
    tables: 0,
    all: 0,
  };

  items.forEach(function (item) {
    const key = item.dataset?.plotKey || "";
    if (
      key === "figure_stage_times_client" &&
      !item.innerHTML?.trim()
    ) {
      return;
    }
    const isCountableItem =
      key.indexOf("figure_") === 0 || key.indexOf("table") === 0;
    const tab = getResultsTabForKey(key);
    if (isCountableItem && Object.hasOwn(counts, tab)) {
      counts[tab] += 1;
      counts.all += 1;
    }
  });

  const buttons = Array.prototype.slice.call(
    tabBar.querySelectorAll(".results-tab-btn")
  );
  buttons.forEach(function (btn) {
    const tab = btn.dataset?.resultsTab;
    const countSpan = btn.querySelector(".tab-count");
    const c = tab && Object.hasOwn(counts, tab) ? counts[tab] : 0;
    if (countSpan) {
      countSpan.textContent = c > 0 ? String(c) : "";
    }
    if (tab === "federated" || tab === "performance" || tab === "analytics") {
      btn.style.display = c > 0 ? "" : "none";
    }
  });

  const isSpecialReport =
    items.length > 0 &&
    !templateDiv.querySelector('[data-plot-key="figure_2"]') &&
    counts.tables > 0 &&
    counts.schedule > 0;
  if (isSpecialReport && lastSpecialReportVersion !== resultsTemplateVersion) {
    lastSpecialReportVersion = resultsTemplateVersion;
    activeResultsTab = "all";
  } else if (counts[activeResultsTab] === 0 && activeResultsTab !== "all") {
    activeResultsTab = counts.schedule > 0 ? "schedule" : "all";
  }
  updateOptimStatusFromDom(templateDiv);

  function applyTabSelection(selectedTab) {
    activeResultsTab = selectedTab;
    const currentButtons = Array.prototype.slice.call(
      tabBar.querySelectorAll(".results-tab-btn")
    );
    const currentItems = Array.prototype.slice.call(
      templateDiv.querySelectorAll(".table_div[data-plot-key]")
    );
    currentButtons.forEach(function (btn) {
      btn.classList.toggle(
        "active",
        btn.dataset?.resultsTab === selectedTab
      );
    });
    currentItems.forEach(function (item) {
      const key = item.dataset?.plotKey || "";
      if (
        key === "figure_stage_times_client" &&
        !item.innerHTML?.trim()
      ) {
        item.style.display = "none";
        return;
      }
      const itemTab = getResultsTabForKey(key);
      const show = selectedTab === "all" || itemTab === selectedTab;
      item.style.display = show ? "" : "none";
    });
    resizeVisiblePlotlyPlots(templateDiv);
    if (typeof document.querySelectorAll === "function") {
      initStickyTables();
    }
  }

  tabBar._applyTabSelection = applyTabSelection;
  buttons.forEach(function (btn) {
    if (!btn.dataset.boundResultsTab) {
      btn.dataset.boundResultsTab = "1";
      btn.addEventListener("click", function () {
        if (typeof tabBar._applyTabSelection === "function") {
          tabBar._applyTabSelection(
            btn.dataset?.resultsTab || "schedule"
          );
        }
      });
    }
  });

  applyTabSelection(activeResultsTab);
}

function renderStageTimesFallback(lastRun) {
  const fallbackEl = document.getElementById("stage-times-client-fallback");
  if (!fallbackEl) {
    return;
  }
  const hasServerPlot = Boolean(
    document.querySelector('#template [data-plot-key="figure_stage_times"]')
  );
  if (
    hasServerPlot ||
    !lastRun?.stage_times ||
    typeof lastRun.stage_times !== "object"
  ) {
    fallbackEl.textContent = "";
    fallbackEl.style.display = "none";
    return;
  }

  const entries = Object.keys(lastRun.stage_times)
    .map(function (k) {
      return { name: k, val: Number(lastRun.stage_times[k]) };
    })
    .filter(function (item) {
      return Number.isFinite(item.val) && item.val >= 0;
    });

  if (!entries.length) {
    fallbackEl.textContent = "";
    fallbackEl.style.display = "none";
    return;
  }

  const maxVal = entries.reduce(function (m, item) {
    return item.val > m ? item.val : m;
  }, 0.0001);
  const totalSec =
    typeof lastRun.duration_total_seconds === "number"
      ? lastRun.duration_total_seconds
      : entries.reduce(function (sum, item) {
          return item.name.indexOf(".") === -1 ? sum + item.val : sum;
        }, 0);

  const card = document.createElement("div");
  card.className = "stage-times-card";
  const heading = document.createElement("h3");
  heading.textContent =
    "Pipeline Stage Execution Times (total: " + totalSec.toFixed(3) + " s)";
  card.appendChild(heading);

  const bars = document.createElement("div");
  bars.className = "stage-bars";
  for (const entry of entries) {
    const pct = Math.max(2, Math.min(100, (entry.val / maxVal) * 100));
    const ms = Math.round(entry.val * 1000);
    const row = document.createElement("div");
    row.className = "stage-bar-row";

    const label = document.createElement("span");
    label.className = "stage-label";
    label.textContent = String(entry.name);
    row.appendChild(label);

    const track = document.createElement("div");
    track.className = "stage-track";
    const fill = document.createElement("div");
    fill.className = "stage-fill";
    fill.style.width = pct.toFixed(1) + "%";
    track.appendChild(fill);
    row.appendChild(track);

    const value = document.createElement("span");
    value.className = "stage-value";
    value.textContent = entry.val.toFixed(3) + " s (" + ms + " ms)";
    row.appendChild(value);

    bars.appendChild(row);
  }
  card.appendChild(bars);
  fallbackEl.textContent = "";
  fallbackEl.appendChild(card);
}

async function refreshLastRunBanner() {
  if (typeof fetch !== "function") {
    return;
  }
  if (
    !document.getElementById("last-run-pill") &&
    !document.getElementById("emhass-version-badge") &&
    !document.getElementById("stage-times-client-fallback")
  ) {
    return;
  }
  const reqId = ++lastRunRequestSeq;
  if (lastRunAbortController && typeof lastRunAbortController.abort === "function") {
    try {
      lastRunAbortController.abort();
    } catch (_err) {
      // ignore abort error
    }
  }
  const controller =
    typeof AbortController !== "undefined" ? new AbortController() : null;
  lastRunAbortController = controller;
  try {
    let opts = {};
    if (controller) {
      opts = { signal: controller.signal };
    } else if (typeof AbortSignal !== "undefined" && AbortSignal.timeout) {
      opts = { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) };
    }
    const response = await fetch("api/v1/last-run", opts);
    if (reqId !== lastRunRequestSeq || !response.ok) {
      return;
    }
    const data = await response.json();
    if (reqId !== lastRunRequestSeq) {
      return;
    }
    const versionBadge = document.getElementById("emhass-version-badge");
    if (versionBadge && data?.emhass_version) {
      versionBadge.textContent = "EMHASS v" + String(data.emhass_version);
    }
    const statusPill = document.getElementById("last-run-pill");
    if (statusPill && data) {
      statusPill.classList.remove("status-ok", "status-warn", "status-error");
      if (data.status === "ok" && !data.infeasible) {
        const dur =
          typeof data.duration_total_seconds === "number"
            ? " • " + data.duration_total_seconds.toFixed(2) + "s"
            : "";
        const act = data.action ? String(data.action) + dur : "OK" + dur;
        statusPill.textContent = act;
        statusPill.classList.add("status-ok");
      } else if (data.infeasible) {
        statusPill.textContent = "Infeasible";
        statusPill.classList.add("status-warn");
      } else if (data.status === "error") {
        statusPill.textContent = "Last run error";
        statusPill.classList.add("status-error");
      } else {
        statusPill.textContent = "No run recorded";
      }
    }
    const optimPill = document.getElementById("optim-status-pill");
    if (optimPill && data && (!optimPill.textContent || optimPill.style.display === "none")) {
      optimPill.classList.remove("status-ok", "status-warn", "status-error");
      if (data.status === "ok" && !data.infeasible) {
        optimPill.textContent = "Solver: Optimal";
        optimPill.classList.add("status-ok");
        optimPill.style.display = "";
      } else if (data.infeasible) {
        optimPill.textContent = "Solver: Infeasible";
        optimPill.classList.add("status-warn");
        optimPill.style.display = "";
      } else if (data.status === "error") {
        optimPill.textContent = "Solver: Error";
        optimPill.classList.add("status-error");
        optimPill.style.display = "";
      }
    }
    renderStageTimesFallback(data);
    initResultsTabs();
  } catch (_error) {
    // non-fatal status poll
  }
}

function updateOptimStatusFromDom(templateDiv) {
  const optimPill = document.getElementById("optim-status-pill");
  if (!optimPill || !templateDiv) {
    return;
  }
  const summaryDiv = templateDiv.querySelector('[data-plot-key="table2"]');
  if (!summaryDiv) {
    return;
  }
  const rows = summaryDiv.querySelectorAll("tr");
  for (const row of rows) {
    const cells = row.querySelectorAll("td");
    if (cells.length >= 2 && cells[0].textContent.trim() === "optim_status") {
      const val = cells[1].textContent.trim();
      optimPill.classList.remove("status-ok", "status-warn", "status-error");
      optimPill.textContent = "Solver: " + val;
      if (val.indexOf("Optimal") === 0) {
        optimPill.classList.add("status-ok");
      } else if (val.indexOf("Infeasible") !== -1) {
        optimPill.classList.add("status-warn");
      } else {
        optimPill.classList.add("status-error");
      }
      optimPill.style.display = "";
      return;
    }
  }
}

// Results and configuration load independently. Prefer the displayed run on either refresh.
function syncLoadMethodBadge() {
  const badge = document.querySelector?.("#system-overview-badges .sys-load");
  if (!badge) return;
  const method = document.querySelector(
    '#template [data-plot-key="figure_pv_forecast"] .method-load strong'
  )?.textContent;
  badge.textContent = method ? "Load: " + method : badge.dataset.configured;
}

function renderSystemOverviewBadges(config) {
  const strip = document.getElementById("system-overview-badges");
  if (!strip || !config || typeof config !== "object") {
    return;
  }
  const badges = [];
  if (config.set_use_pv) {
    const wf = config.weather_forecast_method ? " (" + String(config.weather_forecast_method) + ")" : "";
    badges.push({ cls: "sys-pv", text: "PV Plant" + wf });
  } else {
    badges.push({ cls: "sys-muted", text: "No PV" });
  }

  if (config.set_use_battery) {
    const nb = Number(config.number_of_batteries) || 1;
    badges.push({ cls: "sys-batt", text: nb > 1 ? nb + " Batteries" : "1 Battery" });
  } else {
    badges.push({ cls: "sys-muted", text: "No Battery" });
  }

  const ndef = Number(config.number_of_deferrable_loads);
  const defCount = Number.isFinite(ndef) ? ndef : 0;
  badges.push({
    cls: defCount > 0 ? "sys-loads" : "sys-muted",
    text: defCount + " Deferrable Load" + (defCount === 1 ? "" : "s"),
  });

  if (Array.isArray(config.def_load_config)) {
    let thermalCount = 0;
    for (const item of config.def_load_config) {
      if (item && (item.thermal_config || item.thermal_battery)) {
        thermalCount += 1;
      }
    }
    if (thermalCount > 0) {
      badges.push({
        cls: "sys-thermal",
        text: thermalCount + " Thermal Load" + (thermalCount === 1 ? "" : "s"),
      });
    }
  }

  const nInv = Number(config.number_of_inverters) || 1;
  badges.push({
    cls: "sys-neutral",
    text: nInv > 1 ? nInv + " Inverters" : config.inverter_is_hybrid ? "Hybrid Inverter" : "1 Inverter",
  });

  const capCost = Array.isArray(config.capacity_cost_per_kw)
    ? config.capacity_cost_per_kw.some(function (v) { return Number(v) > 0; })
    : Number(config.capacity_cost_per_kw) > 0;
  if (capCost) {
    badges.push({ cls: "sys-tariff", text: "Capacity Tariff" });
  }
  if (config.costfun) {
    badges.push({ cls: "sys-neutral", text: "Objective: " + String(config.costfun) });
  }
  if (config.load_forecast_method) {
    badges.push({ cls: "sys-load", text: "Load: " + String(config.load_forecast_method) });
  }
  if (config.optimization_time_step) {
    badges.push({ cls: "sys-neutral", text: String(config.optimization_time_step) + " min step" });
  }
  if (config.optimization_backend === "dantzig_wolfe") {
    badges.push({ cls: "sys-fed", text: "Federated Coordinator" });
  }

  strip.textContent = "";
  const titleSpan = document.createElement("span");
  titleSpan.className = "system-overview-title";
  titleSpan.textContent = "Configured system:";
  strip.appendChild(titleSpan);
  for (const badge of badges) {
    const span = document.createElement("span");
    span.className = "sys-badge " + badge.cls;
    span.textContent = badge.text;
    if (badge.cls === "sys-load") span.dataset.configured = badge.text;
    strip.appendChild(span);
  }
  syncLoadMethodBadge();
}

async function loadSystemOverviewBadges() {
  if (typeof fetch !== "function" || !document.getElementById("system-overview-badges")) {
    return;
  }
  try {
    const opts =
      typeof AbortSignal !== "undefined" && AbortSignal.timeout
        ? { signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) }
        : {};
    const response = await fetch("get-config", opts);
    if (response.ok) {
      renderSystemOverviewBadges(await response.json());
    }
  } catch (_err) {
    // non-fatal badge fetch
  }
}

async function runThermalModelCalibration() {
  const payload = {};
  const extra = inputToJson();
  if (extra === 0) {
    return;
  }
  if (extra && typeof extra === "object") {
    Object.keys(extra).forEach(function (k) {
      payload[k] = extra[k];
    });
  }
  const numField = function (id, key, isInt) {
    const el = document.getElementById(id);
    if (el && el.value !== "") {
      const parsed = isInt ? Number.parseInt(el.value, 10) : Number.parseFloat(el.value);
      if (Number.isFinite(parsed)) {
        payload[key] = parsed;
      }
    }
  };
  const strField = function (id, key) {
    const el = document.getElementById(id);
    if (el && el.value && el.value.trim()) {
      payload[key] = el.value.trim();
    }
  };
  numField("thermal-tune-load-index", "load_index", true);
  numField("thermal-tune-p-nom", "nominal_power", false);
  numField("thermal-tune-lookback-hours", "lookback_hours", true);
  numField("thermal-tune-current-alpha", "current_heating_rate", false);
  numField("thermal-tune-current-gamma", "current_cooling_constant", false);
  numField("thermal-tune-current-inertia", "current_thermal_inertia", false);
  strField("thermal-tune-entity-tin", "entity_t_in");
  strField("thermal-tune-entity-tout", "entity_t_out");
  strField("thermal-tune-entity-power", "entity_power");
  strField("thermal-tune-entity-setpoint", "entity_t_pred");
  strField("thermal-tune-entity-switch", "entity_switch");

  const startEl = document.getElementById("thermal-tune-date-start");
  const endEl = document.getElementById("thermal-tune-date-end");
  if (startEl && endEl && startEl.value.trim() && endEl.value.trim()) {
    payload.date_ranges = [[startEl.value.trim(), endEl.value.trim()]];
  }

  showChangeStatus("loading");
  try {
    const response = await fetch("action/thermal-model-calibration", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (response.ok) {
      const loaderEl = document.getElementById("loader");
      if (loaderEl) {
        loaderEl.classList.remove("loading");
      }
      await getTemplate();
      showChangeStatus(response.status, {});
    } else {
      let msg = "";
      try {
        msg = await response.text();
      } catch (_e) {
        msg = "HTTP " + String(response.status);
      }
      showChangeStatus(response.status, [msg]);
    }
  } catch (error) {
    showChangeStatus(0, [String(error)]);
  }
}

function initBatteryRoiPanel() {
  const listEl = document.getElementById("battery-roi-candidates-list");
  const addBtn = document.getElementById("battery-roi-add-candidate");
  if (!listEl || typeof listEl.querySelectorAll !== "function") {
    return;
  }
  const boundRemoveBtns = typeof WeakSet === "function" ? new WeakSet() : null;

  function wireRemoveButtons() {
    const cards = Array.prototype.slice.call(
      listEl.querySelectorAll(".battery-roi-candidate-card")
    );
    cards.forEach(function (card, idx) {
      const titleEl = card.querySelector(".thermal-load-card-head strong");
      if (titleEl) {
        titleEl.textContent = "Candidate " + String(idx + 1);
      }
      const rmBtn = card.querySelector(".battery-roi-remove-btn");
      if (rmBtn) {
        rmBtn.disabled = cards.length <= 1;
        if (boundRemoveBtns && !boundRemoveBtns.has(rmBtn)) {
          boundRemoveBtns.add(rmBtn);
          rmBtn.addEventListener("click", function () {
            const current = listEl.querySelectorAll(".battery-roi-candidate-card");
            if (current.length > 1 && card.parentNode === listEl) {
              card.remove();
              wireRemoveButtons();
            }
          });
        }
      }
    });
    if (addBtn) {
      addBtn.disabled = cards.length >= 6;
    }
  }

  if (addBtn) {
    addBtn.addEventListener("click", function () {
      const cards = listEl.querySelectorAll(".battery-roi-candidate-card");
      if (cards.length >= 6 || typeof document.createElement !== "function") {
        return;
      }
      const nextNum = cards.length + 1;
      const defWh = 5000 * nextNum;
      const defCapex = Math.round(1100 * nextNum + 500);
      const card = document.createElement("div");
      card.className = "thermal-load-card battery-roi-candidate-card";
      if (card.dataset) {
        card.dataset.roiCandidate = String(nextNum);
      }
      card.innerHTML =
        '<div class="thermal-load-card-head">' +
        "<strong>Candidate " + String(nextNum) + "</strong>" +
        '<button type="button" class="tool-btn danger-outline battery-roi-remove-btn" title="Remove battery candidate">Remove</button>' +
        "</div>" +
        '<div class="thermal-fields-grid">' +
        '<label>Name<input type="text" class="roi-cand-name" value="Battery ' + String(Math.round(defWh / 1000)) + ' kWh" aria-label="Candidate ' + String(nextNum) + ' battery name" /></label>' +
        '<label>Capacity (Wh)<input type="number" class="roi-cand-cap" min="100" step="1" value="' + String(defWh) + '" aria-label="Candidate ' + String(nextNum) + ' nominal capacity in Wh" /></label>' +
        '<label>CAPEX (¤)<input type="number" class="roi-cand-capex" min="1" step="1" value="' + String(defCapex) + '" aria-label="Candidate ' + String(nextNum) + ' purchase cost" /></label>' +
        '<label>Max Power (W)<input type="number" class="roi-cand-power" min="50" step="50" value="2500" aria-label="Candidate ' + String(nextNum) + ' max charge and discharge power in W" /></label>' +
        '<label>AC RTE (%)<input type="number" class="roi-cand-rte" min="25" max="100" step="0.5" value="75" aria-label="Candidate ' + String(nextNum) + ' AC round-trip efficiency percent" /></label>' +
        '<label>Min SoC (%)<input type="number" class="roi-cand-soc-min" min="0" max="90" step="1" value="10" aria-label="Candidate ' + String(nextNum) + ' minimum state of charge percent" /></label>' +
        '<label>Max SoC (%)<input type="number" class="roi-cand-soc-max" min="10" max="100" step="1" value="100" aria-label="Candidate ' + String(nextNum) + ' maximum state of charge percent" /></label>' +
        '<label>Rated Cycles<input type="number" class="roi-cand-cycles" min="200" step="100" value="10000" aria-label="Candidate ' + String(nextNum) + ' rated cycle life" /></label>' +
        "</div>";
      listEl.appendChild(card);
      wireRemoveButtons();
    });
  }

  wireRemoveButtons();
}

function initFloatingInfoTooltips() {
  if (
    typeof document === "undefined" ||
    !document.body ||
    typeof document.body.appendChild !== "function" ||
    typeof document.addEventListener !== "function" ||
    typeof document.createElement !== "function"
  ) {
    return;
  }
  if (document.getElementById("emhass-floating-tooltip")) {
    return;
  }
  const bubble = document.createElement("div");
  bubble.id = "emhass-floating-tooltip";
  bubble.className = "floating-info-tooltip";
  bubble.setAttribute("role", "tooltip");
  document.body.appendChild(bubble);
  if (document.body.classList && typeof document.body.classList.add === "function") {
    document.body.classList.add("js-floating-tips");
  }

  function findTipTarget(node) {
    let cur = node;
    while (cur && cur !== document.body) {
      if (
        cur.classList &&
        typeof cur.classList.contains === "function" &&
        cur.classList.contains("info-tip")
      ) {
        return cur;
      }
      cur = cur.parentNode;
    }
    return null;
  }

  function showTip(el) {
    const text = el.dataset ? el.dataset.tip : "";
    if (!text || typeof el.getBoundingClientRect !== "function") {
      return;
    }
    bubble.textContent = text;
    bubble.classList.add("visible");
    const rect = el.getBoundingClientRect();
    const bRect = bubble.getBoundingClientRect();
    const vw = window.innerWidth || 1024;
    const vh = window.innerHeight || 768;
    const margin = 10;

    let left = rect.left + rect.width / 2 - bRect.width / 2;
    if (left < margin) {
      left = margin;
    } else if (left + bRect.width > vw - margin) {
      left = Math.max(margin, vw - bRect.width - margin);
    }

    let top = rect.top - bRect.height - 8;
    if (top < margin || (rect.bottom + bRect.height + 12 < vh && top < 60)) {
      top = rect.bottom + 8;
    }
    bubble.style.left = Math.round(left) + "px";
    bubble.style.top = Math.round(top) + "px";
  }

  function hideTip() {
    bubble.classList.remove("visible");
  }

  document.addEventListener("mouseover", function (ev) {
    const t = findTipTarget(ev.target);
    if (t) {
      showTip(t);
    }
  });
  document.addEventListener("mouseout", function (ev) {
    const t = findTipTarget(ev.target);
    if (t && findTipTarget(ev.relatedTarget) !== t) {
      hideTip();
    }
  });
  document.addEventListener("focusin", function (ev) {
    const t = findTipTarget(ev.target);
    if (t) {
      showTip(t);
    }
  });
  document.addEventListener("focusout", function (ev) {
    if (findTipTarget(ev.target)) {
      hideTip();
    }
  });
  document.addEventListener("click", function (ev) {
    const t = findTipTarget(ev.target);
    if (t) {
      ev.preventDefault();
      ev.stopPropagation();
      showTip(t);
    }
  });
  window.addEventListener("scroll", hideTip, { passive: true });
}

function readRoiElementNumber(el, isInt) {
  if (!el || el.value === "") {
    return null;
  }
  const parsed = isInt ? Number.parseInt(el.value, 10) : Number.parseFloat(el.value);
  return Number.isFinite(parsed) ? parsed : null;
}

function readRoiNumberById(id, isInt) {
  return readRoiElementNumber(document.getElementById(id), isInt);
}

function readRoiTrimmedById(id) {
  const el = document.getElementById(id);
  const raw = el ? String(el.value || "").trim() : "";
  return raw || null;
}

function collectBatteryRoiCandidates(defaultWarrantyYears) {
  const listEl = document.getElementById("battery-roi-candidates-list");
  if (!listEl || typeof listEl.querySelectorAll !== "function") {
    return null;
  }
  const cards = Array.prototype.slice.call(
    listEl.querySelectorAll(".battery-roi-candidate-card")
  );
  if (!cards.length) {
    return null;
  }
  return cards.map(function (card, idx) {
    const qVal = function (sel, fallback, isInt) {
      const val = readRoiElementNumber(card.querySelector(sel), isInt);
      return val === null ? fallback : val;
    };
    const nameInp = card.querySelector(".roi-cand-name");
    const rawName = nameInp ? String(nameInp.value || "").trim() : "";
    const pMax = qVal(".roi-cand-power", 2500.0, false);
    return {
      name: rawName || "Battery " + String(idx + 1),
      nominal_capacity_wh: qVal(".roi-cand-cap", 5000.0, false),
      capex: qVal(".roi-cand-capex", 1699.0, false),
      charge_power_max_w: pMax,
      discharge_power_max_w: pMax,
      ac_rte: qVal(".roi-cand-rte", 75.0, false) / 100.0,
      soc_min: qVal(".roi-cand-soc-min", 10.0, false) / 100.0,
      soc_max: qVal(".roi-cand-soc-max", 100.0, false) / 100.0,
      rated_cycles: qVal(".roi-cand-cycles", 10000, true),
      warranty_years: defaultWarrantyYears,
    };
  });
}

function buildBatteryRoiPayload(extra) {
  const payload = Object.assign({}, extra || {});
  const strMappings = [
    ["battery-roi-backend", "backend"],
    ["battery-roi-currency", "currency_symbol"],
  ];
  strMappings.forEach(function (pair) {
    const val = readRoiTrimmedById(pair[0]);
    if (val !== null) {
      payload[pair[1]] = val;
    }
  });

  const numMappings = [
    ["battery-roi-days", "historic_days", true, 1.0],
    ["battery-roi-pv-sell", "pv_sell_price", false, 1.0],
    ["battery-roi-inflation", "elec_inflation_rate", false, 0.01],
    ["battery-roi-discount", "discount_rate", false, 0.01],
    ["battery-roi-degradation", "annual_degradation_rate", false, 0.01],
    ["battery-roi-warranty", "horizon_warranty_years", true, 1.0],
    ["battery-roi-lifetime", "horizon_lifetime_years", true, 1.0],
  ];
  numMappings.forEach(function (spec) {
    const val = readRoiNumberById(spec[0], spec[2]);
    if (val !== null) {
      payload[spec[1]] = val * spec[3];
    }
  });

  const boolMappings = [
    ["battery-roi-compare-arbitrage", "compare_grid_arbitrage"],
    ["battery-roi-include-deferrables", "include_deferrable_loads"],
    ["battery-roi-use-cache", "use_cached_history"],
  ];
  boolMappings.forEach(function (pair) {
    const chk = document.getElementById(pair[0]);
    if (chk) {
      payload[pair[1]] = Boolean(chk.checked);
    }
  });

  if (!payload.batteries) {
    const wYr = payload.horizon_warranty_years || 10;
    const candidates = collectBatteryRoiCandidates(wYr);
    if (candidates) {
      payload.batteries = candidates;
    }
  }
  return payload;
}

async function runBatteryTechnoEconomic() {
  const extra = inputToJson();
  if (extra === 0) {
    return;
  }
  const payload = buildBatteryRoiPayload(extra);

  showChangeStatus("loading");
  try {
    const response = await fetch("action/battery-techno-economic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (response.ok) {
      const loaderEl = document.getElementById("loader");
      if (loaderEl) {
        loaderEl.classList.remove("loading");
      }
      await getTemplate();
      void refreshLastRunBanner();
      showChangeStatus(response.status, {});
    } else {
      let msg = "";
      try {
        msg = await response.text();
      } catch (_e) {
        msg = "HTTP " + String(response.status);
      }
      showChangeStatus(response.status, [msg]);
    }
  } catch (error) {
    showChangeStatus(0, [String(error)]);
  }
}

const ACTION_FORM_CONTROL_IDS = [
  "optim-publish-prefix",
  "optim-entity-save",
  "mpc-prediction-horizon",
  "mpc-soc-init",
  "mpc-soc-final",
  "mpc-def-operating-hours",
  "mpc-def-start-timesteps",
  "mpc-def-end-timesteps",
  "mlf-model-type",
  "mlf-var-model",
  "mlf-sklearn-model",
  "mlf-num-lags",
  "mlf-historic-days",
  "mlf-split-date-delta",
  "mlf-n-trials",
  "mlf-predict-entity-id",
  "mlf-predict-unit",
  "mlf-predict-friendly-name",
  "mlf-perform-backtest",
  "mlf-predict-publish",
  "calib-var-model",
  "calib-days-to-retrieve",
  "calib-test-days",
  "calib-val-days",
  "mlr-csv-file",
  "mlr-model-type",
  "mlr-regression-model",
  "mlr-features",
  "mlr-target",
  "mlr-timestamp",
  "mlr-date-features",
  "mlr-new-values",
  "mlr-predict-entity-id",
  "mlr-predict-unit",
  "mlr-predict-friendly-name",
  "export-sensor-list",
  "export-csv-filename",
  "export-start-time",
  "export-end-time",
  "export-resample-freq",
  "export-handle-nan",
  "export-timestamp-col",
  "export-decimal-places",
];

const CONFIG_BACKED_CONTROL_IDS = new Set([
  "mpc-soc-init",
  "mpc-soc-final",
  "mpc-def-operating-hours",
  "mlf-model-type",
  "mlf-var-model",
  "mlf-sklearn-model",
  "mlf-num-lags",
  "mlf-historic-days",
  "mlf-split-date-delta",
  "mlf-n-trials",
  "mlf-perform-backtest",
  "calib-var-model",
  "mlr-regression-model",
]);

const CANONICAL_DATE_FEATURES = [
  "year",
  "month",
  "day_of_week",
  "day_of_year",
  "day",
  "hour",
];

let configPrefillReady = false;

function formatDefaultExportStartTime(daysAgo) {
  const dt = new Date();
  dt.setDate(dt.getDate() - (daysAgo || 7));
  const pad = function (n) {
    return n < 10 ? "0" + String(n) : String(n);
  };
  return (
    String(dt.getFullYear()) +
    "-" +
    pad(dt.getMonth() + 1) +
    "-" +
    pad(dt.getDate()) +
    " 00:00:00"
  );
}

function isControlUserEdited(el) {
  return Boolean(el && el.dataset && el.dataset.userEdited === "1");
}

function setControlIfUnedited(id, value) {
  const el = document.getElementById(id);
  if (!el || isControlUserEdited(el)) {
    return;
  }
  if (value !== null && value !== undefined && String(value) !== "") {
    el.value = String(value);
  }
}

function shouldSkipUnprefilledControl(id) {
  if (configPrefillReady || !CONFIG_BACKED_CONTROL_IDS.has(id)) {
    return false;
  }
  return !isControlUserEdited(document.getElementById(id));
}

function computeEffectiveRegressorOrder(featuresRaw, dateFeaturesRaw, timestampRaw) {
  const featParsed = parseStringListValue(featuresRaw);
  const order = featParsed.ok ? featParsed.values.slice() : [];
  if (String(timestampRaw || "").trim()) {
    const dfParsed = parseStringListValue(dateFeaturesRaw);
    const requested = dfParsed.ok ? dfParsed.values : [];
    CANONICAL_DATE_FEATURES.forEach(function (dfName) {
      if (requested.includes(dfName) && !order.includes(dfName)) {
        order.push(dfName);
      }
    });
  }
  return order;
}

function updateRegressorFeatureOrderHint() {
  const hintEl = document.getElementById("mlr-effective-order-hint");
  if (!hintEl) {
    return;
  }
  const order = computeEffectiveRegressorOrder(
    readRoiTrimmedById("mlr-features"),
    readRoiTrimmedById("mlr-date-features"),
    readRoiTrimmedById("mlr-timestamp")
  );
  hintEl.textContent = order.length
    ? "Effective order: " + order.join(", ")
    : "Effective order: (enter Feature Columns)";
}

function initActionParameterForms() {
  configPrefillReady = false;
  setControlIfUnedited("export-start-time", formatDefaultExportStartTime(7));
  ACTION_FORM_CONTROL_IDS.forEach(function (id) {
    const el = document.getElementById(id);
    if (!el || typeof el.addEventListener !== "function") {
      return;
    }
    const onControlEdit = function () {
      if (el.dataset) {
        el.dataset.userEdited = "1";
      }
      if (id === "mlr-features" || id === "mlr-date-features" || id === "mlr-timestamp") {
        updateRegressorFeatureOrderHint();
      }
    };
    el.addEventListener("input", onControlEdit);
    el.addEventListener("change", onControlEdit);
  });
  updateRegressorFeatureOrderHint();
}

function appendUniqueSensors(target, candidate) {
  if (Array.isArray(candidate)) {
    candidate.forEach(function (item) {
      appendUniqueSensors(target, item);
    });
    return;
  }
  if (typeof candidate === "string") {
    const trimmed = candidate.trim();
    if (trimmed && !target.includes(trimmed)) {
      target.push(trimmed);
    }
  }
}

function populateMpcFormFromConfig(config) {
  const targetSoc = config.battery_target_state_of_charge;
  if (Array.isArray(targetSoc) && targetSoc.length > 0) {
    const formatted = JSON.stringify(targetSoc);
    setControlIfUnedited("mpc-soc-init", formatted);
    setControlIfUnedited("mpc-soc-final", formatted);
  } else if (typeof targetSoc === "number" && Number.isFinite(targetSoc)) {
    setControlIfUnedited("mpc-soc-init", targetSoc);
    setControlIfUnedited("mpc-soc-final", targetSoc);
  }
  const numDef = Number(config.number_of_deferrable_loads);
  if (
    Number.isFinite(numDef) &&
    numDef > 0 &&
    Array.isArray(config.operating_hours_of_each_deferrable_load)
  ) {
    setControlIfUnedited(
      "mpc-def-operating-hours",
      JSON.stringify(config.operating_hours_of_each_deferrable_load.slice(0, numDef))
    );
  }
}

function populateForecasterFormFromConfig(config) {
  const loadSensor =
    typeof config.sensor_power_load_no_var_loads === "string"
      ? config.sensor_power_load_no_var_loads.trim()
      : "";
  const varModel =
    typeof config.var_model === "string" ? config.var_model.trim() : "";
  if (loadSensor) {
    setControlIfUnedited("calib-var-model", loadSensor);
  }
  const resolvedVarModel =
    varModel && varModel !== "sensor.power_load_no_var_loads"
      ? varModel
      : loadSensor || varModel;
  if (resolvedVarModel) {
    setControlIfUnedited("mlf-var-model", resolvedVarModel);
  }
  setControlIfUnedited("mlf-model-type", config.model_type);
  setControlIfUnedited("mlf-sklearn-model", config.sklearn_model);
  setControlIfUnedited("mlf-num-lags", config.num_lags);
  setControlIfUnedited("mlf-split-date-delta", config.split_date_delta);
  setControlIfUnedited("mlf-n-trials", config.n_trials);
  const histDays = Number(config.historic_days_to_retrieve);
  if (Number.isFinite(histDays) && histDays > 0) {
    setControlIfUnedited("mlf-historic-days", Math.max(9, Math.round(histDays)));
  }
  const backtestChk = document.getElementById("mlf-perform-backtest");
  if (
    backtestChk &&
    !isControlUserEdited(backtestChk) &&
    typeof config.perform_backtest === "boolean"
  ) {
    backtestChk.checked = config.perform_backtest;
  }
}

function populateExportAndRegressorFromConfig(config) {
  setControlIfUnedited("mlr-regression-model", config.regression_model);
  const sensors = [];
  appendUniqueSensors(sensors, config.sensor_power_load_no_var_loads);
  appendUniqueSensors(sensors, config.sensor_power_photovoltaics);
  if (config.set_use_battery) {
    appendUniqueSensors(sensors, config.sensor_power_battery);
    appendUniqueSensors(sensors, config.sensor_battery_state_of_charge);
  }
  if (sensors.length > 0) {
    setControlIfUnedited("export-sensor-list", sensors.join(", "));
  }
}

function populateActionFormsFromConfig(config) {
  if (!config || typeof config !== "object") {
    return;
  }
  populateMpcFormFromConfig(config);
  populateForecasterFormFromConfig(config);
  populateExportAndRegressorFromConfig(config);
  configPrefillReady = true;
}

// Legacy runtime parameter aliases from src/emhass/data/associations.csv
const LEGACY_RUNTIME_ALIASES = {
  optimization_time_step: ["freq"],
  historic_days_to_retrieve: ["days_to_retrieve"],
  sensor_power_photovoltaics: ["var_PV"],
  sensor_power_photovoltaics_forecast: ["var_PV_forecast"],
  sensor_power_battery: ["var_battery_power"],
  sensor_battery_state_of_charge: ["var_battery_soc"],
  sensor_power_load_no_var_loads: ["var_load"],
  sensor_replace_zero: ["var_replace_zero"],
  sensor_linear_interp: ["var_interp"],
  Latitude: ["lat"],
  Longitude: ["lon"],
  Altitude: ["alt"],
  number_of_deferrable_loads: ["num_def_loads"],
  nominal_power_of_deferrable_loads: ["P_deferrable_nom"],
  operating_hours_of_each_deferrable_load: ["def_total_hours"],
  treat_deferrable_load_as_semi_cont: ["treat_def_as_semi_cont"],
  set_deferrable_load_single_constant: ["set_def_constant"],
  set_deferrable_startup_penalty: ["def_start_penalty"],
  delta_forecast_daily: ["delta_forecast"],
  load_peak_hours_cost: ["load_cost_hp"],
  load_offpeak_hours_cost: ["load_cost_hc"],
  production_price_forecast_method: ["prod_price_forecast_method"],
  photovoltaic_production_sell_price: ["prod_sell_price"],
  start_timesteps_of_each_deferrable_load: ["def_start_timestep"],
  end_timesteps_of_each_deferrable_load: ["def_end_timestep"],
  load_peak_hour_periods: ["list_hp_periods"],
  maximum_power_from_grid: ["P_from_grid_max"],
  maximum_power_to_grid: ["P_to_grid_max"],
  pv_module_model: ["module_model"],
  pv_inverter_model: ["inverter_model"],
  number_of_batteries: ["num_batteries"],
  battery_discharge_power_max: ["Pd_max"],
  battery_charge_power_max: ["Pc_max"],
  battery_discharge_efficiency: ["eta_disch"],
  battery_charge_efficiency: ["eta_ch"],
  battery_nominal_energy_capacity: ["Enom"],
  battery_minimum_state_of_charge: ["SOCmin"],
  battery_maximum_state_of_charge: ["SOCmax"],
  battery_target_state_of_charge: ["SOCtarget"],
};

function hasManualKey(manualData, key) {
  if (!manualData || typeof manualData !== "object") {
    return false;
  }
  if (Object.prototype.hasOwnProperty.call(manualData, key)) {
    return true;
  }
  const aliases = Object.prototype.hasOwnProperty.call(LEGACY_RUNTIME_ALIASES, key)
    ? LEGACY_RUNTIME_ALIASES[key]
    : null;
  return Boolean(
    aliases &&
      aliases.some(function (alias) {
        return Object.prototype.hasOwnProperty.call(manualData, alias);
      })
  );
}

function stripWrappingQuotes(token) {
  const s = String(token || "").trim();
  if (
    s.length >= 2 &&
    ((s[0] === '"' && s[s.length - 1] === '"') ||
      (s[0] === "'" && s[s.length - 1] === "'"))
  ) {
    return s.slice(1, -1).trim();
  }
  return s;
}

function parseStringListValue(raw) {
  const trimmed = String(raw || "").trim();
  if (!trimmed) {
    return { ok: true, values: [] };
  }
  if (trimmed[0] === "[") {
    try {
      const parsed = JSON.parse(trimmed);
      if (!Array.isArray(parsed)) {
        return { ok: false, values: [] };
      }
      const cleaned = parsed
        .map(function (item) {
          return String(item === null || item === undefined ? "" : item).trim();
        })
        .filter(Boolean);
      return { ok: true, values: cleaned };
    } catch (_err) {
      return { ok: false, values: [] };
    }
  }
  const tokens = trimmed
    .split(",")
    .map(stripWrappingQuotes)
    .filter(Boolean);
  return { ok: true, values: tokens };
}

function parseRawListItems(trimmed) {
  if (trimmed[0] !== "[") {
    return { ok: true, isArrayLiteral: false, items: trimmed.split(",") };
  }
  try {
    const parsed = JSON.parse(trimmed);
    if (!Array.isArray(parsed)) {
      return { ok: false, isArrayLiteral: true, items: [] };
    }
    return { ok: true, isArrayLiteral: true, items: parsed };
  } catch (_err) {
    return { ok: false, isArrayLiteral: true, items: [] };
  }
}

function parseSingleNumericToken(item, isInt) {
  if (item === null || item === undefined || typeof item === "boolean") {
    return null;
  }
  const str = String(item).trim();
  if (!str) {
    return null;
  }
  const num = Number(str);
  if (!Number.isFinite(num)) {
    return null;
  }
  if (isInt && !Number.isInteger(num)) {
    return null;
  }
  return num;
}

function parseNumberListValue(raw, isInt) {
  const trimmed = String(raw || "").trim();
  if (!trimmed) {
    return { ok: true, empty: true, isArrayLiteral: false, values: [] };
  }
  const splitRes = parseRawListItems(trimmed);
  if (!splitRes.ok) {
    return { ok: false, empty: false, isArrayLiteral: splitRes.isArrayLiteral, values: [] };
  }
  const values = [];
  for (const item of splitRes.items) {
    const num = parseSingleNumericToken(item, isInt);
    if (num === null) {
      return { ok: false, empty: false, isArrayLiteral: splitRes.isArrayLiteral, values: [] };
    }
    values.push(num);
  }
  return {
    ok: values.length > 0,
    empty: false,
    isArrayLiteral: splitRes.isArrayLiteral,
    values: values,
  };
}

function parseSocFieldValue(raw, keyName) {
  const parsed = parseNumberListValue(raw, false);
  if (parsed.empty) {
    return { ok: true, empty: true, value: null };
  }
  if (!parsed.ok) {
    return {
      ok: false,
      error: keyName + " must be a numeric fraction between 0 and 1 (e.g. 0.5).",
    };
  }
  for (const v of parsed.values) {
    if (v < 0 || v > 1) {
      return {
        ok: false,
        error: keyName + " must be a fraction between 0 and 1 (e.g. 0.5 for 50%, not " + String(v) + ").",
      };
    }
  }
  const val =
    !parsed.isArrayLiteral && parsed.values.length === 1
      ? parsed.values[0]
      : parsed.values;
  return { ok: true, empty: false, value: val };
}

function assignEditedRequiredString(id, key, label, payload, errors, manualData) {
  if (hasManualKey(manualData, key)) {
    return;
  }
  const el = document.getElementById(id);
  if (!isControlUserEdited(el)) {
    return;
  }
  const val = readRoiTrimmedById(id);
  if (!val) {
    errors.push(label + " (" + key + ") is required.");
    return;
  }
  payload[key] = val;
}

function assignDerivedVarModel(id, label, payload, errors, manualData) {
  if (
    hasManualKey(manualData, "sensor_power_load_no_var_loads") &&
    !isControlUserEdited(document.getElementById(id))
  ) {
    return;
  }
  assignRequiredString(id, "var_model", label, payload, errors, manualData);
}

function assignRequiredString(id, key, label, payload, errors, manualData) {
  if (hasManualKey(manualData, key) || shouldSkipUnprefilledControl(id)) {
    return;
  }
  const val = readRoiTrimmedById(id);
  if (!val) {
    errors.push(label + " (" + key + ") is required.");
    return;
  }
  payload[key] = val;
}

function assignOptionalString(id, key, payload, manualData) {
  if (hasManualKey(manualData, key) || shouldSkipUnprefilledControl(id)) {
    return;
  }
  const val = readRoiTrimmedById(id);
  if (val !== null) {
    payload[key] = val;
  }
}

function assignRequiredInt(id, key, label, minVal, payload, errors, manualData) {
  if (hasManualKey(manualData, key) || shouldSkipUnprefilledControl(id)) {
    return;
  }
  const val = readRoiNumberById(id, true);
  if (val === null || val < minVal) {
    errors.push(label + " (" + key + ") must be an integer >= " + String(minVal) + ".");
    return;
  }
  payload[key] = val;
}

function assignCheckboxBool(id, key, payload, manualData, onlyWhenChecked) {
  if (hasManualKey(manualData, key) || shouldSkipUnprefilledControl(id)) {
    return;
  }
  const chk = document.getElementById(id);
  if (!chk) {
    return;
  }
  const checked = Boolean(chk.checked);
  if (!onlyWhenChecked || checked) {
    payload[key] = checked;
  }
}

function assignOptionalNumList(id, key, label, isInt, payload, errors, manualData) {
  if (hasManualKey(manualData, key) || shouldSkipUnprefilledControl(id)) {
    return;
  }
  const raw = readRoiTrimmedById(id);
  if (raw === null) {
    return;
  }
  const parsed = parseNumberListValue(raw, isInt);
  if (!parsed.ok) {
    errors.push(label + " (" + key + ") must be a comma-separated list or JSON array of numbers.");
    return;
  }
  payload[key] = parsed.values;
}

function assignMpcSocField(id, key, payload, errors, manualData) {
  if (hasManualKey(manualData, key) || shouldSkipUnprefilledControl(id)) {
    return;
  }
  if (
    hasManualKey(manualData, "battery_target_state_of_charge") &&
    !isControlUserEdited(document.getElementById(id))
  ) {
    return;
  }
  const raw = readRoiTrimmedById(id);
  const res = parseSocFieldValue(raw, key);
  if (!res.ok) {
    errors.push(res.error);
  } else if (!res.empty) {
    payload[key] = res.value;
  }
}

function buildDayaheadFormPayload(manualData) {
  const payload = {};
  assignOptionalString("optim-publish-prefix", "publish_prefix", payload, manualData);
  assignCheckboxBool("optim-entity-save", "entity_save", payload, manualData, true);
  return { errors: [], payload: payload };
}

function buildPublishFormPayload(manualData) {
  const payload = {};
  assignOptionalString("optim-publish-prefix", "publish_prefix", payload, manualData);
  return { errors: [], payload: payload };
}

function buildMpcFormPayload(manualData) {
  if (!document.getElementById("mpc-prediction-horizon")) {
    return { errors: [], payload: {} };
  }
  const payload = {};
  const errors = [];
  assignOptionalString("optim-publish-prefix", "publish_prefix", payload, manualData);
  assignCheckboxBool("optim-entity-save", "entity_save", payload, manualData, true);
  assignRequiredInt(
    "mpc-prediction-horizon",
    "prediction_horizon",
    "Prediction Horizon",
    2,
    payload,
    errors,
    manualData
  );
  assignMpcSocField("mpc-soc-init", "soc_init", payload, errors, manualData);
  assignMpcSocField("mpc-soc-final", "soc_final", payload, errors, manualData);
  assignOptionalNumList(
    "mpc-def-operating-hours",
    "operating_hours_of_each_deferrable_load",
    "Deferrable Operating Hours",
    false,
    payload,
    errors,
    manualData
  );
  assignOptionalNumList(
    "mpc-def-start-timesteps",
    "start_timesteps_of_each_deferrable_load",
    "Deferrable Start Timesteps",
    true,
    payload,
    errors,
    manualData
  );
  assignOptionalNumList(
    "mpc-def-end-timesteps",
    "end_timesteps_of_each_deferrable_load",
    "Deferrable End Timesteps",
    true,
    payload,
    errors,
    manualData
  );
  return { errors: errors, payload: payload };
}

function buildForecastFitFormPayload(manualData) {
  if (!document.getElementById("mlf-model-type")) {
    return { errors: [], payload: {} };
  }
  const payload = {};
  const errors = [];
  assignEditedRequiredString("mlf-model-type", "model_type", "Model Type", payload, errors, manualData);
  assignDerivedVarModel("mlf-var-model", "Target Sensor", payload, errors, manualData);
  assignRequiredString("mlf-sklearn-model", "sklearn_model", "Sklearn Model", payload, errors, manualData);
  assignRequiredInt("mlf-num-lags", "num_lags", "Autoregressive Lags", 1, payload, errors, manualData);
  assignRequiredInt(
    "mlf-historic-days",
    "historic_days_to_retrieve",
    "Historic Days",
    9,
    payload,
    errors,
    manualData
  );
  assignRequiredString(
    "mlf-split-date-delta",
    "split_date_delta",
    "Test Split Window",
    payload,
    errors,
    manualData
  );
  assignCheckboxBool("mlf-perform-backtest", "perform_backtest", payload, manualData, false);
  return { errors: errors, payload: payload };
}

function buildForecastTuneFormPayload(manualData) {
  if (!document.getElementById("mlf-model-type")) {
    return { errors: [], payload: {} };
  }
  const payload = {};
  const errors = [];
  assignEditedRequiredString("mlf-model-type", "model_type", "Model Type", payload, errors, manualData);
  assignDerivedVarModel("mlf-var-model", "Target Sensor", payload, errors, manualData);
  assignRequiredString(
    "mlf-split-date-delta",
    "split_date_delta",
    "Test Split Window",
    payload,
    errors,
    manualData
  );
  assignRequiredInt("mlf-n-trials", "n_trials", "Tune Trials", 1, payload, errors, manualData);
  return { errors: errors, payload: payload };
}

function buildForecastPredictFormPayload(manualData) {
  if (!document.getElementById("mlf-model-type")) {
    return { errors: [], payload: {} };
  }
  const payload = {};
  const errors = [];
  assignEditedRequiredString("mlf-model-type", "model_type", "Model Type", payload, errors, manualData);
  assignDerivedVarModel("mlf-var-model", "Target Sensor", payload, errors, manualData);
  assignCheckboxBool("mlf-predict-publish", "model_predict_publish", payload, manualData, false);
  assignOptionalString("mlf-predict-entity-id", "model_predict_entity_id", payload, manualData);
  assignOptionalString("mlf-predict-unit", "model_predict_unit_of_measurement", payload, manualData);
  assignOptionalString("mlf-predict-friendly-name", "model_predict_friendly_name", payload, manualData);
  return { errors: errors, payload: payload };
}

function buildForecastCalibrationFormPayload(manualData) {
  if (!document.getElementById("calib-var-model")) {
    return { errors: [], payload: {} };
  }
  const payload = {};
  const errors = [];
  assignDerivedVarModel("calib-var-model", "Load Sensor", payload, errors, manualData);
  assignRequiredInt(
    "calib-days-to-retrieve",
    "calibration_days_to_retrieve",
    "History Days",
    1,
    payload,
    errors,
    manualData
  );
  assignRequiredInt(
    "calib-test-days",
    "calibration_test_days",
    "Test Window",
    1,
    payload,
    errors,
    manualData
  );
  assignRequiredInt(
    "calib-val-days",
    "calibration_val_days",
    "Validation Window",
    1,
    payload,
    errors,
    manualData
  );
  return { errors: errors, payload: payload };
}

function assignRequiredStringList(id, key, label, payload, errors, manualData) {
  if (hasManualKey(manualData, key)) {
    return;
  }
  const parsed = parseStringListValue(readRoiTrimmedById(id));
  if (!parsed.ok || parsed.values.length === 0) {
    errors.push(label + " (" + key + ") requires at least one entry.");
    return;
  }
  payload[key] = parsed.values;
}

function assignOptionalStringList(id, key, label, payload, errors, manualData) {
  if (hasManualKey(manualData, key)) {
    return;
  }
  const parsed = parseStringListValue(readRoiTrimmedById(id));
  if (!parsed.ok) {
    errors.push(label + " (" + key + ") must be a comma-separated list or JSON string array.");
    return;
  }
  payload[key] = parsed.values;
}

function buildRegressorFitFormPayload(manualData) {
  if (!document.getElementById("mlr-csv-file")) {
    return { errors: [], payload: {} };
  }
  const payload = {};
  const errors = [];
  assignRequiredString("mlr-csv-file", "csv_file", "CSV Filename", payload, errors, manualData);
  assignRequiredString("mlr-model-type", "model_type", "Model Type", payload, errors, manualData);
  assignRequiredString(
    "mlr-regression-model",
    "regression_model",
    "Regression Model",
    payload,
    errors,
    manualData
  );
  assignRequiredStringList("mlr-features", "features", "Feature Columns", payload, errors, manualData);
  assignRequiredString("mlr-target", "target", "Target Column", payload, errors, manualData);
  const hasManualCsvSchema =
    hasManualKey(manualData, "csv_file") ||
    hasManualKey(manualData, "features") ||
    hasManualKey(manualData, "target");
  if (
    !hasManualKey(manualData, "timestamp") &&
    (!hasManualCsvSchema || isControlUserEdited(document.getElementById("mlr-timestamp")))
  ) {
    payload.timestamp = readRoiTrimmedById("mlr-timestamp");
  }
  if (
    !hasManualCsvSchema ||
    isControlUserEdited(document.getElementById("mlr-date-features"))
  ) {
    assignOptionalStringList("mlr-date-features", "date_features", "Date Features", payload, errors, manualData);
  }

  const effectiveTs = hasManualKey(manualData, "timestamp") ? manualData.timestamp : payload.timestamp;
  const effectiveDf = hasManualKey(manualData, "date_features")
    ? manualData.date_features
    : payload.date_features;
  if (Array.isArray(effectiveDf) && effectiveDf.length > 0 && !effectiveTs) {
    errors.push("Timestamp Column (timestamp) is required when Date Features are specified.");
  }
  return { errors: errors, payload: payload };
}

function buildRegressorPredictFormPayload(manualData) {
  if (!document.getElementById("mlr-model-type")) {
    return { errors: [], payload: {} };
  }
  const payload = {};
  const errors = [];
  assignRequiredString("mlr-model-type", "model_type", "Model Type", payload, errors, manualData);
  if (!hasManualKey(manualData, "new_values")) {
    const nvRes = parseNumberListValue(readRoiTrimmedById("mlr-new-values"), false);
    if (!nvRes.ok || nvRes.empty) {
      errors.push(
        "Predict Values (new_values) requires comma-separated numbers or a JSON numeric array."
      );
    } else {
      payload.new_values = nvRes.values;
    }
  }
  assignOptionalString("mlr-csv-file", "csv_file", payload, manualData);
  assignOptionalString("mlr-predict-entity-id", "mlr_predict_entity_id", payload, manualData);
  assignOptionalString("mlr-predict-unit", "mlr_predict_unit_of_measurement", payload, manualData);
  assignOptionalString(
    "mlr-predict-friendly-name",
    "mlr_predict_friendly_name",
    payload,
    manualData
  );
  return { errors: errors, payload: payload };
}

function checkInfluxSensorListPrefillReady(manualData, errors) {
  if (configPrefillReady || hasManualKey(manualData, "sensor_list")) {
    return true;
  }
  if (isControlUserEdited(document.getElementById("export-sensor-list"))) {
    return true;
  }
  void checkInfluxDBAndShowExport();
  errors.push(
    "Configuration is still loading (or could not be retrieved). Wait a moment and retry, or edit Sensors List (sensor_list) explicitly."
  );
  return false;
}

function buildInfluxExportFormPayload(manualData) {
  if (!document.getElementById("export-sensor-list")) {
    return { errors: [], payload: {} };
  }
  const payload = {};
  const errors = [];
  if (checkInfluxSensorListPrefillReady(manualData, errors)) {
    assignRequiredStringList(
      "export-sensor-list",
      "sensor_list",
      "Sensors List",
      payload,
      errors,
      manualData
    );
  }
  if (!hasManualKey(manualData, "csv_filename")) {
    const rawCsv = readRoiTrimmedById("export-csv-filename");
    if (!rawCsv) {
      errors.push("CSV Filename (csv_filename) is required.");
    } else {
      payload.csv_filename = rawCsv.toLowerCase().endsWith(".csv") ? rawCsv : rawCsv + ".csv";
    }
  }
  assignRequiredString("export-start-time", "start_time", "Start Time", payload, errors, manualData);
  assignOptionalString("export-end-time", "end_time", payload, manualData);
  assignOptionalString("export-resample-freq", "resample_freq", payload, manualData);
  assignOptionalString("export-handle-nan", "handle_nan", payload, manualData);
  assignOptionalString("export-timestamp-col", "timestamp_col_name", payload, manualData);
  assignRequiredInt(
    "export-decimal-places",
    "decimal_places",
    "Decimal Places",
    0,
    payload,
    errors,
    manualData
  );
  return { errors: errors, payload: payload };
}

const ACTION_PAYLOAD_BUILDERS = {
  "dayahead-optim": buildDayaheadFormPayload,
  "perfect-optim": buildDayaheadFormPayload,
  "publish-data": buildPublishFormPayload,
  "naive-mpc-optim": buildMpcFormPayload,
  "forecast-model-fit": buildForecastFitFormPayload,
  "forecast-model-tune": buildForecastTuneFormPayload,
  "forecast-model-predict": buildForecastPredictFormPayload,
  "forecast-calibration": buildForecastCalibrationFormPayload,
  "regressor-model-fit": buildRegressorFitFormPayload,
  "regressor-model-predict": buildRegressorPredictFormPayload,
  "export-influxdb-to-csv": buildInfluxExportFormPayload,
};

function buildActionRequestData(action, manualData) {
  const safeManual = manualData && typeof manualData === "object" ? manualData : {};
  const builder = Object.prototype.hasOwnProperty.call(ACTION_PAYLOAD_BUILDERS, action)
    ? ACTION_PAYLOAD_BUILDERS[action]
    : null;
  if (!builder) {
    return { errors: [], data: Object.assign({}, safeManual) };
  }
  const built = builder(safeManual);
  return {
    errors: built.errors,
    data: Object.assign({}, built.payload, safeManual),
  };
}
