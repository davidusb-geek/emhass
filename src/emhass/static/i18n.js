// EMHASS web UI locale loader.
// English stays in the HTML/JS/param_definitions files. Other languages live in
// static/locales/<lang>.json and only override display strings.
// No ES2020 syntax: the dashboard script must keep parsing on older browsers.

(function () {
  var STORAGE_KEY = "emhass_lang";
  var state = {
    lang: "en",
    languages: { en: "English" },
    catalog: {},
    fallback: {},
  };

  function lookup(tree, key) {
    if (!tree || !key) {
      return null;
    }
    var parts = String(key).split(".");
    var node = tree;
    for (var i = 0; i < parts.length; i++) {
      if (!node || typeof node !== "object" || !(parts[i] in node)) {
        return null;
      }
      node = node[parts[i]];
    }
    return typeof node === "string" ? node : null;
  }

  function interpolate(text, vars) {
    if (!vars) {
      return text;
    }
    return String(text).replace(/\{([a-zA-Z0-9_]+)\}/g, function (_m, name) {
      return Object.prototype.hasOwnProperty.call(vars, name) ? String(vars[name]) : "{" + name + "}";
    });
  }

  function t(key, vars) {
    var value = lookup(state.catalog, key);
    if (value === null) {
      value = lookup(state.fallback, key);
    }
    if (value === null) {
      return key;
    }
    return interpolate(value, vars);
  }

  function languageCode(value) {
    var short = String(value || "")
      .toLowerCase()
      .split("-")[0];
    return state.languages[short] ? short : null;
  }

  function homeAssistantLang() {
    try {
      if (!window.parent || window.parent === window) {
        return null;
      }
      return languageCode(window.parent.document.documentElement.lang);
    } catch (_err) {
      return null;
    }
  }

  function detectLang() {
    var params = new URLSearchParams(window.location.search);
    var requested = languageCode(params.get("lang"));
    if (requested) {
      return requested;
    }
    try {
      var stored = languageCode(localStorage.getItem(STORAGE_KEY));
      if (stored) {
        return stored;
      }
    } catch (_err) {}
    var haLang = homeAssistantLang();
    if (haLang) {
      return haLang;
    }
    var nav = languageCode(navigator.language);
    if (nav) {
      return nav;
    }
    return "en";
  }

  function fetchJson(url) {
    return fetch(url, { cache: "no-cache" }).then(function (response) {
      if (!response.ok) {
        throw new Error(url + " HTTP " + response.status);
      }
      return response.json();
    });
  }

  function applyAttr(el, attr, key) {
    if (!key) {
      return;
    }
    el.setAttribute(attr, t(key));
  }

  function apply(root) {
    var scope = root || document;
    var nodes = scope.querySelectorAll("[data-i18n]");
    for (var i = 0; i < nodes.length; i++) {
      var vars = null;
      var rawVars = nodes[i].getAttribute("data-i18n-vars");
      if (rawVars) {
        try {
          vars = JSON.parse(rawVars);
        } catch (_err) {
          vars = null;
        }
      }
      nodes[i].textContent = t(nodes[i].getAttribute("data-i18n"), vars);
    }
    var titled = scope.querySelectorAll("[data-i18n-title]");
    for (var j = 0; j < titled.length; j++) {
      applyAttr(titled[j], "title", titled[j].getAttribute("data-i18n-title"));
    }
    var labeled = scope.querySelectorAll("[data-i18n-aria]");
    for (var k = 0; k < labeled.length; k++) {
      applyAttr(labeled[k], "aria-label", labeled[k].getAttribute("data-i18n-aria"));
      if (labeled[k].tagName === "IMG") {
        labeled[k].setAttribute("alt", t(labeled[k].getAttribute("data-i18n-aria")));
      }
    }
    var placeholders = scope.querySelectorAll("[data-i18n-placeholder]");
    for (var p = 0; p < placeholders.length; p++) {
      applyAttr(
        placeholders[p],
        "placeholder",
        placeholders[p].getAttribute("data-i18n-placeholder")
      );
    }
    if (scope === document || scope === document.documentElement) {
      var titleKey = document.documentElement.getAttribute("data-i18n-title");
      if (titleKey) {
        document.title = t(titleKey);
      }
    }
  }

  function overlayNamed(defs, prefix) {
    if (!defs || typeof defs !== "object") {
      return defs;
    }
    var out = {};
    for (var section in defs) {
      if (!Object.prototype.hasOwnProperty.call(defs, section)) {
        continue;
      }
      out[section] = {};
      var items = defs[section] || {};
      for (var key in items) {
        if (!Object.prototype.hasOwnProperty.call(items, key)) {
          continue;
        }
        var spec = items[key];
        var copy = {};
        for (var field in spec) {
          if (Object.prototype.hasOwnProperty.call(spec, field)) {
            copy[field] = spec[field];
          }
        }
        var friendly = t(prefix + "." + key + ".friendly_name");
        var description = t(prefix + "." + key + ".Description");
        if (friendly !== prefix + "." + key + ".friendly_name") {
          copy.friendly_name = friendly;
        }
        if (description !== prefix + "." + key + ".Description") {
          copy.Description = description;
        }
        out[section][key] = copy;
      }
    }
    return out;
  }

  function mountSelector() {
    var links = document.getElementById("top-links");
    if (!links || document.getElementById("emhass-lang")) {
      return;
    }
    var wrap = document.createElement("label");
    wrap.className = "icon icon-btn lang-select";
    wrap.setAttribute("data-i18n-title", "ui.language");
    wrap.title = t("ui.language");
    var select = document.createElement("select");
    select.id = "emhass-lang";
    select.setAttribute("data-i18n-aria", "ui.language");
    select.setAttribute("aria-label", t("ui.language"));
    for (var code in state.languages) {
      if (!Object.prototype.hasOwnProperty.call(state.languages, code)) {
        continue;
      }
      var option = document.createElement("option");
      option.value = code;
      option.textContent = state.languages[code];
      if (code === state.lang) {
        option.selected = true;
      }
      select.appendChild(option);
    }
    select.addEventListener("change", function () {
      try {
        localStorage.setItem(STORAGE_KEY, select.value);
      } catch (_err) {}
      var url = new URL(window.location.href);
      url.searchParams.set("lang", select.value);
      window.location.assign(url.toString());
    });
    wrap.appendChild(select);
    links.insertBefore(wrap, links.firstChild);
  }

  function englishFallback() {
    return {};
  }

  function specText(spec) {
    if (!spec) {
      return null;
    }
    if (typeof spec === "string") {
      return t(spec);
    }
    if (spec.key) {
      return t(spec.key, spec.vars || {});
    }
    return null;
  }

  function localizePlotly(root) {
    if (!window.Plotly || typeof root.querySelectorAll !== "function") {
      return;
    }
    var plots = root.querySelectorAll(".js-plotly-plot");
    for (var i = 0; i < plots.length; i++) {
      var plot = plots[i];
      var meta = plot.layout && plot.layout.meta && plot.layout.meta.i18n;
      if (!meta) {
        continue;
      }
      try {
        var layoutUpdate = {};
        var title = specText(meta.title);
        if (title) {
          var suffix = meta.title_suffix || "";
          var subtitle = specText(meta.subtitle);
          if (subtitle) {
            suffix = "<br><sup>" + subtitle + "</sup>";
          }
          layoutUpdate["title.text"] = suffix ? title + suffix : title;
        }
        var xaxis = specText(meta.xaxis);
        if (xaxis) {
          layoutUpdate["xaxis.title.text"] = xaxis;
        }
        var yaxis = specText(meta.yaxis);
        if (yaxis) {
          layoutUpdate["yaxis.title.text"] = yaxis;
        }
        var yaxis2 = specText(meta.yaxis2);
        if (yaxis2) {
          layoutUpdate["yaxis2.title.text"] = yaxis2;
        }
        if (Object.keys(layoutUpdate).length) {
          window.Plotly.relayout(plot, layoutUpdate);
        }
        if (meta.annotations && plot.layout.annotations) {
          for (var a = 0; a < meta.annotations.length; a++) {
            var annotationUpdate = {};
            annotationUpdate["annotations[" + a + "].text"] = specText(meta.annotations[a]);
            window.Plotly.relayout(plot, annotationUpdate);
          }
        }
        if (meta.hover && plot.data) {
          window.Plotly.restyle(plot, { hovertemplate: t(meta.hover) });
        }
        if (plot.data) {
          for (var d = 0; d < plot.data.length; d++) {
            var trace = plot.data[d];
            var traceSpec = trace.meta && trace.meta.i18n;
            var traceName = specText(traceSpec);
            if (traceName) {
              window.Plotly.restyle(plot, { name: traceName }, [d]);
            }
            var labelSpecs = meta.pie_labels && meta.pie_labels[d];
            if (labelSpecs && trace.labels) {
              var labels = [];
              for (var l = 0; l < labelSpecs.length; l++) {
                labels.push(specText(labelSpecs[l]) || trace.labels[l]);
              }
              window.Plotly.restyle(plot, { labels: [labels] }, [d]);
            }
          }
        }
      } catch (_err) {}
    }
  }

  function localizeResults(root) {
    if (!root) {
      return;
    }
    apply(root);
    if (state.lang !== "en") {
      localizePlotly(root);
    }
  }

  function scheduleLocalizeResults(root) {
    localizeResults(root);
    var tries = 0;
    var timer = setInterval(function () {
      tries += 1;
      localizeResults(root);
      if (tries >= 6) {
        clearInterval(timer);
      }
    }, 120);
  }

  function start() {
    state.fallback = englishFallback();
    state.catalog = state.fallback;
    return fetchJson("static/locales/languages.json")
      .then(function (languages) {
        if (languages && typeof languages === "object") {
          state.languages = languages;
        }
        return fetchJson("static/locales/en.json");
      })
      .then(function (english) {
        state.fallback = english || {};
        state.lang = detectLang();
        if (state.lang === "en") {
          state.catalog = state.fallback;
          return null;
        }
        return fetchJson("static/locales/" + state.lang + ".json").catch(function () {
          state.lang = "en";
          return state.fallback;
        });
      })
      .then(function (catalog) {
        if (catalog) {
          state.catalog = catalog;
        }
        document.documentElement.lang = state.lang;
        apply(document);
        mountSelector();
      })
      .catch(function () {
        state.lang = "en";
        document.documentElement.lang = "en";
      });
  }

  var ready = start();

  window.emhassI18n = {
    ready: ready,
    t: t,
    apply: apply,
    lang: function () {
      return state.lang;
    },
    localizeParamDefinitions: function (defs) {
      return overlayNamed(defs, "params");
    },
    localizeRuntimeParams: function (defs) {
      return overlayNamed(defs, "runtime");
    },
    localizeResults: localizeResults,
    scheduleLocalizeResults: scheduleLocalizeResults,
  };
})();
