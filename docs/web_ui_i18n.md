# Web UI locale

The EMHASS web UI ships in English. Other languages are optional overlays.

## Files

- `src/emhass/static/locales/languages.json` lists the languages shown in the selector.
- `src/emhass/static/locales/en.json` is the English catalog. Its `params` and `runtime` entries must match `friendly_name` and `Description` in `param_definitions.json` and `runtime_params.json`.
- `src/emhass/static/locales/<lang>.json` overrides display strings for that language.
- `src/emhass/static/i18n.js` loads the catalog, applies `data-i18n*` markers, and falls back to English when a key is missing.
- `src/emhass/web_ui_i18n.py` reads the same catalogs when the server builds result headings and Plotly figures.
- Result markup carries stable keys (`data-i18n`, Plotly `layout.meta.i18n`, and each translated trace `meta.i18n`). The stored HTML stays in English. The browser looks up the active language by key, so a later English wording change does not drop the translation.
- The login page on the API port uses the same catalogs. It follows `?lang=` and then the browser `Accept-Language` header. Home Assistant ingress does not use that page.

Configuration keys, section ids (`Deferrable Loads`, `Solar System (PV)`, …), and select option values stay in English. Only labels, help text, titles and accessible names are translated.

## Add a language

1. Copy `en.json` to `<lang>.json` and translate the string values. Keep every key. A missing key falls back to English; a test fails if a shipped catalog drops a key.
2. Add `"<lang>": "<native name>"` to `languages.json`.
3. Open the UI with `?lang=<lang>`, or pick the language in the header. The choice is stored in `localStorage` as `emhass_lang`. If nothing is stored and the page is opened from the Home Assistant sidebar, the Home Assistant user language is used when a catalog exists. Otherwise the browser language is used.

A missing key falls back to English. Do not translate `param_definitions.json` in place: that file is the configuration schema and the source of truth for defaults.

Write each catalog entry as a whole sentence. Put changing values in placeholders such as `{error}` or `{n}`, and keep those placeholder names unchanged in every language.

This locale covers the EMHASS web UI. The Home Assistant app Configuration tab is translated separately, in the add-on repository, with `translations/<language>.yaml`.
