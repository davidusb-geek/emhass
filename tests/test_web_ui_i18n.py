"""Locale catalogs for the EMHASS web UI."""

import json
from pathlib import Path

UI_ROOT = Path(__file__).resolve().parents[1] / "src" / "emhass"
LOCALES = UI_ROOT / "static" / "locales"
PARAM_DEFINITIONS = json.loads(
    (UI_ROOT / "static" / "data" / "param_definitions.json").read_text(encoding="utf-8")
)
RUNTIME_PARAMS = json.loads(
    (UI_ROOT / "static" / "data" / "runtime_params.json").read_text(encoding="utf-8")
)


def _load(name: str) -> dict:
    return json.loads((LOCALES / name).read_text(encoding="utf-8"))


def _keys(tree: dict) -> set[str]:
    found: set[str] = set()

    def walk(node, prefix: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{prefix}.{key}" if prefix else key)
        else:
            found.add(prefix)

    walk(tree, "")
    return found


def test_languages_index_lists_shipped_catalogs():
    languages = _load("languages.json")
    assert languages["en"] == "English"
    for code in languages:
        assert (LOCALES / f"{code}.json").is_file(), code


def test_english_catalog_matches_param_definitions():
    english = _load("en.json")
    for section in PARAM_DEFINITIONS.values():
        for key, spec in section.items():
            assert english["params"][key]["friendly_name"] == spec["friendly_name"]
            assert english["params"][key]["Description"] == spec["Description"]
    for section in RUNTIME_PARAMS.values():
        for key, spec in section.items():
            assert english["runtime"][key]["friendly_name"] == spec["friendly_name"]
            assert english["runtime"][key]["Description"] == spec["Description"]


def test_spanish_catalog_covers_english_keys():
    english = _keys(_load("en.json"))
    spanish = _keys(_load("es.json"))
    missing = sorted(english - spanish)
    extra = sorted(spanish - english)
    assert missing == []
    assert extra == []


def test_html_i18n_keys_exist_in_english_catalog():
    english = _load("en.json")
    ui_keys = set(english["ui"])
    html_files = [
        UI_ROOT / "templates" / "index.html",
        UI_ROOT / "templates" / "configuration.html",
        UI_ROOT / "static" / "basic.html",
        UI_ROOT / "static" / "advanced.html",
        UI_ROOT / "static" / "configuration_list.html",
    ]
    missing = []
    for path in html_files:
        text = path.read_text(encoding="utf-8")
        for attr in ("data-i18n", "data-i18n-title", "data-i18n-aria", "data-i18n-placeholder"):
            needle = f'{attr}="'
            start = 0
            while True:
                pos = text.find(needle, start)
                if pos < 0:
                    break
                pos += len(needle)
                end = text.find('"', pos)
                key = text[pos:end]
                start = end + 1
                if key.startswith("ui.") and key[3:] not in ui_keys:
                    missing.append(f"{path.name}:{key}")
    assert missing == []


def test_param_definition_keys_are_unchanged_identifiers():
    """Locale overlays must not rename configuration keys or section ids."""
    assert "Local" in PARAM_DEFINITIONS
    assert "Deferrable Loads" in PARAM_DEFINITIONS
    assert "costfun" in PARAM_DEFINITIONS["Local"]


def _placeholders(text: str) -> set[str]:
    found: set[str] = set()
    start = 0
    while True:
        open_at = text.find("{", start)
        close_at = text.find("}", open_at + 1) if open_at >= 0 else -1
        if open_at < 0 or close_at < 0:
            return found
        found.add(text[open_at + 1 : close_at])
        start = close_at + 1


def test_js_i18n_keys_exist_in_english_catalog():
    english = _load("en.json")
    ui_keys = set(english["ui"])
    missing = []
    for path in (
        UI_ROOT / "static" / "script.js",
        UI_ROOT / "static" / "configuration_script.js",
        UI_ROOT / "static" / "i18n.js",
    ):
        text = path.read_text(encoding="utf-8")
        start = 0
        needle = 't("ui.'
        while True:
            pos = text.find(needle, start)
            if pos < 0:
                break
            pos += len(needle)
            end = text.find('"', pos)
            key = text[pos:end]
            start = end + 1
            if key and key not in ui_keys:
                missing.append(f"{path.name}:ui.{key}")
        start = 0
        needle = '"ui.'
        while True:
            pos = text.find(needle, start)
            if pos < 0:
                break
            pos += len(needle)
            end = text.find('"', pos)
            key = text[pos:end]
            start = end + 1
            if key and key not in ui_keys:
                missing.append(f"{path.name}:ui.{key}")
    assert missing == []


def test_html_english_matches_catalog():
    """Visible English in the templates must match the English catalog."""
    english = _load("en.json")["ui"]
    mismatches = []
    html_files = [
        UI_ROOT / "templates" / "index.html",
        UI_ROOT / "templates" / "configuration.html",
        UI_ROOT / "static" / "basic.html",
        UI_ROOT / "static" / "advanced.html",
        UI_ROOT / "static" / "configuration_list.html",
    ]
    for path in html_files:
        text = path.read_text(encoding="utf-8")
        start = 0
        needle = 'data-i18n="ui.'
        while True:
            pos = text.find(needle, start)
            if pos < 0:
                break
            key = text[pos + len('data-i18n="ui.') : text.find('"', pos + len('data-i18n="'))]
            close = text.find(">", pos)
            end = text.find("<", close)
            visible = " ".join(text[close + 1 : end].replace("&amp;", "&").split())
            start = end
            if visible and visible != english[key]:
                mismatches.append(f"{path.name}:{key}")
    assert mismatches == []


def _quoted_keys(source: str, prefix: str) -> list[str]:
    found = []
    start = 0
    while True:
        pos = source.find(prefix, start)
        if pos < 0:
            return found
        pos += len(prefix)
        end = source.find('"', pos)
        found.append(source[pos:end])
        start = end + 1


def test_python_plot_keys_exist_in_english_catalog():
    english = _load("en.json")
    sources = [
        (UI_ROOT / "utils.py").read_text(encoding="utf-8"),
        (UI_ROOT / "web_server.py").read_text(encoding="utf-8"),
        (UI_ROOT / "web_ui_i18n.py").read_text(encoding="utf-8"),
    ]
    missing = []
    for source in sources:
        for key in _quoted_keys(source, 'ui_text("'):
            if key.startswith("plots.") and key.split(".", 1)[1] not in english["plots"]:
                missing.append(key)
        for line in source.splitlines():
            if "mark_last_trace(" not in line:
                continue
            start = line.find('"plots.')
            if start < 0:
                continue
            end = line.find('"', start + 1)
            key = line[start + 1 : end]
            if key.split(".", 1)[1] not in english["plots"]:
                missing.append(key)
        start = 0
        while True:
            pos = source.find('i18n_tag("', start)
            if pos < 0:
                break
            pos = source.find('"', pos + len('i18n_tag("'))
            pos = source.find('"', pos + 1) + 1
            end = source.find('"', pos)
            key = source[pos:end]
            start = end + 1
            if key.startswith("plots.") and key.split(".", 1)[1] not in english["plots"]:
                missing.append(key)
            if key.startswith("ui.") and key[3:] not in english["ui"]:
                missing.append(key)
    login = (UI_ROOT / "api_auth.py").read_text(encoding="utf-8")
    for key in _quoted_keys(login, 'ui_text("'):
        if key.startswith("ui.") and key[3:] not in english["ui"]:
            missing.append(key)
    assert missing == []


def test_plot_catalogs_cover_the_same_english_source_strings():
    english = _load("en.json")["plots"]
    spanish = _load("es.json")["plots"]
    assert set(english) == set(spanish)
    assert english["energy_balance"] == "Energy Balance & Allocation Breakdown (kWh)"
    assert spanish["analytics_title"] != english["analytics_title"]
    assert spanish["axis_timestamp"] == "Hora"


def test_language_detection_reads_home_assistant_language():
    source = (UI_ROOT / "static" / "i18n.js").read_text(encoding="utf-8")
    assert "homeAssistantLang" in source
    assert "window.parent.document.documentElement.lang" in source
    assert "trace.meta && trace.meta.i18n" in source
    assert "meta.pie_labels" in source


def test_result_pages_keep_stable_keys_instead_of_english_literals():
    utils = (UI_ROOT / "utils.py").read_text(encoding="utf-8")
    server = (UI_ROOT / "web_server.py").read_text(encoding="utf-8")
    leftovers = [
        "Custom machine learning forecast model fit",
        "Custom machine learning forecast model predict",
        "Custom machine learning forecast model tune",
        "Thermal Model Validation",
        "Actual Indoor Temp (T_in)",
        'title_text="Time"',
        'title_text="Timestamp"',
    ]
    found = [text for text in leftovers if text in utils or text in server]
    assert found == []
    assert 'i18n_tag("h2", "plots.ml_predict_title")' in server
    assert 'mark_last_trace(fig, "plots.pv_p90")' in utils


def test_spanish_placeholders_match_english():
    english = _load("en.json")
    spanish = _load("es.json")
    mismatches = []

    def walk(en_node, es_node, prefix: str) -> None:
        if isinstance(en_node, dict):
            for key, value in en_node.items():
                walk(value, es_node[key], f"{prefix}.{key}" if prefix else key)
            return
        if _placeholders(en_node) != _placeholders(es_node):
            mismatches.append(prefix)

    walk(english, spanish, "")
    assert mismatches == []
