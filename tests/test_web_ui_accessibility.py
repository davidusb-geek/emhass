"""Static accessibility checks for the web UI templates and stylesheet (#1278)."""

import csv
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

UI_ROOT = Path(__file__).resolve().parents[1] / "src" / "emhass"
TEMPLATES = [UI_ROOT / "templates" / "index.html", UI_ROOT / "templates" / "configuration.html"]
FRAGMENTS = [UI_ROOT / "static" / "configuration_list.html", UI_ROOT / "static" / "advanced.html"]
CSS = (UI_ROOT / "static" / "style.css").read_text(encoding="utf-8")
NAMED_COLORS = {"darkblue": "#00008b", "white": "#ffffff", "black": "#000000"}


class _Collector(HTMLParser):
    """Collect every element with its attributes, its ancestors and the labels' ``for`` targets."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.elements = []  # (tag, attrs, ancestor tags)
        self.label_targets = set()
        self.svg_owners = []  # (svg attrs, attrs of the enclosing a/button or None)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.elements.append((tag, attrs, [t for t, _ in self.stack]))
        if tag == "svg":
            owner = next((a for t, a in reversed(self.stack) if t in ("a", "button")), None)
            self.svg_owners.append((attrs, owner))
        if tag == "label" and "for" in attrs:
            self.label_targets.add(attrs["for"])
        if tag not in (
            "input",
            "br",
            "img",
            "use",
            "link",
            "meta",
            "hr",
            "area",
            "col",
            "source",
            "wbr",
        ):
            self.stack.append((tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                del self.stack[i:]
                break


def _parse(path):
    parser = _Collector()
    parser.feed(path.read_text(encoding="utf-8"))
    return parser


def _luminance(hex_colour):
    channels = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(foreground, background):
    lighter, darker = sorted((_luminance(foreground), _luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.name)
def test_decorative_svgs_are_hidden_and_icon_controls_are_named(path):
    """An icon-only control is named on the control itself, not on its decorative svg."""
    svgs = _parse(path).svg_owners
    assert svgs
    for svg, owner in svgs:
        assert svg.get("aria-hidden") == "true", svg
        assert owner is not None, svg
        assert (owner.get("title") or owner.get("aria-label") or "").strip(), svg


@pytest.mark.parametrize(
    ("path", "control_id"),
    [(TEMPLATES[0], "basicOrAdvanced"), (TEMPLATES[1], "json-toggle")],
    ids=["basicOrAdvanced", "json-toggle"],
)
def test_click_only_toggles_are_buttons(path, control_id):
    """A control that only has a click handler must be keyboard focusable: a button."""
    matches = [(t, a) for t, a, _ in _parse(path).elements if a.get("id") == control_id]
    assert [(tag, attrs.get("type")) for tag, attrs in matches] == [("button", "button")]
    assert (matches[0][1].get("title") or "").strip()


@pytest.mark.parametrize("path", FRAGMENTS, ids=lambda p: p.name)
def test_form_controls_have_a_label(path):
    """Every control has a non-empty accessible name; an empty <label> wrapper is not one."""
    page = _parse(path)
    controls = [
        attrs
        for tag, attrs, _ in page.elements
        if tag in ("select", "textarea")
        or (tag == "input" and attrs.get("type", "text") in ("number", "text", "checkbox"))
    ]
    assert controls
    for attrs in controls:
        assert (attrs.get("aria-label") or "").strip(), attrs


def test_mark_text_is_readable_on_its_background():
    rule = re.search(r"(?m)^mark\s*\{([^}]*)\}", CSS).group(1)

    def colour(prop):
        value = re.search(rf"(?<![\w-]){prop}\s*:\s*([^;]+);", rule).group(1).strip().lower()
        return NAMED_COLORS.get(value, value)

    assert _contrast(colour("color"), colour("background-color")) >= 4.5


def test_loading_spinner_stops_for_reduced_motion():
    base = re.search(r"(?m)^\.loading\s*\{", CSS)
    media = re.search(
        r"@media\s*\(prefers-reduced-motion:\s*reduce\)\s*\{(.*?)\n\}", CSS, flags=re.S
    )
    assert re.search(r"\.loading\s*\{[^}]*animation:\s*none", media.group(1))
    assert media.start() > base.start(), (
        "the media rule must follow the base rule to win the cascade"
    )


def test_plotly_modebar_svg_icons_not_clobbered_by_global_icon_class():
    """Regression for #1449: Plotly modebar buttons render <svg class="icon"> at 1em x 1em.
    A global unscoped `.icon` rule with padding/border under `box-sizing: border-box`
    collapses the SVG viewport to 0x0 and hides all toolbar icons."""
    assert not re.search(r"(?m)^\.icon\s*(?:,|\{|:hover)", CSS), (
        'Unscoped `.icon` selector in style.css collides with Plotly\'s `<svg class="icon">`'
    )
    modebar_svg_rule = re.search(
        r"\.js-plotly-plot\s+\.plotly\s+\.modebar-btn\s+svg\.icon\s*\{([^}]*)\}", CSS
    )
    assert modebar_svg_rule is not None
    body = modebar_svg_rule.group(1)
    assert "box-sizing: content-box" in body
    assert re.search(r"padding:\s*0\b", body)

    dark_idx = CSS.find("@media (prefers-color-scheme: dark)")
    assert dark_idx != -1
    assert CSS.find(".modebar-btn .icon path", dark_idx) != -1


def test_results_flex_containers_allow_mobile_shrinking():
    """Flex column containers holding Plotly charts must set min-width: 0 so plots scale down on mobile."""
    for selector in (r"\.results-shell", r"\.template-results", r"\.table_div"):
        rule = re.search(rf"(?m)^{selector}\s*\{{([^}}]*)\}}", CSS)
        assert rule is not None, f"Missing {selector} rule"
        assert re.search(r"min-width:\s*0\b", rule.group(1)), f"{selector} missing min-width: 0"


def test_plotly_responsive_relayout_does_not_freeze_width():
    """Passing `height` without `width` to `Plotly.relayout` causes Plotly.js (`Ghe`) to freeze
    `layout.width = _fullLayout.width`, locking charts to their initial desktop width and turning
    `Plotly.Plots.resize()` into a no-op when switching to mobile viewports."""
    js = (UI_ROOT / "static" / "script.js").read_text(encoding="utf-8")
    fn_match = re.search(r"function adaptAndResizeSinglePlot\(plotDiv\)\s*\{([\s\S]*?)\n\}", js)
    assert fn_match is not None
    fn_body = fn_match.group(1)
    patch_match = re.search(r"const patch\s*=\s*\{([^}]*)\}", fn_body)
    assert patch_match is not None
    patch_body = patch_match.group(1)
    assert not re.search(r"(?m)^\s*(?:height|width)\s*:", patch_body), (
        "Do not pass `height` or `width` in Plotly.relayout patch; size plotDiv.style.height instead"
    )
    assert "delete plotDiv.layout.width" in fn_body
    assert "delete plotDiv.layout.height" in fn_body
    assert "ResizeObserver" in js


def test_configuration_ui_handles_empty_load_peak_hour_periods_without_freezing():
    """Regression for #1446: an empty object (`load_peak_hour_periods: {}`) must not fall into
    `for (let param of value)` and crash `window.onload` before button listeners are attached."""
    js = (UI_ROOT / "static" / "configuration_script.js").read_text(encoding="utf-8")
    assert "if (!Array.isArray(value))" in js
    assert "listViewRenderFailed = true" in js
    assert 'typeof listViewRenderFailed !== "undefined" && listViewRenderFailed' in js


def test_advanced_ui_info_tooltips_and_action_form_controls_are_accessible():
    """Every info-tip badge must be an interactive <button type="button"> (Sonar Web:S6845)
    and every control ID wired in ACTION_FORM_CONTROL_IDS must exist in advanced.html."""
    page = _parse(UI_ROOT / "static" / "advanced.html")
    html_ids = {attrs["id"] for _, attrs, _ in page.elements if "id" in attrs}

    info_tips = [
        (tag, attrs)
        for tag, attrs, _ in page.elements
        if "info-tip" in (attrs.get("class") or "").split()
    ]
    assert info_tips
    for tag, attrs in info_tips:
        assert tag == "button", f"info-tip must be a <button>, got <{tag}>: {attrs}"
        assert attrs.get("type") == "button", attrs
        assert (attrs.get("aria-label") or "").strip(), attrs
        assert (attrs.get("data-tip") or "").strip(), attrs

    non_interactive_tabindex = [
        (tag, attrs)
        for tag, attrs, _ in page.elements
        if "tabindex" in attrs and tag not in ("button", "a", "input", "select", "textarea")
    ]
    assert not non_interactive_tabindex, non_interactive_tabindex

    js = (UI_ROOT / "static" / "script.js").read_text(encoding="utf-8")
    arr_match = re.search(r"const ACTION_FORM_CONTROL_IDS\s*=\s*\[([\s\S]*?)\];", js)
    assert arr_match is not None
    expected_ids = re.findall(r'"([^"]+)"', arr_match.group(1))
    assert expected_ids
    missing = set(expected_ids) - html_ids
    assert not missing, f"Controls missing from advanced.html: {sorted(missing)}"


def test_legacy_runtime_aliases_in_script_match_associations_csv():
    """LEGACY_RUNTIME_ALIASES in script.js must stay in sync with every legacy alias in associations.csv."""
    assoc_path = UI_ROOT / "data" / "associations.csv"
    expected: dict[str, list[str]] = {}
    with assoc_path.open(encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader)  # header
        for row in reader:
            if len(row) >= 3 and row[1] and row[2] and row[1] != row[2]:
                expected.setdefault(row[2], []).append(row[1])

    js = (UI_ROOT / "static" / "script.js").read_text(encoding="utf-8")
    map_match = re.search(r"const LEGACY_RUNTIME_ALIASES\s*=\s*\{([\s\S]*?)\};", js)
    assert map_match is not None
    json_like = "{" + re.sub(r"(?m)^\s*([A-Za-z0-9_]+)\s*:", r'"\1":', map_match.group(1)) + "}"
    json_like = re.sub(r",\s*\}", "}", json_like)
    actual = json.loads(json_like)
    assert actual == expected
