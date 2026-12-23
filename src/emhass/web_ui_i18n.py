"""Stable-key lookup for the EMHASS web UI catalogs.

English lives in ``static/locales/en.json``. Other languages override the same
keys. A missing key falls back to English, then to the key itself.
"""

from __future__ import annotations

import html
import json
from functools import lru_cache
from pathlib import Path

_LOCALES = Path(__file__).resolve().parent / "static" / "locales"


@lru_cache(maxsize=8)
def _catalog(lang: str) -> dict:
    path = _LOCALES / f"{lang}.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _lookup(tree: dict, key: str):
    node = tree
    for part in key.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def ui_text(key: str, lang: str = "en", **variables: object) -> str:
    """Return the catalog string for ``key``, falling back to English."""
    for candidate in (lang, "en"):
        value = _lookup(_catalog(candidate), key)
        if isinstance(value, str):
            return value.format(**variables) if variables else value
    return key


def i18n_tag(tag: str, key: str, **variables: object) -> str:
    """Return an HTML element whose visible English text comes from the catalog."""
    text = html.escape(ui_text(key, **variables))
    safe_key = html.escape(key, quote=True)
    if variables:
        safe_vars = html.escape(json.dumps(variables, ensure_ascii=False), quote=True)
        return f'<{tag} data-i18n="{safe_key}" data-i18n-vars="{safe_vars}">{text}</{tag}>'
    return f'<{tag} data-i18n="{safe_key}">{text}</{tag}>'


def mark_figure(fig, **keys: object) -> None:
    """Attach stable translation keys to a Plotly figure without changing its English text."""
    meta = dict(fig.layout.meta or {})
    meta["i18n"] = keys
    fig.update_layout(meta=meta)


def mark_last_trace(fig, key: str, **variables: object) -> None:
    """Attach a stable translation key to the trace that was just added."""
    if not fig.data:
        return
    spec: object = {"key": key, "vars": variables} if variables else key
    fig.data[-1].meta = {"i18n": spec}


def request_lang(query_lang: str | None, accept_language: str | None) -> str:
    """Pick a shipped catalog from ``?lang=`` or the browser Accept-Language header."""
    languages_path = _LOCALES / "languages.json"
    shipped = {"en"}
    if languages_path.is_file():
        shipped.update(json.loads(languages_path.read_text(encoding="utf-8")))
    if query_lang:
        code = query_lang.split("-", 1)[0].lower()
        if code in shipped:
            return code
    if accept_language:
        for part in accept_language.split(","):
            token = part.split(";", 1)[0].strip().lower()
            code = token.split("-", 1)[0]
            if code in shipped:
                return code
    return "en"
