"""
ki_baukasten.core.migrations
============================

**Versionierte Projektdateien**: ``projekt.json`` trägt einen ``_meta``-Block (Schema-Version und
Baukasten-Version). Ältere Dateien werden beim Laden kontrolliert auf den heutigen Stand gehoben – statt dass
sich Einstellungen stillschweigend ändern, wenn sich ein Standardwert ändert.

* ``MIGRATIONS``: Umwandlungen von Schema ``n`` nach ``n + 1`` (umbenannte oder verschobene Einstellungen).
* ``DEFAULT_PINS``: Einstellungen, deren **Standardwert** sich geändert hat. Fehlt so eine Einstellung in einer
  kompakt gespeicherten Datei (``deployment.export.compact_config``) und stammt die Datei aus einer älteren
  Version, bekommt sie den damaligen Wert – das Modell verhält sich wie gespeichert.

Jede Anpassung wird als Hinweis zurückgegeben (``Project.notes``), nichts geschieht lautlos.
"""

from __future__ import annotations

import copy
from typing import Any, Callable

SCHEMA_VERSION = 1
META_KEY = "_meta"

#: Schema n → Schema n+1.  Funktion: ``daten -> (daten, hinweise)``.
MIGRATIONS: dict[int, Callable[[dict], tuple[dict, list[str]]]] = {}

#: (gilt für Dateien älter als Version, Pfad, damaliger Standardwert, Grund)
DEFAULT_PINS: list[tuple[str, str, Any, str]] = []


def meta() -> dict[str, Any]:
    from .. import __version__

    return {"schema": SCHEMA_VERSION, "ki_baukasten": str(__version__)}


def _version(text: Any) -> tuple[int, ...]:
    parts = []
    for p in str(text).split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def _has_path(data: dict, path: str) -> bool:
    node: Any = data
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return True


def _set_path(data: dict, path: str, value: Any) -> None:
    node = data
    keys = path.split(".")
    for key in keys[:-1]:
        child = node.get(key)
        if not isinstance(child, dict):
            child = node[key] = {}
        node = child
    node[keys[-1]] = value


def migrate(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Hebt ``data`` auf das heutige Schema → ``(neue_daten, hinweise)``. ``data`` selbst bleibt unverändert."""
    data = copy.deepcopy(data)
    info = data.get(META_KEY) if isinstance(data.get(META_KEY), dict) else {}
    schema = int(info.get("schema", 1))
    notes: list[str] = []
    if schema > SCHEMA_VERSION:
        notes.append(f"Die Datei stammt aus einer neueren Version (Schema {schema} > {SCHEMA_VERSION}); unbekannte "
                     f"Einstellungen können Fehler auslösen.")
    while schema < SCHEMA_VERSION:
        step = MIGRATIONS.get(schema)
        if step is None:
            break
        data, more = step(data)
        notes += more
        schema += 1
    saved = info.get("ki_baukasten")
    if saved:
        for since, path, old, why in DEFAULT_PINS:
            if _version(saved) < _version(since) and not _has_path(data, path):
                _set_path(data, path, old)
                notes.append(f"{path} = {old!r} beibehalten ({why}; Standard seit {since} ist ein anderer).")
    return data, notes
