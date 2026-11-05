"""
ki_baukasten.core.plugins
=========================

**Erweiterungen (Plugins)** – eigene Bausteine als installierbares Paket, geladen nur auf ausdrücklichen Wunsch.

Ein Erweiterungspaket meldet sich über einen *Entry Point* der Gruppe ``ki_baukasten.plugins`` an, z. B. in seiner
``pyproject.toml``::

    [project.entry-points."ki_baukasten.plugins"]
    meine_bausteine = "meine_bausteine:registrieren"

``registrieren`` ist eine Funktion ohne Argumente, die Komponenten anmeldet (``ki_baukasten.register(...)``).

Laden
-----
* ``runtime.plugins = ["meine_bausteine"]`` – vor dem Bauen werden genau diese Erweiterungen geladen
  (**Freigabeliste**: installierte, aber nicht genannte Pakete bleiben unberührt).
* ``load_plugins(["meine_bausteine"])`` – dasselbe direkt aus Python.
* Ein *Python-Modul* ohne Entry Point (``"mein_paket.bausteine"``) lädt nur ``load_plugins(..., allow_modules=True)``
  – niemals eine Projektdatei von sich aus. So kann ein fremdes ``projekt.json`` keinen beliebigen Code importieren.

``plugin_report()`` zeigt, welche Erweiterungen installiert bzw. geladen sind und welche Bausteine sie angemeldet
haben (``python -m ki_baukasten plugins``).
"""

from __future__ import annotations

import importlib
import threading
from dataclasses import dataclass, field
from typing import Any, Iterable

from .errors import ConfigError

ENTRY_POINT_GROUP = "ki_baukasten.plugins"
_LOCK = threading.RLock()


@dataclass
class PluginInfo:
    """Eine geladene Erweiterung."""

    name: str
    source: str                                   # "entry_point" | "modul"
    target: str                                   # z. B. "meine_bausteine:registrieren"
    components: list[str] = field(default_factory=list)   # "registry:name" der neu angemeldeten Bausteine

    def __str__(self) -> str:
        comps = ", ".join(self.components) or "keine neuen Bausteine"
        return f"{self.name} ({self.source}: {self.target}) → {comps}"


_LOADED: dict[str, PluginInfo] = {}


def _entry_points() -> dict[str, Any]:
    """Installierte Entry Points der Gruppe ``ki_baukasten.plugins`` (Name → EntryPoint)."""
    from importlib import metadata

    try:
        eps = metadata.entry_points(group=ENTRY_POINT_GROUP)
    except TypeError:                              # sehr alte importlib.metadata-Schnittstelle
        eps = metadata.entry_points().get(ENTRY_POINT_GROUP, [])
    return {ep.name: ep for ep in eps}


def available_plugins() -> dict[str, str]:
    """Installierte (noch nicht unbedingt geladene) Erweiterungen: Name → Ziel."""
    return {name: getattr(ep, "value", str(ep)) for name, ep in sorted(_entry_points().items())}


def loaded_plugins() -> list[PluginInfo]:
    return list(_LOADED.values())


def _snapshot() -> dict[str, set[str]]:
    from .registry import all_registries

    return {kind: set(reg.names()) for kind, reg in all_registries().items()}


def _run(obj: Any) -> None:
    """Geladenes Objekt ausführen: Funktion → aufrufen; Modul → ``registrieren()``/``register()`` aufrufen, falls da."""
    if callable(obj) and not isinstance(obj, type):
        obj()
        return
    for hook in ("registrieren", "register_ki_baukasten", "register"):
        fn = getattr(obj, hook, None)
        if callable(fn):
            fn()
            return                                  # Module ohne Haken registrieren beim Import selbst


def load_plugins(names: Iterable[str], allow_modules: bool = False) -> list[PluginInfo]:
    """Lädt die genannten Erweiterungen (jede nur einmal pro Prozess) und liefert ihre Beschreibung.

    Zuerst wird ein Entry Point dieses Namens gesucht; ``allow_modules=True`` erlaubt zusätzlich, ein Python-Modul
    dieses Namens zu importieren. Unbekannte Namen sind ein Fehler (mit der Liste installierter Erweiterungen)."""
    out = []
    with _LOCK:
        eps = None
        for raw in names:
            name = str(raw).strip()
            if not name:
                continue
            if name in _LOADED:
                out.append(_LOADED[name])
                continue
            eps = _entry_points() if eps is None else eps
            before = _snapshot()
            if name in eps:
                ep = eps[name]
                info = PluginInfo(name, "entry_point", getattr(ep, "value", str(ep)))
                _run(ep.load())
            elif allow_modules:
                try:
                    module = importlib.import_module(name)
                except ImportError as exc:
                    raise ConfigError(f"Erweiterung '{name}': Modul nicht gefunden ({exc}).") from None
                info = PluginInfo(name, "modul", name)
                _run(module)
            else:
                known = ", ".join(sorted(eps)) or "keine"
                raise ConfigError(f"Erweiterung '{name}' ist nicht installiert (Entry Point '{ENTRY_POINT_GROUP}'). "
                                  f"Installiert: {known}. Python-Module ohne Entry Point nur über "
                                  "load_plugins(..., allow_modules=True).")
            after = _snapshot()
            info.components = sorted(f"{kind}:{n}" for kind, ns in after.items() for n in ns - before.get(kind, set()))
            _LOADED[name] = info
            out.append(info)
    return out


def plugin_report() -> str:
    lines = [f"Erweiterungen (Entry Point '{ENTRY_POINT_GROUP}'):"]
    avail = available_plugins()
    lines += [f"  installiert: {n} → {t}" + ("  [geladen]" if n in _LOADED else "") for n, t in avail.items()] or \
        ["  installiert: keine"]
    lines += [f"  geladen: {info}" for info in _LOADED.values()] or ["  geladen: keine"]
    return "\n".join(lines)


__all__ = ["ENTRY_POINT_GROUP", "PluginInfo", "available_plugins", "load_plugins", "loaded_plugins", "plugin_report"]
