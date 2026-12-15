"""
ki_baukasten.core.registry
==========================

Registries – die "Teile-Kataloge" des Baukastens.

Konzept
-------
Jede austauschbare Komponente (Aktivierungsfunktion, Normalisierung,
Optimierer, Verlustfunktion, Belohnung, Modell, Tensor-Operation ...) wird in
einer **Registry** unter einem Namen eingetragen – zusammen mit

* einer **Fabrikfunktion** (``factory``), die das eigentliche Objekt baut,
* einer **Argument-Konfiguration** (``config``, eine ``BaseConfig``-Klasse
  mit eigenen, erklärten Parametern),
* einem **Tooltip**, einer **Stufe** und **Tags**.

Konfigurationen referenzieren Komponenten nur über den Namen
(z. B. ``activation = "gelu"``). Dadurch

1. bleiben alle Konfigurationen als JSON/YAML speicherbar,
2. kann jede Stelle jede passende Komponente verwenden,
3. können Nutzer **eigene Komponenten** registrieren und sofort überall
   einsetzen – ohne den Baukasten selbst zu verändern::

       from ki_baukasten import registry, BaseConfig, Param, T

       class MeineAktivierungConfig(BaseConfig):
           staerke = Param(1.0, tooltip=T("Stärke der Krümmung."))

       @registry("activation").register("meine_aktivierung", config=MeineAktivierungConfig,
                                        tooltip=T("Meine eigene Aktivierung."))
       def _build(cfg):
           return MeinModul(cfg.staerke)

Aufrufkonvention der Fabriken
-----------------------------
``factory(args, *kontext, **kontext_kw)`` – das erste Argument ist immer die
Argument-Konfiguration der Komponente; danach folgt registry-spezifischer
Kontext (z. B. bei Normalisierungen die Anzahl der Features). Welcher Kontext
übergeben wird, steht in der Beschreibung der jeweiligen Registry.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator

from .config import BaseConfig, EmptyConfig, FreeConfig
from .errors import RegistryError, suggest
from .tooltip import Level, Tooltip, NO_TOOLTIP


@dataclass
class Component:
    """Ein Eintrag in einer Registry."""

    name: str
    registry: str
    factory: Callable[..., Any]
    config_cls: type[BaseConfig] = EmptyConfig
    tooltip: Tooltip = NO_TOOLTIP
    level: Level = Level.BASIC
    tags: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    source: str = "builtin"
    extra: dict[str, Any] = field(default_factory=dict)
    #: Version der Komponente (z. B. bei geändertem Verhalten erhöhen; steht in Modellkarten/Cache-Schlüsseln).
    version: str = "1"
    #: Optionale Python-Pakete, die die Komponente braucht (werden nie nachinstalliert – siehe ``missing``).
    requires: tuple[str, ...] = ()
    #: Fähigkeiten: ``devices`` (leer = alle), ``dtypes``, ``exportable``, ``trainable`` … – frei erweiterbar.
    capabilities: dict[str, Any] = field(default_factory=dict)

    def build(self, args: BaseConfig | None = None, *context: Any, **context_kw: Any) -> Any:
        """Baut die Komponente (Standard-Argumente, falls ``args`` fehlt)."""
        return self.factory(args if args is not None else self.config_cls(), *context, **context_kw)

    def missing(self) -> list[str]:
        """Benötigte, aber nicht installierte Pakete (nichts wird je automatisch nachgeladen)."""
        out = []
        for pkg in self.requires:
            try:
                if importlib.util.find_spec(pkg.split(".")[0]) is None:
                    out.append(pkg)
            except (ImportError, ValueError):
                out.append(pkg)
        return out

    @property
    def available(self) -> bool:
        return not self.missing()

    def supports(self, device: str | None = None, dtype: str | None = None) -> bool:
        """Kann die Komponente auf diesem Gerät / mit diesem Datentyp laufen? (leere Angabe = ja)"""
        devices, dtypes = self.capabilities.get("devices"), self.capabilities.get("dtypes")
        return (not devices or device is None or device in devices) and (not dtypes or dtype is None or dtype in dtypes)


class Registry:
    """Ein Katalog gleichartiger Komponenten (siehe Modul-Dokumentation)."""

    def __init__(self, kind: str, title: str, tooltip: Tooltip, context_doc: str = ""):
        self.kind = kind
        self.title = title
        self.tooltip = tooltip
        #: Beschreibung, welche Kontext-Argumente die Fabriken erhalten.
        self.context_doc = context_doc
        self._entries: dict[str, Component] = {}
        self._aliases: dict[str, str] = {}

    # ------------------------------------------------------------ Registrieren
    def register(
        self,
        name: str,
        factory: Callable[..., Any] | None = None,
        *,
        config: type[BaseConfig] | None = None,
        tooltip: Tooltip | None = None,
        level: Level | str = Level.BASIC,
        tags: Iterable[str] = (),
        aliases: Iterable[str] = (),
        override: bool = False,
        free_args: bool = False,
        source: str = "builtin",
        version: str = "1",
        requires: Iterable[str] = (),
        capabilities: dict[str, Any] | None = None,
        **extra: Any,
    ) -> Any:
        """Registriert eine Komponente – direkt oder als Dekorator.

        Args:
            name:      eindeutiger Name (Kleinschreibung empfohlen).
            factory:   Fabrikfunktion ``f(args, *kontext)``. Fehlt sie, wird
                       ein Dekorator zurückgegeben.
            config:    ``BaseConfig``-Klasse der Argumente (Standard: keine).
            tooltip:   Erklärung (Pflicht für gute Bedienbarkeit).
            level:     Erfahrungsstufe.
            tags:      Schlagworte zum Filtern (z. B. "vision", "rl").
            aliases:   alternative Namen (z. B. "swish" für "silu").
            override:  vorhandenen Eintrag ersetzen erlauben.
            free_args: Argumente ohne Schema erlauben (``FreeConfig``).
            version:   Version der Komponente.
            requires:  benötigte optionale Pakete (Fehlen → ``Component.missing()``).
            capabilities: Fähigkeiten, z. B. ``{"devices": ["cpu", "cuda"], "dtypes": ["float32"]}``.
            Verträglichkeits-Angaben (als weitere Schlüsselwörter, werden vor dem Bauen geprüft – ``core.rules``):
            ``arity=2`` bzw. ``arity=(min, max)`` (Zahl der Eingänge einer Zusammenführung), ``conflicts=[("positional",
            "alibi")]`` (verträgt sich nicht mit dieser gewählten Komponente), ``needs={"daten": ("bilder",)}``
            (nur mit diesen Datenarten).

        Namen und Aliase müssen eindeutig sein: ein Alias darf weder einen echten Komponentennamen noch den
        Alias einer anderen Komponente verdecken (``RegistryError``).
        """
        if factory is None:
            def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
                self.register(
                    name, fn, config=config, tooltip=tooltip, level=level, tags=tags,
                    aliases=aliases, override=override, free_args=free_args, source=source,
                    version=version, requires=requires, capabilities=capabilities, **extra,
                )
                return fn

            return decorator

        key = name.lower()
        alias_keys = tuple(dict.fromkeys(a.lower() for a in aliases if a.lower() != key))
        self._check_registration(key, alias_keys, override)
        cfg_cls = FreeConfig if free_args else (config or EmptyConfig)
        entry = Component(
            name=key, registry=self.kind, factory=factory, config_cls=cfg_cls,
            tooltip=tooltip or NO_TOOLTIP, level=Level.parse(level), tags=tuple(tags),
            aliases=alias_keys, source=source, extra=dict(extra), version=str(version),
            requires=tuple(requires), capabilities=dict(capabilities or {}),
        )
        if key in self._entries:                       # Ersetzen: alte Aliase dieses Eintrags entfernen
            self._drop_aliases(key)
        self._aliases.pop(key, None)                   # ein Alias gleichen Namens (nur mit override) wird zum Namen
        self._entries[key] = entry
        for alias in alias_keys:
            self._aliases[alias] = key
        return factory

    def _check_registration(self, key: str, aliases: tuple[str, ...], override: bool) -> None:
        """Name und Aliase müssen eindeutig sein – ein Alias darf nie eine echte Komponente verdecken."""
        if key in self._entries and not override:
            raise RegistryError(
                f"'{key}' ist in Registry '{self.kind}' bereits registriert (override=True zum Ersetzen)."
            )
        owner = self._aliases.get(key)
        if owner is not None and owner != key and not override:
            raise RegistryError(f"'{key}' ist in Registry '{self.kind}' bereits Alias von '{owner}'.")
        for alias in aliases:
            if alias in self._entries:
                raise RegistryError(
                    f"Alias '{alias}' von '{key}' würde die Komponente '{alias}' in Registry '{self.kind}' verdecken.")
            other = self._aliases.get(alias)
            if other is not None and other != key:
                raise RegistryError(f"Alias '{alias}' gehört in Registry '{self.kind}' bereits zu '{other}'.")

    def _drop_aliases(self, key: str) -> None:
        for alias in [a for a, target in self._aliases.items() if target == key]:
            del self._aliases[alias]

    def unregister(self, name: str) -> None:
        key = self._resolve_key(name)
        self._entries.pop(key)
        self._drop_aliases(key)                        # nur die eigenen Aliase – fremde bleiben unberührt

    @contextlib.contextmanager
    def isolated(self) -> Iterator["Registry"]:
        """Änderungen (Registrieren, Ersetzen, Entfernen) gelten nur innerhalb des Blocks – ideal für Tests und
        Erweiterungen, die sich gegenseitig nicht beeinflussen sollen."""
        entries, aliases = dict(self._entries), dict(self._aliases)
        try:
            yield self
        finally:
            self._entries.clear()
            self._entries.update(entries)
            self._aliases.clear()
            self._aliases.update(aliases)

    # ------------------------------------------------------------ Nachschlagen
    def _lookup(self, key: str) -> str:
        """Echte Komponentennamen haben Vorrang vor Aliasen."""
        return key if key in self._entries else self._aliases.get(key, key)

    def _resolve_key(self, name: str) -> str:
        key = self._lookup(str(name).lower())
        if key not in self._entries:
            _autoload()
            key = self._lookup(key)
        if key not in self._entries:
            hint = suggest(key, list(self._entries) + list(self._aliases))
            msg = f"Komponente '{name}' ist in Registry '{self.kind}' ({self.title}) nicht registriert."
            if hint:
                msg += f" Meinten Sie {hint}?"
            else:
                msg += f" Verfügbar: {', '.join(sorted(self._entries))}"
            raise RegistryError(msg)
        return key

    def get(self, name: str) -> Component:
        """Liefert den Eintrag (Groß-/Kleinschreibung egal, Aliase erlaubt)."""
        return self._entries[self._resolve_key(name)]

    def __contains__(self, name: object) -> bool:
        key = str(name).lower()
        return key in self._entries or key in self._aliases

    def __iter__(self) -> Iterator[Component]:
        return iter(self._entries.values())

    def __len__(self) -> int:
        return len(self._entries)

    def names(self, max_level: Level | str | None = None, tag: str | None = None) -> list[str]:
        """Namen aller Einträge (optional nach Stufe/Tag gefiltert)."""
        return [c.name for c in self.components(max_level, tag)]

    def components(self, max_level: Level | str | None = None, tag: str | None = None) -> list[Component]:
        limit = Level.parse(max_level)
        return [
            c for c in self._entries.values()
            if c.level.visible_at(limit) and (tag is None or tag in c.tags)
        ]

    # ------------------------------------------------------------ Bauen
    def build(self, name_or_spec: Any, *context: Any, **context_kw: Any) -> Any:
        """Baut eine Komponente aus Name, ``dict`` oder ``ComponentSpec``."""
        from .component import ComponentSpec

        spec = ComponentSpec.from_value(self.kind, name_or_spec)
        return spec.build(*context, **context_kw)

    # ------------------------------------------------------------ Darstellung
    def describe(self, max_level: Level | str | None = None, width: int = 100) -> str:
        """Übersicht aller Einträge mit Kurz-Tooltip (für CLI ``komponenten``)."""
        lines = [f"{self.title} ({self.kind}) – {self.tooltip.short()}"]
        if self.context_doc:
            lines.append(f"  Kontext der Fabriken: {self.context_doc}")
        for c in self.components(max_level):
            badge = "" if c.level is Level.BASIC else f" [{c.level.label}]"
            alias = f" (auch: {', '.join(c.aliases)})" if c.aliases else ""
            text = f"  • {c.name}{alias}{badge}: {c.tooltip.short()}"
            lines.append(text if len(text) <= width else text[: width - 1] + "…")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"<Registry {self.kind}: {len(self)} Einträge>"


# ---------------------------------------------------------------------------
# Globale Registry-Verwaltung
# ---------------------------------------------------------------------------

_REGISTRIES: dict[str, Registry] = {}

#: Module, die beim ersten fehlgeschlagenen Nachschlagen automatisch geladen
#: werden. So funktionieren Konfigurationen auch, wenn der Nutzer nur ein
#: Teilmodul importiert hat.
_BUILTIN_MODULES = (
    "ki_baukasten.components",
    "ki_baukasten.models",
    "ki_baukasten.training",
    "ki_baukasten.training.rl",
    "ki_baukasten.memory",
    "ki_baukasten.tensor",
    "ki_baukasten.compress",
    "ki_baukasten.data",
    "ki_baukasten.presets",
)
_autoloaded = False
_loading = False
_LOAD_LOCK = threading.RLock()


def _autoload() -> None:
    """Importiert alle eingebauten Module (füllt die Registries).

    * Als erledigt gilt der Ladevorgang erst, wenn **alle** Module importiert sind – scheitert einer, bleibt der
      Zustand „nicht geladen“ und der nächste Aufruf versucht es erneut (mit dem echten Fehler).
    * Eine Sperre schützt vor gleichzeitigem Laden aus mehreren Threads; ruft ein Modul beim Import selbst eine
      Registry auf (derselbe Thread), kehrt der verschachtelte Aufruf sofort zurück.
    """
    global _autoloaded, _loading
    if _autoloaded:
        return
    with _LOAD_LOCK:
        if _autoloaded or _loading:
            return
        _loading = True
        try:
            for mod in _BUILTIN_MODULES:
                importlib.import_module(mod)
            _autoloaded = True
        finally:
            _loading = False


def create_registry(kind: str, title: str, tooltip: Tooltip, context_doc: str = "") -> Registry:
    """Legt eine Registry an (oder liefert die bestehende gleichen Namens)."""
    if kind not in _REGISTRIES:
        _REGISTRIES[kind] = Registry(kind, title, tooltip, context_doc)
    return _REGISTRIES[kind]


def registry(kind: str) -> Registry:
    """Liefert die Registry ``kind`` (z. B. ``registry("activation")``)."""
    if kind not in _REGISTRIES:
        _autoload()
    if kind not in _REGISTRIES:
        hint = suggest(kind, _REGISTRIES)
        raise RegistryError(
            f"Unbekannte Registry '{kind}'." + (f" Meinten Sie {hint}?" if hint else f" Vorhanden: {', '.join(sorted(_REGISTRIES))}")
        )
    return _REGISTRIES[kind]


def all_registries() -> dict[str, Registry]:
    """Alle Registries (nach dem Laden aller eingebauten Module)."""
    _autoload()
    return dict(_REGISTRIES)


@contextlib.contextmanager
def registry_scope() -> Iterator[None]:
    """Namensraum für Registrierungen: alles, was innerhalb angemeldet, ersetzt oder entfernt wird, ist danach
    wieder wie vorher – in **allen** Registries.

    Für Tests, Experimente und Erweiterungen, die sich nicht dauerhaft im Prozess festsetzen sollen::

        with registry_scope():
            register("activation", "probe", lambda a: nn.Identity())
            ...                                   # nur hier verfügbar
    """
    _autoload()
    with contextlib.ExitStack() as stack:
        for reg in list(_REGISTRIES.values()):
            stack.enter_context(reg.isolated())
        known = set(_REGISTRIES)
        try:
            yield
        finally:
            for kind in set(_REGISTRIES) - known:  # neu angelegte Registries ebenfalls wieder entfernen
                _REGISTRIES.pop(kind, None)


def register(kind: str, name: str, factory: Callable[..., Any] | None = None, **kwargs: Any) -> Any:
    """Kurzform: ``register("activation", "meine", fabrik, tooltip=T(...))``.

    Eigene Komponenten werden automatisch mit ``source="user"`` markiert.
    """
    kwargs.setdefault("source", "user")
    return registry(kind).register(name, factory, **kwargs)
