"""
ki_baukasten.workflow.space
===========================

**Suchräume automatisch aus den Einstellungs-Beschreibungen.**

Jede Einstellung des Baukastens beschreibt sich selbst: Typ, Wertebereich (``min``/``max``), erlaubte Werte
(``choices``), Erfahrungsstufe und aktueller Wert. Daraus leitet :func:`auto_space` einen Suchraum ab – statt der
früher fest eingebauten vier Einstellungen (Lernrate, Weight Decay, Dropout, Batchgröße) kann die Suche damit alles
variieren, was sich sinnvoll variieren lässt.

Regeln je Einstellung (der aktuelle Wert ist immer der Mittelpunkt)
-------------------------------------------------------------------
==================================  ==================================================================================
Art                                 Suchdimension
==================================  ==================================================================================
Auswahl (``choices``)               alle erlaubten Werte (höchstens ``max_choices`` = 12)
Wahrheitswert                       ``[False, True]``
Kommazahl, Bereich in ``[0, 1]``    Anteile/Wahrscheinlichkeiten: linear um den Wert (``unit_factor`` = 3: Dropout
                                    0.1 → 0 … 0.3, Momentum 0.9 → 0.7 … 0.97)
Kommazahl > 0, sonst                logarithmisch Wert/``range_factor`` … Wert·``range_factor`` (Standard 10), an
                                    ``min``/``max`` gekappt (Lernrate, Weight Decay)
Ganzzahl > 0                        Wert/``int_factor``, Wert, Wert·``int_factor`` (Standard 2, an ``min``/``max`` gekappt)
Liste positiver Ganzzahlen          Breiten geteilt/vervielfacht (``int_factor``), eine Schicht weniger/mehr
                                    (z. B. ``hidden_dims``)
Komponente (nur ``components``)     die registrierten Alternativen derselben Art (z. B. andere Aktivierungen)
==================================  ==================================================================================

Nicht durchsucht werden „automatisch“ (``None``), Bedienung und Infrastruktur (Seeds, Ausgaben, Pfade, Geräte,
Protokolle, verteiltes Training), Größen, die von den Daten bestimmt werden (``input_dim``, ``vocab_size`` …), und
Werte ohne beschreibbaren Bereich (freie Texte, Wörterbücher). Mit ``include``/``exclude`` (Pfad-Präfixe oder
Muster wie ``**.dropout``), ``level`` und den Faktoren oben lässt sich der Raum steuern – dieselben Werte stehen als
Einstellungen ``workflow.search.space_*`` bereit. Das Ergebnis ist ein normales ``workflow.search.space``-Wörterbuch
und kann vor der Suche angesehen und angepasst werden::

    raum = projekt.search_space(level="advanced")
    print(describe_space(raum))
    projekt.tune("evolution", space=raum)
"""

from __future__ import annotations

import fnmatch
import math
from typing import Any

from ..core.config import BaseConfig, Level, condition_holds

#: Bereiche, die standardmäßig durchsucht werden (Modell und Training).
DEFAULT_INCLUDE = ("model", "training")

#: Teilbereiche, die nie durchsucht werden (Bedienung, Infrastruktur, Messung).
DEFAULT_EXCLUDE = (
    "training.logging", "training.distributed", "training.metrics", "training.callbacks", "training.privacy",
    "training.paradigm.name", "model.extras", "model.layer_overrides", "model.init", "training.curriculum",
)

#: Einstellungsnamen, die nie durchsucht werden – sie steuern Ablauf, Daten-Größen oder Infrastruktur, nicht die
#: Qualität des Modells (oder werden von den Daten festgelegt).
SKIP_NAMES = frozenset({
    "seed", "verbose", "max_steps", "epochs", "max_minutes", "eval_every", "log_every", "num_workers", "pin_memory",
    "device", "shuffle", "deterministic", "compile", "fused", "foreach", "capturable", "directory", "path", "file",
    "input_dim", "output_dim", "vocab_size", "num_classes", "image_size", "image_channels", "in_channels",
    "max_seq_len", "patch_size", "pad_token_id", "validation_split", "test_split", "save_best", "keep_last",
    "prefetch", "persistent_workers", "drop_last", "grad_accumulation", "gradient_accumulation", "accumulate",
    "warmup_steps", "total_steps", "ignore_index", "weight", "output_key", "label", "expression", "learnable",
    "per_neuron", "approximate", "batch_size",
    # Bedienung/Messung statt Modellqualität:
    "task", "nan_policy", "max_skipped_steps", "final_weights", "auto_metrics", "metric_max_samples",
    "validation_strategy", "auto_lr", "auto_batch_size", "frozen_norms_eval", "use_for_eval", "apply_at_end",
    "spike_warmup", "rollback_every", "balance_classes", "strict_precision",
    # von den Daten festgelegt (Art und Form der Eingaben):
    "input_type", "architecture", "dims", "input_size", "input_shape", "num_features", "context_length",
})

#: Standardwerte der Bereichsregeln (einstellbar über ``auto_space(...)`` bzw. ``workflow.search.space_*``).
MAX_CHOICES = 12
RANGE_FACTOR = 10.0
UNIT_FACTOR = 3.0
INT_FACTOR = 2.0
_MAX_CHOICES = MAX_CHOICES                             # frühere Bezeichnung

#: Komponenten, die nie getauscht werden – sie legen die Aufgabe fest, nicht nur das Wie.
COMPONENT_EXCLUDE = frozenset({"model", "training.paradigm", "model.output_activation", "data", "training.losses"})


# ---------------------------------------------------------------------------------------------- Regeln je Wert
def _clamp(v: float, lo: float | None, hi: float | None) -> float:
    if lo is not None:
        v = max(v, lo)
    if hi is not None:
        v = min(v, hi)
    return v


def _float_dim(v: float, lo: float | None, hi: float | None, range_factor: float = RANGE_FACTOR,
               unit_factor: float = UNIT_FACTOR) -> dict | None:
    """Kommazahl: Anteile linear um den Wert, alles andere logarithmisch Wert/range_factor … Wert·range_factor."""
    if not math.isfinite(v):
        return None
    unit = lo is not None and hi is not None and lo >= 0 and hi <= 1
    if unit:
        u = float(unit_factor)
        if v >= 0.5:                                   # nahe 1 (Momentum, EMA-Zerfall): Abstand zu 1 variieren
            low, high = _clamp(1 - u * (1 - v), lo, hi), _clamp(1 - (1 - v) / u, lo, hi)
        else:                                          # nahe 0 (Dropout, Glättung): 0 … u·Wert (mindestens 0.1·u)
            low, high = _clamp(0.0, lo, hi), _clamp(max(u * v, 0.1 * u), lo, hi)
        if high - low < 1e-12:
            return None
        return {"min": round(low, 6), "max": round(high, 6)}
    if v <= 0:
        return None                                    # 0 = „aus“ ohne natürlichen Maßstab → nicht raten
    low, high = v / float(range_factor), v * float(range_factor)
    if lo is not None:
        low = max(low, lo if lo > 0 else low)
    if hi is not None:
        high = min(high, hi)
    if not (0 < low < high):
        return None
    return {"min": float(f"{low:.4g}"), "max": float(f"{high:.4g}"), "log": True}


def _scaled(v: int, factor: float) -> tuple[int, int]:
    """``v`` geteilt und vervielfacht (``factor`` 2 → halb/doppelt), mindestens 1 und immer verschieden von ``v``."""
    f = float(factor)
    down = max(1, min(v - 1, int(v / f))) if v > 1 else 1      # abgerundet wie v // 2
    up = max(v + 1, int(v * f))
    return down, up


def _int_dim(v: int, lo: float | None, hi: float | None, int_factor: float = INT_FACTOR) -> list | None:
    if v <= 0:
        return None
    down, up = _scaled(v, int_factor)
    values = sorted({int(_clamp(down, lo, hi)), v, int(_clamp(up, lo, hi))})
    return values if len(values) > 1 else None


def _width_dim(v: list[int], int_factor: float = INT_FACTOR) -> list | None:
    """Liste von Breiten (``hidden_dims``, ``channels``): schmaler/breiter, flacher/tiefer."""
    variants = [list(v), [_scaled(d, int_factor)[0] for d in v], [_scaled(d, int_factor)[1] for d in v]]
    if len(v) > 1:
        variants.append(list(v[:-1]))
    variants.append(list(v) + [v[-1]])
    out: list[list[int]] = []
    for item in variants:
        if item not in out:
            out.append(item)
    return out if len(out) > 1 else None


def dim_for(ref: Any, components: bool = False, *, range_factor: float = RANGE_FACTOR, unit_factor: float = UNIT_FACTOR,
            int_factor: float = INT_FACTOR, max_choices: int = MAX_CHOICES) -> Any:
    """Suchdimension für eine Einstellung (``ParamRef`` aus ``config.walk()``) oder ``None``."""
    param, value = ref.param, ref.value
    hint = getattr(param, "search", None)
    if hint is not None:                               # ausdrücklicher Such-Hinweis der Einstellung hat Vorrang
        spec = hint.to_space()
        return spec if spec else None
    kind = getattr(param, "kind", "value")
    if kind == "component":
        if not components or value is None or ref.name == "name" or ref.path in COMPONENT_EXCLUDE:
            return None
        from ..core.registry import registry

        try:
            reg = registry(param.registry_kind)
            names = [n for n in reg.names() if reg.get(n).available and n not in ("formel", "formula")]
        except Exception:  # noqa: BLE001 - unbekannte Registry → nicht durchsuchen
            return None
        current = getattr(value, "name", None)
        if current in names:                           # aktueller Wert zuerst (Startpunkt der Suche)
            names = [current] + [n for n in names if n != current]
        return names[:max_choices] if len(names) > 1 else None
    if kind != "value" or value is None:
        return None
    choices = param.choices
    if choices:
        choices = [c for c in choices if c is not None]
        if 1 < len(choices) <= max_choices:
            if value in choices:
                choices = [value] + [c for c in choices if c != value]
            return choices
        return None
    if isinstance(value, bool):
        return [value, not value]
    if isinstance(value, int):
        return _int_dim(value, param.min, param.max, int_factor)
    if isinstance(value, float):
        return _float_dim(value, param.min, param.max, range_factor, unit_factor)
    if (isinstance(value, list) and value and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in value)
            and ref.path.startswith("model.")):
        return _width_dim(value, int_factor)
    return None


# ---------------------------------------------------------------------------------------------- Suchraum
def _matches(path: str, patterns: tuple[str, ...]) -> bool:
    for pat in patterns:
        if any(ch in pat for ch in "*?["):
            glob = pat.replace("**.", "*").replace("**", "*")
            if fnmatch.fnmatchcase(path, glob) or fnmatch.fnmatchcase(path, pat):
                return True
        elif path == pat or path.startswith(pat + "."):
            return True
    return False


def _problems(cfg: BaseConfig) -> list[str]:
    """Probleme der Konfiguration: Querprüfungen der Teile und die vorab beschriebenen Unverträglichkeiten."""
    found = list(cfg.problems())
    try:
        from ..core.rules import check_rules

        found += [f"{i.code} {i.path}" for i in check_rules(cfg) if i.severity == "fehler"]
    except ImportError:  # pragma: no cover - Regelwerk fehlt
        pass
    return found


def _validated(cfg: BaseConfig, path: str, spec: Any, baseline: set[str]) -> Any:
    """Nur Werte behalten, die einzeln gesetzt keine neue Unverträglichkeit erzeugen."""
    def ok(value: Any) -> bool:
        trial = cfg.copy()
        try:
            trial.set(path, value)
            return not (set(_problems(trial)) - baseline)
        except Exception:  # noqa: BLE001 - Wert lässt sich gar nicht setzen
            return False

    if isinstance(spec, dict):
        low, high = spec["min"], spec["max"]
        if isinstance(cfg.get(path), int) and not isinstance(cfg.get(path), bool):
            low, high = int(low), int(high)
        return spec if ok(low) and ok(high) else None
    kept = [v for v in spec if ok(v)]
    return kept if len(kept) > 1 else None


def _inactive_rules(cfg: BaseConfig) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """Muster der Einstellungen, die bei *dieser* Konfiguration nichts bewirken (aus ``analysis.effects``):
    EMA-Feinheiten ohne EMA, Bild-Augmentierung ohne Bilder … Der zugehörige Schalter bleibt durchsuchbar."""
    from ..analysis.effects import RULES

    out = []
    for patterns, exceptions, active, _reason, _fix in RULES:
        try:
            if not active(cfg):
                out.append((patterns, exceptions))
        except Exception:  # noqa: BLE001 - Regel passt nicht zu dieser Konfiguration
            continue
    return out


#: Gruppennamen für ``groups=`` → Pfad-Präfixe.
GROUPS = {"struktur": "model", "modell": "model", "model": "model", "architektur": "model", "training": "training",
          "speicher": "memory", "memory": "memory", "daten": "data", "data": "data", "inferenz": "inference",
          "inference": "inference"}


def groups_to_include(groups: Any) -> tuple[str, ...]:
    """``["struktur", "training"]`` → ``("model", "training")`` (unbekannte Namen gelten als Pfad-Präfix)."""
    return tuple(dict.fromkeys(GROUPS.get(str(g).lower(), str(g)) for g in groups))


def auto_space(config_or_project: Any, *, level: Level | str = Level.BASIC, include: tuple[str, ...] | list[str] = DEFAULT_INCLUDE,
               exclude: tuple[str, ...] | list[str] = (), components: bool = False, max_dims: int | None = None,
               skip_names: frozenset[str] | set[str] = SKIP_NAMES, validate: bool = True,
               range_factor: float = RANGE_FACTOR, unit_factor: float = UNIT_FACTOR, int_factor: float = INT_FACTOR,
               max_choices: int = MAX_CHOICES) -> dict[str, Any]:
    """Suchraum aus den Beschreibungen aller Einstellungen (siehe Modul-Doku).

    Args:
        config_or_project: ``Project`` oder ``ProjectConfig``.
        level:      höchste Erfahrungsstufe (basic · advanced · expert · experimental).
        include:    Pfad-Präfixe oder Muster, die durchsucht werden (Standard: ``model``, ``training``).
        exclude:    zusätzlich auszulassende Präfixe/Muster.
        components: auch Komponenten tauschen (z. B. Aktivierung, Normalisierung, Optimierer).
        max_dims:   höchstens so viele Dimensionen (in Baumreihenfolge, die wichtigsten Stufen zuerst).
        validate:   jeden Auswahlwert (bzw. beide Bereichsenden) einzeln setzen und prüfen; Werte, die für sich
                    schon eine Unverträglichkeit auslösen (z. B. ``dims = 3`` bei 2-D-Bildern), fallen heraus.
        range_factor: Kommazahlen logarithmisch Wert/Faktor … Wert·Faktor (10 = eine Zehnerpotenz je Richtung).
        unit_factor:  Anteile in [0, 1]: 0 … Faktor·Wert bzw. Abstand zu 1 geteilt/vervielfacht (3).
        int_factor:   Ganzzahlen und Breiten: Wert/Faktor, Wert, Wert·Faktor (2 = halb/doppelt).
        max_choices:  Auswahl-Einstellungen mit mehr erlaubten Werten werden nicht durchsucht (12).
    """
    if not float(range_factor) > 1 or not float(unit_factor) > 1 or not float(int_factor) > 1:
        raise ValueError("auto_space: range_factor, unit_factor und int_factor müssen größer als 1 sein.")
    cfg: BaseConfig = getattr(config_or_project, "config", config_or_project)
    include, exclude = tuple(include), tuple(DEFAULT_EXCLUDE) + tuple(exclude)
    inactive = _inactive_rules(cfg)
    baseline = set(_problems(cfg)) if validate else set()
    found: list[tuple[int, int, str, Any]] = []
    for order, ref in enumerate(cfg.walk(max_level=level)):
        path = ref.path
        if not _matches(path, include) or _matches(path, exclude):
            continue
        if (ref.name in skip_names or ref.name.startswith(("log_", "save_", "checkpoint"))) and \
                getattr(ref.param, "search", None) is None:
            continue
        if any(fnmatch.fnmatchcase(path, pat) and path not in exc for pats, exc in inactive for pat in pats):
            continue                                   # wirkt gerade nicht (Schalter aus, falsche Datenart)
        if not condition_holds(getattr(ref.param, "active_if", None), cfg, path.rpartition(".")[0]):
            continue                                   # eigene Wirk-Bedingung der Einstellung nicht erfüllt
        spec = dim_for(ref, components, range_factor=range_factor, unit_factor=unit_factor, int_factor=int_factor,
                       max_choices=int(max_choices))
        if spec is not None and validate:
            spec = _validated(cfg, path, spec, baseline)
        if spec is not None:
            found.append((ref.level.rank, order, path, spec))
    if path_batch := ("training.batch_size" if _matches("training.batch_size", include)
                      and not _matches("training.batch_size", exclude) else None):
        bs = cfg.get(path_batch)
        if isinstance(bs, int) and bs > 1:          # Batchgröße bewusst gesondert: nur oberste Ebene, nie in Unterteilen
            found.append((Level.BASIC.rank, -1, path_batch, sorted({*_scaled(bs, int_factor), bs})))
    if components:
        found = _compatible_alternatives(cfg, found)
    if max_dims is not None:
        found = sorted(found, key=lambda t: (t[0], t[1]))[:max_dims]
    found.sort(key=lambda t: t[1])
    return {path: spec for _, _, path, spec in found}


def _compatible_alternatives(cfg: BaseConfig, found: list[tuple[int, int, str, Any]]) -> list[tuple[int, int, str, Any]]:
    """Wird eine Komponente getauscht und zugleich eine ihrer Einstellungen durchsucht (Optimierer + Lernrate), bleiben
    nur Alternativen, die diese Einstellungen ebenfalls haben – sonst scheiterte jeder solche Versuch beim Setzen."""
    from ..core.registry import registry

    paths = {path for _, _, path, _ in found}
    out = []
    for rank, order, path, spec in found:
        try:
            ref = cfg.param_at(path)
        except Exception:  # noqa: BLE001
            out.append((rank, order, path, spec))
            continue
        if getattr(ref.param, "kind", "") == "component" and isinstance(spec, list):
            children = {p[len(path) + 1:] for p in paths if p.startswith(path + ".") and "." not in p[len(path) + 1:]}
            if children:
                reg = registry(ref.param.registry_kind)
                spec = [n for n in spec if children <= set(reg.get(n).config_cls.params())]
                if len(spec) < 2:
                    continue
        out.append((rank, order, path, spec))
    return out


def describe_space(space: dict[str, Any]) -> str:
    """Lesbare Übersicht eines Suchraums (eine Zeile je Dimension)."""
    if not space:
        return "Suchraum: leer"
    width = max(len(p) for p in space)
    lines = [f"Suchraum: {len(space)} Dimensionen"]
    for path, spec in space.items():
        if isinstance(spec, dict):
            shown = f"{spec['min']:g} … {spec['max']:g}" + (" (log)" if spec.get("log") else "")
        else:
            shown = ", ".join(repr(v) for v in spec[:6]) + (" …" if len(spec) > 6 else "")
        lines.append(f"  {path:<{width}}  {shown}")
    return "\n".join(lines)


__all__ = ["COMPONENT_EXCLUDE", "DEFAULT_EXCLUDE", "DEFAULT_INCLUDE", "GROUPS", "INT_FACTOR", "MAX_CHOICES", "RANGE_FACTOR",
           "SKIP_NAMES", "UNIT_FACTOR", "groups_to_include", "auto_space", "describe_space", "dim_for"]
