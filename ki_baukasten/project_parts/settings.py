"""
ki_baukasten.project_parts.settings
===================================

**Einstellungen** – Einstellungen setzen, umschalten, Rückgängig/Wiederholen, Techniken, Ziele, Übersichten.

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, SettingsMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..core import BaseConfig, ConfigError, Level
from ._common import _KEEP_MODEL, _changed_tops
from .config import ProjectConfig

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


class SettingsMixin:
    """Einstellungen: Einstellungen setzen, umschalten, Rückgängig/Wiederholen, Techniken, Ziele, Übersichten (wird in ``Project`` eingemischt)."""

    # ================================================================ Einstellungen
    def set(self, path: str, value: Any) -> "Project":
        """Setzt eine Einstellung. Enthält ``path`` ein ``*``, gilt der Wert für alle Treffer (siehe ``set_all``).

        Die Werte ``"an"``, ``"aus"``, ``"eigen"`` und ``"standard"`` schalten die Einstellung um (siehe
        ``switch``), sofern sie dort nicht ohnehin ein gültiger Text sind – z. B. ``p.set("**.dropout", "aus")``
        oder ``p.set("training.ema", "an")``.
        """
        from ..core.switches import is_switch_command

        probe = self.config.find(path)[0] if "*" in path and self.config.find(path) else path
        if isinstance(value, str) and "*" not in probe and is_switch_command(self.config, probe, value):
            self.switch(path, value)
            return self
        if "*" in path:
            self.set_all(path, value)
            return self
        redo = list(self._redo)
        self._snapshot()
        try:
            self.config.set(path, value)
        except Exception:
            self._undo.pop()  # fehlgeschlagene Änderung nicht in den Verlauf
            self._redo[:] = redo
            raise
        if self._undo[-1] == self.config.to_dict():           # Wert war schon so → kein Verlaufseintrag, nichts wird ungültig
            self._undo.pop()
            self._redo[:] = redo
            return self
        self._invalidate([path])
        return self

    def find(self, pattern: str) -> list[str]:
        """Pfade zu einem Muster (``*`` = ein Segment, ``**`` = beliebig viele; ohne Punkt = überall)."""
        return self.config.find(pattern)

    def set_all(self, pattern: str, value: Any, scope: str = "alle", pick: str | None = None) -> list[str]:
        """Setzt einen Wert für **alle** passenden Einstellungen – oder nur für bestimmte bzw. genau eine.

        Args:
            pattern: Pfad-Muster wie bei ``find`` (z. B. ``"dropout"``, ``"model.**.num_heads"``).
            scope:   ``alle`` | ``nur_auswahl`` | ``nur_einer`` | ``alle_ausser`` (mit ``pick``).
            pick:    Positionen in der Trefferliste (z. B. ``"0"``, ``"-1"``, ``"0,2"``).

        Returns:
            Die geänderten Pfade. Erst wenn **alle** Treffer den Wert akzeptieren, wird geändert
            (alles oder nichts).
        """
        from ..tensor.selection import apply_scope

        paths = apply_scope(self.config.find(pattern), scope, pick, f"set_all('{pattern}')")
        if not paths:
            raise ConfigError(f"Kein Pfad passt auf '{pattern}'. Tipp: Project.search('{pattern}').")
        trial = self.config.copy()
        errors = []
        for path in paths:
            try:
                trial.set(path, value)
            except ConfigError as exc:
                errors.append(f"{path}: {exc}")
        if errors:
            raise ConfigError("set_all: nicht alle Treffer akzeptieren den Wert:\n  - " + "\n  - ".join(errors))
        self._snapshot()
        for path in paths:
            self.config.set(path, value)
        self._invalidate(paths)
        return paths

    # ------------------------------------------------------------ Schalter (An / Aus / Eigen)
    def switch(self, pattern: str, state: str, value: Any = None, scope: str = "alle",
               pick: str | None = None) -> list[str]:
        """Schaltet Einstellungen **an**, **aus**, auf **eigen** (benutzerdefiniert) oder **standard**.

        Args:
            pattern: Pfad oder Muster (``*``/``**``) – z. B. ``"**.dropout"``, ``"training.regularization"``
                     (ganze Gruppe) oder ``"training.ema"`` (Gruppe mit ``enabled``-Schalter).
            state:   ``an`` | ``aus`` | ``eigen`` | ``standard``.
            value:   eigener Wert für ``eigen`` (ohne Angabe: zuletzt gemerkter Wert).
            scope/pick: wie bei ``set_all`` (alle, nur_auswahl, nur_einer, alle_ausser).

        Pflicht-Einstellungen (ohne Aus-Zustand) werden bei Mustern übersprungen. Rückgängig mit ``undo()``.
        """
        from ..core import UNSET
        from ..core.switches import set_state
        from ..tensor.selection import apply_scope

        if "*" in pattern:
            paths = apply_scope(self.config.find(pattern), scope, pick, f"switch('{pattern}')")
            if not paths:
                raise ConfigError(f"Kein Pfad passt auf '{pattern}'. Tipp: Project.search('{pattern}').")
        else:
            paths = [pattern]
        trial = self.config.copy()
        memory = dict(self._switch_memory)
        changed: list[str] = []
        errors: list[str] = []
        for path in paths:
            try:
                changed += set_state(trial, path, state, UNSET if value is None else value, memory)
            except ConfigError as exc:
                if len(paths) == 1:
                    raise
                errors.append(f"{path}: {exc}")
        if not changed:
            if errors and len(errors) == len(paths):
                raise ConfigError(f"switch('{pattern}', '{state}'): nichts umschaltbar:\n  - " + "\n  - ".join(errors))
            self._switch_memory = memory
            return []
        self._snapshot()
        self.config = trial
        self._switch_memory = memory
        self._invalidate(changed)
        return changed

    def turn_on(self, pattern: str, **kw: Any) -> list[str]:
        """Kurzform für ``switch(pattern, "an")``."""
        return self.switch(pattern, "an", **kw)

    def turn_off(self, pattern: str, **kw: Any) -> list[str]:
        """Kurzform für ``switch(pattern, "aus")``."""
        return self.switch(pattern, "aus", **kw)

    def reset(self, pattern: str, **kw: Any) -> list[str]:
        """Kurzform für ``switch(pattern, "standard")`` (Standardwert wiederherstellen)."""
        return self.switch(pattern, "standard", **kw)

    # ------------------------------------------------------------ Techniken (Katalog, an/aus)
    def techniques(self, category: str | None = None, status: str | None = None,
                   max_level: str | None = None) -> list:
        """Katalog aller Techniken mit Status für dieses Projekt (``TechniqueState``)."""
        from ..techniques import CATALOG
        from ..techniques import status as tech_status

        limit = Level.parse(max_level)
        rows = [tech_status(self.config, t) for t in CATALOG
                if (category is None or t.in_category(category)) and t.level.visible_at(limit)]
        return [r for r in rows if status is None or r.status == status]

    def technique(self, key: str, state: str = "an") -> list[str]:
        """Eine Technik ein- (``an``) oder ausschalten (``aus``). Rückgängig mit ``undo()``."""
        from ..techniques import BY_KEY, disable, enable

        if key not in BY_KEY:
            from ..core.errors import suggest

            hint = suggest(key, list(BY_KEY))
            raise ConfigError(f"Unbekannte Technik '{key}'." + (f" Meinten Sie {hint}?" if hint else "") +
                              " Liste: projekt.techniques()")
        trial = self.config.copy()
        memory = {k: dict(v) for k, v in self._technique_memory.items()}
        on = str(state).lower() in ("an", "ein", "on", "true", "1")
        before = {r.technique.key for r in self.techniques(status="an")} if on else set()
        changed = (enable if on else disable)(trial, BY_KEY[key], memory)
        trial.validate()
        if changed:
            self._snapshot()
            self.config = trial
            self._invalidate(changed)
            lost = sorted(before - {r.technique.key for r in self.techniques(status="an")} - {key})
            if lost:                                  # z. B. 'fsdp' ersetzt 'ddp' – nie stillschweigend
                for k in lost:
                    memory.pop(k, None)
                self._note(f"Technik '{key}' eingeschaltet – dadurch ausgeschaltet (schließen sich aus): "
                           f"{', '.join(lost)}")
        self._technique_memory = memory
        return changed

    def enable(self, *keys: str) -> list[str]:
        """Techniken einschalten, z. B. ``p.enable("qlora", "gradient_clipping", "early_stopping")``."""
        return [path for k in keys for path in self.technique(k, "an")]

    def disable(self, *keys: str) -> list[str]:
        """Techniken ausschalten (vorherige Werte kommen zurück)."""
        return [path for k in keys for path in self.technique(k, "aus")]

    def diagnose(self) -> Any:
        """**Diagnose nach dem Training**: Überanpassung, zu kurz trainiert, instabil, lernt kaum, kaum besser als
        die Basis, unausgeglichene Klassen, Kalibrierung … – je mit konkreten Maßnahmen.
        ``print(projekt.diagnose())``; anwenden mit ``apply_diagnosis()``, automatisch mit ``improve()``."""
        from ..analysis.diagnosis import diagnose

        if not self.history:
            raise ConfigError("Erst trainieren (train) – die Diagnose liest die Lernkurven.")
        return diagnose(self)

    def apply_diagnosis(self, report: Any = None, max_actions: int = 4, include_hints: bool = True) -> list[str]:
        """Wendet die Maßnahmen der Diagnose an (Techniken bzw. Einstellungen) – danach neu trainieren."""
        from ..analysis.diagnosis import apply

        self._snapshot()
        done = apply(self, report or self.diagnose(), max_actions, include_hints)
        if not done:
            self._undo.pop()
        return done

    def improve(self, rounds: int = 2, max_actions: int = 4) -> dict[str, Any]:
        """**Automatisch verbessern**: Diagnose → Maßnahmen → neu trainieren, bis zu ``rounds``-mal. Jede Runde
        wird nur behalten, wenn die Validierung (Metrik des Early Stopping, sonst ``val_loss``) besser wird – sonst
        geht es mit dem besseren Stand weiter. Die Testmenge wird nie benutzt; danach ``test()`` aufrufen.

        Rückgabe: ``{"start": wert, "ende": wert, "metrik": name, "runden": [...]}``.
        """
        from ..analysis.diagnosis import _better, monitor_of
        from ..training.metrics import direction

        if self.model is None or not self.history:
            self.train()

        def score() -> float:
            metric = monitor_of(self)
            values = self.evaluate()
            value = values.get(metric, values.get("val_loss", float("nan")))
            return float(value)

        metric = monitor_of(self)
        mode = direction(metric)
        current = score()
        start = current

        def snapshot() -> dict[str, Any]:
            return {"config": self.config.to_dict(), "model": self.model, "trainer": self.trainer,
                    "history": list(self.history), "memory": {k: dict(v) for k, v in self._technique_memory.items()},
                    "built": self._built_from, "baseline": dict(self.last_baseline), "auto": dict(self._auto_done)}

        best = snapshot()
        rounds_log: list[dict[str, Any]] = []
        for r in range(max(0, rounds)):
            report = self.diagnose()
            done = self.apply_diagnosis(report, max_actions, include_hints=False)   # gleiche Validierungsdaten
            if not done:
                break
            if self._verbose():
                print(f"  Verbessern, Runde {r + 1}: " + "; ".join(done))
            self.last_baseline = {}
            self.train()
            new = score()
            kept = math.isfinite(new) and (not math.isfinite(current) or _better(new, current, mode))
            rounds_log.append({"runde": r + 1, "massnahmen": done, "vorher": current, "nachher": new,
                               "behalten": kept})
            if kept:
                current, best = new, snapshot()
            else:                                      # schlechter → zurück zum besseren Stand
                self.config = ProjectConfig.from_dict(best["config"])
                self.model, self.trainer, self.history = best["model"], best["trainer"], best["history"]
                self._technique_memory, self._built_from = best["memory"], best["built"]
                self.last_baseline, self._auto_done = best["baseline"], best["auto"]
            if self._verbose():
                print(f"    {metric}: {rounds_log[-1]['vorher']:.4g} → {new:.4g} – "
                      f"{'behalten' if kept else 'verworfen (zurück zum besseren Stand)'}")
        if self.config.training.paradigm.name == "supervised" and not self.last_baseline:
            try:
                self.baseline()
            except ConfigError:
                pass
        return {"metrik": metric, "start": start, "ende": current, "runden": rounds_log}

    def inactive_settings(self) -> list:
        """Geänderte Einstellungen, die gerade **nichts bewirken**, weil ihr Schalter aus ist (z. B.
        ``memory.lora.rank`` ohne LoRA, EMA-Feinheiten ohne EMA) – je mit Grund und Abhilfe. ``train()`` meldet
        sie vorab."""
        from ..analysis.effects import inactive_settings

        reference = None
        if self._reference is not None:
            try:
                reference = ProjectConfig.from_dict(self._reference)
            except ConfigError:
                reference = None
        return inactive_settings(self.config, reference)

    def perfection_check(self, min_importance: str = "optional") -> Any:
        """Prüft das Projekt gegen den **Anforderungs-Katalog** seiner Anwendung (Daten, Modell, Training,
        Bewertung, Vertrauen, Einsatz): je Punkt aktiv / eingebaut / aus / offen / fehlt – mit Punktzahl und den
        nächsten Schritten. ``print(project.perfection_check())``."""
        from ..requirements import perfection_check

        return perfection_check(self, min_importance)

    def apply_perfection(self, min_importance: str = "empfohlen", include_heavy: bool = False) -> list[str]:
        """Schaltet für alle offenen Anforderungen (ab ``min_importance``: pflicht | empfohlen | optional) die
        passende Technik ein. Rückgängig mit ``undo()`` bzw. einzeln mit ``disable(…)``."""
        from ..requirements import apply

        return apply(self, min_importance, include_heavy)

    def technique_overview(self, only_active: bool = False, max_level: str | None = None) -> str:
        """Alle Techniken nach Kategorien mit Status (● an · ○ aus · ◐ teilweise · – passt nicht)."""
        from ..techniques import overview

        return overview(self.config, only_active, max_level)

    def switches(self, pattern: str | None = None, state: str | None = None, max_level: str | None = None,
                 only_switchable: bool = False) -> list:
        """Zustand aller Einstellungen (``SwitchInfo``: Pfad, an/aus/eigen, Wert, Aus-/An-Wert, Pflicht?)."""
        from ..core import switch_table

        return switch_table(self.config, pattern, state, max_level, only_switchable)

    def switch_overview(self, max_level: str | None = "advanced") -> str:
        """Kompakte Übersicht: was ist an, was aus, was eigen – nach Bereichen gruppiert."""
        from ..core.switches import _show, summary

        counts = summary(self.config, max_level)
        lines = [f"Schalter-Übersicht ({self.config.name}): {counts['an']} an · {counts['aus']} aus · "
                 f"{counts['eigen']} eigen  ({counts['schaltbar']} schaltbar, {counts['pflicht']} Pflicht)"]
        active: dict[str, list[str]] = {}
        custom: dict[str, list[str]] = {}
        for info in self.switches(max_level=max_level):
            section, _, rest = info.path.partition(".")
            if not rest:
                continue  # Projekt-Metadaten (Name, Gebiet …)
            if info.switchable and info.state != "aus":
                text = rest if info.value is True else f"{rest}={_show(info.value)}"
                active.setdefault(section, []).append(text + ("*" if info.state == "eigen" else ""))
            elif not info.switchable and info.state == "eigen":
                custom.setdefault(section, []).append(f"{rest}={_show(info.value)}")
        lines.append("Eingeschaltet (* = eigener Wert):")
        lines.extend(f"  [{k}] " + ", ".join(v) for k, v in active.items())
        if custom:
            lines.append("Eigene Werte bei Pflicht-Einstellungen:")
            lines.extend(f"  [{k}] " + ", ".join(v) for k, v in custom.items())
        lines.append(f"Ausgeschaltet: {counts['aus']} Einstellungen – Liste: projekt.switches(state='aus')")
        return "\n".join(lines)

    def search(self, text: str, max_level: str | None = None, limit: int = 40) -> list[tuple[str, str]]:
        """Volltextsuche über Pfade **und** Tooltips → ``[(pfad, Kurzbeschreibung)]``.

        Beispiel: ``p.search("speicher")`` findet alle Einstellungen, deren Name oder
        Erklärung mit Speicher zu tun hat.
        """
        from ..core import all_registries

        words = [w.lower() for w in text.split()]

        def ok(*parts: str) -> bool:
            blob = " ".join(p for p in parts if p).lower()
            return all(w in blob for w in words)

        hits = []
        for ref in self.config.walk(max_level=max_level):
            tip = ref.param.tooltip
            if ok(ref.path, *([tip.what, tip.why, tip.use_for, tip.tip] if tip else [])):
                hits.append((ref.path, tip.what if tip else ""))
        # Auch auswählbare Komponenten (z. B. Optimierer 'adamw8bit', Mixer 'ssm') finden.
        for kind, reg in all_registries().items():
            for name in reg.names():
                comp = reg.get(name)
                tip = comp.tooltip
                if ok(name, kind, *([tip.what, tip.why, tip.use_for, tip.tip] if tip else [])):
                    hits.append((f"{kind}:{name}", f"Komponente – {tip.what if tip else ''}"))
        return hits[:limit]

    def get(self, path: str) -> Any:
        """Wert einer Einstellung per Punkt-Pfad, z. B. ``p.get("training.optimizer.lr")``."""
        return self.config.get(path)

    def update(self, changes: dict[str, Any]) -> "Project":
        """Mehrere Einstellungen auf einmal (``{pfad: wert}``) – alles oder nichts: scheitert eine, bleibt alles wie
        vorher. Ein Eintrag im Verlauf (Rückgängig) für die ganze Änderung."""
        self._snapshot()
        try:
            self.config.update(changes)
        except Exception:
            self.config = ProjectConfig.from_dict(self._undo.pop())  # alles oder nichts
            raise
        self._invalidate(list(changes))
        return self

    # ------------------------------------------------------------ Verlauf (Rückgängig/Wiederholen)
    def _snapshot(self) -> None:
        self._undo.append(self.config.to_dict())
        del self._undo[:-50]
        self._redo.clear()

    def undo(self, steps: int = 1) -> bool:
        """Macht die letzten ``steps`` Änderungen (set/set_all/update/Profil/Ratgeber) rückgängig."""
        done = False
        for _ in range(steps):
            if not self._undo:
                break
            self._redo.append(self.config.to_dict())
            self.config = ProjectConfig.from_dict(self._undo.pop())
            done = True
        if done:
            self._invalidate(_changed_tops(self._redo[-1], self.config.to_dict()))
        return done

    def redo(self, steps: int = 1) -> bool:
        """Stellt rückgängig gemachte Änderungen wieder her."""
        done = False
        for _ in range(steps):
            if not self._redo:
                break
            self._undo.append(self.config.to_dict())
            self.config = ProjectConfig.from_dict(self._redo.pop())
            done = True
        if done:
            self._invalidate(_changed_tops(self._undo[-1], self.config.to_dict()))
        return done

    def diff(self, other: "Project | ProjectConfig | str | dict") -> list[tuple[str, Any, Any]]:
        """Unterschiede zu einem anderen Projekt/Preset/einer Datei → ``[(pfad, hier, dort)]``."""
        if isinstance(other, str):
            other = type(self).from_file(other) if Path(other).exists() else type(self).from_preset(other)
        if isinstance(other, dict):
            other = ProjectConfig.from_dict(other)
        cfg = other.config if isinstance(other, type(self)) else other

        def leaves(c: ProjectConfig) -> dict[str, Any]:
            # Komponenten über ihren Namen vergleichen, Unter-Konfigurationen über ihre Einträge.
            return {r.path: (r.value.name if hasattr(r.value, "component") else r.value) for r in c.walk()
                    if not isinstance(r.value, BaseConfig)}

        mine, theirs = leaves(self.config), leaves(cfg)
        missing = object()
        out = []
        for path in dict.fromkeys(list(mine) + list(theirs)):
            a, b = mine.get(path, missing), theirs.get(path, missing)
            if a is missing and b is None or b is missing and a is None:
                continue  # Einstellung existiert nur auf einer Seite und ist dort leer – kein echter Unterschied
            if a != b:
                out.append((path, None if a is missing else a, None if b is missing else b))
        return out

    def explain(self, path: str | None = None) -> str:
        """Erklärung einer Einstellung (Was? Warum? Wofür? Tipp) – ohne Pfad: Überblick über das Projekt."""
        return self.config.explain(path)

    def describe(self, max_level: str | None = "basic", tooltips: bool = True, only_changed: bool = False) -> str:
        """Alle Einstellungen als lesbarer Baum (bis zur Stufe ``max_level``; ``only_changed`` = nur eigene Werte)."""
        return self.config.describe(max_level=max_level, tooltips=tooltips, only_changed=only_changed)

    def validate(self) -> "Project":
        """Prüft die ganze Konfiguration (Typen, Bereiche, Zusammenhänge) und meldet den ersten Fehler klar."""
        self.config.validate()
        return self

    def apply_memory_profile(self, name: str) -> "Project":
        """Speicherprofil anwenden: 'standard', 'sparsam', 'extrem_sparsam', 'schnell'."""
        from ..presets import apply_memory_profile

        self._snapshot()
        apply_memory_profile(self.config, name)
        self._invalidate()
        return self

    def _invalidate(self, paths: list[str] | None = None) -> None:
        """Nach Änderungen: Modell/Trainer verwerfen – aber nur, wenn die geänderten Einstellungen sie betreffen.

        Einstellungen zu Vorhersage, Zielsystemen, Zielen, Ablauf, Kompression und Beschreibung lassen ein
        trainiertes Modell unangetastet; Daten-Änderungen laden die Daten neu.
        """
        tops = None if paths is None else {str(p).split(".", 1)[0].split("[", 1)[0] for p in paths}
        if tops is None or "data" in tops:
            self._bundle = None
            self.test_data = None
            self._test_split = None
        if tops is not None and not (tops - _KEEP_MODEL):
            return
        self.model = None
        self.surgeon = None
        self.trainer = None
