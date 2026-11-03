"""
ki_baukasten.project_parts.data
===============================

**Daten** – Daten laden, aufteilen, prüfen.

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, DataMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..core import ConfigError

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


class DataMixin:
    """Daten: Daten laden, aufteilen, prüfen (wird in ``Project`` eingemischt)."""

    # ================================================================ Daten
    def data(self) -> Any:
        """Lädt (einmalig) den konfigurierten Datensatz → ``DatasetBundle``."""
        if self._bundle is None:
            self._bundle = self.config.data.build()
        return self._bundle

    def _info(self) -> dict[str, Any]:
        """Zusatzinfos der Daten (Tokenizer, Klassen, Vorverarbeitung …) – nach ``load`` auch ohne die Daten."""
        if self._bundle is not None:
            return self._bundle.info or {}
        if self._artifacts is not None:
            return self._artifacts
        if self.config.data.name == "none":
            return {}
        return self.data().info or {}

    def data_check(self, train_data: Any = None, val_data: Any = None) -> Any:
        """Prüft die Daten vor dem Training (Klassen, Lecks, Duplikate, Skalen, NaN, Texte …) → ``DataReport``.

        ``str(report)`` zeigt alle Befunde mit Abhilfe; ``apply_data_fixes()`` übernimmt die Vorschläge.
        """
        from ..analysis.datacheck import check_data

        info: dict = {}
        if train_data is None:
            bundle = self.data()
            train_data, val_data, info = bundle.train, val_data if val_data is not None else bundle.val, bundle.info
        n_params = None
        try:
            if self.config.data.name != "none":
                n_params = sum(p.numel() for p in self._ensure_model().parameters())
        except Exception:  # noqa: BLE001 - Prüfung soll auch ohne baubares Modell gehen
            pass
        task = {"classification": "klassifikation", "regression": "regression"}.get(str(info.get("task")), "auto")
        self.last_data_report = check_data(train_data, val_data, info, n_params, task)
        return self.last_data_report

    def apply_data_fixes(self, report: Any = None, techniques: bool = True) -> list[str]:
        """Übernimmt die Vorschläge der Datenprüfung (Einstellungen + passende Techniken)."""
        report = report or self.last_data_report or self.data_check()
        changed: list[str] = []
        self._snapshot()
        for path, value in report.settings().items():
            try:
                if self.config.get(path) != value:
                    self.config.set(path, value)
                    changed.append(f"{path} = {value!r}")
            except ConfigError:
                continue
        if techniques:
            from ..techniques import BY_KEY

            for key in report.techniques():
                if key in BY_KEY:
                    try:
                        changed += self.technique(key, "an")
                    except ConfigError:
                        continue
        self._invalidate([c.split(" ", 1)[0] for c in changed])
        return changed

    def drift_report(self, new_data: Any, reference: Any = None, with_model: bool = True) -> Any:
        """Vergleicht neue Daten (z. B. aus dem Einsatz) mit den Trainingsdaten → ``DriftReport`` (PSI, KS …).

        Mit trainiertem Modell zusätzlich die Vorhersage-Drift (Verteilung der vorhergesagten Klassen).
        """
        from ..analysis.drift import drift_report

        info = {}
        if reference is None:
            bundle = self.data()
            reference, info = bundle.train, bundle.info
        predict = None
        if with_model and self.model is not None:
            predict = self.predict
        return drift_report(reference, new_data, info.get("features"), predict=predict)
