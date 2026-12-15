"""
ki_baukasten.project_parts.config
=================================

**ProjectConfig** – die vollständige Konfiguration eines Projekts (Modell, Daten, Training, Speicher, Regeln …).
Wird von ``ki_baukasten.project`` re-exportiert: ``from ki_baukasten import ProjectConfig`` funktioniert wie bisher.
"""

from __future__ import annotations

from typing import Any

from ..analysis.assess import EvaluationConfig
from ..analysis.goals import GoalsConfig
from ..analysis.inference import InferenceConfig
from ..analysis.targets import DeploymentConfig
from ..compress import CompressionConfig
from ..core import BaseConfig, ComponentParam, ConfigListParam, Level, NestedParam, Param, T
from ..core.offline import RuntimeConfig
from ..inference.runtime import ExecutionConfig
from ..memory import MemoryConfig
from ..models.transformer import GenerationConfig
from ..tensor import ModuleRuleConfig, TensorRuleConfig
from ..training import TrainingConfig
from ..workflow import WorkflowConfig


class ProjectConfig(BaseConfig):
    __title__ = "KI-Projekt"
    __tooltip__ = T(
        "Vollständige Beschreibung einer KI: Modell, Daten, Training, Speicher, Tensor-Regeln.",
        "Eine Datei = eine reproduzierbare KI; jede Einstellung ist erklärt und änderbar.",
        "Ausgangspunkt jedes Projekts (Vorlagen über Presets).",
    )
    name = Param("meine_ki", tooltip=T("Projektname.", "Für Ausgabeordner und Übersicht.", "Kurz, ohne Leerzeichen."))
    domain = Param("allgemein", tooltip=T(
        "Anwendungsgebiet (z. B. sprache, bild, zeitreihen, tabellen, rl …).", "Ordnet Vorlagen ein.",
        "Wird von Presets gesetzt."))
    description = Param("", tooltip=T("Freie Beschreibung.", "Dokumentation des Experiments.", "Was wird getestet?"))
    goals = NestedParam(GoalsConfig, group="Ziele")
    model = ComponentParam("model", "mlp", group="Modell", tooltip=T(
        "Das Modell (beliebig aus der Registry 'model', auch Kombinationen).", "Architektur der KI.",
        "Siehe 'python -m ki_baukasten modelle'."))
    data = ComponentParam("dataset", "classification", group="Daten", tooltip=T(
        "Datenquelle (synthetisch oder eigene Datei).", "Woraus gelernt wird.", "Siehe 'python -m ki_baukasten komponenten dataset'."))
    training = NestedParam(TrainingConfig, group="Training")
    memory = NestedParam(MemoryConfig, group="Speicher")
    module_rules = ConfigListParam(ModuleRuleConfig, group="Modul-Chirurgie", level=Level.ADVANCED, tooltip=T(
        "Regeln für Eingriffe in ganze Schichten (ersetzen, entfernen, LoRA/Quantisierung einzeln, Hooks …).",
        "Jede Schicht jeder Art anpassen – für alle, nur bestimmte oder genau eine (scope).",
        "Ablationen, gezieltes Feintuning, Präzision pro Schicht, Analyse. Wirken vor den Tensor-Regeln."))
    tensor_rules = ConfigListParam(TensorRuleConfig, group="Tensor-Chirurgie", level=Level.ADVANCED, tooltip=T(
        "Regeln für Eingriffe in einzelne Tensoren (Einfrieren, Pruning, Kopieren, eigene LR …).",
        "Feinste Kontrolle bis auf einzelne Gewichte – für alle, nur bestimmte oder genau einen (scope).",
        "Transfer-Learning, Kompression, Experimente."))
    compression = NestedParam(CompressionConfig, group="Kompression", level=Level.ADVANCED)
    deployment = NestedParam(DeploymentConfig, group="Kompression")
    evaluation = NestedParam(EvaluationConfig, group="Bewertung")
    inference = NestedParam(InferenceConfig, group="Einsatz")
    execution = NestedParam(ExecutionConfig, group="Einsatz")
    generation = NestedParam(GenerationConfig, group="Einsatz", tooltip=T(
        "Standard-Einstellungen für generate()/ask() (Temperatur, top_p, Beam Search, Wiederholungssperre …).",
        "Einmal einstellen, überall gleich – auch im HTTP-Server.", "Sprachmodelle."))
    workflow = NestedParam(WorkflowConfig, group="Ablauf")
    runtime = NestedParam(RuntimeConfig, group="Laufzeit", level=Level.ADVANCED)
    auto_fit_dims = Param(True, tooltip=T(
        "Modellgrößen (Ein-/Ausgabe, Vokabular, Beobachtungen …) automatisch an Daten/Umgebung anpassen.",
        "Vorlagen passen dadurch ohne Handarbeit zu jedem Datensatz.", "Aus, wenn exakte Werte erzwungen werden sollen."),
        level=Level.ADVANCED)
    output_dir = Param("ausgaben", tooltip=T(
        "Basisordner für Ausgaben (Checkpoints, Protokolle, gespeicherte Projekte).", "Ordnung.", "ausgaben."),
        level=Level.ADVANCED)

    @classmethod
    def _on_load(cls, data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        from ..core.migrations import migrate

        return migrate(data)

    # Erweiterungen zuerst laden – Bausteine daraus werden beim Setzen sofort geprüft.
    @classmethod
    def from_dict(cls, data: Any, *, path: str | None = None) -> "ProjectConfig":
        _preload_plugins(data)
        return super().from_dict(data, path=path)

    def update(self, changes: Any, *, _path: str | None = None) -> "ProjectConfig":
        _preload_plugins(changes)
        return super().update(changes, _path=_path)

    def set(self, path: str, value: Any, *, _path: str | None = None) -> "ProjectConfig":
        if path == "runtime.plugins" or path == "runtime":
            _preload_plugins({path: value} if path == "runtime.plugins" else {"runtime": value})
        return super().set(path, value, _path=_path)

    def check_compat(self, has_data: bool = False) -> list:
        """**Trockenlauf ohne Bau**: alle Unverträglichkeiten mit Code und Pfad – die deklarierten Regeln
        (``core.rules``, KB-2xx/KB-3xx) und die Querprüfungen der Bausteine (KB-010). Kein Modell, keine Daten."""
        from ..core.rules import RuleIssue, check_rules

        found = check_rules(self, has_data=has_data)
        for text in self.problems():
            path, _, message = text.partition("] ")
            found.append(RuleIssue("KB-010", "fehler", path.lstrip("[") or "?", message or text))
        return found


def _preload_plugins(changes: Any) -> None:
    """Erweiterungen (``runtime.plugins``) laden, **bevor** Bausteine daraus geprüft werden.

    Sonst schlüge z. B. ``Project.load`` eines Projekts mit einer Aktivierung aus einer Erweiterung fehl, weil die
    Modell-Einstellungen vor ``runtime`` gelesen werden. Geladen werden nur Entry Points (siehe ``core.plugins``)."""
    names = None
    if isinstance(changes, dict):
        runtime = changes.get("runtime")
        if isinstance(runtime, dict):
            names = runtime.get("plugins")
        names = changes.get("runtime.plugins", names)
    if names:
        from ..core.plugins import load_plugins

        load_plugins(names)
