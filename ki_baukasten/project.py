"""
ki_baukasten.project
====================

Die **Projekt-Fassade**: eine komplette KI (Modell + Daten + Training +
Speicher + Tensor-Chirurgie) als *eine* Konfiguration – und eine Klasse, die
damit alles erledigt.

Schnellstart
------------
::

    from ki_baukasten import Project

    p = Project.from_preset("sprachmodell_mini")       # Vorlage je Anwendungsgebiet
    p.set("model.n_layers", 6)                          # jede Einstellung per Pfad
    p.set("model.block.mixer.num_heads", 8)
    print(p.explain("model.block.norm_position"))       # Tooltip: was/warum/wofür
    p.train()                                           # bauen + trainieren
    print(p.generate("Der Baukasten", max_new_tokens=80))
    p.save("ausgaben/mein_llm")                         # Konfiguration + Gewichte

Automatische Dimensionsanpassung
--------------------------------
Mit ``auto_fit_dims=True`` (Standard) übernimmt das Projekt passende Größen
aus den Daten bzw. der RL-Umgebung (``input_dim``, ``output_dim``,
``vocab_size``, ``in_channels``, ``obs_dim``, ``action_dim`` …) und meldet
jede Änderung. So passt eine Vorlage auch zu eigenen Daten.

Aufbau des Codes
----------------
``Project`` ist eine Fassade: hier stehen nur das Anlegen (``__init__``, ``from_preset``, ``auto``, ``from_goals`` …).
Alle übrigen Methoden sind nach Fachbereich in ``ki_baukasten/project_parts/`` gebündelt und werden eingemischt:

=====================  ==========================================================================================
Datei                  Inhalt
=====================  ==========================================================================================
``settings.py``        Einstellungen setzen/umschalten, Rückgängig/Wiederholen, Techniken, Ziele, Übersichten
``data.py``            Daten laden, aufteilen, prüfen
``build.py``           Größen an die Daten anpassen, Modell bauen (inkl. Modul-/Tensor-Regeln)
``training.py``        Training, Ereignisse, Experiment-Datenbank, Daten-Fingerabdruck
``targets.py``         Zielsysteme, Reduktion, Notfall-Ausführung, Kompression, Schüler-Modelle
``workflow.py``        Ablauf: Suche, Schwarm, Evolution, föderiertes Lernen, Kreuzvalidierung
``trust.py``           Test, Basis, Kalibrierung, Unsicherheit, Erklärungen, Fairness, Robustheit, Diagnose
``usage.py``           Vorhersagen, Generieren, Fragen beantworten
``analysis.py``        Aufbau, Speicher, Ratgeber, Kompatibilität, Probelauf
``storage.py``         Speichern, Laden, Export, Modellkarte, Bereitstellung
``config.py``          ``ProjectConfig`` (die vollständige Konfiguration)
=====================  ==========================================================================================

Von außen ändert sich nichts: ``from ki_baukasten import Project, ProjectConfig`` und alle Methoden bleiben gleich.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch import nn

from .analysis.goals import GoalsConfig
from .core import ConfigError
from .core.offline import apply_runtime
from .project_parts.analysis import AnalysisMixin
from .project_parts.build import BuildMixin
from .project_parts.config import ProjectConfig, _preload_plugins  # noqa: F401  (Re-Export)
from .project_parts.data import DataMixin
from .project_parts.settings import SettingsMixin
from .project_parts.storage import StorageMixin
from .project_parts.targets import TargetsMixin
from .project_parts.training import TrainingMixin
from .project_parts.trust import TrustMixin
from .project_parts.usage import UsageMixin
from .project_parts.workflow import WorkflowMixin
from .tensor import ModuleSurgeon, TensorSurgeon
from .training import Trainer


class Project(SettingsMixin, DataMixin, BuildMixin, TrainingMixin, TargetsMixin, WorkflowMixin, TrustMixin,
              UsageMixin, AnalysisMixin, StorageMixin):
    """Fassade für eine komplette KI (siehe Modul-Dokumentation)."""

    def __init__(self, config: ProjectConfig | dict | None = None):
        if isinstance(config, dict):
            config = ProjectConfig.from_dict(config)
        self.config: ProjectConfig = config or ProjectConfig()
        self.model: nn.Module | None = None
        self.surgeon: TensorSurgeon | None = None
        self.module_surgeon: ModuleSurgeon | None = None
        self.trainer: Trainer | None = None
        self._bundle: Any = None
        self.history: list[dict] = []
        self.last_result: Any = None              # TrainResult des letzten train() (auch nach einem Fehler)
        self.notes: list[str] = []
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._teacher: nn.Module | None = None       # Lehrer für distillation (Project.distill)
        self.last_compression: Any = None
        self._switch_memory: dict[str, Any] = {}     # beim Ausschalten gemerkte eigene Werte (für "an"/"eigen")
        self._loggers: list[Any] = []                # zur Laufzeit eingebundene Logger (add_logger)
        self._technique_memory: dict[str, Any] = {}  # vorherige Werte eingeschalteter Techniken (für disable)
        self.goal_report: Any = None                 # letzte Bewertung der Ziele (goal_check / from_goals)
        self.test_data: Any = None                   # zurückgehaltene Testmenge (training.test_split / data.test)
        self._test_split: tuple | None = None        # (Original-Trainingsdaten, Rest ohne Testmenge)
        self.last_data_report: Any = None            # letzte Datenprüfung (data_check)
        self.last_test: dict[str, float] = {}        # letzte Ergebnisse für die Modellkarte
        self.last_calibration: dict[str, Any] = {}
        self.last_fairness: Any = None
        self.last_robustness: Any = None
        self.last_baseline: dict[str, float] = {}
        self.last_export: Any = None                 # Bericht des letzten Exports (was entfernt/eingerechnet wurde)
        self.last_assessment: Any = None             # letzte Bewertung (Project.assess, evaluation.*)
        self._execution: Any = None                  # vorbereitete Umsetzung für Vorhersagen (execution.*)
        self._artifacts: dict[str, Any] | None = None  # gespeicherte Vorverarbeitung (Project.load)
        apply_runtime(self.config.runtime)              # Offline-Modus, Umgebungsvariablen, Netzwerksperre
        self._event_sink: str | None = None             # Pfad der angehängten Ereignis-Datei (runtime.events_file)
        self._attach_events()
        self._built_from: str | None = None          # Aufbau-Einstellungen, aus denen self.model gebaut wurde
        self._reference: dict | None = None          # Ausgangsvorlage (Wirkungsprüfung meldet nur eigene Änderungen)
        self._auto_done: dict[str, Any] = {}         # von auto_lr/auto_batch_size gesetzte Werte (Nutzer gewinnt)

    # ================================================================ Erzeugen
    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> "Project":
        """Projekt aus einer Vorlage; ``overrides`` als Pfade, z. B. ``**{"model.d_model": 256}``."""
        from .presets import get_preset

        p = cls(get_preset(name))
        p._reference = p.config.to_dict()
        if overrides:
            p.config.update(overrides)
        return p

    @classmethod
    def from_tensors(cls, inputs: Any, targets: Any = None, *, task: str = "auto", preset: str | None = None,
                     val: Any = None, test: Any = None, val_split: float = 0.2, seed: int = 0,
                     **overrides: Any) -> "Project":
        """**Projekt aus Daten im Speicher** (Tensoren, NumPy-Arrays, Listen): Datenart und Aufgabe aus den Formen,
        passende Vorlage (oder ``preset``), Modellgrößen (``input_dim``, ``output_dim``, ``vocab_size`` …) aus den
        Daten – ohne eigenen Datensatz und ohne Dateien. Siehe ``data.tensors`` und ``projekt.use_data``.

        Beispiel: ``Project.from_tensors(x, y)`` (x: ``[N, F]`` Kommazahlen, y: ``[N]`` Klassen) → MLP-Klassifikator."""
        from .data.tensors import infer_info, preset_for

        if preset is None:
            preset = preset_for(infer_info(inputs, targets, task))
        p = cls.from_preset(preset, **overrides)
        p.use_data(inputs, targets, val=val, test=test, task=task, val_split=val_split, seed=seed)
        return p

    @classmethod
    def auto(cls, source: str | Path, target: str | None = None, description: str = "", train: bool = True,
             steps: int | None = None, improve: int = 0, **overrides: Any) -> "Project":
        """**Ein Aufruf von den Daten zur fertigen KI**: erkennt die Datenart, wählt die passende Vorlage,
        schaltet alle empfohlenen Anforderungen ein (Testmenge, Kalibrierung …), trainiert, testet und vergleicht
        mit einer Basis. Alles bleibt danach einzeln änderbar.

        ``source``: CSV/TSV (Tabelle oder Texte mit Labels), Bildordner (``ordner/<klasse>/*.png``), Audio-Ordner
        (``ordner/<klasse>/*.wav``), JSONL mit ``prompt``/``response`` (Assistent), ``.txt`` (Sprachmodell) oder
        ``.pt`` (Tensoren). ``target``: Zielspalte bei Tabellen. ``improve``: so viele Runden
        *Diagnose → Maßnahmen → neu trainieren* anhängen (``Project.improve``) – behalten wird nur, was die
        Validierung verbessert; erst danach wird einmal getestet.
        """
        preset, data = detect_data(Path(source), target)
        p = cls.from_preset(preset)
        p.config.set("data", data)
        if description:
            p.config.set("goals.description", description)
        wishes = dict(overrides)
        if steps is not None:
            wishes["training.max_steps"] = steps
        p.config.update(wishes)                           # vorher: die Automatik berücksichtigt die Wünsche …
        p.apply_perfection("empfohlen")
        for key in ("checkpoints", "log_datei"):          # schreiben Dateien – bei Bedarf selbst einschalten
            if key in {r.technique.key for r in p.techniques(status="an")}:
                p.disable(key)
        p.config.update(wishes)                           # … und nachher: ausdrückliche Wünsche gewinnen immer
        if p._verbose():
            print(f"  Project.auto: Vorlage '{preset}', Daten '{data['name']}'")
        if train:
            p.train()
            if improve:
                p.improve(improve)
            if p.test_data is not None:
                p.test()
            if p.config.training.paradigm.name == "supervised":
                try:
                    p.baseline()
                except ConfigError:
                    pass
        return p

    @classmethod
    def from_goals(cls, goals: Any = None, choice: int = 0, apply_techniques: bool = True,
                   **goal_fields: Any) -> "Project":
        """Neue KI aus **Zielen**: Aufgabe, Prioritäten, Daten, Zielgerät … → beste Vorlage + passende Techniken.

        Beispiel::

            p = Project.from_goals(task="text_klassifizieren", priorities=["geschwindigkeit", "datenschutz"],
                                   data_size="klein", target="smartphone",
                                   description="Spam-Erkennung direkt auf dem Handy")
            print(p.goal_report)          # Empfehlungen, Abratungen, Techniken, Hinweise

        Args:
            choice: Index der Empfehlung (0 = beste).
            apply_techniques: empfohlene Techniken direkt einschalten.
        """
        from .analysis.goals import evaluate_goals, interpret

        data = goals.to_dict() if isinstance(goals, GoalsConfig) else dict(goals or {})
        data.update(goal_fields)
        g = interpret(GoalsConfig.from_dict(data))
        report = evaluate_goals(g)
        if not report.recommended:
            raise ConfigError(f"Keine passende Vorlage für die Aufgabe '{g.task}' – Aufgabe/Beschreibung genauer "
                              f"angeben. Aufgaben: {', '.join(t for t in GoalsConfig().params()['task'].choices)}.")
        pick = report.recommended[min(choice, len(report.recommended) - 1)].preset
        p = cls.from_preset(pick)
        g.use_description = False         # erkannte Angaben sind übernommen; spätere Änderungen gelten wörtlich
        p.config.goals = g
        if g.target:
            d = p.config.deployment
            d.main_target = g.target
            if g.target not in d.targets:
                d.targets = list(d.targets) + [g.target]
        from .analysis.goals import HEAVY

        enabled = []
        if apply_techniques:
            for key, _why in report.techniques:
                if key in HEAVY:
                    continue                  # aufwendige Techniken nur auf ausdrücklichen Wunsch
                try:
                    if p.technique(key, "an"):
                        enabled.append(key)
                except ConfigError:
                    pass                      # passt nicht zu dieser Vorlage
        p._undo.clear()
        p.goal_report = report
        p._note(f"Vorlage '{pick}' nach Zielen gewählt" + (f"; Techniken eingeschaltet: {', '.join(enabled)}"
                                                          if enabled else ""))
        return p

    def set_goals(self, **changes: Any) -> Any:
        """Ziele ändern (z. B. ``set_goals(target="raspberry_pi", priorities=[...])``) und neu bewerten."""
        self._snapshot()
        try:
            self.config.goals.update(changes)
        except Exception:
            self._undo.pop()
            raise
        return self.goal_check()

    def goal_check(self, top: int = 4) -> Any:
        """Bewertet das aktuelle Projekt gegen seine Ziele: passt das Modell, was ist besser, welche Techniken?"""
        from .analysis.goals import evaluate_goals

        self.goal_report = evaluate_goals(self.config.goals, top, project=self)
        return self.goal_report

    def apply_goal_techniques(self, include_heavy: bool = False) -> list[str]:
        """Zu den Zielen passende Techniken einschalten (aufwendige wie DP-SGD/föderiert nur mit include_heavy)."""
        from .analysis.goals import HEAVY

        report = self.goal_check()
        done = []
        for key, _why in report.techniques:
            if key in HEAVY and not include_heavy:
                continue
            try:
                if self.technique(key, "an"):
                    done.append(key)
            except ConfigError:
                pass
        return done

    @classmethod
    def import_model(cls, path: str | Path, format: str = "auto", data: Any = "none", name: str | None = None,
                     **model_args: Any) -> "Project":
        """Fremdes Modell importieren (torch.export, TorchScript, state_dict, safetensors, Hugging Face).

        Danach funktionieren alle Werkzeuge: ``architecture()``, Regeln, LoRA, ``compress()``, ``train()``
        (mit passenden Daten), ``distill()`` und ``export()``. Beispiel::

            p = Project.import_model("modell.pt2", input_shape=[1, 32])
            p.set("tensor_rules", [{"target": "lm_head", "op": "freeze"}])
            p.export("modell_neu", "export")
        """
        cfg = ProjectConfig.from_dict({
            "name": name or Path(str(path)).stem or "import",
            "model": {"name": "extern", "args": {"path": str(path), "format": format, **model_args}},
            "data": data, "auto_fit_dims": False,
        })
        p = cls(cfg)
        p.build()
        return p

    @classmethod
    def from_file(cls, path: str | Path) -> "Project":
        """Projekt aus JSON/YAML-Datei (ältere Dateien werden kontrolliert migriert; Hinweise in ``notes``)."""
        config = ProjectConfig.load(path)
        project = cls(config)
        project.notes.extend(getattr(config, "_load_notes", []))
        return project

    # ================================================================ Training


_IMG = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")


def detect_data(path: Path, target: str | None = None) -> tuple[str, dict[str, Any]]:
    """Datenart einer Datei/eines Ordners erkennen → (Vorlage, Daten-Einstellungen)."""
    import csv as _csv

    if not path.exists():
        raise ConfigError(f"'{path}' nicht gefunden.")
    if path.is_dir():
        subdirs = [d for d in path.iterdir() if d.is_dir()]
        names = {d.name.lower() for d in subdirs}
        if {"bilder", "masken"} <= names or {"images", "masks"} <= names:
            img = "bilder" if "bilder" in names else "images"
            return "segmentierung_unet", {"name": "segmentation", "images": str(path / img),
                                          "masks": str(path / ("masken" if img == "bilder" else "masks"))}
        files = [f for d in subdirs for f in d.iterdir() if f.is_file()]
        if any(f.suffix.lower() == ".wav" for f in files):
            return "audio_klassifikation", {"name": "audio", "path": str(path)}
        if any(f.suffix.lower() in _IMG for f in files):
            return "bildklassifikation_cnn", {"name": "image_folder", "path": str(path)}
        raise ConfigError(f"Ordner '{path}': erwartet ordner/<klasse>/*.png|*.wav oder bilder/ + masken/.")
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".json"):
        return "sprachmodell_sft", {"name": "instructions", "path": str(path)}
    if suffix == ".txt":
        return "sprachmodell_mini", {"name": "text", "path": str(path)}
    if suffix == ".pt":
        return "tabellen_klassifikation", {"name": "tensor_file", "path": str(path)}
    if suffix in (".csv", ".tsv"):
        with open(path, newline="", encoding="utf-8") as f:
            first = f.readline()
            f.seek(0)
            delim = "\t" if suffix == ".tsv" else (";" if first.count(";") > first.count(",") else ",")  # Excel (DE)
            reader = _csv.reader(f, delimiter=delim)
            header = next(reader)
            rows = [r for _, r in zip(range(200), reader)]
        target = target or header[-1]
        if target not in header:
            raise ConfigError(f"Zielspalte '{target}' nicht in {header}.")
        ti = header.index(target)
        others = [i for i in range(len(header)) if i != ti]
        long_text = [i for i in others if rows and sum(len(r[i]) for r in rows if i < len(r)) / len(rows) > 25
                     and sum(" " in r[i] for r in rows if i < len(r)) > len(rows) / 2]
        if len(others) == 1 and long_text:
            return "text_klassifikation", {"name": "text_classification", "path": str(path),
                                           "text_column": header[long_text[0]], "label_column": target}
        values = [r[ti] for r in rows if ti < len(r) and r[ti].strip()]

        def number(v: str) -> bool:
            try:
                float(v.replace(",", "."))
                return True
            except ValueError:
                return False
        numeric = values and all(number(v) for v in values)
        regression = numeric and len(set(values)) > max(10, len(values) // 5)
        data = {"name": "csv", "path": str(path), "target": target, "delimiter": delim,
                "task": "regression" if regression else "classification"}   # gleiche Wahl wie die Vorlage
        if long_text:
            data["drop_columns"] = [header[i] for i in long_text]
        return ("tabellen_regression" if regression else "tabellen_klassifikation"), data
    raise ConfigError(f"Unbekannte Datenart '{suffix}' – CSV/TSV, Bild-/Audio-Ordner, JSONL, TXT oder PT.")




def components_overview(max_level: str | None = None) -> str:
    """Übersicht aller Registries mit Einträgen (für CLI/Doku)."""
    from .core import all_registries

    return "\n\n".join(reg.describe(max_level) for reg in all_registries().values())

