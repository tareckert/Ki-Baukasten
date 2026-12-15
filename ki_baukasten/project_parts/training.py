"""
ki_baukasten.project_parts.training
===================================

**Training** – Ereignisse, Experimente, Daten-Fingerabdruck und Training.

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, TrainingMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from ..core import ConfigError
from ..training import Trainer

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


class TrainingMixin:
    """Training: Ereignisse, Experimente, Daten-Fingerabdruck und Training (wird in ``Project`` eingemischt)."""

    # ================================================================ Ereignisse, Experimente, Daten-Fingerabdruck
    @property
    def events(self) -> Any:
        """Ereignisbus des Prozesses (``core.events``): ``projekt.events.subscribe("training.*", funktion)``."""
        from ..core.events import events

        return events

    def _attach_events(self) -> None:
        path = self.config.runtime.events_file
        if path and path != self._event_sink:
            from ..core.events import events

            events.attach_file(path)
            self._event_sink = path

    def experiments(self, path: str | Path | None = None) -> Any:
        """Experiment-Datenbank (SQLite): ``projekt.experiments().runs()``, ``.best("val_loss")``, ``.compare(läufe)``.
        Standard-Ablage: ``<output_dir>/experimente.db`` – dieselbe Datei, in die das Logger-Ziel ``sqlite`` schreibt."""
        from ..workflow.experiments import ExperimentStore

        return ExperimentStore(path or Path(self.config.output_dir) / "experimente.db")

    def data_fingerprint(self) -> str:
        """Kurzer Hash der Daten (Form, Typ, Inhalt) – damit ein Lauf, ein Experiment oder ein Zwischenstand sagen
        kann, mit welchen Daten er entstand. Wird je Datensatz einmal berechnet."""
        from ..data.fingerprint import data_fingerprint

        bundle = self.data()
        cached = getattr(bundle, "_ki_fingerprint", None)
        if cached is None:
            cached = data_fingerprint({"train": bundle.train, "val": bundle.val, "test": getattr(bundle, "test", None)})
            try:
                bundle._ki_fingerprint = cached
            except AttributeError:
                pass
        return cached

    @staticmethod
    def _given_info(train_data: Any) -> dict | None:
        """Infos (``input_dim``, ``output_dim``, ``vocab_size`` …) direkt übergebener Tensoren – damit
        ``auto_fit_dims`` auch bei ``train(train_data=…)`` greift. ``None``: keine Tensoren (Datensatz-Objekt o. Ä.)."""
        if not isinstance(train_data, dict) or "inputs" not in train_data:
            return None
        import torch

        from ..data.tensors import infer_info

        x = train_data["inputs"]
        if not isinstance(x, torch.Tensor):
            return None
        info = infer_info(x, train_data.get("targets"))
        return {k: v for k, v in info.items() if k not in ("kind", "shapes")} or None

    def _preflight(self, data_given: bool = False) -> None:
        """Deklarierte Unverträglichkeiten prüfen (``core.rules``): Fehler → ``IncompatibleSettingsError`` mit Code und
        Einstellung, *bevor* Modell oder Trainer gebaut werden; Warnungen landen in den Hinweisen. Mit direkt
        übergebenen Daten gelten die Regeln zur Datenart nicht (``data`` beschreibt dann nicht die echten Daten)."""
        from ..core.rules import raise_for_rules

        for item in raise_for_rules(self.config, has_data=data_given or self._bundle is not None,
                                    data_known=not data_given):
            if f"⚠ {item}" not in self.notes:          # Trainingsarten prüfen je Teillauf – jeden Hinweis nur einmal
                self._note(f"⚠ {item}")

    def train(self, train_data: Any = None, val_data: Any = None, hold_out_test: bool = True,
              keep_trainer: bool = False, unlabeled_data: Any = None) -> Any:
        """Trainiert (baut vorher, falls nötig). Ohne Daten wird der konfigurierte Datensatz genutzt.

        Der Ablauf folgt der **Trainingsart** ``training.procedure`` (``standard`` · ``selbstoptimierend`` ·
        ``mehrfach`` · ``fortschreitend`` · ``feinabstimmung`` · ``halbueberwacht`` · ``foederiert`` ·
        ``destillation``, siehe ``training.procedures``); was sie getan hat, steht in ``ergebnis.procedure``.
        ``unlabeled_data``: unbeschriftete Eingaben für ``halbueberwacht``.

        Rückgabe: ``TrainResult`` – die Liste der Protokollzeilen wie bisher, dazu ``stopped_by`` (Abbruchgrund),
        ``best``/``best_step``, ``steps``, ``seconds``, ``params``, ``macs_per_sample``, ``curve`` … (siehe
        ``training.result``); dasselbe Objekt steht danach in ``projekt.last_result`` (auch nach einem Fehler).

        ``hold_out_test=False``: keine Testmenge abteilen (z. B. wenn ``train_data`` schon ohne sie ist).

        ``keep_trainer=True``: den **vorhandenen Trainer weiterverwenden** (Optimierer-Zustände, EMA, Schrittzähler,
        Callbacks bleiben) und weitere ``training.epochs`` Epochen mit neuem Zeitplan trainieren – ideal in Notebooks
        und Suchen. Standard ist ein frischer Trainer je Aufruf (reproduzierbar, ohne versteckten Zustand). Ein
        fortgesetzter Trainer läuft immer als einzelner Lauf weiter (die Trainingsart gilt für frische Läufe).
        """
        if keep_trainer and self.trainer is not None and self.model is not None:
            return self._train_once(train_data, val_data, hold_out_test, keep_trainer=True)
        name = self.config.training.procedure.name
        if name == "standard":
            if unlabeled_data is not None:
                self._note("unlabeled_data wird nur von der Trainingsart 'halbueberwacht' genutzt – hier ignoriert.")
            return self._train_once(train_data, val_data, hold_out_test)
        from ..training.procedures import build_procedure

        self._preflight(data_given=train_data is not None)   # z. B. KB-310 Feinabstimmung ohne Quelle – vor allem anderen
        if self._verbose():
            print(f"▶ Trainingsart '{name}'")
        result = build_procedure(self.config.training).run(self, train_data, val_data, hold_out_test,
                                                           unlabeled_data=unlabeled_data)
        if result is not None:
            self.last_result = result
        return result

    def _train_once(self, train_data: Any = None, val_data: Any = None, hold_out_test: bool = True,
                    keep_trainer: bool = False) -> Any:
        """Ein einzelner Trainingslauf (Baustein der Trainingsarten, siehe ``train``)."""
        import time

        started = time.time()
        self._rebuild_if_changed()
        self._preflight(data_given=train_data is not None)   # Unverträglichkeiten melden, bevor gebaut wird
        fresh = self.model is None or self.trainer is None
        if self.model is None:
            self.build(data_info=self._given_info(train_data))
        t = self.config.training
        if fresh and train_data is None and t.paradigm.name != "reinforcement":
            if t.auto_batch_size and self._auto_due("batch", t.batch_size):
                self._auto_batch_size()
                self._auto_done["batch"] = self.config.training.batch_size
            lr_now = getattr(self.config.training.optimizer.args, "lr", None)
            if t.auto_lr and self._auto_due("lr", lr_now):
                result = self.find_lr()
                if result.suggestion is not None:
                    self.config.set("training.optimizer.lr", float(f"{result.suggestion:.3g}"))
                    self._note(f"auto_lr: Lernrate {self.config.training.optimizer.args.lr:.3g} (LR-Finder)")
                self._auto_done["lr"] = getattr(self.config.training.optimizer.args, "lr", None)
            self._auto_done["sig"] = self._structure_signature()
        info: dict = {}
        if train_data is None and self.config.training.paradigm.name != "reinforcement":
            bundle = self.data()
            train_data = bundle.train
            info = bundle.info or {}
            val_data = val_data if val_data is not None else bundle.val
            if bundle.test is not None:
                self.test_data = bundle.test
            if self.config.data.name == "anomaly":
                val_data = None  # Anomalie-Testmenge hat Labels → separat mit anomaly_report() auswerten
        if hold_out_test:
            train_data = self._hold_out_test(train_data)
        self._fit_warning()
        for item in self.inactive_settings():          # geändert, aber wirkungslos → nie stillschweigend
            self._note(f"⚠ {item}")
        reuse = keep_trainer and not fresh and self.trainer is not None
        self._attach_events()
        run_config = self.config.to_dict()
        if self.config.data.name != "none" and self.config.training.paradigm.name != "reinforcement":
            try:
                run_config["_fingerprint"] = self.data_fingerprint()        # welche Daten gehören zu diesem Lauf?
            except Exception:  # noqa: BLE001 - ein Fingerabdruck ist nie wichtiger als das Training
                pass
        if not reuse:
            self.trainer = Trainer(self.model, self.config.training, self.config.memory, self.surgeon,
                                   teacher=self._teacher, log_backends=self._loggers, run_name=self.config.name,
                                   run_config=run_config)
            from ..training.metrics import target_inverse

            self.trainer.target_inverse = target_inverse(info.get("target_transform"))
            self.model = self.trainer.module
        self.events.publish("training.start", projekt=self.config.name, modell=self.config.model.name,
                            paradigma=self.config.training.paradigm.name, fortgesetzt=reuse)
        from ..training.result import build_result

        try:
            self.history = self.trainer.fit(train_data, val_data, extend=reuse)
        except Exception as exc:
            # Auch ein gescheiterter Lauf hinterlässt ein Ergebnis (Abbruchgrund, Schritte, Zeit) – für Suchen und
            # Meta-Lerner; die Ausnahme selbst geht unverändert weiter.
            partial = build_result(self.trainer, list(getattr(self.trainer, "history", None) or []),
                                   time.time() - started, fingerprint=run_config.get("_fingerprint"), error=exc)
            self.last_result = partial
            try:
                exc.result = partial
            except Exception:  # noqa: BLE001 - manche Ausnahmen erlauben keine Attribute
                pass
            raise
        result = build_result(self.trainer, self.history, time.time() - started, train_data=train_data,
                              fingerprint=run_config.get("_fingerprint"))
        self.last_result = result
        self.events.publish("training.ende", projekt=self.config.name, schritte=self.trainer.global_step,
                            werte={k: v for k, v in (self.history[-1] if self.history else {}).items()
                                   if isinstance(v, (int, float)) and not isinstance(v, bool)})
        if self.config.inference.auto_calibrate and self.trainer.val_data is not None:
            try:
                self.calibrate()
            except ConfigError as exc:
                self._note(f"Kalibrierung übersprungen: {exc}")
        d = self.config.deployment
        if self._verbose() and d.show_after_training:
            try:
                print()
                print(self.deployment_overview())
                if d.main_target:
                    print()
                    print(self.recommend_for(d.main_target))
            except Exception as exc:  # noqa: BLE001 - Übersicht darf das Training nie scheitern lassen
                print(f"  (Reduktions-Übersicht nicht verfügbar: {exc})")
        return result

    def _hold_out_test(self, train_data: Any) -> Any:
        """``training.test_split > 0``: einen Teil der Trainingsdaten als Testmenge zurückhalten (einmalig)."""
        t = self.config.training
        if t.test_split <= 0 or train_data is None or isinstance(train_data, torch.utils.data.DataLoader):
            return train_data
        cached = self._test_split
        if cached is not None and cached[0] is train_data:
            return cached[1]                      # gleiche Daten → gleiche Testmenge (kein Leck beim Neutrainieren)
        if cached is None and self.test_data is not None:
            return train_data                     # eigene Testmenge des Datensatzes (data.test)
        from ..training.data_utils import as_dataset, split_dataset

        rest, test = split_dataset(as_dataset(train_data), t.test_split, t.seed, t.validation_strategy)
        if test is None:
            return train_data
        self.test_data = test
        self._test_split = (train_data, rest)
        self._note(f"Testmenge: {len(test)} Beispiele zurückgehalten – erst am Ende mit Project.test() auswerten.")
        return rest

    def test(self, data: Any = None) -> dict[str, float]:
        """Endgültige Bewertung auf Daten, die das Training **nie** gesehen hat (Präfix ``test_``).

        Ohne ``data``: die mit ``training.test_split`` zurückgehaltene Testmenge bzw. ``data.test`` des Datensatzes.
        Validierungswerte sind durch Early Stopping/Suche leicht geschönt – der Test zeigt die echte Qualität.
        """
        trainer = self._eval_trainer()
        data = data if data is not None else self.test_data
        if data is None:
            raise ConfigError("Keine Testmenge vorhanden – training.test_split > 0 setzen (z. B. "
                              "project.turn_on('training.test_split')) und neu trainieren, oder Daten übergeben.",
                              "training.test_split")
        result = trainer.evaluate(data, prefix="test_")
        if self._verbose("eval"):
            print("  Test: " + "  ".join(f"{k}={v:.4g}" for k, v in result.items()))
        self.last_test = dict(result)
        return result

    def _fit_warning(self) -> None:
        """Mit gesetztem ``memory.memory_budget_gb``: vor dem Training prüfen und Notfall-Optionen nennen."""
        if not (self.config.memory.memory_budget_gb and self._verbose("warnung")):
            return
        try:
            report = self.memory_report()
            if report.fits() is False:
                from ..analysis.fallback import options_text

                budget = self.config.memory.memory_budget_gb * 1024
                opts = [o for o in self.fallback_options(budget_mb=budget, training=True) if o.fits][:3]
                print(f"  ⚠ Training passt voraussichtlich nicht ins Budget ({report.total_bytes / 2**20:.0f} MB > "
                      f"{budget:.0f} MB).")
                if opts:
                    print("  " + options_text(opts, budget).replace("\n", "\n  "))
        except Exception:  # noqa: BLE001 - Prüfung darf das Training nie verhindern
            pass
