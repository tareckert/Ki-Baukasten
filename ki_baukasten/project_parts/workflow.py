"""
ki_baukasten.project_parts.workflow
===================================

**Ablauf (Suche, Schwarm, Evolution …)** – Ablauf, Suche, Schwarm, Evolution, föderiertes Lernen, Kreuzvalidierung.

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, WorkflowMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from ..core import ConfigError
from ..memory import MemoryConfig
from ..training import Trainer
from ._common import _RESULTS

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


class WorkflowMixin:
    """Ablauf (Suche, Schwarm, Evolution …): Ablauf, Suche, Schwarm, Evolution, föderiertes Lernen, Kreuzvalidierung (wird in ``Project`` eingemischt)."""

    # ================================================================ Ablauf (Suche, Schwarm, Evolution …)
    def tune(self, method: str | None = None, space: dict | None = None, trials: int | None = None,
             steps_per_trial: int | None = None, **settings: Any) -> Any:
        """Automatische Suche (``random`` | ``grid`` | ``evolution`` | ``pso`` | ``pbt``) – Einstellungen aus
        ``workflow.search``, hier überschreibbar. Übernimmt das Beste (``apply_best``)."""
        from ..workflow import run_search

        s = self.config.workflow.search.copy()
        for key, value in (("method", method), ("space", space), ("trials", trials),
                           ("steps_per_trial", steps_per_trial), *settings.items()):
            if value is not None:
                s.set(key, value)
        return run_search(self, s)

    def search_space(self, level: str = "basic", *, groups: Any = None, include: Any = None, exclude: Any = (),
                     components: bool = False, max_dims: int | None = None, **factors: Any) -> dict[str, Any]:
        """Suchraum **automatisch aus den Einstellungs-Beschreibungen** (Typ, Bereich, Auswahl, Stufe, Such-Hinweis
        ``search=``, Wirk-Bedingung ``active_if=``) – siehe ``workflow.space``. Ergebnis wie
        ``workflow.search.space``: ansehen, anpassen, an ``tune(space=…)`` geben.

        ``level``: basic · advanced · expert · experimental (auch deutsch: „fortgeschritten“ …); ``groups``:
        ``["struktur", "training"]``; ``include``/``exclude``: Pfad-Präfixe oder Muster (``**.dropout``);
        ``components=True`` tauscht auch Bausteine (Aktivierung, Normalisierung, Optimierer …). ``factors``:
        ``range_factor``, ``unit_factor``, ``int_factor``, ``max_choices`` – ohne Angabe gelten die Einstellungen
        ``workflow.search.space_*`` (ebenso für ``include``, ``exclude`` und ``max_dims``)."""
        from ..workflow.search import space_options
        from ..workflow.space import auto_space, groups_to_include

        options = space_options(self.config.workflow.search)
        unknown = set(factors) - {"range_factor", "unit_factor", "int_factor", "max_choices", "validate"}
        if unknown:
            raise TypeError(f"search_space: unbekannte Angabe(n) {sorted(unknown)} – möglich: range_factor, "
                            "unit_factor, int_factor, max_choices, validate.")
        if include:
            options["include"] = tuple(include)
        elif groups:
            options["include"] = groups_to_include(groups)
        options["exclude"] = tuple(options["exclude"]) + tuple(exclude)
        if max_dims is not None:
            options["max_dims"] = max_dims
        options.update(factors)
        return auto_space(self, level=level, components=components, **options)

    def federated_train(self, **settings: Any) -> list[dict]:
        """Föderiertes Lernen (FedAvg/FedProx) mit simulierten Teilnehmern (``workflow.federated``)."""
        from ..workflow import federated_training

        f = self.config.workflow.federated.copy()
        for key, value in settings.items():
            f.set(key, value)
        return federated_training(self, f)

    def morph_from(self, parent: Any, deeper: str = "copy") -> Any:
        """**Gewichte vom Eltern-Modell erben** – auch wenn dieses Modell breiter, schmaler oder tiefer ist
        (Netzwerk-Morphismus, ``tensor.morph``): gleiche Tensoren werden kopiert, breitere Schichten
        funktionserhaltend erweitert (neue Neuronen mit ausgehenden Gewichten 0), schmalere übernehmen die vorderen
        Neuronen, neue Schichten die Gewichte der nächstliegenden vorhandenen (``deeper="copy"``) oder frische
        Startwerte (``"init"``). ``parent``: Projekt, Modell, ``state_dict`` oder gespeichertes Projekt.

        Damit setzen Mutationen in Evolution und Suche beim trainierten Elternteil an, statt von vorn zu lernen.
        Rückgabe: ``MorphReport`` (was kopiert, angepasst, neu ist)."""
        from ..tensor.morph import morph_state, state_of

        model = self._ensure_model()
        report = morph_state(model, state_of(parent), deeper=deeper)
        self.trainer = None                         # frischer Trainer für die geerbten Gewichte
        self._note(str(report))
        return report

    def merge_with(self, others: list[Any], method: str = "linear", base: Any = None, **options: Any) -> "Project":
        """Führt die Gewichte weiterer Modelle (Projekte, Ordner, Gewichtsdateien) in **dieses** Modell ein.

        ``method``: linear · task_arithmetic · ties · dare · slerp (siehe ``tensor.merge``); ``base`` = Ausgangsmodell
        der feingetunten Modelle (nötig für task_arithmetic/ties/dare). Mit ``slerp`` und ohne ``base`` wird dieses
        Modell mit dem ersten aus ``others`` verbunden."""
        from ..tensor.merge import load_project_state, merge_states

        mine = {k: v.detach().clone() for k, v in self._ensure_model().state_dict().items()}
        models = [load_project_state(o) for o in others]
        if method == "slerp" and base is None:
            merged = merge_states("slerp", [mine, models[0]], None, **options)
        else:
            merged = merge_states(method, [mine, *models] if method in ("linear",) or base is None else models,
                                  load_project_state(base) if base is not None else None, **options)
        self._ensure_model().load_state_dict(merged)
        self._note(f"Modelle zusammengeführt ({method}, {len(others) + 1} Modelle).")
        return self

    def upcycle(self, num_experts: int = 4, top_k: int = 2, layers: str = "*", **options: Any) -> dict[str, Any]:
        """Wandelt Feed-Forward-Schichten dieses Transformers in Mixture-of-Experts um (Sparse Upcycling): das neue
        Modell berechnet anfangs dasselbe wie das alte und wird durch Weitertraining spezialisiert."""
        from ..tensor.upcycle import upcycle_to_moe

        info = upcycle_to_moe(self, num_experts, top_k, layers, **options)
        self._note(f"Upcycling: Schichten {info['schichten']} → {num_experts} Experten "
                   f"({info['parameter_vorher']:,} → {info['parameter_nachher']:,} Parameter).")
        return info

    def model_soup(self, runs: int | None = None, mode: str | None = None) -> dict[str, Any]:
        """Model Soup: mehrere Läufe vom selben Startpunkt trainieren und die Gewichte mitteln."""
        from ..workflow import model_soup

        w = self.config.workflow
        return model_soup(self, runs or max(2, w.soup_runs), mode or w.soup_mode)

    def run(self) -> dict[str, Any]:
        """Führt den ganzen **Ablauf** aus (``workflow``): Datenprüfung → Suche → Training (normal / föderiert /
        Model Soup) → Test → Kalibrierung → Robustheit/Fairness → Kreuzvalidierung → Kompression → Export →
        Speichern. Jede Stufe ist einzeln schaltbar.

        Mit ``workflow.journal`` wird mitprotokolliert: nach einem Abbruch rechnet ein erneuter Aufruf nur den Rest
        (das trainierte Modell kommt aus einem Zwischenstand), solange die Konfiguration unverändert ist."""
        import time as _time

        from ..workflow.journal import StageJournal, config_hash

        w = self.config.workflow
        self._attach_events()
        journal = StageJournal(w.journal, w.resume, config_hash(self.config.to_dict())) if w.journal else None
        report: dict[str, Any] = {}
        resumed: list[str] = []
        supervised = self.config.training.paradigm.name != "reinforcement" and self.config.data.name != "none"

        def stage(name: str, fn: Any) -> Any:
            self.events.publish("ablauf.stufe", stufe=name, status="start")
            t0 = _time.time()
            out = fn()
            self.events.publish("ablauf.stufe", stufe=name, status="fertig", sekunden=round(_time.time() - t0, 3))
            return out

        if w.check_data and supervised:
            report["datenpruefung"] = stage("datenpruefung", self.data_check)
            if self._verbose():
                print(report["datenpruefung"])
            if w.apply_data_fixes and not report["datenpruefung"].ok:
                report["datenkorrekturen"] = self.apply_data_fixes()

        # ---- Modell: Suche + Training (der teure Teil) – mit Zwischenstand, wenn ein Journal geführt wird
        stand = Path(str(w.journal) + ".stand") if w.journal else None
        if journal is not None and journal.has("modell") and stand is not None and (stand / "projekt.json").exists():
            self._restore_stand(stand)
            resumed.append("modell")
            report["modell"] = "aus Zwischenstand wiederaufgenommen"
            if self._verbose():
                print(f"↻ Ablauf: Suche und Training aus dem Zwischenstand '{stand}' übernommen (workflow.journal)")
        else:
            t0 = _time.time()
            if w.search.method != "none":
                report["suche"] = stage("suche", self.tune)
            if w.federated.enabled:
                report["foederiert"] = stage("foederiert", self.federated_train)
            elif w.soup_runs > 1:
                report["model_soup"] = stage("model_soup", self.model_soup)
            elif self.config.workflow.search.method != "pbt":       # PBT hat bereits trainiert
                report["training"] = stage("training", self.train)
            if journal is not None and self.model is not None:
                self.save(stand)
                journal.record("modell", _time.time() - t0, checkpoint=str(stand))
        if w.run_test and self.test_data is not None and self.model is not None:
            report["test"] = self.test()
        if w.compare_baseline and supervised and self.model is not None \
                and self.config.training.paradigm.name == "supervised":
            try:
                report["basis"] = self.baseline()
            except ConfigError as exc:
                self._note(f"Basis-Vergleich übersprungen: {exc}")
        if self.config.inference.auto_calibrate and self.last_calibration:
            report["kalibrierung"] = self.last_calibration
        if w.robustness_check and supervised and self.model is not None:
            try:
                report["robustheit"] = self.robustness_report()
            except ConfigError as exc:
                self._note(f"Robustheitsprüfung übersprungen: {exc}")
        if w.fairness_column and self.model is not None:
            report["fairness"] = self.fairness_report(w.fairness_column)
        if w.assess and supervised and (self.model is not None or self.config.evaluation.method in (
                "kreuzvalidierung", "stratifiziert", "wiederholt", "gruppen", "zeitreihe")):
            report["bewertung"] = stage("bewertung", self.assess)
        if w.cross_validation >= 2:
            if journal is not None and journal.has("kreuzvalidierung") and journal.result("kreuzvalidierung") is not None:
                report["kreuzvalidierung"] = journal.result("kreuzvalidierung")
                resumed.append("kreuzvalidierung")
            else:
                t0 = _time.time()
                report["kreuzvalidierung"] = stage("kreuzvalidierung", lambda: self.cross_validate(w.cross_validation))
                if journal is not None:
                    journal.record("kreuzvalidierung", _time.time() - t0, result=report["kreuzvalidierung"])
        if w.compress_after_training:
            steps = list(self.config.compression.steps)
            if not steps:
                target = self.config.deployment.main_target or "smartphone"
                steps = [dict(s) for s in self.recommend_for(target).steps if s["name"] != "heal"]
            if steps:
                report["kompression"] = stage("kompression", lambda: self.compress(steps))
        if w.export_format != "none":
            path = w.export_path or str(Path(self.config.output_dir) / self.config.name / "modell")
            report["export"] = stage("export", lambda: self.export(path, w.export_format))
        if w.save_project:
            report["gespeichert"] = self.save()
        if resumed:
            report["wiederaufgenommen"] = resumed
        return report

    def _restore_stand(self, directory: Path) -> None:
        """Modell, Verlauf und Ergebnisse aus einem mit ``save`` angelegten Zwischenstand übernehmen (Ablauf-Wiederaufnahme)."""
        loaded = type(self).load(directory)
        self.model, self.history, self.trainer = loaded.model, loaded.history, loaded.trainer
        for key in _RESULTS:
            if getattr(loaded, key, None):
                setattr(self, key, getattr(loaded, key))
        self._built_from = self._structure_signature()
        if self.config.data.name != "none" and self.config.training.paradigm.name != "reinforcement":
            bundle = self.data()
            self._hold_out_test(bundle.train)          # gleiche Testmenge wie im ersten Lauf (festes Seed)

    def find_lr(self, min_lr: float = 1e-7, max_lr: float = 1.0, steps: int = 100, apply: bool = False) -> Any:
        """Lernraten-Finder (LR-Range-Test) auf einer Kopie des Modells; ``apply=True`` übernimmt die Empfehlung."""
        from ..training.lr_finder import find_lr

        result = find_lr(self, min_lr, max_lr, steps)
        if apply and result.suggestion is not None:
            self.set("training.optimizer.lr", float(f"{result.suggestion:.3g}"))
        return result

    def find_batch_size(self, max_batch: int = 4096, headroom: float = 0.85) -> int:
        """Größte Batchgröße, die (geschätzt) sicher in den Gerätespeicher passt – nur auf GPUs; auf der CPU wird
        die eingestellte Größe zurückgegeben (größere Batches bringen dort kaum Tempo)."""
        from ..memory.estimator import detect_budget
        from ..memory.manager import resolve_device

        t = self.config.training
        device = resolve_device(self.config.memory.device)
        if device.type not in ("cuda", "mps"):
            return t.batch_size
        budget = (self.config.memory.memory_budget_gb or 0) * 2**30 or detect_budget(device)
        report = self.memory_report(batch_size=1)
        per_sample = report.activations_bytes
        if not budget or not per_sample:
            return t.batch_size
        fixed = report.total_bytes - per_sample
        limit = int((headroom * budget - fixed) // per_sample)
        try:
            limit = min(limit, max(1, len(next(iter(self.data().train.values()))) // 8))
        except Exception:  # noqa: BLE001 - Datenumfang unbekannt
            pass
        best = 1
        while best * 2 <= min(limit, max_batch):
            best *= 2
        return max(1, best)

    def _auto_due(self, kind: str, current: Any) -> bool:
        """Automatik (LR-Finder, Batchgröße) nur, wenn nötig: noch nie gelaufen oder Modell umgebaut – und nie über
        einen Wert hinweg, den der Nutzer seitdem ausdrücklich gesetzt hat."""
        done = self._auto_done
        if kind not in done:
            return True
        if current != done[kind]:
            self._note(f"auto_{'lr' if kind == 'lr' else 'batch_size'}: ausdrücklich gesetzter Wert {current!r} bleibt "
                       f"(Automatik übersprungen)")
            done[kind] = current
            return False
        return done.get("sig") != self._structure_signature()

    def _auto_batch_size(self) -> None:
        t = self.config.training
        new = self.find_batch_size()
        if new != t.batch_size and new > 0:
            old = t.batch_size
            self.config.set("training.batch_size", new)
            lr = getattr(t.optimizer.args, "lr", None)
            if lr is not None:                                  # √-Regel für adaptive Optimierer
                self.config.set("training.optimizer.lr", float(f"{lr * (new / old) ** 0.5:.3g}"))
            self._note(f"auto_batch_size: Batchgröße {old} → {new} (Lernrate √-skaliert)")

    def cross_validate(self, k: int = 5, steps: int | None = None, seed: int = 0, strategy: str = "auto") -> dict[str, Any]:
        """k-fache Kreuzvalidierung: k Modelle trainieren, jeweils auf dem übrigen Teil messen.

        ``strategy``: ``auto`` (folgt ``training.validation_strategy``) | ``zufall`` | ``stratifiziert`` (Klassenanteile
        gleich) | ``gruppe`` (Datenfeld ``groups``: jede Gruppe ganz in einem Teil) | ``zeitlich`` (vorwärts gerichtet:
        trainiert wird nur auf früheren Blöcken).

        Bei **CSV-Daten** wird die Vorverarbeitung (Skalierung, Kategorien, Ergänzungswerte, Zielskalierung) in jedem
        Teil **nur aus dessen Trainingszeilen** neu gelernt – sonst flössen Werte der Validierungszeilen ein.

        Returns:
            ``{"folds": [metriken je Teil], "mittel": {...}, "std": {...}}`` – zeigt, wie stabil das Ergebnis ist
            (kleine Datensätze, ehrliche Schätzung der Generalisierung).
        """
        from ..data.files import bundle_from_table
        from ..training.data_utils import as_tensor_dict, make_folds
        from ..training.metrics import target_inverse

        bundle = self.data()
        if bundle.test is not None:
            self.test_data = bundle.test
        rest = self._hold_out_test(bundle.train)                      # die Testmenge bleibt unberührt
        data = as_tensor_dict(rest)
        if not isinstance(data, dict):
            raise ConfigError("cross_validate braucht Daten als dict von Tensoren (z. B. die eingebauten Datensätze).")
        n = next(iter(v for v in data.values() if isinstance(v, torch.Tensor))).shape[0]
        if k < 2 or k > n:
            raise ConfigError(f"k muss zwischen 2 und der Anzahl Beispiele ({n}) liegen.")
        strategy = self.config.training.validation_strategy if strategy == "auto" else strategy
        targets = data.get("targets")
        labels = targets if isinstance(targets, torch.Tensor) and not targets.is_floating_point() and targets.dim() == 1 else None
        try:
            folds = make_folds(n, k, strategy, labels, data.get("groups"), seed)
        except ValueError as exc:
            raise ConfigError(str(exc), "training.validation_strategy") from exc
        table = bundle.info.get("_tabelle") if self.config.data.name == "csv" else None
        positions = list(rest.indices) if isinstance(rest, torch.utils.data.Subset) else list(range(n))
        if self._verbose():
            print(f"  Kreuzvalidierung: {k} Teile, Aufteilung '{strategy}'" + (", Vorverarbeitung je Teil neu gelernt" if table else ""))
        results = []
        for i, (train_idx, val_idx) in enumerate(folds):
            pick = (lambda idx: {key: v[idx] if isinstance(v, torch.Tensor) and v.shape[:1] == (n,) else v
                                 for key, v in data.items()})
            if table is not None:
                tab, csv_cfg, csv_rows = table
                rows = [csv_rows[p] for p in positions]
                fold = bundle_from_table(tab, csv_cfg, [rows[j] for j in train_idx.tolist()], [rows[j] for j in val_idx.tolist()])
                fold_train, fold_val, inverse = fold.train, fold.val, target_inverse(fold.info.get("target_transform"))
            else:
                fold_train, fold_val, inverse = pick(train_idx), pick(val_idx), self._target_inverse()
            cfg = self.config.copy()
            cfg.training.validation_split = 0.0
            cfg.deployment.show_after_training = False
            cfg.training.verbose = False
            if not getattr(cfg.training.procedure.build(), "nested_ok", True):
                cfg.training.procedure = "standard"             # braucht Zusatz-Eingaben (z. B. unbeschriftete Daten)
            if steps is not None:
                cfg.training.max_steps = steps
            q = type(self)(cfg)
            q._bundle = bundle
            q.train(fold_train, None, hold_out_test=False)
            q.trainer.target_inverse = inverse
            metrics = q.evaluate(fold_val)
            results.append(metrics)
            if self._verbose():
                print(f"  Teil {i + 1}/{k}: " + "  ".join(f"{m}={v:.4g}" for m, v in metrics.items()))
        keys = results[0].keys()
        mean = {m: sum(r[m] for r in results) / k for m in keys}
        std = {m: (sum((r[m] - mean[m]) ** 2 for r in results) / max(1, k - 1)) ** 0.5 for m in keys}
        if self._verbose():
            print("  Kreuzvalidierung: " + "  ".join(f"{m}={mean[m]:.4g}±{std[m]:.2g}" for m in keys))
        return {"folds": results, "mittel": mean, "std": std, "aufteilung": strategy, "vorverarbeitung_je_teil": table is not None}

    def add_logger(self, logger: Any) -> "Project":
        """Eigenen Logger einbinden: ``logging.Logger``, ein ``LogBackend`` oder ein Objekt mit (einigen der)
        Methoden ``start``, ``message(kind, text)``, ``metrics(step, werte, phase)``, ``histogram``, ``close``.

        Umfang und Ziele aus der Konfiguration: ``training.logging`` (Stufe, Backends, Intervalle, Rotation).
        """
        self._loggers.append(logger)
        return self

    def _eval_trainer(self) -> Trainer:
        """Trainer für Bewertungen – nach ``load()`` ohne Training ein reiner Bewertungs-Trainer."""
        if self.trainer is None:
            if self.model is None:
                raise ConfigError("Erst trainieren (train) oder ein gespeichertes Projekt laden (Project.load).")
            self.trainer = Trainer(self.model, self.config.training, MemoryConfig(), log_backends=self._loggers,
                                   run_name=self.config.name)
            self.model = self.trainer.module
            self.trainer.target_inverse = self._target_inverse()   # Regression in echten Einheiten (auch nach load)
        return self.trainer

    def _target_inverse(self) -> Any:
        from ..training.metrics import target_inverse

        try:
            return target_inverse(self._info().get("target_transform"))
        except (OSError, ValueError, ConfigError):    # Daten nicht verfügbar → Werte bleiben, wie sie sind
            return None

    def evaluate(self, data: Any = None) -> dict[str, float]:
        """Bewertung (Präfix ``val_``) – ohne ``data`` auf der Validierung des Datensatzes."""
        trainer = self._eval_trainer()
        if data is None:
            bundle = self.data()
            data = bundle.val if bundle.val is not None else bundle.train
        return trainer.evaluate(data)

    def assess(self, method: str | None = None, **settings: Any) -> Any:
        """**Bewertung nach Wahl** (``evaluation``): auto · validierung · test · bootstrap · kreuzvalidierung ·
        stratifiziert · wiederholt · gruppen · zeitreihe – mit Streuung, Konfidenzintervall und Zusatzberichten
        (``reports``: basis, kalibrierung, robustheit, fehleranalyse, merkmalswichtigkeit, latenz, groesse,
        fairness). Argumente überschreiben ``evaluation.*`` nur für diesen Aufruf::

            projekt.assess("kreuzvalidierung", folds=5, reports=["basis"]).summary()

        Kreuzvalidierende Methoden trainieren eigene Teilmodelle (das Projektmodell bleibt unverändert); die übrigen
        bewerten das trainierte Modell. Ergebnis: ``analysis.assess.Assessment`` (auch in ``projekt.last_assessment``)."""
        from ..analysis.assess import run_assessment

        e = self.config.evaluation.copy()
        if method is not None:
            e.set("method", method, _path="evaluation.method")
        for key, value in settings.items():
            e.set(key, value, _path=f"evaluation.{key}")
        result = run_assessment(self, e)
        self.last_assessment = result
        if self._verbose("eval"):
            print(result.summary())
        return result
