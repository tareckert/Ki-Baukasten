"""
ki_baukasten.project_parts.targets
==================================

**Zielsysteme** – Zielsysteme, Reduktion, Notfall-Ausführung, Kompression, Schüler.

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, TargetsMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from ..core import ConfigError
from ..tensor import ModuleRuleConfig
from ..training import Trainer
from ..training.data_utils import to_device
from ..training.paradigms import call_model
from ._common import _has_onnx

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


class TargetsMixin:
    """Zielsysteme: Zielsysteme, Reduktion, Notfall-Ausführung, Kompression, Schüler (wird in ``Project`` eingemischt)."""

    # ================================================================ Zielsysteme
    def _example_input(self) -> Any:
        """Beispiel-Eingabe (eine Zeile der Daten, sonst ``model.example_input``) – geprüft, dass das Modell sie
        annimmt (z. B. braucht ein Diffusionsmodell zusätzlich den Zeitschritt, ein Seq2Seq-Modell Decoder-Eingaben)."""
        model = self._ensure_model()
        device = self._device()
        candidates = []
        try:
            bundle = self.data()
            if isinstance(bundle.train, dict) and "inputs" in bundle.train:
                x = bundle.train["inputs"]
                candidates.append(to_device(x[:1] if isinstance(x, torch.Tensor) else
                                            {k: v[:1] for k, v in x.items()} if isinstance(x, dict) else x, device))
        except Exception:  # noqa: BLE001
            pass
        if hasattr(model, "example_input"):
            try:
                candidates.append(to_device(model.example_input(1), device))
            except Exception:  # noqa: BLE001
                pass
        was = model.training
        model.eval()
        try:
            for ex in candidates:
                try:
                    with torch.no_grad():
                        call_model(model, ex)
                    return ex
                except Exception:  # noqa: BLE001 - passt nicht → nächster Kandidat
                    continue
        finally:
            model.train(was)
        return candidates[0] if candidates else None

    def _macs(self) -> int | None:
        from ..analysis.benchmark import count_macs

        ex = self._example_input()
        try:
            return count_macs(self._ensure_model(), ex) if ex is not None else None
        except Exception:  # noqa: BLE001
            return None

    def _can_heal(self) -> bool:
        return self.config.data.name not in ("none",) and self.config.training.paradigm.name != "reinforcement"

    def recommend_for(self, target: str) -> Any:
        """Reduktions-Empfehlung für ein Zielsystem (siehe ``analysis.targets.TARGETS``)."""
        from ..analysis.targets import recommend

        return recommend(self._ensure_model(), target, self._macs(), self._can_heal(),
                         activations_mb=self._activations_mb(False))

    def deployment_overview(self, targets: list[str] | None = None) -> str:
        """Tabelle: passt das Modell auf die Zielsysteme – und wie wird es passend?"""
        from ..analysis.targets import overview

        return overview(self._ensure_model(), targets or list(self.config.deployment.targets), self._macs(),
                        self._can_heal())

    def _budget_mb(self, target: str | None = None, budget_mb: float | None = None) -> float:
        from ..analysis.targets import TARGETS
        from ..memory.estimator import detect_budget

        if budget_mb is not None:
            return float(budget_mb)
        if target is not None:
            if target not in TARGETS:
                raise ConfigError(f"Unbekanntes Zielsystem '{target}'. Verfügbar: {', '.join(TARGETS)}.")
            return TARGETS[target].memory_mb
        if self.config.memory.memory_budget_gb:
            return self.config.memory.memory_budget_gb * 1024
        detected = detect_budget(self._device())
        if detected is None:
            raise ConfigError("Kein Speicherbudget bekannt – target=…, budget_mb=… oder memory.memory_budget_gb setzen.")
        return detected / 2**20

    def _activations_mb(self, training: bool) -> float:
        """Aktivierungsspeicher: Training für den ganzen Batch, Inferenz grob pro Beispiel."""
        try:
            report = self.memory_report()
            act = (report.activations_bytes or 0.0) / 2**20
        except Exception:  # noqa: BLE001
            return 0.0
        if training:
            return act
        return act * 0.25 / max(1, report.batch_size)   # Inferenz speichert nichts für den Backward

    def fallback_options(self, target: str | None = None, budget_mb: float | None = None, training: bool = False,
                         scale: float = 1.0) -> list:
        """Notfall-Ausführung: alle Wege, das Modell trotz Speichermangel laufen zu lassen (mit Schätzung).

        Args:
            target:    Zielsystem (Budget aus dessen Profil) – oder ``budget_mb`` direkt angeben.
            training:  Optionen fürs Training statt für die Inferenz.
        """
        from ..analysis.fallback import execution_options

        model = self._ensure_model()
        t = self.config.training
        budget = self._budget_mb(target, budget_mb)
        gpu = (target is not None and ("gpu" in target or target == "apple_silicon")) or \
            (target is None and self._device().type != "cpu")
        return execution_options(model, budget, training, self._activations_mb(training), scale=scale,
                                 batch_size=t.batch_size if training else 1, gpu_target=gpu, callbacks=[c.to_dict() for c in t.callbacks],
                                 gradient_accumulation_steps=t.gradient_accumulation_steps)

    def apply_fallback(self, key: str = "auto", target: str | None = None, budget_mb: float | None = None,
                       training: bool = False, allow_quality_loss: bool = False) -> Any:
        """Schaltet eine Notfall-Option ein (``auto`` = schnellste passende ohne Qualitätsverlust).

        Returns:
            Die angewandte ``ExecutionOption`` (mit Nutzungshinweis). Rückgängig mit ``undo()``.
        """
        from ..analysis.fallback import best_option

        options = self.fallback_options(target, budget_mb, training)
        if key == "auto":
            chosen = best_option(options, allow_quality_loss) or best_option(options, True)
            if chosen is None:
                raise ConfigError("Keine Notfall-Option passt in das Budget – kleineres Grundmodell, Schüler-Modell "
                                  "(distill) oder mehr Geräte (cluster) wählen.")
        else:
            matches = [o for o in options if o.key == key]
            if not matches:
                raise ConfigError(f"Unbekannte Notfall-Option '{key}'. Verfügbar: {', '.join(o.key for o in options)}.")
            chosen = matches[0]
        if chosen.changes:
            self.update(chosen.changes)
        self._note(f"Notfall-Ausführung '{chosen.key}' eingeschaltet: {chosen.title}"
                   + (f" – {chosen.usage}" if chosen.usage else ""))
        return chosen

    def reduce_for(self, target: str, export: str | Path | None = None, allow_student: bool = True,
                   fallback: str | None = "auto") -> "Project":
        """Wendet die Empfehlung für ``target`` an: ggf. Schüler-Modell (Distillation), dann Kompression.

        Passt das Ergebnis trotzdem nicht, wird mit ``fallback`` (``auto`` oder eine Kennung aus
        ``fallback_options``) eine Notfall-Ausführung eingeschaltet – z. B. Schicht für Schicht von der SSD.

        Returns:
            Das reduzierte Projekt (``self`` oder – bei Schüler-Empfehlung – ein neues Schüler-Projekt).
            Mit ``export`` wird zusätzlich im passenden Format exportiert.
        """
        rec = self.recommend_for(target)
        project: Project = self
        d = self.config.deployment
        if rec.student and allow_student:
            project = self.distill(width=rec.student["width"], depth=rec.student["depth"], steps=d.student_steps,
                                   name=f"{self.config.name}_{target}")
        steps = [dict(s) for s in rec.steps]
        for s in steps:
            if s["name"] == "heal":
                if project is not self or d.heal_steps == 0:
                    s["name"] = "skip"   # Schüler wurde bereits per Distillation trainiert
                else:
                    s["args"] = {"steps": d.heal_steps}
        steps = [s for s in steps if s["name"] != "skip"]
        if steps:
            project.compress(steps)
        if fallback and not rec.fits_after:
            from ..analysis.benchmark import model_size_bytes

            if model_size_bytes(project._ensure_model()) / 2**20 > rec.target.memory_mb:
                try:
                    project.apply_fallback(fallback, target=target)
                except ConfigError as exc:
                    project._note(f"Keine Notfall-Ausführung möglich: {exc}")
        if export is not None:
            fmt = "onnx" if "ONNX" in rec.target.export.split("/")[0] and _has_onnx() else "export"
            project.export(export, fmt)
        return project

    def _batches(self, data: Any, n: int, batch_size: int | None = None) -> list[dict]:
        """Erste ``n`` Batches eines dict-Datensatzes (für Kalibrierung/Messung)."""
        if data is None or n <= 0 or not isinstance(data, dict):
            return []
        bs = batch_size or self.config.training.batch_size
        size = next(iter(data.values())).shape[0]
        out = []
        for i in range(0, min(size, n * bs), bs):
            out.append({k: v[i:i + bs] for k, v in data.items() if isinstance(v, torch.Tensor)})
        return out

    def compress(self, steps: list | None = None, calibration_batches: int | None = None,
                 eval_batches: int | None = None) -> Any:
        """Modell eindampfen (Schritte aus ``compression.steps`` oder ``steps``) – mit Vorher/Nachher-Bericht.

        Formänderungen werden als ``module_rules`` ins Projekt übernommen: ``save()``/``load()``
        stellen das kleinere Modell exakt wieder her. Beispiel::

            p.compress([{"name": "prune_ffn", "args": {"amount": 0.4}}, "heal", {"name": "quantize"}])
        """
        from ..compress import run_compression

        c = self.config.compression
        steps = list(steps) if steps is not None else list(c.steps)
        if not steps:
            raise ConfigError("Keine Kompressions-Schritte – compression.steps setzen oder steps=[...] übergeben. "
                              "Vorschläge für ein Zielgerät: Project.recommend_for('smartphone').")
        model = self._ensure_model()
        calib, evals = [], []
        try:
            bundle = self.data()
            calib = self._batches(bundle.train, calibration_batches if calibration_batches is not None
                                  else c.calibration_batches)
            evals = self._batches(bundle.val if bundle.val is not None else bundle.train,
                                  eval_batches if eval_batches is not None else c.eval_batches)
        except Exception:  # noqa: BLE001 - ohne Daten: nur datenfreie Schritte möglich
            pass
        model, report, rules = run_compression(model, steps, self, calib, evals, c.measure_latency)
        for r in rules:
            self.config.module_rules.append(ModuleRuleConfig.from_dict(r))
        self.model, self.trainer = model, None
        self.last_compression = report
        if self._verbose():
            print(report)
        return report

    def quantize(self, method: str = "gptq", format: str = "int4", group_size: int | None = 64,
                 mixed_bits: float | None = None, skip: str | None = "lm_head",
                 calibration_batches: int | None = None) -> Any:
        """Gewichte quantisieren – wahlweise kalibriert (``gptq``/``awq``), datenfrei (``rtn``/``clip``) oder mit
        **gemischten Bitbreiten** (``mixed_bits`` = mittlere Bits pro Gewicht, z. B. 5.0: empfindliche Schichten 8 Bit,
        robuste 4 Bit). Ergebnis und Qualitätsvergleich stehen im Bericht; ``save()``/``load()`` stellen das
        quantisierte Modell wieder her."""
        args: dict[str, Any] = {"method": method, "group_size": group_size, "skip": skip}
        if mixed_bits:
            step = {"name": "quantize_mixed", "args": {**args, "target_bits": mixed_bits}}
        else:
            step = {"name": "quantize", "args": {**args, "format": format}}
        return self.compress([step], calibration_batches=calibration_batches)

    def distill(self, student: Any = None, width: float = 0.5, depth: float = 0.5, steps: int | None = None,
                temperature: float = 2.0, alpha: float = 0.7, kd_loss: str = "kl", feature_weight: float = 0.0,
                name: str | None = None) -> "Project":
        """Lehrer-Schüler: trainiert ein (kleineres) Schüler-Projekt mit diesem Modell als Lehrer.

        Args:
            student: Modell-Spezifikation (Name/dict/Spec) oder ``Project``; ``None`` = automatisch
                     verkleinert (``width``/``depth`` skalieren Breite und Tiefe).
            steps:   Trainingsschritte (None = Einstellung des Projekts).

        Returns:
            Das trainierte Schüler-Projekt (eigene Konfiguration, speicher- und exportierbar).
        """
        from ..training.continual import shrink_config

        teacher = self._ensure_model()
        teacher.eval()
        if isinstance(student, type(self)):
            sp = student
        else:
            cfg = self.config.copy()
            cfg.model = student if student is not None else shrink_config(self.config.model, width, depth)
            cfg.module_rules, cfg.tensor_rules = [], []
            cfg.name = name or f"{self.config.name}_schueler"
            sp = type(self)(cfg)
            sp._bundle = self._bundle
        args = {"temperature": temperature, "alpha": alpha, "kd_loss": kd_loss, "feature_weight": feature_weight}
        sp.config.training.paradigm = {"name": "distillation", "args": args}
        sp.config.training.procedure = "standard"         # der Schüler lernt in einem Lauf vom Lehrer
        if steps is not None:
            sp.config.training.max_steps = steps
        sp._teacher = teacher
        sp._loggers = list(self._loggers)
        sp.train()
        return sp

    def continue_training(self, train_data: Any = None, val_data: Any = None, method: str = "lwf",
                          strength: float = 0.5, old_data: Any = None, replay_fraction: float = 0.3,
                          steps: int | None = None, lr: float | None = None, data: Any = None) -> list[dict]:
        """Weiterlernen mit neuen Daten, ohne das Alte zu vergessen (``lwf`` | ``ewc`` | ``replay`` | ``none``).

        Args:
            train_data / data: neue Daten (dict) bzw. eine Datensatz-Spezifikation (z. B. ``{"name": "csv", ...}``).
            strength: lwf = Anteil Lehrer-Verlust (0…1); ewc = Stärke des Strafterms.
            old_data: alte Daten für ewc/replay (Standard: der konfigurierte Datensatz).
        """
        from ..compress import calibration_loss
        from ..core import ComponentSpec
        from ..training.continual import METHODS, ewc_penalty, fisher_information, mix_replay

        if method not in METHODS:
            raise ConfigError(f"Unbekannte Methode '{method}'. Erlaubt: {', '.join(METHODS)}.")
        model = self._ensure_model()
        if data is not None:
            bundle = ComponentSpec.from_value("dataset", data).build()
            train_data, val_data = bundle.train, val_data if val_data is not None else bundle.val
        if train_data is None:
            raise ConfigError("continue_training braucht neue Daten (train_data=... oder data=...).")
        old = old_data if old_data is not None else self.data().train
        t = self.config.training.copy()
        if steps is not None:
            t.max_steps = steps
        if lr is not None:
            t.set("optimizer.lr", lr)
        teacher = None
        if method == "lwf":
            import copy as _copy
            teacher = _copy.deepcopy(getattr(model, "_orig_mod", model)).eval()
            base = t.paradigm.name
            task = "causal_lm" if base == "causal_lm" else "auto"
            t.paradigm = {"name": "distillation", "args": {"alpha": float(min(1.0, max(0.0, strength))),
                                                         "task": task, "temperature": 2.0}}
        if method == "replay":
            train_data = mix_replay(train_data, old, replay_fraction, seed=t.seed or 0)
        trainer = Trainer(model, t, self.config.memory, self.surgeon, teacher=teacher, log_backends=self._loggers,
                          run_name=f"{self.config.name}_weiterlernen", run_config=self.config.to_dict())
        if method == "ewc":
            batches = self._batches(old, 8)
            fisher = fisher_information(trainer.model, batches, calibration_loss)
            trainer.penalties.append(ewc_penalty(trainer.model, fisher, strength * 100.0))
        self.trainer, self.model = trainer, trainer.module
        hist = trainer.fit(train_data, val_data)
        self.history = self.history + hist
        return hist
