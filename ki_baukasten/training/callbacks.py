"""
ki_baukasten.training.callbacks
===============================

Callbacks – Einhängepunkte in den Trainingsablauf.

Ein Callback kann an folgenden Stellen eingreifen (alle optional):

=============================  ================================================
Methode                        Zeitpunkt
=============================  ================================================
``on_train_start(trainer)``    vor dem ersten Schritt
``on_batch_end(trainer)``      nach jedem Batch – auch wenn kein Schritt gelang (Zeitlimits, Wächter)
``on_before_step(trainer, k)`` nach Backward + Clipping, vor ``optimizer.step``
``on_step_end(trainer, m)``    nach jedem Optimierungsschritt (m = Metriken)
``on_eval_end(trainer, m)``    nach jeder Evaluierung
``on_epoch_end(trainer, e, m)`` am Ende jeder Epoche
``on_train_end(trainer)``      nach dem Training
=============================  ================================================

``trainer.should_stop = True`` beendet das Training sauber. Callbacks mit Zustand bieten ``state_dict`` /
``load_state_dict`` an – er wandert mit in jeden Checkpoint und gilt nach ``resume_from`` weiter.

Registry ``callback``
---------------------
Fabrik-Signatur: ``factory(args) -> Callback``. Eigene Callbacks einfach von
``Callback`` ableiten und registrieren.
"""

from __future__ import annotations

import contextlib
import csv
import json
import math
import re
import time
from pathlib import Path
from typing import Any

from ..core import BaseConfig, Level, Param, T, create_registry

CALLBACKS = create_registry(
    "callback",
    "Callbacks",
    T(
        "Erweiterungen, die sich in den Trainingsablauf einklinken.",
        "Automatisieren Abbruch, Speichern, Protokollieren, Überwachen.",
        "Jedes längere Training.",
    ),
    context_doc="factory(args) -> Callback",
)


class Callback:
    """Basisklasse (alle Methoden sind optionale No-ops)."""

    def on_train_start(self, trainer: Any) -> None: ...
    def on_batch_end(self, trainer: Any) -> None: ...
    def on_before_step(self, trainer: Any, key: str) -> None: ...
    def on_step_end(self, trainer: Any, metrics: dict) -> None: ...
    def on_eval_end(self, trainer: Any, metrics: dict) -> None: ...
    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict) -> None: ...
    def on_train_end(self, trainer: Any) -> None: ...


def _better(value: float, best: float | None, mode: str, delta: float, monitor: str = "") -> bool:
    if best is None or math.isnan(best):
        return True
    if mode == "auto":
        from .metrics import direction

        mode = direction(monitor)
    return value < best - delta if mode == "min" else value > best + delta


# ===========================================================================
# Konfigurationen
# ===========================================================================

class MonitorConfig(BaseConfig):
    monitor = Param("val_loss", tooltip=T(
        "Beobachtete Metrik (z. B. val_loss, val_accuracy, val_f1, val_rmse – siehe training.metrics).",
        "Kriterium für 'besser'.", "val_loss; unausgewogene Klassen: val_f1."))
    mode = Param("auto", choices={"auto": "aus dem Metriknamen ableiten (Verlust/Fehler: min, Genauigkeit/F1: max)",
                                  "min": "kleiner ist besser", "max": "größer ist besser"}, tooltip=T(
        "Richtung der Verbesserung.", "Falsche Richtung = Abbruch genau beim besten Modell.", "auto."))


class EarlyStoppingConfig(MonitorConfig):
    patience = Param(5, min=0, tooltip=T(
        "Evaluierungen ohne Verbesserung bis zum Abbruch.", "Verhindert Überanpassung und spart Zeit.", "3–10."))
    min_delta = Param(0.0, min=0.0, tooltip=T(
        "Mindestverbesserung, die als Verbesserung zählt.", "Ignoriert Rauschen.", "1e-4."), level=Level.ADVANCED)
    restore_best = Param(True, tooltip=T(
        "Am Ende die besten Gewichte wiederherstellen.", "Man behält das beste, nicht das letzte Modell.", "an."))


class CheckpointConfig(MonitorConfig):
    directory = Param("checkpoints", tooltip=T("Zielordner.", "Hier landen die Checkpoints.", "Projektordner."))
    every_n_steps = Param(None, type=int, min=1, tooltip=T(
        "Zusätzlich alle n Schritte speichern (None = nur bei Evaluierung).", "Absicherung langer Läufe.", "1000."))
    save_best_only = Param(True, tooltip=T(
        "Nur bei Verbesserung speichern (beste.pt).", "Spart Speicherplatz.", "an."))
    keep_last = Param(2, min=1, tooltip=T(
        "Wie viele periodische Checkpoints behalten.", "Speicherplatz vs. Rückfalloptionen.", "2–5."),
        level=Level.ADVANCED)


class LoggerConfig(BaseConfig):
    path = Param("training_log.csv", tooltip=T("Dateipfad des Protokolls.", "Hier werden Metriken angehängt.",
                                               "Projektordner."))


class GradientMonitorConfig(BaseConfig):
    every_n_steps = Param(50, min=1, tooltip=T("Messintervall.", "Wie oft Gradienten-Normen gemessen werden.", "50."))
    top_k = Param(5, min=1, tooltip=T(
        "Anzahl Parameter mit den größten Gradienten, die ausgegeben werden.", "Findet explodierende Schichten.", "5."))


class TimeLimitConfig(BaseConfig):
    max_minutes = Param(60.0, min=0.0, tooltip=T(
        "Maximale Trainingsdauer in Minuten.", "Feste Zeitbudgets.", "Cluster-Zeitslots."))


class GradualUnfreezeConfig(BaseConfig):
    patterns = Param(["head", "blocks\\.3", "blocks\\.2", "blocks\\.1", "blocks\\.0", "embed"], item_type=str, tooltip=T(
        "Regex-Gruppen in Auftau-Reihenfolge (zuerst trainierbar → zuletzt).",
        "Schrittweises Auftauen schützt vortrainiertes Wissen (ULMFiT).", "Transfer-Learning."))
    every_epochs = Param(1, min=1, tooltip=T("Alle n Epochen eine Gruppe mehr auftauen.", "Tempo.", "1."))


class LISAConfig(BaseConfig):
    __title__ = "LISA (schichtweises Stichproben-Training)"
    active_blocks = Param(2, min=1, tooltip=T(
        "So viele zufällig gewählte Blöcke sind gleichzeitig trainierbar.",
        "Gradienten und Optimierer-Zustände gibt es nur für diese Blöcke – der Speicherbedarf fürs Training sinkt "
        "auf einen Bruchteil, ähnlich LoRA, aber mit vollen Gewichten.",
        "Feintuning großer Modelle auf kleiner Hardware (LISA, Pan et al. 2024).", "1–4."))
    every_n_steps = Param(20, min=1, tooltip=T(
        "Alle n Schritte werden neue Blöcke gezogen.", "Mit der Zeit lernt jeder Block mit.", "10–50."))
    always_trainable = Param("embed|head|final_norm|lm_head", type=str, nullable=True, tooltip=T(
        "Regex: Parameter außerhalb der Blöcke, die immer trainierbar bleiben (None = keine).",
        "Embedding und Ausgabeschicht sind laut LISA besonders wichtig.", "Standard übernehmen."))
    seed = Param(0, min=0, tooltip=T("Zufalls-Seed der Blockauswahl.", "Reproduzierbarkeit.", "0."),
                 level=Level.ADVANCED)


class SWAConfig(BaseConfig):
    __title__ = "SWA (Stochastic Weight Averaging)"
    start_fraction = Param(0.75, min=0.0, max=1.0, tooltip=T(
        "Ab diesem Anteil des Trainings werden die Gewichte gemittelt.", "Mittelt über die späte, flache Phase.",
        "0.6–0.8."))
    every_n_steps = Param(1, min=1, tooltip=T("Mittelungsintervall in Schritten.", "Seltener = billiger.", "1–100."))
    apply_at_end = Param(True, tooltip=T(
        "Am Ende die gemittelten Gewichte übernehmen.", "Das gemittelte Modell generalisiert meist besser.", "an."))


# ===========================================================================
# Implementierungen
# ===========================================================================

class EarlyStopping(Callback):
    final_kind = "beste"          # kann die Endgewichte stellen (training.final_weights)

    def __init__(self, a: EarlyStoppingConfig):
        self.a, self.best, self.bad, self.best_state = a, None, 0, None

    def final_available(self) -> bool:
        return self.a.restore_best and self.best_state is not None

    def state_dict(self) -> dict:
        return {"best": self.best, "bad": self.bad, "best_state": self.best_state}

    def load_state_dict(self, state: dict) -> None:
        self.best, self.bad, self.best_state = state.get("best"), state.get("bad", 0), state.get("best_state")

    def on_eval_end(self, trainer, metrics):
        if self.a.monitor not in metrics:
            return
        value = float(metrics[self.a.monitor])
        if _better(value, self.best, self.a.mode, self.a.min_delta, self.a.monitor):
            self.best, self.bad = value, 0
            if self.a.restore_best:
                # genau die Gewichte sichern, die bewertet wurden (bei EMA-Bewertung die EMA-Gewichte)
                ema = getattr(trainer, "ema", None)
                ctx = ema.applied(trainer.model) if ema is not None and trainer.cfg.ema.use_for_eval \
                    else contextlib.nullcontext()
                with ctx:       # Kopie im RAM statt auf dem Gerät (kleine Grafikkarten)
                    self.best_state = {k: v.detach().to("cpu", copy=True) for k, v in trainer.model.state_dict().items()}
        else:
            self.bad += 1
            if self.bad > self.a.patience:
                trainer.log(f"Early Stopping: {self.a.monitor} seit {self.bad} Evaluierungen nicht verbessert.")
                trainer.should_stop = True
                trainer.stop_reason = "early_stopping"

    def on_train_end(self, trainer):
        if getattr(trainer, "final_weights", "beste") == "beste" and self.final_available():
            trainer.model.load_state_dict(self.best_state)
            trainer.log(f"Beste Gewichte wiederhergestellt ({self.a.monitor} = {self.best:.5g}).")


class Checkpoint(Callback):
    """Speichert ``beste.pt`` (bei Verbesserung), ``letzte.pt`` und periodisch ``schritt_N.pt`` – atomar und mit
    Manifest. Nach einem Neustart kennt der Callback seinen Bestwert und seine Aufräumliste wieder (aus dem
    Checkpoint bzw. aus Manifest und Ordner), damit ein schlechteres Modell ``beste.pt`` nicht überschreibt."""

    def __init__(self, a: CheckpointConfig):
        self.a, self.best, self.saved = a, None, []

    def state_dict(self) -> dict:
        return {"best": self.best, "saved": [str(p) for p in self.saved]}

    def load_state_dict(self, state: dict) -> None:
        self.best = state.get("best", self.best)
        self.saved = [Path(p) for p in state.get("saved", [])]

    def on_train_start(self, trainer):
        from ..core.safeio import read_manifest

        d = Path(self.a.directory)
        if self.best is None:                       # Bestwert aus dem Manifest (beste.pt eines früheren Laufs)
            for e in read_manifest(d)["entries"]:
                if e.get("file") == "beste.pt" and e.get("monitor") == self.a.monitor and e.get("value") is not None:
                    self.best = float(e["value"])
        if not self.saved and d.is_dir():           # Aufräumliste aus dem Ordner neu aufbauen
            steps = sorted(d.glob("schritt_*.pt"), key=lambda f: int(f.stem.split("_")[-1]) if
                           f.stem.split("_")[-1].isdigit() else -1)
            self.saved = list(steps)

    def on_eval_end(self, trainer, metrics):
        value = metrics.get(self.a.monitor)
        if value is None:
            return
        meta = {"monitor": self.a.monitor, "value": float(value)}
        if _better(float(value), self.best, self.a.mode, 0.0, self.a.monitor):
            self.best = float(value)
            trainer.save_checkpoint(Path(self.a.directory) / "beste.pt", kind="beste", **meta)
        if not self.a.save_best_only:
            trainer.save_checkpoint(Path(self.a.directory) / "letzte.pt", kind="letzte", **meta)

    def on_step_end(self, trainer, metrics):
        from ..core.safeio import unregister

        n = self.a.every_n_steps
        if n and trainer.global_step % n == 0:
            path = Path(self.a.directory) / f"schritt_{trainer.global_step}.pt"
            trainer.save_checkpoint(path, kind="schritt")
            if path not in self.saved:
                self.saved.append(path)
            while len(self.saved) > self.a.keep_last:
                old = self.saved.pop(0)
                old.unlink(missing_ok=True)
                unregister(old)


class CSVLogger(Callback):
    """CSV-Protokoll; neue Spalten (z. B. val_* nach der ersten Evaluierung) erweitern die Kopfzeile."""

    def __init__(self, a: LoggerConfig):
        self.path = Path(a.path)
        self.fields: list[str] | None = None

    def _write(self, row: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.fields is None:
            self.fields = list(row.keys())
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, self.fields).writeheader()
        new = [k for k in row if k not in self.fields]
        if new:                                    # Kopfzeile erweitern: Datei mit allen Spalten neu schreiben
            with self.path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.fields += new
            with self.path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, self.fields)
                w.writeheader()
                w.writerows(rows)
        with self.path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, self.fields).writerow(row)

    def on_step_end(self, trainer, metrics):
        if trainer.global_step % trainer.cfg.log_every_steps == 0:
            self._write({"step": trainer.global_step, **metrics})

    def on_eval_end(self, trainer, metrics):
        self._write({"step": trainer.global_step, **metrics})


class JSONLLogger(Callback):
    def __init__(self, a: LoggerConfig):
        self.path = Path(a.path if a.path != "training_log.csv" else "training_log.jsonl")

    def _write(self, row: dict):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def on_step_end(self, trainer, metrics):
        if trainer.global_step % trainer.cfg.log_every_steps == 0:
            self._write({"step": trainer.global_step, "phase": "train", **metrics})

    def on_eval_end(self, trainer, metrics):
        self._write({"step": trainer.global_step, "phase": "eval", **metrics})


class GradientMonitor(Callback):
    def __init__(self, a: GradientMonitorConfig):
        self.a = a
        self.history: list[dict[str, float]] = []

    def on_before_step(self, trainer, key):
        if trainer.global_step % self.a.every_n_steps:
            return
        norms = {n: float(p.grad.norm()) for n, p in trainer.model.named_parameters() if p.grad is not None}
        self.history.append(norms)
        top = sorted(norms.items(), key=lambda kv: -kv[1])[: self.a.top_k]
        trainer.log("Größte Gradienten: " + ", ".join(f"{n}={v:.3g}" for n, v in top), "detail")


class TimeLimit(Callback):
    def __init__(self, a: TimeLimitConfig):
        self.a, self.start = a, 0.0

    def on_train_start(self, trainer):
        self.start = time.time()

    def on_batch_end(self, trainer):              # nach jedem Batch – greift auch, wenn Schritte misslingen
        if not trainer.should_stop and (time.time() - self.start) / 60 > self.a.max_minutes:
            trainer.log("Zeitlimit erreicht – Training wird beendet.")
            trainer.should_stop = True
            trainer.stop_reason = "time_limit"


class GradualUnfreeze(Callback):
    def __init__(self, a: GradualUnfreezeConfig):
        self.a = a

    def _apply(self, trainer, n_open: int):
        open_patterns = [re.compile(p) for p in self.a.patterns[:n_open]]
        all_patterns = [re.compile(p) for p in self.a.patterns]
        for name, p in trainer.model.named_parameters():
            if any(r.search(name) for r in all_patterns):
                p.requires_grad_(any(r.search(name) for r in open_patterns))

    def on_train_start(self, trainer):
        self._apply(trainer, 1)

    def on_epoch_end(self, trainer, epoch, metrics):
        n = 1 + (epoch + 1) // self.a.every_epochs
        self._apply(trainer, n)


class SWA(Callback):
    """Gleichgewichteter Mittelwert der Gewichte in der späten Trainingsphase (Izmailov et al. 2018)."""

    final_kind = "swa"

    def __init__(self, a: SWAConfig):
        self.a, self.avg, self.n = a, None, 0

    def final_available(self) -> bool:
        return self.a.apply_at_end and self.avg is not None

    def state_dict(self) -> dict:
        return {"avg": [t.cpu() for t in self.avg] if self.avg is not None else None, "n": self.n}

    def load_state_dict(self, state: dict) -> None:
        self.avg, self.n = state.get("avg"), state.get("n", 0)

    def on_step_end(self, trainer, metrics):
        if trainer.global_step < self.a.start_fraction * max(1, trainer.total_steps):
            return
        if trainer.global_step % self.a.every_n_steps:
            return
        import torch

        with torch.no_grad():
            params = [p.detach().float() for p in trainer.model.parameters()]
            if self.avg is None:
                self.avg = [p.clone() for p in params]
            elif self.avg[0].device != params[0].device:      # nach resume_from: Mittel liegt noch auf der CPU
                self.avg = [a.to(p.device) for a, p in zip(self.avg, params)]
            else:
                for avg, p in zip(self.avg, params):
                    avg.add_(p - avg, alpha=1.0 / (self.n + 1))
        self.n += 1

    def on_train_end(self, trainer):
        if getattr(trainer, "final_weights", "swa") != "swa" or not self.final_available():
            return
        import torch

        with torch.no_grad():
            for p, avg in zip(trainer.model.parameters(), self.avg):
                p.copy_(avg.to(p.device, p.dtype))
        bn = _update_batchnorm(trainer)
        trainer.log(f"SWA: Mittel aus {self.n} Gewichtsständen übernommen" +
                    (f", BatchNorm-Statistiken aus {bn} Batches neu bestimmt." if bn else "."))


def _update_batchnorm(trainer: Any, max_batches: int = 200) -> int:
    """BatchNorm-Statistiken für gemittelte Gewichte neu bestimmen (wie ``torch.optim.swa_utils.update_bn``)."""
    import torch
    from torch import nn

    from .data_utils import to_device

    norms = [m for m in trainer.model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
             and m.track_running_stats]
    loader = getattr(trainer, "train_loader", None)
    if not norms or loader is None:
        return 0
    momenta = {m: m.momentum for m in norms}
    was = trainer.model.training
    for m in norms:
        m.reset_running_stats()
        m.momentum = None                          # kumulativer Mittelwert über alle Batches
    trainer.model.train()
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = trainer._cast(to_device(batch, trainer.device))
            inputs = batch["inputs"] if isinstance(batch, dict) else batch
            from .paradigms import call_model

            with trainer.autocast():
                call_model(trainer.model, inputs, attention_mask=batch.get("attention_mask") if isinstance(
                    batch, dict) else None)
            n += 1
            if n >= max_batches:
                break
    for m, mom in momenta.items():
        m.momentum = mom
    trainer.model.train(was)
    return n


class LISA(Callback):
    """Nur wenige, zufällig wechselnde Blöcke trainieren; Optimierer-Zustände der anderen freigeben."""

    def __init__(self, a: LISAConfig):
        self.a = a
        self.blocks: list = []
        self.original: dict[int, bool] = {}
        self.active: list[int] = []
        self.history: list[list[int]] = []

    def on_train_start(self, trainer):
        import random as _random

        self.rng = _random.Random(self.a.seed)
        model = getattr(trainer.model, "_orig_mod", trainer.model)
        self.blocks = model.checkpointable_blocks() if hasattr(model, "checkpointable_blocks") else []
        if not self.blocks:
            trainer.log("LISA: Modell meldet keine Blöcke – Callback ohne Wirkung.")
            return
        in_blocks = {id(p) for b in self.blocks for p in b.parameters()}
        rx = re.compile(self.a.always_trainable) if self.a.always_trainable else None
        for name, p in model.named_parameters():
            self.original[id(p)] = p.requires_grad
            if id(p) not in in_blocks and p.requires_grad and not (rx and rx.search(name)):
                p.requires_grad_(False)          # alles außerhalb der Blöcke außer 'always_trainable' einfrieren
        self._sample(trainer)

    def _sample(self, trainer):
        n = min(self.a.active_blocks, len(self.blocks))
        self.active = sorted(self.rng.sample(range(len(self.blocks)), n))
        self.history.append(self.active)
        for i, block in enumerate(self.blocks):
            on = i in self.active
            for p in block.parameters():
                if self.original.get(id(p), False):
                    p.requires_grad_(on)
                    if not on:
                        p.grad = None
                        for opt in trainer.optimizers.values():
                            opt.state.pop(p, None)       # Optimierer-Zustand freigeben
        trainer.log(f"LISA: trainierbare Blöcke {self.active}", "detail")

    def on_step_end(self, trainer, metrics):
        if self.blocks and trainer.global_step % self.a.every_n_steps == 0:
            self._sample(trainer)

    def on_train_end(self, trainer):
        model = getattr(trainer.model, "_orig_mod", trainer.model)
        for p in model.parameters():
            if id(p) in self.original:
                p.requires_grad_(self.original[id(p)])


R = CALLBACKS.register
R("early_stopping", lambda a: EarlyStopping(a), config=EarlyStoppingConfig, tooltip=T(
    "Training beenden, wenn sich die Validierung nicht mehr verbessert.", "Gegen Überanpassung, spart Zeit.",
    "Fast jedes überwachte Training."))
R("checkpoint", lambda a: Checkpoint(a), config=CheckpointConfig, tooltip=T(
    "Modell regelmäßig bzw. bei Verbesserung speichern.", "Fortsetzen nach Abbrüchen, bestes Modell behalten.",
    "Längere Trainings."))
R("csv_logger", lambda a: CSVLogger(a), config=LoggerConfig, tooltip=T(
    "Metriken als CSV protokollieren.", "Auswertung in Tabellenkalkulation/Pandas.", "Analyse."))
R("jsonl_logger", lambda a: JSONLLogger(a), config=LoggerConfig, tooltip=T(
    "Metriken als JSON-Zeilen protokollieren.", "Maschinenlesbar, robust.", "Analyse, Dashboards."))
R("gradient_monitor", lambda a: GradientMonitor(a), config=GradientMonitorConfig, level=Level.ADVANCED, tooltip=T(
    "Gradienten-Normen je Parameter überwachen.", "Findet explodierende/verschwindende Gradienten.", "Debugging."))
R("time_limit", lambda a: TimeLimit(a), config=TimeLimitConfig, tooltip=T(
    "Training nach fester Zeit beenden.", "Zeitbudgets einhalten.", "Cluster, Experimente."))
R("swa", lambda a: SWA(a), config=SWAConfig, level=Level.ADVANCED, tooltip=T(
    "Stochastic Weight Averaging: Gewichte der späten Trainingsphase mitteln.",
    "Flachere Minima, bessere Generalisierung – fast ohne Mehrkosten.", "Bild-/Tabellenmodelle, lange Trainings."))
R("lisa", lambda a: LISA(a), config=LISAConfig, level=Level.ADVANCED, tooltip=T(
    "LISA: immer nur wenige, zufällig wechselnde Blöcke trainieren.",
    "Spart Gradienten- und Optimierer-Speicher fast wie LoRA, trainiert aber die vollen Gewichte.",
    "Feintuning großer Modelle, wenn das volle Training nicht in den Speicher passt."))
R("gradual_unfreeze", lambda a: GradualUnfreeze(a), config=GradualUnfreezeConfig, level=Level.EXPERIMENTAL, tooltip=T(
    "Schichten schrittweise auftauen.", "Schonendes Feintuning.", "Transfer-Learning (ULMFiT)."))
