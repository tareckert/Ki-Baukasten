"""
ki_baukasten.training.autopilot
===============================

**Selbstoptimierung während des Trainings** – Regler (Registry ``controller``), die Einstellungen *zur Laufzeit*
nachführen, statt sie einmal vorher festzulegen: Lernrate, Gradienten-Begrenzung, Regularisierung, effektive
Batchgröße, Gewichte mehrerer Verluste, Stabilität – und aussichtslose Läufe früh beenden.

    projekt.set("training.autopilot.controllers", ["lr_plateau", "auto_clip", "nan_backoff"])
    projekt.technique("autopilot")        # oder: empfohlene Auswahl auf einmal
    ergebnis = projekt.train()
    for a in ergebnis.adjustments:        # jede Anpassung: Schritt, Regler, Einstellung, alt → neu, Grund
        print(a)

=========================  ===================================================================================
Regler                     Was er nachführt
=========================  ===================================================================================
``lr_plateau``             Lernrate senken, wenn sich die beobachtete Kennzahl nicht mehr verbessert (auf Wunsch
                           auch wieder anheben, solange es stetig besser wird) – auf jeden Zeitplan aufgesetzt
``lr_hypergradient``       Lernrate je Schritt aus der Richtung aufeinanderfolgender Gradienten (Hypergradient,
                           Baydin et al. 2018): gleiche Richtung → größer, Zickzack → kleiner
``auto_clip``              Gradienten-Grenze aus dem Perzentil der bisherigen Normen (AutoClip, Seetharaman 2020)
``regularization_adapt``   Dropout und Weight Decay nach der Generalisierungslücke (Validierung − Training)
``batch_growth``           Effektive Batchgröße wachsen lassen statt die Lernrate zu senken (Smith et al. 2017)
``loss_balance``           Gewichte mehrerer Verluste ausgleichen (nach Größe oder Lerntempo, DWA)
``nan_backoff``            Nach NaN-Schritten oder Verlust-Spitzen die Lernrate senken, danach schrittweise zurück
``stop_hopeless``          Aussichtslose oder divergierende Läufe früh beenden (spart Rechenzeit)
=========================  ===================================================================================

Grundsätze
----------
* **Die Konfiguration bleibt unverändert.** Regler wirken nur auf den laufenden Trainer: Lernraten der Optimierer-
  Gruppen samt Basis des Zeitplans, ``trainer.live`` (Clipping, Akkumulation), Kopien der Verlust-Gewichte und die
  Dropout-Raten der Module (nach dem Training wieder wie eingestellt). Ein neuer ``train()``-Aufruf beginnt wieder
  bei den eingestellten Werten.
* **Nachvollziehbar.** Jede Änderung steht in ``trainer.adjustments`` und im ``TrainResult`` (``adjustments``,
  ``summary()``) – auf Wunsch auch im Protokoll (``training.autopilot.log_adjustments``).
* **Begrenzt.** Jeder Regler hat Unter- und Obergrenzen und Wartezeiten; ``training.autopilot.max_adjustments``
  begrenzt die Gesamtzahl, ``start_step`` schützt die Aufwärmphase, ``lr_min_scale``/``lr_max_scale`` begrenzen den
  Gesamtfaktor aller Regler auf die Lernrate.
* **Kombinierbar.** Mehrere Regler dürfen dieselbe Größe ändern (z. B. die Lernrate): ihre Faktoren multiplizieren
  sich, die Gesamtgrenzen gelten trotzdem.

Eigene Regler: von ``Controller`` ableiten (Einhängepunkte wie bei ``Callback``), Änderungen über
``self.scale_lr(...)`` bzw. ``trainer.record_adjustment(...)`` melden und mit ``register("controller", ...)``
anmelden.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Any

import torch
from torch import nn

from ..core import BaseConfig, ComponentListParam, Level, Param, T, create_registry
from .callbacks import Callback, MonitorConfig, _better

CONTROLLERS = create_registry(
    "controller",
    "Regler (Selbstoptimierung)",
    T(
        "Regler, die Einstellungen während des Trainings selbst nachführen.",
        "Passen Lernrate, Clipping, Regularisierung, Batchgröße und Verlust-Gewichte an den Verlauf an.",
        "Wenn feste Werte schwer zu wählen sind oder sich der Bedarf im Lauf ändert.",
    ),
    context_doc="factory(args) -> Controller (Callback mit Zugriff auf den Trainer)",
)


class AutopilotConfig(BaseConfig):
    __title__ = "Selbstoptimierung (Autopilot)"
    __tooltip__ = T(
        "Regler, die Einstellungen während des Trainings selbst nachführen.",
        "Feste Werte passen selten über den ganzen Lauf; Regler reagieren auf Stillstand, Überanpassung, "
        "Instabilität.",
        "Neue Aufgaben, automatische Systeme, lange Läufe.",
    )
    controllers = ComponentListParam("controller", tooltip=T(
        "Aktive Regler (lr_plateau, lr_hypergradient, auto_clip, regularization_adapt, batch_growth, loss_balance, "
        "nan_backoff, stop_hopeless).",
        "Jeder Regler beobachtet den Verlauf und passt eine Größe an.",
        "Empfohlene Auswahl: Technik 'autopilot' bzw. Trainingsart 'selbstoptimierend'."))
    start_step = Param(0, min=0, active_if="_.controllers != []", tooltip=T(
        "Vor diesem Schritt ändert kein Regler etwas.", "Schützt die Aufwärmphase (Warmup, erste Statistiken).",
        "0; bei langem Warmup = Warmup-Schritte."))
    max_adjustments = Param(None, type=int, min=0, nullable=True, active_if="_.controllers != []", tooltip=T(
        "Höchstzahl protokollierter Anpassungen je Lauf (None = unbegrenzt); danach bleibt alles, wie es ist.",
        "Begrenzt, wie stark sich ein Lauf von der Einstellung entfernen kann.", "None; vorsichtig: 5–20."))
    lr_min_scale = Param(0.01, min=1e-6, max=1.0, level=Level.ADVANCED, active_if="_.controllers != []", tooltip=T(
        "Untergrenze des Gesamtfaktors aller Regler auf die Lernrate (relativ zum Zeitplan).",
        "Verhindert, dass Regler die Lernrate praktisch auf null drücken.", "0.01."))
    lr_max_scale = Param(10.0, min=1.0, level=Level.ADVANCED, active_if="_.controllers != []", tooltip=T(
        "Obergrenze des Gesamtfaktors aller Regler auf die Lernrate.", "Schützt vor Divergenz durch Anheben.", "10."))
    log_adjustments = Param(True, active_if="_.controllers != []", tooltip=T(
        "Jede Anpassung im Protokoll melden.", "Man sieht sofort, was der Autopilot tut.", "an."))
    restore_modules = Param(True, level=Level.ADVANCED, active_if="_.controllers != []", tooltip=T(
        "Geänderte Modul-Werte (Dropout-Raten) nach dem Training auf die Einstellung zurücksetzen.",
        "Das Modell entspricht danach wieder seiner Konfiguration (Speichern/Laden identisch).", "an."))


# ===========================================================================
# Basis
# ===========================================================================

class Controller(Callback):
    """Basis aller Regler: Einhängepunkte wie ``Callback`` + Hilfen zum Anpassen und Protokollieren."""

    #: Registry-Name (wird beim Registrieren gesetzt) – erscheint im Anpassungsprotokoll.
    key = "controller"

    def __init__(self, a: BaseConfig | None = None):
        self.a = a

    # ---- Grenzen
    @staticmethod
    def allowed(trainer: Any) -> bool:
        """Darf jetzt angepasst werden? (Aufwärmphase, Höchstzahl)"""
        ap = getattr(trainer.cfg, "autopilot", None)
        if ap is None:
            return True
        if trainer.global_step < ap.start_step:
            return False
        return ap.max_adjustments is None or len(trainer.adjustments) < ap.max_adjustments

    def record(self, trainer: Any, setting: str, old: Any, new: Any, reason: str) -> None:
        trainer.record_adjustment(self.key, setting, old, new, reason)

    # ---- Lernrate
    @staticmethod
    def current_lr(trainer: Any) -> float:
        opt = trainer.optimizers.get(trainer.paradigm.primary_key) or next(iter(trainer.optimizers.values()))
        return float(max(float(g["lr"]) for g in opt.param_groups))

    @staticmethod
    def base_lr(trainer: Any) -> float:
        """Grund-Lernrate des Zeitplans (unabhängig von Aufwärmen und Abklingen) – ohne Zeitplan die aktuelle.
        Das Anpassungsprotokoll zeigt diese Werte: am Ende eines Cosinus-Zeitplans ist die *aktuelle* Lernrate fast 0,
        ihre Änderung wäre dort nicht zu erkennen."""
        key = trainer.paradigm.primary_key
        sched = trainer.schedulers.get(key) or next(iter(trainer.schedulers.values()), None)
        base = getattr(getattr(sched, "inner", sched), "base_lrs", None)
        return float(max(base)) if base else Controller.current_lr(trainer)

    def scale_lr(self, trainer: Any, factor: float, reason: str, report: bool = True) -> float:
        """Lernrate aller Optimierer um ``factor`` ändern – auch die Basis des Zeitplans (sonst setzte der nächste
        Zeitplan-Schritt sie zurück). Gesamtfaktor bleibt in ``[lr_min_scale, lr_max_scale]``. Rückgabe: wirklich
        angewandter Faktor (1.0 = nichts geändert). ``report=False``: still anpassen (der Regler meldet selbst
        zusammengefasst, z. B. bei vielen kleinen Schritten)."""
        ap = getattr(trainer.cfg, "autopilot", None)
        lo, hi = (ap.lr_min_scale, ap.lr_max_scale) if ap is not None else (0.0, math.inf)
        scale = float(trainer.live.get("lr_scale", 1.0))
        target = min(hi, max(lo, scale * factor))
        applied = target / scale if scale > 0 else 1.0
        if abs(applied - 1.0) < 1e-9:
            return 1.0
        old = self.base_lr(trainer)
        apply_lr_factor(trainer, applied)
        trainer.live["lr_scale"] = target
        if report:
            self.record(trainer, "lr", old, self.base_lr(trainer), reason)
        return applied


def apply_lr_factor(trainer: Any, factor: float) -> None:
    """Multipliziert die Lernrate aller Optimierer-Gruppen und die Basis ihrer Zeitpläne mit ``factor``."""
    for key, opt in trainer.optimizers.items():
        sched = trainer.schedulers.get(key)
        inner = getattr(sched, "inner", sched)
        if inner is not None and hasattr(inner, "base_lrs"):
            inner.base_lrs = [b * factor for b in inner.base_lrs]
        for g in opt.param_groups:
            g["lr"] = g["lr"] * factor
            if "initial_lr" in g:
                g["initial_lr"] = g["initial_lr"] * factor


def _train_loss(trainer: Any, first: bool = False) -> float | None:
    """Jüngster (``first=True``: erster) gemittelter Trainingsverlust aus dem Protokoll – ohne zusätzliche
    Synchronisation."""
    for row in (trainer.history if first else reversed(trainer.history)):
        v = row.get("loss")
        if isinstance(v, (int, float)) and not any(k.startswith(("val_", "test_")) for k in row):
            return float(v) if math.isfinite(float(v)) else None
    return None


class _Plateau:
    """Merkt sich den besten Wert einer Kennzahl und zählt Prüfungen ohne Verbesserung."""

    def __init__(self, mode: str, threshold: float, monitor: str):
        self.mode, self.threshold, self.monitor = mode, threshold, monitor
        self.best: float | None = None
        self.bad = 0
        self.good = 0

    def update(self, value: float) -> bool:
        """``True`` = verbessert. Relativ: besser um mehr als ``threshold`` · |bester Wert|."""
        delta = abs(self.best) * self.threshold if self.best is not None else 0.0
        if _better(value, self.best, self.mode, delta, self.monitor):
            self.best = value
            self.bad = 0
            self.good += 1
            return True
        self.bad += 1
        self.good = 0
        return False

    def state_dict(self) -> dict:
        return {"best": self.best, "bad": self.bad, "good": self.good}

    def load_state_dict(self, s: dict) -> None:
        self.best, self.bad, self.good = s.get("best"), s.get("bad", 0), s.get("good", 0)


class _MonitorMixin:
    """Kennzahl aus Validierung; ohne Validierung alle ``check_every_steps`` der Trainingsverlust."""

    def _setup_monitor(self) -> None:
        a = self.a
        self.plateau = _Plateau(a.mode, a.threshold, a.monitor)
        self.cool = 0
        self._saw_eval = False

    def _check_every(self, trainer: Any) -> int:
        n = getattr(self.a, "check_every_steps", None)
        return int(n) if n else max(1, trainer.cfg.log_every_steps) * 5

    def on_eval_end(self, trainer: Any, metrics: dict) -> None:
        value = metrics.get(self.a.monitor)
        if value is None and self.a.monitor != "val_loss":
            value = metrics.get("val_loss")
        if value is None or not math.isfinite(float(value)):
            return
        self._saw_eval = True
        self._observe(trainer, float(value))

    def on_step_end(self, trainer: Any, metrics: dict) -> None:
        if self._saw_eval or trainer.val_data is not None or trainer.global_step % self._check_every(trainer):
            return
        value = _train_loss(trainer)
        if value is not None:
            self.plateau.mode, self.plateau.monitor = "min", "Trainingsverlust"
            self._observe(trainer, value)

    def state_dict(self) -> dict:
        return {"plateau": self.plateau.state_dict(), "cool": self.cool, "saw_eval": self._saw_eval}

    def load_state_dict(self, s: dict) -> None:
        self.plateau.load_state_dict(s.get("plateau", {}))
        self.cool, self._saw_eval = s.get("cool", 0), s.get("saw_eval", False)


# ===========================================================================
# lr_plateau
# ===========================================================================

class PlateauControlConfig(MonitorConfig):
    patience = Param(3, min=1, tooltip=T(
        "Prüfungen ohne Verbesserung, bevor die Lernrate sinkt.", "Geduld gegen Rauschen.", "2–5."))
    factor = Param(0.5, min=0.01, max=0.99, search=None, tooltip=T(
        "Faktor beim Senken.", "Kleiner = stärkere Schritte.", "0.3–0.7."))
    threshold = Param(1e-3, min=0.0, level=Level.ADVANCED, tooltip=T(
        "Relative Mindestverbesserung, die als Verbesserung zählt.", "Ignoriert Rauschen.", "1e-3."))
    cooldown = Param(1, min=0, level=Level.ADVANCED, tooltip=T(
        "Prüfungen Pause nach jeder Änderung.", "Der Effekt einer Änderung braucht Zeit.", "1–2."))
    increase_factor = Param(1.0, min=1.0, max=3.0, level=Level.ADVANCED, tooltip=T(
        "Faktor zum Anheben, wenn es mehrere Prüfungen in Folge besser wird (1.0 = nie anheben).",
        "Zu vorsichtige Lernraten werden wieder schneller.", "1.0; mutig: 1.2."))
    increase_after = Param(3, min=1, level=Level.ADVANCED, active_if="_.increase_factor > 1.0", tooltip=T(
        "Verbesserungen in Folge vor dem Anheben.", "Nur bei stabil gutem Verlauf anheben.", "3–5."))
    check_every_steps = Param(None, type=int, min=1, nullable=True, level=Level.ADVANCED, tooltip=T(
        "Ohne Validierung: alle n Schritte den Trainingsverlust prüfen (None = 5 × log_every_steps).",
        "Auch Läufe ohne Validierungsdaten profitieren.", "None."))


class LRPlateau(_MonitorMixin, Controller):
    def __init__(self, a: PlateauControlConfig):
        super().__init__(a)
        self._setup_monitor()

    def _observe(self, trainer: Any, value: float) -> None:
        improved = self.plateau.update(value)
        if self.cool > 0:
            self.cool -= 1
            return
        if not self.allowed(trainer):
            return
        a = self.a
        if not improved and self.plateau.bad >= a.patience:
            if self.scale_lr(trainer, a.factor, f"{self.plateau.monitor} seit {self.plateau.bad} Prüfungen ohne "
                                                 f"Verbesserung (bester Wert {self.plateau.best:.4g})") != 1.0:
                self.cool = a.cooldown
            self.plateau.bad = 0
        elif improved and a.increase_factor > 1.0 and self.plateau.good >= a.increase_after:
            if self.scale_lr(trainer, a.increase_factor,
                             f"{self.plateau.good} Verbesserungen in Folge – Lernrate darf größer sein") != 1.0:
                self.cool = a.cooldown
            self.plateau.good = 0


# ===========================================================================
# lr_hypergradient
# ===========================================================================

class HypergradientConfig(BaseConfig):
    beta = Param(0.02, min=0.0, max=0.5, tooltip=T(
        "Anpassungsrate: Lernrate × (1 + beta · Kosinus aufeinanderfolgender Gradienten).",
        "Gleiche Richtung → größere Schritte, Zickzack → kleinere.", "0.01–0.05."))
    every = Param(10, min=1, tooltip=T(
        "Alle n Schritte anpassen (dazwischen wird der Kosinus gemittelt).",
        "Glättet Rauschen und spart Synchronisationen.", "5–20."))
    sample = Param(1024, min=16, level=Level.ADVANCED, tooltip=T(
        "Stichprobe je Parameter-Tensor für den Kosinus (feste Zufallspositionen).",
        "Wenig Speicher auch bei großen Modellen.", "512–4096."))
    min_scale = Param(0.1, min=1e-4, max=1.0, level=Level.ADVANCED, tooltip=T(
        "Untergrenze dieses Reglers (Faktor auf die Lernrate).", "Begrenzt das Absenken.", "0.1."))
    max_scale = Param(10.0, min=1.0, level=Level.ADVANCED, tooltip=T(
        "Obergrenze dieses Reglers.", "Begrenzt das Anheben.", "3–10."))
    warmup_steps = Param(20, min=0, level=Level.ADVANCED, tooltip=T(
        "Erst nach so vielen Schritten anpassen.", "Die ersten Gradienten sind wenig aussagekräftig.", "20."))
    report_change = Param(0.1, min=0.0, level=Level.ADVANCED, tooltip=T(
        "Erst protokollieren, wenn sich der Faktor seit der letzten Meldung um mehr als diesen Anteil geändert hat.",
        "Viele kleine Schritte erscheinen als eine Meldung.", "0.1."))


class LRHypergradient(Controller):
    """Multiplikative Hypergradient-Regel (Baydin et al. 2018, vereinfacht: Kosinus der Gradienten)."""

    def __init__(self, a: HypergradientConfig):
        super().__init__(a)
        self._idx: dict[int, torch.Tensor] = {}
        self._prev: torch.Tensor | None = None
        self._acc: torch.Tensor | None = None
        self._n = 0
        self.scale = 1.0
        self.reported = 1.0

    def _vector(self, params: list[nn.Parameter]) -> torch.Tensor | None:
        parts = []
        for p in params:
            idx = self._idx.get(id(p))
            if idx is None:
                n = p.numel()
                gen = torch.Generator().manual_seed(len(self._idx) + 1)
                idx = (torch.randperm(n, generator=gen)[: self.a.sample] if n > self.a.sample
                       else torch.arange(n)).to(p.device)
                self._idx[id(p)] = idx
            g = p.grad
            parts.append(torch.zeros(idx.numel(), device=p.device) if g is None else
                         g.detach().reshape(-1).index_select(0, idx).float())
        if not parts:
            return None
        dev = parts[0].device
        return torch.cat([t.to(dev) for t in parts])

    def on_before_step(self, trainer: Any, key: str) -> None:
        if key != trainer.paradigm.primary_key and len(trainer.optimizers) > 1:
            return
        v = self._vector(trainer.group_params[key])
        if v is None:
            return
        prev, self._prev = self._prev, v
        if prev is None or prev.shape != v.shape:
            return
        cos = torch.nn.functional.cosine_similarity(v, prev.to(v.device), dim=0, eps=1e-12)
        self._acc = cos if self._acc is None else self._acc + cos
        self._n += 1
        a = self.a
        if self._n < a.every:
            return
        mean = float(self._acc) / self._n           # eine Synchronisation alle ``every`` Schritte
        self._acc, self._n = None, 0
        if trainer.global_step < a.warmup_steps or not math.isfinite(mean) or not self.allowed(trainer):
            return
        factor = 1.0 + a.beta * mean
        target = min(a.max_scale, max(a.min_scale, self.scale * factor))
        factor = target / self.scale
        if abs(factor - 1.0) < 1e-4:
            return
        self.scale *= self.scale_lr(trainer, factor, "", report=False)
        if abs(self.scale / self.reported - 1.0) > a.report_change:
            # Faktor statt Lernrate melden: der Zeitplan ändert die Lernrate zwischen zwei Meldungen ohnehin
            self.record(trainer, "lr_faktor", self.reported, self.scale,
                        f"Hypergradient (Kosinus aufeinanderfolgender Gradienten zuletzt {mean:+.2f}); "
                        f"Lernrate jetzt {self.current_lr(trainer):.3g}")
            self.reported = self.scale

    def state_dict(self) -> dict:
        return {"scale": self.scale, "reported": self.reported}

    def load_state_dict(self, s: dict) -> None:
        self.scale = float(s.get("scale", 1.0))
        self.reported = float(s.get("reported", self.scale))


# ===========================================================================
# auto_clip
# ===========================================================================

class AutoClipConfig(BaseConfig):
    percentile = Param(90.0, min=1.0, max=100.0, tooltip=T(
        "Perzentil der bisherigen Gradientennormen als Grenze.",
        "90 = nur Ausreißer begrenzen; 10 (AutoClip-Originalwert) = stark glätten.", "90; stark: 10–25."))
    window = Param(1000, min=10, level=Level.ADVANCED, tooltip=T(
        "So viele jüngste Normen bilden die Grundlage.", "Folgt Veränderungen im Lauf.", "500–2000."))
    warmup_steps = Param(25, min=1, level=Level.ADVANCED, tooltip=T(
        "Erst nach so vielen gemessenen Normen begrenzen (vorher gilt die Einstellung).",
        "Die Grenze braucht genug Werte.", "25."))
    update_every = Param(10, min=1, level=Level.ADVANCED, tooltip=T(
        "Grenze alle n Schritte neu berechnen.", "Spart Rechenzeit.", "10."))
    min_norm = Param(1e-4, min=0.0, level=Level.ADVANCED, tooltip=T(
        "Kleinste erlaubte Grenze.", "Verhindert ein Abwürgen des Lernens.", "1e-4."))
    report_change = Param(0.25, min=0.0, level=Level.ADVANCED, tooltip=T(
        "Grenze nur protokollieren, wenn sie sich relativ um mehr als diesen Anteil ändert.",
        "Hält das Anpassungsprotokoll kurz.", "0.25."))


class AutoClip(Controller):
    def __init__(self, a: AutoClipConfig):
        super().__init__(a)
        self.norms: deque[float] = deque(maxlen=a.window)
        self.reported: float | None = None

    def on_train_start(self, trainer: Any) -> None:
        mode = trainer.cfg.gradient_clipping.mode
        if mode != "norm" and trainer.live.get("clip_mode") != "norm":
            trainer.live["clip_mode"] = "norm"
            trainer.live.setdefault("max_norm", math.inf)        # erst messen, dann begrenzen
            self.record(trainer, "gradient_clipping.mode", mode, "norm",
                        "auto_clip braucht die Gesamtnorm der Gradienten")

    def on_step_end(self, trainer: Any, metrics: dict) -> None:
        gn = getattr(trainer, "_last_grad_norm", None)
        if gn is None or not math.isfinite(gn):
            return
        self.norms.append(float(gn))
        a = self.a
        if len(self.norms) < a.warmup_steps or trainer.global_step % a.update_every or not self.allowed(trainer):
            return
        values = sorted(self.norms)
        pos = (len(values) - 1) * a.percentile / 100.0
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        limit = max(a.min_norm, values[lo] + (values[hi] - values[lo]) * (pos - lo))
        old = trainer.live.get("max_norm", trainer.cfg.gradient_clipping.max_norm)
        trainer.live["max_norm"] = limit
        if self.reported is None or abs(limit - self.reported) > a.report_change * max(self.reported, 1e-12):
            self.record(trainer, "gradient_clipping.max_norm", old, limit,
                        f"{a.percentile:g}. Perzentil von {len(values)} Gradientennormen")
            self.reported = limit

    def state_dict(self) -> dict:
        return {"norms": list(self.norms), "reported": self.reported}

    def load_state_dict(self, s: dict) -> None:
        self.norms.extend(s.get("norms", []))
        self.reported = s.get("reported")


# ===========================================================================
# regularization_adapt
# ===========================================================================

def dropout_modules(model: nn.Module) -> list[nn.Module]:
    """Alle Dropout-artigen Module (``nn.Dropout*`` und eigene Klassen mit ``Dropout`` im Namen und Rate ``p``)."""
    return [m for m in model.modules() if isinstance(m, nn.modules.dropout._DropoutNd)
            or ("Dropout" in type(m).__name__ and isinstance(getattr(m, "p", None), float))]


class RegularizationAdaptConfig(BaseConfig):
    high_gap = Param(0.15, min=0.0, tooltip=T(
        "Relative Lücke (Validierung − Training) / Training, ab der mehr regularisiert wird.",
        "Große Lücke = Überanpassung.", "0.1–0.3."))
    low_gap = Param(0.02, min=0.0, tooltip=T(
        "Lücke, unter der wieder weniger regularisiert wird.", "Kleine Lücke = Modell darf mehr lernen.", "0.0–0.05."))
    dropout_step = Param(0.05, min=0.0, max=0.5, tooltip=T(
        "Änderung der Dropout-Rate je Anpassung.", "Kleine Schritte wirken ruhiger.", "0.05."))
    max_dropout = Param(0.5, min=0.0, max=0.95, tooltip=T(
        "Höchste Dropout-Rate.", "Darüber lernt das Modell kaum noch.", "0.5."))
    min_dropout = Param(0.0, min=0.0, max=0.95, level=Level.ADVANCED, tooltip=T(
        "Niedrigste Dropout-Rate.", "Untergrenze beim Lockern.", "0.0."))
    weight_decay_factor = Param(1.5, min=1.0, max=10.0, tooltip=T(
        "Faktor auf Weight Decay je Anpassung (nur Gruppen mit Weight Decay > 0).",
        "Stärkere Gewichtsstrafe bei Überanpassung.", "1.5–2."))
    max_weight_decay = Param(0.5, min=0.0, tooltip=T(
        "Höchster Weight Decay.", "Begrenzt die Strafe.", "0.1–0.5."))
    min_weight_factor = Param(0.1, min=0.0, max=1.0, level=Level.ADVANCED, tooltip=T(
        "Weight Decay sinkt höchstens auf diesen Anteil des eingestellten Werts.", "Untergrenze beim Lockern.", "0.1."))
    cooldown = Param(1, min=0, level=Level.ADVANCED, tooltip=T(
        "Prüfungen Pause nach jeder Änderung.", "Die Wirkung braucht Zeit.", "1."))


class RegularizationAdapt(Controller):
    """Regularisierung nach der Generalisierungslücke: Validierungsverlust deutlich über dem Trainingsverlust →
    Dropout und Weight Decay hoch; kaum Lücke → wieder lockern."""

    def __init__(self, a: RegularizationAdaptConfig):
        super().__init__(a)
        self.cool = 0
        self.original_p: dict[int, float] = {}
        self.original_wd: dict[tuple[str, int], float] = {}

    def on_train_start(self, trainer: Any) -> None:
        found = dropout_modules(trainer.module)
        # Module mit Rate 0 gelten als bewusst abgeschaltet – angepasst werden die aktiven (gibt es keine: alle).
        self.modules = [m for m in found if float(m.p) > 0] or found
        for m in self.modules:
            self.original_p.setdefault(id(m), float(m.p))
        restore = getattr(self, "_restore_p", None)
        if restore and len(restore) == len(self.modules):        # fortgesetzt: Stand aus dem Checkpoint
            for m, value in zip(self.modules, restore):
                m.p = float(value)
        self._restore_p = None
        for key, opt in trainer.optimizers.items():
            for i, g in enumerate(opt.param_groups):
                self.original_wd.setdefault((key, i), float(g.get("weight_decay", 0.0) or 0.0))

    def on_eval_end(self, trainer: Any, metrics: dict) -> None:
        val, train = metrics.get("val_loss"), _train_loss(trainer)
        if val is None or train is None or not math.isfinite(float(val)):
            return
        if self.cool > 0:
            self.cool -= 1
            return
        if not self.allowed(trainer):
            return
        gap = (float(val) - train) / max(abs(train), 1e-8)
        a = self.a
        if gap > a.high_gap:
            changed = self._shift(trainer, +1, f"Lücke {gap:+.1%} > {a.high_gap:.0%} (Überanpassung)")
        elif gap < a.low_gap:
            changed = self._shift(trainer, -1, f"Lücke {gap:+.1%} < {a.low_gap:.0%} (Modell darf mehr lernen)")
        else:
            return
        if changed:
            self.cool = a.cooldown

    def _shift(self, trainer: Any, direction: int, reason: str) -> bool:
        a = self.a
        changed = False
        if self.modules and a.dropout_step > 0:
            old = max(float(m.p) for m in self.modules)
            for m in self.modules:
                m.p = float(min(a.max_dropout, max(a.min_dropout, m.p + direction * a.dropout_step)))
            new = max(float(m.p) for m in self.modules)
            if abs(new - old) > 1e-9:
                self.record(trainer, "dropout", old, new, reason)
                changed = True
        for key, opt in trainer.optimizers.items():
            olds, news = [], []
            for i, g in enumerate(opt.param_groups):
                base = self.original_wd.get((key, i), 0.0)
                wd = float(g.get("weight_decay", 0.0) or 0.0)
                if base <= 0:
                    continue                               # Gruppen ohne Weight Decay (Bias, Norm) bleiben so
                f = a.weight_decay_factor if direction > 0 else 1.0 / a.weight_decay_factor
                new = min(max(a.max_weight_decay, base), max(base * a.min_weight_factor, wd * f))
                if abs(new - wd) > 1e-12:
                    olds.append(wd)
                    news.append(new)
                    g["weight_decay"] = new
            if olds:
                self.record(trainer, f"weight_decay[{key}]", max(olds), max(news), reason)
                changed = True
        return changed

    def on_train_end(self, trainer: Any) -> None:
        ap = getattr(trainer.cfg, "autopilot", None)
        if ap is None or ap.restore_modules:
            for m in getattr(self, "modules", []):
                if id(m) in self.original_p:
                    m.p = self.original_p[id(m)]

    def state_dict(self) -> dict:
        return {"cool": self.cool, "p": [float(m.p) for m in getattr(self, "modules", [])]}

    def load_state_dict(self, s: dict) -> None:
        self.cool = s.get("cool", 0)
        self._restore_p = s.get("p")


# ===========================================================================
# batch_growth
# ===========================================================================

class BatchGrowthConfig(PlateauControlConfig):
    growth = Param(2, min=2, max=8, tooltip=T(
        "Faktor, um den die effektive Batchgröße (Gradienten-Akkumulation) wächst.", "Verdoppeln ist üblich.", "2."))
    max_factor = Param(8, min=2, tooltip=T(
        "Höchster Gesamtfaktor auf die Akkumulation.", "Begrenzt Speicher-/Zeitbedarf je Schritt nicht, aber die "
        "Zahl der Beispiele je Schritt.", "4–16."))
    lr_scaling = Param("keine", choices={
        "keine": "Lernrate bleibt (wirkt wie ein Absenken – so gedacht bei Smith et al.)",
        "wurzel": "Lernrate × √Faktor (adaptive Optimierer)",
        "linear": "Lernrate × Faktor (SGD, lineare Skalierungsregel)"}, tooltip=T(
        "Lernrate beim Wachsen mitziehen?", "Bestimmt, ob das Wachsen die Schrittweite ersetzt.", "keine."))


class BatchGrowth(_MonitorMixin, Controller):
    """Statt die Lernrate zu senken, die effektive Batchgröße erhöhen (Smith et al. 2017): ruhigere Gradienten,
    weniger Optimierungsschritte für dieselben Daten."""

    def __init__(self, a: BatchGrowthConfig):
        super().__init__(a)
        self._setup_monitor()
        self.pending = False

    def _observe(self, trainer: Any, value: float) -> None:
        improved = self.plateau.update(value)
        if self.cool > 0:
            self.cool -= 1
            return
        if not improved and self.plateau.bad >= self.a.patience and self.allowed(trainer):
            self.pending = True                      # sicher erst nach einem vollständigen Schritt umstellen
            self.plateau.bad = 0

    def on_step_end(self, trainer: Any, metrics: dict) -> None:
        super().on_step_end(trainer, metrics)
        if not self.pending or trainer._pending:
            return
        self.pending = False
        a = self.a
        old = int(trainer.live.get("accumulation_factor", 1))
        new = min(a.max_factor, old * a.growth)
        if new == old:
            return
        trainer.live["accumulation_factor"] = new
        for k in list(trainer._micro):
            trainer._micro[k] = 0
        self.record(trainer, "effektive_batchgroesse", old, new,
                    f"{self.plateau.monitor} stagniert – Batch wächst statt Lernrate zu senken")
        f = new / old
        if a.lr_scaling == "linear":
            self.scale_lr(trainer, f, "lineare Skalierung zur größeren Batchgröße")
        elif a.lr_scaling == "wurzel":
            self.scale_lr(trainer, f ** 0.5, "√-Skalierung zur größeren Batchgröße")
        self.cool = a.cooldown

    def state_dict(self) -> dict:
        return {**super().state_dict(), "pending": self.pending}

    def load_state_dict(self, s: dict) -> None:
        super().load_state_dict(s)
        self.pending = s.get("pending", False)


# ===========================================================================
# loss_balance
# ===========================================================================

class LossBalanceConfig(BaseConfig):
    method = Param("groesse", choices={
        "groesse": "jeder Verlust trägt gleich viel bei (Gewicht ∝ 1 / gleitender Mittelwert)",
        "tempo": "langsamer sinkende Verluste bekommen mehr Gewicht (Dynamic Weight Average, Liu et al. 2019)"},
        tooltip=T("Ausgleichsverfahren.", "Ein großer Verlust soll die übrigen nicht übertönen.", "groesse."))
    every = Param(50, min=1, tooltip=T(
        "Gewichte alle n Schritte neu setzen.", "Seltener = ruhiger.", "20–100."))
    smoothing = Param(0.9, min=0.0, max=0.999, level=Level.ADVANCED, tooltip=T(
        "Glättung der gemessenen Verlustwerte (gleitender Mittelwert).", "Unterdrückt Rauschen.", "0.9."))
    temperature = Param(2.0, min=0.1, level=Level.ADVANCED, active_if="_.method == 'tempo'", tooltip=T(
        "Temperatur der Tempo-Gewichtung (größer = gleichmäßiger).", "Wie stark Unterschiede wirken.", "2."))
    max_ratio = Param(10.0, min=1.0, level=Level.ADVANCED, tooltip=T(
        "Größtes Verhältnis zweier Gewichte.", "Kein Verlust wird ganz abgeschaltet.", "10."))


class _Recorder(nn.Module):
    """Hülle um eine Verlustfunktion, die den letzten Wert (ohne Synchronisation) mitschreibt."""

    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn
        self.last: torch.Tensor | None = None

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        out = self.fn(*args, **kwargs)
        if isinstance(out, torch.Tensor) and out.dim() == 0:
            self.last = out.detach().float()
        return out


class LossBalance(Controller):
    def __init__(self, a: LossBalanceConfig):
        super().__init__(a)
        self.ema: list[torch.Tensor | None] = []
        self.prev: list[float] | None = None
        self.prev2: list[float] | None = None
        self.total = 0.0

    def on_train_start(self, trainer: Any) -> None:
        if len(trainer.losses) < 2:
            trainer.log("ℹ Autopilot loss_balance: nur ein Verlust eingestellt – nichts auszugleichen.", "detail")
            return
        # Kopien der Verlust-Einstellungen: die Gewichte der Projekt-Konfiguration bleiben unberührt.
        trainer.losses = [(fn if isinstance(fn, _Recorder) else _Recorder(fn), args.copy())
                          for fn, args in trainer.losses]
        self.total = sum(float(args.weight) for _, args in trainer.losses)
        self.ema = [None] * len(trainer.losses)

    def on_step_end(self, trainer: Any, metrics: dict) -> None:
        if len(self.ema) < 2:
            return
        s = self.a.smoothing
        for i, (fn, _) in enumerate(trainer.losses):
            v = getattr(fn, "last", None)
            if v is not None:
                self.ema[i] = v if self.ema[i] is None else self.ema[i] * s + v * (1 - s)
        if trainer.global_step % self.a.every or any(e is None for e in self.ema) or not self.allowed(trainer):
            return
        values = [max(float(e), 1e-12) for e in self.ema]      # eine Synchronisation alle ``every`` Schritte
        if self.a.method == "tempo":
            self.prev2, self.prev = self.prev, values
            if self.prev2 is None:
                return
            rates = [v / max(p, 1e-12) for v, p in zip(self.prev, self.prev2)]
            raw = [math.exp(r / self.a.temperature) for r in rates]
        else:
            raw = [1.0 / v for v in values]
        top = max(raw)
        raw = [max(r, top / self.a.max_ratio) for r in raw]
        norm = self.total / sum(raw)
        old = [float(args.weight) for _, args in trainer.losses]
        new = [r * norm for r in raw]
        if max(abs(n - o) / max(o, 1e-12) for n, o in zip(new, old)) < 0.05:
            return
        for (_, args), w in zip(trainer.losses, new):
            args.weight = float(w)
        names = [type(getattr(fn, "fn", fn)).__name__ for fn, _ in trainer.losses]
        self.record(trainer, "losses.weight", dict(zip(names, [round(o, 4) for o in old])),
                    dict(zip(names, [round(n, 4) for n in new])),
                    "Verluste nach " + ("Lerntempo" if self.a.method == "tempo" else "Größe") + " ausgeglichen")


# ===========================================================================
# nan_backoff
# ===========================================================================

class NanBackoffConfig(BaseConfig):
    factor = Param(0.5, min=0.01, max=0.99, tooltip=T(
        "Faktor auf die Lernrate nach NaN-Schritten oder Verlust-Spitzen.", "Instabilität kommt meist von zu großen "
        "Schritten.", "0.5."))
    recover_steps = Param(200, min=1, tooltip=T(
        "Gute Schritte in Folge, bevor die Lernrate wieder eine Stufe steigt.", "Nach der Krise zurück zum Plan.",
        "100–500."))
    max_backoffs = Param(6, min=1, level=Level.ADVANCED, tooltip=T(
        "Höchstens so viele Absenk-Stufen.", "Danach regeln nan_policy/max_skipped_steps.", "6."))


class NanBackoff(Controller):
    def __init__(self, a: NanBackoffConfig):
        super().__init__(a)
        self.level = 0
        self.good = 0
        self.mark: tuple[int, int] | None = None

    def on_train_start(self, trainer: Any) -> None:
        self.mark = (trainer.skipped_steps, trainer.loss_spikes)

    def on_batch_end(self, trainer: Any) -> None:
        mark = (trainer.skipped_steps, trainer.loss_spikes)
        if self.mark is None:
            self.mark = mark
        if mark == self.mark:
            return
        nans, spikes = mark[0] - self.mark[0], mark[1] - self.mark[1]
        self.mark = mark
        self.good = 0
        if self.level >= self.a.max_backoffs or not self.allowed(trainer):
            return
        what = ", ".join(x for x in (f"{nans} NaN-Schritt(e)" if nans else "",
                                     f"{spikes} Verlust-Spitze(n)" if spikes else "") if x)
        if self.scale_lr(trainer, self.a.factor, f"{what} – Lernrate gesenkt") != 1.0:
            self.level += 1

    def on_step_end(self, trainer: Any, metrics: dict) -> None:
        if self.level == 0:
            return
        self.good += 1
        if self.good >= self.a.recover_steps and self.allowed(trainer):
            if self.scale_lr(trainer, 1.0 / self.a.factor,
                             f"{self.good} stabile Schritte – Lernrate eine Stufe zurück") != 1.0:
                self.level -= 1
            self.good = 0

    def state_dict(self) -> dict:
        return {"level": self.level, "good": self.good}

    def load_state_dict(self, s: dict) -> None:
        self.level, self.good = s.get("level", 0), s.get("good", 0)


# ===========================================================================
# stop_hopeless
# ===========================================================================

class StopHopelessConfig(BaseConfig):
    check_step = Param(200, min=1, tooltip=T(
        "Ab diesem Schritt prüfen, ob der Lauf aussichtsreich ist.", "Früh genug, um Zeit zu sparen; spät genug für "
        "einen fairen Vergleich.", "100–1000."))
    min_drop = Param(0.01, min=0.0, max=1.0, tooltip=T(
        "Mindest-Rückgang des Trainingsverlusts seit Beginn (Anteil).", "Lernt der Lauf nicht, wird er beendet.",
        "0.01–0.05."))
    diverge_factor = Param(5.0, min=1.0, tooltip=T(
        "Abbruch, wenn der Verlust über das Vielfache des Startwerts steigt.", "Divergenz früh erkennen.", "3–10."))
    every = Param(50, min=1, level=Level.ADVANCED, tooltip=T(
        "Prüfabstand in Schritten.", "Seltener = weniger Aufwand.", "50."))


class StopHopeless(Controller):
    """Beendet Läufe, die nach ``check_step`` Schritten kaum gelernt haben oder divergieren (Abbruchgrund
    ``autopilot``) – spart Rechenzeit, etwa in Suchen und Evolution."""

    def __init__(self, a: StopHopelessConfig):
        super().__init__(a)
        self.start: float | None = None

    def on_step_end(self, trainer: Any, metrics: dict) -> None:
        a = self.a
        if trainer.global_step % a.every and trainer.global_step != 1:
            return
        loss = _train_loss(trainer)
        if loss is None:
            return
        if self.start is None:
            self.start = _train_loss(trainer, first=True)       # erster protokollierter Wert = Ausgangspunkt
            if self.start is None or trainer.global_step < self.a.check_step:
                return
        reason = None
        if loss > a.diverge_factor * max(abs(self.start), 1e-8):
            reason = f"Verlust divergiert ({self.start:.4g} → {loss:.4g})"
        elif trainer.global_step >= a.check_step and self.start - loss < a.min_drop * abs(self.start):
            reason = (f"nach {trainer.global_step} Schritten kaum gelernt ({self.start:.4g} → {loss:.4g}, "
                      f"verlangt −{a.min_drop:.0%})")
        if reason and self.allowed(trainer):
            self.record(trainer, "training", "läuft", "beendet", reason)
            trainer.should_stop = True
            trainer.stop_reason = "autopilot"

    def state_dict(self) -> dict:
        return {"start": self.start}

    def load_state_dict(self, s: dict) -> None:
        self.start = s.get("start")


# ===========================================================================
# Registrierung
# ===========================================================================

def _register(name: str, cls: type, config: type[BaseConfig], tooltip: Any, level: Level = Level.BASIC) -> None:
    def factory(a: BaseConfig) -> Controller:
        ctl = cls(a)
        ctl.key = name
        return ctl

    CONTROLLERS.register(name, factory, config=config, tooltip=tooltip, level=level, tags=("autopilot",))


_register("lr_plateau", LRPlateau, PlateauControlConfig, T(
    "Lernrate senken, wenn die Kennzahl stagniert (optional wieder anheben).",
    "Auf jeden Zeitplan aufsetzbar – fängt zu hohe Lernraten ab.", "Fast immer sinnvoll."))
_register("lr_hypergradient", LRHypergradient, HypergradientConfig, T(
    "Lernrate laufend aus der Gradientenrichtung nachführen (Hypergradient).",
    "Findet die passende Schrittweite selbst.", "Wenn die Lernrate unklar ist; SGD/Adam."), Level.ADVANCED)
_register("auto_clip", AutoClip, AutoClipConfig, T(
    "Gradienten-Grenze aus dem Verlauf der Normen (AutoClip).",
    "Keine feste Clipping-Grenze nötig; fängt Ausreißer ab.", "Instabile Läufe, Transformer."))
_register("regularization_adapt", RegularizationAdapt, RegularizationAdaptConfig, T(
    "Dropout und Weight Decay nach der Generalisierungslücke anpassen.",
    "Mehr Regularisierung bei Überanpassung, weniger, wenn das Modell mehr lernen darf.",
    "Mit Validierungsdaten."))
_register("batch_growth", BatchGrowth, BatchGrowthConfig, T(
    "Effektive Batchgröße bei Stillstand erhöhen statt die Lernrate zu senken.",
    "Ruhigere Gradienten und weniger Schritte für dieselben Daten.", "Lange Läufe."), Level.ADVANCED)
_register("loss_balance", LossBalance, LossBalanceConfig, T(
    "Gewichte mehrerer Verluste automatisch ausgleichen.",
    "Kein Verlust übertönt die anderen; Gewichte muss niemand raten.", "Mit 2+ Verlusten (training.losses)."),
    Level.ADVANCED)
_register("nan_backoff", NanBackoff, NanBackoffConfig, T(
    "Nach NaN-Schritten oder Verlust-Spitzen die Lernrate senken, später zurück.",
    "Rettet instabile Läufe ohne Neustart.", "Fast immer sinnvoll (kostet nichts)."))
_register("stop_hopeless", StopHopeless, StopHopelessConfig, T(
    "Aussichtslose oder divergierende Läufe früh beenden.",
    "Spart Rechenzeit, besonders in Suchen.", "Suchen, Evolution, viele Läufe."))

#: Empfohlene Auswahl (Technik ``autopilot``, Trainingsart ``selbstoptimierend``).
RECOMMENDED = ["lr_plateau", "auto_clip", "nan_backoff", "regularization_adapt"]


def build_controllers(cfg: Any) -> list[Controller]:
    """Regler aus ``training.autopilot.controllers``. Leer und Trainingsart ``selbstoptimierend``: deren Auswahl
    (Standard: ``RECOMMENDED``)."""
    from ..core import ComponentSpec

    ap = getattr(cfg, "autopilot", None)
    specs = list(ap.controllers) if ap is not None else []
    proc = getattr(cfg, "procedure", None)
    if not specs and getattr(proc, "name", None) == "selbstoptimierend":
        names = list(proc.args.controllers) + (["stop_hopeless"] if proc.args.stop_hopeless else [])
        specs = [ComponentSpec.from_value("controller", n) for n in dict.fromkeys(names)]
    return [spec.build() for spec in specs]


__all__ = ["AutopilotConfig", "Controller", "CONTROLLERS", "RECOMMENDED", "apply_lr_factor", "build_controllers",
           "dropout_modules"]
