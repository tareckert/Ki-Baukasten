"""
ki_baukasten.training.result
============================

**Strukturiertes Trainingsergebnis** – was ein automatisches System nach jedem Lauf wissen will, ohne es selbst zu
ermitteln: Endwerte, bester Wert (und wann), Schritte, Wandzeit, Parameterzahl, Rechenaufwand je Beispiel,
**Abbruchgrund**, übersprungene NaN-Schritte, Verlust-Spitzen, eine Zusammenfassung der Lernkurve und den
Fingerabdruck der Daten.

``Project.train()`` gibt ein ``TrainResult`` zurück. Es *ist* weiterhin die Liste der Protokollzeilen (bestehender
Code wie ``[r for r in projekt.train() if "loss" in r]`` läuft unverändert) und trägt zusätzlich die Felder::

    ergebnis = projekt.train()
    print(ergebnis.summary())
    ergebnis.stopped_by         # 'max_steps' · 'epochs' · 'time_limit' · 'early_stopping' · 'nan' · 'user' · 'callback'
    ergebnis.best, ergebnis.best_step, ergebnis.params, ergebnis.macs_per_sample, ergebnis.curve["slope"]
    projekt.last_result          # dasselbe Objekt – auch nach einem Fehler (mit ergebnis.error)

Abbruchgründe
-------------
==================  ====================================================================================
``max_steps``       ``training.max_steps`` erreicht
``epochs``          alle ``training.epochs`` Epochen durchlaufen
``time_limit``      Zeitlimit (``training.max_minutes`` oder Callback ``time_limit``)
``early_stopping``  Kennzahl hat sich lange nicht verbessert (Callback ``early_stopping``)
``nan``             NaN/Inf mit ``nan_policy = 'raise'`` oder zu viele übersprungene Schritte (Training scheitert)
``user``            vom Bediener gestoppt (z. B. Editor „Stopp“)
``callback``        ein anderer Callback hat ``trainer.should_stop`` gesetzt
``autopilot``       Regler ``stop_hopeless`` hat einen aussichtslosen/divergierenden Lauf beendet
==================  ====================================================================================
"""

from __future__ import annotations

import math
from typing import Any


def _numeric(row: dict) -> dict[str, float]:
    return {k: float(v) for k, v in row.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))}


def curve_summary(history: list[dict], key: str = "loss") -> dict[str, float | None]:
    """Lernkurve von ``key``: Start, Ende, Minimum, Steigung je Schritt (kleinste Quadrate), relativer Rückgang."""
    points = [(float(r.get("step", i)), float(r[key])) for i, r in enumerate(history)
              if isinstance(r.get(key), (int, float)) and math.isfinite(float(r[key]))]
    if not points:
        return {"key": key, "start": None, "end": None, "min": None, "slope": None, "drop": None, "points": 0}
    xs, ys = zip(*points)
    n = len(points)
    slope = None
    if n > 1:
        mx, my = sum(xs) / n, sum(ys) / n
        var = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var if var > 0 else 0.0
    start, end = ys[0], ys[-1]
    return {"key": key, "start": start, "end": end, "min": min(ys), "slope": slope,
            "drop": (start - end) / abs(start) if start else None, "points": n}


class TrainResult(list):
    """Protokollzeilen des Trainings (Liste wie bisher) + strukturierte Felder (siehe Modul-Doku)."""

    def __init__(self, history: list[dict] | None = None, **fields: Any):
        super().__init__(history or [])
        self.final: dict[str, float] = fields.get("final", {})
        self.monitor: str | None = fields.get("monitor")
        self.best: float | None = fields.get("best")
        self.best_step: int | None = fields.get("best_step")
        self.steps: int = int(fields.get("steps", 0))
        self.seconds: float = float(fields.get("seconds", 0.0))
        self.params: int = int(fields.get("params", 0))
        self.trainable_params: int = int(fields.get("trainable_params", 0))
        self.macs_per_sample: int | None = fields.get("macs_per_sample")
        self.stopped_by: str | None = fields.get("stopped_by")
        self.nan_steps_skipped: int = int(fields.get("nan_steps_skipped", 0))
        self.loss_spikes: int = int(fields.get("loss_spikes", 0))
        self.curve: dict[str, Any] = fields.get("curve", curve_summary(self))
        self.data_fingerprint: str | None = fields.get("data_fingerprint")
        self.device: str | None = fields.get("device")
        self.error: str | None = fields.get("error")
        #: Anpassungen der Regler (``training.autopilot``): Schritt, Regler, Einstellung, alt, neu, Grund
        self.adjustments: list[dict[str, Any]] = list(fields.get("adjustments") or [])
        #: Was die Trainingsart (``training.procedure``) getan hat – None beim Standard-Lauf
        self.procedure: dict[str, Any] | None = fields.get("procedure")

    @property
    def history(self) -> list[dict]:
        return list(self)

    @property
    def ok(self) -> bool:
        """Training ohne Fehler beendet."""
        return self.error is None

    def as_dict(self, with_history: bool = False) -> dict[str, Any]:
        """Alle Felder als JSON-taugliches Wörterbuch (z. B. für Experiment-Datenbanken)."""
        out = {k: getattr(self, k) for k in ("final", "monitor", "best", "best_step", "steps", "seconds", "params",
                                             "trainable_params", "macs_per_sample", "stopped_by", "nan_steps_skipped",
                                             "loss_spikes", "curve", "data_fingerprint", "device", "error",
                                             "adjustments", "procedure")}
        if with_history:
            out["history"] = self.history
        return out

    def summary(self) -> str:
        """Kurze lesbare Zusammenfassung."""
        from ..core.text import format_number

        lines = [f"Training: {self.steps} Schritte in {self.seconds:.1f} s, beendet durch '{self.stopped_by}'"
                 + (f" – FEHLER: {self.error}" if self.error else "")
                 + (f" (Trainingsart '{self.procedure['name']}')" if self.procedure else ""),
                 f"  Parameter: {format_number(self.params)} (trainierbar {format_number(self.trainable_params)})"
                 + (f", {format_number(self.macs_per_sample)} MACs je Beispiel" if self.macs_per_sample else "")]
        if self.best is not None:
            lines.append(f"  Bestes {self.monitor}: {self.best:.4g} (Schritt {self.best_step})")
        c = self.curve
        if c.get("start") is not None:
            slope = f", Steigung {c['slope']:.3g}/Schritt" if c.get("slope") is not None else ""
            lines.append(f"  Lernkurve {c['key']}: {c['start']:.4g} → {c['end']:.4g} (Minimum {c['min']:.4g}{slope})")
        shown = {k: v for k, v in self.final.items() if k.startswith("val_") or k == "loss"}
        if shown:
            lines.append("  Endwerte: " + ", ".join(f"{k}={v:.4g}" for k, v in list(shown.items())[:8]))
        if self.nan_steps_skipped or self.loss_spikes:
            lines.append(f"  NaN-Schritte übersprungen: {self.nan_steps_skipped}, Verlust-Spitzen: {self.loss_spikes}")
        if self.adjustments:
            by: dict[str, int] = {}
            for a in self.adjustments:
                by[a["controller"]] = by.get(a["controller"], 0) + 1
            lines.append(f"  Autopilot: {len(self.adjustments)} Anpassungen ("
                         + ", ".join(f"{k} {v}×" for k, v in by.items()) + ")")
            for a in self.adjustments[-3:]:
                old, new = (f"{v:.4g}" if isinstance(v, float) else str(v) for v in (a["old"], a["new"]))
                lines.append(f"    Schritt {a['step']}: {a['setting']} {old} → {new} ({a['reason']})")
        return "\n".join(lines)


def _monitor(trainer: Any, history: list[dict]) -> str | None:
    for cb in getattr(trainer, "callbacks", []) or []:
        mon = getattr(getattr(cb, "a", None), "monitor", None)
        if isinstance(mon, str) and any(mon in r for r in history):
            return mon
    for key in ("val_loss", "loss"):
        if any(key in r for r in history):
            return key
    return None


def _example(train_data: Any) -> Any:
    """Ein einzelnes Beispiel (Modell-Eingabe) aus den Trainingsdaten – für den Rechenaufwand je Beispiel."""
    import torch

    if isinstance(train_data, dict):
        x = train_data.get("inputs")
        if isinstance(x, torch.Tensor) and x.dim() > 0 and len(x):
            return x[:1]
        return None
    if isinstance(train_data, torch.Tensor) and train_data.dim() > 0 and len(train_data):
        return train_data[:1]
    return None


def build_result(trainer: Any, history: list[dict], seconds: float, *, train_data: Any = None,
                 fingerprint: str | None = None, error: BaseException | None = None) -> TrainResult:
    """``TrainResult`` aus Trainer, Protokoll und gemessener Zeit."""
    from ..training.metrics import direction

    model = getattr(trainer, "model", None)
    module = getattr(trainer, "module", model)
    params = trainable = 0
    if module is not None:
        params = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    rows = [r for r in history if isinstance(r, dict)]
    final: dict[str, float] = {}
    for row in rows:                                   # neueste Werte je Größe (Validierung kommt nicht jede Zeile)
        final.update(_numeric(row))
    monitor = _monitor(trainer, rows)
    best = best_step = None
    if monitor is not None:
        values = [(float(r[monitor]), int(r.get("step", i))) for i, r in enumerate(rows)
                  if isinstance(r.get(monitor), (int, float)) and math.isfinite(float(r[monitor]))]
        if values:
            pick = max if direction(monitor) == "max" else min
            best, best_step = pick(values, key=lambda t: t[0])
    macs = None
    example = _example(train_data)
    limit = getattr(getattr(trainer, "cfg", None), "result_macs_max_params", 200_000_000)
    limit = 200_000_000 if limit is None else int(limit)
    if example is not None and module is not None and error is None and 0 < params <= limit:
        try:
            from ..analysis.benchmark import count_macs

            macs = int(count_macs(module, example.to(next(module.parameters()).device)))
        except Exception:  # noqa: BLE001 - Rechenaufwand ist eine Zusatzinfo, nie ein Grund zu scheitern
            macs = None
    return TrainResult(
        rows, final=final, monitor=monitor, best=best, best_step=best_step,
        steps=int(getattr(trainer, "global_step", 0) or 0), seconds=seconds, params=params, trainable_params=trainable,
        macs_per_sample=macs, stopped_by=getattr(trainer, "stop_reason", None) or ("error" if error else None),
        nan_steps_skipped=int(getattr(trainer, "skipped_steps", 0) or 0),
        loss_spikes=int(getattr(trainer, "loss_spikes", 0) or 0), curve=curve_summary(rows),
        data_fingerprint=fingerprint, device=str(getattr(trainer, "device", "")) or None,
        adjustments=list(getattr(trainer, "adjustments", None) or []),
        error=None if error is None else f"{type(error).__name__}: {str(error).splitlines()[0][:300] if str(error) else ''}",
    )


__all__ = ["TrainResult", "build_result", "curve_summary"]
