"""
ki_baukasten.training.formulas
==============================

**Formel-Bausteine** für Verlust, Lernraten-Zeitplan, Metrik und Optimierer (Formelsprache: ``core.formula``).

Variablen
---------
* **Regression** (Zahlen-Ziele): ``pred``, ``target``, ``error`` (= pred − target).
* **Klassifikation** (Klassen-Ziele; auch Sprachmodelle ``[B, T, V]`` und Segmentierung ``[B, C, H, W]``):
  ``logp`` (Log-Wahrscheinlichkeit der richtigen Klasse), ``prob`` (ihre Wahrscheinlichkeit), ``logit`` (ihr Logit),
  ``correct`` (1 = richtig vorhergesagt), ``entropy`` (Unsicherheit der Vorhersage), ``target`` (Klassennummer).
  Ziele mit ``ignore_index`` (−100, z. B. Polsterung) zählen nicht mit.
* **Zeitplan**: ``step``, ``total`` (alle Schritte), ``progress`` (= step/total, 0…1), ``warmup`` (Aufwärmschritte
  aus warmup_steps/warmup_ratio). Die Formel bestimmt den Faktor auf die Lernrate vollständig (auch das Aufwärmen).
* **Optimierer** (eigene Update-Regel je Gewicht): ``g`` (Gradient), ``w`` (Gewicht), ``m``/``v`` (Momente),
  ``m_prev``/``v_prev`` (vor diesem Schritt), ``m_hat``/``v_hat`` (bias-korrigiert), ``step``, ``lr``, ``beta1``,
  ``beta2``, ``eps`` + eigene Konstanten. In den Formeln für ``m``/``v`` selbst sind ``m``/``v`` die alten Werte.

Beispiele::

    loss:      {"name": "formel", "expression": "-(1 - prob) ** 2 * logp"}           # Focal Loss (γ = 2)
    loss:      {"name": "formel", "expression": "log(cosh(error))"}                   # Log-Cosh
    scheduler: {"name": "formel", "expression": "min(1, step / warmup) * 0.5 * (1 + cos(pi * progress))"}
    metric:    {"name": "formel", "expression": "mean(abs(error) < 0.1)"}             # Anteil innerhalb ±0,1
    optimizer: {"name": "formel", "args": {"rule": "-lr * m_hat / (sqrt(v_hat) + eps)"}}         # Adam
    optimizer: {"name": "formel", "args": {"m": "beta2 * m + (1 - beta2) * g",                  # Lion
                                           "rule": "-lr * sign(beta1 * m_prev + (1 - beta1) * g)"}}
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from ..core import ConfigError, Level, Param, T
from ..core.formula import compile_formula, formula_validator, functions_help
from .losses import LOSSES, LossConfig
from .metrics import METRICS, SeqPred
from .optimizers import OPTIMIZERS, OptimizerConfig
from .schedulers import SCHEDULERS, SchedulerConfig

_FUNCS = f"Funktionen: {functions_help()}; Konstanten: pi, e, tau."
_REG_VARS = ("pred", "target", "error")
_CLS_VARS = ("logp", "prob", "logit", "correct", "entropy", "target")


# ---------------------------------------------------------------------------------------------- gemeinsame Variablen
def _class_view(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """(Logits ``[M, C]``, Ziele ``[M]``) bei Klassifikation – sonst ``None``."""
    if target.is_floating_point() or pred.dim() != target.dim() + 1:
        return None
    if pred.shape[:-1] == target.shape:                          # [B, C] bzw. [B, T, V]
        return pred.reshape(-1, pred.shape[-1]), target.reshape(-1)
    if pred.shape[0] == target.shape[0] and pred.shape[2:] == target.shape[1:]:   # Segmentierung [B, C, H, W]
        return pred.movedim(1, -1).reshape(-1, pred.shape[1]), target.reshape(-1)
    return None


def formula_env(pred: Any, target: torch.Tensor, ignore_index: int = -100) -> dict[str, torch.Tensor]:
    """Alle Formel-Variablen für Vorhersage und Ziel (Klassifikation oder Regression, siehe Modul-Doku)."""
    if isinstance(pred, SeqPred):
        raise ConfigError("Formel-Bausteine brauchen die vollständige Vorhersage – kompakte Folgen-Vorhersagen "
                          "(Sprachmodell-Metriken) gehen hier nicht.")
    pred = pred.float()
    view = _class_view(pred, target)
    if view is not None:
        logits, tgt = view
        keep = tgt != ignore_index
        logits, tgt = logits[keep], tgt[keep].long()
        logprobs = logits.log_softmax(-1)
        logp = logprobs.gather(1, tgt.unsqueeze(1)).squeeze(1)
        return {"logp": logp, "prob": logp.exp(), "logit": logits.gather(1, tgt.unsqueeze(1)).squeeze(1),
                "correct": (logits.argmax(-1) == tgt).float(), "entropy": -(logprobs.exp() * logprobs).sum(-1),
                "target": tgt.float()}
    t = target.float()
    if t.shape != pred.shape and t.numel() == pred.numel():
        t = t.reshape(pred.shape)
    return {"pred": pred, "target": t, "error": pred - t}


def _check_vars(formula: Any, env: dict[str, torch.Tensor], what: str) -> None:
    missing = sorted(n for n in formula.used if n not in env)
    if missing:
        kind = "Klassifikation" if "logp" in env else "Regression"
        raise ConfigError(f"{what}: die Formel nutzt {missing}, bei {kind} gibt es aber nur {sorted(env)}.")


# ---------------------------------------------------------------------------------------------- Verlust
class FormulaLossConfig(LossConfig):
    __title__ = "Formel-Verlust"
    expression = Param("error ** 2", validator=formula_validator(sorted(set(_REG_VARS + _CLS_VARS))), tooltip=T(
        "Verlust je Element als Formel. Regression: pred, target, error. Klassifikation: logp, prob, logit, correct, "
        "entropy, target.",
        "Jeder Verlust aus der Literatur ohne Programmieren – sicher ausgewertet.",
        "-(1 - prob) ** 2 * logp (Focal), -logp (Kreuzentropie), log(cosh(error)), abs(error) ** 1.5.", _FUNCS))
    reduction = Param("mittel", choices={"mittel": "Mittelwert über alle Elemente", "summe": "Summe"}, tooltip=T(
        "Zusammenfassen der Werte je Element.", "Mittel ist unabhängig von der Batchgröße.", "mittel."),
        level=Level.ADVANCED)
    ignore_index = Param(-100, tooltip=T(
        "Klassen-Ziel, das nicht zählt (Polsterung).", "Wie bei der Kreuzentropie.", "-100."), level=Level.EXPERT)


class FormulaLoss(nn.Module):
    def __init__(self, a: FormulaLossConfig):
        super().__init__()
        self.a = a
        self.formula = compile_formula(a.expression, sorted(set(_REG_VARS + _CLS_VARS)))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        env = formula_env(pred, target, self.a.ignore_index)
        _check_vars(self.formula, env, "Formel-Verlust")
        out = torch.as_tensor(self.formula.evaluate(env), dtype=torch.float32, device=pred.device)
        if out.numel() == 0:
            return pred.float().sum() * 0.0                      # alles ignoriert → Verlust 0 mit Gradient
        return out.sum() if self.a.reduction == "summe" else out.mean()


LOSSES.register("formel", lambda a: FormulaLoss(a), config=FormulaLossConfig, aliases=("formula",), tags=("eigen",),
                tooltip=T("Eigener Verlust als Formel (Regression und Klassifikation).",
                          "Neue Verluste ohne eine Zeile Python – sicher ausgewertet (kein eval).",
                          "Focal Loss, robuste Verluste, Experimente."))


# ---------------------------------------------------------------------------------------------- Zeitplan
class FormulaSchedulerConfig(SchedulerConfig):
    __title__ = "Formel-Zeitplan"
    expression = Param("min(1, (step + 1) / max(1, warmup)) * 0.5 * (1 + cos(pi * progress))",
                       validator=formula_validator(["step", "total", "progress", "warmup"]), tooltip=T(
                           "Faktor auf die Lernrate als Formel von step, total, progress (0…1) und warmup.",
                           "Jeder Lernraten-Verlauf ohne Programmieren; die Formel bestimmt ihn vollständig.",
                           "Standard: Aufwärmen + Kosinus. Zyklisch: 0.5 * (1 + cos(2 * pi * progress * 4)).", _FUNCS))


def _formula_scheduler(a: FormulaSchedulerConfig, optimizer: torch.optim.Optimizer, total_steps: int) -> LambdaLR:
    total = max(1, int(total_steps))
    warm = float(a.warmup(total))
    formula = compile_formula(a.expression, ["step", "total", "progress", "warmup"])

    def factor(step: int) -> float:
        value = formula.scalar(step=float(step), total=float(total), progress=min(1.0, step / total), warmup=warm)
        if not math.isfinite(value):
            raise ConfigError(f"Formel-Zeitplan liefert bei Schritt {step} den Wert {value} – Formel prüfen "
                              "(z. B. Division durch 0 bei step = 0).")
        return max(0.0, value)                                   # negative Lernraten sind nie gewollt
    factor(0)                                                    # Fehler sofort melden, nicht erst im Training
    return LambdaLR(optimizer, factor)


SCHEDULERS.register("formel", _formula_scheduler, config=FormulaSchedulerConfig, aliases=("formula",), tooltip=T(
    "Eigener Lernraten-Verlauf als Formel.", "Volle Kontrolle über jeden Schritt.",
    "Verläufe aus Artikeln, Zyklen, Stufen: 0.1 ** floor(progress * 3)."))


# ---------------------------------------------------------------------------------------------- Metrik
class FormulaMetricConfig(FormulaLossConfig):
    __title__ = "Formel-Metrik"
    __omit__ = ("weight", "output_key", "reduction")
    label = Param("formel", validator=lambda v: None if str(v).isidentifier() else "Name: nur Buchstaben, Ziffern, _",
                  tooltip=T("Name der Kennzahl in Protokollen und Kurven (z. B. 'fehlerrate' → val_fehlerrate).",
                            "Mehrere Formel-Metriken nebeneinander, ohne dass sie sich überschreiben.",
                            "kurz und sprechend."))
    expression = Param("mean(abs(error))", validator=formula_validator(sorted(set(_REG_VARS + _CLS_VARS))), tooltip=T(
        "Kennzahl als Formel (Elemente werden gemittelt). Variablen wie beim Formel-Verlust.",
        "Eigene Kennzahlen für Auswertung, Early Stopping und Suche – kleiner gilt als besser.",
        "mean(abs(error) < 0.1) · 1 - mean(correct) (Fehlerrate) · mean(entropy).",
        "Für 'größer ist besser' die Formel negieren oder 1 − … rechnen."))


def _formula_metric(a: FormulaMetricConfig):
    formula = compile_formula(a.expression, sorted(set(_REG_VARS + _CLS_VARS)))

    def metric(pred: Any, target: torch.Tensor) -> float:
        env = formula_env(pred, target, a.ignore_index)
        _check_vars(formula, env, "Formel-Metrik")
        value = formula.evaluate(env)
        value = value.float().mean() if isinstance(value, torch.Tensor) else value
        return float(value)
    return metric


METRICS.register("formel", _formula_metric, config=FormulaMetricConfig, aliases=("formula",), tooltip=T(
    "Eigene Kennzahl als Formel (kleiner = besser).", "Messen, was für die eigene Aufgabe zählt.",
    "Toleranz-Treffer, Fehlerraten, eigene Kosten."))


# ---------------------------------------------------------------------------------------------- Optimierer
_OPT_VARS = ["g", "w", "m", "v", "step", "lr", "beta1", "beta2", "eps"]
_UPDATE_VARS = _OPT_VARS + ["m_prev", "v_prev", "m_hat", "v_hat"]


class FormulaOptimizerConfig(OptimizerConfig):
    __title__ = "Formel-Optimierer"
    rule = Param("-lr * m_hat / (sqrt(v_hat) + eps)", validator=formula_validator(), tooltip=T(
        "Änderung je Gewicht als Formel (wird zum Gewicht addiert): g, w, m, v, m_prev, v_prev, m_hat, v_hat, step, lr, "
        "beta1, beta2, eps und eigene Konstanten.",
        "Eigene Update-Regeln erfinden – so wurde z. B. Lion per Suche gefunden.",
        "Adam: -lr * m_hat / (sqrt(v_hat) + eps) · SGD: -lr * g · Lion: -lr * sign(beta1 * m_prev + (1 - beta1) * g) "
        "· signSGD: -lr * sign(g).", _FUNCS))
    m = Param("beta1 * m + (1 - beta1) * g", validator=formula_validator(), tooltip=T(
        "Neues erstes Moment aus dem alten m, g … (gleitender Mittelwert des Gradienten); wird nur berechnet, wenn "
        "die Regel m, m_prev oder m_hat nutzt.",
        "Glättet die Richtung.", "Adam: beta1 * m + (1 - beta1) * g · Lion: beta2 * m + (1 - beta2) * g."),
        level=Level.ADVANCED)
    v = Param("beta2 * v + (1 - beta2) * g * g", validator=formula_validator(), tooltip=T(
        "Neues zweites Moment aus dem alten v, g … (gleitender Mittelwert des quadrierten Gradienten).",
        "Skaliert die Schrittweite je Gewicht.", "Adam: beta2 * v + (1 - beta2) * g * g · AdaBelief: "
        "beta2 * v + (1 - beta2) * (g - m) ** 2."), level=Level.ADVANCED)
    betas = Param([0.9, 0.999], item_type=float, min=0.0, max=1.0, length=2, tooltip=T(
        "beta1, beta2 für die Formeln.", "Abklingraten der Momente.", "[0.9, 0.999]."), level=Level.ADVANCED)
    eps = Param(1e-8, min=0.0, tooltip=T("eps für die Formeln.", "Stabilisator.", "1e-8."), level=Level.EXPERT)
    constants = Param("", tooltip=T(
        "Eigene feste Konstanten, z. B. 'k=0.5, p=2' (in allen drei Formeln nutzbar).", "Mehr Freiheit für Regeln.",
        "leer."), level=Level.ADVANCED)


class FormulaOptimizer(torch.optim.Optimizer):
    """Optimierer mit Update-Regel aus Formeln (siehe ``FormulaOptimizerConfig``). Weight Decay ist entkoppelt
    (``w ← w · (1 − lr · weight_decay)``) wie bei AdamW."""

    def __init__(self, params: Any, a: FormulaOptimizerConfig):
        from ..core.formula import parse_learnables

        self.consts = parse_learnables(a.constants)
        clash = sorted(set(self.consts) & set(_UPDATE_VARS))
        if clash:
            raise ConfigError(f"Konstanten {clash} heißen wie Variablen des Formel-Optimierers.", "training.optimizer")
        names = list(self.consts)
        self.f_update = compile_formula(a.rule, _UPDATE_VARS + names)
        self.f_m = compile_formula(a.m, _OPT_VARS + names)
        self.f_v = compile_formula(a.v, _OPT_VARS + names)
        used = self.f_update.used
        self.need_m = bool(used & {"m", "m_prev", "m_hat"}) or "m" in self.f_v.used
        self.need_v = bool(used & {"v", "v_prev", "v_hat"}) or "v" in self.f_m.used
        defaults = {"lr": a.lr, "weight_decay": a.weight_decay, "betas": tuple(a.betas), "eps": a.eps}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Any = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = float(group["lr"]), float(group["weight_decay"])
            b1, b2 = (float(b) for b in group["betas"])
            eps = float(group["eps"])
            for w in group["params"]:
                if w.grad is None:
                    continue
                g = w.grad.float()
                state = self.state[w]
                if not state:
                    state["step"] = 0
                    if self.need_m:
                        state["m"] = torch.zeros_like(g)
                    if self.need_v:
                        state["v"] = torch.zeros_like(g)
                state["step"] += 1
                t = state["step"]
                m_old, v_old = state.get("m", torch.zeros((), device=g.device)), state.get("v", torch.zeros((), device=g.device))
                env = {"g": g, "w": w.float(), "m": m_old, "v": v_old, "step": float(t), "lr": lr, "beta1": b1,
                       "beta2": b2, "eps": eps, **self.consts}
                m_new = torch.as_tensor(self.f_m.evaluate(env), device=g.device) if self.need_m else m_old
                v_new = torch.as_tensor(self.f_v.evaluate(env), device=g.device) if self.need_v else v_old
                env.update(m=m_new, v=v_new, m_prev=m_old, v_prev=v_old,
                           m_hat=m_new / (1 - b1 ** t), v_hat=v_new / (1 - b2 ** t))
                upd = self.f_update.evaluate(env)
                if wd:
                    w.mul_(1 - lr * wd)
                w.add_(torch.as_tensor(upd, device=w.device).to(w.dtype).expand_as(w))
                if self.need_m:
                    state["m"] = m_new.expand_as(g).clone()
                if self.need_v:
                    state["v"] = v_new.expand_as(g).clone()
        return loss


OPTIMIZERS.register("formel", lambda a, g: FormulaOptimizer(g, a), config=FormulaOptimizerConfig, aliases=("formula",),
                    level=Level.EXPERIMENTAL, tooltip=T(
                        "Eigene Update-Regel als Formel (Gradient, Momente, Gewicht, Schritt …).",
                        "Neue Optimierer erfinden ohne Programmieren – sicher ausgewertet (kein eval).",
                        "Forschung, Suche nach Update-Regeln (Lion wurde so gefunden)."))


__all__ = ["FormulaLoss", "FormulaLossConfig", "FormulaOptimizer", "FormulaOptimizerConfig", "FormulaSchedulerConfig",
           "FormulaMetricConfig", "formula_env"]
