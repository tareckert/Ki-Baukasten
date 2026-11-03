"""
ki_baukasten.training.optim_extra
=================================

Weitere Optimierer – eigene, abhängigkeitsfreie Implementierungen (reines PyTorch, jedes Gerät).

===================  =====================================================================================
Optimierer           Besonderheit
===================  =====================================================================================
``prodigy``          **lernratenfrei**: schätzt die Schrittweite selbst (Lernrate = 1.0 lassen)
``schedulefree``     **ohne Lernraten-Plan**: Mittelung statt Abklingen (Defazio et al. 2024); wertet mit den
                     gemittelten Gewichten aus (``train()``/``eval()`` macht der Trainer automatisch)
``lamb``             Adam + schichtweises Vertrauensverhältnis – sehr große Batches (BERT in 76 Min.)
``lars``             SGD + schichtweises Vertrauensverhältnis – große Batches für Faltungsnetze
``adan``             Nesterov-Momentum für Adam (zusätzlicher Gradienten-Differenz-Term), schnell konvergent
``adabelief``        Adam, dessen 2. Moment die *Abweichung vom Momentum* misst – schärfere Schritte
``ademamix``         zwei Momentum-Gedächtnisse (kurz + sehr lang) – bessere Endwerte bei langen Läufen
``signum``           nur das Vorzeichen des Momentums – minimaler Speicher, robust
``galore``           **GaLore-AdamW**: Optimierer-Zustände im niedrigen Rang der Gradienten (−60…80 %
                     Zustands-Speicher) – große Modelle auf kleiner GPU trainieren
===================  =====================================================================================
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch.optim import Optimizer

from ..core import Level, Param, T
from .optimizers import OPTIMIZERS, AdamConfig, AdamWConfig, OptimizerConfig, _kw

R = OPTIMIZERS.register


def _unit(group: dict[str, Any], key: str, default: Any) -> Any:
    return group.get(key, default)


# ===========================================================================
# Prodigy
# ===========================================================================

class Prodigy(Optimizer):
    """Prodigy (Mishchenko & Defazio 2023): lernratenfreies Adam – schätzt die Schrittweite ``d`` aus den Gradienten.

    ``lr`` ist nur noch ein Faktor (1.0); ein Lernraten-Plan (z. B. Cosinus) bleibt wirksam.
    """

    def __init__(self, params, lr=1.0, betas=(0.9, 0.999), beta3=None, eps=1e-8, weight_decay=0.0,
                 decouple=True, use_bias_correction=False, safeguard_warmup=False, d0=1e-6, d_coef=1.0,
                 growth_rate=float("inf")):
        defaults = dict(lr=lr, betas=tuple(betas), beta3=beta3, eps=eps, weight_decay=weight_decay,
                        decouple=decouple, use_bias_correction=use_bias_correction, safeguard_warmup=safeguard_warmup,
                        d=d0, d0=d0, d_max=d0, d_coef=d_coef, growth_rate=growth_rate, k=0, d_numerator=0.0)
        super().__init__(params, defaults)

    @property
    def d(self) -> float:
        """Aktuell geschätzte Schrittweite."""
        return float(self.param_groups[0]["d"])

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        g0 = self.param_groups[0]
        d, d0, d_max = g0["d"], g0["d0"], g0["d_max"]
        k = g0["k"]
        lr = max(g["lr"] for g in self.param_groups)
        beta1, beta2 = g0["betas"]
        beta3 = g0["beta3"] if g0["beta3"] is not None else math.sqrt(beta2)
        bias = (math.sqrt(1 - beta2 ** (k + 1)) / (1 - beta1 ** (k + 1))) if g0["use_bias_correction"] else 1.0
        dlr = d * lr * bias
        numerator = g0["d_numerator"] * beta3
        total_num, total_den = None, None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if group["weight_decay"] and not group["decouple"]:
                    grad = grad.add(p, alpha=group["weight_decay"])
                state = self.state[p]
                if not state:
                    state["p0"] = p.detach().clone()
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["s"] = torch.zeros_like(p)
                if group["lr"] > 0:
                    num = (d / d0) * dlr * torch.dot(grad.flatten().float(), (state["p0"] - p).flatten().float())
                    total_num = num if total_num is None else total_num + num
                    state["exp_avg"].mul_(beta1).add_(grad, alpha=d * (1 - beta1))
                    state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=d * d * (1 - beta2))
                    scale = (d / d0) * (d if g0["safeguard_warmup"] else dlr)
                    state["s"].mul_(beta3).add_(grad, alpha=scale)
                    den = state["s"].abs().sum().float()
                    total_den = den if total_den is None else total_den + den
        if total_den is None:
            return loss
        numerator += float(total_num) if total_num is not None else 0.0
        denominator = float(total_den)
        if denominator > 0 and lr > 0:
            d_hat = g0["d_coef"] * numerator / denominator
            if d == d0:
                d = max(d, d_hat)
            d_max = max(d_max, d_hat)
            d = min(d_max, d * g0["growth_rate"])
        for group in self.param_groups:
            group.update(d=d, d_max=d_max, d_numerator=numerator, k=k + 1)
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                denom = state["exp_avg_sq"].sqrt().add_(d * group["eps"])
                if group["weight_decay"] and group["decouple"]:
                    p.mul_(1 - group["weight_decay"] * dlr)
                p.addcdiv_(state["exp_avg"], denom, value=-dlr)
        return loss


class ProdigyConfig(OptimizerConfig):
    lr = Param(1.0, min=0.0, tooltip=T(
        "Faktor auf die selbst geschätzte Schrittweite (1.0 lassen). Ein Lernraten-Plan skaliert diesen Faktor.",
        "Prodigy braucht keine Lernrate – das ist sein Hauptvorteil: kein Lernraten-Suchlauf.",
        "1.0; bei Instabilität 0.5."))
    betas = Param([0.9, 0.999], item_type=float, min=0.0, max=1.0, length=2, tooltip=T(
        "Abklingraten wie bei Adam.", "Glättung von Richtung und Skalierung.", "[0.9, 0.999]."), level=Level.ADVANCED)
    eps = Param(1e-8, min=0.0, tooltip=T("Stabilisator.", "Gegen Division durch 0.", "1e-8."), level=Level.EXPERT)
    decouple = Param(True, tooltip=T("Entkoppelter Gewichtsverfall (wie AdamW).", "Korrekte Regularisierung.", "an."),
                     level=Level.ADVANCED)
    use_bias_correction = Param(False, tooltip=T(
        "Adam-Biaskorrektur der Schrittweite.", "Hilft manchmal bei sehr kurzen Läufen.", "aus."), level=Level.EXPERT)
    safeguard_warmup = Param(False, tooltip=T(
        "Schutz bei langem Warmup: Schätzung wird nicht mit der Warmup-Lernrate skaliert.",
        "Verhindert zu kleine Schätzungen, wenn die Lernrate anfangs sehr klein ist.", "an bei langem Warmup."),
        level=Level.EXPERT)
    d0 = Param(1e-6, min=0.0, tooltip=T(
        "Startwert der Schrittweiten-Schätzung.", "Die Schätzung wächst von hier aus an.", "1e-6."), level=Level.EXPERT)
    d_coef = Param(1.0, min=0.0, tooltip=T(
        "Faktor auf die Schätzung (<1 vorsichtiger, >1 aggressiver).", "Einfacher Regler für die Aggressivität.",
        "0.5…2."), level=Level.ADVANCED)
    growth_rate = Param(float("inf"), min=1.0, tooltip=T(
        "Höchstes Wachstum der Schätzung pro Schritt (inf = unbegrenzt).", "Begrenzt den Anstieg am Anfang.",
        "inf; 1.02 für sehr stabilen Start."), level=Level.EXPERT)


R("prodigy", lambda a, g: Prodigy(g, **_kw(a, "lr", "betas", "eps", "weight_decay", "decouple", "use_bias_correction",
                                           "safeguard_warmup", "d0", "d_coef", "growth_rate")),
  config=ProdigyConfig, level=Level.ADVANCED, tags=("lernratenfrei",), tooltip=T(
      "Prodigy: schätzt die Lernrate selbst (lernratenfreies Adam).",
      "Kein Lernraten-Suchlauf nötig; robust über Modelle und Datensätze hinweg.",
      "Wenn man keine Zeit für Lernraten-Tuning hat; Feintuning und Neuentwicklungen."))


# ===========================================================================
# Schedule-Free AdamW
# ===========================================================================

class ScheduleFreeAdamW(Optimizer):
    """Schedule-Free AdamW (Defazio et al. 2024): kein Lernraten-Plan, stattdessen Mittelung der Gewichte.

    Im Training enthält das Modell die Auswertungsstelle ``y``; für Validierung/Export müssen die gemittelten
    Gewichte ``x`` eingesetzt werden: ``optimizer.eval()`` … ``optimizer.train()`` (der Trainer erledigt das).
    """

    def __init__(self, params, lr=2.5e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, warmup_steps=0, r=0.0,
                 weight_lr_power=2.0):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                                      warmup_steps=warmup_steps, r=r, weight_lr_power=weight_lr_power,
                                      k=0, lr_max=-1.0, weight_sum=0.0, train_mode=True))

    def _swap(self, to_eval: bool) -> None:
        for group in self.param_groups:
            if group["train_mode"] == (not to_eval):
                continue                                                    # schon im gewünschten Modus
            beta1 = group["betas"][0]
            weight = (1 - 1 / beta1) if to_eval else (1 - beta1)             # y → x  bzw.  x → y  (y = β·x + (1−β)·z)
            with torch.no_grad():
                for p in group["params"]:
                    z = self.state[p].get("z")
                    if z is not None:
                        p.lerp_(z.to(p.dtype), weight=weight)
            group["train_mode"] = not to_eval

    def eval(self) -> None:
        """Gemittelte Gewichte ``x`` einsetzen (für Validierung, Export, Abschluss)."""
        self._swap(True)

    def train(self, mode: bool = True) -> None:
        """Auswertungsstelle ``y`` wiederherstellen (für das Weitertrainieren)."""
        self._swap(not mode)

    @torch.no_grad()
    def step(self, closure=None):
        if not self.param_groups[0]["train_mode"]:
            raise RuntimeError("ScheduleFreeAdamW.step() im eval()-Modus – vorher optimizer.train() aufrufen.")
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            k = group["k"] + 1
            lr = group["lr"]
            warm = min(1.0, k / group["warmup_steps"]) if group["warmup_steps"] else 1.0
            eff = lr * warm
            bc2 = 1 - beta2 ** k
            lr_max = group["lr_max"] = max(eff, group["lr_max"])
            weight = (k ** group["r"]) * (lr_max ** group["weight_lr_power"])
            group["weight_sum"] += weight
            ckp1 = weight / group["weight_sum"] if group["weight_sum"] else 0.0
            adaptive_y_lr = eff * (beta1 * (1 - ckp1) - 1)
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["z"] = p.detach().clone()
                    state["exp_avg_sq"] = torch.zeros_like(p)
                z, v = state["z"], state["exp_avg_sq"]
                v.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                denom = (v / bc2).sqrt_().add_(group["eps"])
                normalized = p.grad / denom
                if group["weight_decay"]:
                    normalized = normalized.add(p, alpha=group["weight_decay"])
                p.lerp_(z.to(p.dtype), weight=ckp1)
                p.add_(normalized, alpha=adaptive_y_lr)
                z.sub_(normalized, alpha=eff)
            group["k"] = k
        return loss


class ScheduleFreeConfig(AdamWConfig):
    __omit__ = ("amsgrad", "fused")
    lr = Param(2.5e-3, min=0.0, tooltip=T(
        "Lernrate – konstant (kein Abklingen nötig). Deutlich höher als bei AdamW mit Plan wählbar.",
        "Schedule-Free ersetzt den Lernraten-Plan durch Mittelung der Gewichte.", "1e-3…5e-3 (Warmup nutzen)."))
    warmup_steps = Param(100, min=0, tooltip=T(
        "Schritte, in denen die Lernrate linear ansteigt (im Optimierer selbst).",
        "Schedule-Free braucht ein kurzes Warmup, aber keinen weiteren Plan.", "100…1000."))
    r = Param(0.0, min=0.0, tooltip=T("Gewichtung später Schritte im Mittelwert (0 = gleichmäßig nach Lernrate).",
                                      "Stellt ein, wie stark spätere Gewichte den Mittelwert prägen.", "0."),
              level=Level.EXPERT)
    weight_lr_power = Param(2.0, min=0.0, tooltip=T(
        "Exponent der Lernrate in der Mittelungsgewichtung.", "Standard aus der Veröffentlichung.", "2."),
        level=Level.EXPERT)


R("schedulefree", lambda a, g: ScheduleFreeAdamW(g, **_kw(a, "lr", "betas", "eps", "weight_decay", "warmup_steps", "r",
                                                        "weight_lr_power")),
  config=ScheduleFreeConfig, level=Level.ADVANCED, tags=("ohne-plan",), aliases=("schedule_free", "schedulefree_adamw"),
  tooltip=T(
      "Schedule-Free AdamW: Mittelung der Gewichte statt Lernraten-Plan.",
      "Kein Cosinus-/Linear-Plan und keine Gesamtschrittzahl nötig; Training lässt sich jederzeit beenden/verlängern.",
      "Wenn die Laufzeit nicht feststeht oder man Plan-Tuning vermeiden will. Scheduler: 'constant' wählen."))


# ===========================================================================
# LAMB / LARS
# ===========================================================================

def _norms(p: torch.Tensor, u: torch.Tensor) -> tuple[float, float]:
    return float(p.norm()), float(u.norm())


class LAMB(Optimizer):
    """LAMB (You et al. 2019): Adam-Update, je Schicht mit ``‖w‖/‖u‖`` skaliert – stabil bei riesigen Batches."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6, weight_decay=0.0, max_trust=10.0, trust_1d=False):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay,
                                      max_trust=max_trust, trust_1d=trust_1d))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p)
                    st["v"] = torch.zeros_like(p)
                st["step"] += 1
                k = st["step"]
                st["m"].mul_(b1).add_(p.grad, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                update = (st["m"] / (1 - b1 ** k)) / ((st["v"] / (1 - b2 ** k)).sqrt() + group["eps"])
                if group["weight_decay"]:
                    update = update.add(p, alpha=group["weight_decay"])
                trust = 1.0
                if p.ndim > 1 or group["trust_1d"]:
                    wn, un = _norms(p, update)
                    if wn > 0 and un > 0:
                        trust = min(wn / un, group["max_trust"])
                p.add_(update, alpha=-group["lr"] * trust)
        return loss


class LAMBConfig(AdamConfig):
    __omit__ = ("amsgrad", "fused")
    lr = Param(1e-3, min=0.0, tooltip=T("Lernrate.", "Schrittweite; LAMB verträgt bei großen Batches viel höhere Werte.",
                                       "1e-3…1e-2."))
    eps = Param(1e-6, min=0.0, tooltip=T("Stabilisator.", "Gegen Division durch 0.", "1e-6."), level=Level.EXPERT)
    max_trust = Param(10.0, min=0.0, tooltip=T(
        "Obergrenze des schichtweisen Vertrauensverhältnisses.", "Verhindert riesige Schritte bei winzigen Updates.",
        "10."), level=Level.EXPERT)
    trust_1d = Param(False, tooltip=T(
        "Vertrauensverhältnis auch für Biases/Normen.", "Üblich ist: nur für Matrizen.", "aus."), level=Level.EXPERT)


R("lamb", lambda a, g: LAMB(g, **_kw(a, "lr", "betas", "eps", "weight_decay", "max_trust", "trust_1d")),
  config=LAMBConfig, level=Level.ADVANCED, tags=("grosse-batches",), tooltip=T(
      "LAMB: Adam mit schichtweiser Normierung der Schrittgröße.",
      "Hält das Training mit sehr großen Batches stabil (Tausende) – kürzere Gesamtlaufzeit auf vielen Geräten.",
      "Verteiltes Training mit großem Batch (BERT-artig)."))


class LARS(Optimizer):
    """LARS (You et al. 2017): SGD mit Momentum und schichtweiser Lernrate ``η‖w‖/(‖g‖+β‖w‖)``."""

    def __init__(self, params, lr=0.1, momentum=0.9, weight_decay=0.0, trust_coef=0.001, eps=1e-9, trust_1d=False):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, trust_coef=trust_coef,
                                      eps=eps, trust_1d=trust_1d))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                scale = 1.0
                if p.ndim > 1 or group["trust_1d"]:
                    wn, gn = float(p.norm()), float(g.norm())
                    if wn > 0 and gn > 0:
                        scale = group["trust_coef"] * wn / (gn + group["weight_decay"] * wn + group["eps"])
                if group["weight_decay"] and (p.ndim > 1 or group["trust_1d"]):
                    g = g.add(p, alpha=group["weight_decay"])
                st = self.state[p]
                if "mu" not in st:
                    st["mu"] = torch.zeros_like(p)
                st["mu"].mul_(group["momentum"]).add_(g, alpha=group["lr"] * scale)
                p.sub_(st["mu"])
        return loss


class LARSConfig(OptimizerConfig):
    lr = Param(0.1, min=0.0, tooltip=T("Globale Lernrate.", "Skaliert die schichtweisen Lernraten.", "0.1…10 bei großen Batches."))
    momentum = Param(0.9, min=0.0, max=1.0, tooltip=T("Momentum.", "Glättung der Richtung.", "0.9."))
    trust_coef = Param(0.001, min=0.0, tooltip=T(
        "Vertrauenskoeffizient η.", "Bestimmt, welchen Anteil von ‖w‖ ein Schritt höchstens ausmacht.", "0.001."),
        level=Level.ADVANCED)
    eps = Param(1e-9, min=0.0, tooltip=T("Stabilisator.", "Gegen Division durch 0.", "1e-9."), level=Level.EXPERT)
    trust_1d = Param(False, tooltip=T("Schichtweise Skalierung auch für Biases/Normen.", "Üblich: nur Matrizen.", "aus."),
                     level=Level.EXPERT)


R("lars", lambda a, g: LARS(g, **_kw(a, "lr", "momentum", "weight_decay", "trust_coef", "eps", "trust_1d")),
  config=LARSConfig, level=Level.ADVANCED, tags=("grosse-batches",), tooltip=T(
      "LARS: SGD mit schichtweiser Lernrate.", "Stabilisiert Faltungsnetze bei sehr großen Batches.",
      "ResNet-Training mit Batch ≥ 4096."))


# ===========================================================================
# Adan / AdaBelief / AdEMAMix / Signum
# ===========================================================================

class Adan(Optimizer):
    """Adan (Xie et al. 2022): Adam mit Nesterov-Momentum über Gradienten-Differenzen."""

    def __init__(self, params, lr=1e-3, betas=(0.98, 0.92, 0.99), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2, b3 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"], st["v"], st["n"] = torch.zeros_like(p), torch.zeros_like(p), torch.zeros_like(p)
                    st["prev"] = g.clone()
                st["step"] += 1
                k = st["step"]
                diff = g - st["prev"]
                st["m"].mul_(b1).add_(g, alpha=1 - b1)
                st["v"].mul_(b2).add_(diff, alpha=1 - b2)
                nes = g + b2 * diff
                st["n"].mul_(b3).addcmul_(nes, nes, value=1 - b3)
                st["prev"].copy_(g)
                denom = (st["n"] / (1 - b3 ** k)).sqrt().add_(group["eps"])
                update = (st["m"] / (1 - b1 ** k) + b2 * st["v"] / (1 - b2 ** k)) / denom
                if group["weight_decay"]:
                    p.div_(1 + group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])
        return loss


class AdanConfig(OptimizerConfig):
    lr = Param(1e-3, min=0.0, tooltip=T("Lernrate.", "Schrittweite.", "1e-3 (Adan verträgt 2–5× mehr als AdamW)."))
    betas = Param([0.98, 0.92, 0.99], item_type=float, min=0.0, max=1.0, length=3, tooltip=T(
        "β₁ (Momentum), β₂ (Gradienten-Differenz), β₃ (Skalierung).", "Standardwerte der Veröffentlichung.",
        "[0.98, 0.92, 0.99]."), level=Level.ADVANCED)
    eps = Param(1e-8, min=0.0, tooltip=T("Stabilisator.", "Gegen Division durch 0.", "1e-8."), level=Level.EXPERT)
    weight_decay = Param(0.02, min=0.0, tooltip=T("Gewichtsverfall.", "Regularisierung.", "0.02."), group="Regularisierung")


R("adan", lambda a, g: Adan(g, **_kw(a, "lr", "betas", "eps", "weight_decay")), config=AdanConfig,
  level=Level.ADVANCED, tooltip=T(
      "Adan: adaptives Nesterov-Momentum.", "Erreicht oft dieselbe Güte mit weniger Epochen als AdamW.",
      "Transformer-/Bildmodelle, wenn Konvergenzgeschwindigkeit zählt."))


class AdaBelief(Optimizer):
    """AdaBelief (Zhuang et al. 2020): 2. Moment misst die Abweichung des Gradienten vom Momentum."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-16, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"], st["s"] = torch.zeros_like(p), torch.zeros_like(p)
                st["step"] += 1
                k = st["step"]
                g = p.grad
                st["m"].mul_(b1).add_(g, alpha=1 - b1)
                dev = g - st["m"]
                st["s"].mul_(b2).addcmul_(dev, dev, value=1 - b2).add_(group["eps"])
                denom = (st["s"] / (1 - b2 ** k)).sqrt().add_(group["eps"])
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.addcdiv_(st["m"], denom, value=-group["lr"] / (1 - b1 ** k))
        return loss


class AdaBeliefConfig(AdamWConfig):
    __omit__ = ("amsgrad", "fused")
    eps = Param(1e-16, min=0.0, tooltip=T("Stabilisator (viel kleiner als bei Adam).", "Wird zusätzlich ins 2. Moment gerechnet.",
                                          "1e-16."), level=Level.EXPERT)


R("adabelief", lambda a, g: AdaBelief(g, **_kw(a, "lr", "betas", "eps", "weight_decay")), config=AdaBeliefConfig,
  level=Level.ADVANCED, tooltip=T(
      "AdaBelief: Adam mit 'Glaube' an die Gradientenrichtung.", "Große Schritte bei verlässlichen, kleine bei unsicheren Gradienten.",
      "Stabiles Training (GANs, Transformer), wenn Adam schwankt."))


class AdEMAMix(Optimizer):
    """AdEMAMix (Pagliardini et al. 2024): zusätzliches, sehr langes Momentum-Gedächtnis neben dem kurzen."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999, 0.9999), alpha=5.0, eps=1e-8, weight_decay=0.0,
                 warmup_steps=0):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), alpha=alpha, eps=eps, weight_decay=weight_decay,
                                      warmup_steps=warmup_steps))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2, b3 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m1"], st["m2"], st["v"] = torch.zeros_like(p), torch.zeros_like(p), torch.zeros_like(p)
                st["step"] += 1
                k = st["step"]
                warm = min(1.0, k / group["warmup_steps"]) if group["warmup_steps"] else 1.0
                alpha = group["alpha"] * warm
                g = p.grad
                st["m1"].mul_(b1).add_(g, alpha=1 - b1)
                st["m2"].mul_(b3).add_(g, alpha=1 - b3)
                st["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
                denom = (st["v"] / (1 - b2 ** k)).sqrt().add_(group["eps"])
                update = (st["m1"] / (1 - b1 ** k) + alpha * st["m2"]) / denom
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(update, alpha=-group["lr"])
        return loss


class AdEMAMixConfig(AdamWConfig):
    __omit__ = ("amsgrad", "fused")
    betas = Param([0.9, 0.999, 0.9999], item_type=float, min=0.0, max=1.0, length=3, tooltip=T(
        "β₁ (kurzes Momentum), β₂ (Skalierung), β₃ (sehr langes Momentum).", "β₃ bestimmt das Langzeitgedächtnis.",
        "[0.9, 0.999, 0.9999]."), level=Level.ADVANCED)
    alpha = Param(5.0, min=0.0, tooltip=T(
        "Gewicht des Langzeit-Momentums im Update.", "0 = gewöhnliches Adam; größer = mehr Gedächtnis.", "2…8."))
    warmup_steps = Param(0, min=0, tooltip=T(
        "Schritte, in denen α linear von 0 ansteigt.", "Verhindert Instabilität am Anfang bei langem Gedächtnis.",
        "Etwa 1000 bei langen Läufen."), level=Level.ADVANCED)


R("ademamix", lambda a, g: AdEMAMix(g, **_kw(a, "lr", "betas", "alpha", "eps", "weight_decay", "warmup_steps")),
  config=AdEMAMixConfig, level=Level.EXPERT, tooltip=T(
      "AdEMAMix: Adam mit Kurz- und Langzeit-Momentum.", "Bessere Endwerte bei langen Läufen; Daten werden länger 'erinnert'.",
      "Lange Läufe (viele Schritte), Sprachmodelle."))


class Signum(Optimizer):
    """Signum: nur das Vorzeichen des Momentums – ein einziger Zustand, sehr speichersparend."""

    def __init__(self, params, lr=1e-4, momentum=0.9, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                st["m"].mul_(group["momentum"]).add_(p.grad, alpha=1 - group["momentum"])
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(st["m"].sign(), alpha=-group["lr"])
        return loss


class SignumConfig(OptimizerConfig):
    lr = Param(1e-4, min=0.0, tooltip=T("Lernrate (Schrittweite je Gewicht).", "Jedes Gewicht bewegt sich um genau lr.",
                                       "1e-4…1e-3."))
    momentum = Param(0.9, min=0.0, max=1.0, tooltip=T("Momentum.", "Glättung vor dem Vorzeichen.", "0.9."))


R("signum", lambda a, g: Signum(g, **_kw(a, "lr", "momentum", "weight_decay")), config=SignumConfig,
  level=Level.EXPERT, tooltip=T("Signum: Vorzeichen-Momentum.", "Ein Zustand pro Gewicht, robust gegen Ausreißer-Gradienten.",
                                "Sehr knapper Speicher."))


# ===========================================================================
# GaLore
# ===========================================================================

class GaLoreAdamW(Optimizer):
    """GaLore-AdamW (Zhao et al. 2024): Optimierer-Zustände im niedrigen Rang des Gradienten.

    Für jede große Matrix ``G ∈ R^{m×n}`` wird alle ``update_proj_gap`` Schritte per SVD eine Projektion ``P`` mit
    ``rank`` Richtungen bestimmt; Adam läuft auf ``PᵀG`` (Größe ``rank×n``), das Ergebnis wird zurückprojiziert.
    Die Gewichte selbst bleiben volle Matrizen (anders als bei LoRA) – der Zustands-Speicher schrumpft von
    ``2·m·n`` auf ``2·rank·n``. Kleine Tensoren (Biases, Normen) laufen mit gewöhnlichem AdamW.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, rank=128,
                 update_proj_gap=200, scale=0.25, min_dim=256):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), eps=eps, weight_decay=weight_decay, rank=rank,
                                      update_proj_gap=update_proj_gap, scale=scale, min_dim=min_dim))

    @staticmethod
    def _eligible(p: torch.Tensor, group: dict[str, Any]) -> bool:
        return p.ndim == 2 and min(p.shape) > max(group["rank"], 1) and min(p.shape) >= group["min_dim"]

    def projected_state_bytes(self) -> int:
        """Aktueller Speicher der Optimierer-Zustände (zur Kontrolle der Ersparnis)."""
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if not st:
                    st["step"] = 0
                st["step"] += 1
                k = st["step"]
                low_rank = self._eligible(p, group)
                if low_rank:
                    g32 = g.float()
                    if "proj" not in st or (k - 1) % group["update_proj_gap"] == 0:
                        u, _, vh = torch.linalg.svd(g32, full_matrices=False)
                        rank = group["rank"]
                        # kürzere Seite projizieren: m ≤ n → links (P = U_r), sonst rechts (P = V_r)
                        st["left"] = p.shape[0] <= p.shape[1]
                        st["proj"] = (u[:, :rank] if st["left"] else vh[:rank, :].T).to(g.dtype).contiguous()
                    proj = st["proj"].float()
                    r = proj.T @ g32 if st["left"] else g32 @ proj
                else:
                    r = g.float()
                if "m" not in st:
                    st["m"], st["v"] = torch.zeros_like(r), torch.zeros_like(r)
                st["m"].mul_(b1).add_(r, alpha=1 - b1)
                st["v"].mul_(b2).addcmul_(r, r, value=1 - b2)
                step_dir = (st["m"] / (1 - b1 ** k)) / ((st["v"] / (1 - b2 ** k)).sqrt() + group["eps"])
                if low_rank:
                    step_dir = (proj @ step_dir if st["left"] else step_dir @ proj.T) * group["scale"]
                if group["weight_decay"]:
                    p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(step_dir.to(p.dtype), alpha=-group["lr"])
        return loss


class GaLoreConfig(AdamWConfig):
    __omit__ = ("amsgrad", "fused")
    rank = Param(128, min=1, tooltip=T(
        "Rang der Gradienten-Projektion. Zustands-Speicher ∝ rank statt Zeilenzahl.",
        "Kleiner = weniger Speicher, aber gröbere Updates; der volle Rang entspricht AdamW.",
        "128…512 (Modellbreite/4)."))
    update_proj_gap = Param(200, min=1, tooltip=T(
        "Schritte zwischen zwei SVD-Neubestimmungen der Projektion.", "Die SVD ist teuer; selten genügt.", "200."),
        level=Level.ADVANCED)
    scale = Param(0.25, min=0.0, tooltip=T(
        "Skalierung der zurückprojizierten Updates (wirkt wie ein Lernraten-Faktor der Matrizen).",
        "Gleicht die kleinere Update-Energie im niedrigen Rang aus.", "0.25."), level=Level.ADVANCED)
    min_dim = Param(256, min=1, tooltip=T(
        "Matrizen mit kleinerer Seite als dies laufen mit gewöhnlichem AdamW.", "Kleine Matrizen sparen kaum Speicher.",
        "256."), level=Level.EXPERT)


R("galore", lambda a, g: GaLoreAdamW(g, **_kw(a, "lr", "betas", "eps", "weight_decay", "rank", "update_proj_gap",
                                                  "scale", "min_dim")),
  config=GaLoreConfig, level=Level.ADVANCED, tags=("speichersparend",), aliases=("galore_adamw",), tooltip=T(
      "GaLore-AdamW: Optimierer-Zustände im niedrigen Rang der Gradienten.",
      "Spart 60–80 % des Optimierer-Speichers bei vollem Gewichtstraining – 7B-Modelle auf 24-GB-GPUs.",
      "Speicher ist knapp und LoRA ist nicht gewünscht (volle Gewichte trainieren)."))
