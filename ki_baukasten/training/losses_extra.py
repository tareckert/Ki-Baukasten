"""
ki_baukasten.training.losses_extra
==================================

Weitere Verlustfunktionen (Registry ``loss``):

==================  ===============================================================================================
Verlust             Einsatz
==================  ===============================================================================================
``triplet``         Einbettungen lernen (Gesichter, Suche): Anker näher an Positiven als an Negativen
``supcon``          Supervised Contrastive Learning: alle Beispiele einer Klasse rücken zusammen
``ctc``             Folgen ohne Ausrichtung (Spracherkennung, Handschrift/OCR)
``tversky``         Segmentierung mit getrennter Gewichtung von Falsch-Positiven/-Negativen (+ ``gamma`` = Focal)
``asymmetric``      Multi-Label mit sehr vielen Negativen (Asymmetric Loss)
``poly1``           Kreuzentropie + Polynomterm (PolyLoss) – oft +0.5…1 % ohne Mehrkosten
``logit_adjusted``  Klassifikation mit stark ungleich verteilten Klassen (Long-Tail)
``ordinal_emd``     Ordinale Klassen (Bewertungen 1–5): Earth-Mover-Distanz der kumulativen Verteilungen
``laplace_nll``     Regression mit Unsicherheit, robust gegen Ausreißer (Laplace statt Normalverteilung)
==================  ===============================================================================================
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..core import Level, Param, T
from .losses import LOSSES, LossConfig, _flatten_logits

R = LOSSES.register


# ===========================================================================
# Metrisches Lernen
# ===========================================================================

class TripletConfig(LossConfig):
    margin = Param(0.2, min=0.0, tooltip=T(
        "Mindestabstand zwischen Positiv- und Negativabstand.", "Erzwingt einen Sicherheitsabstand der Klassen.",
        "0.2 (normierte Einbettungen), 1.0 sonst."))
    mining = Param("batch_hard", choices={
        "batch_hard": "pro Anker das schwerste Positiv und schwerste Negativ im Batch (stark, braucht ≥ 2 Beispiele je Klasse)",
        "semi_hard": "Negative, die weiter weg als das Positiv, aber noch innerhalb des Abstands liegen",
        "all": "alle gültigen Tripel (stabil, aber viele leichte)"}, tooltip=T(
        "Wie Tripel im Batch gewählt werden (Online-Mining).", "Schwere Tripel lehren am meisten; leichte tragen nichts bei.",
        "batch_hard (Standard); 'all' bei kleinen Batches."))
    distance = Param("euclidean", choices={"euclidean": "euklidischer Abstand", "cosine": "Kosinus-Abstand (1 − cos)"},
                     tooltip=T("Abstandsmaß der Einbettungen.", "Passt zur späteren Nutzung (Suche nach Nähe).", "euclidean."))
    normalize = Param(True, tooltip=T("Einbettungen vorher auf Länge 1 normieren.", "Stabiler, Abstände vergleichbar.",
                                      "an."), level=Level.ADVANCED)


class Triplet(nn.Module):
    def __init__(self, a: TripletConfig):
        super().__init__()
        self.a = a

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        emb = pred.float().reshape(pred.shape[0], -1)
        y = target.reshape(-1).long()
        if self.a.normalize or self.a.distance == "cosine":
            emb = F.normalize(emb, dim=-1)
        dist = (1 - emb @ emb.T) if self.a.distance == "cosine" else torch.cdist(emb, emb)
        same = y[:, None] == y[None, :]
        eye = torch.eye(len(y), dtype=torch.bool, device=y.device)
        pos, neg = same & ~eye, ~same
        if not pos.any() or not neg.any():
            return emb.sum() * 0.0                               # Batch ohne gültige Tripel: Verlust 0 (mit Gradient)
        m = self.a.margin
        if self.a.mining == "batch_hard":
            hardest_pos = (dist * pos).amax(1)
            hardest_neg = dist.masked_fill(~neg, float("inf")).amin(1)
            valid = pos.any(1) & neg.any(1)
            return F.relu(hardest_pos - hardest_neg + m)[valid].mean()
        # alle Tripel (a, p, n): d(a,p) − d(a,n) + m
        trip = dist[:, :, None] - dist[:, None, :] + m
        mask = pos[:, :, None] & neg[:, None, :]
        if self.a.mining == "semi_hard":
            mask &= (dist[:, None, :] > dist[:, :, None]) & (trip > 0)
            if not mask.any():
                return emb.sum() * 0.0
            return trip[mask].mean()
        loss = F.relu(trip)[mask]
        positive = loss[loss > 1e-9]
        return positive.mean() if len(positive) else emb.sum() * 0.0


R("triplet", lambda a: Triplet(a), config=TripletConfig, level=Level.ADVANCED, tags=("einbettung",), tooltip=T(
    "Triplet-Verlust mit Online-Mining.", "Lernt Einbettungen, in denen gleiche Klassen nah und fremde fern liegen.",
    "Ähnlichkeitssuche, Wiedererkennung, Few-Shot."))


class SupConConfig(LossConfig):
    temperature = Param(0.1, min=1e-3, tooltip=T(
        "Temperatur der Ähnlichkeitsverteilung.", "Kleiner = schärfere Trennung, empfindlicher gegen Ausreißer.",
        "0.07…0.2."))
    normalize = Param(True, tooltip=T("Einbettungen normieren.", "Kosinus-Ähnlichkeit statt Skalarprodukt.", "an."),
                      level=Level.ADVANCED)


class SupCon(nn.Module):
    """Supervised Contrastive Loss (Khosla et al. 2020); ``pred`` ``[B, D]`` oder ``[B, Views, D]``."""

    def __init__(self, a: SupConConfig):
        super().__init__()
        self.a = a

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        z = pred.float()
        if z.dim() == 2:
            z = z.unsqueeze(1)
        b, v, d = z.shape
        z = z.reshape(b * v, d)
        if self.a.normalize:
            z = F.normalize(z, dim=-1)
        y = target.reshape(-1).long().repeat_interleave(v)
        sim = z @ z.T / self.a.temperature
        n = b * v
        eye = torch.eye(n, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(eye, float("-inf"))
        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos = (y[:, None] == y[None, :]) & ~eye
        count = pos.sum(1)
        valid = count > 0
        if not valid.any():
            return z.sum() * 0.0
        mean_pos = (log_prob.masked_fill(~pos, 0.0)).sum(1)[valid] / count[valid]
        return -mean_pos.mean()


R("supcon", lambda a: SupCon(a), config=SupConConfig, level=Level.ADVANCED, tags=("einbettung",), tooltip=T(
    "Supervised Contrastive Loss.", "Zieht alle Beispiele einer Klasse zusammen – bessere Merkmale als reine Kreuzentropie.",
    "Bildklassifikation mit Vorab-Training der Einbettung, Few-Shot."))


# ===========================================================================
# CTC
# ===========================================================================

class CTCConfig(LossConfig):
    blank = Param(0, min=0, tooltip=T("Index des Leerzeichens (Blank) in den Klassen.", "CTC braucht eine Blank-Klasse.", "0."))
    pad_value = Param(-100, tooltip=T(
        "Wert, mit dem die Zielfolgen aufgefüllt sind (zählt nicht zur Länge).", "Zielfolgen haben verschiedene Längen.",
        "-100."))
    zero_infinity = Param(True, tooltip=T(
        "Unendliche Verluste (Ziel länger als Eingabe) auf 0 setzen.", "Verhindert NaN durch einzelne unmögliche Beispiele.",
        "an."))
    reduction = Param("mean", choices={"mean": "Mittel (durch Ziellängen geteilt)", "sum": "Summe"}, level=Level.ADVANCED,
                      tooltip=T("Zusammenfassung über den Batch.", "'mean' teilt je Beispiel durch die Ziellänge.", "mean."))


class CTC(nn.Module):
    """CTC-Verlust: ``pred`` Logits ``[B, T, C]``, ``target`` ``[B, S]`` aufgefüllt mit ``pad_value``."""

    def __init__(self, a: CTCConfig):
        super().__init__()
        self.a = a

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if pred.dim() != 3:
            raise ValueError("ctc braucht Logits [Batch, Zeit, Klassen].")
        logp = pred.float().log_softmax(-1).transpose(0, 1)                 # [T, B, C]
        t = target.long()
        valid = t != self.a.pad_value
        lengths = valid.sum(1)
        flat = t[valid]
        inputs = torch.full((pred.shape[0],), pred.shape[1], dtype=torch.long, device=pred.device)
        return F.ctc_loss(logp, flat, inputs, lengths, blank=self.a.blank, reduction=self.a.reduction,
                          zero_infinity=self.a.zero_infinity)


R("ctc", lambda a: CTC(a), config=CTCConfig, level=Level.ADVANCED, tags=("sequenz",), tooltip=T(
    "CTC: Folgen ohne Zeitzuordnung lernen.", "Erlaubt Spracherkennung/OCR ohne zeichengenaue Beschriftung.",
    "Audio → Text, Handschrift, Kennzeichen."))


# ===========================================================================
# Segmentierung / Multi-Label / Long-Tail / Ordinal / Regression
# ===========================================================================

class TverskyConfig(LossConfig):
    alpha = Param(0.3, min=0.0, max=1.0, tooltip=T(
        "Gewicht der Falsch-Positiven.", "Höher = Falschalarme stärker bestrafen.", "0.3 (mehr Gewicht auf Recall)."))
    beta = Param(0.7, min=0.0, max=1.0, tooltip=T(
        "Gewicht der Falsch-Negativen.", "Höher = Übersehenes stärker bestrafen (kleine Objekte).", "0.7."))
    gamma = Param(1.0, min=0.1, tooltip=T(
        "Exponent (Focal Tversky): < 1 fokussiert auf schwierige Fälle.", "Hilft bei sehr kleinen Strukturen.",
        "1 (aus) bzw. 0.75."), level=Level.ADVANCED)
    smooth = Param(1.0, min=0.0, tooltip=T("Glättung gegen 0/0.", "Stabil bei leeren Masken.", "1."), level=Level.ADVANCED)
    ignore_index = Param(-100, tooltip=T("Ignorierter Zielwert.", "Padding/unbekannte Pixel.", "-100."), level=Level.EXPERT)


class Tversky(nn.Module):
    def __init__(self, a: TverskyConfig):
        super().__init__()
        self.a = a

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        a = self.a
        if pred.shape == target.shape:                                     # Binär/Multi-Label: Logits + {0,1}
            prob, onehot, valid = pred.float().sigmoid(), target.float(), torch.ones_like(target, dtype=torch.bool)
            dims = tuple(range(1, pred.dim()))
        else:                                                               # Klassen: Logits [B, C, ...] + Indizes [B, ...]
            c = pred.shape[1]
            valid = (target != a.ignore_index).unsqueeze(1)
            prob = pred.float().softmax(1)
            onehot = F.one_hot(target.clamp_min(0).long(), c).movedim(-1, 1).float()
            dims = tuple(range(2, pred.dim()))
        prob, onehot = prob * valid, onehot * valid
        tp = (prob * onehot).sum(dims)
        fp = (prob * (1 - onehot)).sum(dims)
        fn = ((1 - prob) * onehot).sum(dims)
        score = (tp + a.smooth) / (tp + a.alpha * fp + a.beta * fn + a.smooth)
        return ((1 - score) ** a.gamma).mean()


R("tversky", lambda a: Tversky(a), config=TverskyConfig, tags=("segmentierung",), aliases=("focal_tversky",),
  level=Level.ADVANCED, tooltip=T(
      "Tversky-Verlust (mit Focal-Option): Dice mit getrennten Gewichten für Falsch-Positive und -Negative.",
      "Bei kleinen Strukturen ist Übersehenes schlimmer als ein Falschalarm – hier einstellbar.",
      "Medizinische Segmentierung, Defekterkennung."))


class AsymmetricConfig(LossConfig):
    gamma_neg = Param(4.0, min=0.0, tooltip=T("Fokus-Exponent der Negativen.", "Dämpft die vielen leichten Negativen.", "4."))
    gamma_pos = Param(1.0, min=0.0, tooltip=T("Fokus-Exponent der Positiven.", "Positive weniger dämpfen.", "0…1."))
    clip = Param(0.05, min=0.0, max=0.5, tooltip=T(
        "Wahrscheinlichkeits-Verschiebung der Negativen (Probability Shifting).", "Verwirft sehr leichte Negative ganz; "
        "hilft gegen falsch beschriftete Negative.", "0.05."), level=Level.ADVANCED)


class Asymmetric(nn.Module):
    def __init__(self, a: AsymmetricConfig):
        super().__init__()
        self.a = a

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        a = self.a
        p = pred.float().sigmoid()
        t = target.float().reshape(p.shape)
        p_neg = (p - a.clip).clamp_min(0) if a.clip else p
        pos = t * (1 - p).pow(a.gamma_pos) * torch.log(p.clamp_min(1e-8))
        neg = (1 - t) * p_neg.pow(a.gamma_neg) * torch.log((1 - p_neg).clamp_min(1e-8))
        return -(pos + neg).sum(-1).mean()


R("asymmetric", lambda a: Asymmetric(a), config=AsymmetricConfig, level=Level.ADVANCED, tags=("multilabel",),
  aliases=("asl",), tooltip=T(
      "Asymmetric Loss für Multi-Label.", "Mit hunderten möglichen Etiketten sind fast alle Negativ – dieser Verlust "
      "verhindert, dass sie das Lernen dominieren.", "Mehrfach-Etikettierung (Bilder, Themen)."))


class Poly1Config(LossConfig):
    epsilon = Param(1.0, tooltip=T(
        "Gewicht des Polynomterms ε·(1 − p_t).", "Verschiebt die Gewichtung hin zu schwierigen/leichten Beispielen.",
        "Kleine Datensätze 1–2; ImageNet 2; -0.5…1 ausprobieren."))
    label_smoothing = Param(0.0, min=0.0, max=1.0, tooltip=T("Label Smoothing der Kreuzentropie.", "Weniger Überkonfidenz.", "0…0.1."),
                            group="Regularisierung")
    ignore_index = Param(-100, tooltip=T("Ignorierter Zielwert.", "Padding.", "-100."), level=Level.ADVANCED)


class Poly1(nn.Module):
    def __init__(self, a: Poly1Config):
        super().__init__()
        self.a = a

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits, t = _flatten_logits(pred.float(), target.long())
        ce = F.cross_entropy(logits, t, reduction="none", ignore_index=self.a.ignore_index,
                             label_smoothing=self.a.label_smoothing)
        valid = t != self.a.ignore_index
        pt = logits.softmax(-1).gather(-1, t.clamp_min(0).unsqueeze(-1)).squeeze(-1)
        loss = ce + self.a.epsilon * (1 - pt)
        return loss[valid].mean() if valid.any() else logits.sum() * 0.0


R("poly1", lambda a: Poly1(a), config=Poly1Config, level=Level.ADVANCED, tags=("klassifikation",), aliases=("polyloss",),
  tooltip=T("PolyLoss (Poly-1): Kreuzentropie + ε·(1 − p_t).", "Ein zusätzlicher Parameter, der die Kreuzentropie oft verbessert.",
            "Klassifikation, wenn ein paar Zehntel Prozent zählen."))


class LogitAdjustedConfig(LossConfig):
    class_counts = Param([], item_type=float, min=0.0, tooltip=T(
        "Häufigkeit jeder Klasse im Training (leer = gleich verteilt).", "Daraus entsteht der Klassen-Prior.",
        "z. B. [5000, 500, 50]."))
    tau = Param(1.0, min=0.0, tooltip=T(
        "Stärke der Anpassung (τ·log Prior).", "1 = Bayes-optimal für ausgewogene Testdaten.", "1."))
    ignore_index = Param(-100, tooltip=T("Ignorierter Zielwert.", "Padding.", "-100."), level=Level.ADVANCED)


class LogitAdjusted(nn.Module):
    """Logit-adjustierte Kreuzentropie (Menon et al. 2021): beim Training wird ``τ·log π_c`` auf die Logits addiert."""

    def __init__(self, a: LogitAdjustedConfig):
        super().__init__()
        self.a = a
        counts = torch.tensor(a.class_counts, dtype=torch.float32)
        self.register_buffer("log_prior", (counts / counts.sum()).clamp_min(1e-12).log() if len(counts) else torch.zeros(0),
                             persistent=False)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits, t = _flatten_logits(pred.float(), target.long())
        if self.log_prior.numel():
            if self.log_prior.numel() != logits.shape[-1]:
                raise ValueError(f"class_counts hat {self.log_prior.numel()} Einträge, das Modell {logits.shape[-1]} Klassen.")
            logits = logits + self.a.tau * self.log_prior.to(logits.device)
        return F.cross_entropy(logits, t, ignore_index=self.a.ignore_index)


R("logit_adjusted", lambda a: LogitAdjusted(a), config=LogitAdjustedConfig, level=Level.ADVANCED,
  tags=("klassifikation", "long-tail"), tooltip=T(
      "Logit-adjustierte Kreuzentropie für ungleich verteilte Klassen.",
      "Gleicht seltene Klassen theoretisch begründet aus (statt sie blind höher zu gewichten).",
      "Long-Tail-Klassifikation (wenige häufige, viele seltene Klassen)."))


class OrdinalEMDConfig(LossConfig):
    power = Param(2.0, min=1.0, max=2.0, tooltip=T(
        "Exponent des Abstands (1 = L1, 2 = quadratisch/Cramér).", "2 bestraft weit daneben liegende Klassen stärker.", "2."))


class OrdinalEMD(nn.Module):
    """Earth-Mover-Distanz zwischen den kumulativen Verteilungen: falsche Nachbarklasse kostet wenig, ferne viel."""

    def __init__(self, a: OrdinalEMDConfig):
        super().__init__()
        self.a = a

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits, t = _flatten_logits(pred.float(), target.long())
        cdf_pred = logits.softmax(-1).cumsum(-1)
        cdf_true = (torch.arange(logits.shape[-1], device=t.device)[None, :] >= t[:, None]).float()
        return (cdf_pred - cdf_true).abs().pow(self.a.power).sum(-1).mean()


R("ordinal_emd", lambda a: OrdinalEMD(a), config=OrdinalEMDConfig, level=Level.ADVANCED, tags=("klassifikation", "ordinal"),
  aliases=("emd",), tooltip=T(
      "Earth-Mover-Distanz für geordnete Klassen.", "Eine 4 statt 5 ist weniger falsch als eine 1 – das lernt das Modell.",
      "Sterne-Bewertungen, Schweregrade, Altersgruppen."))


class LaplaceNLL(nn.Module):
    """Negative Log-Likelihood einer Laplace-Verteilung; ``pred`` ``[..., 2]`` = (Lage, log-Skala)."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loc, log_b = pred.float()[..., 0], pred.float()[..., 1].clamp(-15, 15)
        t = target.float().reshape(loc.shape)
        return (log_b + (t - loc).abs() / log_b.exp()).mean()


R("laplace_nll", lambda a: LaplaceNLL(), config=LossConfig, level=Level.ADVANCED, tags=("regression", "unsicherheit"),
  tooltip=T("Laplace-NLL: Vorhersage von Wert und Unsicherheit, robust gegen Ausreißer.",
            "Wie gaussian_nll, aber Ausreißer ziehen das Modell weniger aus der Bahn.", "Regression mit Unsicherheit."))
