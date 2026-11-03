"""
ki_baukasten.training.preference_extra
======================================

Weitere Präferenz-Verfahren (Registry ``paradigm``) – neben ``dpo`` und ``preference`` (Reward-Modell):

===========  ===========================================================================================================
``orpo``     **ORPO** (Hong et al. 2024): *referenzfrei* – Sprachmodell-Verlust + Odds-Ratio-Strafe in einem Schritt;
             kein Referenzmodell, kein vorheriges SFT nötig.
``simpo``    **SimPO** (Meng et al. 2024): *referenzfrei* – längennormierte Belohnung ``β/|y|·log π(y|x)`` mit
             Zielabstand γ; spart das Referenzmodell vollständig.
``kto``      **KTO** (Ethayarajh et al. 2024): lernt aus **einzelnen** Antworten mit Daumen hoch/runter (keine Paare
             nötig) – realistischer, weil Bewertungen meist ungepaart sind.
===========  ===========================================================================================================

Batches: ``orpo`` und ``simpo`` wie ``dpo`` (``chosen``/``rejected`` ``[B, T]``, optional ``*_mask`` für die
Antwort-Tokens); ``kto``: ``sequence`` ``[B, T]``, ``label`` ``[B]`` (1 = gut, 0 = schlecht), optional ``mask``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..core import BaseConfig, Level, Param, T
from .paradigms import DPO, PARADIGMS, Paradigm, sequence_logprob

R = PARADIGMS.register


class _ChunkMixin:
    def _seq(self, model, seq, mask):
        return sequence_logprob(model, seq, mask, getattr(self.cfg, "logprob_chunk", 0))


_CHUNK = Param(0, min=0, level=Level.EXPERT, tooltip=T(
    "Positionen pro Block bei den Log-Wahrscheinlichkeiten (0 = alles auf einmal).",
    "Spart Speicher bei großem Vokabular (blockweise mit Neuberechnung im Backward).", "256–1024."))


# ===========================================================================
# ORPO
# ===========================================================================

class ORPOConfig(BaseConfig):
    lam = Param(0.1, min=0.0, tooltip=T(
        "Gewicht der Odds-Ratio-Strafe (λ).", "Größer = Präferenz wichtiger als reines Nachsprechen der guten Antwort.",
        "0.05–0.5 (Original 0.1)."))
    logprob_chunk = _CHUNK


class ORPO(_ChunkMixin, Paradigm):
    """``L = NLL(chosen) − λ·log σ( log[odds(chosen)/odds(rejected)] )`` mit ``odds(y) = p/(1−p)``, ``p = π(y|x)^(1/|y|)``."""

    @staticmethod
    def _log_odds(avg_logp: torch.Tensor) -> torch.Tensor:
        avg_logp = avg_logp.clamp(max=-1e-6)
        return avg_logp - torch.log1p(-torch.exp(avg_logp))

    def compute(self, trainer, batch, train):
        mc, mr = batch.get("chosen_mask"), batch.get("rejected_mask")
        with trainer.autocast():
            sc, nc = self._seq(trainer.model, batch["chosen"], mc)
            sr, nr = self._seq(trainer.model, batch["rejected"], mr)
            avg_c, avg_r = sc / nc, sr / nr
            ratio = self._log_odds(avg_c) - self._log_odds(avg_r)
            loss = (-avg_c - self.cfg.lam * F.logsigmoid(ratio)).mean()
        ratio = ratio.detach()
        return loss, {"loss": loss.detach(), "accuracy": (ratio > 0).float().mean(), "nll": (-avg_c).mean().detach(),
                      "log_odds_ratio": ratio.mean()}


R("orpo", lambda a: ORPO(a), config=ORPOConfig, level=Level.ADVANCED, tags=("nlp", "praeferenz"), tooltip=T(
    "ORPO: Odds-Ratio-Präferenzoptimierung ohne Referenzmodell.",
    "Ein Schritt statt zwei (SFT + DPO) und kein zweites Modell im Speicher.",
    "Feintuning von Sprachmodellen mit Präferenzpaaren bei knappem Speicher."))


# ===========================================================================
# SimPO
# ===========================================================================

class SimPOConfig(BaseConfig):
    beta = Param(2.0, min=0.0, tooltip=T(
        "Skalierung der längennormierten Belohnung.", "Größer = schärfere Trennung gut/schlecht.", "2.0–2.5."))
    gamma = Param(0.5, min=0.0, tooltip=T(
        "Ziel-Abstand (Margin) zwischen guter und schlechter Antwort.", "Erzwingt einen Sicherheitsabstand.", "0.5–1.5."))
    sft_weight = Param(0.0, min=0.0, tooltip=T(
        "Zusätzlicher NLL-Anteil auf der guten Antwort (stabilisiert).", "Verhindert, dass beide Wahrscheinlichkeiten sinken.",
        "0 (aus) bis 0.1."), level=Level.ADVANCED)
    logprob_chunk = _CHUNK


class SimPO(_ChunkMixin, Paradigm):
    """``L = −log σ( β/|y_w|·log π(y_w) − β/|y_l|·log π(y_l) − γ )`` – referenzfrei."""

    def compute(self, trainer, batch, train):
        c = self.cfg
        with trainer.autocast():
            sc, nc = self._seq(trainer.model, batch["chosen"], batch.get("chosen_mask"))
            sr, nr = self._seq(trainer.model, batch["rejected"], batch.get("rejected_mask"))
            margin = c.beta * (sc / nc - sr / nr)
            loss = -F.logsigmoid(margin - c.gamma).mean()
            if c.sft_weight:
                loss = loss + c.sft_weight * (-(sc / nc)).mean()
        margin = margin.detach()
        return loss, {"loss": loss.detach(), "accuracy": (margin > 0).float().mean(), "reward_margin": margin.mean()}


R("simpo", lambda a: SimPO(a), config=SimPOConfig, level=Level.ADVANCED, tags=("nlp", "praeferenz"), tooltip=T(
    "SimPO: einfache, referenzfreie Präferenzoptimierung mit längennormierter Belohnung.",
    "Kein Referenzmodell → halber Speicher; die Längennormierung verhindert Vorliebe für lange Antworten.",
    "Präferenz-Feintuning von Sprachmodellen."))


# ===========================================================================
# KTO
# ===========================================================================

class KTOConfig(BaseConfig):
    beta = Param(0.1, min=0.0, tooltip=T(
        "Stärke der Bindung an die Referenz.", "Klein = stärkere Anpassung.", "0.1."))
    desirable_weight = Param(1.0, min=0.0, tooltip=T(
        "Gewicht guter Beispiele (λ_D).", "Gleicht ungleich viele gute/schlechte Beispiele aus.",
        "n_schlecht/n_gut · 1.0 bis 1.33."))
    undesirable_weight = Param(1.0, min=0.0, tooltip=T(
        "Gewicht schlechter Beispiele (λ_U).", "Wie oben.", "1.0."))
    reference = Param("auto", choices={
        "auto": "LoRA aktiv → Adapter abschalten, sonst eingefrorene Kopie", "copy": "eingefrorene Kopie",
        "adapter_off": "Modell ohne LoRA-Adapter", "precomputed": "ref_logp steht im Batch"},
        level=Level.ADVANCED, tooltip=T("Woher die Referenz-Richtlinie kommt.", "Mit LoRA ohne zusätzlichen Speicher.", "auto."))
    reference_checkpoint = Param(None, type=str, level=Level.ADVANCED, tooltip=T(
        "Gewichte der Referenz (None = Start-Modell).", "Ankerpunkt.", "Meist None."))
    allow_pickle = Param(False, level=Level.EXPERT, tooltip=T(
        "Referenz-Datei mit beliebigen Python-Objekten laden (Pickle).", "Standard: nur reine Tensoren.",
        "Nur bei vertrauenswürdigen Dateien."))
    logprob_chunk = _CHUNK


class KTO(DPO):
    """Kahneman-Tversky-Optimierung auf ungepaarten Beispielen (``label`` 1 = gut, 0 = schlecht)."""

    def compute(self, trainer, batch, train):
        c = self.cfg
        seq, mask, label = batch["sequence"], batch.get("mask"), batch["label"].float().reshape(-1)
        with trainer.autocast():
            policy = self._logp(trainer.model, seq, mask)
            ref = self._ref_logp(trainer, seq, mask, batch.get("ref_logp"))
            r = policy - ref
            kl = r.detach().mean().clamp_min(0.0)                       # Schätzung des KL-Terms im Batch
            good = 1.0 - torch.sigmoid(c.beta * (r - kl))
            bad = 1.0 - torch.sigmoid(c.beta * (kl - r))
            loss = torch.where(label > 0.5, c.desirable_weight * good, c.undesirable_weight * bad).mean()
        r = r.detach()
        return loss, {"loss": loss.detach(), "reward_good": (c.beta * r)[label > 0.5].mean() if (label > 0.5).any() else
                      torch.zeros((), device=r.device), "reward_bad": (c.beta * r)[label <= 0.5].mean() if (label <= 0.5).any()
                      else torch.zeros((), device=r.device)}


R("kto", lambda a: KTO(a), config=KTOConfig, level=Level.EXPERT, tags=("nlp", "praeferenz"), tooltip=T(
    "KTO: Präferenz-Lernen aus einzelnen Antworten mit gut/schlecht-Etikett.",
    "Keine Paare nötig – Daumen-hoch/-runter-Daten genügen.", "Nutzer-Feedback ohne direkten Vergleich."))
