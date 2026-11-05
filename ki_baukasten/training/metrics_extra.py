"""
ki_baukasten.training.metrics_extra
===================================

Weitere Metriken (Registry ``metric``) und Konfidenzintervalle.

=====================  ===========================================================================================
Aufgabe                Metriken
=====================  ===========================================================================================
Klassifikation         ``auprc`` (mittlere Präzision, robust bei seltenen Klassen), ``cohen_kappa``,
                       ``quadratic_kappa`` (ordinale Klassen), ``mrr`` (Rang der richtigen Klasse)
Ranking                ``ndcg`` (Bewertung von Ergebnislisten), ``map`` (Mean Average Precision über Klassen)
Sequenzen/Sprache      ``wer`` / ``cer`` (Wort-/Zeichenfehlerrate), ``rouge_1``, ``rouge_2``, ``rouge_l``
Regression             ``pearson``, ``spearman``, ``median_ae``, ``explained_variance``, ``rmsle``
=====================  ===========================================================================================

``bootstrap_ci`` schätzt für jede Metrik ein **Konfidenzintervall** durch Neuziehen der Testbeispiele – so sieht man,
ob 0.91 vs. 0.92 überhaupt ein Unterschied ist.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import torch

from ..core import BaseConfig, Level, Param, T
from .metrics import (HIGHER_IS_BETTER, METRICS, _cls, _confusion, _ids, _ngrams, _reg, _strip)

R = METRICS.register
_C, _RG = ("klassifikation",), ("regression",)


# ---------------------------------------------------------------------------------------------- Klassifikation
class KappaConfig(BaseConfig):
    weights = Param("none", choices={"none": "ungewichtet", "linear": "linear gewichtet", "quadratic": "quadratisch gewichtet"},
                    tooltip=T("Gewichtung der Abweichungen.", "Bei geordneten Klassen zählt ein großer Fehler mehr.", "quadratic für Ordinales."))


def _kappa(weights: str) -> Callable[[torch.Tensor, torch.Tensor], float]:
    def fn(pred: torch.Tensor, target: torch.Tensor) -> float:
        cm = _confusion(pred, target).double()
        c = cm.shape[0]
        n = cm.sum()
        if n == 0:
            return float("nan")
        idx = torch.arange(c, dtype=torch.double)
        w = torch.zeros(c, c, dtype=torch.double) if weights == "none" else (
            (idx[:, None] - idx[None, :]).abs() / max(1, c - 1))
        if weights == "none":
            w = 1 - torch.eye(c, dtype=torch.double)
        elif weights == "quadratic":
            w = w ** 2
        expected = cm.sum(1, keepdim=True) @ cm.sum(0, keepdim=True) / n
        denom = (w * expected).sum()
        return float(1 - (w * cm).sum() / denom) if denom > 0 else 1.0
    return fn


R("cohen_kappa", lambda a: _kappa(a.weights), config=KappaConfig, tags=_C, level=Level.ADVANCED, tooltip=T(
    "Cohens Kappa: Übereinstimmung abzüglich Zufall.", "Fairer als Genauigkeit bei ungleichen Klassen; 0 = Zufall, 1 = perfekt.",
    "Beschriftungs-Qualität, medizinische Befunde."))
R("quadratic_kappa", lambda a: _kappa("quadratic"), tags=_C, level=Level.ADVANCED, tooltip=T(
    "Quadratisch gewichtetes Kappa (QWK).", "Standard für ordinale Bewertungen: ferne Fehler zählen quadratisch.",
    "Sterne-Bewertungen, Schweregrade."))


def _average_precision(scores: torch.Tensor, pos: torch.Tensor) -> float:
    if not pos.any():
        return float("nan")
    order = scores.argsort(descending=True)
    hit = pos[order].double()
    cum = hit.cumsum(0)
    ranks = torch.arange(1, len(hit) + 1, dtype=torch.double)
    return float(((cum / ranks) * hit).sum() / hit.sum())


def _auprc(a):
    def fn(pred, target):
        logits, y, c = _cls(pred, target)
        if c == 2:
            return _average_precision(logits[:, 1] - logits[:, 0], y == 1)
        vals = [_average_precision(logits[:, k], y == k) for k in range(c)]
        vals = [v for v in vals if not math.isnan(v)]
        return sum(vals) / len(vals) if vals else float("nan")
    return fn


R("auprc", _auprc, tags=_C, aliases=("average_precision", "map"), tooltip=T(
    "Fläche unter der Präzisions-Recall-Kurve (mittlere Präzision, bei mehreren Klassen: Mittel über die Klassen).",
    "Aussagekräftiger als AUROC, wenn die Positiven selten sind.", "Seltene Ereignisse, Betrugserkennung, Anomalien."))


def _mrr(a):
    def fn(pred, target):
        logits, y, _ = _cls(pred, target)
        if not len(y):
            return float("nan")
        true = logits.gather(1, y[:, None])
        rank = (logits > true).sum(1) + 1
        return float((1.0 / rank.double()).mean())
    return fn


R("mrr", _mrr, tags=_C, level=Level.ADVANCED, tooltip=T(
    "Mean Reciprocal Rank: Mittel von 1/Rang der richtigen Klasse.", "Zeigt, wie weit oben die richtige Antwort steht.",
    "Suche, Empfehlungen, Frage-Antwort mit Kandidaten."))


class NDCGConfig(BaseConfig):
    k = Param(10, min=1, tooltip=T("Nur die ersten k Positionen zählen.", "Nutzer sehen nur die Spitze der Liste.", "5…10."))


def _ndcg(a):
    def fn(pred, target):
        if pred.dim() != 2 or target.shape != pred.shape:
            raise ValueError("ndcg braucht Scores [Anfragen, Kandidaten] und Relevanzen derselben Form.")
        k = min(a.k, pred.shape[1])
        order = pred.float().argsort(1, descending=True)[:, :k]
        rel = target.float().gather(1, order)
        discount = 1.0 / torch.log2(torch.arange(2, k + 2, dtype=torch.float32))
        dcg = ((2 ** rel - 1) * discount).sum(1)
        ideal = target.float().sort(1, descending=True).values[:, :k]
        idcg = ((2 ** ideal - 1) * discount).sum(1)
        ok = idcg > 0
        return float((dcg[ok] / idcg[ok]).mean()) if ok.any() else float("nan")
    return fn


R("ndcg", _ndcg, config=NDCGConfig, tags=("ranking",), level=Level.ADVANCED, tooltip=T(
    "nDCG@k: Qualität einer sortierten Ergebnisliste (Relevanz, vorne zählt mehr).", "Standardmaß für Suche und Empfehlungen.",
    "Ranking-Modelle."))


# ---------------------------------------------------------------------------------------------- Sequenzen
def _edit_distance(a: list[int], b: list[int]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _error_rate(a):
    def fn(pred, target):
        hyp, ref = _ids(pred).tolist(), target.tolist()
        errors = total = 0
        for h, r in zip(hyp, ref):
            h, r = _strip(h), _strip(r)
            errors += _edit_distance(h, r)
            total += len(r)
        return errors / total if total else float("nan")
    return fn


R("wer", _error_rate, tags=("sprache", "seq2seq"), tooltip=T(
    "Wortfehlerrate (Editierabstand / Länge der Referenz) auf Token-Folgen.", "Standardmaß der Spracherkennung; kleiner ist besser.",
    "Spracherkennung, Transkription."))
R("cer", _error_rate, tags=("sprache", "seq2seq"), tooltip=T(
    "Zeichenfehlerrate (bei zeichenweisen Tokens identisch zur WER-Rechnung).", "Feiner als WER, robust gegen Wortgrenzen.",
    "OCR, Handschrift, Tokenisierung auf Zeichenebene."))


def _f1(overlap: float, hyp: int, ref: int) -> float:
    if not hyp or not ref or not overlap:
        return 0.0
    p, r = overlap / hyp, overlap / ref
    return 2 * p * r / (p + r)


def _rouge_n(n: int):
    def factory(a):
        def fn(pred, target):
            scores = []
            for h, r in zip(_ids(pred).tolist(), target.tolist()):
                h, r = _strip(h), _strip(r)
                gh, gr = _ngrams(h, n), _ngrams(r, n)
                scores.append(_f1(sum((gh & gr).values()), sum(gh.values()), sum(gr.values())))
            return sum(scores) / len(scores) if scores else float("nan")
        return fn
    return factory


def _lcs(a: list[int], b: list[int]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def _rouge_l(a):
    def fn(pred, target):
        scores = []
        for h, r in zip(_ids(pred).tolist(), target.tolist()):
            h, r = _strip(h), _strip(r)
            scores.append(_f1(_lcs(h, r), len(h), len(r)))
        return sum(scores) / len(scores) if scores else float("nan")
    return fn


for _name, _n in (("rouge_1", 1), ("rouge_2", 2)):
    R(_name, _rouge_n(_n), tags=("sprache", "seq2seq"), level=Level.ADVANCED, tooltip=T(
        f"ROUGE-{_n} (F1 der {_n}-Gramme).", "Standard für Zusammenfassungen.", "Zusammenfassung, Textgenerierung."))
R("rouge_l", _rouge_l, tags=("sprache", "seq2seq"), level=Level.ADVANCED, tooltip=T(
    "ROUGE-L (F1 der längsten gemeinsamen Teilfolge).", "Berücksichtigt die Reihenfolge, ohne feste n-Gramm-Länge.",
    "Zusammenfassung, Textgenerierung."))


# ---------------------------------------------------------------------------------------------- Regression
def _rank(x: torch.Tensor) -> torch.Tensor:
    order = x.argsort()
    ranks = torch.empty_like(x, dtype=torch.double)
    ranks[order] = torch.arange(len(x), dtype=torch.double)
    # Bindungen: mittlerer Rang
    uniq, inv, counts = torch.unique(x, return_inverse=True, return_counts=True)
    sums = torch.zeros(len(uniq), dtype=torch.double).scatter_add_(0, inv, ranks)
    return (sums / counts)[inv]


def _corr(x: torch.Tensor, y: torch.Tensor) -> float:
    x, y = x.double() - x.double().mean(), y.double() - y.double().mean()
    denom = x.norm() * y.norm()
    return float((x * y).sum() / denom) if denom > 0 else float("nan")


def _simple(fn: Callable[[torch.Tensor, torch.Tensor], float]) -> Callable:
    def factory(a):
        return lambda pred, target: fn(*_reg(pred, target))
    return factory


R("pearson", _simple(_corr), tags=_RG, tooltip=T("Pearson-Korrelation von Vorhersage und Ziel.", "Misst den linearen Zusammenhang, unabhängig von Skala.",
                                                  "Regression, Bewertungsmodelle."))
R("spearman", _simple(lambda p, t: _corr(_rank(p), _rank(t))), tags=_RG, tooltip=T(
    "Spearman-Rangkorrelation.", "Misst, ob die Reihenfolge stimmt – robust gegen Ausreißer und Nichtlinearität.",
    "Ranking, Qualitätsbewertung."))
R("median_ae", _simple(lambda p, t: float((p - t).abs().median())), tags=_RG, level=Level.ADVANCED, tooltip=T(
    "Median des absoluten Fehlers.", "Unempfindlich gegen wenige große Ausreißer.", "Regression mit Ausreißern."))
R("explained_variance", _simple(lambda p, t: float(1 - (t - p).var() / t.var()) if t.var() > 0 else float("nan")),
  tags=_RG, level=Level.ADVANCED, tooltip=T("Anteil der erklärten Varianz.", "Wie R², aber ohne systematischen Versatz zu bestrafen.",
                                             "Regression."))
R("rmsle", _simple(lambda p, t: float((torch.log1p(p.clamp_min(0)) - torch.log1p(t.clamp_min(0))).square().mean().sqrt())),
  tags=_RG, level=Level.ADVANCED, tooltip=T("Wurzel des mittleren quadrierten logarithmischen Fehlers.",
                                            "Relative Fehler zählen – gut bei Preisen und Zählwerten.", "Nachfrage, Preise."))

HIGHER_IS_BETTER.update({"auprc", "average_precision", "map", "cohen_kappa", "quadratic_kappa", "mrr", "ndcg", "rouge_1",
                         "rouge_2", "rouge_l", "pearson", "spearman", "explained_variance"})


# ---------------------------------------------------------------------------------------------- Konfidenzintervalle
def bootstrap_ci(fn: Callable[[Any, Any], float], pred: Any, target: Any, n_boot: int = 200, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Wert, untere und obere Grenze (Perzentil-Bootstrap) einer Metrik ``fn(pred, target)``.

    Die Beispiele werden ``n_boot``-mal mit Zurücklegen neu gezogen; das ``(1−alpha)``-Intervall der Werte ist
    das Konfidenzintervall. Beispiele ohne gültigen Wert (NaN) werden übersprungen.
    """
    n = len(target)
    gen = torch.Generator().manual_seed(seed)
    value = float(fn(pred, target))
    vals: list[float] = []
    for _ in range(n_boot):
        idx = torch.randint(0, n, (n,), generator=gen)
        try:
            v = float(fn(pred[idx], target[idx]))
        except Exception:  # noqa: BLE001 - Ziehung ohne gültige Beispiele
            continue
        if not math.isnan(v):
            vals.append(v)
    if len(vals) < max(5, n_boot // 10):
        return value, float("nan"), float("nan")
    vals.sort()
    lo = vals[int(len(vals) * alpha / 2)]
    hi = vals[min(len(vals) - 1, int(len(vals) * (1 - alpha / 2)))]
    return value, lo, hi
