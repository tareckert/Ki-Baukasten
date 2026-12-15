"""
ki_baukasten.analysis.stats
===========================

Kleine, abhängigkeitsfreie Statistik für ehrliche Bewertungen: Mittelwert und Streuung, Quantile der
t-Verteilung (für Konfidenzintervalle aus wenigen Kreuzvalidierungs-Teilen), Perzentile (Bootstrap).
"""

from __future__ import annotations

import math
from collections.abc import Sequence


def mean_std(values: Sequence[float]) -> tuple[float, float]:
    """Mittelwert und Stichproben-Standardabweichung (n − 1; bei einem Wert 0)."""
    n = len(values)
    if n == 0:
        return math.nan, math.nan
    m = sum(values) / n
    if n == 1:
        return m, 0.0
    return m, math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def _betacf(a: float, b: float, x: float) -> float:
    """Kettenbruch der unvollständigen Beta-Funktion (Lentz-Verfahren)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    """Regularisierte unvollständige Beta-Funktion I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    """Verteilungsfunktion der t-Verteilung mit ``df`` Freiheitsgraden."""
    x = df / (df + t * t)
    tail = 0.5 * _betai(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_quantile(p: float, df: float) -> float:
    """Quantil der t-Verteilung (Bisektion auf ``t_cdf``; exakt genug für Konfidenzintervalle)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p muss zwischen 0 und 1 liegen.")
    if df <= 0:
        raise ValueError("df muss positiv sein.")
    if p == 0.5:
        return 0.0
    lo, hi = -1.0, 1.0
    while t_cdf(lo, df) > p:
        lo *= 2.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-10 * max(1.0, abs(mid)):
            break
    return 0.5 * (lo + hi)


def t_interval(values: Sequence[float], confidence: float = 0.95,
               extra_variance: float = 0.0) -> tuple[float, float]:
    """Konfidenzintervall des Mittelwerts (t-Verteilung, df = n − 1).

    ``extra_variance``: Zusatzanteil zur Varianz des Mittelwerts – für Kreuzvalidierung die Korrektur nach
    Nadeau & Bengio (2003): Var = (1/n + n_test/n_train) · s², weil sich die Trainingsmengen der Teile überlappen
    und ein einfaches Intervall viel zu schmal wäre."""
    n = len(values)
    m, s = mean_std(values)
    if n < 2 or not math.isfinite(s):
        return m, m
    se = math.sqrt(s * s * (1.0 / n + extra_variance))
    q = t_quantile(0.5 + confidence / 2.0, n - 1)
    return m - q * se, m + q * se


def percentile(values: Sequence[float], q: float) -> float:
    """Perzentil ``q`` (0…100) mit linearer Interpolation."""
    data = sorted(values)
    if not data:
        return math.nan
    pos = (len(data) - 1) * q / 100.0
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return data[lo] + (data[hi] - data[lo]) * (pos - lo)


__all__ = ["mean_std", "percentile", "t_cdf", "t_interval", "t_quantile"]
