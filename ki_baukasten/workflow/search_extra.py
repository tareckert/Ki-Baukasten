"""
ki_baukasten.workflow.search_extra
==================================

**Erweiterte Suche**: bessere Verfahren, Statistik und Protokoll für die automatische Suche (``workflow.search``).

=============  =====================================================================================
Verfahren      Idee
=============  =====================================================================================
``tpe``        Tree-structured Parzen Estimator (Bergstra et al. 2011): lernt aus den bisherigen Versuchen, in
               welchen Bereichen gute und schlechte Einstellungen liegen, und probiert dort, wo „gut“ wahrscheinlich
               und „schlecht“ unwahrscheinlich ist
``cmaes``      CMA-ES (Hansen): passt Mittelwert, Schrittweite und Korrelationen einer Normalverteilung an die
               besten Punkte an – stark bei glatten, zusammenhängenden Zahlenräumen
``asha``       Successive Halving / ASHA (Li et al. 2018): viele Kandidaten mit kleinem Budget starten, nur das
               beste Drittel bekommt jeweils das Dreifache – spart den Großteil der Rechenzeit
``hyperband``  mehrere Successive-Halving-Läufe mit unterschiedlicher Aggressivität (Li et al. 2017)
``nsga2``      Mehrziel-Optimierung (Deb et al. 2002): z. B. Verlust **und** Parameterzahl – Ergebnis ist die
               Pareto-Front, keine einzelne Zahl
``island``     Inselmodell: mehrere Populationen entwickeln sich getrennt und tauschen ihre Besten aus – mehr
               Vielfalt, weniger frühes Festfahren
``map_elites`` Qualität + Vielfalt (Mouret & Clune 2015): ein Raster über zwei Einstellungen, jede Zelle behält
               ihren besten Versuch – zeigt, *wo* im Suchraum Gutes liegt
=============  =====================================================================================

Dazu: **Journal** (JSONL, Wiederaufnahme nach Abbruch ohne Wiederholung fertiger Versuche), **Zeitlimit je Versuch**,
**Mehrfach-Seeds für die Finalisten** (Mittelwert, Streuung, 95-%-Intervall) und vollständige Fehlermeldungen.
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Callable

BIG = 1e30


# ===========================================================================
# Journal (JSONL) – Wiederaufnahme
# ===========================================================================

class Journal:
    """Protokoll aller Versuche als JSON-Zeilen. Wer dieselbe Suche mit demselben Seed erneut startet, bekommt fertige
    Versuche aus dem Journal zurück (ohne neu zu rechnen) und rechnet erst ab dem Abbruch weiter."""

    def __init__(self, path: str | Path, resume: bool = True):
        self.path = Path(path)
        self.cache: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            if resume:
                for line in self.path.read_text(encoding="utf-8").splitlines():
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue                       # halb geschriebene letzte Zeile nach einem Absturz
                    if isinstance(rec, dict) and rec.get("art") == "versuch" and "key" in rec:
                        self.cache[rec["key"]] = rec
            else:
                os.replace(self.path, self.path.with_name(self.path.name + ".alt"))   # nichts stillschweigend überschreiben

    @staticmethod
    def key(params: dict[str, Any], steps: int, seed: int) -> str:
        return json.dumps({"p": params, "s": steps, "r": seed}, sort_keys=True, default=str, ensure_ascii=False)

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, default=str, allow_nan=False)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
            os.fsync(f.fileno())
        if record.get("art") == "versuch":
            self.cache[record["key"]] = record

    def start(self, method: str, metric: str, mode: str) -> None:
        self.append({"art": "start", "verfahren": method, "metrik": metric, "modus": mode, "zeit": time.strftime("%Y-%m-%dT%H:%M:%S")})


def _clean(value: Any) -> Any:
    """JSON-sicher: NaN/Inf → None."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return value


def trial_record(index: int, key: str, trial: Any) -> dict[str, Any]:
    return _clean({"art": "versuch", "i": index, "key": key, "params": trial.params, "steps": trial.steps, "seed": trial.seed,
                   "generation": trial.generation, "score": trial.score if math.isfinite(trial.score) else None,
                   "metrics": trial.metrics, "measures": trial.measures, "sekunden": round(trial.seconds, 3),
                   "fehler": trial.error, "hinweis": trial.note})


# ===========================================================================
# Statistik für Finalisten
# ===========================================================================

_T975 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 15: 2.13, 20: 2.09, 30: 2.04}


def confidence_interval(values: list[float], level: float = 0.95) -> tuple[float, float, float]:
    """(Mittelwert, Standardabweichung, Halbbreite des 95-%-Intervalls nach Student-t)."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, 0.0, math.inf
    sd = statistics.stdev(values)
    df = n - 1
    t = _T975.get(df) or next((v for k, v in sorted(_T975.items()) if k >= df), 1.96)
    return mean, sd, t * sd / math.sqrt(n)


# ===========================================================================
# TPE
# ===========================================================================

def _kde_logpdf(x: float, points: list[float], bandwidth: float) -> float:
    """Log-Dichte eines Parzen-Fensters im Einheitsintervall (gleichgewichtete Gauß-Kerne + gleichverteilter Prior)."""
    n = len(points)
    total = 1.0                                              # Prior: Gleichverteilung auf [0, 1] mit Gewicht 1 Punkt
    for p in points:
        z = (x - p) / bandwidth
        total += math.exp(-0.5 * z * z) / (bandwidth * math.sqrt(2 * math.pi))
    return math.log(total / (n + 1))


def _category_freq(points: list[float], k: int) -> list[float]:
    counts = [1.0] * k                                   # Laplace-Glättung
    for p in points:
        counts[min(k - 1, int(p * k))] += 1.0
    total = sum(counts)
    return [c / total for c in counts]


def _tpe_suggest(dims: list[Any], xs: list[list[float]], ys: list[float], rng: random.Random, gamma: float = 0.1,
                 candidates: int = 24) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: ys[i])
    n_good = max(1, int(math.ceil(gamma * len(xs))))
    good = [xs[i] for i in order[:n_good]]
    bad = [xs[i] for i in order[n_good:]] or good

    def per_dim(d: int) -> tuple[list[float], list[float], float, float]:
        g, b = [p[d] for p in good], [p[d] for p in bad]
        sigma = lambda pts: max(0.04, (statistics.pstdev(pts) if len(pts) > 1 else 0.3) * len(pts) ** (-1 / 5))   # noqa: E731
        return g, b, sigma(g), sigma(b)

    stats = [per_dim(d) for d in range(len(dims))]
    best, best_score = None, -math.inf
    for _ in range(candidates):
        cand, score = [], 0.0
        for d, dim in enumerate(dims):
            g, b, sg, sb = stats[d]
            if dim.choices is not None:
                k = len(dim.choices)
                lg, lb = _category_freq(g, k), _category_freq(b, k)
                idx = rng.choices(range(k), weights=lg)[0]
                cand.append((idx + 0.5) / k)
                score += math.log(lg[idx]) - math.log(lb[idx])
            else:
                center = rng.choice(g) if rng.random() > 1 / (len(g) + 1) else rng.random()
                u = min(1.0, max(0.0, rng.gauss(center, sg)))
                cand.append(u)
                score += _kde_logpdf(u, g, sg) - _kde_logpdf(u, b, sb)
        if score > best_score:
            best, best_score = cand, score
    return best or [rng.random() for _ in dims]


def run_tpe(dims, s, rng, evaluate, start, result, say) -> None:
    n_startup = max(5, min(s.trials // 4, 10))
    xs: list[list[float]] = []
    ys: list[float] = []
    for i in range(s.trials):
        if i == 0:
            u = list(start)
        elif len(xs) < n_startup:
            u = [rng.random() for _ in dims]
        else:
            u = _tpe_suggest(dims, xs, ys, rng)
        t = evaluate(u, i // max(1, s.population))
        xs.append(u)
        ys.append(t.score if math.isfinite(t.score) else BIG)


# ===========================================================================
# CMA-ES
# ===========================================================================

def run_cmaes(dims, s, rng, evaluate, start, result, say) -> None:
    """(μ/μ_w, λ)-CMA-ES im Einheitswürfel (Randpunkte werden begrenzt). Eigenzerlegung per ``torch.linalg.eigh``."""
    import torch

    n = len(dims)
    lam = max(4, s.population)
    mu = lam // 2
    w = [math.log(mu + 0.5) - math.log(i + 1) for i in range(mu)]
    sw = sum(w)
    w = [x / sw for x in w]
    mueff = 1.0 / sum(x * x for x in w)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0.0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chi_n = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    gen_rng = torch.Generator().manual_seed(s.seed + 17)

    mean = torch.tensor(start, dtype=torch.float64)
    sigma = 0.3
    C = torch.eye(n, dtype=torch.float64)
    pc = torch.zeros(n, dtype=torch.float64)
    ps = torch.zeros(n, dtype=torch.float64)
    budget = s.trials
    for gen in range(s.generations):
        if len(result.trials) >= budget and gen > 0:
            break
        evals, vecs = torch.linalg.eigh(C)
        evals = evals.clamp_min(1e-20)
        D = evals.sqrt()
        pop = []
        for _ in range(lam):
            z = torch.randn(n, dtype=torch.float64, generator=gen_rng)
            y = vecs @ (D * z)
            x = (mean + sigma * y).clamp(0.0, 1.0)
            pop.append((x, y))
        scores = []
        for x, _ in pop:
            t = evaluate([float(v) for v in x], gen)
            scores.append(t.score if math.isfinite(t.score) else BIG)
        order = sorted(range(lam), key=lambda i: scores[i])
        chosen = [pop[i] for i in order[:mu]]
        # y aus den begrenzten Punkten neu bestimmen (der Algorithmus „sieht“ nur, was wirklich bewertet wurde)
        ys = [(x - mean) / sigma for x, _ in chosen]
        y_w = sum(wi * yi for wi, yi in zip(w, ys))
        mean = mean + sigma * y_w
        invsqrt = vecs @ torch.diag(1.0 / D) @ vecs.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (invsqrt @ y_w)
        hsig = float(ps.norm() / math.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chi_n < 1.4 + 2 / (n + 1))
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * y_w
        rank_mu = sum(wi * torch.outer(yi, yi) for wi, yi in zip(w, ys))
        C = (1 - c1 - cmu) * C + c1 * (torch.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C) + cmu * rank_mu
        C = (C + C.T) / 2
        sigma *= math.exp((cs / damps) * (float(ps.norm()) / chi_n - 1))
        sigma = min(1.0, max(1e-3, sigma))
        say(f"  CMA-ES Generation {gen + 1}: Schrittweite σ={sigma:.3f}")


# ===========================================================================
# Successive Halving / ASHA und Hyperband
# ===========================================================================

def _rungs(s) -> list[int]:
    """Budgets (Schritte) je Stufe: von ``min_steps`` in Faktoren ``eta`` bis ``steps_per_trial``."""
    top = s.steps_per_trial
    eta = max(2, int(s.eta))
    low = s.min_steps or max(1, top // (eta ** 2))
    budgets = [min(top, low)]
    while budgets[-1] < top:
        budgets.append(min(top, budgets[-1] * eta))
    return budgets


def successive_halving(dims, s, rng, evaluate, configs: list[list[float]], budgets: list[int], bracket: int = 0) -> None:
    eta = max(2, int(s.eta))
    alive = configs
    for rung, steps in enumerate(budgets):
        scored = [(evaluate(u, rung, steps=steps).score, u) for u in alive]
        scored.sort(key=lambda x: x[0])
        keep = max(1, len(alive) // eta) if rung < len(budgets) - 1 else len(alive)
        alive = [u for _, u in scored[:keep]]


def run_asha(dims, s, rng, evaluate, start, result, say) -> None:
    budgets = _rungs(s)
    configs = [list(start)] + [[rng.random() for _ in dims] for _ in range(max(1, s.trials) - 1)]
    say(f"  Successive Halving: {len(configs)} Kandidaten, Budgets {budgets} Schritte, Faktor {int(s.eta)}")
    successive_halving(dims, s, rng, evaluate, configs, budgets)


def run_hyperband(dims, s, rng, evaluate, start, result, say) -> None:
    eta = max(2, int(s.eta))
    budgets_all = _rungs(s)
    s_max = len(budgets_all) - 1
    first = True
    for bracket in range(s_max, -1, -1):
        n = max(1, int(math.ceil((s_max + 1) / (bracket + 1) * eta ** bracket)))
        n = min(n, max(1, s.trials))
        budgets = budgets_all[s_max - bracket:]
        configs = [[rng.random() for _ in dims] for _ in range(n)]
        if first:
            configs[0] = list(start)
            first = False
        say(f"  Hyperband-Lauf {s_max - bracket + 1}/{s_max + 1}: {n} Kandidaten ab {budgets[0]} Schritten")
        successive_halving(dims, s, rng, evaluate, configs, budgets, bracket)


# ===========================================================================
# NSGA-II (Mehrziel)
# ===========================================================================

def dominates(a: list[float], b: list[float]) -> bool:
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def non_dominated_sort(objs: list[list[float]]) -> list[list[int]]:
    n = len(objs)
    dominated_by: list[list[int]] = [[] for _ in range(n)]
    count = [0] * n
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                dominated_by[p].append(q)
            elif dominates(objs[q], objs[p]):
                count[p] += 1
        if count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                count[q] -= 1
                if count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]


def crowding_distance(objs: list[list[float]], front: list[int]) -> dict[int, float]:
    dist = dict.fromkeys(front, 0.0)
    if len(front) <= 2:
        return dict.fromkeys(front, math.inf)
    for m in range(len(objs[0])):
        ordered = sorted(front, key=lambda i: objs[i][m])
        lo, hi = objs[ordered[0]][m], objs[ordered[-1]][m]
        dist[ordered[0]] = dist[ordered[-1]] = math.inf
        if hi - lo <= 0:
            continue
        for k in range(1, len(ordered) - 1):
            dist[ordered[k]] += (objs[ordered[k + 1]][m] - objs[ordered[k - 1]][m]) / (hi - lo)
    return dist


def _tournament(members: list, rank: dict[int, int], crowd: dict[int, float], rng: random.Random) -> list[float]:
    a, b = rng.sample(range(len(members)), 2) if len(members) > 1 else (0, 0)
    better = a if (rank[a], -crowd[a]) <= (rank[b], -crowd[b]) else b
    return members[better][0]


def run_nsga2(dims, s, rng, evaluate, start, result, say) -> None:
    def vec(t) -> list[float]:
        v = [t.objectives.get(name, math.inf) for name in result.objectives]
        return [x if math.isfinite(x) else BIG for x in v]

    pop = [list(start)] + [[rng.random() for _ in dims] for _ in range(s.population - 1)]
    trials = [evaluate(u, 0) for u in pop]
    members = list(zip(pop, trials))
    for gen in range(1, s.generations):
        objs = [vec(t) for _, t in members]
        fronts = non_dominated_sort(objs)
        rank, crowd = {}, {}
        for r, front in enumerate(fronts):
            for i in front:
                rank[i] = r
            crowd.update(crowding_distance(objs, front))

        children = []
        while len(children) < s.population:
            mother, father = _tournament(members, rank, crowd, rng), _tournament(members, rank, crowd, rng)
            child = [m if rng.random() < 0.5 else f for m, f in zip(mother, father)]
            child = [min(1.0, max(0.0, c + rng.gauss(0, 0.15))) if rng.random() < 0.4 else c for c in child]
            children.append(child)
        offspring = [(u, evaluate(u, gen)) for u in children]
        union = members + offspring
        objs = [vec(t) for _, t in union]
        chosen: list[int] = []
        for front in non_dominated_sort(objs):
            if len(chosen) + len(front) <= s.population:
                chosen += front
            else:
                cd = crowding_distance(objs, front)
                chosen += sorted(front, key=lambda i: -cd[i])[: s.population - len(chosen)]
                break
        members = [union[i] for i in chosen]
    front0 = non_dominated_sort([vec(t) for t in result.trials])[0]
    say(f"  Pareto-Front: {len(front0)} von {len(result.trials)} Versuchen")


# ===========================================================================
# Inselmodell
# ===========================================================================

def run_island(dims, s, rng, evaluate, start, result, say) -> None:
    k = max(2, int(s.islands))
    size = max(2, s.population)
    islands = []
    for i in range(k):
        pop = ([list(start)] if i == 0 else []) + [[rng.random() for _ in dims] for _ in range(size - (1 if i == 0 else 0))]
        islands.append([(evaluate(u, 0).score, u) for u in pop])
    for gen in range(1, s.generations):
        for i, scored in enumerate(islands):
            scored.sort(key=lambda x: x[0])
            nxt = [scored[0]]                                              # Elite bleibt

            def pick(pool=scored):
                a, b = rng.sample(pool, 2) if len(pool) > 1 else (pool[0], pool[0])
                return a[1] if a[0] <= b[0] else b[1]
            while len(nxt) < size:
                mother, father = pick(), pick()
                child = [m if rng.random() < 0.5 else f for m, f in zip(mother, father)]
                child = [min(1.0, max(0.0, c + rng.gauss(0, 0.15))) if rng.random() < 0.4 else c for c in child]
                nxt.append((evaluate(child, gen).score, child))
            islands[i] = nxt
        if gen % max(1, int(s.migration_interval)) == 0:                  # Ring: bester Einwohner wandert zur Nachbarinsel
            best = [min(isl, key=lambda x: x[0]) for isl in islands]
            for i in range(k):
                target = islands[(i + 1) % k]
                worst = max(range(len(target)), key=lambda j: target[j][0])
                target[worst] = best[i]
            say(f"  Inselmodell Generation {gen}: Austausch zwischen {k} Inseln")


# ===========================================================================
# MAP-Elites
# ===========================================================================

def run_map_elites(dims, s, rng, evaluate, start, result, say) -> None:
    paths = [d.path for d in dims]
    wanted = [p for p in (s.descriptors or []) if p in paths] or paths[:2]
    idx = [paths.index(p) for p in wanted][:2]
    bins = max(2, int(s.bins))
    archive: dict[tuple[int, ...], tuple[float, list[float]]] = {}

    def place(u: list[float], t) -> None:
        cell = tuple(min(bins - 1, int(u[i] * bins)) for i in idx)
        score = t.score if math.isfinite(t.score) else BIG
        if cell not in archive or score < archive[cell][0]:
            archive[cell] = (score, u)

    init = [list(start)] + [[rng.random() for _ in dims] for _ in range(max(1, s.population) - 1)]
    for u in init:
        place(u, evaluate(u, 0))
    for step in range(max(0, s.trials - len(init))):
        parent = rng.choice(list(archive.values()))[1]
        child = [min(1.0, max(0.0, c + rng.gauss(0, 0.2))) if rng.random() < 0.5 else c for c in parent]
        place(child, evaluate(child, 1 + step // max(1, s.population)))
    result.archive = {cell: (score, u) for cell, (score, u) in archive.items()}
    result.archive_axes = wanted
    say(f"  MAP-Elites: {len(archive)} von {bins ** len(idx)} Zellen belegt (Achsen: {', '.join(wanted)})")


# ===========================================================================
# Finalisten mit mehreren Seeds
# ===========================================================================

def rerun_finalists(s, result, evaluate_params_fn: Callable[..., Any], say) -> None:
    """Die besten ``finalists`` Versuche mit ``repeats`` weiteren Seeds neu bewerten: Mittelwert, Streuung, 95-%-Intervall.
    Gewählt wird danach nach dem **Mittelwert** – nicht nach dem glücklichsten Einzellauf."""
    pool = sorted((t for t in result.trials if math.isfinite(t.score) and t.steps == result.full_steps), key=lambda t: t.score)
    seen: set[str] = set()
    top = []
    for t in pool:
        key = json.dumps(t.params, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            top.append(t)
        if len(top) >= s.finalists:
            break
    for t in top:
        scores = [t.score]
        for r in range(max(1, int(s.repeats))):
            scores.append(evaluate_params_fn(t.params, 1000 + r))
        finite = [x for x in scores if math.isfinite(x)]
        t.repeats = scores
        if finite:
            mean, sd, half = confidence_interval(finite)
            t.mean, t.std, t.ci95 = mean, sd, half
        say("  Finalist: " + ", ".join(f"{k.split('.')[-1]}={v}" for k, v in t.params.items())
            + f"  →  {_show(t.mean, s.mode)} ± {sd:.3g} (n={len(finite)})")


def _show(score: float | None, mode: str) -> str:
    if score is None or not math.isfinite(score):
        return "–"
    return f"{-score if mode == 'max' else score:.4g}"
