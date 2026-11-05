"""
ki_baukasten.tensor.merge
=========================

**Modelle zusammenführen** – aus mehreren feingetunten Modellen *desselben* Ausgangsmodells eines machen, ohne
weiteres Training. Alle Verfahren arbeiten auf ``state_dict``\\s und sind in reinem PyTorch geschrieben.

=====================  ========================================================================================
Verfahren              Idee
=====================  ========================================================================================
``linear``             gewichteter Mittelwert (Model Soup)
``task_arithmetic``    ``Basis + s·Σ wᵢ·(Modellᵢ − Basis)`` (Ilharco et al. 2023): Fähigkeiten addieren
``ties``               Trim–Elect–Merge (Yadav et al. 2023): kleine Änderungen verwerfen, Vorzeichenkonflikte
                       per Mehrheit lösen, nur übereinstimmende Änderungen mitteln – weniger Interferenz
``dare``               zufällig 90 % der Änderungen verwerfen und den Rest hochskalieren (Yu et al. 2023);
                       danach Summe oder TIES
``slerp``              sphärische Interpolation zweier Modelle (hält die Gewichtsnorm besser als linear)
=====================  ========================================================================================

``Basis`` ist das Modell, aus dem die anderen hervorgingen. Ohne Basis gibt es nur ``linear`` und ``slerp``.
"""

from __future__ import annotations

from typing import Any

import torch

from ..core import ConfigError

State = dict[str, torch.Tensor]
METHODS = ("linear", "task_arithmetic", "ties", "dare", "slerp")


def check_compatible(states: list[State]) -> None:
    """Alle Modelle müssen dieselben Schlüssel und Formen haben (gleiche Architektur)."""
    ref = states[0]
    for i, st in enumerate(states[1:], 1):
        missing = set(ref) ^ set(st)
        if missing:
            raise ConfigError(f"Modell {i + 1} hat andere Gewichtsnamen als Modell 1 (z. B. {sorted(missing)[:3]}) – "
                              "nur Modelle gleicher Architektur lassen sich zusammenführen.")
        for k, v in ref.items():
            if st[k].shape != v.shape:
                raise ConfigError(f"Form von '{k}' passt nicht: {tuple(v.shape)} vs. {tuple(st[k].shape)} (Modell {i + 1}).")


def task_vectors(base: State, models: list[State]) -> list[State]:
    """Änderungen jedes Modells gegenüber der Basis (nur Gleitkomma-Gewichte)."""
    return [{k: (m[k].float() - base[k].float()) for k in base if base[k].is_floating_point()} for m in models]


def _norm_weights(weights: list[float] | None, n: int) -> list[float]:
    w = list(weights) if weights else [1.0] * n
    if len(w) != n:
        raise ConfigError(f"{len(w)} Gewichte für {n} Modelle angegeben.")
    return w


def merge_linear(models: list[State], weights: list[float] | None = None) -> State:
    w = _norm_weights(weights, len(models))
    total = float(sum(w))
    out: State = {}
    for k, ref in models[0].items():
        if not ref.is_floating_point():
            out[k] = ref.clone()
            continue
        out[k] = sum(m[k].float() * (wi / total) for m, wi in zip(models, w)).to(ref.dtype)
    return out


def merge_task_arithmetic(base: State, models: list[State], weights: list[float] | None = None, scale: float = 1.0
                          ) -> State:
    w = _norm_weights(weights, len(models))
    tv = task_vectors(base, models)
    out: State = {}
    for k, b in base.items():
        if not b.is_floating_point():
            out[k] = b.clone()
            continue
        out[k] = (b.float() + scale * sum(wi * t[k] for wi, t in zip(w, tv))).to(b.dtype)
    return out


def _trim(delta: torch.Tensor, density: float) -> torch.Tensor:
    """Behält die ``density`` Anteil betragsgrößten Einträge."""
    if density >= 1.0 or delta.numel() == 0:
        return delta
    k = max(1, int(round(density * delta.numel())))
    thr = delta.abs().flatten().kthvalue(delta.numel() - k + 1).values
    return delta * (delta.abs() >= thr)


def merge_ties(base: State, models: list[State], density: float = 0.2, scale: float = 1.0,
               weights: list[float] | None = None) -> State:
    """Trim–Elect–Merge (TIES)."""
    w = _norm_weights(weights, len(models))
    tv = task_vectors(base, models)
    out: State = {}
    for k, b in base.items():
        if not b.is_floating_point():
            out[k] = b.clone()
            continue
        stacked = torch.stack([_trim(t[k], density) * wi for t, wi in zip(tv, w)])        # Trim
        elected = torch.sign(stacked.sum(0))                                              # Elect (Masse entscheidet)
        elected = torch.where(elected == 0, torch.ones_like(elected), elected)
        agree = (torch.sign(stacked) == elected) & (stacked != 0)
        merged = (stacked * agree).sum(0) / agree.sum(0).clamp_min(1)                     # disjunktes Mittel
        out[k] = (b.float() + scale * merged).to(b.dtype)
    return out


def merge_dare(base: State, models: list[State], drop_rate: float = 0.9, rescale: bool = True, seed: int = 0,
               combine: str = "task_arithmetic", weights: list[float] | None = None, scale: float = 1.0,
               density: float = 0.2) -> State:
    """DARE: Änderungen zufällig verwerfen (``drop_rate``) und mit ``1/(1−drop_rate)`` hochskalieren."""
    if not 0.0 <= drop_rate < 1.0:
        raise ConfigError("drop_rate muss in [0, 1) liegen.")
    gen = torch.Generator().manual_seed(seed)
    pruned: list[State] = []
    for m in models:
        d: State = {}
        for k, b in base.items():
            if not b.is_floating_point():
                d[k] = m[k]
                continue
            delta = m[k].float() - b.float()
            keep = (torch.rand(delta.shape, generator=gen) >= drop_rate).to(delta.dtype)
            delta = delta * keep / (1.0 - drop_rate) if rescale else delta * keep
            d[k] = (b.float() + delta).to(b.dtype)
        pruned.append(d)
    if combine == "ties":
        return merge_ties(base, pruned, density=density, scale=scale, weights=weights)
    return merge_task_arithmetic(base, pruned, weights=weights, scale=scale)


def merge_slerp(a: State, b: State, t: float = 0.5, eps: float = 1e-6) -> State:
    """Sphärische lineare Interpolation je Tensor (``t = 0`` → a, ``t = 1`` → b)."""
    out: State = {}
    for k, x in a.items():
        if not x.is_floating_point():
            out[k] = x.clone()
            continue
        u, v = x.float().flatten(), b[k].float().flatten()
        un, vn = u.norm(), v.norm()
        if un < eps or vn < eps:
            out[k] = ((1 - t) * x.float() + t * b[k].float()).to(x.dtype)
            continue
        dot = (u / un * (v / vn)).sum().clamp(-1.0, 1.0)
        omega = torch.acos(dot)
        if float(torch.sin(omega)) < 1e-4:                                 # fast parallel → linear
            res = (1 - t) * u + t * v
        else:
            res = (torch.sin((1 - t) * omega) * u + torch.sin(t * omega) * v) / torch.sin(omega)
        out[k] = res.reshape(x.shape).to(x.dtype)
    return out


def merge_states(method: str, models: list[State], base: State | None = None, **options: Any) -> State:
    """Einstiegspunkt: ``method`` ∈ ``METHODS``; ``options`` je nach Verfahren (siehe die ``merge_*``-Funktionen)."""
    if method not in METHODS:
        raise ConfigError(f"Unbekanntes Verfahren '{method}'. Möglich: {', '.join(METHODS)}.")
    if not models:
        raise ConfigError("Keine Modelle zum Zusammenführen.")
    states = ([base] if base is not None else []) + models
    check_compatible(states)
    if method == "linear":
        return merge_linear(models, options.get("weights"))
    if method == "slerp":
        if len(models) != 2 and not (len(models) == 1 and base is not None):
            raise ConfigError("slerp verbindet genau zwei Modelle (a, b) – bzw. Basis und ein Modell.")
        a, b = (models[0], models[1]) if len(models) == 2 else (base, models[0])
        return merge_slerp(a, b, float(options.get("t", 0.5)))
    if base is None:
        raise ConfigError(f"'{method}' braucht ein Basismodell (das, aus dem die feingetunten Modelle hervorgingen).")
    if method == "task_arithmetic":
        return merge_task_arithmetic(base, models, options.get("weights"), float(options.get("scale", 1.0)))
    if method == "ties":
        return merge_ties(base, models, float(options.get("density", 0.2)), float(options.get("scale", 1.0)),
                          options.get("weights"))
    return merge_dare(base, models, float(options.get("drop_rate", 0.9)), bool(options.get("rescale", True)),
                      int(options.get("seed", 0)), str(options.get("combine", "task_arithmetic")), options.get("weights"),
                      float(options.get("scale", 1.0)), float(options.get("density", 0.2)))


def load_project_state(source: Any) -> State:
    """state_dict aus einem Projekt-Ordner, einer Projektinstanz oder einer Gewichtsdatei."""
    from pathlib import Path

    if hasattr(source, "_ensure_model"):
        return {k: v.detach().clone() for k, v in source._ensure_model().state_dict().items()}
    path = Path(source)
    if path.is_dir():
        from ..project import Project

        return {k: v.detach().clone() for k, v in Project.load(path)._ensure_model().state_dict().items()}
    from ..core.safeio import safe_load

    state = safe_load(path, "cpu", False, "Gewichtsdatei")
    return state.get("model", state) if isinstance(state, dict) else state


def merge_projects(method: str, sources: list[Any], base: Any = None, output: Any = None, **options: Any) -> Any:
    """Führt Projekte/Ordner/Dateien zusammen → Projekt mit der Architektur des ersten (bzw. der Basis).

    Beispiel: ``merge_projects("ties", ["feintuning_a", "feintuning_b"], base="ausgangsmodell", density=0.3)``.
    """
    from ..project import Project

    states = [load_project_state(s) for s in sources]
    base_state = load_project_state(base) if base is not None else None
    merged = merge_states(method, states, base_state, **options)
    template = base if base is not None else sources[0]
    project = Project(template.config.copy()) if hasattr(template, "_ensure_model") else Project.load(template)
    model = project._ensure_model()
    model.load_state_dict(merged)
    if output is not None:
        project.save(output)
    return project


__all__ = ["METHODS", "merge_states", "merge_projects", "merge_linear", "merge_task_arithmetic", "merge_ties", "merge_dare",
           "merge_slerp", "task_vectors", "load_project_state", "check_compatible"]
