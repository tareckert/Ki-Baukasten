"""
ki_baukasten.memory.quant_extra
===============================

**Kalibrierte Quantisierung** – bessere Gewichte bei gleicher Bitbreite. Alle Verfahren erzeugen dasselbe
``QuantLinear``-Format wie die einfache Quantisierung (``memory.quant``); LoRA/QLoRA, Export, Ressourcenplan und
Merging funktionieren unverändert weiter.

=================  =======================================================================================================
Verfahren          Idee
=================  =======================================================================================================
``rtn``            Round-to-Nearest (Grundlinie, keine Daten)
``clip``           datenfrei: je Gruppe die Clipping-Schwelle wählen, die den Lp-Fehler minimiert (HQQ-artig)
``gptq``           GPTQ (Frantar et al. 2022): Spalte für Spalte runden, den Rundungsfehler mit der inversen Hesse-
                   Matrix (aus Kalibrierungsdaten) auf noch nicht quantisierte Spalten verteilen
``awq``            AWQ (Lin et al. 2023): wichtige Eingangskanäle (große Aktivierungen) vor dem Runden hochskalieren,
                   die Skalierung wird zur Laufzeit rückgängig gemacht (``input_scale``)
``ternary``        BitNet b1.58: Gewichte ∈ {−1, 0, +1}·Skala (2 Bit gespeichert, ~1,58 Bit Information)
=================  =======================================================================================================

Außerdem: ``layer_sensitivity`` misst je Schicht, wie stark die Qualität unter Quantisierung leidet, und
``allocate_bits`` verteilt daraus ein Bit-Budget (empfindliche Schichten 8 Bit, robuste 4 Bit oder ternär) –
``quantize_mixed`` setzt den Plan um.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from ..core import ConfigError
from .quant import QuantLinear, _groups, _pack2, _pack4, _set, dequantize_weight, quantize_weight

CALIBRATED = ("rtn", "clip", "gptq", "awq")


# ---------------------------------------------------------------------------------------------- Ganzzahlen → Format
def _qmax(fmt: str) -> int:
    return {"int8": 127, "int4": 7}[fmt]


def pack_ints(q: torch.Tensor, scales: torch.Tensor, fmt: str, group_size: int | None, shape: tuple[int, int]
              ) -> dict[str, torch.Tensor]:
    """Ganzzahl-Matrix ``q`` (``[out, in]``, Werte im Bereich des Formats) und Skalen ``[out, n_groups]`` in das
    ``QuantLinear``-Layout bringen (identisch zu ``quantize_weight``)."""
    out_f, in_f = shape
    g = in_f if group_size is None else min(group_size, in_f)
    pad = (-in_f) % g
    if pad:
        q = torch.nn.functional.pad(q, (0, pad))
    q = q.reshape(out_f, -1, g)
    if fmt == "int8":
        data = q.clamp(-127, 127).to(torch.int8)
    elif fmt == "int4":
        data = _pack4((q.clamp(-8, 7) + 8))
    elif fmt == "ternary":
        data = _pack2((q.clamp(-1, 1) + 1))
    else:
        raise ConfigError(f"Format '{fmt}' wird von der kalibrierten Quantisierung nicht unterstützt (int8, int4, ternary).")
    return {"qweight": data, "scales": scales.to(torch.float16), "pad": torch.tensor(pad)}


def make_quant_linear(linear: nn.Module, packed: dict[str, torch.Tensor], fmt: str, group_size: int | None,
                      input_scale: torch.Tensor | None = None) -> QuantLinear:
    """``QuantLinear`` aus fertigen Daten bauen (Bias und Gradientenschalter wie das Original)."""
    q = QuantLinear(linear.in_features, linear.out_features, linear.bias is not None, fmt, group_size)
    dev = linear.weight.device
    q.qweight, q.scales = packed["qweight"].to(dev), packed["scales"].to(dev)
    q.pad = int(packed["pad"])
    if linear.bias is not None:
        q.bias = nn.Parameter(linear.bias.detach().clone(), requires_grad=linear.bias.requires_grad)
    if input_scale is not None:
        q.register_buffer("input_scale", input_scale.to(dev).float())
    return q


def ternary_quantize(w: torch.Tensor, group_size: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    """BitNet-b1.58-Quantisierung: Skala = Mittel von |w| je Gruppe, Werte = round(w/Skala) ∈ {−1, 0, 1}."""
    grouped, _ = _groups(w.float(), group_size)
    scale = grouped.abs().mean(-1, keepdim=True).clamp_min(1e-8)
    q = (grouped / scale).round().clamp(-1, 1)
    return q.reshape(w.shape[0], -1)[:, :w.shape[1]], scale.squeeze(-1)


# ---------------------------------------------------------------------------------------------- RTN / Clip (datenfrei)
def _grid_scale(grouped: torch.Tensor, qmax: int, shrink: torch.Tensor | None = None) -> torch.Tensor:
    absmax = grouped.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    scale = absmax / qmax
    return scale if shrink is None else scale * shrink


def rtn_quantize(w: torch.Tensor, fmt: str, group_size: int | None) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-to-Nearest → (Ganzzahlen ``[out, in]``, Skalen ``[out, n_groups]``)."""
    if fmt == "ternary":
        return ternary_quantize(w, group_size)
    qm = _qmax(fmt)
    grouped, _ = _groups(w.float(), group_size)
    scale = _grid_scale(grouped, qm)
    q = (grouped / scale).round().clamp(-qm - (fmt == "int4"), qm)
    return q.reshape(w.shape[0], -1)[:, :w.shape[1]], scale.squeeze(-1)


def clip_quantize(w: torch.Tensor, fmt: str, group_size: int | None, p: float = 0.7, grid: int = 24,
                  min_shrink: float = 0.55) -> tuple[torch.Tensor, torch.Tensor]:
    """Datenfreie Verbesserung von RTN: je Gruppe die Skala (Clipping-Schwelle) wählen, die ``‖w − Q(w)‖_p`` minimiert
    (p < 1 zieht die Skala auf die Masse der Gewichte statt auf Ausreißer; HQQ-artig)."""
    if fmt == "ternary":
        return ternary_quantize(w, group_size)
    qm = _qmax(fmt)
    lo = -qm - (fmt == "int4")
    grouped, _ = _groups(w.float(), group_size)
    base = grouped.abs().amax(-1, keepdim=True).clamp_min(1e-12) / qm
    best_err = torch.full_like(base, float("inf"))
    best_scale = base.clone()
    for shrink in torch.linspace(min_shrink, 1.0, grid):
        scale = base * shrink
        q = (grouped / scale).round().clamp(lo, qm)
        err = (grouped - q * scale).abs().pow(p).sum(-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, scale, best_scale)
    q = (grouped / best_scale).round().clamp(lo, qm)
    return q.reshape(w.shape[0], -1)[:, :w.shape[1]], best_scale.squeeze(-1)


def _dequant_ints(q: torch.Tensor, scales: torch.Tensor, group_size: int | None, in_f: int) -> torch.Tensor:
    g = in_f if group_size is None else min(group_size, in_f)
    pad = (-in_f) % g
    qq = torch.nn.functional.pad(q, (0, pad)) if pad else q
    return (qq.reshape(q.shape[0], -1, g) * scales.float().unsqueeze(-1)).reshape(q.shape[0], -1)[:, :in_f]


# ---------------------------------------------------------------------------------------------- GPTQ
def gptq_quantize(w: torch.Tensor, hessian: torch.Tensor, fmt: str = "int4", group_size: int | None = 128,
                  percdamp: float = 0.01, actorder: bool = False, blocksize: int = 128
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQ für eine Gewichtsmatrix ``w`` ``[out, in]`` mit Hesse-Matrix ``H = 2·XᵀX`` ``[in, in]``.

    Liefert (Ganzzahlen, Skalen) wie ``rtn_quantize`` – aber die Ganzzahlen sind so gewählt, dass der Fehler der
    Schichtausgabe ``W·X`` minimal bleibt.
    """
    if fmt not in ("int4", "int8"):
        raise ConfigError("GPTQ unterstützt int4 und int8.")
    qm = _qmax(fmt)
    lo = -qm - (fmt == "int4")
    W = w.detach().float().clone()
    out_f, cols = W.shape
    H = hessian.detach().float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    perm = None
    if actorder:                                    # wichtige Spalten (große Hesse-Diagonale) zuerst
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
    damp = percdamp * torch.mean(torch.diag(H))
    H += damp * torch.eye(cols, dtype=H.dtype)
    L = torch.linalg.cholesky(H)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)

    g = cols if group_size is None else min(group_size, cols)
    block = max(1, min(blocksize, g)) if group_size is not None else min(blocksize, cols)
    n_groups = -(-cols // g)
    scales = torch.zeros(out_f, n_groups)
    if group_size is None:                           # eine Skala je Zeile aus den Originalgewichten
        scales[:, 0] = W.abs().amax(1).clamp_min(1e-12) / qm
    Q = torch.zeros_like(W)
    ints = torch.zeros_like(W)
    for i1 in range(0, cols, block):
        i2 = min(i1 + block, cols)
        W1 = W[:, i1:i2].clone()
        Err = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = i1 + i
            if group_size is not None and col % g == 0:
                end = min(col + g, cols)
                inside = W1[:, i:min(i + g, i2 - i1)] if end <= i2 else W1[:, i:]
                rest = W[:, i2:end] if end > i2 else W[:, :0]
                span = torch.cat([inside, rest], dim=1)
                scales[:, col // g] = span.abs().amax(1).clamp_min(1e-12) / qm
            s = scales[:, col // g if group_size is not None else 0]
            wcol = W1[:, i]
            q = (wcol / s).round().clamp(lo, qm)
            ints[:, col] = q
            deq = q * s
            Q[:, col] = deq
            err = (wcol - deq) / Hinv1[i, i]
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err[:, i] = err
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    if perm is not None:
        inv = torch.argsort(perm)
        ints = ints[:, inv]
        # Skalen gehören zu Gruppen der permutierten Reihenfolge → Gruppen auf die Originalspalten abbilden ist nicht
        # möglich; daher mit permutierten Gruppen neu als Raster der Originalordnung berechnen (exakte Rekonstruktion).
        deq = Q[:, inv]
        grouped, _ = _groups(deq, group_size)
        sc = _grid_scale(grouped, qm)
        ints = (grouped / sc).round().clamp(lo, qm).reshape(out_f, -1)[:, :cols]
        scales = sc.squeeze(-1)
    return ints, scales


# ---------------------------------------------------------------------------------------------- Kalibrierung (Hooks)
@dataclass
class LayerStats:
    """Statistik der Eingänge einer Schicht: Hesse-Matrix, mittlere |x| je Kanal und eine Stichprobe der Zeilen."""
    hessian: torch.Tensor | None = None
    abs_sum: torch.Tensor | None = None
    rows: int = 0
    sample: list[torch.Tensor] = field(default_factory=list)
    sampled: int = 0

    def add(self, x: torch.Tensor, keep_rows: int, with_hessian: bool) -> None:
        x = x.detach().float().reshape(-1, x.shape[-1])
        n = x.shape[0]
        if with_hessian:
            h = x.T @ x
            self.hessian = h if self.hessian is None else self.hessian + h
        s = x.abs().sum(0)
        self.abs_sum = s if self.abs_sum is None else self.abs_sum + s
        if self.sampled < keep_rows:
            take = x[: keep_rows - self.sampled]
            self.sample.append(take.clone())
            self.sampled += take.shape[0]
        self.rows += n

    @property
    def mean_abs(self) -> torch.Tensor:
        return self.abs_sum / max(1, self.rows)

    def x_sample(self) -> torch.Tensor:
        return torch.cat(self.sample, 0) if self.sample else torch.zeros(0, 0)

    def h(self) -> torch.Tensor:
        return 2.0 * self.hessian / max(1, self.rows)


def collect_stats(model: nn.Module, names: list[str], batches: list[Any], with_hessian: bool = True, keep_rows: int = 512
                  ) -> dict[str, LayerStats]:
    """Ein Durchlauf über ``batches``; sammelt für die Linear-Schichten ``names`` die Eingabestatistik."""
    from ..compress.methods import _call

    stats = {n: LayerStats() for n in names}
    handles = []
    for n in names:
        mod = model.get_submodule(n)

        def hook(_m, args, key=n):
            stats[key].add(args[0], keep_rows, with_hessian)

        handles.append(mod.register_forward_pre_hook(hook))
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            for b in batches:
                _call(model, b)
    finally:
        for h in handles:
            h.remove()
        model.train(was)
    return stats


def _targets(model: nn.Module, skip: str | None, only: str | None) -> list[str]:
    rx_skip = re.compile(skip) if skip else None
    rx_only = re.compile(only) if only else None
    out = []
    for name, m in model.named_modules():
        if type(m) is not nn.Linear:
            continue
        if (rx_skip and rx_skip.search(name)) or (rx_only and not rx_only.search(name)):
            continue
        out.append(name)
    return out


def _group_names(names: list[str]) -> list[list[str]]:
    """Schichten nach Transformer-Block (``…<n>.``) bündeln – ein Kalibrierungsdurchlauf je Block (Reihenfolge der
    Ausführung: bereits quantisierte Blöcke liefern die Eingänge der folgenden)."""
    groups: dict[str, list[str]] = {}
    for n in names:
        m = re.match(r"^(.*?\.\d+)\.", n)
        groups.setdefault(m.group(1) if m else n, []).append(n)
    return list(groups.values())


def layer_error(w: torch.Tensor, deq: torch.Tensor, x: torch.Tensor) -> float:
    """Relativer Fehler der Schichtausgabe ``‖XWᵀ − XŴᵀ‖² / ‖XWᵀ‖²`` auf einer Stichprobe ``x`` (bzw. Frobenius ohne x)."""
    if x.numel() == 0:
        return float((w - deq).square().sum() / w.square().sum().clamp_min(1e-12))
    ref = x @ w.T
    return float((ref - x @ deq.T).square().sum() / ref.square().sum().clamp_min(1e-12))


# ---------------------------------------------------------------------------------------------- AWQ
def awq_search(w: torch.Tensor, stats: LayerStats, fmt: str, group_size: int | None, grid: int = 20
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Beste Kanalskalierung ``s = mean|x|^α`` (α aus einem Gitter) → (``s`` ``[in]``, α)."""
    x = stats.x_sample()
    mean = stats.mean_abs.clamp_min(1e-5)
    best = (float("inf"), 0.0, torch.ones_like(mean))
    for k in range(grid + 1):
        alpha = k / grid
        s = mean.pow(alpha)
        s = (s / torch.sqrt(s.max() * s.min())).clamp_min(1e-4)
        q, sc = rtn_quantize(w * s, fmt, group_size)
        deq = _dequant_ints(q, sc, group_size, w.shape[1]) / s
        err = layer_error(w, deq, x)
        if err < best[0]:
            best = (err, alpha, s)
    return best[2], torch.tensor(best[1])


# ---------------------------------------------------------------------------------------------- Hauptfunktion
def quantize_calibrated(model: nn.Module, method: str = "gptq", batches: list[Any] | None = None, fmt: str = "int4",
                        group_size: int | None = 128, skip: str | None = "lm_head", only: str | None = None,
                        percdamp: float = 0.01, actorder: bool = False, awq_grid: int = 20, keep_rows: int = 512,
                        plan: dict[str, str] | None = None) -> dict[str, Any]:
    """Quantisiert alle ``nn.Linear`` mit dem Verfahren ``method`` (rtn · clip · gptq · awq) → Bericht.

    ``gptq`` und ``awq`` brauchen Kalibrierungs-``batches`` (wenige hundert repräsentative Beispiele genügen).
    ``plan`` ({Schichtname: Format}) überschreibt ``fmt`` je Schicht (siehe :func:`allocate_bits`).
    """
    if method not in CALIBRATED:
        raise ConfigError(f"Unbekanntes Verfahren '{method}'. Möglich: {', '.join(CALIBRATED)}.")
    if method in ("gptq", "awq") and not batches:
        raise ConfigError(f"'{method}' braucht Kalibrierungsdaten (batches) – z. B. project.quantize(method='{method}').")
    names = _targets(model, skip, only)
    if not names:
        raise ConfigError("Keine passende lineare Schicht zum Quantisieren gefunden.")
    report: dict[str, Any] = {"methode": method, "schichten": {}, "format": fmt}
    for group in _group_names(names):
        need_stats = method in ("gptq", "awq")
        stats = collect_stats(model, group, batches or [], with_hessian=(method == "gptq"), keep_rows=keep_rows) \
            if need_stats else {}
        for name in group:
            lin = model.get_submodule(name)
            f = (plan or {}).get(name, fmt)
            w = lin.weight.detach().float()
            in_scale = None
            if f == "ternary" or method == "rtn":
                q, sc = rtn_quantize(w, f, group_size)
            elif method == "clip":
                q, sc = clip_quantize(w, f, group_size)
            elif method == "gptq":
                q, sc = gptq_quantize(w, stats[name].h(), f, group_size, percdamp, actorder)
            else:                                    # awq
                s, _alpha = awq_search(w, stats[name], f, group_size, awq_grid)
                q, sc = rtn_quantize(w * s, f, group_size)
                in_scale = s
            packed = pack_ints(q, sc, f, group_size, tuple(w.shape))
            deq = _dequant_ints(q, sc, group_size, w.shape[1]) / (in_scale if in_scale is not None else 1.0)
            x = stats[name].x_sample() if name in stats else torch.zeros(0, 0)
            report["schichten"][name] = {"format": f, "fehler": layer_error(w, deq, x),
                                         "bits": {"int8": 8, "int4": 4, "ternary": 1.585}[f]}
            _set(model, name, make_quant_linear(lin, packed, f, group_size, in_scale))
    errs = [v["fehler"] for v in report["schichten"].values()]
    total = sum(model.get_submodule(n).in_features * model.get_submodule(n).out_features for n in names)
    report["mittlerer_fehler"] = sum(errs) / len(errs)
    report["bits_pro_gewicht"] = sum(v["bits"] * model.get_submodule(n).in_features * model.get_submodule(n).out_features
                                     for n, v in report["schichten"].items()) / total
    return report


# ---------------------------------------------------------------------------------------------- Empfindlichkeit / gemischte Bits
def layer_sensitivity(model: nn.Module, batches: list[Any], fmt: str = "int4", group_size: int | None = 128,
                      skip: str | None = "lm_head", only: str | None = None) -> dict[str, float]:
    """Je Schicht: Verlustanstieg, wenn **nur diese** auf ``fmt`` (RTN) quantisiert wird – ein Maß, wie empfindlich sie ist."""
    from ..compress.methods import calibration_loss

    names = _targets(model, skip, only)
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            base = sum(float(calibration_loss(model, b)) for b in batches) / len(batches)
            out: dict[str, float] = {}
            for n in names:
                lin = model.get_submodule(n)
                original = lin.weight.data.clone()
                q, sc = rtn_quantize(original.float(), fmt, group_size)
                lin.weight.data = _dequant_ints(q, sc, group_size, original.shape[1]).to(original.dtype)
                loss = sum(float(calibration_loss(model, b)) for b in batches) / len(batches)
                lin.weight.data = original
                out[n] = max(0.0, loss - base)
    finally:
        model.train(was)
    return out


def allocate_bits(model: nn.Module, sensitivity: dict[str, float], target_bits: float = 5.0,
                  formats: tuple[str, ...] = ("int8", "int4"), ) -> dict[str, str]:
    """Verteilt ein mittleres Bit-Budget auf die Schichten: beginnend mit dem niedrigsten Format bekommen die
    empfindlichsten (je Parameter) schrittweise die nächsthöhere Bitbreite, bis das Budget erschöpft ist."""
    bits = {"ternary": 1.585, "int4": 4.0, "int8": 8.0}
    order = sorted(formats, key=lambda f: bits[f])
    sizes = {n: model.get_submodule(n).weight.numel() for n in sensitivity}
    total = sum(sizes.values())
    plan = dict.fromkeys(sensitivity, order[0])
    budget = target_bits * total - sum(bits[order[0]] * s for s in sizes.values())
    ranked = sorted(sensitivity, key=lambda n: sensitivity[n] / sizes[n], reverse=True)   # größter Nutzen je Parameter
    for level in range(1, len(order)):
        step = bits[order[level]] - bits[order[level - 1]]
        for n in ranked:
            if plan[n] == order[level - 1] and step * sizes[n] <= budget:
                plan[n] = order[level]
                budget -= step * sizes[n]
    return plan


def quantize_mixed(model: nn.Module, batches: list[Any], target_bits: float = 5.0, method: str = "gptq",
                   formats: tuple[str, ...] = ("int8", "int4"), group_size: int | None = 128, skip: str | None = "lm_head",
                   **options: Any) -> dict[str, Any]:
    """Empfindlichkeit messen → Bits verteilen → mit ``method`` quantisieren. Bericht enthält Plan und Empfindlichkeiten."""
    sens = layer_sensitivity(model, batches, min(formats, key=lambda f: {"ternary": 1, "int4": 4, "int8": 8}[f]),
                             group_size, skip, options.get("only"))
    plan = allocate_bits(model, sens, target_bits, formats)
    report = quantize_calibrated(model, method, batches, "int4", group_size, skip, plan=plan, **options)
    report["plan"], report["empfindlichkeit"], report["ziel_bits"] = plan, sens, target_bits
    return report


__all__ = ["CALIBRATED", "quantize_calibrated", "gptq_quantize", "rtn_quantize", "clip_quantize", "ternary_quantize",
           "awq_search", "layer_sensitivity", "allocate_bits", "quantize_mixed", "collect_stats", "pack_ints",
           "make_quant_linear", "layer_error", "dequantize_weight", "quantize_weight", "math"]
