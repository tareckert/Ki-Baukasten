"""
ki_baukasten.memory.lora
========================

**LoRA** (Low-Rank Adaptation, Hu et al. 2021), **DoRA** und – zusammen mit
der Quantisierung aus ``memory.quant`` – **QLoRA**.

Idee
----
Statt einer großen Gewichtsmatrix W (d_out × d_in) wird nur eine kleine
Korrektur mit Rang r gelernt::

    y = x·Wᵀ + (α / r) · dropout(x)·Aᵀ·Bᵀ        A: r × d_in,  B: d_out × r   (B startet bei 0)

* Trainierbar sind nur A und B → bei r = 8 oft < 1 % der Parameter.
* Gradienten und Optimierer-Zustände gibt es nur für A und B → riesige
  Speicherersparnis beim Feintuning.
* Die Basis W kann **quantisiert** sein (int8/nf4 → QLoRA): dann liegt das
  große Modell in ½–1 Byte pro Gewicht vor und trotzdem wird trainiert.
* ``merge_lora`` rechnet die Korrektur nach dem Training in W ein
  (keine Zusatzkosten bei der Inferenz; bei quantisierter Basis wird neu quantisiert).

DoRA (Liu et al. 2024): zerlegt W in Richtung und Betrag; LoRA passt die
Richtung an, ein lernbarer Vektor ``m`` den Betrag pro Ausgabekanal – oft
näher am vollen Feintuning.

Varianten
---------
* **rsLoRA** (``rslora``, Kalajdzievski 2023): Skalierung α/√r statt α/r – bleibt bei großem Rang stabil, die
  Lernrate muss nicht mit dem Rang neu abgestimmt werden.
* **LoRA+** (``plus_ratio``, Hayou et al. 2024): B lernt mit der ``plus_ratio``-fachen Lernrate von A – schnellere
  Konvergenz bei gleichem Speicher (Faktor ≈ 16 ist üblich).
* **VeRA** (``vera``, Kopiczko et al. 2024): A und B sind *gemeinsame, eingefrorene Zufallsmatrizen* (aus einem Seed
  rekonstruierbar, nicht gespeichert); trainiert werden nur zwei Vektoren je Schicht (``d`` der Länge r und ``b`` der Länge
  d_out) – oft 10× weniger Parameter als LoRA.

Umsetzung
---------
Wie beim Checkpointing wird die **Klasse** der Ziel-Schicht ausgetauscht
(``nn.Linear`` → LoRA-Unterklasse). Bestehende Parameternamen bleiben
erhalten; neu hinzu kommen ``lora_A``, ``lora_B`` (und ``lora_magnitude``).
"""

from __future__ import annotations

import contextlib
import warnings
from typing import Iterator

import math
import re

import torch
from torch import nn
import torch.nn.functional as F

from ..core import ConfigError, BaseConfig, Level, Param, T, select_indices
from .quant import QuantLinear, quantize_weight


class LoRAConfig(BaseConfig):
    __title__ = "LoRA / QLoRA (Adapter-Feintuning)"
    __tooltip__ = T(
        "Kleine, trainierbare Niedrig-Rang-Adapter auf linearen Schichten; die Basisgewichte bleiben eingefroren.",
        "Feintuning mit einem Bruchteil des Speichers (Gradienten + Optimierer nur für die Adapter).",
        "Anpassen großer vortrainierter Modelle; mit memory.quantization = 'nf4'/'int8' → QLoRA.",
    )
    enabled = Param(False, tooltip=T(
        "LoRA-Adapter einbauen.", "Aktiviert Adapter-Feintuning.", "Feintuning großer Modelle."))
    rank = Param(8, min=1, tooltip=T(
        "Rang r der Korrektur.", "Größer = ausdrucksstärker, mehr Parameter.", "4–64; Standard 8–16."))
    alpha = Param(16.0, min=0.0, tooltip=T(
        "Skalierung α (effektiver Faktor α/r).", "Entkoppelt Lernrate vom Rang.", "Meist 2·rank."))
    dropout = Param(0.0, min=0.0, max=1.0, tooltip=T(
        "Dropout auf die Adapter-Eingabe.", "Regularisierung bei kleinen Datensätzen.", "0.05–0.1."))
    targets = Param("auto", tooltip=T(
        "Welche Schichten Adapter bekommen: 'auto' = alle linearen Schichten in den Blöcken, sonst Regex auf "
        "Modulnamen.",
        "Weniger Ziele = weniger Parameter; Attention-Projektionen sind die wichtigsten.",
        "'auto', 'q_proj|v_proj' (Original-LoRA), '.*proj' (alle Projektionen).",
    ))
    layers = Param("*", tooltip=T(
        "Nur in diesen Blöcken (Selektor wie bei layer_overrides; nur mit targets='auto').",
        "Z. B. nur die oberen Schichten anpassen.", "'*', '-4:' (letzte vier Blöcke)."), level=Level.ADVANCED)
    exclude = Param("lm_head", type=str, nullable=True, tooltip=T(
        "Regex: diese Module nie mit Adaptern versehen.", "Ausgabeschicht bleibt meist unverändert.", "lm_head."),
        level=Level.ADVANCED)
    freeze_base = Param(True, tooltip=T(
        "Alle Nicht-Adapter-Parameter einfrieren.", "Der eigentliche Speichervorteil von LoRA.", "an."))
    train_also = Param("auto", type=str, nullable=True, tooltip=T(
        "Regex: diese Parameter trotz freeze_base trainieren (z. B. Normen, Ausgabekopf). 'auto' = neu angelegte "
        "Köpfe (Klassifikations-/Regressionskopf, importierte Köpfe ohne Gewichte). None/'' = nur Adapter.",
        "Ein frisch initialisierter Kopf bliebe sonst auf seinen Zufallswerten eingefroren und würde nur über "
        "Adapter angepasst.", "'auto'; zusätzlich z. B. 'norm' oder 'norm|lm_head'."), level=Level.ADVANCED)
    init = Param("kaiming", choices={
        "kaiming": "A ~ Kaiming-uniform, B = 0 (Original-LoRA; Start = Basismodell)",
        "gaussian": "A ~ N(0, 1/r), B = 0",
        "pissa": "A, B aus den Hauptkomponenten (SVD) von W, Basis = Rest (PiSSA; schnellere Konvergenz)",
    }, tooltip=T("Initialisierung der Adapter.", "Bestimmt den Startpunkt.", "kaiming; pissa für schnelleres Lernen."),
        level=Level.EXPERT)
    use_dora = Param(False, tooltip=T(
        "DoRA: zusätzlicher lernbarer Betrag pro Ausgabekanal.",
        "Oft näher an vollem Feintuning, etwas teurer.", "Wenn LoRA zu schwach ist."), level=Level.EXPERIMENTAL)
    rslora = Param(False, tooltip=T(
        "rsLoRA: Skalierung α/√r statt α/r.",
        "Bei hohem Rang (≥ 32) lernt klassisches LoRA zu langsam, weil α/r mit dem Rang schrumpft; rsLoRA bleibt stabil.",
        "an bei rank ≥ 16."), level=Level.ADVANCED, on=True)
    plus_ratio = Param(None, type=float, min=1.0, nullable=True, tooltip=T(
        "LoRA+: Lernrate von B = plus_ratio × Lernrate von A (None = gleiche).",
        "A und B profitieren von verschiedenen Lernraten; 16 beschleunigt die Konvergenz deutlich – ohne Mehrspeicher.",
        "16 (Hayou et al. 2024)."), level=Level.ADVANCED, on=16.0)
    vera = Param(False, tooltip=T(
        "VeRA: A und B sind gemeinsame, eingefrorene Zufallsmatrizen; trainiert werden nur zwei kleine Vektoren je Schicht.",
        "Deutlich weniger trainierbare Parameter (oft 10×) bei ähnlicher Qualität; A/B werden nicht gespeichert, "
        "sondern aus dem Seed neu erzeugt.", "Sehr viele Adapter oder sehr wenig Speicher; rank 64–256."),
        level=Level.EXPERIMENTAL)
    vera_seed = Param(0, type=int, min=0, tooltip=T(
        "Seed der gemeinsamen Zufallsmatrizen (VeRA). Muss beim Laden gleich sein.",
        "Aus Seed und Form entstehen A und B jedes Mal identisch.", "0."), level=Level.EXPERIMENTAL)
    vera_d_init = Param(0.1, min=0.0, tooltip=T(
        "Startwert des Vektors d (VeRA).", "Klein halten – b startet bei 0, der Start entspricht dem Basismodell.", "0.1."),
        level=Level.EXPERIMENTAL)


# ===========================================================================
# LoRA-Schicht per Klassentausch
# ===========================================================================

_LORA_CLASSES: dict[type, type] = {}


def _base_weight(module: nn.Module, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(module, QuantLinear):
        return module.dequantize(dtype)
    return module.weight.to(dtype)


def _lora_class(cls: type) -> type:
    if cls in _LORA_CLASSES:
        return _LORA_CLASSES[cls]

    def forward(self, x):
        if not self.lora_active:                      # Adapter aus: reines Basismodell (z. B. Referenz bei DPO)
            return super(new_cls, self).forward(x)
        h = F.dropout(x, self.lora_dropout, self.training) if self.lora_dropout else x
        vera_d = getattr(self, "lora_vera_d", None)
        if vera_d is not None:                        # VeRA: Δ = s · diag(b) · B · diag(d) · A (A, B gemeinsam und fest)
            out = super(new_cls, self).forward(x)
            dt = out.dtype
            mid = F.linear(h.to(dt), self.lora_A.to(dt)) * vera_d.to(dt)
            return out + F.linear(mid, self.lora_B.to(dt)) * self.lora_vera_b.to(dt) * self.lora_scaling
        if self.lora_magnitude is None:
            return _lora_out(super(new_cls, self).forward(x), h, self.lora_A, self.lora_B, self.lora_scaling)
        # DoRA (Liu et al. 2024): W' = m · (W + s·B·A) / ‖W + s·B·A‖_Zeile. Wie im Original wird die Norm vom Graphen
        # gelöst (spart Speicher) und der Low-Rank-Pfad bekommt Dropout; die volle Matrix entsteht nur für die Norm
        # (ohne Gradienten) – nicht für die Matrixmultiplikation.
        A, B = self.lora_A, self.lora_B
        with torch.no_grad():
            w = _base_weight(self, A.dtype) + self.lora_scaling * (B.detach() @ A.detach())
            norm = w.norm(dim=1).clamp_min(1e-8)
        scale = (self.lora_magnitude / norm).to(x.dtype)
        out = super(new_cls, self).forward(x)
        bias = getattr(self, "bias", None)
        if bias is not None:
            out = out - bias.to(out.dtype)
        out = scale * _lora_out(out, h, A, B, self.lora_scaling)
        return out + bias.to(out.dtype) if bias is not None else out

    def extra_repr(self):
        parent = super(new_cls, self).extra_repr()
        kind = "vera" if getattr(self, "lora_vera_d", None) is not None else ("dora" if self.lora_magnitude is not None else "lora")
        return f"{parent}, lora_rank={self.lora_A.shape[0]}, variant={kind}"

    def __deepcopy__(self, memo):                        # In-Prozess-Kopien (deepcopy) bleiben möglich – nur Pickle nicht
        import copy

        clone = self.__class__.__new__(self.__class__)
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            clone.__dict__[key] = copy.deepcopy(value, memo)
        return clone

    def __copy__(self):
        clone = self.__class__.__new__(self.__class__)
        clone.__dict__.update(self.__dict__)
        return clone

    def __reduce_ex__(self, protocol):
        import pickle

        raise pickle.PicklingError(
            "Module mit LoRA-Adaptern lassen sich nicht als Ganzes pickeln/mit torch.save(model) speichern (die Klasse "
            "wird zur Laufzeit ersetzt). Stattdessen den state_dict speichern (Project.save / Trainer.save_checkpoint) "
            "oder zuvor merge_lora(model) aufrufen.")

    new_cls = type(cls.__name__, (cls,), {"forward": forward, "extra_repr": extra_repr, "_ki_lora": True,
                                          "_ki_lora_base": cls, "lora_active": True, "__reduce_ex__": __reduce_ex__,
                                          "__deepcopy__": __deepcopy__, "__copy__": __copy__,
                                          "__module__": cls.__module__})
    _LORA_CLASSES[cls] = new_cls
    return new_cls


def _lora_out(base_out: torch.Tensor, h: torch.Tensor, A: torch.Tensor, B: torch.Tensor, scaling: float):
    """Basis-Ausgabe + (α/r)·h·Aᵀ·Bᵀ (Rechnung im Datentyp der Basis-Ausgabe, autocast-verträglich)."""
    dt = base_out.dtype
    return base_out + F.linear(F.linear(h.to(dt), A.to(dt)), B.to(dt)) * scaling


def _vera_matrices(out_f: int, in_f: int, r: int, seed: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Gemeinsame Zufallsmatrizen (VeRA) – nur von Seed und Form abhängig, also jederzeit identisch rekonstruierbar."""
    g = torch.Generator().manual_seed(seed + 7919 * out_f + 104729 * in_f + 13 * r)
    A, B = torch.empty(r, in_f), torch.empty(out_f, r)
    nn.init.kaiming_uniform_(A, a=math.sqrt(5), generator=g)
    nn.init.kaiming_uniform_(B, a=math.sqrt(5), generator=g)
    return A.to(dev), B.to(dev)


def _attach(module: nn.Module, cfg: LoRAConfig, shared: dict | None = None) -> None:
    out_f, in_f = module.out_features, module.in_features
    r = cfg.rank
    dev = module.qweight.device if isinstance(module, QuantLinear) else module.weight.device
    scaling = cfg.alpha / (math.sqrt(r) if cfg.rslora else r)
    if cfg.vera:
        if cfg.use_dora or cfg.init != "kaiming":
            raise ValueError("VeRA lässt sich nicht mit DoRA oder einer anderen Initialisierung als 'kaiming' kombinieren.")
        key = (out_f, in_f, r, str(dev))
        if shared is not None and key in shared:
            A, B = shared[key]
        else:
            A, B = _vera_matrices(out_f, in_f, r, cfg.vera_seed, dev)
            if shared is not None:
                shared[key] = (A, B)
        module.register_buffer("lora_A", A, persistent=False)             # nicht im Checkpoint: aus dem Seed rekonstruierbar
        module.register_buffer("lora_B", B, persistent=False)
        module.lora_vera_d = nn.Parameter(torch.full((r,), float(cfg.vera_d_init), device=dev))
        module.lora_vera_b = nn.Parameter(torch.zeros(out_f, device=dev))
        module.lora_scaling, module.lora_dropout, module.lora_magnitude = scaling, cfg.dropout, None
        module.__class__ = _lora_class(type(module))
        return
    A = torch.empty(r, in_f, device=dev)
    B = torch.zeros(out_f, r, device=dev)
    if cfg.init == "gaussian":
        nn.init.normal_(A, std=1.0 / r)
    elif cfg.init == "pissa":
        w = _base_weight(module, torch.float32)
        U, S, Vh = torch.linalg.svd(w, full_matrices=False)
        sq = S[:r].sqrt()
        B.copy_(U[:, :r] * sq / math.sqrt(scaling))
        A.copy_(sq.unsqueeze(1) * Vh[:r] / math.sqrt(scaling))
        rest = w - scaling * (B @ A)
        if isinstance(module, QuantLinear):
            data = quantize_weight(rest, module.fmt, module.group_size)
            module.qweight.copy_(data["qweight"])
            module.scales.copy_(data["scales"])
        else:
            with torch.no_grad():
                module.weight.copy_(rest)
    else:
        nn.init.kaiming_uniform_(A, a=math.sqrt(5))
    module.lora_A = nn.Parameter(A)
    module.lora_B = nn.Parameter(B)
    module.lora_scaling = scaling
    module.lora_dropout = cfg.dropout
    if cfg.use_dora:
        w = _base_weight(module, torch.float32) + module.lora_scaling * (B @ A)
        module.lora_magnitude = nn.Parameter(w.norm(dim=1).detach())
    else:
        module.lora_magnitude = None
    module.__class__ = _lora_class(type(module))


def lora_targets(model: nn.Module, cfg: LoRAConfig) -> list[str]:
    """Namen der linearen Schichten, die Adapter bekommen."""
    exclude = re.compile(cfg.exclude) if cfg.exclude else None
    linear = (nn.Linear, QuantLinear)
    if cfg.targets == "auto":
        blocks = model.checkpointable_blocks() if hasattr(model, "checkpointable_blocks") else []
        if blocks:
            chosen = {id(blocks[i]) for i in select_indices(cfg.layers, len(blocks))}
            prefixes = [n for n, m in model.named_modules() if id(m) in chosen]
            names = [n for n, m in model.named_modules() if isinstance(m, linear)
                     and any(n.startswith(p + ".") for p in prefixes)]
        else:
            names = [n for n, m in model.named_modules() if isinstance(m, linear)]
    else:
        rx = re.compile(cfg.targets)
        names = [n for n, m in model.named_modules() if isinstance(m, linear) and rx.search(n)]
    return [n for n in names if not (exclude and exclude.search(n))]


def apply_lora(model: nn.Module, cfg: LoRAConfig) -> list[str]:
    """Baut Adapter ein (und friert ggf. die Basis ein). Liefert die Namen der angepassten Schichten."""
    names = lora_targets(model, cfg)
    if not names:
        raise ConfigError(f"LoRA: keine lineare Schicht passt auf targets='{cfg.targets}' (LoRA wirkt auf nn.Linear; "
                          "reine Faltungsnetze haben keine) – targets anpassen oder LoRA ausschalten.")
    modules = dict(model.named_modules())
    shared: dict = {}
    for n in names:
        if not getattr(modules[n], "_ki_lora", False):
            _attach(modules[n], cfg, shared)
    if cfg.freeze_base:
        pattern = _auto_train_also(model) if cfg.train_also == "auto" else cfg.train_also
        also = re.compile(pattern) if pattern else None
        kept = []
        for pname, p in model.named_parameters():
            is_adapter = ".lora_" in pname or pname.startswith("lora_")
            keep = is_adapter or bool(also and also.search(pname)) or (cfg.train_also == "auto" and getattr(p, "_ki_new", False))
            p.requires_grad_(keep)
            if keep and not is_adapter:
                kept.append(pname)
        if kept:
            warnings.warn(f"LoRA: {len(kept)} Nicht-Adapter-Parameter bleiben trainierbar (z. B. '{kept[0]}') – neue Köpfe "
                          "sollen nicht auf Zufallswerten eingefroren bleiben (lora.train_also).", stacklevel=2)
        _warn_frozen_heads(model, cfg)
    return names


_HEAD_NAMES = re.compile(r"(^|\.)(classifier|score|cls_head|pooler)(\.|$)")


def _auto_train_also(model: nn.Module) -> str | None:
    """Regex der neu angelegten Köpfe: Klassifikations-/Regressionskopf des Modells (nicht der Sprachmodell-Kopf)."""
    parts = [_HEAD_NAMES.pattern]
    cfg = getattr(model, "config", None)
    pooling = getattr(cfg, "pooling", "none") if cfg is not None else "none"
    if cfg is not None and pooling not in ("none", None) and hasattr(model, "lm_head"):
        parts.append(r"^(lm_head|head_mlp)(\.|$)")                    # bei Pooling ist lm_head der neue Aufgabenkopf
    return "|".join(parts)


def _warn_frozen_heads(model: nn.Module, cfg: LoRAConfig) -> None:
    frozen = [n for n, m in model.named_modules() if isinstance(m, (nn.Linear, QuantLinear)) and _HEAD_NAMES.search(n)
              and not any(p.requires_grad for p in m.parameters(recurse=False)) and not getattr(m, "_ki_lora", False)]
    if frozen:
        warnings.warn(f"LoRA: Kopf '{frozen[0]}' ist eingefroren – falls er neu initialisiert wurde, "
                      "lora.train_also = 'classifier|score' (oder passender Regex) setzen.", stacklevel=2)


#: Was ``merge_lora`` mit Adaptern auf **quantisierten** Basisschichten (QLoRA) macht.
QUANTIZED_MERGE = {
    "neu_quantisieren": "einrechnen und neu quantisieren (klein, aber verlustbehaftet: die Adapter-Korrektur ist oft "
                        "kleiner als der Quantisierungsfehler)",
    "behalten": "Adapter neben der quantisierten Basis behalten (exakt, klein – zwei kleine Zusatz-Matmuls)",
    "entquantisieren": "in eine Gleitkomma-Schicht mit eingerechnetem Adapter umwandeln (exakt, größer)",
}


@torch.no_grad()
def merge_lora(model: nn.Module, quantized: str = "neu_quantisieren") -> int:
    """Rechnet die Adapter in die Basisgewichte ein und entfernt sie. Liefert die Anzahl eingerechneter Schichten.

    ``quantized`` (siehe ``QUANTIZED_MERGE``) steuert Schichten mit quantisierter Basis; Gleitkomma-Schichten
    werden immer exakt eingerechnet.
    """
    if quantized not in QUANTIZED_MERGE:
        raise ValueError(f"quantized='{quantized}' unbekannt. Erlaubt: {', '.join(QUANTIZED_MERGE)}.")
    n = 0
    for name, module in list(model.named_modules()):
        if not getattr(module, "_ki_lora", False):
            continue
        is_quant = isinstance(module, QuantLinear)
        if is_quant and quantized == "behalten":
            continue
        A, B, s = module.lora_A, module.lora_B, module.lora_scaling
        vera = getattr(module, "lora_vera_d", None) is not None
        if vera:                                           # Δ = s · diag(b) · B · diag(d) · A
            delta = module.lora_vera_b.float().unsqueeze(1) * (B.float() @ (module.lora_vera_d.float().unsqueeze(1) * A.float()))
            w = _base_weight(module, torch.float32) + s * delta
        else:
            w = _base_weight(module, torch.float32) + s * (B.float() @ A.float())
        if module.lora_magnitude is not None:
            w = w * (module.lora_magnitude / w.norm(dim=1).clamp_min(1e-8)).unsqueeze(1)
        if is_quant and quantized == "entquantisieren":
            dense = nn.Linear(module.in_features, module.out_features, bias=module.bias is not None,
                              device=w.device, dtype=module.compute_dtype or torch.float32)
            dense.weight.copy_(w.to(dense.weight.dtype))
            if module.bias is not None:
                dense.bias.copy_(module.bias.to(dense.bias.dtype))
            parent_name, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent_name) if parent_name else model, attr, dense)
            n += 1
            continue
        base_cls = type(module)._ki_lora_base
        if is_quant:
            module.input_scale = None                      # w ist die wirksame Matrix – eine AWQ-Vorskalierung entfällt
            data = quantize_weight(w, module.fmt, module.group_size)
            module.qweight.copy_(data["qweight"])
            module.scales.copy_(data["scales"])
        else:
            module.weight.copy_(w.to(module.weight.dtype))
        del module.lora_A, module.lora_B, module.lora_magnitude
        if vera:
            del module.lora_vera_d, module.lora_vera_b
        for attr in ("lora_scaling", "lora_dropout"):
            module.__dict__.pop(attr, None)
        module.__class__ = base_cls
        n += 1
    return n


def lora_parameter_count(model: nn.Module) -> tuple[int, int]:
    """(Adapter-Parameter, alle Gewichte inkl. quantisierter Basisgewichte)."""
    total = sum(p.numel() for p in model.parameters())
    total += sum(m.in_features * m.out_features for m in model.modules() if isinstance(m, QuantLinear))
    lora = sum(p.numel() for n, p in model.named_parameters() if ".lora_" in n)
    return lora, total


@contextlib.contextmanager
def lora_disabled(model: nn.Module) -> Iterator[None]:
    """Schaltet alle LoRA-Adapter innerhalb des Blocks ab → das Modell verhält sich wie das Basismodell.

    So braucht z. B. DPO keine zweite Modellkopie als Referenz: ``with lora_disabled(model): …`` liefert die
    Referenz-Vorhersagen aus denselben Gewichten (halber Gewichtsspeicher)."""
    mods = [m for m in model.modules() if getattr(m, "_ki_lora", False)]
    previous = [m.lora_active for m in mods]
    for m in mods:
        m.lora_active = False
    try:
        yield
    finally:
        for m, was in zip(mods, previous):
            m.lora_active = was
