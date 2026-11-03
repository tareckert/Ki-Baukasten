"""
ki_baukasten.memory.resources
=============================

**Ressourcenplan für den Betrieb (Inferenz)** – passt dieses Modell mit diesem Kontext und dieser Batchgröße auf
diesen Rechner? Und wenn nicht: was hilft?

Gerechnet wird mit *gemessenen* Größen, nicht mit Faustformeln:

* **Gewichte** – exakt je Schicht, auch bei bereits quantisierten Modellen (``QuantLinear``) und für jede Ziel-
  Quantisierung (``int8``/``int4``/``nf4``/``pal4`` inkl. Skalen).
* **KV-/Zustands-Cache** – ein kurzer Probelauf mit Cache bei zwei Längen liefert Bytes **je Token** (Steigung) und den
  konstanten Anteil (SSM-/RNN-Zustand). So stimmt es auch für GQA, MLA-lite, Fenster-Caches und gemischte Stapel.
  Für Modelle aus dem Katalog (``LocalModel``) wird die Steigung aus der Konfiguration berechnet.
* **Budget** – Gerätespeicher (frei, nicht nur gesamt) bzw. frei nutzbarer RAM (auch in Containern).

Ergebnis: empfohlene Kontextlänge und Batchgröße, eine Variantentabelle (fp16 / int8 / int4) und Hinweise.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from .hardware import HardwareInfo, detect
from .quant import QuantEmbedding, QuantLinear

_GB = 2 ** 30
_ELEM_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2, "float64": 8, "fp32": 4, "fp16": 2, "bf16": 2}
#: Bits je Gewicht der Zielformate (ohne Skalen)
FORMAT_BITS = {"int8": 8, "int4": 4, "nf4": 4, "pal4": 4}


def _fmt(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024 or unit == "TB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n:.0f} B"
        n /= 1024
    return f"{n} B"


def weights_bytes(model: nn.Module, quantization: str | None = None, group_size: int | None = 128,
                  dtype: str | None = None, skip: tuple[str, ...] = ("lm_head",)) -> float:
    """Gewichtsspeicher in Bytes – optional **als ob** ``quantization`` angewendet wäre.

    ``dtype`` rechnet die nicht quantisierten Parameter in diesem Typ (z. B. ``bf16`` für Betrieb in 16 Bit);
    ``None`` nimmt den tatsächlichen Typ. Bereits quantisierte Module zählen mit ihren echten Bytes.
    """
    elem = _ELEM_BYTES.get(dtype or "", None)
    total = 0.0
    seen: set[int] = set()                                  # geteilte (gebundene) Gewichte nur einmal zählen
    for name, mod in model.named_modules():
        if isinstance(mod, QuantEmbedding):
            total += mod.nbytes()
            continue
        if isinstance(mod, QuantLinear):
            total += mod.nbytes() + (mod.bias.numel() * (elem or mod.bias.element_size()) if mod.bias is not None else 0)
            continue
        direct = [t for t in list(mod.parameters(recurse=False)) + list(mod.buffers(recurse=False)) if id(t) not in seen]
        if not direct:
            continue
        seen.update(id(t) for t in direct)
        if quantization and isinstance(mod, nn.Linear) and not any(s and s in name for s in skip):
            bits = FORMAT_BITS[quantization]
            w = mod.weight
            groups = 1 if not group_size else -(-w.shape[1] // group_size)
            padded = groups * (group_size or w.shape[1])                                 # Zeilen werden auf ganze Gruppen aufgefüllt
            total += w.shape[0] * padded * bits / 8 + w.shape[0] * groups * 2             # Skalen in fp16
            if mod.bias is not None:
                total += mod.bias.numel() * (elem or mod.bias.element_size())
            continue
        for t in direct:
            floating = t.is_floating_point()
            total += t.numel() * (elem if (elem and floating) else t.element_size())
    return total


@dataclass
class CacheProfile:
    """Gemessener Cache-Bedarf: ``bytes(länge) = konstant + je_token · min(länge, fenster)``."""
    per_token: float = 0.0
    constant: float = 0.0
    window: int | None = None
    supported: bool = True

    def bytes_for(self, context: int) -> float:
        n = min(context, self.window) if self.window else context
        return self.constant + self.per_token * n


def kv_profile(model: nn.Module, cache_cfg: Any = None, lengths: tuple[int, int] = (8, 24)) -> CacheProfile:
    """Misst den Cache-Bedarf je Sequenz mit einem kurzen Probelauf bei zwei Längen."""
    if not (hasattr(model, "supports_cache") and model.supports_cache()):
        return CacheProfile(supported=False)
    cfg = model.config
    vocab = getattr(cfg, "vocab_size", 2)
    device = next(model.parameters()).device if any(True for _ in model.parameters()) else torch.device("cpu")
    if device.type == "meta":
        return CacheProfile(supported=False)
    window = None
    sizes = []
    was = model.training
    model.eval()
    try:
        for n in lengths:
            n = min(n, int(getattr(cfg, "max_seq_len", n)))
            cache = model.new_cache(cache_cfg)
            window = cache.cfg.max_length
            ids = torch.randint(0, max(2, vocab), (1, n), device=device)
            with torch.no_grad():
                model(ids, cache=cache)
            sizes.append((cache.seen, cache.nbytes()))
    except Exception:  # Messung ist optional
        return CacheProfile(supported=False)
    finally:
        model.train(was)
    (n1, b1), (n2, b2) = sizes
    slope = (b2 - b1) / (n2 - n1) if n2 != n1 else 0.0
    return CacheProfile(per_token=max(0.0, slope), constant=max(0.0, b1 - slope * n1), window=window)


@dataclass
class ResourcePlan:
    device: str
    budget_bytes: float | None
    weights_bytes: float
    cache: CacheProfile
    reserve_bytes: float
    max_seq_len: int | None = None
    quantization: str | None = None
    variants: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    # ------------------------------------------------------------ Rechnen
    def total(self, context: int, batch: int = 1) -> float:
        """Gesamtbedarf in Bytes für ``batch`` Sequenzen der Länge ``context``."""
        return self.weights_bytes + self.reserve_bytes + batch * self.cache.bytes_for(context)

    def fits(self, context: int, batch: int = 1) -> bool | None:
        return None if self.budget_bytes is None else self.total(context, batch) <= self.budget_bytes

    def _limit(self, context: int | None) -> int:
        return int(context or self.max_seq_len or 1_000_000)

    def max_context(self, batch: int = 1) -> int:
        """Größte Kontextlänge, die bei ``batch`` Sequenzen noch passt (0 = nicht einmal die Gewichte)."""
        cap = self._limit(None)
        if self.budget_bytes is None:
            return cap
        free = self.budget_bytes - self.weights_bytes - self.reserve_bytes - batch * self.cache.constant
        if free < 0:
            return 0
        if self.cache.per_token <= 0 or (self.cache.window and self.cache.window <= cap):
            fits_window = (not self.cache.window) or free >= batch * self.cache.per_token * self.cache.window
            return cap if (self.cache.per_token <= 0 or fits_window) else int(free // (batch * self.cache.per_token))
        return int(min(cap, free // (batch * self.cache.per_token)))

    def max_batch(self, context: int) -> int:
        """Wie viele gleichzeitige Sequenzen der Länge ``context`` passen (0 = keine)."""
        if self.budget_bytes is None:
            return 1024
        per_seq = self.cache.bytes_for(context)
        free = self.budget_bytes - self.weights_bytes - self.reserve_bytes
        if free < 0:
            return 0
        return 1024 if per_seq <= 0 else int(min(1024, free // per_seq))

    # ------------------------------------------------------------ Darstellung
    def to_dict(self) -> dict[str, Any]:
        ctx = self._limit(None)
        return {"device": self.device, "budget_bytes": self.budget_bytes, "weights_bytes": self.weights_bytes,
                "kv_bytes_per_token": self.cache.per_token, "state_bytes": self.cache.constant,
                "cache_window": self.cache.window, "reserve_bytes": self.reserve_bytes,
                "max_context_batch1": self.max_context(1), "max_batch_at_context": self.max_batch(min(ctx, 2048)),
                "quantization": self.quantization, "variants": self.variants, "notes": list(self.notes)}

    def __str__(self) -> str:
        lines = ["Ressourcenplan (Betrieb)"]
        budget = _fmt(self.budget_bytes) if self.budget_bytes else "unbekannt"
        lines.append(f"  Gerät: {self.device} · Budget {budget} (Reserve {_fmt(self.reserve_bytes)})")
        lines.append(f"  Gewichte: {_fmt(self.weights_bytes)}" + (f" ({self.quantization})" if self.quantization else ""))
        if self.cache.supported:
            lines.append(f"  Cache: {_fmt(self.cache.per_token)} je Token" + (
                f" + {_fmt(self.cache.constant)} Zustand" if self.cache.constant else "") + (
                f", Fenster {self.cache.window}" if self.cache.window else "") + " (je Sequenz)")
        else:
            lines.append("  Cache: nicht unterstützt/gemessen – Rechnung ohne Cache")
        mc = self.max_context(1)
        lines.append(f"  Empfohlen: Kontext bis {mc}" + (f" (Modellgrenze {self.max_seq_len})" if self.max_seq_len else "")
                     + f", bei Kontext {min(mc or 1, 2048)}: {self.max_batch(min(mc or 1, 2048))} gleichzeitige Sequenzen")
        if self.variants:
            lines.append("  Varianten:")
            for v in self.variants:
                ok = "✓" if v["fits"] else ("✗" if v["fits"] is not None else "?")
                lines.append(f"    {ok} {v['name']:<8} Gewichte {_fmt(v['weights_bytes']):>10}  max. Kontext {v['max_context']}")
        lines += [f"  • {n}" for n in self.notes]
        return "\n".join(lines)


def _reserve(budget: float | None, fraction: float) -> float:
    """Reserve für Aktivierungen/Logits/Framework: Anteil des Budgets plus bis zu 128 MB (bei kleinem Budget weniger)."""
    b = budget or 0.0
    return b * fraction + min(128 * 2 ** 20, b * 0.1 if b else 128 * 2 ** 20)


def _budget(hw: HardwareInfo, device: torch.device | None) -> float | None:
    if hw.device == "cuda":
        try:
            free, total = torch.cuda.mem_get_info(device)
            return float(free)
        except Exception:  # noqa: BLE001
            return (hw.memory_gb or 0) * _GB or None
    if hw.ram_available_gb is not None:
        return hw.ram_available_gb * _GB
    return hw.ram_gb * _GB if hw.ram_gb else None


def plan_inference(model: nn.Module, hardware: HardwareInfo | None = None, quantization: str | None = None,
                   cache: Any = None, budget_gb: float | None = None, reserve: float = 0.08,
                   dtype: str | None = None, group_size: int | None = 128) -> ResourcePlan:
    """Erstellt den :class:`ResourcePlan` für ``model`` (siehe Modul-Doku)."""
    first = next(iter(model.parameters()), None)
    dev = first.device if first is not None else torch.device("cpu")
    hw = hardware or detect(dev if dev.type != "meta" else "cpu")
    budget = budget_gb * _GB if budget_gb else _budget(hw, dev)
    wb = weights_bytes(model, quantization, group_size, dtype)
    prof = kv_profile(model, cache)
    reserve_b = _reserve(budget, reserve)                          # Aktivierungen, Logits, Framework
    cfg = getattr(model, "config", None)
    max_len = getattr(cfg, "max_seq_len", None)
    plan = ResourcePlan(hw.device, budget, wb, prof, reserve_b, max_len, quantization)
    for name, q in (("aktuell", quantization), ("int8", "int8"), ("int4", "int4")):
        if name != "aktuell" and q == quantization:
            continue
        w = weights_bytes(model, q, group_size, dtype)
        variant = ResourcePlan(hw.device, budget, w, prof, reserve_b, max_len, q)
        plan.variants.append({"name": name, "weights_bytes": w, "max_context": variant.max_context(1),
                              "fits": (variant.max_context(1) > 0) if budget else None})
    if budget:
        if wb + reserve_b > budget:
            plan.notes.append("Die Gewichte passen nicht in das Budget – quantisieren (siehe Varianten), Teile auslagern "
                              "(memory.offload) oder ein kleineres Modell wählen.")
        elif plan.max_context(1) < (max_len or 0):
            plan.notes.append(f"Die volle Modellkontextlänge ({max_len}) passt nicht – KV-Cache in int8 "
                              "(kv_cache.dtype) oder Fenster-Cache (kv_cache.max_length) nutzen.")
    if not prof.supported:
        plan.notes.append("Für dieses Modell ist kein Cache messbar (kein decoder_only bzw. Mixer ohne Cache).")
    return plan


def plan_from_catalog(m: Any, hardware: HardwareInfo | None = None, cache_dtype_bytes: float = 2.0,
                      budget_gb: float | None = None, reserve: float = 0.08) -> ResourcePlan:
    """Ressourcenplan für ein Modell **aus dem Katalog** (``LocalModel``) – ohne es zu laden."""
    hw = hardware or detect()
    budget = budget_gb * _GB if budget_gb else _budget(hw, None)
    per_token = m.kv_bytes_per_token(cache_dtype_bytes) or 0.0
    prof = CacheProfile(per_token=per_token, supported=bool(per_token))
    reserve_b = _reserve(budget, reserve)
    plan = ResourcePlan(hw.device, budget, float(m.size_bytes), prof, reserve_b, m.context, m.quantization)
    if not per_token:
        plan.notes.append("Aus der Konfiguration lässt sich der Cache-Bedarf nicht berechnen (Schichten/Köpfe unbekannt).")
    if budget and m.size_bytes + reserve_b > budget:
        plan.notes.append("Die Datei ist größer als das verfügbare Budget – kleinere Quantisierung (z. B. Q4) wählen.")
    return plan


def recommended_batch(plan: ResourcePlan, context: int, latency_first: bool = False) -> int:
    """Praktische Batchgröße: nie mehr als passt; bei ``latency_first`` klein halten."""
    cap = plan.max_batch(context)
    if cap <= 0:
        return 0
    return 1 if latency_first else min(cap, max(1, 2 ** int(math.log2(cap))))
