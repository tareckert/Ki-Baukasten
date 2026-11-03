"""
ki_baukasten.memory.precision
=============================

**Präzisionsrezepte** – benannte, geprüfte Kombinationen von Rechengenauigkeit, Speicherformat und TF32 – plus zwei
Werkzeuge, die dafür sorgen, dass eine Einstellung auch **wirklich** wirkt:

* ``fp32_islands``: Bei reinem 16-Bit-Training (``memory.param_dtype``) bleiben empfindliche Schichten (Normen,
  optional Embeddings und Ausgabekopf) in float32; Ein-/Ausgänge werden automatisch umgewandelt.
* ``engaged_report``: vergleicht Soll (Konfiguration) und Ist (PyTorch-Zustand, Optimierer, Modell) – z. B. ob der
  fusionierte Optimierer, TF32, cuDNN-Benchmark, ``torch.compile`` oder channels_last tatsächlich aktiv sind.

=================  ==========================================================  ==========================
Rezept             Wirkung                                                     Voraussetzung
=================  ==========================================================  ==========================
``genau``          alles float32, kein TF32                                    –
``ausgewogen``     automatisch je Gerät (Standard)                             –
``bf16_gemischt``  bf16-Autocast, float32-Hauptgewichte                        NVIDIA ≥ Ampere / CPU mit bf16
``fp16_gemischt``  fp16-Autocast + Loss-Scaling                                NVIDIA ≥ Volta
``bf16_rein``      Gewichte in bf16 (halber Speicher), Normen in float32       NVIDIA ≥ Ampere / CPU mit bf16
``tf32``           float32-Matmul über TF32-Tensor-Cores                       NVIDIA ≥ Ampere
``sparsam_8bit``   int8-Gewichte eingefroren + LoRA-Adapter (QLoRA)            –
``sparsam_4bit``   nf4-Gewichte eingefroren + LoRA-Adapter (QLoRA)            –
=================  ==========================================================  ==========================
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch import nn

from ..core import ConfigError
from .hardware import HardwareInfo, detect


@dataclass(frozen=True)
class Recipe:
    key: str
    title: str
    settings: dict[str, Any]
    requires: Callable[[HardwareInfo], bool] = lambda hw: True
    needs: str = ""                           # Klartext zur Voraussetzung
    fallback: str = "ausgewogen"
    notes: tuple[str, ...] = field(default_factory=tuple)


def _bf16(hw: HardwareInfo) -> bool:
    if hw.device == "cuda":
        return bool(hw.capability and hw.capability >= (8, 0))
    if hw.device == "cpu":
        return hw.has("avx512_bf16") or hw.has("amx_bf16")
    return False


RECIPES: dict[str, Recipe] = {r.key: r for r in (
    Recipe("genau", "Volle float32-Genauigkeit",
           {"memory.mixed_precision": "none", "memory.param_dtype": "float32", "memory.matmul_precision": "highest"}),
    Recipe("ausgewogen", "Automatisch je Gerät (Standard)",
           {"memory.mixed_precision": "auto", "memory.param_dtype": "float32", "memory.matmul_precision": "auto"}),
    Recipe("bf16_gemischt", "bf16-Autocast, float32-Hauptgewichte",
           {"memory.mixed_precision": "bf16", "memory.param_dtype": "float32"}, _bf16,
           "NVIDIA ab Ampere (8.0) bzw. CPU mit AVX512-BF16/AMX"),
    Recipe("fp16_gemischt", "fp16-Autocast mit Loss-Scaling",
           {"memory.mixed_precision": "fp16", "memory.param_dtype": "float32", "memory.grad_scaler": "auto"},
           lambda hw: hw.device == "cuda" and bool(hw.capability and hw.capability >= (7, 0)),
           "NVIDIA ab Volta/Turing (7.0)"),
    Recipe("bf16_rein", "Gewichte in bf16, empfindliche Schichten in float32",
           {"memory.mixed_precision": "none", "memory.param_dtype": "bfloat16", "memory.keep_fp32": "auto"}, _bf16,
           "NVIDIA ab Ampere (8.0) bzw. CPU mit AVX512-BF16/AMX", "fp16_gemischt",
           ("Halber Gewichtsspeicher; Optimierer-Zustände bleiben float32.",)),
    Recipe("tf32", "float32-Matmul über TF32-Tensor-Cores",
           {"memory.matmul_precision": "high"}, lambda hw: hw.device == "cuda" and bool(hw.capability and hw.capability >= (8, 0)),
           "NVIDIA ab Ampere (8.0)", "ausgewogen"),
    Recipe("sparsam_8bit", "int8-Basisgewichte + LoRA (QLoRA)",
           {"memory.quantization": "int8", "memory.lora.enabled": True},
           notes=("Basisgewichte sind eingefroren; trainiert werden die LoRA-Adapter.",)),
    Recipe("sparsam_4bit", "nf4-Basisgewichte + LoRA (QLoRA)",
           {"memory.quantization": "nf4", "memory.lora.enabled": True},
           notes=("Kleinster Speicher; leichte Genauigkeitseinbuße der Basisgewichte.",)),
)}


def recommend_recipe(hw: HardwareInfo | None = None) -> str:
    """Bestes Rezept für die Hardware (Ampere+ → bf16, Turing/Volta → fp16, sonst automatisch)."""
    hw = hw or detect()
    if hw.device == "cuda":
        if _bf16(hw):
            return "bf16_gemischt"
        if hw.capability and hw.capability >= (7, 0):
            return "fp16_gemischt"
    if hw.device == "cpu" and _bf16(hw):
        return "bf16_gemischt"
    return "ausgewogen"


def apply_recipe(project: Any, key: str, strict: bool | None = None, hardware: HardwareInfo | None = None) -> list[str]:
    """Wendet ein Rezept auf ein Projekt an. Ist die Voraussetzung nicht erfüllt, gilt:

    * ``strict`` (Standard: ``memory.strict_precision``): Fehler mit Begründung;
    * sonst Warnung und das Ausweich-Rezept des Rezepts.
    """
    if key not in RECIPES:
        raise ConfigError(f"Unbekanntes Präzisionsrezept '{key}'. Möglich: {', '.join(RECIPES)}.")
    recipe = RECIPES[key]
    hw = hardware or detect(None if project.config.memory.device == "auto" else project.config.memory.device)
    strict = project.config.memory.strict_precision if strict is None else strict
    if not recipe.requires(hw):
        why = f"Rezept '{key}' braucht {recipe.needs}; hier: {hw.name}."
        if strict:
            raise ConfigError(why + " (memory.strict_precision ist an)")
        warnings.warn(why + f" Weiche auf '{recipe.fallback}' aus.")
        recipe = RECIPES[recipe.fallback]
    changed = []
    for path, value in recipe.settings.items():
        project.set(path, value)
        changed.append(f"{path} = {value!r}")
    return changed


# ---------------------------------------------------------------------------------------------- float32-Inseln
def _is_norm(m: nn.Module) -> bool:
    name = type(m).__name__.lower()
    return isinstance(m, (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._BatchNorm, nn.modules.instancenorm._InstanceNorm)) \
        or name.endswith("norm") or "rmsnorm" in name


def sensitive_modules(model: nn.Module, mode: str = "auto") -> list[tuple[str, nn.Module]]:
    """Welche Schichten bei 16-Bit-Gewichten in float32 bleiben: ``auto``/``norms`` = Normen, ``norms_head`` = + Ausgabekopf,
    ``alle`` = + Embeddings."""
    if mode in ("none", "aus"):
        return []
    out = []
    for name, m in model.named_modules():
        if not any(True for _ in m.parameters(recurse=False)) and not any(True for _ in m.buffers(recurse=False)):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if _is_norm(m):
            out.append((name, m))
        elif mode in ("norms_head", "alle") and leaf in ("lm_head", "head", "classifier", "fc_out", "out_proj_head"):
            out.append((name, m))
        elif mode == "alle" and isinstance(m, nn.Embedding):
            out.append((name, m))
    return out


def fp32_islands(model: nn.Module, compute_dtype: torch.dtype, mode: str = "auto") -> int:
    """Hält empfindliche Schichten in float32 (Ein-/Ausgang werden umgewandelt) → Anzahl umgestellter Schichten."""
    if compute_dtype == torch.float32:
        return 0
    done = 0
    for _, m in sensitive_modules(model, mode):
        if getattr(m, "_ki_fp32_island", False):
            continue
        m.float()
        m._ki_fp32_island = True

        def pre(_m: nn.Module, args: tuple) -> tuple:
            return tuple(a.float() if isinstance(a, torch.Tensor) and a.is_floating_point() else a for a in args)

        def post(_m: nn.Module, _args: tuple, out: Any, dt: torch.dtype = compute_dtype) -> Any:
            return out.to(dt) if isinstance(out, torch.Tensor) and out.is_floating_point() else out

        m.register_forward_pre_hook(pre)
        m.register_forward_hook(post)
        done += 1
    return done


# ---------------------------------------------------------------------------------------------- Soll/Ist
def engaged_report(manager: Any, model: nn.Module | None = None, optimizer: Any = None) -> list[dict[str, Any]]:
    """Was ist **wirklich** aktiv? → Liste ``{name, soll, ist, ok}``."""
    rows: list[dict[str, Any]] = []

    def add(name: str, want: Any, got: Any, ok: bool | None = None) -> None:
        rows.append({"name": name, "soll": want, "ist": got, "ok": (want == got) if ok is None else ok})

    res = getattr(manager, "resolved", {})
    cfg = manager.cfg
    add("Rechenpräzision", res.get("mixed_precision", ("?",))[0], manager.precision)
    mm = res.get("matmul_precision", ("highest",))[0]
    add("Matmul-Präzision (TF32)", mm, torch.get_float32_matmul_precision())
    if manager.device.type == "cuda":
        add("cuDNN-Benchmark", bool(res.get("cudnn_benchmark", (False,))[0]), bool(torch.backends.cudnn.benchmark))
        try:
            add("Attention-Kernel", "flash/effizient",
                ", ".join(n for n, f in (("flash", torch.backends.cuda.flash_sdp_enabled),
                                         ("effizient", torch.backends.cuda.mem_efficient_sdp_enabled),
                                         ("math", torch.backends.cuda.math_sdp_enabled)) if f()),
                torch.backends.cuda.flash_sdp_enabled() or torch.backends.cuda.mem_efficient_sdp_enabled())
        except Exception:  # noqa: BLE001
            pass
    if manager.device.type == "cpu":
        want = cfg.cpu_threads
        got = torch.get_num_threads()
        add("CPU-Threads", want if want else f"automatisch (≤ {detect('cpu').threads})", got,
            ok=(got == want) if want else got <= max(1, detect("cpu").threads))
    if model is not None:
        add("torch.compile", bool(cfg.compile), any(hasattr(m, "_orig_mod") for m in model.modules()) or hasattr(model, "_orig_mod"))
        dtypes: dict[str, int] = {}
        for p in model.parameters():
            dtypes[str(p.dtype).replace("torch.", "")] = dtypes.get(str(p.dtype).replace("torch.", ""), 0) + p.numel()
        add("Parameter-Datentypen", cfg.param_dtype, ", ".join(f"{k}: {v}" for k, v in dtypes.items()),
            ok=cfg.param_dtype in dtypes or "bfloat16" in dtypes or "float16" in dtypes or cfg.param_dtype == "float32")
        from .quant import QuantLinear

        nq = sum(isinstance(m, QuantLinear) for m in model.modules())
        add("Quantisierte Schichten", cfg.quantization if cfg.quantization != "none" else "keine", nq,
            ok=(nq > 0) == (cfg.quantization in ("int8", "int4", "nf4", "pal4")))
        nl = sum(1 for m in model.modules() if getattr(m, "_ki_lora", False))
        add("LoRA-Adapter", bool(cfg.lora.enabled), nl > 0, ok=bool(cfg.lora.enabled) == (nl > 0))
        if cfg.channels_last is not None or res.get("channels_last", (False,))[0]:
            want_cl = bool(res.get("channels_last", (cfg.channels_last,))[0])
            got_cl = any(p.dim() == 4 and p.is_contiguous(memory_format=torch.channels_last) and not p.is_contiguous()
                         for p in model.parameters())
            add("channels_last", want_cl, got_cl)
    if optimizer is not None:
        g = optimizer.param_groups[0] if optimizer.param_groups else {}
        add("Optimierer-Kernel", "fusioniert/foreach" if manager.device.type != "mps" else "foreach",
            "fusioniert" if g.get("fused") else ("foreach" if g.get("foreach") else "einzeln"),
            ok=bool(g.get("fused") or g.get("foreach")) or manager.device.type == "mps")
    return rows


def format_engaged(rows: list[dict[str, Any]]) -> str:
    lines = ["Tatsächlich aktiv (Soll → Ist):"]
    for r in rows:
        lines.append(f"  {'✓' if r['ok'] else '✗'} {r['name']:<26} {r['soll']!s:<22} → {r['ist']!s}")
    return "\n".join(lines)
