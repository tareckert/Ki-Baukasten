"""
ki_baukasten.memory.manager
===========================

``MemoryManager`` setzt eine ``MemoryConfig`` am Modell und im Trainer um.

Reihenfolge in ``prepare_model``
--------------------------------
1. Datentyp der Gewichte (``param_dtype``)
2. Struktur: Gewichts-Quantisierung (int8/int4/nf4/torchao) und LoRA-Adapter
   (``apply_structure`` – auch beim Laden gespeicherter Projekte genutzt)
3. Fake-Quantisierung (Quantization-Aware Training), Gradient-Checkpointing
4. Platzierung: Streaming (trainierbar), Offloading/Swapping **oder** komplett auf das Gerät
5. Speicherlayout ``channels_last``
6. ``torch.compile``

Zur Laufzeit liefert der Manager den passenden ``autocast()``-Kontext
(gemischte Präzision + Aktivierungs-Offload) und den ``GradScaler``.
"""

from __future__ import annotations

import contextlib
import os
import warnings
from typing import Iterator

import torch
from torch import nn
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from ..core import ConfigError, select_indices
from .config import MemoryConfig
from .lora import apply_lora
from .offload import OffloadManager, SplitManager, select_offload_blocks
from .quant import quantize_model, quantize_torchao
from .streaming import enable_block_streaming

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16, "float64": torch.float64}


def resolve_device(spec: str) -> torch.device:
    """'auto' → cuda > mps > cpu; sonst die angegebene Gerätebezeichnung."""
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError(f"Gerät '{spec}' angefordert, aber CUDA ist nicht verfügbar.", "memory.device")
    return dev


# ===========================================================================
# Gradient-Checkpointing
# ===========================================================================

_CKPT_CLASSES: dict[type, type] = {}


def _checkpointed_class(cls: type) -> type:
    """Erzeugt (einmalig) eine Unterklasse, deren forward per Checkpointing läuft.

    Wir tauschen die *Klasse* des Blocks statt ihn in eine Hülle zu stecken –
    so bleiben Parameternamen (state_dict, Tensor-Chirurgie-Regeln) unverändert
    und ``copy.deepcopy`` funktioniert korrekt.
    """
    if cls in _CKPT_CLASSES:
        return _CKPT_CLASSES[cls]

    def forward(self, *args, **kwargs):
        parent_forward = super(new_cls, self).forward
        if self.training and torch.is_grad_enabled():
            return checkpoint(parent_forward, *args, use_reentrant=False, **kwargs)
        return parent_forward(*args, **kwargs)

    new_cls = type(cls.__name__, (cls,), {"forward": forward, "_ki_checkpointed": True, "__module__": cls.__module__})
    _CKPT_CLASSES[cls] = new_cls
    return new_cls


def enable_gradient_checkpointing(model: nn.Module, selector: str = "*") -> int:
    """Aktiviert Checkpointing für die ausgewählten Blöcke; liefert deren Anzahl."""
    blocks = model.checkpointable_blocks() if hasattr(model, "checkpointable_blocks") else []
    if not blocks:
        warnings.warn(f"{type(model).__name__} meldet keine checkpointfähigen Blöcke – Gradient-Checkpointing wirkungslos.")
        return 0
    chosen = select_indices(selector, len(blocks))
    for i in chosen:
        b = blocks[i]
        if not getattr(b, "_ki_checkpointed", False):
            b.__class__ = _checkpointed_class(type(b))
    return len(chosen)


# ===========================================================================
# Fake-Quantisierung (Quantization-Aware Training)
# ===========================================================================

class FakeQuantize(nn.Module):
    """Parametrisierung: Gewichte symmetrisch pro Ausgabekanal auf n Bit runden (Straight-Through)."""

    def __init__(self, bits: int):
        super().__init__()
        self.qmax = 2 ** (bits - 1) - 1

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        flat = w.reshape(w.shape[0], -1)
        scale = flat.abs().amax(1, keepdim=True).clamp_min(1e-8) / self.qmax
        q = (flat / scale).round().clamp(-self.qmax - 1, self.qmax) * scale
        return (flat + (q - flat).detach()).reshape(w.shape)


def apply_fake_quant(model: nn.Module, bits: int, include_conv: bool) -> int:
    types: tuple[type, ...] = (nn.Linear,) + ((nn.modules.conv._ConvNd,) if include_conv else ())
    n = 0
    for module in model.modules():
        if isinstance(module, types) and not parametrize.is_parametrized(module, "weight"):
            parametrize.register_parametrization(module, "weight", FakeQuantize(bits))
            n += 1
    return n


def quantize_dynamic_int8(model: nn.Module) -> nn.Module:
    """VERALTET – dynamische int8-Quantisierung über ``torch.ao`` (CPU-Inferenz).

    PyTorch entfernt diese API zugunsten von ``torchao``. Empfohlen ist die
    eigene Gewichts-Quantisierung ``memory.quantization = 'int8'`` (``memory.quant``),
    die ohne torch.ao auf allen Geräten läuft. Fehlt die API, gibt es einen
    verständlichen Hinweis statt eines kryptischen Fehlers.
    """
    quant = getattr(getattr(torch, "ao", None), "quantization", None)
    if quant is None or not hasattr(quant, "quantize_dynamic"):
        raise ImportError("dynamic_int8 benötigt torch.ao.quantization (in dieser PyTorch-Version nicht vorhanden). "
                          "Alternative ohne Zusatzpaket: memory.quantization = 'int8' (eigene Implementierung) oder 'torchao_int8'.")
    model = model.cpu().eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        warnings.simplefilter("ignore", UserWarning)
        return quant.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)


# ===========================================================================
# Manager
# ===========================================================================

class MemoryManager:
    """Setzt ``MemoryConfig`` um (siehe Modul-Dokumentation)."""

    def __init__(self, cfg: MemoryConfig | None = None):
        self.cfg = (cfg or MemoryConfig()).validate()
        self.device = resolve_device(self.cfg.device)
        self.offloader: OffloadManager | None = None
        self.streams: list = []
        c = self.cfg
        if c.cpu_threads:
            torch.set_num_threads(c.cpu_threads)
        elif self.device.type == "cpu" and not (os.environ.get("OMP_NUM_THREADS") or os.environ.get("MKL_NUM_THREADS")):
            # Automatik: Matrixrechnung profitiert nicht von Hyper-Threading – echte Kerne nutzen (ausdrückliche
            # Nutzerangaben per cpu_threads bzw. OMP_NUM_THREADS gewinnen immer).
            from .hardware import _physical_cores

            phys = _physical_cores()
            if phys and torch.get_num_threads() > phys:
                torch.set_num_threads(phys)
        from .hardware import resolve

        #: aufgelöste ``auto``-Einstellungen {name: (wert, begründung)} – siehe ``memory.hardware``
        self.resolved = resolve(c, self.device)
        self.apply_numerics()
        if c.max_memory_fraction and self.device.type == "cuda":
            torch.cuda.set_per_process_memory_fraction(c.max_memory_fraction, self.device)

    def apply_numerics(self) -> None:
        """Prozessweite Numerik-Schalter setzen (Matmul-Präzision, cuDNN-Benchmark).

        Der Trainer setzt sie vor jedem Training erneut und stellt danach den vorherigen Zustand wieder her
        (``core.runtime.torch_numerics``) – so wirken sie nicht in fremden Code hinein, der später im selben Prozess
        läuft."""
        torch.set_float32_matmul_precision(self.resolved["matmul_precision"][0])
        if self.cfg.cudnn_benchmark:
            torch.backends.cudnn.benchmark = True

    @property
    def precision(self) -> str:
        """Tatsächlich genutzte gemischte Präzision (``auto`` aufgelöst): none | bf16 | fp16."""
        return self.resolved["mixed_precision"][0]

    @property
    def autocast_dtype(self) -> torch.dtype | None:
        return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.precision)

    def apply_structure(self, model: nn.Module, training: bool = True) -> nn.Module:
        """Strukturelle Umbauten (Quantisierung, LoRA) – ohne Geräte-Platzierung."""
        c = self.cfg
        if c.quantization in ("int8", "int4", "nf4", "pal4") and not any(
                type(m).__name__ == "QuantLinear" for m in model.modules()):
            compute = None if c.quant_compute_dtype == "auto" else DTYPES[c.quant_compute_dtype]
            done = quantize_model(model, c.quantization, c.quant_group_size, c.quant_skip, c.quant_only, compute)
            if c.quant_embeddings:
                from .quant import quantize_embeddings

                emb, tied = quantize_embeddings(model, c.quant_skip, c.quant_only, compute)
                if tied and not emb:
                    warnings.warn("quant_embeddings: Die Embeddings sind mit dem Ausgabekopf geteilt (Weight Tying) und "
                                  "bleiben unverändert.")
            if not done:
                warnings.warn("Quantisierung: keine passende lineare Schicht gefunden.")
            elif training and not c.lora.enabled:
                warnings.warn("Quantisierte Gewichte sind eingefroren – für Feintuning memory.lora.enabled = true "
                              "(QLoRA) setzen; trainiert werden sonst nur Biases/Normen/Embeddings.")
        elif c.quantization in ("torchao_int8", "torchao_int4"):
            quantize_torchao(model, c.quantization.split("_")[1], c.quant_group_size)
        if c.lora.enabled and not any(getattr(m, "_ki_lora", False) for m in model.modules()):
            apply_lora(model, c.lora)
        return model

    def prepare_model(self, model: nn.Module, training: bool = True) -> nn.Module:
        c = self.cfg
        if c.param_dtype != "float32":
            model = model.to(dtype=DTYPES[c.param_dtype])
            if DTYPES[c.param_dtype].itemsize == 2 and c.keep_fp32 != "none":
                from .precision import fp32_islands

                fp32_islands(model, DTYPES[c.param_dtype], c.keep_fp32)
        model = self.apply_structure(model, training)
        if c.quantization == "fake_quant":
            apply_fake_quant(model, c.quant_bits, c.quant_targets == "linear_conv")
        elif c.quantization == "dynamic_int8":
            if training:
                warnings.warn("dynamic_int8 ist nur für Inferenz – im Training ignoriert (nutze fake_quant für QAT).")
            else:
                return quantize_dynamic_int8(model)
        if c.gradient_checkpointing:
            enable_gradient_checkpointing(model, c.checkpoint_layers)
        if c.offload.mode == "stream":
            blocks = [m for _, m in select_offload_blocks(model, c.offload)]
            self.streams = enable_block_streaming(model, blocks, self.device, c.offload.pin_memory, c.offload.prefetch,
                                                  c.offload.storage, c.offload.directory)
        elif c.offload.mode == "split":
            existing = getattr(model, "_ki_offloader", None)
            if existing is not None:
                self.offloader = existing
            else:
                self.offloader = SplitManager(model, c.offload, self.device)  # type: ignore[assignment]
                self.offloader.attach()
                model._ki_offloader = self.offloader
        elif c.offload.mode != "none" and training and any(
                p.requires_grad for _, b in select_offload_blocks(model, c.offload) for p in b.parameters()):
            # Auslagern (cpu/disk) ist für Inferenz gedacht; trainierbare Blöcke → gleichwertiges Streaming
            storage = "disk" if c.offload.mode == "disk" else "ram"
            warnings.warn(f"memory.offload.mode='{c.offload.mode}' mit trainierbaren Blöcken: im Training wird "
                          f"trainierbares Streaming genutzt (storage='{storage}').")
            blocks = [m for _, m in select_offload_blocks(model, c.offload)]
            self.streams = enable_block_streaming(model, blocks, self.device, c.offload.pin_memory, c.offload.prefetch,
                                                  storage, c.offload.directory)
        elif c.offload.mode != "none":
            existing = getattr(model, "_ki_offloader", None)
            if existing is not None:              # schon ausgelagert – nicht erneut (SSD-Dateien blieben sonst leer)
                self.offloader = existing
            else:
                self.offloader = OffloadManager(model, c.offload, self.device)  # type: ignore[assignment]
                self.offloader.attach()
                model._ki_offloader = self.offloader
        else:
            model = model.to(self.device)
        from .hardware import resolve

        self.resolved = resolve(c, self.device, model)
        if self.resolved["cudnn_benchmark"][0] and self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        if self.resolved["channels_last"][0]:
            model = model.to(memory_format=torch.channels_last)
        if c.compile:
            model = torch.compile(model, mode=c.compile_mode)  # type: ignore[assignment]
        return model

    @contextlib.contextmanager
    def autocast(self) -> Iterator[None]:
        """Kontext für Forward-Berechnungen (gemischte Präzision, Aktivierungs-Offload)."""
        with contextlib.ExitStack() as stack:
            dtype = self.autocast_dtype
            if dtype is not None:
                stack.enter_context(torch.autocast(self.device.type, dtype=dtype))
            if self.cfg.activation_offload:
                stack.enter_context(torch.autograd.graph.save_on_cpu(pin_memory=self.device.type == "cuda"))
            yield

    def grad_scaler(self) -> torch.amp.GradScaler | None:
        mode = self.cfg.grad_scaler
        use = mode == "on" or (mode == "auto" and self.precision == "fp16")
        if not use:
            return None
        return torch.amp.GradScaler(self.device.type)

    def after_step(self, step: int) -> None:
        n = self.cfg.empty_cache_every_n_steps
        if n and step % n == 0 and self.device.type == "cuda":
            torch.cuda.empty_cache()
