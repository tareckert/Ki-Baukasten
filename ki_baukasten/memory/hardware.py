"""
ki_baukasten.memory.hardware
============================

**Hardware-Automatik** – erkennt das Rechengerät und wählt die schnellsten sinnvollen Einstellungen,
damit eine mit dem Baukasten gebaute KI auf derselben Hardware so schnell läuft wie eine von Hand
optimierte. Jede Einstellung steht auf ``auto`` und kann jederzeit fest gesetzt werden.

==========================  ========================================================================
Einstellung (``auto``)      Wahl
==========================  ========================================================================
mixed_precision             NVIDIA ab Ampere (8.x): bf16 · Volta/Turing (7.x): fp16 mit Loss-Scaling ·
                            ältere GPUs, Apple (MPS), CPU: aus (dort meist nicht schneller)
matmul_precision            NVIDIA ab Ampere: TF32 (``high``) · sonst volle Genauigkeit
cudnn_benchmark             NVIDIA + Faltungsnetz: an (schnellster Faltungsalgorithmus je Form)
channels_last               NVIDIA + Faltungsnetz + gemischte Präzision: an (Tensor Cores)
pin_memory (training)       NVIDIA: an (schnellere Übertragung zur GPU)
Optimierer                  fusionierter Kernel, wenn das Gerät ihn kann (CPU und GPU)
Attention                   ``scaled_dot_product_attention`` (FlashAttention/Memory-Efficient auf GPU)
==========================  ========================================================================

``Project.hardware_report()`` zeigt Gerät, Fähigkeiten und was gewählt wurde.
"""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn


@dataclass
class HardwareInfo:
    device: str
    name: str
    capability: tuple[int, int] | None = None
    bf16: bool = False
    tf32: bool = False
    memory_gb: float | None = None
    cpu_cores: int = 1
    ram_gb: float | None = None
    physical_cores: int | None = None        # echte Kerne (ohne Hyper-Threading), falls ermittelbar
    cpu_flags: tuple[str, ...] = ()          # z. B. avx2, avx512f, amx_tile, fma, neon
    ram_available_gb: float | None = None    # frei nutzbar (berücksichtigt cgroup-Limits/Container)
    disk_free_gb: float | None = None        # freier Platz im Arbeitsordner
    gpus: tuple[tuple[str, float], ...] = () # alle sichtbaren GPUs: (Name, GB)
    notes: list[str] = field(default_factory=list)

    @property
    def threads(self) -> int:
        """Sinnvolle Thread-Zahl für CPU-Rechnung: echte Kerne (Hyper-Threading bringt bei Matrixrechnung kaum etwas)."""
        return max(1, self.physical_cores or self.cpu_cores)

    def has(self, *flags: str) -> bool:
        return all(f in self.cpu_flags for f in flags)

    def to_dict(self) -> dict[str, Any]:
        return {"device": self.device, "name": self.name, "capability": list(self.capability) if self.capability else None,
                "bf16": self.bf16, "tf32": self.tf32, "memory_gb": self.memory_gb, "cpu_cores": self.cpu_cores,
                "physical_cores": self.physical_cores, "threads": self.threads, "cpu_flags": list(self.cpu_flags),
                "ram_gb": self.ram_gb, "ram_available_gb": self.ram_available_gb, "disk_free_gb": self.disk_free_gb,
                "gpus": [list(g) for g in self.gpus], "notes": list(self.notes)}


def _ram_gb() -> float | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return None


def _read(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read()
    except OSError:
        return None


def _cgroup_limit_gb() -> float | None:
    """Speicherlimit des Containers (cgroup v2/v1) – in Docker/Kubernetes ist das die echte Grenze."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        raw = _read(path)
        if raw and raw.strip() not in ("max", ""):
            try:
                value = int(raw.strip())
            except ValueError:
                continue
            if 0 < value < 1 << 60:                      # „unbegrenzt“ steht als riesige Zahl bzw. 'max' da
                return value / 2**30
    return None


def _ram_available_gb() -> float | None:
    """Frei nutzbarer Arbeitsspeicher: ``MemAvailable``, gedeckelt durch das cgroup-Limit abzüglich Verbrauch."""
    avail = None
    info = _read("/proc/meminfo")
    if info:
        m = re.search(r"MemAvailable:\s+(\d+)\s*kB", info)
        if m:
            avail = int(m.group(1)) / 2**20
    if avail is None:
        try:
            avail = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") / 2**30
        except (ValueError, OSError, AttributeError):
            avail = None
    limit = _cgroup_limit_gb()
    if limit is not None:
        used_raw = _read("/sys/fs/cgroup/memory.current") or _read("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        try:
            used = int(used_raw.strip()) / 2**30 if used_raw else 0.0
        except ValueError:
            used = 0.0
        free_in_group = max(0.0, limit - used)
        avail = free_in_group if avail is None else min(avail, free_in_group)
    return avail


def _physical_cores() -> int | None:
    """Echte CPU-Kerne (ohne SMT) aus /proc/cpuinfo bzw. /sys; ``None``, wenn nicht ermittelbar."""
    try:
        pairs = set()
        cpu_dir = "/sys/devices/system/cpu"
        for name in os.listdir(cpu_dir):
            if re.fullmatch(r"cpu\d+", name):
                core = _read(f"{cpu_dir}/{name}/topology/core_id")
                pkg = _read(f"{cpu_dir}/{name}/topology/physical_package_id")
                if core is not None:
                    pairs.add((pkg.strip() if pkg else "0", core.strip()))
        if pairs:
            return len(pairs)
    except OSError:
        pass
    info = _read("/proc/cpuinfo")
    if info:
        cores = {(a, b) for a, b in re.findall(r"physical id\s*:\s*(\d+)[\s\S]*?core id\s*:\s*(\d+)", info)}
        if cores:
            return len(cores)
    try:                                                    # Container: nur die erlaubten CPUs zählen
        return min(len(os.sched_getaffinity(0)), os.cpu_count() or 1) or None
    except (AttributeError, OSError):
        return None


_INTERESTING_FLAGS = ("sse4_2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512_bf16", "avx512_vnni", "avx512bw",
                      "amx_tile", "amx_bf16", "amx_int8", "avx_vnni", "neon", "asimd", "sve", "bmi2")


def _cpu_flags() -> tuple[str, ...]:
    info = _read("/proc/cpuinfo") or ""
    m = re.search(r"^(?:flags|Features)\s*:\s*(.+)$", info, re.MULTILINE)
    if not m:
        return ()
    have = set(m.group(1).split())
    return tuple(f for f in _INTERESTING_FLAGS if f in have)


def _disk_free_gb(path: str | os.PathLike = ".") -> float | None:
    try:
        return shutil.disk_usage(path).free / 2**30
    except OSError:
        return None


def _gpu_list() -> tuple[tuple[str, float], ...]:
    try:
        if torch.cuda.is_available():
            return tuple((torch.cuda.get_device_properties(i).name,
                          torch.cuda.get_device_properties(i).total_memory / 2**30)
                         for i in range(torch.cuda.device_count()))
    except Exception:  # defekte Treiber dürfen die Erkennung nie verhindern
        pass
    return ()


def detect(device: torch.device | str | None = None, path: str | os.PathLike = ".") -> HardwareInfo:
    """Beschreibt das Rechengerät und den Rechner (ohne etwas zu verändern).

    Neben dem Gerät: echte Kerne, CPU-Befehlssätze (AVX/AMX/NEON), frei nutzbarer RAM (auch in Containern),
    freier Plattenplatz in ``path`` und alle sichtbaren GPUs.
    """
    from .manager import resolve_device

    dev = resolve_device("auto") if device is None else torch.device(device)
    cores = os.cpu_count() or 1
    extra = dict(cpu_cores=cores, ram_gb=_ram_gb(), physical_cores=_physical_cores(), cpu_flags=_cpu_flags(),
                 ram_available_gb=_ram_available_gb(), disk_free_gb=_disk_free_gb(path), gpus=_gpu_list())
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        cap = (props.major, props.minor)
        try:                                      # native bf16-Tensor-Cores (ohne Emulation auf Turing/Volta)
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:                         # ältere PyTorch-Versionen kennen den Parameter nicht
            native_bf16 = cap >= (8, 0)
        return HardwareInfo("cuda", props.name, cap, bf16=native_bf16, tf32=cap >= (8, 0),
                            memory_gb=props.total_memory / 2**30, **extra)
    if dev.type == "mps":
        return HardwareInfo("mps", "Apple GPU (MPS)", **extra)
    phys = extra["physical_cores"] or cores
    return HardwareInfo("cpu", f"CPU ({phys} Kerne" + (f", {cores} Threads" if phys != cores else "") + ")", **extra)


def recommended_threads(hw: HardwareInfo | None = None) -> int:
    """Anzahl CPU-Threads für PyTorch: echte Kerne (Standard von PyTorch ist oft die Zahl der logischen CPUs)."""
    return (hw or detect("cpu")).threads


def _has_conv(model: nn.Module | None) -> bool:
    return model is not None and any(isinstance(m, nn.modules.conv._ConvNd) for m in model.modules())


def _check_strict(precision: str, hw: HardwareInfo) -> None:
    """Strenger Modus: eine fest gewählte Präzision muss das Gerät auch wirklich schnell können."""
    from ..core import ConfigError

    if precision == "bf16" and not ((hw.device == "cuda" and hw.capability and hw.capability >= (8, 0))
                                    or (hw.device == "cpu" and (hw.has("avx512_bf16") or hw.has("amx_bf16")))):
        raise ConfigError(f"memory.mixed_precision = 'bf16' wird von {hw.name} nicht nativ unterstützt (nur emuliert) – "
                          "'fp16', 'auto' oder memory.strict_precision = false.", "memory.mixed_precision")
    if precision == "fp16" and hw.device != "cuda":
        raise ConfigError(f"memory.mixed_precision = 'fp16' ist auf {hw.name} nicht sinnvoll (nur NVIDIA-GPUs) – "
                          "'auto' oder memory.strict_precision = false.", "memory.mixed_precision")


def resolve(cfg: Any, device: torch.device, model: nn.Module | None = None) -> dict[str, Any]:
    """Löst alle ``auto``-Werte von ``MemoryConfig`` für ``device`` auf → {einstellung: (wert, begründung)}."""
    hw = detect(device)
    out: dict[str, Any] = {}
    cuda = hw.device == "cuda"
    if cfg.mixed_precision == "auto":
        if cuda and hw.bf16 and hw.capability and hw.capability >= (8, 0):
            out["mixed_precision"] = ("bf16", f"{hw.name}: bf16-Tensor-Cores")
        elif cuda and hw.capability and hw.capability >= (7, 0):
            out["mixed_precision"] = ("fp16", f"{hw.name}: fp16-Tensor-Cores (mit Loss-Scaling)")
        else:
            out["mixed_precision"] = ("none", "Gerät ohne schnelle 16-Bit-Rechenwerke – volle Präzision")
    else:
        if getattr(cfg, "strict_precision", False):
            _check_strict(cfg.mixed_precision, hw)
        out["mixed_precision"] = (cfg.mixed_precision, "fest eingestellt")
    if cfg.matmul_precision == "auto":
        out["matmul_precision"] = (("high", "TF32 (Ampere+)") if cuda and hw.tf32
                                   else ("highest", "volle fp32-Genauigkeit"))
    else:
        out["matmul_precision"] = (cfg.matmul_precision, "fest eingestellt")
    conv = _has_conv(model)
    if cfg.cudnn_benchmark is None:
        out["cudnn_benchmark"] = ((True, "Faltungsnetz auf NVIDIA") if cuda and conv else (False, "nicht nötig"))
    else:
        out["cudnn_benchmark"] = (cfg.cudnn_benchmark, "fest eingestellt")
    if cfg.channels_last is None:
        fast = out["mixed_precision"][0] != "none"
        out["channels_last"] = ((True, "Faltungsnetz + Tensor Cores") if cuda and conv and fast
                                else (False, "nicht nötig"))
    else:
        out["channels_last"] = (cfg.channels_last, "fest eingestellt")
    return out


def report_text(hw: HardwareInfo, settings: dict[str, Any]) -> str:
    lines = [f"Hardware: {hw.name} ({hw.device})"]
    if hw.capability:
        lines[0] += f", Compute Capability {hw.capability[0]}.{hw.capability[1]}"
    extra = []
    if hw.memory_gb:
        extra.append(f"{hw.memory_gb:.1f} GB Gerätespeicher")
    if hw.ram_gb:
        extra.append(f"{hw.ram_gb:.1f} GB RAM")
    if hw.ram_available_gb is not None:
        extra[-1:] = [f"{hw.ram_gb:.1f} GB RAM ({hw.ram_available_gb:.1f} GB frei)"] if hw.ram_gb else extra[-1:]
    extra.append(f"{hw.physical_cores or hw.cpu_cores} Kerne" + (f"/{hw.cpu_cores} Threads"
                 if hw.physical_cores and hw.physical_cores != hw.cpu_cores else ""))
    if hw.disk_free_gb is not None:
        extra.append(f"{hw.disk_free_gb:.0f} GB Platte frei")
    lines.append("  " + " · ".join(extra))
    if hw.cpu_flags:
        lines.append("  CPU-Befehlssätze: " + ", ".join(hw.cpu_flags))
    if len(hw.gpus) > 1:
        lines.append("  GPUs: " + "; ".join(f"{n} ({gb:.1f} GB)" for n, gb in hw.gpus))
    lines.append("Automatisch gewählt (memory.* = 'auto' bzw. None):")
    for key, (value, why) in settings.items():
        lines.append(f"  {key:<18} = {value!s:<8}  {why}")
    lines.append("  Optimierer: fusioniert, wenn verfügbar · Attention: scaled_dot_product_attention")
    return "\n".join(lines)
