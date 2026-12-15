"""
ki_baukasten.tensor.morph
=========================

**Gewichtsvererbung zwischen Modellen verschiedener Größe** (Netzwerk-Morphismen) – damit ein mutierter Nachkomme
nicht von vorn lernen muss, sondern beim trainierten Elternteil weitermacht.

``Project.morph_from(eltern)`` bzw. :func:`morph_state` übertragen je Tensor (gleicher Name im Eltern- und
Kind-Modell):

==============================  ======================================================================================
Fall                            Übertragung
==============================  ======================================================================================
gleiche Form                    vollständig kopiert
breiter (mehr Neuronen)         alter Block kopiert; neue Neuronen behalten ihre Startwerte, ihre **ausgehenden**
                                Gewichte (Eingangsspalten der folgenden Schicht) werden 0 → das Netz rechnet zunächst
                                genau wie das Elternteil (bis auf Normalisierungen über die gewachsene Achse), lernt
                                die neuen Neuronen aber sofort mit (Net2Wider-Prinzip, Zero-Init-Variante)
schmaler (weniger Neuronen)     die vorderen Neuronen werden übernommen (in allen Tensoren dieselben – die Schichten
                                passen also zueinander)
neue Schicht (tiefer)           ``deeper="copy"``: Gewichte der nächstliegenden vorhandenen Schicht gleicher Form
                                (``blocks.5`` ← ``blocks.3``); ``"init"``: frische Startwerte
fehlt im Kind                   verworfen (steht im Bericht)
==============================  ======================================================================================

Nicht funktionserhaltend sind neue Schichten ohne Restverbindung und Normalisierungen über eine gewachsene Achse –
der Nachkomme startet dann *nahe* am Elternteil statt exakt darauf.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

_INDEX = re.compile(r"\.(\d+)\.")


@dataclass
class MorphReport:
    copied: list[str] = field(default_factory=list)       # vollständig übernommen
    resized: list[str] = field(default_factory=list)      # Ausschnitt übernommen (breiter/schmaler)
    duplicated: list[str] = field(default_factory=list)   # neue Schicht aus einer vorhandenen kopiert
    fresh: list[str] = field(default_factory=list)        # frische Startwerte (nichts Passendes im Elternteil)
    dropped: list[str] = field(default_factory=list)      # im Elternteil, nicht im Kind

    @property
    def inherited_fraction(self) -> float:
        total = len(self.copied) + len(self.resized) + len(self.duplicated) + len(self.fresh)
        return (len(self.copied) + len(self.resized) + len(self.duplicated)) / total if total else 0.0

    def __str__(self) -> str:
        return (f"Gewichtsvererbung: {len(self.copied)} kopiert, {len(self.resized)} angepasst, "
                f"{len(self.duplicated)} aus Nachbarschicht, {len(self.fresh)} neu, {len(self.dropped)} verworfen "
                f"({self.inherited_fraction:.0%} der Tensoren geerbt)")


def _fan_in_dims(child: nn.Module) -> dict[str, tuple[int, ...]]:
    """Je Gewichtstensor die Achsen, die *Eingänge* zählen (Linear/Conv: Achse 1). Wachsen diese Achsen, kommen die
    neuen Eingänge von neuen Neuronen der vorigen Schicht – ihre Gewichte werden 0 (funktionserhaltend)."""
    out: dict[str, tuple[int, ...]] = {}
    for mname, module in child.named_modules():
        prefix = f"{mname}." if mname else ""
        if isinstance(module, (nn.Linear, nn.Bilinear)) or isinstance(module, nn.modules.conv._ConvNd):
            out[f"{prefix}weight"] = (1,)
        elif type(module).__name__ in ("LoRALinear", "QuantLinear") and hasattr(module, "weight"):
            out[f"{prefix}weight"] = (1,)
    return out


def _resize_into(target: torch.Tensor, source: torch.Tensor, zero_dims: tuple[int, ...]) -> None:
    """Gemeinsamen vorderen Block kopieren; neue Einträge entlang ``zero_dims`` auf 0 setzen."""
    with torch.no_grad():
        common = tuple(slice(0, min(a, b)) for a, b in zip(target.shape, source.shape))
        for d in zero_dims:
            if d < target.dim() and target.shape[d] > source.shape[d]:
                index = [slice(None)] * target.dim()
                index[d] = slice(source.shape[d], None)
                target[tuple(index)] = 0
        target[common] = source[common].to(target.dtype)


def _neighbour(name: str, parent: dict[str, torch.Tensor], shape: torch.Size) -> str | None:
    """Gleich gebauter Tensor einer anderen Schicht im Elternteil (nächstliegender Index, gleiche Form)."""
    matches = list(_INDEX.finditer(name))
    if not matches:
        return None
    m = matches[-1]                                       # innerster Schicht-Index (blocks.3.… → 3)
    idx = int(m.group(1))
    head, tail = name[: m.start()], name[m.end():]
    candidates = []
    for other in parent:
        if other.startswith(head + ".") and other.endswith("." + tail):
            middle = other[len(head) + 1: len(other) - len(tail) - 1]
            if middle.isdigit() and parent[other].shape == shape:
                candidates.append((abs(int(middle) - idx), -int(middle), other))
    return min(candidates)[2] if candidates else None


def morph_state(child: nn.Module, parent_state: dict[str, torch.Tensor], *, deeper: str = "copy") -> MorphReport:
    """Überträgt ``parent_state`` so weit wie möglich in ``child`` (siehe Modul-Doku). Ändert ``child`` direkt."""
    if deeper not in ("copy", "init"):
        raise ValueError("deeper: 'copy' oder 'init'.")
    report = MorphReport()
    fan_in = _fan_in_dims(child)
    own = child.state_dict()
    parent = {k: v for k, v in parent_state.items() if isinstance(v, torch.Tensor)}
    new_state: dict[str, torch.Tensor] = {}
    for name, target in own.items():
        source = parent.get(name)
        if source is not None and source.shape == target.shape:
            new_state[name] = source.detach().to(target.device, target.dtype).clone()
            report.copied.append(name)
        elif source is not None and source.dim() == target.dim() and target.dim() > 0:
            t = target.detach().clone()
            _resize_into(t, source.detach().to(t.device), fan_in.get(name, ()))
            new_state[name] = t
            report.resized.append(name)
        elif deeper == "copy" and target.dim() > 0 and (other := _neighbour(name, parent, target.shape)) is not None:
            new_state[name] = parent[other].detach().to(target.device, target.dtype).clone()
            report.duplicated.append(name)
        else:
            report.fresh.append(name)
    report.dropped = [k for k in parent if k not in own]
    child.load_state_dict(new_state, strict=False)
    return report


def state_of(source: Any) -> dict[str, torch.Tensor]:
    """Gewichte aus einem Projekt, Modell, ``state_dict`` oder einer gespeicherten Projekt-/Gewichtsdatei."""
    if isinstance(source, dict):
        return source
    if isinstance(source, nn.Module):
        return source.state_dict()
    model = getattr(source, "model", None)
    if isinstance(model, nn.Module):
        return model.state_dict()
    from .merge import load_project_state

    return load_project_state(source)


__all__ = ["MorphReport", "morph_state", "state_of"]
