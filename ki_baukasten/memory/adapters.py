"""
ki_baukasten.memory.adapters
============================

**Adapter-Verwaltung**: mehrere benannte LoRA-Adapter für *ein* Basismodell – anlegen, wechseln, speichern, laden,
verschmelzen, kombinieren.

Typische Verwendung::

    from ki_baukasten.memory.adapters import AdapterManager

    am = AdapterManager(model, LoRAConfig(rank=8))
    am.add("deutsch")                 # neuer Adapter, wird aktiv; trainieren …
    am.add("recht", rank=16)          # zweiter Adapter (der erste wird vorher gesichert)
    am.activate("deutsch")            # umschalten
    with am.disabled():               # Basismodell ohne jeden Adapter
        ...
    am.combine(["deutsch", "recht"], [0.5, 0.5], "mix")   # gewichtete Mischung (per SVD auf einen Rang gebracht)
    am.save("deutsch", "adapter_deutsch.pt"); am.load("deutsch2", "adapter_deutsch.pt")
    am.merge("deutsch")               # in die Basisgewichte einrechnen (endgültig)

Hinweis: Beim Wechsel werden die Adapter-Gewichte der Schichten ausgetauscht – ein bereits gebauter Optimierer kennt die
neuen Tensoren nicht. Nach ``add``/``activate`` zwischen zwei Trainingsabschnitten also einen **neuen Trainer** bauen
(``Project.train()`` tut das ohnehin).
"""

from __future__ import annotations

import contextlib
import copy
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .lora import LoRAConfig, apply_lora, lora_disabled, merge_lora

_KEYS = ("lora_A", "lora_B", "lora_magnitude", "lora_vera_d", "lora_vera_b")


class AdapterError(ValueError):
    """Fehler der Adapter-Verwaltung (unbekannter Name, unverträgliche Adapter …)."""


class AdapterManager:
    def __init__(self, model: nn.Module, cfg: LoRAConfig | dict | None = None):
        self.model = model
        base = cfg if isinstance(cfg, LoRAConfig) else LoRAConfig.from_dict(cfg or {})
        self.cfg = base.copy()
        self.cfg.enabled = True
        self.store: dict[str, dict[str, Any]] = {}      # Name → {"tensors": {Modul: {Schlüssel: Tensor}}, "cfg": dict}
        self.active: str | None = None

    # ------------------------------------------------------------------ Hilfen
    def _modules(self) -> dict[str, nn.Module]:
        return {n: m for n, m in self.model.named_modules() if getattr(m, "_ki_lora", False)}

    def _snapshot(self) -> dict[str, dict[str, torch.Tensor]]:
        snap: dict[str, dict[str, torch.Tensor]] = {}
        for name, m in self._modules().items():
            entry = {k: getattr(m, k).detach().clone() for k in _KEYS if getattr(m, k, None) is not None}
            entry["scaling"] = torch.tensor(float(m.lora_scaling))
            snap[name] = entry
        return snap

    def _load_snapshot(self, snap: dict[str, dict[str, torch.Tensor]]) -> None:
        mods = self._modules()
        missing = sorted(set(snap) - set(mods))
        if missing:
            raise AdapterError(f"Der Adapter gehört zu Schichten, die es im Modell nicht gibt: {missing[:3]} …")
        for name, entry in snap.items():
            m = mods[name]
            dev = m.lora_A.device
            vera = "lora_vera_d" in entry
            if vera != (getattr(m, "lora_vera_d", None) is not None):
                raise AdapterError(f"Adapter-Art passt nicht zur Schicht '{name}' (VeRA ↔ LoRA).")
            for key in _KEYS:
                if key in entry:
                    value = entry[key].to(dev)
                    if key in ("lora_A", "lora_B") and vera:
                        m.register_buffer(key, value, persistent=False)
                    elif key == "lora_magnitude" and getattr(m, "lora_magnitude", None) is None:
                        m.lora_magnitude = nn.Parameter(value)
                    else:
                        setattr(m, key, nn.Parameter(value))
            m.lora_scaling = float(entry["scaling"])

    def _stash_active(self) -> None:
        if self.active is not None:
            self.store[self.active]["tensors"] = self._snapshot()

    def names(self) -> list[str]:
        return list(self.store)

    # ------------------------------------------------------------------ Anlegen, Wechseln
    def add(self, name: str, activate: bool = True, **overrides: Any) -> list[str]:
        """Neuen, frisch initialisierten Adapter anlegen (``overrides``: rank, alpha, …). Der bisherige aktive Adapter
        wird vorher gesichert. Liefert die Namen der Schichten mit Adapter."""
        if name in self.store:
            raise AdapterError(f"Adapter '{name}' gibt es schon.")
        cfg = self.cfg.copy()
        for k, v in overrides.items():
            cfg.set(k, v)
        if cfg.init == "pissa" and self.store:
            raise AdapterError("PiSSA verändert die Basisgewichte – mehrere Adapter sind damit nicht möglich "
                               "(init='kaiming' oder 'gaussian' wählen).")
        previous = self.active
        self._stash_active()
        had = bool(self._modules())
        if had:
            for m in self._modules().values():                # vorhandene Adapter durch neue ersetzen
                self._reset_module(m, cfg)
            layers = list(self._modules())
        else:
            layers = apply_lora(self.model, cfg)
        self.store[name] = {"tensors": self._snapshot(), "cfg": cfg.to_dict()}
        self.active = name
        if not activate and previous is not None:
            self.activate(previous)
        return layers

    @staticmethod
    def _reset_module(module: nn.Module, cfg: LoRAConfig) -> None:
        from .lora import _attach

        base_cls = type(module)._ki_lora_base
        for attr in ("lora_A", "lora_B", "lora_magnitude", "lora_vera_d", "lora_vera_b"):
            if attr in module._parameters or attr in module._buffers:
                delattr(module, attr)
            module.__dict__.pop(attr, None)
        module.__class__ = base_cls
        _attach(module, cfg)

    def activate(self, name: str) -> None:
        if name not in self.store:
            raise AdapterError(f"Adapter '{name}' unbekannt. Vorhanden: {', '.join(self.store) or '–'}.")
        if name == self.active:
            return
        self._stash_active()
        self._load_snapshot(self.store[name]["tensors"])
        self.active = name

    def remove(self, name: str) -> None:
        if name not in self.store:
            raise AdapterError(f"Adapter '{name}' unbekannt.")
        if name == self.active:
            raise AdapterError("Der aktive Adapter lässt sich nicht entfernen – erst einen anderen aktivieren.")
        del self.store[name]

    def disabled(self) -> contextlib.AbstractContextManager[None]:
        """``with am.disabled():`` – alle Adapter aus (Basismodell)."""
        return lora_disabled(self.model)

    # ------------------------------------------------------------------ Speichern, Laden
    def save(self, name: str, path: str | Path) -> str:
        from ..core.safeio import atomic_save

        if name == self.active:
            self._stash_active()
        if name not in self.store:
            raise AdapterError(f"Adapter '{name}' unbekannt.")
        entry = self.store[name]
        return atomic_save({"format": "ki_baukasten.adapter/1", "name": name, "cfg": entry["cfg"],
                            "tensors": entry["tensors"]}, path)

    def load(self, name: str, path: str | Path, activate: bool = True) -> None:
        from ..core.safeio import safe_load

        if name in self.store:
            raise AdapterError(f"Adapter '{name}' gibt es schon.")
        blob = safe_load(path, what="Adapter-Datei")
        if not isinstance(blob, dict) or blob.get("format") != "ki_baukasten.adapter/1":
            raise AdapterError("Das ist keine Adapter-Datei des Baukastens.")
        self._stash_active()
        cfg = LoRAConfig.from_dict(blob["cfg"])
        if not self._modules():
            apply_lora(self.model, cfg)
        self.store[name] = {"tensors": blob["tensors"], "cfg": blob["cfg"]}
        if activate:
            self._load_snapshot(blob["tensors"])
            self.active = name
        else:
            self.active = self.active or None

    # ------------------------------------------------------------------ Verschmelzen, Kombinieren
    def merge(self, name: str, quantized: str = "neu_quantisieren") -> int:
        """Adapter ``name`` endgültig in die Basisgewichte einrechnen (danach gibt es keine Adapter mehr)."""
        self.activate(name)
        n = merge_lora(self.model, quantized)
        self.store.clear()
        self.active = None
        return n

    @torch.no_grad()
    def combine(self, names: list[str], weights: list[float] | None, new_name: str, rank: int | None = None,
                activate: bool = True) -> int:
        """Gewichtete Mischung mehrerer Adapter als **neuer** Adapter: je Schicht wird ΣwᵢΔWᵢ gebildet und per SVD auf
        ``rank`` (Standard: größter Rang der Zutaten) gebracht – exakt, wenn der Rang reicht. DoRA/VeRA-Adapter lassen
        sich nicht mischen."""
        if new_name in self.store:
            raise AdapterError(f"Adapter '{new_name}' gibt es schon.")
        weights = list(weights) if weights is not None else [1.0 / len(names)] * len(names)
        if len(weights) != len(names):
            raise AdapterError("Zu jedem Adapter gehört genau ein Gewicht.")
        for n in names:
            if n not in self.store:
                raise AdapterError(f"Adapter '{n}' unbekannt.")
        self._stash_active()
        snaps = [self.store[n]["tensors"] for n in names]
        if any("lora_magnitude" in e or "lora_vera_d" in e for s in snaps for e in s.values()):
            raise AdapterError("DoRA- und VeRA-Adapter lassen sich nicht mischen (nicht linear kombinierbar).")
        out: dict[str, dict[str, torch.Tensor]] = {}
        top = 0
        for layer in snaps[0]:
            delta = None
            for snap, w in zip(snaps, weights):
                e = snap[layer]
                d = float(e["scaling"]) * (e["lora_B"].float() @ e["lora_A"].float()) * w
                delta = d if delta is None else delta + d
            r = rank or max(snap[layer]["lora_A"].shape[0] for snap in snaps)
            U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
            r = min(r, S.numel())
            sq = S[:r].sqrt()
            scaling = float(snaps[0][layer]["scaling"])
            out[layer] = {"lora_B": U[:, :r] * sq / math.sqrt(scaling), "lora_A": sq.unsqueeze(1) * Vh[:r] / math.sqrt(scaling),
                          "scaling": torch.tensor(scaling)}
            top = max(top, r)
        cfg = copy.deepcopy(self.store[names[0]]["cfg"])
        cfg["rank"] = top
        self.store[new_name] = {"tensors": out, "cfg": cfg}
        if activate:
            self._load_snapshot(out)
            self.active = new_name
        return len(out)

    def delta_norm(self, name: str) -> float:
        """Größe der Änderung, die ein Adapter am Modell bewirkt (Frobenius-Norm aller ΔW) – 0 = Basismodell."""
        if name == self.active:
            self._stash_active()
        total = 0.0
        for e in self.store[name]["tensors"].values():
            if "lora_vera_d" in e:
                d = e["lora_vera_b"].float().unsqueeze(1) * (e["lora_B"].float() @ (e["lora_vera_d"].float().unsqueeze(1) * e["lora_A"].float()))
            else:
                d = e["lora_B"].float() @ e["lora_A"].float()
            total += float((float(e["scaling"]) * d).pow(2).sum())
        return math.sqrt(total)


__all__ = ["AdapterManager", "AdapterError"]
