"""
ki_baukasten.data.specaugment
=============================

**SpecAugment** (Park et al. 2019): zufällige Frequenzbänder und Zeitabschnitte eines Spektrogramms auf 0 setzen. Das
Modell lernt, mit fehlenden Frequenzen und Aussetzern umzugehen – die Standard-Augmentierung für Audio.

Erwartet Spektrogramme ``[Batch, (Kanal,) Frequenz, Zeit]`` (die letzten beiden Achsen sind Frequenz und Zeit).
"""

from __future__ import annotations

import torch


def _band_mask(batch: int, size: int, count: int, width: int, device: torch.device, generator: torch.Generator | None) -> torch.Tensor:
    """``[Batch, size]``: ``True`` dort, wo mindestens eine von ``count`` zufälligen Bändern (Breite 0…width) liegt."""
    mask = torch.zeros(batch, size, dtype=torch.bool, device=device)
    pos = torch.arange(size, device=device).unsqueeze(0)
    for _ in range(count):
        w = torch.randint(0, width + 1, (batch,), generator=generator, device=device)
        start = (torch.rand(batch, generator=generator, device=device) * (size - w).clamp_min(1)).long()
        mask |= (pos >= start.unsqueeze(1)) & (pos < (start + w).unsqueeze(1))
    return mask


def spec_augment(x: torch.Tensor, freq_masks: int = 2, freq_width: int = 8, time_masks: int = 2, time_width: int = 20,
                 generator: torch.Generator | None = None) -> torch.Tensor:
    """Kopie von ``x`` mit maskierten Frequenzbändern/Zeitabschnitten (je Beispiel andere Positionen)."""
    if x.dim() < 3:
        raise ValueError("spec_augment erwartet mindestens [Batch, Frequenz, Zeit].")
    out = x.clone()
    batch, freq, time = x.shape[0], x.shape[-2], x.shape[-1]
    lead = [1] * (x.dim() - 3)
    if freq_masks:
        m = _band_mask(batch, freq, freq_masks, min(freq_width, freq), x.device, generator)
        out = out.masked_fill(m.view(batch, *lead, freq, 1), 0.0)
    if time_masks:
        m = _band_mask(batch, time, time_masks, min(time_width, time), x.device, generator)
        out = out.masked_fill(m.view(batch, *lead, 1, time), 0.0)
    return out


__all__ = ["spec_augment"]
