"""Gemeinsame Hilfen der Datenanalyse (Datenprüfung und Drift) – damit sich beide Module nicht gegenseitig importieren."""

from __future__ import annotations

from typing import Any

import torch


def _tensors(data: Any) -> tuple[Any, Any, Any]:
    """(inputs, targets, rest) aus dict/Tupel/Dataset – oder (None, None, data), wenn nicht greifbar."""
    from ..training.data_utils import DictDataset

    if isinstance(data, DictDataset):
        data = data.data
    if isinstance(data, torch.utils.data.Subset):
        x, y, _ = _tensors(data.dataset)
        idx = torch.tensor(list(data.indices), dtype=torch.long)
        pick = (lambda t: t[idx] if isinstance(t, torch.Tensor) else None)
        return pick(x), pick(y), data
    if isinstance(data, dict):
        return data.get("inputs"), data.get("targets"), data
    if isinstance(data, (tuple, list)) and len(data) == 2 and all(isinstance(t, torch.Tensor) for t in data):
        return data[0], data[1], data
    if isinstance(data, torch.Tensor):
        return data, None, data
    return None, None, data
