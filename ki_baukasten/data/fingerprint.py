"""
ki_baukasten.data.fingerprint
=============================

**Fingerabdruck von Daten**: ein kurzer, stabiler Hash über Form, Datentyp und Inhalt (in Stichproben) – ohne NumPy.

Wozu: Ein gespeicherter Lauf, ein Experiment oder ein Checkpoint soll sagen können, *mit welchen Daten* er entstanden ist.
Ändert sich später eine Spalte, ein Bild oder die Vorverarbeitung, ändert sich der Fingerabdruck – und Vergleiche
zwischen Läufen mit verschiedenen Daten werden nicht mehr stillschweigend als gleichwertig behandelt.
"""

from __future__ import annotations

import ctypes
import hashlib
from array import array
from typing import Any

import torch


FULL_LIMIT = 1 << 26          # bis 64 MB je Tensor wird der gesamte Inhalt gehasht, darüber Stichprobe + exakte Prüfsumme


def _tensor_digest(h: Any, t: torch.Tensor, sample: int) -> None:
    t = t.detach()
    h.update(f"{tuple(t.shape)}|{t.dtype}|".encode())
    n = t.numel()
    if n == 0:
        return
    c = t.to("cpu").contiguous()
    nbytes = n * c.element_size()
    if nbytes <= FULL_LIMIT:
        h.update(ctypes.string_at(c.data_ptr(), nbytes))                 # exakter Inhalt, unabhängig von Threads/Rechner
        return
    flat = c.reshape(-1)
    pos = torch.linspace(0, n - 1, sample).long()
    h.update(array("d", flat[pos].double().tolist()).tobytes())          # gleichmäßige Stichprobe …
    raw, total = flat.view(torch.uint8), 0
    for i in range(0, raw.numel(), 1 << 24):                             # … plus exakte (ganzzahlige) Prüfsumme über alles
        total += int(raw[i:i + (1 << 24)].to(torch.int64).sum())
    h.update(str(total).encode())


def _walk(h: Any, obj: Any, sample: int, name: str = "") -> None:
    if isinstance(obj, torch.Tensor):
        h.update(f"<{name}>".encode())
        _tensor_digest(h, obj, sample)
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            _walk(h, obj[k], sample, f"{name}.{k}")
    elif isinstance(obj, (list, tuple)):
        h.update(f"<{name}:{len(obj)}>".encode())
        step = max(1, len(obj) // 512)
        for i in range(0, len(obj), step):
            _walk(h, obj[i], sample, f"{name}[{i}]")
    elif obj is None or isinstance(obj, (int, float, str, bool)):
        h.update(f"<{name}={obj!r}>".encode())
    elif hasattr(obj, "__len__") and hasattr(obj, "__getitem__"):
        h.update(f"<{name}:{type(obj).__name__}:{len(obj)}>".encode())
        try:
            for i in range(0, len(obj), max(1, len(obj) // 64)):
                _walk(h, obj[i], sample, f"{name}[{i}]")
        except Exception:  # noqa: BLE001 - nicht indizierbar: Typ und Länge genügen
            pass
    else:
        h.update(f"<{name}:{type(obj).__name__}>".encode())


def data_fingerprint(data: Any, sample: int = 2048) -> str:
    """16-stelliger Fingerabdruck (SHA-256-Anfang) von Tensoren, Wörterbüchern, Listen oder Datensätzen."""
    h = hashlib.sha256()
    _walk(h, data, sample)
    return h.hexdigest()[:16]


__all__ = ["data_fingerprint"]
