"""Gemeinsame Hilfen der Project-Teilmodule (Konstanten und kleine Funktionen)."""

from __future__ import annotations

from typing import Any

import torch

#: Bereiche, deren Änderung ein trainiertes Modell nicht ungültig macht.
_RESULTS = ("last_test", "last_baseline", "last_calibration")   # mit save() gespeicherte Ergebnisse


def _numbers(d: Any) -> dict[str, Any]:
    """Nur Zahlen/Texte eines Ergebnis-dicts (JSON-tauglich)."""
    if not isinstance(d, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor) and v.numel() == 1:
            v = v.item()
        if isinstance(v, (int, float, str, bool)) and not (isinstance(v, float) and v != v):
            out[str(k)] = v
    return out


_STRUCTURE_MEMORY = ("param_dtype", "quantization", "quant_bits", "quant_group_size", "quant_skip", "quant_only",
                     "quant_compute_dtype", "quant_targets", "lora")
_KEEP_MODEL = {"inference", "generation", "deployment", "goals", "workflow", "compression", "runtime", "name", "description",
               "domain", "output_dir", "evaluation", "execution"}


def _changed_tops(a: dict, b: dict) -> list[str]:
    return [k for k in set(a) | set(b) if a.get(k) != b.get(k)]


# (Info-Schlüssel des Datensatzes, Modellparameter, Modus)
_FIT_RULES: list[tuple[str, str, str]] = [
    ("input_dim", "input_dim", "set"), ("output_dim", "output_dim", "set"), ("vocab_size", "vocab_size", "set"),
    ("in_channels", "in_channels", "set"), ("in_channels", "image_channels", "set"),
    ("input_size", "input_size", "set"), ("input_size", "image_size", "set"), ("data_dim", "data_dim", "set"),
    ("seq_len", "max_seq_len", "max"),
]


def _has_onnx() -> bool:
    try:
        import onnx  # noqa: F401
        return True
    except ImportError:
        return False
