"""
ki_baukasten.data.tensors
=========================

**Daten direkt aus dem Speicher** – Tensoren (oder NumPy-Arrays, Listen) übergeben, Größen automatisch ableiten.

Statt einen eigenen Datensatz zu registrieren oder ``.pt``-Dateien zu schreiben::

    p = Project.from_tensors(x, y)                       # Vorlage passend zu den Formen, Größen aus den Daten
    p = Project.from_tensors(x, y, task="regression", preset="tabellen_regression")
    p.use_data(x_neu, y_neu)                             # Daten eines vorhandenen Projekts tauschen
    p.train(train_data={"inputs": x, "targets": y})      # passt jetzt ebenfalls input_dim/output_dim … an

Aus den Formen abgeleitet (:func:`infer_info`)
----------------------------------------------
========================================  ==================================================================
Eingaben                                  Datenart · Infos
========================================  ==================================================================
Kommazahlen ``[N, F]``                    tabelle · ``input_dim = F``
Kommazahlen ``[N, T, F]``                 zeitreihe · ``input_dim = F``, ``seq_len = T``
Kommazahlen ``[N, C, H, W]``              bilder · ``in_channels = C``, ``input_size = [H, W]``
Ganzzahlen ``[N, T]``                     tokens · ``vocab_size = max + 1``, ``seq_len = T``
========================================  ==================================================================

Ziele: Ganzzahlen ``[N]`` → Klassifikation (``output_dim`` = Klassenzahl), Kommazahlen ``[N]``/``[N, K]`` →
Regression (``output_dim`` = K; nur 0/1 bei K > 1 → multilabel), Ganzzahlen ``[N, H, W]`` zu Bildern →
Segmentierung, keine Ziele bei Token-Daten → Sprachmodell. ``task`` überschreibt die Erkennung.

Die Tensoren werden **nicht** in der Konfiguration gespeichert (``data.name = 'tensors'`` merkt sich nur Art, Aufgabe
und Formen). Nach ``Project.load`` müssen sie neu übergeben werden – die Meldung sagt das.
"""

from __future__ import annotations

import uuid
import weakref
from typing import Any

import torch

from ..core import BaseConfig, ConfigError, Level, Param, T
from .types import DatasetBundle

#: Daten der Projekte im Speicher (schwach referenziert: verschwindet mit dem letzten Projekt, das sie nutzt).
_STORE: "weakref.WeakValueDictionary[str, DatasetBundle]" = weakref.WeakValueDictionary()

TASKS = {"auto": "aus den Formen erkennen", "classification": "Klassifikation", "regression": "Regression",
         "multilabel": "mehrere Ja/Nein-Ziele", "segmentation": "Klasse je Pixel",
         "language_model": "Sprachmodell (nächstes Token)", "custom": "eigene Struktur (keine Annahmen)"}
KINDS = {"auto": "aus den Formen erkennen", "tabelle": "Zahlenmerkmale [N, F]", "zeitreihe": "Folgen [N, T, F]",
         "bilder": "Bilder [N, C, H, W]", "tokens": "Token-IDs [N, T]", "custom": "unbekannt"}


def as_tensor(value: Any) -> Any:
    """NumPy-Array/Liste → Tensor (Ganzzahlen bleiben ganzzahlig, Kommazahlen werden float32); Tensoren unverändert."""
    if value is None or isinstance(value, torch.Tensor):
        return value
    if isinstance(value, dict):
        return {k: as_tensor(v) for k, v in value.items()}
    if hasattr(value, "to_numpy"):                         # pandas DataFrame/Series ohne pandas-Abhängigkeit
        value = value.to_numpy()
    t = torch.as_tensor(value)
    if t.is_floating_point():
        t = t.float()
    elif t.dtype in (torch.int32, torch.int16, torch.int8, torch.uint8):
        t = t.long()
    return t


def infer_info(inputs: Any, targets: Any = None, task: str = "auto") -> dict[str, Any]:
    """Datenart, Aufgabe und Modellgrößen aus den Formen (siehe Modul-Doku)."""
    x, y = as_tensor(inputs), as_tensor(targets)
    info: dict[str, Any] = {}
    if not isinstance(x, torch.Tensor):
        info.update({"kind": "custom", "task": "custom" if task == "auto" else task})
        return info
    if x.is_floating_point():
        if x.dim() == 2:
            info.update(kind="tabelle", input_dim=int(x.shape[1]))
        elif x.dim() == 3:
            info.update(kind="zeitreihe", input_dim=int(x.shape[2]), seq_len=int(x.shape[1]))
        elif x.dim() == 4:
            info.update(kind="bilder", in_channels=int(x.shape[1]), input_size=[int(x.shape[2]), int(x.shape[3])])
        else:
            info.update(kind="custom")
    elif x.dim() == 2:
        info.update(kind="tokens", vocab_size=int(x.max().item()) + 1 if x.numel() else 1, seq_len=int(x.shape[1]))
    else:
        info.update(kind="custom")
    detected = "custom"
    if y is None:
        detected = "language_model" if info["kind"] == "tokens" else "custom"
    elif isinstance(y, torch.Tensor):
        if info["kind"] == "bilder" and not y.is_floating_point() and y.dim() == 3:
            detected = "segmentation"
            info["output_dim"] = int(y.max().item()) + 1
        elif not y.is_floating_point() and y.dim() == 1:
            detected = "classification"
            info["output_dim"] = max(2, int(y.max().item()) + 1) if y.numel() else 2
        elif y.is_floating_point() and (y.dim() == 1 or (y.dim() == 2 and y.shape[1] == 1)):
            detected = "regression"
            info["output_dim"] = 1
        elif y.dim() == 2:
            binary = bool(((y == 0) | (y == 1)).all()) if y.numel() else False
            detected = "multilabel" if binary and y.shape[1] > 1 else "regression"
            info["output_dim"] = int(y.shape[1])
    info["task"] = detected if task == "auto" else task
    if task == "classification" and isinstance(y, torch.Tensor) and "output_dim" not in info:
        info["output_dim"] = int(y.max().item()) + 1
    return info


def _rows(value: Any) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.shape[0])
    if isinstance(value, dict):
        for v in value.values():
            n = _rows(v)
            if n:
                return n
    return 0


def _take(value: Any, idx: torch.Tensor) -> Any:
    if isinstance(value, torch.Tensor):
        return value[idx]
    if isinstance(value, dict):
        return {k: _take(v, idx) for k, v in value.items()}
    return value


def make_bundle(inputs: Any, targets: Any = None, *, val: Any = None, test: Any = None, task: str = "auto",
                val_split: float = 0.2, seed: int = 0) -> DatasetBundle:
    """``DatasetBundle`` aus Tensoren: Validierungsteil abtrennen (falls ``val`` fehlt), Infos ableiten."""
    x, y = as_tensor(inputs), as_tensor(targets)
    n = _rows(x)
    if n == 0:
        raise ConfigError("Keine Daten: die Eingaben sind leer oder keine Tensoren/Arrays.", "data", "KB-006")
    if y is not None and _rows(y) != n:
        raise ConfigError(f"Eingaben ({n} Zeilen) und Ziele ({_rows(y)} Zeilen) sind verschieden lang.", "data", "KB-007")
    train = {"inputs": x} if y is None else {"inputs": x, "targets": y}
    info = infer_info(x, y, task)
    if val is None and val_split and n >= 10:
        g = torch.Generator().manual_seed(int(seed))
        perm = torch.randperm(n, generator=g)
        n_val = max(1, int(round(n * float(val_split))))
        val = _take(train, perm[:n_val])
        train = _take(train, perm[n_val:])
    elif isinstance(val, (tuple, list)) and len(val) == 2:
        val = {"inputs": as_tensor(val[0]), "targets": as_tensor(val[1])}
    elif val is not None and not isinstance(val, dict):
        val = {"inputs": as_tensor(val)}
    if isinstance(test, (tuple, list)) and len(test) == 2:
        test = {"inputs": as_tensor(test[0]), "targets": as_tensor(test[1])}
    shapes = {k: f"{list(v.shape)} {str(v.dtype).replace('torch.', '')}" for k, v in train.items()
              if isinstance(v, torch.Tensor)}
    info["shapes"] = shapes
    if info.get("task") == "language_model":
        info.pop("output_dim", None)
    return DatasetBundle(train, val, info=info, test=test)


def remember(bundle: DatasetBundle) -> str:
    """Bündel im Speicher ablegen → Schlüssel für ``data.key``."""
    key = uuid.uuid4().hex[:12]
    _STORE[key] = bundle
    return key


class TensorsDataConfig(BaseConfig):
    __title__ = "Daten aus dem Speicher (Tensoren)"
    __tooltip__ = T(
        "Direkt übergebene Tensoren/Arrays (Project.from_tensors, projekt.use_data).",
        "Kein eigener Datensatz und keine Dateien nötig; Größen werden aus den Formen abgeleitet.",
        "Automatische Systeme, Notebooks, Daten aus anderen Programmen.")
    kind = Param("auto", choices=KINDS, tooltip=T(
        "Erkannte Datenart (wird beim Übergeben gesetzt).", "Grundlage der Vorab-Prüfung (core.rules).", "auto."))
    task = Param("auto", choices=TASKS, tooltip=T(
        "Aufgabe (erkannt oder vorgegeben).", "Bestimmt Ausgabegröße und passende Vorlage.", "auto."))
    shapes = Param({}, tooltip=T(
        "Formen und Datentypen der übergebenen Daten (nur zur Information, z. B. in gespeicherten Projekten).",
        "Nachvollziehbar, womit trainiert wurde – die Daten selbst werden nicht gespeichert.", "–"), level=Level.ADVANCED)
    key = Param(None, type=str, nullable=True, tooltip=T(
        "Schlüssel der Daten im Speicher dieses Prozesses (intern).", "Verbindet Konfiguration und Tensoren.", "–"),
        level=Level.EXPERT)


def _tensors(a: TensorsDataConfig) -> DatasetBundle:
    bundle = _STORE.get(a.key) if a.key else None
    if bundle is None:
        raise ConfigError("Die Daten wurden direkt aus dem Speicher übergeben und sind nicht mitgespeichert – "
                          "bitte erneut übergeben: projekt.use_data(eingaben, ziele).", "data", "KB-008")
    return bundle


def register() -> None:
    from .datasets import DATASETS

    if "tensors" not in DATASETS:
        DATASETS.register("tensors", _tensors, config=TensorsDataConfig, aliases=("speicher", "tensoren"),
                          tags=("eigene",), tooltip=T(
                              "Tensoren/Arrays direkt aus dem Speicher (Project.from_tensors, use_data).",
                              "Keine Dateien, kein eigener Datensatz; Größen aus den Formen.",
                              "Automatische Systeme, Notebooks."))


#: Vorlage je (Datenart, Aufgabe) für ``Project.from_tensors`` ohne ``preset``.
PRESET_FOR = {
    ("tabelle", "classification"): "tabellen_klassifikation", ("tabelle", "regression"): "tabellen_regression",
    ("tabelle", "multilabel"): "tabellen_klassifikation", ("zeitreihe", "regression"): "zeitreihen_transformer",
    ("zeitreihe", "classification"): "zeitreihen_transformer", ("bilder", "classification"): "bildklassifikation_cnn",
    ("bilder", "segmentation"): "segmentierung_unet", ("tokens", "classification"): "text_klassifikation",
    ("tokens", "language_model"): "sprachmodell_mini",
}


def preset_for(info: dict[str, Any]) -> str:
    key = (info.get("kind"), info.get("task"))
    if key not in PRESET_FOR:
        raise ConfigError(f"Keine passende Vorlage für Datenart '{key[0]}' mit Aufgabe '{key[1]}' – bitte preset=… "
                          "angeben.", "data", "KB-008")
    return PRESET_FOR[key]


__all__ = ["KINDS", "PRESET_FOR", "TASKS", "TensorsDataConfig", "as_tensor", "infer_info", "make_bundle",
           "preset_for", "register", "remember"]
