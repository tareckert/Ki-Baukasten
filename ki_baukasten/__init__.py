"""
KI-Baukasten
============

Ein Python-Baukasten, mit dem sich KIs und ganze KI-Systeme **bis ins
kleinste Detail** konfigurieren, kombinieren, trainieren und speichern lassen.

Leitprinzipien
--------------
1. **Jede Einstellung ist erklärt.** Jeder Parameter trägt einen Tooltip
   (Was? Warum/Nutzen? Wofür wichtig? Tipp) – abrufbar per
   ``Project.explain(pfad)``, CLI (``python -m ki_baukasten erklaere …``) oder GUI.
2. **Alles ist änderbar.** Auch experimentelle, exotische oder scheinbar
   unnötige Optionen – Stufen (Basis … Experimentell) dienen nur der Orientierung.
3. **Alles ist kombinierbar.** Komponenten (Aktivierungen, Normen, Attention-
   Kernel, Mixer, FFNs, Modelle, Verluste, Belohnungen …) stecken in Registries
   und sind überall einsetzbar – auch eigene.
4. **Jede Schicht darf anders sein.** Schichtweise Overrides und Tensor-
   Chirurgie bis auf einzelne Ausschnitte von Gewichtstensoren.
5. **Speicher ist planbar.** Präzision, Checkpointing, trainierbares RAM-Streaming,
   Offloading/Swapping, eigene int8/int4/nf4-Quantisierung, LoRA/QLoRA, 8-Bit-AdamW
   und eine Speicherschätzung mit Empfehlungen.
6. **Alles ist durchschaubar.** Komplette Aufbau-Darstellung, Ratgeber mit direkt
   übernehmbaren Vorschlägen, Rückgängig/Wiederholen, Export.
7. **Alles ist schaltbar – und trotzdem übersichtlich.** Drei Ebenen: Ziele (Assistent
   empfiehlt Modelle), Techniken (Katalog mit Häkchen), Einstellungen (An · Aus · Eigen).
8. **Ehrlich gemessen und vertrauenswürdig.** Anforderungs-Katalog mit Perfektions-Check,
   Datenprüfung, Testmenge, Metriken über alle Beispiele, Kalibrierung, Unsicherheit,
   Erklärungen, Fairness, Robustheit, Modellkarte.

Schnellstart
------------
::

    from ki_baukasten import Project
    p = Project.from_preset("tabellen_klassifikation")
    p.set("model.hidden_dims", [256, 256])
    p.train()

Paketübersicht
--------------
``core``        Parameter-/Tooltip-System, Registries, Selektoren
``components``  Aktivierungen, Normen, Init, Attention, Positionen, FFN/MoE, Mixer, Schichten
``models``      MLP, CNN, RNN, Transformer, SSM, Hybrid, AE/VAE, GAN, Diffusion, GNN, RL-Netze,
                freier Graph, Ensemble, Pipeline, Fusion, Mixture-of-Models, Multi-Task
``training``    Trainer, Paradigmen, Optimierer, Zeitpläne, Verluste, Metriken, Callbacks, RL
``memory``      Präzision, Checkpointing, Streaming/Offloading, Quantisierung, LoRA, Speicherschätzung
``tensor``      Tensor- und Modul-Chirurgie, Geltungsbereiche
``compress``    Modelle eindampfen: Pruning, Low-Rank, Sparsity, Quantisierung, Heilen
``analysis``    Aufbau-Darstellung, Ratgeber, Export, Messung, Zielsysteme, Notfall-Ausführung, Ziel-Assistent,
                Datenprüfung, Drift, Kalibrierung/Unsicherheit, Erklärungen, Fairness, Robustheit, Modellkarte
``techniques``  Katalog an/abwählbarer Techniken (Stabilität … Schwarm, Evolution, experimentell)
``workflow``    Ablauf: Suche (Zufall/Gitter/Evolution/PSO/PBT), föderiert, Model Soup, Active Learning
``requirements`` Anforderungs-Katalog und Perfektions-Check
``data``        Datensätze (synthetisch + CSV, Texte, Bilder, Masken, Audio, Anweisungen), Tokenizer
``presets``     Vorlagen je Anwendungsgebiet, Speicherprofile
``project``     ``Project``-Fassade
``ui``          Kommandozeile, grafische Oberfläche, Doku-Export, HTTP-Dienst
"""

from __future__ import annotations

__version__ = "1.10.0"

import importlib
from typing import TYPE_CHECKING, Any

# Der Kern (Konfiguration, Tooltips, Registries, Selektoren) braucht kein PyTorch und wird sofort geladen.
from .core import (BaseConfig, BuildError, ComponentListParam, ComponentParam, ComponentSpec, ConfigError,  # noqa: E402
                   ConfigListParam, FreeConfig, IncompatibleSettingsError, KIBaukastenError, Level, NestedParam, Param,
                   T, Tooltip, TrainingError, all_registries, register, registry, select_indices)

# Alles Weitere wird erst beim ersten Zugriff importiert (``from ki_baukasten import Project`` funktioniert wie
# gewohnt): so starten Konfigurationseditor, CLI-Hilfe und Doku-Erzeugung sofort, und der Kern ist auch ohne
# installiertes PyTorch importierbar.
_LAZY: dict[str, str] = {
    "Project": ".project", "ProjectConfig": ".project",
    "Trainer": ".training", "TrainingConfig": ".training",
    "MemoryConfig": ".memory", "estimate_memory": ".memory",
    "BaseModel": ".models", "ModelConfig": ".models", "build_model": ".models",
    "DOMAINS": ".presets", "MEMORY_PROFILES": ".presets", "apply_memory_profile": ".presets",
    "get_preset": ".presets", "presets_by_domain": ".presets",
    "ModuleRuleConfig": ".tensor", "ModuleSurgeon": ".tensor", "TensorRuleConfig": ".tensor",
    "TensorSurgeon": ".tensor",
}
_SUBMODULES = ("components", "models", "training", "memory", "tensor", "compress", "data", "presets", "analysis",
               "requirements", "techniques", "workflow", "project", "ui", "core")

if TYPE_CHECKING:  # pragma: no cover - nur für Editoren/Typprüfer
    from . import analysis, components, compress, data, memory, models, presets, tensor, training, workflow  # noqa: F401
    from . import requirements, techniques  # noqa: F401
    from .memory import MemoryConfig, estimate_memory  # noqa: F401
    from .models import BaseModel, ModelConfig, build_model  # noqa: F401
    from .presets import DOMAINS, MEMORY_PROFILES, apply_memory_profile, get_preset, presets_by_domain  # noqa: F401
    from .project import Project, ProjectConfig  # noqa: F401
    from .tensor import ModuleRuleConfig, ModuleSurgeon, TensorRuleConfig, TensorSurgeon  # noqa: F401
    from .training import Trainer, TrainingConfig  # noqa: F401


def __getattr__(name: str) -> Any:
    target = _LAZY.get(name)
    if target is not None:
        value = getattr(importlib.import_module(target, __name__), name)
        globals()[name] = value
        return value
    if name in _SUBMODULES:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY) | set(_SUBMODULES))


__all__ = [
    "__version__", "Project", "ProjectConfig", "Trainer", "TrainingConfig", "MemoryConfig", "TensorRuleConfig",
    "TensorSurgeon", "ModuleRuleConfig", "ModuleSurgeon", "BaseModel", "ModelConfig", "build_model", "estimate_memory",
    "BaseConfig", "Param", "NestedParam", "ConfigListParam", "ComponentParam", "ComponentListParam", "ComponentSpec",
    "FreeConfig", "Level", "T", "Tooltip", "registry", "register", "all_registries", "select_indices",
    "get_preset", "presets_by_domain", "apply_memory_profile", "DOMAINS", "MEMORY_PROFILES",
    "KIBaukastenError", "ConfigError", "BuildError", "TrainingError", "IncompatibleSettingsError",
]
