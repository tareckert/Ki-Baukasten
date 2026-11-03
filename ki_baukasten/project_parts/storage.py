"""
ki_baukasten.project_parts.storage
==================================

**Speichern** – Speichern, Laden, Export, Modellkarte, Bereitstellung.

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, StorageMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from ..memory import MemoryManager
from ._common import _RESULTS, _numbers

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


class StorageMixin:
    """Speichern: Speichern, Laden, Export, Modellkarte, Bereitstellung (wird in ``Project`` eingemischt)."""

    # ================================================================ Speichern
    def save(self, directory: str | Path | None = None) -> Path:
        """Speichert Konfiguration (projekt.json), Gewichte (modell.pt) und Verlauf (verlauf.json).

        Im verteilten Training rufen alle Prozesse ``save`` auf (FSDP sammelt die Gewichte ein);
        geschrieben wird nur von Prozess 0.
        """
        from ..core.safeio import atomic_save, atomic_write_text
        from ..training.distributed import is_main_process

        d = Path(directory or Path(self.config.output_dir) / self.config.name)
        state = None
        if self.model is not None:
            target = getattr(self.model, "_orig_mod", self.model)
            state = self.trainer.dist.model_state(target) if self.trainer is not None else target.state_dict()
        if not is_main_process():
            return d
        d.mkdir(parents=True, exist_ok=True)
        from ..core.migrations import meta

        self.config.save(d / "projekt.json", only_changed=self.config.deployment.export.compact_config, meta=meta())
        if state is not None:
            atomic_save(state, d / "modell.pt")
        atomic_write_text(d / "verlauf.json", json.dumps(self.history, ensure_ascii=False, indent=1, default=str))
        from ..analysis.modelcard import data_sizes

        results = {k: _numbers(getattr(self, k)) for k in _RESULTS}
        results["daten"] = data_sizes(self) or getattr(self, "_saved_sizes", None) or {}
        if any(results.values()):                    # Test/Basis/Kalibrierung – für Modellkarte nach load()
            atomic_write_text(d / "ergebnisse.json", json.dumps(results, ensure_ascii=False, indent=1))
        from ..analysis.modelcard import environment_info
        from ..data.artifacts import export_artifacts

        try:
            artifacts = export_artifacts(self._info())
        except Exception:  # noqa: BLE001 - ohne ladbare Daten gibt es eben keine Vorverarbeitung
            artifacts = {}
        if artifacts:
            atomic_write_text(d / "vorverarbeitung.json", json.dumps(artifacts, ensure_ascii=False, default=str))
        if self.config.deployment.model_card:
            atomic_write_text(d / "umgebung.json", json.dumps(environment_info(), ensure_ascii=False, indent=1))
            atomic_write_text(d / "MODELLKARTE.md", self.model_card())
        return d

    @classmethod
    def load(cls, directory: str | Path, mmap: bool = False) -> "Project":
        """Lädt ein mit ``save`` gespeichertes Projekt (inkl. Gewichten).

        Args:
            mmap: Gewichte per Memory-Map einbinden statt zu kopieren – das Betriebssystem lädt nur, was
                  gebraucht wird (für Modelle nahe an der RAM-Grenze; Inferenz).
        """
        d = Path(directory)
        p = cls.from_file(d / "projekt.json")
        fit, p.config.auto_fit_dims = p.config.auto_fit_dims, False   # gespeicherte Werte sind bereits angepasst
        try:
            model = p.build()
        finally:
            p.config.auto_fit_dims = fit           # Konfiguration bleibt exakt wie gespeichert (gleiche Prüfsumme)
        weights = d / "modell.pt"
        if weights.exists():
            state = torch.load(weights, map_location="cpu", weights_only=True, mmap=mmap)
            if any(k.endswith(".qweight") or ".lora_" in k for k in state):
                # Quantisierte/LoRA-Modelle: gleiche Struktur herstellen, dann laden.
                MemoryManager(p.config.memory).apply_structure(model, training=False)
            model.load_state_dict(state, assign=mmap)
            if p.config.memory.param_dtype != "float32":  # z. B. nach Kompressions-Schritt 'dtype'
                from ..memory.manager import DTYPES
                model.to(DTYPES[p.config.memory.param_dtype])
        if (d / "verlauf.json").exists():
            p.history = json.loads((d / "verlauf.json").read_text(encoding="utf-8"))
        if (d / "ergebnisse.json").exists():
            for key, value in json.loads((d / "ergebnisse.json").read_text(encoding="utf-8")).items():
                if key in _RESULTS and value:
                    setattr(p, key, value)
                elif key == "daten":
                    p._saved_sizes = value
        if (d / "vorverarbeitung.json").exists():
            from ..data.artifacts import import_artifacts

            p._artifacts = import_artifacts(json.loads((d / "vorverarbeitung.json").read_text(encoding="utf-8")))
        return p

    def __repr__(self) -> str:
        return f"<Project {self.config.name!r}: model={self.config.model.name}, data={self.config.data.name}, " \
               f"paradigm={self.config.training.paradigm.name}>"
