"""
ki_baukasten.project_parts.analysis
===================================

**Analyse** – Aufbau, Speicher, Ratgeber, Kompatibilität, Probelauf.

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, AnalysisMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..memory import MemoryManager, estimate_memory

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


class AnalysisMixin:
    """Analyse: Aufbau, Speicher, Ratgeber, Kompatibilität, Probelauf (wird in ``Project`` eingemischt)."""

    # ================================================================ Analyse
    def summary(self, max_depth: int = 2) -> str:
        """Kurzübersicht des gebauten Modells (Schichten bis ``max_depth``, Parameter, aktive Regeln)."""
        model = self._ensure_model()
        parts = [model.summary(max_depth) if hasattr(model, "summary") else str(model)]
        if self.surgeon is not None:
            parts.append(self.surgeon.report())
        return "\n\n".join(parts)

    def architecture(self, fmt: str = "text", max_depth: int = 3, path: str | Path | None = None) -> str:
        """Komplette Aufbau-Darstellung (``text`` | ``markdown`` | ``mermaid`` | ``json``), optional als Datei."""
        from ..analysis import architecture_report

        model = self._ensure_model()
        example = None
        try:
            bundle = self.data()
            if isinstance(bundle.train, dict) and "inputs" in bundle.train:
                example = bundle.train["inputs"][:1]
        except Exception:  # noqa: BLE001 - ohne Daten: Beispiel-Eingabe des Modells
            example = None
        text = architecture_report(model, fmt, max_depth, example)
        if path is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text, encoding="utf-8")
        return text

    def advise(self, batch_size: int | None = None) -> list:
        """Optimierungs- und Speichervorschläge (``analysis.advisor``), sortiert nach Wichtigkeit."""
        from ..analysis import advise

        return advise(self, batch_size)

    def apply_advice(self, keys: list[str] | str | None = None, category: str | None = None) -> list:
        """Wendet Vorschläge an (nach Kennung(en) und/oder Kategorie). Rückgängig mit ``undo()``."""
        from ..analysis import apply_advice

        tips = self.advise()
        if isinstance(keys, str):
            keys = [keys]
        self._snapshot()
        chosen = apply_advice(self, tips, keys, category)
        # apply_advice ruft update() pro Vorschlag auf – im Verlauf soll das EIN Schritt sein.
        if chosen:
            del self._undo[len(self._undo) - len(chosen):]
        else:
            self._undo.pop()
        return chosen

    def export(self, path: str | Path, fmt: str = "export", merge_lora: bool | str | None = None,
               **settings: Any) -> Path:
        """Modell **schlank** exportieren: ``export`` (torch.export), ``torchscript``, ``onnx`` oder ``state_dict``.

        Auf einer Kopie werden Trainings-Hüllen entfernt, EMA-Gewichte übernommen, LoRA eingerechnet, BatchNorm
        gefaltet und ungenutzte Gewichte entfernt – jeder Schritt geprüft und einzeln schaltbar
        (``deployment.export`` bzw. ``**settings``, z. B. ``dtype="float16"``). Bericht: ``project.last_export``.
        """
        from ..analysis.export import export_model

        model = self._ensure_model()
        cfg = self.config.deployment.export.copy()
        if merge_lora is not None:
            cfg.merge_lora = merge_lora if isinstance(merge_lora, str) else ("auto" if merge_lora else "nein")
        cfg.update(settings)
        example = self._example_input()
        ema_state = None
        trainer = self.trainer
        if trainer is not None and trainer.ema is not None and not trainer.cfg.ema.apply_at_end:
            ema_state = {k.replace("_orig_mod.", "").removeprefix("module."): v for k, v in trainer.ema.shadow.items()}
        offloader = trainer.mem.offloader if trainer is not None else None
        path, report = export_model(model, path, fmt, example, cfg=cfg, ema_state=ema_state, offloader=offloader,
                                    return_report=True)
        self.last_export = report
        if self._verbose():
            print(report)
        return path

    def hardware_report(self) -> str:
        """Erkanntes Rechengerät und die automatisch gewählten Einstellungen (Präzision, TF32, cuDNN, Layout …)."""
        from ..memory.hardware import detect, report_text, resolve
        from ..memory.manager import resolve_device

        device = resolve_device(self.config.memory.device)
        model = self.model if self.model is not None else None
        return report_text(detect(device), resolve(self.config.memory, device, model))

    def check(self, apply: bool = False) -> list:
        """**Vorab-Prüfung ohne Bauen**: deklarierte Unverträglichkeiten (``core.rules``, Codes KB-2xx/KB-3xx) und
        Widersprüche innerhalb der Bausteine (KB-010) – je Befund Code, betroffene Einstellung, Meldung und Abhilfe.

        ``apply=True`` übernimmt eindeutige Korrekturen (``auto_fix``) und prüft erneut. ``train()`` bricht bei
        Fehlern schon vor dem Bauen mit ``IncompatibleSettingsError`` ab."""
        def collect() -> list:
            return self.config.check_compat(has_data=self._bundle is not None)

        issues = collect()
        if apply:
            changes = {k: v for i in issues if i.auto_fix for k, v in i.auto_fix.items()}
            if changes:
                self.update(changes)
                for path, value in changes.items():
                    self._note(f"Prüfung: {path} = {value!r} (Korrektur übernommen)")
                issues = collect()
        return issues

    def rules(self) -> list:
        """Alle vorab beschriebenen Unverträglichkeiten (Code, Titel, Einstellungen, Begründung, Abhilfe)."""
        from ..core.rules import rules_catalog

        return rules_catalog()

    def compat(self, apply: bool = False) -> list:
        """Prüft die Einstellungen gegen die echte Hardware (emuliert? wirkungslos? widersprüchlich?).

        ``apply=True`` übernimmt die eindeutigen Korrekturen und prüft erneut."""
        from ..analysis.compat import apply_fixes, check_compat

        n = sum(q.numel() for q in self.model.parameters()) if self.model is not None else None
        issues = check_compat(self.config, n_params=n)
        if apply and issues:
            for line in apply_fixes(self, issues):
                self._note(f"Kompatibilität: {line}")
            issues = check_compat(self.config, n_params=n)
        return issues

    def resource_plan(self, budget_gb: float | None = None, quantization: str | None = None, cache: Any = None) -> Any:
        """Ressourcenplan für den Betrieb: Gewichte, Cache je Token, empfohlener Kontext/Batch, Varianten (int8/int4)."""
        from ..memory.resources import plan_inference

        return plan_inference(self._ensure_model(), budget_gb=budget_gb, quantization=quantization, cache=cache)

    def precision_recipe(self, name: str | None = None, strict: bool | None = None) -> list[str]:
        """Wendet ein Präzisionsrezept an (``None`` = das für diese Hardware empfohlene; siehe ``memory.precision``)."""
        from ..memory.precision import apply_recipe, recommend_recipe

        return apply_recipe(self, name or recommend_recipe(), strict=strict)

    def engaged_report(self) -> str:
        """Soll/Ist: was ist tatsächlich aktiv (Präzision, TF32, Threads, fusionierter Optimierer, compile, LoRA …)?"""
        from ..memory.precision import engaged_report, format_engaged

        mem = self.trainer.mem if self.trainer is not None else MemoryManager(self.config.memory)
        opt = getattr(self.trainer, "optimizer", None) if self.trainer is not None else None
        return format_engaged(engaged_report(mem, self.model, opt))

    def memory_report(self, batch_size: int | None = None) -> Any:
        """Speicherschätzung für Training mit dieser Konfiguration (Gewichte, Gradienten, Optimierer, Aktivierungen)."""
        model = self._ensure_model()
        t = self.config.training
        example = None
        try:
            bundle = self.data()
            if isinstance(bundle.train, dict) and "inputs" in bundle.train and t.paradigm.name in ("supervised", "causal_lm"):
                example = bundle.train["inputs"][:2]
        except Exception:
            example = None
        return estimate_memory(model, t.optimizer.name, batch_size or t.batch_size, self.config.memory,
                               ema=t.ema.enabled, example=example)
