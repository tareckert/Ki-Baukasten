"""
ki_baukasten.project_parts.usage
================================

**Benutzen** – Vorhersagen, Generieren, Fragen beantworten.

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, UsageMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from ..core import ConfigError
from ..memory import MemoryManager
from ..training.data_utils import to_device
from ..training.paradigms import call_model

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


def _param_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


class UsageMixin:
    """Benutzen: Vorhersagen, Generieren, Fragen beantworten (wird in ``Project`` eingemischt)."""

    # ================================================================ Benutzen
    def _ensure_model(self) -> nn.Module:
        if self.model is None:
            self.build()
        return self.model

    def _device(self) -> torch.device:
        model = self._ensure_model()
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    @torch.no_grad()
    def predict(self, inputs: Any, chunk_size: int | None = None, **kwargs: Any) -> Any:
        """Vorhersage im Eval-Modus (mit gemischter Präzision, falls konfiguriert).

        Args:
            chunk_size: Eingaben stückweise verarbeiten (je so viele Beispiele) – spart Aktivierungsspeicher.
                        Bei ``memory.oom_strategy = "batch_teilen"`` wird bei Speichermangel automatisch
                        weiter geteilt.
        """
        from ..inference.runtime import execution_precision, execution_threads
        from ..memory.execution import run_chunked

        model = self._ensure_model()
        was = model.training
        model.eval()
        mem = self.trainer.mem if self.trainer is not None else MemoryManager(self.config.memory)
        runtime = self._runtime()
        exec_model = runtime.base_model(self, model)      # execution.device: Kopie auf dem Zielgerät
        exec_model.eval()
        device = _param_device(exec_model)
        mc = self.config.memory

        def run(part: Any) -> Any:
            part = to_device(part, device)
            if mc.param_dtype != "float32":
                from torch.utils._pytree import tree_map

                from ..memory.manager import DTYPES
                part = tree_map(lambda t: t.to(DTYPES[mc.param_dtype]) if isinstance(t, torch.Tensor)
                                and t.is_floating_point() else t, part)
            with mem.autocast(), execution_precision(self, device):
                return runtime.call(self, exec_model, lambda m: (lambda p: call_model(m, p, **kwargs)), part)

        try:
            with execution_threads(self):
                out, _ = run_chunked(run, inputs, chunk_size or self.config.execution.batch_size,
                                     on_oom=mc.oom_strategy == "batch_teilen", max_splits=mc.oom_max_splits)
        finally:
            model.train(was)
        return out

    def _runtime(self) -> Any:
        """Vorbereitete Umsetzung (``execution``) – einmal je Projekt, baut bei geänderten Gewichten neu."""
        from ..inference.runtime import ExecutionRuntime

        if self._execution is None:
            self._execution = ExecutionRuntime()
        return self._execution

    def generate(self, prompt: str | torch.Tensor, **generation: Any) -> Any:
        """Text-/Token-Generierung (Sprachmodelle). Mit Zeichen-Tokenizer des Datensatzes auch für Text."""
        model = self._ensure_model()
        info = self._info()
        tok = info.get("tokenizer")
        generation = self._generation_args(model, info, generation)
        if isinstance(prompt, str):
            if tok is None:
                raise ConfigError("Für Text-Prompts wird ein Tokenizer im Datensatz benötigt (z. B. Datensatz 'text').")
            ids = torch.tensor([tok.encode(prompt) or [1]], device=self._device())
            out = model.generate(ids, **generation)
            return tok.decode(out[0].tolist())
        return model.generate(prompt.to(self._device()), **generation)

    def _generation_args(self, model: nn.Module, info: dict, overrides: dict) -> dict:
        """``project.generation`` als Standard, Aufruf-Argumente haben Vorrang; Ende-Token aus den Daten."""
        import inspect

        if "generation" not in inspect.signature(model.generate).parameters:
            return overrides
        g = self.config.generation
        if g.eos_token_id is None and info.get("eos_token_id") is not None and "eos_token_id" not in overrides:
            overrides = {**overrides, "eos_token_id": info["eos_token_id"]}
        return {"generation": g, **overrides}

    def ask(self, question: str, **generation: Any) -> str:
        """Frage an ein Instruction-Modell (Datensatz ``instructions``): gleiche Vorlage wie im Training, Antwort
        bis zum Ende-Zeichen. Standard: gierige Auswahl (``temperature=0``)."""
        info = self._info()
        template, tok = info.get("prompt_template"), info.get("tokenizer")
        if template is None or tok is None:
            raise ConfigError("ask() braucht einen Datensatz mit Vorlage (data = 'instructions').")
        prompt = template.format(prompt=question)
        generation.setdefault("temperature", 0.0)
        n = len(tok.encode(prompt))
        model = self._ensure_model()
        generation = self._generation_args(model, info, generation)
        ids = torch.tensor([tok.encode(prompt)], device=self._device())
        out = model.generate(ids, **generation)[0, n:].tolist()
        text = tok.decode(out)
        return text.split(info.get("eos_text", "\x00"), 1)[0].strip()

    def benchmark_inference(self, prompt_len: int = 32, new_tokens: int = 32, batch: int = 1, runs: int = 3,
                            draft: Any = None) -> Any:
        """Misst die Textgenerierung: Zeit bis zum ersten Token und Tokens pro Sekunde – ohne/mit Cache, mit
        Prompt-Lookup und (bei ``draft`` = kleines Modell/Projekt) mit Entwurfsmodell."""
        from ..inference.bench import benchmark_generation

        model = self._ensure_model()
        if hasattr(draft, "_ensure_model"):
            draft = draft._ensure_model()
        return benchmark_generation(model, prompt_len, new_tokens, batch, runs, draft)

    def engine(self, max_queue: int = 16, prefix_cache_mb: int = 128, draft: Any = None, speculative_k: int = 4) -> Any:
        """Inferenz-Engine für dieses Sprachmodell: Warteschlange, Streaming, Abbruch, Präfix-Cache und optional
        spekulatives Dekodieren (siehe ``ki_baukasten.inference``)."""
        from ..inference import InferenceEngine, PrefixCache

        model = self._ensure_model()
        if hasattr(draft, "_ensure_model"):
            draft = draft._ensure_model()
        cache = PrefixCache(prefix_cache_mb * 2 ** 20) if model.supports_cache() else None
        return InferenceEngine(model, max_queue, cache, draft, speculative_k)

    def sample(self, n: int = 16, **kwargs: Any) -> torch.Tensor:
        """Neue Daten erzeugen (GAN, Diffusion, VAE/VQ-VAE)."""
        model = self._ensure_model()
        if hasattr(model, "sample"):          # Diffusion, Autoencoder (VAE/VQ)
            return model.sample(n, **kwargs)
        if hasattr(model, "sample_noise"):    # GAN
            return model.generate(n, **kwargs)
        raise ConfigError(f"{type(model).__name__} kann keine Samples erzeugen (für Text: generate).")

    def anomaly_report(self) -> dict[str, float]:
        """Für Autoencoder + Datensatz 'anomaly': Trennschärfe des Rekonstruktionsfehlers (AUROC)."""
        model = self._ensure_model()
        bundle = self.data()
        if bundle.val is None or not hasattr(model, "anomaly_score"):
            raise ConfigError("anomaly_report braucht einen Autoencoder und den Datensatz 'anomaly'.")
        x, y = bundle.val["inputs"].to(self._device()), bundle.val["targets"]
        scores = model.anomaly_score(x).cpu()
        pos, neg = scores[y == 1], scores[y == 0]
        auroc = float((pos.unsqueeze(1) > neg.unsqueeze(0)).float().mean())
        return {"auroc": auroc, "score_normal": float(neg.mean()), "score_anomalie": float(pos.mean())}
