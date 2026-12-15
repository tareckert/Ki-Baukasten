"""
ki_baukasten.inference.runtime
==============================

**Umsetzung** (``project.execution``) – *wie* das Modell bei Vorhersagen ausgeführt wird. Gilt für
``predict``, ``predict_proba``, ``predict_labels``, ``predict_with_uncertainty`` und die Bewertung
``assess(reports=["latenz"])``::

    projekt.set("execution.backend", "kompiliert")         # torch.compile
    projekt.set("execution.backend", "exportiert")         # torch.export-Programm (wie im Einsatz)
    projekt.set("execution.backend", "quantisiert")        # Gewichte int8/int4/nf4 (Kopie des Modells)
    projekt.set("execution.precision", "bfloat16")         # Autocast beim Vorhersagen
    projekt.set("execution.threads", 2)                    # CPU-Threads während der Vorhersage

==================  =================================================================================
Ausführung          Wirkung
==================  =================================================================================
``eager``           PyTorch direkt (Standard; alles möglich, auch MC-Dropout)
``kompiliert``      ``torch.compile`` – nach dem ersten Aufruf meist schneller
``exportiert``      ``torch.export``-Programm mit dynamischer Batchgröße – genau der Graph, der exportiert würde
``torchscript``     TorchScript (trace) – prüft, ob das Modell so lauffähig ist
``quantisiert``     Kopie mit quantisierten linearen Schichten (``memory.quant``) – kleiner, auf der CPU oft schneller
==================  =================================================================================

Die vorbereitete Form wird zwischengespeichert und neu gebaut, sobald sich Modell oder Gewichte ändern (z. B.
nach weiterem Training). Mit ``verify`` wird die erste Ausgabe gegen die direkte Ausführung geprüft; mit
``fallback`` springt bei einem Fehler die direkte Ausführung ein (mit Hinweis) statt abzubrechen. MC-Dropout
(``inference.uncertainty``) braucht das Modell im Trainingsmodus und läuft daher immer direkt.
"""

from __future__ import annotations

import contextlib
import copy
import warnings
from typing import Any, Callable, Iterator

import torch
from torch import nn

from ..core import BaseConfig, Level, Param, T

BACKENDS = {
    "eager": "PyTorch direkt (Standard, alles möglich)",
    "kompiliert": "torch.compile – nach dem ersten Aufruf meist schneller",
    "exportiert": "torch.export-Programm (fester Graph wie im Einsatz, dynamische Batchgröße)",
    "torchscript": "TorchScript (trace)",
    "quantisiert": "Kopie mit quantisierten linearen Schichten (kleiner, auf der CPU oft schneller)",
}


class ExecutionConfig(BaseConfig):
    __title__ = "Umsetzung (Ausführung)"
    __tooltip__ = T(
        "Wie das Modell bei Vorhersagen ausgeführt wird: direkt, kompiliert, exportiert, TorchScript, quantisiert.",
        "Dieselben Gewichte, andere Ausführung: schneller, kleiner oder genau wie im späteren Einsatz.",
        "eager zum Entwickeln; kompiliert/quantisiert für schnelle Vorhersagen; exportiert zum Prüfen des Einsatzes.",
    )
    backend = Param("eager", choices=BACKENDS, tooltip=T(
        "Ausführungsart bei Vorhersagen.", "Tempo, Größe oder Einsatznähe.", "eager."))
    device = Param("auto", choices={"auto": "wie das Modell", "cpu": "CPU", "cuda": "NVIDIA-GPU", "mps": "Apple-GPU"},
                   tooltip=T("Gerät für Vorhersagen.", "Z. B. auf der GPU trainieren, auf der CPU vorhersagen.",
                             "auto."))
    precision = Param("wie_einstellung", choices={
        "wie_einstellung": "Autocast laut memory.precision", "float32": "volle Genauigkeit (kein Autocast)",
        "bfloat16": "bfloat16-Autocast", "float16": "float16-Autocast (GPU)"}, tooltip=T(
        "Rechengenauigkeit bei Vorhersagen.", "16 Bit ist schneller und spart Speicher.", "wie_einstellung."))
    batch_size = Param(None, type=int, min=1, nullable=True, tooltip=T(
        "Eingaben stückweise mit höchstens so vielen Beispielen verarbeiten (None = alles auf einmal).",
        "Begrenzt den Speicherbedarf großer Vorhersagen.", "None; große Mengen: 256–4096."))
    threads = Param(None, type=int, min=1, nullable=True, level=Level.ADVANCED, tooltip=T(
        "CPU-Threads während der Vorhersage (None = PyTorch-Standard).", "Mehrere Modelle parallel, Server mit "
        "festen Kernen.", "None."))
    quant_format = Param("int8", choices=["int8", "int4", "nf4"], active_if="_.backend == 'quantisiert'", tooltip=T(
        "Format der quantisierten Gewichte.", "int8 ist fast verlustfrei, 4 Bit deutlich kleiner.", "int8."))
    quant_group_size = Param(64, type=int, min=8, nullable=True, level=Level.ADVANCED,
                             active_if="_.backend == 'quantisiert'", tooltip=T(
        "Gruppengröße der Skalen (None = pro Kanal).", "Kleiner = genauer.", "64."))
    compile_mode = Param("default", choices={"default": "ausgewogen", "reduce-overhead": "wenig Aufrufaufwand (GPU)",
                                             "max-autotune": "längste Vorbereitung, schnellste Kerne"},
                         level=Level.ADVANCED, active_if="_.backend == 'kompiliert'", tooltip=T(
        "Modus von torch.compile.", "Vorbereitungszeit gegen Tempo.", "default."))
    verify = Param(True, active_if="_.backend != 'eager'", tooltip=T(
        "Erste Ausgabe gegen die direkte Ausführung prüfen.", "Findet stille Abweichungen der Umsetzung.", "an."))
    tolerance = Param(1e-3, min=0.0, level=Level.ADVANCED, active_if="_.backend != 'eager'", tooltip=T(
        "Erlaubte größte Abweichung bei der Prüfung (quantisiert: das Zehnfache).", "", "1e-3."))
    fallback = Param(True, active_if="_.backend != 'eager'", tooltip=T(
        "Bei einem Fehler der Umsetzung direkt ausführen (mit Hinweis) statt abzubrechen.",
        "Vorhersagen funktionieren immer.", "an; zum Prüfen des Einsatzes: aus."))


def _max_diff(a: Any, b: Any) -> float:
    from torch.utils._pytree import tree_flatten

    fa = [t for t in tree_flatten(a)[0] if isinstance(t, torch.Tensor) and t.is_floating_point()]
    fb = [t for t in tree_flatten(b)[0] if isinstance(t, torch.Tensor) and t.is_floating_point()]
    if len(fa) != len(fb):
        return float("inf")
    diffs = [float((x.float() - y.float().to(x.device)).abs().max()) for x, y in zip(fa, fb) if x.numel()]
    return max(diffs, default=0.0)


def _scale(out: Any) -> float:
    from torch.utils._pytree import tree_flatten

    vals = [float(t.float().abs().max()) for t in tree_flatten(out)[0]
            if isinstance(t, torch.Tensor) and t.is_floating_point() and t.numel()]
    return max(vals, default=1.0)


class ExecutionRuntime:
    """Vorbereitete Ausführungsform eines Projekts (zwischengespeichert, neu gebaut bei geänderten Gewichten)."""

    def __init__(self) -> None:
        self.key: Any = None
        self.module: nn.Module | Callable | None = None
        self.failed: str | None = None
        self.verified = False
        self.notes: list[str] = []
        self._dev_key: Any = None
        self._dev_model: nn.Module | None = None

    def base_model(self, project: Any, model: nn.Module) -> nn.Module:
        """Das Modell auf dem Gerät der Umsetzung: ``model`` selbst oder eine zwischengespeicherte Kopie
        (``execution.device`` ≠ Trainingsgerät – das Projektmodell bleibt, wo es ist)."""
        e = project.config.execution
        try:
            here = next(model.parameters()).device
        except StopIteration:
            return model
        if e.device == "auto" or here.type == e.device:
            return model
        key = (e.device, self._weights_key(model))
        if key != self._dev_key:
            self._dev_key, self._dev_model = key, copy.deepcopy(model).to(torch.device(e.device)).eval()
        return self._dev_model

    @staticmethod
    def _weights_key(model: nn.Module) -> tuple:
        params = list(model.parameters())
        return (id(model), len(params), hash(tuple(id(p) for p in params)),
                sum(int(getattr(p, "_version", 0)) for p in params))

    def _note(self, project: Any, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)
            project._note(text)

    def _build(self, project: Any, model: nn.Module, example: Any) -> Any:
        e = project.config.execution
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if e.backend == "kompiliert":
                return torch.compile(model, mode=e.compile_mode)
            if e.backend == "quantisiert":
                from ..memory.quant import quantize_model

                q = copy.deepcopy(model).eval()
                done = quantize_model(q, e.quant_format, e.quant_group_size, None)
                if not done:
                    raise RuntimeError("keine linearen Schichten zum Quantisieren")
                return q
            from ..analysis.export import _as_call, _double_batch, _dynamic_shapes, torch_export

            args, kwargs = _as_call(example)
            if e.backend == "torchscript":
                return torch.jit.trace(model, args, check_trace=False, strict=False) if not kwargs else \
                    torch.jit.trace(model, example_kwarg_inputs=kwargs, check_trace=False, strict=False)
            dyn_args = tuple(_double_batch(a) for a in args)
            dyn_kwargs = {k: _double_batch(v) for k, v in kwargs.items()}
            try:
                program = torch_export(model, dyn_args, dyn_kwargs,
                                       dynamic_shapes=_dynamic_shapes(dyn_args, dyn_kwargs, True))
            except Exception:  # noqa: BLE001 - manche Modelle brauchen feste Formen
                program = torch_export(model, args, kwargs)
                self._note(project, "Umsetzung 'exportiert': nur feste Eingabeformen möglich.")
            return program.module()

    def module_for(self, project: Any, model: nn.Module, example: Any) -> Any:
        """Die Ausführungsform für ``model`` (``model`` selbst bei ``eager`` oder nach einem Fehler mit Fallback)."""
        e = project.config.execution
        if e.backend == "eager":
            return model
        key = (e.backend, e.quant_format, e.quant_group_size, e.compile_mode, self._weights_key(model))
        if key != self.key:
            self.key, self.module, self.failed, self.verified = key, None, None, False
            try:
                self.module = self._build(project, model, example)
            except Exception as exc:  # noqa: BLE001 - Rückfall entscheidet die Einstellung
                self._fail(project, exc)
        return self.module if self.module is not None else model

    def _fail(self, project: Any, exc: BaseException) -> None:
        e = project.config.execution
        self.module, self.failed = None, f"{type(exc).__name__}: {str(exc).splitlines()[0][:200] if str(exc) else ''}"
        if not e.fallback:
            raise RuntimeError(f"Umsetzung '{e.backend}' fehlgeschlagen ({self.failed}). Tipp: execution.fallback = "
                               "True oder execution.backend = 'eager'.") from exc
        self._note(project, f"Umsetzung '{e.backend}' nicht möglich ({self.failed}) – direkte Ausführung.")

    def call(self, project: Any, model: nn.Module, fn: Callable[[Any], Any], part: Any) -> Any:
        """``fn(modul)(part)`` mit der Ausführungsform; prüft beim ersten Aufruf gegen die direkte Ausführung."""
        e = project.config.execution
        module = self.module_for(project, model, part)
        if module is model:
            return fn(model)(part)
        try:
            out = fn(module)(part)
        except Exception as exc:  # noqa: BLE001
            self._fail(project, exc)
            return fn(model)(part)
        if e.verify and not self.verified:
            self.verified = True
            ref = fn(model)(part)
            diff = _max_diff(out, ref)
            limit = e.tolerance * (10 if e.backend == "quantisiert" else 1) * max(1.0, _scale(ref))
            if not diff <= limit:
                msg = f"weicht um {diff:.3g} ab (erlaubt {limit:.3g})"
                if e.fallback and e.backend != "quantisiert":
                    self._fail(project, RuntimeError(msg))
                    return ref
                self._note(project, f"Umsetzung '{e.backend}' {msg}.")
        return out


@contextlib.contextmanager
def execution_threads(project: Any) -> Iterator[None]:
    """CPU-Threads der Umsetzung (``execution.threads``) für die Dauer einer Vorhersage."""
    n = project.config.execution.threads
    old = torch.get_num_threads()
    if n:
        torch.set_num_threads(int(n))
    try:
        yield
    finally:
        if n:
            torch.set_num_threads(old)


@contextlib.contextmanager
def execution_precision(project: Any, device: torch.device) -> Iterator[None]:
    """Autocast der Umsetzung (``execution.precision``); ``wie_einstellung`` ändert nichts."""
    p = project.config.execution.precision
    if p == "wie_einstellung":
        yield
    elif p == "float32":
        with torch.autocast(device.type, enabled=False):
            yield
    else:
        with torch.autocast(device.type, dtype=torch.bfloat16 if p == "bfloat16" else torch.float16):
            yield


__all__ = ["BACKENDS", "ExecutionConfig", "ExecutionRuntime", "execution_precision", "execution_threads"]
