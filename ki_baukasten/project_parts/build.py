"""
ki_baukasten.project_parts.build
================================

**Bauen** – Größen an die Daten anpassen und das Modell bauen (inkl. Regeln).

Teil der Fassade ``ki_baukasten.Project``: Die Methoden stehen hier thematisch gebündelt;
``Project`` erbt sie (``class Project(…, BuildMixin, …)``). Aufruf immer über ein Projekt,
z. B. ``projekt.methode(...)`` – nie über diese Klasse direkt.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from ..core import ConfigError
from ..core.offline import apply_runtime
from ..tensor import ModuleSurgeon, TensorSurgeon
from ._common import _FIT_RULES, _STRUCTURE_MEMORY

if TYPE_CHECKING:
    from ..project import Project  # noqa: F401  (nur für Typangaben)


class BuildMixin:
    """Bauen: Größen an die Daten anpassen und das Modell bauen (inkl. Regeln) (wird in ``Project`` eingemischt)."""

    # ================================================================ Bauen
    def _verbose(self, kind: str = "info") -> bool:
        """Konsolenausgabe des Projekts gemäß ``training.verbose`` und ``training.logging.level``."""
        from ..training.logger import KINDS, LEVELS

        t = self.config.training
        return t.verbose and LEVELS[t.logging.level] >= KINDS.get(kind, 2)

    def _note(self, text: str) -> None:
        self.notes.append(text)
        if self._verbose():
            print(f"  ℹ {text}")

    def _fit_value(self, path: str, value: Any, mode: str = "set") -> None:
        try:
            current = self.config.get(path)
        except ConfigError:
            return
        if mode == "max" and isinstance(current, int) and current >= value:
            return
        if current != value:
            self.config.set(path, value)
            self._note(f"automatisch angepasst: {path} {current!r} → {value!r}")

    def _fit_dims(self, info: dict | None = None) -> None:
        """Modellgrößen aus den Daten-Infos übernehmen (``auto_fit_dims``). ``info``: Infos direkt übergebener Daten
        (``train(train_data=…)``); sonst die des konfigurierten Datensatzes."""
        cfg = self.config
        args = cfg.model.args
        params = type(args)._params
        paradigm = cfg.training.paradigm
        if paradigm.name == "reinforcement":
            env = paradigm.args.environment.build()
            if "obs_dim" in params:
                self._fit_value("model.obs_dim", env.obs_dim)
            if "action_dim" in params:
                self._fit_value("model.action_dim", env.action_dim)
            if "action_type" in params:
                self._fit_value("model.action_type", env.action_type)
            if "num_actions" in params:
                self._fit_value("model.num_actions", env.action_dim)
            return
        info = info if info is not None else self.data().info
        if not info:
            return
        mlm = paradigm.name == "masked_lm"
        for key, param, mode in _FIT_RULES:
            if key in info and param in params:
                value = info[key]
                if key == "vocab_size" and mlm:
                    value = value + 1  # Platz für das [MASK]-Token
                if param == "output_dim" and cfg.model.name in ("transformer", "ssm", "hybrid") \
                        and getattr(args, "pooling", "none") == "none":
                    continue  # Sprachmodell: Ausgabe = Vokabular
                if param == "input_dim" and getattr(args, "input_type", None) == "tokens":
                    continue
                self._fit_value(f"model.{param}", value, mode)
        if "data_dim" in info and "data_shape" in params:
            self._fit_value("model.data_shape", [info["data_dim"]])
        if "input_dim" in info and cfg.model.name == "autoencoder" and getattr(args, "backbone", "") == "mlp":
            self._fit_value("model.input_dim", info["input_dim"])
        if mlm and "vocab_size" in info and paradigm.args.mask_token_id is None:
            self._fit_value("training.paradigm.mask_token_id", info["vocab_size"])
        if "bos_token_id" in info and paradigm.name == "seq2seq":
            self._fit_value("training.paradigm.bos_token_id", info["bos_token_id"])
        if cfg.model.name == "rnn" and "vocab_size" in info and info.get("task") != "regression":
            self._fit_value("model.input_type", "tokens")
        if cfg.model.name == "graph":
            self._fit_graph(info)

    def _fit_graph(self, info: dict) -> None:
        """Freies Netz an die Daten anpassen: Form eines einzelnen Zahlen-Eingangs und Breite der Ausgabeschicht.

        Nur, wenn es eindeutig ist – ein Eingang vom Typ ``float`` bzw. eine Ausgabeschicht mit ``out_features`` (lineare
        Schicht) bei Klassifikation/Regression. Alles andere bleibt, wie es im Netz steht."""
        args = self.config.model.args
        if len(args.inputs) == 1 and args.inputs[0].dtype == "float":
            if isinstance(info.get("input_dim"), int) and len(args.inputs[0].shape) == 1:
                self._fit_value("model.inputs.0.shape", [info["input_dim"]])
            elif isinstance(info.get("in_channels"), int) and isinstance(info.get("input_size"), (list, tuple)) \
                    and len(args.inputs[0].shape) == 1 + len(info["input_size"]):
                self._fit_value("model.inputs.0.shape", [info["in_channels"], *[int(v) for v in info["input_size"]]])
        out = info.get("output_dim")
        if not isinstance(out, int) or out <= 0 or info.get("task") not in ("classification", "regression") \
                or not args.nodes:
            return
        names = [n.name for n in args.nodes]
        target = args.outputs[0] if len(args.outputs) == 1 else (names[-1] if not args.outputs else None)
        if target in names:
            i = names.index(target)
            if "out_features" in type(args.nodes[i].layer.args)._params:
                self._fit_value(f"model.nodes.{i}.layer.out_features", out)

    def _materialize_lazy(self, model: nn.Module) -> None:
        """Parameter, deren Größe erst beim ersten Durchlauf feststeht (z. B. ``per_neuron='auto'``), mit einem
        Probelauf auf zwei Beispielen anlegen – *bevor* Optimierer und Chirurgie die Parameter sehen."""
        if not any(isinstance(p, nn.parameter.UninitializedParameter) for p in model.parameters()):
            return
        from ..training.paradigms import call_model
        from ..training.result import _example

        example = None
        try:
            if self.config.data.name != "none":
                train = self.data().train
                example = _example(train)
                if isinstance(example, torch.Tensor) and isinstance(train, dict):
                    example = train["inputs"][:2]
        except Exception:  # noqa: BLE001 - ohne Daten: klare Meldung unten
            example = None
        if example is None:
            raise ConfigError("Einige Parameter bekommen ihre Größe erst beim ersten Durchlauf (z. B. per_neuron = "
                              "'auto'), es gibt aber keine Beispieldaten zum Bauen – Daten einstellen oder die Breite "
                              "angeben.", "model", "KB-008")
        was = model.training
        model.eval()
        with torch.no_grad():
            call_model(model, example)
        model.train(was)

    def build(self, data_info: dict | None = None) -> nn.Module:
        """Baut das Modell (inkl. automatischer Dimensionen und Tensor-Chirurgie).

        ``data_info``: Infos direkt übergebener Daten (aus ``data.infer_info``) statt der des konfigurierten Datensatzes
        – so passt ``auto_fit_dims`` die Größen auch bei ``train(train_data=…)`` an."""
        cfg = self.config
        apply_runtime(cfg.runtime)
        if cfg.auto_fit_dims:
            self._fit_dims(data_info)
        cfg.validate()
        torch.manual_seed(cfg.training.seed if cfg.training.seed is not None else 0)
        model = cfg.model.build()
        self._materialize_lazy(model)
        self.surgeon = None
        self.module_surgeon = None
        if cfg.module_rules:
            self.module_surgeon = ModuleSurgeon(model, list(cfg.module_rules)).apply()
        if cfg.tensor_rules:
            self.surgeon = TensorSurgeon(model, list(cfg.tensor_rules))
            self.surgeon.apply_build(num_layers=model.depth() if hasattr(model, "depth") else None)
        self.model = model
        self._built_from = self._structure_signature()
        return model

    def _structure_signature(self) -> str:
        """Alles, was den Aufbau des Modells bestimmt (Modell, Regeln, Quantisierung/LoRA/Datentyp)."""
        d = self.config.to_dict()
        mem = d["memory"]
        return json.dumps({"model": d["model"], "module_rules": d["module_rules"], "tensor_rules": d["tensor_rules"],
                           "memory": {k: v for k, v in mem.items() if k in _STRUCTURE_MEMORY}},
                          sort_keys=True, default=str)

    def _rebuild_if_changed(self) -> None:
        """Direkt geänderte Aufbau-Einstellungen (``p.config.model.x = …`` statt ``p.set``) nie stillschweigend
        übergehen: das Modell wird dann neu gebaut – genau wie bei ``p.set``."""
        if self.model is not None and self._built_from is not None and self._structure_signature() != self._built_from:
            self._note("Aufbau-Einstellungen wurden seit dem Bau geändert – Modell wird neu gebaut "
                       "(bisherige Gewichte verworfen; zum Weitertrainieren continue_training nutzen).")
            self.model = self.surgeon = self.trainer = None
