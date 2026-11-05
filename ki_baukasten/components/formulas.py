"""
ki_baukasten.components.formulas
================================

**Formel-Bausteine** der Komponenten-Registries – neue Bausteine ohne Python-Code (Formelsprache: ``core.formula``):

=================  ==============================  ===========================================================
Registry           Name ``formel``                 Variablen
=================  ==============================  ===========================================================
``activation``     Aktivierung, auch mit           ``x`` + lernbare Konstanten (``learnable="a=1, b=0"``),
                   lernbaren Konstanten            optional je Neuron eigene Werte (``per_neuron``)
``function``       elementweise Funktion           ``x``
``merge``          Zusammenführung mehrerer        ``a``, ``b``, ``c``, ``d`` (Eingänge in Reihenfolge)
                   Eingänge (freies Netz)
``initializer``    Startwerte je Element           ``i`` (Zeile), ``j`` (Spalte), ``n`` (laufende Nummer),
                                                   ``rows``, ``cols``, ``fan_in``, ``fan_out``,
                                                   ``normal`` (N(0,1)), ``uniform`` (U(0,1)), ``num_layers``
=================  ==============================  ===========================================================

Beispiele::

    {"name": "formel", "expression": "x * sigmoid(a * x)", "learnable": "a=1.0"}          # Swish-β
    {"name": "formel", "expression": "x * tanh(softplus(x))"}                              # Mish
    {"name": "formel", "expression": "a * sin(b * x)", "learnable": "a=1, b=1", "per_neuron": 64}
    initializer: {"name": "formel", "expression": "normal * sqrt(2 / fan_in)"}             # He-Init
"""

from __future__ import annotations

import torch
from torch import nn

from ..core import BaseConfig, ConfigError, Level, Param, T
from ..core.formula import Formula, compile_formula, formula_validator, functions_help, parse_learnables
from .activations import ACTIVATIONS
from .initializers import INITIALIZERS, fans
from .layers import FUNCTIONS, MERGES, _Merge

_FUNCS = f"Funktionen: {functions_help()}; Konstanten: pi, e, tau."


# ---------------------------------------------------------------------------------------------- Aktivierung
class FormulaActivationConfig(BaseConfig):
    __title__ = "Formel-Aktivierung"
    expression = Param("x * sigmoid(x)", validator=formula_validator(), tooltip=T(
        "Formel der Aktivierung mit der Eingabe x (elementweise).",
        "Jede denkbare Nichtlinearität ohne Programmieren – auch mit lernbaren Konstanten.",
        "x * sigmoid(a * x) (Swish-β), x * tanh(softplus(x)) (Mish), sin(x) (SIREN), x if x > 0 else 0.1 * x.",
        _FUNCS))
    learnable = Param("", tooltip=T(
        "Lernbare Konstanten mit Startwert, z. B. 'a=1.0, b=0.5' (leer = keine).",
        "Das Netz passt die Form der Aktivierung selbst an (wie PReLU, Swish-β, Snake).",
        "a=1.0 für x * sigmoid(a * x)."))
    per_neuron = Param(None, type=int, min=1, nullable=True, tooltip=T(
        "Anzahl Neuronen: dann hat jedes Neuron eigene lernbare Konstanten (None = gemeinsame Werte).",
        "Steuerung bis zum einzelnen Neuron: jedes Neuron lernt seine eigene Aktivierungsform.",
        "Breite der Schicht (z. B. 64); wirkt auf die letzte Achse."), level=Level.ADVANCED)


class FormulaActivation(nn.Module):
    """Aktivierung aus einer Formel (siehe ``FormulaActivationConfig``)."""

    def __init__(self, a: FormulaActivationConfig):
        super().__init__()
        learn = parse_learnables(a.learnable)
        if "x" in learn:
            raise ConfigError("'x' ist die Eingabe und kann keine lernbare Konstante sein.")
        self.formula: Formula = compile_formula(a.expression, ["x", *learn])
        self.per_neuron = int(a.per_neuron) if a.per_neuron else 0
        shape = (self.per_neuron,) if self.per_neuron else ()
        self.consts = nn.ParameterDict({k: nn.Parameter(torch.full(shape, v)) for k, v in learn.items()})
        self.text = a.expression

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.per_neuron and len(self.consts) and x.shape[-1] != self.per_neuron:
            raise ConfigError(f"Formel-Aktivierung: per_neuron = {self.per_neuron}, die Schicht hat aber {x.shape[-1]} "
                              "Neuronen. Gilt die Aktivierung für Schichten verschiedener Breite, per_neuron leer lassen "
                              "(gemeinsame Konstanten) oder die Aktivierung je Schicht einstellen.")
        env = {"x": x, **{k: p.to(x.dtype) for k, p in self.consts.items()}}
        out = self.formula.evaluate(env)
        if not isinstance(out, torch.Tensor) or out.shape != x.shape:
            out = torch.as_tensor(out, dtype=x.dtype, device=x.device).expand_as(x)   # z. B. konstante Formel
        return out

    def extra_repr(self) -> str:
        return f"'{self.text}'" + (f", lernbar: {', '.join(self.consts)}" if len(self.consts) else "")


ACTIVATIONS.register("formel", lambda a: FormulaActivation(a), config=FormulaActivationConfig,
                     aliases=("formula",), tags=("eigen",), tooltip=T(
                         "Eigene Aktivierung als Formel (mit optional lernbaren Konstanten, auch je Neuron).",
                         "Neue Nichtlinearitäten ohne eine Zeile Python – sicher ausgewertet (kein eval).",
                         "Forschung, Experimente, Nachbau von Aktivierungen aus Artikeln."))


# ---------------------------------------------------------------------------------------------- Funktion
class FormulaFunctionConfig(BaseConfig):
    __title__ = "Formel-Funktion"
    expression = Param("x", validator=formula_validator(["x"]), tooltip=T(
        "Formel mit der Eingabe x (elementweise).", "Beliebige Umrechnung im freien Netz.",
        "x / (1 + abs(x)), log1p(abs(x)) * sign(x).", _FUNCS))


def _function(a: FormulaFunctionConfig):
    formula = compile_formula(a.expression, ["x"])

    def fn(x: torch.Tensor) -> torch.Tensor:
        out = formula(x=x)
        return out if isinstance(out, torch.Tensor) and out.shape == x.shape else \
            torch.as_tensor(out, dtype=x.dtype, device=x.device).expand_as(x)
    return fn


FUNCTIONS.register("formel", _function, config=FormulaFunctionConfig, aliases=("formula",), tooltip=T(
    "Eigene elementweise Funktion als Formel.", "Neue Rechenschritte im freien Netz ohne Programmieren.",
    "Skalierungen, Transformationen."))


# ---------------------------------------------------------------------------------------------- Zusammenführung
class FormulaMergeConfig(BaseConfig):
    __title__ = "Formel-Zusammenführung"
    expression = Param("a + b", validator=formula_validator(["a", "b", "c", "d"]), tooltip=T(
        "Formel über die Eingänge a, b, c, d (in der Reihenfolge der Verbindungen; gleiche Formen).",
        "Eigene Verknüpfungen von Zweigen, z. B. Gating oder gewichtete Summen.",
        "a * sigmoid(b) (Gating), 0.7 * a + 0.3 * b, max(a, b).", _FUNCS))


def _merge(a: FormulaMergeConfig, shapes=None) -> nn.Module:
    formula = compile_formula(a.expression, ["a", "b", "c", "d"])

    def fn(xs: list[torch.Tensor]) -> torch.Tensor:
        if len(xs) > 4:
            raise ConfigError(f"Formel-Zusammenführung: höchstens 4 Eingänge (a–d), bekommen: {len(xs)}.")
        env = dict(zip("abcd", xs))
        missing = sorted(n for n in formula.used if n not in env)
        if missing:
            raise ConfigError(f"Die Formel '{a.expression}' nutzt {missing}, der Knoten hat aber nur {len(xs)} Eingänge.")
        return formula.evaluate(env)
    return _Merge(fn, f"formel '{a.expression}'")


MERGES.register("formel", lambda a, shapes=None: _merge(a, shapes), config=FormulaMergeConfig, aliases=("formula",),
                tooltip=T("Eingänge per Formel zusammenführen (a, b, c, d).",
                          "Gating, gewichtete Summen, eigene Verknüpfungen ohne Code.", "Freies Netz, Forschung."))


# ---------------------------------------------------------------------------------------------- Initialisierung
class FormulaInitConfig(BaseConfig):
    __title__ = "Formel-Initialisierung"
    expression = Param("normal * sqrt(2 / fan_in)",
                       validator=formula_validator(["i", "j", "n", "rows", "cols", "fan_in", "fan_out", "normal",
                                                    "uniform", "num_layers"]),
                       tooltip=T(
                           "Formel für den Startwert jedes Elements: i (Zeile), j (Spalte), n (laufende Nummer), rows, "
                           "cols, fan_in, fan_out, normal (Zufall N(0,1)), uniform (Zufall U(0,1)), num_layers.",
                           "Jede denkbare Startbelegung – bis zum einzelnen Gewicht festgelegt.",
                           "normal * sqrt(2 / fan_in) (He), (uniform * 2 - 1) * sqrt(6 / (fan_in + fan_out)) (Xavier), "
                           "1 if i == j else 0 (Einheitsmatrix).", _FUNCS))


def _init(a: FormulaInitConfig, t: torch.Tensor, **ctx) -> torch.Tensor:
    names = ["i", "j", "n", "rows", "cols", "fan_in", "fan_out", "normal", "uniform", "num_layers"]
    formula = compile_formula(a.expression, names)
    with torch.no_grad():
        shape = t.shape
        rows = shape[0] if t.dim() >= 1 else 1
        cols = int(t[0].numel()) if t.dim() >= 2 else 1
        flat = torch.arange(t.numel(), device=t.device, dtype=torch.float32).reshape(shape)
        fan_in, fan_out = fans(t) if t.dim() >= 1 else (1, 1)
        env = {"n": flat, "i": torch.div(flat, cols, rounding_mode="floor"), "j": flat % cols,
               "rows": float(rows), "cols": float(cols), "fan_in": float(fan_in), "fan_out": float(fan_out),
               "normal": torch.randn(shape, device=t.device), "uniform": torch.rand(shape, device=t.device),
               "num_layers": float(ctx.get("num_layers") or 1)}
        out = formula.evaluate({k: v for k, v in env.items() if k in formula.used})
        t.copy_(torch.as_tensor(out, dtype=t.dtype, device=t.device).expand(shape))
    return t


INITIALIZERS.register("formel", _init, config=FormulaInitConfig, aliases=("formula",), tooltip=T(
    "Startwerte per Formel (Index, Fan-in/out, Zufall).", "Volle Kontrolle über jede Startbelegung.",
    "Eigene Initialisierungen aus Artikeln, strukturierte Startwerte."))


__all__ = ["FormulaActivation", "FormulaActivationConfig", "FormulaFunctionConfig", "FormulaMergeConfig",
           "FormulaInitConfig"]
