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
``attention_kernel`` eigene Score-Funktion der     ``s`` (Score q·k/√d + Positions-Bias), ``i``/``j`` (Position
                   Attention                       Query/Key), ``pos`` (= i − j), ``n`` (Keys), ``d`` (Kopfbreite),
                                                   ``h`` (Kopf-Nummer) + lernbare Konstanten (auch je Kopf)
``normalization``  eigene Normalisierung           ``x``, ``mean``, ``var``, ``std``, ``rms``, ``ms`` (Mittel der
                                                   Quadrate), ``absmax``, ``n`` (Breite), ``eps``, ``g``/``b``
                                                   (lernbar je Merkmal) + lernbare Konstanten
=================  ==============================  ===========================================================

Beispiele::

    {"name": "formel", "expression": "x * sigmoid(a * x)", "learnable": "a=1.0"}          # Swish-β
    {"name": "formel", "expression": "x * tanh(softplus(x))"}                              # Mish
    {"name": "formel", "expression": "a * sin(b * x)", "learnable": "a=1, b=1", "per_neuron": 64}
    initializer: {"name": "formel", "expression": "normal * sqrt(2 / fan_in)"}             # He-Init
    kernel: {"name": "formel", "score": "s - a * abs(pos)", "learnable": "a=0.1", "per_head": 4}   # ALiBi-artig
    kernel: {"name": "formel", "score": "sigmoid(s - log(n))", "normalize": "keine"}         # Sigmoid-Attention
    norm:   {"name": "formel", "expression": "(x - mean) / sqrt(var + eps) * g + b"}         # LayerNorm
    norm:   {"name": "formel", "expression": "g * tanh(a * x) + b", "learnable": "a=0.5"}    # DyT
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..core import BaseConfig, ConfigError, Level, Param, T
from ..core.formula import Formula, compile_formula, formula_validator, functions_help, parse_learnables
from .activations import ACTIVATIONS
from .attention import KERNELS
from .initializers import INITIALIZERS, fans
from .layers import FUNCTIONS, MERGES, _Merge
from .normalization import NORMALIZATIONS, _for_last_dim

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
    per_neuron = Param(None, type=(int, str), nullable=True,
                       validator=lambda v: None if v is None or v == "auto" or (isinstance(v, int) and v >= 1)
                       else "per_neuron: Zahl ≥ 1, 'auto' oder None", tooltip=T(
        "Anzahl Neuronen: dann hat jedes Neuron eigene lernbare Konstanten (None = gemeinsame Werte; 'auto' = Breite "
        "beim ersten Durchlauf übernehmen – passt in Schichten jeder Breite).",
        "Steuerung bis zum einzelnen Neuron: jedes Neuron lernt seine eigene Aktivierungsform.",
        "'auto' (empfohlen) oder die Breite der Schicht (z. B. 64); wirkt auf die letzte Achse."), level=Level.ADVANCED)


class FormulaActivation(nn.Module):
    """Aktivierung aus einer Formel (siehe ``FormulaActivationConfig``)."""

    def __init__(self, a: FormulaActivationConfig):
        super().__init__()
        learn = parse_learnables(a.learnable)
        if "x" in learn:
            raise ConfigError("'x' ist die Eingabe und kann keine lernbare Konstante sein.")
        self.formula: Formula = compile_formula(a.expression, ["x", *learn])
        self.auto = a.per_neuron == "auto"
        self.per_neuron = 0 if self.auto else (int(a.per_neuron) if a.per_neuron else 0)
        self.init_values = dict(learn)
        if self.auto:      # Breite noch unbekannt: Parameter werden beim ersten Durchlauf angelegt (Probelauf beim Bauen)
            self.consts = nn.ParameterDict({k: nn.parameter.UninitializedParameter() for k in learn})
        else:
            shape = (self.per_neuron,) if self.per_neuron else ()
            self.consts = nn.ParameterDict({k: nn.Parameter(torch.full(shape, v)) for k, v in learn.items()})
        self.text = a.expression

    def _materialize(self, width: int, device: torch.device) -> None:
        with torch.no_grad():
            for k, p in self.consts.items():
                p.materialize((width,), device=device)
                p.fill_(self.init_values[k])
        self.per_neuron, self.auto = width, False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.auto:
            self._materialize(int(x.shape[-1]), x.device)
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
                arity=(1, 4),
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


# ---------------------------------------------------------------------------------------------- Attention-Kernel
_KERNEL_VARS = ["s", "i", "j", "pos", "n", "d", "h"]


class FormulaKernelConfig(BaseConfig):
    __title__ = "Formel-Attention"
    score = Param("s", validator=formula_validator(), tooltip=T(
        "Score-Funktion: s (q·k/√d inkl. Positions-Bias), i/j (Position Query/Key), pos (= i − j), n (Zahl der Keys), "
        "d (Kopfbreite), h (Kopf-Nummer) und lernbare Konstanten.",
        "Eigene Attention-Varianten erfinden statt nur softmax/sigmoid/relu – sicher ausgewertet (kein eval).",
        "s - a * abs(pos) (ALiBi-artig, lernbar), sigmoid(s - log(n)) mit normalize='keine', relu(s) ** 2 mit "
        "normalize='summe'.", _FUNCS))
    normalize = Param("softmax", choices={
        "softmax": "Softmax über die Keys (Standard) – die Formel verändert die Logits",
        "summe": "Gewichte = Formelwert / Summe (Formel sollte ≥ 0 liefern, z. B. relu(s) ** 2)",
        "keine": "Gewichte = Formelwert (z. B. sigmoid(...)) ohne Normierung",
    }, tooltip=T("Wie aus den Formelwerten Gewichte werden.", "softmax ist am stabilsten.", "softmax."))
    learnable = Param("", tooltip=T(
        "Lernbare Konstanten mit Startwert, z. B. 'a=0.1, t=1.0' (leer = keine).",
        "Die Attention passt ihre Form selbst an.", "a=0.1 für s - a * abs(pos)."))
    per_head = Param(None, type=int, min=1, nullable=True, tooltip=T(
        "Anzahl Köpfe: dann hat jeder Kopf eigene Konstanten (None = gemeinsam).",
        "Wie ALiBi mit eigener Steigung je Kopf.", "= num_heads."), level=Level.ADVANCED)


class FormulaKernel(nn.Module):
    """Attention mit Score-Funktion aus einer Formel (siehe ``FormulaKernelConfig``)."""

    def __init__(self, cfg: FormulaKernelConfig):
        super().__init__()
        self.cfg = cfg
        learn = parse_learnables(cfg.learnable)
        clash = sorted(set(learn) & set(_KERNEL_VARS))
        if clash:
            raise ConfigError(f"Lernbare Konstanten {clash} heißen wie Variablen der Formel-Attention.")
        self.formula: Formula = compile_formula(cfg.score, [*_KERNEL_VARS, *learn])
        self.per_head = int(cfg.per_head) if cfg.per_head else 0
        shape = (self.per_head,) if self.per_head else ()
        self.consts = nn.ParameterDict({k: nn.Parameter(torch.full(shape, v)) for k, v in learn.items()})

    def forward(self, q, k, v, masks, bias, scale, dropout_p):
        s = torch.matmul(q, k.transpose(-2, -1)) * scale
        if bias is not None:
            s = s + bias.to(s.dtype)
        _, heads, tq, tk = s.shape
        env: dict[str, object] = {"s": s, "n": float(tk), "d": float(q.shape[-1])}
        used = self.formula.used
        if used & {"i", "j", "pos"}:
            i = (torch.arange(tq, device=s.device, dtype=s.dtype) + (tk - tq)).view(1, 1, tq, 1)
            j = torch.arange(tk, device=s.device, dtype=s.dtype).view(1, 1, 1, tk)
            env.update(i=i, j=j, pos=i - j)
        if "h" in used:
            env["h"] = torch.arange(heads, device=s.device, dtype=s.dtype).view(1, heads, 1, 1)
        for name, p in self.consts.items():
            if self.per_head:
                if p.numel() != heads:
                    raise ConfigError(f"Formel-Attention: per_head = {self.per_head}, die Schicht hat {heads} Köpfe.")
                env[name] = p.to(s.dtype).view(1, heads, 1, 1)
            else:
                env[name] = p.to(s.dtype)
        z = self.formula.evaluate(env)
        z = z if isinstance(z, torch.Tensor) else torch.as_tensor(z, dtype=s.dtype, device=s.device)
        z = z.to(s.dtype).expand_as(s) if z.shape != s.shape else z
        mask = masks.combined()
        if self.cfg.normalize == "softmax":
            if mask is not None:
                z = z.masked_fill(~mask, float("-inf"))
            w = torch.softmax(z.float(), dim=-1).nan_to_num(0.0).to(v.dtype)      # ganz maskierte Zeilen → 0
        else:
            w = z if mask is None else z * mask.to(z.dtype)
            if self.cfg.normalize == "summe":
                w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
            w = w.to(v.dtype)
        w = F.dropout(w, dropout_p, self.training)
        return torch.matmul(w, v)

    def extra_repr(self) -> str:
        return f"'{self.cfg.score}', normalize={self.cfg.normalize}"


KERNELS.register("formel", lambda a: FormulaKernel(a), config=FormulaKernelConfig, aliases=("formula",),
                 level=Level.EXPERIMENTAL, tooltip=T(
                     "Eigene Attention-Score-Funktion als Formel (mit lernbaren Konstanten, auch je Kopf).",
                     "Neue Attention-Varianten ohne Programmieren – sicher ausgewertet (kein eval).",
                     "Forschung: Positions-Strafen, Sigmoid-/ReLU-Varianten, Temperatur-Formen."))


# ---------------------------------------------------------------------------------------------- Normalisierung
_NORM_VARS = ["x", "mean", "var", "std", "rms", "ms", "absmax", "n", "eps", "g", "b"]


class FormulaNormConfig(BaseConfig):
    __title__ = "Formel-Normalisierung"
    expression = Param("(x - mean) / sqrt(var + eps) * g + b", validator=formula_validator(), tooltip=T(
        "Formel über x und die Statistiken der Merkmalsachse: mean, var, std, rms, ms (Mittel der Quadrate), absmax, "
        "n (Breite), eps; g und b sind lernbar je Merkmal (Start 1 bzw. 0).",
        "Eigene Normalisierungen erfinden (LayerNorm-, RMSNorm-, DyT-artig …) – sicher ausgewertet.",
        "(x - mean) / sqrt(var + eps) * g + b (LayerNorm), x / sqrt(ms + eps) * g (RMSNorm), g * tanh(a * x) + b "
        "(DyT, mit learnable='a=0.5').", _FUNCS))
    learnable = Param("", tooltip=T(
        "Zusätzliche lernbare Konstanten (Skalare), z. B. 'a=0.5'.", "Die Normalisierung passt ihre Form an.",
        "a=0.5 für DyT."))
    eps = Param(1e-5, min=0.0, tooltip=T("Stabilisator eps in der Formel.", "Verhindert Division durch 0.", "1e-5."),
                level=Level.EXPERT)


class FormulaNorm(nn.Module):
    """Normalisierung über die letzte Achse aus einer Formel (siehe ``FormulaNormConfig``)."""

    def __init__(self, cfg: FormulaNormConfig, num_features: int):
        super().__init__()
        self.cfg = cfg
        learn = parse_learnables(cfg.learnable)
        clash = sorted(set(learn) & set(_NORM_VARS))
        if clash:
            raise ConfigError(f"Lernbare Konstanten {clash} heißen wie Variablen der Formel-Normalisierung.")
        self.formula: Formula = compile_formula(cfg.expression, [*_NORM_VARS, *learn])
        used = self.formula.used
        self.g = nn.Parameter(torch.ones(num_features)) if "g" in used else None
        self.b = nn.Parameter(torch.zeros(num_features)) if "b" in used else None
        self.consts = nn.ParameterDict({k: nn.Parameter(torch.tensor(float(v))) for k, v in learn.items()})
        self.num_features = num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        used = self.formula.used
        xf = x.float()
        env: dict[str, object] = {"x": xf, "n": float(x.shape[-1]), "eps": float(self.cfg.eps)}
        if used & {"mean", "var", "std"}:
            mean = xf.mean(-1, keepdim=True)
            env["mean"] = mean
            if used & {"var", "std"}:
                var = (xf - mean).pow(2).mean(-1, keepdim=True)
                env["var"], env["std"] = var, (var + float(self.cfg.eps)).sqrt()
        if used & {"rms", "ms"}:
            ms = xf.pow(2).mean(-1, keepdim=True)
            env["ms"], env["rms"] = ms, (ms + float(self.cfg.eps)).sqrt()
        if "absmax" in used:
            env["absmax"] = xf.abs().amax(-1, keepdim=True)
        if self.g is not None:
            env["g"] = self.g.float()
        if self.b is not None:
            env["b"] = self.b.float()
        env.update({k: p.float() for k, p in self.consts.items()})
        out = self.formula.evaluate(env)
        out = out if isinstance(out, torch.Tensor) else torch.as_tensor(out, device=x.device)
        return out.expand_as(xf).to(x.dtype) if out.shape != x.shape else out.to(x.dtype)

    def extra_repr(self) -> str:
        return f"'{self.cfg.expression}', {self.num_features}"


@NORMALIZATIONS.register("formel", config=FormulaNormConfig, aliases=("formula",), level=Level.EXPERIMENTAL, tooltip=T(
    "Eigene Normalisierung als Formel (Statistiken der Merkmalsachse + lernbare Werte).",
    "Neue Normalisierungen ohne Programmieren – sicher ausgewertet (kein eval).",
    "Forschung: LayerNorm-/RMSNorm-/DyT-Varianten."))
def _formula_norm(a: FormulaNormConfig, num_features: int, dims: object = "feature") -> nn.Module:
    return _for_last_dim(FormulaNorm(a, num_features), dims)


__all__ = ["FormulaActivation", "FormulaActivationConfig", "FormulaFunctionConfig", "FormulaMergeConfig",
           "FormulaInitConfig", "FormulaKernel", "FormulaKernelConfig", "FormulaNorm", "FormulaNormConfig"]
