"""
ki_baukasten.core.formula
=========================

**Sichere Formelsprache** – eigene Bausteine (Aktivierung, Verlust, Lernraten-Zeitplan, Metrik, Initialisierung,
Tensor-Funktion, Zusammenführung) als Formeltext statt Python-Code, z. B.::

    "x * sigmoid(a * x)"                         # Aktivierung mit lernbarem a (Swish-β)
    "-(1 - prob) ** 2 * logp"                     # Verlust: Focal Loss
    "min(1, step / 200) * 0.5 * (1 + cos(pi * progress))"   # Zeitplan
    "normal * sqrt(2 / fan_in)"                   # Initialisierung (He)

Sicherheit
----------
Es wird **kein** ``eval``/``exec`` benutzt. Der Text wird mit ``ast`` zerlegt und nur eine kleine, feste Menge von
Knoten ist erlaubt: Zahlen, Variablennamen aus einer Freigabeliste, Rechenzeichen (``+ - * / // % **``),
Vergleiche (liefern 0/1), ``und/oder/nicht`` (``and``/``or``/``not``), ``a if bedingung else b`` und Aufrufe
**freigegebener** Funktionen. Attribute (``x.__class__``), Indizes, Lambdas, Zeichenketten, Comprehensions usw. sind
verboten. Die Formel wird in einen Baum aus Python-Funktionen übersetzt (``compile_formula``) und kann deshalb
weder Dateien öffnen noch Code nachladen.

Rechnen
-------
Alle Funktionen arbeiten mit Tensoren **und** Zahlen (``torch``-Operationen, Zahlen werden passend umgewandelt).
Vergleiche und Logik liefern Gleitkomma-Masken (1.0/0.0), ``a if c else b`` wird zu ``torch.where``.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch
import torch.nn.functional as F

from .errors import ConfigError

Number = float | int
Value = torch.Tensor | float


# ---------------------------------------------------------------------------------------------- Bausteine
def _t(x: Value, like: Value | None = None) -> torch.Tensor:
    """Zahl → Tensor (auf Gerät/Datentyp des Vergleichswerts, falls vorhanden)."""
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(like, torch.Tensor):
        return torch.as_tensor(x, dtype=like.dtype if like.is_floating_point() else torch.float32, device=like.device)
    return torch.as_tensor(float(x))


def _unary(fn: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[Value], torch.Tensor]:
    return lambda x: fn(_t(x).float() if not _t(x).is_floating_point() else _t(x))


def _binary(fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> Callable[[Value, Value], torch.Tensor]:
    def apply(a: Value, b: Value) -> torch.Tensor:
        ref = a if isinstance(a, torch.Tensor) else b
        return fn(_t(a, ref), _t(b, ref))
    return apply


def _clamp(x: Value, lo: Value, hi: Value) -> torch.Tensor:
    x = _t(x)
    return torch.minimum(torch.maximum(x, _t(lo, x)), _t(hi, x))


def _where(c: Value, a: Value, b: Value) -> torch.Tensor:
    ref = next((v for v in (a, b, c) if isinstance(v, torch.Tensor)), None)
    return torch.where(_t(c, ref) != 0, _t(a, ref), _t(b, ref))


class _HeavisideSTE(torch.autograd.Function):
    """Stufe 0/1 vorwärts, Gradient wie die Identität rückwärts (Straight-Through) – lernbar trotz Sprung."""

    @staticmethod
    def forward(ctx, x):  # noqa: D401
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        return grad


def _heaviside(x: Value) -> torch.Tensor:
    x = _t(x).float() if not _t(x).is_floating_point() else _t(x)
    return _HeavisideSTE.apply(x)


def _sinc(x: Value) -> torch.Tensor:
    return torch.sinc(_t(x).float() / math.pi)          # sin(x)/x (torch.sinc rechnet mit π·x)


def _pwl(x: Value, *knots: Value) -> torch.Tensor:
    """Stückweise linear: Steigung 1 bis zur ersten Knickstelle, danach wechseln die Steigungen 1 → 0 → 1 …
    ``pwl(x, k1, k2, …)`` mit lernbaren Knickstellen (z. B. ``learnable="k1=-1, k2=1"``)."""
    x = _t(x).float() if not _t(x).is_floating_point() else _t(x)
    out = x
    sign = -1.0
    for k in knots:
        out = out + sign * F.relu(x - _t(k, x))
        sign = -sign
    return out


#: Freigegebene Funktionen: Name → (Funktion, Anzahl Argumente, Erklärung). Anzahl −1 = beliebig viele (≥ 1).
FUNCTIONS: dict[str, tuple[Callable[..., Any], int, str]] = {
    "sin": (_unary(torch.sin), 1, "Sinus"), "cos": (_unary(torch.cos), 1, "Kosinus"),
    "tan": (_unary(torch.tan), 1, "Tangens"), "asin": (_unary(torch.asin), 1, "Arkussinus"),
    "acos": (_unary(torch.acos), 1, "Arkuskosinus"), "atan": (_unary(torch.atan), 1, "Arkustangens"),
    "sinh": (_unary(torch.sinh), 1, "Sinus hyperbolicus"), "cosh": (_unary(torch.cosh), 1, "Kosinus hyperbolicus"),
    "tanh": (_unary(torch.tanh), 1, "Tangens hyperbolicus"), "exp": (_unary(torch.exp), 1, "e hoch x"),
    "log": (_unary(torch.log), 1, "natürlicher Logarithmus"), "log1p": (_unary(torch.log1p), 1, "log(1 + x)"),
    "expm1": (_unary(torch.expm1), 1, "e^x − 1"), "sqrt": (_unary(torch.sqrt), 1, "Wurzel"),
    "abs": (_unary(torch.abs), 1, "Betrag"), "sign": (_unary(torch.sign), 1, "Vorzeichen (−1/0/1)"),
    "floor": (_unary(torch.floor), 1, "abrunden"), "ceil": (_unary(torch.ceil), 1, "aufrunden"),
    "round": (_unary(torch.round), 1, "runden"), "erf": (_unary(torch.erf), 1, "Fehlerfunktion"),
    "sigmoid": (_unary(torch.sigmoid), 1, "1 / (1 + e^−x)"), "relu": (_unary(F.relu), 1, "max(0, x)"),
    "gelu": (_unary(F.gelu), 1, "GELU"), "silu": (_unary(F.silu), 1, "x · sigmoid(x)"),
    "softplus": (_unary(F.softplus), 1, "log(1 + e^x)"), "logsigmoid": (_unary(F.logsigmoid), 1, "log(sigmoid(x))"),
    "min": (_binary(torch.minimum), 2, "kleinerer Wert (elementweise)"),
    "max": (_binary(torch.maximum), 2, "größerer Wert (elementweise)"),
    "pow": (_binary(torch.pow), 2, "a hoch b"), "atan2": (_binary(torch.atan2), 2, "Winkel von (a, b)"),
    "hypot": (_binary(torch.hypot), 2, "√(a² + b²)"),
    "clamp": (_clamp, 3, "x auf [unten, oben] begrenzen"), "where": (_where, 3, "where(bedingung, a, b)"),
    "mean": (lambda x: _t(x).float().mean(), 1, "Mittelwert aller Elemente"),
    "sum": (lambda x: _t(x).float().sum(), 1, "Summe aller Elemente"),
    "amax": (lambda x: _t(x).amax(), 1, "größtes Element"), "amin": (lambda x: _t(x).amin(), 1, "kleinstes Element"),
    "std": (lambda x: _t(x).float().std() if _t(x).numel() > 1 else _t(x).float() * 0, 1, "Standardabweichung"),
    "softsign": (_unary(F.softsign), 1, "x / (1 + |x|)"), "tanhshrink": (_unary(F.tanhshrink), 1, "x − tanh(x)"),
    "heaviside": (_heaviside, 1, "Stufe 0/1, Gradient durchgereicht (Straight-Through)"),
    "sinc": (_sinc, 1, "sin(x) / x"), "gauss": (_unary(lambda t: torch.exp(-t * t)), 1, "e^(−x²)"),
    "square": (_unary(torch.square), 1, "x²"), "cube": (_unary(lambda t: t * t * t), 1, "x³"),
    "pwl": (_pwl, -1, "stückweise linear mit Knickstellen: pwl(x, k1, k2, …)"),
}

CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": 2 * math.pi}

def _num(op: Callable[[Value, Value], Value]) -> Callable[[Value, Value], Value]:
    """Rechenzeichen für Zahlen **und** Tensoren. Sind beide Seiten Zahlen, wird über 0-dim-Tensoren gerechnet –
    ``1/0`` ergibt dann ``inf`` und ``9**9**9`` ``inf`` (wie bei Tensoren) statt eines Absturzes."""
    def apply(a: Value, b: Value) -> Value:
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            return op(a, b)
        return float(op(torch.tensor(float(a), dtype=torch.float64), torch.tensor(float(b), dtype=torch.float64)))
    return apply


_BINOPS: dict[type, Callable[[Value, Value], Value]] = {
    ast.Add: _num(lambda a, b: a + b), ast.Sub: _num(lambda a, b: a - b), ast.Mult: _num(lambda a, b: a * b),
    ast.Div: _num(lambda a, b: a / b), ast.FloorDiv: _num(lambda a, b: a // b), ast.Mod: _num(lambda a, b: a % b),
    ast.Pow: _num(lambda a, b: a ** b),
}
_CMPOPS: dict[type, Callable[[Value, Value], Value]] = {
    ast.Lt: lambda a, b: a < b, ast.LtE: lambda a, b: a <= b, ast.Gt: lambda a, b: a > b,
    ast.GtE: lambda a, b: a >= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b,
}


def _mask(v: Value) -> Value:
    """Wahrheitswert → 1.0/0.0 (Tensor bleibt Tensor)."""
    if isinstance(v, torch.Tensor):
        return v.to(torch.get_default_dtype()) if v.dtype == torch.bool else (v != 0).to(torch.get_default_dtype())
    return 1.0 if v else 0.0


# ---------------------------------------------------------------------------------------------- Übersetzen
class Formula:
    """Eine geprüfte, übersetzte Formel. Aufruf: ``formel(x=…, step=…)`` bzw. ``formel.evaluate({…})``."""

    def __init__(self, text: str, variables: Iterable[str] | None):
        self.text = str(text).strip()
        #: ``None`` = jeder Name ist als Variable erlaubt (reine Syntaxprüfung beim Setzen einer Einstellung)
        self.variables = None if variables is None else tuple(variables)
        if not self.text:
            raise ConfigError("Die Formel ist leer.")
        try:
            tree = ast.parse(self.text, mode="eval")
        except SyntaxError as exc:
            raise ConfigError(f"Formel '{self.text}' ist nicht lesbar: {exc.msg} (Stelle {exc.offset}).") from None
        self.used: set[str] = set()
        self._fn = self._compile(tree.body)

    # Jeder Knoten wird zu einer Funktion env → Wert; nur die hier behandelten Knoten sind erlaubt.
    def _compile(self, node: ast.AST) -> Callable[[Mapping[str, Value]], Value]:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ConfigError(f"In Formeln sind nur Zahlen erlaubt, nicht {node.value!r}.")
            value = float(node.value)
            return lambda env: value
        if isinstance(node, ast.Name):
            name = node.id
            if name in CONSTANTS:
                value = CONSTANTS[name]
                return lambda env: value
            if self.variables is not None and name not in self.variables:
                allowed = ", ".join(self.variables) or "–"
                hint = " (Funktionen brauchen Klammern, z. B. sin(x))" if name in FUNCTIONS else ""
                raise ConfigError(f"Unbekannter Name '{name}' in der Formel{hint}. Erlaubt: {allowed}; Konstanten: "
                                  f"{', '.join(CONSTANTS)}.")
            self.used.add(name)
            return lambda env: env[name]
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            op, left, right = _BINOPS[type(node.op)], self._compile(node.left), self._compile(node.right)
            return lambda env: op(left(env), right(env))
        if isinstance(node, ast.UnaryOp):
            inner = self._compile(node.operand)
            if isinstance(node.op, ast.USub):
                return lambda env: -inner(env)
            if isinstance(node.op, ast.UAdd):
                return inner
            if isinstance(node.op, ast.Not):
                return lambda env: 1.0 - _mask(inner(env))
        if isinstance(node, ast.Compare):
            parts = [self._compile(node.left)] + [self._compile(c) for c in node.comparators]
            ops = []
            for op in node.ops:
                if type(op) not in _CMPOPS:
                    raise ConfigError(f"Vergleich '{type(op).__name__}' ist in Formeln nicht erlaubt.")
                ops.append(_CMPOPS[type(op)])

            def compare(env: Mapping[str, Value]) -> Value:
                values = [p(env) for p in parts]
                out: Value = 1.0
                for op, a, b in zip(ops, values, values[1:]):     # a < b < c wie in Python
                    out = out * _mask(op(a, b))
                return out
            return compare
        if isinstance(node, ast.BoolOp):
            parts = [self._compile(v) for v in node.values]
            if isinstance(node.op, ast.And):
                def both(env: Mapping[str, Value]) -> Value:
                    out: Value = 1.0
                    for p in parts:
                        out = out * _mask(p(env))
                    return out
                return both

            def either(env: Mapping[str, Value]) -> Value:
                out: Value = 0.0
                for p in parts:
                    out = out + _mask(p(env)) - out * _mask(p(env))
                return out
            return either
        if isinstance(node, ast.IfExp):
            cond, a, b = self._compile(node.test), self._compile(node.body), self._compile(node.orelse)
            return lambda env: _where(cond(env), a(env), b(env))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise ConfigError("In Formeln sind nur einfache Funktionsaufrufe wie sin(x) erlaubt (ohne Schlüsselwörter).")
            name = node.func.id
            if name not in FUNCTIONS:
                raise ConfigError(f"Funktion '{name}' gibt es in Formeln nicht. Erlaubt: {', '.join(sorted(FUNCTIONS))}.")
            fn, arity, _ = FUNCTIONS[name]
            if (arity >= 0 and len(node.args) != arity) or (arity < 0 and not node.args):
                want = arity if arity >= 0 else "mindestens 1"
                raise ConfigError(f"'{name}' braucht {want} Argument(e), bekommen: {len(node.args)}.")
            args = [self._compile(a) for a in node.args]
            return lambda env: fn(*(a(env) for a in args))
        raise ConfigError(f"'{ast.unparse(node) if hasattr(ast, 'unparse') else type(node).__name__}' ist in Formeln "
                          "nicht erlaubt (nur Zahlen, Variablen, Rechenzeichen, Vergleiche, if/else und freigegebene "
                          "Funktionen).")

    def evaluate(self, env: Mapping[str, Value]) -> Value:
        missing = [n for n in self.used if n not in env]
        if missing:
            raise ConfigError(f"Der Formel fehlen Werte für {missing}.")
        return self._fn(env)

    def __call__(self, **env: Value) -> Value:
        return self.evaluate(env)

    def scalar(self, **env: Value) -> float:
        """Ergebnis als Python-Zahl (für Zeitpläne u. Ä.)."""
        value = self.evaluate(env)
        return float(value.item() if isinstance(value, torch.Tensor) else value)

    def __repr__(self) -> str:
        return f"Formula({self.text!r})"


def compile_formula(text: str, variables: Iterable[str]) -> Formula:
    """Prüft und übersetzt eine Formel; ``variables`` sind die erlaubten Namen."""
    return Formula(text, variables)


def formula_validator(variables: Iterable[str] | None = None) -> Callable[[Any], str | None]:
    """Validator für ``Param(..., validator=…)``: prüft die Formel schon beim Setzen (``None`` = nur Syntax und
    Funktionsnamen; die Variablen prüft dann der Baustein beim Bauen, z. B. wenn lernbare Konstanten dazukommen)."""
    names = None if variables is None else tuple(variables)

    def check(value: Any) -> str | None:
        try:
            Formula(value, names)
        except ConfigError as exc:
            return str(exc)
        return None
    return check


def parse_learnables(text: str | None) -> dict[str, float]:
    """``"a=1.0, b=0"`` → ``{"a": 1.0, "b": 0.0}`` (lernbare Konstanten einer Formel)."""
    out: dict[str, float] = {}
    for part in (p.strip() for p in str(text or "").split(",")):
        if not part:
            continue
        name, sep, value = part.partition("=")
        name = name.strip()
        if not sep or not name.isidentifier() or name in FUNCTIONS or name in CONSTANTS:
            raise ConfigError(f"Lernbare Konstante '{part}' nicht lesbar – Form: 'a=1.0, b=0.5'.")
        try:
            out[name] = float(value)
        except ValueError:
            raise ConfigError(f"Startwert von '{name}' ist keine Zahl: '{value.strip()}'.") from None
    return out


def functions_help() -> str:
    """Übersicht aller Formel-Funktionen (für Tooltips und Doku)."""
    return ", ".join(f"{n}({'x' if a == 1 else ', '.join('abc'[:a])})" for n, (_, a, _) in sorted(FUNCTIONS.items()))


__all__ = ["Formula", "compile_formula", "formula_validator", "parse_learnables", "functions_help", "FUNCTIONS",
           "CONSTANTS"]
