"""Symbolic parameters: ``theta = Parameter("θ")`` then ``qc.rz(2 * theta + pi / 4, 0)`` and bind later."""

from __future__ import annotations

import math
import uuid
from numbers import Number
from typing import Callable, Iterable, Mapping

from ..exceptions import CircuitError

_OPS: dict[str, Callable[[float, float], float]] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": lambda a, b: a / b,
}


def _fmt(v: "ParameterExpression | float") -> str:
    if isinstance(v, ParameterExpression):
        return str(v)
    if abs(v - math.pi) < 1e-12:
        return "pi"
    return repr(float(v)) if not float(v).is_integer() else str(int(v))


class ParameterExpression:
    """An arithmetic expression of parameters and numbers."""

    def __init__(self, op: str, left: "ParameterExpression | float", right: "ParameterExpression | float"):
        self._op, self._left, self._right = op, left, right

    # -- symbolic structure --
    @property
    def parameters(self) -> set["Parameter"]:
        out: set[Parameter] = set()
        for side in (self._left, self._right):
            if isinstance(side, ParameterExpression):
                out |= side.parameters
        return out

    def _eval(self, values: Mapping["Parameter", float]) -> "ParameterExpression | float":
        l = self._left._eval(values) if isinstance(self._left, ParameterExpression) else self._left
        r = self._right._eval(values) if isinstance(self._right, ParameterExpression) else self._right
        if isinstance(l, ParameterExpression) or isinstance(r, ParameterExpression):
            return ParameterExpression(self._op, l, r)
        return _OPS[self._op](float(l), float(r))

    def bind(self, values: Mapping["Parameter", float]) -> "ParameterExpression | float":
        """Substitute values; returns a float once every parameter is bound."""
        return self._eval(values)

    def __float__(self) -> float:
        v = self._eval({})
        if isinstance(v, ParameterExpression):
            names = ", ".join(sorted(p.name for p in self.parameters))
            raise CircuitError(f"Unbound parameter(s): {names}.", "Call circuit.assign_parameters(...) first.")
        return float(v)

    # -- arithmetic --
    def _wrap(self, op: str, other, reverse=False):
        if not isinstance(other, (ParameterExpression, Number)):
            return NotImplemented
        other = other if isinstance(other, ParameterExpression) else float(other)
        return ParameterExpression(op, other, self) if reverse else ParameterExpression(op, self, other)

    def __add__(self, o): return self._wrap("+", o)
    def __radd__(self, o): return self._wrap("+", o, True)
    def __sub__(self, o): return self._wrap("-", o)
    def __rsub__(self, o): return self._wrap("-", o, True)
    def __mul__(self, o): return self._wrap("*", o)
    def __rmul__(self, o): return self._wrap("*", o, True)
    def __truediv__(self, o): return self._wrap("/", o)
    def __rtruediv__(self, o): return self._wrap("/", o, True)
    def __neg__(self): return ParameterExpression("*", -1.0, self)
    def __pos__(self): return self

    def __str__(self) -> str:
        return f"({_fmt(self._left)} {self._op} {_fmt(self._right)})"

    __repr__ = __str__


class Parameter(ParameterExpression):
    """A named symbolic value, e.g. ``Parameter("θ")``."""

    def __init__(self, name: str):
        self._name = str(name)
        self._uuid = uuid.uuid4()

    @property
    def name(self) -> str:
        return self._name

    @property
    def parameters(self) -> set["Parameter"]:
        return {self}

    def _eval(self, values):
        return float(values[self]) if self in values else self

    def __hash__(self):
        return hash(self._uuid)

    def __eq__(self, other):
        return isinstance(other, Parameter) and other._uuid == self._uuid

    def __str__(self):
        return self._name

    def __repr__(self):
        return f"Parameter({self._name})"


class ParameterVector:
    """A list of parameters named ``name[0]``, ``name[1]``, ..."""

    def __init__(self, name: str, length: int):
        self.name = name
        self._params = [Parameter(f"{name}[{i}]") for i in range(length)]

    def __getitem__(self, i):
        return self._params[i]

    def __len__(self):
        return len(self._params)

    def __iter__(self) -> Iterable[Parameter]:
        return iter(self._params)

    def __repr__(self):
        return f"ParameterVector({self.name}, {len(self)})"


def param_sort_key(p: Parameter):
    """Sort parameters by name, with vector elements in numeric order (θ[2] before θ[10])."""
    name = p.name
    if name.endswith("]") and "[" in name:
        base, idx = name[:-1].split("[", 1)
        if idx.isdigit():
            return (base, int(idx))
    return (name, -1)
