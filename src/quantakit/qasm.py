"""OpenQASM 2.0 / 3.0 import and export for the standard gate library."""

from __future__ import annotations

import ast
import math
import operator
import re

from .circuit.quantumcircuit import QuantumCircuit, QuantumRegister, ClassicalRegister
from .circuit.parameter import ParameterExpression
from .circuit.gates import GATE_SPECS
from .exceptions import CircuitError
from .sim.engine import flatten

_QASM3_NAME = {"sxdg": "sxdg", "iswap": "iswap", "id": "id"}


def _angle(p) -> str:
    if isinstance(p, ParameterExpression) and p.parameters:
        raise CircuitError("Bind all parameters before exporting to OpenQASM.", "Use circuit.assign_parameters(...).")
    v = float(p)
    for k, s in [(1, "pi"), (0.5, "pi/2"), (0.25, "pi/4"), (0.125, "pi/8"), (-1, "-pi"), (-0.5, "-pi/2"), (-0.25, "-pi/4"), (2, "2*pi"), (0.75, "3*pi/4"), (1.5, "3*pi/2")]:
        if abs(v - k * math.pi) < 1e-12:
            return s
    return repr(v)


def _reg_names(qc: QuantumCircuit):
    qnames = []
    for r in qc.qregs:
        qnames += [f"{r.name}[{i}]" for i in range(r.size)]
    cnames = []
    for r in qc.cregs:
        cnames += [f"{r.name}[{i}]" for i in range(r.size)]
    return qnames, cnames


def _dumps(qc: QuantumCircuit, version: int) -> str:
    qn, cn = _reg_names(qc)
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";'] if version == 3 else ["OPENQASM 2.0;", 'include "qelib1.inc";']
    for r in qc.qregs:
        lines.append(f"qubit[{r.size}] {r.name};" if version == 3 else f"qreg {r.name}[{r.size}];")
    for r in qc.cregs:
        lines.append(f"bit[{r.size}] {r.name};" if version == 3 else f"creg {r.name}[{r.size}];")
    for ins in flatten(qc):
        qs = ", ".join(qn[q] for q in ins.qubits)
        if ins.name == "measure":
            c = cn[ins.clbits[0]]
            lines.append(f"{c} = measure {qs};" if version == 3 else f"measure {qs} -> {c};")
        elif ins.name in ("barrier", "reset"):
            lines.append(f"{ins.name} {qs};")
        else:
            name = ins.name
            if version == 2 and name == "p":
                name = "u1"
            if version == 2 and name == "u":
                name = "u3"
            params = f"({', '.join(_angle(p) for p in ins.params)})" if ins.params else ""
            lines.append(f"{name}{params} {qs};")
    return "\n".join(lines) + "\n"


_ALLOWED_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}


def _eval_angle(expr: str) -> float:
    expr = expr.replace("π", "pi").strip()

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in ("pi", "tau", "e"):
            return {"pi": math.pi, "tau": 2 * math.pi, "e": math.e}[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BIN:
            return _ALLOWED_BIN[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError(expr)

    try:
        return ev(ast.parse(expr, mode="eval"))
    except Exception as e:
        raise CircuitError(f"Can't read the angle '{expr}'.") from e


def loads(text: str) -> QuantumCircuit:
    """Parse OpenQASM 2.0 or 3.0 (standard gates, measure, reset, barrier)."""
    qregs: dict[str, QuantumRegister] = {}
    cregs: dict[str, ClassicalRegister] = {}
    qc: QuantumCircuit | None = None
    body = re.sub(r"//.*", "", text)
    stmts = [s.strip() for s in body.split(";") if s.strip()]

    def circuit() -> QuantumCircuit:
        nonlocal qc
        if qc is None:
            qc = QuantumCircuit(*qregs.values(), *cregs.values())
        return qc

    def ref(token: str, regs: dict) -> list[int]:
        token = token.strip()
        m = re.fullmatch(r"(\w+)\[(\d+)\]", token)
        if m:
            if m.group(1) not in regs:
                raise CircuitError(f"Unknown register '{m.group(1)}'.")
            return [regs[m.group(1)][int(m.group(2))]]
        if token in regs:
            return list(regs[token])
        raise CircuitError(f"Can't read operand '{token}'.")

    for line_no, st in enumerate(stmts, 1):
        if re.match(r"^OPENQASM\s+[23]", st) or st.startswith("include"):
            continue
        m = re.fullmatch(r"qubit\[(\d+)\]\s+(\w+)|qreg\s+(\w+)\[(\d+)\]", st)
        if m:
            size, name = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
            if qc is not None:
                raise CircuitError("Declare all registers before the first operation.")
            qregs[name] = QuantumRegister(int(size), name)
            continue
        m = re.fullmatch(r"bit\[(\d+)\]\s+(\w+)|creg\s+(\w+)\[(\d+)\]", st)
        if m:
            size, name = (m.group(1), m.group(2)) if m.group(1) else (m.group(4), m.group(3))
            if qc is not None:
                raise CircuitError("Declare all registers before the first operation.")
            cregs[name] = ClassicalRegister(int(size), name)
            continue
        c = circuit()
        m = re.fullmatch(r"(\S+)\s*=\s*measure\s+(\S+)", st) or re.fullmatch(r"measure\s+(\S+)\s*->\s*(\S+)", st)
        if m:
            if st.startswith("measure"):
                qs, cs = ref(m.group(1), qregs), ref(m.group(2), cregs)
            else:
                cs, qs = ref(m.group(1), cregs), ref(m.group(2), qregs)
            c.measure(qs, cs)
            continue
        m = re.fullmatch(r"(barrier|reset)\s+(.+)", st)
        if m:
            qs = [q for t in m.group(2).split(",") for q in ref(t, qregs)]
            c.barrier(qs) if m.group(1) == "barrier" else c.reset(qs)
            continue
        m = re.fullmatch(r"(\w+)\s*(?:\(([^)]*)\))?\s+(.+)", st)
        if not m:
            raise CircuitError(f"Statement {line_no}: can't read '{st}'.")
        name = {"cnot": "cx", "u1": "p", "u3": "u", "phase": "p", "cphase": "cp"}.get(m.group(1).lower(), m.group(1).lower())
        if name == "u2":
            phi, lam = (_eval_angle(x) for x in m.group(2).split(","))
            name, params = "u", [math.pi / 2, phi, lam]
        else:
            params = [_eval_angle(x) for x in m.group(2).split(",")] if m.group(2) else []
        if name not in GATE_SPECS:
            raise CircuitError(f"Statement {line_no}: unknown gate '{m.group(1)}'.")
        operands = [ref(t, qregs) for t in m.group(3).split(",")]
        width = max(len(o) for o in operands)
        for k in range(width):  # broadcast over whole registers
            qs = [o[k] if len(o) > 1 else o[0] for o in operands]
            c._gate(name, params, *qs)
    return circuit()


def dumps(circuit: QuantumCircuit) -> str:
    """OpenQASM 3.0 text."""
    return _dumps(circuit, 3)


def dumps2(circuit: QuantumCircuit) -> str:
    """OpenQASM 2.0 text (gates outside qelib1 may not load in older tools)."""
    return _dumps(circuit, 2)


class _Namespace:
    def __init__(self, version: int):
        self.version = version

    def dumps(self, circuit: QuantumCircuit) -> str:
        return _dumps(circuit, self.version)

    def loads(self, text: str) -> QuantumCircuit:
        return loads(text)


qasm3 = _Namespace(3)
qasm2 = _Namespace(2)

__all__ = ["dumps", "dumps2", "loads", "qasm2", "qasm3"]
