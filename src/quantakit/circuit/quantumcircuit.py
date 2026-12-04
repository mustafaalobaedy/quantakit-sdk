"""QuantumCircuit: an ordered list of instructions on qubits and classical bits."""

from __future__ import annotations

import copy as _copy
import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from ..exceptions import CircuitError
from .gates import GATE_SPECS, INVERSES, NON_UNITARY
from .parameter import Parameter, ParameterExpression, param_sort_key


class _Register:
    prefix = "r"

    def __init__(self, size: int, name: str | None = None):
        if int(size) < 0:
            raise CircuitError("Register size must be zero or more.")
        self.size = int(size)
        self.name = name or self.prefix
        self._offset: int | None = None

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        if self._offset is None:
            raise CircuitError(f"Register '{self.name}' is not in a circuit yet.", "Pass it to QuantumCircuit(...) first.")
        if isinstance(i, slice):
            return [self._offset + k for k in range(self.size)[i]]
        if not -self.size <= i < self.size:
            raise CircuitError(f"Index {i} is out of range for register '{self.name}' of size {self.size}.")
        return self._offset + (i % self.size)

    def __iter__(self):
        return iter(self[:])

    def __repr__(self):
        return f"{type(self).__name__}({self.size}, '{self.name}')"


class QuantumRegister(_Register):
    prefix = "q"


class ClassicalRegister(_Register):
    prefix = "c"


@dataclass
class Instruction:
    name: str
    qubits: tuple[int, ...]
    clbits: tuple[int, ...] = ()
    params: list = field(default_factory=list)
    definition: "QuantumCircuit | None" = None
    label: str | None = None

    @property
    def is_parameterized(self) -> bool:
        return any(isinstance(p, ParameterExpression) and p.parameters for p in self.params)


class Gate:
    """A reusable gate. Make one from a circuit with ``circuit.to_gate()`` and add it with ``qc.append(gate, qubits)``."""

    def __init__(self, name: str, num_qubits: int, definition: "QuantumCircuit", label: str | None = None):
        self.name = name
        self.num_qubits = num_qubits
        self.definition = definition
        self.label = label or name

    def inverse(self) -> "Gate":
        return Gate(self.name + "_dg", self.num_qubits, self.definition.inverse(), (self.label or self.name) + "†")

    def __repr__(self):
        return f"Gate({self.name}, num_qubits={self.num_qubits})"


Qubits = int | Sequence[int] | range


def _as_list(q: Qubits) -> list[int]:
    if isinstance(q, (list, tuple, range)):
        return [int(x) for x in q]
    return [int(q)]


class QuantumCircuit:
    """A quantum circuit.

    ``QuantumCircuit(2)`` — 2 qubits; ``QuantumCircuit(2, 2)`` — 2 qubits and a classical register ``c`` of 2 bits;
    ``QuantumCircuit(QuantumRegister(3, "a"), ClassicalRegister(3, "m"))`` — named registers.
    """

    def __init__(self, *regs, name: str | None = None, global_phase: float = 0.0):
        self.name = name or "circuit"
        self.qregs: list[QuantumRegister] = []
        self.cregs: list[ClassicalRegister] = []
        self.data: list[Instruction] = []
        self.global_phase = global_phase
        self.metadata: dict = {}
        if len(regs) and all(isinstance(r, (int, float)) for r in regs):
            if len(regs) > 2:
                raise CircuitError("Use QuantumCircuit(num_qubits) or QuantumCircuit(num_qubits, num_clbits).")
            if int(regs[0]):
                self.add_register(QuantumRegister(int(regs[0]), "q"))
            if len(regs) == 2 and int(regs[1]):
                self.add_register(ClassicalRegister(int(regs[1]), "c"))
        else:
            for r in regs:
                self.add_register(r)

    # ───────────── registers & sizes ─────────────
    def add_register(self, reg: _Register) -> None:
        if isinstance(reg, QuantumRegister):
            reg._offset = self.num_qubits
            self.qregs.append(reg)
        elif isinstance(reg, ClassicalRegister):
            if any(r.name == reg.name for r in self.cregs):
                raise CircuitError(f"A classical register named '{reg.name}' already exists.")
            reg._offset = self.num_clbits
            self.cregs.append(reg)
        else:
            raise CircuitError(f"Expected a QuantumRegister or ClassicalRegister, got {reg!r}.")

    @property
    def num_qubits(self) -> int:
        return sum(r.size for r in self.qregs)

    @property
    def num_clbits(self) -> int:
        return sum(r.size for r in self.cregs)

    def width(self) -> int:
        return self.num_qubits + self.num_clbits

    def __len__(self):
        return len(self.data)

    # ───────────── appending ─────────────
    def _check_qubits(self, qs: list[int]) -> tuple[int, ...]:
        n = self.num_qubits
        for q in qs:
            if not 0 <= q < n:
                raise CircuitError(f"Qubit {q} does not exist; this circuit has {n} qubit(s) (0..{n - 1}).")
        if len(set(qs)) != len(qs):
            raise CircuitError(f"A gate can't use the same qubit twice: {qs}.")
        return tuple(qs)

    def _gate(self, name: str, params: list, *qargs: Qubits) -> "QuantumCircuit":
        spec = GATE_SPECS[name]
        if spec.num_qubits == 1 and len(qargs) == 1 and isinstance(qargs[0], (list, tuple, range)):
            for q in _as_list(qargs[0]):  # broadcast: qc.h([0, 1, 2])
                self._gate(name, params, q)
            return self
        qs = [int(q) for q in qargs]
        if len(qs) != spec.num_qubits:
            raise CircuitError(f"{name} acts on {spec.num_qubits} qubit(s); got {len(qs)}.")
        for p in params:
            if not isinstance(p, (int, float, ParameterExpression)):
                raise CircuitError(f"Gate parameter must be a number or Parameter, got {p!r}.")
        self.data.append(Instruction(name, self._check_qubits(qs), (), [p if isinstance(p, ParameterExpression) else float(p) for p in params]))
        return self

    def append(self, gate: "Gate | QuantumCircuit | Instruction", qargs: Qubits, cargs: Qubits = ()) -> "QuantumCircuit":
        """Append a custom gate (from ``to_gate()``), a circuit, or an instruction on the given qubits."""
        qs = _as_list(qargs)
        if isinstance(gate, QuantumCircuit):
            gate = gate.to_gate()
        if isinstance(gate, Gate):
            if len(qs) != gate.num_qubits:
                raise CircuitError(f"Gate '{gate.name}' acts on {gate.num_qubits} qubit(s); got {len(qs)}.")
            self.data.append(Instruction(gate.name, self._check_qubits(qs), (), [], gate.definition, gate.label))
        elif isinstance(gate, Instruction):
            self.data.append(Instruction(gate.name, self._check_qubits(qs), tuple(_as_list(cargs)), list(gate.params), gate.definition, gate.label))
        else:
            raise CircuitError(f"Can't append {gate!r}.")
        return self

    # 1-qubit gates
    def id(self, q): return self._gate("id", [], q)
    def x(self, q): return self._gate("x", [], q)
    def y(self, q): return self._gate("y", [], q)
    def z(self, q): return self._gate("z", [], q)
    def h(self, q): return self._gate("h", [], q)
    def s(self, q): return self._gate("s", [], q)
    def sdg(self, q): return self._gate("sdg", [], q)
    def sx(self, q): return self._gate("sx", [], q)
    def sxdg(self, q): return self._gate("sxdg", [], q)
    def t(self, q): return self._gate("t", [], q)
    def tdg(self, q): return self._gate("tdg", [], q)
    def p(self, lam, q): return self._gate("p", [lam], q)
    def rx(self, theta, q): return self._gate("rx", [theta], q)
    def ry(self, theta, q): return self._gate("ry", [theta], q)
    def rz(self, theta, q): return self._gate("rz", [theta], q)
    def u(self, theta, phi, lam, q): return self._gate("u", [theta, phi, lam], q)
    # 2-qubit gates
    def cx(self, control, target): return self._gate("cx", [], control, target)
    def cnot(self, control, target): return self.cx(control, target)
    def cy(self, control, target): return self._gate("cy", [], control, target)
    def cz(self, control, target): return self._gate("cz", [], control, target)
    def ch(self, control, target): return self._gate("ch", [], control, target)
    def cp(self, lam, control, target): return self._gate("cp", [lam], control, target)
    def crx(self, theta, control, target): return self._gate("crx", [theta], control, target)
    def cry(self, theta, control, target): return self._gate("cry", [theta], control, target)
    def crz(self, theta, control, target): return self._gate("crz", [theta], control, target)
    def swap(self, a, b): return self._gate("swap", [], a, b)
    def iswap(self, a, b): return self._gate("iswap", [], a, b)
    def rxx(self, theta, a, b): return self._gate("rxx", [theta], a, b)
    def ryy(self, theta, a, b): return self._gate("ryy", [theta], a, b)
    def rzz(self, theta, a, b): return self._gate("rzz", [theta], a, b)
    # 3-qubit gates
    def ccx(self, c1, c2, target): return self._gate("ccx", [], c1, c2, target)
    def toffoli(self, c1, c2, target): return self.ccx(c1, c2, target)
    def cswap(self, control, a, b): return self._gate("cswap", [], control, a, b)
    def fredkin(self, control, a, b): return self.cswap(control, a, b)

    def mcx(self, controls: Sequence[int], target: int) -> "QuantumCircuit":
        """Multi-controlled X, built from Toffolis with no extra qubits needed for up to 2 controls."""
        cs = _as_list(controls)
        if len(cs) == 1:
            return self.cx(cs[0], target)
        if len(cs) == 2:
            return self.ccx(cs[0], cs[1], target)
        # Multi-controlled X via controlled phase ladder (exact, no ancillas): H · C^n(P(pi)) · H
        self.h(target)
        self._mcp(math.pi, cs, target)
        self.h(target)
        return self

    def _mcp(self, lam: float, controls: list[int], target: int) -> None:
        # Gray-code construction of a multi-controlled phase gate.
        n = len(controls)
        qs = controls + [target]
        angle = lam / (2 ** n)
        for i in range(1, 2 ** (n + 1)):
            gray = i ^ (i >> 1)
            prev = (i - 1) ^ ((i - 1) >> 1)
            changed = (gray ^ prev).bit_length() - 1
            ones = bin(gray).count("1")
            # parity of all set bits onto the highest set bit
            bits = [k for k in range(n + 1) if gray >> k & 1]
            hi = bits[-1]
            for k in bits[:-1]:
                self.cx(qs[k], qs[hi])
            self.p(angle if ones % 2 else -angle, qs[hi])
            for k in reversed(bits[:-1]):
                self.cx(qs[k], qs[hi])
            _ = changed

    # non-unitary
    def measure(self, qubit: Qubits, clbit: Qubits) -> "QuantumCircuit":
        qs, cs = _as_list(qubit), _as_list(clbit)
        if len(qs) != len(cs):
            raise CircuitError("measure() needs the same number of qubits and classical bits.")
        if not self.cregs:
            raise CircuitError("This circuit has no classical bits.", "Use QuantumCircuit(n, n), or call measure_all().")
        for q, c in zip(qs, cs):
            if not 0 <= c < self.num_clbits:
                raise CircuitError(f"Classical bit {c} does not exist; this circuit has {self.num_clbits}.")
            self.data.append(Instruction("measure", self._check_qubits([q]), (c,)))
        return self

    def measure_all(self, add_bits: bool = True) -> "QuantumCircuit":
        """Measure every qubit into a new classical register named ``meas`` (after a barrier)."""
        n = self.num_qubits
        if add_bits:
            reg = ClassicalRegister(n, "meas")
            self.add_register(reg)
            start = reg._offset
        else:
            if self.num_clbits < n:
                raise CircuitError("Not enough classical bits for measure_all(add_bits=False).")
            start = 0
        self.barrier()
        for q in range(n):
            self.data.append(Instruction("measure", (q,), (start + q,)))
        return self

    def reset(self, qubit: Qubits) -> "QuantumCircuit":
        for q in _as_list(qubit):
            self.data.append(Instruction("reset", self._check_qubits([q])))
        return self

    def barrier(self, *qubits) -> "QuantumCircuit":
        qs = [q for arg in qubits for q in _as_list(arg)] or list(range(self.num_qubits))
        if qs:
            self.data.append(Instruction("barrier", self._check_qubits(qs)))
        return self

    # ───────────── whole-circuit operations ─────────────
    def copy(self, name: str | None = None) -> "QuantumCircuit":
        c = _copy.deepcopy(self)
        if name:
            c.name = name
        return c

    def to_gate(self, label: str | None = None) -> Gate:
        """Wrap this (unitary) circuit as a reusable gate."""
        if any(i.name in ("measure", "reset") for i in self.data):
            raise CircuitError("Only unitary circuits can become gates (remove measure/reset).")
        return Gate(label or self.name, self.num_qubits, self.copy(), label or self.name)

    to_instruction = to_gate

    def inverse(self) -> "QuantumCircuit":
        """The adjoint circuit: gates reversed and inverted."""
        out = QuantumCircuit(*[_clone_reg(r) for r in self.qregs], *[_clone_reg(r) for r in self.cregs], name=self.name + "_dg")
        out.global_phase = -self.global_phase
        for ins in reversed(self.data):
            if ins.name in ("measure", "reset"):
                raise CircuitError("Can't invert a circuit with measurements or resets.", "Use remove_final_measurements() first.")
            if ins.name == "barrier":
                out.data.append(Instruction("barrier", ins.qubits))
            elif ins.definition is not None:
                out.data.append(Instruction(ins.name + "_dg", ins.qubits, (), [], ins.definition.inverse(), (ins.label or ins.name) + "†"))
            elif ins.name == "iswap":
                out.data.extend(Instruction("iswap", ins.qubits) for _ in range(3))  # iswap^4 = I
            else:
                name, rule = INVERSES[ins.name]
                if rule == "neg":
                    params = [-p for p in ins.params]
                elif rule == "u":
                    th, ph, la = ins.params
                    params = [-th, -la, -ph]
                else:
                    params = list(ins.params)
                out.data.append(Instruction(name, ins.qubits, (), params))
        return out

    def power(self, n: int) -> "QuantumCircuit":
        """Repeat the circuit n times (n < 0 repeats the inverse)."""
        base = self if n >= 0 else self.inverse()
        out = QuantumCircuit(*[_clone_reg(r) for r in self.qregs], *[_clone_reg(r) for r in self.cregs], name=f"{self.name}^{n}")
        for _ in range(abs(n)):
            out.data.extend(_copy.deepcopy(base.data))
        return out

    def repeat(self, n: int) -> "QuantumCircuit":
        return self.power(n)

    def compose(self, other: "QuantumCircuit", qubits: Qubits | None = None, clbits: Qubits | None = None,
                front: bool = False, inplace: bool = False) -> "QuantumCircuit | None":
        """Append ``other`` onto these qubits (default: the first ``other.num_qubits``)."""
        qmap = _as_list(qubits) if qubits is not None else list(range(other.num_qubits))
        cmap = _as_list(clbits) if clbits is not None else list(range(other.num_clbits))
        if len(qmap) != other.num_qubits or max(qmap, default=-1) >= self.num_qubits:
            raise CircuitError(f"compose: need {other.num_qubits} qubit(s) within 0..{self.num_qubits - 1}.")
        if len(cmap) != other.num_clbits or max(cmap, default=-1) >= self.num_clbits:
            raise CircuitError(f"compose: need {other.num_clbits} classical bit(s) within this circuit.")
        target = self if inplace else self.copy()
        new = [Instruction(i.name, tuple(qmap[q] for q in i.qubits), tuple(cmap[c] for c in i.clbits), list(i.params), i.definition, i.label) for i in other.data]
        target.data = new + target.data if front else target.data + new
        target.global_phase += other.global_phase
        return None if inplace else target

    def tensor(self, other: "QuantumCircuit") -> "QuantumCircuit":
        """``self ⊗ other``: ``other`` on the low qubits, ``self`` on the high qubits."""
        out = QuantumCircuit(self.num_qubits + other.num_qubits, self.num_clbits + other.num_clbits)
        out.compose(other, range(other.num_qubits), range(other.num_clbits), inplace=True)
        out.compose(self, range(other.num_qubits, out.num_qubits), range(other.num_clbits, out.num_clbits), inplace=True)
        return out

    def remove_final_measurements(self, inplace: bool = True) -> "QuantumCircuit | None":
        target = self if inplace else self.copy()
        while target.data and target.data[-1].name in ("measure", "barrier"):
            target.data.pop()
        target.cregs = [r for r in target.cregs if r.name != "meas"]
        return None if inplace else target

    # ───────────── parameters ─────────────
    @property
    def parameters(self) -> list[Parameter]:
        ps: set[Parameter] = set()
        for ins in self.data:
            for p in ins.params:
                if isinstance(p, ParameterExpression):
                    ps |= p.parameters
            if ins.definition is not None:
                ps |= set(ins.definition.parameters)
        return sorted(ps, key=param_sort_key)

    @property
    def num_parameters(self) -> int:
        return len(self.parameters)

    def assign_parameters(self, values: Mapping | Sequence[float], inplace: bool = False) -> "QuantumCircuit | None":
        """Bind parameters, from a dict ``{param: value}`` or a list in ``circuit.parameters`` order."""
        params = self.parameters
        if isinstance(values, Mapping):
            mapping = {}
            for k, v in values.items():
                if hasattr(k, "__iter__") and not isinstance(k, (str, Parameter)):  # ParameterVector -> list
                    for kk, vv in zip(k, v):
                        mapping[kk] = vv
                else:
                    mapping[k] = v
        else:
            vals = list(values)
            if len(vals) != len(params):
                raise CircuitError(f"Expected {len(params)} values (for {', '.join(p.name for p in params)}); got {len(vals)}.")
            mapping = dict(zip(params, vals))
        target = self if inplace else self.copy()
        for ins in target.data:
            ins.params = [p.bind(mapping) if isinstance(p, ParameterExpression) else p for p in ins.params]
            if ins.definition is not None:
                ins.definition.assign_parameters(mapping, inplace=True)
        return None if inplace else target

    # ───────────── properties ─────────────
    def size(self) -> int:
        return sum(1 for i in self.data if i.name != "barrier")

    def depth(self) -> int:
        level = [0] * (self.num_qubits + self.num_clbits)
        for ins in self.data:
            if ins.name == "barrier":
                continue
            wires = list(ins.qubits) + [self.num_qubits + c for c in ins.clbits]
            d = max(level[w] for w in wires) + 1
            for w in wires:
                level[w] = d
        return max(level, default=0)

    def count_ops(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ins in self.data:
            counts[ins.name] = counts.get(ins.name, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    def num_nonlocal_gates(self) -> int:
        return sum(1 for i in self.data if len(i.qubits) > 1 and i.name not in NON_UNITARY)

    # ───────────── output ─────────────
    def draw(self, output: str = "text", ascii: bool | None = None) -> "str":
        """Text diagram of the circuit (``print(qc.draw())``). ``output="mpl"`` needs matplotlib.

        ``ascii=True`` forces plain ASCII; by default it is chosen automatically for consoles that can't show Unicode.
        """
        from .drawer import draw_text, draw_mpl
        if output == "text":
            return draw_text(self, ascii)
        if output == "mpl":
            return draw_mpl(self)
        raise CircuitError(f"Unknown output '{output}'. Use 'text' or 'mpl'.")

    def __str__(self) -> str:
        from .drawer import draw_text
        return draw_text(self)

    def __repr__(self) -> str:
        return f"<QuantumCircuit '{self.name}' qubits={self.num_qubits} clbits={self.num_clbits} ops={len(self.data)}>"

    def __eq__(self, other) -> bool:
        if not isinstance(other, QuantumCircuit):
            return NotImplemented
        from ..quantum_info import Operator
        if self.num_qubits != other.num_qubits:
            return False
        return Operator(self).equiv(Operator(other))


def _clone_reg(r: _Register) -> _Register:
    return type(r)(r.size, r.name)
