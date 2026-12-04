"""States, operators and observables, backed by NumPy arrays."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from ..circuit.quantumcircuit import QuantumCircuit
from ..exceptions import CircuitError
from ..sim import engine

_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def _bits(i: int, n: int) -> str:
    return format(i, f"0{n}b") if n else ""


def _fmt_c(z: complex) -> str:
    re, im = round(z.real, 6) + 0.0, round(z.imag, 6) + 0.0
    if im == 0:
        return f"{re:g}"
    if re == 0:
        return f"{im:g}j"
    return f"({re:g}{im:+g}j)"


class Statevector:
    """A pure quantum state. ``Statevector.from_label("01")``, ``Statevector(circuit)``, or from an array.

    ``data[i]`` is the amplitude of basis state ``i`` where bit k of i is qubit k (so ``"01"`` means q0 = 1).
    """

    def __init__(self, data: "Sequence[complex] | np.ndarray | QuantumCircuit"):
        if isinstance(data, QuantumCircuit):
            vec = engine.to_vector(engine.evolve(engine.zero_state(data.num_qubits), data, data.num_qubits))
        else:
            vec = np.asarray(data, dtype=complex).reshape(-1)
        n = int(round(math.log2(len(vec)))) if len(vec) else 0
        if 2 ** n != len(vec):
            raise CircuitError("A statevector's length must be a power of 2.")
        self._data = vec
        self.num_qubits = n

    @classmethod
    def from_label(cls, label: str) -> "Statevector":
        """Labels use 0, 1, +, -, r (|+i>), l (|-i>); the leftmost character is the highest qubit."""
        single = {"0": [1, 0], "1": [0, 1], "+": [1, 1], "-": [1, -1], "r": [1, 1j], "l": [1, -1j]}
        vec = np.array([1], dtype=complex)
        for ch in label:
            if ch not in single:
                raise CircuitError(f"Unknown label character '{ch}'. Use 0 1 + - r l.")
            v = np.array(single[ch], dtype=complex)
            vec = np.kron(vec, v / np.linalg.norm(v))
        return cls(vec)

    @classmethod
    def from_instruction(cls, circuit: QuantumCircuit) -> "Statevector":
        return cls(circuit)

    @property
    def data(self) -> np.ndarray:
        return self._data

    def evolve(self, other: "QuantumCircuit | Operator") -> "Statevector":
        if isinstance(other, Operator):
            return Statevector(other.data @ self._data)
        st = self._data.reshape((2,) * self.num_qubits) if self.num_qubits else self._data
        return Statevector(engine.to_vector(engine.evolve(st, other, self.num_qubits)))

    def probabilities(self, qargs: Sequence[int] | None = None) -> np.ndarray:
        p = np.abs(self._data) ** 2
        if qargs is None:
            return p
        out = np.zeros(2 ** len(qargs))
        for i, pi in enumerate(p):
            j = 0
            for k, q in enumerate(qargs):
                j |= ((i >> q) & 1) << k
            out[j] += pi
        return out

    def probabilities_dict(self, qargs: Sequence[int] | None = None, decimals: int | None = None) -> dict[str, float]:
        n = len(qargs) if qargs is not None else self.num_qubits
        p = self.probabilities(qargs)
        out = {}
        for i, v in enumerate(p):
            if v > 1e-12:
                out[_bits(i, n)] = round(float(v), decimals) if decimals is not None else float(v)
        return out

    def sample_counts(self, shots: int, seed: int | None = None, qargs: Sequence[int] | None = None) -> dict[str, int]:
        rng = np.random.default_rng(seed)
        p = self.probabilities(qargs)
        n = len(qargs) if qargs is not None else self.num_qubits
        draws = rng.choice(len(p), size=shots, p=p / p.sum())
        vals, cnt = np.unique(draws, return_counts=True)
        return {_bits(int(v), n): int(c) for v, c in sorted(zip(vals, cnt), key=lambda t: -t[1])}

    def expectation_value(self, oper: "SparsePauliOp | Operator | np.ndarray") -> complex:
        mat = oper.to_matrix() if isinstance(oper, SparsePauliOp) else oper.data if isinstance(oper, Operator) else np.asarray(oper)
        val = np.vdot(self._data, mat @ self._data)
        return complex(val) if abs(val.imag) > 1e-12 else float(val.real)

    def inner(self, other: "Statevector") -> complex:
        return complex(np.vdot(self._data, other._data))

    def equiv(self, other: "Statevector", atol: float = 1e-8) -> bool:
        """Equal up to a global phase."""
        return self.num_qubits == other.num_qubits and abs(abs(self.inner(other)) - 1) < atol

    def to_dict(self, decimals: int = 6) -> dict[str, complex]:
        return {_bits(i, self.num_qubits): complex(round(a.real, decimals), round(a.imag, decimals)) for i, a in enumerate(self._data) if abs(a) > 1e-10}

    def __eq__(self, other):
        return isinstance(other, Statevector) and np.allclose(self._data, other._data)

    def __str__(self):
        terms = [f"{_fmt_c(a)}|{_bits(i, self.num_qubits)}>" for i, a in enumerate(self._data) if abs(a) > 1e-10]
        return " + ".join(terms) or "0"

    def __repr__(self):
        return f"Statevector({self})"

    def draw(self, output: str = "text") -> str:
        if output != "text":
            raise CircuitError("Statevector.draw supports output='text' in this edition.")
        return str(self)


class DensityMatrix:
    """A (possibly mixed) state. Build from a Statevector or a circuit; use ``partial_trace`` to discard qubits."""

    def __init__(self, data: "np.ndarray | Statevector | QuantumCircuit"):
        if isinstance(data, QuantumCircuit):
            data = Statevector(data)
        if isinstance(data, Statevector):
            data = np.outer(data.data, data.data.conj())
        self._data = np.asarray(data, dtype=complex)
        self.num_qubits = int(round(math.log2(self._data.shape[0])))

    @property
    def data(self) -> np.ndarray:
        return self._data

    def probabilities(self) -> np.ndarray:
        return np.real(np.diag(self._data)).copy()

    def probabilities_dict(self) -> dict[str, float]:
        return {_bits(i, self.num_qubits): float(p) for i, p in enumerate(self.probabilities()) if p > 1e-12}

    def purity(self) -> float:
        return float(np.real(np.trace(self._data @ self._data)))

    def expectation_value(self, oper) -> float:
        mat = oper.to_matrix() if isinstance(oper, SparsePauliOp) else oper.data if isinstance(oper, Operator) else np.asarray(oper)
        return float(np.real(np.trace(self._data @ mat)))


def partial_trace(state: "Statevector | DensityMatrix", qargs: Iterable[int]) -> DensityMatrix:
    """Trace out the qubits in ``qargs``; returns the reduced density matrix of the rest."""
    rho = state if isinstance(state, DensityMatrix) else DensityMatrix(state)
    n = rho.num_qubits
    trace_out = sorted(set(qargs))
    t = rho.data.reshape((2,) * (2 * n))
    # tensor axes: 0..n-1 rows (axis 0 = highest qubit), n..2n-1 columns
    for count, q in enumerate(sorted(trace_out, reverse=True)):
        m = n - count
        ax = m - 1 - q
        t = np.trace(t, axis1=ax, axis2=ax + m)
    keep = n - len(trace_out)
    return DensityMatrix(t.reshape(2 ** keep, 2 ** keep))


def state_fidelity(a: "Statevector | DensityMatrix", b: "Statevector | DensityMatrix") -> float:
    if isinstance(a, Statevector) and isinstance(b, Statevector):
        return float(abs(a.inner(b)) ** 2)
    if isinstance(a, Statevector):
        a, b = b, a
    if isinstance(b, Statevector):
        return float(np.real(np.vdot(b.data, a.data @ b.data)))
    from numpy.linalg import eigh
    w, v = eigh(a.data)
    sq = v @ np.diag(np.sqrt(np.clip(w, 0, None))) @ v.conj().T
    ev = np.linalg.eigvalsh(sq @ b.data @ sq)
    return float(np.sum(np.sqrt(np.clip(ev, 0, None))) ** 2)


def entropy(state: "Statevector | DensityMatrix", base: float = 2) -> float:
    """Von Neumann entropy."""
    rho = state if isinstance(state, DensityMatrix) else DensityMatrix(state)
    ev = np.linalg.eigvalsh(rho.data)
    ev = ev[ev > 1e-12]
    return float(-np.sum(ev * np.log(ev)) / np.log(base))


class Operator:
    """A unitary (or general) matrix. ``Operator(circuit)`` gives the circuit's unitary (up to ~12 qubits)."""

    def __init__(self, data: "np.ndarray | QuantumCircuit"):
        if isinstance(data, QuantumCircuit):
            n = data.num_qubits
            if n > 12:
                raise CircuitError("Operator(circuit) is limited to 12 qubits.")
            cols = []
            for i in range(2 ** n):
                basis = np.zeros(2 ** n, dtype=complex)
                basis[i] = 1
                st = basis.reshape((2,) * n) if n else basis
                cols.append(engine.to_vector(engine.evolve(st, data, n, allow_final_measure=False)))
            data = np.array(cols).T
        self._data = np.asarray(data, dtype=complex)
        self.num_qubits = int(round(math.log2(self._data.shape[0])))

    @classmethod
    def from_label(cls, label: str) -> "Operator":
        m = np.array([[1]], dtype=complex)
        for ch in label:
            m = np.kron(m, _PAULI[ch])
        return cls(m)

    @property
    def data(self) -> np.ndarray:
        return self._data

    def adjoint(self) -> "Operator":
        return Operator(self._data.conj().T)

    def compose(self, other: "Operator") -> "Operator":
        """Apply self, then other."""
        return Operator(other.data @ self._data)

    def tensor(self, other: "Operator") -> "Operator":
        return Operator(np.kron(self._data, other.data))

    def is_unitary(self, atol: float = 1e-8) -> bool:
        return np.allclose(self._data @ self._data.conj().T, np.eye(len(self._data)), atol=atol)

    def equiv(self, other: "Operator | QuantumCircuit", atol: float = 1e-8) -> bool:
        """Equal up to a global phase."""
        o = other if isinstance(other, Operator) else Operator(other)
        if o.data.shape != self._data.shape:
            return False
        idx = np.unravel_index(np.argmax(np.abs(self._data)), self._data.shape)
        if abs(o.data[idx]) < atol:
            return False
        phase = self._data[idx] / o.data[idx]
        return abs(abs(phase) - 1) < atol and np.allclose(self._data, phase * o.data, atol=atol)

    def __eq__(self, other):
        return isinstance(other, Operator) and np.allclose(self._data, other.data)

    def __repr__(self):
        return f"Operator({self.num_qubits} qubits)\n{np.round(self._data, 4)}"


class SparsePauliOp:
    """A weighted sum of Pauli strings, e.g. ``SparsePauliOp.from_list([("ZZ", 1.0), ("XI", 0.5)])``.

    The rightmost character acts on qubit 0.
    """

    def __init__(self, paulis: "str | Sequence[str]", coeffs: Sequence[complex] | None = None):
        paulis = [paulis] if isinstance(paulis, str) else list(paulis)
        if not paulis:
            raise CircuitError("SparsePauliOp needs at least one Pauli string.")
        n = len(paulis[0])
        for p in paulis:
            if len(p) != n or any(ch not in "IXYZ" for ch in p):
                raise CircuitError(f"Invalid Pauli string '{p}': use I, X, Y, Z with equal lengths.")
        self.paulis = paulis
        self.coeffs = np.array(coeffs if coeffs is not None else [1.0] * len(paulis), dtype=complex)
        self.num_qubits = n

    @classmethod
    def from_list(cls, pairs: Sequence[tuple[str, complex]]) -> "SparsePauliOp":
        return cls([p for p, _ in pairs], [c for _, c in pairs])

    def to_list(self) -> list[tuple[str, complex]]:
        return list(zip(self.paulis, self.coeffs.tolist()))

    def to_matrix(self) -> np.ndarray:
        dim = 2 ** self.num_qubits
        m = np.zeros((dim, dim), dtype=complex)
        for p, c in zip(self.paulis, self.coeffs):
            m += c * Operator.from_label(p).data
        return m

    def simplify(self, atol: float = 1e-12) -> "SparsePauliOp":
        acc: dict[str, complex] = {}
        for p, c in zip(self.paulis, self.coeffs):
            acc[p] = acc.get(p, 0) + c
        kept = [(p, c) for p, c in acc.items() if abs(c) > atol] or [("I" * self.num_qubits, 0)]
        return SparsePauliOp.from_list(kept)

    def __add__(self, other: "SparsePauliOp") -> "SparsePauliOp":
        return SparsePauliOp(self.paulis + other.paulis, list(self.coeffs) + list(other.coeffs))

    def __mul__(self, k: complex) -> "SparsePauliOp":
        return SparsePauliOp(self.paulis, self.coeffs * k)

    __rmul__ = __mul__

    def __len__(self):
        return len(self.paulis)

    def __repr__(self):
        terms = ", ".join(f"('{p}', {_fmt_c(c)})" for p, c in zip(self.paulis, self.coeffs))
        return f"SparsePauliOp([{terms}])"


__all__ = ["Statevector", "DensityMatrix", "Operator", "SparsePauliOp", "partial_trace", "state_fidelity", "entropy"]
