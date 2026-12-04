"""Ready-made circuits: Bell, GHZ, QFT, Grover operator, phase estimation and a layered ansatz."""

from __future__ import annotations

import math
from typing import Iterable

from .quantumcircuit import QuantumCircuit
from .parameter import ParameterVector


def bell_state() -> QuantumCircuit:
    qc = QuantumCircuit(2, name="bell")
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz_state(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, name=f"ghz{n}")
    qc.h(0)
    for k in range(n - 1):
        qc.cx(k, k + 1)
    return qc


def qft(n: int, inverse: bool = False, do_swaps: bool = True) -> QuantumCircuit:
    """Quantum Fourier transform on n qubits (qubit 0 = least significant)."""
    qc = QuantumCircuit(n, name="qft")
    for j in reversed(range(n)):
        qc.h(j)
        for k in reversed(range(j)):
            qc.cp(math.pi / 2 ** (j - k), k, j)
    if do_swaps:
        for k in range(n // 2):
            qc.swap(k, n - 1 - k)
    if inverse:
        qc = qc.inverse()
        qc.name = "iqft"
    return qc


def phase_oracle(n: int, marked: Iterable[str]) -> QuantumCircuit:
    """Flips the phase of each marked bit string (written q[n-1]…q0)."""
    qc = QuantumCircuit(n, name="oracle")
    for bits in marked:
        if len(bits) != n:
            raise ValueError(f"Marked state '{bits}' must have {n} bits.")
        zeros = [n - 1 - i for i, b in enumerate(bits) if b == "0"]
        if zeros:
            qc.x(zeros)
        if n == 1:
            qc.z(0)
        else:
            qc.h(n - 1)
            qc.mcx(list(range(n - 1)), n - 1)
            qc.h(n - 1)
        if zeros:
            qc.x(zeros)
    return qc


def diffuser(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n, name="diffuser")
    qc.h(range(n))
    qc.append(phase_oracle(n, ["0" * n]).to_gate("reflect0"), range(n))
    qc.h(range(n))
    return qc


def grover_operator(oracle: QuantumCircuit) -> QuantumCircuit:
    n = oracle.num_qubits
    qc = QuantumCircuit(n, name="grover_op")
    qc.compose(oracle, inplace=True)
    qc.compose(diffuser(n), inplace=True)
    return qc


def grover(n: int, marked: Iterable[str], iterations: int | None = None, measure: bool = True) -> QuantumCircuit:
    marked = list(marked)
    if iterations is None:
        iterations = max(1, int(math.floor(math.pi / 4 * math.sqrt(2 ** n / len(marked)))))
    qc = QuantumCircuit(n, name="grover")
    qc.h(range(n))
    op = grover_operator(phase_oracle(n, marked))
    for _ in range(iterations):
        qc.compose(op, inplace=True)
    if measure:
        qc.measure_all()
    return qc


def real_amplitudes(n: int, reps: int = 2, prefix: str = "θ") -> QuantumCircuit:
    """Hardware-efficient ansatz: RY layers with a CX ladder."""
    theta = ParameterVector(prefix, n * (reps + 1))
    qc = QuantumCircuit(n, name="real_amplitudes")
    k = 0
    for r in range(reps + 1):
        for q in range(n):
            qc.ry(theta[k], q)
            k += 1
        if r < reps:
            for q in range(n - 1):
                qc.cx(q, q + 1)
    return qc


def phase_estimation(num_eval: int, unitary: QuantumCircuit) -> QuantumCircuit:
    """QPE: ``num_eval`` counting qubits (low qubits) then the unitary's qubits."""
    m = unitary.num_qubits
    qc = QuantumCircuit(num_eval + m, name="qpe")
    qc.h(range(num_eval))
    gate = unitary.to_gate("U")
    for k in range(num_eval):
        ctrl = _controlled(unitary).power(2 ** k)
        qc.compose(ctrl, [k] + list(range(num_eval, num_eval + m)), inplace=True)
    qc.compose(qft(num_eval, inverse=True), range(num_eval), inplace=True)
    _ = gate
    return qc


def _controlled(u: QuantumCircuit) -> QuantumCircuit:
    """Single-control version of a circuit built from gates that have controlled forms (phase-type gates)."""
    m = u.num_qubits
    out = QuantumCircuit(m + 1, name=f"c-{u.name}")
    for ins in u.data:
        q = [x + 1 for x in ins.qubits]
        if ins.name in ("p", "rz") and len(q) == 1:
            if ins.name == "p":
                out.cp(ins.params[0], 0, q[0])
            else:
                out.crz(ins.params[0], 0, q[0])
        elif ins.name in ("x", "y", "z", "h") and len(q) == 1:
            getattr(out, "c" + ins.name)(0, q[0])
        elif ins.name == "cx":
            out.ccx(0, q[0], q[1])
        elif ins.name == "s":
            out.cp(math.pi / 2, 0, q[0])
        elif ins.name == "t":
            out.cp(math.pi / 4, 0, q[0])
        else:
            raise ValueError(f"phase_estimation: can't control gate '{ins.name}' in this edition.")
    return out
