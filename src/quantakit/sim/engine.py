"""NumPy statevector engine. Qubit 0 is the least-significant bit of every basis index (little-endian)."""

from __future__ import annotations

import cmath
from typing import Iterator

import numpy as np

from ..circuit.gates import gate_matrix
from ..circuit.quantumcircuit import QuantumCircuit, Instruction
from ..circuit.parameter import ParameterExpression
from ..exceptions import CircuitError

MAX_QUBITS = 26


def flatten(qc: QuantumCircuit, qmap: tuple[int, ...] | None = None) -> Iterator[Instruction]:
    """Yield primitive instructions, expanding custom gates (``to_gate``) recursively."""
    for ins in qc.data:
        qs = tuple(qmap[q] for q in ins.qubits) if qmap else ins.qubits
        if ins.definition is not None:
            yield from flatten(ins.definition, qs)
        else:
            yield Instruction(ins.name, qs, ins.clbits, ins.params)


def total_phase(qc: QuantumCircuit) -> float:
    ph = float(qc.global_phase)
    for ins in qc.data:
        if ins.definition is not None:
            ph += total_phase(ins.definition)
    return ph


def numeric(params) -> list[float]:
    out = []
    for p in params:
        if isinstance(p, ParameterExpression):
            out.append(float(p))  # raises a helpful CircuitError if unbound
        else:
            out.append(float(p))
    return out


def zero_state(n: int) -> np.ndarray:
    if n > MAX_QUBITS:
        raise CircuitError(f"The local simulator handles up to {MAX_QUBITS} qubits; this circuit has {n}.")
    st = np.zeros((2,) * n if n else (1,), dtype=complex)
    st.flat[0] = 1.0
    return st


def apply_matrix(state: np.ndarray, u: np.ndarray, qubits: tuple[int, ...], n: int) -> np.ndarray:
    """Apply a k-qubit matrix (first listed qubit = most significant) to an n-qubit state tensor."""
    k = len(qubits)
    axes = [n - 1 - q for q in qubits]  # tensor axis 0 is the highest qubit
    ut = u.reshape((2,) * (2 * k))
    out = np.tensordot(ut, state, axes=(list(range(k, 2 * k)), axes))
    return np.moveaxis(out, list(range(k)), axes)


def evolve(state: np.ndarray, qc: QuantumCircuit, n: int, allow_final_measure: bool = True) -> np.ndarray:
    measured: set[int] = set()
    for ins in flatten(qc):
        if ins.name == "barrier":
            continue
        if ins.name == "measure":
            if not allow_final_measure:
                raise CircuitError("This operation needs a circuit without measurements.")
            measured.add(ins.qubits[0])
            continue
        if ins.name == "reset":
            raise CircuitError("reset() can't be represented in a statevector.", "Run the circuit with Sampler instead.")
        if measured & set(ins.qubits):
            raise CircuitError("A gate acts on a qubit after it was measured.", "Run mid-circuit measurements with Sampler.")
        state = apply_matrix(state, gate_matrix(ins.name, numeric(ins.params)), ins.qubits, n)
    ph = total_phase(qc)
    return state * cmath.exp(1j * ph) if ph else state


def to_vector(state: np.ndarray) -> np.ndarray:
    return state.reshape(-1)


def _is_terminal(qc_flat: list[Instruction]) -> bool:
    """True if no gate or reset touches a qubit after it was measured (fast sampling path)."""
    measured: set[int] = set()
    for ins in qc_flat:
        if ins.name == "measure":
            measured.add(ins.qubits[0])
        elif ins.name == "barrier":
            continue
        elif ins.name == "reset" or measured & set(ins.qubits):
            return False
    return True


def sample_clbits(qc: QuantumCircuit, shots: int, seed: int | None = None, readout_error: float = 0.0) -> np.ndarray:
    """Run ``shots`` shots and return an int array of classical-register values (bit c = classical bit c)."""
    n = qc.num_qubits
    rng = np.random.default_rng(seed)
    ops = list(flatten(qc))
    clbits = np.zeros(shots, dtype=np.int64)
    if _is_terminal(ops):
        state = zero_state(n)
        for ins in ops:
            if ins.name in ("measure", "barrier"):
                continue
            state = apply_matrix(state, gate_matrix(ins.name, numeric(ins.params)), ins.qubits, n)
        probs = np.abs(to_vector(state)) ** 2
        probs = probs / probs.sum()
        outcomes = rng.choice(len(probs), size=shots, p=probs)
        for ins in ops:
            if ins.name == "measure":
                q, c = ins.qubits[0], ins.clbits[0]
                bit = (outcomes >> q) & 1
                if readout_error:
                    flip = rng.random(shots) < readout_error
                    bit = bit ^ flip
                clbits = (clbits & ~(1 << c)) | (bit.astype(np.int64) << c)
        return clbits
    # Trajectory path: mid-circuit measurement and reset, one shot at a time.
    for s in range(shots):
        state = zero_state(n)
        reg = 0
        for ins in ops:
            if ins.name == "barrier":
                continue
            if ins.name in ("measure", "reset"):
                q = ins.qubits[0]
                ax = n - 1 - q
                p1 = float(np.sum(np.abs(np.take(state, 1, axis=ax)) ** 2))
                bit = int(rng.random() < p1)
                keep = np.take(state, bit, axis=ax)
                norm = np.sqrt(p1 if bit else 1 - p1) or 1.0
                state = np.zeros_like(state)
                idx = [slice(None)] * n
                target_bit = 0 if ins.name == "reset" else bit
                idx[ax] = target_bit
                state[tuple(idx)] = keep / norm
                if ins.name == "measure":
                    rb = bit ^ int(readout_error and rng.random() < readout_error)
                    c = ins.clbits[0]
                    reg = (reg & ~(1 << c)) | (rb << c)
                continue
            state = apply_matrix(state, gate_matrix(ins.name, numeric(ins.params)), ins.qubits, n)
        clbits[s] = reg
    return clbits
