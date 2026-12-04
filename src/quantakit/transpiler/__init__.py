"""Transpiler: rewrite circuits into a backend's native gates, with light optimisation.

Levels: 0 = translate only; 1 = also cancel adjacent inverse gates; 2 (default for cloud) and 3 = also merge runs of
single-qubit gates into the fewest native gates. All-to-all connectivity is assumed in this edition (no SWAP routing).
"""

from __future__ import annotations

import cmath
import math
from typing import Sequence

import numpy as np

from ..circuit.gates import gate_matrix
from ..circuit.quantumcircuit import QuantumCircuit, Instruction
from ..circuit.parameter import ParameterExpression
from ..exceptions import TranspilerError, IsaError
from ..sim.engine import flatten

PI = math.pi

# Rules that rewrite a gate into simpler gates. Each returns a list of (name, qubits, params).
def _rules(name: str, q: tuple[int, ...], p: list):
    a = q[0]
    if name == "cz": c, t = q; return [("h", (t,), []), ("cx", (c, t), []), ("h", (t,), [])]
    if name == "cy": c, t = q; return [("sdg", (t,), []), ("cx", (c, t), []), ("s", (t,), [])]
    if name == "ch":
        c, t = q
        return [("s", (t,), []), ("h", (t,), []), ("t", (t,), []), ("cx", (c, t), []), ("tdg", (t,), []), ("h", (t,), []), ("sdg", (t,), [])]
    if name == "cp":
        c, t = q; l = p[0]
        return [("p", (c,), [l / 2]), ("cx", (c, t), []), ("p", (t,), [-l / 2]), ("cx", (c, t), []), ("p", (t,), [l / 2])]
    if name == "crz":
        c, t = q; th = p[0]
        return [("rz", (t,), [th / 2]), ("cx", (c, t), []), ("rz", (t,), [-th / 2]), ("cx", (c, t), [])]
    if name == "cry":
        c, t = q; th = p[0]
        return [("ry", (t,), [th / 2]), ("cx", (c, t), []), ("ry", (t,), [-th / 2]), ("cx", (c, t), [])]
    if name == "crx":
        c, t = q; th = p[0]
        return [("h", (t,), []), ("rz", (t,), [th / 2]), ("cx", (c, t), []), ("rz", (t,), [-th / 2]), ("cx", (c, t), []), ("h", (t,), [])]
    if name == "swap":
        x, y = q
        return [("cx", (x, y), []), ("cx", (y, x), []), ("cx", (x, y), [])]
    if name == "iswap":
        x, y = q
        return [("s", (x,), []), ("s", (y,), []), ("h", (x,), []), ("cx", (x, y), []), ("cx", (y, x), []), ("h", (y,), [])]
    if name == "rzz":
        x, y = q
        return [("cx", (x, y), []), ("rz", (y,), [p[0]]), ("cx", (x, y), [])]
    if name == "rxx":
        x, y = q
        return [("h", (x,), []), ("h", (y,), []), ("cx", (x, y), []), ("rz", (y,), [p[0]]), ("cx", (x, y), []), ("h", (x,), []), ("h", (y,), [])]
    if name == "ryy":
        x, y = q
        return [("rx", (x,), [PI / 2]), ("rx", (y,), [PI / 2]), ("cx", (x, y), []), ("rz", (y,), [p[0]]), ("cx", (x, y), []), ("rx", (x,), [-PI / 2]), ("rx", (y,), [-PI / 2])]
    if name == "ccx":
        c1, c2, t = q
        return [("h", (t,), []), ("cx", (c2, t), []), ("tdg", (t,), []), ("cx", (c1, t), []), ("t", (t,), []), ("cx", (c2, t), []),
                ("tdg", (t,), []), ("cx", (c1, t), []), ("t", (c2,), []), ("t", (t,), []), ("h", (t,), []), ("cx", (c1, c2), []),
                ("t", (c1,), []), ("tdg", (c2,), []), ("cx", (c1, c2), [])]
    if name == "cswap":
        c, x, y = q
        return [("cx", (y, x), []), ("ccx", (c, x, y), []), ("cx", (y, x), [])]
    return None


def _zsx(u: np.ndarray, q: int, basis: set[str]) -> tuple[list[tuple[str, tuple, list]], float]:
    """Decompose a 2x2 unitary into rz·sx·rz·sx·rz (or rz only / x) — returns ops and global phase."""
    det = np.linalg.det(u)
    phase = cmath.phase(det) / 2
    v = u * cmath.exp(-1j * phase)  # now in SU(2)
    theta = 2 * math.atan2(abs(v[1, 0]), abs(v[0, 0]))
    a = cmath.phase(v[1, 1]) if abs(v[1, 1]) > 1e-12 else 0.0
    b = cmath.phase(v[1, 0]) if abs(v[1, 0]) > 1e-12 else 0.0
    phi_plus_lam = 2 * a
    phi_minus_lam = 2 * b if abs(v[1, 0]) > 1e-12 else 0.0
    phi = (phi_plus_lam + phi_minus_lam) / 2
    lam = (phi_plus_lam - phi_minus_lam) / 2
    ops: list[tuple[str, tuple, list]] = []
    if abs(theta) < 1e-10:
        total = phi + lam
        if abs(math.remainder(total, 2 * PI)) > 1e-10:
            ops.append(("rz", (q,), [math.remainder(total, 2 * PI)]))
    elif abs(theta - PI) < 1e-10 and "x" in basis and abs(math.remainder(phi - lam - PI, 2 * PI)) < 1e-10:
        # pure X up to a phase
        ops.append(("x", (q,), []))
    else:
        # U(θ,φ,λ) = RZ(φ+π) · SX · RZ(θ+π) · SX · RZ(λ)  (up to global phase)
        for name, ang in (("rz", lam), ("sx", None), ("rz", theta + PI), ("sx", None), ("rz", phi + PI)):
            if name == "sx":
                ops.append(("sx", (q,), []))
            elif abs(math.remainder(ang, 2 * PI)) > 1e-10:
                ops.append(("rz", (q,), [math.remainder(ang, 2 * PI)]))
    # fix global phase to match u exactly
    m = np.eye(2, dtype=complex)
    for name, _, ps in ops:
        m = gate_matrix(name, ps) @ m
    idx = np.unravel_index(np.argmax(np.abs(u)), u.shape)
    gph = cmath.phase(u[idx] / m[idx]) if abs(m[idx]) > 1e-12 else 0.0
    return ops, gph


def _translate(qc: QuantumCircuit, basis: set[str] | None) -> QuantumCircuit:
    out = QuantumCircuit(*[type(r)(r.size, r.name) for r in qc.qregs], *[type(r)(r.size, r.name) for r in qc.cregs], name=qc.name)
    out.global_phase = float(sum(_phases(qc)))
    out.metadata = dict(qc.metadata)

    def emit(name: str, q: tuple, p: list, depth=0):
        if depth > 20:
            raise TranspilerError(f"Could not translate gate '{name}'.")
        if name in ("measure", "barrier", "reset"):
            return
        if basis is None or name in basis:
            out.data.append(Instruction(name, q, (), list(p)))
            return
        rule = _rules(name, q, p)
        if rule is not None:
            for n2, q2, p2 in rule:
                emit(n2, q2, p2, depth + 1)
            return
        if len(q) == 1:
            if any(isinstance(x, ParameterExpression) and x.parameters for x in p):
                if name == "rz" and "rz" in basis:
                    out.data.append(Instruction(name, q, (), list(p)))
                    return
                raise TranspilerError(f"Can't translate '{name}' with an unbound parameter.", "Bind parameters before transpiling to a hardware basis.")
            if not {"rz", "sx"} <= basis:
                raise TranspilerError(f"Basis {sorted(basis)} can't express '{name}'. Include 'rz' and 'sx'.")
            ops, gph = _zsx(gate_matrix(name, [float(x) for x in p]), q[0], basis)
            out.global_phase += gph
            for n2, q2, p2 in ops:
                out.data.append(Instruction(n2, q2, (), p2))
            return
        raise TranspilerError(f"No rule to translate '{name}' into {sorted(basis)}.")

    for ins in flatten(qc):
        if ins.name in ("measure", "barrier", "reset"):
            out.data.append(Instruction(ins.name, ins.qubits, ins.clbits, []))
        else:
            emit(ins.name, ins.qubits, ins.params)
    return out


def _phases(qc: QuantumCircuit):
    yield qc.global_phase
    for ins in qc.data:
        if ins.definition is not None:
            yield from _phases(ins.definition)


_SELF_INVERSE = {"x", "y", "z", "h", "cx", "cy", "cz", "swap", "ccx", "id"}
_PAIRS = {("s", "sdg"), ("sdg", "s"), ("t", "tdg"), ("tdg", "t"), ("sx", "sxdg"), ("sxdg", "sx")}


def _cancel(qc: QuantumCircuit) -> QuantumCircuit:
    changed = True
    data = list(qc.data)
    while changed:
        changed = False
        last: dict[int, int] = {}
        keep = [True] * len(data)
        for i, ins in enumerate(data):
            if ins.name == "id":
                keep[i] = False
                changed = True
                continue
            prev = {last.get(q) for q in ins.qubits} | ({last.get(c + 10**6) for c in ins.clbits})
            if len(prev) == 1 and None not in prev:
                j = prev.pop()
                pj = data[j]
                if keep[j] and pj.qubits == ins.qubits and not ins.clbits and not pj.clbits and (
                        (pj.name == ins.name and ins.name in _SELF_INVERSE) or (pj.name, ins.name) in _PAIRS):
                    keep[i] = keep[j] = False
                    for q in ins.qubits:
                        last.pop(q, None)
                    changed = True
                    continue
            for q in ins.qubits:
                last[q] = i
            for c in ins.clbits:
                last[c + 10**6] = i
        data = [d for d, k in zip(data, keep) if k]
    out = qc.copy()
    out.data = data
    return out


def _merge_1q(qc: QuantumCircuit, basis: set[str] | None) -> QuantumCircuit:
    """Merge consecutive single-qubit gates on each wire into one matrix, then re-synthesise."""
    out = qc.copy()
    out.data = []
    pending: dict[int, list[Instruction]] = {}

    def flush(q: int):
        run = pending.pop(q, [])
        if not run:
            return
        if len(run) == 1 or any(i.is_parameterized for i in run):
            out.data.extend(run)
            return
        m = np.eye(2, dtype=complex)
        for i in run:
            m = gate_matrix(i.name, [float(x) for x in i.params]) @ m
        if basis is None or {"rz", "sx"} <= basis:
            ops, gph = _zsx(m, q, basis or {"rz", "sx", "x"})
            if basis is None and len(ops) >= len(run):
                out.data.extend(run)
                return
            out.global_phase += gph
            out.data.extend(Instruction(n, qq, (), p) for n, qq, p in ops)
        else:
            out.data.extend(run)

    for ins in qc.data:
        if len(ins.qubits) == 1 and ins.name not in ("measure", "reset", "barrier"):
            pending.setdefault(ins.qubits[0], []).append(ins)
            continue
        for q in ins.qubits:
            flush(q)
        out.data.append(ins)
    for q in list(pending):
        flush(q)
    return out


def transpile(circuits: "QuantumCircuit | Sequence[QuantumCircuit]", backend=None, optimization_level: int = 1,
              seed: int | None = None, basis_gates: Sequence[str] | None = None, seed_transpiler: int | None = None):
    """Rewrite circuit(s) for a backend. Returns a new circuit (or list, if a list was given).

    ``basis_gates`` overrides the backend's native gates; ``None`` keeps every gate (local simulator).
    ``seed`` is recorded in ``circuit.metadata`` for reproducibility (this edition's passes are deterministic).
    """
    single = isinstance(circuits, QuantumCircuit)
    circs = [circuits] if single else list(circuits)
    if not 0 <= int(optimization_level) <= 3:
        raise TranspilerError("optimization_level must be 0, 1, 2 or 3.")
    basis = set(basis_gates) if basis_gates is not None else (set(backend.basis_gates) if backend is not None and getattr(backend, "basis_gates", None) else None)
    out = []
    for qc in circs:
        nq = getattr(backend, "num_qubits", None)
        if nq is not None and qc.num_qubits > nq:
            raise IsaError(f"Circuit uses {qc.num_qubits} qubits; backend '{backend.name}' has {nq}.", code="QK-1003")
        t = _translate(qc, basis)
        if optimization_level >= 1:
            t = _cancel(t)
        if optimization_level >= 2:
            t = _cancel(_merge_1q(t, basis))
        t.metadata = {**qc.metadata, "transpile": {"optimization_level": optimization_level, "seed": seed if seed is not None else seed_transpiler,
                                                   "basis": sorted(basis) if basis else "any", "depth_before": qc.depth(), "depth_after": t.depth()}}
        t.name = qc.name
        out.append(t)
    return out[0] if single else out


__all__ = ["transpile"]
