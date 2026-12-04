"""Standard gate library and unitary matrices.

Matrix convention: for a gate on qubits ``[a, b, ...]`` the matrix acts on the basis ``|a b ...>`` with
``a`` as the most significant bit (textbook order, e.g. CX = [[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]] for cx(control=a, target=b)).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..exceptions import CircuitError


@dataclass(frozen=True)
class GateSpec:
    name: str
    num_qubits: int
    num_params: int
    family: str
    description: str


GATE_SPECS: dict[str, GateSpec] = {s.name: s for s in [
    GateSpec("id", 1, 0, "pauli", "Identity"),
    GateSpec("x", 1, 0, "pauli", "Pauli-X (bit flip, NOT)"),
    GateSpec("y", 1, 0, "pauli", "Pauli-Y"),
    GateSpec("z", 1, 0, "pauli", "Pauli-Z (phase flip)"),
    GateSpec("h", 1, 0, "clifford", "Hadamard: creates an equal superposition"),
    GateSpec("s", 1, 0, "clifford", "S = sqrt(Z), phase of i on |1>"),
    GateSpec("sdg", 1, 0, "clifford", "S-dagger, inverse of S"),
    GateSpec("sx", 1, 0, "clifford", "Square root of X"),
    GateSpec("sxdg", 1, 0, "clifford", "Inverse of SX"),
    GateSpec("t", 1, 0, "phase", "T = sqrt(S), phase of e^{i pi/4} on |1>"),
    GateSpec("tdg", 1, 0, "phase", "T-dagger, inverse of T"),
    GateSpec("p", 1, 1, "phase", "Phase gate P(lambda): phase e^{i lambda} on |1>"),
    GateSpec("rx", 1, 1, "rotation", "Rotation by theta about the X axis"),
    GateSpec("ry", 1, 1, "rotation", "Rotation by theta about the Y axis"),
    GateSpec("rz", 1, 1, "rotation", "Rotation by theta about the Z axis"),
    GateSpec("u", 1, 3, "rotation", "General single-qubit gate U(theta, phi, lambda)"),
    GateSpec("cx", 2, 0, "multi", "Controlled-X (CNOT): control, target"),
    GateSpec("cy", 2, 0, "multi", "Controlled-Y"),
    GateSpec("cz", 2, 0, "multi", "Controlled-Z"),
    GateSpec("ch", 2, 0, "multi", "Controlled-Hadamard"),
    GateSpec("cp", 2, 1, "multi", "Controlled phase CP(lambda)"),
    GateSpec("crx", 2, 1, "multi", "Controlled RX(theta)"),
    GateSpec("cry", 2, 1, "multi", "Controlled RY(theta)"),
    GateSpec("crz", 2, 1, "multi", "Controlled RZ(theta)"),
    GateSpec("swap", 2, 0, "multi", "Swap two qubits"),
    GateSpec("iswap", 2, 0, "multi", "iSWAP: swap with a phase of i"),
    GateSpec("rxx", 2, 1, "multi", "XX interaction exp(-i theta/2 X⊗X)"),
    GateSpec("ryy", 2, 1, "multi", "YY interaction exp(-i theta/2 Y⊗Y)"),
    GateSpec("rzz", 2, 1, "multi", "ZZ interaction exp(-i theta/2 Z⊗Z)"),
    GateSpec("ccx", 3, 0, "multi", "Toffoli: two controls, one target"),
    GateSpec("cswap", 3, 0, "multi", "Fredkin: control, then two targets"),
]}

NON_UNITARY = {"measure", "reset", "barrier"}

_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)


def _u(theta: float, phi: float, lam: float) -> np.ndarray:
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return np.array([[c, -np.exp(1j * lam) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]], dtype=complex)


def _controlled(u: np.ndarray) -> np.ndarray:
    out = np.eye(4, dtype=complex)
    out[2:, 2:] = u
    return out


def _single(name: str, p: list[float]) -> np.ndarray:
    if name == "id": return _I2.copy()
    if name == "x": return _X.copy()
    if name == "y": return _Y.copy()
    if name == "z": return _Z.copy()
    if name == "h": return _H.copy()
    if name == "s": return np.diag([1, 1j]).astype(complex)
    if name == "sdg": return np.diag([1, -1j]).astype(complex)
    if name == "t": return np.diag([1, np.exp(1j * math.pi / 4)])
    if name == "tdg": return np.diag([1, np.exp(-1j * math.pi / 4)])
    if name == "sx": return 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]])
    if name == "sxdg": return 0.5 * np.array([[1 - 1j, 1 + 1j], [1 + 1j, 1 - 1j]])
    if name == "p": return np.diag([1, np.exp(1j * p[0])])
    if name == "rx":
        c, s = math.cos(p[0] / 2), math.sin(p[0] / 2)
        return np.array([[c, -1j * s], [-1j * s, c]])
    if name == "ry":
        c, s = math.cos(p[0] / 2), math.sin(p[0] / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)
    if name == "rz": return np.diag([np.exp(-1j * p[0] / 2), np.exp(1j * p[0] / 2)])
    if name == "u": return _u(p[0], p[1], p[2])
    raise CircuitError(f"Unknown single-qubit gate '{name}'.")


def gate_matrix(name: str, params: list[float] | tuple = ()) -> np.ndarray:
    """Unitary matrix of a standard gate with numeric parameters."""
    p = [float(v) for v in params]
    spec = GATE_SPECS.get(name)
    if spec is None:
        raise CircuitError(f"Unknown gate '{name}'.", "See quantakit.circuit.GATE_SPECS for the gate list.")
    if spec.num_qubits == 1:
        return _single(name, p)
    if name in ("cx", "cy", "cz", "ch", "cp", "crx", "cry", "crz"):
        base = {"cx": "x", "cy": "y", "cz": "z", "ch": "h", "cp": "p", "crx": "rx", "cry": "ry", "crz": "rz"}[name]
        return _controlled(_single(base, p))
    if name == "swap":
        return np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    if name == "iswap":
        return np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
    if name in ("rxx", "ryy", "rzz"):
        pauli = {"rxx": _X, "ryy": _Y, "rzz": _Z}[name]
        pp = np.kron(pauli, pauli)
        return math.cos(p[0] / 2) * np.eye(4) - 1j * math.sin(p[0] / 2) * pp
    if name == "ccx":
        out = np.eye(8, dtype=complex)
        out[6:, 6:] = _X
        return out
    if name == "cswap":
        out = np.eye(8, dtype=complex)
        out[[5, 6], :] = out[[6, 5], :]
        return out
    raise CircuitError(f"No matrix for gate '{name}'.")


#: Name of the inverse gate and how to transform parameters.
INVERSES: dict[str, tuple[str, str]] = {
    "id": ("id", "same"), "x": ("x", "same"), "y": ("y", "same"), "z": ("z", "same"), "h": ("h", "same"),
    "s": ("sdg", "same"), "sdg": ("s", "same"), "t": ("tdg", "same"), "tdg": ("t", "same"),
    "sx": ("sxdg", "same"), "sxdg": ("sx", "same"),
    "p": ("p", "neg"), "rx": ("rx", "neg"), "ry": ("ry", "neg"), "rz": ("rz", "neg"), "u": ("u", "u"),
    "cx": ("cx", "same"), "cy": ("cy", "same"), "cz": ("cz", "same"), "ch": ("ch", "same"),
    "cp": ("cp", "neg"), "crx": ("crx", "neg"), "cry": ("cry", "neg"), "crz": ("crz", "neg"),
    "swap": ("swap", "same"), "rxx": ("rxx", "neg"), "ryy": ("ryy", "neg"), "rzz": ("rzz", "neg"),
    "ccx": ("ccx", "same"), "cswap": ("cswap", "same"),
}
