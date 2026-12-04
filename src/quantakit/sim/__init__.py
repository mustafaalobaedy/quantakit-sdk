"""Local simulators. Free, offline, no account or token needed."""

from __future__ import annotations

from dataclasses import dataclass

from ..exceptions import BackendError
from .engine import MAX_QUBITS


@dataclass
class BackendStatus:
    name: str
    operational: bool
    pending_jobs: int
    status_msg: str = "online"


class LocalSimulator:
    """Exact statevector simulator running on your computer.

    >>> from quantakit import LocalSimulator
    >>> backend = LocalSimulator()                       # ideal
    >>> noisy = LocalSimulator(readout_error=0.02)       # 2% chance each measured bit flips

    Use it with ``Sampler(backend)`` / ``Estimator(backend)``. Supports every gate in the library, mid-circuit
    measurement and reset, up to 26 qubits (memory permitting).
    """

    is_local = True

    def __init__(self, readout_error: float = 0.0, name: str = "local_statevector"):
        if not 0 <= readout_error < 0.5:
            raise BackendError("readout_error must be between 0 and 0.5.")
        self.name = name
        self.readout_error = float(readout_error)
        self.num_qubits = MAX_QUBITS
        self.basis_gates: list[str] | None = None  # any gate

    def status(self) -> BackendStatus:
        return BackendStatus(self.name, True, 0)

    def run(self, circuits, shots: int = 1024, seed: int | None = None):
        """Shortcut for ``Sampler(self).run(circuits, shots=shots, seed=seed)``."""
        from ..primitives import Sampler
        return Sampler(self).run(circuits if isinstance(circuits, list) else [circuits], shots=shots, seed=seed)

    def __repr__(self):
        return f"<LocalSimulator '{self.name}'{f' readout_error={self.readout_error}' if self.readout_error else ''}>"


__all__ = ["LocalSimulator", "BackendStatus"]
