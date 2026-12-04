"""Primitives: Sampler (measurement counts) and Estimator (expectation values).

The same code runs on the local simulator and on QuantaKit Cloud — only the backend object changes:

>>> Sampler()                       # local, offline (default)
>>> Sampler(LocalSimulator(readout_error=0.02))
>>> Sampler(CloudService().least_busy())
"""

from __future__ import annotations

import math
import uuid
from typing import Any, Mapping, Sequence

import numpy as np

from ..circuit.quantumcircuit import QuantumCircuit
from ..exceptions import CircuitError, JobError
from ..quantum_info import SparsePauliOp, Statevector
from ..sim import LocalSimulator
from ..sim import engine


class BitArray:
    """Measurement outcomes of one classical register over all shots."""

    def __init__(self, values: np.ndarray, num_bits: int):
        self._values = np.asarray(values, dtype=np.int64)
        self.num_bits = num_bits

    @property
    def num_shots(self) -> int:
        return len(self._values)

    def get_bitstrings(self) -> list[str]:
        return [format(int(v), f"0{self.num_bits}b") for v in self._values]

    def get_int_counts(self) -> dict[int, int]:
        vals, cnt = np.unique(self._values, return_counts=True)
        return {int(v): int(c) for v, c in sorted(zip(vals, cnt), key=lambda t: -t[1])}

    def get_counts(self) -> dict[str, int]:
        """Counts keyed by bit string; the leftmost bit is the highest classical bit."""
        return {format(k, f"0{self.num_bits}b"): v for k, v in self.get_int_counts().items()}

    def get_probabilities(self) -> dict[str, float]:
        return {k: v / self.num_shots for k, v in self.get_counts().items()}

    def __repr__(self):
        return f"BitArray(num_shots={self.num_shots}, num_bits={self.num_bits})"


class DataBin:
    """Attribute access to results, e.g. ``data.meas`` or ``data.c`` (named after the classical registers)."""

    def __init__(self, **fields):
        self.__dict__.update(fields)

    def keys(self):
        return list(self.__dict__)

    def __getitem__(self, k):
        return self.__dict__[k]

    def __repr__(self):
        return f"DataBin({', '.join(f'{k}={v!r}' for k, v in self.__dict__.items())})"


class PubResult:
    def __init__(self, data: DataBin, metadata: dict | None = None):
        self.data = data
        self.metadata = metadata or {}

    def join_data(self) -> BitArray:
        """All classical registers joined into one BitArray (Sampler results)."""
        regs = [v for v in self.data.__dict__.values() if isinstance(v, BitArray)]
        if len(regs) == 1:
            return regs[0]
        vals = np.zeros(regs[0].num_shots, dtype=np.int64)
        shift = 0
        for r in regs:
            vals |= r._values << shift
            shift += r.num_bits
        return BitArray(vals, shift)

    def __repr__(self):
        return f"PubResult(data={self.data!r})"


class PrimitiveResult(list):
    def __init__(self, pubs: list[PubResult], metadata: dict | None = None):
        super().__init__(pubs)
        self.metadata = metadata or {}


class PrimitiveJob:
    """Result of ``Sampler.run``/``Estimator.run``. Local jobs finish immediately."""

    def __init__(self, result: PrimitiveResult | None = None, job_id: str | None = None, fetch=None, status_fn=None, cancel_fn=None):
        self._result, self._fetch, self._status_fn, self._cancel_fn = result, fetch, status_fn, cancel_fn
        self.job_id = job_id or f"local-{uuid.uuid4().hex[:12]}"

    def status(self) -> str:
        return self._status_fn() if self._status_fn else "DONE"

    def done(self) -> bool:
        return self.status() in ("DONE", "ERROR", "CANCELLED")

    def result(self, timeout: float | None = None) -> PrimitiveResult:
        if self._result is None:
            self._result = self._fetch(timeout)
        return self._result

    def cancel(self) -> bool:
        return bool(self._cancel_fn and self._cancel_fn())

    def __repr__(self):
        return f"<PrimitiveJob {self.job_id}>"


def _normalize_pub(pub) -> tuple[QuantumCircuit, Any]:
    if isinstance(pub, QuantumCircuit):
        return pub, None
    if isinstance(pub, (tuple, list)) and pub and isinstance(pub[0], QuantumCircuit):
        return pub[0], (pub[1] if len(pub) > 1 else None)
    raise CircuitError("Each PUB must be a circuit or (circuit, parameter_values).")


def _bind(circ: QuantumCircuit, values) -> QuantumCircuit:
    if values is None:
        if circ.parameters:
            raise CircuitError(f"Circuit has unbound parameters: {', '.join(p.name for p in circ.parameters)}.", "Pass (circuit, values) as the PUB.")
        return circ
    return circ.assign_parameters(values if isinstance(values, Mapping) else list(np.asarray(values, dtype=float).ravel()))


def _register_arrays(circ: QuantumCircuit, clbit_values: np.ndarray) -> DataBin:
    fields = {}
    for reg in circ.cregs:
        off = reg._offset or 0
        fields[reg.name] = BitArray((clbit_values >> off) & ((1 << reg.size) - 1), reg.size)
    return DataBin(**fields)


class Sampler:
    """Samples measurement outcomes. ``Sampler(backend=None)`` uses the local simulator."""

    def __init__(self, backend=None, mode=None):
        self.backend = backend or LocalSimulator()

    def run(self, pubs: Sequence, shots: int = 1024, seed: int | None = None) -> PrimitiveJob:
        if isinstance(pubs, QuantumCircuit):
            pubs = [pubs]
        shots = int(shots)
        if shots < 1:
            raise CircuitError("shots must be at least 1.")
        circuits = []
        for pub in pubs:
            circ, vals = _normalize_pub(pub)
            circ = _bind(circ, vals)
            if not circ.cregs or not any(i.name == "measure" for i in circ.data):
                raise CircuitError("This circuit has no measurements, so the Sampler has nothing to count.", "Add qc.measure_all().")
            circuits.append(circ)
        if getattr(self.backend, "is_local", False):
            results = []
            for k, circ in enumerate(circuits):
                s = None if seed is None else seed + k
                values = engine.sample_clbits(circ, shots, s, getattr(self.backend, "readout_error", 0.0))
                results.append(PubResult(_register_arrays(circ, values), {"shots": shots, "circuit_metadata": circ.metadata}))
            return PrimitiveJob(PrimitiveResult(results, {"backend": self.backend.name, "seed": seed}))
        return self.backend._run_sampler(circuits, shots, seed)


class Estimator:
    """Expectation values of observables. PUB = ``(circuit, observable)`` or ``(circuit, observable, values)``.

    Locally, ``precision=None`` (default) gives exact values from the statevector. With a ``precision``
    (target standard error) or a cloud backend, values are estimated from measurement shots.
    """

    def __init__(self, backend=None, mode=None):
        self.backend = backend or LocalSimulator()

    def run(self, pubs: Sequence, precision: float | None = None, seed: int | None = None) -> PrimitiveJob:
        results = []
        for k, pub in enumerate(pubs):
            if not isinstance(pub, (tuple, list)) or len(pub) < 2:
                raise CircuitError("Estimator PUBs are (circuit, observable) or (circuit, observable, parameter_values).")
            circ = _bind(pub[0], pub[2] if len(pub) > 2 else None).remove_final_measurements(inplace=False)
            obs_list = pub[1] if isinstance(pub[1], (list, tuple)) else [pub[1]]
            obs_list = [o if isinstance(o, SparsePauliOp) else SparsePauliOp(o) for o in obs_list]
            evs, stds = [], []
            for obs in obs_list:
                if obs.num_qubits != circ.num_qubits:
                    raise CircuitError(f"Observable has {obs.num_qubits} qubits; circuit has {circ.num_qubits}.")
                if getattr(self.backend, "is_local", False) and precision is None and not getattr(self.backend, "readout_error", 0):
                    evs.append(float(np.real(Statevector(circ).expectation_value(obs))))
                    stds.append(0.0)
                else:
                    ev, sd = self._sampled(circ, obs, precision or 0.015625, None if seed is None else seed + 1000 * k)
                    evs.append(ev)
                    stds.append(sd)
            data = DataBin(evs=np.array(evs) if len(evs) > 1 else np.float64(evs[0]), stds=np.array(stds) if len(stds) > 1 else np.float64(stds[0]))
            results.append(PubResult(data, {"precision": precision}))
        return PrimitiveJob(PrimitiveResult(results, {"backend": getattr(self.backend, "name", "?")}))

    def _sampled(self, circ: QuantumCircuit, obs: SparsePauliOp, precision: float, seed: int | None) -> tuple[float, float]:
        shots = max(1, math.ceil(1 / precision ** 2))
        total, var = 0.0, 0.0
        sampler = Sampler(self.backend)
        for term, coeff in zip(obs.paulis, obs.coeffs):
            if set(term) == {"I"}:
                total += float(np.real(coeff))
                continue
            qc = circ.copy()
            qubits = []
            for pos, ch in enumerate(reversed(term)):  # rightmost char = qubit 0
                if ch == "X":
                    qc.h(pos)
                elif ch == "Y":
                    qc.sdg(pos)
                    qc.h(pos)
                if ch != "I":
                    qubits.append(pos)
            qc.measure_all()
            counts = sampler.run([qc], shots=shots, seed=seed).result()[0].data.meas.get_int_counts()
            ev = 0.0
            for outcome, c in counts.items():
                parity = sum((outcome >> q) & 1 for q in qubits) % 2
                ev += (-1 if parity else 1) * c
            ev /= shots
            total += float(np.real(coeff)) * ev
            var += abs(coeff) ** 2 * (1 - ev ** 2) / shots
        return total, math.sqrt(var)


__all__ = ["Sampler", "Estimator", "BitArray", "DataBin", "PubResult", "PrimitiveResult", "PrimitiveJob"]
