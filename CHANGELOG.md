# QuantaKit SDK changelog

## 1.0.0 — Book Edition (2026-12-04)
First public release; API frozen for the QuantaKit book. Pure Python + NumPy (Python 3.10–3.13).
- Circuits: 31 standard gates, measure, measure_all, reset, barrier, registers, parameters and parameter vectors, custom gates (`to_gate`/`append`), `compose`, `inverse`, `power`, `tensor`, `depth`, `count_ops`, text and matplotlib drawings.
- Local simulator: exact statevector up to 26 qubits, mid-circuit measurement and reset, seeded sampling, optional readout noise. No network access.
- Primitives: `Sampler` (BitArray counts per classical register) and `Estimator` (exact or shot-based expectation values).
- `quantum_info`: Statevector, DensityMatrix, Operator, SparsePauliOp, partial trace, fidelity, entropy.
- Transpiler: translation to any basis containing rz + sx (+ x, cx), gate cancellation, single-qubit merging, levels 0–3.
- Circuit library: Bell, GHZ, QFT, Grover, phase estimation, RealAmplitudes-style ansatz.
- OpenQASM 2.0/3.0 import and export.
- Optional QuantaKit Cloud client (`CloudService`).
