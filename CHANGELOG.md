# QuantaKit SDK changelog

## 1.1.0 (2026-12-05)
Adds noise settings for cloud jobs. Every 1.0 API works unchanged; book code written for 1.0.0 runs as before.
- `quantakit.cloud.NoiseModel`: depolarizing (1-qubit and multi-qubit), amplitude damping (T1), phase damping (T2) and readout error. Values are checked locally (`QK-1004`). `NoiseModel.ideal()` switches noise off; unset values use the backend default.
- `CloudBackend.set_options(noise=...)` and `CloudBackend.options`: noise for every job sent to that backend (a `NoiseModel` or a dict).
- `CloudBackend.supports_noise` and `CloudBackend.default_noise`. Today the `qk-sim-density` backend (density-matrix simulator, up to 10 qubits) supports noise.
- Results from noisy backends carry `noiseModel`, `purity`, `fidelity` and `idealProbabilities` in `result[0].metadata`.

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
