import math

import numpy as np
import pytest

import quantakit
from quantakit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter, ParameterVector, transpile, LocalSimulator
from quantakit.circuit import GATE_SPECS, gate_matrix, library
from quantakit.exceptions import CircuitError, TranspilerError
from quantakit.primitives import Sampler, Estimator
from quantakit.quantum_info import Statevector, Operator, SparsePauliOp, DensityMatrix, partial_trace, state_fidelity, entropy
from quantakit import qasm2, qasm3
from quantakit.visualization import text_histogram, bloch_vectors


def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


# ───────── circuits ─────────

def test_version_is_book_edition():
    assert quantakit.__version__ == "1.0.0"
    assert quantakit.BOOK_EDITION == "1.0"


def test_every_gate_matrix_is_unitary():
    for name, spec in GATE_SPECS.items():
        m = gate_matrix(name, [0.37 * (k + 1) for k in range(spec.num_params)])
        assert m.shape == (2 ** spec.num_qubits,) * 2
        assert np.allclose(m @ m.conj().T, np.eye(len(m))), name


def test_circuit_properties():
    qc = bell()
    qc.measure_all()
    assert qc.num_qubits == 2 and qc.num_clbits == 2
    assert qc.depth() == 3
    assert qc.size() == 4
    assert qc.count_ops() == {"measure": 2, "h": 1, "cx": 1, "barrier": 1}
    assert qc.num_nonlocal_gates() == 1


def test_errors_are_helpful():
    qc = QuantumCircuit(2)
    with pytest.raises(CircuitError, match="Qubit 5 does not exist"):
        qc.h(5)
    with pytest.raises(CircuitError, match="same qubit twice"):
        qc.cx(0, 0)
    with pytest.raises(CircuitError, match="no classical bits"):
        qc.measure(0, 0)


def test_broadcast_and_registers():
    qr, cr = QuantumRegister(3, "a"), ClassicalRegister(3, "m")
    qc = QuantumCircuit(qr, cr)
    qc.h(qr[0])
    qc.x(range(1, 3))
    qc.measure(qr[:], cr[:])
    counts = Sampler().run([qc], shots=200, seed=1).result()[0].data.m.get_counts()
    assert set(counts) == {"110", "111"}


def test_draw_text():
    text = bell().draw()
    assert "H" in text and "■" in text and "⊕" in text
    assert str(bell()) == text


def test_inverse_compose_power():
    qc = QuantumCircuit(2)
    qc.h(0); qc.s(1); qc.rx(0.3, 0); qc.cp(0.7, 0, 1); qc.u(0.1, 0.2, 0.3, 1); qc.iswap(0, 1)
    both = qc.compose(qc.inverse())
    assert Operator(both).equiv(Operator(QuantumCircuit(2)))
    assert Operator(qc.power(2)).equiv(Operator(qc).compose(Operator(qc)))


def test_custom_gate_and_append():
    sub = bell()
    g = sub.to_gate("bell")
    qc = QuantumCircuit(3)
    qc.append(g, [1, 2])
    assert Statevector(qc).probabilities_dict() == pytest.approx({"000": 0.5, "110": 0.5})
    assert "[bell]" in qc.draw()


def test_parameters():
    th = Parameter("θ")
    v = ParameterVector("φ", 2)
    qc = QuantumCircuit(1)
    qc.rx(2 * th + math.pi / 4, 0)
    qc.rz(v[0] - v[1], 0)
    assert [p.name for p in qc.parameters] == ["θ", "φ[0]", "φ[1]"]
    bound = qc.assign_parameters({th: 0.1, v: [0.5, 0.2]})
    assert not bound.parameters
    ref = QuantumCircuit(1); ref.rx(0.2 + math.pi / 4, 0); ref.rz(0.3, 0)
    assert Operator(bound).equiv(Operator(ref))
    with pytest.raises(CircuitError, match="Unbound"):
        Statevector(qc)


def test_mcx_is_exact():
    for n in (3, 4):
        qc = QuantumCircuit(n + 1)
        qc.x(range(n))
        qc.mcx(list(range(n)), n)
        assert Statevector(qc).probabilities_dict() == pytest.approx({"1" * (n + 1): 1.0})


# ───────── simulation ─────────

def test_bell_statevector_and_little_endian():
    sv = Statevector(bell())
    assert sv.probabilities_dict() == pytest.approx({"00": 0.5, "11": 0.5})
    qc = QuantumCircuit(2); qc.x(0)
    assert Statevector(qc).probabilities_dict() == {"01": 1.0}
    assert Statevector.from_label("01").equiv(Statevector(qc))


def test_sampler_local_is_reproducible_and_offline():
    qc = bell(); qc.measure_all()
    r1 = Sampler().run([qc], shots=4000, seed=7).result()[0].data.meas.get_counts()
    r2 = Sampler().run([qc], shots=4000, seed=7).result()[0].data.meas.get_counts()
    assert r1 == r2 and set(r1) == {"00", "11"} and sum(r1.values()) == 4000
    assert abs(r1["00"] / 4000 - 0.5) < 0.05


def test_sampler_with_parameters_and_classical_register():
    th = Parameter("t")
    qc = QuantumCircuit(1, 1)
    qc.ry(th, 0)
    qc.measure(0, 0)
    counts = Sampler().run([(qc, [math.pi])], shots=100, seed=3).result()[0].data.c.get_counts()
    assert counts == {"1": 100}


def test_mid_circuit_measurement_and_reset():
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure(0, 0)
    qc.reset(0)
    qc.h(1)
    qc.cx(1, 0)
    qc.measure(0, 1)
    counts = Sampler().run([qc], shots=400, seed=2).result()[0].data.c.get_counts()
    assert set(counts) <= {"01", "11"} and len(counts) == 2


def test_readout_noise():
    qc = QuantumCircuit(1); qc.measure_all()
    counts = Sampler(LocalSimulator(readout_error=0.2)).run([qc], shots=5000, seed=4).result()[0].data.meas.get_counts()
    assert 0.15 < counts.get("1", 0) / 5000 < 0.25


def test_estimator_exact_and_sampled():
    obs = SparsePauliOp.from_list([("ZZ", 1.0), ("XX", 1.0)])
    exact = Estimator().run([(bell(), obs)]).result()[0].data.evs
    assert exact == pytest.approx(2.0)
    est = Estimator().run([(bell(), obs)], precision=0.02, seed=5).result()[0].data
    assert abs(est.evs - 2.0) < 0.1 and est.stds >= 0


def test_quantum_info():
    sv = Statevector(bell())
    rho0 = partial_trace(sv, [1])
    assert rho0.purity() == pytest.approx(0.5)
    assert entropy(rho0) == pytest.approx(1.0)
    assert state_fidelity(sv, Statevector.from_label("00")) == pytest.approx(0.5)
    assert DensityMatrix(bell()).purity() == pytest.approx(1.0)
    assert bloch_vectors(Statevector.from_label("+"))[0] == pytest.approx((1, 0, 0))
    assert sv.expectation_value(SparsePauliOp("ZZ")) == pytest.approx(1)


# ───────── library ─────────

def test_grover_finds_marked():
    qc = library.grover(3, ["101"])
    counts = Sampler().run([qc], shots=1000, seed=1).result()[0].data.meas.get_counts()
    assert max(counts, key=counts.get) == "101"


def test_qft_matches_dft():
    n = 3
    u = Operator(library.qft(n)).data
    N = 2 ** n
    dft = np.array([[np.exp(2j * np.pi * j * k / N) for k in range(N)] for j in range(N)]) / np.sqrt(N)
    assert np.allclose(u, dft)


def test_phase_estimation_t_gate():
    u = QuantumCircuit(1); u.t(0)
    qc = QuantumCircuit(4, 3)
    qc.x(3)
    qc.compose(library.phase_estimation(3, u), inplace=True)
    qc.measure([0, 1, 2], [0, 1, 2])
    counts = Sampler().run([qc], shots=200, seed=1).result()[0].data.c.get_counts()
    assert counts == {"001": 200}  # phase 1/8


# ───────── transpiler ─────────

@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_transpile_to_hardware_basis_is_equivalent(level):
    qc = QuantumCircuit(3)
    qc.h(0); qc.ccx(0, 1, 2); qc.cp(0.4, 1, 2); qc.ry(0.3, 1); qc.swap(0, 2); qc.ch(2, 0); qc.rxx(0.5, 0, 1); qc.cswap(0, 1, 2)
    t = transpile(qc, basis_gates=["rz", "sx", "x", "cx"], optimization_level=level)
    assert set(t.count_ops()) <= {"rz", "sx", "x", "cx"}
    assert Operator(t).equiv(Operator(qc))


def test_transpile_cancels_and_keeps_measurements():
    qc = QuantumCircuit(2)
    qc.h(0); qc.h(0); qc.cx(0, 1); qc.cx(0, 1); qc.measure_all()
    t = transpile(qc, optimization_level=1)
    assert "h" not in t.count_ops() and "cx" not in t.count_ops()
    assert t.count_ops()["measure"] == 2


def test_transpile_unbound_parameter_error():
    qc = QuantumCircuit(1); qc.rx(Parameter("a"), 0)
    with pytest.raises(TranspilerError):
        transpile(qc, basis_gates=["rz", "sx", "cx"])


# ───────── OpenQASM ─────────

def test_qasm3_round_trip():
    qc = QuantumCircuit(3, 3)
    qc.h(0); qc.rz(math.pi / 4, 1); qc.cx(0, 2); qc.u(0.1, 0.2, 0.3, 1); qc.measure([0, 1, 2], [0, 1, 2])
    text = qasm3.dumps(qc)
    assert text.startswith("OPENQASM 3.0;") and "c[0] = measure q[0];" in text
    back = qasm3.loads(text)
    assert qasm3.dumps(back) == text


def test_qasm2_load():
    src = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nh q[0];\ncx q[0],q[1];\nu1(pi/2) q[1];\nmeasure q -> c;\n'
    qc = qasm2.loads(src)
    assert qc.count_ops() == {"measure": 2, "h": 1, "cx": 1, "p": 1}


def test_text_histogram():
    out = text_histogram({"00": 503, "11": 521})
    assert "00" in out and "50.9%" in out


def test_readme_example_runs():
    from quantakit import QuantumCircuit, transpile
    from quantakit.primitives import Sampler
    qc = QuantumCircuit(2); qc.h(0); qc.cx(0, 1); qc.measure_all()
    backend = LocalSimulator()
    isa = transpile(qc, backend, optimization_level=2, seed=7)
    job = Sampler(backend).run([isa], shots=4000, seed=7)
    counts = job.result()[0].data.meas.get_counts()
    assert set(counts) == {"00", "11"}
