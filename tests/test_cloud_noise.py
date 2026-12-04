"""Cloud noise options (SDK 1.1). Uses a fake service, so no network or token is needed."""

import pytest

from quantakit import QuantumCircuit
from quantakit.cloud import CloudBackend, NoiseModel
from quantakit.exceptions import QuantaKitError

DENSITY = {"name": "qk-sim-density", "type": "simulator", "num_qubits": 10, "status": "online", "native_gates": ["any"],
           "supports_noise": True,
           "default_noise": {"depolarizing1": 0.001, "depolarizing2": 0.01, "amplitudeDamping": 0.001, "phaseDamping": 0.002, "readout": 0.02}}
STATEVECTOR = {"name": "qk-sim-statevector", "type": "simulator", "num_qubits": 16, "status": "online", "native_gates": ["any"]}


class FakeService:
    def __init__(self):
        self.sent = []

    def _request(self, method, path, body=None):
        self.sent.append((method, path, body))
        if method == "POST" and path == "/jobs":
            return {"job_id": f"job_{len(self.sent)}", "status": "QUEUED"}
        raise AssertionError(f"unexpected request {method} {path}")


def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    return qc


def test_noise_model_validates_and_converts():
    m = NoiseModel(depolarizing_2q=0.05, readout=0.02)
    assert m.to_api() == {"depolarizing2": 0.05, "readout": 0.02}
    assert NoiseModel.ideal().to_api() == {"depolarizing1": 0.0, "depolarizing2": 0.0, "amplitudeDamping": 0.0, "phaseDamping": 0.0, "readout": 0.0}
    assert NoiseModel.from_dict({"depolarizing2": 0.1, "phase_damping": 0.2}) == NoiseModel(depolarizing_2q=0.1, phase_damping=0.2)
    for bad in ({"readout": 0.6}, {"depolarizing_1q": -0.1}, {"amplitude_damping": 1.5}, {"depolarizing_2q": True}, {"phase_damping": "0.1"}):
        with pytest.raises(QuantaKitError) as e:
            NoiseModel(**bad)
        assert e.value.code == "QK-1004"
    with pytest.raises(QuantaKitError):
        NoiseModel.from_dict({"depolarising": 0.1})


def test_backend_exposes_default_noise_and_sends_options():
    svc = FakeService()
    b = CloudBackend(svc, DENSITY)
    assert b.supports_noise
    assert b.default_noise == NoiseModel(0.001, 0.01, 0.001, 0.002, 0.02)
    assert b.options == {"noise": None}

    # no noise set → no noise key (server uses the backend default)
    b._run_sampler([bell()], shots=100, seed=7)
    assert "noise" not in svc.sent[-1][2]["options"]
    assert svc.sent[-1][2]["options"]["seed"] == 7

    b.set_options(noise=NoiseModel(depolarizing_2q=0.05))
    b._run_sampler([bell(), bell()], shots=100, seed=7)
    assert [r[2]["options"]["noise"] for r in svc.sent[-2:]] == [{"depolarizing2": 0.05}] * 2
    assert [r[2]["options"]["seed"] for r in svc.sent[-2:]] == [7, 8]

    b.set_options(noise={"readout": 0.1})            # dicts are accepted too
    assert b.options["noise"] == NoiseModel(readout=0.1)
    b.set_options(noise=None)                        # back to the default
    b._run_sampler([bell()], shots=10, seed=None)
    assert "noise" not in svc.sent[-1][2]["options"]


def test_noise_is_refused_on_backends_without_noise_settings():
    b = CloudBackend(FakeService(), STATEVECTOR)
    assert not b.supports_noise and b.default_noise is None
    with pytest.raises(QuantaKitError) as e:
        b.set_options(noise=NoiseModel(readout=0.01))
    assert e.value.code == "QK-1004"
    b.set_options(noise=None)  # clearing is always allowed
