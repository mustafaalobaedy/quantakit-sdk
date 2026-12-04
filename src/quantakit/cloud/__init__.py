"""QuantaKit Cloud client (optional). Everything in the SDK also works offline with ``LocalSimulator``.

>>> from quantakit.cloud import CloudService
>>> service = CloudService(token="qk_...")          # or set the QK_TOKEN environment variable
>>> backend = service.least_busy(min_qubits=2)
>>> job = Sampler(backend).run([transpile(qc, backend)], shots=4000)
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

import numpy as np

from ..circuit.quantumcircuit import QuantumCircuit
from ..exceptions import AuthError, BackendError, IsaError, JobError, QuantaKitError, QuotaError
from ..sim import BackendStatus
from ..sim.engine import flatten
from ..version import __version__

DEFAULT_URL = "https://quantakit.my"

#: Gates the cloud accepts directly. Anything else is translated automatically before submission.
CLOUD_GATES = ["id", "x", "y", "z", "h", "s", "sdg", "sx", "t", "tdg", "p", "rx", "ry", "rz", "u",
               "cx", "cy", "cz", "ch", "cp", "crz", "swap", "rzz", "ccx", "cswap"]
CLOUD_MAX_QUBITS = 16


class CloudService:
    def __init__(self, token: str | None = None, url: str | None = None, timeout: float = 30.0):
        self.token = token or os.environ.get("QK_TOKEN")
        if not self.token:
            raise AuthError("No API token.", "Create one at https://quantakit.my/app/account/api-keys and pass token=... or set QK_TOKEN.")
        self.url = (url or os.environ.get("QK_URL") or DEFAULT_URL).rstrip("/")
        self.timeout = timeout

    # ───────── HTTP ─────────
    def _request(self, method: str, path: str, body: Any = None) -> Any:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(f"{self.url}/v1{path}", data=data, method=method, headers={
            "Authorization": f"Bearer {self.token}", "Content-Type": "application/json", "Accept": "application/json",
            "User-Agent": f"quantakit-python/{__version__}",
        })
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            try:
                info = json.loads(e.read() or b"{}")
            except ValueError:
                info = {}
            msg, code = info.get("message", e.reason), info.get("code")
            cls = {401: AuthError, 403: AuthError, 429: QuotaError, 503: BackendError}.get(e.code, QuantaKitError)
            raise cls(f"{msg} (HTTP {e.code})", info.get("hint"), code) from None
        except urllib.error.URLError as e:
            raise BackendError(f"Can't reach {self.url}: {e.reason}.", "Check your internet connection, or use LocalSimulator() offline.") from None

    # ───────── backends ─────────
    def backends(self, simulator: bool | None = None, min_qubits: int = 0, operational: bool | None = None) -> list["CloudBackend"]:
        rows = self._request("GET", "/backends")
        out = [CloudBackend(self, r) for r in rows]
        return [b for b in out if (simulator is None or b.simulator == simulator) and b.num_qubits >= min_qubits
                and (operational is None or (b._info["status"] == "online") == operational)]

    def backend(self, name: str) -> "CloudBackend":
        return CloudBackend(self, self._request("GET", f"/backends/{name}"))

    def least_busy(self, min_qubits: int = 1, simulator: bool | None = None) -> "CloudBackend":
        cands = self.backends(simulator=simulator, min_qubits=min_qubits, operational=True)
        if not cands:
            raise BackendError(f"No online backend with at least {min_qubits} qubits.")
        return min(cands, key=lambda b: (b._info.get("queue_length", 0), not b.simulator))

    def job(self, job_id: str):
        return _CloudJob(self, [job_id], [None], None).as_primitive_job()

    def me(self) -> dict:
        return self._request("GET", "/me")


class CloudBackend:
    is_local = False

    def __init__(self, service: CloudService, info: dict):
        self._service, self._info = service, info
        self.name: str = info["name"]
        self.provider: str = info.get("provider", "")
        self.simulator: bool = info.get("type") == "simulator"
        self.num_qubits: int = min(int(info.get("num_qubits", 0)), CLOUD_MAX_QUBITS) if self.simulator else int(info.get("num_qubits", 0))
        gates = info.get("native_gates") or ["any"]
        self.basis_gates: list[str] | None = None if "any" in gates else [g for g in gates if g in CLOUD_GATES] or None

    def status(self) -> BackendStatus:
        i = self._service._request("GET", f"/backends/{self.name}")
        return BackendStatus(self.name, i["status"] == "online", int(i.get("queue_length", 0)), i["status"])

    @property
    def properties(self) -> dict:
        return dict(self._info)

    def _run_sampler(self, circuits: list[QuantumCircuit], shots: int, seed: int | None):
        from ..transpiler import transpile
        ids, maps = [], []
        for k, circ in enumerate(circuits):
            ops = list(flatten(circ))
            measured: set[int] = set()
            for ins in ops:
                if ins.name == "reset" or (ins.name not in ("measure", "barrier") and measured & set(ins.qubits)):
                    raise IsaError("Mid-circuit measurement and reset run on the local simulator in this edition.", "Use Sampler(LocalSimulator()).")
                if ins.name == "measure":
                    measured.add(ins.qubits[0])
            if circ.num_qubits > self.num_qubits:
                raise IsaError(f"Circuit uses {circ.num_qubits} qubits; {self.name} accepts {self.num_qubits}.", code="QK-1003")
            safe = transpile(circ, basis_gates=CLOUD_GATES, optimization_level=0)
            qasm = _cloud_qasm(safe)
            res = self._service._request("POST", "/jobs", {
                "backend": self.name, "primitive": "sampler",
                "pubs": [{"circuit": {"format": "qasm3", "data": qasm}, "shots": shots}],
                "options": {"seed": None if seed is None else seed + k, "name": circ.name, "sdk_version": __version__,
                            "optimization_level": (circ.metadata.get("transpile") or {}).get("optimization_level", 1)},
            })
            ids.append(res["job_id"])
            maps.append(circ)
        return _CloudJob(self._service, ids, maps, shots).as_primitive_job()

    def __repr__(self):
        return f"<CloudBackend '{self.name}' {'simulator' if self.simulator else 'QPU'} {self.num_qubits} qubits>"


def _cloud_qasm(qc: QuantumCircuit) -> str:
    """Single register ``q`` and bits ``c`` with c[i] = measure q[i] — the cloud's accepted subset."""
    from ..qasm import _angle
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"qubit[{qc.num_qubits}] q;", f"bit[{qc.num_qubits}] c;"]
    for ins in flatten(qc):
        qs = ", ".join(f"q[{q}]" for q in ins.qubits)
        if ins.name == "measure":
            lines.append(f"c[{ins.qubits[0]}] = measure q[{ins.qubits[0]}];")
        elif ins.name == "barrier":
            lines.append(f"barrier {qs};")
        else:
            params = f"({', '.join(_angle(p) for p in ins.params)})" if ins.params else ""
            lines.append(f"{ins.name}{params} {qs};")
    return "\n".join(lines) + "\n"


class _CloudJob:
    def __init__(self, service: CloudService, ids: list[str], circuits: list, shots: int | None):
        self.service, self.ids, self.circuits, self.shots = service, ids, circuits, shots

    def status(self) -> str:
        states = [self.service._request("GET", f"/jobs/{i}")["status"] for i in self.ids]
        for s in ("ERROR", "CANCELLED", "RUNNING", "VALIDATING", "QUEUED"):
            if s in states:
                return s
        return "DONE"

    def cancel(self) -> bool:
        return all(self.service._request("POST", f"/jobs/{i}/cancel").get("cancelled") for i in self.ids)

    def fetch(self, timeout: float | None):
        from ..primitives import PrimitiveResult, PubResult, _register_arrays, DataBin, BitArray
        deadline = None if timeout is None else time.time() + timeout
        pubs = []
        for jid, circ in zip(self.ids, self.circuits):
            delay = 0.5
            while True:
                info = self.service._request("GET", f"/jobs/{jid}")
                if info["status"] == "DONE":
                    break
                if info["status"] in ("ERROR", "CANCELLED"):
                    raise JobError(f"Job {jid} {info['status']}: {info.get('error_message') or ''}".strip(), code=info.get("error_code"))
                if deadline and time.time() > deadline:
                    raise JobError(f"Timed out waiting for job {jid} (status {info['status']}).", "Call job.result() again later.")
                time.sleep(delay)
                delay = min(delay * 1.5, 5)
            res = self.service._request("GET", f"/jobs/{jid}/results")
            counts: dict[str, int] = res["pubs"][0]["counts"]
            if circ is None:
                n = len(next(iter(counts), ""))
                vals = np.repeat([int(k, 2) for k in counts], list(counts.values())) if counts else np.zeros(0, dtype=np.int64)
                pubs.append(PubResult(DataBin(c=BitArray(vals, n)), {"job_id": jid}))
                continue
            # Server keys: measured qubits in ascending order, highest first. Map back onto classical bits.
            qmap: dict[int, int] = {}
            for ins in flatten(circ):
                if ins.name == "measure":
                    qmap[ins.qubits[0]] = ins.clbits[0]
            mq = sorted(qmap)
            values = []
            for key, cnt in counts.items():
                v = 0
                for pos, q in enumerate(mq):
                    if key[len(key) - 1 - pos] == "1":
                        v |= 1 << qmap[q]
                values.extend([v] * cnt)
            pubs.append(PubResult(_register_arrays(circ, np.array(values, dtype=np.int64)), {"job_id": jid, "shots": self.shots, **res.get("metadata", {})}))
        return PrimitiveResult(pubs, {"job_ids": self.ids})

    def as_primitive_job(self):
        from ..primitives import PrimitiveJob
        return PrimitiveJob(None, ",".join(self.ids), fetch=self.fetch, status_fn=self.status, cancel_fn=self.cancel)


__all__ = ["CloudService", "CloudBackend", "CLOUD_GATES"]
