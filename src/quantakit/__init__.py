"""QuantaKit SDK — build, simulate and run quantum circuits.

Book Edition 1.0: the public API documented at https://quantakit.my/docs is stable for every 1.x release.
Everything runs offline on the built-in local simulator; the cloud is optional.

>>> from quantakit import QuantumCircuit
>>> from quantakit.primitives import Sampler
>>> qc = QuantumCircuit(2); qc.h(0); qc.cx(0, 1); qc.measure_all()
>>> counts = Sampler().run([qc], shots=1000, seed=7).result()[0].data.meas.get_counts()
"""

from .version import __version__, BOOK_EDITION
from .exceptions import (
    QuantaKitError, CircuitError, TranspilerError, IsaError, BackendError, JobError, AuthError, QuotaError,
)
from .circuit import QuantumCircuit, QuantumRegister, ClassicalRegister, Parameter, ParameterVector, Gate
from .transpiler import transpile
from .sim import LocalSimulator

__all__ = [
    "__version__", "BOOK_EDITION",
    "QuantumCircuit", "QuantumRegister", "ClassicalRegister", "Parameter", "ParameterVector", "Gate",
    "transpile", "LocalSimulator",
    "QuantaKitError", "CircuitError", "TranspilerError", "IsaError", "BackendError", "JobError", "AuthError", "QuotaError",
]
