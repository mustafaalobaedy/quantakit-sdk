"""``from quantakit import qasm3`` then ``qasm3.dumps(qc)`` / ``qasm3.loads(text)``."""

from .qasm import loads


def dumps(circuit) -> str:
    from .qasm import dumps as _d
    return _d(circuit)


__all__ = ["dumps", "loads"]
