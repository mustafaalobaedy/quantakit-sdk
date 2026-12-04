"""``from quantakit import qasm2`` then ``qasm2.dumps(qc)`` / ``qasm2.loads(text)``."""

from .qasm import loads


def dumps(circuit) -> str:
    from .qasm import dumps2
    return dumps2(circuit)


__all__ = ["dumps", "loads"]
