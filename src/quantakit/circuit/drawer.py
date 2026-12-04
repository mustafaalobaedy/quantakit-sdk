"""Text (and optional matplotlib) circuit diagrams."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from .parameter import ParameterExpression

if TYPE_CHECKING:
    from .quantumcircuit import QuantumCircuit, Instruction

_LABEL = {"id": "I", "x": "X", "y": "Y", "z": "Z", "h": "H", "s": "S", "sdg": "S†", "sx": "√X", "sxdg": "√X†",
          "t": "T", "tdg": "T†", "p": "P", "rx": "RX", "ry": "RY", "rz": "RZ", "u": "U", "reset": "|0>"}


def fmt_param(p) -> str:
    if isinstance(p, ParameterExpression):
        return str(p)
    v = float(p)
    for num, den, s in [(1, 1, "π"), (1, 2, "π/2"), (1, 4, "π/4"), (1, 8, "π/8"), (3, 4, "3π/4"), (1, 3, "π/3"), (2, 1, "2π")]:
        for sign in (1, -1):
            if abs(v - sign * num * math.pi / den) < 1e-9:
                return ("-" if sign < 0 else "") + s
    return f"{v:.3g}"


def _cells(ins: "Instruction") -> dict[int, str]:
    """Text for each qubit wire the instruction touches."""
    n, q, ps = ins.name, ins.qubits, ins.params
    par = f"({','.join(fmt_param(p) for p in ps)})" if ps else ""
    if ins.definition is not None:
        lab = ins.label or n
        return {qq: f"[{lab}]" if i == 0 else f"[{lab}:{i}]" for i, qq in enumerate(q)}
    if n == "measure":
        return {q[0]: f"M→{ins.clbits[0]}"}
    if n == "barrier":
        return {qq: "░" for qq in q}
    if n in ("cx", "ccx"):
        return {**{c: "■" for c in q[:-1]}, q[-1]: "⊕"}
    if n in ("cz",):
        return {q[0]: "■", q[1]: "■"}
    if n in ("cy", "ch", "cp", "crx", "cry", "crz"):
        base = {"cy": "Y", "ch": "H", "cp": "P", "crx": "RX", "cry": "RY", "crz": "RZ"}[n]
        return {q[0]: "■", q[1]: f"{base}{par}"}
    if n == "swap":
        return {q[0]: "×", q[1]: "×"}
    if n == "cswap":
        return {q[0]: "■", q[1]: "×", q[2]: "×"}
    if n in ("iswap", "rxx", "ryy", "rzz"):
        lab = {"iswap": "iSWAP", "rxx": "RXX", "ryy": "RYY", "rzz": "RZZ"}[n]
        return {q[0]: f"{lab}{par}", q[1]: f"{lab}{par}"}
    return {q[0]: f"{_LABEL.get(n, n.upper())}{par}"}


def _layers(qc: "QuantumCircuit") -> list[list["Instruction"]]:
    layers: list[list[Instruction]] = []
    busy: list[int] = [0] * max(qc.num_qubits, 1)
    for ins in qc.data:
        lo, hi = min(ins.qubits), max(ins.qubits)
        col = max(busy[lo:hi + 1])
        while len(layers) <= col:
            layers.append([])
        layers[col].append(ins)
        for k in range(lo, hi + 1):
            busy[k] = col + 1
    return layers


_ASCII = str.maketrans({"─": "-", "│": "|", "■": "*", "⊕": "+", "×": "x", "░": "|", "┼": "+", "→": ">", "†": "'", "√": "s", "π": "pi"})


def unicode_ok() -> bool:
    """True if stdout can print box-drawing characters (False on some Windows consoles)."""
    import os
    import sys
    if os.environ.get("QK_ASCII") == "1":
        return False
    enc = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        "─│■⊕█π".encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def draw_text(qc: "QuantumCircuit", ascii: bool | None = None) -> str:
    text = _draw_text(qc)
    if ascii is None:
        ascii = not unicode_ok()
    return text.translate(_ASCII) if ascii else text


def _draw_text(qc: "QuantumCircuit") -> str:
    n = qc.num_qubits
    if n == 0:
        return "(empty circuit)"
    names = []
    for r in qc.qregs:
        for i in range(r.size):
            names.append(f"{r.name}{i}: " if len(qc.qregs) > 1 or r.name != "q" else f"q{i}: ")
    width = max(len(s) for s in names)
    rows = [s.rjust(width) + "─" for s in names]
    gaps = [" " * width + " " for _ in range(n)]  # spacer rows between wires for vertical links
    for layer in _layers(qc):
        cells: dict[int, str] = {}
        links: set[int] = set()
        for ins in layer:
            cells.update(_cells(ins))
            if len(ins.qubits) > 1 and ins.name != "barrier":
                for k in range(min(ins.qubits), max(ins.qubits)):
                    links.add(k)
        w = max((len(c) for c in cells.values()), default=1)
        for k in range(n):
            if k in cells:
                text = cells[k].center(w, "─")
            elif k in links:
                text = "┼".center(w, "─")
            else:
                text = "─" * w
            rows[k] += "─" + text + "─"
            gaps[k] += " " + ("│".center(w) if k in links else " " * w) + " "
    out = []
    for k in range(n):
        out.append(rows[k])
        if k < n - 1:
            out.append(gaps[k].rstrip())
    if qc.num_clbits:
        out.append(" " * width + f"  classical bits: {', '.join(f'{r.name}[{r.size}]' for r in qc.cregs)}")
    return "\n".join(out)


def draw_mpl(qc: "QuantumCircuit"):
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError("Drawing with output='mpl' needs matplotlib: pip install \"quantakit[visualization]\"") from e
    layers = _layers(qc)
    fig, ax = plt.subplots(figsize=(1.2 + 0.8 * len(layers), 0.7 + 0.6 * qc.num_qubits))
    n = qc.num_qubits
    for k in range(n):
        y = n - 1 - k
        ax.plot([0, len(layers) + 0.5], [y, y], color="#5B6070", lw=1, zorder=0)
        ax.text(-0.2, y, f"q{k}", ha="right", va="center", fontsize=10)
    colors = {"h": "#D6455B", "s": "#D6455B", "sdg": "#D6455B", "sx": "#D6455B", "x": "#2F6FDE", "y": "#2F6FDE", "z": "#2F6FDE",
              "t": "#138A84", "tdg": "#138A84", "p": "#138A84", "rx": "#7A4DD8", "ry": "#7A4DD8", "rz": "#7A4DD8", "u": "#7A4DD8"}
    for col, layer in enumerate(layers, start=1):
        for ins in layer:
            ys = [n - 1 - q for q in ins.qubits]
            if len(ys) > 1 and ins.name != "barrier":
                ax.plot([col, col], [min(ys), max(ys)], color="#3D3DD8", lw=1.5, zorder=1)
            for q, txt in _cells(ins).items():
                y = n - 1 - q
                if txt == "■":
                    ax.plot(col, y, "o", color="#3D3DD8", ms=7, zorder=2)
                elif txt in ("⊕", "×"):
                    ax.text(col, y, txt, ha="center", va="center", fontsize=16, color="#3D3DD8", zorder=2)
                elif txt == "░":
                    ax.plot([col, col], [y - 0.4, y + 0.4], color="#999", ls=":", zorder=1)
                else:
                    c = "#5B6070" if ins.name in ("measure", "reset") else colors.get(ins.name, "#3D3DD8")
                    ax.text(col, y, txt, ha="center", va="center", fontsize=9, color="white", zorder=3,
                            bbox=dict(boxstyle="round,pad=0.35", fc=c, ec=c))
    ax.set_xlim(-0.6, len(layers) + 0.8)
    ax.set_ylim(-0.8, n - 0.2)
    ax.axis("off")
    return fig
