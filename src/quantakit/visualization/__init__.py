"""Histograms and Bloch vectors. Text versions work everywhere; plots need ``pip install "quantakit[visualization]"``."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np


def _normalise(counts: Mapping[str, float]) -> dict[str, float]:
    total = sum(counts.values()) or 1
    return {k: v / total for k, v in counts.items()}


def text_histogram(counts: Mapping[str, float], width: int = 40, sort: str = "key", top: int | None = None) -> str:
    """A histogram as text — handy in terminals and printed exercises.

    >>> print(text_histogram({"00": 503, "11": 521}))
    00 │████████████████████████████████████▋   503 (49.1%)
    11 │████████████████████████████████████████ 521 (50.9%)
    """
    if not counts:
        return "(no counts)"
    items = sorted(counts.items(), key=(lambda kv: kv[0]) if sort == "key" else (lambda kv: -kv[1]))
    if top:
        items = sorted(items, key=lambda kv: -kv[1])[:top]
    total = sum(counts.values()) or 1
    peak = max(v for _, v in items)
    blocks = " ▏▎▍▌▋▊▉█"
    lines = []
    keyw = max(len(k) for k, _ in items)
    for k, v in items:
        full = v / peak * width
        bar = "█" * int(full) + (blocks[int((full - int(full)) * 8)] if full < width else "")
        val = f"{v:g}" if isinstance(v, int) or float(v).is_integer() else f"{v:.3f}"
        lines.append(f"{k.rjust(keyw)} │{bar.ljust(width)} {val} ({v / total:.1%})")
    out = "\n".join(lines)
    from ..circuit.drawer import unicode_ok
    if not unicode_ok():  # e.g. Windows consoles that aren't UTF-8
        out = out.translate(str.maketrans({"█": "#", "│": "|", **{c: "" for c in blocks[1:-1]}}))
    return out


def plot_histogram(data: "Mapping[str, float] | Sequence[Mapping[str, float]]", legend: Sequence[str] | None = None,
                   title: str | None = None, sort: str = "key", figsize=(7, 4)):
    """Bar chart of one or more count/probability dicts (matplotlib)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError('plot_histogram needs matplotlib: pip install "quantakit[visualization]"  (or use text_histogram)') from e
    series = [data] if isinstance(data, Mapping) else list(data)
    probs = [_normalise(s) for s in series]
    keys = sorted({k for p in probs for k in p})
    if sort == "value":
        keys.sort(key=lambda k: -probs[0].get(k, 0))
    fig, ax = plt.subplots(figsize=figsize)
    w = 0.8 / len(probs)
    palette = ["#3D3DD8", "#E8913A", "#1A7F4B", "#D6455B"]
    for i, p in enumerate(probs):
        xs = [j + i * w - 0.4 + w / 2 for j in range(len(keys))]
        bars = ax.bar(xs, [p.get(k, 0) for k in keys], width=w, color=palette[i % 4], label=(legend[i] if legend else None))
        for b, k in zip(bars, keys):
            v = p.get(k, 0)
            if v > 0:
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(keys, rotation=60 if len(keys) > 8 else 0, fontfamily="monospace")
    ax.set_ylabel("Probability")
    ax.set_xlabel("Outcome")
    if title:
        ax.set_title(title)
    if legend:
        ax.legend()
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def bloch_vectors(state) -> list[tuple[float, float, float]]:
    """(x, y, z) Bloch vector of every qubit of a Statevector (length < 1 means the qubit is entangled)."""
    from ..quantum_info import Statevector, partial_trace
    sv = state if isinstance(state, Statevector) else Statevector(state)
    n = sv.num_qubits
    out = []
    X = np.array([[0, 1], [1, 0]]); Y = np.array([[0, -1j], [1j, 0]]); Z = np.array([[1, 0], [0, -1]])
    for q in range(n):
        rho = partial_trace(sv, [k for k in range(n) if k != q]).data
        out.append(tuple(float(np.real(np.trace(rho @ P))) for P in (X, Y, Z)))
    return out


def plot_bloch_multivector(state, figsize=None):
    """One Bloch sphere per qubit (matplotlib)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover
        raise ImportError('plot_bloch_multivector needs matplotlib: pip install "quantakit[visualization]"') from e
    vecs = bloch_vectors(state)
    fig = plt.figure(figsize=figsize or (3 * len(vecs), 3.2))
    u, v = np.mgrid[0:2 * math.pi:30j, 0:math.pi:15j]
    for i, (x, y, z) in enumerate(vecs):
        ax = fig.add_subplot(1, len(vecs), i + 1, projection="3d")
        ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#ccc", lw=0.4)
        ax.quiver(0, 0, 0, x, y, z, color="#7A4DD8", lw=2.5, arrow_length_ratio=0.12)
        ax.set_title(f"q{i}")
        ax.set_box_aspect((1, 1, 1))
        ax.set_axis_off()
    return fig


__all__ = ["text_histogram", "plot_histogram", "bloch_vectors", "plot_bloch_multivector"]
