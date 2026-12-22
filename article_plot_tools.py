# -*- coding: utf-8 -*-
"""
article_plot_tools.py

Common tools for the article-style (RevTeX) figures:
  - article_rc(scale)        : matplotlib parameters, everything is proportional to 'scale'
                               (1 = article size; > 1 = screen preview, same proportions);
  - clip_to_floor, positive_or_nan : data cleaning before a log scale;
  - divergence_depth         : depth where a run departs from the exact Lanczos (breakdown or plateau);
  - cheb_l1_from_lanczos     : Sum|a_m| of the Lanczos polynomials in the Chebyshev basis (OQKD reference);
  - finish_log_axis, panel_tag, figure_axes.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from fourier_tools import multiply_x_cheb, pad_to_same_length

EPS_MACH = np.finfo(float).eps

# Font sizes in points at article scale (figures are included at their natural width). Nothing in a figure is
# smaller than FS_NOTE.
FS_LEGEND = 8.5     # legends
FS_NOTE = 8.0       # in-panel annotations (curve labels, fitted exponents, markers)

# Names of the methods in legends, as in the paper.
OQSD = "OQSD"
RTQKD = "real-time QKD"


def article_rc(scale: float = 1.0) -> dict:
    s = float(scale)
    return {
        "font.family": "serif",
        "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "font.size": 9 * s,
        "axes.labelsize": 10 * s,
        "axes.linewidth": 0.6 * s,
        "legend.fontsize": FS_LEGEND * s,
        "legend.title_fontsize": FS_LEGEND * s,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.borderaxespad": 0.3,
        "xtick.labelsize": 9 * s,
        "ytick.labelsize": 9 * s,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.0 * s,
        "ytick.major.size": 3.0 * s,
        "xtick.minor.size": 1.5 * s,
        "ytick.minor.size": 1.5 * s,
        "xtick.major.width": 0.6 * s,
        "ytick.major.width": 0.6 * s,
        "xtick.minor.width": 0.5 * s,
        "ytick.minor.width": 0.5 * s,
        "xtick.major.pad": 3.0 * s,
        "ytick.major.pad": 3.0 * s,
        "lines.linewidth": 1.1 * s,
        "lines.markersize": 4.0 * s,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    }


def figure_axes(layout: str, scale: float, sharex: bool = True):
    """Two panels: 'single' (3.4 in, stacked) or 'double' (7 in, side by side)."""
    s = float(scale)
    if layout == "double":
        fig, axes = plt.subplots(1, 2, figsize=(7.0 * s, 2.6 * s), sharex=sharex, layout="constrained")
    else:
        fig, axes = plt.subplots(2, 1, figsize=(3.4 * s, 4.4 * s), sharex=sharex, layout="constrained")
    fig.get_layout_engine().set(h_pad=0.04 * s, w_pad=0.04 * s, hspace=0.06, wspace=0.06)
    return fig, axes


def clip_to_floor(values, floor: float) -> np.ndarray:
    """|values| clipped from below at the floor; NaN/inf stay NaN (not drawn)."""
    v = np.abs(np.asarray(values, dtype=float))
    v[~np.isfinite(v)] = np.nan
    return np.where(np.isnan(v), np.nan, np.maximum(v, floor))


def positive_or_nan(values) -> np.ndarray:
    v = np.asarray(values, dtype=float).copy()
    v[~np.isfinite(v) | (v <= 0.0)] = np.nan
    return v


def divergence_depth(E_run, E_ref, E0: float, floor: float) -> int | None:
    """First depth with |E_run - E_ref| > max(1e3 * floor, 3 |E_ref - E0|)."""
    E_run, E_ref = np.asarray(E_run, dtype=float), np.asarray(E_ref, dtype=float)
    n = min(len(E_run), len(E_ref))
    dev = np.abs(E_run[:n] - E_ref[:n])
    thr = np.maximum(1e3 * floor, 3.0 * np.abs(E_ref[:n] - E0))
    bad = np.flatnonzero(~np.isfinite(dev) | (dev > thr))
    return int(bad[0]) + 1 if bad.size else None


def cheb_l1_from_lanczos(alphas, betas) -> np.ndarray:
    """Sum|a_m| of the Lanczos polynomials p_n in the Chebyshev basis (convention betas[0] = 0)."""
    alphas, betas = np.real(np.asarray(alphas)), np.real(np.asarray(betas))
    p_prev, p_curr = np.zeros(1, dtype=complex), np.ones(1, dtype=complex)
    out = [1.0]
    for n in range(len(alphas)):
        if n + 1 >= len(betas) or betas[n + 1] <= 0:
            break
        xp, ap, bp = pad_to_same_length(multiply_x_cheb(p_curr), alphas[n] * p_curr, betas[n] * p_prev)
        p_prev, p_curr = p_curr, (xp - ap - bp) / betas[n + 1]
        out.append(float(np.sum(np.abs(p_curr))))
    return np.asarray(out[: len(alphas)])


def panel_tag(ax, tag: str, scale: float) -> None:
    s = float(scale)
    ax.annotate(tag, xy=(0, 1), xycoords="axes fraction", xytext=(-4 * s, 6 * s),
                textcoords="offset points", ha="right", va="bottom", fontsize=10 * s)


def mark_reference_weights(ax, P, scale: float = 1.0, color: str = "0.25") -> None:
    """Markers on the top edge of a w0 axis: weight of the Néel state (P.w_neel) and mean weight 1/dim of a random
    state of the symmetry sector (P.dim). Triangles straddle the frame, labels above."""
    s = float(scale)
    tr = ax.get_xaxis_transform()
    for w, lab in ((P.w_neel, "Néel"), (1.0 / P.dim, "random")):
        ax.plot([w], [1.0], marker="v", ms=4.2 * s, color=color, ls="none", transform=tr, clip_on=False, zorder=6)
        ax.annotate(lab, xy=(w, 1.0), xycoords=tr, xytext=(0, 3.5 * s), textcoords="offset points", ha="center",
                    va="bottom", fontsize=FS_NOTE * s, color=color)


def finish_log_axis(ax, tag: str, n_max: int, scale: float, numticks: int = 7) -> None:
    s = float(scale)
    ax.set_xlim(0, n_max + 1)
    ax.minorticks_on()
    ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=numticks))
    ax.yaxis.set_minor_locator(mticker.NullLocator())
    ax.annotate(tag, xy=(0, 1), xycoords="axes fraction", xytext=(-4 * s, 6 * s),
                textcoords="offset points", ha="right", va="bottom", fontsize=10 * s)


def regression_depth(E_run, E0: float, floor: float, factor: float = 100.0) -> int | None:
    """
    First depth where the error clearly RISES again: |E_n - E0| > max(1e3 * floor, factor * min_{m<n} |E_m - E0|).
    Suited to a recursion that is not expected to follow the exact Lanczos on H (Lanczos on A = g(tau H)):
    converging more slowly is not a failure, rising again is one.
    """
    err = np.abs(np.asarray(E_run, dtype=float) - E0)
    best = np.inf
    for n, e in enumerate(err):
        if not np.isfinite(e) or (n > 0 and e > max(1e3 * floor, factor * best)):
            return n + 1
        best = min(best, e)
    return None
