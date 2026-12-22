#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Measurement noise: OQKD (Lanczos on Ht, walk) and unitary Lanczos (Szego recursion on U), in closed loop.

Model: Gaussian noise of standard deviation sigma on each measured moment, at each depth; the next polynomial is built
from the noisy coefficients (noisy_lanczos.py, unitary_lanczos.py).
  OQKD: <Ht>_n and <Ht^2>_n;   unitary Lanczos: <q_n|U|q_n> (sigma/sqrt 2 per quadrature).
  (a)-(b) median (line) and quartiles (band) of |E_n - E0| over N_SEEDS realizations, for each sigma;
  (c) attained accuracy (median at the readout depth N_READ) as a function of the noise converted to energy:
      a sigma (OQKD), a sigma / tau (unitary Lanczos). C = median of eps/noise; exponent printed.

Time for N = 10: OQKD ~30 s; unitary ~4 min. Results are cached.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from article_plot_tools import FS_LEGEND, OQSD, EPS_MACH, article_rc, panel_tag
from models import FIGURE_SUFFIX, build_model, model_from_argv
from noisy_lanczos import noisy_error_statistics, run_noisy_lanczos
from unitary_lanczos import make_U_operator, ritz_ground_energies, run_unitary_lanczos

SCRIPT_DIR = Path(__file__).resolve().parent

# =============================================================================
# Parameters
# =============================================================================
MODEL_NAME = model_from_argv()     # "hubbard" (default) or "j1j2"
SIGMAS = [0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2]
N_SEEDS = 32                       # 6 in the first version (caches *_S6_*): zeta known only to +-40 %
SEED = 1234

N_HERMITIAN, N_READ_HERMITIAN = {"hubbard": (70, 60), "j1j2": (50, 45)}[MODEL_NAME]        # depth and readout depth (OQKD)
UNITARY_ETA = 0.9
N_UNITARY, N_READ_UNITARY = {"hubbard": (140, 130), "j1j2": (50, 45)}[MODEL_NAME]
if __import__("models").SIZE == "large":
    N_HERMITIAN, N_READ_HERMITIAN = {"hubbard": (130, 100), "j1j2": (90, 65)}[MODEL_NAME]
if __import__("models").SIZE == "large":
    N_UNITARY, N_READ_UNITARY = {"hubbard": (240, 180), "j1j2": (150, 105)}[MODEL_NAME]

results_dir = SCRIPT_DIR / "results_noise"
use_cache = True
show_plots = True
SHOW_RATIO = False                 # legend of (c): median of (attained accuracy / noise in energy)
save_figures = True
figure_prefix = "noise"   # + suffix of the model (FIGURE_SUFFIX)
FIGSIZE = (7.0, 2.35)
PREVIEW_SCALE = 2.0
COLORMAP = "viridis"
COLOR_RANGE = (0.0, 0.9)

# =============================================================================
# Calculations
# =============================================================================
P = build_model(MODEL_NAME, n_lanczos=N_HERMITIAN, with_lanczos=True)
E0 = P.E_exact
FLOOR = 10 * EPS_MACH * abs(E0)
sig_arr = np.asarray(SIGMAS, float)


def cached(tag, compute):
    path = results_dir / f"{P.prefix}_{tag}_S{N_SEEDS}_seed{SEED}.npz"
    if use_cache and path.exists():
        d = np.load(path)
        if np.array_equal(d["sigmas"], sig_arr):
            print(f"  {tag}: read from cache")
            return d["E"]
    print(f"  {tag}: computing...")
    E = compute()
    if use_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, E=E, sigmas=sig_arr)
    return E


def E_oqkd():
    r = run_noisy_lanczos(lambda V: P.Ht @ V, P.v0, N_HERMITIAN, SIGMAS, N_SEEDS, seed=SEED, verbose=False)
    return P.c + P.a * r["lam_min"]


def E_unitary():
    tau = UNITARY_ETA * np.pi
    r = run_unitary_lanczos(make_U_operator(P.Ht, tau), P.v0, N_UNITARY, sigmas=SIGMAS, n_seeds=N_SEEDS,
                            seed=SEED, verbose=False)
    E = np.full((r["a"].shape[0], N_UNITARY), np.nan)
    for i, a in enumerate(r["a"]):
        a = a[np.isfinite(a)]
        E[i, : a.size] = ritz_ground_energies(a, tau, P.a, P.c)
    return E


tau_u = UNITARY_ETA * np.pi
methods = [
    dict(label="OQKD", E=cached(f"oqkd_n{N_HERMITIAN}", E_oqkd), scale=P.a, n_read=N_READ_HERMITIAN, color="k"),
    dict(label=rf"{OQSD} ($\eta={UNITARY_ETA:g}$)", short=OQSD, legend=OQSD,
         E=cached(f"unitary_eta{UNITARY_ETA:g}_n{N_UNITARY}", E_unitary), scale=P.a / tau_u,
         n_read=N_READ_UNITARY, color="C3"),
]

print(f"\n{'method':22s} | attained accuracy for sigma = " + ", ".join(f"{s:.0e}" for s in sig_arr[1:]) + " | fit")
for m in methods:
    m["st"] = noisy_error_statistics(m["E"], E0, SIGMAS, N_SEEDS, FLOOR)
    k = m["n_read"] - 1
    m["acc"], m["acc_q1"], m["acc_q3"] = (m["st"][key][:, k] for key in ("med", "q1", "q3"))
    pos = sig_arr > 0
    x, y = m["scale"] * sig_arr[pos], m["acc"][pos]
    good = np.isfinite(y) & (y > 30 * FLOOR)
    p, logC = np.polyfit(np.log10(x[good]), np.log10(y[good]), 1) if good.sum() >= 2 else (np.nan, np.nan)
    m["p"], m["C"] = p, float(np.median((y / x)[good])) if good.any() else np.nan     # C: median of eps/noise
    print(f"{m.get('short', m['label'])[:22]:22s} | " + " ".join(f"{v:8.1e}" for v in y) +
          f" | exponent p={p:.2f}; C = median(eps/noise) = {m['C']:.3f}; per sigma: " +
          " ".join(f"{v:.2f}" for v in y / x))


# =============================================================================
# Figure
# =============================================================================
def make_figure(scale: float = 1.0):
    s = float(scale)
    with plt.rc_context(article_rc(s)):
        fig, axes = plt.subplots(1, 3, figsize=(FIGSIZE[0] * s, FIGSIZE[1] * s), layout="constrained")
        cols = plt.get_cmap(COLORMAP)(np.linspace(*COLOR_RANGE, len(SIGMAS)))
        for ax, m, tag in zip(axes[:2], methods, ("(a)", "(b)")):
            st = m["st"]
            n = np.arange(1, m["E"].shape[1] + 1)
            for i, (sg, col) in enumerate(zip(SIGMAS, cols)):
                if sg == 0:
                    ax.plot(n, st["med"][i], color="k", ls="--", lw=1.0 * s, zorder=5, label=r"$\sigma=0$")
                    continue
                ax.fill_between(n, st["q1"][i], st["q3"][i], color=col, alpha=0.25, lw=0)
                ax.plot(n, st["med"][i], color=col, lw=1.0 * s, label=rf"$\sigma=10^{{{int(round(np.log10(sg)))}}}$")
            ax.axvline(m["n_read"], color="0.6", ls=":", lw=0.7 * s)
            ax.set_yscale("log")
            ax.set_ylim(FLOOR / 3, 30)
            ax.set_xlim(0, min(n[-1] + 1, round(1.08 * m["n_read"])))
            ax.set_xlabel(r"number of iterations $n$")
            ax.set_ylabel(r"$|E_n-E_0|$ (median)")
            ax.text(0.05, 0.06, m["label"], transform=ax.transAxes, ha="left", va="bottom")
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=8))
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            panel_tag(ax, tag, s)
        hd, lb = axes[0].get_legend_handles_labels()                # common legend of (a) and (b), below the panels
        fig.legend(hd, lb, loc="outside lower left", ncol=len(lb), fontsize=FS_LEGEND * s, handlelength=1.6,
                   columnspacing=1.3, frameon=False)

        ax = axes[2]
        pos = sig_arr > 0
        for m, mk in zip(methods, ("o", "^")):
            x, y = m["scale"] * sig_arr[pos], m["acc"][pos]
            ax.errorbar(x, y, yerr=[y - m["acc_q1"][pos], m["acc_q3"][pos] - y], color=m["color"], marker=mk,
                        ms=3 * s, lw=1.0 * s, capsize=1.5 * s,
                        label=m.get("legend", m["label"]) + (rf", ratio ${m['C']:.2f}$" if SHOW_RATIO else ""))
        xr = np.array([1e-10, 1.0])
        ax.plot(xr, xr, color="0.5", ls="--", lw=0.8 * s, label=r"$\varepsilon=$ noise")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"noise in energy units $\delta E_\sigma$")
        ax.set_ylabel(r"attained accuracy $\varepsilon_\sigma$")
        ax.legend(loc="upper left", fontsize=FS_LEGEND * s, handlelength=1.5, borderaxespad=0.3)
        ax.set_ylim(3e-11, 30)
        ax.xaxis.set_major_locator(mticker.FixedLocator(10.0 ** np.arange(-9, 1, 3)))
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=8))
        ax.xaxis.set_minor_locator(mticker.NullLocator())
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        panel_tag(ax, "(c)", s)
    return fig


if save_figures:
    f = make_figure(1.0)
    f.savefig(SCRIPT_DIR / f"{figure_prefix}{FIGURE_SUFFIX[MODEL_NAME]}.pdf", bbox_inches="tight")
    f.savefig(SCRIPT_DIR / f"{figure_prefix}{FIGURE_SUFFIX[MODEL_NAME]}.png", dpi=300, bbox_inches="tight")
    plt.close(f)
    print(f"\nFigure saved: {figure_prefix}{FIGURE_SUFFIX[MODEL_NAME]}.pdf / .png")
if show_plots:
    make_figure(PREVIEW_SCALE)
    plt.show()
