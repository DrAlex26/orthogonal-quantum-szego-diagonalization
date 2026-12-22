#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gamma_vs_eta.py: exponent gamma of N_shots ~ eps^-gamma as a function of eta, for the two benchmarks.

N_shots(eps) = (1/sigma^2) sum_{n<D_eps} Lambda_n^2, sigma = eps tau/a (unitary Lanczos), eps/a (OQKD).
Fit of log10 N_shots over FIT_RANGE (the whole range must be reached, otherwise gamma = NaN).

Decomposition: the sum is dominated by its last term; if Lambda_n ~ e^{kappa n} and |E_n - E0| ~ e^{-rho n}, then
D_eps ~ ln(1/eps)/rho and
        gamma ~ 2 + 2 kappa / rho
(2: precision sigma proportional to eps; 2 kappa/rho: growth of Lambda^2 over the required depth).
kappa and rho are fitted for n between D(1e-3) and D(1e-9); the console compares 2 + 2 kappa/rho with the fitted gamma.

  Figure: gamma(eta); dashed lines: gamma of OQKD for the same model (same color).
  log10 N_shots(1e-6) is printed.
Time: ~10 min (Hubbard, 200 steps per eta), ~1 min (J1-J2). Caches in results_unitary/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from article_plot_tools import FS_LEGEND, OQSD, article_rc
from lanczos_costs import Lambda_oqkd, fit_power_law, krylov_dimension, shots_vs_accuracy
from models import build_model
from unitary_lanczos import Lambda_unitary, make_U_operator, ritz_ground_energies, run_unitary_lanczos

SCRIPT_DIR = Path(__file__).resolve().parent

# =============================================================================
# Parameters
# =============================================================================
ETAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99]
DEPTH = {"hubbard": 200, "j1j2": 50}       # depth of the unitary Lanczos recursion (J1-J2: ghosts beyond ~50)
if __import__("models").SIZE == "large":
    DEPTH = {"hubbard": 300, "j1j2": 180}
FIT_RANGE = (1e-3, 1e-9)
EPS_GRID = np.logspace(-2, -11, 181)
EPS_REPORT = 1e-6
results_dir = SCRIPT_DIR / "results_unitary"
show_plots = True
save_figures = True
figure_prefix = "gamma_vs_eta"
FIGSIZE = (3.4, 2.6)
PREVIEW_SCALE = 2.0
COLORS = {"hubbard": "C0", "j1j2": "C3"}
LABELS = {"hubbard": "Hubbard chain", "j1j2": r"$J_1$–$J_2$ model"}


def rates(E, E0, Lam, eps_hi=1e-3, eps_lo=1e-9):
    """kappa = slope of ln Lambda_n, rho = slope of -ln|E_n - E0| between D(eps_hi) and D(eps_lo)."""
    d1, d2 = krylov_dimension(E, E0, eps_hi), krylov_dimension(E, E0, eps_lo)
    if d1 is None or d2 is None or d2 - d1 < 3:
        return np.nan, np.nan
    n = np.arange(d1, d2 + 1)
    kappa = np.polyfit(n, np.log(Lam[n - 1]), 1)[0]
    err = np.maximum(np.abs(E[n - 1] - E0), 1e-300)
    rho = -np.polyfit(n, np.log(err), 1)[0]
    return kappa, rho


def analyse(model):
    P = build_model(model, n_lanczos=150, with_lanczos=True, verbose=True)
    E0, N = P.E_exact, DEPTH[model]
    out = dict(eta=[], gamma=[], logN=[], D=[], pred=[])
    Lam_o = Lambda_oqkd(P.true_res["alphas"], P.true_res["betas"], "l1")
    sh, _ = shots_vs_accuracy(P.E_true, E0, Lam_o, lambda e: e / P.a, EPS_GRID)
    so, Do = shots_vs_accuracy(P.E_true, E0, Lam_o, lambda e: e / P.a, [EPS_REPORT])
    k, r = rates(P.E_true, E0, Lam_o)
    out["oqkd"] = dict(gamma=fit_power_law(EPS_GRID, sh, FIT_RANGE)["gamma"], logN=np.log10(so[0]), D=Do[0],
                       pred=2 + 2 * k / r)
    print(f"\n{model} : OQKD gamma = {out['oqkd']['gamma']:.2f} (2 + 2 kappa/rho = {out['oqkd']['pred']:.2f}), "
          f"log10 N(1e-6) = {out['oqkd']['logN']:.1f}, D = {Do[0]}")
    print(f"{'eta':>5s} | {'D(1e-6)':>7s} | {'log10 N':>7s} | {'gamma':>5s} | {'kappa':>6s} {'rho':>6s} | 2+2k/rho")
    for eta in ETAS:
        tau = eta * np.pi
        path = results_dir / f"{P.prefix}_unitary_eta{eta:g}_n{N}.npz"
        if path.exists():
            a = np.load(path)["a"]
        else:
            a = run_unitary_lanczos(make_U_operator(P.Ht, tau), P.v0, N, verbose=False)["a"][0]
            results_dir.mkdir(exist_ok=True)
            np.savez(path, a=a)
        a = a[np.isfinite(a)]
        E = ritz_ground_energies(a, tau, P.a, P.c)
        Lam = Lambda_unitary(a, "l1")
        sh, _ = shots_vs_accuracy(E, E0, Lam, lambda e, t=tau: e * t / P.a, EPS_GRID)
        fit = fit_power_law(EPS_GRID, sh, FIT_RANGE)
        g = fit["gamma"] if np.isfinite(fit["eps_lo"]) and fit["eps_lo"] <= 1.01 * min(FIT_RANGE) else np.nan
        s6, D6 = shots_vs_accuracy(E, E0, Lam, lambda e, t=tau: e * t / P.a, [EPS_REPORT])
        k, r = rates(E, E0, Lam)
        for key, v in (("eta", eta), ("gamma", g), ("logN", np.log10(s6[0])), ("D", D6[0]), ("pred", 2 + 2 * k / r)):
            out[key].append(v)
        print(f"{eta:5.2f} | {D6[0]!s:>7s} | {np.log10(s6[0]):7.1f} | {g:5.2f} | {k:6.3f} {r:6.3f} | {2 + 2 * k / r:5.2f}")
    return out


results = {m: analyse(m) for m in ("hubbard", "j1j2")}


def make_figure(scale: float = 1.0):
    s = float(scale)
    with plt.rc_context(article_rc(s)):
        fig, ax = plt.subplots(figsize=(FIGSIZE[0] * s, FIGSIZE[1] * s), layout="constrained")
        for m, res in results.items():
            col = COLORS[m]
            ax.plot(res["eta"], res["gamma"], "o-", color=col, ms=3 * s, lw=1.1 * s, label=f"{OQSD}, {LABELS[m]}")
            ax.axhline(res["oqkd"]["gamma"], color=col, ls="--", lw=0.9 * s)     # OQKD (walk), same model
        ax.plot([], [], color="0.3", ls="--", lw=0.9 * s, label="OQKD (same colors)")
        ax.set_xlim(0, 1)
        ax.set_xlabel(r"filling $\eta$")
        ax.set_ylabel(r"exponent $\gamma$ of $N_{\mathrm{shots}}\propto\varepsilon^{-\gamma}$")
        ax.legend(loc="upper right", fontsize=FS_LEGEND * s)
    return fig


if save_figures:
    f = make_figure(1.0)
    f.savefig(SCRIPT_DIR / f"{figure_prefix}.pdf", bbox_inches="tight")
    f.savefig(SCRIPT_DIR / f"{figure_prefix}.png", dpi=300, bbox_inches="tight")
    plt.close(f)
    print(f"\nFigure saved: {figure_prefix}.pdf / .png")
if show_plots:
    make_figure(PREVIEW_SCALE)
    plt.show()
