#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lambda_vs_w0.py: normalization Lambda_{D_eps} of the polynomial at the depth that reaches EPS, as a function of the
ground-state weight w0, without noise, for OQKD and the unitary recursion (eta = ETA), on the two benchmarks.

Initial state of fixed shape: Phi0(w0) = sqrt(w0)|E0> + sqrt(1 - w0)|R>, |R> = part of the Neel state orthogonal
to |E0>.
Fit Lambda_{D_eps} = A w0^{-s} over w0 <= W_FIT (least squares in log-log scale).
Comparison: s ~ kappa/rho = (gamma - 2)/2 (the depth grows as ln(1/w0)/rho, Lambda as e^{kappa n}).
Caches in results_overlap/ (one file per model and per w0).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.sparse.linalg import eigsh

from article_plot_tools import FS_LEGEND, OQSD, article_rc, panel_tag, mark_reference_weights
from lanczos_costs import Lambda_oqkd, krylov_dimension
from lanczos_true import tridiag_ground_energies, true_lanczos
from models import build_model
from unitary_lanczos import Lambda_unitary, make_U_operator, ritz_ground_energies, run_unitary_lanczos

SCRIPT_DIR = Path(__file__).resolve().parent

# =============================================================================
# Parameters
# =============================================================================
EPS = 1e-6
ETA = 0.9
W0_LIST = list(np.logspace(np.log10(0.5), -5, 15))
W_FIT = 0.03
DEPTH = {"hubbard": dict(oqkd=90, unitary=170), "j1j2": dict(oqkd=45, unitary=50)}
if __import__("models").SIZE == "large":
    DEPTH = {"hubbard": dict(oqkd=150, unitary=280), "j1j2": dict(oqkd=100, unitary=170)}
if __import__("models").SIZE == "large":
    W0_LIST = list(np.logspace(np.log10(0.5), -20, 42))
results_dir = SCRIPT_DIR / "results_overlap"
show_plots = True
save_figures = True
figure_prefix = "lambda_vs_w0"
FIGSIZE = (7.0, 2.6)
PREVIEW_SCALE = 2.0
TITLES = {"hubbard": "Hubbard chain", "j1j2": r"$J_1$–$J_2$ model"}


def model_data(name):
    P = build_model(name, n_lanczos=5, with_lanczos=False, verbose=True)
    E0 = P.E_exact
    _, V = eigsh(P.H, k=1, which="SA")
    g = V[:, 0].astype(complex)
    g /= np.linalg.norm(g)
    v = P.v0 / np.linalg.norm(P.v0)
    g *= np.exp(-1j * np.angle(np.vdot(g, v)))
    R = v - np.vdot(g, v) * g
    R /= np.linalg.norm(R)
    tau = ETA * np.pi
    U = make_U_operator(P.Ht, tau)
    out = dict(w=[], oqkd=[], unitary=[], Do=[], Du=[], P=P)
    for w in W0_LIST:
        path = results_dir / f"{P.prefix}_clean_w{w:.3e}_eta{ETA:g}.npz"
        if path.exists():
            d = np.load(path)
            Eo, Lo, Eu, Lu = d["Eo"], d["Lo"], d["Eu"], d["Lu"]
        else:
            phi0 = np.sqrt(w) * g + np.sqrt(1 - w) * R
            res = true_lanczos(P.Ht_op, phi0, DEPTH[name]["oqkd"])
            Eo = np.asarray(tridiag_ground_energies(res["alphas"], res["betas"], P.a, P.c), float)
            Lo = Lambda_oqkd(res["alphas"], res["betas"], "l1")
            a = run_unitary_lanczos(U, phi0, DEPTH[name]["unitary"], verbose=False)["a"][0]
            a = a[np.isfinite(a)]
            Eu = ritz_ground_energies(a, tau, P.a, P.c)
            Lu = Lambda_unitary(a, "l1")
            results_dir.mkdir(exist_ok=True)
            np.savez(path, Eo=Eo, Lo=Lo, Eu=Eu, Lu=Lu)
        Do, Du = krylov_dimension(Eo, E0, EPS), krylov_dimension(Eu, E0, EPS)
        out["w"].append(w)
        out["Do"].append(Do)
        out["Du"].append(Du)
        out["oqkd"].append(Lo[Do - 1] if Do else np.nan)
        out["unitary"].append(Lu[Du - 1] if Du else np.nan)
        print(f"  w0={w:8.2e} | OQKD D={Do} Lambda_D={out['oqkd'][-1]:9.2e} | unitary D={Du} "
              f"Lambda_D={out['unitary'][-1]:9.2e}", flush=True)
    for k in ("w", "oqkd", "unitary"):
        out[k] = np.asarray(out[k], float)
    out["fit"] = {}
    m = out["w"] <= W_FIT
    for meth in ("oqkd", "unitary"):
        ok = m & np.isfinite(out[meth])
        slope, icpt = np.polyfit(np.log10(out["w"][ok]), np.log10(out[meth][ok]), 1)
        out["fit"][meth] = (-slope, icpt)
        print(f"  {name} {meth:8s} : Lambda_D ~ w0^-{-slope:.2f}")
    return out


results = {name: model_data(name) for name in ("hubbard", "j1j2")}


def make_figure(scale: float = 1.0):
    s = float(scale)
    with plt.rc_context(article_rc(s)):
        fig, axes = plt.subplots(1, 2, figsize=(FIGSIZE[0] * s, FIGSIZE[1] * s), layout="constrained")
        for ax, (name, res), tag in zip(axes, results.items(), ("(a)", "(b)")):
            handles = []
            for meth, col, lab in (("oqkd", "k", "OQKD"), ("unitary", "C3", rf"{OQSD}, $\eta={ETA:g}$")):
                ax.plot(res["w"], res[meth], "o", color=col, ms=3.2 * s)
                sl, b = res["fit"][meth]
                wf = res["w"][res["w"] <= W_FIT]
                ax.plot(wf, 10 ** b * wf ** (-sl), "--", color=col, lw=1.0 * s)
                # one legend entry per method: marker (data) and dashed line (fit), same colour
                handles.append(Line2D([], [], color=col, marker="o", ms=3.2 * s, ls="--", lw=1.0 * s,
                                      label=rf"{lab}, fit $w_0^{{-{sl:.2f}}}$"))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.invert_xaxis()
            ax.set_xlabel(r"ground-state weight $w_0$")
            ax.set_ylabel(rf"$\Lambda_{{D_\varepsilon}}$, $\varepsilon=10^{{{int(np.log10(EPS))}}}$")
            ax.text(0.04, 0.93, TITLES[name], transform=ax.transAxes, ha="left", va="top")
            ax.legend(handles=handles, loc="lower right", fontsize=FS_LEGEND * s)
            mark_reference_weights(ax, res["P"], s)
            panel_tag(ax, tag, s)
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
