#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
w0_asymptotics.py: regime of very small ground-state weight, without statistical noise.

Recursions (OQKD, Szego eta = 0.9): noiseless cost model, Eq. (12),
    N = (scale/eps)^2 sum_{n<D_eps} Lambda_n^2,  scale = a (OQKD), a/tau (Szego).
Moments <Phi0|U^k|Phi0> (same U), exact, with a fixed threshold delta (grid DELTAS): energy E_D(delta) for
D = 1..DMAX; D_eps(delta) = first dimension with |E_D - E0| <= eps. Corresponding cost: each moment is measured with
sigma = delta / DELTA_OVER_SIGMA (the threshold must dominate the noise), i.e. N = 2 D_eps / sigma^2.
Same ideal stopping rule (using E0) as the cost model of the recursions.

States Phi0(w0) = sqrt(w0)|E0> + sqrt(1-w0)|R> (as in lambda_vs_w0.py, whose caches are reused for w0 >= 1e-5).
Usage:
  python w0_asymptotics.py hubbard recursions --compute     (or j1j2; moments)
  python w0_asymptotics.py                                  (analysis, figure)
Caches: results_w0asym/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import eigsh

from article_plot_tools import article_rc, panel_tag
from lanczos_costs import Lambda_oqkd, krylov_dimension
from lanczos_true import tridiag_ground_energies, true_lanczos
from models import MODELS, build_model
from moments_threshold_core import load_R_moments, moments_at, prop_matrices, thresholded_energies
from unitary_lanczos import Lambda_unitary, make_U_operator, ritz_ground_energies, run_unitary_lanczos

SCRIPT_DIR = Path(__file__).resolve().parent
ETA = 0.9
TAU = ETA * np.pi
W0_OLD = list(np.logspace(np.log10(0.5), -5, 15))                # caches of lambda_vs_w0.py
W0_NEW = list(np.logspace(-5, -12, 22)[1:])                       # same step (1/3 of a decade), down to 1e-12
W0_LIST = W0_OLD + W0_NEW
LARGE = __import__("models").SIZE == "large"
D_STRIDE = 3                                                    # large sizes: D = 2, 5, 8, ... (floor = min over D)
if LARGE:                                                       # same w0 as lambda_vs_w0 (large sizes)
    W0_OLD = list(np.logspace(np.log10(0.5), -20, 42)); W0_NEW = []; W0_LIST = W0_OLD
DEPTH_NEW = {"hubbard": dict(oqkd=130, unitary=230), "j1j2": dict(oqkd=70, unitary=80)}
DMAX = {"hubbard": 240, "j1j2": 120}
if __import__("models").SIZE == "large":
    DEPTH_NEW = {"hubbard": dict(oqkd=160, unitary=300), "j1j2": dict(oqkd=100, unitary=180)}
if __import__("models").SIZE == "large":
    DMAX = {"hubbard": 400, "j1j2": 260}
DELTAS = 10.0 ** -np.arange(2, 15)                                # 1e-2 .. 1e-14 (1e-14: almost no threshold)
if LARGE:
    DELTAS = 10.0 ** -np.arange(4, 15, 2)                       # large sizes: 1e-4 ... 1e-14
DELTA_OVER_SIGMA = 10.0
EPS_LIST = (1e-4, 1e-6)
DELTA_FIXED = 1e-8                                                # fixed threshold (without choosing the best delta)
W0_SHOW = (1e-2, 1e-5, 1e-8, 1e-11)                               # convergence curves
RESULTS = SCRIPT_DIR / "results_w0asym"
TITLES = {"hubbard": "Hubbard chain", "j1j2": r"$J_1$–$J_2$ model"}


def setup(name):
    P = build_model(name, n_lanczos=5, with_lanczos=False, verbose=False)
    _, V = eigsh(P.H, k=1, which="SA")
    g = V[:, 0].astype(complex)
    g /= np.linalg.norm(g)
    v = P.v0 / np.linalg.norm(P.v0)
    g *= np.exp(-1j * np.angle(np.vdot(g, v)))
    R = v - np.vdot(g, v) * g
    return P, g, R / np.linalg.norm(R)


def rec_path(P, w):
    old = SCRIPT_DIR / f"results_overlap/{P.prefix}_clean_w{w:.3e}_eta{ETA:g}.npz"
    return old if old.exists() else RESULTS / f"{P.prefix}_rec_w{w:.3e}_eta{ETA:g}.npz"


def compute_recursions(name):
    P, g, R = setup(name)
    U = make_U_operator(P.Ht, TAU)
    RESULTS.mkdir(exist_ok=True)
    for w in W0_LIST:
        path = rec_path(P, w)
        if path.exists():
            continue
        phi0 = np.sqrt(w) * g + np.sqrt(1 - w) * R
        res = true_lanczos(P.Ht_op, phi0, DEPTH_NEW[name]["oqkd"])
        Eo = np.asarray(tridiag_ground_energies(res["alphas"], res["betas"], P.a, P.c), float)
        Lo = Lambda_oqkd(res["alphas"], res["betas"], "l1")
        a = run_unitary_lanczos(U, phi0, DEPTH_NEW[name]["unitary"], verbose=False)["a"][0]
        a = a[np.isfinite(a)]
        Eu = ritz_ground_energies(a, TAU, P.a, P.c)
        Lu = Lambda_unitary(a, "l1")
        np.savez(path, Eo=Eo, Lo=Lo, Eu=Eu, Lu=Lu)
        print(f"  {name} w0={w:.2e}: recursions cached (D_1e-4 OQKD {krylov_dimension(Eo, P.E_exact, 1e-4)}, "
              f"Szego {krylov_dimension(Eu, P.E_exact, 1e-4)})", flush=True)


def mom_path(P, w, name):
    return RESULTS / f"{P.prefix}_mom_w{w:.3e}_D{DMAX[name]}.npz"


def compute_moments(name):
    """Exact moments, E[delta, D] for each w0 (one file per w0)."""
    P, _, _ = setup(name)
    RESULTS.mkdir(exist_ok=True)
    old = RESULTS / f"{P.prefix}_moments_noiseless_D{DMAX[name]}.npz"          # old grouped cache: migration
    if old.exists():
        d = np.load(old)
        for i, w in enumerate(d["w0"]):
            if not mom_path(P, w, name).exists():
                np.savez(mom_path(P, w, name), E=d["E"][i], deltas=d["deltas"])
    grid = W0_LIST[::2] if LARGE else W0_LIST                       # large sizes: every other w0
    todo = [w for w in grid if not mom_path(P, w, name).exists()]
    if not todo:
        return
    M = load_R_moments(P, ETA, 2, DMAX[name] + 1)
    for w in todo:
        _, nu = moments_at(M, w)
        E = np.full((DELTAS.size, DMAX[name]), np.nan)
        for D in (range(2, DMAX[name] + 1, D_STRIDE) if LARGE else range(1, DMAX[name] + 1)):
            S, Mm = prop_matrices(nu, D)
            E[:, D - 1] = thresholded_energies(S, Mm, DELTAS, "prop", P, TAU)
        np.savez(mom_path(P, w, name), E=E, deltas=DELTAS)
        print(f"  {name} w0={w:.2e}: noiseless moments ({DELTAS.size} thresholds, D <= {DMAX[name]})", flush=True)


def load_moments(P, name):
    nan = np.full((DELTAS.size, DMAX[name]), np.nan)
    return np.array([np.load(mom_path(P, w, name))["E"] if mom_path(P, w, name).exists() else nan
                     for w in W0_LIST])                                         # [w0, delta, D]


# =============================================================================
# Analysis
# =============================================================================
def analyse(name):
    P, _, _ = setup(name)
    E0 = P.E_exact
    out = {"w0": np.array(W0_LIST)}
    rec = [np.load(rec_path(P, w)) for w in W0_LIST]
    Emom = load_moments(P, name)
    for eps in EPS_LIST:
        No, Nu, Do, Du = [], [], [], []
        for d in rec:
            for E, L, sc, NN, DD in ((d["Eo"], d["Lo"], P.a, No, Do), (d["Eu"], d["Lu"], P.a / TAU, Nu, Du)):
                D = krylov_dimension(np.asarray(E, float), E0, eps)
                DD.append(D if D else np.nan)
                NN.append(np.sum(np.asarray(L, float)[:D] ** 2) * (sc / eps) ** 2 if D else np.nan)
        err = np.abs(Emom - E0)                                   # [w0, delta, D]
        Dm = np.full(err.shape[:2], np.nan)
        for i in range(err.shape[0]):
            for j in range(err.shape[1]):
                k = np.flatnonzero(err[i, j] <= eps)
                if k.size:
                    Dm[i, j] = k[0] + 1
        sig = DELTAS / DELTA_OVER_SIGMA
        Nm = 2 * Dm / sig[None, :] ** 2
        out[eps] = dict(oqkd=np.array(No), unitary=np.array(Nu), Do=np.array(Do), Du=np.array(Du),
                        mom=Nm, Dm=Dm, mom_best=np.nanmin(np.where(np.isfinite(Nm), Nm, np.inf), axis=1))
    out["floor"] = np.nanmin(np.abs(Emom - E0), axis=2)          # best error over D, [w0, delta]
    return P, out


def report(name, P, A):
    w = A["w0"]
    print(f"\n=== {name} : smallest error (over D <= {DMAX[name]}) of the noiseless moments, per threshold")
    print("  w0      | " + " ".join(f"{d:7.0e}" for d in DELTAS))
    for i, wi in enumerate(w):
        print(f"  {wi:7.1e} | " + " ".join(f"{v:7.1e}" for v in A["floor"][i]))
    for eps in EPS_LIST:
        R = A[eps]
        print(f"  eps={eps:.0e} : w0 / log10 N OQKD, Szego, moments (best threshold: delta, D)")
        for i, wi in enumerate(w):
            j = int(np.nanargmin(np.where(np.isfinite(R["mom"][i]), R["mom"][i], np.inf))) \
                if np.isfinite(R["mom"][i]).any() else None
            mb = f"{np.log10(R['mom_best'][i]):5.1f} (delta={DELTAS[j]:.0e}, D={R['Dm'][i, j]:.0f})" if j is not None \
                else "  not reached"
            print(f"    {wi:7.1e}  OQKD {np.log10(R['oqkd'][i]):5.1f} (D={R['Do'][i]:.0f})  "
                  f"Szego {np.log10(R['unitary'][i]):5.1f} (D={R['Du'][i]:.0f})  moments {mb}")


def make_figure(results, scale=1.0):
    s = scale
    with plt.rc_context(article_rc(s)):
        fig, axes = plt.subplots(1, 2, figsize=(7.0 * s, 2.7 * s), layout="constrained")
        for ax, (name, (P, A)), tag in zip(axes, results.items(), ("(a)", "(b)")):
            R = A[1e-4]
            w = A["w0"]
            ax.plot(w, R["oqkd"], "o-", color="k", ms=2.5 * s, lw=1.0 * s, label="OQKD")
            ax.plot(w, R["unitary"], "^-", color="C3", ms=2.5 * s, lw=1.0 * s, label="Szegő recursion")
            ax.plot(w, R["mom_best"], "s-", color="C2", ms=2.5 * s, lw=1.0 * s, label=r"$U^k$ moments, best $\delta$")
            for j in range(0, DELTAS.size - 1, 2):
                ax.plot(w, R["mom"][:, j], "-", color="C2", lw=0.5 * s, alpha=0.4)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.invert_xaxis()
            ax.set_xlabel(r"ground-state weight $w_0$")
            ax.set_ylabel(r"shots at $\varepsilon=10^{-4}$")
            ax.text(0.03, 0.96, TITLES[name], transform=ax.transAxes, ha="left", va="top", fontsize=7 * s)
            if tag == "(a)":
                ax.legend(loc="lower right", fontsize=6 * s, frameon=False)
            panel_tag(ax, tag, s)
    return fig


# =============================================================================
# Fixed threshold DELTA_FIXED: convergence as a function of D and scan in w0
# =============================================================================
def fixed_delta(name, eps=1e-6):
    P, _, _ = setup(name)
    E0 = P.E_exact
    j = int(np.argmin(np.abs(np.log10(DELTAS / DELTA_FIXED))))
    err_m = np.abs(load_moments(P, name)[:, j, :] - E0)                    # [w0, D]
    rec = [np.load(rec_path(P, w)) for w in W0_LIST]
    err_o = [np.abs(np.asarray(d["Eo"], float) - E0) for d in rec]
    err_u = [np.abs(np.asarray(d["Eu"], float) - E0) for d in rec]

    def first(e):
        k = np.flatnonzero(e <= eps)
        return k[0] + 1 if k.size else np.nan

    out = dict(P=P, w0=np.array(W0_LIST), err_m=err_m, err_o=err_o, err_u=err_u, eps=eps,
               D_m=np.array([first(e) for e in err_m]), D_o=np.array([first(e) for e in err_o]),
               D_u=np.array([first(e) for e in err_u]),
               floor_m=np.nanmin(err_m, axis=1), floor_u=np.array([np.nanmin(e) for e in err_u]),
               floor_o=np.array([np.nanmin(e) for e in err_o]))
    sig = DELTA_FIXED / DELTA_OVER_SIGMA
    out["N_m"] = 2 * out["D_m"] / sig ** 2
    out["N_o"] = np.array([np.sum(np.asarray(d["Lo"], float)[: int(D)] ** 2) * (P.a / eps) ** 2
                           if np.isfinite(D) else np.nan for d, D in zip(rec, out["D_o"])])
    out["N_u"] = np.array([np.sum(np.asarray(d["Lu"], float)[: int(D)] ** 2) * (P.a / TAU / eps) ** 2
                           if np.isfinite(D) else np.nan for d, D in zip(rec, out["D_u"])])
    return out


def report_fixed(name, F):
    print(f"\n=== {name} : moments at fixed threshold delta = {DELTA_FIXED:.0e}, eps = {F['eps']:.0e}")
    print("  w0       | D_eps mom  Szego  OQKD | min error mom (D<=Dmax)   Szego  OQKD | log10 N mom  Szego  OQKD")
    for i, w in enumerate(F["w0"]):
        f = lambda v: f"{v:5.0f}" if np.isfinite(v) else "    -"
        g = lambda v: f"{np.log10(v):5.1f}" if np.isfinite(v) else "    -"
        print(f"  {w:8.1e} | {f(F['D_m'][i])} {f(F['D_u'][i])} {f(F['D_o'][i])} | "
              f"{F['floor_m'][i]:8.1e} {F['floor_u'][i]:8.1e} {F['floor_o'][i]:8.1e} | "
              f"{g(F['N_m'][i])} {g(F['N_u'][i])} {g(F['N_o'][i])}")


def make_fixed_figure(fixed, scale=1.0):
    s = scale
    floor = 1e-13
    cols = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(W0_SHOW)))
    with plt.rc_context(article_rc(s)):
        fig, axes = plt.subplots(3, 2, figsize=(7.0 * s, 7.2 * s), layout="constrained")
        for col, (name, F) in enumerate(fixed.items()):
            ax = axes[0, col]
            for w, c in zip(W0_SHOW, cols):
                i = int(np.argmin(np.abs(np.log10(F["w0"] / w))))
                em = np.maximum(F["err_m"][i], floor)
                eu = np.maximum(F["err_u"][i], floor)
                ax.plot(np.arange(1, em.size + 1), em, "-", color=c, lw=1.1 * s,
                        label=rf"$w_0=10^{{{int(round(np.log10(F['w0'][i])))}}}$")
                ax.plot(np.arange(1, eu.size + 1), eu, "--", color=c, lw=1.0 * s)
            ax.set_yscale("log")
            ax.set_ylim(floor / 2, 30)
            ax.set_xlabel(r"Krylov dimension $D$ / step $n$")
            ax.set_ylabel(r"$|E-E_0|$")
            ax.text(0.97, 0.96, TITLES[name] + "\nsolid: moments, " + rf"$\delta=10^{{{int(np.log10(DELTA_FIXED))}}}$"
                    + "\ndashed: Szeg\u0151", transform=ax.transAxes, ha="right", va="top", fontsize=6.5 * s)
            if col == 0:
                ax.legend(loc="lower left", fontsize=6 * s, frameon=False)
            panel_tag(ax, "(a)" if col == 0 else "(b)", s)

            ax = axes[1, col]
            ax.plot(F["w0"], np.maximum(F["floor_m"], floor), "s-", color="C2", ms=2.5 * s, lw=1.0 * s,
                    label=rf"moments, $\delta=10^{{{int(np.log10(DELTA_FIXED))}}}$, $D\leq{DMAX[name]}$")
            ax.plot(F["w0"], np.maximum(F["floor_u"], floor), "^-", color="C3", ms=2.5 * s, lw=1.0 * s,
                    label="Szeg\u0151")
            ax.plot(F["w0"], np.maximum(F["floor_o"], floor), "o-", color="k", ms=2.5 * s, lw=1.0 * s, label="OQKD")
            ax.axvline(DELTA_FIXED / DMAX[name], color="C2", ls=":", lw=0.9 * s)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.invert_xaxis()
            ax.set_xlabel(r"ground-state weight $w_0$")
            ax.set_ylabel("best attained accuracy")
            if col == 0:
                ax.legend(loc="center left", fontsize=6 * s, frameon=False)
            panel_tag(ax, "(c)" if col == 0 else "(d)", s)

            ax = axes[2, col]
            ax.plot(F["w0"], F["D_m"], "s-", color="C2", ms=2.5 * s, lw=1.0 * s)
            ax.plot(F["w0"], F["D_u"], "^-", color="C3", ms=2.5 * s, lw=1.0 * s)
            ax.plot(F["w0"], F["D_o"], "o-", color="k", ms=2.5 * s, lw=1.0 * s)
            ax.set_xscale("log")
            ax.invert_xaxis()
            ax.set_xlabel(r"ground-state weight $w_0$")
            ax.set_ylabel(rf"depth to reach $\varepsilon=10^{{{int(np.log10(F['eps']))}}}$")
            panel_tag(ax, "(e)" if col == 0 else "(f)", s)
    return fig


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--compute" in args:
        for name in [a for a in args if a in MODELS] or list(MODELS):
            if "recursions" in args or "moments" not in args:
                compute_recursions(name)
            if "moments" in args or "recursions" not in args:
                compute_moments(name)
        sys.exit(0)
    if "--fixed" in args:
        fixed = {name: fixed_delta(name) for name in MODELS}
        for name, F in fixed.items():
            report_fixed(name, F)
        f = make_fixed_figure(fixed)
        f.savefig(SCRIPT_DIR / "w0_fixed_delta.pdf", bbox_inches="tight")
        f.savefig(SCRIPT_DIR / "w0_fixed_delta.png", dpi=200, bbox_inches="tight")
        print("\nFigure saved: w0_fixed_delta.pdf / .png")
        sys.exit(0)
    results = {}
    for name in MODELS:
        P, A = analyse(name)
        report(name, P, A)
        results[name] = (P, A)
    f = make_figure(results)
    f.savefig(SCRIPT_DIR / "w0_asymptotics.pdf", bbox_inches="tight")
    f.savefig(SCRIPT_DIR / "w0_asymptotics.png", dpi=200, bbox_inches="tight")
    print("\nFigure saved: w0_asymptotics.pdf / .png")
