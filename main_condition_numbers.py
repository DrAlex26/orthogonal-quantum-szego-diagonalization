#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conditioning of the non-orthogonal Krylov bases built from |Phi0>:
    monomials   b_k = Ht^k |Phi0> / ||Ht^k |Phi0>||      (normalized)
    Chebyshev   b_k = T_k(Ht) |Phi0>                       (||b_k|| <= 1; basis of the OQKD coefficients)
    propagator  b_k = U^k |Phi0>, U = exp(-i tau Ht), tau = eta pi   (||b_k|| = 1)
Gram matrix S_n = [<b_j|b_k>]_{j,k<=n}, kappa(S_n) = kappa(B_n)^2, B_n = [b_0 ... b_n]; kappa(B_n) by QR and then the
singular values of R. The curves are cut at the numerical threshold 1/eps_mach: below it, the double-precision
calculation is reliable (checked against an extended-precision calculation on the Gauss quadrature of the spectral
measure: agreement to 4 digits up to kappa ~ 5e15 for the three bases).

Relation to the closed loop (option SHOW_LAMBDA2): if the orthonormal vectors are psi_k = sum_j c_kj b_j
(C triangular), then kappa(S_n) = kappa(C_n)^2 and, with ||b_j|| <= 1, ||b_0|| = 1,
    max_{k<=n} Lambda_k^2 / (n+1)  <=  kappa(S_n)  <=  (n+1) sum_{k<=n} Lambda_k^2,      Lambda_k = sum_j |c_kj|,
where Lambda_k is the normalization of the closed loop: OQKD (Chebyshev basis) or unitary Lanczos (basis U^k).
The bound is checked and printed.

Time for N = 10: ~1 min (vectors + QR), plus the unitary Lanczos recursion if the cache results_unitary/ is missing.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from article_plot_tools import FS_LEGEND, FS_NOTE, EPS_MACH, article_rc
from models import FIGURE_SUFFIX, UNITARY_DEPTH, build_model, model_from_argv
from lanczos_costs import Lambda_oqkd
from unitary_lanczos import Lambda_unitary, make_U_operator, run_unitary_lanczos

SCRIPT_DIR = Path(__file__).resolve().parent

# =============================================================================
# Parameters
# =============================================================================
MODEL_NAME = model_from_argv()     # "hubbard" (default) or "j1j2"
N_MAX = 140                    # maximal dimension of the basis (n = 0..N_MAX)
ETAS = (0.5, 0.9)              # propagators U = exp(-i eta pi Ht)
SHOW_LAMBDA2 = False           # dotted lines: Lambda_n^2 of the corresponding closed loop
KAPPA_CUT = 1.0 / EPS_MACH     # numerical threshold (double precision): the figure is cut above it
X_MAX = {"hubbard": 90, "j1j2": 40}[MODEL_NAME]   # end of the n axis (beyond it, all curves exceed the threshold)
if __import__("models").SIZE == "large":
    X_MAX = {"hubbard": 95, "j1j2": 60}[MODEL_NAME]

results_dir = SCRIPT_DIR / "results_unitary"
show_plots = True
save_figures = True
figure_prefix = "condition_numbers"   # + suffix of the model (FIGURE_SUFFIX)
FIGSIZE = (3.4, 2.6)
PREVIEW_SCALE = 2.0

# =============================================================================
# Calculations
# =============================================================================
P = build_model(MODEL_NAME, n_lanczos=N_MAX + 10, with_lanczos=True)
v0 = P.v0.astype(complex) / np.linalg.norm(P.v0)


def krylov_basis(kind, tau=None):
    B = np.zeros((v0.size, N_MAX + 1), dtype=complex)
    b, b_prev = v0.copy(), None
    U = make_U_operator(P.Ht, tau) if kind == "propagator" else None
    for k in range(N_MAX + 1):
        B[:, k] = b
        if kind == "monomial":
            b = P.Ht @ b
            b /= np.linalg.norm(b)                       # normalization (the conditioning is that of the normalized b_k)
        elif kind == "chebyshev":
            b, b_prev = (P.Ht @ b if k == 0 else 2 * (P.Ht @ b) - b_prev), b
        else:
            b = U(b)
    return B


def kappa_gram(B):
    """kappa(S_n) = kappa(B_n)^2 for n = 0..N_MAX, from B = QR (R upper triangular)."""
    R = np.linalg.qr(B, mode="r")
    out = np.empty(B.shape[1])
    for n in range(B.shape[1]):
        s = np.linalg.svd(R[: n + 1, : n + 1], compute_uv=False)
        out[n] = (s[0] / s[-1]) ** 2
    return out


def unitary_a(eta):
    path = results_dir / f"{P.prefix}_unitary_eta{eta:g}_n{UNITARY_DEPTH[MODEL_NAME]}.npz"
    if path.exists():
        a = np.load(path)["a"]
    else:
        a = run_unitary_lanczos(make_U_operator(P.Ht, eta * np.pi), P.v0, UNITARY_DEPTH[MODEL_NAME], verbose=False)["a"][0]
    return a[np.isfinite(a)]


curves = [dict(label=r"$\widetilde H^k$", kappa=kappa_gram(krylov_basis("monomial")), color="0.7", ls="-", lw=2.6)]
Lam_cheb = Lambda_oqkd(P.true_res["alphas"], P.true_res["betas"], "l1")
curves.append(dict(label=r"$T_k(\widetilde H)$", kappa=kappa_gram(krylov_basis("chebyshev")), color="k", ls="-",
                   Lam=Lam_cheb))
cmap = plt.get_cmap("viridis")
for i, eta in enumerate(ETAS):
    curves.append(dict(label=rf"$U^k$, $\eta={eta:g}$", kappa=kappa_gram(krylov_basis("propagator", eta * np.pi)),
                       color=cmap(0.25 + 0.45 * i), ls="-", Lam=Lambda_unitary(unitary_a(eta), "l1")))

print(f"{'basis':22s} | n where kappa(S_n) reaches 1/eps_mach | check of the bound max L^2/(n+1) <= kappa <= (n+1) sum L^2")
for c in curves:
    k = c["kappa"]
    n_cut = int(np.argmax(k > KAPPA_CUT)) if np.any(k > KAPPA_CUT) else None
    msg = f"{c['label']:22s} | n = {n_cut}"
    if "Lam" in c:
        L2 = c["Lam"][: N_MAX + 1] ** 2
        m = min(L2.size, k.size, n_cut or k.size)
        n = np.arange(m)
        lo = np.maximum.accumulate(L2[:m]) / (n + 1)
        hi = (n + 1) * np.cumsum(L2[:m])
        ok = np.all((lo <= k[:m] * (1 + 1e-6)) & (k[:m] <= hi * (1 + 1e-6)))
        msg += f" | bound satisfied for n < {m} : {ok} ; kappa/Lambda^2 in [{np.min(k[1:m]/L2[1:m]):.2f}, {np.max(k[1:m]/L2[1:m]):.2f}]"
    print(msg)


# =============================================================================
# Figure
# =============================================================================
def make_figure(scale: float = 1.0):
    s = float(scale)
    with plt.rc_context(article_rc(s)):
        fig, ax = plt.subplots(figsize=(FIGSIZE[0] * s, FIGSIZE[1] * s), layout="constrained")
        for c in curves:
            k = c["kappa"]
            n = np.arange(k.size)
            keep = k <= KAPPA_CUT
            last = int(np.argmax(~keep)) if np.any(~keep) else k.size   # first n above the threshold
            ax.plot(n[: last + 1], np.minimum(k[: last + 1], KAPPA_CUT), color=c["color"], ls=c["ls"],
                    lw=c.get("lw", 1.2) * s, label=c["label"])
            if SHOW_LAMBDA2 and "Lam" in c:
                L2 = c["Lam"][: N_MAX + 1] ** 2
                nl = np.arange(L2.size)
                keepL = L2 <= KAPPA_CUT
                lastL = int(np.argmax(~keepL)) if np.any(~keepL) else L2.size
                ax.plot(nl[: lastL + 1], np.minimum(L2[: lastL + 1], KAPPA_CUT), color=c["color"], ls="--",
                        lw=0.8 * s)
        ax.axhline(KAPPA_CUT, color="0.4", ls=":", lw=0.8 * s)
        # label of the cut, placed in the widest interval between the depths where the curves reach it
        cuts = sorted({0.0, float(X_MAX)} | {float(np.argmax(c["kappa"] > KAPPA_CUT)) for c in curves
                                              if np.any(c["kappa"] > KAPPA_CUT) and np.argmax(c["kappa"] > KAPPA_CUT) < X_MAX})
        gaps = np.diff(cuts)
        x_lab = cuts[int(np.argmax(gaps))] + 0.5 * gaps.max()
        ax.text(x_lab, KAPPA_CUT / 4, r"$1/\epsilon_{\mathrm{mach}}$", ha="center", va="top", fontsize=9 * s,
                color="0.3")
        ax.set_yscale("log")
        ax.set_ylim(1, KAPPA_CUT * 1.5)
        ax.set_xlim(0, X_MAX)
        ax.set_xlabel(r"Krylov depth $n$")
        ax.set_ylabel(r"condition number $\kappa(S_n)$")
        ax.yaxis.set_major_locator(mticker.FixedLocator(10.0 ** np.arange(0, 17, 4)))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        handles, labels = ax.get_legend_handles_labels()
        if SHOW_LAMBDA2:
            handles.append(plt.Line2D([], [], color="k", ls="--", lw=0.8 * s))
            labels.append(r"$\Lambda_n^2$ (closed loop)")
        ax.legend(handles, labels, loc="lower right", fontsize=FS_LEGEND * s, handlelength=1.8)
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
