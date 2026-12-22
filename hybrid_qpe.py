#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hybrid_qpe.py: Szego recursion as state preparation for QPE.

Hybrid scheme at depth n:
  1. Szego recursion up to n (cost N_rec(n), target precision eps_n = Ritz error at depth n);
  2. preparation of the Ritz vector of the ground state |r_n> = r_n(U)|Phi0>, polynomial r_n = sum_j y_j phi_j (y:
     eigenvector of the truncated h), by GQSP: success 1/Lambda_R^2, Lambda_R = sum_k |coeff of r_n| (|r_n> normalized);
  3. QPE with M = 2 pi a/(tau eps) calls to U on |r_n>: the ground state is obtained with probability
     F_n = |<E0|r_n>|^2.
Costs in calls to U (total evolution time), to obtain the ground state once with accuracy eps:
  QPE alone  : C_QPE = M / w0                                (depth M)
  hybrid     : C_hyb = N_rec(n) + (n + 1) Lambda_R^2 / F + M / F    (depth n + M)
  recursion  : C_rec = sum_{k<D} Lambda_k^2 (k + 1) / sigma^2 , sigma = eps tau / a   (depth D)
Exact bound (Christoffel): F / Lambda_R^2 <= w0: post-selection gives back exactly what the fidelity gains; the gain
of the hybrid scheme comes from the failed attempts being short circuits (depth n), since the long QPE circuits are
run only after a successful preparation (1/F times instead of 1/w0).
Initial state: Neel, or Phi0(w0) = sqrt(w0)|E0> + sqrt(1 - w0)|R> for a given w0.

Usage:
  python hybrid_qpe.py            both benchmarks: prints the optimal n and gain, and draws hybrid_gain.pdf
                                  (gain C_QPE / C_hyb(n) as a function of the number of OQSD iterations n)
  python hybrid_qpe.py hubbard    one benchmark, detailed tables only
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh

from models import build_model
from unitary_lanczos import hessenberg_from_verblunsky, make_U_operator, verblunsky_polynomials

SCRIPT_DIR = Path(__file__).resolve().parent
ETA = 0.9
LARGE = __import__("models").SIZE == "large"
N_STEPS = {"hubbard": 200, "j1j2": 120} if LARGE else {"hubbard": 120, "j1j2": 45}
EPS_QPE = [1e-3, 1e-6]
W0_CASES = [None, 1e-3, 1e-5]          # None: Neel state
N_PLOT = 40                            # largest number of iterations shown in the figure


def szego_with_vectors(U, phi0, n_max):
    q = phi0 / np.linalg.norm(phi0)
    qs = q.copy()
    Q, a, a_prev = [q.copy()], [], -1.0 + 0j
    for _ in range(n_max):
        Uq = U(q)
        m = np.vdot(q, Uq)
        an = -np.conj(m) / np.conj(a_prev)
        if abs(an) >= 1:
            break
        rho = np.sqrt(1 - abs(an) ** 2)
        q, qs = (Uq - np.conj(an) * qs) / rho, (qs - an * Uq) / rho
        a.append(an)
        a_prev = an
        Q.append(q.copy())
    return np.array(a), Q


def hybrid_costs(P, tau, w_eff, Lam, rows, eps):
    """C_QPE and C_hyb(n) of Eq. (22) for the accuracy eps: (C_qpe, n, C_hyb, N_rec, preparations, QPE runs)."""
    M = 2 * np.pi * P.a / (tau * eps)
    n = np.array([r[0] for r in rows])
    err, F, LR = (np.array([r[k] for r in rows]) for k in (1, 2, 3))
    sig = np.maximum(err, eps) * tau / P.a
    N_rec = np.array([np.sum(Lam[:k] ** 2 * (np.arange(k) + 1)) for k in n]) / sig ** 2
    prep, qpe = (n + 1) * LR ** 2 / F, M / F
    return M / w_eff, n, N_rec + prep + qpe, N_rec, prep, qpe


def analyse(name, verbose=True):
    """For each initial weight: rows (n, Ritz error, fidelity F_n, Lambda_R) and the costs for each accuracy."""
    P = build_model(name, n_lanczos=5, with_lanczos=False, verbose=verbose)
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
    out = []
    for w0 in W0_CASES:
        phi0 = v if w0 is None else np.sqrt(w0) * g + np.sqrt(1 - w0) * R
        w_eff = abs(np.vdot(g, phi0)) ** 2 / np.vdot(phi0, phi0).real
        a, Q = szego_with_vectors(U, phi0, N_STEPS[name])
        polys = verblunsky_polynomials(np.r_[a, 0.0])         # phi_0 .. phi_len(a)
        Lam = np.array([np.sum(np.abs(p)) for p in polys])
        rows = []
        for n in range(1, len(a) + 1):
            h = hessenberg_from_verblunsky(a[:n])
            ev, Y = np.linalg.eig(h)
            i = int(np.argmax(np.angle(ev)))
            y = Y[:, i]
            psi = sum(y[j] * Q[j] for j in range(n))
            nrm = np.linalg.norm(psi)
            F = abs(np.vdot(g, psi)) ** 2 / nrm ** 2
            coeff = np.zeros(n, dtype=complex)
            for j in range(n):
                coeff[: polys[j].size] += y[j] * polys[j]
            LR = np.sum(np.abs(coeff)) / nrm
            err = abs(P.c - P.a * np.angle(ev[i]) / tau - E0)
            rows.append((n, err, F, LR))
        case = dict(w0=w0, w_eff=w_eff, rows=rows, costs={})
        if verbose:
            print(f"\n=== {name}, w0 = {w_eff:.2e}{' (Neel)' if w0 is None else ''}, eta = {ETA}")
            print(f"{'n':>4s} | {'error E':>9s} | {'F_n':>7s} | {'Lambda_R^2':>10s} | {'F/(w0 L_R^2)':>12s}")
            for n, err, F, LR in rows:
                if n in (2, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100) or n == len(rows):
                    print(f"{n:4d} | {err:9.2e} | {F:7.4f} | {LR**2:10.2e} | {F/(w_eff*LR**2):12.4f}")
        for eps in EPS_QPE:
            C_qpe, n, C, Nr, Cp, Cq = hybrid_costs(P, tau, w_eff, Lam, rows, eps)
            case["costs"][eps] = (C_qpe, n, C)
            k = int(np.argmin(C))
            errs = np.array([r[1] for r in rows])
            D = int(np.argmax(errs <= eps)) + 1 if np.any(errs <= eps) else None
            C_rec = (np.sum(Lam[:D] ** 2 * (np.arange(D) + 1)) / (eps * tau / P.a) ** 2) if D else np.nan
            M = 2 * np.pi * P.a / (tau * eps)
            print(f"  {name}, w0={w_eff:.1e}, eps={eps:.0e}: QPE alone C={C_qpe:.2e} (depth {M:.1e}) | recursion alone "
                  f"C={C_rec:.2e} (depth {D}) | optimal hybrid n={n[k]}: C={C[k]:.2e} (F={rows[k][2]:.3f} ; recursion "
                  f"{Nr[k]:.1e}, preparations {Cp[k]:.1e}, QPE {Cq[k]:.1e}) -> gain over QPE x{C_qpe / C[k]:.1f}")
        out.append(case)
    return out


def make_figure(results, scale: float = 1.0):
    """Gain C_QPE / C_hyb(n) as a function of the number of OQSD iterations n. Colours: initial weight;
    solid/filled: eps = 1e-6, dashed/open: eps = 1e-3. The maximum of each curve is marked; its value is written for
    eps = 1e-6."""
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    from matplotlib.lines import Line2D
    from article_plot_tools import FS_LEGEND, FS_NOTE, article_rc, panel_tag
    s = float(scale)
    titles = {"hubbard": "Hubbard chain", "j1j2": r"$J_1$–$J_2$ model"}
    cols = ("#1f5aa6", "#2a9d6f", "#c0392b")
    wlab = (r"N\'eel".replace("\\'e", "é"), r"$w_0=10^{-3}$", r"$w_0=10^{-5}$")
    styles = {1e-6: dict(ls="-", mfc=None), 1e-3: dict(ls="--", mfc="white")}
    with plt.rc_context(article_rc(s)):
        fig, axes = plt.subplots(1, 2, figsize=(7.0 * s, 2.9 * s), layout="constrained")
        for ax, (name, cases), tag in zip(axes, results.items(), ("(a)", "(b)")):
            top = 1.0
            for case, col in zip(cases, cols):
                for eps, st in styles.items():
                    C_qpe, n, C = case["costs"][eps]
                    keep = n <= N_PLOT
                    gain = C_qpe / C
                    ax.plot(n[keep], gain[keep], color=col, ls=st["ls"], lw=1.1 * s)
                    k = int(np.argmax(gain))
                    ax.plot(n[k], gain[k], "o", color=col, ms=4.2 * s, mfc=st["mfc"] or col, mew=1.0 * s, zorder=5)
                    if st["mfc"] is None:        # value of the maximum, for the smaller accuracy only (legibility)
                        ax.annotate(rf"$\times{gain[k]:.0f}$", xy=(n[k], gain[k]), xytext=(4 * s, 1.5 * s),
                                    textcoords="offset points", ha="left", va="bottom", fontsize=FS_NOTE * s,
                                    color=col, zorder=6, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
                    top = max(top, gain[k])
            ax.axhline(1.0, color="0.5", lw=0.7 * s, ls=":")
            ax.set_yscale("log")
            ax.set_xlim(0, N_PLOT)
            ax.set_ylim(0.1, top * 6)
            ax.yaxis.set_major_locator(mticker.LogLocator(base=10.0, numticks=8))
            ax.yaxis.set_minor_locator(mticker.NullLocator())
            ax.set_xlabel(r"number of OQSD iterations $n$")
            ax.set_ylabel(r"gain $C_{\mathrm{QPE}}/C_{\mathrm{hyb}}(n)$")
            ax.text(0.97, 0.06, titles[name], transform=ax.transAxes, ha="right", va="bottom")
            panel_tag(ax, tag, s)
        h = [Line2D([], [], color=c, lw=1.1 * s, label=lab) for c, lab in zip(cols, wlab)]
        h += [Line2D([], [], color="0.25", ls="-", marker="o", ms=4.2 * s, lw=1.1 * s, label=r"$\varepsilon=10^{-6}$"),
              Line2D([], [], color="0.25", ls="--", marker="o", mfc="white", ms=4.2 * s, lw=1.1 * s,
                     label=r"$\varepsilon=10^{-3}$")]
        fig.legend(handles=h, loc="outside upper center", ncol=len(h), fontsize=FS_LEGEND * s, columnspacing=1.5)
    return fig


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a in ("hubbard", "j1j2")]
    results = {name: analyse(name, verbose=bool(names)) for name in (names or ("hubbard", "j1j2"))}
    if not names:
        import matplotlib.pyplot as plt
        f = make_figure(results)
        for ext in ("pdf", "png"):
            f.savefig(SCRIPT_DIR / f"hybrid_gain.{ext}", dpi=300, bbox_inches="tight")
        plt.close(f)
        print("\nfigure: hybrid_gain.pdf")
