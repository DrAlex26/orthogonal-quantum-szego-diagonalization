#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
claims_check.py: numerical check of six statements of the paper that no other script produces.

(1) Linear estimator (not in the paper): a_n = <Phi0|U|q_n> / prod_{m<n} rho_m. A precision sigma on a_n requires
    Lambda_n^2 / (sigma prod rho)^2 runs, i.e. a factor 1/prod rho^2 more than Lambda_n^2; for the diagonal estimator
    (Eq. 9), a_n = -conj(m_n)/conj(a_{n-1}): factor 1/|a_{n-1}|^2.
(2) Spectral window and OQKD: cost of OQKD (Eq. 12, sigma = eps/a') when the window (a', c') is that of the Pauli
    1-norm instead of the exact window; to be compared with the unitary recursion (analysis_eta_window.py).
(3) OQKD against thresholded Krylov diagonalization from the Chebyshev moments <T_k(H~)> (same oracle: the walk), at
    the weight of the Neel state, in the noiseless cost model of Sec. V B:
    N = 2D / sigma^2, sigma = min(eps/a, delta*/F_THRESH), delta* the largest threshold that reaches eps.
(4) Number of steps of the unitary recursion relative to OQKD (D_eps).
(5) Safety factor f of the threshold of the moments (delta = f sigma): fraction of the noisy realizations
    (floor_moments_dfacs.py, caches results_floor/*_moments_dfacs*.npz, weights w0 >= 1e-2) where the error exceeds
    100 times the noise in energy units (spurious eigenvalue), as a function of the dimension, for f = 10, 30, 100.
(6) Simple stopping rule (|E_n - E_(n-1)| < eps at three consecutive steps) on the noiseless recursion, for all
    weights: stopping depth and error at the stop; at small weights the rule stops on the plateau of the first
    excited level.

Usage: python claims_check.py
"""
from __future__ import annotations

import numpy as np

from lanczos_costs import Lambda_oqkd, krylov_dimension, shots_vs_accuracy
from lanczos_true import tridiag_ground_energies
from models import build_model
from moments_threshold_core import cheb_matrices, thresholded_energies
from ritz_preparation import szego_coefficients
from unitary_lanczos import Lambda_unitary, ritz_ground_energies

EPS = 1e-6
PAULI = {"hubbard": (40.0, -14.0), "j1j2": (54.0, 0.0)}      # (lambda, center) of the Pauli decomposition
F_THRESH = 100.0


def main():
    for name in ("hubbard", "j1j2"):
        P = build_model(name, n_lanczos=70, with_lanczos=True, verbose=False)
        x = np.asarray(P.Ht.diagonal()).real
        amp = np.asarray(P.v0, complex) / np.linalg.norm(P.v0)
        al, be = np.asarray(P.true_res["alphas"], float), np.asarray(P.true_res["betas"], float)
        Eo = np.asarray(tridiag_ground_energies(al, be, P.a, P.c), float)
        Do = krylov_dimension(Eo, P.E_exact, EPS)
        print(f"\n===== {name} (Neel, w0 = {P.w_neel:.2e})")

        # (1) and (4)
        for eta in (0.5, 0.9):
            tau = eta * np.pi
            a = szego_coefficients(np.exp(-1j * tau * x), amp, 200)
            Eu = ritz_ground_energies(a, tau, P.a, P.c)
            Du = krylov_dimension(Eu, P.E_exact, EPS)
            rho = np.sqrt(1 - np.abs(a) ** 2)
            prod = np.cumprod(np.r_[1.0, rho])[:Du]                 # prod_{m<n} rho_m, n < D
            div = 1 / np.abs(np.r_[1.0, a])[:Du] ** 2               # 1/|a_{n-1}|^2
            print(f"  (1) eta = {eta} : D_eps = {Du} ({Du / Do:.2f} x OQKD, D = {Do}) ; linear estimator, factor 1/prod rho^2 : "
                  f"median {np.median(1 / prod ** 2):.1e}, at D_eps {1 / prod[-1] ** 2:.1e} ; diagonal estimator, factor "
                  f"1/|a_(n-1)|^2 : median {np.median(div):.1f}, max {div.max():.1e} ; |a_n| -> {np.median(np.abs(a[Du // 2:Du])):.3f} "
                  f"(sin((1 - eta) pi / 2) = {np.sin((1 - eta) * np.pi / 2):.3f})")
        for eta in (0.9, 0.95):
            a = szego_coefficients(np.exp(-1j * eta * np.pi * x), amp, 200)
            Du = krylov_dimension(ritz_ground_energies(a, eta * np.pi, P.a, P.c), P.E_exact, EPS)
            print(f"  (4) eta = {eta} : D_eps(unitary) / D_eps(OQKD) = {Du} / {Do} = {Du / Do:.2f}")

        # (2)
        ref = None
        for lab, (a2, c2) in (("exact window", (P.a, P.c)), ("window 1.2 a", (1.2 * P.a, P.c)), ("Pauli 1-norm", PAULI[name])):
            Lam = Lambda_oqkd((P.a * al + P.c - c2) / a2, be * P.a / a2, "l1")
            Ns, Ds = shots_vs_accuracy(Eo, P.E_exact, Lam, lambda e: e / a2, [EPS])
            ref = ref or np.log10(Ns[0])
            print(f"  (2) OQKD, {lab:13s} (a'/a = {a2 / P.a:.2f}) : D = {Ds[0]:.0f}, log10 N_shots = {np.log10(Ns[0]):.1f} "
                  f"(+{np.log10(Ns[0]) - ref:.1f})")

        # (3)
        k = np.arange(8 * Do + 4)
        mu = (np.abs(amp) ** 2) @ np.cos(np.outer(np.arccos(np.clip(x, -1, 1)), k))
        deltas = 10.0 ** -np.arange(2, 13)
        Dg = [int(round(f * Do)) for f in (1, 1.5, 2, 3, 4)]
        err = np.array([np.abs(thresholded_energies(*cheb_matrices(mu, D), deltas, "cheb", P, 0.0) - P.E_exact) for D in Dg])
        ok = err < EPS                                              # [D, delta]
        reach = [d for j, d in enumerate(deltas) if ok[:, j].any()]
        NO = shots_vs_accuracy(Eo, P.E_exact, Lambda_oqkd(al, be, "l1"), lambda e: e / P.a, [EPS])[0][0]
        if reach:
            dstar = max(reach)
            D = Dg[int(np.argmax(ok[:, list(deltas).index(dstar)]))]
            sig = min(EPS / P.a, dstar / F_THRESH)
            NM = 2 * D / sig ** 2
            print(f"  (3) Chebyshev moments, thresholded : delta* = {dstar:.0e}, D = {D} ({D / Do:.1f} x OQKD), sigma = {sig:.1e} "
                  f"({'accuracy' if sig == EPS / P.a else 'threshold'}-limited), log10 N = {np.log10(NM):.1f} ; OQKD : log10 N = "
                  f"{np.log10(NO):.1f} (D = {Do}) ; difference {np.log10(NO / NM):.1f} orders")
        else:
            print("  (3) Chebyshev moments : eps not reached on the grid")


def spurious_rate():
    from pathlib import Path
    from protocol import TAU
    files = {"hubbard": ("N14_U4_alternating_moments_dfacs.npz", 21.7807), "j1j2": ("J1J2_L4x6_J20.5_pbc_neel_moments_dfacs_dense.npz", 15.3467)}
    for name, (f, a) in files.items():
        path = Path(__file__).resolve().parent / "results_floor" / f
        if not path.exists():
            print(f"  (5) {name} : cache {f} absent (python floor_moments_dfacs.py {name})")
            continue
        d = np.load(path)
        err, w, sig, D = d["err"], d["w0"], d["sigmas"], d["D"]
        sel = d["done"] & (w >= 1e-2)
        noise = (a * sig / TAU)[None, :, None, None]
        print(f"\n  (5) {name} : w0 = {['%.2g' % v for v in w[sel]]}, sigma = {list(sig)}, {err.shape[2]} seeds ; "
              f"fraction of realizations with error > 100 x noise")
        for k, fk in enumerate(d["dfacs"]):
            e = err[sel][..., k]
            frac = (~np.isfinite(e) | (e > 100 * noise)).mean(axis=(0, 1, 2))
            med = np.nanmedian(np.where(np.isfinite(e), e, np.nan) / noise, axis=(0, 1, 2))
            conv = int(np.argmax(med < 10)) if (med < 10).any() else None
            if conv is None:
                print(f"      delta = {fk:4.0f} sigma : median error never below 10 x noise ; smallest fraction {frac.min():.1%} "
                      f"(D = {D[frac.argmin()]}), at the largest D {frac[-1]:.1%}")
                continue
            after = frac[conv:]
            print(f"      delta = {fk:4.0f} sigma : converged (median) from D = {D[conv]} ; beyond : smallest fraction "
                  f"{after.min():.1%} (D = {D[conv + after.argmin()]}), largest {after.max():.1%}, at the largest D = {D[-1]} : {frac[-1]:.1%}")


def stopping_rule(k=3):
    import fig_noiseless_fixed_delta as fn
    for name in ("hubbard", "j1j2"):
        sm = fn.NoiselessData(name)
        for eps in (1e-3, 1e-6):
            rows = []
            for i, w0 in enumerate(sm.W):
                E = np.asarray(sm.rec[i]["Eu"], float)
                d, run, n = np.abs(np.diff(E)), 0, None
                for j in range(d.size):
                    run = run + 1 if d[j] < eps else 0
                    if run >= k:
                        n = j + 2
                        break
                rows.append((w0, n, abs(E[n - 1] - sm.P.E_exact) if n else np.inf))
            good = [r for r in rows if r[2] <= 100 * eps]
            bad = [r for r in rows if r[2] > 100 * eps]
            print(f"  (6) {name}, eps = {eps:.0e} : correct stops at {len(good)}/{len(rows)} weights (error at stop / eps between "
                  f"{min(r[2] for r in good) / eps:.2f} and {max(r[2] for r in good) / eps:.1f}) ; false stops for w0 <= "
                  f"{max(r[0] for r in bad):.0e} (error at stop {np.median([r[2] for r in bad]):.2f}, gap E1 - E0 = "
                  f"{sm.P.E1 - sm.P.E_exact:.2f})" if bad else f"  (6) {name}, eps = {eps:.0e} : correct stops at all weights")


if __name__ == "__main__":
    main()
    spurious_rate()
    print()
    stopping_rule()
