#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analysis_eta_window.py  (paper, Sec. V A, paragraph "Spectral window")

(1) eta > 1: the spectrum of H~ (exact window) occupies an arc of width 2 eta pi > 2 pi and wraps around the circle.
    For each eta the Szego recursion is run and the energy is read in two ways:
      - "naive"   : Ritz value of largest argument, E = c - (a/tau) arg z  (readout of the paper);
      - "a priori": among all energies compatible with each Ritz value (arg z + 2 pi k, x in [-1, 1]), the lowest
                    one in the window [E_prior - W, E_prior + W], where E_prior = E0 + PRIOR_ERR is a rough estimate
                    (for instance from a few steps at eta < 1): this lifts the branch ambiguity, as for aliasing
                    in QPE.
(2) Adaptive window: start from a pessimistic window (Pauli 1-norm: a' = lambda, c' = c_id), with a nominal eta of
    0.95 (effective eta = 0.95 a / lambda). After n1 steps, the extreme Ritz values give E0^(n1) (largest argument)
    and Emax^(n1) (smallest argument); restart with the window (Emax - E0)/2, (Emax + E0)/2 and eta = 0.95. The
    empty arc of the circle, of width 2 pi (1 - eta), is the margin against the error on the edges.
    Cost: phase 1 at a coarse precision sigma1 (edges a within ~ DELTA_EDGE), phase 2 with the usual cost model.

Simulation: U' = exp(-i tau' (H - c')/a') = exp(-i tau' (c - c')/a') * exp(-i (tau' a/a') H~), with H~ in the exact
window; the Chebyshev expansion of exp(-i t H~) holds for any t.
"""
from __future__ import annotations

import sys

import numpy as np

from lanczos_costs import Lambda_oqkd, shots_vs_accuracy
from models import UNITARY_DEPTH, build_model, model_from_argv
from unitary_lanczos import Lambda_unitary, hessenberg_from_verblunsky, make_U_operator, run_unitary_lanczos

MODEL_NAME = model_from_argv()
P = build_model(MODEL_NAME, n_lanczos=70, with_lanczos=True, verbose=True)
E0 = P.E_exact
N = UNITARY_DEPTH[MODEL_NAME]
EPS = [1e-3, 1e-6]
PRIOR_ERR = 0.2              # error of the a priori estimate of E0 used to lift the branch ambiguity
PRIOR_W = 1.0                # half-width of the search window around E_prior


def run(tau_eff, phase=0.0, n=N):
    U = make_U_operator(P.Ht, tau_eff)
    ph = np.exp(1j * phase)
    return run_unitary_lanczos(lambda V: ph * U(V), P.v0, n, verbose=False)["a"][0]


def ritz(a, n):
    return np.linalg.eigvals(hessenberg_from_verblunsky(a[:n]))


def readouts(a, tau, aw, cw):
    """E_naive (largest argument), E_prior (lowest in the window around E0 + PRIOR_ERR), Emax (smallest argument)."""
    En, Eo, Em = [], [], []
    for n in range(1, len(a) + 1):
        z = ritz(a, n)
        th = np.angle(z)
        En.append(cw - aw * th.max() / tau)
        Em.append(cw - aw * th.min() / tau)
        cands = []
        for k in range(-3, 4):
            x = -(th + 2 * np.pi * k) / tau
            cands.append(cw + aw * x[np.abs(x) <= 1 + 1e-9])
        cands = np.concatenate(cands)
        win = cands[np.abs(cands - (E0 + PRIOR_ERR)) <= PRIOR_W]
        Eo.append(win.min() if win.size else np.nan)
    return np.array(En), np.array(Eo), np.array(Em)


def first_depth(err, eps):
    ok = np.flatnonzero(err <= eps)
    return int(ok[0]) + 1 if ok.size else None


# ----------------------------------------------------------------------------------------------------------------------
print("\n(1) eta >= 1, exact window (a, c); error |E_n - E0| at n = 20, 40, N and depth D(1e-6)")
print(f"{'eta':>6s} | {'naive readout':^32s} | {'a priori readout':^32s} | Lambda_N   | log10 N_shots(1e-6) a priori")
for eta in (0.9, 0.95, 1.0, 1.02, 1.05, 1.1, 1.25, 1.5):
    tau = eta * np.pi
    a = run(tau)
    a = a[np.isfinite(a)]
    En, Eo, _ = readouts(a, tau, P.a, P.c)
    Lam = Lambda_unitary(a, "l1")
    cell = lambda E: " ".join(f"{abs(E[k-1]-E0):8.1e}" if k <= len(E) else "   -    " for k in (20, 40, len(E))) + \
        f" D={first_depth(np.abs(E-E0), 1e-6)}"
    Ns, _ = shots_vs_accuracy(Eo, E0, Lam, lambda e: e * tau / P.a, [1e-6])
    print(f"{eta:6.2f} | {cell(En):32s} | {cell(Eo):32s} | {Lam[-1]:9.2e} | {np.log10(Ns[0]) if np.isfinite(Ns[0]) else np.nan:5.1f}")
    # first Ritz value that falls below E0 (naive readout, not variational)
    below = np.flatnonzero(En < E0 - 1e-8)
    if below.size:
        print(f"        naive readout below E0 from n = {below[0]+1} (E_n - E0 = {En[below[0]]-E0:+.3f})")

# ----------------------------------------------------------------------------------------------------------------------
ETA = 0.95
DELTA_EDGE = 0.1             # target precision on the edges in phase 1 (energy units)
a1, c1 = P.lam, P.c_id
tau1 = ETA * np.pi
print(f"\n(2) adaptive window: phase 1 with the Pauli window a'={a1:g}, c'={c1:g}, nominal eta {ETA} "
      f"(effective eta {ETA*P.a/a1:.2f}); phase 2 with the estimated window, eta = {ETA}")
A1 = run(tau1 * P.a / a1, phase=-tau1 * (P.c - c1) / a1, n=40)
A1 = A1[np.isfinite(A1)]
E0_1, _, Emax_1 = readouts(A1, tau1, a1, c1)
Lam1 = Lambda_unitary(A1, "l1")
print(f"  exact edges of the spectrum: E0 = {E0:.4f}, Emax = {P.emax:.4f} ; a = {P.a:.4f}")
print(f"{'n1':>4s} | E0^(n1) - E0 | Emax - Emax^(n1) | a2/a    | shots phase 1 | D, log10 N phase 2 (1e-6) | total | "
      f"ref. Pauli only / exact")
# references: everything in the Pauli window, everything in the exact window
Afull = run(tau1 * P.a / a1, phase=-tau1 * (P.c - c1) / a1, n=N)
Afull = Afull[np.isfinite(Afull)]
Ef, _, _ = readouts(Afull, tau1, a1, c1)
Nref_pauli, _ = shots_vs_accuracy(Ef, E0, Lambda_unitary(Afull, "l1"), lambda e: e * tau1 / a1, [1e-6])
Aex = run(tau1)
Aex = Aex[np.isfinite(Aex)]
Ex, _, _ = readouts(Aex, tau1, P.a, P.c)
Nref_ex, Dref_ex = shots_vs_accuracy(Ex, E0, Lambda_unitary(Aex, "l1"), lambda e: e * tau1 / P.a, [1e-6])
for n1 in (4, 6, 8, 10, 15, 20):
    e0, em = E0_1[n1 - 1], Emax_1[n1 - 1]
    a2, c2 = 0.5 * (em - e0), 0.5 * (em + e0)
    sig1 = DELTA_EDGE * tau1 / a1                # edge error ~ a' sigma / tau
    shots1 = np.sum(Lam1[:n1] ** 2) / sig1 ** 2
    A2 = run(tau1 * P.a / a2, phase=-tau1 * (P.c - c2) / a2, n=N)
    A2 = A2[np.isfinite(A2)]
    E2, _, _ = readouts(A2, tau1, a2, c2)
    N2, D2 = shots_vs_accuracy(E2, E0, Lambda_unitary(A2, "l1"), lambda e: e * tau1 / a2, [1e-6])
    tot = shots1 + (N2[0] if np.isfinite(N2[0]) else np.inf)
    print(f"{n1:4d} | {e0-E0:12.2e} | {P.emax-em:16.2e} | {a2/P.a:7.4f} | {shots1:13.1e} | "
          f"D={D2[0]!s:>4s}, {np.log10(N2[0]) if np.isfinite(N2[0]) else np.nan:5.1f}        | {np.log10(tot):5.1f} | "
          f"{np.log10(Nref_pauli[0]):5.1f} / {np.log10(Nref_ex[0]):5.1f} (D={Dref_ex[0]})")
