#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
overlap_scaling.py: dependence of Lambda_n, D_eps and N_shots on the ground-state weight w0.

Initial state of fixed shape: Phi0(w0) = sqrt(w0) |E0> + sqrt(1 - w0) |R>, |R> = normalized part of the Neel state
orthogonal to |E0>. Only w0 varies; the distribution over the excited states is that of the Neel state.

Exact bound (Christoffel function): the P_k (OQKD) and phi_k (unitary) are orthonormal for the spectral measure of
Phi0, which has a mass w0 at x0 = (E0 - c)/a. Hence, for any D,
    S_D = sum_{k<D} |P_k(x0)|^2 <= 1/w0      (equality once the recursion has converged),
and Lambda_k >= max over the spectrum of |P_k| >= |P_k(x0)|. Therefore
    sum_{k<D} Lambda_k^2 >= S_D  ->  1/w0 ,   N_shots >= S_D / sigma^2 ~ 1/(w0 sigma^2),
the same 1/w0 dependence as the sampling cost of QPE. The log-log slopes in w0 are printed.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import eigsh

from lanczos_costs import Lambda_oqkd, shots_vs_accuracy
from lanczos_true import tridiag_ground_energies, true_lanczos
from models import UNITARY_DEPTH, build_model, model_from_argv
from unitary_lanczos import Lambda_unitary, make_U_operator, ritz_ground_energies, run_unitary_lanczos, \
    verblunsky_polynomials

MODEL_NAME = model_from_argv()
P = build_model(MODEL_NAME, n_lanczos=5, with_lanczos=False, verbose=True)
E0 = P.E_exact
W0_LIST = [0.5, 0.2, 0.1, 0.03, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4]
ETA = 0.9
N_OQKD = {"hubbard": 80, "j1j2": 45}[MODEL_NAME]
N_U = UNITARY_DEPTH[MODEL_NAME] if MODEL_NAME == "j1j2" else 160
EPS = 1e-6

_, V = eigsh(P.H, k=1, which="SA")
g = V[:, 0].astype(complex)
g /= np.linalg.norm(g)
v = P.v0 / np.linalg.norm(P.v0)
g *= np.exp(-1j * np.angle(np.vdot(g, v)))           # phase: <g|v> real positive
w_neel = abs(np.vdot(g, v)) ** 2
R = v - np.vdot(g, v) * g
R /= np.linalg.norm(R)
x0 = (E0 - P.c) / P.a
tau = ETA * np.pi
z0 = np.exp(-1j * tau * x0)
U = make_U_operator(P.Ht, tau)
print(f"w0 of the Neel state = {w_neel:.4f} ; x0 = {x0:.4f}")


def cheb_values_from_lanczos(al, be, x):
    """P_k(x), k = 0..n-1, by the three-term recursion (true_lanczos convention, betas[0] = 0)."""
    p_prev, p = 0.0, 1.0
    out = [p]
    for k in range(len(al) - 1):
        p_next = ((x - al[k]) * p - be[k] * p_prev) / be[k + 1]
        p_prev, p = p, p_next
        out.append(p)
    return np.array(out)


rows = []
for w in W0_LIST:
    phi0 = np.sqrt(w) * g + np.sqrt(1 - w) * R
    # OQKD
    res = true_lanczos(P.Ht_op, phi0, N_OQKD)
    al, be = res["alphas"], res["betas"]
    Eo = np.asarray(tridiag_ground_energies(al, be, P.a, P.c), float)
    Lo = Lambda_oqkd(al, be, "l1")
    No, Do = shots_vs_accuracy(Eo, E0, Lo, lambda e: e / P.a, [EPS])
    Po = cheb_values_from_lanczos(al, be, x0)
    # unitary
    a = run_unitary_lanczos(U, phi0, N_U, verbose=False)["a"][0]
    a = a[np.isfinite(a)]
    Eu = ritz_ground_energies(a, tau, P.a, P.c)
    Lu = Lambda_unitary(a, "l1")
    Nu, Du = shots_vs_accuracy(Eu, E0, Lu, lambda e: e * tau / P.a, [EPS])
    pu = np.array([abs(np.polyval(c[::-1], z0)) for c in verblunsky_polynomials(a)])
    do, du = int(Do[0]), int(Du[0])
    rows.append(dict(w=w, Do=do, Du=du, No=No[0], Nu=Nu[0],
                     LDo=Lo[do - 1], LDu=Lu[du - 1],
                     So=np.sum(Po[:do] ** 2), Su=np.sum(pu[:du] ** 2),
                     sumLo=np.sum(Lo[:do] ** 2), sumLu=np.sum(Lu[:du] ** 2)))
    r = rows[-1]
    print(f"w0={w:7.1e} | OQKD : D={do:3d} Lambda_D={r['LDo']:8.2e} sum L^2={r['sumLo']:8.2e} S_D*w0={r['So']*w:5.3f} "
          f"log10N={np.log10(r['No']):5.1f} | unitary: D={du:3d} Lambda_D={r['LDu']:8.2e} sum L^2={r['sumLu']:8.2e} "
          f"S_D*w0={r['Su']*w:5.3f} log10N={np.log10(r['Nu']):5.1f}", flush=True)

lw = np.log10([r["w"] for r in rows])
small = lw <= -1.5
print("\nslopes d log10(.) / d log10(1/w0) over w0 <= 0.03:")
for key, lab in (("No", "N_shots OQKD"), ("Nu", "N_shots unitary"), ("sumLo", "sum Lambda^2 OQKD"),
                 ("sumLu", "sum Lambda^2 unitary"), ("LDo", "Lambda_D OQKD"), ("LDu", "Lambda_D unitary")):
    y = np.log10([r[key] for r in rows])
    print(f"  {lab:24s} : {-np.polyfit(lw[small], y[small], 1)[0]:5.2f}")
print("  D_eps OQKD / unitary      : " + " ".join(f"{r['Do']}/{r['Du']}" for r in rows))
