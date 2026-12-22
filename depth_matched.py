#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
depth_matched.py: noiseless comparison, at given depth, of the Szego recursion and of thresholded Krylov
diagonalization from the exact moments of U (same oracle, eta = 0.9).

For each model and each w0:
  D_S(eps)          depth where the Szego recursion reaches eps (3 consecutive steps with |E - E0| <= eps), no noise;
  (a) err_M(delta)  error of the moment method at fixed threshold delta and at the same depth D = D_S;
  (b) D_M(delta)    smallest dimension where the moments reach eps (same criterion), if it exists (D <= DMAX).
The threshold delta stands for the precision budget of the measurements (delta = f sigma, f = 100 in the cost model
of the paper); the sensitivity of the recursions to noise is given by Fig. 11 (error ~ C x noise).

Data: recursions of w0_asymptotics (results_w0asym/*_rec_*); moments: noiseless cache of w0_asymptotics (grid
D = 2, 5, 8, ...), completed here with step 1 where needed (any run of 3 consecutive D contains a grid point, so the
search is exact). Double precision: valid for delta >= 1e-14.

Usage: python depth_matched.py [--compute]      (cache results_w0asym/<prefix>_depth_matched.npz)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import w0_asymptotics as wa
from protocol import ETA, TAU
from moments_threshold_core import load_R_moments, moments_at, prop_matrices, thresholded_energies

EPS_LIST = (1e-4, 1e-6, 1e-8)
K = 3


def first_stable(err, eps, k=K):
    run = 0
    for j, e in enumerate(err):
        run = run + 1 if np.isfinite(e) and e <= eps else 0
        if run >= k:
            return j - k + 2
    return None


def path(P):
    return wa.RESULTS / f"{P.prefix}_depth_matched.npz"


def compute(name):
    P, _, _ = wa.setup(name)
    E0, Dmax = P.E_exact, wa.DMAX[name]
    grid = [w for w in wa.W0_LIST if wa.mom_path(P, w, name).exists()]
    M = load_R_moments(P, ETA, 2, Dmax + 1)
    out = dict(w0=np.array(grid), deltas=wa.DELTAS, E=np.full((len(grid), wa.DELTAS.size, Dmax), np.nan),
               DS=np.full((len(grid), len(EPS_LIST)), np.nan))
    for i, w in enumerate(grid):
        E = np.load(wa.mom_path(P, w, name))["E"].copy()               # [delta, D], grid D = 2, 5, 8, ...
        _, nu = moments_at(M, w)

        def at(D):
            if not np.isfinite(E[:, D - 1]).any() and 1 <= D <= Dmax:
                S, Mm = prop_matrices(nu, D)
                E[:, D - 1] = thresholded_energies(S, Mm, wa.DELTAS, "prop", P, TAU)
            return np.abs(E[:, D - 1] - E0)

        eu = np.abs(np.asarray(np.load(wa.rec_path(P, w))["Eu"], float) - E0)
        for k, eps in enumerate(EPS_LIST):
            DS = first_stable(eu, eps)
            out["DS"][i, k] = DS if DS else np.nan
            if DS and DS <= Dmax:
                at(DS)                                                  # (a) same depth
            for j in range(wa.DELTAS.size):                             # (b) exact D_M for each delta
                Dg = 2
                while Dg <= Dmax:
                    if at(Dg)[j] <= eps:
                        d0 = Dg
                        while d0 - 1 >= 1 and at(d0 - 1)[j] <= eps:
                            d0 -= 1
                        bad = next((d0 + t for t in range(K) if d0 + t > Dmax or not at(d0 + t)[j] <= eps), None)
                        if bad is None:
                            break
                        Dg = bad + 1
                        continue
                    Dg += wa.D_STRIDE
        out["E"][i] = E
        print(f"  {name} w0 = {w:.1e} : D_S = {out['DS'][i].tolist()}", flush=True)
    np.savez(path(P), **out)


def analyse(name):
    P, _, _ = wa.setup(name)
    d = np.load(path(P))
    err = np.abs(d["E"] - P.E_exact)                                    # [w0, delta, D]
    res = {}
    for k, eps in enumerate(EPS_LIST):
        DS = d["DS"][:, k]
        ea = np.array([[err[i, j, int(DS[i]) - 1] if np.isfinite(DS[i]) and DS[i] <= err.shape[2] else np.nan
                        for j in range(err.shape[1])] for i in range(err.shape[0])])
        DM = np.array([[first_stable(err[i, j], eps) or np.nan for j in range(err.shape[1])]
                       for i in range(err.shape[0])], float)
        res[eps] = dict(DS=DS, err_at_DS=ea, DM=DM)
    return P, d, res


def report():
    for name in ("hubbard", "j1j2"):
        P, d, res = analyse(name)
        for eps in EPS_LIST:
            r = res[eps]
            print(f"\n=== {name}, eps = {eps:.0e} ; delta = " + " ".join(f"{x:.0e}" for x in d["deltas"]))
            print("    w0      D_S | error of the moments at D_S                               | D_M / D_S")
            for i, w in enumerate(d["w0"]):
                print(f"  {w:8.1e} {r['DS'][i]:4.0f} | " + " ".join(f"{v:8.1e}" for v in r["err_at_DS"][i]) + " | " +
                      " ".join(f"{v / r['DS'][i]:5.2f}" if np.isfinite(v) else "  ---" for v in r["DM"][i]))


if __name__ == "__main__":
    if "--compute" in sys.argv:
        for name in ("j1j2", "hubbard"):
            compute(name)
    report()
