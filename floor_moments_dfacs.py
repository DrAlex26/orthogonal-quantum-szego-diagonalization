# -*- coding: utf-8 -*-
"""
floor_moments_dfacs.py: same scan as floor_vs_w0.py (fixed sigma, all depths), for the moments only, with several
thresholds delta = f x sigma (f in DFACS) evaluated on the SAME noisy moments.
Purpose: choose the safety factor f of the cost model of the moments (Eq. 27 of the paper, f = 100): rate of spurious
eigenvalues as a function of f and of the dimension (analysis: claims_check.py, item 5).

Output: results_floor/<prefix>_moments_dfacs{_dense}.npz, err[w0, sigma, realization, D, f] (|E - E0|, inf on failure).
Can be resumed (done[w0]). Grids, depths and realizations identical to floor_vs_w0 (UL_FLOOR_DENSE=1: fine grid).
"""
from __future__ import annotations

import sys
import time

import numpy as np

import floor_vs_w0 as fv
from protocol import ETA, TAU
from moments_threshold_core import load_R_moments, moments_at, prop_matrices, thresholded_energies
from spectral_surrogate import load_surrogate

DFACS = np.array([10.0, 30.0, 100.0])


def path_for(P):
    return fv.RESULTS / f"{P.prefix}_moments_dfacs{'_dense' if fv.DENSE else ''}.npz"


def compute(name):
    P, S = load_surrogate(name)
    M = load_R_moments(P, ETA)
    E0 = P.E_exact
    fv.RESULTS.mkdir(exist_ok=True)
    path = path_for(P)
    n = fv.DMAX[name]["moments"]
    Dg = fv.grid("moments", n)
    W, SIG, NS = fv.W0_LIST, fv.SIGMAS, fv.N_SEEDS
    err = np.full((W.size, SIG.size, NS, Dg.size, DFACS.size), np.nan)
    done = np.zeros(W.size, bool)
    if path.exists():
        d = np.load(path)
        err, done = d["err"], d["done"]
    for i, w0 in enumerate(W):
        if done[i]:
            continue
        t = time.time()
        _, nu = moments_at(M, w0)
        for k, s in enumerate(SIG):
            rng = np.random.default_rng(fv.SEED + 7919 * i + 104729 * k)
            for j in range(NS):
                noisy = nu.copy()
                noisy[1:] += s * (rng.standard_normal(nu.size - 1) + 1j * rng.standard_normal(nu.size - 1))
                for q, D in enumerate(Dg):
                    Sm, Mm = prop_matrices(noisy, D)
                    e = np.asarray(thresholded_energies(Sm, Mm, list(DFACS * s), "prop", P, TAU), float)
                    err[i, k, j, q] = np.where(np.isfinite(e), np.abs(e - E0), np.inf)
        done[i] = True
        np.savez(path, done=done, w0=W, sigmas=SIG, dfacs=DFACS, D=Dg, err=err)
        b = [[fv.best(err[i, k, :, :, f]) for f in range(DFACS.size)] for k in range(SIG.size)]
        print(f"  {name} w0 = {w0:.1e} ({time.time() - t:.0f} s) : moments, best accuracy per sigma "
              f"[f = {', '.join(f'{f:g}' for f in DFACS)}] : " +
              " | ".join(" ".join(f"{x:8.1e}" for x in row) for row in b), flush=True)


def load(name):
    P, _ = load_surrogate(name)
    return P, np.load(path_for(P))


if __name__ == "__main__":
    compute(sys.argv[1])
