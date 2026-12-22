#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
floor_vs_w0.py: accuracy attainable at fixed measurement precision sigma and free depth, as a function of w0.

State Phi0(w0) = sqrt(w0)|E0> + sqrt(1 - w0)|R> (equivalent model, spectral_surrogate). Same noise for all methods:
Gaussian of standard deviation sigma on each measured real number (sqrt(2) sigma on the complex number of the Szego
recursion, sigma on each part of nu_k for the moments). No optimization per point: sigma is fixed, the threshold of
the moments is delta = DELTA_FAC x sigma (30 by default), the maximal depth is the same at all w0.

For each (w0, sigma, method) and N_SEEDS realizations, |E_D - E0| is kept over the whole range of depths (one D out of
STRIDE[method]):
  best accuracy = median over the realizations of min_D |E_D - E0| (any depth needed, ideal choice of D, the same for
  all methods);
  plateau = median over the realizations of the median over the last WINDOW values of D (stationary regime at the end
  of the range; the moments are penalized there by ghost values at large D, hence the previous measure).
The errors per realization and per D are saved (results_floor/<prefix>.npz) for post-processing.

Usage: python floor_vs_w0.py j1j2|hubbard [--compute]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from protocol import DELTA_FAC, ETA, TAU
from moments_threshold_core import load_R_moments, moments_at, prop_matrices, thresholded_energies
from noisy_lanczos import run_noisy_lanczos
from spectral_surrogate import load_surrogate, measure
from unitary_lanczos import ritz_ground_energies, run_unitary_lanczos

RESULTS = Path(__file__).resolve().parent / "results_floor"
W0_LIST = np.array([0.5, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14])
SIGMAS = np.array([1e-6, 1e-8, 1e-10])
N_SEEDS = 8
SEED = 2025
import os as _os
DENSE = _os.environ.get("UL_FLOOR_DENSE", "0") == "1"       # fine grid (half decade, 0.5 -> 1e-14), 16 realizations
if DENSE:
    W0_LIST = np.r_[0.5, np.logspace(-0.5, -14, 28)]
    N_SEEDS = 16
WINDOW = 30
STRIDE = {"oqkd": 1, "unitary": 2, "moments": 4}
DMAX = {"hubbard": dict(oqkd=160, unitary=300, moments=400), "j1j2": dict(oqkd=100, unitary=180, moments=260)}
METHODS = ("oqkd", "unitary", "moments")


def grid(method, nmax):
    return np.arange(STRIDE[method], nmax + 1, STRIDE[method])            # D (1-based)


def compute(name):
    P, S = load_surrogate(name)
    M = load_R_moments(P, ETA)
    E0 = P.E_exact
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{P.prefix}_dfac{DELTA_FAC:g}{'_dense' if DENSE else ''}.npz"
    err = {m: np.full((W0_LIST.size, SIGMAS.size, N_SEEDS, grid(m, DMAX[name][m]).size), np.nan) for m in METHODS}
    done = np.zeros(W0_LIST.size, bool)
    if path.exists():
        d = np.load(path)
        err = {m: d[m] for m in METHODS}
        done = d["done"]
    rng = np.random.default_rng(SEED)
    for i, w0 in enumerate(W0_LIST):
        if done[i]:
            continue
        t = time.time()
        x, amp = measure(S, w0)
        for k, s in enumerate(SIGMAS):
            seed = SEED + 1000 * i + 17 * k
            # OQKD
            n = DMAX[name]["oqkd"]
            r = run_noisy_lanczos(lambda V: x[:, None] * V, amp, n, [s], N_SEEDS, seed=seed, verbose=False)
            Eo = P.c + P.a * r["lam_min"]
            err["oqkd"][i, k] = np.abs(Eo[:, grid("oqkd", n) - 1] - E0)
            # Szego
            n = DMAX[name]["unitary"]
            ph = np.exp(-1j * TAU * x)
            r = run_unitary_lanczos(lambda V: ph[:, None] * V, amp, n, sigmas=[np.sqrt(2.0) * s],
                                    n_seeds=N_SEEDS, seed=seed, verbose=False)
            for j, a in enumerate(r["a"]):
                a = a[np.isfinite(a)]
                for q, D in enumerate(grid("unitary", n)):
                    if D <= a.size:
                        err["unitary"][i, k, j, q] = abs(ritz_ground_energies(a[:D], TAU, P.a, P.c, only_last=True)[0] - E0)
            # moments, delta = DELTA_FAC sigma
            n = DMAX[name]["moments"]
            _, nu = moments_at(M, w0)
            for j in range(N_SEEDS):
                noisy = nu.copy()
                noisy[1:] += s * (rng.standard_normal(nu.size - 1) + 1j * rng.standard_normal(nu.size - 1))
                for q, D in enumerate(grid("moments", n)):
                    Sm, Mm = prop_matrices(noisy, D)
                    e = thresholded_energies(Sm, Mm, [DELTA_FAC * s], "prop", P, TAU)[0]
                    err["moments"][i, k, j, q] = abs(e - E0) if np.isfinite(e) else np.inf
        done[i] = True
        np.savez(path, done=done, w0=W0_LIST, sigmas=SIGMAS, **err)
        print(f"  {name} w0 = {w0:.0e} ({time.time() - t:.0f} s) : best accuracy (sigma = " +
              ", ".join(f"{s:.0e}" for s in SIGMAS) + ") | " +
              " | ".join(f"{m} " + " ".join(f"{best(err[m][i, k]):8.1e}" for k in range(SIGMAS.size))
                         for m in METHODS), flush=True)


def best(e):
    """median over the realizations of min_D |E_D - E0|."""
    with np.errstate(all="ignore"):
        return float(np.nanmedian(np.nanmin(np.where(np.isfinite(e), e, np.nan), axis=-1)))


def load(name):
    P, _ = load_surrogate(name)
    return P, np.load(RESULTS / f"{P.prefix}_dfac{DELTA_FAC:g}{'_dense' if DENSE else ''}.npz")


if __name__ == "__main__":
    name = sys.argv[1]
    if "--compute" in sys.argv:
        compute(name)
