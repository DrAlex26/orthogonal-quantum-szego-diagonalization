#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
noise_paraortho.py: readout from the unitary (paraorthogonal) truncation of the Szego recursion, with noise.

The (n+1)x(n+1) truncation of the Hessenberg matrix is not unitary: its Ritz values lie inside the disk and E_n is not
a variational bound (dips below E0 before convergence). When the last coefficient a_n is replaced by a_n/|a_n|, the
truncated matrix becomes unitary (paraorthogonal polynomials): Ritz values on the circle, interlaced with the
eigenphases of U (Simon 2005, Jones et al. 1989), the readout used by Kirby 2025. Question addressed here: does this
readout reduce the sensitivity to noise?

Same protocol and same realizations as main_noise.py (SEED, sigmas, depth): the noisy recursion is run again, the
coefficients a_n of each realization are kept (results_noise/<...>_a.npz, for post-processing), and the standard and
unitary readouts are compared realization by realization.

Usage: python noise_paraortho.py hubbard|j1j2
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from models import build_model, model_from_argv
from noisy_lanczos import noisy_error_statistics
from unitary_lanczos import make_U_operator, ritz_ground_energies, run_unitary_lanczos

from types import SimpleNamespace

_name = model_from_argv()
mn = SimpleNamespace(SIGMAS=[0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2], N_SEEDS=32, SEED=1234, UNITARY_ETA=0.9)
mn.N_UNITARY, mn.N_READ_UNITARY = {"hubbard": (140, 130), "j1j2": (50, 45)}[_name]
if __import__("models").SIZE == "large":     # as in main_noise.py
    mn.N_UNITARY, mn.N_READ_UNITARY = {"hubbard": (240, 220), "j1j2": (150, 135)}[_name]

SCRIPT_DIR = Path(__file__).resolve().parent
EPS_MACH = np.finfo(float).eps


def main():
    name = _name
    P = build_model(name, with_lanczos=False, verbose=False)
    tau = mn.UNITARY_ETA * np.pi
    path = SCRIPT_DIR / "results_noise" / f"{P.prefix}_unitary_eta{mn.UNITARY_ETA:g}_n{mn.N_UNITARY}_S{mn.N_SEEDS}_seed{mn.SEED}_a.npz"
    if path.exists():
        A = np.load(path)["a"]
    else:
        r = run_unitary_lanczos(make_U_operator(P.Ht, tau), P.v0, mn.N_UNITARY, sigmas=mn.SIGMAS,
                                n_seeds=mn.N_SEEDS, seed=mn.SEED, verbose=False)
        A = np.asarray(r["a"])
        np.savez(path, a=A, sigmas=np.asarray(mn.SIGMAS))
    E = {k: np.full((A.shape[0], mn.N_UNITARY), np.nan) for k in ("std", "para")}
    for i, a in enumerate(A):
        a = a[np.isfinite(a)]
        E["std"][i, : a.size] = ritz_ground_energies(a, tau, P.a, P.c)
        E["para"][i, : a.size] = ritz_ground_energies(a, tau, P.a, P.c, paraorthogonal=True)
    E0 = P.E_exact
    floor = 10 * EPS_MACH * abs(E0)
    sig = np.asarray(mn.SIGMAS, float)
    k = mn.N_READ_UNITARY - 1
    scale = P.a / tau
    print(f"{name} : {P.prefix}, n = {mn.N_UNITARY}, readout at n = {mn.N_READ_UNITARY}, {mn.N_SEEDS} realizations")
    # check: the standard readout reproduces the cache of main_noise
    Ec = np.load(str(path).replace("_a.npz", ".npz"))["E"]
    print(f"  deviation of the standard readout from the main_noise cache: {np.nanmax(np.abs(Ec - E['std'])):.1e}")
    # without noise: convergence and variational character
    i0 = 0
    for lab in ("std", "para"):
        e = E[lab][i0] - E0
        below = np.nanmin(e)
        Dconv = next((n + 1 for n in range(e.size) if np.all(np.abs(e[n:n + 3]) <= 1e-6)), None)
        print(f"  without noise, readout {lab:4s} : D(1e-6) = {Dconv}, min(E_n - E0) = {below:+.2e}, "
              f"number of steps below E0 - 1e-10: {int(np.sum(e < -1e-10))}")
    C = {}
    for lab in ("std", "para"):
        st = noisy_error_statistics(E[lab], E0, mn.SIGMAS, mn.N_SEEDS, floor)
        acc = st["med"][:, k]
        pos = sig > 0
        x, y = scale * sig[pos], acc[pos]
        good = np.isfinite(y) & (y > 30 * floor)
        C[lab] = float(np.median((y / x)[good]))
        print(f"  readout {lab:4s} : attained accuracy " + " ".join(f"{v:8.1e}" for v in y) +
              f" | C = median(eps/noise) = {C[lab]:.3f}; per sigma " + " ".join(f"{v:.2f}" for v in y / x))
    # paired comparison (same realizations) at the readout depth
    n_s = mn.N_SEEDS
    for j, s in enumerate(sig):
        if s == 0:
            continue
        es = np.abs(E["std"][j * n_s:(j + 1) * n_s, k] - E0)
        ep = np.abs(E["para"][j * n_s:(j + 1) * n_s, k] - E0)
        r = ep / es
        below = np.sum(E["para"][j * n_s:(j + 1) * n_s, k] < E0 - 30 * floor)
        print(f"  sigma {s:.0e} : median error ratio para/std {np.nanmedian(r):.2f} [q1 {np.nanquantile(r, .25):.2f}, "
              f"q3 {np.nanquantile(r, .75):.2f}]; para below E0: {below}/{n_s}")
    print(f"  C para / C std = {C['para'] / C['std']:.2f}")


if __name__ == "__main__":
    main()
