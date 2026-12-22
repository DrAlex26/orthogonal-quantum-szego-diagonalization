# -*- coding: utf-8 -*-
"""
noisy_lanczos.py

Closed-loop Lanczos with measurement noise on the moments, for an operator X (Ht for OQKD, A = g(tau Ht) for the
propagators). R realizations are simulated in parallel (block of vectors dim x R).

Model (ideal QPU except for the finite statistics of the measurements):
  - the polynomial P_n is known classically, built with the NOISY coefficients already measured;
    the prepared state is |psi_n> = P_n(X)|Phi_0> / ||P_n(X)|Phi_0>|| (post-selection = normalization);
  - measured on this state:  m1 = <X>_n + sigma xi_1,   m2 = <X^2>_n + sigma xi_2   (xi independent Gaussians);
  - alpha_n = m1,  beta_{n+1}^2 = m2 - alpha_n^2 - beta_n^2,
    P_{n+1} = ((x - alpha_n) P_n - beta_n P_{n-1}) / beta_{n+1}.
The recursion on the vectors u_n = P_n(X)|Phi_0> is therefore exact for the noisy coefficients: the Krylov relation
X U = U T + beta u e^T still holds, only orthonormality is lost. The energy is read from the tridiagonal matrix T
built with the noisy coefficients (the only available information).

If beta_{n+1}^2 <= 0 (noise larger than the remaining beta), the realization is stopped at this depth.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import eigvalsh_tridiagonal


def run_noisy_lanczos(apply_X, v0: np.ndarray, n_max: int, sigmas, n_seeds: int, seed: int = 1234,
                      sigma2_factor: float = 1.0, verbose: bool = True) -> dict:
    """
    apply_X : function U (dim x R) -> X U.
    sigmas  : list of the standard deviations on <X> (sigma2_factor * sigma on <X^2>); sigma = 0 allowed.
    Returns lam_min[r, n] (smallest Ritz value of T_{n+1}), alphas, betas, norm2[r, n] = ||P_n(X)Phi_0||^2,
    sigma_of_run, alive_until.
    """
    sigmas = np.asarray(sigmas, dtype=float)
    sig = np.repeat(sigmas, n_seeds)                      # one standard deviation per column
    R = sig.size
    rng = np.random.default_rng(seed)
    v0 = np.asarray(v0, dtype=complex) / np.linalg.norm(v0)
    U = np.repeat(v0[:, None], R, axis=1)
    U_prev = np.zeros_like(U)
    alphas = np.full((R, n_max), np.nan)
    betas = np.zeros((R, n_max + 1))
    lam = np.full((R, n_max), np.nan)
    norm2 = np.full((R, n_max), np.nan)                   # ||P_n(X) Phi_0||^2 (1 without noise): success = norm2/Lambda^2
    alive = np.ones(R, dtype=bool)
    alive_until = np.full(R, n_max)
    t0 = time.perf_counter()

    for n in range(n_max):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        XU = apply_X(U[:, idx])
        nrm2 = np.sum(np.abs(U[:, idx]) ** 2, axis=0)
        norm2[idx, n] = nrm2
        m1 = np.real(np.sum(np.conj(U[:, idx]) * XU, axis=0)) / nrm2
        m2 = np.sum(np.abs(XU) ** 2, axis=0) / nrm2
        m1 = m1 + sig[idx] * rng.standard_normal(idx.size)
        m2 = m2 + sigma2_factor * sig[idx] * rng.standard_normal(idx.size)
        b2 = m2 - m1 ** 2 - betas[idx, n] ** 2
        alphas[idx, n] = m1

        for j, r in enumerate(idx):                       # energy with T_{n+1} (alpha_0..alpha_n, beta_1..beta_n)
            d = alphas[r, : n + 1]
            e = betas[r, 1 : n + 1]
            lam[r, n] = eigvalsh_tridiagonal(d, e, select="i", select_range=(0, 0))[0] if n > 0 else d[0]

        ok = b2 > 0
        dead = idx[~ok]
        alive[dead] = False
        alive_until[dead] = n + 1
        idx_ok = idx[ok]
        if idx_ok.size:
            b = np.sqrt(b2[ok])
            U_new = (XU[:, ok] - m1[ok] * U[:, idx_ok] - betas[idx_ok, n] * U_prev[:, idx_ok]) / b
            U_prev[:, idx_ok] = U[:, idx_ok]
            U[:, idx_ok] = U_new
            betas[idx_ok, n + 1] = b
        if verbose and (n + 1) % 10 == 0:
            print(f"    n={n+1:3d}  active realizations {alive.sum():3d}/{R}  ({time.perf_counter()-t0:.0f} s)")

    return dict(lam_min=lam, alphas=alphas, betas=betas, norm2=norm2, sigma_of_run=sig, sigmas=sigmas, n_seeds=n_seeds,
                alive_until=alive_until, time_s=time.perf_counter() - t0)


def noisy_error_statistics(E: np.ndarray, E0: float, sigmas, n_seeds: int, floor: float) -> dict:
    """
    E[r, n]: energies (physical units). For each sigma: median and quartiles of |E_n - E0| over the realizations,
    and attained accuracy = median over the realizations of |E - E0| at the final depth reached.
    """
    sigmas = np.asarray(sigmas, dtype=float)
    err = np.abs(np.asarray(E) - E0)
    err = np.where(np.isfinite(err), np.maximum(err, floor), np.nan)
    out = dict(med=[], q1=[], q3=[], final=[], final_q1=[], final_q3=[])
    for i in range(sigmas.size):
        blk = err[i * n_seeds:(i + 1) * n_seeds]
        with np.errstate(all="ignore"):
            out["med"].append(np.nanmedian(blk, axis=0))
            out["q1"].append(np.nanpercentile(blk, 25, axis=0))
            out["q3"].append(np.nanpercentile(blk, 75, axis=0))
        last = np.array([row[np.flatnonzero(np.isfinite(row))[-1]] for row in blk])
        out["final"].append(np.median(last))
        out["final_q1"].append(np.percentile(last, 25))
        out["final_q3"].append(np.percentile(last, 75))
    return {k: np.array(v) for k, v in out.items()}
