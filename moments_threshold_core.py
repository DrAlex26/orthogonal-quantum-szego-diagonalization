# -*- coding: utf-8 -*-
"""
moments_threshold_core.py: building blocks of thresholded Krylov diagonalization from moments
(used by depth_matched.py, w0_asymptotics.py and floor_vs_w0.py).

  load_R_moments : exact moments of |R> (part of the Neel state orthogonal to |E0>), caches in results_moments/
  moments_at     : moments of Phi0(w0) = sqrt(w0)|E0> + sqrt(1-w0)|R>
  cheb_matrices  : S, H of the Chebyshev basis from mu_k = <T_k(Ht)>
  prop_matrices  : S (Toeplitz), M (matrix of U) from nu_k = <U^k>
  thresholded_energies : energy after thresholding S at delta (several delta)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.sparse.linalg import eigsh

from unitary_lanczos import make_U_operator

RESULTS_DIR = Path(__file__).resolve().parent / "results_moments"


def load_R_moments(P, eta: float, Kc: int | None = None, Kp: int | None = None) -> dict:
    """mu^R_k (k < Kc), nu^R_k (k < Kp), x0, w0 of the Neel state; computed if the cache is missing (Kc, Kp required)."""
    tau = eta * np.pi
    path = RESULTS_DIR / f"{P.prefix}_Rmoments_eta{eta:g}.npz"
    if path.exists():
        d = np.load(path)
        if (Kc is None or d["muR"].size >= Kc) and (Kp is None or d["nuR"].size >= Kp):
            return dict(muR=d["muR"], nuR=d["nuR"], x0=float(d["x0"]), w_neel=float(d["w_neel"]), tau=tau)
        Kc, Kp = max(Kc or 0, d["muR"].size), max(Kp or 0, d["nuR"].size)      # cache too short: recompute
    Kc, Kp = Kc or 2, Kp or 410                     # default: propagator moments up to D = 409
    _, V = eigsh(P.H, k=1, which="SA")
    g = V[:, 0].astype(complex)
    g /= np.linalg.norm(g)
    v = P.v0 / np.linalg.norm(P.v0)
    g *= np.exp(-1j * np.angle(np.vdot(g, v)))
    w_neel = abs(np.vdot(g, v)) ** 2
    R = v - np.vdot(g, v) * g
    R /= np.linalg.norm(R)
    x0 = (P.E_exact - P.c) / P.a
    muR = np.zeros(Kc)
    t_prev, t = R.copy(), P.Ht @ R
    muR[0] = 1.0
    muR[1] = np.real(np.vdot(R, t))
    for k in range(2, Kc):
        t_prev, t = t, 2.0 * (P.Ht @ t) - t_prev
        muR[k] = np.real(np.vdot(R, t))
    U = make_U_operator(P.Ht, tau)
    nuR = np.zeros(Kp, complex)
    nuR[0] = 1.0
    u = R.copy()
    for k in range(1, Kp):
        u = U(u)
        nuR[k] = np.vdot(R, u)
    RESULTS_DIR.mkdir(exist_ok=True)
    np.savez(path, muR=muR, nuR=nuR, x0=x0, w_neel=w_neel)
    return dict(muR=muR, nuR=nuR, x0=x0, w_neel=w_neel, tau=tau)


def moments_at(M, w0):
    k = np.arange(M["muR"].size)
    mu = w0 * np.cos(k * np.arccos(np.clip(M["x0"], -1, 1))) + (1 - w0) * M["muR"]
    k = np.arange(M["nuR"].size)
    nu = w0 * np.exp(-1j * k * M["tau"] * M["x0"]) + (1 - w0) * M["nuR"]
    return mu, nu


def cheb_matrices(mu, D):
    i, j = np.meshgrid(np.arange(D), np.arange(D), indexing="ij")
    S = 0.5 * (mu[i + j] + mu[np.abs(i - j)])
    H = 0.25 * (mu[i + j + 1] + mu[np.abs(i - j - 1)] + mu[np.abs(i + j - 1)] + mu[np.abs(i - j + 1)])
    return S, H


def toeplitz_get(nu, k):
    return np.where(k >= 0, nu[np.abs(k)], np.conj(nu[np.abs(k)]))


def prop_matrices(nu, D):
    i, j = np.meshgrid(np.arange(D), np.arange(D), indexing="ij")
    return toeplitz_get(nu, j - i), toeplitz_get(nu, j - i + 1)


def thresholded_energies(S, Hm, deltas, kind, P, tau):
    """Energy for each threshold delta (NaN if no vector is kept). Propagators: largest eigenphase with argument
    <= tau + (pi - tau)/2 (half of the empty arc is a guard against ghost values due to the noise)."""
    s, V = np.linalg.eigh(S)
    out = np.full(len(deltas), np.nan)
    arg_max = tau + 0.5 * (np.pi - tau)
    done = {}
    for idx, dl in enumerate(deltas):
        keep = s > dl
        nk = int(keep.sum())
        if nk == 0:
            continue
        if nk in done:
            out[idx] = done[nk]
            continue
        X = V[:, keep] / np.sqrt(s[keep])
        Hr = X.conj().T @ Hm @ X
        if kind == "cheb":
            Hr = 0.5 * (Hr + Hr.conj().T)
            out[idx] = P.c + P.a * np.linalg.eigvalsh(Hr)[0]
        else:
            th = np.angle(np.linalg.eigvals(Hr))
            th = th[th <= arg_max]
            if th.size:
                out[idx] = P.c - P.a * th.max() / tau
        done[nk] = out[idx]
    return out


def thresholded_energy(S, Hm, delta, kind, P, tau):
    return thresholded_energies(S, Hm, [delta], kind, P, tau)[0]
