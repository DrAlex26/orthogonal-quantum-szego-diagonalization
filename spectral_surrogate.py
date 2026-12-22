# -*- coding: utf-8 -*-
"""
spectral_surrogate.py: discrete spectral measure equivalent to Phi0(w0) = sqrt(w0)|E0> + sqrt(1-w0)|R>.

All the methods studied (OQKD, Szego recursion on U = exp(-i tau Ht), moments of U) depend on the initial state only
through its spectral measure with respect to Ht. The measure of R is replaced by its Gauss quadrature with K nodes
(Lanczos with full reorthogonalization from R): exact for the polynomials of Ht of degree < 2K, and for
exp(-i tau k Ht) to machine precision as long as tau k << K. The node E0 of weight w0 is added. The noisy recursions
are then simulated on a diagonal operator of size K + 1 (instead of 63504 for Hubbard N = 10).

Validation (python spectral_surrogate.py): moments nu^R_k compared with the exact cached moments (results_moments/).
Cache: results_large/{prefix}_surrogate.npz (theta, weights, x0).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.linalg import eigh_tridiagonal

from models import build_model
from moments_threshold_core import load_R_moments

SCRIPT_DIR = Path(__file__).resolve().parent
RESULTS = SCRIPT_DIR / "results_large"
K_NODES = {"hubbard": 700, "j1j2": 500}


def gauss_from_R(P, K):
    from protocol import ground_and_rest
    g, R = ground_and_rest(P)
    N = R.size
    V = np.zeros((min(K, N), N), dtype=complex)
    alpha, beta = [], []
    V[0] = R / np.linalg.norm(R)
    for j in range(V.shape[0]):
        w = P.Ht @ V[j]
        a = np.vdot(V[j], w).real
        w = w - a * V[j] - (beta[-1] * V[j - 1] if j > 0 else 0)
        for _ in range(2):                                   # full reorthogonalization (+ against g)
            w -= V[: j + 1].T @ (V[: j + 1].conj() @ w)
            w -= g * np.vdot(g, w)
        alpha.append(a)
        b = np.linalg.norm(w)
        if b < 1e-12 or j + 1 == V.shape[0]:
            break
        beta.append(b)
        V[j + 1] = w / b
    alpha, beta = np.array(alpha), np.array(beta[: len(alpha) - 1])
    theta, Z = eigh_tridiagonal(alpha, beta)
    x0 = float(np.vdot(g, P.Ht @ g).real)
    return theta, np.abs(Z[0]) ** 2, x0, len(alpha)


def load_surrogate(name):
    P = build_model(name, n_lanczos=5, with_lanczos=False, verbose=False)
    path = RESULTS / f"{P.prefix}_surrogate.npz"
    if not path.exists():
        RESULTS.mkdir(exist_ok=True)
        theta, wts, x0, K = gauss_from_R(P, K_NODES[name])
        np.savez(path, theta=theta, weights=wts, x0=x0, K=K)
    d = np.load(path)
    return P, dict(theta=d["theta"], weights=d["weights"], x0=float(d["x0"]), K=int(d["K"]))


def measure(S, w0):
    """Nodes (Ht) and amplitudes (square roots of the weights) of Phi0(w0) in the eigenbasis of the discrete measure."""
    x = np.concatenate([[S["x0"]], S["theta"]])
    amp = np.sqrt(np.concatenate([[w0], (1.0 - w0) * S["weights"]])).astype(complex)
    return x, amp


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["hubbard", "j1j2"]):
        P, S = load_surrogate(name)
        M = load_R_moments(P, 0.9)
        k = np.arange(M["nuR"].size)
        nu = (S["weights"][None, :] * np.exp(-1j * np.outer(k, 0.9 * np.pi * S["theta"]))).sum(1)
        print(f"{name}: K = {S['K']} nodes, sum w = {S['weights'].sum():.15f}, x0 = {S['x0']:.12f} "
              f"(cache {M['x0']:.12f}) ; max_k<{k.size} |nu_k - nu_k(cache)| = {np.abs(nu - M['nuR']).max():.2e}")
