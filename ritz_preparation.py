#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ritz_preparation.py: preparation cost of the Ritz vector of the ground state, for each method that provides the
polynomial.

The Ritz vector is r(U)|Phi0> with r of degree < D. Prepared by GQSP with the normalization Lambda_r (sup norm on the
circle; the l1 norm of the coefficients is also given), it succeeds with probability 1/Lambda_r^2 and has fidelity F
with the ground state. Exact bound: G = F / (w0 Lambda_r^2) <= 1; 1/(w0 G) attempts are needed to obtain the ground
state once (G = 1: optimal filter; QPE alone: 1/w0 attempts).

Polynomials compared, at equal dimension D (Neel state, eta = 0.9):
  szego     : r = sum_j y_j phi_j, y eigenvector of the truncated h (Szego recursion, no threshold);
  moments   : eigenvector of the generalized problem M c = z S c after discarding the eigenvalues of S <= delta
              (delta = 0: no threshold, double precision), r(z) = sum_k c_k z^k;
  restarted : accumulated polynomial of the Szego recursion restarted every m steps (ROQKD, arXiv:2607.09476).
Without threshold and in exact arithmetic, 'szego' and 'moments' give the same polynomial (same Krylov space).

Usage: python ritz_preparation.py [hubbard|j1j2]
"""
from __future__ import annotations

import numpy as np

from models import build_model, model_from_argv
from moments_threshold_core import prop_matrices
from protocol import ETA, TAU
from unitary_lanczos import hessenberg_from_verblunsky, verblunsky_polynomials

DELTAS = (0.0, 1e-12, 1e-8, 1e-4, 1e-2)
D_SHOWN = {"hubbard": (5, 10, 20, 30, 40, 60, 80, 100), "j1j2": (5, 10, 15, 20, 30, 40, 50, 60)}
M_RESTART = (2, 4, 6, 8, 16)
ARG_MAX = TAU + 0.5 * (np.pi - TAU)


def sup_on_circle(c, n_grid=8192):
    return np.abs(np.fft.fft(c, n_grid)).max()


def apply_poly(c, ph, v):
    out, w = np.zeros_like(v), v.copy()
    for ck in c:
        out += ck * w
        w = ph * w
    return out


def quality(c, ph, amp, ig, w0):
    """(F, Lambda_sup^2, Lambda_l1^2, G_sup, G_l1) of the polynomial of coefficients c (increasing powers of z)."""
    psi = apply_poly(np.asarray(c, complex), ph, amp)
    n2 = np.vdot(psi, psi).real
    F = abs(psi[ig]) ** 2 / n2
    Ls, L1 = sup_on_circle(c) ** 2 / n2, np.sum(np.abs(c)) ** 2 / n2
    return F, Ls, L1, F / (w0 * Ls), F / (w0 * L1)


def szego_coefficients(ph, amp, n_max):
    """Verblunsky coefficients from the recursion on the vectors (double precision)."""
    q = amp / np.linalg.norm(amp)
    qs, a, a_prev = q.copy(), [], -1.0 + 0j
    for _ in range(n_max):
        Uq = ph * q
        an = -np.conj(np.vdot(q, Uq)) / np.conj(a_prev)
        if abs(an) >= 1:
            break
        rho = np.sqrt(1 - abs(an) ** 2)
        q, qs = (Uq - np.conj(an) * qs) / rho, (qs - an * Uq) / rho
        a.append(an)
        a_prev = an
    return np.array(a)


def ritz_poly_szego(a, D):
    """r = sum_{j<D} y_j phi_j, y eigenvector of h_D of largest argument."""
    polys = verblunsky_polynomials(np.r_[a[:D], 0.0])
    ev, Y = np.linalg.eig(hessenberg_from_verblunsky(a[:D]))
    y = Y[:, int(np.argmax(np.angle(ev)))]
    c = np.zeros(D, complex)
    for j in range(D):
        c[: polys[j].size] += y[j] * polys[j]
    return c


def ritz_poly_moments(nu, D, delta):
    """Coefficients c of the eigenvector of largest argument (<= ARG_MAX) of M c = z S c, S thresholded at delta."""
    S, M = prop_matrices(nu, D)
    s, V = np.linalg.eigh(S)
    keep = s > max(delta, 0.0) if delta > 0 else s > 0
    if not keep.any():
        return None, 0
    X = V[:, keep] / np.sqrt(s[keep])
    ev, Uv = np.linalg.eig(X.conj().T @ M @ X)
    th = np.angle(ev)
    ok = np.flatnonzero(th <= ARG_MAX)
    if ok.size == 0:
        return None, int(keep.sum())
    return X @ Uv[:, ok[np.argmax(th[ok])]], int(keep.sum())


def main():
    name = model_from_argv()
    P = build_model(name, n_lanczos=5, with_lanczos=False, verbose=True)
    x = np.asarray(P.Ht.diagonal()).real
    amp = np.asarray(P.v0, complex) / np.linalg.norm(P.v0)
    ig = int(np.argmin(x))
    w0 = abs(amp[ig]) ** 2
    ph = np.exp(-1j * TAU * x)
    Dmax = max(D_SHOWN[name])
    nu = np.array([np.sum(np.abs(amp) ** 2 * ph ** k) for k in range(Dmax + 2)])
    a = szego_coefficients(ph, amp, Dmax + 1)
    print(f"\n=== {name}, Neel state, w0 = {w0:.3e}, eta = {ETA} ; G = F / (w0 Lambda^2) <= 1, attempts = 1/(w0 G)")
    print("    per method : 1 - F | Lambda_sup^2 | G_sup  (G_l1)")
    head = f"{'D':>4s} | {'Szego (no threshold)':^34s}"
    for d in DELTAS:
        head += f" | {('moments, delta = %.0e' % d) if d else 'moments, no threshold':^34s}"
    print(head)
    for D in D_SHOWN[name]:
        row = f"{D:4d} | "
        F, Ls, L1, Gs, G1 = quality(ritz_poly_szego(a, D), ph, amp, ig, w0)
        row += f"{1 - F:8.1e} {Ls:8.1e} {Gs:7.1e} ({G1:7.1e})"
        for d in DELTAS:
            c, nk = ritz_poly_moments(nu, D, d)
            if c is None:
                row += f" | {'---':^34s}"
                continue
            F, Ls, L1, Gs, G1 = quality(c, ph, amp, ig, w0)
            row += f" | {1 - F:8.1e} {Ls:8.1e} {Gs:7.1e} ({G1:7.1e})"
        print(row)

    # the thresholded polynomial can also be computed from the data of the recursion: nu_k = (h^k)_00 for k <= D
    print("\n--- thresholded polynomial computed from the Szego coefficients (moments nu_k = (h^k)_00), delta = 1e-4 :")
    for D in D_SHOWN[name][2:6]:
        h = hessenberg_from_verblunsky(a[: D + 1])
        e, nu_h = np.zeros(D + 1, complex), []
        e[0] = 1.0
        for k in range(D + 1):
            nu_h.append(e[0])
            e = h @ e
        nu_h = np.array(nu_h)
        c1, _ = ritz_poly_moments(nu_h, D, 1e-4)
        c2, _ = ritz_poly_moments(nu, D, 1e-4)
        q1, q2 = quality(c1, ph, amp, ig, w0), quality(c2, ph, amp, ig, w0)
        print(f"  D = {D:3d} : max |nu_h - nu| = {np.abs(nu_h - nu[: D + 1]).max():.1e} ; from Szego data : 1 - F = {1 - q1[0]:.2e}, "
              f"Lambda^2 = {q1[1]:.2e}, G = {q1[3]:.2f} ; from moments : 1 - F = {1 - q2[0]:.2e}, Lambda^2 = {q2[1]:.2e}, G = {q2[3]:.2f}")

    # largest dimension without threshold in double precision (kappa(S) < 1e12), as in the RCQKD protocol of arXiv:2607.09476
    D_stab = max(D for D in range(2, Dmax + 1) if np.linalg.cond(prop_matrices(nu, D)[0]) < 1e12)
    print(f"\n--- restarted Szego recursion (accumulated polynomial), {name} : degree: 1 - F | success 1/Lambda_sup^2 | G_sup")
    print(f"    (m = {D_stab} : largest dimension with kappa(S) < 1e12, i.e. unthresholded moments restarted at their largest "
          f"stable dimension ; same polynomial as the recursion at that m)")
    for m in M_RESTART + (D_stab,):
        v, Pacc = amp.copy(), np.array([1.0 + 0j])
        out = []
        for k in range(max(2, (2 * Dmax) // m)):
            ak = szego_coefficients(ph, v, m)
            if ak.size < m:
                break
            Q = ritz_poly_szego(ak, m)
            Pacc = np.convolve(Q, Pacc)
            v = apply_poly(Q, ph, v)
            Pacc, v = Pacc / np.linalg.norm(v), v / np.linalg.norm(v)
            F, Ls, L1, Gs, G1 = quality(Pacc, ph, amp, ig, w0)
            out.append((Pacc.size - 1, F, Ls, Gs, G1))
        sel = [o for i, o in enumerate(out) if i < 2 or i % max(1, len(out) // 5) == 0 or i == len(out) - 1]
        print(f"  m = {m:2d} : " + " ; ".join(f"{d:3d}: {1 - F:7.1e} {1 / Ls:7.1e} {Gs:6.1e}" for d, F, Ls, Gs, G1 in sel))


if __name__ == "__main__":
    main()
