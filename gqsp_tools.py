# -*- coding: utf-8 -*-
"""
gqsp_tools.py

GQSP (Motlagh & Wiebe, PRX Quantum 2024) applied to a series of propagators F(U) = sum_{l=-L}^{L} c_l U^l.

Circuit (a single ancilla qubit a):
    W = R(th_d, ph_d) A R(th_{d-1}, ph_{d-1}) A ... A R(th_0, ph_0, lam),
    A = |0><0|_a (x) U + |1><1|_a (x) 1                       (U controlled on |0>)
    R(th, ph, lam) = [[e^{i(lam+ph)} cos th,  e^{i ph} sin th],
                      [e^{i lam}     sin th,  -cos th       ]]
On an eigenvector U|E> = z|E>, z = e^{-i tau x}, the circuit acts as a 2x2 matrix polynomial in z:
    W(z)|0> = [P(z), Q(z)]^T,   P, Q polynomials of degree d,   |P|^2 + |Q|^2 = 1 on |z| = 1.
Hence  (<0|_a (x) 1) W (|0>_a (x) |Phi>) = P(U)|Phi>.

Theorem (GQSP): for ANY polynomial P of degree d with |P| <= 1 on the circle, there are Q (Fejer-Riesz) and angles.
No parity or reality constraint (unlike QSP/QSVT).

For a Laurent F: P(z) = z^L F(z) / Lambda  (degree d = 2L),  Lambda >= max_{|z|=1} |F|,
then U^{-L} (not controlled) at the end of the circuit:  U^{-L} P(U) = F(U)/Lambda.
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------
# Complementary polynomial (Fejer-Riesz) by spectral factorization
# ------------------------------------------------------------------
def complementary_polynomial(p: np.ndarray, n_grid: int | None = None) -> np.ndarray:
    """
    p: coefficients p_0..p_d of P(z) = sum p_k z^k, |P| < 1 on the circle.
    Returns q_0..q_d such that |Q(z)|^2 = 1 - |P(z)|^2 on the circle (Q without zeros in the disk: 'outer' factor).
    Method: log(1 - |P|^2)/2 -> causal part -> exp (cepstrum), on a fine FFT grid.
    """
    p = np.asarray(p, dtype=complex)
    d = p.size - 1
    N = n_grid or 1 << int(np.ceil(np.log2(16 * (d + 1) + 64)))
    Pz = np.fft.fft(p, N)                                     # P(e^{-2i pi k/N}): numpy convention, irrelevant here
    w = 1.0 - np.abs(Pz) ** 2
    if np.min(w) <= 0:
        raise ValueError("|P| must be strictly < 1 on the circle (increase Lambda).")
    g = np.fft.ifft(0.5 * np.log(w))                          # Fourier coefficients of log|Q|
    h = np.zeros(N, dtype=complex)                            # causal part: h_0 = g_0, h_k = 2 g_k (k>0)
    h[0] = g[0]
    h[1:N // 2] = 2 * g[1:N // 2]
    Qz = np.exp(np.fft.fft(h))
    q = np.fft.ifft(Qz)[: d + 1]
    return q


# ------------------------------------------------------------------
# Angles by peeling off one layer after the other
# ------------------------------------------------------------------
def _R(th, ph, lam=0.0):
    c, s = np.cos(th), np.sin(th)
    return np.array([[np.exp(1j * (lam + ph)) * c, np.exp(1j * ph) * s],
                     [np.exp(1j * lam) * s, -c]])


def gqsp_angles(p: np.ndarray, q: np.ndarray):
    """
    Inverts the recurrence v_k(z) = R(th_k, ph_k) diag(z, 1) v_{k-1}(z), v_k = [P_k, Q_k].
    At each layer, R_k^dagger v_k must have an upper component divisible by z and a lower component of degree
    <= k-1, which fixes (th_k, ph_k) from the leading coefficients p_k, q_k.
    Returns thetas (d+1), phis (d+1), lam.
    """
    P, Q = np.array(p, dtype=complex), np.array(q, dtype=complex)
    d = P.size - 1
    thetas, phis = np.zeros(d + 1), np.zeros(d + 1)
    for k in range(d, 0, -1):
        pk, qk, p0, q0 = P[k], Q[k], P[0], Q[0]
        # two conditions, equivalent in exact arithmetic (|P|^2 + |Q|^2 = 1):
        #   (low)  coefficient z^k of the lower component is zero : e^{-i ph} tan th =  q_k / p_k
        #   (high) constant term of the upper component is zero   : e^{-i ph} cot th = -q_0 / p_0
        # the better conditioned one (largest coefficients) is used: stable peeling
        if abs(pk) ** 2 + abs(qk) ** 2 >= abs(p0) ** 2 + abs(q0) ** 2:
            th = np.arctan2(np.abs(qk), np.abs(pk))
            ph = np.angle(pk) - np.angle(qk)
        else:
            th = np.arctan2(np.abs(p0), np.abs(q0))
            ph = -np.angle(-q0 / p0) if abs(p0) > 0 else 0.0
        thetas[k], phis[k] = th, ph
        Rd = _R(th, ph).conj().T
        top = Rd[0, 0] * P + Rd[0, 1] * Q                     # must equal z * P_{k-1}
        bot = Rd[1, 0] * P + Rd[1, 1] * Q                     # must be of degree k-1
        P, Q = top[1:k + 1], bot[:k]
    p0, q0 = P[0], Q[0]
    thetas[0] = np.arctan2(np.abs(q0), np.abs(p0))
    lam = np.angle(q0)
    phis[0] = np.angle(p0) - lam
    return thetas, phis, lam


def gqsp_matrix(thetas, phis, lam, z: complex) -> np.ndarray:
    """2x2 matrix of the circuit for an eigenvalue z of U (check)."""
    W = _R(thetas[0], phis[0], lam)
    for k in range(1, thetas.size):
        W = _R(thetas[k], phis[k]) @ np.diag([z, 1.0]) @ W
    return W


def apply_gqsp_circuit(thetas, phis, lam, apply_U, phi: np.ndarray) -> np.ndarray:
    """
    Simulates the circuit on |0>_a |phi>: register (2, dim). apply_U acts on a vector of the system.
    Returns the ancilla component |0> (not normalized) = P(U)|phi>.
    """
    psi = np.zeros((2, phi.size), dtype=complex)
    psi[0] = phi
    psi = _R(thetas[0], phis[0], lam) @ psi
    for k in range(1, thetas.size):
        psi[0] = apply_U(psi[0])                              # U controlled on |0>_a
        psi = _R(thetas[k], phis[k]) @ psi
    return psi[0]


# ------------------------------------------------------------------
# Norm on the circle of a series of propagators F(theta) = sum_l c_l e^{-i l theta}
# ------------------------------------------------------------------
def max_on_circle(c: np.ndarray, modes: np.ndarray, oversample: int = 256, refine: bool = True) -> dict:
    """
    Returns:
      grid    : max_k |F(theta_k)| over N >= oversample*(2L+1) points (one FFT)     [lower bound]
      bound   : grid / (1 - pi L / N)                                                [rigorous upper bound]
      refined : local maximum refined by Newton around the peaks of the grid         [~ exact value]
    Bernstein: |F'| <= L ||F||, so between two grid points (step h = 2 pi/N),
    ||F|| <= grid + (h/2) L ||F||   =>   ||F|| <= grid / (1 - pi L / N).
    """
    c, modes = np.asarray(c, dtype=complex), np.asarray(modes, dtype=int)
    L = int(np.max(np.abs(modes)))
    N = 1 << int(np.ceil(np.log2(oversample * (2 * L + 1))))
    a = np.zeros(N, dtype=complex)
    np.add.at(a, modes % N, c)
    F = np.fft.fft(a)                                   # F(theta_k), theta_k = 2 pi k / N, convention e^{-i l theta}
    absF = np.abs(F)
    grid = float(absF.max())
    out = dict(grid=grid, bound=grid / (1.0 - np.pi * L / N), N=N, L=L)
    if refine:
        th0 = 2 * np.pi * np.argsort(absF)[-5:] / N     # a few peaks
        best = grid
        for th in th0:
            for _ in range(20):                         # Newton on d/dtheta |F|^2 = 0
                e = np.exp(-1j * modes * th)
                f, f1, f2 = c @ e, c @ (-1j * modes * e), c @ (-(modes ** 2) * e)
                g1 = 2 * np.real(np.conj(f) * f1)
                g2 = 2 * np.real(np.conj(f1) * f1 + np.conj(f) * f2)
                if g2 >= 0:
                    break
                th -= g1 / g2
            best = max(best, float(np.abs(c @ np.exp(-1j * modes * th))))
        out["refined"] = best
    return out
