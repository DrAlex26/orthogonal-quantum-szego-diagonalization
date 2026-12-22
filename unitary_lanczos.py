# -*- coding: utf-8 -*-
"""
unitary_lanczos.py

Unitary Lanczos (Arnoldi on U = exp(-i tau Ht)) in closed loop, i.e. the OQSD recursion of the paper: the polynomials
are naturally in the basis of propagators, phi_n(U) = sum_{k=0}^{n} c_{nk} U^k, of degree n (GQSP on U: n calls to
controlled U). phi_n is written Q_n in the paper.

Recurrence (Szego, normalized form) on the prepared states:
    rho_n |q_{n+1}>   = U|q_n>  - conj(a_n) |q_n^*>
    rho_n |q_{n+1}^*> = |q_n^*> - a_n U|q_n>,          rho_n = sqrt(1 - |a_n|^2),   q_0 = q_0^* = |Phi_0>
(q_n^* = phi_n^*(U)|Phi_0>, phi_n^*(z) = z^n conj(phi_n(1/conj z)): reversed polynomial).

Measurement: the only quantity needed at each step is the diagonal of the Arnoldi matrix,
    m_n = <q_n|U|q_n> = -conj(a_n) a_{n-1},   a_{-1} = -1       =>   a_n = -conj(m_n) / conj(a_{n-1}),
obtained by a Hadamard test (controlled U) on the prepared state. The whole Hessenberg matrix follows:
    h_{jk} = -conj(a_k) a_{j-1} prod_{m=j}^{k-1} rho_m   (j <= k),    h_{k+1,k} = rho_k.

Energy: Ritz values z of the truncated Hessenberg matrix (Arnoldi), E = c - a arg(z)/tau (z = e^{-i tau x}); the
ground state x0 ~ -1 is the Ritz value of largest argument (edge of the arc, arg z = -tau x0 ~ +eta pi).
Variant "para": last column made unitary (a_{n-1} -> a_{n-1}/|a_{n-1}|), Ritz values on the circle.

Preparation normalization: Lambda_n = max_{|z|=1} |phi_n(z)| (GQSP on U, Bernstein bound) or sum_k |c_nk|.
"""

from __future__ import annotations

import time

import numpy as np

from fourier_tools import apply_cheb_poly_to_state
from gqsp_tools import max_on_circle


# ------------------------------------------------------------------
# U = exp(-i tau Ht) by a Chebyshev series (Jacobi-Anger), exact to machine precision
# ------------------------------------------------------------------
def propagator_cheb_coeffs(tau: float, tol: float = 1e-16) -> np.ndarray:
    """exp(-i tau x) = J_0(tau) + 2 sum_k (-i)^k J_k(tau) T_k(x)."""
    from scipy.special import jv
    kmax = int(abs(tau) + 30)
    while abs(jv(kmax, tau)) > tol:
        kmax += 10
    k = np.arange(kmax + 1)
    c = 2.0 * (-1j) ** k * jv(k, tau)
    c[0] /= 2.0
    return c


def make_U_operator(Ht, tau: float):
    coeffs = propagator_cheb_coeffs(tau)
    return lambda V: apply_cheb_poly_to_state(Ht, coeffs, V)


# ------------------------------------------------------------------
# Hessenberg matrix and Ritz values from the Verblunsky coefficients
# ------------------------------------------------------------------
def hessenberg_from_verblunsky(a: np.ndarray, paraorthogonal: bool = False) -> np.ndarray:
    """h_jk = -conj(a_k) a_{j-1} prod_{m=j}^{k-1} rho_m (j <= k), h_{k+1,k} = rho_k; vectorized with cumulative products."""
    a = np.asarray(a, dtype=complex).copy()
    n = a.size
    if paraorthogonal and n > 0 and abs(a[-1]) > 0:
        a[-1] = a[-1] / abs(a[-1])
    am1 = np.r_[-1.0 + 0j, a[:-1]]
    rho = np.sqrt(np.maximum(1.0 - np.abs(a) ** 2, 0.0))
    logr = np.r_[0.0, np.cumsum(np.log(np.maximum(rho, 1e-300)))]       # logr[k] = sum_{m<k} log rho_m
    j, k = np.triu_indices(n)
    Hm = np.zeros((n, n), dtype=complex)
    Hm[j, k] = -np.conj(a[k]) * am1[j] * np.exp(logr[k] - logr[j])
    idx = np.arange(n - 1)
    Hm[idx + 1, idx] = rho[:-1]
    return Hm


def ritz_ground_energies(a: np.ndarray, tau: float, a_win: float, c_win: float,
                         paraorthogonal: bool = False, min_modulus: float = 0.0, only_last: bool = False) -> np.ndarray:
    """E_n = c - a max(arg z)/tau over the Ritz values z of H_n (n = 1..len(a)), |z| >= min_modulus.
    only_last=True: final depth only (noise tests)."""
    out = []
    ns = [len(a)] if only_last else range(1, len(a) + 1)
    for n in ns:
        z = np.linalg.eigvals(hessenberg_from_verblunsky(a[:n], paraorthogonal))
        z = z[np.abs(z) >= min_modulus] if np.any(np.abs(z) >= min_modulus) else z
        x = -np.angle(z) / tau
        out.append(c_win + a_win * float(np.min(x)))
    return np.array(out)


def pinned_unitary_nodes(a: np.ndarray, n: int, z_pin: complex = -1.0):
    """Nodes of the n x n paraorthogonal (unitary) truncation whose last coefficient a_{n-1} is replaced by the
    unimodular beta that puts one node at z_pin (on the unit circle). The last column of the truncation is
    -conj(beta) c with c_j = a_{j-1} prod_{m=j}^{n-2} rho_m, so beta follows from the matrix determinant lemma:
    det(B + conj(beta)(-c) e^T - z_pin) = 0  ->  conj(beta) = 1 / (e^T (B - z_pin)^{-1} c), B = h with zero last
    column. |beta| = 1 because |phi*| = |phi| on the circle. Equivalently (paper, Appendix E, with n -> n-1),
    z phi_{n-1}(z) - conj(beta) phi*_{n-1}(z) = 0 at z_pin: conj(beta) = z_pin phi_{n-1}(z_pin) / phi*_{n-1}(z_pin).
    Returns (nodes, beta)."""
    a = np.asarray(a, dtype=complex)
    Hm = hessenberg_from_verblunsky(a[:n])
    am1 = np.r_[-1.0 + 0j, a[: n - 1]]
    rho = np.sqrt(np.maximum(1.0 - np.abs(a[:n]) ** 2, 0.0))
    c = np.array([am1[j] * np.prod(rho[j:n - 1]) for j in range(n)])
    B = Hm.copy()
    B[:, n - 1] = 0.0
    t = np.linalg.solve(B - z_pin * np.eye(n), c)[n - 1]
    beta = np.conj(1.0 / t)
    B[:, n - 1] = -np.conj(beta) * c
    return np.linalg.eigvals(B), beta


def pinned_ground_energies(a: np.ndarray, tau: float, a_win: float, c_win: float, z_pin: complex = -1.0) -> np.ndarray:
    """E_n = c - a max arg z over the nodes of the paraorthogonal truncation with one node fixed at z_pin (-1: the
    middle of the empty arc), that node excluded; n = 1..len(a) (n = 1: NaN). If the window contains the spectrum,
    the empty arc holds no other node [at most one node per arc free of eigenvalues], so E_n >= E0 at every n."""
    out = [np.nan]
    for n in range(2, len(a) + 1):
        z, _ = pinned_unitary_nodes(a, n, z_pin)
        th = np.delete(np.angle(z), np.argmin(np.abs(z - z_pin)))
        out.append(c_win - a_win * th.max() / tau)
    return np.array(out)


# ------------------------------------------------------------------
# Polynomials phi_n (coefficients in powers of z = propagators)
# ------------------------------------------------------------------
def verblunsky_polynomials(a: np.ndarray) -> list[np.ndarray]:
    """Coefficients c_{n,0..n} of phi_n(z) (orthonormal for the spectral measure of Phi_0)."""
    phi, phis = np.ones(1, dtype=complex), np.ones(1, dtype=complex)
    polys = [phi.copy()]
    for an in a[:-1]:
        rho = np.sqrt(1.0 - abs(an) ** 2)
        zphi = np.r_[0.0, phi]
        phis_pad = np.r_[phis, 0.0]
        phi, phis = (zphi - np.conj(an) * phis_pad) / rho, (phis_pad - an * zphi) / rho
        polys.append(phi.copy())
    return polys


def Lambda_unitary(a: np.ndarray, norm: str = "sup") -> np.ndarray:
    polys = verblunsky_polynomials(a)
    if norm == "l1":
        return np.array([np.sum(np.abs(p)) for p in polys])
    return np.array([max_on_circle(p, np.arange(p.size), refine=False)["bound"] for p in polys])


# ------------------------------------------------------------------
# Closed loop (with optional noise on the measurement of <U>), vectorized over the realizations
# ------------------------------------------------------------------
def run_unitary_lanczos(apply_U, v0: np.ndarray, n_max: int, sigmas=(0.0,), n_seeds: int = 1, seed: int = 1234,
                        verbose: bool = True, measure: str = "diagonal") -> dict:
    """
    Returns a[r, n] (Verblunsky coefficients deduced from the measurements) and m[r, n] (measurements <q_n|U|q_n>).
    Noise: m_n -> m_n + sigma (xi_1 + i xi_2)/sqrt(2) (Hadamard test on the real and imaginary parts).
    measure = "diagonal" : m_n = <q_n|U|q_n>, a_n = -conj(m_n)/conj(a_{n-1})   (a single state, division by a_{n-1});
    measure = "cross"    : m_n = <q_n^*|U|q_n>, a_n = conj(m_n)                (overlap between two prepared states,
                           no division: q_n^* and q_n must be prepared in a controlled way).
    """
    sig = np.repeat(np.asarray(sigmas, dtype=float), n_seeds)
    R = sig.size
    rng = np.random.default_rng(seed)
    v0 = np.asarray(v0, dtype=complex) / np.linalg.norm(v0)
    Q = np.repeat(v0[:, None], R, axis=1)
    Qs = Q.copy()
    a = np.full((R, n_max), np.nan + 0j)
    m = np.full((R, n_max), np.nan + 0j)
    norm2 = np.full((R, n_max), np.nan)                   # ||phi_n(U) Phi_0||^2 (1 without noise)
    a_prev = -np.ones(R, dtype=complex)
    alive = np.ones(R, dtype=bool)
    t0 = time.perf_counter()
    for n in range(n_max):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        UQ = apply_U(Q[:, idx])
        nrm2 = np.sum(np.abs(Q[:, idx]) ** 2, axis=0)
        norm2[idx, n] = nrm2
        noise = sig[idx] * (rng.standard_normal(idx.size) + 1j * rng.standard_normal(idx.size)) / np.sqrt(2)
        if measure == "cross":
            nrms2 = np.sum(np.abs(Qs[:, idx]) ** 2, axis=0)
            mn = np.sum(np.conj(Qs[:, idx]) * UQ, axis=0) / np.sqrt(nrm2 * nrms2) + noise
            an = np.conj(mn)
        else:
            mn = np.sum(np.conj(Q[:, idx]) * UQ, axis=0) / nrm2 + noise
            an = -np.conj(mn) / np.conj(a_prev[idx])
        m[idx, n], a[idx, n] = mn, an
        ok = np.abs(an) < 1.0
        alive[idx[~ok]] = False
        i_ok = idx[ok]
        rho = np.sqrt(1.0 - np.abs(an[ok]) ** 2)
        UQo = UQ[:, ok]
        Q_new = (UQo - np.conj(an[ok]) * Qs[:, i_ok]) / rho
        Qs[:, i_ok] = (Qs[:, i_ok] - an[ok] * UQo) / rho
        Q[:, i_ok] = Q_new
        a_prev[i_ok] = an[ok]
        if verbose and (n + 1) % 10 == 0:
            print(f"    n={n+1:3d}  active {alive.sum()}/{R}  ({time.perf_counter()-t0:.0f} s)")
    return dict(a=a, m=m, norm2=norm2, sigma_of_run=sig, time_s=time.perf_counter() - t0)


def run_unitary_arnoldi_reference(apply_U, v0: np.ndarray, n_max: int) -> np.ndarray:
    """Exact Arnoldi (full Gram-Schmidt, reorthogonalized): reference Verblunsky coefficients."""
    v0 = np.asarray(v0, dtype=complex) / np.linalg.norm(v0)
    Q = [v0]
    a, a_prev = [], -1.0 + 0j
    for n in range(n_max):
        w = apply_U(Q[-1])
        hnn = np.vdot(Q[-1], w)
        for _ in range(2):
            for q in Q:
                w = w - np.vdot(q, w) * q
        an = -np.conj(hnn) / np.conj(a_prev)
        a.append(an)
        a_prev = an
        nw = np.linalg.norm(w)
        if nw < 1e-14:
            break
        Q.append(w / nw)
    return np.array(a)
