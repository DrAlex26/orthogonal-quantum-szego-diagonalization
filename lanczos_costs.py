# -*- coding: utf-8 -*-
"""
lanczos_costs.py

Preparation normalizations Lambda_n and cost in shots, from the Lanczos coefficients (alphas, betas) alone, with the
convention of lanczos_true.true_lanczos: betas[0] = 0, betas[n+1] = beta_{n+1}.

Conventions:
  OQKD          : P_n(x) = sum_k c_nk T_k(x) prepared on the qubitization walk W,
                  Lambda_n = sum_k |c_nk|                 (norm="l1", choice of OQKD, LCU)
                  or max_{|z|=1} |sum_k c_nk z^k|         (norm="sup", GQSP on W)
                  or max_{x in [-1,1]} |P_n(x)|           (norm="sup_interval", QSVT on the block encoding)
  unitary Lanczos: unitary_lanczos.Lambda_unitary.
  The "sup" norms are GUARANTEED upper bounds (Bernstein): a trigonometric polynomial F of degree L sampled on N
  equidistant points satisfies ||F|| <= max_grid / (1 - pi L / N)  (gqsp_tools.max_on_circle).
  shots         : N_shots(eps) = (1/sigma^2) sum_{n < D_eps} Lambda_n^2,   D_eps = min{n : |E_n - E0| <= eps}
                  sigma = precision required on the measured quantities (see the scripts).

Uses fourier_tools.multiply_x_cheb, pad_to_same_length, cheb_l1.
"""

from __future__ import annotations

import numpy as np

from fourier_tools import cheb_l1, multiply_x_cheb, pad_to_same_length


# ============================================================
# Change of window (same Krylov space, other coefficients)
# ============================================================

def rescale_lanczos_coeffs(alphas, betas, a_old: float, c_old: float, a_new: float, c_new: float):
    """
    Lanczos coefficients of (H - c_new)/a_new from those of (H - c_old)/a_old.
    The Lanczos vectors (hence the energies) are the same; only the polynomials change variable.
    """
    alphas = (a_old * np.real(np.asarray(alphas)) + c_old - c_new) / a_new
    betas = (a_old / a_new) * np.real(np.asarray(betas))
    return alphas, betas


# ============================================================
# OQKD: Lanczos polynomials in the Chebyshev basis
# ============================================================

def cheb_polys_from_lanczos(alphas, betas) -> list[np.ndarray]:
    """Chebyshev coefficients of P_0..P_{n_max-1} (same recursion as the states)."""
    alphas, betas = np.real(np.asarray(alphas)), np.real(np.asarray(betas))
    p_prev, p_curr = np.zeros(1, dtype=complex), np.ones(1, dtype=complex)
    polys = [p_curr.copy()]
    for n in range(len(alphas) - 1):
        if n + 1 >= len(betas) or betas[n + 1] <= 0:
            break
        xp, ap, bp = pad_to_same_length(multiply_x_cheb(p_curr), alphas[n] * p_curr, betas[n] * p_prev)
        p_prev, p_curr = p_curr, (xp - ap - bp) / betas[n + 1]
        polys.append(p_curr.copy())
    return polys


def Lambda_oqkd(alphas, betas, norm: str = "l1", oversample: int = 256) -> np.ndarray:
    """
    norm="l1"           : sum_k |c_nk|.
    norm="sup"          : Bernstein bound of max_{|z|=1} |sum_k c_nk z^k| (GQSP on the walk W).
    norm="sup_interval" : Bernstein bound of max_{[-1,1]} |P_n|; P_n(cos theta) is trigonometric of degree n,
                          evaluated at the Chebyshev nodes with the three-term recurrence (alpha, beta only).
    """
    from gqsp_tools import max_on_circle
    if norm == "sup_interval":
        alphas, betas = np.real(np.asarray(alphas)), np.real(np.asarray(betas))
        n_max = len(alphas)
        N = 1 << int(np.ceil(np.log2(oversample * (2 * n_max + 1))))
        x = np.cos(2 * np.pi * np.arange(N) / N)
        Pm, Pc = np.zeros_like(x), np.ones_like(x)
        out = [1.0]
        for n in range(n_max - 1):
            if n + 1 >= len(betas) or betas[n + 1] <= 0:
                break
            Pm, Pc = Pc, ((x - alphas[n]) * Pc - betas[n] * Pm) / betas[n + 1]
            out.append(float(np.max(np.abs(Pc))) / (1.0 - np.pi * (n + 1) / N))
        return np.array(out)
    polys = cheb_polys_from_lanczos(alphas, betas)
    if norm == "l1":
        return np.array([cheb_l1(p) for p in polys])
    if norm == "sup":
        return np.array([max_on_circle(p, np.arange(len(p)), oversample=oversample, refine=False)["bound"]
                         for p in polys])
    raise ValueError("norm must be 'l1', 'sup' or 'sup_interval'.")


# ============================================================
# Shots as a function of the target accuracy
# ============================================================

def krylov_dimension(energies, E0: float, eps: float) -> int | None:
    """D_eps = first Krylov dimension (1, 2, ...) with |E_D - E0| <= eps; None if never reached."""
    err = np.abs(np.asarray(energies, dtype=float) - E0)
    hit = np.flatnonzero(err <= eps)
    return int(hit[0]) + 1 if hit.size else None


def shots_vs_accuracy(energies, E0: float, Lambdas, eta_of_eps, eps_targets) -> tuple[np.ndarray, np.ndarray]:
    """N_shots(eps) = sum_{n<D_eps} Lambda_n^2 / eta(eps)^2 (NaN if eps is not reached)."""
    lam2 = np.asarray(Lambdas, dtype=float) ** 2
    shots, dims = [], []
    for eps in np.asarray(eps_targets, dtype=float):
        D = krylov_dimension(energies, E0, eps)
        if D is None or D > lam2.size:
            shots.append(np.nan)
            dims.append(np.nan)
            continue
        shots.append(np.sum(lam2[:D]) / eta_of_eps(eps) ** 2)
        dims.append(D)
    return np.array(shots), np.array(dims)


def fit_power_law(eps, shots, eps_range: tuple[float, float]) -> dict:
    """
    Fit log10 N = gamma log10(1/eps) + b over eps_range (bounds in any order),
    restricted to the finite points. Returns gamma, b, and the range actually used.
    """
    eps, shots = np.asarray(eps, dtype=float), np.asarray(shots, dtype=float)
    lo, hi = min(eps_range), max(eps_range)
    m = (eps >= lo) & (eps <= hi) & np.isfinite(shots) & (shots > 0)
    if m.sum() < 3:
        return dict(gamma=np.nan, b=np.nan, eps_lo=np.nan, eps_hi=np.nan, n_points=int(m.sum()))
    x, y = np.log10(1.0 / eps[m]), np.log10(shots[m])
    gamma, b = np.polyfit(x, y, 1)
    return dict(gamma=float(gamma), b=float(b), eps_lo=float(eps[m].min()), eps_hi=float(eps[m].max()),
                n_points=int(m.sum()))


def kps_exponent_bound(alpha: float, E0: float, E1: float, Emax: float) -> dict:
    """
    Exponent of an upper bound: N_shots = O~[(W/eps)^(3 + nu)],  nu = ln(2 alpha/Delta) / ln R(r),
    W = Emax - E0, Delta = E1 - E0, r = Delta/W, R(r) = (1 + sqrt r)/(1 - sqrt r); alpha = half-width of the window.
    """
    W, Delta = Emax - E0, E1 - E0
    r = Delta / W
    R = (1 + np.sqrt(r)) / (1 - np.sqrt(r))
    nu = np.log(2 * alpha / Delta) / np.log(R)
    return dict(W=W, Delta=Delta, r=r, R=R, nu=float(nu), exponent=3.0 + float(nu))
