# -*- coding: utf-8 -*-
"""
moments_extended.py: thresholded Krylov diagonalization from the moments of U, in extended precision
(python-flint, acb numbers with adjustable binary precision).

Why: in double precision, the moments nu_k = <Phi0|U^k|Phi0> are numbers of order 1 with a rounding error ~1e-16.
This error acts as a noise floor: as soon as the required noise sigma (~ eps w0 / a) falls below this floor, the
moment method fails for a purely numerical reason (a threshold delta < ~1e-13 is meaningless in double precision).
Here everything is done in extended precision:
  - the measure of the equivalent model (nodes x_i and weights w_i, in double precision) is taken as exact;
  - nu^R_k = sum_i w_i exp(-i k tau x_i) and nu_k = w0 exp(-i k tau x0) + (1 - w0) nu^R_k in extended precision;
  - the noise (Gaussian draws in double precision, multiplied by sigma) is added in extended precision;
  - S (Toeplitz) and M are diagonalized with acb_mat.eig (approximate QR of flint), threshold s > delta,
    projection X = V_k / sqrt(s_k), eigenvalues of X^+ M X; energy readout as in
    moments_threshold_core.thresholded_energies (largest phase with argument <= tau + (pi - tau)/2).

Precision: prec_bits(delta, D) = max(128, 80 + 3.33 log10(D / delta)) bits, i.e. a margin of ~25 digits below the
threshold.
"""
from __future__ import annotations

import math

import numpy as np
from flint import acb, acb_mat, arb, ctx


def prec_bits(delta: float, D: int) -> int:
    return int(max(128, 80 + 3.33 * math.log10(max(D, 1) / delta)))


def R_measure(P):
    """Nodes x_i (Ht) and weights of |R> (Neel state without its ground-state component) of the equivalent model;
    x0 = (E0 - c)/a. The equivalent model has a diagonal H: the ground-state component is the lowest node."""
    x = np.real(P.Ht.diagonal()) if hasattr(P.Ht, "diagonal") else None
    if x is None:
        raise ValueError("Ht must be diagonal (equivalent model, UL_SIZE=large)")
    v = np.asarray(P.v0, complex)
    w = np.abs(v) ** 2
    w = w / w.sum()
    i0 = int(np.argmin(x))
    keep = np.ones(x.size, bool)
    keep[i0] = False
    wR = w[keep] / w[keep].sum()
    return x[keep], wR, float(x[i0]), float(w[i0])


class ExtMoments:
    """Moments nu^R_k (k < K) of |R> in extended precision, then moments of Phi0(w0) for any w0."""

    def __init__(self, P, tau_eta: float, K: int, prec: int = 256):
        ctx.prec = prec
        self.prec = prec
        xR, wR, x0, w_neel = R_measure(P)
        self.x0, self.w_neel, self.K = x0, w_neel, K
        tau = arb(tau_eta) * arb.pi()                       # tau = eta pi
        self.tau_f = float(tau_eta * np.pi)
        nuR = [acb(0)] * K
        for xi, wi in zip(xR, wR):
            if wi == 0.0:
                continue
            z = acb(0, -tau * arb(float(xi))).exp()
            p = acb(arb(float(wi)))
            for k in range(K):
                nuR[k] += p
                p *= z
        self.nuR = nuR
        z0 = acb(0, -tau * arb(x0)).exp()
        self.z0pow = [acb(1)]
        for _ in range(1, K):
            self.z0pow.append(self.z0pow[-1] * z0)

    def nu(self, w0: float):
        w0a = arb(w0)
        return [w0a * self.z0pow[k] + (1 - w0a) * self.nuR[k] for k in range(self.K)]

    def nu_double(self, w0: float):
        return np.array([complex(float(c.real.mid()), float(c.imag.mid())) for c in self.nu(w0)])


def add_noise(nu, s: float, rng):
    """Noisy moments: nu_0 = 1 exact, nu_k += s (g1 + i g2) for k >= 1."""
    n = len(nu) - 1
    re = rng.standard_normal(n)
    im = rng.standard_normal(n)
    sa = arb(s)
    return [nu[0]] + [nu[k + 1] + acb(sa * arb(float(re[k])), sa * arb(float(im[k]))) for k in range(n)]


def _toe(nu, k):
    return nu[k] if k >= 0 else nu[-k].conjugate()


def energy_ext(nu, D: int, delta: float, tau: float, a: float, c: float, prec: int | None = None):
    """Thresholded energy (delta) at dimension D from the moments nu (list of acb, len >= D + 1)."""
    old = ctx.prec
    ctx.prec = prec or prec_bits(delta, D)
    try:
        S = acb_mat(D, D)
        M = acb_mat(D, D)
        for i in range(D):
            for j in range(D):
                S[i, j] = _toe(nu, j - i)
                M[i, j] = _toe(nu, j - i + 1)
        lam, V = S.eig(right=True, algorithm="approx")
        dl = arb(delta)
        keep = [m for m in range(D) if lam[m].real > dl]
        nk = len(keep)
        if nk == 0:
            return np.nan, 0
        X = acb_mat(D, nk)
        for col, m in enumerate(keep):
            nrm = sum(abs(V[i, m]) ** 2 for i in range(D)).sqrt()
            sc = 1 / (nrm * lam[m].real.sqrt())
            for i in range(D):
                X[i, col] = V[i, m] * sc
        Hr = X.conjugate().transpose() * M * X
        ev = Hr.eig(algorithm="approx")
        th = np.array([float(e.arg().mid()) for e in ev])
        th = th[th <= tau + 0.5 * (np.pi - tau)]
        if th.size == 0:
            return np.nan, nk
        return c - a * th.max() / tau, nk
    finally:
        ctx.prec = old


def energies_ext(nu, D: int, deltas, tau: float, a: float, c: float, prec: int | None = None):
    """Same as energy_ext for several thresholds at once (a single diagonalization of S): list of energies."""
    old = ctx.prec
    ctx.prec = prec or prec_bits(min(deltas), D)
    try:
        S = acb_mat(D, D)
        M = acb_mat(D, D)
        for i in range(D):
            for j in range(D):
                S[i, j] = _toe(nu, j - i)
                M[i, j] = _toe(nu, j - i + 1)
        lam, V = S.eig(right=True, algorithm="approx")
        order = sorted(range(D), key=lambda m: -float(lam[m].real.mid()))
        nrm = {m: sum(abs(V[i, m]) ** 2 for i in range(D)).sqrt() for m in order}
        out, done = [], {}
        for dl in deltas:
            keep = [m for m in order if lam[m].real > arb(dl)]
            nk = len(keep)
            if nk in done:
                out.append(done[nk]); continue
            if nk == 0:
                out.append(np.nan); done[nk] = np.nan; continue
            X = acb_mat(D, nk)
            for col, m in enumerate(keep):
                sc = 1 / (nrm[m] * lam[m].real.sqrt())
                for i in range(D):
                    X[i, col] = V[i, m] * sc
            ev = (X.conjugate().transpose() * M * X).eig(algorithm="approx")
            th = np.array([float(e.arg().mid()) for e in ev])
            th = th[th <= tau + 0.5 * (np.pi - tau)]
            e = c - a * th.max() / tau if th.size else np.nan
            done[nk] = e
            out.append(e)
        return out
    finally:
        ctx.prec = old
