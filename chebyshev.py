# -*- coding: utf-8 -*-
"""
Created on Thu May  7 15:14:56 2026

@author: a.perrin
"""

# chebyshev.py

import numpy as np

from scipy.sparse import issparse
from scipy.sparse.linalg import eigsh, LinearOperator


# ============================================================
# Linear operator helpers
# ============================================================

def as_linear_operator(H):

    if isinstance(H, LinearOperator):
        return H

    if issparse(H):

        n, m = H.shape

        return LinearOperator(
            shape=(n, m),
            matvec=lambda x: H @ x,
            dtype=H.dtype
        )

    H = np.asarray(H)

    n, m = H.shape

    return LinearOperator(
        shape=(n, m),
        matvec=lambda x: H @ x,
        dtype=H.dtype
    )


# ============================================================
# Spectral scaling
# ============================================================

def estimate_spectral_bounds(H):

    Hop = as_linear_operator(H)

    emax = eigsh(
        Hop,
        k=1,
        which="LA",
        return_eigenvectors=False
    )[0]

    emin = eigsh(
        Hop,
        k=1,
        which="SA",
        return_eigenvectors=False
    )[0]

    return float(np.real(emin)), float(np.real(emax))


def make_rescaled_operator(H, safety=1.005):

    Hop = as_linear_operator(H)

    emin, emax = estimate_spectral_bounds(H)

    c = 0.5 * (emax + emin)
    a = safety * 0.5 * (emax - emin)

    def matvec(x):
        return (Hop @ x - c * x) / a

    Ht = LinearOperator(
        shape=Hop.shape,
        matvec=matvec,
        dtype=np.complex128
    )

    return Ht, a, c, emin, emax


# ============================================================
# Chebyshev vectors
# ============================================================

def chebyshev_vectors_up_to_n(Ht, v0, n_max):

    v0 = np.asarray(v0, dtype=complex)
    v0 = v0 / np.linalg.norm(v0)

    cheb_vecs = []

    t0 = v0.copy()
    cheb_vecs.append(t0.copy())

    if n_max == 0:
        return cheb_vecs

    t1 = Ht @ v0
    cheb_vecs.append(t1.copy())

    for _ in range(1, n_max):

        t2 = 2.0 * (Ht @ t1) - t0

        cheb_vecs.append(t2.copy())

        t0, t1 = t1, t2

    return cheb_vecs


# ============================================================
# Polynomial algebra
# ============================================================

def multiply_x_cheb(coeffs):

    coeffs = np.asarray(coeffs, dtype=complex)

    out = np.zeros(len(coeffs) + 1, dtype=complex)

    if len(coeffs) > 0:
        out[1] += coeffs[0]

    for m in range(1, len(coeffs)):

        out[m - 1] += 0.5 * coeffs[m]
        out[m + 1] += 0.5 * coeffs[m]

    return out


def reconstruct_vector_from_cheb(cheb_vecs, coeffs):

    out = np.zeros_like(cheb_vecs[0], dtype=complex)

    for k, ck in enumerate(coeffs):
        out += ck * cheb_vecs[k]

    return out

