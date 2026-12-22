# -*- coding: utf-8 -*-
"""
Created on Thu May  7 15:15:41 2026

@author: a.perrin
"""


# lanczos_true.py

import numpy as np


# ============================================================
# True Lanczos
# ============================================================

def true_lanczos(Ht, v0, n_max):

    q_prev = None

    q = np.asarray(v0, dtype=complex)
    q = q / np.linalg.norm(q)

    alphas = []
    betas = [0.0]

    vectors = [q.copy()]

    for n in range(n_max):

        Hq = Ht @ q

        alpha = np.vdot(q, Hq).real

        r = Hq - alpha * q

        if q_prev is not None:
            r -= betas[-1] * q_prev

        beta2 = np.vdot(r, r).real
        beta2 = max(beta2, 0.0)

        beta = np.sqrt(beta2)

        alphas.append(alpha)
        betas.append(beta)

        if beta < 1e-14:
            break

        q_next = r / beta

        q_prev = q
        q = q_next

        vectors.append(q.copy())

    return {
        "alphas": np.array(alphas),
        "betas": np.array(betas),
        "vectors": vectors,
    }


# ============================================================
# Ritz energies
# ============================================================

def tridiag_ground_energies(alphas, betas, a, c):

    energies = []

    for m in range(1, len(alphas) + 1):

        Tm = np.diag(alphas[:m])

        if m > 1:

            off = betas[1:m]

            Tm += np.diag(off, 1)
            Tm += np.diag(off, -1)

        ev = np.linalg.eigvalsh(Tm)[0]

        energies.append(c + a * ev)

    return np.array(energies)

