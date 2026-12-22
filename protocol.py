# -*- coding: utf-8 -*-
"""
protocol.py: constants and initial states common to the comparison Szego / moments of U.

  ETA, TAU          : filling of the circle and time of the propagator U = exp(-i TAU Ht) (eta = 0.9);
  DELTA_FAC         : ratio threshold / noise delta = DELTA_FAC sigma of the moments in the noisy simulations
                      (environment variable UL_DELTA_FAC, 30 by default; delta = 10 sigma lets spurious eigenvalues
                      through); DFAC_TAG: suffix of the corresponding caches;
  ground_and_rest   : ground state g and normalized rest R of the initial state (Neel); phi0(g, R, w0): state of
                      weight w0 on the ground state, sqrt(w0) g + sqrt(1 - w0) R.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.sparse.linalg import eigsh

ETA = 0.9
TAU = ETA * np.pi
DELTA_FAC = float(os.environ.get("UL_DELTA_FAC", "30"))
DFAC_TAG = f"_dfac{DELTA_FAC:g}"


def ground_and_rest(P):
    _, V = eigsh(P.H, k=1, which="SA")
    g = V[:, 0].astype(complex)
    g /= np.linalg.norm(g)
    v = P.v0 / np.linalg.norm(P.v0)
    g *= np.exp(-1j * np.angle(np.vdot(g, v)))
    R = v - np.vdot(g, v) * g
    return g, R / np.linalg.norm(R)


def phi0(g, R, w0):
    return np.sqrt(w0) * g + np.sqrt(1.0 - w0) * R
