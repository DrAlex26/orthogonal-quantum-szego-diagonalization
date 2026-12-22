# -*- coding: utf-8 -*-
"""
fig_noiseless_fixed_delta.py: noiseless data for the comparison Szego / moments of U (Figs. 4, 5, Table I).

  NoiselessData(name) : exact recursions (E_n, Lambda_n for 42 weights w0, caches of w0_asymptotics /
                        overlap_scaling) and exact moments thresholded in double precision at all dimensions
                        (cache of depth_matched, delta = 1e-4 ... 1e-14);
  double_table(name)  : moments thresholded in double precision on the grid of D of the extended-precision table;
  ext_table(name)     : extended-precision table (fixed_delta_ext.py), large and small w0 merged;
  curves(name)        : curves of Fig. 4, |E - E0| against w0 (0.5 ... 1e-20):
      - moments of U thresholded at fixed delta: delta = 1e-4, 1e-6, 1e-8 (double precision) and 1e-10 ... 1e-20
        (extended precision), minimum over the same grid of 4 dimensions D for all thresholds;
      - exact Szego recursion, without threshold.
Errors are clipped from below at the floor eps_mach |E0|.
"""
from __future__ import annotations

import numpy as np


def first_stable(err, eps, k=3):
    """First index (1-based) from which err <= eps for k consecutive values; None otherwise."""
    run = 0
    for j, e in enumerate(err):
        run = run + 1 if np.isfinite(e) and e <= eps else 0
        if run >= k:
            return j - k + 2
    return None


class NoiselessData:
    """Noiseless data of a model: P, unit = a/tau, W and rec (recursions), dd/errM/deltas (moments)."""

    def __init__(self, name):
        import depth_matched as dm
        import w0_asymptotics as wa
        from protocol import TAU
        P, _, _ = wa.setup(name)
        self.name, self.P, self.unit = name, P, P.a / TAU
        self.W = np.array(wa.W0_LIST)
        self.rec = [np.load(wa.rec_path(P, w)) for w in self.W]
        Pd, self.dd, _ = dm.analyse(name)
        self.errM = np.abs(self.dd["E"] - Pd.E_exact)               # [w0 (21), delta, D]
        self.deltas = self.dd["deltas"]

    @staticmethod
    def nearest(w0, grid):
        return int(np.argmin(np.abs(np.log10(grid) - np.log10(w0))))

    def depth_moments(self, eps, j):
        """First dimension D where the error of the moments stays < eps (3 consecutive values), for each threshold."""
        return [first_stable(self.errM[j, k], eps) for k in range(self.deltas.size)]

    def depth_szego(self, eps, i):
        err = np.abs(np.asarray(self.rec[i]["Eu"], float) - self.P.E_exact)
        ok = np.flatnonzero(err < eps)
        return int(ok[0]) + 1 if ok.size else None


RES = "results_w0asym"
PREFIX = {"hubbard": "N14_U4_alternating", "j1j2": "J1J2_L4x6_J20.5_pbc_neel"}
DELTAS_DOUBLE = (1e-4, 1e-6, 1e-8)


def ext_table(name):
    """(w0, deltas, best_err[w0, delta]) in extended precision, large and small w0 merged; nan if not computed."""
    lo = np.load(f"{RES}/{PREFIX[name]}_fixed_delta_ext.npz")
    try:
        hi = np.load(f"{RES}/{PREFIX[name]}_fixed_delta_ext_high.npz")
        w = np.r_[hi["w0"], lo["w0"]]
        e = np.r_[hi["err"], lo["err"]]
    except FileNotFoundError:
        w, e = lo["w0"], lo["err"]
    with np.errstate(all="ignore"):
        best = np.where(np.isfinite(e).any(axis=-1), np.nanmin(e, axis=-1), np.nan)
    return w, lo["deltas"], best


W0_DOUBLE = np.r_[0.5, 10.0 ** -np.arange(1, 21, 1.0)]
DELTAS_DOUBLE_ALL = (1e-4, 1e-6, 1e-8, 1e-10)          # 1e-10: check against extended precision


def double_table(name):
    """Double precision, same dimensions D as the extended table: (w0, deltas, D, err[w0, delta, D]). npz cache."""
    import os
    from protocol import ETA, TAU
    from moments_threshold_core import load_R_moments, moments_at, prop_matrices, thresholded_energies
    from models import build_model
    path = f"{RES}/{PREFIX[name]}_fixed_delta_double_grid.npz"
    if os.path.exists(path):
        d = np.load(path)
        return d["w0"], d["deltas"], d["D"], d["err"]
    P = build_model(name, with_lanczos=False, verbose=False)
    Dg = np.load(f"{RES}/{PREFIX[name]}_fixed_delta_ext.npz")["D"]
    M = load_R_moments(P, ETA)
    err = np.full((W0_DOUBLE.size, len(DELTAS_DOUBLE_ALL), Dg.size), np.nan)
    for i, w in enumerate(W0_DOUBLE):
        _, nu = moments_at(M, w)
        for q, D in enumerate(Dg):
            Sm, Mm = prop_matrices(nu, int(D))
            e = np.asarray(thresholded_energies(Sm, Mm, list(DELTAS_DOUBLE_ALL), "prop", P, TAU), float)
            err[i, :, q] = np.abs(e - P.E_exact)
    np.savez(path, w0=W0_DOUBLE, deltas=np.array(DELTAS_DOUBLE_ALL), D=Dg, err=err)
    return W0_DOUBLE, np.array(DELTAS_DOUBLE_ALL), Dg, err


def curves(name):
    """dict: floor, szego (w, err), moments [(delta, w, err, source)]. Error of the moments: min over the same grid of
    4 dimensions D for all thresholds (double for delta >= 1e-8, extended precision below)."""
    sm = NoiselessData(name)
    floor = np.finfo(float).eps * abs(sm.P.E_exact)
    es = np.array([np.nanmin(np.abs(r["Eu"] - sm.P.E_exact)) for r in sm.rec])
    try:                                               # Hubbard: recursion extended to n = 450 at the smallest w0
        deep = np.load(f"{RES}/{PREFIX[name]}_szego_deep450.npz")
        for w, e in zip(deep["w0"], deep["err_min"]):
            es[np.isclose(sm.W, w)] = e
    except FileNotFoundError:
        pass
    out = dict(floor=floor, szego=(sm.W, np.maximum(es, floor)), moments=[])
    wd, dd_, Dg, ed = double_table(name)
    for d in DELTAS_DOUBLE:
        k = list(dd_).index(d)
        with np.errstate(all="ignore"):
            e = np.nanmin(ed[:, k], axis=-1)
        out["moments"].append((d, wd, np.maximum(e, floor), "double"))
    w, ds, best = ext_table(name)
    for k, d in enumerate(ds):
        ok = np.isfinite(best[:, k])
        out["moments"].append((d, w[ok], np.maximum(best[ok, k], floor), "ext"))
    return out
