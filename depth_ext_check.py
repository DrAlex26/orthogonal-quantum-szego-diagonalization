#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
depth_ext_check.py: column delta = 1e-14 of the table of depths (Table I), in extended precision.

In double precision a threshold of 1e-14 is ~50 machine epsilons: the rounding error on S (~ D eps) is of the order
of the threshold, and the depth read from the dense table (depth_matched) becomes erratic at small w0. Here the
depth D0 read in double precision (first dimension where |E - E0| < eps over three consecutive values) is checked
with moments_extended (python-flint): the error must be < eps at D0, D0+1, D0+2 (definition of the table) and stay
< TOL eps = 2 eps at D0+5, D0+10 and D0+20; otherwise the entry is declared not reached. The thresholded error
oscillates with D: excesses of a few tens of percent after D0 are tolerated and printed. The thresholds 1e-6 and
1e-10 come from the same diagonalization and check the double precision.

Output: results_w0asym/<prefix>_depth_ext.npz (evaluated D, err[D, delta], depth per threshold) and a table.
Usage: python depth_ext_check.py j1j2|hubbard            (check at the four weights of the table)
       python depth_ext_check.py j1j2|hubbard scan D_min step   (scan in D at the smallest weight)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import fig_noiseless_fixed_delta as fn
import moments_extended as mx
from protocol import ETA, TAU

EPS = 1e-6
TOL = 2.0                                                   # tolerated excess after D0, in units of eps
DELTAS = [1e-6, 1e-10, 1e-14]
W_TABLE = (6e-3, 7.2e-5, 1e-8, 1.5e-12)
D_MAX = {"hubbard": 400, "j1j2": 260}


def main():
    name = sys.argv[1]
    sm = fn.NoiselessData(name)
    P, wd = sm.P, sm.dd["w0"]
    kd = [int(np.argmin(np.abs(np.log10(sm.deltas) - np.log10(d)))) for d in DELTAS]
    path = Path(__file__).resolve().parent / "results_w0asym" / f"{P.prefix}_depth_ext.npz"
    cache = dict(np.load(path)) if path.exists() else {}
    X = mx.ExtMoments(P, ETA, K=D_MAX[name] + 2, prec=256)

    def err(j, D):
        key = f"w{j}_D{D}"
        if key not in cache:
            t = time.time()
            e = mx.energies_ext(X.nu(float(wd[j])), D, DELTAS, TAU, P.a, P.c)
            cache[key] = np.abs(np.array(e, float) - P.E_exact)
            np.savez(path, **cache)
            print(f"    w0 = {wd[j]:.1e}, D = {D} : " + " ".join(f"{v:.2e}" for v in cache[key]) +
                  f"   double : " + " ".join(f"{sm.errM[j, k, D - 1]:.2e}" for k in kd) + f"   ({time.time() - t:.0f} s)",
                  flush=True)
        return cache[key][2]

    if len(sys.argv) > 2 and sys.argv[2] == "scan":             # scan in D at the smallest weight of the table
        j = int(np.argmin(np.abs(np.log10(wd) - np.log10(W_TABLE[-1]))))
        Ds = list(range(int(sys.argv[3]), D_MAX[name] + 1, int(sys.argv[4])))
        e = np.array([err(j, D) for D in Ds])
        print(f"  {name} w0 = {wd[j]:.2e}, delta = 1e-14, D = {Ds[0]}..{Ds[-1]} : error between {e.min():.1e} and "
              f"{e.max():.1e} ; below eps at D = {[D for D, v in zip(Ds, e) if v < EPS]}")
        return

    out = {}
    for w0 in W_TABLE:
        j = int(np.argmin(np.abs(np.log10(wd) - np.log10(w0))))
        D0 = fn.first_stable(sm.errM[j, kd[2]], EPS)
        print(f"  {name} w0 = {wd[j]:.2e} : double precision gives D = {D0}", flush=True)
        if D0 is None:                                          # not reached in double precision: check at D_MAX
            e = err(j, D_MAX[name])
            out[j] = "--- (confirmed : error %.1e at D = %d)" % (e, D_MAX[name]) if e >= EPS else \
                "--- in double, but error %.1e at D = %d in extended precision" % (e, D_MAX[name])
            continue
        first = [err(j, D) for D in (D0, D0 + 1, D0 + 2) if D <= D_MAX[name]]
        later = {D: err(j, D) for D in (D0 + 5, D0 + 10, D0 + 20) if D <= D_MAX[name]}
        worst = max(later.values()) / EPS if later else 0.0
        if max(first) < EPS and worst < TOL:
            out[j] = f"{D0} (confirmed ; largest error at D0+5, +10, +20 : {worst:.2f} eps)"
        else:
            out[j] = (f"--- (double : {D0} ; not settled : error {max(first) / EPS:.2f} eps within D0..D0+2, "
                      f"up to {worst:.2f} eps at {[D for D, e in later.items() if e >= EPS]})")
    print("===== " + name + " : depth at delta = 1e-14, eps = 1e-6, extended precision")
    for j, txt in out.items():
        print(f"  w0 = {wd[j]:.1e} : {txt}")

if __name__ == "__main__":
    main()
