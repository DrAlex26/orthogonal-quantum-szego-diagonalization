#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fixed_delta_ext.py: fixed threshold delta, exact (noiseless) moments, in extended precision.
Extends the double-precision table of w0_asymptotics (delta >= 1e-14) to delta = 1e-10 ... 1e-20 and to w0 down to
1e-20. For each w0 and each D of the grid D_GRID, one diagonalization of S serves all thresholds.
Output: results_w0asym/<prefix>_fixed_delta_ext.npz (err[w0, delta, D]) and a table of the best error over D.

Usage: python fixed_delta_ext.py j1j2|hubbard
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import moments_extended as mx
from protocol import ETA, TAU
from models import build_model, model_from_argv

DELTAS = 10.0 ** -np.arange(10, 21, 2)                 # 1e-10 ... 1e-20
W0 = 10.0 ** -np.arange(4, 21, 1.0)                    # 1e-4 ... 1e-20
import os as _os
HIGH = _os.environ.get("UL_FDEXT_HIGH", "0") == "1"     # large w0 (0.5 ... 1e-3), separate file *_high
if HIGH:
    W0 = np.array([0.5, 1e-1, 1e-2, 1e-3])
D_GRID = {"j1j2": (120, 160, 200, 250), "hubbard": (160, 220, 280, 340)}


def main():
    name = model_from_argv()
    P = build_model(name, with_lanczos=False, verbose=False)
    path = Path(__file__).resolve().parent / "results_w0asym" / f"{P.prefix}_fixed_delta_ext{'_high' if HIGH else ''}.npz"
    Dg = D_GRID[name]
    X = mx.ExtMoments(P, ETA, K=max(Dg) + 2, prec=256)
    err = np.full((W0.size, DELTAS.size, len(Dg)), np.nan)
    if path.exists():
        d = np.load(path)
        if d["err"].shape == err.shape:
            err = d["err"]
    for i, w in enumerate(W0):
        if np.isfinite(err[i]).all():
            continue
        nu = X.nu(w)
        t = time.time()
        for k, D in enumerate(Dg):
            e = mx.energies_ext(nu, D, list(DELTAS), TAU, P.a, P.c)
            err[i, :, k] = np.abs(np.array(e) - P.E_exact)
        np.savez(path, err=err, w0=W0, deltas=DELTAS, D=np.array(Dg))
        print(f"  w0 = {w:7.0e} : best error per delta " +
              " ".join(f"{v:8.1e}" for v in np.nanmin(err[i], axis=1)) + f"  ({time.time() - t:.0f} s)", flush=True)
    print("  delta : " + " ".join(f"{d:8.0e}" for d in DELTAS))


if __name__ == "__main__":
    main()
