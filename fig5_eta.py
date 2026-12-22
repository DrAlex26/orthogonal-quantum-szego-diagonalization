#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fig5_eta.py : Fig. 5 (shots vs ground-state weight, Szego recursion vs thresholded moments of U) at another
filling fraction eta of the arc, same initial states Phi0(w0), same cost models and same exact window as the paper.

Stages (each cached in results_eta<eta>/, <prefix> = model prefix):
  rec     Szego recursion for the 42 weights of Fig. 5: coefficients a_n, Lambda_n, and E_n with one node fixed at
          z = -1 (Appendix E), monotone, evaluated around the first n that reaches eps -> <prefix>_rec.npz
  double  thresholded moments, double precision, delta = 1e-4 ... 1e-10, D on the grid D_GRID
                                                                                  -> <prefix>_double.npz
  ext     thresholded moments, extended precision (python-flint), delta = 1e-10 ... 1e-20
                                                                                  -> <prefix>_ext.npz
  figure  moments_shots_eta<eta>.pdf, with the plotting code of fig_moments_noiseless.py

Usage : UL_ETA=0.99 python fig5_eta.py hubbard|j1j2 rec|double
        UL_ETA=0.99 python fig5_eta.py hubbard|j1j2 ext [w1,w2,...] [_partX]   (flint rows for these weights)
        UL_ETA=0.99 python fig5_eta.py figure
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("UL_SIZE", "large")

import numpy as np

ETA = float(os.environ.get("UL_ETA", "0.99"))
TAU = ETA * np.pi
SCRIPT_DIR = Path(__file__).resolve().parent
RES = SCRIPT_DIR / f"results_eta{ETA:g}"
W0_REC = np.logspace(np.log10(0.5), -20, 42)                     # weights of the Szego curves (as in the paper)
W0_MOM = np.r_[0.5, 10.0 ** -np.arange(1, 21, 1.0)]              # weights of the moment tables (as in the paper)
DEPTH = {"hubbard": 700, "j1j2": 350}                            # recursion depth
D_GRID = {"hubbard": (280, 385, 490, 595), "j1j2": (160, 215, 270, 340)}   # paper grid x Szego depth ratio
DELTAS_DOUBLE = (1e-4, 1e-6, 1e-8, 1e-10)                 # 1e-10 checked against flint
DELTAS_EXT = 10.0 ** -np.arange(10, 21, 2)


def setup(name):
    import w0_asymptotics as wa
    P, g, R = wa.setup(name)
    return P, g, R


def _pinned_at(a, n, P):
    """E_n (node fixed at z = -1) from the first n coefficients; nan for n < 2."""
    from unitary_lanczos import pinned_unitary_nodes
    if n < 2:
        return np.nan
    z, _ = pinned_unitary_nodes(a, n)
    z = z[np.abs(z + 1.0) > 1e-9]                      # the fixed node
    return P.c - P.a / TAU * float(np.max(np.angle(z)))


def readout_scan(a, P, eps_list=(1e-6, 1e-10), step=5):
    """Pinned readout E_n on a coarse grid of n, then every n just before the first crossing of each eps.
    E_n is monotone with this readout (Appendix E), so the first n with |E_n - E0| < eps is exact. Stops at the
    first coarse n below the smallest eps; other entries are nan."""
    n_max = a.size
    E = np.full(n_max, np.nan)
    for n in range(step, n_max + 1, step):
        E[n - 1] = _pinned_at(a, n, P)
        if abs(E[n - 1] - P.E_exact) < min(eps_list):
            break
    err = np.abs(E - P.E_exact)
    for eps in eps_list:
        hit = np.flatnonzero(err < eps)
        if hit.size:
            for n in range(max(2, hit[0] + 2 - step), hit[0] + 1):
                E[n - 1] = _pinned_at(a, n, P)
    return E


def stage_rec(name):
    """Recursions (cheap), Lambda_n, coefficients a_n and the pinned readout around the eps crossings."""
    from unitary_lanczos import Lambda_unitary, make_U_operator, ritz_ground_energies, run_unitary_lanczos
    P, g, R = setup(name)
    path = RES / f"{P.prefix}_rec.npz"
    U = make_U_operator(P.Ht, TAU)
    n = DEPTH[name]
    A = np.full((W0_REC.size, n), np.nan, complex); Ep = np.full((W0_REC.size, n), np.nan)
    Lu = Ep.copy(); below = np.zeros(W0_REC.size, int)
    t = time.time()
    for i, w in enumerate(W0_REC):
        phi0 = np.sqrt(w) * g + np.sqrt(1 - w) * R
        a = run_unitary_lanczos(U, phi0, n, verbose=False)["a"][0]
        a = a[np.isfinite(a)]
        A[i, :a.size] = a
        l = np.asarray(Lambda_unitary(a, "l1"), float); Lu[i, :l.size] = l
        Ep[i, :a.size] = readout_scan(a, P)
        print(f"  {name} w0 = {w:.2e}: depth {a.size}, first n below 1e-6 / 1e-10: "
              + " / ".join(str(int(np.flatnonzero(np.abs(Ep[i] - P.E_exact) < e)[0]) + 1)
                           if (np.abs(Ep[i] - P.E_exact) < e).any() else "-" for e in (1e-6, 1e-10)), flush=True)
        if i % 6 == 5 or i == W0_REC.size - 1:
            np.savez(path, w0=W0_REC, a=A, Eu=Ep, Lu=Lu, E0=P.E_exact, Pa=P.a, Pc=P.c, eta=ETA, done=i + 1)
    print(f"{name}: {W0_REC.size} recursions of depth {n} at eta = {ETA:g} ({time.time() - t:.0f} s)")


def stage_double(name):
    from moments_threshold_core import load_R_moments, moments_at, prop_matrices, thresholded_energies
    P, _, _ = setup(name)
    Dg = D_GRID[name]
    M = load_R_moments(P, ETA, 2, max(Dg) + 2)
    deltas = DELTAS_DOUBLE
    err = np.full((W0_MOM.size, len(deltas), len(Dg)), np.nan)
    t = time.time()
    for i, w in enumerate(W0_MOM):
        _, nu = moments_at(M, w)
        for q, D in enumerate(Dg):
            S, Mm = prop_matrices(nu, D)
            e = np.asarray(thresholded_energies(S, Mm, list(deltas), "prop", P, TAU), float)
            err[i, :, q] = np.abs(e - P.E_exact)
    np.savez(RES / f"{P.prefix}_double.npz", w0=W0_MOM, deltas=np.array(deltas), D=np.array(Dg), err=err)
    print(f"{name}: double-precision table ({time.time() - t:.0f} s)")


def energies_ext_fast(nu, D, deltas, tau, a, c):
    """Same thresholded energies as moments_extended.energies_ext, one diagonalization of S in extended precision
    for all thresholds: W = V^H M V is formed once in extended precision, scaled by 1/sqrt(lambda_i lambda_j) and
    rounded to double; the projected pencil of each threshold is then a block of W, diagonalized in double.
    |W_ij| <= sqrt(lambda_i lambda_j) (Cauchy-Schwarz in the Krylov space), so the rounding is relative."""
    from flint import acb_mat, ctx
    import moments_extended as mx
    old = ctx.prec
    ctx.prec = mx.prec_bits(min(deltas), D)
    try:
        S = acb_mat(D, D); M = acb_mat(D, D)
        for i in range(D):
            for j in range(D):
                S[i, j] = mx._toe(nu, j - i)
                M[i, j] = mx._toe(nu, j - i + 1)
        lam, V = S.eig(right=True, algorithm="approx")
        for m in range(D):                                   # unit columns
            nr = sum(abs(V[i, m]) ** 2 for i in range(D)).sqrt()
            for i in range(D):
                V[i, m] = V[i, m] / nr
        W = V.conjugate().transpose() * M * V
        lr = np.array([float(lam[m].real.mid()) for m in range(D)])
        Wd = np.array([[complex(float(W[i, j].real.mid()), float(W[i, j].imag.mid())) for j in range(D)]
                       for i in range(D)])
    finally:
        ctx.prec = old
    out = []
    for dl in deltas:
        k = np.flatnonzero(lr > dl)
        if k.size == 0:
            out.append(np.nan); continue
        sq = np.sqrt(lr[k])
        th = np.angle(np.linalg.eigvals(Wd[np.ix_(k, k)] / np.outer(sq, sq)))
        th = th[th <= tau + 0.5 * (np.pi - tau)]
        out.append(c - a * th.max() / tau if th.size else np.nan)
    return out


def stage_ext(name, weights=None, tag=""):
    import moments_extended as mx
    P, _, _ = setup(name)
    Dg = D_GRID[name]
    path = RES / f"{P.prefix}_ext{tag}.npz"
    err = np.full((W0_MOM.size, DELTAS_EXT.size, len(Dg)), np.nan)
    if path.exists():
        err = np.load(path)["err"]
    X = mx.ExtMoments(P, ETA, K=max(Dg) + 2, prec=256)
    idx = range(W0_MOM.size) if weights is None else [int(np.argmin(np.abs(np.log10(W0_MOM / w)))) for w in weights]
    for i in idx:
        if np.isfinite(err[i]).any():
            continue
        t = time.time()
        nu = X.nu(W0_MOM[i])
        for q, D in enumerate(Dg):
            e = energies_ext_fast(nu, D, list(DELTAS_EXT), TAU, P.a, P.c)
            err[i, :, q] = np.abs(np.array(e, float) - P.E_exact)
        np.savez(path, w0=W0_MOM, deltas=DELTAS_EXT, D=np.array(Dg), err=err)
        print(f"{name} w0 = {W0_MOM[i]:.0e}: best error per delta "
              + " ".join(f"{v:8.1e}" for v in np.nanmin(err[i], axis=1)) + f" ({time.time() - t:.0f} s)", flush=True)


def load_tables(name, prefix):
    """(w0, deltas, D, err[w0, delta, D], ext): double-precision table (delta = 1e-4 ... 1e-10) extended by the flint
    tables <prefix>_ext_part*.npz (delta = 1e-12 ... 1e-20). Rows kept: the weights w0 >= 1e-3, where double
    precision reaches both accuracies, and the weights with a flint row (one decade in two below)."""
    import glob
    d = np.load(RES / f"{prefix}_double.npz")
    w, ds, Dg, err = d["w0"], d["deltas"], d["D"], d["err"]
    parts = [np.load(f) for f in sorted(glob.glob(str(RES / f"{prefix}_ext_part*.npz")))]
    parts = [x for x in parts if np.array_equal(x["D"], Dg)]
    if not parts:
        return w, ds, Dg, err, False
    k = parts[0]["deltas"] < ds.min()
    ext = np.full((w.size, int(k.sum()), Dg.size), np.nan)
    for x in parts:
        rows = np.isfinite(x["err"]).any(axis=(1, 2))
        ext[rows] = x["err"][rows][:, k]
    keep = (w >= 1e-3) | np.isfinite(ext).any(axis=(1, 2))
    return w[keep], np.r_[ds, parts[0]["deltas"][k]], Dg, np.concatenate([err, ext], 1)[keep], True


def model_data(name, readout="Eu"):
    """Object with the attributes figure_shots and szego_cost use: W, rec[i]['Eu'], rec[i]['Lu'], unit, P."""
    from fig_noiseless_fixed_delta import PREFIX
    r = np.load(RES / f"{PREFIX[name]}_rec.npz")
    import w0_asymptotics as wa
    Pref = wa.setup(name)[0]
    rec = [dict(Eu=r[readout][i], Lu=r["Lu"][i]) for i in range(r["w0"].size)]
    return SimpleNamespace(name=name, P=Pref, W=r["w0"], rec=rec, unit=float(r["Pa"]) / TAU)


def stage_figure(readout="Eu"):
    import fig_moments_noiseless as fm
    from fig_noiseless_fixed_delta import PREFIX
    import matplotlib.pyplot as plt
    models = {n: model_data(n, readout) for n in ("hubbard", "j1j2")}
    tables, ext = {}, []
    for n in models:
        *tables[n], e = load_tables(n, PREFIX[n])
        ext.append(e)
    dmin = min(t[1].min() for t in tables.values())
    fm.SHOW_CROSSES = False
    fm.CROSS_LABEL = fm.RTQKD + rf": $\delta<10^{{{int(round(np.log10(dmin)))}}}$ needed beyond"
    fm.LAB = {k: v + rf", $\eta={ETA:g}$" for k, v in fm.LAB.items()}
    out = "moments_shots_eta" + f"{ETA:g}".replace(".", "")
    orig = plt.Figure.savefig

    def savefig(self, fname, *a, **k):
        return orig(self, Path(str(fname).replace("moments_shots", out)), *a, **k)
    plt.Figure.savefig = savefig
    try:
        fm.figure_shots(models, tables)
    finally:
        plt.Figure.savefig = orig
    print(f"{out}.pdf: smallest threshold {dmin:.0e} (extended precision used: {ext})")
    return models, tables


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    if sys.argv[1] == "figure":
        stage_figure(sys.argv[2] if len(sys.argv) > 2 else "Eu")
    else:
        name, stage = sys.argv[1], sys.argv[2]
        if stage == "ext":                       # optional: weights and a file tag, e.g. ext 1e-4,1e-8 _partA
            ws = [float(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else None
            stage_ext(name, ws, sys.argv[4] if len(sys.argv) > 4 else "")
        else:
            {"rec": stage_rec, "double": stage_double}[stage](name)
